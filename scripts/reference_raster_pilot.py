"""Independent author reference calculations for R01/R03/R07/R12.

No GeoSDK imports, compiler, graph, runtime operations or feasibility-probe helpers.
Uses the same GIS libraries where appropriate, not external ground truth.
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from numpy.lib.stride_tricks import sliding_window_view
from shapely import covered_by, points, union_all
from shapely.geometry import box


def read_band(path, number=1):
    with rasterio.open(path) as ds:
        return ds.read(number, masked=True).astype("float64").filled(np.nan), ds.transform, ds.crs


def indices(paths):
    results = []
    for alias in ("img_may", "img_nov"):
        red, transform, crs = read_band(paths[alias], 2)
        nir, _, _ = read_band(paths[alias], 3)
        denominator = nir + red
        ok = np.isfinite(red) & np.isfinite(nir) & (np.abs(denominator) > 1e-6)
        result = np.full(red.shape, np.nan)
        np.divide(nir - red, denominator, out=result, where=ok)
        results.append(result)
    flag, _, _ = read_band(paths["mask_pair"])
    common = (flag == 1) & np.isfinite(results[0]) & np.isfinite(results[1])
    return [np.where(common, v, np.nan) for v in results], transform, crs


def terrain(path):
    z, transform, crs = read_band(path)
    windows = sliding_window_view(z, (3, 3))
    # Independent convolution expression; fixed 30m experiment task definition.
    east_kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 240
    north_kernel = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]]) / 240
    east = np.einsum("ijab,ab->ij", windows, east_kernel)
    north = np.einsum("ijab,ab->ij", windows, north_kernel)
    good = np.isfinite(windows).all(axis=(-2, -1))
    slope, aspect = np.full(z.shape, np.nan), np.full(z.shape, np.nan)
    s = np.rad2deg(np.arctan(np.sqrt(east**2 + north**2)))
    # atan2(down_east, down_north) expressed via mathematical polar direction.
    a = np.mod(90 - np.rad2deg(np.arctan2(-north, -east)), 360)
    a[(east == 0) & (north == 0)] = 0
    slope[1:-1, 1:-1] = np.where(good, s, np.nan)
    aspect[1:-1, 1:-1] = np.where(good, a, np.nan)
    return z, slope, aspect, transform, crs


def select_stations(paths):
    aoi = gpd.read_file(paths["aoi_nj"]).to_crs(32650).geometry.union_all()
    stations = gpd.read_file(paths["metro"]).to_crs(32650)
    chosen = [i for i, p in enumerate(stations.geometry) if aoi.covers(p)]
    return stations.iloc[chosen], aoi


def sample(values, transform, geometry, exclusions=()):
    """Bounded candidate centers, tested as point geometries, not rasterized masks."""
    if geometry.is_empty:
        return np.array([], dtype=float)
    xmin, ymin, xmax, ymax = geometry.bounds
    h, w = values.shape
    c0 = max(0, int(np.floor((xmin - transform.c) / transform.a)) - 1)
    c1 = min(w, int(np.ceil((xmax - transform.c) / transform.a)) + 1)
    r0 = max(0, int(np.floor((ymax - transform.f) / transform.e)) - 1)
    r1 = min(h, int(np.ceil((ymin - transform.f) / transform.e)) + 1)
    if r1 <= r0 or c1 <= c0:
        return np.array([], dtype=float)
    rows, cols = np.mgrid[r0:r1, c0:c1]
    x = transform.c + (cols + 0.5) * transform.a
    y = transform.f + (rows + 0.5) * transform.e
    candidate = points(x, y)
    keep = covered_by(candidate, geometry)
    for other in exclusions:
        keep &= ~covered_by(candidate, other)
    data = values[r0:r1, c0:c1][keep]
    return data[np.isfinite(data)]


def summary(values):
    return len(values), float(np.mean(values)) if len(values) else None


def write_raster(path, data, transform, crs, band):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=data.shape[1],
        height=data.shape[0],
        count=1,
        dtype="float64",
        nodata=np.nan,
        crs=crs,
        transform=transform,
    ) as ds:
        ds.write(data, 1)
        ds.set_band_description(1, band)


def class_polygons(codes, valid, transform):
    """Build unions from horizontal pixel runs; independent of GDAL polygonize."""
    grouped = {}
    for r in range(codes.shape[0]):
        c = 0
        while c < codes.shape[1]:
            if not valid[r, c]:
                c += 1
                continue
            code, start = int(codes[r, c]), c
            while c < codes.shape[1] and valid[r, c] and int(codes[r, c]) == code:
                c += 1
            left, top = transform * (start, r)
            right, bottom = transform * (c, r + 1)
            grouped.setdefault(code, []).append(box(left, bottom, right, top))
    return {code: union_all(rectangles) for code, rectangles in grouped.items()}


def reference(task, paths, output):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    if task in ("R01", "R03", "R12"):
        (may, nov), transform, crs = indices(paths)
        delta = nov - may
    if task == "R01":
        common = np.isfinite(may) & np.isfinite(nov)
        first = 1 + (may >= 0.2).astype(int) + (may >= 0.5).astype(int)
        second = 1 + (nov >= 0.2).astype(int) + (nov >= 0.5).astype(int)
        result = np.where(common, 10 * first + second, np.nan)
        path = root / "result.tif"
        write_raster(path, result, transform, crs, "ndvi_transition")
        return path
    if task == "R07":
        _, slope, aspect, transform, crs = terrain(paths["dsm_hs"])
        good = np.isfinite(slope) & np.isfinite(aspect)
        sclass = (
            1 + (slope >= 5).astype(int) + (slope >= 15).astype(int) + (slope >= 30).astype(int)
        )
        aclass = np.floor(np.mod(aspect + 22.5, 360) / 45) + 1
        aclass[slope <= 0.5] = 0
        codes = np.where(good, 10 * sclass + aclass, 0).astype(int)
        geometries = class_polygons(codes, good, transform)
        records = []
        for code, geometry in sorted(geometries.items()):
            chosen = good & (codes == code)
            records.append(
                {
                    "terrain_code": code,
                    "pixel_count": int(chosen.sum()),
                    "area_m2": float(chosen.sum() * 900),
                    "mean_slope_deg": float(slope[chosen].mean()),
                    "geometry": geometry,
                }
            )
    else:
        stations, aoi = select_stations(paths)
        crs = stations.crs
        records = []
        if task == "R12":
            elevation, slope, _, dt, _ = terrain(paths["dsm_nj"])
        for _, station in stations.iterrows():
            if task == "R03":
                geometry = station.geometry.buffer(500, quad_segs=16).intersection(aoi)
                vmay, vnov, vdelta = [sample(v, transform, geometry) for v in (may, nov, delta)]
                n, mean_delta = summary(vdelta)
                records.append(
                    {
                        "source_id": station.source_id,
                        "n_pair": n,
                        "may_mean": summary(vmay)[1],
                        "nov_mean": summary(vnov)[1],
                        "delta_mean": mean_delta,
                        "increase_ratio": float((vdelta >= 0.2).mean()) if n else None,
                        "decrease_ratio": float((vdelta <= -0.2).mean()) if n else None,
                        "geometry": geometry,
                    }
                )
            elif task == "R12":
                previous_disk, inner, previous_zones = None, 0.0, []
                for ring_id, outer in enumerate((100.0, 300.0, 500.0), 1):
                    disk = station.geometry.buffer(outer, quad_segs=16)
                    ring = disk if previous_disk is None else disk.difference(previous_disk)
                    geometry = ring.intersection(aoi)
                    nd = summary(sample(delta, transform, geometry, previous_zones))
                    el = summary(sample(elevation, dt, geometry, previous_zones))
                    sl = summary(sample(slope, dt, geometry, previous_zones))
                    records.append(
                        {
                            "source_id": station.source_id,
                            "ring_id": ring_id,
                            "inner_m": inner,
                            "outer_m": outer,
                            "n_ndvi10": nd[0],
                            "delta_ndvi_mean": nd[1],
                            "n_elev30": el[0],
                            "elev_mean": el[1],
                            "n_slope30": sl[0],
                            "slope_mean": sl[1],
                            "geometry": geometry,
                        }
                    )
                    previous_disk, inner = disk, outer
                    previous_zones.append(geometry)
            else:
                raise ValueError(f"Unknown reference task {task}")
    path = root / "result.gpkg"
    gpd.GeoDataFrame(records, geometry="geometry", crs=crs).to_file(
        path, layer="result", driver="GPKG", index=False
    )
    return path
