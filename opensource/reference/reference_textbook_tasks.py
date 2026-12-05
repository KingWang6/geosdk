"""Independent GeoPandas/Shapely/Rasterio/NumPy reference workflows for tasks 41–50; no GeoSDK imports.

These are the textbook-derived tasks. Unified IDs 41–50 correspond to the
original T01–T10 (see task_id_mapping.json).
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes
from shapely import intersects_xy, union_all
from shapely.geometry import shape


def focal(array: np.ndarray, size: int, statistic: str) -> np.ndarray:
    out = np.full(array.shape, np.nan, dtype="float64")
    windows = np.lib.stride_tricks.sliding_window_view(array, (size, size))
    reduced = getattr(np, statistic)(windows, axis=(-1, -2))
    edge = size // 2
    out[edge:-edge, edge:-edge] = reduced
    return out


def read_raster(path: Path):
    with rasterio.open(path) as ds:
        return ds.read(1, masked=True).filled(np.nan), ds.transform, ds.crs


def center_stats(frame, array, transform):
    rr, cc = np.indices(array.shape)
    xx, yy = rasterio.transform.xy(transform, rr, cc, offset="center")
    x, y = np.asarray(xx).reshape(array.shape), np.asarray(yy).reshape(array.shape)
    result = []
    for row in frame.itertuples():
        valid = intersects_xy(row.geometry, x, y) & np.isfinite(array)
        values = array[valid]
        result.append((int(values.size), float(values.mean()) if values.size else None))
    return result


def write_raster(path, array, transform, crs, band):
    with rasterio.open(path, "w", driver="GTiff", height=array.shape[0], width=array.shape[1],
                       count=1, dtype="float64", crs=crs, transform=transform, nodata=-9999.0) as ds:
        ds.write(np.where(np.isfinite(array), array, -9999.0), 1)
        ds.set_band_description(1, band)


def reference(task_id: str, resources: dict, target: Path) -> int:
    """task_id in {"41".."50"}; resources maps resource id -> input path; target is the output file."""
    load = lambda key: gpd.read_file(resources[key], engine="pyogrio")
    if task_id == "41":
        blocks, parcels = load("blocks"), load("parcels")
        code1 = parcels.loc[parcels.landuse == 1]
        out = blocks[["source_id", "geometry"]].copy()
        out["block_area_m2"] = out.geometry.area
        out["code1_count"] = [len(code1.sindex.query(g, predicate="intersects")) for g in out.geometry]
    elif task_id == "42":
        parcels, blocks = load("parcels"), load("blocks")
        out = parcels.loc[parcels.landuse == 0, ["source_id", "geometry"]].copy()
        out["parcel_area_m2"] = out.geometry.area
        matches = [min(((float(g.distance(b.geometry)), int(b.source_id)) for b in blocks.itertuples())) for g in out.geometry]
        out["nearest_id"] = [m[1] for m in matches]
        out["nearest_distance"] = [m[0] for m in matches]
    elif task_id == "43":
        districts, offices = load("districts"), load("offices")
        out = districts[["source_id", "geometry"]].copy()
        out["area_m2"] = out.geometry.area
        out["office_count"] = [len(offices.sindex.query(g, predicate="intersects")) for g in out.geometry]
    elif task_id in {"44", "45"}:
        left, right = (("streets", "offices") if task_id == "44" else ("north_roads", "south_roads"))
        primary, other = load(left), load(right)
        out = primary[["source_id", "geometry"]].copy()
        out["length_m"] = out.geometry.length
        matches = [min(((float(g.distance(b.geometry)), int(b.source_id)) for b in other.itertuples())) for g in out.geometry]
        out["nearest_id"] = [m[1] for m in matches]
        out["nearest_distance"] = [m[0] for m in matches]
    elif task_id in {"46", "47"}:
        out = load("landuse")[["source_id", "landuse", "geometry"]].copy()
        dem, transform, _ = read_raster(resources["landuse_dem"])
        values = dem if task_id == "46" else focal(dem, 3, "max") - focal(dem, 3, "min")
        stats = center_stats(out, values, transform)
        out["cell_count" if task_id == "46" else "relief_count"] = [x[0] for x in stats]
        out["mean_elevation" if task_id == "46" else "mean_relief_m"] = [x[1] for x in stats]
    elif task_id == "48":
        dem, transform, crs = read_raster(resources["landuse_dem"])
        relief = focal(dem, 5, "max") - focal(dem, 5, "min")
        classes = np.where(relief < 50, 1, np.where(relief < 150, 2, 3)).astype(float)
        classes[~np.isfinite(relief)] = np.nan
        write_raster(target, classes, transform, crs, "relief_class")
        return int(np.isfinite(classes).sum())
    elif task_id == "49":
        dem, transform, crs = read_raster(resources["terrain_dem"])
        a, b, c = dem[:-2, :-2], dem[:-2, 1:-1], dem[:-2, 2:]
        d, f = dem[1:-1, :-2], dem[1:-1, 2:]
        g, h, i = dem[2:, :-2], dem[2:, 1:-1], dem[2:, 2:]
        dx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8 * transform.a)
        dy = ((g + 2 * h + i) - (a + 2 * b + c)) / (8 * abs(transform.e))
        slope = np.degrees(np.arctan(np.hypot(dx, dy)))
        classes = np.full(dem.shape, np.nan)
        classes[1:-1, 1:-1] = np.where(slope < 5, 1, np.where(slope < 15, 2, 3))
        classes[1:-1, 1:-1][~np.isfinite(slope)] = np.nan
        write_raster(target, classes, transform, crs, "slope_class")
        return int(np.isfinite(classes).sum())
    elif task_id == "50":
        dem, transform, crs = read_raster(resources["tutorial_dem"])
        valid = np.isfinite(dem)
        codes = (dem >= 1100).astype("uint8")
        rows = []
        cell_area = abs(transform.a * transform.e)
        for code in (0, 1):
            polygons = [shape(g) for g, value in shapes(codes, mask=valid, transform=transform, connectivity=4) if value == code]
            if polygons:
                count = int((valid & (codes == code)).sum())
                rows.append({"elevation_class": code, "pixel_count": count, "area_m2": count * cell_area,
                             "geometry": union_all(polygons)})
        out = gpd.GeoDataFrame(rows, geometry="geometry", crs=crs)
    else:
        raise KeyError(task_id)
    out.to_file(target, driver="GPKG", layer="result")
    return len(out)
