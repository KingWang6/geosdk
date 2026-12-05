"""Independent author workflow references, using source files directly, not GeoSDK.

These are reproducibility references, not externally measured environmental truth.
"""

import json
from collections import deque

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes
from shapely import intersects_xy, union_all
from shapely.geometry import GeometryCollection, LineString, Point, box, shape


def read_vectors(paths):
    return {
        key: gpd.read_file(path).to_crs(32650)
        for key, path in paths.items()
        if path.suffix == ".gpkg"
    }


def frame(records):
    return gpd.GeoDataFrame(records, geometry="geometry", crs=32650)


def parts(geom):
    if geom.is_empty:
        return []
    return [g for sub in geom.geoms for g in parts(sub)] if hasattr(geom, "geoms") else [geom]


def union(series):
    return union_all(list(series))


def vector_reference(task, data):
    if 9 <= int(task) <= 12:
        campus = union(data["campus"].geometry)
        if task == "09":
            groups = {
                key: union(g.intersection(campus) for g in data[key].geometry)
                for key in ("green", "water", "bare", "sports")
            }
            groups["remaining"] = campus.difference(union(groups.values()))
            return frame(
                [
                    {
                        "category": key,
                        "area_m2": g.area,
                        "campus_ratio": g.area / campus.area,
                        "geometry": g,
                    }
                    for key, g in groups.items()
                ]
            )
        if task == "10":
            near = union(
                g.intersection(campus).buffer(50, quad_segs=16) for g in data["green"].geometry
            )
            rows = []
            for _, road in data["campus_roads"].iterrows():
                geom = union(
                    g
                    for g in parts(road.geometry.intersection(campus))
                    if g.geom_type == "LineString"
                )
                if geom.length > 0:
                    length, prox = geom.length, geom.intersection(near).length
                    rows.append(
                        {
                            "source_id": road.source_id,
                            "total_m": length,
                            "near_green_m": prox,
                            "outside_m": length - prox,
                            "near_ratio": prox / length,
                            "geometry": geom,
                        }
                    )
            return frame(rows)
        if task == "11":
            covered = union(
                g.buffer(150, quad_segs=16) for g in data["sports"].geometry
            ).intersection(campus)
            rest = campus.difference(covered)
            patches = sorted(parts(rest), key=lambda g: (*g.bounds, g.normalize().wkb))
            return frame(
                [
                    {
                        "patch_id": i,
                        "patch_m2": g.area,
                        "uncovered_total_m2": rest.area,
                        "campus_m2": campus.area,
                        "covered_ratio": 1 - rest.area / campus.area,
                        "geometry": g,
                    }
                    for i, g in enumerate(patches, 1)
                ]
            )
        green = union(g.intersection(campus) for g in data["green"].geometry)
        water = [
            (r.source_id, r.geometry.intersection(campus))
            for _, r in data["water"].iterrows()
            if r.geometry.intersection(campus).area > 0
        ]
        rows = []
        for _, facility in data["sports"].iterrows():
            ranked = sorted((facility.geometry.distance(g), identifier) for identifier, g in water)
            distance, identifier = ranked[0]
            rows.append(
                {
                    "source_id": facility.source_id,
                    "green50_m2": facility.geometry.buffer(50, quad_segs=16)
                    .intersection(green)
                    .area,
                    "nearest_water_id": identifier,
                    "water_dist_m": distance,
                    "geometry": facility.geometry,
                }
            )
        return frame(rows)
    metro = data.get("metro")
    buses = data.get("bus_stops")
    if task == "01":
        rows = []
        for _, row in data["district"].iterrows():
            points = [r for _, r in buses.iterrows() if row.geometry.covers(r.geometry)]
            rows.append(
                {
                    "source_id": row.source_id,
                    "metro_records": sum(row.geometry.covers(g) for g in metro.geometry),
                    "bus_records": len(points),
                    "bus_unique_xy": len({r.xy_id for r in points}),
                    "geometry": row.geometry,
                }
            )
        return frame(rows)
    if task == "02":
        rows = []
        for _, station in metro.iterrows():
            distances = np.array([station.geometry.distance(g) for g in buses.geometry])
            chosen = buses.loc[distances <= 500]
            nearest = sorted(zip(distances, buses.source_id))[0]
            rows.append(
                {
                    "source_id": station.source_id,
                    "bus500_records": len(chosen),
                    "bus500_unique_xy": chosen.xy_id.nunique(),
                    "nearest_bus_id": nearest[1],
                    "nearest_bus_m": nearest[0],
                    "geometry": station.geometry,
                }
            )
        return frame(rows)
    if task == "03":
        boundary = union(data["district"].geometry)
        zones = [g.buffer(1000, quad_segs=16).intersection(boundary) for g in metro.geometry]
        return frame(
            [
                {
                    "source_id": identifier,
                    "total_m2": g.area,
                    "overlap_m2": g.intersection(union(zones[:i] + zones[i + 1 :])).area,
                    "exclusive_m2": g.difference(union(zones[:i] + zones[i + 1 :])).area,
                    "geometry": g,
                }
                for i, (identifier, g) in enumerate(zip(metro.source_id, zones))
            ]
        )
    if task == "04":
        district = union(data["district"].geometry)
        bus = union(g.buffer(300, quad_segs=16) for g in buses.geometry).intersection(district)
        rail = union(g.buffer(800, quad_segs=16) for g in metro.geometry).intersection(district)
        groups = {
            "bus_only": bus.difference(rail),
            "metro_only": rail.difference(bus),
            "both": bus.intersection(rail),
            "neither": district.difference(bus.union(rail)),
        }
        return frame(
            [
                {
                    "category": key,
                    "area_m2": g.area,
                    "district_ratio": g.area / district.area,
                    "geometry": g,
                }
                for key, g in groups.items()
            ]
        )
    if task == "05":
        boundary = union(data["district"].geometry)
        rows = []
        for _, route in data["bus_routes"].iterrows():
            g = union(
                p
                for p in parts(route.geometry.intersection(boundary))
                if p.geom_type == "LineString"
            )
            if g.length:
                rows.append(
                    {
                        "source_id": route.source_id,
                        "inside_length_m": g.length,
                        "near_metro_count": sum(
                            g.distance(point) <= 100 for point in metro.geometry
                        ),
                        "geometry": g,
                    }
                )
        return frame(rows)
    if task == "06":
        rows = []
        for _, origin in metro.iterrows():
            ordered = sorted(
                (origin.geometry.distance(r.geometry), r.source_id, r.geometry)
                for _, r in metro.iterrows()
                if r.source_id != origin.source_id
            )
            for rank, (distance, identifier, geom) in enumerate(ordered[:3], 1):
                rows.append(
                    {
                        "from_id": origin.source_id,
                        "to_id": identifier,
                        "rank": rank,
                        "distance_m": distance,
                        "geometry": LineString([origin.geometry, geom]),
                    }
                )
        return frame(rows)
    earlier, previous, seen, rows = GeometryCollection(), GeometryCollection(), set(), []
    for minutes in (15, 30, 45):
        geom = union(data[f"reach{minutes}"].geometry)
        record = {"minutes": minutes, "geometry": geom}
        if task == "07":
            record.update(
                area_m2=geom.area,
                new_vs_earlier_m2=geom.difference(earlier).area,
                lost_vs_previous_m2=previous.difference(geom).area,
            )
        else:
            selected = [r for _, r in buses.iterrows() if geom.covers(r.geometry)]
            unique = {r.xy_id for r in selected}
            record.update(
                bus_records=len(selected),
                bus_unique_xy=len(unique),
                new_unique_xy=len(unique - seen),
            )
            seen |= unique
        rows.append(record)
        earlier = earlier.union(geom)
        previous = geom
    return frame(rows)


def load_raster(path):
    with rasterio.open(path) as ds:
        return (
            ds.read(masked=True).astype(float).filled(np.nan),
            ds.transform,
            ds.crs,
            list(ds.descriptions),
        )


def index(paths, date, water=False):
    z, transform, crs, bands = load_raster(paths[f"img_{date}"])
    a, b = (z[bands.index(n)] for n in (("B3", "B8") if water else ("B8", "B4")))
    den = a + b
    output = np.full(a.shape, np.nan)
    valid = np.isfinite(a) & np.isfinite(b) & (np.abs(den) > 1e-6)
    output[valid] = (a[valid] - b[valid]) / den[valid]
    output[~np.isfinite(output)] = np.nan
    return output, transform, crs


def centers(geom, transform, shape):
    # Full-grid direct point predicate, independent of the SDK bounding-window kernel.
    r, c = np.indices(shape)
    x, y = transform * (c + 0.5, r + 0.5)
    return intersects_xy(geom, x, y)


def stats(array, selected=None):
    values = array[np.isfinite(array) & (True if selected is None else selected)]
    return int(values.size), float(values.mean()) if values.size else None


def polygons(codes, transform, values=None):
    groups = {}
    valid = np.isfinite(codes)
    data = np.where(valid, codes, 0).astype("int32")
    for geom, code in shapes(data, mask=valid, transform=transform, connectivity=4):
        groups.setdefault(int(code), []).append(shape(geom))
    return {key: union(geoms) for key, geoms in groups.items()}


def horn_reference(z):
    # Convolution with independent x/y Horn kernels; absent edges stay invalid.
    gx = np.zeros((z.shape[0] - 2, z.shape[1] - 2))
    gy = gx.copy()
    xweights = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
    yweights = [[1, 2, 1], [0, 0, 0], [-1, -2, -1]]
    valid = np.ones(gx.shape, dtype=bool)
    for row in range(3):
        for col in range(3):
            window = z[row : row + gx.shape[0], col : col + gx.shape[1]]
            valid &= np.isfinite(window)
            gx += np.nan_to_num(window) * xweights[row][col] / 240
            gy += np.nan_to_num(window) * yweights[row][col] / 240
    out = np.full(z.shape, np.nan)
    out[1:-1, 1:-1] = np.where(valid, np.rad2deg(np.arctan(np.sqrt(gx * gx + gy * gy))), np.nan)
    return out


def focal_reference(z):
    h, w = z.shape
    inner_shape = (h - 10, w - 10)
    low, high, total = (
        np.full(inner_shape, np.inf),
        np.full(inner_shape, -np.inf),
        np.zeros(inner_shape),
    )
    valid = np.ones(inner_shape, dtype=bool)
    for r in range(11):
        for c in range(11):
            neighbor = z[r : r + h - 10, c : c + w - 10]
            valid &= np.isfinite(neighbor)
            low = np.minimum(low, neighbor)
            high = np.maximum(high, neighbor)
            total += neighbor
    out = np.full((2, h, w), np.nan)
    out[0, 5:-5, 5:-5] = np.where(valid, high - low, np.nan)
    out[1, 5:-5, 5:-5] = np.where(valid, z[5:-5, 5:-5] - total / 121, np.nan)
    return out


def _directed_clip(source, boundary):
    """Intersect original segments in traversal order and reconnect consecutive segments."""
    runs, current = [], []
    if not source.intersects(boundary):
        return runs
    for line in parts(source):
        coords = list(line.coords)
        for a, b in zip(coords, coords[1:]):
            segment = LineString([a, b])
            if segment.length == 0:
                continue
            cuts = []
            for cut in parts(segment.intersection(boundary)):
                if cut.geom_type != "LineString" or cut.length == 0:
                    continue
                cc = list(cut.coords)
                if segment.project(Point(cc[0])) > segment.project(Point(cc[-1])):
                    cc.reverse()
                cuts.append((segment.project(Point(cc[0])), cc))
            for _, cc in sorted(cuts):
                if current and Point(current[-1]).distance(Point(cc[0])) <= 1e-7:
                    current.extend(cc[1:])
                else:
                    if current:
                        runs.append(LineString(current))
                    current = cc
            if not cuts and current:
                runs.append(LineString(current))
                current = []
        if current:
            runs.append(LineString(current))
            current = []
    return sorted(runs, key=lambda g: (tuple(g.coords[0]), tuple(g.coords[-1])))


def raster_reference(task, paths, data):
    if task == "37":
        results = {}
        for alias, region in (("nj", "jiangning"), ("hs", "huangshan")):
            z, transform, crs, _ = load_raster(paths[f"dsm_{alias}"])
            results[region] = (
                focal_reference(z[0]),
                transform,
                crs,
                ["relief_11", "local_deviation_11"],
            )
        return results
    if task == "38":
        rows = []
        for alias, region in (("nj", "jiangning"), ("hs", "huangshan")):
            z, _, _, _ = load_raster(paths[f"dsm_{alias}"])
            v = z[0][np.isfinite(z[0])]
            slope = horn_reference(z[0])
            sv = slope[np.isfinite(slope)]
            cuts = np.histogram(sv, bins=[0, 5, 15, 30, 90])[0]
            row = {
                "region": region,
                "n_elevation": len(v),
                "elev_mean": float(v.mean()),
                "elev_p5": float(np.percentile(v, 5, method="linear")),
                "elev_p50": float(np.percentile(v, 50, method="linear")),
                "elev_p95": float(np.percentile(v, 95, method="linear")),
                "n_slope": len(sv),
                "slope_mean": float(sv.mean()),
            }
            row.update(
                {f"slope_ratio_{i}": float(count / len(sv)) for i, count in enumerate(cuts, 1)}
            )
            rows.append(row)
        return rows
    if task == "39":
        z, transform, _, _ = load_raster(paths["dsm_nj"])
        boundary = union(data["aoi_nj"].geometry)
        rows = []
        for _, route in data["bus_routes"].iterrows():
            for part_id, line in enumerate(_directed_clip(route.geometry, boundary)):
                samples = list(np.arange(0, line.length, 30))
                if not samples or abs(samples[-1] - line.length) > 1e-9:
                    samples.append(line.length)
                else:
                    samples[-1] = line.length
                previous = None
                for chainage in samples:
                    pt = line.interpolate(chainage)
                    r, c = rasterio.transform.rowcol(transform, pt.x, pt.y)
                    height = (
                        float(z[0, r, c])
                        if 0 <= r < z.shape[1] and 0 <= c < z.shape[2] and np.isfinite(z[0, r, c])
                        else None
                    )
                    rows.append(
                        {
                            "source_id": route.source_id,
                            "part_id": part_id,
                            "chainage_m": float(chainage),
                            "height_m": height,
                            "delta_height_m": None
                            if previous is None or height is None
                            else height - previous,
                            "geometry": pt,
                        }
                    )
                    previous = height
        return frame(rows)
    a, transform, _ = index(paths, "may", task in ("33", "34"))
    if task == "33":
        active = np.isfinite(a) & (a > 0.1)
        labels, patch, rows = np.zeros(a.shape, dtype="int32"), 0, []
        for start in np.flatnonzero(active):
            r, c = divmod(int(start), a.shape[1])
            if labels[r, c]:
                continue
            patch += 1
            queue, cells = deque([(r, c)]), []
            labels[r, c] = patch
            while queue:
                rr, cc = queue.popleft()
                cells.append((rr, cc))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = rr + dr, cc + dc
                    if (
                        0 <= nr < a.shape[0]
                        and 0 <= nc < a.shape[1]
                        and active[nr, nc]
                        and labels[nr, nc] == 0
                    ):
                        labels[nr, nc] = patch
                        queue.append((nr, nc))
            if len(cells) < 5:
                continue
            geom = union(
                shape(g)
                for g, _ in shapes(
                    (labels == patch).astype("uint8"),
                    mask=labels == patch,
                    transform=transform,
                    connectivity=4,
                )
            )
            rows.append(
                {
                    "patch_id": len(rows) + 1,
                    "pixel_count": len(cells),
                    "area_m2": len(cells) * 100,
                    "mean_ndwi": float(np.mean([a[rr, cc] for rr, cc in cells])),
                    "geometry": geom,
                }
            )
        return frame(rows)
    b, _, _ = index(paths, "nov", task == "34")
    valid = np.isfinite(a) & np.isfinite(b)
    pa, pb = np.where(valid, a, np.nan), np.where(valid, b, np.nan)
    if task == "34":
        codes = np.where(valid, (a > 0.1).astype(int) + 2 * (b > 0.1).astype(int), np.nan)
        groups = polygons(codes, transform)
        return frame(
            [
                {
                    "category": label,
                    "pixel_count": int(np.sum(codes == code)),
                    "area_m2": int(np.sum(codes == code)) * 100,
                    "geometry": groups.get(code, GeometryCollection()),
                }
                for code, label in ((2, "gain"), (1, "loss"), (3, "persistent"))
            ]
        )
    if task == "35":
        rows = []
        xmin, ymin, xmax, ymax = data["aoi_nj"].total_bounds
        dx, dy = (xmax - xmin) / 3, (ymax - ymin) / 3
        masks = [load_raster(paths[k])[0][0] for k in ("mask_may", "mask_nov", "mask_pair")]
        for r in range(3):
            for c in range(3):
                rr, cc = slice(r * 340, (r + 1) * 340), slice(c * 340, (c + 1) * 340)
                x0, y0 = xmin + c * dx, ymax - r * dy
                x1, y1 = xmin + (c + 1) * dx, ymax - (r + 1) * dy
                aa, bb, ap, bp = a[rr, cc], b[rr, cc], pa[rr, cc], pb[rr, cc]
                row = {
                    "grid_id": r * 3 + c + 1,
                    "n_total": 340**2,
                    "may_valid_ratio": float(masks[0][rr, cc].mean()),
                    "nov_valid_ratio": float(masks[1][rr, cc].mean()),
                    "pair_valid_ratio": float(masks[2][rr, cc].mean()),
                    "may_own_mean": stats(aa)[1],
                    "nov_own_mean": stats(bb)[1],
                    "may_pair_mean": stats(ap)[1],
                    "nov_pair_mean": stats(bp)[1],
                    "own_difference": stats(bb)[1] - stats(aa)[1],
                    "paired_difference": stats(bp)[1] - stats(ap)[1],
                    "n_index_pair": stats(ap)[0],
                    "geometry": box(x0, y1, x1, y0),
                }
                rows.append(row)
        return frame(rows)
    if task == "36":
        boundary = union(data["aoi_nj"].geometry)
        rows = []
        for _, route in data["bus_routes"].iterrows():
            g = union(
                part
                for part in parts(route.geometry.intersection(boundary))
                if part.geom_type == "LineString"
            )
            if not g.length:
                continue
            corridor = g.buffer(50, quad_segs=16).intersection(boundary)
            chosen = centers(corridor, transform, a.shape)
            rows.append(
                {
                    "source_id": route.source_id,
                    "inside_length_m": g.length,
                    "corridor_m2": corridor.area,
                    "n_pair": stats(pa, chosen)[0],
                    "may_mean": stats(pa, chosen)[1],
                    "nov_mean": stats(pb, chosen)[1],
                    "delta_mean": stats(pb - pa, chosen)[1],
                    "geometry": g,
                }
            )
        return frame(rows)
    z, dt, _, _ = load_raster(paths["dsm_nj"])
    codes = np.where(np.isfinite(z[0]), np.digitize(z[0], [50, 100, 150]) + 1, np.nan)
    ap, bp = np.full(z.shape[1:], np.nan), np.full(z.shape[1:], np.nan)
    for r in range(z.shape[1]):
        for c in range(z.shape[2]):
            rr, cc = slice(r * 3, r * 3 + 3), slice(c * 3, c * 3 + 3)
            selected = valid[rr, cc]
            if selected.sum() >= 5:
                ap[r, c], bp[r, c] = a[rr, cc][selected].mean(), b[rr, cc][selected].mean()
    groups = polygons(codes, dt)
    return frame(
        [
            {
                "elev_band": code,
                "n_dsm": int(np.sum(codes == code)),
                "n_pair30": stats(ap, codes == code)[0],
                "may_ndvi_mean": stats(ap, codes == code)[1],
                "nov_ndvi_mean": stats(bp, codes == code)[1],
                "delta_ndvi_mean": stats(bp - ap, codes == code)[1],
                "geometry": groups.get(code, GeometryCollection()),
            }
            for code in range(1, 5)
        ]
    )


def reference(task, paths, output):
    output.mkdir(parents=True)
    data = read_vectors(paths)
    result = (
        vector_reference(task, data)
        if int(task) <= 12
        else raster_reference(task, paths, data)
    )
    if isinstance(result, gpd.GeoDataFrame):
        path = output / "result.gpkg"
        result.to_file(path, layer="result", driver="GPKG", index=False)
    elif isinstance(result, dict):
        path = output / "result.json"
        manifest = {}
        for name, (array, transform, crs, bands) in result.items():
            target = output / f"{name}.tif"
            with rasterio.open(
                target,
                "w",
                driver="GTiff",
                height=array.shape[1],
                width=array.shape[2],
                count=array.shape[0],
                dtype="float64",
                crs=crs,
                transform=transform,
                nodata=float("nan"),
            ) as ds:
                ds.write(array)
                ds.descriptions = tuple(bands)
            manifest[name] = target.name
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    else:
        path = output / "result.json"
        path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
    return path
