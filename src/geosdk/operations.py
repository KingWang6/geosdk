"""Runtime implementations of reusable operations; no task-specific branches or CRS policy."""

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import shapes
from shapely import buffer, intersects_xy, prepare, union_all
from shapely.geometry import shape

from .values import RasterValue


def raster_like(image, data, bands=None):
    return RasterValue(np.ma.masked_invalid(data), image.transform, image.crs, bands or image.bands)


def horn(image, band, metric, z_factor):
    z = image.data[image.bands.index(band)].filled(np.nan) * z_factor
    a, b, c = z[:-2, :-2], z[:-2, 1:-1], z[:-2, 2:]
    d, e, f = z[1:-1, :-2], z[1:-1, 1:-1], z[1:-1, 2:]
    g, h, i = z[2:, :-2], z[2:, 1:-1], z[2:, 2:]
    dc = (c + 2 * f + i - a - 2 * d - g) / 8
    dr = (g + 2 * h + i - a - 2 * b - c) / 8
    t = image.transform
    determinant = t.a * t.e - t.b * t.d
    gx, gy = (t.e * dc - t.d * dr) / determinant, (-t.b * dc + t.a * dr) / determinant
    valid = np.logical_and.reduce([np.isfinite(v) for v in (a, b, c, d, e, f, g, h, i)])
    if metric == "slope":
        inner = np.degrees(np.arctan(np.hypot(gx, gy)))
    else:
        inner = (np.degrees(np.arctan2(-gx, -gy)) + 360) % 360
        inner[(gx == 0) & (gy == 0)] = 0
    result = np.full(z.shape, np.nan)
    result[1:-1, 1:-1] = np.where(valid, inner, np.nan)
    return raster_like(image, result[np.newaxis], [metric])


def center_membership(image, geometry):
    """Exact covered pixel centers, including boundaries, in the supplied coordinate space."""
    height, width = image.data.shape[1:]
    inside = np.zeros((height, width), dtype=bool)
    if geometry is None or geometry.is_empty:
        return inside
    xmin, ymin, xmax, ymax = geometry.bounds
    inverse = ~image.transform
    corners = np.array(
        [
            (inverse.a * x + inverse.b * y + inverse.c, inverse.d * x + inverse.e * y + inverse.f)
            for x in (xmin, xmax)
            for y in (ymin, ymax)
        ]
    )
    lo = np.maximum(np.floor(corners.min(axis=0)).astype(int) - 1, 0)
    hi = np.minimum(np.ceil(corners.max(axis=0)).astype(int) + 1, [width, height])
    c0, r0 = lo
    c1, r1 = hi
    if c1 <= c0 or r1 <= r0:
        return inside
    rows, cols = np.mgrid[r0:r1, c0:c1]
    t = image.transform
    x = t.a * (cols + 0.5) + t.b * (rows + 0.5) + t.c
    y = t.d * (cols + 0.5) + t.e * (rows + 0.5) + t.f
    prepare(geometry)
    inside[r0:r1, c0:c1] = intersects_xy(geometry, x, y)
    return inside


def zonal_centers(image, zones, params):
    band = image.data[image.bands.index(params["band"])]
    result = zones.copy()
    stats = {s: [] for s in params["statistics"]}
    seen = {}
    for _, row in zones.iterrows():
        inside = center_membership(image, row.geometry)
        if params["exclusive_by"] is not None:
            key = row[params["exclusive_by"]]
            key = None if pd.isna(key) else key
            previous = seen.setdefault(key, np.zeros(band.shape, dtype=bool))
            chosen = inside & ~previous
            previous |= inside
            inside = chosen
        values = band.data[inside & ~np.ma.getmaskarray(band)]
        for s in stats:
            if s == "count":
                number = int(values.size)
            elif not values.size:
                number = None
            else:
                number = float(
                    {"mean": np.mean, "min": np.min, "max": np.max, "sum": np.sum}[s](values)
                )
            stats[s].append(number)
    for s, values in stats.items():
        result[f"{params['prefix']}_{s}"] = values
    return result


def polygonize(image, params, values=None):
    labels = image.data[image.bands.index(params["band"])]
    valid = ~np.ma.getmaskarray(labels)
    observed = labels.data[valid]
    if np.any(observed != np.floor(observed)) or np.any(np.abs(observed) > 2**31 - 1):
        raise ValueError("polygonize requires int32-valued labels")
    codes = labels.filled(0).astype("int32")
    grouped = {}
    for geom, code in shapes(codes, mask=valid, connectivity=4, transform=image.transform):
        grouped.setdefault(int(code), []).append(shape(geom))
    records = []
    cell_area = abs(image.transform.a * image.transform.e - image.transform.b * image.transform.d)
    for code, geometries in sorted(grouped.items()):
        selected = valid & (codes == code)
        count = int(selected.sum())
        record = {
            params["code_field"]: code,
            "pixel_count": count,
            params["area_field"]: count * cell_area,
            "geometry": union_all(geometries),
        }
        if values is not None:
            v = values.data[0]
            sample = v.data[selected & ~np.ma.getmaskarray(v)]
            record[params["mean_field"]] = float(sample.mean()) if sample.size else None
        records.append(record)
    columns = [params["code_field"], "pixel_count", params["area_field"]]
    if values is not None:
        columns.append(params["mean_field"])
    return gpd.GeoDataFrame(
        records, columns=columns + ["geometry"], geometry="geometry", crs=image.crs
    )


def execute_extension(name, inputs, p):
    image = inputs.get("image")
    collection = inputs.get("collection")
    if name == "raster.abs":
        return raster_like(image, np.ma.abs(image.data))
    if name == "raster.compare":
        other = inputs["other"].data if "other" in inputs else p["scalar"]
        fn = {
            "lt": np.ma.less,
            "le": np.ma.less_equal,
            "eq": np.ma.equal,
            "ne": np.ma.not_equal,
            "ge": np.ma.greater_equal,
            "gt": np.ma.greater,
        }[p["predicate"]]
        return raster_like(image, fn(image.data, other).astype("float64"))
    if name in ("raster.mask", "raster.where"):
        condition = inputs["condition"].data
        masked = np.ma.getmaskarray(image.data) | np.ma.getmaskarray(condition)
        if name == "raster.mask":
            masked = masked | (condition.data == 0)
            data = image.data.data
        else:
            data = np.where(condition.data != 0, p["value"], image.data.data)
        return raster_like(image, np.ma.array(data, mask=masked))
    if name == "raster.reclassify":
        data = np.array(p["values"])[np.searchsorted(p["breaks"], image.data.data, side="right")]
        return raster_like(image, np.ma.array(data, mask=np.ma.getmaskarray(image.data)))
    if name == "raster.terrain":
        return horn(image, p["band"], p["metric"], p["z_factor"])
    if name == "raster.polygonize":
        return polygonize(image, p, inputs.get("values"))
    if name == "statistics.zonal_centers":
        return zonal_centers(image, inputs["zones"], p)
    if name == "vector.spatial_filter":
        boundary = inputs["zones"].geometry.union_all()
        selected = getattr(collection.geometry, p["predicate"])(boundary)
        return collection.loc[selected].copy()
    if name == "vector.clip":
        result = collection.copy()
        result.geometry = result.geometry.intersection(inputs["zones"].geometry.union_all())
        return result
    if name == "vector.rings":
        reserved = {"ring_id", "inner_distance", "outer_distance"}
        if reserved.intersection(collection.columns):
            raise ValueError("ring output property already exists")
        records = []
        for _, row in collection.iterrows():
            previous, inner = None, 0.0
            for index, radius in enumerate(p["radii"], 1):
                outer = buffer(row.geometry, radius, quad_segs=16)
                geom = outer if previous is None else outer.difference(previous)
                props = row.drop(collection.geometry.name).to_dict()
                records.append(
                    dict(
                        props,
                        ring_id=index,
                        inner_distance=inner,
                        outer_distance=radius,
                        geometry=geom,
                    )
                )
                previous, inner = outer, radius
        props = [n for n in collection.columns if n != collection.geometry.name]
        return gpd.GeoDataFrame(
            records,
            columns=props + ["ring_id", "inner_distance", "outer_distance", "geometry"],
            geometry="geometry",
            crs=collection.crs,
        )
    if name == "vector.rename_properties":
        if not set(p["old"]) <= set(collection.columns) - {collection.geometry.name}:
            raise ValueError("rename requires existing property fields")
        columns = [dict(zip(p["old"], p["new"])).get(n, n) for n in collection.columns]
        if len(set(columns)) != len(columns) or collection.geometry.name in p["new"]:
            raise ValueError("rename would duplicate a column or overwrite geometry")
        return collection.rename(columns=dict(zip(p["old"], p["new"])))
    return NotImplemented
