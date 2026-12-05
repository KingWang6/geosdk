"""Reusable vector, raster and table kernels. Task programs compose these kernels."""

import geopandas as gpd
import numpy as np
import pandas as pd
from affine import Affine
from rasterio.features import rasterize, shapes
from shapely import shortest_line, union_all
from shapely.geometry import GeometryCollection, LineString, Point, box, shape
from shapely.ops import substring

from .values import RasterValue


def _write_field(frame, field, values):
    if isinstance(frame, gpd.GeoDataFrame) and field == frame.geometry.name:
        raise ValueError("Cannot overwrite geometry with a property")
    if not field.strip():
        raise ValueError("Property names must be nonempty")
    result = frame.copy()
    result[field] = values
    return result


def _parts(geometry, dimension=None):
    if geometry is None or geometry.is_empty:
        return []
    if hasattr(geometry, "geoms"):
        return [part for g in geometry.geoms for part in _parts(g, dimension)]
    if (
        dimension is None
        or geometry.geom_type
        == {"point": "Point", "line": "LineString", "polygon": "Polygon"}[dimension]
    ):
        return [geometry]
    return []


def _same_grid(a, b):
    if (a.data.shape[1:], a.transform, a.crs) != (b.data.shape[1:], b.transform, b.crs):
        raise ValueError("This operation requires identical raster grids; explicitly align inputs")


def _raster(image, data, bands=None, transform=None):
    return RasterValue(
        np.ma.masked_invalid(data), transform or image.transform, image.crs, bands or image.bands
    )


def _properties(name, frame, inputs, p):
    if name == "set_property":
        return _write_field(frame, p["field"], p["value"])
    if name == "calculate":
        operands = [frame[p[k]] if isinstance(p[k], str) else p[k] for k in ("left", "right")]
        with np.errstate(all="ignore"):
            val = {
                "add": np.add,
                "subtract": np.subtract,
                "multiply": np.multiply,
                "divide": np.divide,
            }[p["operation"]](*operands)
        val = np.where(np.isfinite(np.asarray(val, dtype=float)), val, np.nan)
        if val.ndim == 0:
            val = val.item()
        return _write_field(frame, p["field"], val)
    if name == "filter":
        column = frame[p["field"]]
        mask = getattr(column, p["predicate"])(p["value"]) & column.notna()
        return frame.loc[mask].reset_index(drop=True)
    if name == "row_id":
        if p["field"] in frame:
            raise ValueError("ID field already exists")
        return _write_field(frame, p["field"], np.arange(p["start"], p["start"] + len(frame)))
    if name == "concat":
        other = inputs["other"]
        if isinstance(frame, gpd.GeoDataFrame):
            # Explicit operation constraint, not a CRS suitability preflight.
            if frame.crs != other.crs:
                raise ValueError("concat requires matching CRS")
            return gpd.GeoDataFrame(
                pd.concat([frame, other], ignore_index=True),
                geometry=frame.geometry.name,
                crs=frame.crs,
            )
        return pd.concat([frame, other], ignore_index=True)
    if name == "join":
        other = inputs["other"]
        if set(p["fields"]) & set(frame.columns):
            raise ValueError("Join fields would overwrite left columns")
        if isinstance(other, gpd.GeoDataFrame) and other.geometry.name in p["fields"]:
            raise ValueError("Property join cannot copy right geometry")
        right = pd.DataFrame(other[list(dict.fromkeys(p["on"] + p["fields"]))])
        if not p["on"]:
            if len(right) != 1:
                raise ValueError("Broadcast join requires exactly one right row")
            result = frame.copy()
            for field in p["fields"]:
                result = _write_field(result, field, right.iloc[0][field])
            return result
        return frame.merge(right, on=p["on"], how="left", sort=False, validate="many_to_one")
    if name == "lag_difference":
        result = frame.sort_values(p["by"] + [p["order"]], kind="stable").reset_index(drop=True)
        if result.duplicated(p["by"] + [p["order"]]).any():
            raise ValueError("Group/order keys must be unique for lag_difference")
        val = result.groupby(p["by"], sort=False, dropna=False)[p["field"]].diff()
        return _write_field(result, p["output"], val)
    return NotImplemented


def _vector(name, frame, inputs, p):
    if name == "dissolve":
        if not p["by"]:
            return gpd.GeoDataFrame(geometry=[frame.geometry.union_all()], crs=frame.crs)
        rows = []
        for key, group in frame.groupby(p["by"], sort=False, dropna=False):
            if not isinstance(key, tuple):
                key = (key,)
            rows.append({**dict(zip(p["by"], key)), "geometry": group.geometry.union_all()})
        return gpd.GeoDataFrame(
            rows, columns=p["by"] + ["geometry"], geometry="geometry", crs=frame.crs
        )
    if name == "difference":
        result = frame.copy()
        result.geometry = result.geometry.difference(inputs["zones"].geometry.union_all())
        return result
    if name == "measure":
        return _write_field(frame, p["field"], getattr(frame.geometry, p["metric"]))
    if name == "explode":
        return (
            frame.explode(index_parts=False)
            .loc[lambda f: ~f.geometry.is_empty & f.geometry.notna()]
            .reset_index(drop=True)
        )
    if name == "sort_geometry":
        indexes = sorted(
            range(len(frame)),
            key=lambda i: (
                frame.geometry.iloc[i].is_empty,
                *frame.geometry.iloc[i].bounds,
                frame.geometry.iloc[i].normalize().wkb,
            ),
        )
        return frame.iloc[indexes].reset_index(drop=True)
    if name == "geometry_parts":
        result = frame.copy()
        result.geometry = [union_all(_parts(g, p["dimension"])) for g in frame.geometry]
        return result
    if name == "spatial_count":
        points = inputs["points"]
        counts = []
        for geometry in frame.geometry:
            if geometry is None or geometry.is_empty:
                indexes = np.array([], dtype=int)
            elif p["distance"] is None:
                indexes = points.sindex.query(geometry, predicate="intersects")
            else:
                indexes = points.sindex.query(geometry, predicate="dwithin", distance=p["distance"])
            selected = points.iloc[indexes]
            counts.append(
                len(selected)
                if p["unique_by"] is None
                else selected[p["unique_by"]].nunique(dropna=True)
            )
        return _write_field(frame, p["field"], counts)
    if name == "overlap_area":
        other = inputs["other"]
        areas = []
        for _, row in frame.iterrows():
            selected = (
                other
                if p["exclude_matching"] is None
                else other.loc[other[p["exclude_matching"]] != row[p["exclude_matching"]]]
            )
            areas.append(row.geometry.intersection(selected.geometry.union_all()).area)
        return _write_field(frame, p["field"], areas)
    if name == "nearest":
        other = inputs["other"]
        if other[p["id_field"]].isna().any() or other[p["id_field"]].duplicated().any():
            raise ValueError("Nearest candidate identifiers must be unique and non-null")
        fields = [p["prefix"] + suffix for suffix in ("_id", "_distance", "_rank")]
        if set(fields) & set(frame.columns):
            raise ValueError("Nearest fields already exist")
        rows = []
        for _, row in frame.iterrows():
            candidates = other
            if p["exclude_self"]:
                candidates = candidates.loc[candidates[p["id_field"]] != row[p["id_field"]]]
            distances = candidates.geometry.distance(row.geometry)
            order = (
                pd.DataFrame({"distance": distances, "id": candidates[p["id_field"]]})
                .dropna()
                .sort_values(["distance", "id"], kind="stable")
                .head(p["k"])
            )
            if order.empty:
                rows.append({**row.to_dict(), **dict.fromkeys(fields)})
            for rank, (index, match) in enumerate(order.iterrows(), 1):
                record = {
                    **row.to_dict(),
                    fields[0]: candidates.loc[index, p["id_field"]],
                    fields[1]: match["distance"],
                    fields[2]: rank,
                }
                if p["connections"]:
                    record[frame.geometry.name] = shortest_line(
                        row.geometry, candidates.loc[index].geometry
                    )
                rows.append(record)
        return gpd.GeoDataFrame(
            rows, columns=list(frame.columns) + fields, geometry=frame.geometry.name, crs=frame.crs
        )
    if name == "grid":
        xmin, ymin, xmax, ymax = frame.total_bounds
        dx, dy = (xmax - xmin) / p["columns"], (ymax - ymin) / p["rows"]
        cells = [
            box(xmin + c * dx, ymax - (r + 1) * dy, xmin + (c + 1) * dx, ymax - r * dy)
            for r in range(p["rows"])
            for c in range(p["columns"])
        ]
        return gpd.GeoDataFrame(
            {p["field"]: np.arange(1, len(cells) + 1)}, geometry=cells, crs=frame.crs
        )
    if name == "complete":
        if frame[p["field"]].duplicated().any() or not frame[p["field"]].isin(p["values"]).all():
            raise ValueError("Complete requires unique keys from specified values")
        if len(set(p["values"])) != len(p["values"]):
            raise ValueError("Complete category values must be unique")
        indexed = frame.set_index(p["field"]).reindex(p["values"]).reset_index()
        indexed.geometry = indexed.geometry.fillna(GeometryCollection())
        for col in p["zero_fields"]:
            indexed[col] = indexed[col].fillna(0)
        return gpd.GeoDataFrame(indexed, geometry=frame.geometry.name, crs=frame.crs)
    if name == "sample_lines":
        return _sample_lines(frame, inputs["zones"], p)
    return NotImplemented


def _sample_lines(frame, zones, p):
    identifier = p["id_field"]
    if frame[identifier].duplicated().any():
        raise ValueError("Original source identifiers must be unique")
    boundary = zones.geometry.union_all()
    rows = []
    for _, row in frame.iterrows():
        original = row.geometry
        if not original.intersects(boundary):
            continue
        oriented = []
        for original_part_id, original_part in enumerate(_parts(original, "line")):
            intervals, offset = [], 0.0
            coordinates = list(original_part.coords)
            for a, b in zip(coordinates, coordinates[1:]):
                segment = LineString([a, b])
                if segment.length == 0:
                    continue
                for cut in _parts(segment.intersection(boundary), "line"):
                    first, last = (
                        segment.project(Point(cut.coords[0])),
                        segment.project(Point(cut.coords[-1])),
                    )
                    lo, hi = offset + min(first, last), offset + max(first, last)
                    if hi > lo:
                        intervals.append((lo, hi))
                offset += segment.length
            merged = []
            for lo, hi in sorted(intervals):
                if merged and lo <= merged[-1][1] + 1e-8:
                    merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
                else:
                    merged.append((lo, hi))
            for lo, hi in merged:
                part = substring(original_part, lo, hi)
                if part.length:
                    oriented.append((part, original_part_id, lo))
        oriented.sort(
            key=lambda item: (tuple(item[0].coords[0]), tuple(item[0].coords[-1]), item[1], item[2])
        )
        for part_id, (part, _, _) in enumerate(oriented):
            distances = np.arange(0.0, part.length, p["distance"]).tolist()
            if not distances or not np.isclose(distances[-1], part.length, atol=1e-9, rtol=0):
                distances.append(part.length)
            else:
                distances[-1] = part.length
            for distance in distances:
                rows.append(
                    {
                        identifier: row[identifier],
                        "part_id": part_id,
                        "chainage_m": float(distance),
                        "geometry": part.interpolate(distance),
                    }
                )
    return gpd.GeoDataFrame(
        rows,
        columns=[identifier, "part_id", "chainage_m", "geometry"],
        geometry="geometry",
        crs=frame.crs,
    )


def _raster_operation(name, image, inputs, p):
    if name == "stack":
        other = inputs["other"]
        _same_grid(image, other)
        bands = image.bands + other.bands
        if len(set(bands)) != len(bands):
            raise ValueError("Stack requires unique band names")
        return _raster(image, np.ma.concatenate([image.data, other.data]), bands)
    if name == "focal":
        z = image.data.filled(np.nan)
        size = p["size"]
        out = np.full(z.shape, np.nan)
        if min(z.shape[1:]) >= size:
            windows = np.lib.stride_tricks.sliding_window_view(z, (size, size), axis=(1, 2))
            inner = getattr(np, p["statistic"])(windows, axis=(-1, -2))
            edge = size // 2
            out[:, edge : z.shape[1] - edge, edge : z.shape[2] - edge] = inner
        return _raster(image, out)
    if name == "aggregate":
        n, h, w = image.data.shape
        f = p["factor"]
        if h % f or w % f:
            raise ValueError("Block aggregate requires dimensions divisible by factor")
        blocks = image.data.reshape(n, h // f, f, w // f, f)
        count = (~np.ma.getmaskarray(blocks)).sum(axis=(2, 4))
        data = blocks.mean(axis=(2, 4))
        return _raster(
            image,
            np.ma.array(data.data, mask=(count < p["min_valid"])),
            transform=image.transform @ Affine.scale(f),
        )
    if name == "statistics":
        values = image.data[image.bands.index(p["band"])].compressed()
        record = {}
        for stat in p["statistics"]:
            if stat == "count":
                val = int(values.size)
            elif not values.size:
                val = None
            elif stat == "mean":
                val = float(values.mean())
            else:
                val = float(np.quantile(values, int(stat[1:]) / 100, method="linear"))
            record[p["prefix"] + "_" + stat] = val
        return pd.DataFrame([record])
    if name == "sample":
        frame = inputs["points"]
        band = image.data[image.bands.index(p["band"])]
        inverse = ~image.transform
        values = []
        for point in frame.geometry:
            if point is None or point.is_empty:
                values.append(None)
                continue
            c, r = inverse * (point.x, point.y)
            c, r = int(np.floor(c)), int(np.floor(r))
            values.append(
                float(band[r, c])
                if 0 <= r < band.shape[0]
                and 0 <= c < band.shape[1]
                and not np.ma.is_masked(band[r, c])
                else None
            )
        return _write_field(frame, p["field"], values)
    if name == "components":
        band = image.data[image.bands.index(p["band"])]
        active = ~np.ma.getmaskarray(band) & (band.data != 0)
        geoms = [
            shape(g)
            for g, _ in shapes(
                active.astype("uint8"), mask=active, transform=image.transform, connectivity=4
            )
        ]
        area = abs(image.transform.a * image.transform.e - image.transform.b * image.transform.d)
        geoms = [g for g in geoms if round(g.area / area) >= p["min_cells"]]
        rows = []
        if geoms:
            labels = rasterize(
                [(g, i) for i, g in enumerate(geoms, 1)],
                out_shape=band.shape,
                transform=image.transform,
                dtype="int32",
            )
            unique, first, counts = np.unique(labels, return_index=True, return_counts=True)
            for code in unique[np.argsort(first)]:
                if code == 0:
                    continue
                record = {
                    "patch_id": len(rows) + 1,
                    "pixel_count": int(counts[unique == code][0]),
                    "geometry": geoms[code - 1],
                }
                record["area_m2"] = record["pixel_count"] * area
                if "values" in inputs:
                    values = inputs["values"]
                    _same_grid(image, values)
                    supported = values.data[0][labels == code].compressed()
                    record["mean_value"] = float(supported.mean()) if supported.size else None
                rows.append(record)
        fields = (
            ["patch_id", "pixel_count", "area_m2"]
            + (["mean_value"] if "values" in inputs else [])
            + ["geometry"]
        )
        return gpd.GeoDataFrame(rows, columns=fields, geometry="geometry", crs=image.crs)
    return NotImplemented


def execute_extended(name, inputs, p):
    stem, method = name.split(".")
    if stem == "raster":
        return _raster_operation(method, inputs.get("image"), inputs, p)
    if stem not in ("vector", "table"):
        return NotImplemented
    frame = inputs["collection"]
    result = _properties(method, frame, inputs, p)
    if result is not NotImplemented:
        return result
    if stem == "vector":
        return _vector(method, frame, inputs, p)
    if method == "select":
        return frame[p["by"]].copy()
    if method == "rename_properties":
        if not set(p["old"]) <= set(frame.columns):
            raise ValueError("Missing rename column")
        result = frame.rename(columns=dict(zip(p["old"], p["new"])))
        if result.columns.duplicated().any():
            raise ValueError("Duplicate rename columns")
        return result
    return NotImplemented
