"""Independent array and geometric references for 27–32; no GeoSDK imports."""

from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union

from reference_line_tasks import local_relief
from reference_patch_tasks import index, read
from reference_vector_tasks import frame, line_parts, load

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from reference_benchmark import centers


def paired_ndvi(resources: dict[str, Path]):
    may, transform = index(resources["img_may"], 3, 2)
    nov, _ = index(resources["img_nov"], 3, 2)
    pair, _ = read(resources["mask_pair"])
    valid = (pair == 1) & np.isfinite(may) & np.isfinite(nov)
    return np.where(valid, may, np.nan), np.where(valid, nov, np.nan), transform


def grid_rows(boundary, n: int):
    xmin, ymin, xmax, ymax = boundary.bounds
    dx, dy = (xmax - xmin) / n, (ymax - ymin) / n
    for row in range(n):
        for col in range(n):
            geometry = box(xmin + col * dx, ymax - (row + 1) * dy,
                           xmin + (col + 1) * dx, ymax - row * dy)
            yield row, col, row * n + col + 1, geometry


def mean(values: np.ndarray):
    selected = values[np.isfinite(values)]
    return float(selected.mean()) if selected.size else None


def reference(task_id: str, resources: dict[str, Path]):
    if task_id == "29":
        relief, transform = local_relief(resources["dsm_hs"])
        codes = np.full(relief.shape, np.nan)
        valid = np.isfinite(relief)
        codes[valid & (relief < 100)] = 1
        codes[valid & (relief >= 100) & (relief < 200)] = 2
        codes[valid & (relief >= 200)] = 3
        return codes[np.newaxis, :, :], transform, "EPSG:32650", ["relief_class_7"]
    boundary = unary_union(load(resources, "aoi_nj").geometry)
    if task_id == "27":
        may, nov, _ = paired_ndvi(resources)
        rows = []
        for row, col, identifier, geometry in grid_rows(boundary, 4):
            ys, xs = slice(row * 255, (row + 1) * 255), slice(col * 255, (col + 1) * 255)
            a, b = may[ys, xs], nov[ys, xs]
            rows.append({
                "grid_id": identifier,
                "n_pair": int(np.isfinite(a).sum()),
                "may_mean": mean(a),
                "nov_mean": mean(b),
                "delta_mean": mean(b - a),
                "geometry": geometry,
            })
        return frame(rows)
    if task_id == "28":
        ndwi, _ = index(resources["img_may"], 1, 3)
        dsm, _ = read(resources["dsm_nj"])
        rows = []
        for row, col, identifier, geometry in grid_rows(boundary, 2):
            ys, xs = slice(row * 510, (row + 1) * 510), slice(col * 510, (col + 1) * 510)
            dy, dx = slice(row * 170, (row + 1) * 170), slice(col * 170, (col + 1) * 170)
            a, z = ndwi[ys, xs], dsm[dy, dx]
            rows.append({
                "grid_id": identifier,
                "n_ndwi10": int(np.isfinite(a).sum()),
                "ndwi_mean": mean(a),
                "n_dsm30": int(np.isfinite(z).sum()),
                "elevation_mean": mean(z),
                "geometry": geometry,
            })
        return frame(rows)
    if task_id == "30":
        may, nov, _ = paired_ndvi(resources)
        delta = nov - may
        rows = []
        for row, col, identifier, geometry in grid_rows(boundary, 2):
            ys, xs = slice(row * 510, (row + 1) * 510), slice(col * 510, (col + 1) * 510)
            values = delta[ys, xs]
            rows.append({
                "grid_id": identifier,
                "n_pair": int(np.isfinite(values).sum()),
                "n_decrease": int(np.sum(values <= -0.2)),
                "n_stable": int(np.sum((values > -0.2) & (values < 0.2))),
                "n_increase": int(np.sum(values >= 0.2)),
                "geometry": geometry,
            })
        return frame(rows)
    if task_id == "31":
        may, nov, transform10 = paired_ndvi(resources)
        delta = nov - may
        dsm, transform30 = read(resources["dsm_nj"])
        metro = load(resources, "metro")
        rows = []
        for station in metro.itertuples():
            if not station.geometry.intersects(boundary):
                continue
            inner = station.geometry.buffer(250, quad_segs=16)
            outer = station.geometry.buffer(750, quad_segs=16)
            for ring_id, geometry in ((1, inner.intersection(boundary)),
                                      (2, outer.difference(inner).intersection(boundary))):
                selected10 = centers(geometry, transform10, delta.shape)
                selected30 = centers(geometry, transform30, dsm.shape)
                a, z = delta[selected10 & np.isfinite(delta)], dsm[selected30 & np.isfinite(dsm)]
                rows.append({
                    "source_id": station.source_id,
                    "ring_id": ring_id,
                    "n_ndvi10": len(a),
                    "delta_ndvi_mean": float(a.mean()) if len(a) else None,
                    "n_dsm30": len(z),
                    "elevation_mean": float(z.mean()) if len(z) else None,
                    "geometry": geometry,
                })
        return frame(rows)
    if task_id == "32":
        may, nov, transform = paired_ndvi(resources)
        delta = nov - may
        rows = []
        for route in load(resources, "bus_routes").itertuples():
            geometry = unary_union(line_parts(route.geometry.intersection(boundary)))
            if geometry.length <= 0:
                continue
            corridor = geometry.buffer(50, quad_segs=16).intersection(boundary)
            chosen = centers(corridor, transform, delta.shape)
            n_pair = int(np.sum(chosen & np.isfinite(delta)))
            n_decrease = int(np.sum(chosen & (delta <= -0.2)))
            rows.append({
                "source_id": route.source_id,
                "n_pair": n_pair,
                "n_decrease": n_decrease,
                "decrease_ratio": n_decrease / n_pair if n_pair else None,
                "geometry": geometry,
            })
        return frame(rows)
    raise ValueError(task_id)
