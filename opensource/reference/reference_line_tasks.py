"""Independent geometric/raster references for 17–20; never imports GeoSDK."""

from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from shapely.ops import unary_union

from reference_patch_tasks import index, read

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from reference_benchmark import _directed_clip  # proven independent author workflow from v3


def vectors(resources: dict[str, Path], name: str) -> gpd.GeoDataFrame:
    return gpd.read_file(resources[name]).to_crs("EPSG:32650")


def sample_points(line, step: float):
    distances = list(np.arange(0, line.length, step))
    if not distances or abs(distances[-1] - line.length) > 1e-9:
        distances.append(line.length)
    else:
        distances[-1] = line.length
    for distance in distances:
        yield float(distance), line.interpolate(distance)


def at_point(values: np.ndarray, transform, point) -> float | None:
    row, col = rasterio.transform.rowcol(transform, point.x, point.y)
    if 0 <= row < values.shape[0] and 0 <= col < values.shape[1] and np.isfinite(values[row, col]):
        return float(values[row, col])
    return None


def local_relief(path: Path) -> tuple[np.ndarray, object]:
    elevation, transform = read(path)
    h, w = elevation.shape
    low = np.full((h - 6, w - 6), np.inf)
    high = np.full_like(low, -np.inf)
    valid = np.ones_like(low, dtype=bool)
    for r in range(7):
        for c in range(7):
            z = elevation[r : r + h - 6, c : c + w - 6]
            valid &= np.isfinite(z)
            low = np.minimum(low, z)
            high = np.maximum(high, z)
    result = np.full(elevation.shape, np.nan)
    result[3:-3, 3:-3] = np.where(valid, high - low, np.nan)
    return result, transform


def reference(task_id: str, resources: dict[str, Path]) -> gpd.GeoDataFrame:
    route_name = "campus_roads" if task_id == "20" else "bus_routes"
    routes = vectors(resources, route_name)
    if task_id == "20":
        boundary = unary_union(vectors(resources, "campus").geometry)
        sports = vectors(resources, "sports")
        step = 25
    else:
        boundary = unary_union(vectors(resources, "aoi_nj").geometry)
        step = {"17": 50, "18": 80, "19": 90}[task_id]
        if task_id == "17":
            metro = vectors(resources, "metro")
            centers = metro[metro.geometry.intersects(boundary)]
            boundary = unary_union(centers.geometry.buffer(400, quad_segs=16)).intersection(boundary)
            elevation, transform = read(resources["dsm_nj"])
        elif task_id == "18":
            may, transform = index(resources["img_may"], 3, 2)
            nov, _ = index(resources["img_nov"], 3, 2)
            mask, _ = read(resources["mask_pair"])
            may[(mask != 1) | ~np.isfinite(nov)] = np.nan
            nov[(mask != 1) | ~np.isfinite(may)] = np.nan
        else:
            relief, transform = local_relief(resources["dsm_nj"])
    rows = []
    for route in routes.itertuples():
        for part_id, line in enumerate(_directed_clip(route.geometry, boundary)):
            previous = None
            for chainage, point in sample_points(line, step):
                row = {
                    "source_id": route.source_id,
                    "part_id": part_id,
                    "chainage_m": chainage,
                    "geometry": point,
                }
                if task_id == "17":
                    value = at_point(elevation, transform, point)
                    row.update(height_m=value, delta_height_m=None if previous is None or value is None else value - previous)
                    previous = value
                elif task_id == "18":
                    a = at_point(may, transform, point)
                    b = at_point(nov, transform, point)
                    row.update(ndvi_may=a, ndvi_nov=b, delta_ndvi=None if a is None or b is None else b - a)
                elif task_id == "19":
                    value = at_point(relief, transform, point)
                    row.update(relief_7_m=value, delta_relief_7_m=None if previous is None or value is None else value - previous)
                    previous = value
                else:
                    distance, sport_id = min(
                        (point.distance(s.geometry), s.source_id) for s in sports.itertuples()
                    )
                    row.update(sport_id=sport_id, distance_m=distance)
                rows.append(row)
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:32650")
