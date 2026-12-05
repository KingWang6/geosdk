"""Independent pixel workflows for 13–16; does not import GeoSDK."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape


def read(path: Path, band: int = 1) -> tuple[np.ndarray, object]:
    with rasterio.open(path) as source:
        return source.read(band, masked=True).astype("float64").filled(np.nan), source.transform


def index(path: Path, positive: int, negative: int) -> tuple[np.ndarray, object]:
    a, transform = read(path, positive)
    b, _ = read(path, negative)
    den = a + b
    result = np.full(a.shape, np.nan)
    valid = np.isfinite(a) & np.isfinite(b) & (np.abs(den) > 1e-6)
    result[valid] = (a[valid] - b[valid]) / den[valid]
    result[~np.isfinite(result)] = np.nan
    return result, transform


def horn(path: Path) -> tuple[np.ndarray, object]:
    elevation, transform = read(path)
    height, width = elevation.shape
    gx = np.zeros((height - 2, width - 2))
    gy = np.zeros_like(gx)
    valid = np.ones_like(gx, dtype=bool)
    xweights = ((-1, 0, 1), (-2, 0, 2), (-1, 0, 1))
    yweights = ((1, 2, 1), (0, 0, 0), (-1, -2, -1))
    for row in range(3):
        for col in range(3):
            window = elevation[row : row + height - 2, col : col + width - 2]
            valid &= np.isfinite(window)
            gx += np.nan_to_num(window) * xweights[row][col] / 240
            gy += np.nan_to_num(window) * yweights[row][col] / 240
    slope = np.full(elevation.shape, np.nan)
    slope[1:-1, 1:-1] = np.where(
        valid, np.degrees(np.arctan(np.sqrt(gx * gx + gy * gy))), np.nan
    )
    return slope, transform


def label_four(active: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Flood fill in row-major order, preserving each component's first cell."""
    labels = np.zeros(active.shape, dtype="int32")
    first = []
    height, width = active.shape
    for linear in np.flatnonzero(active):
        row, col = divmod(int(linear), width)
        if labels[row, col]:
            continue
        identifier = len(first) + 1
        first.append((row, col))
        labels[row, col] = identifier
        queue = deque([(row, col)])
        while queue:
            y, x = queue.popleft()
            for dy, dx in ((-1, 0), (0, -1), (0, 1), (1, 0)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < height and 0 <= xx < width and active[yy, xx] and not labels[yy, xx]:
                    labels[yy, xx] = identifier
                    queue.append((yy, xx))
    return labels, first


def patches(
    active: np.ndarray, values: np.ndarray, transform: object, minimum: int, field: str, area: int
) -> gpd.GeoDataFrame:
    labels, first = label_four(active)
    counts = np.bincount(labels.ravel(), minlength=len(first) + 1)
    included = [identifier for identifier in range(1, len(first) + 1) if counts[identifier] >= minimum]
    selected = np.isin(labels, included)
    geometry_by_label = {
        int(identifier): shape(geometry)
        for geometry, identifier in shapes(labels, mask=selected, transform=transform, connectivity=4)
    }
    valid_value = selected & np.isfinite(values)
    value_sums = np.bincount(
        labels[valid_value], weights=values[valid_value], minlength=len(first) + 1
    )
    value_counts = np.bincount(labels[valid_value], minlength=len(first) + 1)
    rows = [
        {
            "patch_id": rank,
            "pixel_count": int(counts[identifier]),
            "area_m2": int(counts[identifier]) * area,
            field: float(value_sums[identifier] / value_counts[identifier])
            if value_counts[identifier]
            else None,
            "geometry": geometry_by_label[identifier],
        }
        for rank, identifier in enumerate(included, 1)
    ]
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:32650")


def reference(task_id: str, resources: dict[str, Path]) -> gpd.GeoDataFrame:
    if task_id == "16":
        slope, transform = horn(resources["dsm_hs"])
        return patches(slope >= 25, slope, transform, 20, "mean_slope_deg", 900)
    positive, negative = (1, 3) if task_id == "15" else (3, 2)
    may, transform = index(resources["img_may"], positive, negative)
    nov, _ = index(resources["img_nov"], positive, negative)
    mask, _ = read(resources["mask_pair"])
    supported = (mask == 1) & np.isfinite(may) & np.isfinite(nov)
    delta = np.where(supported, nov - may, np.nan)
    if task_id == "13":
        return patches(
            supported & (may >= 0.4) & (nov >= 0.4), delta, transform, 20, "mean_delta_ndvi", 100
        )
    if task_id == "14":
        return patches(
            supported & (delta <= -0.15), delta, transform, 20, "mean_delta_ndvi", 100
        )
    if task_id == "15":
        return patches(
            supported & (may <= 0.1) & (nov > 0.1),
            delta,
            transform,
            8,
            "mean_delta_ndwi",
            100,
        )
    raise ValueError(task_id)
