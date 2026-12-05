"""Browser previews derived from published job artifacts."""

import base64
import json

import geopandas as gpd
import numpy as np
import pyogrio
import rasterio
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.warp import calculate_default_transform, reproject

from .errors import GeoError


def preview(path, output_type):
    if output_type == "Table":
        if path.stat().st_size > 5_000_000:
            raise GeoError("PREVIEW_LIMIT", "Table preview exceeds 5 MB")
        rows = json.loads(path.read_text(encoding="utf-8"))
        return {"type": "Table", "rows": rows[:100], "total_rows": len(rows)}
    if output_type == "Vector":
        if pyogrio.read_info(path)["features"] > 5000:
            raise GeoError("PREVIEW_LIMIT", "Vector preview exceeds 5000 features")
        frame = gpd.read_file(path, engine="pyogrio")
        if frame.crs is None:
            raise GeoError("PREVIEW_CRS", "Vector preview requires a CRS")
        return {"type": "Vector", "geojson": json.loads(frame.to_crs(4326).to_json())}
    if output_type != "Raster":
        raise GeoError("OUTPUT_TYPE", "Unsupported preview output")
    with rasterio.open(path) as dataset:
        if dataset.crs is None:
            raise GeoError("PREVIEW_CRS", "Raster preview requires a CRS")
        transform, width, height = calculate_default_transform(
            dataset.crs, "EPSG:3857", dataset.width, dataset.height,
            *dataset.bounds, dst_width=min(dataset.width, 1000),
            dst_height=min(dataset.height, 800),
        )
        data = np.full((height, width), np.nan, dtype="float64")
        reproject(
            source=rasterio.band(dataset, 1), destination=data,
            src_transform=dataset.transform, src_crs=dataset.crs,
            dst_transform=transform, dst_crs="EPSG:3857",
            src_nodata=dataset.nodata, dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        valid = data[np.isfinite(data)]
        if valid.size == 0:
            raise GeoError("PREVIEW_EMPTY", "Raster has no valid pixels for preview")
        low, high = np.percentile(valid, [2, 98])
        if high <= low:
            high = low + 1
        t = np.clip((data - low) / (high - low), 0, 1)
        stops = np.array([[35, 65, 105], [50, 125, 165], [112, 180, 130], [235, 214, 111]])
        rgb = np.empty((3, height, width), dtype="uint8")
        for channel in range(3):
            rgb[channel] = np.nan_to_num(
                np.interp(t, [0, 1 / 3, 2 / 3, 1], stops[:, channel]), nan=0
            ).astype("uint8")
        alpha = (np.isfinite(data) * 255).astype("uint8")
        with MemoryFile() as memory:
            with memory.open(driver="PNG", width=width, height=height, count=4, dtype="uint8") as png:
                png.write(np.concatenate([rgb, alpha[None]], axis=0))
            encoded = base64.b64encode(memory.read()).decode("ascii")
        bounds = rasterio.transform.array_bounds(height, width, transform)
        return {
            "type": "Raster", "image": "data:image/png;base64," + encoded,
            "extent": list(bounds), "range": [float(low), float(high)],
            "band": dataset.descriptions[0] or "Band 1", "crs": "EPSG:3857",
        }
