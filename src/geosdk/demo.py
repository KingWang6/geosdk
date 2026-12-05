import json
from pathlib import Path

from .catalog import file_sha256
from .errors import GeoError
from .sdk import GeoProgram

PROGRAM = """image = geo.raster("demo:image")
zones = geo.vector("demo:zones")
index = image.normalized_difference("B8", "B4", name="NDVI")
result = geo.zonal_statistics(index, zones, band="NDVI", statistics=["count", "mean", "min", "max"], prefix="ndvi")
"""
TASK = "使用 demo:image 的 B8（近红外）和 B4（红光）计算 NDVI=(B8-B4)/(B8+B4)，命名为 NDVI。对 demo:zones 的每个面分区统计有效像元 count、mean、min、max，前缀使用 ndvi；按像元中心选取，排除 NoData 和非有限值，保留所有分区。最终返回矢量分区统计结果。"


def native_graph():
    geo = GeoProgram()
    image = geo.raster("demo:image")
    zones = geo.vector("demo:zones")
    index = image.normalized_difference("B8", "B4", name="NDVI")
    result = geo.zonal_statistics(
        index, zones, band="NDVI", statistics=["count", "mean", "min", "max"], prefix="ndvi"
    )
    return geo.compile(result)


def create_demo(directory):
    import geopandas as gpd
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from shapely.geometry import box

    from .runtime import describe_raster, describe_vector

    root = Path(directory).resolve()
    if root.exists() and any(root.iterdir()):
        raise GeoError("OUTPUT_EXISTS", "Demo directory must be empty")
    root.mkdir(parents=True, exist_ok=True)
    nir = np.full((4, 4), 3.0)
    nir[:, 2:] = 7.0
    red = np.ones((4, 4))
    nir[0, 0], red[0, 0] = 1, -1  # 分母为零，不可作为有效 NDVI。
    nir[3, 3] = red[3, 3] = -9999  # 显式 NoData。
    image = root / "image.tif"
    with rasterio.open(
        image,
        "w",
        driver="GTiff",
        width=4,
        height=4,
        count=2,
        dtype="float64",
        crs="EPSG:32650",
        transform=from_origin(0, 4, 1, 1),
        nodata=-9999,
    ) as ds:
        ds.write(np.stack([nir, red]))
        ds.descriptions = ("B8", "B4")
    zones = root / "zones.gpkg"
    gpd.GeoDataFrame(
        {"zone": ["left", "right", "outside"]},
        geometry=[box(0, 0, 2, 4), box(2, 0, 4, 4), box(10, 10, 11, 11)],
        crs="EPSG:32650",
    ).to_file(zones, layer="zones", driver="GPKG", engine="pyogrio", index=False)
    catalog = {
        "schema_version": "geosdk.catalog/1",
        "resources": [
            {
                "id": "demo:image",
                "type": "Raster",
                "revision": "synthetic-v1",
                "path": image.name,
                "title": "Synthetic two-band test image; not an observation",
                "sha256": file_sha256(image),
                "raster": describe_raster(image),
            },
            {
                "id": "demo:zones",
                "type": "Vector",
                "revision": "synthetic-v1",
                "path": zones.name,
                "title": "Synthetic left, right and outside polygons",
                "sha256": file_sha256(zones),
                "vector": describe_vector(zones),
            },
        ],
    }
    (root / "catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (root / "program.geo.py").write_text(PROGRAM, encoding="utf-8")
    (root / "task.txt").write_text(TASK, encoding="utf-8")
    expected = {
        "left": {"count": 7, "mean": 0.5, "min": 0.5, "max": 0.5},
        "right": {"count": 7, "mean": 0.75, "min": 0.75, "max": 0.75},
        "outside": {"count": 0, "mean": None, "min": None, "max": None},
    }
    (root / "expected.json").write_text(json.dumps(expected, indent=2), encoding="utf-8")
    return root / "catalog.json"
