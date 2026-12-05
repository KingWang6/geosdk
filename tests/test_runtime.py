import json

import geopandas as gpd
import numpy as np
import pytest
import rasterio

from geosdk import GeoError, GeoProgram
from geosdk.demo import PROGRAM
from geosdk.language import compile_source
from geosdk.runtime import Executor


def test_ndvi_statistics_against_hand_computed_values(catalog, tmp_path):
    out = tmp_path / "out"
    report = Executor(catalog).execute(compile_source(PROGRAM), out)
    result = gpd.read_file(out / report["outputs"]["result"]["path"])
    expected = json.loads((catalog.base_dir / "expected.json").read_text())
    for row in result.to_dict("records"):
        for stat, target in expected[row["zone"]].items():
            actual = row[f"ndvi_{stat}"]
            assert np.isnan(actual) if target is None else actual == pytest.approx(target)
    assert len(report["trace"]) == len(compile_source(PROGRAM).nodes)
    assert (out / "manifest.json").is_file()
    assert not (out / "manifest.partial").exists()


def test_raster_masks_values_and_spatial_metadata(catalog, tmp_path):
    geo = GeoProgram()
    image = geo.raster("demo:image")
    report = Executor(catalog).execute(
        geo.compile(image.normalized_difference("B8", "B4", "NDVI")), tmp_path / "out"
    )
    with rasterio.open(tmp_path / "out" / report["outputs"]["result"]["path"]) as ds:
        data = ds.read(masked=True)
        assert data.mask.sum() == 2
        assert data[0, 1, 0] == 0.5
        assert data[0, 1, 3] == 0.75
        assert ds.crs.to_epsg() == 32650
        assert ds.descriptions == ("NDVI",)
        assert tuple(ds.transform)[:6] == (1, 0, 0, 0, -1, 4)


def test_clip_and_explicit_vector_reprojection(catalog, tmp_path):
    geo = GeoProgram()
    image = geo.raster("demo:image").select("B8")
    zones = geo.vector("demo:zones").reproject("EPSG:4326").reproject("EPSG:32650")
    report = Executor(catalog).execute(geo.compile(image.clip(zones)), tmp_path / "out")
    assert report["outputs"]["result"]["metadata"]["width"] == 4


def test_cell_limit_and_resource_fingerprint(catalog, tmp_path):
    geo = GeoProgram()
    graph = geo.compile(geo.raster("demo:image"))
    with pytest.raises(GeoError) as error:
        Executor(catalog, max_cells=4).execute(graph, tmp_path / "too-big")
    assert error.value.code == "CELL_LIMIT"
    with (catalog.base_dir / "image.tif").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(GeoError) as error:
        Executor(catalog).execute(graph, tmp_path / "changed")
    assert error.value.code == "RESOURCE_CHANGED"


def test_scalar_arithmetic_and_vector_operations(catalog, tmp_path):
    geo = GeoProgram()
    image = geo.raster("demo:image").select("B8").add(1).multiply(2).subtract(1).divide(2)
    vectors = geo.vector("demo:zones").select_properties("zone").buffer(1.0)
    out = tmp_path / "scalar-vector"
    manifest = Executor(catalog).execute(geo.compile({"image": image, "zones": vectors}), out)
    with rasterio.open(out / manifest["outputs"]["image"]["path"]) as ds:
        assert ds.read(masked=True)[0, 1, 0] == 3.5
    frame = gpd.read_file(out / manifest["outputs"]["zones"]["path"])
    assert list(frame.columns) == ["zone", "geometry"]
    assert frame.geometry.iloc[0].bounds == pytest.approx((-1, -1, 3, 5))


def test_changed_metadata_is_detected_from_actual_file(catalog, tmp_path):
    from geosdk.models import RasterMetadata

    resource = catalog.resources["demo:image"]
    metadata = resource.raster.model_dump()
    metadata["bands"] = ["made-up", "B4"]
    catalog.resources[resource.id] = resource.model_copy(
        update={"raster": RasterMetadata(**metadata)}
    )
    geo = GeoProgram()
    with pytest.raises(GeoError) as error:
        Executor(catalog).execute(geo.compile(geo.raster(resource.id)), tmp_path / "mismatch")
    assert error.value.code == "METADATA_MISMATCH"


def test_external_mask_is_not_ignored_by_snapshot(catalog):
    with (catalog.base_dir / "image.tif.msk").open("wb") as stream:
        stream.write(b"sidecar")
    with pytest.raises(GeoError) as error:
        catalog.path("demo:image")
    assert error.value.code == "RESOURCE_SIDECAR"
