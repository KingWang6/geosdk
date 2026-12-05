import geopandas as gpd
import numpy as np
import pytest

from geosdk import EagerGeoProgram, GeoProgram
from geosdk.catalog import Catalog
from geosdk.demo import create_demo
from geosdk.runtime import Executor


def test_eager_ndvi_zonal_matches_declarative_runtime(tmp_path):
    catalog = Catalog.from_file(create_demo(tmp_path / "data"))

    lazy = GeoProgram()
    image = lazy.raster("demo:image")
    zones = lazy.vector("demo:zones")
    index = image.normalized_difference("B8", "B4", name="NDVI")
    lazy_result = lazy.zonal_statistics(
        index,
        zones,
        band="NDVI",
        statistics=["count", "mean", "min", "max"],
        prefix="ndvi",
    )
    lazy_dir = tmp_path / "lazy"
    lazy_dir.mkdir()
    lazy_report = Executor(catalog).execute(
        lazy.compile(lazy_result), lazy_dir / "outputs"
    )
    lazy_frame = gpd.read_file(
        lazy_dir / "outputs" / lazy_report["outputs"]["result"]["path"]
    )

    eager = EagerGeoProgram(catalog)
    eager_image = eager.raster("demo:image")
    eager_zones = eager.vector("demo:zones")
    eager_index = eager_image.normalized_difference("B8", "B4", name="NDVI")
    eager_result = eager.zonal_statistics(
        eager_index,
        eager_zones,
        band="NDVI",
        statistics=["count", "mean", "min", "max"],
        prefix="ndvi",
    )
    eager_report = eager.execute(eager_result, tmp_path / "eager.gpkg")
    eager_frame = gpd.read_file(tmp_path / "eager.gpkg")

    assert eager_report["execution_mode"] == "eager"
    assert eager_report["validation_scope"] == "operation_input_and_parameter_contracts"
    assert len(eager_report["trace"]) > 0
    assert list(eager_frame.columns) == list(lazy_frame.columns)
    assert eager_frame["zone"].tolist() == lazy_frame["zone"].tolist()
    for field in ("ndvi_count", "ndvi_mean", "ndvi_min", "ndvi_max"):
        assert np.allclose(
            eager_frame[field].to_numpy(dtype=float),
            lazy_frame[field].to_numpy(dtype=float),
            equal_nan=True,
        )
    assert eager_frame.geometry.geom_equals(lazy_frame.geometry).all()


def test_eager_operations_materialize_immediately_and_do_not_compile(tmp_path):
    catalog = Catalog.from_file(create_demo(tmp_path / "data"))
    eager = EagerGeoProgram(catalog)
    image = eager.raster("demo:image")
    selected = image.select("B8")
    assert selected.node_id in eager._values
    assert eager._values[selected.node_id].bands == ["B8"]
    with pytest.raises(Exception, match="does not construct a graph"):
        eager.compile(selected)


def test_eager_named_outputs_write_standard_manifest(tmp_path):
    catalog = Catalog.from_file(create_demo(tmp_path / "data"))
    eager = EagerGeoProgram(catalog)
    image = eager.raster("demo:image").select("B8")
    zones = eager.vector("demo:zones")
    result = eager.outputs(["image", "zones"], [image, zones])
    report = eager.execute(result, tmp_path / "result.json")

    import json

    manifest = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert set(manifest) == {"image", "zones"}
    assert (tmp_path / manifest["image"]).is_file()
    assert (tmp_path / manifest["zones"]).is_file()
    assert set(report["outputs"]) == {"image", "zones"}


def test_eager_rejects_cross_program_inputs_and_invalid_parameters(tmp_path):
    catalog = Catalog.from_file(create_demo(tmp_path / "data"))
    first = EagerGeoProgram(catalog)
    second = EagerGeoProgram(catalog)
    image = first.raster("demo:image")
    with pytest.raises(Exception, match="belong to this EagerGeoProgram"):
        second.raster("demo:image").add(image)
    with pytest.raises(Exception):
        image.reclassify([0.5, 0.2], [1.0, 2.0, 3.0])
