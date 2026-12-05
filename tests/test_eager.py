import geopandas as gpd
import numpy as np
import pytest

from geosdk.catalog import Catalog
from geosdk.demo import create_demo
from geosdk.eager import FunctionalGIS
from geosdk.functional_spec import functional_api_description
from geosdk.runtime import Executor
from geosdk.sdk import GeoProgram
from geosdk.values import RasterValue


def _declarative_ndvi_zonal(catalog, output_dir):
    lazy = GeoProgram()
    image = lazy.raster("demo:image")
    zones = lazy.vector("demo:zones")
    index = image.normalized_difference("B8", "B4", name="NDVI")
    result = lazy.zonal_statistics(
        index,
        zones,
        band="NDVI",
        statistics=["count", "mean", "min", "max"],
        prefix="ndvi",
    )
    output_dir.mkdir()
    report = Executor(catalog).execute(lazy.compile(result), output_dir)
    return gpd.read_file(output_dir / report["outputs"]["result"]["path"])


def test_functional_api_ndvi_zonal_matches_declarative_runtime(tmp_path):
    catalog = Catalog.from_file(create_demo(tmp_path / "data"))
    lazy_frame = _declarative_ndvi_zonal(catalog, tmp_path / "lazy")

    gis = FunctionalGIS(catalog)
    functions = gis.namespace()
    image = functions["read_raster"]("demo:image")
    zones = functions["read_vector"]("demo:zones")
    selected = functions["select_bands"](image, names=["B8", "B4"])
    ndvi = functions["normalized_difference"](
        selected, "B8", "B4", name="NDVI"
    )
    result = functions["zonal_statistics"](
        ndvi,
        zones,
        band="NDVI",
        statistics=["count", "mean", "min", "max"],
        prefix="ndvi",
    )

    assert isinstance(image, RasterValue)
    assert isinstance(zones, gpd.GeoDataFrame)
    assert isinstance(ndvi, RasterValue)
    eager_report = gis.write_result(result, tmp_path / "eager.gpkg")
    eager_frame = gpd.read_file(tmp_path / "eager.gpkg")

    assert eager_report["execution_mode"] == "functional_python"
    assert eager_report["validation_scope"] == "per_operation_input_and_parameter_contracts"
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


def test_functional_api_returns_materialized_objects_and_uses_plain_functions(tmp_path):
    catalog = Catalog.from_file(create_demo(tmp_path / "data"))
    gis = FunctionalGIS(catalog)
    functions = gis.namespace()

    assert "read_raster" in functions
    assert "select_bands" in functions
    assert "normalized_difference" in functions
    assert "zonal_statistics" in functions
    assert "geo" not in functions

    image = functions["read_raster"]("demo:image")
    selected = functions["select_bands"](image, names=["B8"])
    assert isinstance(selected, RasterValue)
    assert selected.bands == ["B8"]
    assert not hasattr(selected, "select")
    assert not hasattr(gis, "compile")


def test_functional_api_named_outputs_write_standard_manifest(tmp_path):
    catalog = Catalog.from_file(create_demo(tmp_path / "data"))
    gis = FunctionalGIS(catalog)
    functions = gis.namespace()
    image = functions["read_raster"]("demo:image")
    zones = functions["read_vector"]("demo:zones")
    selected = functions["select_bands"](image, names=["B8"])
    result = functions["outputs"](["image", "zones"], [selected, zones])

    report = gis.write_result(result, tmp_path / "result.json")
    import json

    manifest = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert set(manifest) == {"image", "zones"}
    assert (tmp_path / manifest["image"]).is_file()
    assert (tmp_path / manifest["zones"]).is_file()
    assert set(report["outputs"]) == {"image", "zones"}


def test_functional_api_checks_input_types_and_parameter_contracts(tmp_path):
    catalog = Catalog.from_file(create_demo(tmp_path / "data"))
    functions = FunctionalGIS(catalog).namespace()
    zones = functions["read_vector"]("demo:zones")

    with pytest.raises(Exception, match="wrong data type"):
        functions["select_bands"](zones, names=["B8"])

    image = functions["read_raster"]("demo:image")
    with pytest.raises(Exception):
        functions["reclassify_raster"](
            image, breaks=[0.5, 0.2], values=[1.0, 2.0, 3.0]
        )


def test_functional_api_description_uses_function_signatures():
    description = functional_api_description()
    listed_names = [item["function"] for item in description["functions"]]
    names = set(listed_names)
    assert len(listed_names) == len(names)
    assert "read_raster" in names
    assert "select_bands" in names
    assert "zonal_statistics" in names
    assert "normalized_difference" in names
    assert description["style"].startswith("ordinary Python function calls")
