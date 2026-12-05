import geopandas as gpd
import numpy as np
import pytest
from fastapi.testclient import TestClient
from rasterio.transform import from_origin
from shapely.geometry import Point, Polygon

from geosdk import GeoError, GeoProgram, Graph
from geosdk.catalog import Catalog, file_sha256
from geosdk.models import CatalogDocument, Resource, VectorMetadata
from geosdk.runtime import Executor, RasterValue, describe_vector
from geosdk.service import create_app
from geosdk.validation import validate_graph


def vector_catalog(tmp_path, frame):
    path = tmp_path / "input.gpkg"
    frame.to_file(path, driver="GPKG", engine="pyogrio", index=False)
    resource = Resource(
        id="input",
        type="Vector",
        revision="test",
        path=path.name,
        sha256=file_sha256(path),
        vector=VectorMetadata(**describe_vector(path)),
    )
    return Catalog(CatalogDocument(resources=[resource]), tmp_path)


@pytest.mark.parametrize("crs,distance", [("EPSG:4326", 0.01), (None, 1.0), ("EPSG:32650", 500.0)])
def test_buffer_uses_coordinate_units_without_crs_policy(tmp_path, crs, distance):
    frame = gpd.GeoDataFrame({"name": ["point"]}, geometry=[Point(118.8, 32)], crs=crs)
    catalog = vector_catalog(tmp_path, frame)
    geo = GeoProgram()
    report = Executor(catalog).execute(
        geo.compile(geo.vector("input").buffer(distance)), tmp_path / "result"
    )
    result = gpd.read_file(tmp_path / "result" / report["outputs"]["result"]["path"])
    assert result.crs == frame.crs
    assert result.geometry.iloc[0].bounds == pytest.approx(
        (118.8 - distance, 32 - distance, 118.8 + distance, 32 + distance)
    )


@pytest.mark.parametrize("distance", [0.0, -0.25])
def test_signed_buffer_distance_is_delegated_to_shapely(tmp_path, distance):
    frame = gpd.GeoDataFrame(
        {"name": ["polygon"]}, geometry=[Polygon([(0, 0), (2, 0), (2, 2), (0, 2)])], crs="EPSG:4326"
    )
    catalog = vector_catalog(tmp_path, frame)
    geo = GeoProgram()
    report = Executor(catalog).execute(
        geo.compile(geo.vector("input").buffer(distance)), tmp_path / "result"
    )
    result = gpd.read_file(tmp_path / "result" / report["outputs"]["result"]["path"])
    assert result.geometry.iloc[0].area == pytest.approx((2 + 2 * distance) ** 2)


def test_invalid_geometry_does_not_trigger_an_analysis_quality_gate(tmp_path):
    frame = gpd.GeoDataFrame(
        {"name": ["bowtie"]}, geometry=[Polygon([(0, 0), (2, 2), (0, 2), (2, 0)])], crs="EPSG:4326"
    )
    assert not frame.geometry.iloc[0].is_valid
    catalog = vector_catalog(tmp_path, frame)
    geo = GeoProgram()
    report = Executor(catalog).execute(
        geo.compile(geo.vector("input").select_properties("name")), tmp_path / "result"
    )
    result = gpd.read_file(tmp_path / "result" / report["outputs"]["result"]["path"])
    assert not result.geometry.iloc[0].is_valid


def test_raster_arithmetic_delegates_to_numpy_without_grid_policy():
    a = RasterValue(np.ma.array(np.ones((1, 2, 2))), from_origin(0, 2, 1, 1), "EPSG:4326", ["a"])
    b = RasterValue(
        np.ma.array(np.ones((1, 2, 2))), from_origin(100, 200, 10, 10), "EPSG:32650", ["b"]
    )
    assert np.all(Executor._binary("add", a, b).data == 2)


def test_http_compile_does_not_apply_coordinate_unit_policy(catalog, tmp_path):
    with TestClient(create_app(catalog.base_dir / "catalog.json", tmp_path / "jobs")) as client:
        response = client.post(
            "/v1/compile",
            json={
                "source": 'result = geo.vector("demo:zones").reproject("EPSG:4326").buffer(0.01)'
            },
        )
        assert response.status_code == 200
        assert response.json()["validation_scope"] == "program_contract_and_graph"
        assert "deferred_checks" not in response.json()


def test_legacy_metre_contract_is_not_silently_reinterpreted(catalog):
    geo = GeoProgram()
    payload = geo.compile(geo.vector("demo:zones").buffer(1.0)).model_dump(mode="json")
    payload["nodes"][-1].update(operator="geo:vector.buffer:v1", params={"distance_m": 1.0})
    with pytest.raises(GeoError) as error:
        validate_graph(Graph.model_validate(payload), catalog)
    assert error.value.code == "OPERATION_VERSION"
