import geopandas as gpd
import pytest
from shapely.affinity import translate
from shapely.geometry import Polygon, box

from scripts.reevaluate_formal import compare_corrected
from scripts.reevaluate_formal_fixed_precision import compare_corrected as compare_fixed


@pytest.mark.parametrize(
    "shift,number,expected", [(1e-9, 2.0, True), (1e-3, 2.0, False), (1e-9, 3.0, False)]
)
def test_fixed_precision_keeps_coordinate_and_attribute_checks(tmp_path, shift, number, expected):
    geometry = box(665100, 3525720, 668500, 3529120)
    reference, actual = tmp_path / "reference.gpkg", tmp_path / "actual.gpkg"
    gpd.GeoDataFrame({"id": [1], "value": [2.0]}, geometry=[geometry], crs=32650).to_file(reference)
    gpd.GeoDataFrame(
        {"id": [1], "value": [number]}, geometry=[translate(geometry, xoff=shift)], crs=32650
    ).to_file(actual)
    contract = {
        "type": "Vector",
        "required_fields": ["id", "value"],
        "key_fields": ["id"],
        "crs": "EPSG:32650",
        "geometry_distance_atol": 1e-7,
        "geometry_area_atol": 1e-6,
    }
    assert compare_fixed(actual, reference, contract)["passed"] == expected


def test_fixed_precision_removes_subprecision_boundary_sliver(tmp_path):
    clean = box(0, 0, 10, 10)
    sliver = Polygon(
        [(0, 0), (10, 0), (10, 10), (5.0000000001, 10), (5.0000000001, 1), (5, 1), (5, 10), (0, 10)]
    )
    assert sliver.is_valid and clean.symmetric_difference(sliver).area < 1e-6
    assert clean.hausdorff_distance(sliver) > 0.5
    actual, reference = tmp_path / "actual.gpkg", tmp_path / "reference.gpkg"
    gpd.GeoDataFrame({"id": [1]}, geometry=[clean], crs=32650).to_file(actual)
    gpd.GeoDataFrame({"id": [1]}, geometry=[sliver], crs=32650).to_file(reference)
    contract = {
        "type": "Vector",
        "required_fields": ["id"],
        "key_fields": ["id"],
        "crs": "EPSG:32650",
    }
    assert not compare_corrected(actual, reference, contract)["passed"]
    assert compare_fixed(actual, reference, contract)["passed"]


@pytest.mark.parametrize(
    "shift,number,expected", [(1e-9, 2.0, True), (1e-3, 2.0, False), (1e-9, 3.0, False)]
)
def test_boundary_precision_does_not_relax_coordinates_or_attributes(
    tmp_path, shift, number, expected
):
    geometry = box(665100, 3525720, 668500, 3529120)
    reference, actual = tmp_path / "reference.gpkg", tmp_path / "actual.gpkg"
    gpd.GeoDataFrame({"id": [1], "value": [2.0]}, geometry=[geometry], crs=32650).to_file(reference)
    gpd.GeoDataFrame(
        {"id": [1], "value": [number]}, geometry=[translate(geometry, xoff=shift)], crs=32650
    ).to_file(actual)
    contract = {
        "type": "Vector",
        "required_fields": ["id", "value"],
        "key_fields": ["id"],
        "crs": "EPSG:32650",
        "geometry_distance_atol": 1e-7,
        "geometry_area_atol": 1e-6,
    }
    result = compare_corrected(actual, reference, contract)
    assert result["passed"] == expected
    if shift == 1e-9:
        assert not result["raw_geometry_equal"]
    if number == 3:
        assert not result["fields"]["value"]
