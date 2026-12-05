import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from affine import Affine
from shapely.geometry import LineString, Point, box

from geosdk.errors import GeoError
from geosdk.extended_operations import execute_extended
from geosdk.language import compile_source
from geosdk.registry import operation_for_name
from geosdk.validation import validate_graph
from geosdk.values import RasterValue
from geosdk_experiments.benchmark_evaluation import compare_artifact, delivery_files, named_paths


def image(data):
    return RasterValue(
        np.ma.masked_invalid(np.array(data, dtype=float)),
        Affine(10, 0, 0, 0, -10, 50),
        "EPSG:32650",
        ["z"],
    )


def run(name, inputs, **params):
    spec = operation_for_name(name)
    return execute_extended(name, inputs, spec.params.model_validate(params).model_dump())


def test_traversal_sampler_retains_retracing_and_direction():
    source = gpd.GeoDataFrame(
        {"source_id": [8]}, geometry=[LineString([(0, 0), (60, 0), (0, 0)])], crs=32650
    )
    zone = gpd.GeoDataFrame(geometry=[box(10, -1, 50, 1)], crs=32650)
    result = run("vector.sample_lines", {"collection": source, "zones": zone}, distance=30)
    assert result.part_id.tolist() == [0, 0, 0, 1, 1, 1]
    assert result.chainage_m.tolist() == [0, 30, 40, 0, 30, 40]
    assert result.geometry.x.tolist() == [10, 40, 50, 50, 20, 10]


def test_sampler_does_not_split_self_intersection_or_duplicate_endpoints():
    source = gpd.GeoDataFrame(
        {"source_id": [1]}, geometry=[LineString([(0, 0), (30, 0), (0, 0)])], crs=32650
    )
    zone = gpd.GeoDataFrame(geometry=[box(-1, -1, 31, 1)], crs=32650)
    result = run("vector.sample_lines", {"collection": source, "zones": zone}, distance=30)
    assert result.part_id.tolist() == [0, 0, 0]
    assert result.chainage_m.tolist() == [0, 30, 60]
    assert result.geometry.x.tolist() == [0, 30, 0]


def test_focal_masks_full_missing_neighborhood_and_border():
    data = np.arange(49, dtype=float).reshape(1, 7, 7)
    data[0, 3, 3] = np.nan
    output = run("raster.focal", {"image": image(data)}, statistic="mean", size=3)
    assert output.data.count() == 16
    assert np.ma.getmaskarray(output.data)[0, 2:5, 2:5].all()
    assert np.ma.getmaskarray(output.data)[0, 0].all()


def test_block_aggregate_validity_gate_and_grid():
    data = np.arange(36, dtype=float).reshape(1, 6, 6)
    data[0, 0, :3] = np.nan
    data[0, 1, :2] = np.nan
    output = run("raster.aggregate", {"image": image(data)}, factor=3, min_valid=5)
    assert output.data.shape == (1, 2, 2)
    assert np.ma.getmaskarray(output.data)[0, 0, 0]
    assert output.transform == Affine(30, 0, 0, 0, -30, 50)
    assert output.data[0, 1, 1] == 28


def test_nearest_ties_exclude_self_by_id():
    points = gpd.GeoDataFrame(
        {"source_id": [9, 4, 2]}, geometry=[Point(0, 0), Point(1, 0), Point(-1, 0)], crs=32650
    )
    output = run(
        "vector.nearest", {"collection": points.iloc[:1], "other": points}, k=2, exclude_self=True
    )
    assert output.nearest_id.tolist() == [2, 4]
    assert output.nearest_rank.tolist() == [1, 2]


def test_left_join_rejects_duplicate_right_keys():
    left = pd.DataFrame({"id": [1, 2]})
    right = pd.DataFrame({"id": [1, 1], "value": [2, 3]})
    with pytest.raises(pd.errors.MergeError):
        run("table.join", {"collection": left, "other": right}, on=["id"], fields=["value"])


def test_lag_nulls_reset_at_group_boundaries():
    table = pd.DataFrame(
        {"id": [1, 1, 1, 2], "order": [0, 1, 2, 0], "height": [2.0, None, 8.0, 9.0]}
    )
    result = run(
        "table.lag_difference",
        {"collection": table},
        field="height",
        output="delta",
        by=["id"],
        order="order",
    )
    assert result.delta.isna().all()


def test_components_use_four_neighbors_and_keep_holes():
    data = np.zeros((1, 5, 5))
    data[0, :3, :3] = 1
    data[0, 1, 1] = 0
    data[0, 3, 3] = 1
    result = run("raster.components", {"image": image(data)}, band="z", min_cells=2)
    assert result.pixel_count.tolist() == [8]
    assert result.area_m2.tolist() == [800]
    assert len(result.geometry.iloc[0].interiors) == 1


def test_named_table_compilation_and_rebinding_remain_restricted():
    graph = validate_graph(
        compile_source(
            'a = geo.raster("data")\na = a.focal("max", 11)\nt = a.statistics("z", ["count", "p50"])\nresult = geo.outputs(["raster", "table"], [a, t])'
        )
    )
    assert set(graph.outputs) == {"raster", "table"}
    assert any(n.output_type == "Table" for n in graph.nodes)
    with pytest.raises(GeoError):
        compile_source('result = geo.outputs.__globals__("anything")')
    with pytest.raises(GeoError):
        compile_source('result = geo.raster("data").focal("mean", 2)')


def test_json_table_comparison_rejects_extra_fields_and_null_mismatch(tmp_path):
    expected, actual = tmp_path / "expected.json", tmp_path / "actual.json"
    contract = {
        "type": "Table",
        "required_fields": ["region", "n", "mean"],
        "key_fields": ["region"],
        "exact_fields": ["n"],
    }
    rows = [{"region": "a", "n": 0, "mean": None}]
    expected.write_text(json.dumps(rows), encoding="utf-8")
    actual.write_text(json.dumps(rows), encoding="utf-8")
    assert compare_artifact(actual, expected, contract)["passed"]
    rows[0]["mean"] = 0
    actual.write_text(json.dumps(rows), encoding="utf-8")
    assert not compare_artifact(actual, expected, contract)["passed"]
    rows[0]["extra"] = 1
    actual.write_text(json.dumps(rows), encoding="utf-8")
    assert compare_artifact(actual, expected, contract)["error"] == "OUTPUT_TABLE_FIELDS"


def test_named_output_cannot_escape_directory(tmp_path):
    folder = tmp_path / "output"
    folder.mkdir()
    (tmp_path / "private.tif").write_bytes(b"secret")
    path = folder / "result.json"
    path.write_text('{"area": "../private.tif"}', encoding="utf-8")
    contract = {"type": "NamedResults", "results": {"area": {"type": "Raster"}}}
    with pytest.raises(GeoError):
        named_paths(path, contract)
    with pytest.raises(GeoError):
        delivery_files(path, contract)


def test_vector_evaluation_detects_wrong_coordinates_even_with_correct_crs(tmp_path):
    expected = tmp_path / "expected.gpkg"
    actual = tmp_path / "actual.gpkg"
    gpd.GeoDataFrame({"id": [1]}, geometry=[Point(607590, 3327630)], crs=32650).to_file(expected)
    gpd.GeoDataFrame({"id": [1]}, geometry=[Point(1, 1)], crs=32650).to_file(actual)
    contract = {
        "type": "Vector",
        "required_fields": ["id"],
        "key_fields": ["id"],
        "crs": "EPSG:32650",
    }
    result = compare_artifact(actual, expected, contract)
    assert result["fields"]["id"]
    assert not result["geometry_equal"]
