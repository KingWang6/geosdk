import json

import geopandas as gpd
import pytest
from shapely.geometry import Point

from scripts.verify_station_pilot import verify


@pytest.mark.parametrize("radius,correct", [(500, True), (600, False)])
def test_independent_buffer_verifier_checks_radius(tmp_path, radius, correct):
    source = gpd.GeoDataFrame({"name": ["test"]}, geometry=[Point(118.8, 32)], crs="EPSG:4326")
    source_path = tmp_path / "source.gpkg"
    source.to_file(source_path, driver="GPKG", engine="pyogrio", index=False)
    result = source.to_crs("EPSG:32650")
    result["source_row"] = [0]
    result.geometry = result.buffer(radius)
    result_path = tmp_path / "result.gpkg"
    result.to_file(result_path, driver="GPKG", engine="pyogrio", index=False)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "outputs": {"result": {"type": "Vector", "path": result_path.name}},
                "graph_sha256": "test",
            }
        )
    )
    checked = verify(manifest, source_path)
    assert checked["correct"] == correct
    if not correct:
        assert checked["maximum_vertex_radius_error_m"] == pytest.approx(100)
