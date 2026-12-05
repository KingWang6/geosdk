import geopandas as gpd
import numpy as np
import pytest
from affine import Affine
from shapely.geometry import Point, box

from geosdk import GeoError, GeoProgram
from geosdk.language import compile_source
from geosdk.operations import center_membership, horn, polygonize, zonal_centers
from geosdk.runtime import Executor
from geosdk.validation import validate_graph
from geosdk.values import RasterValue


def image(data, transform=None, bands=None):
    return RasterValue(
        np.ma.masked_invalid(np.ma.array(data, dtype=float)),
        transform or Affine(1, 0, 0, 0, -1, 1),
        "EPSG:4326",
        bands or ["z"],
    )


def test_conditions_preserve_missing_and_reclassify_equal_boundaries(catalog, tmp_path):
    p = GeoProgram()
    ndvi = p.raster("demo:image").normalized_difference("B8", "B4")
    classification = ndvi.reclassify([0.5, 0.75], [1.0, 2.0, 3.0])
    result = classification.where(ndvi.compare("lt", 0.75), 9.0).mask(ndvi.compare("ge", 0.5))
    report = Executor(catalog).execute(p.compile(result), tmp_path / "conditions")
    import rasterio

    with rasterio.open(tmp_path / "conditions" / report["outputs"]["result"]["path"]) as ds:
        values = ds.read(1, masked=True)
        assert values.count() == 14
        assert set(values.compressed()) == {3.0, 9.0}
        assert values.mask[0, 0] and values.mask[3, 3]


@pytest.mark.parametrize(
    "transform", [Affine(30, 0, 0, 0, -30, 210), Affine(20, 10, 4, 10, -20, 300)]
)
def test_horn_plane_direction_rotation_and_nodata(transform):
    rows, cols = np.mgrid[:7, :7]
    x = transform.a * (cols + 0.5) + transform.b * (rows + 0.5) + transform.c
    y = transform.d * (cols + 0.5) + transform.e * (rows + 0.5) + transform.f
    elevation = image([(x + 2 * y)], transform, ["z"])
    slope = horn(elevation, "z", "slope", 1).data[0]
    aspect = horn(elevation, "z", "aspect", 1).data[0]
    assert slope.count() == 25
    assert slope.compressed() == pytest.approx(np.full(25, np.degrees(np.arctan(np.sqrt(5)))))
    assert aspect.compressed() == pytest.approx(np.full(25, 206.565051177078))
    elevation.data[0, 3, 3] = np.ma.masked
    assert horn(elevation, "z", "slope", 1).data.count() == 16
    flat = image([np.zeros((5, 5))], transform, ["z"])
    assert set(horn(flat, "z", "aspect", 1).data.compressed()) == {0.0}


def test_pixel_centers_cover_boundaries_and_first_row_ownership():
    raster = image([[[10, 20, 30]]])
    a, b = box(0, 0, 1.5, 1), box(1.5, 0, 3, 1)
    assert center_membership(raster, a).tolist() == [[True, True, False]]
    zones = gpd.GeoDataFrame({"group": [0, 0, 1], "geometry": [a, b, a]}, crs=raster.crs)
    result = zonal_centers(
        raster,
        zones,
        {"band": "z", "statistics": ["count", "mean"], "prefix": "s", "exclusive_by": "group"},
    )
    assert result.s_count.tolist() == [2, 1, 2]
    assert result.s_mean.tolist() == [15.0, 30.0, 15.0]
    empty = gpd.GeoDataFrame(geometry=[box(30, 30, 40, 40)], crs=raster.crs)
    result = zonal_centers(
        raster,
        empty,
        {"band": "z", "statistics": ["count", "mean"], "prefix": "s", "exclusive_by": None},
    )
    assert result.s_count.tolist() == [0] and result.s_mean.tolist() == [None]


def test_polygonize_keeps_holes_zero_and_disconnected_parts():
    data = np.array([[1, 1, 1, 0], [1, -1, 1, 0], [1, 1, 1, 0], [0, 0, 0, 1]])
    labels = image([data], Affine(10, 0, 0, 0, -10, 40))
    values = image([np.full((4, 4), 7.0)], labels.transform)
    p = {"band": "z", "code_field": "code", "mean_field": "mean", "area_field": "area"}
    result = polygonize(labels, p, values).set_index("code")
    assert result.pixel_count.to_dict() == {-1: 1, 0: 6, 1: 9}
    assert result.loc[1].geometry.area == 900
    assert result.loc[1].geometry.geom_type == "MultiPolygon"
    assert sum(len(g.interiors) for g in result.loc[1].geometry.geoms) == 1
    assert set(result["mean"]) == {7.0}
    labels.data.mask = np.ones(labels.data.shape, dtype=bool)
    assert polygonize(labels, p, values).empty


def test_new_methods_build_same_native_and_restricted_graph():
    source = """a = geo.raster("a")
c = a.abs().compare("gt", 0.000001)
result = a.mask(c).reclassify([0.2, 0.5], [1.0, 2.0, 3.0])
"""
    p = GeoProgram()
    a = p.raster("a")
    native = p.compile(a.mask(a.abs().compare("gt", 1e-6)).reclassify([0.2, 0.5], [1.0, 2.0, 3.0]))
    assert native.canonical_json() == compile_source(source).canonical_json()
    graph = native.model_copy(deep=True)
    comparison = next(n for n in graph.nodes if n.operator == "geo:raster.compare:v1")
    comparison.inputs["other"] = comparison.inputs["image"]
    with pytest.raises(GeoError, match="exactly one"):
        validate_graph(graph)


@pytest.mark.parametrize(
    "source",
    [
        'result = geo.raster("a").reclassify([0.5, 0.2], [1.0, 2.0, 3.0])',
        'result = geo.raster("a").reclassify([0.5], [1.0])',
        'result = geo.raster("a").compare("python", 1)',
        'result = geo.vector("a").rings([300.0, 100.0])',
        'result = geo.raster("a").terrain("slope").data()',
    ],
)
def test_new_contracts_reject_invalid_parameters_and_arbitrary_access(source):
    with pytest.raises(GeoError):
        compile_source(source)


def test_rings_and_clipping_do_not_require_metric_crs(catalog, tmp_path):
    from geosdk.operations import execute_extension

    points = gpd.GeoDataFrame({"source_id": [4], "geometry": [Point(0, 0)]}, crs=4326)
    rings = execute_extension("vector.rings", {"collection": points}, {"radii": [0.01, 0.02]})
    assert rings.ring_id.tolist() == [1, 2]
    assert rings.outer_distance.tolist() == [0.01, 0.02]
    assert sum(g.area for g in rings.geometry) == pytest.approx(
        Point(0, 0).buffer(0.02, quad_segs=16).area
    )
    outside = gpd.GeoDataFrame(geometry=[box(10, 10, 20, 20)], crs=4326)
    clipped = execute_extension("vector.clip", {"collection": rings, "zones": outside}, {})
    assert len(clipped) == 2 and clipped.geometry.is_empty.all()
