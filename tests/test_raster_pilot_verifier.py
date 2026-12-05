import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from scripts.run_raster_pilot import compare


@pytest.mark.parametrize("fault", [None, "code", "mask", "grid", "band"])
def test_raster_verifier_rejects_wrong_codes_masks_and_metadata(tmp_path, fault):
    def write(path, changed=False):
        data = np.array([[11.0, 22.0], [33.0, np.nan]])
        if changed and fault == "code":
            data[0, 0] = 12
        if changed and fault == "mask":
            data[1, 1] = 0
        transform = from_origin(10 if changed and fault == "grid" else 0, 20, 10, 10)
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=2,
            height=2,
            count=1,
            dtype="float64",
            crs=32650,
            transform=transform,
            nodata=np.nan,
        ) as ds:
            ds.write(data, 1)
            ds.set_band_description(
                1, "wrong" if changed and fault == "band" else "ndvi_transition"
            )

    actual, expected = tmp_path / "actual.tif", tmp_path / "expected.tif"
    write(actual, True)
    write(expected)
    assert compare(actual, expected, "R01")["passed"] == (fault is None)


@pytest.mark.parametrize(
    "fault", [None, "count", "mean", "id", "geometry", "duplicate", "missing_key"]
)
def test_vector_verifier_rejects_wrong_values_keys_and_geometry(tmp_path, fault):
    expected = gpd.GeoDataFrame(
        {"source_id": [3], "n_pair": [5], "may_mean": [0.5], "geometry": [box(0, 0, 10, 10)]},
        crs=32650,
    )
    actual = expected.copy()
    if fault == "count":
        actual.loc[0, "n_pair"] = 6
    elif fault == "mean":
        actual.loc[0, "may_mean"] = 0.6
    elif fault == "id":
        actual.loc[0, "source_id"] = 2
    elif fault == "geometry":
        actual.loc[0, "geometry"] = box(1, 0, 11, 10)
    elif fault == "duplicate":
        actual = gpd.pd.concat([actual, actual], ignore_index=True)
    elif fault == "missing_key":
        actual = actual.rename(columns={"source_id": "different_name"})
    a, e = tmp_path / "actual.gpkg", tmp_path / "expected.gpkg"
    actual.to_file(a, driver="GPKG", index=False)
    expected.to_file(e, driver="GPKG", index=False)
    assert compare(a, e, "R03")["passed"] == (fault is None)


def test_single_layer_contract_is_checked(tmp_path):
    frame = gpd.GeoDataFrame({"source_id": [1]}, geometry=[box(0, 0, 1, 1)], crs=32650)
    actual, expected = tmp_path / "actual.gpkg", tmp_path / "expected.gpkg"
    frame.to_file(actual, layer="first", driver="GPKG", index=False)
    frame.to_file(actual, layer="second", driver="GPKG", index=False)
    frame.to_file(expected, driver="GPKG", index=False)
    result = compare(actual, expected, "R03", output_contract={"type": "Vector"})
    assert not result["passed"] and result["error"] == "OUTPUT_LAYER_COUNT"


def test_public_geometry_type_is_checked(tmp_path):
    from shapely.geometry import Point

    a, e = tmp_path / "actual.gpkg", tmp_path / "expected.gpkg"
    gpd.GeoDataFrame({"source_id": [1]}, geometry=[Point(0, 0)], crs=32650).to_file(
        a, driver="GPKG", index=False
    )
    gpd.GeoDataFrame({"source_id": [1]}, geometry=[box(0, 0, 1, 1)], crs=32650).to_file(
        e, driver="GPKG", index=False
    )
    result = compare(a, e, "R03", output_contract={"geometry_types": ["Polygon", "MultiPolygon"]})
    assert not result["passed"] and result["error"] == "OUTPUT_GEOMETRY_TYPE"
