"""Offline result checks for the four raster pilot tasks; never model feedback."""

import geopandas as gpd
import numpy as np
import pyogrio
import rasterio

from geosdk.errors import GeoError

NUMERIC_ATOL = 1e-8
NUMERIC_RTOL = 1e-9
GEOMETRY_AREA_ATOL = 1e-6
GEOMETRY_DISTANCE_ATOL = 1e-7


def verify_reference_contract(path, contract):
    """Benchmark preparation only; checks public output structure against its private oracle."""
    if contract["type"] == "Raster":
        with rasterio.open(path) as ds:
            okay = list(ds.descriptions) == contract["bands"]
            if contract.get("crs"):
                okay &= ds.crs == rasterio.crs.CRS.from_user_input(contract["crs"])
    else:
        layers = pyogrio.list_layers(path)
        frame = gpd.read_file(path)
        okay = len(layers) == 1 and set(frame.columns) - {frame.geometry.name} == set(
            contract["required_fields"]
        )
        if contract.get("crs"):
            okay &= frame.crs == contract["crs"]
        keys = contract.get("key_fields", [])
        if keys:
            okay &= not frame.duplicated(keys).any()
    if not okay:
        raise GeoError(
            "REFERENCE_OUTPUT_CONTRACT",
            "Reference output disagrees with its public structure contract",
        )


def compare(actual, expected, task, output_contract=None):
    if actual.suffix == ".tif":
        with rasterio.open(actual) as a, rasterio.open(expected) as e:
            av, ev = a.read(masked=True), e.read(masked=True)
            mask_same = np.array_equal(np.ma.getmaskarray(av), np.ma.getmaskarray(ev))
            values_same = mask_same and np.allclose(
                av.compressed(), ev.compressed(), atol=0, rtol=0
            )
            grid_same = (a.crs, a.transform, a.shape, a.descriptions) == (
                e.crs,
                e.transform,
                e.shape,
                e.descriptions,
            )
            return {
                "passed": bool(mask_same and values_same and grid_same),
                "mask_equal": mask_same,
                "values_exact": bool(values_same),
                "grid_and_bands_equal": grid_same,
                "grid_equal": (a.crs, a.transform, a.shape) == (e.crs, e.transform, e.shape),
                "bands_equal": a.descriptions == e.descriptions,
                "valid_cells": int(ev.count()),
            }
    if output_contract is not None and len(pyogrio.list_layers(actual)) != 1:
        return {"passed": False, "structure_equal": False, "error": "OUTPUT_LAYER_COUNT"}
    a, e = gpd.read_file(actual), gpd.read_file(expected)
    if output_contract and output_contract.get("geometry_types"):
        nonempty = a.geometry.notna() & ~a.geometry.is_empty
        if not a.loc[nonempty].geom_type.isin(output_contract["geometry_types"]).all():
            return {"passed": False, "structure_equal": False, "error": "OUTPUT_GEOMETRY_TYPE"}
    keys = {"R03": ["source_id"], "R07": ["terrain_code"], "R12": ["source_id", "ring_id"]}[task]
    structure = set(a.columns) == set(e.columns) and len(a) == len(e) and a.crs == e.crs
    result = {
        "passed": False,
        "structure_equal": bool(structure),
        "rows": len(a),
        "reference_rows": len(e),
    }
    if not structure:
        result.update(
            error="OUTPUT_STRUCTURE",
            missing_fields=sorted(set(e.columns) - set(a.columns)),
            extra_fields=sorted(set(a.columns) - set(e.columns)),
        )
        return result
    if a.duplicated(keys).any() or e.duplicated(keys).any():
        result.update(structure_equal=False, error="OUTPUT_DUPLICATE_KEYS")
        return result
    if a.geometry.isna().any() or not a.geometry.is_valid.all():
        result["geometry_valid"] = False
        return result
    a, e = a.sort_values(keys).reset_index(drop=True), e.sort_values(keys).reset_index(drop=True)
    if not np.array_equal(a[keys].to_numpy(), e[keys].to_numpy(), equal_nan=True):
        result["key_values_equal"] = False
        return result
    fields = {}
    for col in e.columns.drop(e.geometry.name):
        if col in keys or col.startswith("n_") or col in ("pixel_count", "ring_id"):
            fields[col] = bool(np.array_equal(a[col].to_numpy(), e[col].to_numpy(), equal_nan=True))
        else:
            fields[col] = bool(
                np.allclose(
                    a[col].to_numpy(dtype=float),
                    e[col].to_numpy(dtype=float),
                    atol=NUMERIC_ATOL,
                    rtol=NUMERIC_RTOL,
                    equal_nan=True,
                )
            )
    differences = [float(x.symmetric_difference(y).area) for x, y in zip(a.geometry, e.geometry)]
    empty_same = np.array_equal(a.geometry.is_empty.to_numpy(), e.geometry.is_empty.to_numpy())
    distances = [
        0.0 if x.equals(y) else float(x.hausdorff_distance(y))
        for x, y in zip(a.geometry, e.geometry)
        if not x.is_empty and not y.is_empty
    ]
    geometry_same = bool(
        empty_same
        and a.geometry.is_valid.all()
        and max(differences, default=0) <= GEOMETRY_AREA_ATOL
        and max(distances, default=0) <= GEOMETRY_DISTANCE_ATOL
    )
    result.update(
        passed=all(fields.values()) and geometry_same,
        fields=fields,
        max_geometry_difference_m2=max(differences, default=0),
        max_geometry_distance_m=max(distances, default=0),
        geometry_equal=geometry_same,
    )
    return result
