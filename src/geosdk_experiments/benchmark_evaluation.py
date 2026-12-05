"""Generic offline artifact comparison driven by a public structure contract."""

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio

from geosdk.errors import GeoError


def named_paths(path, contract):
    path = Path(path).resolve()
    mapping = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(mapping, dict) or set(mapping) != set(contract["results"]):
        raise GeoError("OUTPUT_NAMES", "Named output keys disagree with contract")
    result = {}
    for name, relative in mapping.items():
        if not isinstance(relative, str) or Path(relative).is_absolute():
            raise GeoError("OUTPUT_PATH", "Named artifact paths must be relative")
        candidate = (path.parent / relative).resolve()
        if (
            not candidate.is_relative_to(path.parent)
            or not candidate.is_file()
            or candidate.is_symlink()
        ):
            raise GeoError(
                "OUTPUT_PATH", "Named artifact path escapes output directory or is absent"
            )
        result[name] = candidate
    return result


def _fields_equal(actual, expected, numeric_atol, numeric_rtol):
    missing_a, missing_e = pd.isna(actual), pd.isna(expected)
    if not np.array_equal(missing_a, missing_e):
        return False
    actual, expected = actual[~missing_a], expected[~missing_e]
    if pd.api.types.is_numeric_dtype(expected):
        try:
            return bool(
                np.allclose(
                    actual.to_numpy(dtype=float),
                    expected.to_numpy(dtype=float),
                    atol=numeric_atol,
                    rtol=numeric_rtol,
                    equal_nan=False,
                )
            )
        except (TypeError, ValueError):
            return False
    return actual.tolist() == expected.tolist()


def compare_artifact(actual, expected, contract):
    actual, expected = Path(actual), Path(expected)
    atol, rtol = contract.get("numeric_atol", 1e-8), contract.get("numeric_rtol", 1e-9)
    if contract["type"] == "NamedResults":
        a, e = named_paths(actual, contract), named_paths(expected, contract)
        results = {
            name: compare_artifact(a[name], e[name], c) for name, c in contract["results"].items()
        }
        return {"passed": all(r["passed"] for r in results.values()), "results": results}
    if contract["type"] == "Raster":
        with rasterio.open(actual) as a, rasterio.open(expected) as e:
            av, ev = a.read(masked=True), e.read(masked=True)
            grid = (a.crs, a.transform, a.shape, a.descriptions) == (
                e.crs,
                e.transform,
                e.shape,
                e.descriptions,
            )
            grid = grid and list(a.descriptions) == contract.get("bands", list(e.descriptions))
            if contract.get("crs"):
                grid = grid and a.crs == rasterio.crs.CRS.from_user_input(contract["crs"])
            masks = np.array_equal(np.ma.getmaskarray(av), np.ma.getmaskarray(ev))
            values = masks and np.allclose(av.compressed(), ev.compressed(), atol=atol, rtol=rtol)
            maximum = (
                float(np.max(np.abs(av.compressed() - ev.compressed()), initial=0))
                if masks
                else None
            )
            return {
                "passed": bool(grid and masks and values),
                "grid_and_bands_equal": grid,
                "mask_equal": masks,
                "values_equal": bool(values),
                "max_abs_error": maximum,
            }
    vector = contract["type"] == "Vector"
    if vector:
        if len(pyogrio.list_layers(actual)) != 1:
            return {"passed": False, "error": "OUTPUT_LAYER_COUNT"}
        a, e = gpd.read_file(actual), gpd.read_file(expected)
        crs = a.crs == e.crs
        if contract.get("crs"):
            crs = crs and a.crs == contract["crs"]
        fields = set(a.columns) - {a.geometry.name}
        reference_fields = set(e.columns) - {e.geometry.name}
    else:
        ar, er = (
            json.loads(actual.read_text(encoding="utf-8")),
            json.loads(expected.read_text(encoding="utf-8")),
        )
        if not isinstance(ar, list) or not all(isinstance(r, dict) for r in ar):
            return {"passed": False, "error": "OUTPUT_TABLE_FORMAT"}
        a, e = pd.DataFrame(ar), pd.DataFrame(er)
        crs, fields, reference_fields = True, set(a.columns), set(e.columns)
        if any(set(r) != set(contract["required_fields"]) for r in ar):
            return {"passed": False, "error": "OUTPUT_TABLE_FIELDS"}
    structure = (
        fields == reference_fields == set(contract["required_fields"]) and len(a) == len(e) and crs
    )
    report = {
        "passed": False,
        "structure_equal": structure,
        "rows": len(a),
        "reference_rows": len(e),
    }
    if not structure:
        report.update(
            error="OUTPUT_STRUCTURE",
            missing_fields=sorted(reference_fields - fields),
            extra_fields=sorted(fields - reference_fields),
        )
        return report
    keys = contract["key_fields"]
    if a.duplicated(keys).any() or e.duplicated(keys).any():
        return {**report, "error": "OUTPUT_DUPLICATE_KEYS"}
    a, e = a.sort_values(keys).reset_index(drop=True), e.sort_values(keys).reset_index(drop=True)
    exact = set(contract.get("exact_fields", []))
    comparisons = {
        f: _fields_equal(a[f], e[f], 0 if f in exact else atol, 0 if f in exact else rtol)
        for f in reference_fields
    }
    report["fields"] = comparisons
    geometry = True
    if vector:
        geometry = not a.geometry.isna().any() and a.geometry.is_valid.all()
        distances, areas = [], []
        for x, y in zip(a.geometry, e.geometry):
            if x is None or x.is_empty != y.is_empty:
                geometry = False
                continue
            if x.is_empty or x.equals(y):
                distances.append(0.0)
                areas.append(0.0)
            else:
                distances.append(float(x.hausdorff_distance(y)))
                areas.append(float(x.symmetric_difference(y).area))
        max_distance, max_area = max(distances, default=0), max(areas, default=0)
        geometry = bool(
            geometry
            and np.isfinite(max_distance)
            and max_distance <= contract.get("geometry_distance_atol", 1e-7)
            and max_area <= contract.get("geometry_area_atol", 1e-6)
        )
        report.update(
            geometry_equal=geometry,
            max_geometry_distance=max_distance,
            max_geometry_difference_area=max_area,
        )
    report["passed"] = bool(all(comparisons.values()) and geometry)
    return report


def verify_artifact_contract(path, contract):
    comparison = compare_artifact(path, path, contract)
    if not comparison["passed"]:
        raise GeoError(
            "REFERENCE_OUTPUT_CONTRACT",
            "Reference disagrees with public contract",
            comparison=comparison,
        )


def output_suffix(kind):
    return {"Raster": ".tif", "Vector": ".gpkg", "Table": ".json", "NamedResults": ".json"}[kind]


def delivery_files(path, contract):
    """Validate file delivery only; never check analytical results for model feedback."""
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 250_000_000:
        raise GeoError("OUTPUT_CONTRACT", "Output file missing or exceeds 250MB")
    kind = contract["type"]
    if kind == "NamedResults":
        if path.stat().st_size > 1_000_000:
            raise GeoError("OUTPUT_CONTRACT", "Named output JSON is too large")
        files = [path]
        for name, child in named_paths(path, contract).items():
            files.extend(delivery_files(child, contract["results"][name]))
        if sum(p.stat().st_size for p in set(files)) > 250_000_000:
            raise GeoError("OUTPUT_CONTRACT", "Combined outputs exceed 250MB")
        return files
    if kind == "Table":
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise GeoError("OUTPUT_CONTRACT", "Write a JSON array of row objects")
        return [path]
    with path.open("rb") as stream:
        signature = stream.read(16)
    okay = (
        signature[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
        if kind == "Raster"
        else signature == b"SQLite format 3\x00"
    )
    sidecar = any(
        Path(str(path) + suffix).exists() for suffix in (".msk", ".aux.xml", ".ovr", "-wal", "-shm")
    )
    if not okay or sidecar:
        raise GeoError(
            "OUTPUT_CONTRACT", "Write a self-contained GeoTIFF/GeoPackage without sidecars"
        )
    return [path]
