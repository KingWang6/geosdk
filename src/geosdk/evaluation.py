"""离线结果评价；这些参考值不会进入生成提示或修复反馈。"""

import json
from pathlib import Path

import geopandas as gpd
import numpy as np


def evaluate_demo(manifest, result_dir, expected_file, zones_path):
    expected = json.loads(Path(expected_file).read_text(encoding="utf-8"))
    issues = []
    try:
        output = manifest["outputs"]["result"]
        if output["type"] != "Vector":
            return {"correct": False, "issues": ["Expected a Vector output"]}
        actual = gpd.read_file(Path(result_dir) / output["path"])
        zones = gpd.read_file(zones_path)
        if (
            len(actual) != len(expected)
            or "zone" not in actual
            or actual["zone"].duplicated().any()
        ):
            return {"correct": False, "issues": ["Zone identifiers/count differ"]}
        if actual.crs != zones.crs:
            issues.append("Output CRS differs")
        reference = zones.set_index("zone")
        for _, row in actual.iterrows():
            key = row["zone"]
            if key not in expected:
                issues.append(f"Unexpected zone: {key}")
                continue
            if not row.geometry.equals_exact(reference.loc[key].geometry, tolerance=1e-8):
                issues.append(f"Geometry differs: {key}")
            for stat, target in expected[key].items():
                field = f"ndvi_{stat}"
                if field not in actual:
                    issues.append(f"Missing field: {field}")
                elif target is None:
                    if not np.isnan(row[field]):
                        issues.append(f"Expected null: {key}.{field}")
                elif not np.isclose(row[field], target, rtol=0, atol=1e-10):
                    issues.append(f"Value differs: {key}.{field}")
    except (KeyError, ValueError, TypeError) as exc:
        issues.append(str(exc))
    return {
        "correct": not issues,
        "issues": issues,
        "scope": "Synthetic 4x4 NDVI/zonal fixture only; not research benchmark evidence",
    }
