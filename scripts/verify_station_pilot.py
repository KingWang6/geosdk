"""用坐标变换和解析圆几何性质离线检查缓冲结果，不调用 SDK 算子。"""

import argparse
import json
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
from pyproj import CRS, Transformer


def verify(manifest_path, source_path):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    item = manifest["outputs"]["result"]
    if item["type"] != "Vector":
        return {"correct": False, "issues": ["Expected Vector output"]}
    result = gpd.read_file(manifest_path.parent / item["path"], engine="pyogrio")
    source = gpd.read_file(source_path, engine="pyogrio")
    issues = []
    if result.crs is None or CRS.from_user_input(result.crs) != CRS.from_epsg(32650):
        issues.append("Output CRS must be EPSG:32650")
    expected_fields = {"source_row", "name", result.geometry.name}
    if set(result.columns) != expected_fields:
        issues.append("Output must retain exactly source_row/name and geometry")
        return {"correct": False, "issues": issues}
    if len(result) != len(source):
        issues.append("Output row count differs")
    if (
        "source_row" not in result
        or result.source_row.duplicated().any()
        or set(result.source_row) != set(range(len(source)))
    ):
        issues.append("Station row mapping differs")
        return {"correct": False, "issues": issues}
    transform = Transformer.from_crs(source.crs, "EPSG:32650", always_xy=True)
    x, y = transform.transform(source.geometry.x.to_numpy(), source.geometry.y.to_numpy())
    max_radius_error, max_center_error, max_area_error = 0.0, 0.0, 0.0
    for _, row in result.iterrows():
        index = int(row.source_row)
        polygon = row.geometry
        if row["name"] != source.iloc[index]["name"]:
            issues.append(f"Attribute changed at source row {index}")
        if (
            polygon is None
            or polygon.geom_type != "Polygon"
            or polygon.is_empty
            or not polygon.is_valid
            or len(polygon.interiors)
        ):
            issues.append(f"Invalid buffer geometry at source row {index}")
            continue
        coords = np.asarray(polygon.exterior.coords)
        distances = np.hypot(coords[:, 0] - x[index], coords[:, 1] - y[index])
        radius_error = float(np.max(np.abs(distances - 500.0)))
        center_error = math.hypot(polygon.centroid.x - x[index], polygon.centroid.y - y[index])
        area_error = abs(polygon.area / (math.pi * 500**2) - 1)
        max_radius_error = max(max_radius_error, radius_error)
        max_center_error = max(max_center_error, center_error)
        max_area_error = max(max_area_error, area_error)
        if radius_error > 1e-6 or center_error > 1e-6 or area_error > 0.002:
            issues.append(f"Buffer radius/center/area differs at source row {index}")
    return {
        "correct": not issues,
        "issues": issues,
        "features": len(result),
        "expected_radius_m": 500,
        "maximum_vertex_radius_error_m": max_radius_error,
        "maximum_centroid_error_m": max_center_error,
        "maximum_relative_circle_area_error": max_area_error,
        "circle_area_tolerance": 0.002,
        "summed_polygon_area_km2": float(result.area.sum() / 1e6),
        "union_polygon_area_km2": float(result.geometry.union_all().area / 1e6),
        "scope": "Checks per-station projected Euclidean buffer mathematics and attributes; does not verify source location accuracy or travel-time accessibility",
        "graph_sha256": manifest["graph_sha256"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    target = Path(args.output)
    if target.exists():
        raise ValueError("Verification output already exists")
    result = verify(args.manifest, args.source)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["correct"] else 1)
