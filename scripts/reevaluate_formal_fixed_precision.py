"""Offline, disclosed geometry-tolerance correction; never rewrites raw outcomes.

Uses the unchanged public coordinate-distance tolerance to bound the area swept
by displaced polygon boundaries. Does not execute generated programs or call a model.
"""

import argparse
import csv
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely import set_precision

from geosdk.catalog import file_sha256
from geosdk_experiments.benchmark_evaluation import compare_artifact, named_paths, output_suffix
from geosdk_experiments.bundle import empty_directory, inside, read_json, write_json
from geosdk_experiments.runner import load_plan


def compare_corrected(actual, reference, contract):
    if contract["type"] == "NamedResults":
        a, e = named_paths(actual, contract), named_paths(reference, contract)
        children = {
            key: compare_corrected(a[key], e[key], value)
            for key, value in contract["results"].items()
        }
        return {"passed": all(v["passed"] for v in children.values()), "results": children}
    base = compare_artifact(actual, reference, contract)
    if contract["type"] != "Vector" or not base.get("structure_equal") or "fields" not in base:
        return base
    a, e = gpd.read_file(actual), gpd.read_file(reference)
    keys = contract["key_fields"]
    a, e = a.sort_values(keys).reset_index(drop=True), e.sort_values(keys).reset_index(drop=True)
    epsilon = contract.get("geometry_distance_atol", 1e-7)
    area_atol = contract.get("geometry_area_atol", 1e-6)
    valid = not a.geometry.isna().any() and a.geometry.is_valid.all()
    if not valid or e.geometry.isna().any() or not e.geometry.is_valid.all():
        return base
    if not np.array_equal(a.geometry.is_empty.to_numpy(), e.geometry.is_empty.to_numpy()):
        return base
    precision = epsilon / 10
    a.geometry = set_precision(a.geometry.to_numpy(), precision)
    e.geometry = set_precision(e.geometry.to_numpy(), precision)
    comparisons = []
    for actual_geometry, reference_geometry in zip(a.geometry, e.geometry):
        if actual_geometry is None or actual_geometry.is_empty != reference_geometry.is_empty:
            valid = False
            continue
        if actual_geometry.is_empty:
            continue
        equal = actual_geometry.equals(reference_geometry)
        distance = 0.0 if equal else float(actual_geometry.hausdorff_distance(reference_geometry))
        area = (
            0.0 if equal else float(actual_geometry.symmetric_difference(reference_geometry).area)
        )
        limit = (
            area_atol
            + epsilon * (actual_geometry.length + reference_geometry.length)
            + 2 * math.pi * epsilon**2
        )
        okay = np.isfinite(distance) and distance <= epsilon and area <= limit
        comparisons.append(
            {
                "distance": distance,
                "area_difference": area,
                "area_limit": float(limit),
                "passed": bool(okay),
            }
        )
    geometry = bool(valid and all(c["passed"] for c in comparisons))
    return {
        **base,
        "passed": bool(geometry and all(base["fields"].values())),
        "raw_geometry_equal": base["geometry_equal"],
        "geometry_equal": geometry,
        "geometry_correction": "fixed_precision_boundary_band_v2",
        "coordinate_distance_limit_unchanged": epsilon,
        "comparison_precision": precision,
        "normalization": "Both valid geometries normalized in memory; files and attributes unchanged",
        "geometry_pairs": comparisons,
    }


def reevaluate(plan_path, policy_path, output, *, bundle_path=None):
    root, policy_path = Path(plan_path).resolve(), Path(policy_path).resolve()
    plan, document, _ = load_plan(root, require_current_source=False, bundle_path=bundle_path)
    policy = read_json(policy_path)
    if policy["id"] != "fixed_precision_boundary_band_v2" or not policy["user_authorized"]:
        raise ValueError("Expected the recorded, user-authorized correction policy")
    if (
        file_sha256(policy_path)
        != policy_path.with_suffix(".sha256").read_text(encoding="ascii").strip()
    ):
        raise ValueError("Reevaluation policy changed")
    files = [root / "episodes" / e["id"] / "episode.json" for e in plan["episodes"]]
    if not all(p.is_file() for p in files):
        raise ValueError("Wait for all planned episodes; no selective interim reevaluation")
    output = empty_directory(output)
    tasks = {t["id"]: t for t in document["tasks"]}
    bundle = Path(bundle_path if bundle_path is not None else plan["bundle"])
    rows, details, raw_hashes = [], [], {}
    for file in files:
        record = read_json(file)
        raw_hashes[file.relative_to(root).as_posix()] = file_sha256(file)
        raw = record["final_attempt"]
        task = tasks[record["task_id"]]
        number = raw["attempt"]
        attempt = file.parent / f"attempt-{number:02d}"
        outcome = attempt / "outcome.json"
        raw_hashes[outcome.relative_to(root).as_posix()] = file_sha256(outcome)
        actual = attempt / "outputs" / ("result" + output_suffix(task["output_type"]))
        reference = inside(bundle, task["reference_path"])
        result = {
            "passed": False,
            "reason": "No valid delivered artifact; original stage failure retained",
        }
        if raw["output_success"]:
            try:
                result = compare_corrected(
                    actual, reference, read_json(inside(bundle, task["output_contract_path"]))
                )
            except Exception as exc:
                result = {"passed": False, "error": "EVALUATION_READ_ERROR", "reason": str(exc)}
        corrected = bool(raw["execution_success"] and raw["output_success"] and result["passed"])
        row = {
            "episode_id": record["id"],
            "task_id": record["task_id"],
            "arm": record["arm"],
            "repetition": record["repetition"],
            "raw_correct": record["correct"],
            "reevaluated_correct": corrected,
            "changed": corrected != record["correct"],
            "infrastructure_error": record["infrastructure_error"],
        }
        rows.append(row)
        details.append(
            {**row, "original_evaluation": raw.get("evaluation"), "reevaluation": result}
        )
    if any(file_sha256(inside(root, p)) != digest for p, digest in raw_hashes.items()):
        raise ValueError("Raw outcome changed during offline reevaluation")
    per_task = []
    for task in document["tasks"]:
        for arm in plan["config"]["arms"]:
            selected = [r for r in rows if r["task_id"] == task["id"] and r["arm"] == arm]
            per_task.append(
                {
                    "task_id": task["id"],
                    "arm": arm,
                    "repetitions": len(selected),
                    "raw_correct": sum(r["raw_correct"] for r in selected),
                    "reevaluated_correct": sum(r["reevaluated_correct"] for r in selected),
                    "reevaluated_accuracy": sum(r["reevaluated_correct"] for r in selected)
                    / len(selected),
                }
            )
    summary = {
        "scope": "All episodes, offline evaluator correction authorized after run; raw scores retained",
        "policy": policy,
        "policy_sha256": file_sha256(policy_path),
        "reevaluator_sha256": file_sha256(Path(__file__)),
        "plan_sha256": (root / "plan.sha256").read_text(),
        "real_model_calls": 0,
        "generated_program_executions": 0,
        "episodes": len(rows),
        "raw_outcomes_unchanged": True,
        "raw_outcome_hashes": raw_hashes,
        "changed_episodes": [r["episode_id"] for r in rows if r["changed"]],
        "arms": {},
        "per_task": per_task,
    }
    for arm in plan["config"]["arms"]:
        selected = [r for r in rows if r["arm"] == arm]
        task_means = [t["reevaluated_accuracy"] for t in per_task if t["arm"] == arm]
        summary["arms"][arm] = {
            "episodes": len(selected),
            "raw_correct": sum(r["raw_correct"] for r in selected),
            "reevaluated_correct": sum(r["reevaluated_correct"] for r in selected),
            "macro_accuracy": float(np.mean(task_means)),
            "infrastructure_errors": sum(r["infrastructure_error"] for r in selected),
        }
    write_json(output / "summary.json", summary)
    write_json(output / "details.json", details)
    for name, records in (("episodes.csv", rows), ("per_task.csv", per_task)):
        with (output / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--bundle", help="Relocated copy of the original frozen task bundle")
    parser.add_argument("--policy", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = reevaluate(args.plan, args.policy, args.output, bundle_path=args.bundle)
    print(
        {
            "episodes": result["episodes"],
            "arms": result["arms"],
            "changed": result["changed_episodes"],
        }
    )
