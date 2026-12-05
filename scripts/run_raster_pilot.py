"""Prepare immutable pilot copies, run author SDK programs, and compare independent references.

No model calls. Refuses nonempty outputs. Original experiment data are never overwritten.
"""

import argparse
import json
import shutil
from pathlib import Path

import geopandas as gpd
import numpy as np

from geosdk.catalog import Catalog, file_sha256
from geosdk.language import compile_source
from geosdk.models import CatalogDocument, RasterMetadata, Resource, VectorMetadata
from geosdk.runtime import Executor, describe_raster, describe_vector
from geosdk.validation import validate_graph
from geosdk_experiments.pilot_evaluation import (
    GEOMETRY_AREA_ATOL,
    GEOMETRY_DISTANCE_ATOL,
    NUMERIC_ATOL,
    NUMERIC_RTOL,
)
from geosdk_experiments.pilot_evaluation import (
    compare as compare,
)

if __package__:
    from .raster_pilot_programs import PROGRAMS
    from .reference_raster_pilot import reference
else:
    from raster_pilot_programs import PROGRAMS
    from reference_raster_pilot import reference

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "research/task_redesign_v3"


def write_json(path, payload):
    Path(path).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def prepare(root, design):
    data_root = ROOT / "data"
    folder = root / "resources"
    folder.mkdir()
    needed = set().union(*(set(t["inputs"]) for t in design["tasks"] if t["id"] in PROGRAMS))
    resources, records, paths = [], [], {}
    for item in design["resources"]:
        if item["id"] not in needed:
            continue
        alias = item["id"]
        source = data_root / item["source_path"]
        before = file_sha256(source)
        if "sha256" in item and before != item["sha256"]:
            raise ValueError(f"Input differs from task design: {source}")
        trace = {"id": alias, "original": str(source.relative_to(ROOT)), "source_sha256": before}
        if source.suffix.lower() == ".tif":
            path = folder / f"{alias}.tif"
            shutil.copy2(source, path)
            assert file_sha256(path) == before
            metadata = {"raster": RasterMetadata(**describe_raster(path))}
            kind = "Raster"
        else:
            original = gpd.read_file(source, engine="pyogrio")
            frame = original.copy()
            if alias == "aoi_nj":
                frame = frame.loc[frame["site"] == "nanjing_jiangning"].copy()
                assert len(frame) == 1
                trace["explicit_selector"] = {"site": "nanjing_jiangning"}
                trace["public_properties"] = ["site"]
                trace["omitted_metadata_properties"] = [
                    c for c in frame.columns if c not in ("site", frame.geometry.name)
                ]
                frame = frame[["site", frame.geometry.name]].copy()
            if alias == "metro":
                assert "source_id" not in frame
                frame.insert(0, "source_id", np.arange(len(frame), dtype="int64"))
                trace["source_id"] = "zero-based original row order; all stations retained"
                trace["source_bundle"] = [
                    {"path": str(p.relative_to(ROOT)), "sha256": file_sha256(p)}
                    for p in sorted(source.parent.glob(source.stem + ".*"))
                ]
            path = folder / f"{alias}.gpkg"
            frame.to_file(path, layer="input", driver="GPKG", engine="pyogrio", index=False)
            roundtrip = gpd.read_file(path, engine="pyogrio")
            assert frame.crs == roundtrip.crs
            assert list(frame.geometry.to_wkb()) == list(roundtrip.geometry.to_wkb())
            for col in frame.columns.drop(frame.geometry.name):
                assert (
                    frame[col].reset_index(drop=True).equals(roundtrip[col].reset_index(drop=True))
                ), col
            trace.update(
                source_rows=len(original),
                prepared_rows=len(frame),
                geometry_and_retained_properties_unchanged=True,
            )
            metadata = {"vector": VectorMetadata(**describe_vector(path))}
            kind = "Vector"
        assert before == file_sha256(source)
        digest = file_sha256(path)
        trace.update(prepared=str(path.relative_to(root)), prepared_sha256=digest)
        resources.append(
            Resource(
                id=alias,
                type=kind,
                revision=f"pilot-{digest[:16]}",
                path=path.relative_to(root).as_posix(),
                title=alias,
                sha256=digest,
                **metadata,
            )
        )
        records.append(trace)
        paths[alias] = path
    assert needed == set(paths)
    document = CatalogDocument(resources=resources)
    (root / "catalog.json").write_text(document.model_dump_json(indent=2), encoding="utf-8")
    write_json(
        root / "preparation.json",
        {
            "design_sha256": file_sha256(DESIGN / "tasks.json"),
            "resources": records,
            "note": "No reprojection, geometry repair, deduplication or station preselection during preparation.",
        },
    )
    return document, paths


def run(output):
    root = Path(output).resolve()
    if root == ROOT / "data" or ROOT / "data" in root.parents:
        raise ValueError("Pilot output must be outside original data")
    if root.exists() and any(root.iterdir()):
        raise ValueError("Pilot output directory must be empty; use a new run directory")
    root.mkdir(parents=True, exist_ok=True)
    design = json.loads((DESIGN / "tasks.json").read_text(encoding="utf-8"))
    document, paths = prepare(root, design)
    (root / "tasks").mkdir()
    (root / "author_only").mkdir()
    reports = []
    for task_id, source in PROGRAMS.items():
        task = next(t for t in design["tasks"] if t["id"] == task_id)
        folder = root / "tasks" / task_id
        folder.mkdir()
        scoped = CatalogDocument(
            resources=[
                r.model_copy(update={"path": "../../" + r.path})
                for r in document.resources
                if r.id in task["inputs"]
            ]
        )
        catalog_path = folder / "catalog.json"
        catalog_path.write_text(scoped.model_dump_json(indent=2), encoding="utf-8")
        (folder / "program.geo.py").write_text(source, encoding="utf-8")
        shutil.copyfile(DESIGN / "task_prompts" / f"{task_id}.txt", folder / "task.txt")
        catalog = Catalog.from_file(catalog_path)
        graph = validate_graph(compile_source(source), catalog)
        manifest = Executor(catalog).execute(graph, folder / "sdk-results")
        output_info = manifest["outputs"]["result"]
        actual = folder / "sdk-results" / output_info["path"]
        expected = reference(
            task_id, {k: paths[k] for k in task["inputs"]}, root / "author_only" / task_id
        )
        comparison = compare(actual, expected, task_id)
        report = {
            "task_id": task_id,
            "provenance": "author_written_sdk_program_not_llm",
            "graph_nodes": len(graph.nodes),
            "processing_nodes": sum(not n.operator.endswith(".load:v1") for n in graph.nodes),
            "graph_sha256": manifest["graph_sha256"],
            "sdk_elapsed_s": manifest["elapsed_s"],
            "reference_path": str(expected.relative_to(root)),
            "reference_sha256": file_sha256(expected),
            "comparison": comparison,
        }
        write_json(folder / "evaluation.json", report)
        reports.append(report)
        print(
            f"{task_id}: {'PASS' if comparison['passed'] else 'FAIL'}; {len(graph.nodes)} graph nodes",
            flush=True,
        )
    report = {
        "scope": "four-task engineering pilot, not formal model experiment",
        "tasks": reports,
        "all_passed": all(r["comparison"]["passed"] for r in reports),
        "formal_llm_calls": 0,
        "benchmark_frozen": False,
        "tolerances": {
            "integer_counts_and_raster_codes": "exact",
            "numeric_atol": NUMERIC_ATOL,
            "numeric_rtol": NUMERIC_RTOL,
            "geometry_difference_area_atol_m2": GEOMETRY_AREA_ATOL,
            "geometry_distance_atol_m": GEOMETRY_DISTANCE_ATOL,
        },
        "reference_scope": "Independently authored workflow and terrain arithmetic; shares GIS libraries and input snapshot; not externally validated environmental ground truth.",
        "implementation_files": {
            str(p.relative_to(ROOT)): file_sha256(p)
            for p in (
                Path(__file__),
                Path(__file__).with_name("reference_raster_pilot.py"),
                Path(__file__).with_name("raster_pilot_programs.py"),
            )
        },
    }
    write_json(root / "report.json", report)
    if not report["all_passed"]:
        raise SystemExit("Pilot comparison failed; inspect per-task evaluation.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(args.output)
