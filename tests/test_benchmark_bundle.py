import json
import shutil

import pytest

from geosdk.catalog import file_sha256
from geosdk.errors import GeoError
from geosdk_experiments.benchmark_bundle import prepare_candidate_bundle
from geosdk_experiments.bundle import read_json, verify_bundle, write_json
from geosdk_experiments.runner import ExperimentConfig, create_plan


def author_package(catalog, tmp_path):
    root = tmp_path / "engineering"
    task = root / "tasks" / "T01"
    task.mkdir(parents=True)
    doc = read_json(catalog.base_dir / "catalog.json")
    for resource in doc["resources"]:
        resource["path"] = str(catalog.path(resource["id"]))
    write_json(task / "catalog.json", doc)
    (task / "task.txt").write_text("PUBLIC TASK ONLY", encoding="utf-8")
    (task / "program.geo.py").write_text("AUTHOR_SECRET_MARKER", encoding="utf-8")
    contract = {
        "type": "NamedResults",
        "results": {"image": {"type": "Raster", "bands": ["B8", "B4"]}},
    }
    write_json(task / "output_contract.json", contract)
    private = root / "private"
    private.mkdir()
    child = private / "image.tif"
    shutil.copyfile(catalog.path("demo:image"), child)
    manifest = private / "result.json"
    write_json(manifest, {"image": child.name})
    record = {
        "task_id": "T01",
        "comparison": {"passed": True},
        "reference_path": "private/result.json",
        "reference_sha256": file_sha256(manifest),
        "reference_files": {
            "private/result.json": file_sha256(manifest),
            "private/image.tif": file_sha256(child),
        },
    }
    write_json(
        root / "report.json",
        {"all_passed": True, "task_adapter": "generic-artifact/1", "tasks": [record]},
    )
    return root, child


def test_candidate_bundle_snapshots_named_children_without_author_solution(catalog, tmp_path):
    root, _ = author_package(catalog, tmp_path)
    bundle = tmp_path / "bundle"
    prepare_candidate_bundle(root, bundle)
    doc = verify_bundle(bundle)
    assert doc["tasks"][0]["evaluation_adapter"] == "generic-artifact/1"
    assert "private/T01/artifact_00.tif" in doc["files"]
    result = create_plan(bundle, tmp_path / "plan", ExperimentConfig(repetitions=3))
    assert result["planned_episodes"] == 6
    assert result["real_model_calls"] == 0
    contexts = list((tmp_path / "plan/contexts").glob("*.json"))
    for path in contexts:
        text = path.read_text(encoding="utf-8")
        assert "AUTHOR_SECRET_MARKER" not in text
        assert "private/" not in text
        messages = json.loads(text)
        assert "outputs/result.json" in messages[0]["content"]
    child = bundle / "private/T01/artifact_00.tif"
    child.write_bytes(child.read_bytes() + b"changed")
    with pytest.raises(GeoError, match="Frozen bundle file changed"):
        verify_bundle(bundle)


def test_package_rejects_changed_named_reference(catalog, tmp_path):
    root, child = author_package(catalog, tmp_path)
    child.write_bytes(child.read_bytes() + b"changed")
    with pytest.raises(GeoError, match="reference artifact changed"):
        prepare_candidate_bundle(root, tmp_path / "bundle")
