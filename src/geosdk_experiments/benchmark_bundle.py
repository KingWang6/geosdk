"""Package verified candidates, separating every public input from author solutions."""

import shutil
from pathlib import Path

from geosdk.catalog import Catalog, file_sha256
from geosdk.errors import GeoError
from geosdk.language import language_description
from geosdk.models import CatalogDocument
from geosdk.registry import capabilities

from .benchmark_evaluation import named_paths, verify_artifact_contract
from .bundle import empty_directory, inside, read_json, write_json


def prepare_candidate_bundle(engineering, output):
    engineering = Path(engineering).resolve()
    report = read_json(engineering / "report.json")
    records = report["tasks"]
    if (
        not report["all_passed"]
        or not records
        or not all(t["comparison"]["passed"] for t in records)
    ):
        raise GeoError("EXPERIMENT_INPUT", "All author/reference checks must pass")
    root = Path(output).resolve()
    if root.is_relative_to(engineering) or engineering.is_relative_to(root):
        raise GeoError("EXPERIMENT_PATH", "Use separate engineering and bundle directories")
    root = empty_directory(root)
    tasks = []
    for record in records:
        task_id = record["task_id"]
        if not task_id.isalnum():
            raise GeoError("EXPERIMENT_INPUT", "Task identifiers must be alphanumeric")
        source = inside(engineering, "tasks/" + task_id)
        public = root / "public" / task_id
        (public / "inputs").mkdir(parents=True)
        catalog = Catalog.from_file(source / "catalog.json")
        resources = []
        for index, resource in enumerate(catalog.resources.values()):
            path = catalog.path(resource.id)
            target = public / "inputs" / f"resource_{index:03d}{path.suffix}"
            shutil.copyfile(path, target)
            if file_sha256(target) != resource.sha256:
                raise GeoError("RESOURCE_CHANGED", "Input changed while copying")
            resources.append(
                resource.model_copy(update={"path": target.relative_to(public).as_posix()})
            )
        document = CatalogDocument(resources=resources)
        (public / "catalog.json").write_text(document.model_dump_json(indent=2), encoding="utf-8")
        for name in ("task.txt", "output_contract.json"):
            shutil.copyfile(source / name, public / name)
        contract = read_json(public / "output_contract.json")
        reference = inside(engineering, record["reference_path"])
        if file_sha256(reference) != record["reference_sha256"]:
            raise GeoError("REFERENCE_CHANGED", "Engineering reference changed")
        for relative, digest in record.get("reference_files", {}).items():
            if file_sha256(inside(engineering, relative)) != digest:
                raise GeoError("REFERENCE_CHANGED", "Engineering reference artifact changed")
        verify_artifact_contract(reference, contract)
        private = root / "private" / task_id
        private.mkdir(parents=True)
        target = private / ("result" + reference.suffix)
        if contract["type"] == "NamedResults":
            children = named_paths(reference, contract)
            mapping = {}
            for index, (name, path) in enumerate(children.items()):
                filename = f"artifact_{index:02d}{path.suffix}"
                shutil.copyfile(path, private / filename)
                mapping[name] = filename
            write_json(target, mapping)
        else:
            shutil.copyfile(reference, target)
        verify_artifact_contract(target, contract)
        tasks.append(
            {
                "id": task_id,
                "output_type": contract["type"],
                "public_path": public.relative_to(root).as_posix(),
                "reference_path": target.relative_to(root).as_posix(),
                "output_contract_path": (public / "output_contract.json")
                .relative_to(root)
                .as_posix(),
                "evaluation_adapter": "generic-artifact/1",
            }
        )
    write_json(root / "operations.json", capabilities())
    write_json(root / "language.json", language_description())
    hashes = {
        p.relative_to(root).as_posix(): file_sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }
    write_json(
        root / "bundle.json",
        {
            "schema": "geosdk.experiment-bundle/1",
            "scope": "verified unpiloted candidates; formal protocol not yet frozen",
            "benchmark_frozen": False,
            "tasks": tasks,
            "files": hashes,
            "source_engineering_report_sha256": file_sha256(engineering / "report.json"),
            "reference_policy": "Author solutions, private references and scores excluded from all model contexts and execution inputs",
        },
    )
    return {
        "bundle": str(root),
        "tasks": len(tasks),
        "bundle_sha256": file_sha256(root / "bundle.json"),
        "real_model_calls": 0,
    }
