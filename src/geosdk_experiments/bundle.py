"""Freeze public task inputs and private references without exposing answers to either arm."""

import hashlib
import json
import shutil
from pathlib import Path

from geosdk.catalog import Catalog, file_sha256
from geosdk.errors import GeoError
from geosdk.language import language_description
from geosdk.models import CatalogDocument
from geosdk.registry import capabilities

PILOT_TASKS = ("R01", "R03", "R07", "R12")


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest_json(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def empty_directory(path):
    path = Path(path).resolve()
    if path.exists() and any(path.iterdir()):
        raise GeoError("OUTPUT_EXISTS", "Use a new or empty experiment directory")
    path.mkdir(parents=True, exist_ok=True)
    return path


def inside(root, relative):
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise GeoError("EXPERIMENT_PATH", "Bundle path escapes its root")
    return path


def prepare_bundle(pilot, output, output_contracts=None):
    pilot = Path(pilot).resolve()
    report = read_json(pilot / "report.json")
    if report.get("task_adapter") == "generic-artifact/1":
        from .benchmark_bundle import prepare_candidate_bundle

        return prepare_candidate_bundle(pilot, output)
    if not report["all_passed"]:
        raise GeoError(
            "EXPERIMENT_INPUT",
            "Pilot reference checks must pass before preparing an experiment bundle",
        )
    root = Path(output).resolve()
    if root == pilot or root.is_relative_to(pilot) or pilot.is_relative_to(root):
        raise GeoError("EXPERIMENT_PATH", "Bundle and pilot directories must be separate")
    root = empty_directory(root)
    definitions = read_json(Path(__file__).with_name("pilot_output_contracts.json"))
    if output_contracts is None:
        output_contracts = {
            k: {"common": definitions["common"], **v} for k, v in definitions["tasks"].items()
        }
    (root / "private").mkdir()
    tasks = []
    for task_id in PILOT_TASKS:
        record = next(t for t in report["tasks"] if t["task_id"] == task_id)
        if not record["comparison"]["passed"]:
            raise GeoError("EXPERIMENT_INPUT", "Missing passing reference", task_id=task_id)
        source = pilot / "tasks" / task_id
        catalog = Catalog.from_file(source / "catalog.json")
        public = root / "public" / task_id
        (public / "inputs").mkdir(parents=True)
        resources = []
        for index, resource in enumerate(catalog.resources.values()):
            original = catalog.path(resource.id)
            suffix = ".tif" if resource.type == "Raster" else ".gpkg"
            target = public / "inputs" / f"resource_{index:03d}{suffix}"
            shutil.copyfile(original, target)
            if file_sha256(target) != resource.sha256:
                raise GeoError("RESOURCE_CHANGED", "Input changed while creating bundle")
            resources.append(
                resource.model_copy(update={"path": target.relative_to(public).as_posix()})
            )
        document = CatalogDocument(resources=resources)
        (public / "catalog.json").write_text(document.model_dump_json(indent=2), encoding="utf-8")
        contract = output_contracts[task_id]
        write_json(public / "output_contract.json", contract)
        task_text = (source / "task.txt").read_text(encoding="utf-8")
        task_text += (
            "\n\n输出规范（两组相同，字段和波段名称须严格遵守）：\n"
            + json.dumps(contract, ensure_ascii=False, indent=2)
            + "\n"
        )
        (public / "task.txt").write_text(task_text, encoding="utf-8")
        reference = inside(pilot, record["reference_path"])
        if file_sha256(reference) != record["reference_sha256"]:
            raise GeoError(
                "REFERENCE_CHANGED", "Private reference fingerprint does not match pilot"
            )
        target = root / "private" / (task_id + reference.suffix)
        shutil.copyfile(reference, target)
        from .pilot_evaluation import verify_reference_contract

        verify_reference_contract(target, contract)
        tasks.append(
            {
                "id": task_id,
                "output_type": "Raster" if reference.suffix == ".tif" else "Vector",
                "public_path": public.relative_to(root).as_posix(),
                "reference_path": target.relative_to(root).as_posix(),
                "output_contract_path": (public / "output_contract.json")
                .relative_to(root)
                .as_posix(),
            }
        )
    write_json(root / "operations.json", capabilities())
    write_json(root / "language.json", language_description())
    hashes = {
        p.relative_to(root).as_posix(): file_sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }
    bundle = {
        "schema": "geosdk.experiment-bundle/1",
        "scope": "four-task engineering/model pilot; not formal frozen benchmark",
        "tasks": tasks,
        "files": hashes,
        "source_pilot_report_sha256": file_sha256(pilot / "report.json"),
        "reference_policy": "Private references and scores never enter prompts or execution mounts",
    }
    write_json(root / "bundle.json", bundle)
    return {
        "bundle": str(root),
        "tasks": len(tasks),
        "bundle_sha256": file_sha256(root / "bundle.json"),
    }


def verify_bundle(root):
    root = Path(root).resolve()
    document = read_json(root / "bundle.json")
    if document.get("schema") != "geosdk.experiment-bundle/1":
        raise GeoError("EXPERIMENT_INPUT", "Unsupported bundle schema")
    task_ids = [t["id"] for t in document["tasks"]]
    if (
        not task_ids
        or len(task_ids) != len(set(task_ids))
        or any(not t.isalnum() for t in task_ids)
    ):
        raise GeoError(
            "EXPERIMENT_INPUT", "Task identifiers must be nonempty, unique and alphanumeric"
        )
    for relative, digest in document["files"].items():
        if file_sha256(inside(root, relative)) != digest:
            raise GeoError("EXPERIMENT_INPUT_CHANGED", "Frozen bundle file changed", file=relative)
    # Require every consumed file to be explicitly covered by the snapshot.
    consumed = {"operations.json", "language.json"}
    for task in document["tasks"]:
        public = task["public_path"]
        consumed.update([public + "/catalog.json", public + "/task.txt", task["reference_path"]])
        if "output_contract_path" in task:
            consumed.add(task["output_contract_path"])
            contract = read_json(inside(root, task["output_contract_path"]))
            if contract.get("type") != task["output_type"]:
                raise GeoError(
                    "EXPERIMENT_OUTPUT_CONTRACT", "Output contract type disagrees with task"
                )
            if contract["type"] == "NamedResults":
                from .benchmark_evaluation import named_paths

                children = named_paths(inside(root, task["reference_path"]), contract)
                consumed.update(p.relative_to(root).as_posix() for p in children.values())
        catalog = Catalog.from_file(inside(root, public + "/catalog.json"))
        expected_inputs = set()
        for resource in catalog.resources.values():
            file = catalog.path(resource.id)
            inputs = inside(root, public + "/inputs")
            if file.parent != inputs:
                raise GeoError(
                    "EXPERIMENT_PATH",
                    "Task resources must be immediate files in its public inputs folder",
                )
            consumed.add(file.relative_to(root).as_posix())
            expected_inputs.add(file)
        actual_inputs = list(inside(root, public + "/inputs").iterdir())
        if (
            any(p.is_symlink() or not p.is_file() for p in actual_inputs)
            or {p.resolve() for p in actual_inputs} != expected_inputs
        ):
            raise GeoError("EXPERIMENT_INPUT", "Unregistered files in public inputs folder")
    if not consumed <= set(document["files"]):
        raise GeoError("EXPERIMENT_INPUT", "Bundle snapshot omits consumed files")
    return document
