"""Unified paired LLM experiment entry: plan, generation, isolated execution and offline score."""

import ast
import csv
import json
import os
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import httpx
from pydantic import Field, model_validator

import geosdk
from geosdk.catalog import Catalog, file_sha256
from geosdk.functional_spec import functional_api_description
from geosdk.errors import GeoError
from geosdk.language import compile_source, language_description
from geosdk.llm import extract_program
from geosdk.models import Contract
from geosdk.registry import capabilities
from geosdk.validation import validate_graph

from .benchmark_evaluation import compare_artifact, delivery_files, output_suffix
from .bundle import (
    digest_json,
    empty_directory,
    inside,
    read_json,
    verify_bundle,
    write_json,
)
from .execution import DockerExecutor, LocalExecutor

PLAN_SCHEMA = "geosdk.experiment-plan/2"
LEGACY_PLAN_SCHEMA = "geosdk.experiment-plan/1"


def _source_files():
    packages = (Path(geosdk.__file__).parent, Path(__file__).parent)
    return {
        f"{package.name}/{path.name}": path
        for package in packages
        for path in sorted(package.iterdir())
        if path.is_file() and path.suffix in {".py", ".json"}
    }


class ExperimentConfig(Contract):
    base_url: str = "http://127.0.0.1:8080/v1"
    model: str = Field(default="qwen3.8-flash-next-iq3_s", min_length=1)
    key_env: str = Field(default="GEOSDK_API_KEY", pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    repetitions: int = Field(default=1, ge=1, le=20)
    max_repairs: int = Field(default=0, ge=0, le=3)
    max_tokens: int = Field(default=128000, ge=1, le=128000)
    reasoning_effort: Literal["none", "low", "medium", "high", "xhigh"] | None = "low"
    enable_thinking: bool | None = None
    thinking_budget: int | None = Field(default=None, ge=128, le=32768)
    model_timeout_s: float = Field(default=1800.0, gt=0)
    execution_timeout_s: int = Field(default=180, ge=1)
    order_seed: int = 20261105
    execution_backend: Literal["local", "docker"] = "local"
    python_executable: str = Field(default_factory=lambda: sys.executable)
    image: str = "geosdk-experiment:1"
    memory: str = Field(default="2g", pattern=r"^[1-9][0-9]*[mg]$")
    cpus: float = Field(default=2.0, gt=0)
    arms: list[Literal["python", "eager", "sdk"]] = Field(
        default_factory=lambda: ["python", "sdk"], min_length=1
    )

    @model_validator(mode="after")
    def check_config(self):
        url = urlsplit(self.base_url)
        if (
            url.scheme not in ("http", "https")
            or not url.netloc
            or url.username
            or url.password
            or url.query
            or url.fragment
        ):
            raise ValueError("base_url must be HTTP(S), without credentials, query or fragment")
        if len(set(self.arms)) != len(self.arms):
            raise ValueError("Experiment arms must be unique")
        if self.thinking_budget is not None and self.enable_thinking is not True:
            raise ValueError("thinking_budget requires enable_thinking=True")
        return self


def messages_for(bundle_root, task, arm, execution_backend="local"):
    public = inside(bundle_root, task["public_path"])
    catalog = Catalog.from_file(public / "catalog.json")
    resources = catalog.public_resources()
    prefix = "inputs/" if execution_backend == "local" else "/inputs/"
    paths = {r.id: prefix + Path(r.path).name for r in catalog.resources.values()}
    common = {
        "resources": resources,
        "input_paths": paths,
        "operation_semantics": read_json(Path(bundle_root) / "operations.json"),
        "output": ("outputs/" if execution_backend == "local" else "/outputs/")
        + "result"
        + output_suffix(task["output_type"]),
        "path_rule": "Input/output paths are relative to the program working directory"
        if execution_backend == "local"
        else "Use the supplied absolute paths",
        "output_type": task["output_type"],
        "libraries": [
            "numpy",
            "pandas",
            "rasterio",
            "geopandas",
            "shapely",
            "pyproj",
            "pyogrio",
            "Python standard library",
        ],
        "interaction": {
            "feedback": "Only syntax/compile/execution errors; no correctness feedback or reference answers",
            "implicit_network_retries": 0,
        },
    }
    # Shared task, resource metadata, operation semantics and output target across all arms.
    shared = "Shared task context:\n" + json.dumps(common, ensure_ascii=False, sort_keys=True)
    if arm == "eager":
        instruction = (
            "Return only a complete ordinary Python script using the predefined GIS functions "
            "listed below. These are ordinary function calls over actual, materialized data "
            "objects; each function performs its operation immediately and returns a RasterValue, "
            "GeoDataFrame or DataFrame. Use read_raster(resource_id) and read_vector(resource_id) "
            "to load registered inputs. Then pass returned data objects explicitly to functions, "
            "for example: image = read_raster('D1'); zones = read_vector('D2'); "
            "selected = select_bands(image, names=['B8', 'B4']); "
            "ndvi = normalized_difference(selected, 'B8', 'B4', name='NDVI'); "
            "result = zonal_statistics(ndvi, zones, band='NDVI', "
            "statistics=['count', 'mean']). Use ordinary Python variables, "
            "functions, loops and conditionals where helpful. Do not use chained object methods, "
            "any declarative GeoSDK API, imports, arbitrary file access or network. "
            "For multiple outputs use outputs(names, values). Assign the final data object or "
            "named output dictionary to result. The trusted worker writes the result to the "
            "standard output target. Available functions and operation semantics:\n"
            + json.dumps(functional_api_description(), ensure_ascii=False)
        )
    elif arm == "sdk":
        instruction = (
            "Return only a restricted GeoSDK program. Predefined geo builds a lazy graph. Use documented SDK methods and registered resource IDs; assign final expression to result. Ordinary variables may be reassigned; geo is reserved. No imports, control flow, Python operators, callbacks or file access. The executor writes result to the shared output target.\nLanguage:\n"
            + json.dumps(read_json(Path(bundle_root) / "language.json"), ensure_ascii=False)
        )
    else:
        instruction = "Return only a complete ordinary Python GIS script. Imports, functions, loops and standard Python syntax are allowed. Implement the requested analysis using the listed GIS libraries, not geosdk. Read only the supplied input paths and write results to the shared output target: GeoTIFF, single-layer GeoPackage, JSON array table, or named JSON manifest with relative artifact paths as specified by the task. Do not rely on network or additional files. Do not infer a solution from output/answer files."
    return [
        {"role": "system", "content": instruction + "\n" + shared},
        {"role": "user", "content": (public / "task.txt").read_text(encoding="utf-8")},
    ]


def create_plan(bundle, output, config):
    bundle = Path(bundle).resolve()
    document = verify_bundle(bundle)
    if (
        read_json(bundle / "language.json") != language_description()
        or read_json(bundle / "operations.json") != capabilities()
    ):
        raise GeoError(
            "EXPERIMENT_SDK_SNAPSHOT",
            "Bundle SDK documentation differs from the current implementation; prepare a new bundle",
        )
    if any("output_contract_path" not in t for t in document["tasks"]):
        raise GeoError(
            "EXPERIMENT_OUTPUT_CONTRACT",
            "Prepare a new bundle with public output contracts before creating a plan",
        )
    root = Path(output).resolve()
    if root == bundle or root.is_relative_to(bundle) or bundle.is_relative_to(root):
        raise GeoError("EXPERIMENT_PATH", "Run plan and frozen bundle must be separate directories")
    root = empty_directory(root)
    controller = root / "controller"
    sdk = controller / "sdk"
    sources = _source_files()
    for relative, path in sources.items():
        target = sdk / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    distribution = sdk / "geosdk_research-0.1.0.dist-info"
    distribution.mkdir()
    (distribution / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: geosdk-research\nVersion: "
        + version("geosdk-research")
        + "\n",
        encoding="utf-8",
    )
    shutil.copyfile(Path(__file__).with_name("worker.py"), controller / "sdk_worker.py")
    shutil.copyfile(Path(__file__).with_name("eager_worker.py"), controller / "eager_worker.py")
    episodes = []
    rng = random.Random(config.order_seed)
    for repeat in range(1, config.repetitions + 1):
        task_order = list(document["tasks"])
        rng.shuffle(task_order)
        for task in task_order:
            arms = list(config.arms)
            rng.shuffle(arms)
            for arm in arms:
                episode_id = f"{task['id']}-{arm}-r{repeat:02d}"
                messages = messages_for(bundle, task, arm, config.execution_backend)
                context = root / "contexts" / (episode_id + ".json")
                context.parent.mkdir(exist_ok=True)
                write_json(context, messages)
                episodes.append(
                    {
                        "id": episode_id,
                        "task_id": task["id"],
                        "arm": arm,
                        "repetition": repeat,
                        "context": context.relative_to(root).as_posix(),
                        "context_sha256": file_sha256(context),
                    }
                )
    plan = {
        "schema": PLAN_SCHEMA,
        "scope": document.get("scope", "model experiment preparation; formal protocol not frozen"),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "bundle": str(bundle),
        "bundle_sha256": file_sha256(bundle / "bundle.json"),
        "config": config.model_dump(mode="json"),
        "episodes": episodes,
        "planned_episodes": len(episodes),
        "max_model_requests": len(episodes) * (config.max_repairs + 1),
        "controller_files": {
            p.relative_to(root).as_posix(): file_sha256(p)
            for p in sorted(controller.rglob("*"))
            if p.is_file()
        },
        "host_source_files": {name: file_sha256(path) for name, path in sources.items()},
        "policy": {
            "temperature": 0,
            "repair_on": [
                "generation_format",
                "syntax_or_compile",
                "execution_error",
                "output_contract",
            ],
            "repair_on_wrong_result": False,
            "offline_evaluation_feedback": False,
            "endpoint_retries": 0,
            "execution_backend": config.execution_backend,
            "generated_python_host_execution": config.execution_backend == "local",
        },
    }
    write_json(root / "plan.json", plan)
    (root / "plan.sha256").write_text(digest_json(plan), encoding="ascii")
    return {
        "plan": str(root),
        "planned_episodes": len(episodes),
        "max_model_requests": plan["max_model_requests"],
        "real_model_calls": 0,
    }


def load_plan(root, *, require_current_source=True, bundle_path=None):
    """Validate a frozen plan, using a relocated bundle only for offline reads."""
    root = Path(root).resolve()
    plan = read_json(root / "plan.json")
    schema = plan.get("schema")
    if schema not in {LEGACY_PLAN_SCHEMA, PLAN_SCHEMA} or "host_source_files" not in plan:
        raise GeoError(
            "EXPERIMENT_PLAN_VERSION", "Unsupported/early development plan; create a new plan"
        )
    if digest_json(plan) != (root / "plan.sha256").read_text(encoding="ascii").strip():
        raise GeoError(
            "EXPERIMENT_PLAN_CHANGED", "Plan changed after preparation; create a new plan"
        )
    if bundle_path is not None and require_current_source:
        raise GeoError("EXPERIMENT_PATH", "Bundle relocation is supported for offline reads only")
    bundle = Path(bundle_path if bundle_path is not None else plan["bundle"])
    if file_sha256(bundle / "bundle.json") != plan["bundle_sha256"]:
        raise GeoError("EXPERIMENT_INPUT_CHANGED", "Bundle manifest changed")
    document = verify_bundle(bundle)
    for item in plan["episodes"]:
        if file_sha256(inside(root, item["context"])) != item["context_sha256"]:
            raise GeoError("EXPERIMENT_PLAN_CHANGED", "Frozen prompt changed", episode=item["id"])
    for path, digest in plan["controller_files"].items():
        if file_sha256(inside(root, path)) != digest:
            raise GeoError("EXPERIMENT_PLAN_CHANGED", "Frozen executor code changed", file=path)
    if require_current_source:
        current = {name: file_sha256(path) for name, path in _source_files().items()}
        if schema != PLAN_SCHEMA or current != plan["host_source_files"]:
            raise GeoError(
                "EXPERIMENT_PLAN_CHANGED", "Host implementation changed; create a new plan"
            )
    return plan, document, ExperimentConfig.model_validate(plan["config"])


def request_source(client, config, messages, key, attempt_root):
    payload = {
        "model": config.model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": config.max_tokens,
        "stream": False,
    }
    if config.reasoning_effort is not None:
        payload["reasoning_effort"] = config.reasoning_effort
    if config.enable_thinking is not None:
        payload["enable_thinking"] = config.enable_thinking
    if config.thinking_budget is not None:
        payload["thinking_budget"] = config.thinking_budget
    write_json(attempt_root / "request.json", payload)
    tick = time.perf_counter()
    try:
        response = client.post(
            config.base_url.rstrip("/") + "/chat/completions",
            headers={"Authorization": "Bearer " + key},
            json=payload,
        )
    except httpx.HTTPError as exc:
        error = GeoError(
            "MODEL_CONNECTION", "Model connection failed", error_type=type(exc).__name__
        )
        write_json(
            attempt_root / "response.json",
            {"elapsed_s": time.perf_counter() - tick, "error": error.as_dict()},
        )
        return None, error, True
    record = {
        "elapsed_s": time.perf_counter() - tick,
        "http_status": response.status_code,
        "response_text": response.text,
    }
    if response.status_code != 200:
        error = GeoError("MODEL_HTTP", "Model endpoint returned error", status=response.status_code)
        write_json(attempt_root / "response.json", record)
        return None, error, True
    try:
        data = response.json()
        choice = data["choices"][0]
        content = choice["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("Model content must be text")
        record["usage"] = data.get("usage")
        record["finish_reason"] = choice.get("finish_reason")
        write_json(attempt_root / "response.json", record)
        (attempt_root / "completion.txt").write_text(content, encoding="utf-8")
        if choice.get("finish_reason") == "length":
            return content, GeoError("MODEL_TRUNCATED", "Output token limit reached"), False
        return extract_program(content), None, False
    except (ValueError, KeyError, IndexError, TypeError, GeoError) as exc:
        error = (
            exc
            if isinstance(exc, GeoError)
            else GeoError("MODEL_FORMAT", "Invalid completion structure")
        )
        record["error"] = error.as_dict()
        write_json(attempt_root / "response.json", record)
        return None, error, False


def run_episode(root, plan, document, config, item, client, key, executor):
    folder = root / "episodes" / item["id"]
    folder.mkdir(parents=True)
    task = next(t for t in document["tasks"] if t["id"] == item["task_id"])
    bundle = Path(plan["bundle"])
    public = inside(bundle, task["public_path"])
    catalog = Catalog.from_file(public / "catalog.json")
    messages = read_json(root / item["context"])
    attempts = []
    total_started = time.perf_counter()
    for number in range(config.max_repairs + 1):
        attempt = folder / f"attempt-{number:02d}"
        request = attempt / "request"
        request.mkdir(parents=True)
        record = {
            "attempt": number,
            "source_received": False,
            "parse_success": False,
            "graph_success": False if item["arm"] == "sdk" else None,
            "execution_success": False,
            "output_success": False,
            "correct": False,
            "infrastructure_error": False,
        }
        source, error, infrastructure = request_source(client, config, messages, key, attempt)
        record["source_received"] = source is not None
        record["infrastructure_error"] = infrastructure
        if source is not None:
            (request / "program.py").write_text(source, encoding="utf-8")
        if error is None:
            try:
                # Syntax checks only; execution is delegated to the explicitly selected backend.
                ast.parse(source, filename="program.py")
                record["parse_success"] = True
                if item["arm"] == "sdk":
                    graph = validate_graph(compile_source(source), catalog)
                    record["graph_success"] = True
                    (request / "graph.json").write_text(
                        graph.model_dump_json(indent=2), encoding="utf-8"
                    )
                    scoped = read_json(public / "catalog.json")
                    for r in scoped["resources"]:
                        r["path"] = (
                            str(attempt / "inputs" / Path(r["path"]).name)
                            if config.execution_backend == "local"
                            else "/inputs/" + Path(r["path"]).name
                        )
                    write_json(request / "catalog.json", scoped)
                elif item["arm"] == "eager":
                    scoped = read_json(public / "catalog.json")
                    for r in scoped["resources"]:
                        r["path"] = (
                            str(attempt / "inputs" / Path(r["path"]).name)
                            if config.execution_backend == "local"
                            else "/inputs/" + Path(r["path"]).name
                        )
                    write_json(request / "catalog.json", scoped)
            except (GeoError, SyntaxError, ValueError, TypeError, RecursionError) as exc:
                error = (
                    exc
                    if isinstance(exc, GeoError)
                    else GeoError("SYNTAX", "Python syntax parsing failed", reason=str(exc))
                )
        if error is None:
            try:
                execution = executor.execute(
                    item["arm"],
                    request,
                    public / "inputs",
                    attempt / "outputs",
                    root / "controller",
                )
                record["execution"] = execution
                verify_bundle(bundle)
                record["execution_success"] = (
                    execution["returncode"] == 0 and not execution["timed_out"]
                )
                record["infrastructure_error"] = execution["infrastructure_error"]
                if not record["execution_success"]:
                    error = GeoError(
                        "EXECUTION_TIMEOUT" if execution["timed_out"] else "EXECUTION",
                        "Program execution failed",
                        diagnostic=execution["diagnostic"],
                    )
            except (GeoError, OSError) as exc:
                error = (
                    exc
                    if isinstance(exc, GeoError)
                    else GeoError(
                        "EXPERIMENT_ENVIRONMENT", "Execution process failed", reason=str(exc)
                    )
                )
                record["infrastructure_error"] = True
        # Scores are private and never used to decide whether another model call is allowed.
        if error is None:
            from .pilot_evaluation import compare

            suffix = output_suffix(task["output_type"])
            artifact = attempt / "outputs" / ("result" + suffix)
            if (
                not artifact.is_file()
                or artifact.is_symlink()
                or artifact.resolve().parent != (attempt / "outputs").resolve()
                or artifact.stat().st_size > 250_000_000
            ):
                record["evaluation"] = {"passed": False, "error": "OUTPUT_MISSING_OR_UNSUPPORTED"}
            elif suffix == ".json":
                try:
                    delivery_files(
                        artifact, read_json(inside(bundle, task["output_contract_path"]))
                    )
                    record["output_success"] = True
                except (GeoError, ValueError, OSError, TypeError):
                    record["output_success"] = False
            else:
                with artifact.open("rb") as stream:
                    signature = stream.read(16)
                single_file = not any(
                    Path(str(artifact) + s).exists()
                    for s in (".msk", ".aux.xml", ".ovr", "-wal", "-shm")
                )
                signature_ok = (
                    signature[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
                    if suffix == ".tif"
                    else signature == b"SQLite format 3\x00"
                )
                record["output_success"] = single_file and signature_ok
            if not record["output_success"]:
                error = GeoError(
                    "OUTPUT_CONTRACT",
                    "Write the documented self-contained GeoTIFF/GeoPackage/JSON output at the output target; named manifests must reference existing relative artifacts; maximum 250MB",
                )
            else:
                try:
                    if task.get("evaluation_adapter") == "generic-artifact/1":
                        evaluation = compare_artifact(
                            artifact,
                            inside(bundle, task["reference_path"]),
                            read_json(inside(bundle, task["output_contract_path"])),
                        )
                    else:
                        evaluation = compare(
                            artifact,
                            inside(bundle, task["reference_path"]),
                            task["id"],
                            output_contract=read_json(inside(bundle, task["output_contract_path"]))
                            if "output_contract_path" in task
                            else None,
                        )
                    record["evaluation"] = evaluation
                    record["correct"] = evaluation["passed"]
                except Exception as exc:
                    record["evaluation"] = {
                        "passed": False,
                        "error": "EVALUATION_READ_ERROR",
                        "reason": str(exc),
                    }
        if error is not None:
            record["error"] = error.as_dict()
        write_json(attempt / "outcome.json", record)
        attempts.append(record)
        if error is None or record["infrastructure_error"] or number == config.max_repairs:
            break
        original = (
            (attempt / "completion.txt").read_text(encoding="utf-8")
            if (attempt / "completion.txt").exists()
            else ""
        )
        messages.extend(
            [
                {"role": "assistant", "content": original},
                {
                    "role": "user",
                    "content": "Correct the complete program using only these operational diagnostics. No result correctness feedback is available.\n"
                    + json.dumps(error.as_dict(), ensure_ascii=False),
                },
            ]
        )
    final = attempts[-1]
    responses = [read_json(p) for p in sorted(folder.glob("attempt-*/response.json"))]
    usage = {
        key: sum(
            v.get("usage", {}).get(key, 0)
            for v in responses
            if isinstance(v.get("usage"), dict) and isinstance(v["usage"].get(key), int)
        )
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    report = {
        **item,
        "model_requests": len(attempts),
        "elapsed_s": time.perf_counter() - total_started,
        "first_attempt": attempts[0],
        "final_attempt": final,
        "infrastructure_error": final["infrastructure_error"],
        "correct": final["correct"],
        "model_elapsed_s": sum(v["elapsed_s"] for v in responses),
        "provider_reported_usage": usage,
        "requests_with_usage": sum(isinstance(v.get("usage"), dict) for v in responses),
    }
    write_json(folder / "episode.json", report)
    return report


def summarize(root):
    root = Path(root).resolve()
    plan = read_json(root / "plan.json")
    rows = []
    for item in plan["episodes"]:
        file = root / "episodes" / item["id"] / "episode.json"
        if file.exists():
            report = read_json(file)
            final = report["final_attempt"]
            rows.append(
                {
                    "episode_id": item["id"],
                    "task_id": item["task_id"],
                    "arm": item["arm"],
                    "repetition": item["repetition"],
                    "status": "infrastructure_error"
                    if report["infrastructure_error"]
                    else "completed",
                    "model_requests": report["model_requests"],
                    "parse_success": final["parse_success"],
                    "graph_success": final["graph_success"],
                    "execution_success": final["execution_success"],
                    "output_success": final["output_success"],
                    "correct": report["correct"],
                    "first_attempt_correct": report["first_attempt"]["correct"],
                    "elapsed_s": report["elapsed_s"],
                    "execution_elapsed_s": final.get("execution", {}).get("elapsed_s"),
                    "model_elapsed_s": report["model_elapsed_s"],
                    "provider_reported_total_tokens": report["provider_reported_usage"][
                        "total_tokens"
                    ],
                    "requests_with_usage": report["requests_with_usage"],
                    "error": final.get("error", {}).get(
                        "code", final.get("evaluation", {}).get("error", "")
                    ),
                }
            )
        else:
            attempts = list((root / "episodes" / item["id"]).glob("attempt-*/request.json"))
            rows.append(
                {
                    "episode_id": item["id"],
                    "task_id": item["task_id"],
                    "arm": item["arm"],
                    "repetition": item["repetition"],
                    "status": "interrupted" if attempts else "pending",
                    "model_requests": len(attempts),
                }
            )
    arms = {}
    for arm in plan["config"]["arms"]:
        selected = [r for r in rows if r["arm"] == arm]
        completed = [r for r in selected if r["status"] == "completed"]
        arms[arm] = {
            "planned": len(selected),
            "completed_non_infrastructure": len(completed),
            "infrastructure_errors": sum(r["status"] == "infrastructure_error" for r in selected),
            "pending_or_interrupted": sum(
                r["status"] in ("pending", "interrupted") for r in selected
            ),
            "parse_success": sum(r["parse_success"] for r in completed),
            "graph_success": sum(r["graph_success"] for r in completed) if arm == "sdk" else None,
            "execution_success": sum(r["execution_success"] for r in completed),
            "correct": sum(r["correct"] for r in completed),
            "model_requests": sum(r["model_requests"] for r in selected),
            "provider_reported_total_tokens": sum(
                r.get("provider_reported_total_tokens", 0) for r in selected
            ),
            "requests_with_usage": sum(r.get("requests_with_usage", 0) for r in selected),
            "first_attempt_correct": sum(r["first_attempt_correct"] for r in completed),
            "correct_rate_completed_non_infrastructure": sum(r["correct"] for r in completed)
            / len(completed)
            if completed
            else None,
            "parse_rate_completed_non_infrastructure": sum(r["parse_success"] for r in completed)
            / len(completed)
            if completed
            else None,
            "graph_rate_completed_non_infrastructure": sum(r["graph_success"] for r in completed)
            / len(completed)
            if arm == "sdk" and completed
            else None,
            "execution_rate_completed_non_infrastructure": sum(
                r["execution_success"] for r in completed
            )
            / len(completed)
            if completed
            else None,
        }
    summary = {
        "scope": plan["scope"],
        "planned_episodes": len(rows),
        "model_requests": sum(r["model_requests"] for r in rows),
        "arms": arms,
        "episodes": rows,
        "benchmark_frozen": False,
    }
    write_json(root / "summary.json", summary)
    fields = [
        "episode_id",
        "task_id",
        "arm",
        "repetition",
        "status",
        "model_requests",
        "parse_success",
        "graph_success",
        "execution_success",
        "output_success",
        "correct",
        "first_attempt_correct",
        "elapsed_s",
        "execution_elapsed_s",
        "model_elapsed_s",
        "provider_reported_total_tokens",
        "requests_with_usage",
        "error",
    ]
    with (root / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return summary


def run_plan(root, *, transport=None, executor=None):
    root = Path(root).resolve()
    plan, document, config = load_plan(root)
    if (root / "started.json").exists():
        raise GeoError(
            "EXPERIMENT_ALREADY_STARTED",
            "Plan already started; inspect records or create a new plan, no implicit replay",
        )
    key = os.environ.get(config.key_env)
    if not key:
        raise GeoError(
            "MODEL_CONFIG", "API key environment variable is not set", variable=config.key_env
        )
    if executor is None:
        executor = (
            LocalExecutor(config.python_executable, config.execution_timeout_s, [config.key_env])
            if config.execution_backend == "local"
            else DockerExecutor(
                config.image, config.execution_timeout_s, config.memory, config.cpus
            )
        )
    environment = executor.preflight()
    write_json(root / "environment.json", environment)
    # Exclusive marker prevents simultaneous or accidental replay of billable requests.
    with (root / "started.json").open("x", encoding="utf-8") as stream:
        json.dump(
            {
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "plan_sha256": digest_json(plan),
            },
            stream,
        )
    try:
        with httpx.Client(
            timeout=config.model_timeout_s, trust_env=False, transport=transport
        ) as client:
            for item in plan["episodes"]:
                verify_bundle(plan["bundle"])
                report = run_episode(root, plan, document, config, item, client, key, executor)
                summarize(root)
                if report["infrastructure_error"]:
                    break
    finally:
        summarize(root)
    return summarize(root)
