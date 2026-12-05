import json
import shutil

import geopandas as gpd
import httpx
import pytest
import rasterio
from shapely.geometry import box

from geosdk import GeoError
from geosdk.catalog import file_sha256
from geosdk_experiments.bundle import prepare_bundle, read_json, verify_bundle, write_json
from geosdk_experiments.execution import DockerExecutor, LocalExecutor
from geosdk_experiments.runner import (
    ExperimentConfig,
    create_plan,
    load_plan,
    request_source,
    run_episode,
    run_plan,
    summarize,
)


@pytest.fixture
def bundle(catalog, tmp_path):
    pilot = tmp_path / "author-pilot"
    (pilot / "private").mkdir(parents=True)
    records = []
    contracts = {}
    for task in ("R01", "R03", "R07", "R12"):
        public = pilot / "tasks" / task
        public.mkdir(parents=True)
        # Only public input copies, never the author solution.
        source = json.loads((catalog.base_dir / "catalog.json").read_text())
        for item in source["resources"]:
            item["path"] = str(catalog.path(item["id"]))
        write_json(public / "catalog.json", source)
        (public / "task.txt").write_text("PUBLIC TASK " + task, encoding="utf-8")
        (public / "program.geo.py").write_text("AUTHOR_SOLUTION_MUST_NOT_LEAK", encoding="utf-8")
        if task == "R01":
            contracts[task] = {"type": "Raster", "bands": ["B8", "B4"]}
            expected = pilot / "private" / "R01.tif"
            shutil.copyfile(catalog.path("demo:image"), expected)
        else:
            expected = pilot / "private" / (task + ".gpkg")
            fields = {"source_id": [1], "n_pair": [2], "value": [0.7]}
            if task == "R07":
                fields = {"terrain_code": [11], "pixel_count": [2], "value": [0.7]}
            elif task == "R12":
                fields["ring_id"] = [1]
            gpd.GeoDataFrame(fields, geometry=[box(0, 0, 1, 1)], crs=32650).to_file(
                expected, driver="GPKG", index=False
            )
            contracts[task] = {"type": "Vector", "required_fields": list(fields)}
        records.append(
            {
                "task_id": task,
                "comparison": {"passed": True},
                "reference_path": expected.relative_to(pilot).as_posix(),
                "reference_sha256": file_sha256(expected),
            }
        )
    write_json(pilot / "report.json", {"all_passed": True, "tasks": records})
    path = tmp_path / "bundle"
    prepare_bundle(pilot, path, output_contracts=contracts)
    return path


class FixtureExecutor:
    """Tests controller orchestration only, not GIS execution or model effectiveness."""

    def __init__(self, bundle, wrong=False, fail_once=False, broken=False):
        self.bundle = bundle
        self.wrong = wrong
        self.fail_once = fail_once
        self.broken = broken
        self.calls = []

    def preflight(self):
        if self.broken:
            raise GeoError("EXPERIMENT_ENVIRONMENT", "Fixture backend unavailable")
        return {"executor": "test_fixture_not_container"}

    def execute(self, arm, request, inputs, output, controller):
        self.calls.append((arm, request))
        output.mkdir()
        if self.fail_once and len(self.calls) == 1:
            return {
                "returncode": 1,
                "timed_out": False,
                "infrastructure_error": False,
                "diagnostic": "FIXTURE_OPERATION_FAILED",
            }
        task = request.parents[1].name.split("-")[0]
        doc = read_json(self.bundle / "bundle.json")
        item = next(t for t in doc["tasks"] if t["id"] == task)
        reference = self.bundle / item["reference_path"]
        target = output / ("result" + reference.suffix)
        shutil.copyfile(reference, target)
        if self.wrong:
            if target.suffix == ".tif":
                with rasterio.open(target, "r+") as ds:
                    pixels = ds.read(1)
                    pixels[1, 1] = 777
                    ds.write(pixels, 1)
            else:
                frame = gpd.read_file(target)
                frame["value"] += 0.1
                target.unlink()
                frame.to_file(target, driver="GPKG", index=False)
        return {
            "returncode": 0,
            "timed_out": False,
            "infrastructure_error": False,
            "diagnostic": "",
        }


def response(source):
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": source}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        },
    )


def run_fixture(bundle, tmp_path, monkeypatch, **config):
    monkeypatch.setenv("EXPERIMENT_TEST_KEY", "DO_NOT_LOG_THIS_KEY")
    folder = tmp_path / "plan"
    config.setdefault("max_tokens", 4096)
    create_plan(bundle, folder, ExperimentConfig(key_env="EXPERIMENT_TEST_KEY", **config))
    return folder


def test_plan_is_keyless_and_two_arms_share_public_context(bundle, tmp_path, monkeypatch):
    monkeypatch.delenv("GEOSDK_API_KEY", raising=False)
    folder = tmp_path / "plan"
    result = create_plan(bundle, folder, ExperimentConfig())
    assert result["planned_episodes"] == result["max_model_requests"] == 8
    assert result["real_model_calls"] == 0
    plan, _, _ = load_plan(folder)
    assert "geosdk/runtime.py" in plan["host_source_files"]
    assert "geosdk_experiments/worker.py" in plan["host_source_files"]
    contexts = {item["id"]: read_json(folder / item["context"]) for item in plan["episodes"]}
    for task in ("R01", "R03", "R07", "R12"):
        a, b = contexts[f"{task}-python-r01"], contexts[f"{task}-sdk-r01"]
        assert a[1] == b[1]
        public_task = next(t for t in verify_bundle(bundle)["tasks"] if t["id"] == task)
        contract = read_json(bundle / public_task["output_contract_path"])
        for name in contract.get("required_fields", contract.get("bands", [])):
            assert name in a[1]["content"]
        assert (
            a[0]["content"].split("Shared task context:\n")[1]
            == b[0]["content"].split("Shared task context:\n")[1]
        )
        assert all(
            word not in json.dumps(a + b)
            for word in ("AUTHOR_SOLUTION", "reference_path", "private/", "expected")
        )
    assert not (folder / "started.json").exists()
    summary = summarize(folder)
    assert summary["model_requests"] == 0
    assert summary["arms"]["python"]["correct_rate_completed_non_infrastructure"] is None


def test_sdk_worker_runs_from_frozen_core_and_experiment_packages(bundle, tmp_path):
    folder = tmp_path / "worker-plan"
    create_plan(bundle, folder, ExperimentConfig(arms=["sdk"]))
    plan, document, config = load_plan(folder)
    item = next(item for item in plan["episodes"] if item["task_id"] == "R01")
    with httpx.Client(
        transport=httpx.MockTransport(lambda request: response('result = read_raster("demo:image")'))
    ) as client:
        report = run_episode(
            folder, plan, document, config, item, client, "fixture-key", LocalExecutor()
        )
    assert report["correct"], report["final_attempt"]


def test_bundle_rejects_unregistered_or_modified_inputs(bundle):
    doc = verify_bundle(bundle)
    file = bundle / doc["tasks"][0]["public_path"] / "inputs" / "answer.txt"
    file.write_text("private answer", encoding="utf-8")
    with pytest.raises(GeoError, match="Unregistered"):
        verify_bundle(bundle)


@pytest.mark.parametrize("changed", ["context", "controller", "bundle", "plan"])
def test_plan_detects_frozen_material_changes(bundle, tmp_path, monkeypatch, changed):
    folder = run_fixture(bundle, tmp_path, monkeypatch)
    plan = read_json(folder / "plan.json")
    target = {
        "context": folder / plan["episodes"][0]["context"],
        "controller": folder / next(iter(plan["controller_files"])),
        "bundle": bundle / "bundle.json",
        "plan": folder / "plan.json",
    }[changed]
    target.write_text(target.read_text(encoding="utf-8") + " ", encoding="utf-8")
    if changed == "plan":
        data = read_json(target)
        data["config"]["max_repairs"] = 3
        write_json(target, data)
    with pytest.raises(GeoError):
        load_plan(folder)


def test_orchestration_does_not_repair_from_private_scores(bundle, tmp_path, monkeypatch):
    folder = run_fixture(bundle, tmp_path, monkeypatch, max_repairs=1)
    backend = FixtureExecutor(bundle, wrong=True)
    requests = []

    def respond(req):
        payload = json.loads(req.content)
        requests.append(payload)
        sdk = "restricted GeoSDK" in payload["messages"][0]["content"]
        return response(
            'result = geo.raster("demo:image")'
            if sdk
            else "import os\nfor value in range(2):\n    pass"
        )

    result = run_plan(folder, executor=backend, transport=httpx.MockTransport(respond))
    assert result["model_requests"] == 8
    assert len(backend.calls) == 8
    assert all(len(p["messages"]) == 2 for p in requests)
    assert result["arms"]["python"]["correct"] == result["arms"]["sdk"]["correct"] == 0
    assert result["arms"]["python"]["graph_success"] is None
    assert all(p["max_tokens"] == 4096 and p["temperature"] == 0 for p in requests)
    assert all(p["reasoning_effort"] == "low" for p in requests)
    assert "DO_NOT_LOG_THIS_KEY" not in "".join(
        p.read_text(encoding="utf-8") for p in folder.rglob("*.json")
    )


def test_same_repair_budget_keeps_original_error_and_never_adds_score(
    bundle, tmp_path, monkeypatch
):
    folder = run_fixture(bundle, tmp_path, monkeypatch, max_repairs=1, arms=["python"])
    backend = FixtureExecutor(bundle, fail_once=True)
    requests = []

    def respond(req):
        payload = json.loads(req.content)
        requests.append(payload)
        return response('print("first" if True else "next")')

    result = run_plan(folder, executor=backend, transport=httpx.MockTransport(respond))
    assert result["model_requests"] == 5
    assert len(requests[1]["messages"]) == 4
    assert requests[1]["messages"][2]["content"] == 'print("first" if True else "next")'
    feedback = requests[1]["messages"][3]["content"]
    assert (
        "FIXTURE_OPERATION_FAILED" in feedback
        and "comparison" not in feedback
        and "reference_path" not in feedback
    )
    assert result["arms"]["python"]["correct"] == 4
    assert result["arms"]["python"]["provider_reported_total_tokens"] == 150
    with pytest.raises(GeoError, match="already started"):
        run_plan(folder, executor=backend, transport=httpx.MockTransport(respond))


def test_infrastructure_failure_stops_without_hidden_retries(bundle, tmp_path, monkeypatch):
    folder = run_fixture(bundle, tmp_path, monkeypatch, max_repairs=3)
    requests = []

    def fail(req):
        requests.append(req)
        return httpx.Response(401, text="unauthorized")

    result = run_plan(folder, executor=FixtureExecutor(bundle), transport=httpx.MockTransport(fail))
    assert len(requests) == result["model_requests"] == 1
    assert sum(v["infrastructure_errors"] for v in result["arms"].values()) == 1
    assert sum(v["pending_or_interrupted"] for v in result["arms"].values()) == 7


def test_missing_environment_prevents_any_model_call(bundle, tmp_path, monkeypatch):
    folder = run_fixture(bundle, tmp_path, monkeypatch)
    called = []
    with pytest.raises(GeoError, match="unavailable"):
        run_plan(
            folder,
            executor=FixtureExecutor(bundle, broken=True),
            transport=httpx.MockTransport(lambda req: called.append(req)),
        )
    assert not called and not (folder / "started.json").exists()


def test_docker_mounts_exclude_private_answers_keys_and_baseline_sdk(tmp_path):
    executor = DockerExecutor()
    executor.image_id = "sha256:test"
    for arm in ("python", "sdk"):
        args = executor.command(
            arm,
            tmp_path / "request",
            tmp_path / "public/inputs",
            tmp_path / "outputs",
            tmp_path / "controller",
            "test-name",
        )
        text = " ".join(args)
        assert "--network none" in text and "--read-only" in text and "--cap-drop ALL" in text
        assert "--memory 2g" in text and "--user 65534:65534" in text
        assert "GEOSDK_API_KEY" not in text and "private" not in text
        assert ("target=/sdk" in text) == (arm == "sdk")


def test_parser_validates_budget_before_calls():
    from pydantic import ValidationError

    for payload in (
        {"max_repairs": -1},
        {"repetitions": 0},
        {"arms": ["sdk", "sdk"]},
        {"base_url": "http://secret:token@host/v1"},
    ):
        with pytest.raises(ValidationError):
            ExperimentConfig(**payload)


@pytest.mark.parametrize("arm", ["python", "sdk"])
def test_syntax_and_sdk_compile_errors_use_same_repair_budget(bundle, tmp_path, monkeypatch, arm):
    folder = run_fixture(bundle, tmp_path, monkeypatch, arms=[arm], max_repairs=1)
    calls = []

    def respond(req):
        payload = json.loads(req.content)
        calls.append(payload)
        if len(calls) == 1:
            return response("import" if arm == "python" else 'result = geo.raster("unregistered")')
        return response("pass" if arm == "python" else 'result = geo.raster("demo:image")')

    result = run_plan(
        folder, executor=FixtureExecutor(bundle), transport=httpx.MockTransport(respond)
    )
    assert len(calls) == 5
    assert len(calls[1]["messages"]) == 4
    feedback = calls[1]["messages"][-1]["content"]
    assert ("SYNTAX" if arm == "python" else "RESOURCE_UNKNOWN") in feedback
    assert result["arms"][arm]["correct"] == 4
    assert result["arms"][arm]["first_attempt_correct"] == 3


def test_truncation_never_executes_partial_code(bundle, tmp_path, monkeypatch):
    folder = run_fixture(bundle, tmp_path, monkeypatch, arms=["python"])
    executor = FixtureExecutor(bundle)
    transport = httpx.MockTransport(
        lambda r: httpx.Response(
            200, json={"choices": [{"message": {"content": "pass"}, "finish_reason": "length"}]}
        )
    )
    result = run_plan(folder, executor=executor, transport=transport)
    assert result["model_requests"] == 4
    assert not executor.calls
    assert all(r["error"] == "MODEL_TRUNCATED" for r in result["episodes"])


def test_missing_output_can_be_repaired_without_correctness_feedback(bundle, tmp_path, monkeypatch):
    class MissingOnce(FixtureExecutor):
        def execute(self, *args):
            result = super().execute(*args)
            if len(self.calls) == 1:
                for p in args[3].iterdir():
                    p.unlink()
            return result

    folder = run_fixture(bundle, tmp_path, monkeypatch, arms=["python"], max_repairs=1)
    calls = []

    def respond(req):
        calls.append(json.loads(req.content))
        return response("pass")

    result = run_plan(folder, executor=MissingOnce(bundle), transport=httpx.MockTransport(respond))
    assert len(calls) == 5
    assert "OUTPUT_CONTRACT" in calls[1]["messages"][-1]["content"]
    assert result["arms"]["python"]["correct"] == 4


def test_timeout_only_removes_its_own_named_container(tmp_path, monkeypatch):
    import subprocess
    from types import SimpleNamespace

    executor = DockerExecutor(timeout=1)
    executor.image_id = "sha256:fixture"
    request = tmp_path / "attempt" / "request"
    request.mkdir(parents=True)
    removed = []

    class Process:
        def __init__(self, *args, **kwargs):
            self.killed = False

        def wait(self, timeout):
            if not self.killed:
                raise subprocess.TimeoutExpired("fixture", timeout)
            return -9

        def kill(self):
            self.killed = True

    monkeypatch.setattr("geosdk_experiments.execution.subprocess.Popen", Process)
    monkeypatch.setattr(
        "geosdk_experiments.execution.subprocess.run", lambda args, **kw: removed.append(args)
    )
    monkeypatch.setattr(
        "geosdk_experiments.execution.uuid.uuid4", lambda: SimpleNamespace(hex="only-this-test")
    )
    result = executor.execute(
        "python", request, tmp_path / "inputs", request.parent / "outputs", tmp_path / "controller"
    )
    assert result["timed_out"] and not result["infrastructure_error"]
    assert removed == [["docker", "rm", "-f", "geosdk-exp-only-this-test"]]


def test_local_python_uses_working_copy_and_omits_model_key(tmp_path, monkeypatch):
    from geosdk_experiments.execution import LocalExecutor

    request = tmp_path / "attempt" / "request"
    request.mkdir(parents=True)
    inputs = tmp_path / "source_inputs"
    inputs.mkdir()
    (inputs / "data.txt").write_text("original", encoding="utf-8")
    monkeypatch.setenv("CUSTOM_MODEL_CREDENTIAL", "private-credential")
    (request / "program.py").write_text(
        """import os,json,pathlib
pathlib.Path("inputs/data.txt").write_text("changed copy")
pathlib.Path("outputs/environment.json").write_text(json.dumps({"has_key": "CUSTOM_MODEL_CREDENTIAL" in os.environ, "input_exists": pathlib.Path("inputs/data.txt").exists()}))
""",
        encoding="utf-8",
    )
    output = request.parent / "outputs"
    result = LocalExecutor(sensitive_env=["CUSTOM_MODEL_CREDENTIAL"]).execute(
        "python", request, inputs, output, tmp_path / "controller"
    )
    assert result["returncode"] == 0
    assert read_json(output / "environment.json") == {"has_key": False, "input_exists": True}
    assert (inputs / "data.txt").read_text() == "original"


def test_local_is_default_and_paths_are_relative(bundle, tmp_path):
    config = ExperimentConfig()
    assert config.execution_backend == "local"
    folder = tmp_path / "local_plan"
    create_plan(bundle, folder, config)
    plan = read_json(folder / "plan.json")
    assert plan["policy"]["execution_backend"] == "local"
    for episode in plan["episodes"]:
        context = read_json(folder / episode["context"])
        assert '"output": "outputs/result.' in context[0]["content"]
        assert '"/inputs/' not in context[0]["content"]


def test_reference_output_name_must_match_public_contract(catalog):
    from geosdk_experiments.pilot_evaluation import verify_reference_contract

    with pytest.raises(GeoError, match="public structure"):
        verify_reference_contract(
            catalog.path("demo:image"), {"type": "Raster", "bands": ["unpublished_name"]}
        )


def test_public_output_contract_file_is_frozen(bundle):
    document = verify_bundle(bundle)
    p = bundle / document["tasks"][0]["output_contract_path"]
    p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(GeoError, match="changed"):
        verify_bundle(bundle)


def test_requested_128000_budget_is_supported_and_cli_defaults_match():
    from pydantic import ValidationError

    from geosdk.cli import parser

    config = ExperimentConfig(max_tokens=128000)
    assert config.max_tokens == 128000 and config.reasoning_effort == "low"
    args = parser().parse_args(["experiment", "plan", "--bundle", "bundle", "--output", "new-plan"])
    assert args.max_tokens == 128000 and args.timeout == 1800
    args = parser().parse_args(
        ["generate", "--catalog", "catalog", "--task", "task", "--output", "new-run"]
    )
    assert args.max_tokens == 128000
    with pytest.raises(ValidationError):
        ExperimentConfig(max_tokens=128001)


def test_stale_frozen_language_cannot_create_contradictory_prompt(bundle, tmp_path):
    p = bundle / "language.json"
    language = read_json(p)
    language["syntax"] = "Historical language forbids reassignment"
    write_json(p, language)
    manifest = read_json(bundle / "bundle.json")
    manifest["files"]["language.json"] = file_sha256(p)
    write_json(bundle / "bundle.json", manifest)
    verify_bundle(bundle)  # It is a coherent old snapshot, not corrupted input.
    with pytest.raises(GeoError, match="prepare a new bundle"):
        create_plan(bundle, tmp_path / "stale-plan", ExperimentConfig())


def test_online_thinking_budget_is_recorded_and_sent(tmp_path):
    from pydantic import ValidationError

    seen = {}

    def respond(request):
        seen.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "result = geo.raster('x')"}, "finish_reason": "stop"}
                ]
            },
        )

    config = ExperimentConfig(
        base_url="https://api.siliconflow.cn/v1",
        model="deepseek-ai/DeepSeek-V4.1-Flash",
        reasoning_effort=None,
        enable_thinking=True,
        thinking_budget=1024,
    )
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        source, error, infrastructure = request_source(
            client, config, [{"role": "user", "content": "test"}], "dummy", tmp_path
        )
    assert source == "result = geo.raster('x')"
    assert error is None and not infrastructure
    assert seen["enable_thinking"] is True and seen["thinking_budget"] == 1024
    assert "reasoning_effort" not in seen
    assert read_json(tmp_path / "request.json") == seen
    with pytest.raises(ValidationError):
        ExperimentConfig(enable_thinking=False, thinking_budget=1024)


def test_eager_worker_runs_from_frozen_core_and_experiment_packages(bundle, tmp_path):
    folder = tmp_path / "eager-worker-plan"
    create_plan(bundle, folder, ExperimentConfig(arms=["eager"]))
    plan, document, config = load_plan(folder)
    item = next(item for item in plan["episodes"] if item["task_id"] == "R01")
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda request: response('result = read_raster("demo:image")')
        )
    ) as client:
        report = run_episode(
            folder, plan, document, config, item, client, "fixture-key", LocalExecutor()
        )
    assert report["final_attempt"]["execution_success"], report["final_attempt"]
    assert report["final_attempt"]["graph_success"] is None


def test_eager_and_sdk_receive_same_task_and_resource_context(bundle, tmp_path):
    from geosdk_experiments.runner import messages_for

    task = verify_bundle(bundle)["tasks"][0]
    eager = messages_for(bundle, task, "eager")
    sdk = messages_for(bundle, task, "sdk")
    assert eager[1] == sdk[1]
    eager_shared = eager[0]["content"].split("Shared task context:\n")[1]
    sdk_shared = sdk[0]["content"].split("Shared task context:\n")[1]
    assert eager_shared == sdk_shared
    assert "read_raster(resource_id)" in eager[0]["content"]
    assert "select_bands" in eager[0]["content"]
    assert "ordinary function calls" in eager[0]["content"]
    assert "geo.raster" not in eager[0]["content"]
    assert "lazy graph" in sdk[0]["content"]


def test_docker_eager_arm_mounts_frozen_sdk_and_worker(tmp_path):
    executor = DockerExecutor()
    executor.image_id = "sha256:test"
    args = executor.command(
        "eager",
        tmp_path / "request",
        tmp_path / "public/inputs",
        tmp_path / "outputs",
        tmp_path / "controller",
        "eager-test",
    )
    text = " ".join(args)
    assert "target=/sdk" in text
    assert "target=/runner/eager_worker.py" in text
    assert "--network none" in text and "--read-only" in text


def test_eager_arm_is_available_in_config_and_cli():
    from geosdk.cli import parser

    config = ExperimentConfig(arms=["python", "eager", "sdk"])
    assert config.arms == ["python", "eager", "sdk"]
    args = parser().parse_args(
        [
            "experiment",
            "plan",
            "--bundle",
            "bundle",
            "--output",
            "plan",
            "--arms",
            "python",
            "eager",
            "sdk",
        ]
    )
    assert args.arms == ["python", "eager", "sdk"]
