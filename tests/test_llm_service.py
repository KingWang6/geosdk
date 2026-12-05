import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from geosdk import GeoError
from geosdk.demo import PROGRAM, native_graph
from geosdk.llm import ModelConfig, generate
from geosdk.service import create_app


def test_model_repair_keeps_original_and_hides_key(catalog, tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_MODEL_KEY", "not-for-log")
    requests = []

    def respond(request):
        assert request.headers["Authorization"] == "Bearer not-for-log"
        requests.append(json.loads(request.content))
        source = "result = geo.raster('invented-resource')" if len(requests) == 1 else PROGRAM
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": source}, "finish_reason": "stop"}],
                "usage": {"total_tokens": 100},
            },
        )

    result = generate(
        "Compute NDVI zonal statistics",
        catalog,
        ModelConfig("http://model/v1", "test", "TEST_MODEL_KEY"),
        tmp_path / "generation",
        transport=httpx.MockTransport(respond),
    )
    assert result["attempts"] == 2
    assert len(requests[0]["messages"]) == 2
    assert requests[1]["messages"][2]["content"] == "result = geo.raster('invented-resource')"
    assert "RESOURCE_UNKNOWN" in requests[1]["messages"][3]["content"]
    logs = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "generation").iterdir())
    assert "not-for-log" not in logs
    assert "expected.json" not in requests[0]["messages"][0]["content"]


def test_model_truncation_is_reported(catalog, tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_MODEL_KEY", "test")
    transport = httpx.MockTransport(
        lambda r: httpx.Response(
            200, json={"choices": [{"message": {"content": PROGRAM}, "finish_reason": "length"}]}
        )
    )
    with pytest.raises(GeoError) as error:
        generate(
            "task",
            catalog,
            ModelConfig("http://model/v1", "test", "TEST_MODEL_KEY"),
            tmp_path / "generation",
            max_repairs=0,
            transport=transport,
        )
    assert error.value.code == "MODEL_TRUNCATED"


def test_generic_generate_transmits_explicit_low(catalog, tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_LOW_KEY", "fixture-key")
    seen = []

    def respond(request):
        seen.append(json.loads(request.content))
        return httpx.Response(
            200, json={"choices": [{"message": {"content": PROGRAM}, "finish_reason": "stop"}]}
        )

    generate(
        "task",
        catalog,
        ModelConfig("http://model/v1", "qwen", "TEST_LOW_KEY", reasoning_effort="low"),
        tmp_path / "low",
        max_repairs=0,
        transport=httpx.MockTransport(respond),
    )
    assert seen[0]["reasoning_effort"] == "low"
    context = json.loads((tmp_path / "low/request-context.json").read_text(encoding="utf-8"))
    assert context["reasoning_effort"] == "low"


def test_http_compile_job_execution_and_download(catalog, tmp_path):
    with TestClient(create_app(catalog.base_dir / "catalog.json", tmp_path / "jobs")) as client:
        assert client.get("/health").status_code == 200
        resources = client.get("/v1/resources").json()
        assert all("path" not in r for r in resources)
        assert client.get("/v1/capabilities").json()["operations"]
        compiled = client.post("/v1/compile", json={"source": PROGRAM})
        assert compiled.status_code == 200, compiled.text
        checked = client.post("/v1/validate", json=compiled.json()["graph"])
        assert checked.status_code == 200
        submitted = client.post("/v1/jobs", json=compiled.json()["graph"])
        assert submitted.status_code == 202, submitted.text
        job_id = submitted.json()["id"]
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            job = client.get(f"/v1/jobs/{job_id}").json()
            if job["status"] in ("succeeded", "failed"):
                break
            time.sleep(0.05)
        assert job["status"] == "succeeded", job
        artifact = client.get(f"/v1/jobs/{job_id}/outputs/result")
        assert artifact.status_code == 200
        assert artifact.content[:16] == b"SQLite format 3\x00"
        assert client.post("/v1/compile", json={"source": "import os"}).status_code == 422
        assert client.get("/v1/jobs/not-a-job").status_code == 404


def test_direct_json_uses_same_validation(catalog, tmp_path):
    with TestClient(create_app(catalog.base_dir / "catalog.json", tmp_path / "jobs")) as client:
        graph = native_graph().model_dump(mode="json")
        graph["nodes"][0]["operator"] = "geo:arbitrary:v1"
        response = client.post("/v1/jobs", json=graph)
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "UNKNOWN_OPERATION"


def test_worker_failure_is_recorded_without_published_result(catalog, tmp_path):
    with TestClient(create_app(catalog.base_dir / "catalog.json", tmp_path / "jobs")) as client:
        with (catalog.base_dir / "image.tif").open("ab") as stream:
            stream.write(b"modified")
        response = client.post("/v1/jobs", json=native_graph().model_dump(mode="json"))
        assert response.status_code == 202
        job_id = response.json()["id"]
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            job = client.get(f"/v1/jobs/{job_id}").json()
            if job["status"] in ("succeeded", "failed"):
                break
            time.sleep(0.05)
        assert job["status"] == "failed"
        assert job["error"]["code"] == "RESOURCE_CHANGED"
        assert job["result"] is None
        assert client.get(f"/v1/jobs/{job_id}/outputs/result").status_code == 422
