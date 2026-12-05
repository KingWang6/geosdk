import base64
import time

from fastapi.testclient import TestClient
import pytest

from geosdk.demo import native_graph
from geosdk.language import compile_source
from geosdk.preview import preview
from geosdk.runtime import Executor
from geosdk.service import create_app
from geosdk.validation import validate_graph


def test_published_vector_and_raster_previews(catalog, tmp_path):
    vector = Executor(catalog).execute(native_graph(), tmp_path / "vector")
    vector_path = tmp_path / "vector" / vector["outputs"]["result"]["path"]
    displayed = preview(vector_path, "Vector")
    assert displayed["type"] == "Vector"
    assert len(displayed["geojson"]["features"]) == 3

    graph = validate_graph(compile_source(
        'image = geo.raster("demo:image")\n'
        'result = image.normalized_difference("B8", "B4", name="NDVI")\n'
    ), catalog)
    raster = Executor(catalog).execute(graph, tmp_path / "raster")
    raster_path = tmp_path / "raster" / raster["outputs"]["result"]["path"]
    displayed = preview(raster_path, "Raster")
    assert displayed["type"] == "Raster"
    assert displayed["crs"] == "EPSG:3857"
    assert base64.b64decode(displayed["image"].split(",", 1)[1]).startswith(b"\x89PNG")
    assert displayed["range"][1] > displayed["range"][0]


def test_studio_run_connects_generation_graph_job_and_preview(catalog, tmp_path, monkeypatch):
    from geosdk.demo import PROGRAM

    monkeypatch.setenv("GEOSDK_BASE_URL", "http://model/v1")
    monkeypatch.setenv("GEOSDK_MODEL", "test")
    monkeypatch.setenv("GEOSDK_API_KEY", "fixture-key")

    def fake_generate(task, catalog, config, output_dir, max_repairs, on_event):
        assert task == "Calculate NDVI statistics"
        on_event({"phase": "generating", "attempt": 1})
        on_event({"phase": "validating", "attempt": 1, "source": PROGRAM})
        return {"graph": validate_graph(compile_source(PROGRAM), catalog), "source": PROGRAM, "attempts": 1}

    monkeypatch.setattr("geosdk.studio.generate", fake_generate)
    with TestClient(create_app(catalog.base_dir / "catalog.json", tmp_path / "jobs")) as client:
        assert client.get("/health").json()["llm_configured"]
        assert len(client.get("/v1/studio/resources/demo:zones").json()["bounds"]) == 4
        created = client.post("/v1/studio/runs", json={"task": "Calculate NDVI statistics"})
        assert created.status_code == 202
        run_id = created.json()["id"]
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            run = client.get(f"/v1/studio/runs/{run_id}").json()
            if run["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)
        assert run["status"] == "completed", run
        assert run["source"] == PROGRAM
        assert run["graph"]["nodes"]
        assert run["attempts"][0]["accepted"]
        response = client.get(f'/v1/jobs/{run["job_id"]}/outputs/result/preview')
        assert response.status_code == 200
        assert response.json()["type"] == "Vector"


def test_studio_rejects_greetings_without_generating_gis_program(monkeypatch):
    from geosdk.errors import GeoError
    from geosdk.studio import StudioRuns

    monkeypatch.delenv("GEOSDK_API_KEY", raising=False)
    studio = StudioRuns.__new__(StudioRuns)
    for task in ("你好", "你好！", "Hello", "谢谢"):
        with pytest.raises(GeoError) as raised:
            studio.submit(task)
        assert raised.value.code == "TASK_OUT_OF_SCOPE"
    with pytest.raises(GeoError) as raised:
        studio.submit("你好，请计算 img_may 的 NDVI")
    assert raised.value.code == "MODEL_CONFIG"
