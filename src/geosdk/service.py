from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field

from .errors import GeoError
from .jobs import JobManager
from .language import compile_source, language_description
from .models import Contract, Graph
from .preview import preview
from .registry import capabilities
from .studio import StudioRuns
from .validation import validate_graph


class CompileRequest(Contract):
    source: str = Field(max_length=32768)


class StudioRequest(Contract):
    task: str = Field(min_length=1, max_length=10000)


def create_app(catalog_path, jobs_root):
    @asynccontextmanager
    async def lifespan(app):
        app.state.manager = JobManager(catalog_path, jobs_root)
        app.state.studio = StudioRuns(app.state.manager)
        yield
        app.state.studio.close()
        app.state.manager.close()

    app = FastAPI(title="GeoSDK research runtime", version="0.1.0", lifespan=lifespan)

    @app.exception_handler(GeoError)
    async def geo_error(request: Request, exc: GeoError):
        status = 404 if exc.code in ("JOB_UNKNOWN", "RESOURCE_UNKNOWN") else 422
        return JSONResponse(status_code=status, content={"error": exc.as_dict()})

    @app.get("/health")
    def health():
        return {"status": "ok", "version": "0.1.0", "llm_configured": StudioRuns.configured()}

    @app.post("/v1/studio/runs", status_code=202)
    def start_studio_run(body: StudioRequest, request: Request):
        return request.app.state.studio.submit(body.task)

    @app.get("/v1/studio/runs/{run_id}")
    def studio_run(run_id: str, request: Request):
        return request.app.state.studio.get(run_id)

    @app.get("/v1/capabilities")
    def get_capabilities():
        return {
            "operations": capabilities(),
            "language": language_description(),
            "graph_schema": Graph.model_json_schema(),
        }

    @app.get("/v1/resources")
    def resources(request: Request):
        return request.app.state.manager.catalog.public_resources()

    @app.get("/v1/studio/resources/{resource_id}")
    def studio_resource(resource_id: str, request: Request):
        import pyogrio
        import rasterio

        catalog = request.app.state.manager.catalog
        resource = catalog.get(resource_id)
        path = catalog.path(resource_id)
        if resource.type == "Raster":
            with rasterio.open(path) as dataset:
                bounds = list(dataset.bounds)
        else:
            bounds = [float(value) for value in pyogrio.read_info(path)["total_bounds"]]
        return {**resource.model_dump(mode="json", exclude={"path"}), "bounds": bounds}

    @app.post("/v1/compile")
    def compile_program(body: CompileRequest, request: Request):
        catalog = request.app.state.manager.catalog
        graph = validate_graph(compile_source(body.source), catalog)
        return {
            "graph": graph.model_dump(mode="json"),
            "graph_sha256": graph.digest(),
            "validation_scope": "program_contract_and_graph",
        }

    @app.post("/v1/validate")
    def validate(body: Graph, request: Request):
        catalog = request.app.state.manager.catalog
        graph = validate_graph(body, catalog)
        return {
            "graph": graph.model_dump(mode="json"),
            "graph_sha256": graph.digest(),
            "validation_scope": "program_contract_and_graph",
        }

    @app.post("/v1/jobs", status_code=202)
    def submit(body: Graph, request: Request):
        return request.app.state.manager.submit(body)

    @app.get("/v1/jobs/{job_id}")
    def get_job(job_id: str, request: Request):
        return request.app.state.manager.get(job_id)

    @app.get("/v1/jobs/{job_id}/outputs/{name}")
    def download(job_id: str, name: str, request: Request):
        path = request.app.state.manager.artifact(job_id, name)
        return FileResponse(path, filename=path.name)

    @app.get("/v1/jobs/{job_id}/outputs/{name}/preview")
    def output_preview(job_id: str, name: str, request: Request):
        manager = request.app.state.manager
        path = manager.artifact(job_id, name)
        output_type = manager.get(job_id)["result"]["outputs"][name]["type"]
        return preview(path, output_type)

    frontend = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if frontend.is_dir() and (frontend / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=frontend / "assets"), name="assets")

        @app.get("/")
        def studio_index():
            return FileResponse(frontend / "index.html")

    return app
