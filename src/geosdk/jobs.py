import json
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .catalog import Catalog
from .errors import GeoError
from .validation import validate_graph


class JobManager:
    def __init__(self, catalog_path, root, workers=2, timeout=180):
        self.catalog_path = Path(catalog_path).resolve()
        self.catalog = Catalog.from_file(self.catalog_path)
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.database = self.root / "jobs.sqlite3"
        self.timeout = timeout
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self._lock = threading.Lock()
        self._closed = False
        with self._connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, status TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL, graph TEXT NOT NULL, result TEXT, error TEXT)"
            )

    def _connect(self):
        return sqlite3.connect(self.database, timeout=30)

    def _update(self, job_id, status, result=None, error=None):
        with self._connect() as db:
            db.execute(
                "UPDATE jobs SET status=?, updated=?, result=?, error=? WHERE id=?",
                (
                    status,
                    time.time(),
                    json.dumps(result) if result else None,
                    json.dumps(error) if error else None,
                    job_id,
                ),
            )

    def submit(self, graph):
        graph = validate_graph(graph, self.catalog)
        document = {
            "schema_version": "geosdk.catalog/1",
            "resources": [
                self.catalog.get(r.id)
                .model_copy(update={"path": str(self.catalog.path(r.id, verify=False))})
                .model_dump(mode="json")
                for r in graph.resources
            ],
        }
        with self._lock:
            if self._closed:
                raise GeoError("SERVICE_CLOSED", "Job manager is closed")
            with self._connect() as db:
                if (
                    db.execute(
                        "SELECT count(*) FROM jobs WHERE status IN ('queued','running')"
                    ).fetchone()[0]
                    >= 16
                ):
                    raise GeoError("JOB_LIMIT", "Job queue is full")
                job_id = uuid.uuid4().hex
                tick = time.time()
            job_dir = self.root / job_id
            job_dir.mkdir()
            (job_dir / "graph.json").write_text(graph.model_dump_json(indent=2), encoding="utf-8")
            # 为作业冻结所需目录定义；实际数据内容由工作进程核对。
            (job_dir / "catalog.json").write_text(
                json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            with self._connect() as db:
                db.execute(
                    "INSERT INTO jobs (id,status,created,updated,graph) VALUES (?,?,?,?,?)",
                    (job_id, "queued", tick, tick, graph.model_dump_json()),
                )
            self.pool.submit(self._run, job_id)
        return self.get(job_id)

    def _run(self, job_id):
        directory = self.root / job_id
        self._update(job_id, "running")
        try:
            with (directory / "worker.log").open("w", encoding="utf-8") as log:
                completed = subprocess.run(
                    [sys.executable, "-m", "geosdk.worker", str(directory)],
                    stdout=log,
                    stderr=log,
                    timeout=self.timeout,
                    check=False,
                )
            payload_path = directory / "worker-result.json"
            if not payload_path.is_file():
                raise GeoError(
                    "WORKER_CRASH",
                    "Worker exited without a result",
                    returncode=completed.returncode,
                )
            payload = json.loads(payload_path.read_text(encoding="utf-8"))
            if completed.returncode != 0 or "error" in payload:
                self._update(
                    job_id,
                    "failed",
                    error=payload.get(
                        "error", {"code": "WORKER_CRASH", "message": "Worker failed"}
                    ),
                )
            else:
                self._update(job_id, "succeeded", result=payload["result"])
        except subprocess.TimeoutExpired:
            self._update(
                job_id,
                "failed",
                error={"code": "JOB_TIMEOUT", "message": "Worker exceeded the time limit"},
            )
        except Exception as exc:
            self._update(job_id, "failed", error={"code": "WORKER", "message": str(exc)})

    def get(self, job_id):
        if len(job_id) != 32 or any(c not in "0123456789abcdef" for c in job_id):
            raise GeoError("JOB_UNKNOWN", "Job is not registered")
        with self._connect() as db:
            db.row_factory = sqlite3.Row
            row = db.execute(
                "SELECT id,status,created,updated,result,error FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
        if row is None:
            raise GeoError("JOB_UNKNOWN", "Job is not registered")
        result = dict(row)
        for key in ("result", "error"):
            if result[key] is not None:
                result[key] = json.loads(result[key])
        return result

    def artifact(self, job_id, output_name):
        job = self.get(job_id)
        if job["status"] != "succeeded":
            raise GeoError("JOB_STATE", "Results are available only for successful jobs")
        output = job["result"]["outputs"].get(output_name)
        if output is None:
            raise GeoError("OUTPUT", "Output is not registered")
        root = self.root / job_id / "outputs"
        path = (root / output["path"]).resolve()
        if path.parent != root or not path.is_file():
            raise GeoError("OUTPUT", "Result artifact is unavailable")
        return path

    def close(self):
        with self._lock:
            self._closed = True
        self.pool.shutdown(wait=True)
