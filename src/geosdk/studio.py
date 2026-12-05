"""Small asynchronous coordinator for the single-page research prototype."""

import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from .errors import GeoError
from .llm import ModelConfig, generate


_GREETING_ONLY = re.compile(
    r"(?:你好|您好|嗨|哈喽|hello|hi|hey|早上好|下午好|晚上好|早安|晚安|谢谢|你是谁)"
    r"[\s!！,.。，?？~～]*",
    re.IGNORECASE,
)


class StudioRuns:
    def __init__(self, jobs):
        self.jobs = jobs
        self.root = jobs.root / "studio-runs"
        self.root.mkdir(exist_ok=True)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.lock = threading.Lock()
        self.runs = {}

    @staticmethod
    def configured():
        return bool(os.environ.get("GEOSDK_BASE_URL") and os.environ.get("GEOSDK_MODEL")
                    and os.environ.get("GEOSDK_API_KEY"))

    def submit(self, task):
        task = task.strip()
        if _GREETING_ONLY.fullmatch(task):
            raise GeoError("TASK_OUT_OF_SCOPE", "请输入具体的 GIS 分析任务，例如：计算 img_may 的 NDVI。")
        if not self.configured():
            raise GeoError("MODEL_CONFIG", "Set GEOSDK_BASE_URL, GEOSDK_MODEL and GEOSDK_API_KEY")
        run_id = uuid.uuid4().hex
        record = {
            "id": run_id, "task": task, "status": "generating", "attempt": 0,
            "attempts": [], "source": None, "graph": None, "graph_sha256": None,
            "job_id": None, "error": None, "result": None, "created": time.time(),
            "generation_elapsed_s": None,
        }
        with self.lock:
            self.runs[run_id] = record
        self.pool.submit(self._run, run_id)
        return self.get(run_id)

    def _event(self, run_id, event):
        with self.lock:
            record = self.runs[run_id]
            if event["phase"] == "attempt_failed":
                record["attempts"].append({
                    "number": event["attempt"], "source": event.get("source"),
                    "error": event.get("error"), "accepted": False,
                })
                record["status"] = "generating"
            else:
                record["status"] = event["phase"]
                record["attempt"] = event["attempt"]
                if event.get("source") is not None:
                    record["source"] = event["source"]

    def _run(self, run_id):
        with self.lock:
            task = self.runs[run_id]["task"]
        started = time.perf_counter()
        try:
            effort = os.environ.get("GEOSDK_REASONING_EFFORT") or None
            config = ModelConfig(
                os.environ["GEOSDK_BASE_URL"], os.environ["GEOSDK_MODEL"],
                reasoning_effort=effort,
            )
            generated = generate(
                task, self.jobs.catalog, config, self.root / run_id,
                max_repairs=1, on_event=lambda e: self._event(run_id, e),
            )
            with self.lock:
                record = self.runs[run_id]
                record["generation_elapsed_s"] = time.perf_counter() - started
                record["source"] = generated["source"]
                record["graph"] = generated["graph"].model_dump(mode="json")
                record["graph_sha256"] = generated["graph"].digest()
                record["attempts"].append({
                    "number": generated["attempts"], "source": generated["source"],
                    "error": None, "accepted": True,
                })
                record["status"] = "executing"
            job = self.jobs.submit(generated["graph"])
            with self.lock:
                self.runs[run_id]["job_id"] = job["id"]
        except GeoError as exc:
            with self.lock:
                self.runs[run_id].update(status="failed", error=exc.as_dict())
        except Exception as exc:
            with self.lock:
                self.runs[run_id].update(
                    status="failed", error={"code": "STUDIO_RUN", "message": str(exc)}
                )

    def get(self, run_id):
        with self.lock:
            if run_id not in self.runs:
                raise GeoError("JOB_UNKNOWN", "Studio run is not registered")
            record = self.runs[run_id].copy()
            record["attempts"] = [attempt.copy() for attempt in record["attempts"]]
        if record["job_id"] and record["status"] == "executing":
            job = self.jobs.get(record["job_id"])
            if job["status"] in ("succeeded", "failed"):
                record["status"] = "completed" if job["status"] == "succeeded" else "failed"
                record["result"] = job["result"]
                record["error"] = job["error"]
                with self.lock:
                    self.runs[run_id].update(
                        status=record["status"], result=record["result"], error=record["error"]
                    )
        return record

    def close(self):
        self.pool.shutdown(wait=True)
