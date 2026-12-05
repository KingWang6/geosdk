"""Explicit execution backends; local virtual-environment execution is the default."""

import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from geosdk.errors import GeoError


class LocalExecutor:
    def __init__(self, python=None, timeout=180, sensitive_env=()):
        self.python = str(Path(python or sys.executable).resolve())
        self.timeout = timeout
        self.sensitive_env = set(sensitive_env)

    def preflight(self):
        probe = subprocess.run(
            [
                self.python,
                "-I",
                "-c",
                "import json,platform,sys,importlib.metadata as m; import numpy,rasterio,geopandas,shapely,pyproj,pyogrio,pydantic; print(json.dumps({'python':platform.python_version(),'python_executable':sys.executable,'gdal':rasterio.__gdal_version__,'geos':shapely.geos_version_string,'proj':pyproj.proj_version_str,'packages':{p:m.version(p) for p in ['numpy','rasterio','geopandas','shapely','pyproj','pyogrio','pydantic']},'all_distributions':{d.metadata['Name']:d.version for d in m.distributions()}}))",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if probe.returncode:
            raise GeoError(
                "EXPERIMENT_ENVIRONMENT",
                "Local GIS interpreter dependency probe failed",
                diagnostic=probe.stderr[-3000:],
            )
        return {
            "executor": "local",
            **json.loads(probe.stdout),
            "execution_timeout_s": self.timeout,
            "filesystem_sandbox": False,
            "network_isolation": False,
            "memory_limit": None,
            "cpu_limit": None,
        }

    def execute(self, arm, request, inputs, output, controller):
        work = request.parent
        shutil.copytree(inputs, work / "inputs")
        output.mkdir()
        (work / "tmp").mkdir()
        if arm == "python":
            args = [self.python, "-I", str(request / "program.py")]
        elif arm == "eager":
            args = [
                self.python,
                "-I",
                str(controller / "eager_worker.py"),
                str(request),
                str(output),
                str(controller / "sdk"),
            ]
        elif arm == "sdk":
            args = [
                self.python,
                "-I",
                str(controller / "sdk_worker.py"),
                str(request),
                str(output),
                str(controller / "sdk"),
            ]
        else:
            raise GeoError("EXPERIMENT_ARM", "Unknown experiment arm")
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in self.sensitive_env
            and not any(
                t in k.upper() for t in ("API_KEY", "APIKEY", "TOKEN", "SECRET", "PASSWORD")
            )
        }
        env.update(
            PROJ_NETWORK="OFF",
            PYTHONDONTWRITEBYTECODE="1",
            OMP_NUM_THREADS="1",
            TEMP=str(work / "tmp"),
            TMP=str(work / "tmp"),
            PYTHONIOENCODING="utf-8",
        )
        (work / "execution-command.json").write_text(json.dumps(args, indent=2), encoding="utf-8")
        stdout, stderr = work / "stdout.txt", work / "stderr.txt"
        started, timed_out = time.perf_counter(), False
        with stdout.open("xb") as out, stderr.open("xb") as err:
            process = subprocess.Popen(
                args,
                cwd=work,
                env=env,
                stdout=out,
                stderr=err,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
                start_new_session=os.name != "nt",
            )
            try:
                code = process.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                        capture_output=True,
                        timeout=15,
                        check=False,
                    )
                else:
                    import signal

                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=15)
                code = -1
        with stderr.open("rb") as stream:
            stream.seek(max(0, stderr.stat().st_size - 8000))
            diagnostic = stream.read().decode("utf-8", errors="replace")
        return {
            "returncode": code,
            "timed_out": timed_out,
            "elapsed_s": time.perf_counter() - started,
            "infrastructure_error": False,
            "diagnostic": diagnostic,
        }


class DockerExecutor:
    def __init__(self, image="geosdk-experiment:1", timeout=180, memory="2g", cpus=2.0):
        self.image = image
        self.timeout = timeout
        self.memory = memory
        self.cpus = cpus
        self.image_id = None

    def preflight(self):
        if shutil.which("docker") is None:
            raise GeoError("EXPERIMENT_ENVIRONMENT", "Docker CLI is not installed")
        try:
            result = subprocess.run(
                ["docker", "image", "inspect", self.image, "--format", "{{.Id}}"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if result.returncode:
                raise GeoError(
                    "EXPERIMENT_ENVIRONMENT",
                    "Docker engine/image unavailable; start Docker and build containers/experiment",
                    diagnostic=result.stderr[-3000:],
                )
            self.image_id = result.stdout.strip()
            probe = subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--network",
                    "none",
                    "--read-only",
                    self.image_id,
                    "python",
                    "-I",
                    "-c",
                    "import json,platform,importlib.metadata as m; import numpy,rasterio,geopandas,shapely,pyproj,pyogrio,pydantic; print(json.dumps({'packages':{p:m.version(p) for p in ['numpy','rasterio','geopandas','shapely','pyproj','pyogrio','pydantic']},'python':platform.python_version(),'gdal':rasterio.__gdal_version__,'geos':shapely.geos_version_string,'proj':pyproj.proj_version_str,'all_distributions':{d.metadata['Name']:d.version for d in m.distributions()}}))",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if probe.returncode:
                raise GeoError(
                    "EXPERIMENT_ENVIRONMENT",
                    "GIS container dependency probe failed",
                    diagnostic=probe.stderr[-3000:],
                )
            return {
                "executor": "docker",
                "image_id": self.image_id,
                **json.loads(probe.stdout),
                "network": "none",
                "read_only_root": True,
                "memory": self.memory,
                "cpus": self.cpus,
                "execution_timeout_s": self.timeout,
            }
        except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
            raise GeoError(
                "EXPERIMENT_ENVIRONMENT", "Container preflight failed", reason=str(exc)
            ) from exc

    @staticmethod
    def _mount(path, target, readonly=True):
        path = Path(path).resolve()
        if "," in str(path):
            raise GeoError("EXPERIMENT_PATH", "Docker mount paths may not contain commas")
        return [
            "--mount",
            f"type=bind,source={path},target={target}" + (",readonly" if readonly else ""),
        ]

    def command(self, arm, request, inputs, output, controller, name):
        if self.image_id is None:
            raise GeoError("EXPERIMENT_ENVIRONMENT", "Run container preflight before execution")
        args = [
            "docker",
            "run",
            "--rm",
            "--name",
            name,
            "--init",
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            "65534:65534",
            "--pids-limit",
            "128",
            "--memory",
            self.memory,
            "--memory-swap",
            self.memory,
            "--cpus",
            str(self.cpus),
            "--tmpfs",
            "/tmp:rw,nosuid,nodev,size=512m",
            "--env",
            "PROJ_NETWORK=OFF",
            "--env",
            "PYTHONDONTWRITEBYTECODE=1",
            "--env",
            "OMP_NUM_THREADS=1",
        ]
        args += (
            self._mount(request, "/request")
            + self._mount(inputs, "/inputs")
            + self._mount(output, "/outputs", False)
        )
        if arm == "sdk":
            args += self._mount(controller / "sdk", "/sdk")
            args += self._mount(controller / "sdk_worker.py", "/runner/sdk_worker.py")
            entry = "/runner/sdk_worker.py"
        elif arm == "eager":
            args += self._mount(controller / "sdk", "/sdk")
            args += self._mount(controller / "eager_worker.py", "/runner/eager_worker.py")
            entry = "/runner/eager_worker.py"
        elif arm == "python":
            entry = "/request/program.py"
        else:
            raise GeoError("EXPERIMENT_ARM", "Unknown experiment arm")
        return args + [self.image_id, "python", "-I", entry]

    def execute(self, arm, request, inputs, output, controller):
        output.mkdir()
        name = "geosdk-exp-" + uuid.uuid4().hex
        args = self.command(arm, request, inputs, output, controller, name)
        (request.parent / "execution-command.json").write_text(
            json.dumps(args, indent=2), encoding="utf-8"
        )
        stdout, stderr = request.parent / "stdout.txt", request.parent / "stderr.txt"
        started = time.perf_counter()
        timed_out = False
        with stdout.open("xb") as out, stderr.open("xb") as err:
            process = subprocess.Popen(args, stdout=out, stderr=err)
            try:
                code = process.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                # Only this randomly named container, including children, is stopped.
                subprocess.run(
                    ["docker", "rm", "-f", name], capture_output=True, timeout=15, check=False
                )
                process.kill()
                process.wait(timeout=15)
                code = -1
        with stderr.open("rb") as stream:
            stream.seek(max(0, stderr.stat().st_size - 8000))
            diagnostic = stream.read().decode("utf-8", errors="replace")
        return {
            "returncode": code,
            "timed_out": timed_out,
            "elapsed_s": time.perf_counter() - started,
            "infrastructure_error": code in (125, 126, 127),
            "diagnostic": diagnostic,
        }
