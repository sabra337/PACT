from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


class ModelServer:
    def __init__(self, model_id: str, log_path: Path, revision: str | None = None, port: int = 8000,
                 seed: int = 0, tensor_parallel_size: int = 1, max_model_len: int = 8192, dtype: str = "auto",
                 gpu_memory_utilization: float = 0.90, enforce_eager: bool = False, python: str = sys.executable,
                 startup_timeout_s: int = 1800, extra_args: list | None = None):
        from pactlab.llm import resolve_revision

        self.model_id = model_id
        self.revision = resolve_revision(model_id, revision)
        self.port = port
        self.log_path = Path(log_path)
        self.startup_timeout_s = startup_timeout_s
        self.cmd = [python, "-m", "vllm.entrypoints.openai.api_server", "--host", "127.0.0.1", "--port", str(port),
                    "--model", model_id, "--revision", self.revision, "--served-model-name", model_id,
                    "--seed", str(seed), "--tensor-parallel-size", str(tensor_parallel_size),
                    "--max-model-len", str(max_model_len), "--dtype", dtype,
                    "--gpu-memory-utilization", str(gpu_memory_utilization), "--disable-log-requests"]
        if enforce_eager:
            self.cmd.append("--enforce-eager")
        self.cmd += [str(a) for a in (extra_args or [])]
        self.proc = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def describe(self) -> dict:
        return {"model_id": self.model_id, "revision": self.revision, "command": self.cmd}

    def _healthy(self) -> bool:
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(self.url + "/health", timeout=5) as r:
                return r.status == 200
        except Exception:
            return False

    def __enter__(self):
        self._log = open(self.log_path, "w", buffering=1)
        self.proc = subprocess.Popen(self.cmd, stdout=self._log, stderr=subprocess.STDOUT, env=os.environ.copy())
        t0 = time.time()
        while not self._healthy():
            if self.proc.poll() is not None:
                raise RuntimeError(f"model server exited with code {self.proc.returncode}; see {self.log_path.name}")
            if time.time() - t0 > self.startup_timeout_s:
                raise TimeoutError(f"model server not ready after {self.startup_timeout_s}s")
            time.sleep(5)
        print(f"[pactlab] model server ready after {time.time() - t0:.0f}s: {self.model_id}@{self.revision[:10]}")
        return self

    def __exit__(self, *exc):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self._log.close()
        return False
