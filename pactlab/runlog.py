from __future__ import annotations

import contextlib
import datetime as dt
import gzip
import shutil
import hashlib
import io
import json
import os
import platform
import socket
import subprocess
import threading
import sys
import traceback
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
REGISTRY = RUNS_DIR / "REGISTRY.jsonl"
MAX_FILE_BYTES = 95 * 1024 * 1024
GZIP_ABOVE_BYTES = 40 * 1024 * 1024


GZIP_NAMES = {"judge_calls.jsonl"}


def compress_large_files(run_dir: Path, above: int = GZIP_ABOVE_BYTES) -> list:
    out = []
    for p in sorted(Path(run_dir).rglob("*")):
        if p.is_file() and p.name in GZIP_NAMES and p.stat().st_size > above:
            gz = p.with_name(p.name + ".gz")
            digest = sha256_file(p)
            with open(p, "rb") as src, gzip.open(gz, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            out.append({"file": str(p.relative_to(run_dir)), "bytes": p.stat().st_size, "sha256": digest,
                        "now": str(gz.relative_to(run_dir))})
            p.unlink()
    return out


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True).strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state() -> dict:
    dirty = _git("status", "--porcelain", "--", ".", ":(exclude)runs")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "tags_at_commit": [t for t in _git("tag", "--points-at", "HEAD").splitlines() if t],
        "dirty_paths": dirty.splitlines(),
    }


def machine_info() -> dict:
    info = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "kaggle": bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")),
        "runpod_pod_id": os.environ.get("RUNPOD_POD_ID"),
        "machine_profile": os.environ.get("PACT_MACHINE"),
    }
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True
        )
        info["gpus"] = [line.strip() for line in out.strip().splitlines()]
    except Exception:
        info["gpus"] = []
    return info


def package_versions(names=("vllm", "torch", "transformers", "huggingface_hub", "numpy", "pandas")) -> dict:
    from importlib import metadata

    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


SECRET_ENV_VARS = ("HF_TOKEN", "GH_TOKEN", "HUGGING_FACE_HUB_TOKEN", "OPENAI_API_KEY", "RUNPOD_API_KEY")


def redact(text: str) -> str:
    for name in SECRET_ENV_VARS:
        val = os.environ.get(name)
        if val:
            for v in {val, val.strip()}:
                if len(v) >= 8:
                    text = text.replace(v, f"[REDACTED {name}]")
    return text


class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        s = redact(s)
        for st in self.streams:
            st.write(s)
            st.flush()
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


class RunRecorder:
    def __init__(self, experiment: str, phase: int, config: dict, inputs: list[str | Path] = (), step: str = "main",
                 allow_dirty: bool = False):
        self.experiment = experiment
        self.phase = phase
        self.config = config
        self.step = step
        self.inputs = [Path(p) for p in inputs]
        self.allow_dirty = allow_dirty
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        exp_slug = experiment.replace(".", "-")
        self.run_id = f"{stamp}_{exp_slug}_{step}_{uuid.uuid4().hex[:6]}"
        self.dir = RUNS_DIR / exp_slug / self.run_id
        self.manifest: dict = {}
        self._files: dict[str, object] = {}
        self._write_lock = threading.Lock()
        self.sync_files: set[str] = set()

    def __enter__(self):
        state = git_state()
        if state["dirty_paths"] and not self.allow_dirty:
            raise SystemExit(
                "Refusing to run: tracked code has uncommitted changes. Commit first so results map to a commit.\n"
                + "\n".join(state["dirty_paths"])
            )
        self.dir.mkdir(parents=True, exist_ok=False)
        self._log_fh = open(self.dir / "run.log", "w", buffering=1)
        self._old_out, self._old_err = sys.stdout, sys.stderr
        sys.stdout = _Tee(self._old_out, self._log_fh)
        sys.stderr = _Tee(self._old_err, self._log_fh)
        self.manifest = {
            "run_id": self.run_id,
            "experiment": self.experiment,
            "phase": self.phase,
            "step": self.step,
            "status": "running",
            "started_utc": _now(),
            "ended_utc": None,
            "git": state,
            "config": self.config,
            "config_sha256": hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest(),
            "inputs": {str(p.relative_to(REPO_ROOT) if p.is_relative_to(REPO_ROOT) else p): sha256_file(p)
                       for p in self.inputs},
            "machine": machine_info(),
            "packages": package_versions(),
            "argv": sys.argv,
            "notes": [],
        }
        self._write_manifest()
        self._registry({"event": "start"})
        print(f"[pactlab] run {self.run_id} started; folder {self.dir.relative_to(REPO_ROOT)}")
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.manifest["status"] = "ok"
        elif exc_type is KeyboardInterrupt:
            self.manifest["status"] = "killed"
        else:
            self.manifest["status"] = "failed"
            self.manifest["error"] = redact("".join(traceback.format_exception(exc_type, exc, tb)))
            print(self.manifest["error"], file=sys.stderr)
        self.manifest["ended_utc"] = _now()
        with self._write_lock:
            for fh in self._files.values():
                fh.close()
        compressed = compress_large_files(self.dir)
        if compressed:
            self.manifest["compressed_at_end"] = compressed
        self._write_manifest()
        sys.stdout, sys.stderr = self._old_out, self._old_err
        self._log_fh.close()
        self._checksums()
        self._registry({"event": "end", "status": self.manifest["status"]})
        print(f"[pactlab] run {self.run_id} ended with status {self.manifest['status']}")
        return False

    def _jsonl(self, name: str, record: dict, gz: bool = False):
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._write_lock:
            if name not in self._files:
                path = self.dir / name
                self._files[name] = gzip.open(path, "at", encoding="utf-8") if gz else open(path, "a", buffering=1)
            self._files[name].write(line)
            if name in self.sync_files:
                self._files[name].flush()

    def close_file(self, name: str):
        with self._write_lock:
            fh = self._files.pop(name, None)
            if fh is not None:
                fh.close()

    def flush_calls(self):
        self.close_file("calls.jsonl.gz")

    def log_item(self, record: dict):
        self._jsonl("items.jsonl", record)

    def log_call(self, record: dict):
        self._jsonl("calls.jsonl.gz", record, gz=True)

    def log_decision(self, record: dict):
        self._jsonl("decisions.jsonl", record)

    def note(self, text: str):
        self.manifest["notes"].append({"utc": _now(), "text": text})
        self._write_manifest()

    def set(self, key: str, value):
        self.manifest[key] = value
        self._write_manifest()

    def _write_manifest(self):
        with open(self.dir / "manifest.json", "w") as f:
            json.dump(self.manifest, f, indent=2, ensure_ascii=False, default=str)

    def _registry(self, extra: dict):
        RUNS_DIR.mkdir(exist_ok=True)
        rec = {"utc": _now(), "run_id": self.run_id, "experiment": self.experiment, "step": self.step,
               "commit": self.manifest.get("git", {}).get("commit"), **extra}
        with open(REGISTRY, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def _checksums(self):
        lines = []
        for p in sorted(self.dir.rglob("*")):
            if p.is_file() and p.name != "checksums.sha256":
                if p.stat().st_size > MAX_FILE_BYTES:
                    lines.append(f"# TOO LARGE FOR GIT, upload as release asset: {p.name}")
                lines.append(f"{sha256_file(p)}  {p.relative_to(self.dir)}")
        (self.dir / "checksums.sha256").write_text("\n".join(lines) + "\n")


def verify_run(run_dir: str | Path) -> bool:
    run_dir = Path(run_dir)
    ok = True
    for line in (run_dir / "checksums.sha256").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        digest, rel = line.split("  ", 1)
        if "__pycache__/" in rel and not (run_dir / rel).exists():
            continue
        path = run_dir / rel
        if not path.exists() and path.with_name(path.name + ".gz").exists():
            with gzip.open(path.with_name(path.name + ".gz"), "rb") as f:
                h = hashlib.sha256()
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != digest:
                print(f"CHANGED: {rel} (gzipped copy)")
                ok = False
            continue
        if sha256_file(path) != digest:
            print(f"CHANGED: {rel}")
            ok = False
    return ok


def finished_ok(experiment: str, step: str) -> str | None:
    if not REGISTRY.exists():
        return None
    for line in open(REGISTRY):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("experiment") == experiment and r.get("step") == step and r.get("event") == "end" \
                and r.get("status") == "ok":
            return r["run_id"]
    return None
