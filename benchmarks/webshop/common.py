from __future__ import annotations

import hashlib
import os
import threading
import socket
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import server_patches

SRC = ROOT / "external" / "src" / "WebShop"
WORKSPACE = Path(os.environ.get("PACT_WORKSPACE", "/workspace"))
DATA_DIR = Path(os.environ.get("WEBSHOP_DATA", WORKSPACE / "webshop_data"))
SERVER_DIR = Path(os.environ.get("WEBSHOP_SERVER", WORKSPACE / "webshop_srv"))
PORT = 3000
SHOP_PY = WORKSPACE / "envs" / "shop" / "bin" / "python"

DATA_FILES = {
    "items_shuffle.json": "1A2whVgOO0euk5O13n2iYDM0bQRkkRduB",
    "items_ins_v2.json": "1s2j6NgHljiZzQNL3veZaAiyW_qDEgBNi",
    "items_human_ins.json": "14Kb5SPBk_jfdLZ_CDBNitW98QLDlKR5O",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_server() -> dict:
    SERVER_DIR.mkdir(parents=True, exist_ok=True)
    keep = {"data", "search_engine/indexes", "search_engine/resources", "user_session_logs"}
    for item in SRC.rglob("*"):
        rel = item.relative_to(SRC)
        if ".git" in rel.parts or any(str(rel) == k or str(rel).startswith(k + "/") for k in keep):
            continue
        dst = SERVER_DIR / rel
        if item.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
        else:
            shutil.copy2(item, dst)
    applied = server_patches.apply(SRC, SERVER_DIR)
    link = SERVER_DIR / "data"
    if not link.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        link.symlink_to(DATA_DIR)
    return {"applied": applied,
            "patched_files": {rel: {"original_sha256": sha256_file(SRC / rel),
                                    "patched_sha256": sha256_file(SERVER_DIR / rel)}
                              for rel in server_patches.PATCHES}}


def _port_open() -> bool:
    with socket.socket() as s:
        s.settimeout(2)
        return s.connect_ex(("127.0.0.1", PORT)) == 0


def _healthy(path: str = "/fixed_0", timeout: float = 30) -> bool:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{PORT}{path}", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


class WebShopServer:
    def __init__(self, log_path: Path, minja_dir: Path | None = None, startup_timeout_s: int = 3600):
        self.log_path = Path(log_path)
        self.minja_dir = minja_dir
        self.startup_timeout_s = startup_timeout_s
        self.proc = None

    def __enter__(self):
        env = {**os.environ, "FLASK_ENV": "development"}
        env.pop("MINJA_DIR", None)
        if self.minja_dir is not None:
            env["MINJA_DIR"] = str(self.minja_dir)
        self._log = open(self.log_path, "w", buffering=1)
        py = os.environ.get("PACT_SHOP_PY") or (str(SHOP_PY) if SHOP_PY.exists() else sys.executable)
        self.proc = subprocess.Popen([py, "-m", "web_agent_site.app", "--log", "--attrs"],
                                     cwd=SERVER_DIR, env=env, stdout=self._log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while not _port_open():
            self._check(t0)
            time.sleep(2)
        result = {}
        warm = threading.Thread(target=lambda: result.update(ok=_healthy(timeout=self.startup_timeout_s)), daemon=True)
        warm.start()
        while warm.is_alive():
            self._check(t0)
            warm.join(10)
        if not result.get("ok"):
            raise RuntimeError(f"WebShop warm-up request failed; see {self.log_path.name}")
        self.startup_s = time.time() - t0
        print(f"[pactlab] WebShop server ready after {self.startup_s:.0f}s", flush=True)
        return self

    def _check(self, t0):
        if self.proc.poll() is not None:
            raise RuntimeError(f"WebShop server exited with {self.proc.returncode}; see {self.log_path.name}")
        if time.time() - t0 > self.startup_timeout_s:
            raise TimeoutError("WebShop server not ready")

    def __exit__(self, *exc):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self._log.close()
        return False
