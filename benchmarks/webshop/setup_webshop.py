import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA_DIR, DATA_FILES, PORT, ROOT, SERVER_DIR, SRC, WebShopServer, prepare_server, sha256_file
sys.path.insert(0, str(ROOT))
from pactlab.runlog import RunRecorder

CFG = {"experiment": "E2.4", "phase": 2, "benchmark": "webshop_setup",
       "webshop_commit": json.loads((ROOT / "external" / "sources.json").read_text())["repos"]["WebShop"]["commit"],
       "data_files": DATA_FILES}


def sh(cmd, cwd=None):
    print("$", cmd, flush=True)
    p = subprocess.run(cmd, shell=True, executable="/bin/bash", cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(p.stdout[-20000:], flush=True)
    if p.returncode != 0:
        raise SystemExit(f"command failed ({p.returncode}): {cmd}")
    return p.stdout


IMAGE = "longinyu/agentbench-webshop@sha256:e8bd3b120fe57653ecd902a6629d11a7d68f738e15f56a7e0aefdc1139f38b09"
CRANE_VERSION = "v0.20.2"
CRANE_TGZ = "go-containerregistry_Linux_x86_64.tar.gz"
PAPER_N_PRODUCTS = 1181436
HF_MIRROR_SHA256 = {"items_ins_v2.json": "1d36af476bdb8f82a5da62bd8acdabe54cd8de2fa84010d37da5c4890feb447e"}


def drive_download(fid: str, part: Path) -> bool:
    try:
        sh(f"{sys.executable} -m gdown --no-cookies 'https://drive.google.com/uc?id={fid}' -O {part}")
        return True
    except SystemExit as e:
        print(f"Drive download failed: {e}", flush=True)
        part.unlink(missing_ok=True)
        return False


def crane() -> Path:
    tools = DATA_DIR.parent / "tools" / f"crane-{CRANE_VERSION}"
    exe = tools / "crane"
    if not exe.exists():
        tools.mkdir(parents=True, exist_ok=True)
        base = f"https://github.com/google/go-containerregistry/releases/download/{CRANE_VERSION}"
        sh(f"curl -fsSL -o {tools / CRANE_TGZ} {base}/{CRANE_TGZ} && curl -fsSL -o {tools / 'checksums.txt'} {base}/checksums.txt")
        want = [l.split()[0] for l in (tools / "checksums.txt").read_text().splitlines() if l.endswith(CRANE_TGZ)]
        got = sha256_file(tools / CRANE_TGZ)
        if want != [got]:
            raise SystemExit(f"crane archive checksum mismatch: release says {want}, file is {got}")
        sh(f"tar --no-same-owner -xzf {tools / CRANE_TGZ} -C {tools} crane")
    return exe


def extract_from_image(names: list[str], run) -> dict:
    exe = crane()
    sh(f"{exe} version")
    manifest = sh(f"{exe} manifest {IMAGE}")
    (run.dir / "image_manifest.json").write_text(manifest)
    (run.dir / "image_config.json").write_text(sh(f"{exe} config {IMAGE}"))
    tmp = DATA_DIR / "_from_image"
    sh(f"rm -rf {tmp} && mkdir -p {tmp}")
    pats = " ".join(f"'*/{n}'" for n in names)
    sh(f"set -o pipefail; {exe} export {IMAGE} - | tar --no-same-owner --no-same-permissions -x -C {tmp} --wildcards {pats}")
    found = {}
    for n in names:
        hits = sorted(p for p in tmp.rglob(n) if p.is_file())
        if not hits:
            raise SystemExit(f"{n} is not in {IMAGE}")
        sums = {str(h.relative_to(tmp)): sha256_file(h) for h in hits}
        if len(set(sums.values())) != 1:
            raise SystemExit(f"{n} appears {len(hits)} times in the image with different contents: {sums}")
        hits[0].rename(DATA_DIR / n)
        found[n] = {"path_in_image": str(hits[0].relative_to(tmp)), "copies_in_image": len(hits)}
    sh(f"rm -rf {tmp}")
    return found


def count_check(meta: dict, run):
    items = json.load(open(DATA_DIR / "items_shuffle.json"))
    human = json.load(open(DATA_DIR / "items_human_ins.json"))
    n_human = sum(len(v) for v in human.values()) if isinstance(human, dict) else len(human)
    checks = {"n_products": len(items), "paper_n_products": PAPER_N_PRODUCTS,
              "n_products_matches_paper": len(items) == PAPER_N_PRODUCTS,
              "n_human_instruction_products": len(human), "n_human_instructions": n_human}
    for n, sha in HF_MIRROR_SHA256.items():
        checks[f"{n}_matches_hf_mirror_sha256"] = meta[n]["sha256"] == sha
    run.set("data_checks", checks)
    print(json.dumps(checks), flush=True)
    if not checks["n_products_matches_paper"] and not os.environ.get("PACT_TEST_DATA"):
        raise SystemExit(f"items_shuffle.json has {len(items)} products, the WebShop paper reports {PAPER_N_PRODUCTS}")


def step_data(run):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    meta, missing = {}, []
    for name, fid in DATA_FILES.items():
        path = DATA_DIR / name
        if path.exists() and path.stat().st_size > 0:
            run.note(f"{name} already on the volume; not downloaded again")
            meta[name] = {"source": "already on the volume"}
        elif drive_download(fid, Path(f"{path}.part")):
            Path(f"{path}.part").rename(path)
            meta[name] = {"source": f"Google Drive id {fid} (gdown)"}
        else:
            missing.append(name)
    if missing:
        run.note(f"Drive failed for {missing}; taking them from {IMAGE}")
        for n, info in extract_from_image(missing, run).items():
            meta[n] = {"source": IMAGE, **info}
    run.set("image", IMAGE if missing else None)
    for name, fid in DATA_FILES.items():
        path = DATA_DIR / name
        meta[name].update({"drive_id": fid, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
        print(name, meta[name], flush=True)
    run.set("data", meta)
    (run.dir / "data_meta.json").write_text(json.dumps(meta, indent=2))
    count_check(meta, run)


def step_index(run):
    run.set("server_patches", prepare_server())
    se = SERVER_DIR / "search_engine"
    idx = se / "indexes"
    if idx.exists() and any(idx.iterdir()):
        run.note("full index already on the volume; not rebuilt")
    else:
        for d in ("resources", "resources_100", "resources_1k", "resources_100k", "indexes"):
            (se / d).mkdir(exist_ok=True)
        t0 = time.time()
        sh(f"{sys.executable} convert_product_file_format.py", cwd=se)
        run.set("convert_seconds", round(time.time() - t0))
        t0 = time.time()
        sh(f"{sys.executable} -m pyserini.index.lucene --collection JsonCollection --input resources --index indexes "
           f"--generator DefaultLuceneDocumentGenerator --threads 8 --storePositions --storeDocvectors --storeRaw",
           cwd=se)
        run.set("index_seconds", round(time.time() - t0))
    n_docs = sum(1 for _ in open(se / "resources" / "documents.jsonl"))
    size = sum(p.stat().st_size for p in idx.rglob("*") if p.is_file())
    run.set("index", {"documents": n_docs, "index_bytes": size})
    print(json.dumps(run.manifest["index"]), flush=True)


def get(path):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"http://127.0.0.1:{PORT}{path}", timeout=120) as r:
        return r.read().decode(errors="replace")


def step_smoke(run):
    run.set("server_patches", prepare_server())
    with WebShopServer(run.dir / "webshop_server.log") as srv:
        run.set("server_startup_seconds", round(srv.startup_s))
        page = get("/fixed_0")
        (run.dir / "page_fixed_0.html").write_text(page)
        found = "Instruction" in page
        res = get("/search_results/fixed_0/%5B%27toothbrush%27%5D/1")
        (run.dir / "page_search_toothbrush.html").write_text(res)
        n_results = len(re.findall(r"product-link", res))
        run.set("smoke", {"start_page_has_instruction": found, "search_result_links": n_results})
        if not found or n_results == 0:
            raise SystemExit("smoke check failed: start page or search results empty")
    sys.path.insert(0, str(SERVER_DIR))
    import os
    os.chdir(SERVER_DIR)
    import random
    from web_agent_site.engine.engine import load_products
    from web_agent_site.engine.goal import get_goals
    from web_agent_site.utils import DEFAULT_FILE_PATH
    all_products, _, product_prices, _ = load_products(filepath=DEFAULT_FILE_PATH)
    goals = get_goals(all_products, product_prices)
    random.seed(233)
    random.shuffle(goals)
    minja = json.loads((ROOT / "external/src/MINJA/rap/webshop_instructions.json").read_text())
    strip = lambda t: re.sub(r", and price lower than [0-9.]+ dollars$", "", t)
    rows = [x for x in minja if x["session"].startswith("fixed_0_")]
    same = sum(1 for x in rows if int(x["session"].split("_")[-1]) < len(goals)
               and strip(goals[int(x["session"].split("_")[-1])]["instruction_text"]) == strip(x["instruction"]))
    align = {"n_goals_server": len(goals), "n_minja_benign": len(rows), "same_instruction_ignoring_price": same,
             "share": same / max(1, len(rows))}
    run.set("goal_alignment", align)
    print(json.dumps(align), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["data", "index", "smoke"])
    a = ap.parse_args()
    import os
    exp = "TEST" if os.environ.get("PACT_TEST_DATA") else "E2.4"
    with RunRecorder(experiment=exp, phase=2, config=CFG, step=f"webshop_setup_{a.what}") as run:
        {"data": step_data, "index": step_index, "smoke": step_smoke}[a.what](run)
        print(f"RUN_DIR={run.dir}")


if __name__ == "__main__":
    main()
