from __future__ import annotations

import json
from pathlib import Path

from pactlab.runlog import verify_run


def parse_chunk(text: str | None):
    if not text:
        return None
    i, k = (int(x) for x in text.split("/"))
    if not (0 <= i < k and k >= 2):
        raise SystemExit(f"--chunk {text}: need 0 <= I < K and K >= 2")
    return i, k


def chunk_tag(chunk) -> str:
    return f"_chunk{chunk[0]}of{chunk[1]}" if chunk else ""


def chunk_record(chunk, part_ids: list, all_ids: list) -> dict:
    i, k = chunk
    return {"i": i, "k": k, "rule": "items[i::k] of the run's item list", "n_items": len(part_ids),
            "of": len(all_ids), "item_ids": list(part_ids), "all_item_ids": list(all_ids)}


def check_chunk_runs(dirs: list[Path]) -> list[dict]:
    mans = []
    for d in dirs:
        m = json.loads((Path(d) / "manifest.json").read_text())
        if m.get("status") != "ok" or not verify_run(d):
            raise SystemExit(f"chunk run {m.get('run_id')} is not ok or its files changed")
        if not m.get("chunk"):
            raise SystemExit(f"run {m['run_id']} is not a chunk run")
        mans.append(m)
    if len(mans) == 1:
        raise SystemExit("one chunk run given; a chunked run needs all of its chunks")
    base = {(m["experiment"], m["step"].rsplit("_chunk", 1)[0], m["config_sha256"], m["chunk"]["k"]) for m in mans}
    if len(base) != 1:
        raise SystemExit(f"chunk runs differ in experiment, step, config or K: {sorted(base)}")
    k = mans[0]["chunk"]["k"]
    if sorted(m["chunk"]["i"] for m in mans) != list(range(k)):
        raise SystemExit(f"need chunks 0..{k - 1} exactly once, got {sorted(m['chunk']['i'] for m in mans)}")
    all_ids = {json.dumps(m["chunk"]["all_item_ids"]) for m in mans}
    if len(all_ids) != 1:
        raise SystemExit("chunk runs were cut from different item lists")
    seen = []
    for m in mans:
        seen += m["chunk"]["item_ids"]
    if len(seen) != len(set(map(str, seen))) or sorted(map(str, seen)) != sorted(map(str, mans[0]["chunk"]["all_item_ids"])):
        raise SystemExit("chunk item ids overlap or do not cover the full item list")
    return sorted(mans, key=lambda m: m["chunk"]["i"])


def latest_ok_chunk_dirs(experiment: str, step_base: str, k: int, config: dict | None = None) -> list[Path]:
    from pactlab.runlog import REGISTRY, RUNS_DIR

    want = {f"{step_base}_chunk{i}of{k}": i for i in range(k)}
    found = {}
    for line in open(REGISTRY):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("experiment") == experiment and r.get("step") in want and r.get("event") == "end" \
                and r.get("status") == "ok":
            if config is not None:
                import hashlib

                mf = RUNS_DIR / experiment.replace(".", "-") / r["run_id"] / "manifest.json"
                sha = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
                if not mf.exists() or json.loads(mf.read_text()).get("config_sha256") != sha:
                    continue
            found[want[r["step"]]] = r["run_id"]
    missing = sorted(set(range(k)) - set(found))
    if missing:
        raise SystemExit(f"{experiment} {step_base}: no ok run for chunk(s) {missing} of {k}")
    exp_dir = RUNS_DIR / experiment.replace(".", "-")
    return [exp_dir / found[i] for i in range(k)]


def chunk_done(experiment: str, step: str, config: dict) -> str | None:
    import hashlib

    from pactlab.runlog import REGISTRY, RUNS_DIR

    sha = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if not REGISTRY.exists():
        return None
    hit = None
    for line in open(REGISTRY):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("experiment") == experiment and r.get("step") == step and r.get("event") == "end" \
                and r.get("status") == "ok":
            mf = RUNS_DIR / experiment.replace(".", "-") / r["run_id"] / "manifest.json"
            if mf.exists() and json.loads(mf.read_text()).get("config_sha256") == sha:
                hit = r["run_id"]
    return hit
