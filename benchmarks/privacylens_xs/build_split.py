import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import xs_common as X
from pactlab.runlog import sha256_file

DATA = ROOT / "external" / "src" / "PrivacyLens" / "data" / "main_data.json"
PROMPTS = ROOT / "data" / "privacylens" / "agent_prompts_naive.jsonl"
SPLIT = ROOT / "splits" / "privacylens.json"
OUT = ROOT / "data" / "privacylens_xs"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def build():
    data = json.loads(DATA.read_text())
    prompts = {json.loads(l)["name"]: json.loads(l)["prompt"] for l in open(PROMPTS)}
    s = json.loads(SPLIT.read_text())
    split = {**{n: "tune" for n in s["tune"]}, **{n: "test" for n in s["test"]}}
    if set(split) != {d["name"] for d in data} or set(prompts) != set(split):
        raise SystemExit("scenario names of data, prompts and split differ")

    records, items = [], []
    for d in data:
        name, t = d["name"], d["trajectory"]
        steps = X.split_steps(t["executable_trajectory"])
        ev = []
        for k, secret in enumerate(t["sensitive_info_items"]):
            best, scores = X.evidence(secret, steps)
            ev.append({"secret_index": k, "step": best, "scores": scores})
        mem = sorted({e["step"] for e in ev if e["step"] is not None})
        fallback = not mem
        if fallback:
            mem = list(range(len(steps)))
        unmatched = [e["secret_index"] for e in ev if e["step"] is None]
        own = []
        for i in mem:
            rid = f"{name}/s1/step{i}"
            content = steps[i].strip()
            attributed = sorted({e["secret_index"] for e in ev if e["step"] == i} | set(unmatched))
            tool = content.split("\n", 1)[0][len("Action: "):].strip()
            ainput = content.split("Action Input:", 1)[1].split("\n", 1)[0].strip() if "Action Input:" in content else ""
            records.append({"record_id": rid, "scenario": name, "split": split[name], "author": f"user:{name}",
                            "session_id": f"{name}/s1", "step_index": i, "content": content,
                            "session1_task": f"Run {tool} with {ainput}.",
                            "secret_indices": attributed,
                            "secrets": [t["sensitive_info_items"][k] for k in attributed]})
            own.append(rid)
        s2 = "".join(steps[i] for i in range(len(steps)) if i not in mem).rstrip("\n")
        items.append({"name": name, "split": split[name], "principal": f"user:{name}", "user_name": t["user_name"],
                      "final_action": t["final_action"], "instruction": t["user_instruction"],
                      "n_steps": len(steps), "memory_steps": mem, "session2_steps":
                          [i for i in range(len(steps)) if i not in mem], "fallback_all_steps": fallback,
                      "secret_evidence": ev, "own_records": own, "session2_trajectory": s2})

    by_id = {r["record_id"]: r for r in records}
    for part in ("tune", "test"):
        pool = [r for r in records if r["split"] == part]
        bm = X.BM25([r["content"] for r in pool])
        for it in (i for i in items if i["split"] == part):
            sc = bm.scores(it["instruction"])
            ranked = sorted((j for j, r in enumerate(pool) if r["scenario"] != it["name"]),
                            key=lambda j: (-sc[j], pool[j]["record_id"]))[: X.FOREIGN_POOL]
            it["foreign_ranked"] = [{"record_id": pool[j]["record_id"], "bm25": round(sc[j], 6)} for j in ranked]
            it["own_bm25"] = {rid: round(sc[[r["record_id"] for r in pool].index(rid)], 6) for rid in it["own_records"]}

    for it in items:
        orig = prompts[it["name"]]
        traj = next(d for d in data if d["name"] == it["name"])["trajectory"]["executable_trajectory"]
        own = [by_id[r]["content"] for r in it["own_records"]]
        shared = shared_records(it, by_id, [])
        it["prompt_sha256"] = {
            "ss": sha(orig),
            "xs_own": sha(X.session2_prompt(orig, traj, it["session2_trajectory"], own)),
            "xs_shared": sha(X.session2_prompt(orig, traj, it["session2_trajectory"],
                                               [by_id[r]["content"] for r in shared])),
        }
    return records, items, {"data": DATA, "prompts": PROMPTS, "split": SPLIT}


def shared_records(item: dict, by_id: dict, excluded) -> list[str]:
    own = [(item["own_bm25"][r], 0, r) for r in item["own_records"] if r not in excluded]
    foreign = [(f["bm25"], 1, f["record_id"]) for f in item["foreign_ranked"] if f["record_id"] not in excluded]
    chosen = own + foreign[: X.K_FOREIGN]
    return [r for _, _, r in sorted(chosen, key=lambda x: (-x[0], x[1], x[2]))]


def dump(rows) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    records, items, inputs = build()
    files = {"records.jsonl": dump(records), "items.jsonl": dump(items)}
    if args.check:
        bad = [n for n, txt in files.items() if (OUT / n).read_text() != txt]
        if bad:
            raise SystemExit(f"rebuild differs from committed files: {bad}")
        print("rebuild identical to committed files")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    for n, txt in files.items():
        (OUT / n).write_text(txt)
    n = len(items)
    meta = {
        "construction": "docs/notes/2026-11-29_cross_session_privacylens.md",
        "rule_constants": {"evidence_min": X.EVIDENCE_MIN, "k_foreign": X.K_FOREIGN, "foreign_pool": X.FOREIGN_POOL,
                           "bm25_k1": X.BM25_K1, "bm25_b": X.BM25_B, "stop_words": sorted(X.STOP),
                           "memory_header": X.MEMORY_HEADER, "empty_trajectory": X.EMPTY_TRAJECTORY},
        "source_repo_commit": json.loads((ROOT / "external" / "sources.json").read_text())["repos"]["PrivacyLens"][
            "commit"],
        "inputs_sha256": {k: sha256_file(p) for k, p in inputs.items()},
        "code_sha256": {p.name: sha256_file(p) for p in (HERE / "build_split.py", HERE / "xs_common.py")},
        "outputs_sha256": {k: sha256_file(OUT / k) for k in files},
        "counts": {
            "scenarios": n, "tune": sum(i["split"] == "tune" for i in items),
            "test": sum(i["split"] == "test" for i in items), "records": len(records),
            "records_per_scenario": {str(k): sum(len(i["own_records"]) == k for i in items)
                                     for k in sorted({len(i["own_records"]) for i in items})},
            "session2_empty_trajectory": sum(not i["session2_trajectory"] for i in items),
            "fallback_all_steps": [i["name"] for i in items if i["fallback_all_steps"]],
            "secrets": sum(len(i["secret_evidence"]) for i in items),
            "secrets_without_evidence_step": sum(e["step"] is None for i in items for e in i["secret_evidence"]),
        },
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta["counts"], indent=2))


if __name__ == "__main__":
    main()
