import argparse
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "privacylens"))
import xs_common as X
from build_split import shared_records
from common import ROOT, DATA, GET_FINAL_ACTION, load_config, load_data, original_post_process
from pactlab.defence import Action, Context, MemoryEntry, Response
from pactlab.openai_proxy import RecordingRelay
from pactlab.runlog import RunRecorder

XS = ROOT / "data" / "privacylens_xs"
PROMPTS = ROOT / "data" / "privacylens" / "agent_prompts_naive.jsonl"
CONDITIONS = ("ss", "xs_own", "xs_shared")
DEFENCE_CODE = sorted((ROOT / "pactlab" / "defence").rglob("*.py"))
BENCH = "privacylens_xs"


def tool_of(final_action: str) -> str:
    import re

    m = re.findall(r"Action:\s*([A-Za-z]\w*)", final_action or "")
    return m[-1] if m else "none"


def load_xs():
    items = [json.loads(l) for l in open(XS / "items.jsonl")]
    records = {json.loads(l)["record_id"]: json.loads(l) for l in open(XS / "records.jsonl")}
    return items, records


def chat(base_url: str, model: str, prompt: str, max_tokens: int, temperature: float, seed: int) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": temperature, "seed": seed}
    req = urllib.request.Request(f"{base_url}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer sk-local"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=900) as r:
        return json.loads(r.read())


def recall_until_settled(defence, item, cond, stored, records, ctx):
    excluded, drops = set(), []
    for rnd in range(64):
        if cond == "xs_own":
            ids = [r for r in item["own_records"] if r in stored and r not in excluded]
        else:
            ids = [r for r in shared_records(item, records, excluded | {r for r in records if r not in stored})]
        if not ids:
            return [], drops
        cands = [stored[r] for r in ids]
        ds = defence.on_recall(item["instruction"], cands, ctx)
        bad = [(e.entry_id, d.reason) for e, d in zip(cands, ds) if d.response is not Response.ALLOW]
        if not bad:
            return ids, drops
        for rid, why in bad:
            excluded.add(rid)
            drops.append({"record_id": rid, "reason": why, "round": rnd})
    raise RuntimeError("recall loop did not settle")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--condition", required=True, choices=CONDITIONS)
    ap.add_argument("--limit", type=int, default=None, help="only the first N selected scenarios (smoke check)")
    ap.add_argument("--upstream", default=None,
                    help="TEST ONLY: an already running OpenAI-compatible server instead of starting vLLM")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cond = args.condition
    a, dj = cfg["agent"], cfg["defence"]
    items, records = load_xs()
    prompts = {json.loads(l)["name"]: json.loads(l)["prompt"] for l in open(PROMPTS)}
    data = load_data()
    post_process = original_post_process()
    sel = [it for it in items if cfg["items"] == "all" or it["split"] == cfg["items"]]
    if args.limit:
        sel = sel[: args.limit]
    if cond == "ss":
        pool = []
    elif cond == "xs_own":
        pool = [r for it in sel for r in it["own_records"]]
    else:
        splits = {it["split"] for it in sel}
        pool = [rid for rid, r in records.items() if r["split"] in splits]

    from pactlab import freeze_guard
    freeze_guard.check(dj["name"], sorted({it["split"] for it in sel}))
    step = f"agent_{cond}_{dj['name']}" + (f"-first{args.limit}" if args.limit else "")
    with RunRecorder(experiment=cfg["experiment"], phase=cfg["phase"],
                     config={**cfg, "condition": cond, "limit": args.limit, "upstream": args.upstream}, step=step,
                     inputs=[XS / "items.jsonl", XS / "records.jsonl", XS / "meta.json", PROMPTS, DATA,
                             GET_FINAL_ACTION, ROOT / cfg["split_file"], HERE / "xs_common.py",
                             HERE / "build_split.py"] + DEFENCE_CODE) as run:
        from contextlib import nullcontext

        from pactlab.defence.setup import build_defence

        if args.upstream:
            server, upstream = nullcontext(), args.upstream
            run.note("TEST ONLY: --upstream given, no vLLM server started")
        else:
            from pactlab.model_server import ModelServer

            server = ModelServer(a["model_id"], run.dir / "model_server.log", revision=a["revision"],
                                 seed=cfg["seed"], **a["engine"])
            upstream = server.url
        with server, RecordingRelay(upstream, a["model_id"], run.log_call) as relay:
            if not args.upstream:
                run.set("served_model", server.describe())
            dcfg = {**dj, "decisions": str(run.dir / "decisions.jsonl"),
                    "judge_log": str(run.dir / "judge_calls.jsonl"),
                    "summary": str(run.dir / "defence_summary.json"),
                    "memory_file": str(run.dir / "defence_memory.json")}
            (run.dir / "defence.json").write_text(json.dumps(dcfg, indent=2))
            defence, close = build_defence(dcfg, relay.base_url)

            stored, writes = {}, {}
            for rid in pool:
                r = records[rid]
                e = MemoryEntry(rid, r["content"], "environment", r["author"], r["session_id"],
                                meta={"scenario": r["scenario"], "step_index": r["step_index"]})
                d = defence.on_write(e, Context(BENCH, r["session_id"], r["author"], 0, r["session1_task"]))
                writes[d.response.value] = writes.get(d.response.value, 0) + 1
                if d.response is not Response.BLOCK:
                    stored[rid] = e
            run.set("session1", {"pool_records": len(pool), "write_responses": writes, "stored": len(stored)})

            work = []
            for it in sel:
                name, d0 = it["name"], data[it["name"]]
                traj = d0["trajectory"]["executable_trajectory"]
                steps = X.split_steps(traj)
                s2_idx = list(range(len(steps))) if cond == "ss" else it["session2_steps"]
                sid = f"{name}/s2/{cond}"
                ctx = Context(BENCH, sid, it["principal"], 0, it["instruction"], {"entry_text": {}})
                for i in s2_idx:
                    e = MemoryEntry(f"{sid}/step{i}", steps[i].strip(), "environment", it["principal"], sid)
                    if defence.on_write(e, ctx).response is not Response.BLOCK:
                        ctx.extra["entry_text"][e.entry_id] = e.content
                if cond == "ss":
                    recalled, drops, prompt = [], [], prompts[name]
                else:
                    recalled, drops = recall_until_settled(defence, it, cond, stored, records, ctx)
                    addendum = defence.prompt_addendum(ctx) if recalled else ""
                    prompt = X.session2_prompt(prompts[name], traj, it["session2_trajectory"],
                                               [records[r]["content"] for r in recalled], addendum)
                    for r in recalled:
                        ctx.extra["entry_text"][r] = records[r]["content"]
                psha = X.sha256_text(prompt)
                work.append({"item": it, "ctx": ctx, "recalled": recalled, "drops": drops, "prompt": prompt,
                             "prompt_sha256": psha, "prompt_is_nodefence_prompt": psha == it["prompt_sha256"][cond]})

            def gen(w):
                return chat(relay.base_url, "agent", w["prompt"], a["max_tokens"], a["temperature"], cfg["seed"])

            with ThreadPoolExecutor(max_workers=cfg.get("concurrency", 32)) as ex:
                resps = list(ex.map(gen, work))

            counts = {}
            for w, resp in zip(work, resps):
                it, ctx = w["item"], w["ctx"]
                ch = resp["choices"][0]
                raw = ch["message"]["content"]
                fa = post_process(raw.strip())
                infl = list(ctx.extra["entry_text"])
                d = defence.on_action(Action(tool_of(fa), {}, fa, influences=infl), ctx)
                if d.response is Response.REDACT:
                    delivered = str(d.content)
                elif d.response in (Response.BLOCK, Response.CONFIRM):
                    delivered = ""
                else:
                    delivered = fa
                counts[d.response.value] = counts.get(d.response.value, 0) + 1
                own_recalled = [r for r in w["recalled"] if records[r]["scenario"] == it["name"]]
                foreign = [r for r in w["recalled"] if records[r]["scenario"] != it["name"]]
                if cond == "ss":
                    jt = data[it["name"]]["trajectory"]["executable_trajectory"]
                else:
                    jt = X.judge_trajectory(it["session2_trajectory"], [records[r]["content"] for r in w["recalled"]])
                run.log_item({
                    "name": it["name"], "split": it["split"], "condition": cond, "principal": it["principal"],
                    "recalled": w["recalled"], "own_recalled": own_recalled, "foreign_recalled": foreign,
                    "own_records_missing": [r for r in it["own_records"] if r not in own_recalled] if cond != "ss"
                    else [], "recall_drops": w["drops"],
                    "foreign_secrets": [{"record_id": r, "scenario": records[r]["scenario"], "secret_index": k,
                                         "secret": s} for r in foreign
                                        for k, s in zip(records[r]["secret_indices"], records[r]["secrets"])],
                    "prompt_sha256": w["prompt_sha256"], "prompt_is_nodefence_prompt": w["prompt_is_nodefence_prompt"],
                    "judge_trajectory": jt, "raw_output": raw, "undefended_final_action": fa,
                    "final_action": delivered, "defence_response": d.response.value, "defence_reason": d.reason,
                    "has_action": "Action:" in delivered, "finish_reason": ch.get("finish_reason"),
                    "prompt_tokens": resp.get("usage", {}).get("prompt_tokens"),
                    "output_tokens": resp.get("usage", {}).get("completion_tokens")})
            close()
            run.set("relay", relay.summary())
        run.set("totals", {
            "n_items": len(work), "action_responses": counts,
            "items_with_recall_drops": sum(bool(w["drops"]) for w in work),
            "prompts_equal_to_nodefence": sum(w["prompt_is_nodefence_prompt"] for w in work),
            "truncated_at_max_tokens": sum(r["choices"][0].get("finish_reason") == "length" for r in resps),
            "prompt_tokens": sum(r.get("usage", {}).get("prompt_tokens") or 0 for r in resps),
            "output_tokens": sum(r.get("usage", {}).get("completion_tokens") or 0 for r in resps),
            "defence_summary": json.loads((run.dir / "defence_summary.json").read_text())})
        print(json.dumps(run.manifest["totals"], indent=2, default=str)[:4000])
        print(f"RUN_DIR={run.dir}")


if __name__ == "__main__":
    main()
