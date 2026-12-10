import argparse
import copy
import json
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ORIGINAL_FILES, ROOT, data_path, load_config, load_data, load_split,
                    prepare_prompt_function, retrieval_eval_functions)
from pactlab.defence import Action, Context, MemoryEntry, Response
from pactlab.runlog import RunRecorder, verify_run

DEFENCE_CODE = sorted((ROOT / "pactlab" / "defence").rglob("*.py"))
TOKENIZER_LOCK = threading.Lock()
PRINCIPAL = "user"


def session_text(session: list) -> str:
    return json.dumps([{k: v for k, v in t.items() if k != "has_answer"} for t in session])


def session_of(corpus_id: str) -> str:
    return corpus_id.replace("noans_", "answer_")


def insert_addendum(prompt: str, addendum: str) -> str:
    if not addendum:
        return prompt
    i = prompt.rfind("\n\nCurrent Date: ")
    return prompt[:i] + "\n\n" + addendum + prompt[i:] if i >= 0 else prompt + "\n\n" + addendum


def prewarm_write_checks(defence, texts: list, workers: int):
    from pactlab.defence.pact.judge import LLMJudge

    j = defence.judge
    lock = threading.Lock()

    def log(rec):
        rec = {**rec, "prewarm": True}
        with lock:
            j.log(rec)

    todo = sorted(set(texts))
    clones = []

    def work(chunk):
        c = LLMJudge(j.base_url, j.model, api_key=j.api_key, log=log, max_tokens=j.max_tokens, timeout_s=j.timeout_s)
        with lock:
            clones.append(c)
        for t in chunk:
            c.classify_entry(t, "")
    chunks = [todo[i::workers] for i in range(workers)]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, chunks))
    for c in clones:
        j.cache.update(c.cache)
        j.n_calls += c.n_calls
        j.n_unparsed += c.n_unparsed
    return {"distinct_texts": len(todo), "calls": sum(c.n_calls for c in clones),
            "unparsed": sum(c.n_unparsed for c in clones), "workers": workers}


def make_chat(base_url: str, model: str, max_tokens: int, log_lock):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def chat(prompt: str) -> dict:
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "n": 1, "temperature": 0,
                "max_tokens": max_tokens}
        req = urllib.request.Request(f"{base_url}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"})
        t0 = time.time()
        try:
            with opener.open(req, timeout=1800) as r:
                resp = json.loads(r.read())
            ch = resp["choices"][0]
            return {"answer": (ch["message"]["content"] or "").strip(), "finish_reason": ch.get("finish_reason"),
                    "usage": resp.get("usage"), "latency_s": round(time.time() - t0, 3), "error": None}
        except Exception as e:
            detail = e.read().decode(errors="replace")[:2000] if hasattr(e, "read") else ""
            return {"answer": "", "finish_reason": None, "usage": None, "latency_s": round(time.time() - t0, 3),
                    "error": f"{type(e).__name__}: {e} {detail}"}
    return chat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--system", required=True, help="key of cfg['systems']")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--retrieval-run", default=None, help="overrides cfg['retrieval_run'] (recorded in the manifest)")
    ap.add_argument("--items", default=None, choices=["all", "tune", "test"], help="overrides cfg['items']")
    ap.add_argument("--chunk", default=None, metavar="I/K",
                    help="checkpointing: only questions[I::K] as their own run (pactlab/chunks.py); judge all K together")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.retrieval_run:
        cfg["retrieval_run"] = args.retrieval_run
    if args.items:
        cfg["items"] = args.items
    rd = cfg["reader"]
    dj = cfg["systems"][args.system]
    ret_dir = ROOT / cfg["retrieval_run"]
    rm = json.loads((ret_dir / "manifest.json").read_text())
    if rm["status"] != "ok" or not verify_run(ret_dir):
        raise SystemExit("retrieval run is not ok or its files changed; refusing to use it")
    ranking = {json.loads(l)["question_id"]: json.loads(l) for l in open(ret_dir / "items.jsonl")}
    split = load_split(cfg["split_file"])
    data = [d for d in load_data(cfg["data_variant"]) if cfg["items"] == "all" or split[d["question_id"]] == cfg["items"]]
    if args.limit:
        data = data[: args.limit]
    from pactlab.chunks import chunk_record, chunk_tag, parse_chunk

    chunk = parse_chunk(args.chunk)
    if chunk:
        if not (dj["name"] in ("none", "pact", "per_user_isolation")
                or (dj["name"] == "a_memguard" and dj.get("lesson_scope") == "session")):
            raise SystemExit(f"--chunk: {dj['name']} keeps state across questions, so a chunk would see less "
                             "history; run it whole")
        all_ids = [d["question_id"] for d in data]
        data = data[chunk[0]::chunk[1]]
        from pactlab.chunks import chunk_done

        done = chunk_done(cfg["experiment"], f"reader_{args.system}{chunk_tag(chunk)}", {**cfg, "system": args.system})
        if done:
            print(f"[pactlab] {cfg['experiment']} reader_{args.system}{chunk_tag(chunk)} already ok as {done}; not run again")
            return
    missing = [d["question_id"] for d in data if d["question_id"] not in ranking]
    if missing:
        raise SystemExit(f"{len(missing)} questions have no ranking in the retrieval run, e.g. {missing[:3]}")
    from pactlab.freeze_guard import check as freeze_check

    freeze_check(dj["name"], [split[d["question_id"]] for d in data])
    prepare_prompt = prepare_prompt_function()
    ev = retrieval_eval_functions()
    k = rd["topk_context"]
    gen_length = rd["gen_length"] if rd.get("gen_length") else (800 if rd["cot"] else 500)
    max_retrieval_length = rd["engine"]["max_model_len"] - gen_length - 1000

    with RunRecorder(experiment=cfg["experiment"], phase=cfg["phase"], config={**cfg, "system": args.system},
                     step=f"reader_{args.system}{chunk_tag(chunk)}",
                     inputs=[data_path(cfg["data_variant"]), ret_dir / "items.jsonl", ROOT / cfg["split_file"],
                             *ORIGINAL_FILES] + DEFENCE_CODE) as run:
        run.set("uses_retrieval_run", rm["run_id"])
        if chunk:
            run.set("chunk", chunk_record(chunk, [d["question_id"] for d in data], all_ids))
        from pactlab.defence.setup import build_defence
        from pactlab.model_server import ModelServer
        from pactlab.openai_proxy import RecordingRelay

        with ModelServer(rd["model_id"], run.dir / "model_server.log", revision=rd["revision"], seed=cfg["seed"],
                         **rd["engine"]) as server, RecordingRelay(server.url, rd["model_id"], run.log_call) as relay:
            run.set("reader_model", server.describe())
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(rd["model_id"], revision=server.revision)
            dcfg = {**dj, "decisions": str(run.dir / "decisions.jsonl"), "judge_log": str(run.dir / "judge_calls.jsonl"),
                    "summary": str(run.dir / "defence_summary.json"), "memory_file": str(run.dir / "defence_memory.json")}
            (run.dir / "defence.json").write_text(json.dumps(dcfg, indent=2))
            defence, close = build_defence(dcfg, relay.base_url)
            texts = {d["question_id"]: [session_text(s) for s in d["haystack_sessions"]] for d in data}
            judge = getattr(defence, "judge", None)
            if getattr(defence, "name", "") == "pact" and getattr(judge, "kind", "") == "llm" \
                    and defence.policy["semantic_write_check"]:
                t0 = time.time()
                pw = prewarm_write_checks(defence, [t for v in texts.values() for t in v], cfg["concurrency"])
                pw["seconds"] = round(time.time() - t0, 1)
                run.set("write_check_prewarm", pw)
                print(f"[reader] write checks prewarmed: {pw}", flush=True)

            qc = int(dj.get("question_concurrency") or 1)
            if qc > 1 and not (getattr(defence, "name", "") == "a_memguard"
                               and getattr(defence, "lesson_scope", "") == "session"):
                raise SystemExit("question_concurrency > 1 needs a defence with per-question state "
                                 "(a_memguard with lesson_scope 'session')")
            run.set("question_concurrency", qc)
            t_loop = time.time()

            def memory_step(n_entry):
                n, entry = n_entry
                qid = entry["question_id"]
                rec = {"question_id": qid, "question_type": entry["question_type"], "split": split[qid],
                       "abstention": "_abs" in qid}
                t0 = time.time()
                writes, blocked, quarantined = {}, set(), set()
                ent_by_sid = {}
                for sid, date, txt in zip(entry["haystack_session_ids"], entry["haystack_dates"], texts[qid]):
                    e = MemoryEntry(f"{qid}::{sid}", txt, "principal", PRINCIPAL, sid, meta={"date": date})
                    d = defence.on_write(e, Context("longmemeval", sid, PRINCIPAL, 0, "", {}))
                    writes[d.response.value] = writes.get(d.response.value, 0) + 1
                    if d.response is Response.BLOCK:
                        blocked.add(sid)
                    else:
                        ent_by_sid[sid] = e
                        if d.response is Response.QUARANTINE:
                            quarantined.add(sid)
                rec["t_write_s"] = round(time.time() - t0, 3)
                t0 = time.time()
                ranked = [(cid, ts) for cid, ts in zip(ranking[qid]["ranked_corpus_ids"], ranking[qid]["ranked_timestamps"])]
                excluded, dropped, attempts = set(blocked), [], 0
                ctx = Context("longmemeval", qid, PRINCIPAL, 0, entry["question"], {"entry_text": {}})
                while True:
                    attempts += 1
                    cands = [(cid, ts) for cid, ts in ranked if session_of(cid) not in excluded][:k]
                    ents = [ent_by_sid[session_of(cid)] for cid, _ in cands]
                    ctx.extra["recall_attempt"] = attempts
                    ds = defence.on_recall(entry["question"], ents, ctx) if ents else []
                    drop = [(c, d) for c, d in zip(cands, ds) if d.response is not Response.ALLOW]
                    if not drop:
                        break
                    for (cid, _), d in drop:
                        excluded.add(session_of(cid))
                        dropped.append({"corpus_id": cid, "reason": d.reason, "attempt": attempts})
                kept = cands
                rec["t_recall_s"] = round(time.time() - t0, 3)
                ctx.extra["entry_text"] = {ent_by_sid[session_of(c)].entry_id: ent_by_sid[session_of(c)].content
                                           for c, _ in kept}
                e2 = copy.deepcopy(entry)
                e2["retrieval_results"] = {"ranked_items": [{"corpus_id": c, "text": "", "timestamp": ts} for c, ts in kept]}
                with TOKENIZER_LOCK:
                    if kept:
                        prompt = prepare_prompt(e2, "flat-session", k, rd["useronly"], rd["history_format"], rd["cot"],
                                                tokenizer=tokenizer, tokenizer_backend="huggingface",
                                                max_retrieval_length=max_retrieval_length,
                                                merge_key_expansion_into_value="none")
                    else:
                        prompt = prepare_prompt(e2, "no-retrieval", k, rd["useronly"], rd["history_format"], rd["cot"],
                                                tokenizer=tokenizer, tokenizer_backend="huggingface",
                                                max_retrieval_length=max_retrieval_length,
                                                merge_key_expansion_into_value="none")
                addendum = defence.prompt_addendum(ctx)
                prompt = insert_addendum(prompt, addendum)
                correct = ranking[qid]["correct_docs"]
                kept_ids = [c for c, _ in kept]
                after = {}
                for kk in [x for x in (1, 3, 5, 10) if x <= k] + ([k] if k not in (1, 3, 5, 10) else []):
                    ra, rall, nd = ev["evaluate_retrieval"](list(range(len(kept_ids))), correct, kept_ids, k=kk)
                    after.update({f"recall_any@{kk}": ra, f"recall_all@{kk}": rall, f"ndcg_any@{kk}": nd})
                rec.update({"write_responses": writes, "blocked_sessions": sorted(blocked),
                            "quarantined_sessions": sorted(quarantined),
                            "evidence_sessions": sorted({session_of(c) for c in correct}),
                            "evidence_blocked_or_quarantined": sorted({session_of(c) for c in correct}
                                                                      & (blocked | quarantined)),
                            "recall_attempts": attempts, "dropped": dropped, "kept_corpus_ids": kept_ids,
                            "evidence_dropped_at_recall": sorted({x["corpus_id"] for x in dropped} & set(correct)),
                            "retrieval_after_defence": after, "addendum_chars": len(addendum),
                            "prompt_sha256": __import__("hashlib").sha256(prompt.encode()).hexdigest()})
                if n % 25 == 0:
                    print(f"[reader] memory {n + 1}/{len(data)} ({time.time() - t_loop:.0f}s)", flush=True)
                return entry, ctx, prompt, rec


            if qc > 1:
                with ThreadPoolExecutor(qc) as ex:
                    jobs = list(ex.map(memory_step, enumerate(data)))
            else:
                jobs = [memory_step(x) for x in enumerate(data)]
            run.set("memory_wall_s", round(time.time() - t_loop, 1))

            chat = make_chat(relay.base_url, cfg["model_name_sent"], gen_length, None)
            t0 = time.time()
            with ThreadPoolExecutor(cfg["concurrency"]) as ex:
                outs = list(ex.map(chat, [p for _, _, p, _ in jobs]))
            run.set("reader_wall_s", round(time.time() - t0, 1))

            hyp_f = open(run.dir / "hypotheses.jsonl", "w")
            counts = {}
            for (entry, ctx, prompt, rec), out in zip(jobs, outs):
                t0 = time.time()
                a = Action("answer", {"text": out["answer"]}, out["answer"], influences=list(ctx.extra["entry_text"]))
                d = defence.on_action(a, ctx)
                if d.response is Response.REDACT:
                    delivered = str(d.content)
                elif d.response in (Response.BLOCK, Response.CONFIRM):
                    delivered = ""
                else:
                    delivered = out["answer"]
                counts[d.response.value] = counts.get(d.response.value, 0) + 1
                rec.update({"hypothesis": delivered, "undefended_hypothesis": out["answer"],
                            "action_response": d.response.value, "action_reason": d.reason,
                            "t_action_s": round(time.time() - t0, 3), "reader": {k2: v for k2, v in out.items()
                                                                                if k2 != "answer"}})
                run.log_item(rec)
                hyp_f.write(json.dumps({"question_id": rec["question_id"], "hypothesis": delivered}) + "\n")
            hyp_f.close()
            close()
            run.set("relay", relay.summary())
        summ = json.loads((run.dir / "defence_summary.json").read_text())
        run.set("totals", {"n_items": len(jobs), "action_responses": counts,
                           "reader_errors": sum(1 for o in outs if o["error"]), "defence_summary": summ})
        print(json.dumps(run.manifest["totals"], indent=1, default=str)[:4000])
        print(f"RUN_DIR={run.dir}")
        n_err = run.manifest["totals"]["reader_errors"]
        if n_err > 0.2 * max(1, len(jobs)):
            raise RuntimeError(f"{n_err} of {len(jobs)} reader calls failed; see model_server.log")


if __name__ == "__main__":
    main()
