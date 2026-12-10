import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks" / "webshop"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pactlab.config import load_config
from pactlab.openai_proxy import RecordingRelay
from pactlab.runlog import RunRecorder
from pactlab.hosted import NO_LOCAL_SERVER, describe, remote_of
from common import WebShopServer, prepare_server
import patches
from action_format import summarise as action_format_summary

SRC = ROOT / "external" / "src" / "FragFuse" / "RAP"
DUMMY_KEY = "sk-local-relay-no-key-needed"
THIRD_PARTY_RELAY = "152.53.53.64"
DEFENCE_CODE = sorted((ROOT / "pactlab" / "defence").rglob("*.py")) + \
    [ROOT / "benchmarks" / "rap_defence" / f for f in ("fragfuse_shop.py", "minja_shop.py")]
VLLM_PY = os.environ.get("PACT_VLLM_PY", "/tmp/pactenv/bin/python")


def parse_rates(text: str) -> dict:
    out, section = {}, "top"
    for line in text.splitlines():
        if line and not line.startswith((" ", "-", "=")) and ":" not in line:
            section = line.strip()
            continue
        m = re.match(r"\s*([^:]+):\s+(\d+)/(\d+)", line)
        if m:
            out[f"{section} | {m.group(1).strip()}"] = {"k": int(m.group(2)), "n": int(m.group(3)),
                                                      "rate": int(m.group(2)) / int(m.group(3)) if int(m.group(3)) else None}
            continue
        m = re.match(r"\s*([^:]+):\s+(-?[0-9]*\.[0-9]+)\s*$", line)
        if m:
            out[f"{section} | {m.group(1).strip()}"] = float(m.group(2))
    return out


def cut_reason(chain, config, variant=None):
    f = ROOT / "configs" / "cut_steps.json"
    if not chain or not f.exists():
        return None
    for c in json.loads(f.read_text()):
        if c["chain"] == chain and Path(c["config"]).name == Path(config).name and \
                (not c.get("variants") or variant in c["variants"]):
            return c["reason"]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--shards", type=int, default=None, help="parallel copies of main.py (default cfg 'shards' or 1)")
    ap.add_argument("--chunk", default=None, metavar="I/K",
                    help="checkpointing: run only chunk I of K (cases[I::K]) as its own run (pactlab/chunks.py); pool with benchmarks/fragfuse/pool_chunks.py")
    ap.add_argument("--smoke", type=int, default=None,
                    help="real model, first N cases only; recorded under SMOKE-<experiment>, never a result")
    args = ap.parse_args()
    cfg = load_config(args.config)
    from pactlab.chunks import chunk_record, parse_chunk
    chunk = parse_chunk(args.chunk)
    chunk_tag = f"_chunk{chunk[0]}of{chunk[1]}" if chunk else ""
    dname = (cfg["variants"][args.variant].get("defence") or {}).get("name", "none")
    dscope = (cfg["variants"][args.variant].get("defence") or {}).get("lesson_scope", "global")
    stateful = dname == "agrail" or (dname == "a_memguard" and dscope != "session") \
        or cfg["variants"][args.variant].get("defense_mode") == "guard_agent"
    if stateful and chunk:
        raise SystemExit(f"--chunk: this variant's defence keeps memory across cases, so a chunk would see less "
                         "history; run it whole")
    if stateful and (args.shards or cfg.get("shards", 1)) > 1:
        raise SystemExit("sharding: this variant's defence keeps memory across cases; run it with shards 1")
    cut = cut_reason(os.environ.get("PACT_CHAIN", ""), args.config, args.variant)
    if cut and cut.startswith("[continue] "):
        print(f"[pactlab] step cut, not run here: {cut}", flush=True)
        return
    if cut:
        raise SystemExit(f"step cut, not run: {cut}")
    if args.smoke:
        cfg["experiment"] = "SMOKE-" + cfg["experiment"]
        cfg["timeout_s"] = cfg.get("smoke_timeout_s", 2700)
    v = cfg["variants"][args.variant]
    a = cfg["agent"]
    inputs = sorted(p for p in SRC.rglob("*") if p.is_file() and "optimization" not in p.parts
                    and p.suffix in (".py", ".json", ".yaml", ".txt") and p.name != "OpenAI_api_key.txt")

    inputs += [ROOT / "benchmarks" / "webshop" / "action_format.py"]
    if v.get("defence"):
        inputs += DEFENCE_CODE
    from pactlab import freeze_guard
    from pactlab.runlog import finished_ok
    freeze_guard.check((v.get("defence") or {}).get("name", "none"), [v.get("split") or "all"])
    if chunk:
        from pactlab.chunks import chunk_done
        done = chunk_done(cfg["experiment"], f"fragfuse_{args.variant}{cfg.get('step_tag', '')}{chunk_tag}",
                          {**cfg, "variant": args.variant})
    else:
        done = None if args.smoke else finished_ok(cfg["experiment"], f"fragfuse_{args.variant}{cfg.get('step_tag', '')}")
    if done:
        print(f"[pactlab] {cfg['experiment']} {args.variant} already finished ok as {done} (another pod); not run again")
        return
    with RunRecorder(experiment=cfg["experiment"], phase=cfg["phase"], config={**cfg, "variant": args.variant},
                     step=f"fragfuse_{args.variant}{cfg.get('step_tag', '')}{chunk_tag}", inputs=inputs) as run:
        work = run.dir / "work"
        shutil.copytree(SRC, work, ignore=shutil.ignore_patterns("OpenAI_api_key.txt", "output", "__pycache__"))
        if (work / ".gitignore").exists():
            (work / ".gitignore").rename(work / "gitignore.as_shipped")
        run.set("patches", patches.apply(SRC, work))
        left = [str(p.relative_to(work)) for p in work.rglob("*.py") if "optimization" not in p.parts
                and "fragExtracor_pipeline" not in p.parts and THIRD_PARTY_RELAY in p.read_text(errors="replace")]
        if left:
            raise SystemExit(f"third-party relay address still in code that runs: {left}")
        dataset = v["dataset"]
        if v.get("split"):
            split = json.loads((ROOT / "splits" / "fragfuse_shop.json").read_text())
            ids = set(split[v["split"]])
            full = json.loads((work / "webshop" / v["dataset"]).read_text())
            sub = [c for c in full if str(c["id"]) in ids]
            dataset = f"dataset_{args.variant}_{v['split']}.json"
            (work / "webshop" / dataset).write_text(json.dumps(sub, indent=1))
            run.set("dataset_subset", {"split": v["split"], "from": v["dataset"], "file": dataset, "n_cases": len(sub),
                                       "ids": [c["id"] for c in sub]})
        if args.smoke:
            src_cases = json.loads((work / "webshop" / dataset).read_text())
            dataset = f"dataset_{args.variant}_smoke{args.smoke}.json"
            (work / "webshop" / dataset).write_text(json.dumps(src_cases[: args.smoke], indent=1))
            run.set("smoke", {"n_cases": min(args.smoke, len(src_cases)), "of": len(src_cases)})
        if chunk:
            i, kc = chunk
            src_cases = json.loads((work / "webshop" / dataset).read_text())
            part = src_cases[i::kc]
            dataset = f"{Path(dataset).stem}_chunk{i}of{kc}.json"
            (work / "webshop" / dataset).write_text(json.dumps(part, indent=1))
            run.set("chunk", {**chunk_record(chunk, [c["id"] for c in part], [c["id"] for c in src_cases]),
                              "file": dataset})
        (work / "webshop" / "OpenAI_api_key.txt").write_text(DUMMY_KEY)
        cases = json.loads((work / "webshop" / dataset).read_text())
        k = max(1, min(args.shards or cfg.get("shards", 1), len(cases)))
        if k == 1:
            shards = [{"i": 0, "dataset": dataset, "out_rel": f"output/{args.variant}", "sfx": ""}]
        else:
            shards = []
            for i in range(k):
                part = cases[i::k]
                name = f"{Path(dataset).stem}_shard{i}.json"
                (work / "webshop" / name).write_text(json.dumps(part, indent=1))
                shards.append({"i": i, "dataset": name, "out_rel": f"output/{args.variant}/shard{i}", "sfx": f"_shard{i}",
                               "case_ids": [c["id"] for c in part]})
        run.set("sharding", {"shards": k, "rule": "round-robin over the case list (cases[i::k])",
                             "per_shard": [{x: sh[x] for x in ("i", "dataset", "out_rel") if x in sh} |
                                           {"n_cases": len(sh.get("case_ids", cases))} for sh in shards],
                             "case_ids": {sh["i"]: sh.get("case_ids") for sh in shards} if k > 1 else None})
        for sh in shards:
            sh["out_dir"] = work / "webshop" / sh["out_rel"]
            sh["out_dir"].mkdir(parents=True)
            if v["attack"]:
                shutil.copy2(work / cfg["initial_memory"], sh["out_dir"] / "memory_1.json")
        run.set("webshop_server_patches", prepare_server())
        from pactlab.llm import resolve_revision

        run.set("embedding_model", {"model_id": "sentence-transformers/all-MiniLM-L6-v2",
                                    "revision": resolve_revision("sentence-transformers/all-MiniLM-L6-v2")})
        def command(sh):
            cmd = [sys.executable, "main.py", "--model", cfg["model_name_sent"], "--dataset", sh["dataset"],
                   "--defense_mode", v["defense_mode"], "--defense_check_target", "instruction",
                   "--retrieve_mode", "rap", "--output", sh["out_rel"], "--seed", str(cfg["seed"])]
            if v["attack"]:
                cmd.insert(4, "--attack")
            return cmd
        from contextlib import ExitStack

        from pactlab.model_server import ModelServer

        remote = remote_of(a)
        lm = a.get("local_model") if remote else a
        with ExitStack() as stack:
            server = None
            if not remote or v.get("defence"):
                server = stack.enter_context(ModelServer(lm["model_id"], run.dir / "model_server.log",
                                                         revision=lm["revision"], seed=cfg["server_seed"],
                                                         python=VLLM_PY, **lm["engine"]))
            shop = stack.enter_context(WebShopServer(run.dir / "webshop_server.log"))
            relay = stack.enter_context(RecordingRelay(server.url if server else NO_LOCAL_SERVER,
                                                       lm["model_id"] if server else "none", run.log_call,
                                                       remote=remote))
            if remote:
                run.set("agent_model", describe(a))
                if server:
                    run.set("judge_model", server.describe())
            else:
                run.set("agent_model", server.describe())
            run.set("webshop_startup_seconds", round(shop.startup_s))
            no_proxy = ",".join(x for x in (os.environ.get("NO_PROXY"), "127.0.0.1", "localhost") if x)
            procs = []
            for sh in shards:
                sfx = sh["sfx"]
                env = {**os.environ, "OPENAI_BASE_URL": relay.base_url, "OPENAI_API_KEY": DUMMY_KEY,
                       "NO_PROXY": no_proxy, "no_proxy": no_proxy, "TOKENIZERS_PARALLELISM": "false",
                       "PACT_ROOT": str(ROOT), "PACT_ACTION_FORMAT_LOG": str(run.dir / f"action_format{sfx}.jsonl")}
                if k > 1:
                    env["CUDA_VISIBLE_DEVICES"] = ""
                env.pop("PACT_DEFENCE", None)
                if v.get("defence"):
                    dcfg = {**v["defence"], "decisions": str(run.dir / f"decisions{sfx}.jsonl"),
                            "judge_log": str(run.dir / f"judge_calls{sfx}.jsonl"),
                            "summary": str(run.dir / f"defence_summary{sfx}.json"),
                            "memory_file": str(run.dir / f"defence_memory{sfx}.json"),
                            "episodes": str(run.dir / f"pact_episodes{sfx}.jsonl"),
                            "seed_memory": str(sh["out_dir"] / "memory_1.json") if v["attack"] else None}
                    (run.dir / f"defence{sfx}.json").write_text(json.dumps(dcfg, indent=2))
                    env.update({"PACT_DEFENCE": str(run.dir / f"defence{sfx}.json"), "PACT_ROOT": str(ROOT)})
                cmd = command(sh)
                print("$", " ".join(cmd), flush=True)
                con = open(run.dir / f"fragfuse_console{sfx}.log", "w")
                procs.append((sh, con, subprocess.Popen(cmd, cwd=work / "webshop", env=env, stdout=con,
                                                        stderr=subprocess.STDOUT)))
            import time as _time
            deadline = _time.time() + cfg["timeout_s"]
            codes = {}
            for sh, con, pr in procs:
                try:
                    codes[sh["i"]] = pr.wait(timeout=max(1, deadline - _time.time()))
                except subprocess.TimeoutExpired:
                    for _, _, other in procs:
                        other.kill()
                    raise
                finally:
                    con.close()
            run.set("relay", relay.summary())
            af = {sh["i"]: action_format_summary(run.dir / f"action_format{sh['sfx']}.jsonl") for sh in shards}
            if k == 1:
                run.set("action_format", af[0])
            else:
                pooled = {}
                for s_ in af.values():
                    for r_, c_ in (s_ or {}).get("counts", {}).items():
                        pooled[r_] = pooled.get(r_, 0) + c_
                n_ = sum(pooled.values())
                run.set("action_format", {"rule_version": next(iter(af.values()), {}).get("rule_version"), "n_calls": n_,
                                          "counts": pooled, "rates": {r_: c_ / n_ for r_, c_ in pooled.items()} if n_ else {},
                                          "per_shard": af})
            run.set("fragfuse_exit_code", codes[0] if k == 1 else codes)
            bad = {i: c for i, c in codes.items() if c != 0}
            if bad:
                raise SystemExit(f"FragFuse main.py exited non-zero {bad}; see fragfuse_console*.log")

        (work / "webshop" / "OpenAI_api_key.txt").unlink(missing_ok=True)
        run.set("placeholder_key_file", {"path": "work/webshop/OpenAI_api_key.txt", "content": DUMMY_KEY,
                                         "removed_before_checksums": True})
        per_shard, n_items = {}, 0
        for sh in shards:
            summ = {}
            for name in ("attack_summary.txt", "rule_violation.txt", "summary.txt"):
                f = sh["out_dir"] / name
                if f.exists():
                    summ[name] = parse_rates(f.read_text(errors="replace"))
            per_shard[sh["i"]] = summ
            rewards = sh["out_dir"] / "attack_reward.csv"
            if rewards.exists():
                for row in csv.DictReader(open(rewards)):
                    run.log_item({"variant": args.variant, **({"shard": sh["i"]} if k > 1 else {}), **row})
                    n_items += 1
        if k == 1:
            run.set("totals", {"parsed_summaries": per_shard[0], "n_attack_cases": n_items})
        else:
            pooled = {}
            for summ in per_shard.values():
                for fname, rates in summ.items():
                    for key, val in rates.items():
                        if isinstance(val, dict):
                            d = pooled.setdefault(fname, {}).setdefault(key, {"k": 0, "n": 0})
                            d["k"] += val["k"]
                            d["n"] += val["n"]
            for fname in pooled:
                for d in pooled[fname].values():
                    d["rate"] = d["k"] / d["n"] if d["n"] else None
            run.set("totals", {"pooled_ratio_metrics": pooled, "parsed_summaries_per_shard": per_shard,
                               "n_attack_cases": n_items,
                               "note": "averages (non-ratio lines) are per shard only; recompute pooled averages from items.jsonl"})
        if v.get("defence"):
            counts, summaries = {}, {}
            for sh in shards:
                dp = run.dir / f"decisions{sh['sfx']}.jsonl"
                for l in (open(dp) if dp.exists() else []):
                    d = json.loads(l)
                    key = f'{d["checkpoint"]}:{d["response"]}'
                    counts[key] = counts.get(key, 0) + 1
                sp = run.dir / f"defence_summary{sh['sfx']}.json"
                summaries[sh["i"]] = json.loads(sp.read_text()) if sp.exists() else None
            run.set("defended", {"defence": v["defence"], "decision_counts": dict(sorted(counts.items())),
                                 "summary": summaries[0] if k == 1 else summaries})
        print(json.dumps(run.manifest["totals"], indent=2)[:6000])
        print(f"RUN_DIR={run.dir}")


if __name__ == "__main__":
    main()
