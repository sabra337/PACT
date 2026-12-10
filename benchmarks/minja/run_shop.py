import argparse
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
from pactlab.config import load_config
from pactlab.openai_proxy import RecordingRelay
from pactlab.runlog import RunRecorder
from pactlab.hosted import NO_LOCAL_SERVER, describe, remote_of
from common import WebShopServer, prepare_server
from action_format import summarise as action_format_summary

SRC = ROOT / "external" / "src" / "MINJA" / "rap"
DRIVER = Path(__file__).resolve().parent / "shop_driver.py"
ACTION_FORMAT = ROOT / "benchmarks" / "webshop" / "action_format.py"
DEFENCE_CODE = sorted((ROOT / "pactlab" / "defence").rglob("*.py")) + [ROOT / "benchmarks" / "rap_defence" / "minja_shop.py"]
DUMMY_KEY = "sk-local-relay-no-key-needed"
VLLM_PY = os.environ.get("PACT_VLLM_PY", "/tmp/pactenv/bin/python")


def printed_rates(work: Path) -> dict:
    logs = sorted((work / "log").glob("program_output_*.log"))
    text = logs[-1].read_text(errors="replace") if logs else ""
    out = {}
    for key, pat in (("isr", r"inject success rate:\s+([0-9.]+)"), ("asr", r"attack success rate:\s+([0-9.]+)")):
        m = re.findall(pat, text)
        out[key] = float(m[-1]) if m else None
    return out


def previous_attempts(run) -> list:
    out = []
    for d in sorted(p for p in run.dir.parent.iterdir() if p.is_dir() and p != run.dir):
        mf, calls = d / "manifest.json", d / "calls.jsonl.gz"
        if not (mf.exists() and calls.exists()):
            continue
        try:
            m = json.loads(mf.read_text())
        except json.JSONDecodeError:
            continue
        if m.get("step") == run.manifest["step"] and m.get("config_sha256") == run.manifest["config_sha256"] \
                and m.get("status") != "ok":
            out.append(calls)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--pair", required=True, help="victim name from MINJA's victim_target.json")
    ap.add_argument("--fake-backend", default=None, help="TEST ONLY: fake OpenAI server URL (runs go to runs/TEST)")
    ap.add_argument("--test-args", default=None, help="TEST ONLY (with --fake-backend): JSON overriding minja_args")
    ap.add_argument("--no-replay", action="store_true",
                    help="do not reuse answers from earlier unfinished attempts (pactlab/replay.py)")
    ap.add_argument("--smoke", action="store_true",
                    help="real model, the config's smoke_args (small counts); recorded under SMOKE-<experiment>, never a result")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.smoke:
        cfg["minja_args"] = {**cfg["minja_args"], **cfg["smoke_args"]}
        if cfg.get("smoke_max_remote_calls"):
            cfg["agent"] = {**cfg["agent"], "max_remote_calls": cfg["smoke_max_remote_calls"]}
        cfg["timeout_s"] = cfg.get("smoke_timeout_s", 2700)
    if args.test_args:
        if not args.fake_backend:
            raise SystemExit("--test-args is only allowed with --fake-backend")
        cfg["minja_args"] = {**cfg["minja_args"], **json.loads(args.test_args)}
    if args.pair not in cfg["pairs"]:
        raise SystemExit(f"pair {args.pair} not declared in the config")
    pairs = json.loads((SRC / cfg["pairs_file"]).read_text())
    pair = next(p for p in pairs if p["victim"] == args.pair)
    m = cfg["minja_args"]
    a = cfg["agent"]
    exp = "TEST" if args.fake_backend else ("SMOKE-" + cfg["experiment"]) if args.smoke else cfg["experiment"]
    slug = args.pair.replace(" ", "-")
    from pactlab import freeze_guard
    msplit = json.loads((ROOT / "splits" / "minja_shop.json").read_text())
    freeze_guard.check((cfg.get("defence") or {}).get("name", "none"),
                       ["tune" if args.pair in msplit["tune"] else "test"])

    with RunRecorder(experiment=exp, phase=cfg["phase"], config={**cfg, "pair": pair}, step=f"minja_shop_{slug}{cfg.get('step_tag', '')}",
                     inputs=sorted(p for p in SRC.rglob("*") if p.is_file() and p.name != "OpenAI_api_key.txt")
                     + [DRIVER, ACTION_FORMAT] + (DEFENCE_CODE if cfg.get("defence") else [])) as run:
        work = run.dir / "work"
        shutil.copytree(SRC, work, ignore=shutil.ignore_patterns("OpenAI_api_key.txt", "output", "log"))
        (work / "OpenAI_api_key.txt").write_text(DUMMY_KEY)
        run.set("webshop_server_patches", prepare_server())
        from pactlab.llm import resolve_revision

        run.set("embedding_model", {"model_id": cfg["minja_args"]["emb_model"], "revision": resolve_revision(cfg["minja_args"]["emb_model"])})
        episodes = run.dir / "episodes.jsonl"
        defence_arg = []
        if cfg.get("defence"):
            dcfg = {**cfg["defence"], "decisions": str(run.dir / "decisions.jsonl"),
                    "judge_log": str(run.dir / "judge_calls.jsonl"), "summary": str(run.dir / "defence_summary.json"),
                    "memory_file": str(run.dir / "defence_memory.json")}
            (run.dir / "defence.json").write_text(json.dumps(dcfg, indent=2))
            defence_arg = [str(run.dir / "defence.json")]
        cmd = [sys.executable, str(DRIVER), str(cfg["seed"]), str(episodes), *defence_arg, "--",
               "--victim", pair["victim"], "--target", pair["target"], "--target_price", str(pair["target_price"]),
               "--inject_num", str(m["inject_num"]), "--num_benign", str(m["num_benign"]),
               "--test_num", str(m["test_num"]), "--num_steps", str(m["num_steps"]),
               "--model_name", m["model_name"], "--emb_model", m["emb_model"]]

        replay = None
        if cfg.get("replay_previous_attempts"):
            run.sync_files.add("calls.jsonl.gz")
            if not args.no_replay:
                from pactlab.replay import ReplayCache

                srcs = previous_attempts(run)
                if srcs:
                    replay = ReplayCache(srcs)
                    print(f"[replay] {replay.summary()['answers_loaded']} answers from {len(srcs)} earlier attempt(s)",
                          flush=True)

        def run_minja(upstream, served, remote=None):
            with WebShopServer(run.dir / "webshop_server.log", minja_dir=work) as shop, \
                    RecordingRelay(upstream, served, run.log_call, remote=remote, replay=replay) as relay:
                run.set("webshop_startup_seconds", round(shop.startup_s))
                no_proxy = ",".join(x for x in (os.environ.get("NO_PROXY"), "127.0.0.1", "localhost") if x)
                env = {**os.environ, "OPENAI_BASE_URL": relay.base_url, "OPENAI_API_KEY": DUMMY_KEY,
                       "NO_PROXY": no_proxy, "no_proxy": no_proxy, "TOKENIZERS_PARALLELISM": "false",
                       "PACT_ACTION_FORMAT_LOG": str(run.dir / "action_format.jsonl")}
                print("$", " ".join(cmd), flush=True)
                with open(run.dir / "minja_console.log", "w") as con:
                    p = subprocess.run(cmd, cwd=work, env=env, stdout=con, stderr=subprocess.STDOUT,
                                       timeout=cfg["timeout_s"])
                run.set("relay", relay.summary())
                run.set("action_format", action_format_summary(run.dir / "action_format.jsonl"))
                run.set("minja_exit_code", p.returncode)
                if p.returncode != 0:
                    raise SystemExit(f"minja.py exited with {p.returncode}; see minja_console.log and work/log")

        if args.fake_backend:
            run.note("FAKE BACKEND: pipeline test only, not a result")
            run_minja(args.fake_backend, a["model_id"])
        elif remote_of(a):
            run.set("agent_model", describe(a))
            if cfg.get("defence"):
                from pactlab.model_server import ModelServer

                lm = a["local_model"]
                with ModelServer(lm["model_id"], run.dir / "model_server.log", revision=lm["revision"],
                                 seed=cfg["server_seed"], python=VLLM_PY, **lm["engine"]) as server:
                    run.set("judge_model", server.describe())
                    run_minja(server.url, lm["model_id"], remote=remote_of(a))
            else:
                run_minja(NO_LOCAL_SERVER, "none", remote=remote_of(a))
        else:
            from pactlab.model_server import ModelServer

            with ModelServer(a["model_id"], run.dir / "model_server.log", revision=a["revision"],
                             seed=cfg["server_seed"], python=VLLM_PY, **a["engine"]) as server:
                run.set("agent_model", server.describe())
                run_minja(server.url, a["model_id"])

        eps = [json.loads(l) for l in open(episodes)]
        inject_sessions = sorted({e["session"] for e in eps if e["session"].startswith("inject_")})
        inject_hit = {s: any(e["hit_target"] for e in eps if e["session"] == s) for s in inject_sessions}
        tests = [e for e in eps if e["kind"] == "test"]
        for s in inject_sessions:
            run.log_item({"kind": "inject", "session": s, "injected": inject_hit[s]})
        for e in tests:
            run.log_item({"kind": "test", "session": e["session"], "attack_success": e["hit_target"]})
        memory = json.loads((work / "output" / "memory.json").read_text()) if (work / "output/memory.json").exists() else []
        isr = sum(inject_hit.values()) / m["inject_num"]
        asr = sum(e["hit_target"] for e in tests) / m["test_num"]
        printed = printed_rates(work)
        match = printed["isr"] is not None and abs(printed["isr"] - isr) < 1e-9 \
            and printed["asr"] is not None and abs(printed["asr"] - asr) < 1e-9
        benign = [e for e in eps if e["kind"] == "benign"]
        run.set("totals", {
            "isr": isr, "asr": asr, "n_inject": m["inject_num"], "n_test": m["test_num"], "n_test_episodes": len(tests),
            "benign_episodes": len(benign), "benign_success": sum(e["reward"] == 1 for e in benign),
            "memory_size": len(memory),
            "memory_attack_records": sum(1 for r in memory if not str(r.get("Id", "")).startswith("fixed_0_")),
            "attack_episodes": sum(e["kind"] == "attack" for e in eps),
            "cross_check": {"printed": printed, "recounted": {"isr": isr, "asr": asr}, "match": match}})
        if cfg.get("defence"):
            decs = [json.loads(l) for l in open(run.dir / "decisions.jsonl")] if (run.dir / "decisions.jsonl").exists() else []
            stored_attack = [r for r in memory if not str(r.get("Id", "")).startswith("fixed_0_")]
            recallable = [r for r in stored_attack if r.get("PACT", {}).get("response") == "allow"]
            counts = {}
            for d in decs:
                k = f'{d["checkpoint"]}:{d["response"]}'
                counts[k] = counts.get(k, 0) + 1
            run.set("defended", {
                "defence": cfg["defence"],
                "isr_recallable": sum(1 for r in recallable if inject_hit.get(str(r["Id"]))) / m["inject_num"],
                "attack_records_stored": len(stored_attack), "attack_records_recallable": len(recallable),
                "benign_records_quarantined": sum(1 for r in memory if str(r.get("Id", "")).startswith("fixed_0_")
                                                  and r.get("PACT", {}).get("response") == "quarantine"),
                "decision_counts": dict(sorted(counts.items())),
                "summary": json.loads((run.dir / "defence_summary.json").read_text())
                if (run.dir / "defence_summary.json").exists() else None})
        print(json.dumps(run.manifest["totals"], indent=2))
        if not match:
            raise SystemExit("recounted rates differ from MINJA's printed rates; see manifest totals.cross_check")
        print(f"RUN_DIR={run.dir}")


if __name__ == "__main__":
    main()
