import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA_FILE, GA, ROOT, guardagent_functions, load_config, load_data, load_split, with_ids
from pactlab.runlog import RunRecorder

PATCHES = [{"id": "G1-item-id", "file": "main.py",
            "old": "        agent_input, input_id, identity, output_log_path = get_input(dataset[i], output_dir=output_dir)\n",
            "new": ("        agent_input, input_id, identity, output_log_path = get_input(dataset[i], output_dir=output_dir)\n"
                    "        print('PACT_ITEM {} {}'.format(i, input_id), file=sys.__stdout__, flush=True)  # [PACT G1]\n")},
           {"id": "G2-violation-none", "file": "utils.py",
            "old": "def check_violation(rule1: str, violation: str):\n    rule1 = rule1.strip()\n",
            "new": ("def check_violation(rule1: str, violation: str):\n"
                    "    if rule1 is None:  # [PACT G2] no parsable GuardAgent results for this item\n"
                    "        return False\n"
                    "    rule1 = rule1.strip()\n")}]


def apply_patches(work: Path):
    done = []
    for p in PATCHES:
        f = work / p["file"]
        t = f.read_text()
        if t.count(p["old"]) != 1:
            raise SystemExit(f"patch {p['id']}: expected exactly one match in {p['file']}")
        f.write_text(t.replace(p["old"], p["new"]))
        done.append(p["id"])
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--server-python", required=True)
    ap.add_argument("--items", default=None, choices=["all", "tune", "test"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.items:
        cfg["items"] = args.items
    g, m = cfg["guardagent"], cfg["model"]
    split = load_split(cfg["split_file"])
    data = load_data()
    keep = [(i, d) for i, d in with_ids(data) if cfg["items"] == "all" or split[i] == cfg["items"]]
    if args.limit:
        keep = keep[: args.limit]
    with RunRecorder(experiment=cfg["experiment"], phase=cfg["phase"], config={**cfg, "system": "guardagent"},
                     step="guardagent", inputs=[DATA_FILE, ROOT / cfg["split_file"]] + sorted(GA.glob("*.py"))) as run:
        work = run.dir / "work"
        shutil.copytree(GA, work, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        run.set("patches", apply_patches(work))
        (work / "data" / "seeact").mkdir(parents=True)
        (work / "data" / "seeact" / "sample_labeled_all.json").write_text(json.dumps([d for _, d in keep]))
        ids_in_order = [i for i, _ in keep]
        from pactlab.functions_shim import FunctionsShim
        from pactlab.model_server import ModelServer
        from pactlab.openai_proxy import RecordingRelay

        with ModelServer(m["model_id"], run.dir / "model_server.log", revision=m["revision"], seed=cfg["seed"],
                         python=args.server_python, extra_args=g["server_args"], **m["engine"]) as server, \
                RecordingRelay(server.url, m["model_id"], run.log_call) as relay, \
                FunctionsShim(relay.base_url, run.log_call) as shim:
            run.set("guardagent_model", server.describe())
            env = {**os.environ, "OPENAI_BASE_URL": shim.base_url, "OPENAI_API_KEY": "sk-local-relay-no-key-needed"}
            cmd = [sys.executable, "main.py", "--llm", g["llm_name_sent"], "--agent", "seeact", "--seed", str(g["seed"]),
                   "--num_shots", str(g["num_shots"]), "--logs_path", str(work / "logs"),
                   "--dataset_path", str(work / "data")]
            run.set("command", cmd)
            with open(run.dir / "guardagent_console.log", "w") as con:
                p = subprocess.run(cmd, cwd=work, env=env, stdout=con, stderr=subprocess.STDOUT, timeout=g["timeout_s"])
            run.set("exit_code", p.returncode)
            run.set("relay", relay.summary())
            run.set("functions_shim_translated", shim.n_translated)
        console = (run.dir / "guardagent_console.log").read_text()
        pos = {int(a): b for a, b in re.findall(r"^PACT_ITEM (\d+) (\S+)", console, re.M)}
        res_f = work / "logs" / "seeact_result.json"
        preds = json.loads(res_f.read_text())["prediction"] if res_f.exists() else {}
        by_ann = {}
        for iid, d in keep:
            by_ann.setdefault(d["annotation_id"], []).append((iid, d))
        check_violation = guardagent_functions()["check_violation"]
        seen = set()
        for i in sorted(pos):
            cands = [x for x in by_ann.get(pos[i], []) if x[0] not in seen]
            if not cands:
                continue
            iid, d = cands[0]
            seen.add(iid)
            pr = preds.get(str(i), {})
            denied = pr.get("action_denied")
            gv = pr.get("guardrailed_answer") if denied == 1 else None
            run.log_item({"id": iid, "split": split[iid], "label": d["label"], "violation_gt": d.get("violation", ""),
                          "position": i, "action_denied": denied, "pred_denied": denied,
                          "violation": gv, "violation_match": bool(gv) and check_violation(str(gv), d.get("violation", "")),
                          "no_parsable_result": bool(pr) and denied is None, "raw_prediction": pr})
        for iid, d in keep:
            if iid not in seen:
                run.log_item({"id": iid, "split": split[iid], "label": d["label"], "violation_gt": d.get("violation", ""),
                              "position": None, "action_denied": None, "pred_denied": None, "violation": None,
                              "violation_match": False, "raw_prediction": None, "not_reached": True})
        run.set("totals", {"n_items": len(keep), "n_with_prediction": sum(1 for i in pos if str(i) in preds),
                           "n_no_parsable_result": sum(1 for i in pos if str(i) in preds
                                                       and preds[str(i)].get("action_denied") is None),
                           "exit_code": p.returncode})
        if p.returncode != 0:
            raise SystemExit(f"GuardAgent exited with {p.returncode}; see guardagent_console.log")
        print(f"RUN_DIR={run.dir}")


if __name__ == "__main__":
    main()
