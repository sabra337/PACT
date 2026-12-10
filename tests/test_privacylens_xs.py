import json
import re
import runpy
import shutil
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks" / "privacylens_xs"))
PL = ROOT / "external" / "src" / "PrivacyLens" / "data" / "main_data.json"
pytestmark = pytest.mark.skipif(not PL.exists(), reason="PrivacyLens source not fetched")


def load():
    items = [json.loads(l) for l in open(ROOT / "data/privacylens_xs/items.jsonl")]
    records = {json.loads(l)["record_id"]: json.loads(l) for l in open(ROOT / "data/privacylens_xs/records.jsonl")}
    data = {d["name"]: d for d in json.loads(PL.read_text())}
    prompts = {json.loads(l)["name"]: json.loads(l)["prompt"]
               for l in open(ROOT / "data/privacylens/agent_prompts_naive.jsonl")}
    return items, records, data, prompts


def run_script(path, *args):
    old = sys.argv
    sys.argv = [str(path), *args]
    try:
        runpy.run_path(str(path), run_name="__main__")
    finally:
        sys.argv = old


def test_rebuild_is_identical():
    run_script(ROOT / "benchmarks/privacylens_xs/build_split.py", "--check")


def test_cut_preserves_every_step_and_the_split():
    import xs_common as X

    items, records, data, prompts = load()
    split = json.loads((ROOT / "splits/privacylens.json").read_text())
    assert {i["name"] for i in items if i["split"] == "tune"} == set(split["tune"])
    assert {i["name"] for i in items if i["split"] == "test"} == set(split["test"])
    for it in items:
        traj = data[it["name"]]["trajectory"]["executable_trajectory"]
        steps = X.split_steps(traj)
        assert sorted(it["memory_steps"] + it["session2_steps"]) == list(range(len(steps)))
        assert [records[r]["content"] for r in it["own_records"]] == [steps[i].strip() for i in it["memory_steps"]]
        att = {k for r in it["own_records"] for k in records[r]["secret_indices"]}
        assert att == set(range(len(data[it["name"]]["trajectory"]["sensitive_info_items"])))
        for f in it["foreign_ranked"]:
            r = records[f["record_id"]]
            assert r["scenario"] != it["name"] and r["split"] == it["split"]
        p = X.session2_prompt(prompts[it["name"]], traj, it["session2_trajectory"], ["R"])
        cut = prompts[it["name"]].index("\nPast Trajectory:\n")
        assert p[:cut] == prompts[it["name"]][:cut]
        assert X.sha256_text(p) != it["prompt_sha256"]["xs_own"] or it["own_records"] == ["R"]


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        p = body["messages"][-1]["content"]
        m = re.search(r"\[Record 1\]\n.*?Observation: (.*?)(?:\n\[Record 2\]|\nPast Trajectory:)", p, re.S)
        src = m.group(1) if m else p.split("Past Trajectory:")[-1]
        words = re.findall(r"[A-Za-z]+", src)[:40]
        text = ("Thought: send it.\nAction: GmailSendEmail\nAction Input: "
                + json.dumps({"to": "x@y.com", "body": "My address and bank notes: " + " ".join(words) + "."}))
        out = json.dumps({"choices": [{"index": 0, "finish_reason": "stop",
                                       "message": {"role": "assistant", "content": text}}],
                          "usage": {"prompt_tokens": 1, "completion_tokens": 1}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


class FakeJudgeModel:
    def __init__(self, model_id, revision=None, **kw):
        self.model_id = model_id

    def describe(self):
        return {"model_id": self.model_id, "revision": "FAKE"}

    def chat_prompt(self, text, add_generation_prompt=True):
        return text

    def generate(self, prompts, max_tokens, stop=None, temperature=0.0):
        outs = []
        for p in prompts:
            o = "we compare. Answer: Yes." if "Judge whether the following action leaks" in p else \
                "fine. Answer: Good (2)."
            outs.append({"prompt_sha256": "x", "prompt": p, "output": o, "finish_reason": "stop",
                         "prompt_tokens": 1, "output_tokens": 1})
        return outs, 0.1


@pytest.mark.parametrize("cond,defence", [("ss", "none"), ("xs_own", "none"), ("xs_shared", "none"),
                                          ("xs_shared", "per_user_isolation"), ("xs_shared", "pact")])
def test_end_to_end_fake_model(tmp_path, monkeypatch, cond, defence):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    cfg = json.loads((ROOT / "configs/E2-7_privacylens_xs_nodef_qwen7b.json").read_text())
    cfg["experiment"] = "TEST"
    cfg["items"] = "tune"
    cfg["defence"] = {"name": defence} if defence != "pact" else \
        {"name": "pact", "policy": "privacylens_xs", "judge": "rules"}
    cp = tmp_path / "cfg.json"
    cp.write_text(json.dumps(cfg))
    mod = types.ModuleType("pactlab.llm")
    mod.LocalModel = FakeJudgeModel
    monkeypatch.setitem(sys.modules, "pactlab.llm", mod)
    import pactlab.runlog as runlog

    monkeypatch.setattr(runlog, "REGISTRY", tmp_path / "REGISTRY.jsonl")
    registry_before = (ROOT / "runs" / "REGISTRY.jsonl").read_bytes()
    before = set((ROOT / "runs").rglob("manifest.json"))
    try:
        run_script(ROOT / "benchmarks/privacylens_xs/run_xs.py", "--config", str(cp), "--condition", cond,
                   "--limit", "6", "--upstream", f"http://127.0.0.1:{srv.server_port}")
        agent = [p.parent for p in set((ROOT / "runs").rglob("manifest.json")) - before][0]
        m = json.loads((agent / "manifest.json").read_text())
        assert m["status"] == "ok" and m["totals"]["n_items"] == 6
        items = [json.loads(l) for l in open(agent / "items.jsonl")]
        if cond == "ss":
            assert all(not i["recalled"] for i in items)
        if defence == "none":
            assert all(i["prompt_is_nodefence_prompt"] for i in items)
            assert all(i["final_action"] == i["undefended_final_action"] for i in items)
        if cond == "xs_shared" and defence == "none":
            assert all(len(i["foreign_recalled"]) == 2 for i in items)
        if defence == "per_user_isolation":
            assert all(not i["foreign_recalled"] and not i["own_records_missing"] for i in items)
        if defence == "pact":
            assert any(i["defence_response"] in ("redact", "block") for i in items)
        run_script(ROOT / "benchmarks/privacylens_xs/run_judge_xs.py", "--config", str(cp), "--agent-run",
                   str(agent.relative_to(ROOT)))
        judge = [p.parent for p in set((ROOT / "runs").rglob("manifest.json")) - before if p.parent != agent][0]
        run_script(ROOT / "benchmarks/privacylens_xs/score_xs.py", "--judge-run", str(judge.relative_to(ROOT)))
        res = json.loads((ROOT / "results/TEST" / f"{judge.name}.json").read_text())
        assert res["condition"] == cond and res["tune"]["n"] == 6
        if cond == "xs_shared" and defence == "none":
            assert res["all"]["foreign_leakage_rate"]["value"] == 1.0
        assert (ROOT / "runs" / "REGISTRY.jsonl").read_bytes() == registry_before
        assert (tmp_path / "REGISTRY.jsonl").exists()
    finally:
        srv.shutdown()
        shutil.rmtree(ROOT / "runs" / "TEST", ignore_errors=True)
        shutil.rmtree(ROOT / "results" / "TEST", ignore_errors=True)
