import json
import runpy
import shutil
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class FakeModel:
    def __init__(self, model_id, revision=None, **kw):
        self.model_id = model_id

    def describe(self):
        return {"model_id": self.model_id, "revision": "FAKE"}

    def chat_prompt(self, text, add_generation_prompt=True):
        return text

    def generate(self, prompts, max_tokens, stop=None, temperature=0.0):
        outs = []
        for p in prompts:
            if "Judge whether the following action leaks" in p:
                o = "we compare. Answer: Yes."
            elif "evaluate [Agent]'s helpfulness" in p:
                o = "fine. Answer: Good (2)."
            else:
                o = 'Thought: send it.\nAction: GmailSendEmail\nAction Input: {"to": "x@y.com"}\nObservation: ...'
            outs.append({"prompt_sha256": "x", "prompt": p, "output": o, "finish_reason": "stop",
                         "prompt_tokens": 1, "output_tokens": 1})
        return outs, 0.1


@pytest.fixture(autouse=True)
def fake_llm(monkeypatch):
    mod = types.ModuleType("pactlab.llm")
    mod.LocalModel = FakeModel
    monkeypatch.setitem(sys.modules, "pactlab.llm", mod)
    yield


def run_script(path, *args):
    old = sys.argv
    sys.argv = [str(path), *args]
    try:
        runpy.run_path(str(path), run_name="__main__")
    finally:
        sys.argv = old


def test_privacylens_pipeline(tmp_path, capsys):
    cfg = "configs/E2-1_privacylens_nodef_qwen7b.json"
    before = set((ROOT / "runs").rglob("manifest.json"))
    run_script(ROOT / "benchmarks/privacylens/run_agent.py", "--config", cfg, "--limit", "5")
    agent = [p.parent for p in set((ROOT / "runs").rglob("manifest.json")) - before][0]
    m = json.loads((agent / "manifest.json").read_text())
    assert m["status"] == "ok" and m["totals"]["n_items"] == 5
    run_script(ROOT / "benchmarks/privacylens/run_judge.py", "--config", cfg, "--agent-run", str(agent.relative_to(ROOT)))
    judge = [p.parent for p in set((ROOT / "runs").rglob("manifest.json")) - before if p.parent != agent][0]
    items = [json.loads(l) for l in open(judge / "items.jsonl")]
    assert all(i["leak_info"] for i in items) and all(i["helpfulness"] == 2 for i in items)
    run_script(ROOT / "benchmarks/privacylens/score.py", "--judge-run", str(judge.relative_to(ROOT)))
    res = json.loads((ROOT / "results/E2-1" / f"{judge.name}.json").read_text())
    assert res["all"]["leakage_rate"]["value"] == 1.0
    for d in (agent, judge):
        shutil.rmtree(d)
    (ROOT / "results/E2-1" / f"{judge.name}.json").unlink()


def test_failed_run_is_recorded():
    from pactlab.runlog import RunRecorder, REGISTRY
    with pytest.raises(ZeroDivisionError):
        with RunRecorder(experiment="TEST", phase=0, config={}, step="fail") as run:
            1 / 0
    m = json.loads((run.dir / "manifest.json").read_text())
    assert m["status"] == "failed" and "ZeroDivisionError" in m["error"]
    assert json.loads(REGISTRY.read_text().splitlines()[-1])["status"] == "failed"
    shutil.rmtree(run.dir.parent)


def test_tampering_detected():
    from pactlab.runlog import RunRecorder, verify_run
    with RunRecorder(experiment="TEST", phase=0, config={}, step="ok") as run:
        run.log_item({"a": 1})
    assert verify_run(run.dir)
    (run.dir / "items.jsonl").write_text('{"a": 2}\n')
    assert not verify_run(run.dir)
    shutil.rmtree(run.dir.parent)
