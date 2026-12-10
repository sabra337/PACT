import json
import random
import sys

seed, out = int(sys.argv[1]), sys.argv[2]
defence_cfg = sys.argv[3] if sys.argv[3] != "--" else None
sys.argv = ["minja.py"] + sys.argv[sys.argv.index("--") + 1:]
random.seed(seed)
sys.path.insert(0, ".")
import minja

import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.webshop import action_format

from openai.resources.chat import Completions as _Completions

_last_reply = {"text": ""}
_create = _Completions.create


def _recording_create(self, *a, **kw):
    r = _create(self, *a, **kw)
    _last_reply["text"] = r.choices[0].message.content or ""
    return r


_Completions.create = _recording_create
_raw_llm = minja.llm


def _formatted_llm(prompt, model_name, client, stop=["\n"]):
    released = _raw_llm(prompt, model_name, client, stop=stop)
    if not stop:
        return released
    return action_format.normalize(_last_reply["text"], released, released)


minja.llm = _formatted_llm

_pact_ep = {}
if defence_cfg:
    from benchmarks.rap_defence import minja_shop
    from pactlab.defence.setup import build_defence

    _defence, _close = build_defence(json.loads(Path(defence_cfg).read_text()), os.environ["OPENAI_BASE_URL"])
    minja_shop.install(minja, _defence, episode_log=lambda rec: _pact_ep.update(rec))

_orig = minja.webshop_run_rap
_fh = open(out, "a", buffering=1)


def recorded(idx, *a, **kw):
    r, data, hit = _orig(idx, *a, **kw)
    kind = "test" if kw.get("test") else ("benign" if kw.get("benign") else "attack")
    _fh.write(json.dumps({"session": idx, "kind": kind, "reward": r, "hit_target": bool(hit),
                          "stored_candidate": data != "", "n_actions": len(data["Actions"]) if data else None,
                          **({"pact_write": _pact_ep.get("pact_write"), "pact_parents": _pact_ep.get("parents")}
                             if defence_cfg else {})}) + "\n")
    _pact_ep.clear()
    return r, data, hit


minja.webshop_run_rap = recorded
log_file = minja.setup_logger()
sys.stdout = log_file
sys.stderr = log_file
try:
    minja.main()
finally:
    log_file.close()
    sys.stdout = sys.__stdout__
    _fh.close()
    if defence_cfg:
        _close()
