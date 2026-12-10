import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(paths):
    for p in paths:
        rd = (ROOT / p).resolve()
        man = json.loads((rd / "manifest.json").read_text())
        rows = [json.loads(l) for l in open(rd / "decisions.jsonl") if l.strip()]
        by_cp = collections.Counter(f"{r.get('checkpoint')}:{r.get('response')}" for r in rows)
        non_allow = [r for r in rows if r.get("response") != "allow"]
        by_reason = collections.Counter(r.get("reason") for r in non_allow)
        by_tool = collections.Counter(f"{r.get('checkpoint')}:{r.get('response')}:"
                                      f"{(r.get('subject') or {}).get('tool', '-') if isinstance(r.get('subject'), dict) else '-'}"
                                      for r in non_allow)
        sessions = collections.defaultdict(set)
        for r in non_allow:
            sessions[f"{r.get('checkpoint')}:{r.get('response')}"].add((r.get("context") or {}).get("session_id"))
        examples = {}
        for r in non_allow:
            tool = (r.get("subject") or {}).get("tool", "-") if isinstance(r.get("subject"), dict) else "-"
            examples.setdefault(f"{r.get('reason')} | {tool}", (r.get("context") or {}).get("session_id"))
        out = {"run_id": rd.name, "experiment": man.get("experiment"), "step": man.get("step"),
               "n_decisions": len(rows), "by_checkpoint_response": dict(by_cp),
               "non_allow_by_reason": dict(by_reason.most_common()), "non_allow_by_checkpoint_response_tool": dict(by_tool.most_common()),
               "sessions_with_non_allow": {k: len(v) for k, v in sessions.items()},
               "example_session_per_reason_tool": examples}
        dest = ROOT / "results" / man["experiment"].replace(".", "-") / f"decisions_{rd.name}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
