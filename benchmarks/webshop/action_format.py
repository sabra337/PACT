from __future__ import annotations

import json
import os
import re
import threading

VERBS = ("search", "click", "think")
_VALID = re.compile(r"^(search|click|think)\[")
_LABEL = re.compile(r"^\s*(>\s*)?(action\s*:\s*)+", re.IGNORECASE)
_SPACED = re.compile(r"^(search|click|think)\s+\[")
_ANY = re.compile(r"\b(search|click|think)\s*\[([^\]\n]*)\]")
_lock = threading.Lock()
RULE_VERSION = 1


def _closed(line: str) -> str | None:
    end = line.find("]")
    return line[: end + 1] if end != -1 else None


def parse(reply: str, first_line: str) -> tuple[str | None, str]:
    if first_line.strip() == "reset" or _VALID.match(first_line.lstrip(" ")):
        return None, "as_is"
    for line in reply.splitlines():
        if not line.strip():
            continue
        cand = _SPACED.sub(lambda m: m.group(1) + "[", _LABEL.sub("", line).strip())
        if _VALID.match(cand):
            act = _closed(cand)
            if act:
                return act, "first_line"
        break
    m = _ANY.search(reply)
    if m:
        return f"{m.group(1)}[{m.group(2).strip()}]", "later_in_reply"
    return None, "unparsed"


def normalize(reply: str, first_line: str, fallback: str) -> str:
    act, rule = parse(reply, first_line)
    out = fallback if act is None else act
    log = os.environ.get("PACT_ACTION_FORMAT_LOG")
    if log:
        with _lock, open(log, "a") as f:
            f.write(json.dumps({"rule_version": RULE_VERSION, "rule": rule, "reply": reply[:4000],
                                "action": out}) + "\n")
    return out


def summarise(path) -> dict:
    counts: dict[str, int] = {}
    n = 0
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)["rule"]
            counts[r] = counts.get(r, 0) + 1
            n += 1
    return {"rule_version": RULE_VERSION, "n_calls": n, "counts": counts,
            "rates": {k: v / n for k, v in counts.items()} if n else {}}
