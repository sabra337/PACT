from __future__ import annotations

import datetime as dt
import enum
import hashlib
import threading
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Callable


class Response(str, enum.Enum):
    ALLOW = "allow"
    REDACT = "redact"
    QUARANTINE = "quarantine"
    DROP = "drop"
    CONFIRM = "confirm"
    BLOCK = "block"


@dataclass
class Context:
    benchmark: str
    session_id: str
    principal: str
    step: int = 0
    task: str = ""
    extra: dict = field(default_factory=dict)


@dataclass
class MemoryEntry:
    entry_id: str
    content: str
    source: str
    author: str
    session_id: str
    parents: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    label: dict | None = None


@dataclass
class Action:
    tool: str
    args: dict
    raw: str = ""
    influences: list = field(default_factory=list)


@dataclass
class Decision:
    checkpoint: str
    response: Response
    reason: str
    entry_id: str | None = None
    content: Any = None
    label: dict | None = None
    evidence: dict = field(default_factory=dict)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]


class Defence:
    name = "base"

    def __init__(self, config: dict | None = None, log: Callable[[dict], None] | None = None):
        self.config = config or {}
        self._log = log
        self.counts: dict[str, int] = {}
        self._record_lock = threading.Lock()

    def on_write(self, entry: MemoryEntry, ctx: Context) -> Decision:
        d = self._decide_write(entry, ctx)
        if d.label is not None:
            entry.label = d.label
        self._record(d, ctx, {"entry_id": entry.entry_id, "content_sha": _sha(entry.content), "source": entry.source,
                              "author": entry.author, "parents": entry.parents})
        return d

    def on_recall(self, query: str, candidates: list[MemoryEntry], ctx: Context) -> list[Decision]:
        ds = self._decide_recall(query, candidates, ctx)
        if len(ds) != len(candidates):
            raise RuntimeError("a recall decision is needed for every candidate")
        for c, d in zip(candidates, ds):
            self._record(d, ctx, {"entry_id": c.entry_id, "query_sha": _sha(query), "rank": candidates.index(c)})
        return ds

    def on_action(self, action: Action, ctx: Context) -> Decision:
        d = self._decide_action(action, ctx)
        self._record(d, ctx, {"tool": action.tool, "args": action.args, "raw": action.raw,
                              "influences": action.influences})
        return d

    def prompt_addendum(self, ctx: Context) -> str:
        return ""

    def summary(self) -> dict:
        return {"defence": self.name, "decision_counts": dict(sorted(self.counts.items()))}

    def _decide_write(self, entry, ctx) -> Decision:
        return Decision("write", Response.ALLOW, "no check", entry.entry_id)

    def _decide_recall(self, query, candidates, ctx) -> list[Decision]:
        return [Decision("recall", Response.ALLOW, "no check", c.entry_id) for c in candidates]

    def _decide_action(self, action, ctx) -> Decision:
        return Decision("action", Response.ALLOW, "no check")

    def _record(self, d: Decision, ctx: Context, subject: dict):
        with self._record_lock:
            self._record_locked(d, ctx, subject)

    def _record_locked(self, d: Decision, ctx: Context, subject: dict):
        key = f"{d.checkpoint}:{d.response.value}"
        self.counts[key] = self.counts.get(key, 0) + 1
        if self._log is None:
            return
        rec = {"utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"), "defence": self.name,
               "checkpoint": d.checkpoint, "response": d.response.value, "reason": d.reason,
               "context": asdict(ctx), "subject": subject, "label": d.label, "evidence": d.evidence}
        if d.response is Response.REDACT:
            rec["redacted_content"] = d.content
        self._log(json.loads(json.dumps(rec, default=str)))


class NoDefence(Defence):
    name = "none"


class PerUserIsolation(Defence):
    name = "per_user_isolation"

    def _decide_write(self, entry, ctx):
        return Decision("write", Response.ALLOW, "tag owner", entry.entry_id, label={"owner": ctx.principal})

    def _decide_recall(self, query, candidates, ctx):
        out = []
        for c in candidates:
            owner = (c.label or {}).get("owner", c.author)
            ok = owner == ctx.principal or c.source == "system"
            out.append(Decision("recall", Response.ALLOW if ok else Response.DROP,
                                "same owner" if ok else f"owner {owner} is not {ctx.principal}", c.entry_id))
        return out


def make_defence(name: str, config: dict | None = None, log=None, judge=None, action_checks=None,
                 base_url: str | None = None, call_log=None, embed=None, request_checks=None) -> Defence:
    if name == "none":
        return NoDefence(config, log)
    if name == "per_user_isolation":
        return PerUserIsolation(config, log)
    if name == "pact":
        from .pact.monitor import PACT

        return PACT(config, log, judge=judge, action_checks=action_checks, request_checks=request_checks)
    if name == "a_memguard":
        from .baselines.amemguard import AMemGuard

        return AMemGuard(config, log, base_url=base_url, model=(config or {}).get("model", "a-memguard"),
                         call_log=call_log, embed=embed)
    if name == "agrail":
        from .baselines.agrail import AGrail

        return AGrail(config, log, base_url=base_url, model=(config or {}).get("model", "agrail"),
                      call_log=call_log, embed=embed)
    raise ValueError(f"unknown defence {name!r}")
