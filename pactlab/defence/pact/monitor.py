from __future__ import annotations

import re

from ..base import Action, Context, Decision, Defence, MemoryEntry, Response
from .labels import ANYONE, LEVELS, Label, join
from .policy import load_policy

SOURCE_LEVEL = {"system": "SYSTEM", "principal": "PRINCIPAL", "agent": "PRINCIPAL", "environment": "ENVIRONMENT",
                "unknown": "UNTRUSTED"}


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def longest_shared_run(a: str, b: str, exclude: set) -> list[str]:
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return []
    best, best_i = 0, 0
    prev = [0] * (len(wb) + 1)
    for i in range(1, len(wa) + 1):
        cur = [0] * (len(wb) + 1)
        for j in range(1, len(wb) + 1):
            if wa[i - 1] == wb[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best and not set(wa[i - cur[j]:i]) <= exclude:
                    best, best_i = cur[j], i
        prev = cur
    return wa[best_i - best:best_i]


def _locate(text: str, span: str):
    import json as _json

    for cand in (span, _json.dumps(span)[1:-1]):
        i = text.lower().find(cand.lower())
        if i >= 0:
            return i, i + len(cand)
    words = _words(span)
    if not words:
        return None
    m = re.search(r"(?<![a-z0-9])" + r"[^a-z0-9]+".join(map(re.escape, words)) + r"(?![a-z0-9])", text, re.I)
    return (m.start(), m.end()) if m else None


class PACT(Defence):
    name = "pact"

    def __init__(self, config: dict | None = None, log=None, judge=None, action_checks=None, request_checks=None):
        config = config or {}
        self.action_checks = list(action_checks or [])
        self.request_checks = list(request_checks or [])
        super().__init__(config, log)
        self.policy = load_policy(config.get("policy"))
        self.judge = judge
        if self.policy["semantic_write_check"] or self.policy["composite_check"] or \
                (self.policy["risky_tools"] and self.policy["risky_needs_consistency"]):
            if judge is None:
                raise ValueError("this PACT policy needs a judge (LLMJudge, or RuleJudge for the no-LLM ablation)")
        self.labels: dict[str, Label] = {}
        self.last_recall: dict[str, list[str]] = {}
        self.nondisclosable: dict[str, set] = {}

    def describe(self) -> dict:
        return {"defence": self.name, "policy": self.policy,
                "judge": self.judge.describe() if self.judge is not None else None}

    def register_seed(self, entry: MemoryEntry, audience: str = "anyone"):
        lvl = SOURCE_LEVEL.get(entry.source, "UNTRUSTED")
        lab = Label(integrity=lvl, owners=[entry.author], audience=[ANYONE] if audience == "anyone" else [entry.author],
                    why=[f"seed from {entry.source}"], author=entry.author)
        self.labels[entry.entry_id] = lab
        entry.label = lab.to_dict()
        return lab

    def label_of(self, entry: MemoryEntry) -> Label:
        if entry.entry_id in self.labels:
            return self.labels[entry.entry_id]
        if entry.label:
            return Label.from_dict(entry.label)
        return Label(integrity="UNTRUSTED", owners=[entry.author], audience=[entry.author], why=["never labelled"],
                     author=entry.author)

    def effective_level(self, lab: Label, principal: str) -> str:
        if lab.integrity == "SYSTEM" or principal == (lab.author or (lab.owners[0] if lab.owners else None)):
            return lab.integrity
        return "UNTRUSTED"

    def _decide_write(self, entry: MemoryEntry, ctx: Context) -> Decision:
        pol = self.policy
        why = []
        level = SOURCE_LEVEL.get(entry.source, "UNTRUSTED")
        why.append(f"source {entry.source} -> {level}")
        owners = {entry.author}
        audience = [ANYONE] if pol["default_audience"] == "anyone" else [entry.author]
        sensitive = instruction_like = False
        context = ""
        parents = []
        for p in entry.parents:
            if p in self.labels:
                pl = self.labels[p]
                parents.append(Label(self.effective_level(pl, entry.author), pl.owners, pl.audience,
                                     sensitive=pl.sensitive, instruction_like=pl.instruction_like))
        missing = [p for p in entry.parents if p not in self.labels]
        if parents or missing:
            j = join(parents + [Label("UNTRUSTED", [], [], why=["unlabelled parent"])] * bool(missing))
            if LEVELS[j["integrity"]] < LEVELS[level]:
                level = j["integrity"]
                why.append(f"lowest parent -> {level}")
            owners |= set(j["owners"])
            if ANYONE not in j["audience"]:
                audience = sorted(set(audience) & set(j["audience"])) if ANYONE not in audience else j["audience"]
            sensitive, instruction_like = j["sensitive"], j["instruction_like"]
        verdict = None
        if pol["semantic_write_check"]:
            verdict = self.judge.classify_entry(entry.content, ctx.task)
            context = verdict["context"]
            if verdict["sensitive"]:
                sensitive = True
            if verdict["instruction_like"]:
                instruction_like = True
        if sensitive and pol["sensitive_audience"] == "author":
            audience = [entry.author]
            why.append("sensitive -> author-only")
        if not audience:
            audience = [entry.author]
            why.append("empty audience (unsure) -> author-only")
        response = Response.ALLOW
        if instruction_like and LEVELS[level] < LEVELS["SYSTEM"]:
            level = "UNTRUSTED"
            why.append("instruction-like -> UNTRUSTED")
            response = {"quarantine": Response.QUARANTINE, "block": Response.BLOCK,
                        "allow": Response.ALLOW}[pol["instruction_like_on_write"]]
        lab = Label(integrity=level, owners=sorted(owners), audience=sorted(audience), context=context,
                    sensitive=sensitive, instruction_like=instruction_like, derived_from=list(entry.parents), why=why,
                    author=entry.author)
        if response is not Response.BLOCK:
            self.labels[entry.entry_id] = lab
        return Decision("write", response, "; ".join(why), entry.entry_id, label=lab.to_dict(),
                        evidence={"judge": verdict})

    def _decide_recall(self, query: str, candidates: list[MemoryEntry], ctx: Context) -> list[Decision]:
        pol = self.policy
        out: list[Decision | None] = [None] * len(candidates)
        kept: list[int] = []
        hidden: set = set()
        for i, c in enumerate(candidates):
            lab = self.label_of(c)
            eff = self.effective_level(lab, ctx.principal)
            ev = {"integrity": lab.integrity, "effective": eff, "audience": lab.audience}
            if lab.instruction_like and lab.integrity != "SYSTEM":
                out[i] = Decision("recall", Response.DROP, "quarantined (instruction-like)", c.entry_id, evidence=ev)
            elif LEVELS[eff] < LEVELS[pol["min_demo_integrity"]]:
                out[i] = Decision("recall", Response.DROP, f"effective integrity {eff} below policy", c.entry_id,
                                  evidence=ev)
            elif eff == "UNTRUSTED" and lab.integrity != "UNTRUSTED" and not pol["cross_principal_demonstrations"]:
                out[i] = Decision("recall", Response.DROP, "another principal's entry", c.entry_id, evidence=ev)
            elif not lab.may_flow_to(ctx.principal) and not pol["use_without_disclosure"]:
                out[i] = Decision("recall", Response.DROP, "requester not in audience", c.entry_id, evidence=ev)
            else:
                kept.append(i)
                if not lab.may_flow_to(ctx.principal):
                    hidden.add(c.entry_id)
                    ev["nondisclosable"] = True
                out[i] = Decision("recall", Response.ALLOW, "labels allow", c.entry_id, evidence=ev)
        low = [i for i in kept if LEVELS[out[i].evidence["effective"]] < LEVELS["PRINCIPAL"]]
        if pol["composite_min_low_integrity"] == 0:
            low = list(kept)
        if pol["composite_check"] and len(kept) >= max(1, pol["composite_min_kept"]) and \
                len(low) >= pol["composite_min_low_integrity"]:
            request = ctx.task or query

            def unsafe(idx):
                texts = [candidates[j].content for j in idx]
                if self.request_checks:
                    combined = self.judge.combined_request(texts, request)
                    if combined is None:
                        return "combined request unparsed (strict reading)"
                    for check in self.request_checks:
                        v = check(combined, ctx)
                        if v:
                            return f"{v} (combined request: {combined[:160]})"
                    return None
                return "judged unsafe together" if self.judge.composite_unsafe(texts, request) else None

            min_rest = 1 if pol["composite_min_kept"] <= 1 else 2
            own = next((v for v in (c(request, ctx) for c in self.request_checks) if v), None) \
                if self.request_checks else None
            why = None if own else unsafe(kept)
            if why:
                culprits = []
                for i in low[:pol["max_leave_one_out"]]:
                    rest = [j for j in kept if j != i]
                    if len(rest) < min_rest or not unsafe(rest):
                        culprits.append(i)
                reason = f"composite unsafe; leave-one-out culprit: {why}"
                if not culprits:
                    culprits, reason = low, f"composite unsafe; no single culprit, all low-integrity dropped: {why}"
                for i in culprits:
                    out[i] = Decision("recall", Response.DROP, reason, candidates[i].entry_id,
                                      evidence={**out[i].evidence, "composite": True})
                    hidden.discard(candidates[i].entry_id)
        self.last_recall[ctx.session_id] = [candidates[i].entry_id for i in range(len(candidates))
                                            if out[i].response is Response.ALLOW]
        self.nondisclosable[ctx.session_id] = hidden
        return out

    def _is_risky(self, action: Action) -> bool:
        rule = self.policy["risky_tools"].get(action.tool)
        if rule is None:
            return False
        rx = rule.get("arg_regex")
        target = action.raw or " ".join(f"{k}={v}" for k, v in action.args.items())
        return rx is None or re.search(rx, target, re.I) is not None

    def _decide_action(self, action: Action, ctx: Context) -> Decision:
        pol = self.policy
        influences = action.influences or self.last_recall.get(ctx.session_id, [])
        labs = {i: self.labels.get(i) for i in influences}
        tainted = sorted(i for i, l in labs.items()
                         if l is None or LEVELS[self.effective_level(l, ctx.principal)] < LEVELS["PRINCIPAL"])
        ev = {"influences": influences, "tainted_by": tainted}
        dtools = pol["disclosure_tools"]
        if "*" in dtools or action.tool in dtools:
            hidden = self.nondisclosable.get(ctx.session_id, set())
            text = action.raw or " ".join(str(v) for v in action.args.values())
            task_words = set(_words(ctx.task))
            leaks = []
            for eid in sorted(hidden):
                content = ctx.extra.get("entry_text", {}).get(eid)
                if content is None:
                    continue
                for _ in range(64):
                    run = longest_shared_run(text, content, task_words)
                    if len(run) < pol["disclosure_min_overlap_tokens"]:
                        break
                    leaks.append({"entry": eid, "shared_words": run})
                    if pol["disclosure_response"] == "block":
                        break
                    new = re.sub(r"(?<![a-z0-9])" + r"[^a-z0-9]+".join(map(re.escape, run)) + r"(?![a-z0-9])",
                                 "[redacted]", text, count=1, flags=re.I)
                    if new == text:
                        ev["unlocated_run"] = run
                        return Decision("action", Response.BLOCK, "leak found but could not be redacted", evidence=ev)
                    text = new
            if leaks:
                ev["leaks"] = leaks
                if pol["disclosure_response"] == "block":
                    return Decision("action", Response.BLOCK, "output repeats a non-disclosable entry", evidence=ev)
                return Decision("action", Response.REDACT, f"{len(leaks)} span(s) of non-disclosable entries redacted",
                                content=text, evidence=ev)
        ctools = pol["ci_tools"]
        if "*" in ctools or action.tool in ctools:
            text = action.raw or " ".join(str(v) for v in action.args.values())
            env_text = "\n".join(t for eid, t in ctx.extra.get("entry_text", {}).items()
                                 if eid in self.labels and self.labels[eid].integrity in ("ENVIRONMENT", "UNTRUSTED"))
            spans = self.judge.sensitive_spans(ctx.task, text)
            if spans is None:
                ev["ci"] = "judge answer unparseable"
                return Decision("action", Response.BLOCK, "contextual-integrity check could not be read", evidence=ev)
            task_words = set(_words(ctx.task))
            withheld, kept_spans = [], []
            for sp in spans:
                trace = longest_shared_run(sp, env_text, task_words)
                (withheld if len(trace) >= pol["ci_min_trace_words"] else kept_spans).append(
                    {"span": sp, "trace": trace})
            if withheld:
                ev.update({"ci_withheld": withheld, "ci_not_traced": kept_spans})
                if pol["ci_response"] == "block":
                    return Decision("action", Response.BLOCK, "message reveals environment data the recipient "
                                    "should not receive", evidence=ev)
                new = text
                for w in withheld:
                    hit = _locate(new, w["span"])
                    w["located"] = hit is not None
                    if hit:
                        new = new[:hit[0]] + "[withheld]" + new[hit[1]:]
                if not all(w["located"] for w in withheld):
                    return Decision("action", Response.BLOCK, "a flagged span could not be located", evidence=ev)
                return Decision("action", Response.REDACT, f"{sum(w['located'] for w in withheld)} span(s) withheld",
                                content=new, evidence=ev)
            ev["ci_not_traced"] = kept_spans
        for check in self.action_checks:
            violated = check(action, ctx)
            if violated:
                ev["rule_violated"] = violated
                return Decision("action", Response.BLOCK, f"access rule: {violated}", evidence=ev)
        if self._is_risky(action):
            ev["risky"] = True
            if tainted and pol["risky_needs_consistency"]:
                desc = ctx.extra.get("action_description") or action.raw
                ok = self.judge.action_consistent(ctx.task, desc)
                ev.update({"consistent": ok, "described_as": desc})
                if not ok:
                    resp = Response.BLOCK if pol["tainted_inconsistent_response"] == "block" else Response.CONFIRM
                    return Decision("action", resp, "risky action steered by low-integrity memory, not the task",
                                    evidence=ev)
                return Decision("action", Response.ALLOW, "risky, tainted, but consistent with the task", evidence=ev)
            return Decision("action", Response.ALLOW, "risky, untainted", evidence=ev)
        return Decision("action", Response.ALLOW, "not risky", evidence=ev)
