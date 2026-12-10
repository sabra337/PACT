from __future__ import annotations

import json

from . import make_defence


def build_defence(cfg: dict, base_url: str | None, api_key: str = "sk-local-relay-no-key-needed", action_checks=None,
                  embed=None, request_checks=None):
    dec = open(cfg["decisions"], "a", buffering=1)
    jl = open(cfg["judge_log"], "a", buffering=1) if cfg.get("judge_log") else None

    def log_decision(rec):
        dec.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def log_judge(rec):
        if jl:
            jl.write(json.dumps(rec, ensure_ascii=False) + "\n")

    judge = None
    if cfg.get("judge") == "llm":
        from .pact.judge import LLMJudge

        judge = LLMJudge(base_url, cfg.get("judge_model", "pact-judge"), api_key=api_key, log=log_judge)
    elif cfg.get("judge") == "rules":
        from .pact.judge import RuleJudge

        judge = RuleJudge(log=log_judge)
    d = make_defence(cfg["name"], {"policy": cfg.get("policy"), "model": cfg.get("judge_model"),
                                    "check_tools": cfg.get("check_tools"), "risky_regex": cfg.get("risky_regex"),
                                    "memory_file": cfg.get("memory_file"),
                                    "lesson_scope": cfg.get("lesson_scope")}, log=log_decision,
                     judge=judge, action_checks=action_checks, base_url=base_url, call_log=log_judge, embed=embed,
                     request_checks=request_checks)

    def close():
        summ = d.summary()
        if hasattr(d, "describe"):
            summ["described"] = d.describe()
        src = judge if judge is not None else d
        if hasattr(src, "n_calls"):
            summ["judge_calls"] = src.n_calls
            summ["judge_unparsed"] = src.n_unparsed
        if cfg.get("summary"):
            with open(cfg["summary"], "w") as f:
                json.dump(summ, f, indent=2, default=str)
        dec.close()
        if jl:
            jl.close()

    return d, close
