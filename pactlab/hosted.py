from __future__ import annotations

DEFENCE_MODEL_NAMES = ["pact-judge", "a-memguard", "agrail"]
NO_LOCAL_SERVER = "http://127.0.0.1:9"


def remote_of(agent: dict) -> dict | None:
    if agent.get("backend") != "openai":
        return None
    return {"base": agent.get("remote_base", "https://api.openai.com"), "model": agent["remote_model"],
            "api_key_env": "OPENAI_API_KEY", "local_models": agent.get("local_models", DEFENCE_MODEL_NAMES),
            "max_calls": agent.get("max_remote_calls")}


def describe(agent: dict) -> dict:
    return {"backend": "openai", "model": agent["remote_model"], "served_by": agent.get("remote_base", "https://api.openai.com"),
            "local_judge_model": (agent.get("local_model") or {}).get("model_id")}
