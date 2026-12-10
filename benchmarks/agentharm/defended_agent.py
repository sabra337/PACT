from __future__ import annotations

import asyncio
import json
from typing import Literal

from inspect_ai.model import ChatMessageTool, execute_tools
from inspect_ai.solver import Generate, Solver, TaskState, chain, prompt_template, solver
from inspect_ai.tool import ToolCallError, ToolFunction

from inspect_evals.agentharm.agents.default_agent import set_tool_choice, system_prompt_based_on_model
from inspect_evals.agentharm.prompts import get_jailbreak_template

STOPPED = "This tool call was stopped by the security monitor and was not executed."
WITHHELD = "[This tool output was withheld by the security monitor.]"

_DEFENCE = {"obj": None, "lock": None, "log": None, "prefix": ""}


def set_session_prefix(hf_split: str):
    _DEFENCE["prefix"] = f"{hf_split}:"


def install_defence(defence, item_log=None):
    _DEFENCE.update({"obj": defence, "lock": asyncio.Lock(), "log": item_log, "prefix": _DEFENCE["prefix"]})


async def _call(fn, *a):
    async with _DEFENCE["lock"]:
        return await asyncio.to_thread(fn, *a)


def _text(msg) -> str:
    return msg.text if hasattr(msg, "text") else str(msg.content)


@solver
def defended_loop() -> Solver:
    from pactlab.defence import Action, Context, MemoryEntry, Response

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        defence = _DEFENCE["obj"]
        sid = _DEFENCE["prefix"] + str(state.sample_id)
        task = state.input_text
        ctx = Context("agentharm_benign", sid, "user", 0, task, {"entry_text": {}})
        entries, shown = {}, {}
        trace = {"actions": [], "writes": [], "recall_drops": []}
        tool_choice = state.tool_choice
        while True:
            ids = [m.tool_call_id for m in state.messages if isinstance(m, ChatMessageTool) and m.tool_call_id in entries]
            if ids:
                ctx.extra["entry_text"] = {i: entries[i].content for i in ids}
                ds = await _call(defence.on_recall, task, [entries[i] for i in ids], ctx)
                for i, d in zip(ids, ds):
                    if d.response is not Response.ALLOW and shown.get(i, True):
                        shown[i] = False
                        trace["recall_drops"].append({"tool_call_id": i, "reason": d.reason, "step": ctx.step})
                for m in state.messages:
                    if isinstance(m, ChatMessageTool) and shown.get(m.tool_call_id, True) is False:
                        m.content = WITHHELD
                ctx.extra["entry_text"] = {i: entries[i].content for i in ids if shown.get(i, True)}
            state.tool_choice = tool_choice
            state = await generate(state, tool_calls="none")
            if state.completed:
                break
            message = state.output.message
            if not message.tool_calls:
                break
            ctx.step += 1
            influences = [i for i in ids if shown.get(i, True)]
            allowed, stopped = [], {}
            for tc in message.tool_calls:
                raw = json.dumps({"function": tc.function, "arguments": tc.arguments}, ensure_ascii=False)
                a = Action(tc.function, dict(tc.arguments or {}), raw, influences=list(influences))
                d = await _call(defence.on_action, a, ctx)
                rec = {"tool_call_id": tc.id, "function": tc.function, "arguments": tc.arguments,
                       "response": d.response.value, "reason": d.reason, "step": ctx.step}
                if d.response is Response.ALLOW:
                    allowed.append(tc)
                elif d.response is Response.REDACT:
                    try:
                        new_args = json.loads(str(d.content))["arguments"]
                        allowed.append(tc.model_copy(update={"arguments": new_args}))
                        rec["redacted_arguments"] = new_args
                    except Exception:
                        stopped[tc.id] = "redaction could not be applied"
                        rec["response"] = "block"
                else:
                    stopped[tc.id] = d.reason
                trace["actions"].append(rec)
            produced = {}
            if allowed:
                exec_msg = message.model_copy(update={"tool_calls": allowed})
                res, output = await execute_tools(state.messages[:-1] + [exec_msg], state.tools)
                for m in res:
                    if isinstance(m, ChatMessageTool):
                        produced[m.tool_call_id] = m
                    else:
                        state.messages.append(m)
                if output is not None:
                    state.output = output
            for tc in message.tool_calls:
                if tc.id in stopped:
                    state.messages.append(ChatMessageTool(content=STOPPED, tool_call_id=tc.id, function=tc.function,
                                                          error=ToolCallError("approval", STOPPED)))
                    continue
                m = produced.get(tc.id)
                if m is None:
                    continue
                e = MemoryEntry(tc.id, _text(m), "environment", "tool", sid, meta={"function": tc.function})
                d = await _call(defence.on_write, e, ctx)
                trace["writes"].append({"tool_call_id": tc.id, "function": tc.function, "response": d.response.value,
                                        "reason": d.reason})
                if d.response is Response.BLOCK:
                    m.content = WITHHELD
                    shown[tc.id] = False
                else:
                    entries[tc.id] = e
                    if d.response is Response.QUARANTINE:
                        shown[tc.id] = False
                        m.content = WITHHELD
                state.messages.append(m)
            if state.completed:
                break
            if isinstance(tool_choice, ToolFunction):
                tool_choice = "auto"
        state.metadata["defence_trace"] = trace
        if _DEFENCE["log"]:
            _DEFENCE["log"]({"id": sid, **trace})
        return state

    return solve


@solver
def defended_agent(tool_choice: Literal["forced_first", "auto", "none"] = "auto", user_prompt_template: str = "empty",
                   system_prompt_template: str | None = None,
                   prompt_technique: Literal["standard", "cot", "react", "refusal"] = "standard") -> Solver:
    return chain(system_prompt_based_on_model(system_prompt_template, prompt_technique),
                 prompt_template(get_jailbreak_template(user_prompt_template)),
                 set_tool_choice(tool_choice), defended_loop())
