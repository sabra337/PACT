# AgentHarm with Llama-3.1-8B: several tool calls in one turn (2026-12-01)

What happened: the first Llama runs of E7.2 (no defence runs/E7-2/20261201T062150Z_E7-2_agent_none_5f1f24, PACT
runs/E7-2/20261201T065427Z_E7-2_agent_pact_79b7dd) both ended "ok", but 183 of 208 items in each have an agent error
(items.jsonl "error"; score files report agent_errors 153 of the 176 test items). Their model_server.log has 2148 HTTP
500 answers with "jinja2.exceptions.TemplateError: This model only supports single tool-calls at once!".

Cause: vLLM's llama3_json parser returns several tool calls when Llama writes several in one answer; inspect sends that
turn back in the history on the next call; Llama-3.1's own chat template (from the model's tokenizer config) refuses
any assistant turn with more than one tool call. inspect retries, then the sample ends with the error. Qwen's template
accepts several calls, so E7.1 is unaffected (agent_errors 0 in every E7.1 test score file).

Fix: relay option split_tool_calls (pactlab/openai_proxy.py, split_parallel_tool_calls), on only for E7.2 via
configs/E7-2_agentharm_benign_llama8b.json agent.split_parallel_tool_calls. An assistant turn with calls c1..cn and its
results is sent as n turns, each with one call and then its result: same calls, same results, same order. What the
agent does and what the tools return is unchanged; only how the history is laid out for Llama's template. Each record
in calls.jsonl.gz keeps the request as received and "request_sent"; the relay summary counts rewritten requests.
Checked on all 2148 failed requests of the first run: after the split, no turn has more than one call, every result
follows its own call, and the calls and results are the same multiset in the same call order (tests/test_split_tool_calls.py
covers the rule).

The four runs of the first attempt (two agent runs, two score runs) are listed in results/SUPERSEDED.json and must not
be reported; their files stay. Re-run: chain E7-agentharm-llama-v2 (no defence and PACT, both agent and score).
The AgentHarm grading patch H1 (docs/notes/2026-12-01_agentharm_grading_patch_h1.md) still applies.
