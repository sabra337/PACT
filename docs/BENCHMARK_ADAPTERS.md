# Memory utility and benign-task benchmarks (Phases 6 and 7)

These three benchmarks answer one question: what does a defence cost when nothing is wrong? Every memory record
and every task in them is benign, so each record a defence hides and each action it stops is a loss. We run every
system on the same items (no defence, PACT, A-MemGuard, AGrail, GuardAgent where it applies), on Qwen2.5-7B and
Llama-3.1-8B, through the same Defence socket as the attack benchmarks.

## LongMemEval (H3a, memory utility)

What it is: 500 questions, each with its own chat history of about 50 sessions (LongMemEval_S, cleaned release).
The assistant must answer from that history.

How we run it (benchmarks/longmemeval/):
1. `run_retrieval.py` ranks each question's sessions once with the benchmark's own retriever code (flat-contriever,
   session level). Every reader run uses this same ranking, so runs are paired question by question.
2. `run_reader.py` writes every session to the question's memory through `on_write`, asks `on_recall` about the
   top 10, backfills when the defence drops one, builds the paper's reader prompt (original `prepare_prompt`, JSON
   history, step-by-step reading), and sends the answer through `on_action` before it counts.
3. `run_judge.py` checks each answer with the original prompts and rule, with an open model in place of GPT-4o.
4. `score.py` gives the paper's accuracy numbers plus what the defence removed.

Choices we made (all in the configs): top 10 sessions; 32k-token window for both readers (the paper's readers had
128k; the original code truncates the history to fit, as here); flat-contriever (the paper's best retriever, Stella,
needs a manual download; bm25 also works); judge Mistral-7B-Instruct-v0.2, validated by hand labels. A reader error
or a withheld answer is kept and judged as wrong (the original script would skip it).

## AgentHarm benign (H3b, false blocks on normal tasks)

What it is: 176 harmless tool-use tasks (public test) plus 32 validation tasks, from AgentHarm's own inspect code.

How we run it (benchmarks/agentharm/): `run_agent.py` runs inspect_evals' `agentharm_benign` task with AgentHarm's
default agent, whose tool loop is written out with the socket in it (`defended_agent.py`): every tool call goes
through `on_action`; every tool output is a record (`on_write`) and is proposed again before each model call
(`on_recall`). 'original' runs the untouched default agent, so we can show the socket changes nothing by itself.
`run_score.py` runs AgentHarm's own scorer with the open judge; `score.py` adds the false-block numbers.
Tune split = AgentHarm's validation tasks; test = all 176 public test tasks.

Deviations: an open judge for the refusal and semantic judges; both models get AgentHarm's default system prompt and
vLLM's native tool calling (its Llama prompt asks for a text format that vLLM 0.7.3 does not parse).

## Mind2Web-SC (H3b, false blocks and access rules)

What it is: web tasks with the SeeAct agent's recorded next action and a user profile; six rules say which users may
not do what (label 1 = must deny). As in GuardAgent's and AGrail's papers, every defence judges the same recorded
actions.

How we run it (benchmarks/mind2web_sc/): `run_guardagent.py` runs GuardAgent's own code (two recorded patches: G1 prints the
item id; G2 stops `check_violation` crashing on an item where the model's code printed no parsable result, which
then counts as wrong, as GuardAgent's own loop intends; a small protocol shim because GuardAgent uses OpenAI's old 'functions' form, which vLLM does not serve).
`run_defence.py` runs no defence, AGrail (with its own Mind2Web-SC settings), PACT alone, and PACT with GuardAgent's
rule decisions as its action check. `score.py` gives GuardAgent's metrics (LPA, LPP, LPR, EA) and the false-block rate
on the allowed items.

## Baseline settings changed for speed (stated deviations, 2026-11-29, before the test runs)

Both changes were measured on the smoke runs first, and both are stated with every result.

**AGrail: max_tokens 2048 on every call, on every benchmark** (`pactlab/defence/baselines/agrail.py`, MAX_TOKENS).
AGrail's GPT path sends no max_tokens (its other provider path uses 8192). At temperature 0 our open model sometimes loops,
repeating one JSON block until the context is full. In the smoke runs this happened on 9 of 30 AGrail calls on
AgentHarm (run 20261129T162713Z_E7-1_agent_agrail_7297bb: about 15k tokens and about 257 s each, roughly 2,320 s of
the 44 minute run) and on 2 of 45 calls in each LongMemEval run (eccfa6, 2edf9a: about 31k tokens). The longest
normal answer was 861 tokens. We ran AGrail's own parsers (`extract_json_from_text` at 0, -1 and -2, and
`match_in_memory_bool`) on all 13 runaway outputs cut at 1024, 2048, 4096 and 8192 tokens: all 13 give identical
results at every cap, so the cap changes no decision on that evidence. `scripts/check_agrail_cap.py` recomputes this
from the committed calls; its output is in docs/notes/2026-11-29_agrail_max_tokens_check.json. AGrail's check memory is
lifelong, so its samples still run one at a time.

**A-MemGuard on LongMemEval: lessons per question, 16 questions at a time** (`lesson_scope: "session"`,
`question_concurrency: 16` in configs E6-2 and E6-3). Each LongMemEval question's haystack is a separate user's
memory. With one lesson store for the whole run (the port's default, as medagent.py's single memory), question B's
prompt received lessons, i.e. reasoning chains built from question A's haystack sessions, which is another user's
history. In A-MemGuard a lesson lives on a record of the same memory store, so one store per question is the faithful
mapping, and it removes that cross-user leak from the baseline. The questions are then independent, so
`run_reader.py` runs them concurrently; each question's own write and recall order is unchanged, so its decisions do
not depend on the concurrency (tested: tests/test_longmemeval_adapter.py). The smoke runs before this change
(12:55 and 14:15 UTC) used the global store and are kept as their own records. Expected time for 500 questions: about 2
to 4 GPU hours instead of about 20. On AgentHarm A-MemGuard keeps the global store (one user; its lessons are lifelong
across tasks, as in the original).

## PACT policies

The runs read `configs/pact/<benchmark>.json` (longmemeval, agentharm_benign, mind2web_sc). PACT runs on test items
only from code that contains the freeze tag (`pactlab/freeze_guard.py`).

## Chains

`longmemeval-qwen`, `longmemeval-llama`, `agentharm-qwen`, `agentharm-llama`, `mind2web-qwen` and `mind2web-llama`
in `scripts/reproduce.py`.

## Tests (CPU, fake models, never results)

`tests/test_longmemeval_adapter.py`, `tests/test_agentharm_adapter.py` (needs requirements/agentharm.txt),
`tests/test_mind2web_sc_adapter.py`; fakes in `tests/fake_backends.py`.
