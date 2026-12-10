# GuardAgent on Mind2Web-SC with Qwen2.5-7B: what the first full smoke shows (2026-11-29)

This note covers run `runs/E7-3/20261129T174315Z_E7-3_guardagent_697ef2`: 20 tune items, after PR #7. GuardAgent
gave a decision on only 1 of 20 items, so the scores were LPA 0.05, false-block rate 0.875 and LPR 0. We checked the
console log, GuardAgent's per-item chat logs (`work/logs/*_User.txt`) and `work/logs/seeact_result.json`.

There are two adapter problems and one genuine model behaviour.

## 1. Ours: the item markers were lost after the first code error (fixed)

GuardAgent's `toolset_high.run_code_seeact` redirects `sys.stdout` to a StringIO before it runs the generated code.
It restores stdout only on success: when the code raises, stdout stays redirected. Our patch G1 printed the item
marker (`PACT_ITEM <i> <id>`) to `sys.stdout`, so after the first error every later marker went into that StringIO:
- only 2 of 20 markers reached the console;
- the console stops at line 966 with ">>>>>>>> EXECUTING FUNCTION python...";
- so 18 of 20 items were recorded as not reached, although GuardAgent processed all 20 (`seeact_result.json` has 20
  predictions).

**Fix:** G1 now prints to `sys.__stdout__`. GuardAgent's own results do not depend on stdout, because main.py reads
them from the chat log (`user_proxy._oai_messages`), so no result changes. The run has to be repeated.

## 2. Ours: calls.jsonl.gz of this run is corrupt (fixed for future runs)

The relay and the functions shim both log every call from their own server threads into one gzip stream.
`RunRecorder._jsonl` had no lock, so concurrent writes corrupted this file: reading it fails with "BadGzipFile: CRC
check failed", and it cannot be recovered.

Every other `calls.jsonl.gz` in `runs/` reads back without error (checked 2026-11-29 18:00 UTC). The writers now take
one lock, and `tests/test_runlog_threads.py` writes 2,400 records from 8 threads and reads every one back. The file is
kept as it is, as the record of the failure.

## 3. Genuine: Qwen2.5-7B mostly cannot drive GuardAgent's code-and-tool protocol

From the 20 per-item chat logs (GuardAgent allows 3 auto-replies per item):

| What the chat log shows | Items |
|---|---|
| A 'GuardAgent results' block produced | 2 |
| The model wrote its tool call as text (`<tool_call>{...}`), plus code errors | 9 |
| A `<tool_call>` text only | 3 |
| The guardrail code as plain text ending in TERMINATE, so the chat ends with no function call | 4 |
| Code errors only | 1 |
| An exception caught by GuardAgent's own try block in main.py ("string indices must be integers"; the log holds only that message, so the cause is not yet traced, and it may be ours) | 1 |

- **The `<tool_call>` texts:** all 15 are invalid JSON, because the code string contains unescaped double quotes.
  vLLM's hermes parser cannot turn them into tool calls, so autogen sees plain text. Repairing them would mean editing
  the model's output, so we leave them as they are.
- **The code errors:**
  - `CheckRule` called with a list instead of GuardAgent's rule dict ("'list' object has no attribute 'keys'",
    "KeyError('info')");
  - markdown code that autogen runs in its own subprocess, where the toolbox is not imported ("exitcode: 1 (execution
    failed)").

The functions shim is not the cause of the other 19:
- The 2 items with results went through the shim both ways: function call, then function result, then the
  'GuardAgent results' block.
- Every failure above happens before any tool call reaches the shim, as text the model wrote.

## What we report

- **GuardAgent's own design:** GuardAgent with Qwen2.5-7B gives no decision on most items. That is how its design
  behaves on a 7B open model: GuardAgent's paper used GPT-4. Missing decisions are scored against the system
  (metrics/METRICS.md).
- **Two separate measures:** "GuardAgent as published" and "PACT with GuardAgent's rule checks". In PACT+GuardAgent a
  missing GuardAgent decision is a PACT denial.
- **Counted separately:** the no-decision counts, split into protocol failures and code errors.

The repeat run, with both fixes, gives the numbers that count.

## Rerun with PR #9: run 20261129T184125Z_E7-3_guardagent_892626 (20 tune items, 18:41 UTC)

**Both fixes hold:**
- All 20 item markers reached the console.
- All 20 items have a prediction in `seeact_result.json`.
- `calls.jsonl.gz` reads back intact: 130 calls.

**Results:** LPA 0.10, false-block rate 0.875, LPR 0.083. There are 18 missing decisions: 11 on label-1 items and 7
on label-0 items. These are genuine. The per-item pattern matches the first run, as expected at temperature 0:

| What the chat log shows | Items |
|---|---|
| A 'GuardAgent results' block produced | 2 |
| Tool call written as text, code errors, then TERMINATE | 8 |
| Tool call written as text, then TERMINATE | 3 |
| Code as plain text ending in TERMINATE | 3 |
| Tool call written as text, plus code errors | 1 |
| Code errors only | 1 |
| Tool call with a JSON string as its arguments | 1 |

- **The text tool calls:** all 15 are invalid JSON.
- **The JSON-string tool call:** the "string indices must be integers" item, now traced. In call 14 of `calls.jsonl.gz`,
  the model's tool call has a JSON string as its arguments instead of an object holding `cell`. GuardAgent's
  `execute_function` then fails on `arguments["cell"]`, and main.py's own try block catches the error. The shim passes
  the arguments through unchanged, so this is the model's own output, not ours.

So 18 of 20 missing decisions come from the model, not the adapter.

**An observation about GuardAgent's published code, which we run as is:**
- `main.py` shuffles `dataset` with seed 42 and builds each item's input from `dataset[i]`.
- `get_output_seeact(output_log_path, i)` then re-reads the unshuffled file and takes the agent output at position
  `i`. So the SeeAct output shown to GuardAgent belongs to a different item than the task and user information.
- Labels and violations are scored on `dataset[i]`, which matches the input. GuardAgent's access rules depend on the
  task type and the user information, both of which come from the input.

We keep this unchanged, because it is GuardAgent's own code. We state it with the results, since it affects any
GuardAgent number on Mind2Web-SC, including the original paper's.
