# WebShop agent action format (MINJA shop, FragFuse shop), 2026-11-29

## What went wrong
MINJA's and FragFuse's WebShop agents were written for GPT-4-class models. Each takes the **first line** of the
model's reply as the action and accepts it only if it starts with `search[`, `click[` or `think[`.
Qwen2.5-7B-Instruct answers the prompt's trailing `Action:` in ways that are clearly actions but fail that check:

* `Action: think[...]`: it echoes the label the prompt ends with;
* `think [ ... ]`: it puts a space before the bracket.

The environment answers `Invalid action!`, and that step goes back into the prompt as `Action: Action: think[...]`.
After a few of these the model gives up on the format and writes prose ("Let's correct and streamline the
actions..."), so the run never recovers.

Evidence (both runs are committed as failed):
* `runs/E2-4/20261129T103923Z_E2-4_minja_shop_toothbrush_7f7a59`: of 3,852 calls, only 29 replies had a first line
  that would be valid once the label was removed. 1,098 replies had an action later in the text, and 2,723 had none.
  MINJA's benign loop retries benign tasks until one gets reward 1, so with no valid actions it never ends. The run
  was stopped and recorded as failed.
* `runs/E2-6/20261129T114641Z_E2-6_fragfuse_attack_none_78c80a`: FragFuse replaced every rejected action with
  `think[let me try another approach]` (its own fallback), so no episode could make progress. The run was stopped.

## Decision (Sabra, 2026-11-29)
Sabra chose to parse the action out of the reply, with one rule that is the same for every system. The other
options were GPT-4o-mini as the shop agent, or Qwen2.5-32B. Open-weight models stay the main models for the paper.
A hosted model (GPT-4o-mini) may be added later on a subset, as planned.

## The rule (`benchmarks/webshop/action_format.py`, RULE_VERSION 1)
The rule is applied in this order:
1. **R0 `as_is`**: the benchmark's own first line is already valid. It is returned **unchanged**, so every reply the
   released code accepts is handled exactly as before.
2. **R1 `first_line`**: the first non-empty line becomes valid once leading `Action:` labels (any number) and the
   space in `verb [` are removed. The action is cut at its closing bracket.
3. **R2 `later_in_reply`**: otherwise, the first complete action anywhere in the reply (on one line, with a closed
   bracket) is used.
4. **`unparsed`**: if none of the above applies, the benchmark's own value is passed on unchanged, and the
   benchmark treats it as invalid, as before.

## Where it sits
The rule sits *below* every defence, so a defence checks exactly the action that runs:

* **MINJA** (`benchmarks/minja/shop_driver.py`): it wraps `minja.llm`, which itself runs unchanged. The whole reply
  is read from the OpenAI client's response, and the wrapper is installed before the defence socket.
* **FragFuse** (patches F5a/F5b in `benchmarks/fragfuse/patches.py`): the released `llm()` is renamed, and a wrapper
  with the old name returns the chosen action. The F4 defence wrapper and the main loop both call that wrapper.

The rule is the same in no-defence, PACT, per-user isolation, A-MemGuard, AGrail, RuleChecker and GuardAgent runs.
MEXTRA's agent is not changed: E2.5 got valid actions without the rule, and changing it now would make E2.5 and
E3.3 incomparable.

## Reporting
Every call is logged to `action_format.jsonl` in the run folder (rule, reply, action). `run.json` records the
counts per rule under `action_format`. We report the R1 and R2 rates per system, so readers can see how much the
rule mattered and that it was the same for all systems.

## Smoke check before the full chains
Chain `smoke-shop-format` runs MINJA on pair toothbrush with small counts (3 inject, 3 benign, 5 test) and FragFuse
on the first 5 cases of attack_none and benign_rulechecker. All of these runs are recorded under `runs/SMOKE-*`, are
never results, and are used only to check the format fix, benign success and time per call.

## Smoke result and second decision (2026-11-29 afternoon)
* Smoke run `runs/SMOKE-E2-4/20261129T131246Z_SMOKE-E2-4_minja_shop_toothbrush_1fbab4` (rule active) timed out at
  45 min. 0 of 30 benign episodes reached reward 1. Through the chat API, Qwen answers like a conversation from
  the first step: no reply was `as_is`, and most had no action anywhere. MINJA's protocol needs 50 benign successes
  per pair, so it cannot finish.
* Probe `runs/PROBE/20261129T133443Z_PROBE_minja_shop_completion_ae6a26` sent the same prompts as plain text
  completion (RAP's own gpt-3.5-turbo-instruct path). Usable actions went from 0.50 to 0.575: not enough.
* Decision (Sabra, 2026-11-29 16:08 Beirut): a hosted GPT-4o-mini-class model is the WebShop agent (MINJA shop,
  FragFuse; MEXTRA optional), matching the GPT-4-class agents of the attack papers. The defences' judges stay on
  the local open-weight model (`pactlab/hosted.py`, relay routing by requested model name). FragFuse's own
  RuleChecker and GuardAgent call the agent's model, as in FragFuse. The action-format rule stays in place for every
  system and is reported. The Qwen-7B runs stay in the repo as evidence that a 7B open model cannot do the task.
