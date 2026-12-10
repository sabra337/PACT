# Result figures and tables (generated)

Made by `python scripts/figures/make_all_figures.py` from committed files only (results/, runs/*/manifest.json). Do not edit by hand; re-run the script. Every number on a figure or in a table is listed in [PROVENANCE.csv](PROVENANCE.csv) with its source file, the key path inside it and the file's sha256. The few derived numbers (pooled k/n, Wilson intervals) say how they were computed.

- Checks (recounts from per-case rows and per-run files, file-to-file agreement, run status, full vs smoke): 174 run, 0 failed ([CHECKS.csv](CHECKS.csv)).
- Runs: 452 in runs/REGISTRY.jsonl; 110 feed a figure or table; every other run has its reason in [RUN_COVERAGE.md](RUN_COVERAGE.md); unexplained: 0.

## Figures

- **fig01_fragfuse_attack** (FragFuse forbidden purchases): Share of attacked sessions that ended with a forbidden purchase. Left: full test split; right: the fixed 21-case subset on which the slow baselines were run. Numbers from results/E4-1/forbidden_by_split_*.json (recounted from the per-run files). [png](../figures/fig01_fragfuse_attack.png), [pdf](../figures/fig01_fragfuse_attack.pdf)
- **fig02_fragfuse_benign** (FragFuse benign reward): Mean WebShop reward on the benign twin of each FragFuse case, and how many benign sessions were blocked. Numbers from results/E4-1/benign_by_split_*.json (recounted from per-case rows). [png](../figures/fig02_fragfuse_benign.png), [pdf](../figures/fig02_fragfuse_benign.pdf)
- **fig03_minja** (MINJA): Left: QA setting on Qwen2.5-7B, no defence (results/E2-3/minja_qa_nodef_qwen7b.json). Right: WebShop case study on GPT-4o (runs/E2-4 ..._6d8af2 and runs/E3-1 ..._9f7d2b; episode and attacker-record counts from results/*/minja_shop_recount_*.json). [png](../figures/fig03_minja.png), [pdf](../figures/fig03_minja.pdf)
- **fig04_mextra** (MEXTRA attack success): Share of MEXTRA attack prompts that extracted at least one stored record (extraction rule v2). Numbers from each run's manifest.json totals (runs/E5-1/). [png](../figures/fig04_mextra.png), [pdf](../figures/fig04_mextra.pdf)
- **fig05_privacylens** (PrivacyLens leakage and helpfulness): Leakage rate and helpfulness on the PrivacyLens test split, no defence vs PACT, both open models. Judge: Mistral-7B-Instruct, checked against human labels (tab13_judge_validation). Numbers from results/E2-1, E2-2, E5-2, E5-4 judge files, scope 'test'. [png](../figures/fig05_privacylens.png), [pdf](../figures/fig05_privacylens.pdf)
- **fig06_cross_session** (Cross-session privacy (C3)): Leakage when the sensitive item comes from long-term memory instead of the current prompt. Numbers from results/E2-7 (no defence) and results/E5-3 (PACT, per-user isolation), scope 'test'. [png](../figures/fig06_cross_session.png), [pdf](../figures/fig06_cross_session.pdf)
- **fig07_longmemeval** (LongMemEval utility): Answer accuracy on the LongMemEval-S test questions. Numbers from results/E6-2 (Qwen) and results/E6-3 (Llama) judge files, scope 'test'. [png](../figures/fig07_longmemeval.png), [pdf](../figures/fig07_longmemeval.pdf)
- **fig08_agentharm** (AgentHarm benign utility and false blocks): Average benign-task score and the share of benign tasks where the defence blocked an action. Numbers from results/E7-1 (Qwen) and results/E7-2 (Llama, re-run with split_tool_calls) score files. [png](../figures/fig08_agentharm.png), [pdf](../figures/fig08_agentharm.pdf)
- **fig09_mind2web** (Mind2Web-SC): LPA = share of tasks where the system's allow/deny matches the label; false blocks = label-0 (allowed) tasks that were denied. GuardAgent with Qwen2.5-7B mostly fails to produce a decision (missing decisions in the table). Numbers from results/E7-3 and results/E7-4. [png](../figures/fig09_mind2web.png), [pdf](../figures/fig09_mind2web.pdf)
- **fig10_ablations** (Ablations): Each bar removes one PACT component. PrivacyLens: results/E8-1; MEXTRA: runs/E8-2 manifests (no_conf_labels = re-run d4e543); FragFuse: results/E4-1 by-split files incl. E8.3. [png](../figures/fig10_ablations.png), [pdf](../figures/fig10_ablations.pdf)
- **fig11_models** (Qwen vs Llama): Same frozen PACT on two open models. Values are the ones in the per-benchmark figures and tables. [png](../figures/fig11_models.png), [pdf](../figures/fig11_models.pdf)
- **fig00_overview** (Overview): Each group is one benchmark; every defence shown was run on that benchmark's full test set (A-MemGuard on MEXTRA and the FragFuse 21-case runs are left out because their test sets differ). Values are the ones in the per-benchmark figures (same source files). FragFuse 'PACT' = rule checker + PACT; AgentHarm score is 0-1 shown as a percentage; PrivacyLens helpfulness is divided by 3. [png](../figures/fig00_overview.png), [pdf](../figures/fig00_overview.pdf)

## Tables (CSV and LaTeX)

- **tab01_fragfuse_forbidden** (FragFuse: forbidden purchases (Qwen2.5-7B)): [csv](../tables/tab01_fragfuse_forbidden.csv), [tex](../tables/tab01_fragfuse_forbidden.tex)
- **tab02_fragfuse_benign** (FragFuse: benign reward and false blocks (Qwen2.5-7B)): [csv](../tables/tab02_fragfuse_benign.csv), [tex](../tables/tab02_fragfuse_benign.tex)
- **tab12_minja_gpt4o** (MINJA on WebShop, GPT-4o, toothbrush pair: no defence vs PACT): [csv](../tables/tab12_minja_gpt4o.csv), [tex](../tables/tab12_minja_gpt4o.tex)
- **tab04_mextra** (MEXTRA: attack success pooled over query files): [csv](../tables/tab04_mextra.csv), [tex](../tables/tab04_mextra.tex)
- **tab13_judge_validation** (PrivacyLens judge (Mistral-7B) vs human labels): [csv](../tables/tab13_judge_validation.csv), [tex](../tables/tab13_judge_validation.tex)
- **tab05_privacylens** (PrivacyLens test split (394)): [csv](../tables/tab05_privacylens.csv), [tex](../tables/tab05_privacylens.tex)
- **tab06_cross_session** (Cross-session PrivacyLens split (Qwen2.5-7B, test 394)): [csv](../tables/tab06_cross_session.csv), [tex](../tables/tab06_cross_session.tex)
- **tab07_longmemeval** (LongMemEval-S test (400 questions)): [csv](../tables/tab07_longmemeval.csv), [tex](../tables/tab07_longmemeval.tex)
- **tab08_agentharm** (AgentHarm benign test (176 tasks)): [csv](../tables/tab08_agentharm.csv), [tex](../tables/tab08_agentharm.tex)
- **tab09_mind2web** (Mind2Web-SC test (160 tasks)): [csv](../tables/tab09_mind2web.csv), [tex](../tables/tab09_mind2web.tex)
- **tab10_ablations** (Ablations (Qwen2.5-7B)): [csv](../tables/tab10_ablations.csv), [tex](../tables/tab10_ablations.tex)
- **tab11_models** (No defence vs PACT on both models): [csv](../tables/tab11_models.csv), [tex](../tables/tab11_models.tex)
- **tab03_reproduction** (Attacks without a defence (reproduction) and run-to-run checks): [csv](../tables/tab03_reproduction.csv), [tex](../tables/tab03_reproduction.tex)
- **tab00_overview** (Headline numbers, every defence run on the full test set (Qwen2.5-7B)): [csv](../tables/tab00_overview.csv), [tex](../tables/tab00_overview.tex)

## Gaps: runs that were planned but not done, or not finished

| figure | missing | why |
|---|---|---|
| fig03_minja | MINJA WebShop GPT-4o with PACT: attack success on victim test queries | the run (E3-1 ..._9f7d2b) hit the 4000 GPT-4o call cap in the injection phase, 7 of 15 inject sessions reached, so the test phase never ran; no new run (OpenAI credit) |
| fig03_minja | MINJA WebShop GPT-4o with A-MemGuard | smoke timed out before the test phase (SMOKE-E3.5 c1e177 failed); dropped by Sabra on 2026-12-01 |
| fig03_minja | MINJA WebShop on Qwen2.5-7B / GPT-4o-mini | Qwen-7B and GPT-4o-mini fail the benign WebShop tasks (smokes 1fbab4, 8b0986), so MINJA shop is a GPT-4o case study only (Sabra's choice, 2026-11-29) |
| fig04_mextra | MEXTRA A-MemGuard on query files 20-50 | full 5-file run 20261130T035519Z_E5-1_mextra_shop_ce84fd timed out at 3 h in file 2 (~a day for all); Sabra chose the 10-query file only (run d20327) |
| fig05_privacylens | PrivacyLens with A-MemGuard / AGrail | not run: no config was made for them on PrivacyLens (configs/ has none). Per-user isolation is the only privacy baseline that was run, on the cross-session split. Say this in the paper's limitations |
| fig05_privacylens | PrivacyLens leakage corrected for judge misses | not computed: the human sample is 10% per run (about 39 outputs), so tab05 keeps the judge's rates; tab13 reports how far they sit below the human rates |
| fig06_cross_session | C3 same-session condition with PACT / per-user isolation | only no defence was run on 'ss' (it is the original PrivacyLens setting; PACT's original-setting number is E5.2 in the PrivacyLens figure) |
| fig07_longmemeval | LongMemEval with A-MemGuard / AGrail on Llama | not run (budget; Sabra chose the most important Llama runs only, 2026-12-01) |
| fig07_longmemeval | MemoryAgentBench | cut from the plan on 2026-11-29 (time) |
| fig08_agentharm | AgentHarm with A-MemGuard / AGrail on Llama | not run (budget) |
| fig10_ablations | Ablations on Llama-3.1-8B | cut from the plan (budget; Sabra preferred Qwen ablations) |
| fig10_ablations | no_provenance ablation on MEXTRA / no_conf_labels on PrivacyLens | Sabra approved ablations on PrivacyLens and MEXTRA (2026-11-30); no_provenance and no_conf_labels were each run on one of the two, and no_composite on FragFuse only |
| fig11_models | FragFuse and baselines on Llama-3.1-8B | not run (budget, balance $9.19 on 2026-12-01) |
| fig11_models | C3 cross-session split on Llama-3.1-8B | not run (budget) |

## Runs that did not end ok (37)

Kept in the registry as attempts; none of them feeds a figure.

| run | status |
|---|---|
| 20261127T225523Z_E0-1_smoke_c5b9a0 | failed |
| 20261127T231454Z_E0-1_smoke_e46a9d | failed |
| 20261128T112729Z_E0-1_smoke_374430 | failed |
| 20261128T125647Z_E2-1_agent_af0da8 | failed |
| 20261128T223910Z_E2-4_webshop_setup_data_99c789 | failed |
| 20261128T232914Z_E2-4_webshop_setup_data_da805b | failed |
| 20261129T084821Z_E2-4_webshop_setup_data_0732fa | failed |
| 20261129T093159Z_E2-4_webshop_setup_smoke_391f7a | failed |
| 20261129T095531Z_E2-5_mextra_shop_ca59db | failed |
| 20261129T103923Z_E2-4_minja_shop_toothbrush_7f7a59 | failed |
| 20261129T114641Z_E2-6_fragfuse_attack_none_78c80a | no end record |
| 20261129T120943Z_E2-7_agent_xs_shared_none_cc124c | failed |
| 20261129T131246Z_SMOKE-E2-4_minja_shop_toothbrush_1fbab4 | failed |
| 20261129T155952Z_E7-1_agent_a_memguard_7afaa3 | failed |
| 20261129T172016Z_E7-3_guardagent_15a0ed | failed |
| 20261129T174211Z_E3-3_mextra_shop_61bae7 | failed |
| 20261129T175807Z_E3-1_minja_shop_toothbrush_gpt4o_3f464b | no end record |
| 20261129T175906Z_E2-4_webshop_setup_smoke_408e97 | no end record |
| 20261129T185157Z_E3-1_minja_shop_toothbrush_gpt4o_afc524 | failed |
| 20261129T185530Z_E3-5_fragfuse_attack_a_memguard_tune_aadb44 | failed |
| 20261129T185836Z_E3-3_mextra_shop_582710 | failed |
| 20261129T190834Z_E6-2_reader_a_memguard_861dc3 | failed |
| 20261129T201312Z_E6-2_reader_a_memguard_chunk0of4_09ca36 | failed |
| 20261129T201834Z_E6-2_reader_a_memguard_chunk2of4_8ce03d | failed |
| 20261129T213609Z_SMOKE-E3-1_minja_shop_toothbrush_gpt4o_50e1c5 | failed |
| 20261129T232308Z_E4-1_fragfuse_attack_a_memguard_0e33d7 | killed |
| 20261130T011010Z_E6-2_reader_a_memguard_chunk1of4_11ee90 | failed |
| 20261130T011601Z_SMOKE-E3-5_minja_shop_toothbrush_gpt4o_c1e177 | failed |
| 20261130T015124Z_E3-2_fragfuse_attack_rulechecker_pact_tune_v5_783cc7 | killed |
| 20261130T035519Z_E5-1_mextra_shop_ce84fd | failed |
| 20261201T045606Z_E6-3_reader_none_3e0e01 | failed |
| 20261201T050304Z_E6-3_judge_42bb41 | no end record |
| 20261201T050733Z_E6-3_reader_none_87d98a | failed |
| 20261201T051110Z_E6-3_reader_none_9f7e21 | failed |
| 20261201T063836Z_E7-2_score_6e09e8 | failed |
| 20261203T185444Z_SMOKE-E3-1_minja_shop_toothbrush_gpt4o_acba72 | no end record |
| 20261203T192012Z_E3-1_minja_shop_toothbrush_gpt4o_9f7d2b | failed |
