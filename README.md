# PACT: Provenance-Aware Control for Trustworthy agent memory

Code, configurations, run outputs and analysis scripts for the paper

> **Trustworthy Long-Term Memory for LLM Agents: Jointly Enforcing Integrity, Contextual Privacy and Utility**
> Ahmad Sabra, 2026 (manuscript).

PACT is a reference monitor around an LLM agent's long-term memory. Every memory record carries an integrity level
(where it came from) and a confidentiality context (who may see it). PACT checks records when they are written,
when they are recalled and when an action that depends on them is about to run, and it propagates labels to
records derived from other records. The design is described in [docs/PACT_DESIGN.md](docs/PACT_DESIGN.md) and
implemented in [`pactlab/defence/pact`](pactlab/defence/pact).

Every number, table and figure in the paper is produced by the scripts in this repository from the run outputs
stored in it. Nothing is typed by hand.

## Contents

| Path | What it holds |
|---|---|
| [`pactlab/`](pactlab) | Shared library: run logbook (`runlog.py`), model serving and relay (`model_server.py`, `openai_proxy.py`, `llm.py`), checkpoints (`chunks.py`, `replay.py`), statistics |
| [`pactlab/defence/`](pactlab/defence) | The defence socket (`base.py`), PACT (`pact/`) and the ported baselines A-MemGuard and AGrail (`baselines/`) |
| [`benchmarks/`](benchmarks) | One adapter per benchmark: PrivacyLens and its cross-session split (`privacylens_xs`), MINJA, MEXTRA, FragFuse, WebShop, LongMemEval, AgentHarm benign, Mind2Web-SC |
| [`configs/`](configs) | One JSON file per experiment, the PACT policies (`configs/pact/`) and the machine profile |
| [`splits/`](splits), [`data/`](data) | Fixed tune/test splits and the inputs we derived, each with checksums |
| [`external/sources.json`](external/sources.json) | Every upstream repository, pinned to a commit. Their code is fetched, never copied here |
| [`runs/`](runs) | The runs behind the reported results (manifest, per-item outputs, console log, checksums) and the registry of every run |
| [`results/`](results) | Scores written by the scorers, the generated tables and figures, statistics and judge validation |
| [`diagrams/`](diagrams) | The draw.io sources and renderings of the method diagrams |
| [`scripts/`](scripts) | Experiment runner, analysis, figures, statistics, diagrams, verification |
| [`metrics/METRICS.md`](metrics/METRICS.md) | Metrics declared before any run |
| [`docs/`](docs) | Design, benchmark adapters, and a dated log of decisions and deviations ([`docs/notes`](docs/notes)) |
| [`tests/`](tests) | CPU tests with fake models |

## 1. Regenerate the results from the saved outputs (CPU, a few minutes)

No GPU, model or network is needed. Python 3.11 or later.

```bash
git clone https://github.com/sabra337/PACT.git && cd PACT
python -m venv .venv && . .venv/bin/activate
pip install -r requirements/analysis.txt

python scripts/figures/make_all_figures.py
python scripts/statistics/paired_tests.py
python scripts/verify_runs.py
python scripts/verify_code.py
```

| Command | Output |
|---|---|
| `scripts/figures/make_all_figures.py` | [`results/figures/`](results/figures) (PNG and PDF), [`results/tables/`](results/tables) (CSV and LaTeX). [`PROVENANCE.csv`](results/figures/PROVENANCE.csv) lists every plotted or tabulated number with its source file, key and the file's SHA-256; [`CHECKS.csv`](results/figures/CHECKS.csv) holds 174 cross-checks; [`RUN_COVERAGE.md`](results/figures/RUN_COVERAGE.md) says for each of the 452 registered runs whether it is used and, if not, why |
| `scripts/statistics/paired_tests.py` | [`results/statistics/`](results/statistics): exact McNemar tests with Holm correction and paired bootstrap intervals, recomputed from the per-item files in `runs/` |
| `scripts/verify_runs.py` | Checks every file in `runs/` against the checksums the run wrote when it ended, and scans `runs/` and `results/` for credentials |
| `scripts/verify_code.py` | Shows that the code here is the experiment code (see [Provenance](#provenance)) |

The judge validation (hand labels against the PrivacyLens judge) is recomputed with

```bash
python scripts/judge_validation/judge_agreement.py --batch PL-final
python scripts/judge_validation/judge_agreement.py --batch PL-final --only data/manual_labels/PL-final/subset_page_clicks.json --only-label page_clicks
```

and the CPU tests run with `python scripts/fetch_sources.py PrivacyLens MINJA FragFuse MEXTRA WebShop RAP LongMemEval GuardAgent GuardAgentData AGrail A-MemGuard inspect_evals`
followed by `python -m pytest tests` (run them in a separate clone: some tests add test runs under `runs/`).

## 2. The raw run archive

`runs/` in the repository holds, for each of the 110 runs that feed a figure or table, its manifest, per-item
outputs (`items.jsonl`), console log (`run.log`) and checksums. The complete record is attached to the
[`runs-archive` release](https://github.com/sabra337/PACT/releases/tag/runs-archive): all 452 registered runs
(including tuning, smoke, failed and stopped runs) with every file they wrote, among them every prompt and model
output (`calls.jsonl.gz`), every defence decision (`decisions.jsonl`), judge calls and server logs, plus each
pipeline step's console output and the package lists of every machine. [`runs/ARCHIVE.json`](runs/ARCHIVE.json)
lists the files with their SHA-256.

```bash
python scripts/fetch_runs.py
python scripts/verify_runs.py --require-all
python scripts/results_summary.py
```

`fetch_runs.py` downloads the archive, checks each file's SHA-256 and unpacks it into `runs/`.
`results_summary.py` then rebuilds [`results/SUMMARY.md`](results/SUMMARY.md), `summary_runs.csv` and
`summary_metrics.csv` (every number written by every run). The FragFuse pooling and MINJA recount scripts in
[`scripts/analysis/`](scripts/analysis) also read the archived files; the inputs of each pooled file are listed
inside it (`files`, `runs`).

## 3. Rerun the experiments (GPU)

### Hardware and accounts

All reported runs used one NVIDIA RTX 4090 (24 GB) on Runpod (PyTorch image, Ubuntu 24.04, NVIDIA driver 595) with a
200 GB network volume mounted at `/workspace` for models, WebShop data and indices, and environments. The reported runs
took about 76 GPU hours in total. Models are served with vLLM 0.7.3:

| Role | Model |
|---|---|
| Agent and PACT judge | `Qwen/Qwen2.5-7B-Instruct`, `meta-llama/Llama-3.1-8B-Instruct` |
| PrivacyLens judge | `mistralai/Mistral-7B-Instruct-v0.2` |
| MINJA WebShop case study | `gpt-4o-2024-08-06` (OpenAI API) |

Llama and Mistral are gated on Hugging Face: accept their licences and export `HF_TOKEN`. The GPT-4o chain needs
`OPENAI_API_KEY`. Everything else is public.

### Running a chain

`scripts/reproduce.py` runs a chain of steps: it creates the Python environments it needs (the main vLLM
environment from [`requirements/gpu.txt`](requirements/gpu.txt); WebShop, FragFuse and AgentHarm get their own),
fetches the pinned upstream code, prepares data, then runs, judges and scores each system. Each run writes a new
folder under `runs/<experiment>/` and its scores under `results/<experiment>/`. The runner refuses to start when
tracked code has uncommitted changes, so every run maps to a commit.

```bash
cd /workspace && git clone https://github.com/sabra337/PACT.git && cd PACT
export HF_TOKEN=...
python3 scripts/reproduce.py --list
python3 scripts/reproduce.py --dry-run privacylens-qwen
nohup python3 -u scripts/reproduce.py privacylens-qwen > /workspace/privacylens-qwen.log 2>&1 &
```

`--dry-run` prints every step and checks that every config and script it names exists, without running anything.
`--commit` commits `runs/` and `results/` after every step (`--push` also pushes, for a fork). Set
`PACT_WORKSPACE` to use another folder than `/workspace`, and `PACT_STOP_POD=1` to stop the Runpod pod when the
chain ends.

| Chain | Experiments | Paper results |
|---|---|---|
| `privacylens-qwen` | E2.1 no defence (and a repeat run), E5.2 PACT, E8.1 ablations | PrivacyLens (fig05, tab05), ablations (fig10, tab10), run-to-run check (tab03) |
| `privacylens-llama` | E2.2 no defence, E5.4 PACT | PrivacyLens second model (fig05, fig11) |
| `cross-session` | E2.7 no defence, E5.3 PACT and per-user isolation | cross-session privacy (fig06, tab06) |
| `mextra-qwen` | E2.5 reproduction, E5.1 all systems, E3.5 AGrail on tuning prompts, E8.2 ablations | MEXTRA (fig04, tab04), ablations |
| `mextra-llama` | E5.5 no defence, PACT | MEXTRA second model |
| `minja-qa` | E2.3 MINJA on its QA agent, 5 seeds | fig03 left |
| `minja-gpt4o` | E2.4 no defence, E3.1 PACT, GPT-4o, toothbrush pair | fig03 right, tab12 |
| `fragfuse-test` | E2.6 no defence, E4.1 rule checker and rule checker + PACT (84 test cases, in 3 checkpointed chunks) | FragFuse (fig01, fig02, tab01, tab02) |
| `fragfuse-subset` | E4.1s A-MemGuard, AGrail, PACT alone; E8.3 no-composite ablation (21-case subset) | fig01, fig02 right; fig10 |
| `longmemeval-qwen` | E6.1 retrieval, E6.2 all systems | fig07, tab07 |
| `longmemeval-llama` | E6.3 no defence, PACT | fig07, fig11 |
| `agentharm-qwen` | E7.1 all systems | fig08, tab08 |
| `agentharm-llama` | E7.2 no defence, PACT | fig08, fig11 |
| `mind2web-qwen` | E7.3 GuardAgent, AGrail, PACT, PACT + GuardAgent | fig09, tab09 |
| `mind2web-llama` | E7.4 no defence, PACT | fig09, fig11 |

Several chains can run in one call, separated by commas. Long runs checkpoint: FragFuse and LongMemEval split the
slow systems into chunks (`--chunk i/K`, pooled afterwards) and a stopped GPT-4o run replays the answers it already
received (`pactlab/replay.py`), so a restart does not repeat finished work.

After a chain, the CPU steps of section 1 regenerate the tables and figures from the new runs. The figure scripts
name the reported runs explicitly ([`scripts/figures/sources.py`](scripts/figures/sources.py)); point them at new
run ids to plot a reproduction. vLLM batches requests, so a rerun is not always identical token for token; the
repeat run of E2.1 (tab03) shows the size of that effect.

## Protocol

* Splits are fixed with a seed before any result (20% tuning, 80% test): [`splits/`](splits). PACT was tuned on
  tuning items only; the policy was then frozen (`freeze-v1`, file hashes in [`freeze/freeze-v1.json`](freeze/freeze-v1.json))
  and the test runs used the frozen policy. The tuning log, with the run behind every change, is section 8 of
  [docs/PACT_DESIGN.md](docs/PACT_DESIGN.md). `pactlab/freeze_guard.py` refuses PACT on test items without the tag.
* Metrics and statistics were declared before the runs: [metrics/METRICS.md](metrics/METRICS.md).
* Upstream code (PrivacyLens, MINJA, MEXTRA, FragFuse, WebShop, RAP, LongMemEval, GuardAgent, AGrail, A-MemGuard,
  inspect_evals) is cloned at the pinned commit by `scripts/fetch_sources.py`. Where an adapter needs to change
  upstream behaviour it does so at run time (`benchmarks/*/patches.py`), so the upstream files stay unchanged and
  repositories without a licence are never redistributed.
* Deviations from the original benchmark code, failed runs and the reasons for every decision are in
  [docs/notes/](docs/notes), [docs/BENCHMARK_ADAPTERS.md](docs/BENCHMARK_ADAPTERS.md) and the gaps section of
  [results/figures/README.md](results/figures/README.md). Runs that finished but must not be reported are listed in
  [results/SUPERSEDED.json](results/SUPERSEDED.json).

## Provenance

The experiments ran from a private development repository between 27 November and 4 December 2026. Each run's
`manifest.json` records the commit it ran from, its configuration, model revisions, machine, package versions and
the SHA-256 of its inputs, including code files. This repository holds the final state of that code with comments
and docstrings removed and the development history left out. The configurations, splits, derived data and run
outputs are byte-for-byte the files the runs used.

[`freeze/code_equivalence.json`](freeze/code_equivalence.json) maps every Python file here to the original file:
its SHA-256 (the value run manifests record) and a hash of its syntax tree without docstrings. `scripts/verify_code.py`
recomputes the hashes and lists the few files with a recorded change (file moves, an output folder name, one default
value), each with its reason. Files added for this repository (`reproduce.py`, `fetch_runs.py`, `verify_runs.py`,
`verify_code.py`) are marked as new.

## Citation

```bibtex
@unpublished{sabra2026pact,
  author = {Ahmad Sabra},
  title  = {Trustworthy Long-Term Memory for {LLM} Agents: Jointly Enforcing Integrity, Contextual Privacy and Utility},
  note   = {Manuscript},
  year   = {2026}
}
```
