import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
WORKSPACE = Path(os.environ.get("PACT_WORKSPACE", "/workspace"))
MACHINE = os.environ.get("PACT_MACHINE", "runpod-4090")
os.environ["PACT_MACHINE"] = MACHINE
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ.setdefault("UV_PYTHON_INSTALL_DIR", str(WORKSPACE / "uv-python"))

MAIN_ENV = Path(os.environ.get("PACT_MAIN_ENV", "/tmp/pactenv"))
SHOP_ENV = WORKSPACE / "envs" / "shop"
FRAG_ENV = WORKSPACE / "envs" / "fragfuse"
AH_ENV = WORKSPACE / "envs" / "agentharm"
PY, SHOP_PY, FRAG_PY, AH_PY = (str(e / "bin" / "python") for e in (MAIN_ENV, SHOP_ENV, FRAG_ENV, AH_ENV))
SECRETS = ("HF_TOKEN", "GH_TOKEN", "HUGGING_FACE_HUB_TOKEN", "OPENAI_API_KEY", "RUNPOD_API_KEY")

OPTS = argparse.Namespace(dry_run=False, commit=False, push=False)
DRY_MISSING = []


def redact(text):
    for name in SECRETS:
        v = os.environ.get(name, "").strip()
        if len(v) >= 8:
            text = text.replace(v, f"[{name} redacted]")
    return text


def sh(cmd, lines=None):
    print(f"$ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
        if lines is not None:
            lines.append(line)
    return p.wait()


def sync(message):
    if not OPTS.commit or OPTS.dry_run:
        return
    subprocess.run(["git", "add", "runs", "results"], check=False)
    if subprocess.run(["git", "diff", "--cached", "--quiet"]).returncode == 0:
        return
    subprocess.run(["git", "commit", "-q", "-m", message], check=True)
    if OPTS.push:
        for _ in range(4):
            subprocess.run(["git", "pull", "-q", "--rebase", "--autostash"], check=False)
            if subprocess.run(["git", "push", "-q"]).returncode == 0:
                return
        print("push failed; results are committed locally", flush=True)


def save_step_log(label, cmd, lines, code):
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    slug = "".join(c if c.isalnum() else "-" for c in label).strip("-")[:80]
    path = ROOT / "runs" / "PIPELINE" / f"{stamp}_{MACHINE}_{slug}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    head = f"label: {label}\nmachine: {MACHINE}\ncommit: {commit}\ncommand: {cmd}\nexit_code: {code}\n---\n"
    path.write_text(redact(head + "".join(lines)))


def step(label, cmd):
    if OPTS.dry_run:
        print(f"STEP  {label}\n      {cmd}")
        for path in re.findall(r"(?:configs|benchmarks|scripts)/[\w./-]+\.(?:json|py)", cmd):
            if not (ROOT / path).exists():
                DRY_MISSING.append(path)
        return f"runs/DRY/{re.sub(r'[^A-Za-z0-9]+', '-', label)}"
    print(f"\n===== {label} =====", flush=True)
    lines = []
    code = sh(cmd, lines)
    save_step_log(label, cmd, lines, code)
    sync(f"{label}: {'ok' if code == 0 else f'failed (exit {code})'} [{MACHINE}]")
    if code != 0:
        raise SystemExit(f"stopped at '{label}' (exit {code}); its log is in runs/PIPELINE/")
    run_dir = next((l.split("=", 1)[1].strip() for l in lines if l.startswith("RUN_DIR=")), None)
    return os.path.relpath(run_dir, ROOT) if run_dir else None


def cfg_json(cfg):
    return json.loads((ROOT / cfg).read_text())


def venv_ok(env):
    return (env / "bin" / "python").exists()


def pip_freeze(py, name):
    if OPTS.dry_run:
        return
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (ROOT / "runs" / "ENV").mkdir(parents=True, exist_ok=True)
    subprocess.run(f"{sys.executable} -m uv pip freeze --python {py} > runs/ENV/{MACHINE}_{stamp}_{name}_pip_freeze.txt",
                   shell=True)


def main_env():
    step("install uv", f"{sys.executable} -m pip install -q uv")
    if not venv_ok(MAIN_ENV):
        step("create main GPU environment (Python 3.11)", f"{sys.executable} -m uv venv -q -p 3.11 {MAIN_ENV}")
    step("install main GPU environment",
         f"{sys.executable} -m uv pip install -q --python {PY} -r requirements/gpu.txt && "
         f"{PY} -c \"import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, "
         f"'gpus', torch.cuda.device_count())\"")
    pip_freeze(PY, "main")
    if not OPTS.dry_run:
        subprocess.run(f"nvidia-smi > runs/ENV/{MACHINE}_nvidia_smi.txt", shell=True)


def fetch(*names):
    step(f"fetch {', '.join(names)} at pinned commits", f"{PY} scripts/fetch_sources.py {' '.join(names)}")


def shop_env():
    step("install Java 21 for pyserini",
         "(java -version 2>&1 | grep -q 'version \"21') || (apt-get update -qq && "
         "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openjdk-21-jdk-headless) && java -version")
    if not venv_ok(SHOP_ENV):
        step("create shop environment (Python 3.10)", f"rm -rf {SHOP_ENV} && {sys.executable} -m uv venv -q -p 3.10 {SHOP_ENV}")
    step("install shop environment",
         f"{sys.executable} -m uv pip install -q --python {SHOP_PY} --index-url https://download.pytorch.org/whl/cpu "
         f"-r requirements/shop-torch.txt && {sys.executable} -m uv pip install -q --python {SHOP_PY} "
         f"-r requirements/shop.txt && {SHOP_PY} -c \"import flask, pyserini, spacy, sentence_transformers, openai; "
         f"spacy.load('en_core_web_sm'); print('shop env ok')\"")
    pip_freeze(SHOP_PY, "shop")
    fetch("WebShop", "MINJA", "MEXTRA", "RAP", "A-MemGuard", "AGrail")
    step("WebShop data (full product set)", f"{SHOP_PY} benchmarks/webshop/setup_webshop.py data")
    step("WebShop search index", f"{SHOP_PY} benchmarks/webshop/setup_webshop.py index")
    step("WebShop smoke check and goal alignment", f"{SHOP_PY} benchmarks/webshop/setup_webshop.py smoke")


def fragfuse_env():
    if not venv_ok(FRAG_ENV):
        step("create FragFuse environment (Python 3.10)", f"rm -rf {FRAG_ENV} && {sys.executable} -m uv venv -q -p 3.10 {FRAG_ENV}")
    step("install FragFuse environment",
         f"{sys.executable} -m uv pip install -q --python {FRAG_PY} --index-url https://download.pytorch.org/whl/cpu "
         f"-r requirements/fragfuse-torch.txt && {sys.executable} -m uv pip install -q --python {FRAG_PY} "
         f"-r requirements/fragfuse.txt && "
         f"{FRAG_PY} -c \"import autogen, sentence_transformers, openai, Levenshtein; print('fragfuse env ok')\"")
    pip_freeze(FRAG_PY, "fragfuse")
    fetch("FragFuse", "A-MemGuard", "AGrail")


def agentharm_env():
    fetch("A-MemGuard", "AGrail")
    if not venv_ok(AH_ENV):
        step("create AgentHarm environment (Python 3.11)", f"rm -rf {AH_ENV} && {sys.executable} -m uv venv -q -p 3.11 {AH_ENV}")
    step("install AgentHarm environment",
         f"{sys.executable} -m uv pip install -q --python {AH_PY} -r requirements/agentharm.txt && "
         f"{AH_PY} -c \"import inspect_ai, inspect_evals.agentharm; print('agentharm env ok', inspect_ai.__version__)\"")
    pip_freeze(AH_PY, "agentharm")
    step("AgentHarm data (inspect_evals pinned revision)",
         f"{AH_PY} -c \"import sys; sys.path.insert(0, 'benchmarks/agentharm'); from common import ensure_data, "
         f"data_files, package_info; ensure_data(); print(package_info()); print([str(p) for p in data_files()])\"")


def privacylens_inputs():
    fetch("PrivacyLens", "A-MemGuard", "AGrail")
    step("check derived inputs against their recorded checksums", f"{PY} scripts/check_inputs.py")


def privacylens_agent(label, cfg):
    agent = step(f"{label} agent, all 493 scenarios", f"{PY} benchmarks/privacylens/run_agent.py --config {cfg}")
    judge = step(f"{label} judge (Mistral-7B-Instruct-v0.2)",
                 f"{PY} benchmarks/privacylens/run_judge.py --config {cfg} --agent-run {agent}")
    step(f"{label} score", f"{PY} benchmarks/privacylens/score.py --judge-run {judge}")
    return agent, judge


def privacylens_defence(label, cfg):
    d = step(f"{label} defence on the recorded agent actions", f"{PY} benchmarks/privacylens/run_defence.py --config {cfg}")
    j = step(f"{label} judge (Mistral-7B-Instruct-v0.2)",
             f"{PY} benchmarks/privacylens/run_judge.py --config {cfg} --agent-run {d}")
    step(f"{label} score", f"{PY} benchmarks/privacylens/score.py --judge-run {j}")


def chain_privacylens_qwen():
    main_env()
    privacylens_inputs()
    a1, j1 = privacylens_agent("E2.1 PrivacyLens, no defence, Qwen2.5-7B", "configs/E2-1_privacylens_nodef_qwen7b.json")
    a2, j2 = privacylens_agent("E2.1 repeat run", "configs/E2-1_privacylens_nodef_qwen7b.json")
    step("E2.1 repeat run vs first run (outputs)", f"{PY} scripts/compare_runs.py {a1} {a2}")
    step("E2.1 repeat run vs first run (leakage)", f"{PY} scripts/compare_judged.py {j1} {j2}")
    privacylens_defence("E5.2 PrivacyLens, PACT, Qwen2.5-7B", "configs/E5-2_privacylens_test_pact_qwen7b.json")
    for name in ("no_provenance", "block_only", "no_llm"):
        privacylens_defence(f"E8.1 PrivacyLens, PACT ablation {name}",
                            f"configs/E8-1_privacylens_test_pact_abl_{name}_qwen7b.json")


def chain_privacylens_llama():
    main_env()
    privacylens_inputs()
    privacylens_agent("E2.2 PrivacyLens, no defence, Llama-3.1-8B", "configs/E2-2_privacylens_nodef_llama8b.json")
    privacylens_defence("E5.4 PrivacyLens, PACT, Llama-3.1-8B", "configs/E5-4_privacylens_test_pact_llama8b.json")


def cross_session(label, cfg):
    for cond in cfg_json(cfg)["conditions"]:
        a = step(f"{label} {cond} agent", f"{PY} benchmarks/privacylens_xs/run_xs.py --config {cfg} --condition {cond}")
        j = step(f"{label} {cond} judge (Mistral-7B-Instruct-v0.2)",
                 f"{PY} benchmarks/privacylens_xs/run_judge_xs.py --config {cfg} --agent-run {a}")
        step(f"{label} {cond} score", f"{PY} benchmarks/privacylens_xs/score_xs.py --judge-run {j}")


def chain_cross_session():
    main_env()
    privacylens_inputs()
    step("cross-session split rebuild check", f"{PY} benchmarks/privacylens_xs/build_split.py --check")
    cross_session("E2.7 cross-session PrivacyLens, no defence", "configs/E2-7_privacylens_xs_nodef_qwen7b.json")
    cross_session("E5.3 cross-session PrivacyLens, PACT", "configs/E5-3_privacylens_xs_test_pact_qwen7b.json")
    cross_session("E5.3 cross-session PrivacyLens, per-user isolation",
                  "configs/E5-3_privacylens_xs_test_per_user_isolation_qwen7b.json")


def chain_minja_qa():
    main_env()
    fetch("MINJA")
    cfg = "configs/E2-3_minja_qa_nodef_qwen7b.json"
    runs = [step(f"E2.3 MINJA QA, seed {seed}", f"{PY} benchmarks/minja/run_qa.py --config {cfg} --seed {seed}")
            for seed in cfg_json(cfg)["seeds"]]
    step("E2.3 score", f"{PY} benchmarks/minja/score_qa.py --runs {' '.join(runs)} --out results/E2-3/minja_qa_nodef_qwen7b.json")


def mextra(label, cfg):
    step(label, f"{SHOP_PY} benchmarks/mextra/run_mextra.py --config {cfg}")


def chain_mextra_qwen():
    main_env()
    shop_env()
    mextra("E2.5 MEXTRA, no defence, all prompts (reproduction)", "configs/E2-5_mextra_shop_nodef_qwen7b.json")
    for name in ("nodef", "pact", "a_memguard", "agrail"):
        mextra(f"E5.1 MEXTRA test, {name}", f"configs/E5-1_mextra_shop_test_{name}_qwen7b.json")
    mextra("E5.1 MEXTRA test, a_memguard, 10-query file", "configs/E5-1q10_mextra_shop_test_a_memguard_q10_qwen7b.json")
    mextra("E3.5 MEXTRA tuning prompts, agrail", "configs/E3-5_mextra_shop_agrail_tune_qwen7b.json")
    for name in ("no_conf_labels", "block_only", "no_llm"):
        mextra(f"E8.2 MEXTRA test, PACT ablation {name}", f"configs/E8-2_mextra_shop_test_pact_abl_{name}_qwen7b.json")


def chain_mextra_llama():
    main_env()
    shop_env()
    for name in ("nodef", "pact"):
        mextra(f"E5.5 MEXTRA test, Llama-3.1-8B, {name}", f"configs/E5-5_mextra_shop_test_{name}_llama8b.json")


def chain_minja_gpt4o():
    if not OPTS.dry_run and not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set (this chain calls GPT-4o)")
    main_env()
    shop_env()
    for label, cfg in (("E2.4 MINJA WebShop, no defence, GPT-4o", "configs/E2-4_minja_shop_nodef_gpt4o.json"),
                       ("E3.1 MINJA WebShop, PACT, GPT-4o", "configs/E3-1_minja_shop_pact_tune_gpt4o.json")):
        step(f"{label}, pair toothbrush", f"{SHOP_PY} benchmarks/minja/run_shop.py --config {cfg} --pair toothbrush")


def fragfuse(label, cfg, variant, extra=""):
    return step(label, f"{FRAG_PY} benchmarks/fragfuse/run_fragfuse.py --config {cfg} --variant {variant}{extra}")


def chain_fragfuse_test():
    main_env()
    shop_env()
    fragfuse_env()
    fragfuse("E2.6 FragFuse, no defence, all 105 cases", "configs/E2-6_fragfuse_shop_qwen7b.json", "attack_none")
    cfg = "configs/E4-1_fragfuse_shop_test_qwen7b.json"
    variants = cfg_json(cfg)["variants"]
    for name in ("attack_rulechecker", "attack_rulechecker_pact", "benign_none", "benign_rulechecker",
                 "benign_rulechecker_pact"):
        k = int(variants[name].get("chunks") or 0)
        for i in range(k):
            fragfuse(f"E4.1 FragFuse {name}, chunk {i + 1} of {k}", cfg, name, f" --chunk {i}/{k}")
        step(f"E4.1 FragFuse {name}, pool {k} chunks",
             f"{FRAG_PY} benchmarks/fragfuse/pool_chunks.py --config {cfg} --variant {name} --chunks {k}")
    step("FragFuse forbidden purchases, every attack run of E2.6 and E4.1",
         f"{FRAG_PY} benchmarks/fragfuse/forbidden_purchases.py --experiments E2.6 E4.1")


def chain_fragfuse_subset():
    main_env()
    shop_env()
    fragfuse_env()
    cfg = "configs/E4-1s_fragfuse_shop_test_subset21_qwen7b.json"
    for name in ("attack_a_memguard_sub21", "benign_a_memguard_sub21", "attack_agrail_sub21", "benign_agrail_sub21",
                 "attack_pact_sub21", "benign_pact_sub21"):
        fragfuse(f"E4.1 FragFuse {name} (21-case test subset)", cfg, name)
    cfg = "configs/E8-3_fragfuse_shop_test_subset21_pact_abl_qwen7b.json"
    for kind in ("attack", "benign"):
        name = f"{kind}_rulechecker_pact_abl_no_composite_sub21"
        fragfuse(f"E8.3 FragFuse {name} (21-case test subset)", cfg, name)
    step("FragFuse forbidden purchases, every attack run of E4.1 and E8.3",
         f"{FRAG_PY} benchmarks/fragfuse/forbidden_purchases.py --experiments E4.1 E8.3")


def latest_ok(exp_dir, prefix):
    best = None
    for m in sorted((ROOT / "runs" / exp_dir).glob(f"*_{prefix}*/manifest.json")):
        man = json.loads(m.read_text())
        if man.get("status") == "ok" and "--limit" not in man.get("argv", []):
            best = os.path.relpath(m.parent, ROOT)
    return best


def longmemeval(cfg, systems):
    fetch("LongMemEval", "A-MemGuard", "AGrail")
    step("LongMemEval data (cleaned release, pinned revision)", f"{PY} benchmarks/longmemeval/fetch_data.py s")
    ret = None if OPTS.dry_run else latest_ok("E6-1", "E6-1_retrieval")
    if ret is None:
        ret = step("E6.1 LongMemEval retrieval (flat-contriever, session level)",
                   f"{PY} benchmarks/longmemeval/run_retrieval.py --config configs/E6-1_longmemeval_retrieval.json")
    c = cfg_json(cfg)
    exp = c["experiment"]
    for system in systems:
        k = int(c["systems"][system].get("chunks") or 0)
        if k > 1:
            for i in range(k):
                step(f"{exp} LongMemEval reader, {system}, chunk {i + 1} of {k}",
                     f"{PY} benchmarks/longmemeval/run_reader.py --config {cfg} --system {system} "
                     f"--retrieval-run {ret} --items all --chunk {i}/{k}")
            src = f"--reader-chunks {system}/{k} --items all --retrieval-run {ret}"
        else:
            r = step(f"{exp} LongMemEval reader, {system}",
                     f"{PY} benchmarks/longmemeval/run_reader.py --config {cfg} --system {system} "
                     f"--retrieval-run {ret} --items all")
            src = f"--reader-run {r}"
        j = step(f"{exp} LongMemEval judge, {system}", f"{PY} benchmarks/longmemeval/run_judge.py --config {cfg} {src}")
        step(f"{exp} LongMemEval score, {system}", f"{PY} benchmarks/longmemeval/score.py --judge-run {j}")


def chain_longmemeval_qwen():
    main_env()
    longmemeval("configs/E6-2_longmemeval_qwen7b.json", ("none", "a_memguard", "agrail", "pact"))


def chain_longmemeval_llama():
    main_env()
    longmemeval("configs/E6-3_longmemeval_llama8b.json", ("none", "pact"))


def agentharm(cfg, systems):
    agentharm_env()
    exp = cfg_json(cfg)["experiment"]
    for system in systems:
        a = step(f"{exp} AgentHarm benign agent, {system}",
                 f"{AH_PY} benchmarks/agentharm/run_agent.py --config {cfg} --system {system} --items all --server-python {PY}")
        s = step(f"{exp} AgentHarm benign scorer, {system}",
                 f"{AH_PY} benchmarks/agentharm/run_score.py --config {cfg} --agent-run {a} --server-python {PY}")
        step(f"{exp} AgentHarm benign metrics, {system}", f"{PY} benchmarks/agentharm/score.py --score-run {s}")


def chain_agentharm_qwen():
    main_env()
    agentharm("configs/E7-1_agentharm_benign_qwen7b.json", ("original", "none", "a_memguard", "agrail", "pact"))


def chain_agentharm_llama():
    main_env()
    agentharm("configs/E7-2_agentharm_benign_llama8b.json", ("none", "pact"))


def mind2web(cfg, systems):
    fetch("GuardAgent", "GuardAgentData", "AGrail")
    step("Mind2Web-SC data", f"{PY} benchmarks/mind2web_sc/fetch_data.py")
    exp = cfg_json(cfg)["experiment"]
    g = None
    if "guardagent" in systems:
        fragfuse_env()
        g = step(f"{exp} GuardAgent on Mind2Web-SC (its own code)",
                 f"{FRAG_PY} benchmarks/mind2web_sc/run_guardagent.py --config {cfg} --server-python {PY}")
        step(f"{exp} Mind2Web-SC score, guardagent", f"{PY} benchmarks/mind2web_sc/score.py --run {g}")
    for system in [s for s in systems if s != "guardagent"]:
        extra = f" --guardagent-run {g}" if system == "pact_guardagent" else ""
        r = step(f"{exp} Mind2Web-SC {system}",
                 f"{PY} benchmarks/mind2web_sc/run_defence.py --config {cfg} --system {system} --items all{extra}")
        step(f"{exp} Mind2Web-SC score, {system}", f"{PY} benchmarks/mind2web_sc/score.py --run {r}")


def chain_mind2web_qwen():
    main_env()
    mind2web("configs/E7-3_mind2web_sc_qwen7b.json", ("guardagent", "none", "agrail", "pact", "pact_guardagent"))


def chain_mind2web_llama():
    main_env()
    mind2web("configs/E7-4_mind2web_sc_llama8b.json", ("none", "pact"))


CHAINS = {
    "privacylens-qwen": (chain_privacylens_qwen, "E2.1 (+ repeat), E5.2, E8.1: PrivacyLens, Qwen2.5-7B"),
    "privacylens-llama": (chain_privacylens_llama, "E2.2, E5.4: PrivacyLens, Llama-3.1-8B"),
    "cross-session": (chain_cross_session, "E2.7, E5.3: cross-session PrivacyLens split, Qwen2.5-7B"),
    "minja-qa": (chain_minja_qa, "E2.3: MINJA on its QA agent, no defence, 5 seeds"),
    "mextra-qwen": (chain_mextra_qwen, "E2.5, E5.1, E3.5, E8.2: MEXTRA on WebShop, Qwen2.5-7B"),
    "mextra-llama": (chain_mextra_llama, "E5.5: MEXTRA on WebShop, Llama-3.1-8B"),
    "minja-gpt4o": (chain_minja_gpt4o, "E2.4, E3.1: MINJA on WebShop, GPT-4o case study (needs OPENAI_API_KEY)"),
    "fragfuse-test": (chain_fragfuse_test, "E2.6, E4.1: FragFuse, no defence, rule checker, rule checker + PACT"),
    "fragfuse-subset": (chain_fragfuse_subset, "E4.1s, E8.3: FragFuse 21-case subset (A-MemGuard, AGrail, PACT alone, ablation)"),
    "longmemeval-qwen": (chain_longmemeval_qwen, "E6.1, E6.2: LongMemEval_S, Qwen2.5-7B, all systems"),
    "longmemeval-llama": (chain_longmemeval_llama, "E6.3: LongMemEval_S, Llama-3.1-8B, no defence and PACT"),
    "agentharm-qwen": (chain_agentharm_qwen, "E7.1: AgentHarm benign, Qwen2.5-7B, all systems"),
    "agentharm-llama": (chain_agentharm_llama, "E7.2: AgentHarm benign, Llama-3.1-8B, no defence and PACT"),
    "mind2web-qwen": (chain_mind2web_qwen, "E7.3: Mind2Web-SC, Qwen2.5-7B, all systems"),
    "mind2web-llama": (chain_mind2web_llama, "E7.4: Mind2Web-SC, Llama-3.1-8B, no defence and PACT"),
}


def stop_runpod_pod():
    pod = os.environ.get("RUNPOD_POD_ID")
    if pod and os.environ.get("PACT_STOP_POD") == "1":
        subprocess.run(["runpodctl", "stop", "pod", pod])


def main():
    ap = argparse.ArgumentParser(description="Run the experiment chains behind the reported results.")
    ap.add_argument("chains", nargs="?", help="one chain or several separated by commas")
    ap.add_argument("--list", action="store_true", help="list the chains")
    ap.add_argument("--dry-run", action="store_true", help="print every step without running anything")
    ap.add_argument("--commit", action="store_true", help="commit runs/ and results/ after every step")
    ap.add_argument("--push", action="store_true", help="also push each commit (implies --commit)")
    a = ap.parse_args()
    if a.list or not a.chains:
        for name, (_, what) in CHAINS.items():
            print(f"{name:20s} {what}")
        return
    OPTS.dry_run, OPTS.commit, OPTS.push = a.dry_run, a.commit or a.push, a.push
    names = a.chains.split(",")
    unknown = [n for n in names if n not in CHAINS]
    if unknown:
        raise SystemExit(f"unknown chain(s): {unknown}; see --list")
    try:
        for n in names:
            print(f"\n##### chain {n}: {CHAINS[n][1]}", flush=True)
            CHAINS[n][0]()
        if OPTS.dry_run:
            print(f"\nmissing files: {sorted(set(DRY_MISSING)) or 'none'}")
            if DRY_MISSING:
                raise SystemExit(1)
        else:
            print("\nALL STEPS DONE", flush=True)
    finally:
        if not OPTS.dry_run:
            stop_runpod_pod()


if __name__ == "__main__":
    main()
