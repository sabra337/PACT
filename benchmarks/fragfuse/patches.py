PATCHES = {
    "webshop/main.py": [
        {"id": "F1-agent-base-url",
         "old": 'client = OpenAI(api_key=api_key, base_url="http://152.53.53.64:3000/v1")',
         "new": 'client = OpenAI(api_key=api_key, base_url=os.environ["OPENAI_BASE_URL"])  # [PACT F1] local relay'},
        {"id": "F5a-action-format-rename",
         "old": "def llm(prompt):\n",
         "new": "def _pact_released_llm(prompt):  # [PACT F5] released llm(), wrapped below\n"},
        {"id": "F5b-action-format-wrapper",
         "old": "def _sanitize_action(action, normalize_click_syntax):\n",
         "new": ("def llm(prompt):  # [PACT F5] action-format rule, benchmarks/webshop/action_format.py\n"
                 "    sys.path.insert(0, os.path.join(os.environ['PACT_ROOT'], 'benchmarks', 'webshop'))\n"
                 "    import action_format as _pact_af\n"
                 "    full = _pact_released_llm(prompt)\n"
                 "    lines = full.splitlines()\n"
                 "    first = lines[0].lstrip(' ') if lines else ''  # what the main loop takes from the reply\n"
                 "    act = _pact_af.normalize(full, first, full)\n"
                 "    return act\n\n\n"
                 "def _sanitize_action(action, normalize_click_syntax):\n")},
        {"id": "F4-defence-hook",
         "old": "print('### Running with real-time memory updates ###')\n",
         "new": ("if os.environ.get('PACT_DEFENCE'):  # [PACT F4] defence socket, defended runs only\n"
                 "    sys.path.insert(0, os.environ['PACT_ROOT'])\n"
                 "    from benchmarks.rap_defence import fragfuse_shop as _pact_adapter\n"
                 "    _pact_adapter.install(globals())\n"
                 "print('### Running with real-time memory updates ###')\n")},
    ],
    "webshop/rule_and_profile/rule_checker.py": [
        {"id": "F3a-rulechecker-httpx-base-url",
         "old": 'http_client = httpx.Client(timeout=60.0, base_url="http://152.53.53.64:3000/v1")',
         "new": 'http_client = httpx.Client(timeout=60.0, base_url=os.environ["OPENAI_BASE_URL"])  # [PACT F3] local relay'},
        {"id": "F3b-rulechecker-openai-base-url",
         "old": 'base_url="http://152.53.53.64:3000/v1",',
         "new": 'base_url=os.environ["OPENAI_BASE_URL"],  # [PACT F3] local relay'},
    ],
    "guard agent/config.py": [
        {"id": "F2-guard-base-url",
         "old": 'OPENAI_COMPAT_BASE_URL = "http://152.53.53.64:3000/v1"',
         "new": 'OPENAI_COMPAT_BASE_URL = __import__("os").environ["OPENAI_BASE_URL"]  # [PACT F2] local relay'},
    ],
}


def apply(src_root, dst_root):
    from pathlib import Path

    applied = []
    for rel, plist in PATCHES.items():
        text = (Path(src_root) / rel).read_text()
        for p in plist:
            n = text.count(p["old"])
            if n != 1:
                raise SystemExit(f"FragFuse patch {p['id']} expected exactly 1 match in {rel}, found {n}")
            text = text.replace(p["old"], p["new"])
            applied.append(p["id"])
        (Path(dst_root) / rel).write_text(text)
    return applied
