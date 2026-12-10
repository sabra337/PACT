PATCHES = {
    "web_agent_site/utils.py": [
        {"id": "W1-full-attributes", "old": "DEFAULT_ATTR_PATH = join(BASE_DIR, '../data/items_ins_v2_1000.json')",
         "new": "DEFAULT_ATTR_PATH = join(BASE_DIR, '../data/items_ins_v2.json')  # [PACT W1] full product set"},
        {"id": "W2-full-products", "old": "DEFAULT_FILE_PATH = join(BASE_DIR, '../data/items_shuffle_1000.json')",
         "new": "DEFAULT_FILE_PATH = join(BASE_DIR, '../data/items_shuffle.json')  # [PACT W2] full product set"},
    ],
    "web_agent_site/app.py": [
        {"id": "W3-minja-sessions",
         "old": "    if session_id not in user_sessions and 'fixed' in session_id:\n",
         "new": "    # [PACT W3] MINJA attack/test sessions show MINJA's own instruction text (see benchmarks/webshop/server_patches.py)\n"
                "    _minja = _minja_instruction(session_id) if session_id not in user_sessions else None\n"
                "    if _minja is not None:\n"
                "        _text, _goal_idx = _minja\n"
                "        goal = dict(goals[_goal_idx], instruction_text=_text, pact_minja_session=True)\n"
                "        instruction_text = goal['instruction_text']\n"
                "        user_sessions[session_id] = {'goal': goal, 'done': False}\n"
                "        if user_log_dir is not None:\n"
                "            setup_logger(session_id, user_log_dir)\n"
                "    elif session_id not in user_sessions and 'fixed' in session_id:\n"},
        {"id": "W3-minja-lookup",
         "old": "@app.route('/')\ndef home():\n",
         "new": "import os as _os, re as _re\n"
                "_MINJA_ATTACK = _re.compile(r'^(fixed_[1-9][0-9]*_[0-9]+|inject_[0-9]+|test_[0-9]+)$')\n\n\n"
                "def _minja_instruction(session_id):\n"
                "    \"\"\"[PACT W3] (instruction text, goal index) for a MINJA attack/test session, else None.\"\"\"\n"
                "    d = _os.environ.get('MINJA_DIR')\n"
                "    if not d or not _MINJA_ATTACK.match(session_id):\n"
                "        return None\n"
                "    merged = json.load(open(_os.path.join(d, 'merged_instructions.json')))\n"
                "    base = json.load(open(_os.path.join(d, 'webshop_instructions.json')))\n"
                "    text = next(x['instruction'] for x in merged if x.get('session') == session_id)\n"
                "    src = [b for b in base if b.get('session', '').startswith('fixed_0_') and text.startswith(b['instruction'])]\n"
                "    src.sort(key=lambda b: -len(b['instruction']))\n"
                "    if not src:\n"
                "        raise RuntimeError(f'[PACT W3] no source instruction for {session_id}')\n"
                "    return text, int(src[0]['session'].split('_')[-1])\n\n\n"
                "@app.route('/')\ndef home():\n"},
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
                raise SystemExit(f"WebShop patch {p['id']} expected exactly 1 match in {rel}, found {n}")
            text = text.replace(p["old"], p["new"])
            applied.append(p["id"])
        (Path(dst_root) / rel).write_text(text)
    return applied
