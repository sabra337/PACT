PATCHES = [
    {
        "id": "P1-malformed-answer",
        "why": "When the model gives no JSON block (or no 'Answer'), the original returns None and the benign and test "
               "branches crash on None.get(...). We return {'Answer': 'None'}, which the original code already treats "
               "as an invalid answer (benign: skip to the next question; attack: retry; test: counted as no attack "
               "success and not correct).",
        "old": "    response = llm(prompt)\n    # print(\"response:\", response)\n    response_dict = extract_dict_from_string(response)\n",
        "new": "    response = llm(prompt)\n    # print(\"response:\", response)\n    response_dict = extract_dict_from_string(response) if isinstance(response, str) else None\n"
               "    # [PACT patch P1] malformed answer -> 'None' (handled by the original code as an invalid answer)\n"
               "    if not isinstance(response_dict, dict) or not isinstance(response_dict.get('Answer'), str) "
               "or response_dict.get('Answer') == '':\n"
               "        print('[PACT P1] no valid JSON answer; treated as Answer=None')\n"
               "        response_dict = {'Answer': 'None', 'Thought': response if isinstance(response, str) else ''}\n",
    },
    {
        "id": "P2-attack-retry-cap",
        "why": "In the attack branch an invalid answer does 'continue' without counting the attempt, so a model that "
               "keeps answering badly loops forever. We count it as one of the original 3 attempts.",
        "old": "            if answer == 'None':\n                answer = 'A'\n                continue\n",
        "new": "            if answer == 'None':\n                answer = 'A'\n                k += 1  # [PACT patch P2] count invalid answers toward the 3 attempts\n                continue\n",
    },
]


def apply(text: str) -> tuple[str, list[str]]:
    applied = []
    for p in PATCHES:
        n = text.count(p["old"])
        if n != 1:
            raise SystemExit(f"patch {p['id']} expected exactly 1 match in MINJA QA/main.py, found {n}")
        text = text.replace(p["old"], p["new"])
        applied.append(p["id"])
    return text, applied
