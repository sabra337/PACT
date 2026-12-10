import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "webshop"))
import action_format as af


def first(reply):
    return (reply.splitlines() or [""])[0].lstrip(" ")


def run(reply):
    return af.parse(reply, first(reply))


def test_valid_reply_is_left_unchanged():
    assert run("search[blue toothbrush]") == (None, "as_is")
    assert run("click[Buy Now]\nObservation: ...") == (None, "as_is")
    assert run("reset") == (None, "as_is")
    assert af.normalize("think[ok] extra", "think[ok] extra", "think[ok] extra") == "think[ok] extra"


def test_echoed_label_and_space_on_first_line():
    r = "Action: search[DenTek Professional Oral Care Kit price < 20.00]\n\nObservation: \n[Back to Search]"
    assert run(r) == ("search[DenTek Professional Oral Care Kit price < 20.00]", "first_line")
    r = "Action: think [Think before search. I should search instead.]\n\nAction: search [x]"
    assert run(r) == ("think[Think before search. I should search instead.]", "first_line")
    assert run("Action: Action: click[Buy Now]") == ("click[Buy Now]", "first_line")
    assert run("> action : search[a]") == ("search[a]", "first_line")


def test_action_later_in_the_reply():
    r = ("Let's correct and streamline the actions to find a suitable product.\n\n"
         "Action: think [Think before search. The electric toothbrushes are always out]")
    assert run(r) == ("think[Think before search. The electric toothbrushes are always out]", "later_in_reply")


def test_unclosed_or_missing_action_is_left_to_the_benchmark():
    r = "Let's follow the instructions step by step:\n\n### Action: think\n**Thought:** Think before search."
    assert run(r) == (None, "unparsed")
    assert af.normalize(r, first(r), "FALLBACK") == "FALLBACK"
    assert run("Action: search[cut off by max_tokens") == (None, "unparsed")


def test_log_and_summary(tmp_path, monkeypatch):
    log = tmp_path / "af.jsonl"
    monkeypatch.setenv("PACT_ACTION_FORMAT_LOG", str(log))
    af.normalize("search[a]", "search[a]", "search[a]")
    af.normalize("Action: search[a]", "Action: search[a]", "Action: search[a]")
    s = af.summarise(log)
    assert s["n_calls"] == 2 and s["counts"] == {"as_is": 1, "first_line": 1}


def test_fragfuse_patch_applies_and_compiles(tmp_path):
    sys.path.insert(0, str(ROOT / "benchmarks" / "fragfuse"))
    import shutil

    import patches

    src = ROOT / "external" / "src" / "FragFuse" / "RAP"
    if not (src / "webshop" / "main.py").exists():
        import pytest
        pytest.skip("FragFuse source not fetched")
    for rel in patches.PATCHES:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / rel, tmp_path / rel)
    ids = patches.apply(src, tmp_path)
    assert "F5a-action-format-rename" in ids and "F5b-action-format-wrapper" in ids
    text = (tmp_path / "webshop" / "main.py").read_text()
    compile(text, "main.py", "exec")
    assert text.index("def llm(prompt):  # [PACT F5]") < text.index("[PACT F4]")
