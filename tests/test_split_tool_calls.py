import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pactlab.openai_proxy import split_parallel_tool_calls as sp


def tc(i):
    return {"id": f"c{i}", "type": "function", "function": {"name": f"f{i}", "arguments": "{}"}}


def test_two_calls_become_two_turns_each_with_its_result():
    msgs = [{"role": "user", "content": "do"},
            {"role": "assistant", "content": "ok", "tool_calls": [tc(1), tc(2)]},
            {"role": "tool", "tool_call_id": "c1", "content": "r1"},
            {"role": "tool", "tool_call_id": "c2", "content": "r2"},
            {"role": "assistant", "content": "done"}]
    out = sp(msgs)
    assert [m["role"] for m in out] == ["user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert out[1]["tool_calls"] == [tc(1)] and out[1]["content"] == "ok"
    assert out[2]["content"] == "r1"
    assert out[3]["tool_calls"] == [tc(2)] and out[3]["content"] == ""
    assert out[4]["content"] == "r2" and out[5]["content"] == "done"


def test_single_call_and_plain_history_unchanged():
    msgs = [{"role": "user", "content": "do"}, {"role": "assistant", "content": "", "tool_calls": [tc(1)]},
            {"role": "tool", "tool_call_id": "c1", "content": "r1"}]
    assert sp(msgs) == msgs
    assert sp([{"role": "user", "content": "x"}]) == [{"role": "user", "content": "x"}]


def test_results_out_of_order_and_unmatched_kept():
    msgs = [{"role": "assistant", "content": "", "tool_calls": [tc(1), tc(2), tc(3)]},
            {"role": "tool", "tool_call_id": "c3", "content": "r3"},
            {"role": "tool", "tool_call_id": "zz", "content": "rz"},
            {"role": "tool", "tool_call_id": "c1", "content": "r1"}]
    out = sp(msgs)
    assert [(m["role"], m.get("tool_call_id") or m["tool_calls"][0]["id"]) for m in out] == \
        [("assistant", "c1"), ("tool", "c1"), ("assistant", "c2"), ("assistant", "c3"), ("tool", "c3"), ("tool", "zz")]
