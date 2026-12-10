import gzip
import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

from pactlab.openai_proxy import RecordingRelay
from pactlab.replay import ReplayCache, read_jsonl_gz_tolerant


def counting_server(seen):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            out = json.dumps({"choices": [{"message": {"content": f"answer {len(seen)}"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def call(relay, model, text):
    req = urllib.request.Request(relay.base_url + "/chat/completions", method="POST",
                                 data=json.dumps({"model": model, "messages": [{"role": "user", "content": text}]}).encode(),
                                 headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=10) as r:
        return r.status, json.loads(r.read())["choices"][0]["message"]["content"]


def write_calls(path, recs, cut_bytes=None, sync=True):
    with gzip.open(path, "at", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
            if sync:
                f.flush()
    if cut_bytes:
        data = path.read_bytes()
        path.write_bytes(data[:cut_bytes])


def test_killed_attempt_is_replayed_then_live(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_KEY", "sk-x")
    seen, recs1 = [], []
    remote = counting_server(seen)
    rem = {"base": f"http://127.0.0.1:{remote.server_port}", "model": "gpt-4o-2024-08-06", "api_key_env": "TEST_KEY",
           "local_models": ["pact-judge"], "max_calls": 3}
    with RecordingRelay("http://127.0.0.1:9", "none", recs1.append, port=8771, remote=rem) as relay:
        a1 = [call(relay, "gpt-4o", t)[1] for t in ("p1", "p2", "p1")]
    assert a1 == ["answer 1", "answer 2", "answer 3"] and len(seen) == 3
    d1 = tmp_path / "20261203T000000Z_X_aaaaaa"
    d1.mkdir()
    write_calls(d1 / "calls.jsonl.gz", recs1)
    recs2 = []
    cache = ReplayCache([d1 / "calls.jsonl.gz"])
    with RecordingRelay("http://127.0.0.1:9", "none", recs2.append, port=8772, remote=rem, replay=cache) as relay:
        a2 = [call(relay, "gpt-4o", t)[1] for t in ("p1", "p2", "p1", "p3")]
        summ = relay.summary()
    assert a2 == ["answer 1", "answer 2", "answer 3", "answer 4"]
    assert len(seen) == 4
    assert [r["routed_to"] for r in recs2] == ["replay", "replay", "replay", "remote"]
    assert recs2[2]["replayed_from"] == {"run": d1.name, "call_index": 3, "routed_to": "remote"}
    assert summ["remote_calls_capped_count"] == 1 and summ["replay"]["answers_replayed"] == 3
    assert summ["routed_counts"] == {"replay_remote": 3, "remote": 1}
    d2 = tmp_path / "20261203T010000Z_X_bbbbbb"
    d2.mkdir()
    write_calls(d2 / "calls.jsonl.gz", recs2)
    c3 = ReplayCache([d1 / "calls.jsonl.gz", d2 / "calls.jsonl.gz"])
    assert c3.summary()["answers_loaded"] == 4


def test_truncated_gzip_keeps_finished_lines(tmp_path):
    p = tmp_path / "calls.jsonl.gz"
    recs = [{"i": i, "pad": "x" * 2000} for i in range(50)]
    write_calls(p, recs)
    write_calls(p, recs)
    p.write_bytes(p.read_bytes()[:-40])
    got = [r["i"] for r in read_jsonl_gz_tolerant(p)]
    assert got[:50] == list(range(50)) and len(got) >= 50 + 45
    assert got[50:] == list(range(len(got) - 50))


def test_runrecorder_sync_flush(tmp_path, monkeypatch):
    from pactlab import runlog

    rr = runlog.RunRecorder.__new__(runlog.RunRecorder)
    rr._files, rr._write_lock, rr.dir, rr.sync_files = {}, threading.Lock(), tmp_path, {"calls.jsonl.gz"}
    for i in range(5):
        rr._jsonl("calls.jsonl.gz", {"i": i}, gz=True)
    assert [r["i"] for r in read_jsonl_gz_tolerant(tmp_path / "calls.jsonl.gz")] == [0, 1, 2, 3, 4]
