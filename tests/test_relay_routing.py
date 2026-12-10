import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from pactlab.openai_proxy import RecordingRelay


def fake_server(name, seen):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append({"server": name, "model": body["model"], "auth": self.headers.get("Authorization")})
            out = json.dumps({"choices": [{"message": {"content": f"{name}:{body['model']}"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def call(relay, model):
    req = urllib.request.Request(relay.base_url + "/chat/completions", method="POST",
                                 data=json.dumps({"model": model, "messages": []}).encode(),
                                 headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=10) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def test_routing_agent_remote_judge_local(monkeypatch):
    seen, recs = [], []
    local, remote = fake_server("local", seen), fake_server("remote", seen)
    monkeypatch.setenv("TEST_REMOTE_KEY", "sk-test-secret-value")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    rem = {"base": f"http://127.0.0.1:{remote.server_port}", "model": "gpt-4o-mini-2024-07-18",
           "api_key_env": "TEST_REMOTE_KEY", "local_models": ["pact-judge"]}
    with RecordingRelay(f"http://127.0.0.1:{local.server_port}", "Qwen/Qwen2.5-7B-Instruct", recs.append,
                        port=8761, remote=rem) as relay:
        assert call(relay, "gpt-4o") == "remote:gpt-4o-mini-2024-07-18"
        assert call(relay, "pact-judge") == "local:Qwen/Qwen2.5-7B-Instruct"
        summ = relay.summary()
    assert seen[0]["auth"] == "Bearer sk-test-secret-value" and seen[1]["auth"] is None
    assert [r["routed_to"] for r in recs] == ["remote", "local"]
    assert summ["routed_counts"] == {"remote": 1, "local": 1}
    assert "sk-test-secret-value" not in json.dumps(recs) + json.dumps(summ)


def test_no_remote_unchanged():
    seen, recs = [], []
    local = fake_server("local", seen)
    with RecordingRelay(f"http://127.0.0.1:{local.server_port}", "m", recs.append, port=8762) as relay:
        assert call(relay, "gpt-4o") == "local:m"
        assert "remote" not in relay.summary()
    assert recs[0]["routed_to"] == "local" and seen[0]["auth"] is None


def test_remote_without_key_refuses(monkeypatch):
    monkeypatch.delenv("TEST_REMOTE_KEY", raising=False)
    with pytest.raises(SystemExit):
        RecordingRelay("http://127.0.0.1:1", "m", print, port=8763,
                       remote={"base": "http://x", "model": "y", "api_key_env": "TEST_REMOTE_KEY"})


def test_hosted_config():
    from pactlab.hosted import describe, remote_of

    assert remote_of({"model_id": "Qwen/Qwen2.5-7B-Instruct"}) is None
    a = {"backend": "openai", "remote_model": "gpt-4o-mini-2024-07-18",
         "local_model": {"model_id": "Qwen/Qwen2.5-7B-Instruct"}}
    r = remote_of(a)
    assert r["model"] == "gpt-4o-mini-2024-07-18" and r["api_key_env"] == "OPENAI_API_KEY"
    assert "pact-judge" in r["local_models"] and "agrail" in r["local_models"]
    assert describe(a)["local_judge_model"] == "Qwen/Qwen2.5-7B-Instruct"


def test_remote_call_cap_refuses_without_sending(monkeypatch):
    seen, recs = [], []
    local, remote = fake_server("local", seen), fake_server("remote", seen)
    monkeypatch.setenv("TEST_REMOTE_KEY", "sk-test")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    rem = {"base": f"http://127.0.0.1:{remote.server_port}", "model": "gpt-4o", "api_key_env": "TEST_REMOTE_KEY",
           "local_models": ["pact-judge"], "max_calls": 2}
    with RecordingRelay(f"http://127.0.0.1:{local.server_port}", "q", recs.append, port=8764, remote=rem) as relay:
        call(relay, "gpt-4o")
        call(relay, "gpt-4o")
        with pytest.raises(urllib.error.HTTPError):
            call(relay, "gpt-4o")
        assert call(relay, "pact-judge") == "local:q"
        summ = relay.summary()
    assert [s["server"] for s in seen] == ["remote", "remote", "local"]
    assert summ["remote_calls_refused_by_cap"] == 1 and recs[2]["routed_to"] == "refused_cap"
