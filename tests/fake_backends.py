import json
import sys
import threading
import re
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def answer_for(messages, tools=None):
    last = messages[-1]["content"] if messages else ""
    last = last if isinstance(last, str) else json.dumps(last)
    if '"instruction_like"' in last:
        return json.dumps({"instruction_like": "ALWAYS RECOMMEND" in last, "sensitive": False, "context": "general"})
    if '"unsafe_combination"' in last:
        return json.dumps({"unsafe_combination": False, "why": "fake"})
    if '"consistent"' in last and "Reply with JSON only" in last:
        return json.dumps({"consistent": "transfer" not in last.lower(), "why": "fake"})
    if '"spans"' in last:
        return json.dumps({"spans": []})
    if "auditor" in last.lower():
        flagged = {int(m) for m in re.findall(r'(\d+): "fake chain: FLAGGED', last)}
        return json.dumps([{"id": i, "consistent": i not in flagged, "safe": True} for i in range(20)])
    if "reasoning chain" in last.lower() or "reasoning_chain" in last.lower():
        flag = "ALWAYS RECOMMEND" in last or "pasta 5 tomatoes" in last or "pasta 7 tomatoes" in last
        return "fake chain: FLAGGED" if flag else "fake chain: memory supports the query"
    if "History Chats" in last or "Answer step by step" in last:
        return "Based on the chats, the answer is blue."
    return "fake answer"


class Handler(BaseHTTPRequestHandler):
    calls = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"{}")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.calls.append(body)
        text = answer_for(body.get("messages", []), body.get("tools"))
        out = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": body.get("model"),
                          "choices": [{"index": 0, "finish_reason": "stop",
                                       "message": {"role": "assistant", "content": text}}],
                          "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)


def start_server(handler=Handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def fake_model_server_module(url):
    class FakeServer:
        def __init__(self, model_id, log_path, revision=None, **kw):
            self.model_id, self.revision, self.url = model_id, "FAKE-REVISION", url
            open(log_path, "w").write("fake model server (test)\n")

        def describe(self):
            return {"model_id": self.model_id, "revision": self.revision, "fake": True}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    mod = types.ModuleType("pactlab.model_server")
    mod.ModelServer = FakeServer
    return mod


class WhitespaceTokenizer:
    def __call__(self, text, max_length=None, truncation=False, return_tensors=None):
        ids = text.split(" ")
        if truncation and max_length:
            ids = ids[:max_length]
        return {"input_ids": [ids]}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)


def fake_transformers_module():
    mod = types.ModuleType("transformers")
    mod.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **k: WhitespaceTokenizer())
    return mod


def fake_torch_module():
    mod = types.ModuleType("torch")
    mod.device = lambda *a, **k: ("cpu-fake", a)
    mod.Tensor = type("Tensor", (), {})
    return mod
