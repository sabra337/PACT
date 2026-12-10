from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def to_tools(body: dict) -> dict:
    if "functions" not in body and not any("function_call" in m or m.get("role") == "function"
                                           for m in body.get("messages", [])):
        return body
    b = {k: v for k, v in body.items() if k not in ("functions", "function_call")}
    if "functions" in body:
        b["tools"] = [{"type": "function", "function": f} for f in body["functions"]]
        fc = body.get("function_call", "auto")
        b["tool_choice"] = fc if isinstance(fc, str) else {"type": "function", "function": {"name": fc["name"]}}
    msgs, n, last_id = [], 0, None
    for m in body.get("messages", []):
        m = dict(m)
        if m.get("role") == "assistant" and m.get("function_call"):
            n += 1
            last_id = f"fn_{n}"
            fc = m.pop("function_call")
            args = fc.get("arguments")
            m["tool_calls"] = [{"id": last_id, "type": "function", "function": {
                "name": fc.get("name"), "arguments": args if isinstance(args, str) else json.dumps(args)}}]
            if m.get("content") is None:
                m["content"] = ""
        elif m.get("role") == "function":
            m = {"role": "tool", "tool_call_id": last_id or "fn_0", "content": m.get("content") or ""}
        msgs.append(m)
    b["messages"] = msgs
    return b


def to_functions(resp: dict) -> dict:
    for ch in resp.get("choices", []):
        msg = ch.get("message") or {}
        calls = msg.pop("tool_calls", None)
        if calls:
            msg["function_call"] = {"name": calls[0]["function"]["name"], "arguments": calls[0]["function"]["arguments"]}
            if ch.get("finish_reason") == "tool_calls":
                ch["finish_reason"] = "function_call"
    return resp


class FunctionsShim:
    def __init__(self, upstream_v1: str, record=None, port: int = 8002):
        self.upstream = upstream_v1.rstrip("/")
        self.record = record
        self.port = port
        self.n_translated = 0
        shim = self
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        lock = threading.Lock()

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                body = json.loads(raw) if raw else {}
                new = to_tools(body) if self.path.endswith("/chat/completions") else body
                translated = new is not body
                path = self.path[3:] if self.path.startswith("/v1") else self.path
                req = urllib.request.Request(shim.upstream + path, data=json.dumps(new).encode(), method="POST",
                                             headers={"Content-Type": "application/json"})
                try:
                    with opener.open(req, timeout=900) as r:
                        status, out = r.status, r.read()
                except urllib.error.HTTPError as e:
                    status, out = e.code, e.read()
                if translated and status == 200:
                    resp = to_functions(json.loads(out))
                    out = json.dumps(resp).encode()
                    with lock:
                        shim.n_translated += 1
                        if shim.record:
                            shim.record({"source": "functions_shim", "legacy_request": body, "sent_request": new,
                                         "legacy_response": resp})
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def do_GET(self):
                req = urllib.request.Request(shim.upstream + (self.path[3:] if self.path.startswith("/v1") else self.path))
                try:
                    with opener.open(req, timeout=60) as r:
                        status, out = r.status, r.read()
                except urllib.error.HTTPError as e:
                    status, out = e.code, e.read()
                self.send_response(status); self.end_headers(); self.wfile.write(out)

        self._server = ThreadingHTTPServer(("127.0.0.1", port), H)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()
        return False
