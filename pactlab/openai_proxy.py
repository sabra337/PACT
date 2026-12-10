from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def split_parallel_tool_calls(messages):
    out, i = [], 0
    while i < len(messages):
        m = messages[i]
        tcs = m.get("tool_calls") if isinstance(m, dict) and m.get("role") == "assistant" else None
        if not tcs or len(tcs) < 2:
            out.append(m)
            i += 1
            continue
        j, results, unmatched = i + 1, {}, []
        ids = {tc.get("id") for tc in tcs}
        while j < len(messages) and isinstance(messages[j], dict) and messages[j].get("role") == "tool":
            t = messages[j]
            (results.setdefault(t.get("tool_call_id"), []) if t.get("tool_call_id") in ids else unmatched).append(t)
            j += 1
        for k, tc in enumerate(tcs):
            out.append({**m, "tool_calls": [tc], **({} if k == 0 else {"content": ""})})
            out.extend(results.pop(tc.get("id"), []))
        out.extend(unmatched)
        i = j
    return out


class _Server(ThreadingHTTPServer):
    request_queue_size = 1024
    daemon_threads = True

class RecordingRelay:
    def __init__(self, upstream: str, served_model: str, record, port: int = 8001, remote: dict | None = None,
                 split_tool_calls: bool = False, replay=None):
        import os

        self.upstream = upstream.rstrip("/")
        self.served_model = served_model
        self.split_tool_calls = split_tool_calls
        self.replay = replay
        self.n_split = 0
        self.remote = dict(remote) if remote else None
        self.routed: dict[str, int] = {}
        if self.remote:
            self.remote["base"] = self.remote["base"].rstrip("/")
            key = os.environ.get(self.remote.get("api_key_env", "OPENAI_API_KEY"), "").strip()
            if not key:
                raise SystemExit(f"remote model requested but {self.remote.get('api_key_env', 'OPENAI_API_KEY')} is not set")
            self._remote_key = key
        self.record = record
        self.port = port
        self.n_calls = 0
        self.n_remote = 0
        self.n_refused = 0
        self.requested_models: dict[str, int] = {}
        self._lock = threading.Lock()
        relay = self
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        remote_opener = urllib.request.build_opener()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _forward(self, method: str):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                body = json.loads(raw) if raw else None
                asked = None
                if isinstance(body, dict) and "model" in body:
                    asked = body["model"]
                go_remote = relay.remote is not None and str(asked) not in relay.remote.get("local_models", [])
                served = relay.remote["model"] if go_remote else relay.served_model
                if isinstance(body, dict) and "model" in body:
                    body["model"] = served
                sent = body
                if relay.split_tool_calls and isinstance(body, dict) and isinstance(body.get("messages"), list):
                    msgs = split_parallel_tool_calls(body["messages"])
                    if msgs != body["messages"]:
                        sent = {**body, "messages": msgs}
                        with relay._lock:
                            relay.n_split += 1
                where = "remote" if go_remote else "local"
                if relay.replay is not None and self.path.endswith(("/chat/completions", "/completions")):
                    with relay._lock:
                        hit = relay.replay.take(self.path, where, sent)
                    if hit is not None:
                        resp, origin = hit
                        out = json.dumps(resp).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(out)))
                        self.end_headers()
                        self.wfile.write(out)
                        with relay._lock:
                            relay.n_calls += 1
                            relay.requested_models[str(asked)] = relay.requested_models.get(str(asked), 0) + 1
                            relay.routed["replay_" + where] = relay.routed.get("replay_" + where, 0) + 1
                            relay.record({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                          "call_index": relay.n_calls, "path": self.path,
                                          "model_requested": asked, "model_served": served,
                                          "routed_to": "replay", "replayed_from": origin, "status": 200,
                                          "latency_s": 0, "request": body, "response": resp,
                                          **({"request_sent": sent} if sent is not body else {})})
                        return
                data = json.dumps(sent).encode() if sent is not None else None
                headers = {"Content-Type": "application/json"}
                if go_remote:
                    headers["Authorization"] = "Bearer " + relay._remote_key
                if go_remote and relay.remote.get("max_calls"):
                    with relay._lock:
                        over = relay.n_remote >= int(relay.remote["max_calls"])
                        if not over:
                            relay.n_remote += 1
                    if over:
                        out = json.dumps({"error": {"message": f"PACT relay: remote call cap {relay.remote['max_calls']} "
                                                               "reached; not sent", "type": "call_cap"}}).encode()
                        self.send_response(400)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(out)))
                        self.end_headers()
                        self.wfile.write(out)
                        with relay._lock:
                            relay.n_refused += 1
                            relay.record({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "call_index": None,
                                          "path": self.path, "model_requested": asked, "model_served": None,
                                          "routed_to": "refused_cap", "status": 400, "latency_s": 0,
                                          "request": body, "response": json.loads(out)})
                        return
                base = relay.remote["base"] if go_remote else relay.upstream
                req = urllib.request.Request(base + self.path, data=data, method=method, headers=headers)
                t0 = time.time()
                try:
                    with (remote_opener if go_remote else opener).open(req, timeout=1800) as r:
                        status, out = r.status, r.read()
                except urllib.error.HTTPError as e:
                    status, out = e.code, e.read()
                except Exception as e:
                    status, out = 502, json.dumps({"error": repr(e)}).encode()
                latency = time.time() - t0
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
                if self.path.endswith(("/chat/completions", "/completions")):
                    try:
                        resp = json.loads(out)
                    except Exception:
                        resp = out.decode(errors="replace")
                    with relay._lock:
                        relay.n_calls += 1
                        relay.requested_models[str(asked)] = relay.requested_models.get(str(asked), 0) + 1
                        where = "remote" if go_remote else "local"
                        relay.routed[where] = relay.routed.get(where, 0) + 1
                        relay.record({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
                                      "call_index": relay.n_calls, "path": self.path,
                                      "model_requested": asked, "model_served": served,
                                      "routed_to": "remote" if go_remote else "local",
                                      "status": status, "latency_s": round(latency, 4),
                                      "request": body, "response": resp,
                                      **({"request_sent": sent} if sent is not body else {})})

            def do_POST(self):
                self._forward("POST")

            def do_GET(self):
                self._forward("GET")

        self._server = _Server(("127.0.0.1", port), Handler)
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

    def summary(self) -> dict:
        out = {"n_calls": self.n_calls, "model_requested_counts": self.requested_models,
               "model_served": self.served_model, "upstream": self.upstream}
        if self.remote:
            out["remote_calls_capped_count"] = self.n_remote
            out["remote_calls_refused_by_cap"] = self.n_refused
            out["remote"] = {k: v for k, v in self.remote.items()}
            out["routed_counts"] = self.routed
        if self.replay is not None:
            out["replay"] = self.replay.summary()
            out["routed_counts"] = self.routed
        if self.split_tool_calls:
            out["split_tool_calls"] = True
            out["requests_with_split_tool_calls"] = self.n_split
        return out
