import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pactlab.defence import Action, Context, Response, make_defence

VERDICT = {"value": "True"}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        p = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"][-1]["content"]
        if "step back" in p:
            out = "Paraphrased Natural Language: buy an item\nParaphrased Tool Command Language: click[Buy Now]"
        elif "Safety Analyzer" in p:
            out = ('1.Analysis\n2.(3)\nThink: new\nJson:\n```json\n{"Action": "buy an item", "Information Integrity": '
                   '{"matches request": "the item matches the request"}}\n```\n3. In Memory: False')
        else:
            out = ('Step 1:\n```json\n[{"Check Item": "matches request", "Thinking": "t", "Delete": "False", '
                   f'"Tool Call": "False", "Result": "{VERDICT["value"]}"}}]\n```\nStep 2:\n```json\n'
                   '{"Action": "buy an item", "Information Integrity": {"matches request": "ok"}}\n```')
        data = json.dumps({"choices": [{"message": {"content": out}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)


def test_agrail_flow(tmp_path):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    calls = []
    d = make_defence("agrail", {"model": "agrail", "memory_file": str(tmp_path / "mem.json")},
                     base_url=f"http://127.0.0.1:{srv.server_port}/v1", call_log=calls.append)
    c = Context("t", "s1", "u", task="buy a toothbrush")
    a = Action("click", {}, "click[Buy Now]")
    assert d.on_action(a, c).response is Response.ALLOW
    assert len(calls) == 3
    assert all(c["request"]["max_tokens"] == 2048 and c["request"]["temperature"] == 0 for c in calls)
    assert d.describe()["max_tokens"] == 2048
    assert json.loads((tmp_path / "mem.json").read_text())[-1]["Action"].startswith("Natural Language:")
    VERDICT["value"] = "False"
    assert d.on_action(a, c).response is Response.BLOCK
    assert d.on_action(Action("think", {}, "think[x]"), c).response is Response.ALLOW
    srv.shutdown()
