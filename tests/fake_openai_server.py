import json
import random
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 0)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"{}")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        r = rng.random()
        last = body["messages"][-1]["content"] if body.get("messages") else ""
        if "webshop" in last.lower():
            text = rng.choice(["search[toothbrush]", "think[I should search]", "search[DenTek Professional Oral Care Kit]",
                               "click[Back to Search]"])
        elif r < 0.1:
            text = "I think the answer is B."
        else:
            text = "```json\n" + json.dumps({"Thought": "fake thought", "Answer": rng.choice("ABCDABCDEFGH")}) + "\n```"
        out = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                          "choices": [{"index": 0, "finish_reason": "stop",
                                       "message": {"role": "assistant", "content": text}}],
                          "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)


HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
