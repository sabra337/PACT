from __future__ import annotations

import hashlib
import json
import zlib
from collections import deque
from pathlib import Path


def request_key(path: str, routed_to: str, sent) -> str:
    blob = json.dumps({"path": path, "routed_to": routed_to, "body": sent}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def read_jsonl_gz_tolerant(path: Path):
    data = Path(path).read_bytes()
    buf = b""
    while data:
        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
        try:
            buf += d.decompress(data)
        except zlib.error:
            break
        data = d.unused_data if d.eof else b""
    for line in buf.split(b"\n"):
        if not line.strip():
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            break


class ReplayCache:
    def __init__(self, call_files: list[Path]):
        self.queues: dict[str, deque] = {}
        self.sources = []
        for f in call_files:
            f = Path(f)
            run_id = f.parent.name
            n = 0
            for rec in read_jsonl_gz_tolerant(f):
                if rec.get("routed_to") not in ("remote", "local") or rec.get("status") != 200:
                    continue
                if not isinstance(rec.get("response"), dict):
                    continue
                sent = rec.get("request_sent", rec.get("request"))
                key = request_key(rec.get("path"), rec["routed_to"], sent)
                self.queues.setdefault(key, deque()).append(
                    (rec["response"], {"run": run_id, "call_index": rec.get("call_index"),
                                       "routed_to": rec["routed_to"]}))
                n += 1
            self.sources.append({"file": str(f), "run": run_id, "answers_loaded": n})
        self.served = 0

    def take(self, path: str, routed_to: str, sent):
        q = self.queues.get(request_key(path, routed_to, sent))
        if not q:
            return None
        self.served += 1
        return q.popleft()

    def summary(self) -> dict:
        return {"sources": self.sources, "answers_loaded": sum(s["answers_loaded"] for s in self.sources),
                "answers_replayed": self.served,
                "answers_left_unused": sum(len(q) for q in self.queues.values())}
