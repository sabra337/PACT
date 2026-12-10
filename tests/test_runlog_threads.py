import gzip
import json
import shutil
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pactlab.runlog import RunRecorder


def test_concurrent_log_call_keeps_gzip_valid():
    with RunRecorder(experiment="TEST", phase="test", config={}, step="threads", allow_dirty=True) as run:
        def work(t):
            for i in range(300):
                run.log_call({"thread": t, "i": i, "pad": "x" * (i % 97) * 20})
        ts = [threading.Thread(target=work, args=(t,)) for t in range(8)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        d = run.dir
    recs = [json.loads(line) for line in gzip.open(d / "calls.jsonl.gz", "rt")]
    assert len(recs) == 8 * 300
    assert {(r["thread"], r["i"]) for r in recs} == {(t, i) for t in range(8) for i in range(300)}
    shutil.rmtree(d)
