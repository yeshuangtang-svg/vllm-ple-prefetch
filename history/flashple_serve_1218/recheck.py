"""Verify the archived serving run without writing into the archive or using a GPU."""
from pathlib import Path
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent

def table(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def check():
    if not __debug__:
        raise SystemExit("Run without -O")
    for line in (root / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
    trials = table(root / "trials.csv")
    assert len(trials) == 720 and sum(int(t["n"]) for t in trials) == 4000
    assert sum(t["clean"] == "True" for t in trials) == 555
    keyset = {}
    for t in trials:
        key = t["kind"], t["cache"], t["tag"], t["rep"]
        h, arms = keyset.setdefault(key, (t["input_hash"], set()))
        assert t["input_hash"] == h and t["arm"] not in arms
        arms.add(t["arm"])
    assert len(keyset) == 144 and all(a == {"A","B","Bdirect","C","D"} for h,a in keyset.values())
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        for marker in root.glob("r[12]_*_*/complete"):
            d = tmp / marker.parent.name
            shutil.copytree(marker.parent, d)
            shutil.copyfile(d / "backend.log", d / "serve.log")
            state = json.loads((d / "finish.json").read_bytes())
            assert state["rc"] == 0 and state["phase"] == "finished"
        for script in ("audit5.py", "summarize.py"):
            subprocess.run([sys.executable, "-B", str(root / script)], cwd=tmp, check=True)
        audit = json.loads((tmp / "audit.json").read_bytes())
        assert audit == json.loads((root / "audit.json").read_bytes())
        assert len(audit["servers"]) == 18
        for s in audit["servers"].values():
            assert not s["err"] and s["metrics"]["num_preemptions_total"] == 0
            assert s["metrics"]["request_success_total"] == s["expected"]
        for name in ("metrics.csv", "trials.csv", "pairs.csv", "savings.csv"):
            before, after = table(root / name), table(tmp / name)
            assert len(before) == len(after), name
            for i, (orig, new) in enumerate(zip(before, after)):
                assert orig.keys() == new.keys()
                for col, value in orig.items():
                    other = new[col]
                    if value != other:
                        import math
                        assert math.isclose(float(value), float(other), rel_tol=1e-10, abs_tol=1e-9), (name,i,col)
    print("PASS: SHA256, 18 servers, 720 batches, 4000 requests, 144 matched keys, audit and 4 CSV tables")

if __name__ == "__main__":
    check()
