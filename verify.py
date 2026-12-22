"""Check the public benchmark archive offline. Does not start vLLM or make requests."""
import hashlib
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
if not __debug__:
    sys.exit("Run without -O. Verification requires assertions.")
files = set()
for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
    digest, name = line.split("  ", 1)
    p = (root / name).resolve()
    assert p.is_relative_to(root) and p.is_file() and name not in files, name
    assert hashlib.sha256(p.read_bytes()).hexdigest() == digest, name
    files.add(name)
print(f"Verified {len(files)} file digests.", flush=True)


def run(directory, *args):
    subprocess.run([sys.executable, "-X", "utf8", "-B", *args], cwd=root / directory, check=True)


run("acceptance", "score.py", "--check")
run("validation", "score.py", "results", "--check")
run("validation", "check_quality.py", "results")
run("evidence", "verify.py")
run("live-rows", "verify.py")
run("history/final9", "verify_results.py")
print("All archived checks completed. See README.md for the scope of each check.")
