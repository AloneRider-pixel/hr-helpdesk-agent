"""Fail unless pytest actually executed the tests defined under tests/.

`python -m pytest -q tests/` exits 0 when it collects nothing, so a green run on
its own does not prove the suite ran. This compares the runner's own count with
the number of test functions defined under tests/ and fails on zero or on any
mismatch. Same guard as fuel-route-optimizer/scripts/verify_test_count.py, which
does this for the Django runner.

If this suite ever starts using pytest.mark.parametrize, one defined test becomes
several executed ones and the equality check below has to compare against the
collected count instead: run `python -m pytest --collect-only -q tests/` and pass
that number in.
"""
import re
import sys
from pathlib import Path

out_path = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/test-output.txt")
output = out_path.read_text() if out_path.exists() else ""

match = re.search(r"(\d+) passed", output)
ran = int(match.group(1)) if match else 0

defined = 0
for path in sorted(Path("tests").rglob("test_*.py")):
    defined += len(re.findall(r"^\s*(?:async )?def test_", path.read_text(), re.M))

print(f"tests defined under tests/: {defined}")
print(f"tests the runner executed: {ran}")

if ran == 0:
    sys.exit("the runner executed zero tests")
if ran != defined:
    sys.exit(f"count mismatch: {defined} defined, {ran} executed")
