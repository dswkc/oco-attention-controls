"""Exercise both transfer hosts offline. Use --oco for the upstream solver."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oco", action="store_true", help="Also test 15 methods on BBOB. Downloads two pinned OCO files if missing.")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use a non-optimized interpreter with assertions enabled.")
    subprocess.run([sys.executable, "-B", "-c", "from experiment import preflight; preflight()"],
                   cwd=ROOT / "transfer", check=True)
    if args.oco:
        program = """
from experiment import run3, smoke
smoke()
rows, traces, _ = run3((1, 5, 16, 300, 0))
assert len(rows) == len(traces) == 15
assert len(set(row[6] for row in rows)) == 15
for row in sorted(rows, key=lambda x: x[6]):
    print(f'{row[6]:12s} hit={row[12]} capped calls={row[13]}')
print('Matched single-start smoke test passed. This is not a performance estimate.')
"""
        subprocess.run([sys.executable, "-B", "-c", program],
                       cwd=ROOT / "base/inputs/study", check=True)
