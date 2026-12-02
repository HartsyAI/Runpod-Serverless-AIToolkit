"""Starts the worker and, if the worker process dies unexpectedly, starts it once more in the same pod.

The second start does not train again. It finds that a trainer had already been started, uploads whatever is still on
the pod's disk, and reports the run. This only helps while the pod itself is alive: a pod restart wipes the disk.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

# 0 completed, 10 failed or cancelled, 11 could not start. Anything else, Python's own 1 for a crash included, is the
# process dying on its own.
EXPECTED_EXIT_CODES = {0, 10, 11}
MAX_STARTS = 2


def main() -> int:
    worker = str(Path(__file__).with_name("worker.py"))
    code = 1
    for start in range(1, MAX_STARTS + 1):
        code = subprocess.call([sys.executable, "-u", worker])
        if code in EXPECTED_EXIT_CODES:
            return code
        print(f"[entrypoint] the worker process ended with code {code} (start {start} of {MAX_STARTS})", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
