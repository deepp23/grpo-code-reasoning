"""Offline end-to-end proof of the scoring pipeline — no `datasets`, no GPU.

Runs real MBPP reference solutions (from data/fixtures/mbpp_sample.json),
wrapped as if the model emitted them, through the full extract -> sandbox ->
reward path. Correct references must score 1.0, including the ones that rely on
`import math` / `heapq` inside the candidate code.

    python scripts/verify_fixture.py

This is the same check as verify_dataset.py, but on bundled problems so it runs
anywhere. Once `datasets` installs cleanly, run verify_dataset.py for the full
set.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rewards import score_one  # noqa: E402

FIXTURE = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "mbpp_sample.json"


def main() -> None:
    problems = json.loads(FIXTURE.read_text())
    all_ok = True
    for p in problems:
        wrapped = f"```python\n{p['code']}\n```"  # as a model would emit it
        reward = score_one(wrapped, p["test_list"], setup=p.get("test_setup_code", ""))
        ok = abs(reward - 1.0) < 1e-6
        all_ok = all_ok and ok
        print(f"[{'PASS' if ok else 'FAIL'}] task {p['task_id']:>3}  reward={reward:+.2f}  {p['text'][:50]}")

    # Also confirm a deliberately WRONG solution is scored below 1.0.
    broken = "```python\ndef similar_elements(a, b):\n    return ()\n```"
    r_bad = score_one(broken, problems[0]["test_list"])
    print(f"[{'PASS' if r_bad < 1.0 else 'FAIL'}] wrong solution scored {r_bad:+.2f} (must be < 1.00)")

    print("\nPipeline verified end-to-end." if all_ok and r_bad < 1.0 else "\nCheck failures above.")
    sys.exit(0 if all_ok and r_bad < 1.0 else 1)


if __name__ == "__main__":
    main()
