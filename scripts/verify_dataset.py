"""Prove the whole pipeline end-to-end WITHOUT a GPU: feed MBPP's own reference
solutions through the sandbox and reward, wrapped as if the model had emitted
them. Correct reference solutions should score ~1.0.

If most references DON'T score 1.0, your sandbox/setup/test wiring is wrong and
you must fix it BEFORE spending money on GPU training — a broken reward makes
GRPO learn nothing (or learn to game it).

    pip install datasets
    python scripts/verify_dataset.py --n 50
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets import load_dataset  # noqa: E402

from rewards import score_one  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=50, help="How many problems to check.")
    parser.add_argument("--split", default="train")
    args = parser.parse_args()

    raw = load_dataset("mbpp", split=args.split)
    scores, perfect = [], 0
    checked = 0
    for row in raw:
        tests = list(row.get("test_list") or [])
        if not tests:
            continue
        # Wrap the gold solution as a model would emit it, then score it on the
        # SAME tests the reward will use in training.
        wrapped = f"```python\n{row['code']}\n```"
        reward = score_one(wrapped, tests, setup=row.get("test_setup_code", "") or "")
        scores.append(reward)
        perfect += int(abs(reward - 1.0) < 1e-6)
        if reward < 1.0:
            print(f"[warn] task {row.get('task_id')}: reference scored {reward:+.2f}")
        checked += 1
        if checked >= args.n:
            break

    print("\n=== reference-solution sanity ===")
    print(f"checked      : {checked}")
    print(f"scored 1.0   : {perfect}/{checked} ({perfect / checked:.0%})")
    print(f"mean reward  : {statistics.mean(scores):+.3f}")
    print(
        "\nHealthy: the vast majority score 1.0. A few misses are usually MBPP "
        "problems needing imports/setup — inspect the warnings above."
    )


if __name__ == "__main__":
    main()
