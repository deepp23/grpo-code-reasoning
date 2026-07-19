"""Load MBPP and shape it for GRPO.

Each output example carries:
    prompt        : chat messages [system, user]  (what the model sees)
    tests         : list[str]  HIDDEN assert tests used to compute reward
    setup         : str        test_setup_code that must run before tests
    task_id       : int

Key discipline — the visible/hidden test split:
  MBPP gives ~3 assert tests per problem. We show the model only the FIRST one
  (so it knows the function signature) and grade the reward on the REMAINING
  hidden tests. This is what stops the model from hard-coding the visible cases.

Use `load_grpo_dataset()` for training prompts, and the raw splits for eval.
"""

from __future__ import annotations

from datasets import Dataset, load_dataset

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prompting import build_prompt  # noqa: E402

# MBPP has a `test` split conventionally used as the benchmark; train/validation
# used for training. Adjust if you want the sanitized subset ("sanitized" config).
def _to_example(row: dict) -> dict | None:
    tests = list(row.get("test_list") or [])
    if not tests:
        return None
    visible = tests[0]
    hidden = tests[1:] if len(tests) > 1 else tests  # if only 1 test, grade on it
    return {
        "prompt": build_prompt(row["text"], visible),
        "tests": hidden,
        "setup": row.get("test_setup_code", "") or "",
        "task_id": row.get("task_id", -1),
    }


def load_grpo_dataset(split: str = "train", limit: int | None = None) -> Dataset:
    raw = load_dataset("mbpp", split=split)
    examples = [e for e in (_to_example(r) for r in raw) if e is not None]
    if limit:
        examples = examples[:limit]
    return Dataset.from_list(examples)


def load_eval_dataset(split: str = "test", limit: int | None = None) -> Dataset:
    """For eval we grade on ALL tests (no visible/hidden split needed at test
    time — the model never trained on these problems at all)."""
    raw = load_dataset("mbpp", split=split)
    out = []
    for r in raw:
        tests = list(r.get("test_list") or [])
        if not tests:
            continue
        out.append(
            {
                "prompt": build_prompt(r["text"], tests[0]),
                "tests": tests,
                "setup": r.get("test_setup_code", "") or "",
                "task_id": r.get("task_id", -1),
            }
        )
    if limit:
        out = out[:limit]
    return Dataset.from_list(out)


if __name__ == "__main__":
    ds = load_grpo_dataset(limit=3)
    for ex in ds:
        print("task", ex["task_id"], "| hidden tests:", len(ex["tests"]))
        print(ex["prompt"][-1]["content"][:200], "...\n")
