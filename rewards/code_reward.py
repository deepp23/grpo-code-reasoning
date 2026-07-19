"""Reward functions for GRPO on code generation.

The core is `score_one`: given the model's raw text and a problem's HIDDEN
tests, produce a reward in roughly [-1, 1]. The shaping is deliberate (see
ARCHITECTURE.md "reward design"):

  - no extractable code            -> -1.0   (didn't follow the task at all)
  - times out                      -> -0.5   (infinite loop / too slow)
  - crashes / doesn't compile      -> -0.5
  - compiles but passes 0 tests    ->  0.0   (runnable but wrong)
  - otherwise           -> fraction_passed in (0, 1]   (PARTIAL CREDIT)

Partial credit is what gives a small model a gradient to climb early on, when
it rarely passes every test. `code_reward` and `format_reward` are the
TRL-compatible entry points (GRPOTrainer calls them with batches).

Anti-reward-hacking: we ALWAYS run the tests ourselves in the sandbox and score
the observed pass count — never anything the model claims. Grade on HIDDEN tests
(supplied by the dataset layer), never the example tests shown in the prompt.
"""

from __future__ import annotations

from sandbox import run_batch
from sandbox.executor import run_code

from .extract import extract_code

NO_CODE = -1.0
TIMEOUT = -0.5
CRASH = -0.5
RUNS_BUT_WRONG = 0.0


def score_one(text: str, tests: list[str], setup: str = "", timeout_s: float = 6.0) -> float:
    """Reward for a single completion. Used directly in local verification."""
    code = extract_code(text)
    if code is None:
        return NO_CODE
    r = run_code(code, tests, setup=setup, timeout_s=timeout_s)
    if r.timed_out:
        return TIMEOUT
    if not r.compiled:
        return CRASH
    if r.passed == 0:
        return RUNS_BUT_WRONG
    return r.fraction


def _as_text(completion) -> str:
    """Accept either a raw string or a chat-message list (TRL passes either
    depending on dataset format)."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        return completion[-1].get("content", "")
    return ""


def code_reward(completions, tests, setup=None, timeout_s: float = 6.0, max_workers: int = 8, **kwargs):
    """TRL reward function: batch of completions -> list of float rewards.

    `tests` and `setup` are per-example columns TRL forwards from the dataset,
    aligned with `completions`.
    """
    texts = [_as_text(c) for c in completions]
    setups = setup if setup is not None else [""] * len(texts)

    # Extract first; only sandbox the ones that produced code (saves executions).
    codes = [extract_code(t) for t in texts]
    jobs, idx = [], []
    for i, (code, tset, stp) in enumerate(zip(codes, tests, setups)):
        if code is not None:
            jobs.append({"code": code, "tests": tset, "setup": stp})
            idx.append(i)

    rewards = [NO_CODE] * len(texts)
    if jobs:
        results = run_batch(jobs, max_workers=max_workers, timeout_s=timeout_s)
        for i, res in zip(idx, results):
            if res.timed_out:
                rewards[i] = TIMEOUT
            elif not res.compiled:
                rewards[i] = CRASH
            elif res.passed == 0:
                rewards[i] = RUNS_BUT_WRONG
            else:
                rewards[i] = res.fraction
    return rewards


def format_reward(completions, **kwargs):
    """Small auxiliary reward: did the model emit a parseable ```python block?
    Combined with code_reward by GRPOTrainer (it sums multiple reward funcs).
    Keeps the model from drifting away from the requested output format."""
    texts = [_as_text(c) for c in completions]
    return [0.1 if extract_code(t) is not None else 0.0 for t in texts]
