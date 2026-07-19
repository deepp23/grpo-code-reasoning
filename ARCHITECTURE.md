# Architecture & Design Notes

Train a small code model with GRPO so it writes Python that passes unit tests.
Reward = tests passed, measured by executing the code in a sandbox. This doc
covers the *why* behind the design and the failure modes it defends against.

## The GRPO loop (what actually happens each step)

1. For each problem, the model samples **G attempts** (`num_generations`, e.g. 8).
2. Each attempt is scored by the reward functions (run code vs. hidden tests).
3. Each attempt's **advantage** = its reward minus the group's mean reward
   (normalized). Above-average attempts get pushed up, below-average pushed down.
4. A **KL penalty** (`beta`) keeps the model near the frozen base so it can't
   drift into reward-gaming gibberish.
5. Only the **QLoRA adapters** update; the 4-bit base stays frozen.

The group-mean baseline is the key idea — it removes the need for a separate
value/critic model (that's what makes GRPO simpler and cheaper than PPO).

Note the hyperparameters that differ from supervised fine-tuning: **learning
rate is tiny** (~1e-6, RL is delicate) and **sampling temperature is high**
(~1.0, you *want* diverse attempts so some outscore others).

## The sandbox — isolation tiers

Running untrusted, model-generated code thousands of times needs isolation.
`sandbox/executor.py` implements the practical tier and is the single place to
upgrade:

- **Tier 1 (implemented):** separate subprocess + wall-clock timeout + CPU/memory
  limits + temp cwd. Stops infinite loops, memory bombs, stray file writes.
  Result is written to a file, not stdout, so candidate `print`s can't corrupt it.
  *Not* a security boundary against a hostile adversary (a subprocess can still
  open sockets / read permitted files).
- **Tier 2:** run the same `_runner.py` inside a throwaway Docker container.
- **Tier 3:** nsjail / gVisor for real syscall-level sandboxing.

Throughput matters: each GRPO step is G attempts × many tests = hundreds of
executions. `sandbox/pool.py` parallelizes with a thread pool (subprocesses are
wait-bound, so threads suffice).

## Reward design

Shaped, in roughly [-1, 1] (see `rewards/code_reward.py`):

| Outcome | Reward |
|---|---|
| no extractable code | -1.0 |
| timeout | -0.5 |
| crash / won't compile | -0.5 |
| runs but passes 0 tests | 0.0 |
| otherwise | fraction of tests passed (0, 1] |

**Partial credit is deliberate.** All-or-nothing rewards give a weak model all
zeros early on — no gradient to climb. Fraction-passed lets it improve from
2/10 → 5/10 and be rewarded for it.

## Reward hacking — the threats and defenses

Models optimize what you *measure*, not what you *mean*. Anticipated cheats:

| Hack | Defense (in this repo) |
|---|---|
| Hard-code the visible test cases | Grade on **hidden** tests only; show just one example test in the prompt (`data/load_mbpp.py`) |
| Claim success in text ("all tests passed!") | We **execute** and count ourselves; model text is never trusted (`rewards/code_reward.py`) |
| Infinite loop / hang to dodge a failing assert | Wall-clock timeout kills it → `TIMEOUT` reward (`sandbox/executor.py`) |
| Catch `SystemExit` / spawn threads to escape | The sandbox controls the process; a killed/crashed run scores as failure |
| Trivial solution passing weak tests | More/stronger hidden tests; partial credit still favors real solutions |

Documenting these — and showing which ones actually appeared in training — is
the most senior-signaling part of the write-up.

## Evaluation

`eval/pass_at_k.py` reports **pass@1** (single sample, greedy) and **pass@k**
(any of k samples solves it), for base vs. trained, on held-out problems.
Prefer **LiveCodeBench** for the headline number since MBPP/HumanEval may be
partly memorized by the base model (the contamination caveat).

## What carries over from a supervised project

QLoRA (4-bit base + LoRA adapters), the shared-prompting discipline
(`prompting.py`), and the "hold out a real test set" rule are identical. The new
parts are the RL loop (`GRPOTrainer`), the sandbox, and reward design.
