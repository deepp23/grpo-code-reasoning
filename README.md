# GRPO Code Reasoning

Train a small code model with **GRPO** (reinforcement fine-tuning) to write
Python that passes unit tests. The reward is objective — code runs in a sandbox
against hidden tests — so the model learns by *doing and being graded*, not by
copying answers. This is the DeepSeek-R1-style recipe at small scale.

## Status

| Part | State |
|---|---|
| Sandbox (safe execution) | ✅ built + verified locally |
| Reward function (shaped, anti-hacking) | ✅ built + verified locally |
| MBPP data loader (visible/hidden test split) | ✅ built |
| GRPO training loop (QLoRA + vLLM) | ✅ scaffolded — needs a CUDA GPU |
| pass@k evaluation | ✅ scaffolded — needs a CUDA GPU |

The foundation runs on your laptop with **zero GPU cost**. Prove it before renting anything.

## Build order (deliberate — save money)

1. **Sandbox + reward first, on CPU.** Already done and verified:
   ```bash
   python scripts/selftest_sandbox.py    # zero deps: correct/wrong/timeout/crash
   python scripts/verify_fixture.py      # real MBPP references score 1.0 (offline)
   ```
2. **Verify against the full dataset** (needs `datasets`):
   ```bash
   pip install -e .
   python scripts/verify_dataset.py --n 100   # references should mostly score 1.0
   ```
3. **Only then** rent a GPU and train (below).

## Train (CUDA GPU)

```bash
pip install -e '.[train]'
python train/train_grpo.py --config configs/grpo_qwen_coder.yaml
```

Watch the `reward` value in the logs — it should trend **up**. Flat = no signal
(base too weak or reward mis-wired; re-run step 2).

## Evaluate (the before/after chart)

```bash
pip install -e '.[eval]'
python eval/pass_at_k.py --model Qwen/Qwen2.5-Coder-3B-Instruct --k 1 --n 200  # base
python eval/pass_at_k.py --model outputs/qwen-coder-grpo          --k 1 --n 200  # trained
```

The gap between the two `pass@1` numbers is your result. For a contamination-safe
headline, also run against LiveCodeBench.

## How the pieces fit

```
data/load_mbpp.py   problem + HIDDEN tests  ─┐
                                             │
train/train_grpo.py ── GRPOTrainer ──> model generates G attempts per problem
                                             │
rewards/code_reward.py ── extract code ──> sandbox/ runs it vs hidden tests
                                             │
                          reward = fraction of tests passed (partial credit)
                                             │
                    GRPO nudges model toward above-average attempts
```

## Why it's built this way

- **Sandbox is isolated** (subprocess + timeout + memory cap) because you're
  running untrusted, model-generated code thousands of times. See
  `sandbox/executor.py` for the isolation tiers (and how to upgrade to
  Docker/nsjail).
- **Reward gives partial credit** so a weak model has a gradient to climb.
- **Visible vs. hidden test split** stops the model hard-coding the examples —
  the #1 reward hack. See `data/load_mbpp.py`.
- **We always run the tests ourselves** and never trust the model's claims.
- **vLLM for generation** during training because in RL, generation — not the
  weight update — dominates cost.

## Layout

| Path | What |
|---|---|
| `sandbox/` | safe code execution (executor, parallel pool) |
| `rewards/` | code extraction + shaped reward functions |
| `data/load_mbpp.py` | MBPP → prompts + hidden tests |
| `prompting.py` | shared prompt format (train == eval) |
| `train/train_grpo.py` | GRPO loop (QLoRA + vLLM) |
| `eval/pass_at_k.py` | pass@k, base vs trained |
| `scripts/` | local verification (no GPU) |
| `configs/` | training config |

## Compute & cost

Small base (1.5B–3B) + a few thousand MBPP/APPS problems on one A100/H100:
hours to ~1–2 days of GPU time, tens to low-hundreds of dollars. Start with
`train_limit` set low and `max_steps` capped to confirm the reward rises, then
scale.
