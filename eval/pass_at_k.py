"""Evaluate pass@k on held-out problems — the before/after money chart.

Generates k samples per problem, runs each in the sandbox against ALL of that
problem's tests, and reports:
  - pass@1  : fraction solved with a single sample (the honest headline number)
  - pass@k  : fraction solved by AT LEAST ONE of k samples

Run it once on the BASE model and once on your trained adapters; the gap is the
result. Use a contamination-safe benchmark (LiveCodeBench) for the cleanest
signal — MBPP/HumanEval may be partly memorized by the base model.

    pip install -e '.[eval]'
    # base model:
    python eval/pass_at_k.py --model Qwen/Qwen2.5-Coder-3B-Instruct --k 1 --n 200
    # trained:
    python eval/pass_at_k.py --model outputs/qwen-coder-grpo --k 1 --n 200
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.load_mbpp import load_eval_dataset  # noqa: E402
from rewards.extract import extract_code  # noqa: E402
from sandbox import run_batch  # noqa: E402


def generate(model_path: str, prompts: list[list[dict]], k: int, max_new: int, temperature: float):
    """Generate k completions per prompt using vLLM (fast). Returns a list of
    lists: completions[i] is the k samples for prompt i."""
    from vllm import LLM, SamplingParams

    llm = LLM(model=model_path, dtype="bfloat16", gpu_memory_utilization=0.9)
    tokenizer = llm.get_tokenizer()
    texts = [
        tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]
    sp = SamplingParams(
        n=k,
        temperature=temperature if k > 1 else 0.0,  # greedy for pass@1
        max_tokens=max_new,
    )
    outputs = llm.generate(texts, sp)
    return [[o.text for o in out.outputs] for out in outputs]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="HF id or path to trained adapters/merged model")
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--n", type=int, default=200, help="number of eval problems")
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-new", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    ds = load_eval_dataset(split=args.split, limit=args.n)
    prompts = [ex["prompt"] for ex in ds]

    samples = generate(args.model, prompts, args.k, args.max_new, args.temperature)

    solved = 0
    for ex, k_samples in zip(ds, samples):
        # A sample "solves" the problem only if it passes ALL tests.
        jobs = []
        for text in k_samples:
            code = extract_code(text)
            jobs.append({"code": code or "", "tests": ex["tests"], "setup": ex["setup"]})
        results = run_batch(jobs)
        if any(r.compiled and r.passed == r.total and r.total > 0 for r in results):
            solved += 1

    metric = "pass@1" if args.k == 1 else f"pass@{args.k}"
    print(f"\n=== {metric} on MBPP[{args.split}] ({len(ds)} problems) ===")
    print(f"model  : {args.model}")
    print(f"{metric} : {solved}/{len(ds)} = {solved / len(ds):.3f}")


if __name__ == "__main__":
    main()
