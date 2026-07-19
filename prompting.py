"""Shared prompt construction — used by data prep, training, and eval so the
model always sees the same format. (Same discipline as the medical project:
train/eval format drift silently wrecks results.)
"""

from __future__ import annotations

SYSTEM = (
    "You are an expert Python programmer. Solve the problem carefully. "
    "You may reason step by step first, but your final answer MUST be a single "
    "self-contained Python solution inside one ```python code block."
)


def build_prompt(description: str, example_test: str | None) -> list[dict]:
    """Return chat messages [system, user]. `example_test` is ONE visible test
    to clarify the expected signature — the graded (hidden) tests are never
    shown here."""
    lines = [f"Problem:\n{description.strip()}"]
    if example_test:
        lines.append(
            "Example of how it will be called:\n"
            f"```python\n{example_test.strip()}\n```"
        )
    lines.append("Write your solution in a single ```python block.")
    user = "\n\n".join(lines)
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
    ]
