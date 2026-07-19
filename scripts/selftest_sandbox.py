"""Zero-dependency sanity check of the sandbox + reward. No dataset, no GPU.

    python scripts/selftest_sandbox.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rewards import score_one  # noqa: E402

TESTS = ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"]

CASES = {
    "correct code (```python fence)": ("```python\ndef add(a, b):\n    return a + b\n```", 1.0),
    "wrong code (runs, fails tests)": ("```python\ndef add(a, b):\n    return a - b\n```", 0.0),
    "infinite loop (timeout)": ("```python\ndef add(a, b):\n    while True: pass\n```", -0.5),
    "syntax error (crash)": ("```python\ndef add(a, b) return a+b\n```", -0.5),
    "no code at all": ("I think the answer is a + b.", -1.0),
    "reasoning then final block": (
        "Let me think... first I'll add them.\n```python\ndef add(a, b):\n    return a + b\n```",
        1.0,
    ),
}


def main() -> None:
    ok = True
    for name, (text, expected) in CASES.items():
        got = score_one(text, TESTS, timeout_s=2.0)
        status = "PASS" if abs(got - expected) < 1e-6 else "FAIL"
        if status == "FAIL":
            ok = False
        print(f"[{status}] {name:34s} reward={got:+.2f} (expected {expected:+.2f})")
    print("\nAll good — sandbox + reward behave correctly." if ok else "\nSomething is off.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
