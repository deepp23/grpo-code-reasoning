"""Safely execute untrusted, model-generated code against unit tests.

Each candidate runs in a SEPARATE short-lived Python process with:
  - a wall-clock timeout (kills infinite loops),
  - a CPU-time limit and a memory cap (best-effort, via OS resource limits),
  - a fresh temp working directory.

This is the "practical starting point" tier of isolation (see ARCHITECTURE.md).
It stops the common failure modes — infinite loops, memory bombs, accidental
file writes in your project — but it is NOT a security boundary against a
determined adversary: a subprocess can still open sockets or read files it has
permission to. For untrusted-at-scale or hostile settings, run this same runner
inside a container (Docker) or a real sandbox (nsjail / gVisor). The design
keeps that swap localized to this file.
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

_RUNNER = str(Path(__file__).parent / "_runner.py")


@dataclass
class ExecResult:
    compiled: bool          # did the candidate define/run without erroring?
    passed: int             # number of tests that passed
    total: int              # number of tests attempted
    timed_out: bool
    error: str | None       # short error string if it crashed at definition time

    @property
    def fraction(self) -> float:
        return self.passed / self.total if self.total else 0.0


def _limit_resources(cpu_seconds: int, memory_mb: int):
    """Returned as preexec_fn: applied in the child after fork, before exec.

    Wrapped in try/except per-limit because some limits (notably RLIMIT_AS on
    macOS) may be unsupported; the wall-clock timeout below is the real
    backstop regardless.
    """

    def _apply():
        for res, soft in (
            (resource.RLIMIT_CPU, cpu_seconds),
            (getattr(resource, "RLIMIT_AS", None), memory_mb * 1024 * 1024),
            (getattr(resource, "RLIMIT_DATA", None), memory_mb * 1024 * 1024),
        ):
            if res is None:
                continue
            try:
                resource.setrlimit(res, (soft, soft))
            except (ValueError, OSError):
                pass

    return _apply


def run_code(
    code: str,
    tests: list[str],
    setup: str = "",
    timeout_s: float = 6.0,
    memory_mb: int = 2048,
) -> ExecResult:
    """Execute `code`, run `tests` against it, return an ExecResult."""
    total = len(tests)
    with tempfile.TemporaryDirectory(prefix="sbx_") as tmp:
        payload_path = os.path.join(tmp, "payload.json")
        result_path = os.path.join(tmp, "result.json")
        with open(payload_path, "w") as f:
            json.dump({"code": code, "tests": tests, "setup": setup}, f)

        preexec = _limit_resources(int(timeout_s) + 1, memory_mb) if os.name == "posix" else None
        try:
            subprocess.run(
                [sys.executable, _RUNNER, payload_path, result_path],
                cwd=tmp,
                timeout=timeout_s,
                capture_output=True,
                preexec_fn=preexec,
            )
        except subprocess.TimeoutExpired:
            return ExecResult(False, 0, total, timed_out=True, error="timeout")

        if not os.path.exists(result_path):
            # process died before writing (e.g. hit the memory cap / was killed)
            return ExecResult(False, 0, total, timed_out=False, error="no_result")

        with open(result_path) as f:
            r = json.load(f)
        return ExecResult(
            compiled=r["compiled"],
            passed=r["passed"],
            total=r["total"],
            timed_out=False,
            error=r["error"],
        )


if __name__ == "__main__":
    # Zero-dependency smoke test — proves the sandbox works before any GPU spend.
    good = "def add(a, b):\n    return a + b"
    bad = "def add(a, b):\n    return a - b"
    loop = "def add(a, b):\n    while True:\n        pass"
    tests = ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"]

    print("correct  :", run_code(good, tests))
    print("wrong    :", run_code(bad, tests))
    print("infinite :", run_code(loop, tests, timeout_s=2.0))
    print("syntaxerr:", run_code("def add(a, b) return a+b", tests))
