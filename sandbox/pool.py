"""Run many candidates through the sandbox concurrently.

In GRPO you grade a whole group of attempts per problem, per step — hundreds of
executions per training step. Each execution is its own subprocess and spends
most of its time waiting, so a thread pool of `run_code` calls parallelizes them
cheaply (the GIL is released while waiting on the subprocess).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from .executor import ExecResult, run_code


def run_batch(
    jobs: list[dict],
    max_workers: int = 8,
    timeout_s: float = 6.0,
    memory_mb: int = 2048,
) -> list[ExecResult]:
    """Each job is {"code": str, "tests": list[str], "setup": str (optional)}.
    Returns results in the same order as `jobs`.
    """

    def _one(job: dict) -> ExecResult:
        return run_code(
            job["code"],
            job["tests"],
            setup=job.get("setup", ""),
            timeout_s=timeout_s,
            memory_mb=memory_mb,
        )

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(_one, jobs))
