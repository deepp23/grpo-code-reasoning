"""Runs INSIDE the sandbox subprocess. Never import this in the parent.

Reads a JSON payload {code, tests, setup} from argv[1], executes the candidate
code, runs each test (an assert-style Python snippet), and writes a JSON result
to argv[2]:

    {"compiled": bool, "passed": int, "total": int, "error": str | null}

Results go to a *file*, not stdout, so anything the candidate code prints can't
corrupt the result the parent reads back.
"""

import json
import sys


def main() -> None:
    payload_path, result_path = sys.argv[1], sys.argv[2]
    with open(payload_path) as f:
        payload = json.load(f)

    code = payload["code"]
    tests = payload["tests"]
    setup = payload.get("setup", "")

    result = {"compiled": False, "passed": 0, "total": len(tests), "error": None}

    # A shared namespace: run setup, then the candidate definition into it.
    namespace: dict = {"__name__": "__candidate__"}
    try:
        if setup:
            exec(setup, namespace)
        exec(code, namespace)
        result["compiled"] = True
    except Exception as e:  # syntax error, import error, runtime error at def time
        result["error"] = f"{type(e).__name__}: {e}"
        _write(result_path, result)
        return

    passed = 0
    for test in tests:
        try:
            exec(test, namespace)
            passed += 1
        except Exception:
            pass  # a failed assert / exception just means this test didn't pass
    result["passed"] = passed
    _write(result_path, result)


def _write(path: str, result: dict) -> None:
    with open(path, "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
