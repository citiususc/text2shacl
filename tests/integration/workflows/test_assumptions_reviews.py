"""Assumptions and Reviews: only genuine, unresolved, material uncertainty. The canonical corpus of
over the real orchestration (``assumptions_reviews_checks``). No real
model, no network, no input.

    python tests/integration/workflows/test_assumptions_reviews.py [--only g03,g07]
"""

from __future__ import annotations

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.support.assumptions_reviews_checks as assumption_checks  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    only = argv[argv.index("--only") + 1].split(",") if "--only" in argv else None
    if "--dump" in argv:  # the determinism suite's projection (``test_assumptions_reviews_determinism``)
        import json
        with open(argv[argv.index("--dump") + 1], "w", encoding="utf-8") as handle:
            json.dump(assumption_checks.projection(), handle, sort_keys=True, default=str)
        return 0
    started = time.perf_counter()
    assumption_checks.run_groups(check, only=only)
    passed = all(CHECKS)
    print(f"\n{time.perf_counter() - started:.1f}s")
    print(f"{len(CHECKS)} checks, {'all passed' if passed else 'FAILED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
