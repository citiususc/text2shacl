"""Focused regression suite for the highest-risk cross-component seams of the pipeline: real pipeline runs
(generate_with_state, recover_document, resume_with_interaction) with the strict scripted models, each asserting
one architectural contract where individually correct components interact (``focused_regression_checks``;
). No real model, no network, no input.

    python tests/end_to_end/test_focused_regressions.py [--only f01,f13]
"""

from __future__ import annotations

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.support.focused_regression_checks as focused_regression_checks_module  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    only = argv[argv.index("--only") + 1].split(",") if "--only" in argv else None
    if "--dump" in argv:  # the determinism suite's projection (``test_focused_regressions_determinism``)
        import json
        with open(argv[argv.index("--dump") + 1], "w", encoding="utf-8") as handle:
            json.dump(focused_regression_checks_module.projection(), handle, sort_keys=True, default=str)
        return 0
    started = time.perf_counter()
    focused_regression_checks_module.run_groups(check, only=only)
    passed = bool(CHECKS) and all(CHECKS)  # no check run is no evidence
    print(f"\n{time.perf_counter() - started:.1f}s")
    if not passed:
        print(f"\n{len(CHECKS) - sum(CHECKS)} failed")
    print(f"\n{len(CHECKS)} checks, {'all passed' if passed else 'FAILED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
