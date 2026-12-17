"""Redundant work: only work the current architecture proves redundant is eliminated — within one run, the
exact result of a deterministic SPARQL inspection of the same exact text (``text2shacl.runtime.exact_reuse``) — and every repeat the
policy asks for stays (``redundancy_checks``). Functional outputs and model work are compared with the baseline the tree
had before any production change. No real model, no network, no input.

    python tests/integration/workflows/test_redundant_work.py [--only r01,g05]
"""

from __future__ import annotations

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.support.redundancy_checks as redundancy_checks_module  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    only = argv[argv.index("--only") + 1].split(",") if "--only" in argv else None
    if "--dump" in argv:  # the determinism suite's projection (``test_redundant_work_determinism``)
        import json
        with open(argv[argv.index("--dump") + 1], "w", encoding="utf-8") as handle:
            json.dump(redundancy_checks_module.projection(), handle, sort_keys=True, default=str)
        return 0
    started = time.perf_counter()
    redundancy_checks_module.run_groups(check, only=only)
    passed = all(CHECKS)
    print(f"\n{time.perf_counter() - started:.1f}s")
    if not passed:
        print(f"\n{len(CHECKS) - sum(CHECKS)} failed")
    print(f"\n{len(CHECKS)} checks, {'all passed' if passed else 'FAILED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
