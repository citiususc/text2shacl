"""Model-attempt lifecycle: every model attempt diagnostically reconstructible from Text2SHACL's own provenance
(``lifecycle_checks``) — which operation, which attempt, what came back, how it was judged, whether a retry was
allowed, whether it happened, and what followed. No real model, no network, no input.

    python tests/integration/workflows/test_model_attempt_lifecycle.py [--only l01,l10]
"""

from __future__ import annotations

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.support.lifecycle_checks as lifecycle  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    only = argv[argv.index("--only") + 1].split(",") if "--only" in argv else None
    if "--dump" in argv:  # the determinism suite's projection (``test_model_attempt_lifecycle_determinism``)
        import json
        with open(argv[argv.index("--dump") + 1], "w", encoding="utf-8") as handle:
            json.dump(lifecycle.lifecycle_projection(), handle, sort_keys=True, default=str)
        return 0
    started = time.perf_counter()
    lifecycle.run_lifecycle(check, only=only)
    passed = all(CHECKS)
    print(f"\n{time.perf_counter() - started:.1f}s")
    if not passed:
        print(f"\n{len(CHECKS) - sum(CHECKS)} failed")
    print(f"\n{len(CHECKS)} checks, {'all passed' if passed else 'FAILED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
