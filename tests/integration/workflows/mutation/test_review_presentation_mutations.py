"""Mutation testing of the ReviewAgent presentation contract: every mutation of ``review_presentation_mutation_set``
must make
at least one check of the groups it names in ``review_presentation_checks`` fail, and the unmutated groups pass before
and after (the patches restore production). No real model.

    python tests/integration/workflows/mutation/test_review_presentation_mutations.py [--only M07,M16]
"""

from __future__ import annotations

import io
import os
import sys
import time
from contextlib import redirect_stderr, redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.support.review_presentation_checks as presentation_checks  # noqa: E402
from tests.support.review_presentation_mutation_set import MUTATIONS  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def outcome(groups, fresh=True):
    results = []
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        presentation_checks.run_groups(lambda name, ok: results.append((name, bool(ok))), only=groups, fresh=fresh)
    return results


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    only = argv[argv.index("--only") + 1].split(",") if "--only" in argv else None
    started = time.perf_counter()
    every = sorted({g for _, groups in MUTATIONS.values() for g in groups})
    baseline = outcome(every)
    check(f"unmutated: the {len(baseline)} checks of groups {', '.join(every)} pass", all(ok for _, ok in baseline))
    for name, (mutation, groups) in MUTATIONS.items():
        if only and not any(name.startswith(prefix + " ") for prefix in only):
            continue
        with mutation():
            results = outcome(groups)
        killed = [n for n, ok in results if not ok]
        check(f"{name}: killed by {len(killed)} check(s) of {', '.join(groups)}"
              + (f" (first: {killed[0][:110]})" if killed else " — SURVIVED"), bool(killed))
    after = outcome(every)
    check("restored: the same groups pass again after every mutation", all(ok for _, ok in after))
    passed = all(CHECKS)
    print(f"\n{time.perf_counter() - started:.1f}s")
    print(f"{len(CHECKS)} checks, {'all passed' if passed else 'FAILED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
