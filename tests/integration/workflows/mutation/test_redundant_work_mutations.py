"""Mutation testing of the redundant-work contract: every mutation in ``redundancy_mutation_set.MUTATIONS``
reintroduces one way an optimization can be wrong (a key looser than the exact text, a stored failure, a leaking scope,
a shared or wrong reused value, an unscoped run) or removes work the policy requires (a cache by role and constraint, an
exact-input LLM cache over a deliberate round, a skipped retry, revision, draft, presentation; a changed prompt), and
must be killed (some check of its groups fails); production is restored after each.

    python tests/integration/workflows/mutation/test_redundant_work_mutations.py [mutation-name-fragment ...]
"""

import contextlib
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.support.redundancy_mutation_set as M  # noqa: E402
import tests.support.redundancy_checks as redundancy_checks_module  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def outcome(groups, report=False):
    """(checks run, failures) of the groups, from scratch. ``report``: name each failing check (a run without a
    mutation must never fail: its failures are diagnosed, not only counted)."""
    results = []
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        redundancy_checks_module.run_groups(lambda name, ok: results.append((name, bool(ok))), only=groups)
    if report:
        for name, ok in results:
            if not ok:
                print(f"     failing without a mutation: {name}")
    return len(results), [ok for _, ok in results].count(False)


def main():
    only = sys.argv[1:]
    total, baseline = 0, {}
    for name, (mutation, groups) in M.MUTATIONS.items():
        if only and not any(o in name for o in only):
            continue
        key = tuple(groups)
        if key not in baseline:
            baseline[key] = outcome(groups, report=True)
            check(f"baseline {', '.join(groups)}: {baseline[key][0]} checks pass without a mutation",
                  baseline[key][0] > 0 and baseline[key][1] == 0)
        with mutation():
            run, failed = outcome(groups)
        check(f"{name} killed by {', '.join(groups)} ({failed} of {run} checks fail)", failed > 0)
        total += 1
        after = outcome(groups, report=True)
        if after[1]:
            check(f"{name}: production restored afterwards", False)
    print(f"\n{total} mutations")
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
