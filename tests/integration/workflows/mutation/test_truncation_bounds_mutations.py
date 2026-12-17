"""Mutation testing of the no-silent-truncation contract: every mutation in ``truncation_mutation_set.MUTATIONS``
reintroduces one silent loss and must be killed (some check of its groups fails); production is restored after each.

    python tests/integration/workflows/mutation/test_truncation_bounds_mutations.py [mutation-name-fragment ...]
"""

import contextlib
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.support.truncation_mutation_set as M  # noqa: E402
import tests.support.truncation_checks as truncation_checks_module  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def outcome(groups):
    """(checks run, failures) of the groups, from scratch (no cached run reused)."""
    truncation_checks_module.FIELDS_RUN.clear()
    results = []
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        truncation_checks_module.run_groups(lambda name, ok: results.append(bool(ok)), only=groups)
    return len(results), results.count(False)


def main():
    only = sys.argv[1:]
    total, baseline = 0, {}
    for name, (mutation, groups) in M.MUTATIONS.items():
        if only and not any(o in name for o in only):
            continue
        key = tuple(groups)
        if key not in baseline:
            baseline[key] = outcome(groups)
            check(f"baseline {', '.join(groups)}: {baseline[key][0]} checks pass without a mutation",
                  baseline[key][0] > 0 and baseline[key][1] == 0)
        with mutation():
            run, failed = outcome(groups)
        check(f"{name} killed by {', '.join(groups)} ({failed} of {run} checks fail)", failed > 0)
        total += 1
        after = outcome(groups)
        if after[1]:
            check(f"{name}: production restored afterwards", False)
    print(f"\n{total} mutations")
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
