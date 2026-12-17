"""Mutation testing of the focused regression suite: every mutation in ``focused_regression_mutation_set.MUTATIONS``
breaks one cross-component seam of the pipeline and must be killed (some check of its named groups fails). Groups
``fNN`` are the focused regression groups (``focused_regression_checks``); ``S23:``/``S25:``/``S26:``/``S27:``/``S28:``/``S29:`` name the existing
suite group that already owns a seam the focused suite deliberately does not duplicate. Production is restored after each.

    python tests/end_to_end/mutation/test_focused_regressions_mutations.py [mutation-name-fragment...]
"""

import contextlib
import io
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.support.focused_regression_checks as focused_regression_checks_module  # noqa: E402
import tests.support.focused_regression_mutation_set as M  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def _external(suite, group, collect):
    if suite == "S23":
        import tests.support.expected_pipeline_corpus as corpus
        corpus.run_corpus(collect, only=[group])
        if group == "E2E-16B":
            from tests.support.compiled_failure_checks import rejected_compiled_route
            rejected_compiled_route(collect)
    elif suite == "S25":
        import tests.support.assumptions_reviews_checks as assumptions_reviews_checks_module
        assumptions_reviews_checks_module.run_groups(collect, only=[group], fresh=True)
    elif suite == "S26":
        import tests.support.review_presentation_checks as review_presentation_checks_module
        review_presentation_checks_module.run_groups(collect, only=[group], fresh=True)
    elif suite == "S27":
        import tests.support.truncation_checks as truncation_checks_module
        truncation_checks_module.run_groups(collect, only=[group])
    elif suite == "S28":
        import tests.support.lifecycle_checks as lifecycle_checks_module
        lifecycle_checks_module.reset()
        lifecycle_checks_module.run_lifecycle(collect, only=[group])
    elif suite == "S29":
        import tests.support.redundancy_checks as redundancy_checks_module
        redundancy_checks_module.run_groups(collect, only=[group])
    else:
        raise ValueError(suite)


CRASH_MARKERS = ("crashed", "ran without crashing", "crash:")


def outcome(groups):
    """{group: [(check name, passed)]} of each declared group, run separately from scratch."""
    found = {}
    for spec in groups:
        results = []

        def collect(name, ok):
            results.append((name, bool(ok)))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                if ":" in spec:
                    _external(*spec.split(":", 1), collect)
                else:
                    focused_regression_checks_module.run_groups(collect, only=[spec])
            except Exception as exc:  # noqa: BLE001 - recorded as a crash, never as an invariant failure
                results.append((f"crashed: {type(exc).__name__}: {exc}", False))
        found[spec] = results
    return found


def failing(results):
    """(invariant failures, crash failures) of one group's results."""
    failed = [name for name, ok in results if not ok]
    crashes = [name for name in failed if any(marker in name for marker in CRASH_MARKERS)]
    return [name for name in failed if name not in crashes], crashes


def main():
    only = sys.argv[1:]
    started = time.perf_counter()
    total, baseline, own, external = 0, {}, 0, 0
    for name, (mutation, groups) in M.MUTATIONS.items():
        if only and not any(o in name for o in only):
            continue
        for group in groups:
            if group not in baseline:
                results = outcome([group])[group]
                baseline[group] = results
                check(f"baseline {group}: {len(results)} checks pass without a mutation",
                      results and all(ok for _, ok in results))
        os.environ["S30_ACTIVE_MUTATION"] = name  # f18's fresh interpreters apply the same mutation
        try:
            with mutation():
                found = outcome(groups)
        finally:
            os.environ.pop("S30_ACTIVE_MUTATION", None)
        per_group = {g: failing(r) for g, r in found.items()}
        killers = {g: inv for g, (inv, _) in per_group.items() if inv}
        crashes = {g: cr for g, (_, cr) in per_group.items() if cr}
        detail = "; ".join(f"{g}: {len(v)} ({v[0][:90]})" for g, v in killers.items()) or "SURVIVED"
        if crashes:
            detail += f" [crashes in {', '.join(crashes)}]"
        check(f"{name} killed by an invariant failure — {detail}", bool(killers))
        total += 1
        own += all(":" not in g for g in groups)
        external += any(":" in g for g in groups)
    own_groups = sorted({g for _, groups in M.MUTATIONS.values() for g in groups if ":" not in g})
    after = outcome(own_groups)
    check(f'restored: the groups pass again after every mutation ({sum(len(r) for r in after.values())} checks)', all(ok for r in after.values() for _, ok in r))
    print(f"\n{total} mutations ({own} killed by focused regression groups, {external} by the existing suite that owns the seam)")
    print(f"\n{time.perf_counter() - started:.1f}s")
    passed = bool(CHECKS) and all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if passed else 'FAILED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
