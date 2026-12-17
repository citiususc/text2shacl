"""Mutation testing of the expected-pipeline E2E campaign: every mutation of ``expected_pipeline_mutation_set`` (a
cross-stage authority/routing regression, or a blind spot of the E2E gate) must make at least one check of its named
scenarios fail, or a scenario crash. One check per mutation; the unmutated corpus is checked green first.

    python tests/end_to_end/mutation/test_expected_pipeline_mutations.py
"""

from __future__ import annotations

import io
import os
import sys
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.support.expected_pipeline_corpus as corpus  # noqa: E402
from tests.support.expected_pipeline_mutation_set import MUTATIONS  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def failures(scenario_ids) -> list:
    """The failing checks (or crashes) of ``scenario_ids`` run as they are now."""
    found = []

    def collect(name, condition):
        if not condition:
            found.append(name)

    with redirect_stdout(io.StringIO()):
        try:
            corpus.run_corpus(collect, only=scenario_ids)
            if "E2E-16B" in scenario_ids:
                from tests.support.compiled_failure_checks import rejected_compiled_route
                rejected_compiled_route(collect)
        except Exception as exc:  # noqa: BLE001 - a crash detects the mutation
            found.append(f"crash: {type(exc).__name__}: {exc}")
    return found


def main() -> int:
    named = sorted({sid for _, _, ids, _ in MUTATIONS for sid in ids})
    baseline = failures(named)
    check(f"baseline: the {len(named)} scenarios the mutations use are green unmutated ({baseline[:2]})", not baseline)
    for mid, name, ids, factory in MUTATIONS:
        with factory():
            found = failures(ids)
        check(f"{mid} {name}: detected by {', '.join(ids)} ({found[0][:110] if found else 'NOT DETECTED'})",
              bool(found))
    passed = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if passed else 'FAILED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
