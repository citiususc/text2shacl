"""Mutation testing of decision provenance: every mutation of ``provenance_mutation_set`` must make at least one
check of its named ``provenance_checks`` groups (or of its named scenarios) fail, or crash. The unmutated
groups are checked green first. One check per mutation.

    python tests/integration/persistence/mutation/test_decision_provenance_mutations.py [--only M01,M10]
"""

from __future__ import annotations

import io
import os
import sys
from contextlib import redirect_stderr, redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.support.expected_pipeline_corpus as corpus  # noqa: E402
import tests.support.provenance_checks as provenance  # noqa: E402
from tests.support.provenance_mutation_set import MUTATIONS  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def failures(groups, scenarios) -> list:
    """The failing checks (or crashes) of ``groups`` and ``scenarios``, run afresh as the code is now."""
    found = []

    def collect(name, condition):
        if not condition:
            found.append(name)

    provenance.reset()
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        try:
            if groups:
                provenance.run_provenance(collect, only=groups)
            if scenarios:
                corpus.run_corpus(collect, only=scenarios)
                if "E2E-01" in scenarios:
                    state = corpus.LAST["E2E-01"].state
                    collect("clean Core provenance creates no Review or Assumption",
                            not state.get("semantic_reviews") and not state.get("semantic_assumptions"))
        except Exception as exc:  # noqa: BLE001 - a crash detects the mutation
            found.append(f"crash: {type(exc).__name__}: {exc}")
    return found


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    only = argv[argv.index("--only") + 1].split(",") if "--only" in argv else None
    selected = [m for m in MUTATIONS if not only or m[0] in only]
    groups = sorted({g for _, _, gs, _, _ in selected for g in gs})
    scenarios = sorted({s for _, _, _, ss, _ in selected for s in ss})
    baseline = failures(groups, scenarios)
    check(f"baseline: the groups {groups} and scenarios {scenarios} are green unmutated ({baseline[:2]})", not baseline)
    for mid, name, mutation_groups, mutation_scenarios, factory in selected:
        with factory():
            found = failures(mutation_groups, mutation_scenarios)
        check(f"{mid} {name}: detected by {', '.join(mutation_groups + mutation_scenarios)} "
              f"({found[0][:110] if found else 'NOT DETECTED'})", bool(found))
    provenance.reset()
    passed = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if passed else 'FAILED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
