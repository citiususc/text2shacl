"""Completion fields of the NL2SHACL Text2SHACL record and their aggregate (``evaluation.nl2shacl.telemetry``), no model.

Rescued verbatim from the retired hand-written fidelity benchmark suite (``tests/test_fidelity_benchmark.py``,
``telemetry_checks``): the only suite that covered these fields. Assumptions by kind, Linker revision
requests apart from best effort, a record from before completion has no values (never 0), rates over the cases with a
completion record.

    python tests/evaluation/test_nl2shacl_completion_telemetry.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import sys

ROOT = str(TEST_ROOT)

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def telemetry_checks():
    from evaluation.nl2shacl.telemetry import aggregate as text2shacl_aggregate, text2shacl_record
    base = {"id": "a", "status": "REVIEW_REQUIRED"}
    new = text2shacl_record(base, {"interaction_history": [{}], "completion": {"outcome": "COMPLETE",
        "coverage": {"C1": {"status": "CONTRIBUTED"}},
        "assumptions": [{"kind": "TERM", "source": "MODEL_INFERENCE"}, {"kind": "VALUE", "source": "AUTOMATIC_FALLBACK"}],
        "link_revisions": [{"source": "link_revision", "status": "REVISED", "nomination_driven": True},
                           {"source": "link_revision", "status": "UNCHANGED"}, {"source": "best_effort", "status": "REVISED"}]}})
    check("a case's completion record: assumptions by kind, requests to the Linker apart from best effort",
          new["assumptions"] == 2 and new["assumption_kinds"] == {"TERM": 1, "VALUE": 1} and new["interactions"] == 1
          and new["link_revisions"] == {"requests": 2, "REVISED": 1, "UNCHANGED": 1, "nomination_driven": 1})
    old = text2shacl_record({**base, "id": "b"}, {})
    check("a record from before completion has no values: never a zero", old["assumptions"] is None and old["link_revisions"] is None)
    summary = text2shacl_aggregate([new, old])
    check("rates are over the cases with a completion record, and say so", summary["with_completion"] == 1
          and summary["with_assumptions"] == {"count": 1, "rate": 1.0, "of": 1}
          and summary["link_revision_activation"]["count"] == 1 and summary["link_revision_outcomes"]["REVISED"] == 1
          and summary["assumption_sources"] == {"AUTOMATIC_FALLBACK": 1, "MODEL_INFERENCE": 1})
    check("nothing to aggregate is no failure", text2shacl_aggregate([])["assumptions"] is None)


def main():
    telemetry_checks()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
