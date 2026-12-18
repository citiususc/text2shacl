"""Regression (2026-11-27, real-model HITL check):
a term Text2SHACL chose by a nomination-driven link revision, CONFIRMED by a person at the final review checkpoint, is a
recorded decision. The completion audit must not report it as ``unrecorded_material_decisions`` because its Assumption
was retired RESOLVED_BY_PERSON: the general branch already counts confirmed decisions; the link-revision branch did not.

Found on the real gpt-oss-120b run of epo-10 (the recorded regression fixture): after CONFIRM
the result stayed REVIEW_REQUIRED with COMPLETION/unrecorded_material_decisions {"constraint_id": "C1", "kind": "TERM",
"mention_id": "C1.M2"}. Scripted models only here.

    python -B tests/integration/workflows/test_confirmed_link_revision.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.integration.workflows.test_generalized_hitl as g  # noqa: E402
import tests.integration.workflows.test_link_revision_orchestration as lr  # noqa: E402
import tests.integration.workflows.test_semantic_completion_pipeline as p  # noqa: E402

from text2shacl.workflows.full import workflow as S# noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def run_with(action_for):
    # The nomination-only revision of test_link_revision_orchestration (a TERM Assumption, CONTEXT_SUPPORTED), in HITL.
    run = lr.with_revision(lr.Run(p.book(lr.TEXT, *lr.UNLINKED), ontology=lr.ONTOLOGY,
                                  grounder=[p.term_gap("C1.M2", nominated=()), p.has_property]),
                           lambda request: (lr.EMAIL, True))
    g.hitl(run)
    asked = []
    while run.result is None and g.pending(run) and len(asked) < 5:
        request = g.pending(run)
        asked.append(request)
        g.answer(run, action=action_for(request))
    return run, asked


def codes(run):
    return [r["code"] for r in run.result.review_reasons]


def main():
    run, asked = run_with(lambda request: "confirm")
    revised = [r for r in run.state.get("link_revision_log") or [] if r["nomination_driven"]]
    term = [r for r in asked if r["reason_code"] == "TERM_MAPPING"]
    check("R0. the scenario: a nomination-driven link revision whose TERM decision the checkpoint asks about",
          bool(revised) and bool(term))
    check("R1. CONFIRMED, the revised link is a recorded decision: no unrecorded_material_decisions",
          "unrecorded_material_decisions" not in codes(run))
    check("R2. ... and the confirmed run finishes READY", run.result.status == "READY")
    check("R3. the audit still reports a revised link nobody accounts for (no Assumption, no confirmation)",
          any(r["code"] == "unrecorded_material_decisions" for r in S._completion_reasons(
              {**run.state, "semantic_assumptions": [], "review_resolutions": []})))
    declined, _ = run_with(lambda request: "decline")
    check("R4. I DON'T KNOW keeps it an Assumption (USER_DELEGATED): still recorded, no unrecorded reason",
          "unrecorded_material_decisions" not in codes(declined))
    failed = CHECKS.count(False)
    print(f"{len(CHECKS)} checks, {'all passed' if not failed else f'{failed} FAILED'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
