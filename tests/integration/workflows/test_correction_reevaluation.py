"""What is checked again after a correction is decided by the correction's VERSION — its artifact (the query
included), its interpretation and the IRIs and facts it rests on — never by the query's digest alone. Offline, models
scripted.

    python tests/integration/workflows/test_correction_reevaluation.py

Before (``_corrected`` compared query SHA-256s), a second correction that kept the query and corrected the
interpretation again was neither revalidated nor re-reviewed: the stale REJECTED critique drove a third correction
(reproduced: corrector 3 calls, critic_review 2, the run NOT_APPROVED).

* both changed / query only / interpretation only: the corrected version is revalidated and its critique redone (the
  model re-review when an interpretation was corrected, the deterministic re-run of the frozen cases otherwise);
* neither changed: the same version — nothing is checked again (and the Corrector refuses a no-effect correction);
* an approval is about the exact version in force: a verdict about another version is stale, never an approval.
"""
import copy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

from rdflib import Graph, Literal, URIRef  # noqa: E402

from tests.integration.workflows.test_critic_corrector_contracts import _corrected  # noqa: E402
from tests.support.workflow import (  # noqa: E402
    DIRECT, EXISTS_QUERY, INTERPRETATION, Run, axis, cases, direct, review)
from text2shacl.composition.review_records import approved_in_force  # noqa: E402
from text2shacl.generation.artifact_lineage import correction_version  # noqa: E402
from text2shacl.workflows.full.workflow import FullWorkflow  # noqa: E402

CHECKS = []
WRONG_1 = {**INTERPRETATION, "vacuity_semantics": {"kind": "NOT_APPLICABLE", "detail": "wrong 1"}}
WRONG_2 = {**INTERPRETATION, "vacuity_semantics": {"kind": "NOT_APPLICABLE", "detail": "wrong 2"}}
FIXED = {**INTERPRETATION, "vacuity_semantics": {"kind": "NO_VALUE_VIOLATES", "detail": "corrected"}}


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def mismatch(detail):
    return review("C1", VACUITY=axis("VACUITY", "MISMATCH", detail=detail))


def record(state, key):
    return next(item for item in state[key] if item["constraint_id"] == "C1")


def two_interpretation_rounds():
    run = Run(DIRECT).script("direct_synthesizer", {**direct(EXISTS_QUERY, "C1"), "interpretation": WRONG_1}) \
        .script("critic_cases", cases("C1")) \
        .script("critic_review", mismatch("round 1"), mismatch("round 2"), review("C1")) \
        .script("corrector", _corrected(interpretation=WRONG_2), _corrected(interpretation=FIXED))
    result = run.go()
    correction = record(run.state, "constraint_corrections")
    version = correction_version(correction)
    check("two corrections of the interpretation alone (same query): each is re-reviewed — 2 corrections, 3 reviews, "
          "APPROVED, included, no unused or extra model call",
          result.valid and run.calls("corrector") == 2 and run.calls("critic_review") == 3 and not run.unused()
          and run.entry("C1")["status"] == "INCLUDED")
    check("... the validation and the critique in force are about the exact correction version in force",
          record(run.state, "constraint_validations")["correction_version"] == version
          and record(run.state, "constraint_critiques")["trace"]["reevaluated_correction_version"] == version
          and correction["interpretation"] == FIXED)


def query_and_interpretation_round():
    other_query = EXISTS_QUERY.replace("?a != ?b", "?b != ?a")
    run = Run(DIRECT).script("direct_synthesizer", {**direct(EXISTS_QUERY, "C1"), "interpretation": WRONG_1}) \
        .script("critic_cases", cases("C1")) \
        .script("critic_review", mismatch("round 1"), review("C1")) \
        .script("corrector", _corrected(query=other_query, interpretation=FIXED))
    result = run.go()
    version = correction_version(record(run.state, "constraint_corrections"))
    check("query and interpretation corrected together: revalidated and re-reviewed once, APPROVED on that version",
          result.valid and run.calls("critic_review") == 2 and not run.unused()
          and record(run.state, "constraint_validations")["correction_version"] == version
          and record(run.state, "constraint_critiques")["trace"]["reevaluated_correction_version"] == version)


def selection_rule():
    """``_corrected`` on synthetic records: which corrected constraints a record is no longer about."""
    graph = Graph()
    graph.add((URIRef("urn:x:s"), URIRef("urn:x:p"), Literal("q1")))
    base = {"status": "CORRECTED", "constraint_id": "C1", "artifact": {"constraint_id": "C1", "graph": graph},
            "interpretation": FIXED, "used_iris": ["urn:x:p"], "supporting_fact_ids": []}
    other_graph = Graph()
    other_graph.add((URIRef("urn:x:s"), URIRef("urn:x:p"), Literal("q2")))
    variants = {
        "neither changed": base,
        "only the query (the artifact) changed": {**base, "artifact": {"constraint_id": "C1", "graph": other_graph}},
        "only the interpretation changed": {**base, "interpretation": WRONG_2},
        "both changed": {**base, "artifact": {"constraint_id": "C1", "graph": other_graph}, "interpretation": WRONG_2},
        "only the declared IRIs changed": {**base, "used_iris": ["urn:x:p", "urn:x:o"]},
    }
    seen = correction_version(base)
    for name, correction in variants.items():
        state = {"constraints": [{"constraint_id": "C1"}], "constraint_corrections": [correction],
                 "constraint_validations": [{"constraint_id": "C1", "correction_version": seen}],
                 "constraint_critiques": [{"constraint_id": "C1", "trace": {"reevaluated_correction_version": seen}}]}
        expected = [] if name == "neither changed" else ["C1"]
        check(f"{name}: {'nothing checked again' if not expected else 'revalidated and its critique redone'}",
              FullWorkflow._corrected(None, state, "constraint_validations") == expected
              and FullWorkflow._corrected(None, state, "constraint_critiques") == expected)


def stale_verdicts():
    """An approval about another version of the correction is not an approval of the version in force."""
    run = Run(DIRECT).script("direct_synthesizer", {**direct(EXISTS_QUERY, "C1"), "interpretation": WRONG_1}) \
        .script("critic_cases", cases("C1")).script("critic_review", mismatch("round 1"), review("C1")) \
        .script("corrector", _corrected(interpretation=FIXED))
    run.go()
    state = run.state
    correction, validation, critique = (record(state, k) for k in ("constraint_corrections", "constraint_validations",
                                                                   "constraint_critiques"))
    in_force = correction["artifact"]
    check("the approval in force holds for its own version",
          approved_in_force(None, in_force, validation, critique, True, correction=correction))
    stale_correction = {**correction, "interpretation": WRONG_2}
    check("... a validation and a critique about another version of the same query approve nothing (stale)",
          not approved_in_force(None, in_force, validation, critique, True, correction=stale_correction))
    stale_critique = copy.deepcopy(critique)
    stale_critique["trace"]["reevaluated_correction_version"] = "0" * 64
    check("... an approving critique about another version is stale even with a current validation",
          not approved_in_force(None, in_force, validation, stale_critique, True, correction=correction))


def main():
    two_interpretation_rounds()
    query_and_interpretation_round()
    selection_rule()
    stale_verdicts()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
