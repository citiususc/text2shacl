"""An interpretation coherent with its own quantification, and no Critic/Corrector loop over metadata — model-free.

The smoke-10B run: a correct existential query ("at least one author whose age is over 18") declared EXISTS on
its witness and, at once, UNCONSTRAINED existence for that witness and the role it is reached through. The critic
rightly found EXISTENCE inconsistent, and the corrector rewrote a correct query back and forth. The interpretation
is now made coherent where it is checked (``check_interpretation``, shared by the direct synthesizer and the
corrector): with vacuity NO_VALUE_VIOLATES, a quantification needing a witness makes UNCONSTRAINED existence of the
witness and of every role on its path MUST_EXIST (recorded in implementation_notes); MAY_BE_ABSENT there is a
contradiction, refused. Generic: no class, property or value is named here.

    python tests/integration/workflows/test_interpretation_coherence.py
"""

import copy
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from text2shacl.generation.direct_sparql.synthesis import (  # noqa: E402
    Rejected,
    check_interpretation,
    coherent_existence,
)

CHECKS = []
EX = "http://example.org/lib#"


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def interpretation(author="UNCONSTRAINED", author_age="UNCONSTRAINED", vacuity="NO_VALUE_VIOLATES", kind="EXISTS",
                   n=None):
    """The shape of the smoke-10B interpretation: a witness role reached through another role."""
    return {"semantic_summary": "A focus conforms when at least one related value qualifies.",
            "target_iri": EX + "Book",
            "path_bindings": [{"role": "author", "path": [{"property_iri": EX + "author", "inverse": False}],
                               "meaning": "the related values"},
                              {"role": "author_age", "path": [{"property_iri": EX + "author", "inverse": False},
                                                              {"property_iri": EX + "age", "inverse": False}],
                               "meaning": "the qualifying value"}],
            "quantification": [{"role": "author_age", "kind": kind, "n": n, "detail": None}],
            "existence_conditions": [{"role": "author", "requirement": author, "detail": None},
                                     {"role": "author_age", "requirement": author_age, "detail": None}],
            "equality_semantics": {"kind": "SPARQL_VALUE", "detail": None},
            "vacuity_semantics": {"kind": vacuity, "detail": None},
            "implementation_notes": []}


def checked(value):
    return check_interpretation(value, target=EX + "Book", authorized={EX + "author", EX + "age"},
                                used={EX + "author", EX + "age"})


def existence(value):
    return {(e["role"], e["requirement"]) for e in value["existence_conditions"]}


def rejection(value):
    try:
        checked(value)
    except Rejected as exc:
        return exc
    return None


def main():
    invariant()
    corrector_repair()
    end_to_end()
    profile_recovery()
    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


# -- A, B: the invariant -----------------------------------------------------------------------------------------

def invariant():
    coherent = interpretation("MUST_EXIST", "MUST_EXIST")
    check("A. a qualified existential represented coherently (EXISTS on the witness, MUST_EXIST for it and the role "
          "it is reached through): unchanged", checked(copy.deepcopy(coherent)) == coherent)
    canonical = checked(interpretation())
    check("B. EXISTS + UNCONSTRAINED (the smoke-10B metadata): detected where it is checked, before any critic — made "
          "MUST_EXIST for the witness and its path, each change recorded in implementation_notes",
          existence(canonical) == {("author", "MUST_EXIST"), ("author_age", "MUST_EXIST")}
          and len(canonical["implementation_notes"]) == 2
          and all(note.startswith("Text2SHACL: existence of") for note in canonical["implementation_notes"]))
    error = rejection(interpretation(author="MAY_BE_ABSENT"))
    check("B. EXISTS + MAY_BE_ABSENT on a role the witness needs: a contradiction, refused (invalid_interpretation, "
          "the preflight's retryable code), never guessed",
          error is not None and error.type == "invalid_interpretation" and "MAY_BE_ABSENT" in str(error))
    check("... a counted witness (AT_LEAST_N n >= 1) is a witness too; AT_LEAST_N 0 or AT_MOST_N is not",
          existence(checked(interpretation(kind="AT_LEAST_N", n=2))) == {("author", "MUST_EXIST"),
                                                                         ("author_age", "MUST_EXIST")}
          and existence(checked(interpretation(kind="AT_LEAST_N", n=0))) == {("author", "UNCONSTRAINED"),
                                                                             ("author_age", "UNCONSTRAINED")}
          and existence(checked(interpretation(kind="AT_MOST_N", n=2))) == {("author", "UNCONSTRAINED"),
                                                                            ("author_age", "UNCONSTRAINED")})
    check("... no rule when a focus without values does not violate (vacuity VACUOUSLY_SATISFIED): conservative, "
          "the interpretation unchanged", existence(checked(interpretation(vacuity="VACUOUSLY_SATISFIED")))
          == {("author", "UNCONSTRAINED"), ("author_age", "UNCONSTRAINED")})
    check("... idempotent: a coherent interpretation passes unchanged a second time",
          coherent_existence(canonical) == canonical)


# -- C, D: a correct query with wrong metadata is repaired on the interpretation alone ----------------------------

def corrector_repair():
    from text2shacl.generation.corrector import _CorrectionPreflight
    from text2shacl.generation.direct_sparql.synthesis import query_evidence
    from tests.support.workflow import DIRECT_TEXT, EXISTS_QUERY

    import json
    preflight = _CorrectionPreflight(
        constraint_id="C1", authorized={EX + "author", EX + "age", "http://www.w3.org/2001/XMLSchema#integer"},
        facts=set(), original_query=EXISTS_QUERY, issue_codes=["mismatching_axes"], case_ids=["a"],
        interpretation_target=EX + "Book", failing_case_ids=[], original_interpretation=interpretation(),
        # What production supplies: the requirement, which accounts for the 18 of EXISTS_QUERY, inside EXISTS too.
        interpretation_only=True, query_checks=query_evidence(texts=(DIRECT_TEXT,)))
    reply = {"status": "CORRECTED", "constraint_id": "C1", "select_query": EXISTS_QUERY,
             "used_iris": [EX + "author", EX + "age", "http://www.w3.org/2001/XMLSchema#integer"],
             "supporting_fact_ids": [], "assumptions": [], "change_summary": "the interpretation, not the query",
             "interpretation": interpretation("MUST_EXIST", "MUST_EXIST")}
    value, error = preflight.parse(json.dumps(reply))
    check("C. the query right, only the metadata wrong (every frozen case passes): the repair is interpretation-only",
          error is None and value["interpretation_only"] is True)
    check("D. ... the query is the very same: its SHA-256 does not change",
          error is None and hashlib.sha256(value["query"].encode()).hexdigest()
          == hashlib.sha256(EXISTS_QUERY.encode()).hexdigest())


# -- E, F: the smoke-10B shape end to end: no correction at all ------------------------------------------------

def end_to_end():
    from tests.support.workflow import DIRECT, EXISTS_QUERY, Run, cases, direct, review, sent_payload

    reply = {**direct(EXISTS_QUERY, "C1"), "interpretation": interpretation()}
    run = Run(DIRECT).script("direct_synthesizer", reply).script("critic_cases", cases("C1")) \
        .script("critic_review", review("C1"))
    result = run.go()
    sent = sent_payload(run.models["critic_review"].calls[0]) if run.calls("critic_review") else {}
    received = (sent.get("interpretation_claim") or {}).get("interpretation") or {"existence_conditions": []}
    check("E. 'at least one qualifying witness' as FILTER NOT EXISTS, with the smoke-10B metadata: the critic "
          "receives the coherent interpretation (MUST_EXIST), approves; no correction, no query rewritten — READY",
          result.valid and result.status == "READY" and run.calls("corrector") == 0
          and existence(received) == {("author", "MUST_EXIST"), ("author_age", "MUST_EXIST")}
          and run.details["recovery"]["attempts"] == [])
    critique = run.entry("C1")
    check("F. the example's critic cases still pass (no author / adult / minor / adult and minor / exactly 18): "
          "APPROVED on the same frozen cases", critique["critique_status"] == "APPROVED" and not run.unused())


# -- G: SHACL_PROFILE recovery unchanged ------------------------------------------------------------------------

def profile_recovery():
    from tests.integration.workflows.test_workflow_profile_recovery import (CORE, IRIS, MULTILINE, ONE_LINE_QUERY, SYNTH, Run, attempts,
                                                          correction, go, outcomes, profiles, synthesized)

    run = Run(CORE, SYNTH).script("direct_synthesizer", synthesized(ONE_LINE_QUERY, "C2")) \
        .script("corrector", correction(ONE_LINE_QUERY.replace("SELECT DISTINCT $this WHERE",
                                                               "SELECT DISTINCT $this\nWHERE"), IRIS))
    result = go(run, profiles(MULTILINE), budget=1, synth=["C2"])
    check("G. SHACL_PROFILE recovery unchanged: the layout profile fails, one correction (originating_check "
          "SHACL_PROFILE) repairs it, the profile then passes — READY",
          result.valid and attempts(run) == [(1, "CORRECT_FROM_REQUIREMENT", "SHACL_PROFILE", "CORRECTED")]
          and outcomes(run, "validate_profiles") == ["PASS", "FAIL", "PASS"])


if __name__ == "__main__":
    main()
