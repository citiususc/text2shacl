"""REVIEWS-B, provenance: every SemanticAssumption says why it was taken (``basis.origin``, a closed code), a best-effort term
keeps the real candidates it was ranked above (``basis.alternatives``), and an automatic alternative keeps the hash of the
meaning it became (``basis.meaning_sha256``).

    python tests/integration/workflows/test_review_provenance.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

import tests.integration.workflows.test_semantic_completion_pipeline as p  # noqa: E402
from tests.support.workflow import EX, Run  # noqa: E402

from text2shacl.understanding.grounding import semantic_completion as sc# noqa: E402

CHECKS = []
SYSTEM = os.path.join(REPO, "src", "text2shacl", "workflows/full/workflow.py")
TEXT = "Every Book must have an emergency contact."
UNLINKED = (("emergency contact", "PROPERTY", None, ()),)


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def refused(function, *args):
    try:
        function(*args)
    except ValueError:
        return True
    return False


def assumption(**basis):
    return {"assumption_id": "SA:C1:1", "constraint_id": "C1", "gap_id": "G:C1:MISSING_TERM:C1.M2", "kind": "TERM",
            "decision": {"term": {"iri": EX + "contactPhone", "role": "property", "mention_id": "C1.M2"}},
            "source": "ONTOLOGY_SUPPORTED", "basis": basis}


def contract():
    check("an origin from the closed catalog is accepted", sc.validate_semantic_assumption(assumption(origin="BEST_EFFORT_TERM")))
    check("a missing origin is refused", refused(sc.validate_semantic_assumption, assumption(detail="x")))
    check("an unknown or free-form origin is refused", refused(sc.validate_semantic_assumption, assumption(origin="because"))
          and refused(sc.validate_semantic_assumption, assumption(origin=None)))
    check("an origin of another kind is refused", refused(sc.validate_semantic_assumption, assumption(origin="UNWRITTEN_BOOLEAN")))
    check("every origin names exactly one assumption kind, and every kind has one (13 origins; the drafts, the "
          "degraded Linker with no term and the vacuous configured target are not Assumptions)",
          set(sc.ASSUMPTION_ORIGINS.values()) == set(sc.ASSUMPTION_KINDS) and len(sc.ASSUMPTION_ORIGINS) == 13
          and not {"BEST_EFFORT_DRAFT", "DETERMINISTIC_FALLBACK", "LINKER_DEGRADED_NO_TERM",
                   "VACUOUS_CONFIGURED_TARGET"} & set(sc.ASSUMPTION_ORIGINS))
    good = assumption(origin="BEST_EFFORT_TERM", alternatives=[EX + "contactEmail"])
    check("best-effort alternatives: a bounded list of other terms", sc.validate_semantic_assumption(good))
    check("  ... never the chosen term, never more than three, never empty, never on another origin",
          refused(sc.validate_semantic_assumption, assumption(origin="BEST_EFFORT_TERM", alternatives=[EX + "contactPhone"]))
          and refused(sc.validate_semantic_assumption, assumption(origin="BEST_EFFORT_TERM",
                                                                  alternatives=[EX + str(n) for n in range(4)]))
          and refused(sc.validate_semantic_assumption, assumption(origin="BEST_EFFORT_TERM", alternatives=[]))
          and refused(sc.validate_semantic_assumption, assumption(origin="NOMINATION_REVISION", alternatives=[EX + "x"])))
    interp = {**assumption(origin="AUTOMATIC_ALTERNATIVE", meaning_sha256="a" * 64), "kind": "INTERPRETATION",
              "decision": {"alternative_id": "I1", "expression_sha256": "b" * 64}}
    check("an automatic alternative needs its meaning hash; nothing else may carry one",
          sc.validate_semantic_assumption(interp)
          and refused(sc.validate_semantic_assumption, {**interp, "basis": {"origin": "AUTOMATIC_ALTERNATIVE"}})
          and refused(sc.validate_semantic_assumption, {**interp, "basis": {"origin": "AUTOMATIC_ALTERNATIVE",
                                                                            "meaning_sha256": "not-a-hash"}})
          and refused(sc.validate_semantic_assumption, assumption(origin="BEST_EFFORT_TERM", meaning_sha256="a" * 64)))
    check("the meaning hash is the canonical JSON of the expression, key order free",
          sc.meaning_sha256({"a": 1, "b": [1, 2]}) == sc.meaning_sha256({"b": [1, 2], "a": 1}))


# 13 sites. Retired, as not Assumptions: LINKER_DEGRADED_NO_TERM
# (operational), VACUOUS_CONFIGURED_TARGET (a configured decision), DETERMINISTIC_FALLBACK and BEST_EFFORT_DRAFT (drafts).
SITES = {
    "_link_ontology": ["LINKER_DEGRADED_TERM"],
    "_automatic_target": ["TARGET_BEST_EFFORT"],
    "_link_revision": ["NOMINATION_REVISION"],
    "_resolve_semantic_gaps": ["UNSETTLED_GAP", "DISMISSED_UNRESOLVED_MENTION", "UNUSED_LINKED_PROPERTY", "UNWRITTEN_BOOLEAN",
                               "BEST_EFFORT_TERM", "RESOLVED_GAP_VALUE", "AUTOMATIC_ALTERNATIVE"],
    "_hitl_draft_fallback": ["FALLBACK_TERM", "FALLBACK_PROPERTY", "DRAFT_VALUE"],
}


def sites():
    tree = ast.parse(open(SYSTEM, encoding="utf-8").read())
    found = {}
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef):
            continue
        calls = sorted((n for n in ast.walk(function) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                        and n.func.attr == "_assume"), key=lambda c: (c.lineno, c.col_offset))
        for call in calls:
            origin = next((k.value.value for k in call.keywords if k.arg == "origin" and isinstance(k.value, ast.Constant)), None)
            found.setdefault(function.name, []).append(origin)
    check("every _assume call names its origin as a constant, exactly the origin table", found == SITES)
    check("  ... and the table covers the whole catalog", {o for v in SITES.values() for o in v} == set(sc.ASSUMPTION_ORIGINS))


def recorded(run):
    return run.state.get("semantic_assumptions") or []


def pipeline():
    # The normal path's best effort offers only candidates with evidence of meaning; the reader nominates three,
    # so the term is ranked above real alternatives (before: any property of the catalog, with no evidence).
    run = p.execute(Run(p.book(TEXT, *UNLINKED), ontology=p.EXTRA,
                        grounder=[p.nominating("C1.M2", EX + "contactPhone", EX + "contactEmail", EX + "code"), p.has_property]))
    term = [a for a in recorded(run) if a["kind"] == "TERM"]
    chosen = term[0]["decision"]["term"]["iri"] if term else None
    catalog = p.catalog(p.EXTRA)
    alternatives = term[0]["basis"].get("alternatives") if term else None
    check("a best-effort term records origin BEST_EFFORT_TERM and the real candidates it was ranked above",
          len(term) == 1 and term[0]["basis"]["origin"] == "BEST_EFFORT_TERM" and alternatives
          and chosen not in alternatives and set(alternatives) <= catalog and len(alternatives) <= 3)

    text = "Every Book must be linked by a code."

    def ambiguous(messages):
        prop = p.property_ref(messages)
        return {"status": "SEMANTIC_GAP", "gaps": [{"kind": "AMBIGUOUS_INTERPRETATION", "detail": "direction", "alternatives": [
            {"summary": "forward", "expression": {"kind": "CARDINALITY", "min_count": 1, "path": [{"property": prop, "inverse": False}]}},
            {"summary": "inverse", "expression": {"kind": "CARDINALITY", "min_count": 1, "path": [{"property": prop, "inverse": True}]}}]}]}
    run = p.execute(Run(p.book(text, ("code", "PROPERTY", EX + "code", p.s.DATATYPE)), ontology=p.EXTRA, grounder=[ambiguous]))
    chosen = [a for a in recorded(run) if a["kind"] == "INTERPRETATION"]
    final = next(g for g in run.state["semantic_groundings"] if g["constraint_id"] == "C1")["semantic_constraint"]["expression"]
    check("an automatic alternative records the hash of the meaning it became, equal to the final grounding's",
          len(chosen) == 1 and chosen[0]["basis"]["origin"] == "AUTOMATIC_ALTERNATIVE"
          and chosen[0]["basis"]["meaning_sha256"] == sc.meaning_sha256(final))
    # REVIEWS-A suspected the alternative's own hash was taken before materialization; it is not: the Reader's meaning()
    # only checks the materialized expression, so both hashes agree today. The meaning hash stays the identity of record.
    check("  ... which today equals the alternative's own hash (the REVIEWS-A suspicion did not hold)",
          chosen and chosen[0]["basis"]["meaning_sha256"] == chosen[0]["decision"]["expression_sha256"])

    pages = p.kit("Must have pages.", ("pages", "PROPERTY", p.s.PAGES, p.s.DATATYPE))
    run = p.execute(Run(pages, grounder=[p.has_property]))
    target = [a for a in recorded(run) if a["kind"] == "TARGET"]
    check("a best-effort target records origin TARGET_BEST_EFFORT",
          target and all(a["basis"]["origin"] == "TARGET_BEST_EFFORT" for a in target))
    check("every recorded assumption validates with its origin",
          all(sc.validate_semantic_assumption(a) for a in recorded(run)))


def main():
    contract()
    sites()
    pipeline()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
