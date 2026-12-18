"""The expected-pipeline E2E corpus: reply builders and scenario scripts (test-only).

Every expected outcome is authored here as a test contract over the synthetic ``expected_pipeline_harness.ONTOLOGY``: no
case id, no gold SHACL, no reference semantics.
"""

from __future__ import annotations

import os

HERE = os.path.dirname(os.path.abspath(__file__))

from tests.support.expected_pipeline_harness import (  # noqa: E402
    BASE,
    CLASS,
    PROPERTY,
    XSD_NS,
    A,
    E2E,
    grounded,
    iri,
    step,
)

INT = f"<{XSD_NS}integer>"
AUTHOR, AGE, BOOK, TITLE = iri("author"), iri("age"), iri("Book"), iri("title")

# -- grounder replies ---------------------------------------------------------------------------------------------

def min_count(prop, n=1):
    return grounded(lambda m: {"kind": "CARDINALITY", "path": [step(m, prop)], "min_count": n})


def adult(m):
    return {"kind": "LOGICAL", "operator": "AND", "operands": [
        {"kind": "CARDINALITY", "path": [step(m, "age")], "min_count": 1},
        {"kind": "COMPARISON", "path": [step(m, "age")], "operator": ">", "literal": {"text": "18", "datatype": "INTEGER"}}]}


SOME_ADULT_AUTHOR = grounded(lambda m: {"kind": "LOGICAL", "operator": "NOT", "operands": [
    {"kind": "EVERY_VALUE", "path": [step(m, "author")],
     "condition": {"kind": "LOGICAL", "operator": "NOT", "operands": [adult(m)]}}]})

LOAN_COMPARISON = grounded(lambda m: {"kind": "COMPARISON", "path": [step(m, "startDate")], "operator": "<",
                                      "right_path": [step(m, "copy"), step(m, "withdrawalDate")]})

QVC_PHRASE = "more than one author whose age is over 18"


def qualified_count(phrase=QVC_PHRASE, feature="QUALIFIED_VALUE_COUNT"):
    """DIRECT_SYNTHESIS_REQUIRED: a qualified count of more than one (a genuine feature)."""
    def reply(m, data):
        return {"status": "DIRECT_SYNTHESIS_REQUIRED", "reason_code": "unsupported_semantics",
                "detail": "a bounded count of the values that satisfy a condition is not representable",
                "unrepresentable": {"feature": feature, "phrase": phrase},
                "expression": {"kind": "COMPLEX_CONDITION",
                               "condition": "More than one (at least two distinct) authors of the book have an age "
                                            "over 18; authors aged 18 or less are allowed.",
                               "mentioned_properties": [A(m, AUTHOR), A(m, AGE)],
                               "values": [{"text": "18", "datatype": "INTEGER"}]}}
    return reply


# tests/support/best_effort_neutral.py turns the scripted nominations off to reproduce runs captured before.
NOMINATIONS = True


def term_gap(mention, role="property", nominated=(), nominate=(), visible_only=False):
    """A MISSING_TERM reply. ``nominate``: IRIs the Grounder nominates, by the refs its request gives them.

: the normal-path best effort binds only a
    term with evidence of meaning (a Grounder nomination, or a term the mention names). Scenarios that exercise what
    follows a best-effort decision script that nomination; it is a fixture of the decision's evidence, not a claim that
    the nominated term means the mention (e.g. EDITOR_NOMINATED for "editor"). Abstention without evidence is pinned in
    tests/integration/workflows/test_best_effort_evidence.py. ``visible_only``: nominate only those of ``nominate`` the request shows (its
    evidence is bounded); otherwise a missing one is a fixture error (KeyError)."""
    def reply(m, data):
        from tests.support.expected_pipeline_harness import grounder_input
        sent = grounder_input(m)
        refs = {item.get("uri", item.get("iri")): item["ref"] for item in [*sent["authorized_terms"], *sent["evidence"]["entities"]]}
        return {"status": "SEMANTIC_GAP", "gaps": [{"kind": "MISSING_TERM", "mention": mention, "role": role,
                                                    "nominated": [*nominated, *(refs[uri] for uri in nominate
                                                                                 if NOMINATIONS and (uri in refs or not visible_only))],
                                                    "detail": "no suitable authorized term"}]}
    return reply


def legacy_best_effort_choice() -> bool:
    """True inside tests/support/best_effort_neutral.py (a run reproduced as captured before), whose best effort asked
    its
    choice model over every ranked candidate. On the normal path a single term with evidence of meaning is bound without
    a choice call, so a scenario scripts that call only here."""
    return not NOMINATIONS


# The Grounder's scripted nomination for "editor" (no editor term exists): the two author properties, ex:author first,
# so the best effort's choice stays ex:author (see term_gap).
EDITOR_NOMINATED = (AUTHOR, iri("mainAuthor"))
# For "Tome" (a synonym of book, no Tome class): ex:Book and ex:Novel.
TOME_NOMINATED = (BOOK, iri("Novel"))


def permission(phrase):
    """NO_CONSTRAINT PERMISSION_ONLY with its local phrase."""
    return lambda m, data: {"status": "NO_CONSTRAINT", "reason_code": "PERMISSION_ONLY", "phrase": phrase,
                            "detail": "only a permission"}


def zero_lower_bound(prop):
    """A GROUNDED lone min_count 0: the Grounder's contract makes it NO_CONSTRAINT (never a minCount 0 artifact)."""
    return min_count(prop, 0)


def consult(question, *uris, extra_focus=False):
    """A structured Ontology Context question about authorized terms (A refs only)."""
    def reply(m, data):
        refs = [A(m, u) for u in uris]
        return {"status": "RETRIEVE_MORE_CONTEXT", "question": question, "term_refs": refs,
                "detail": "Need the structure of these terms."}
    return reply


# -- Direct synthesizer / Critic / Corrector replies --------------------------------------------------------------

def _binding(role, *steps):
    return {"role": role, "path": [{"property_iri": iri(s), "inverse": False} for s in steps], "meaning": role}


INTERPRETATION = {"semantic_summary": "A Book conforms when more than one of its authors is older than 18.",
                  "target_iri": BOOK,
                  "path_bindings": [_binding("author", "author"), _binding("author_age", "author", "age")],
                  "quantification": [{"role": "author_age", "kind": "AT_LEAST_N", "n": 2, "detail": None}],
                  "existence_conditions": [{"role": "author_age", "requirement": "MUST_EXIST", "detail": None}],
                  "equality_semantics": {"kind": "IDENTITY_NOT_APPLICABLE", "detail": None},
                  "vacuity_semantics": {"kind": "NO_VALUE_VIOLATES", "detail": None}, "implementation_notes": []}
QVC_IRIS = [AUTHOR, AGE, f"{XSD_NS}integer"]
# Two distinct qualifying (adult) authors: the decided meaning.
QVC_QUERY = (f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{AUTHOR}> ?a . ?a <{AGE}> ?g . "
             f'FILTER(isNumeric(?g) && ?g > "18"^^{INT}) $this <{AUTHOR}> ?b . ?b <{AGE}> ?h . '
             f'FILTER(isNumeric(?h) && ?h > "18"^^{INT}) FILTER(?a != ?b) }} }}')
# The implementation defect: counts all authors (two distinct ones), only one of which must qualify.
QVC_COUNTS_ALL = (f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{AUTHOR}> ?a . ?a <{AGE}> ?g . "
                  f'FILTER(isNumeric(?g) && ?g > "18"^^{INT}) $this <{AUTHOR}> ?b . FILTER(?a != ?b) }} }}')
FOREIGN = "http://example.org/foreign#approved"
QVC_FOREIGN = QVC_QUERY.replace("FILTER(?a != ?b) }", f"FILTER(?a != ?b) $this <{FOREIGN}> ?z }}")


def direct_reply(query, used=None, interpretation=None):
    def reply(m, data):
        return {"status": "GENERATED", "constraint_id": data.get("constraint_id", "C1"), "select_query": query,
                "interpretation": interpretation or INTERPRETATION, "used_iris": list(used or QVC_IRIS),
                "supporting_fact_ids": [], "assumptions": []}
    return reply


QUOTE, SCOPE = QVC_PHRASE, "authors aged 18 or less are allowed"


def _lit(lexical):
    return {"literal": {"lexical_form": lexical, "datatype_iri": XSD_NS + "integer", "language": None}}


def _authors(*ages):
    triples = []
    for n, age in enumerate(ages, 1):
        triples += [{"subject": "focus", "predicate_iri": AUTHOR, "object": {"node": f"a{n}"}},
                    {"subject": f"a{n}", "predicate_iri": AGE, "object": _lit(str(age))}]
    return triples


def _case(case_id, expected, roles, triples, quote=QUOTE):
    return {"case_id": case_id, "description": case_id.replace("_", " "), "expected": expected, "roles": roles,
            "triples": triples, "axes": ["QUANTIFICATION"], "citations": {"requirement_quotes": [quote], "fact_ids": []}}


def critic_cases(m, data):
    return {"status": "CASES", "constraint_id": data.get("constraint_id", "C1"),
            "coverage": ["ABSENCE", "SATISFYING", "VIOLATING", "DISCRIMINATING"],
            "cases": [_case("no_authors", "SHOULD_VIOLATE", ["ABSENCE"], []),
                      _case("adults", "SHOULD_CONFORM", ["SATISFYING"], _authors(20, 30)),
                      _case("minor", "SHOULD_VIOLATE", ["VIOLATING"], _authors(10)),
                      _case("adults_and_minor", "SHOULD_CONFORM", ["DISCRIMINATING", "MIXED"], _authors(20, 30, 10)),
                      _case("adult_and_minor", "SHOULD_VIOLATE", ["BOUNDARY"], _authors(20, 10)),
                      _case("one_adult", "SHOULD_VIOLATE", ["BOUNDARY"], _authors(20)),
                      _case("exactly_18", "SHOULD_VIOLATE", ["BOUNDARY"], _authors(20, 18))]}


AXES = ("TARGET", "PATHS", "VALUES", "DIRECTION", "QUANTIFICATION", "EXISTENCE", "VACUITY", "EQUALITY", "NEGATION",
        "LOGICAL_SCOPE", "ADDED_CONDITIONS", "CONDITION_COVERAGE")


def _axis(name, verdict="MATCH", quote=QUOTE, detail=None):
    return {"axis": name, "verdict": verdict, "requirement_quotes": [quote] if verdict in ("MATCH", "MISMATCH") else [],
            "fact_ids": [], "detail": detail}


def critic_review(detail_override=None, **overrides):
    """Twelve axes against the decided meaning (EQUALITY/NEGATION NOT_APPLICABLE). ``detail_override``: a free-text
    detail put on the QUANTIFICATION axis (adversarial: a raw instruction)."""
    def reply(m, data):
        axes = {name: _axis(name) for name in AXES}
        axes.update(TARGET=_axis("TARGET", quote="Every Book"),
                    EQUALITY=_axis("EQUALITY", "NOT_APPLICABLE", detail="no equality"),
                    NEGATION=_axis("NEGATION", "NOT_APPLICABLE", detail="no negation"))
        axes.update(overrides)
        if detail_override is not None:
            axes["QUANTIFICATION"] = {**axes["QUANTIFICATION"], "detail": detail_override}
        return {"status": "REVIEWED", "constraint_id": data.get("constraint_id", "C1"), "axes": list(axes.values())}
    return reply


CORRECTOR_SEEN = []


def corrector_reply(query, used=None, change="counted only qualifying authors", interpretation=None):
    """A Corrector reply addressing the failing cases and issues its payload names; records the payload it read.
    ``interpretation``: the repaired claimed interpretation (required after a SEMANTIC_MISMATCH critique)."""
    def reply(m, data):
        CORRECTOR_SEEN.append(data)
        extra = {"interpretation": interpretation} if interpretation is not None else {}
        return {**extra, "status": "CORRECTED", "constraint_id": data["constraint_id"], "select_query": query,
                "used_iris": list(used or QVC_IRIS), "supporting_fact_ids": [], "assumptions": [],
                "addressed_issue_codes": list(data.get("issue_codes") or [])[:1],
                "addressed_case_ids": list(data.get("failing_case_ids") or [])
                or [c["case_id"] for c in (data.get("regression_cases") or [])[:1]],
                "change_summary": change}
    return reply


# -- requirement kits ---------------------------------------------------------------------------------------------

TITLE_TEXT = "Every Book must have at least one title."
TITLE_TERMS = [("Book", CLASS, BOOK), ("title", PROPERTY, TITLE)]
QVC_TEXT = "Every Book must have more than one author whose age is over 18."
QVC_TERMS = [("Book", CLASS, BOOK), ("author", PROPERTY, AUTHOR), ("age", PROPERTY, AGE)]
EXIST_TEXT = "Every Book must have an author whose age is over 18."
LOAN_TEXT = "Every Loan must have a start date before the withdrawal date of its copy."
LOAN_TERMS = [("Loan", CLASS, iri("Loan")), ("start date", PROPERTY, iri("startDate")),
              ("withdrawal date", PROPERTY, iri("withdrawalDate")), ("copy", PROPERTY, iri("copy"))]


def single(text, terms, target, grounder_reply, **kwargs) -> E2E:
    """One constraint: decompose, link, select ``target``, ground."""
    return E2E(text, **kwargs).decompose(text).linking("C1", terms).select("C1", target).ground("C1", grounder_reply)


def direct_happy(**kwargs) -> E2E:
    return single(QVC_TEXT, QVC_TERMS, BOOK, qualified_count(), **kwargs) \
        .expect("direct_synthesizer", "C1:synthesize", direct_reply(QVC_QUERY), cid="C1") \
        .expect("critic_cases", "C1:cases", critic_cases, cid="C1") \
        .expect("critic_review", "C1:review", critic_review(), cid="C1")


__all__ = [n for n in dir() if not n.startswith("_")]
_ = BASE
