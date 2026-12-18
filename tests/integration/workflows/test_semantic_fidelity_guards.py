"""The causes the first real-model smoke runs exposed, each reproduced and guarded — model-free.

A. a comparator's strictness kept from the constraint text to the decided meaning (Grounder pre-acceptance);
B. a permission clause kept with the constraint it qualifies (Decomposer);
C. a structured reply's independent problems reported together, in a stable order (synthesizers, corrector);
D. critic cases: roles never axes, a BOUNDARY case at each threshold, strict versus inclusive told apart;
E. critic review: real quotes only, negative evidence without invented quotes, problems reported together;
F. no grounder call when nothing could be grounded (no context entity);
G. recovery: only a valid semantic critique reaches the corrector;
I. counting distinct values: COUNT(DISTINCT ...) required, and why;
J. a number the constraint writes as a word ("two") supports the Grounder's numeric literal or count 2 — and
   nothing else does (another number, a part of one, no number at all).

    python tests/integration/workflows/test_semantic_fidelity_guards.py
"""

import json
import os
import sys
from decimal import Decimal

HERE = os.path.dirname(os.path.abspath(__file__))

from langchain_core.messages import AIMessage  # noqa: E402
from pyshacl import validate  # noqa: E402
from rdflib import Graph  # noqa: E402

from text2shacl.understanding.requirement_decomposer import (  # noqa: E402
    RequirementDecomposerAgent,
    parse_decomposition,
    standalone_permission,
)
from text2shacl.text.comparators import (  # noqa: E402
    boundary_obligations,
    comparator_conflicts,
    comparisons,
)
from text2shacl.text.number_words import (  # noqa: E402
    number_written,
    word_numbers,
)
from text2shacl.generation.critic.validation import (  # noqa: E402
    CaseEvidence,
    CriticInputError,
    correction_eligibility,
    execute_critic_cases,
    read_axis_reviews,
    read_critic_cases,
)
from text2shacl.generation.direct_sparql.synthesis import (  # noqa: E402
    Rejected,
    check_interpretation,
    check_query,
)
from text2shacl.workflows.base import GenerationRequest  # noqa: E402

CHECKS = []
EX = "http://example.org/lib#"
XSD = "http://www.w3.org/2001/XMLSchema#"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def rejected(function, *args, **kwargs):
    """The Rejected / CriticInputError a call raises (None when it passes)."""
    try:
        function(*args, **kwargs)
    except (Rejected, CriticInputError) as exc:
        return exc
    return None


def main():
    comparators_and_grounder()
    decomposer()
    structured_replies()
    critic_cases()
    critic_review()
    no_anchors()
    recovery_routes()
    counting()
    numbers_written_as_words()
    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


# -- A. comparators ------------------------------------------------------------------------------------------------

def comparators_and_grounder():
    pairs = {c["phrase"]: c["operator"] for c in comparisons(
        "older than 18, younger than 18, at least 18, at most 18, 18 or more, 18 or less, more than two items, "
        "fewer than 3 copies, no more than 4, not less than 5, over 6, under 7, >= 8, <= 9, > 10, < 11")}
    check(f"the scanner keeps strictness: {pairs}",
          pairs == {"older than 18": ">", "younger than 18": "<", "at least 18": ">=", "at most 18": "<=",
                    "18 or more": ">=", "18 or less": "<=", "more than two": ">", "fewer than 3": "<",
                    "no more than 4": "<=", "not less than 5": ">=", "over 6": ">", "under 7": "<",
                    ">= 8": ">=", "<= 9": "<=", "> 10": ">", "< 11": "<"})
    check("dates, identifiers and ranges are not read as thresholds (no guessing)",
          comparisons("published before 2020-01-01, code A-18, between 1 and 10") == [])

    def conflicts(text, expression):
        return [(str(c["value"]), c["requirement"]["operator"], c["meaning"]["operator"])
                for c in comparator_conflicts(text, expression)]

    def complex_(text):
        return {"kind": "COMPLEX_CONDITION", "condition_text": text}

    def compare(operator, value):
        return {"kind": "COMPARISON", "operator": operator, "path": {"steps": []},
                "right_literal": {"lexical_form": value, "datatype": "INTEGER"}}

    older = "At least one author of every book must be older than 18; younger authors are also allowed."
    check("strict > decided as >= is a contradiction (18 moves inside)",
          conflicts(older, complex_("there exists at least one author whose age is >= 18")) == [("18", ">", ">=")])
    check("... decided as > (or as its negation <= for the excluded side) is not",
          conflicts(older, complex_("at least one author has an age > 18; authors aged 18 or younger are allowed"))
          == [])
    check("strict < decided as <= is a contradiction; as < it is not",
          conflicts("Every person must be younger than 65.", compare("<=", "65")) == [("65", "<", "<=")]
          and conflicts("Every person must be younger than 65.", compare("<", "65")) == [])
    check(">= and <= stay inclusive: at least / at most decided as >= / <= pass, as > / < fail",
          conflicts("Every person must be at least 18.", compare(">=", "18")) == []
          and conflicts("Every book has at most 300 pages.", compare("<=", "300")) == []
          and conflicts("Every person must be at least 18.", compare(">", "18")) == [("18", ">=", ">")]
          and conflicts("Every book has at most 300 pages.", compare("<", "300")) == [("300", "<=", "<")])
    check("a count: 'more than two authors' as min_count 2 is a contradiction, as min_count 3 is not compared",
          conflicts("Every book must have more than two authors.",
                    {"kind": "CARDINALITY", "path": {"steps": []}, "min_count": 2}) == [("2", ">", ">=")]
          and conflicts("Every book must have more than two authors.",
                        {"kind": "CARDINALITY", "path": {"steps": []}, "min_count": 3}) == [])
    check("one number for two quantities is never compared across them (more than one author / at least one editor)",
          conflicts("Every book with more than one author must have an editor.",
                    complex_("if a Book has at least two authors, it must have at least one editor")) == [])
    check("an ambiguous meaning (the threshold on both sides) is left to the Grounder: no conflict",
          conflicts(older, complex_("one author is older than 18 and authors younger than 18 are allowed")) == [])

    # The compared value's property is an authorized term, as a complete meaning needs.
    # The Direct meaning grounded here is a qualified count (an existential would be GROUNDED, not DIRECT).
    counted = "More than one author of every book must be older than 18; younger authors are also allowed."
    value = _grounding_input(counted, ("author", "PROPERTY", "author"), ("book", "CLASS", "Book"),
                             ("older", "PROPERTY", "age"))
    wrong = _complex("For each Book, more than one author's age is >= 18.", "A1", "A3")
    right = _complex("For each Book, more than one author's age is > 18; authors aged 18 or younger are allowed.",
                     "A1", "A3")
    execution, model = _ground(value, wrong, right)
    retry = model.calls[1][-1]["content"] if len(model.calls) > 1 else ""
    condition = _decided(execution).get("expression", {}).get("condition_text", "")
    check("Grounder: 'older than 18' decided as '>= 18' is unusable before acceptance; the repair request says why; "
          "the corrected meaning (> 18) is the one accepted",
          len(model.calls) == 2 and "older than 18" in retry and "18 itself does not satisfy it" in retry
          and "> 18" in condition and ">= 18" not in condition)
    execution, model = _ground(value, wrong, wrong)
    check("... still contradicting after the one retry: a constraint failure comparator_mismatch, never a decided "
          "meaning", _error(execution) == "comparator_mismatch" and execution.outcome is None
          and len(model.calls) == 2)
    value = _grounding_input("Every person must be younger than 65.", ("person", "CLASS", "Person"),
                             ("younger", "PROPERTY", "age"))

    def age(operator):
        return {"status": "GROUNDED", "expression": {"kind": "COMPARISON", "path": [{"property": "A2"}],
                                                     "operator": operator,
                                                     "literal": {"text": "65", "datatype": "INTEGER"}}}
    execution, model = _ground(value, age("<="), age("<"))
    check("a GROUNDED COMPARISON '<=' for 'younger than 65' is asked again; '<' is accepted",
          len(model.calls) == 2 and _decided(execution)["expression"]["operator"] == "<")


def _grounding_input(text, *terms):
    """A grounding input over ``text``, its terms linked in span order (refs A1, A2, ... in that order)."""
    from tests.unit.understanding.test_ontology_semantic_grounder import CLASS, DATATYPE, EX as BASE, OBJECT, grounding_input, term
    types = {"Book": CLASS, "Person": CLASS, "author": OBJECT, "age": DATATYPE}
    return grounding_input(text, *(term(mention, kind, BASE + name, types[name]) for mention, kind, name in terms))


def _complex(condition, *refs, values=(), phrase="More than one author of every book must be older than 18"):
    """A DIRECT reply; It names its unrepresentable feature (a qualified count) and the local words."""
    return {"status": "DIRECT_SYNTHESIS_REQUIRED", "reason_code": "unsupported_semantics", "detail": "a condition",
            "unrepresentable": {"feature": "QUALIFIED_VALUE_COUNT", "phrase": phrase},
            "expression": {"kind": "COMPLEX_CONDITION", "condition": condition, "mentioned_properties": list(refs),
                           **({"values": list(values)} if values else {})}}


def _ground(value, *replies):
    from tests.unit.understanding.test_ontology_semantic_grounder import Script, run
    return run(Script(*replies), value)


def _decided(execution):
    return (execution.outcome or {}).get("semantic_constraint") or {}


def _error(execution):
    return (execution.error or {}).get("type")


# -- B. decomposer ------------------------------------------------------------------------------------------------

def _reply(*texts):
    return json.dumps({"constraints": [{"text": t, "logical_operator": None} for t in texts]})


class _Scripted:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def invoke(self, messages):
        self.calls.append(list(messages))
        return AIMessage(content=self.replies.pop(0))


def decomposer():
    split = _reply("At least one P of every X must satisfy Y.", "Other P that do not satisfy Y are also allowed.")
    pairs, error = parse_decomposition(split)
    check("a permission split off from the constraint it qualifies is unusable (qualifier_split), with which one",
          pairs is None and error["type"] == "qualifier_split" and "constraint 2" in error["message"])
    joined = _reply("At least one P of every X must satisfy Y; other P that do not satisfy Y are also allowed.")
    check("... kept together it is one constraint, both parts preserved word for word",
          parse_decomposition(joined)[0] == [("At least one P of every X must satisfy Y; other P that do not satisfy "
                                              "Y are also allowed.", None)])
    check("independent obligations still split (a title; at least one keyword)",
          parse_decomposition(_reply("Every X must have a title.", "Every X must have at least one keyword."))[0]
          is not None)
    check("a permission that is the whole requirement is not a split; prohibitions and bounds are never permissions",
          parse_decomposition(_reply("Other P are also allowed."))[1] is None
          and not standalone_permission("Discounts are not allowed.")
          and not standalone_permission("Every X may have at most two P."))
    model = _Scripted(split, joined)
    request = GenerationRequest(constraint="At least one P of every X must satisfy Y; other P that do not satisfy Y "
                                           "are also allowed.", ontology="")
    update = RequirementDecomposerAgent(model)({"request": request})
    check("the Decomposer asks again once and keeps the repaired, single constraint",
          len(model.calls) == 2 and len(update["constraints"]) == 1
          and "qualifier" not in json.dumps(update["constraints"]) and "only permits" in model.calls[1][-1].content)
    model = _Scripted(split, split)
    update = RequirementDecomposerAgent(model)({"request": request})
    check("... still split after the retry: no decomposition (never a constraint that validates nothing)",
          update["constraints"] == [] and update["decomposition_error"]["type"] == "qualifier_split")
    pairs, error = parse_decomposition(json.dumps({"constraints": [
        {"text": "", "logical_operator": None}, {"text": "Every X must have a title.", "logical_operator": "AND"},
        {"text": "Other values are also allowed.", "logical_operator": None}]}))
    lines = error["message"].splitlines()
    check("several problems in one reply are reported together, in constraint order",
          lines[0].startswith("this reply has several problems") and len(lines) == 4
          and "constraint 1" in lines[1] and "constraint 2" in lines[2] and "constraint 3" in lines[3])


# -- C. structured replies -----------------------------------------------------------------------------------------

QUERY = (f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{EX}author> ?a . ?a <{EX}age> ?g . "
         f"FILTER(?g > 18) }} }}")
INTERPRETATION = {"semantic_summary": "A Book conforms when one of its authors is older than 18.",
                  "target_iri": EX + "Book",
                  "path_bindings": [{"role": "authors", "path": [{"property_iri": EX + "author", "inverse": False}],
                                     "meaning": "the book's authors"},
                                    {"role": "author_age", "path": [{"property_iri": EX + "author", "inverse": False},
                                                                    {"property_iri": EX + "age", "inverse": False}],
                                     "meaning": "their ages"}],
                  "quantification": [{"role": "author_age", "kind": "EXISTS", "n": None, "detail": None}],
                  "existence_conditions": [{"role": "authors", "requirement": "MUST_EXIST", "detail": None}],
                  "equality_semantics": {"kind": "IDENTITY_NOT_APPLICABLE", "detail": None},
                  "vacuity_semantics": {"kind": "NO_VALUE_VIOLATES", "detail": None}, "implementation_notes": []}
ALLOWED = {EX + "Book", EX + "author", EX + "age"}


def _interpretation(**overrides):
    return {**json.loads(json.dumps(INTERPRETATION)), **overrides}


def structured_replies():
    used = {EX + "author", EX + "age"}
    check("a well-formed interpretation passes",
          check_interpretation(_interpretation(), target=EX + "Book", authorized=ALLOWED,
                               used=used) is not None)
    bad = _interpretation(quantification=[{"role": "author with age > 18", "kind": "EXISTS", "n": None,
                                           "detail": None}],
                          existence_conditions={"role": "authors", "requirement": "MUST_EXIST", "detail": None})
    error = rejected(check_interpretation, bad, target=EX + "Book", authorized=ALLOWED,
                     used=used)
    lines = str(error).splitlines()
    check("an invalid quantification role AND existence_conditions given as an object: both in one rejection, the "
          "role message naming the allowed roles",
          error is not None and len(error.problems) == 2 and "quantification[0].role" in lines[1]
          and "'target', 'authors', 'author_age'" in lines[1] and "existence_conditions must be a list" in lines[2])
    error = rejected(check_query, QUERY, [EX + "Book", EX + "author", EX + "age"], ["C1.F9"], ALLOWED, {"C1.F1"}, accounted_texts=(OLDER,))
    check("used_iris listing an IRI the query does not write AND an unknown fact: both reported",
          error is not None and [t for t, _ in error.problems] == ["unknown_supporting_fact", "used_iris_mismatch"]
          and "extra ['http://example.org/lib#Book']" in str(error))
    again = rejected(check_query, QUERY, [EX + "Book", EX + "author", EX + "age"], ["C1.F9"], ALLOWED, {"C1.F1"}, accounted_texts=(OLDER,))
    check("the repair feedback is deterministic: the same reply, the same message", str(error) == str(again))
    unreadable = rejected(check_query, "SELECT DISTINCT $this WHERE { $this ", [], ["C1.F9"], ALLOWED, set())
    check("an unreadable query stops at once (nothing that depends on it is reported)",
          unreadable is not None and unreadable.type == "query_parse_error" and len(unreadable.problems) == 1)
    typed = QUERY.replace("WHERE { ", f"WHERE {{ $this <{RDF_TYPE}> <{EX}Book> . ")
    error = rejected(check_query, typed, [RDF_TYPE, EX + "Book", EX + "author", EX + "age"], [],
                     ALLOWED | {RDF_TYPE}, set(), target_class=EX + "Book", accounted_texts=(OLDER,))
    check("a required $this rdf:type <target class> test is refused (subclass instances would never be reported)",
          error is not None and error.type == "target_type_test")
    optional = QUERY.replace("WHERE { ", f"WHERE {{ OPTIONAL {{ $this <{RDF_TYPE}> <{EX}Book> }} ")
    check("... only when required: inside OPTIONAL it is not a condition",
          rejected(check_query, optional, [RDF_TYPE, EX + "Book", EX + "author", EX + "age"], [],
                   ALLOWED | {RDF_TYPE}, set(), target_class=EX + "Book", accounted_texts=(OLDER,)) is None)
    # The requirement accounts for the 18 it writes, not for a threshold it does not, even inside NOT EXISTS.
    invented = rejected(check_query, QUERY.replace("> 18", "> 21"), [EX + "author", EX + "age"], [], ALLOWED, set(),
                        accounted_texts=(OLDER,))
    check("... and the requirement as evidence never accounts for an invented 21 inside NOT EXISTS",
          invented is not None and [t for t, _ in invented.problems] == ["query_literals_accounted"])

    # The system's Direct kit is a qualified count (more than one adult author): its own query and
    # interpretation; the three independent problems of the first reply are the same.
    from tests.support.workflow import AGE_IRIS, DIRECT, EXISTS_QUERY, INTERPRETATION as KIT, Run, cases, review
    bad_reply = {"status": "GENERATED", "constraint_id": "C1", "select_query": EXISTS_QUERY,
                 "interpretation": bad, "used_iris": [EX + "Book", EX + "author", EX + "age"],
                 "supporting_fact_ids": [], "assumptions": []}
    good_reply = {**bad_reply, "interpretation": json.loads(json.dumps(KIT)), "used_iris": list(AGE_IRIS)}
    run = Run(DIRECT).script("direct_synthesizer", bad_reply, good_reply) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1"))
    result = run.go()
    retry = run.models["direct_synthesizer"].calls[1][-1].content
    check("Direct Synthesizer: one reply with three independent problems gets one repair request listing all three; "
          "the repaired reply is accepted within the one retry",
          result.valid and len(run.models["direct_synthesizer"].calls) == 2
          and all(part in retry for part in ("used_iris must list exactly", "quantification[0].role",
                                              "existence_conditions must be a list")))


# -- D. critic cases ------------------------------------------------------------------------------------------------

CONTEXT = {"facts": [], "entities": [{"iri": EX + "Book", "kind": "Class"}, {"iri": EX + "author", "kind": "Property"},
                                     {"iri": EX + "age", "kind": "Property"}]}
OLDER = "At least one author of every book must be older than 18; younger authors are also allowed."


def _meaning(condition):
    return {"focus": {"entity_iri": EX + "Book"}, "expression": {"kind": "COMPLEX_CONDITION",
                                                                 "condition_text": condition}}


def _evidence(condition="At least one author of the book has an age > 18; younger authors are allowed."):
    return CaseEvidence(OLDER, CONTEXT, ALLOWED, _meaning(condition))


def _lit(value):
    return {"literal": {"lexical_form": str(value), "datatype_iri": XSD + "integer", "language": None}}


def _authors(*ages):
    triples = []
    for n, age in enumerate(ages, 1):
        triples += [{"subject": "focus", "predicate_iri": EX + "author", "object": {"node": f"a{n}"}},
                    {"subject": f"a{n}", "predicate_iri": EX + "age", "object": _lit(age)}]
    return triples


def _case(case_id, expected, roles, triples, axes=("QUANTIFICATION",)):
    return {"case_id": case_id, "description": case_id, "expected": expected, "roles": list(roles),
            "triples": triples, "axes": list(axes),
            "citations": {"requirement_quotes": ["older than 18"], "fact_ids": []}}


BASE_CASES = [_case("none", "SHOULD_VIOLATE", ["ABSENCE"], []),
              _case("adult", "SHOULD_CONFORM", ["SATISFYING"], _authors(20)),
              _case("minor", "SHOULD_VIOLATE", ["VIOLATING"], _authors(10)),
              _case("mixed", "SHOULD_CONFORM", ["DISCRIMINATING"], _authors(20, 10))]
AT_18 = _case("exactly_18", "SHOULD_VIOLATE", ["BOUNDARY"], _authors(18), ("VALUES", "DIRECTION"))


def _shape(comparison):
    return Graph().parse(data=f"""@prefix sh: <http://www.w3.org/ns/shacl#> .
<urn:s> a sh:NodeShape ; sh:targetClass <{EX}Book> ; sh:sparql [ sh:select \"\"\"SELECT DISTINCT $this WHERE {{
  FILTER NOT EXISTS {{ $this <{EX}author> ?a . ?a <{EX}age> ?g . FILTER(?g {comparison} 18) }} }}\"\"\" ] .""",
                         format="turtle")


def critic_cases():
    confused = [*BASE_CASES[:3], _case("mixed", "SHOULD_CONFORM", ["MIXED"], _authors(20, 10),
                                       ("DISCRIMINATING", "QUANTIFICATION")), AT_18]
    error = rejected(read_critic_cases, confused, ["ABSENCE"], _evidence())
    check("a role used as an axis is named as such ('DISCRIMINATING is a role, not an axis')",
          error is not None and "DISCRIMINATING is a role, not an axis" in str(error))
    error = rejected(read_critic_cases, BASE_CASES, ["ABSENCE"], _evidence())
    check("the decided meaning compares with 18 (and counts at least one author): without a BOUNDARY case there, the "
          "cases are unusable (missing_boundary_case)",
          error is not None and error.type == "missing_boundary_case" and "\"> 18\"" in str(error) and "least one" in str(error))
    check("... with one BOUNDARY case at exactly 18 (one author), they are accepted",
          rejected(read_critic_cases, BASE_CASES + [AT_18], ["ABSENCE"], _evidence()) is None)
    check("a meaning without an ordered threshold needs no BOUNDARY case",
          rejected(read_critic_cases, BASE_CASES, ["ABSENCE"],
                   _evidence("One author of the book is its editor.")) is None)
    broken = [_case("none", "SHOULD_VIOLATE", ["ABSENCE"], []), _case("bad id!", "SHOULD_CONFORM", ["SATISFYING"], []),
              _case("x", "SHOULD_CONFORM", ["VIOLATING"], [])]
    error = rejected(read_critic_cases, broken, ["ABSENCE"], _evidence())
    check("independent problems of several cases (and the missing boundary) are reported together, in order",
          error is not None and [t for t, _ in error.problems] == ["invalid_case", "invalid_case",
                                                                   "missing_boundary_case"]
          and "cases[1]" in error.problems[0][1] and "cases[2]" in error.problems[1][1])
    strict, inclusive = _shape(">"), _shape(">=")
    target = {"kind": "CLASS", "iri": EX + "Book"}
    outcomes = [execute_critic_cases([AT_18], shapes, target, "urn:text2shacl:critic:t:")[0]["passed"]
                for shapes in (strict, inclusive)]
    check("the BOUNDARY case at exactly 18 tells '> 18' (passes) from '>= 18' (fails) — cases above or below cannot",
          outcomes == [True, False]
          and [execute_critic_cases([BASE_CASES[1]], shapes, target, "urn:text2shacl:critic:t:")[0]["passed"]
               for shapes in (strict, inclusive)] == [True, True])


# -- E. critic review -----------------------------------------------------------------------------------------------

AXES = ("TARGET", "PATHS", "VALUES", "DIRECTION", "QUANTIFICATION", "EXISTENCE", "VACUITY", "EQUALITY", "NEGATION",
        "LOGICAL_SCOPE", "ADDED_CONDITIONS", "CONDITION_COVERAGE")
TARGET = {"kind": "CLASS", "iri": EX + "Book", "origin": "EXPLICIT_MENTION", "supporting_fact_ids": []}


def _review(**overrides):
    axes = {name: {"axis": name, "verdict": "MATCH", "requirement_quotes": ["older than 18"], "fact_ids": [],
                   "detail": None} for name in AXES}
    axes.update(overrides)
    return list(axes.values())


def _absent(axis, verdict="MATCH", detail="nothing of the kind is in the implementation"):
    return {"axis": axis, "verdict": verdict, "requirement_quotes": [], "fact_ids": [], "detail": detail}


def critic_review():
    evidence = _evidence()
    check("a quote is matched as written, ignoring case and surrounding punctuation ('Older than 18.')",
          rejected(read_axis_reviews, _review(VALUES={**_review()[2], "requirement_quotes": ["Older than 18."]}),
                   evidence, TARGET) is None)
    invented = rejected(read_axis_reviews, _review(PATHS={**_review()[1], "requirement_quotes": ["age"]}),
                        evidence, TARGET)
    check("a quote that is not in the constraint ('age': the text says 'older') is refused",
          invented is not None and invented.type == "invalid_citation" and "'age'" in str(invented))
    bare = [{"axis": axis, "verdict": "MATCH"} for axis in AXES]
    check("a MATCH rests on the authoritative decided meaning: no quote, fact or detail is needed, on any axis",
          rejected(read_axis_reviews, bare, evidence, TARGET) is None)
    check("a MISMATCH with a detail saying what differs (no quote) is accepted",
          rejected(read_axis_reviews, _review(ADDED_CONDITIONS=_absent("ADDED_CONDITIONS", "MISMATCH",
                                                                       "the query adds a class test")),
                   evidence, TARGET) is None)
    check("... a MISMATCH without that detail is not",
          rejected(read_axis_reviews, _review(ADDED_CONDITIONS=_absent("ADDED_CONDITIONS", "MISMATCH", None)),
                   evidence, TARGET) is not None)
    error = rejected(read_axis_reviews, _review(PATHS={**_review()[1], "requirement_quotes": ["age"]},
                                                ADDED_CONDITIONS=_absent("ADDED_CONDITIONS", "MISMATCH", None),
                                                VALUES={**_review()[2], "verdict": "MAYBE"}),
                     evidence, TARGET)
    check("several axes wrong: every problem in one rejection, in axis order",
          error is not None and len(error.problems) == 3 and "axes[1]" in error.problems[0][1]
          and "axes[2]" in error.problems[1][1] and "axes[10]" in error.problems[2][1])


# -- F. nothing to ground -----------------------------------------------------------------------------------------

def no_anchors():
    from tests.support.workflow import CORE, Run

    ghost = {"text": "Every zorblat must be quaxed.", "links": (), "ground": None}
    run = Run(CORE, ghost, grounder=[CORE["ground"]("C1")])
    result = run.go()
    failures = [(f["constraint_id"], f["stage"], f["reason_code"])
                for f in run.state["constraint_execution_failures"]]
    # nothing linked is no dead end — recovery is tried. R4's bounded domain (tests/integration/workflows/test_fallback_admission.py
    # B): "must be quaxed" states no existence or absence it can read, so it abstains instead of a sh:minCount 1 over
    # whatever property it could find; C2 has no contribution, the abstention recorded.
    # R3 needs evidence — it no longer binds a whole-text property for
    # "quaxed" (the retired FALLBACK_PROPERTY), so R4 has nothing in its domain to read and abstains (ABSTAINED) instead
    # of refusing over an invented property (unsupported_fallback_semantics); the draft keeps R3's own outcome.
    drafts = {d["constraint_id"]: d for d in run.state.get("hitl_drafts") or []}
    decision = next(d for d in run.state["draft_decisions"] if d["constraint_id"] == "C2")
    check("a constraint with nothing linked: local to it, never a system error; C1 still approved; C2 recovery tried, "
          "R4 abstains (nothing linked, nothing in its domain), no invented term, no fabricated Shape; the run not "
          "valid, everything to review",
          failures == [("C2", "GROUNDING", "grounding_backend_failure")]
          and run.details["system_error"] is None
          and run.entry("C1")["status"] == "APPROVED_NOT_EMITTED" and not result.valid
          and result.status == "REVIEW_REQUIRED" and result.document_complete is False
          and {c["constraint_id"]: c["status"] for c in run.details["contributions"]} == {"C1": "READY", "C2": "FAILED"}
          and drafts["C2"]["status"] == "FAILED" and drafts["C2"]["artifact"] is None
          and "r4_admission_failures" not in drafts["C2"]["trace"]
          and (decision["draft_path"], decision["r4_outcome"]) == ("R3", "ABSTAINED")
          and not [a for a in run.state.get("assumptions") or [] if a.get("constraint_id") == "C2"]
          and not run.unused())


# -- G. recovery routes -----------------------------------------------------------------------------------------

def recovery_routes():
    validation = {"status": "VALID", "generation_mode": "SYNTHESIZED_FROM_REQUIREMENT", "checks": []}
    reviews = [{"axis": a, "verdict": "MATCH"} for a in AXES]
    invalid = {"status": "REJECTED", "category": "CRITIC_OUTPUT_INVALID", "axis_reviews": [], "cases": []}
    mismatch = {"status": "REJECTED", "category": "SEMANTIC_MISMATCH", "cases": [{"case_id": "x"}],
                "axis_reviews": [dict(r, verdict="MISMATCH") if r["axis"] == "VALUES" else r for r in reviews]}
    check("CRITIC_OUTPUT_INVALID never reaches the corrector; a valid SEMANTIC_MISMATCH does (FROM_REQUIREMENT)",
          correction_eligibility(validation, invalid) == (None, "critic_output_invalid")
          and correction_eligibility(validation, mismatch) == ("FROM_REQUIREMENT", "semantic_mismatch"))


# -- I. counting distinct values ------------------------------------------------------------------------------------

def counting():
    def count_shape(count):
        return Graph().parse(data=f"""@prefix sh: <http://www.w3.org/ns/shacl#> .
<urn:s> a sh:NodeShape ; sh:targetClass <{EX}Book> ; sh:sparql [ sh:select \"\"\"SELECT DISTINCT $this WHERE {{
  {{ SELECT $this ({count} AS ?n) WHERE {{ $this <{EX}author> ?a . ?a <{EX}age> ?g . FILTER(?g < 18) }}
    GROUP BY $this }} FILTER(?n > 2) }}\"\"\" ] .""", format="turtle")

    # Two young authors (within "at most two"), one of them with two recorded ages that both qualify.
    data = Graph().parse(data=f"""<urn:b> a <{EX}Book> ; <{EX}author> <urn:a1>, <urn:a2> .
<urn:a1> <{EX}age> 15, 16 . <urn:a2> <{EX}age> 12 .""", format="turtle")
    plain = validate(data, shacl_graph=count_shape("COUNT(?a)"))[0]
    distinct = validate(data, shacl_graph=count_shape("COUNT(DISTINCT ?a)"))[0]
    check("one entity in two join solutions: COUNT(?a) counts 3 and violates 'at most two', COUNT(DISTINCT ?a) "
          "counts the 2 authors and conforms", (plain, distinct) == (False, True))
    query = (f"SELECT DISTINCT $this WHERE {{ {{ SELECT $this (COUNT(?a) AS ?n) WHERE {{ $this <{EX}author> ?a . "
             f"?a <{EX}age> ?g . FILTER(?g < 18) }} GROUP BY $this }} FILTER(?n > 2) }}")
    error = rejected(check_query, query, [EX + "author", EX + "age"], [], ALLOWED, set(), accounted_values=(18, 2))
    check("every model-written query is refused a plain COUNT (count_without_distinct); COUNT(DISTINCT) passes",
          error is not None and error.type == "count_without_distinct"
          and rejected(check_query, query.replace("COUNT(?a)", "COUNT(DISTINCT ?a)"), [EX + "author", EX + "age"],
                       [], ALLOWED, set(), accounted_values=(18, 2)) is None)
    check("the scanner value of a count threshold is exact (Decimal), not a float",
          [c["value"] for c in comparisons("at most 2 authors")] == [Decimal(2)])


# -- J. numbers written as words -----------------------------------------------------------------------------------

def numbers_written_as_words():
    check("J.G. no accidental match: '12' does not write 2, 'twenty' does not write 2, '2.5' does not write 2",
          not number_written(2, "at most 12 authors") and not number_written(2, "at most twenty authors")
          and not number_written(2, "a weight of 2.5") and number_written(2, "at most 2 authors"))
    check("J.H. compounds are read whole: 'twenty one' and 'twenty-one' write 21 (not 20, not 1); 'ninety-nine' 99",
          word_numbers("twenty one") == {21} and word_numbers("Twenty-One authors") == {21}
          and not number_written(1, "twenty-one authors") and not number_written(20, "twenty-one authors")
          and number_written(99, "ninety-nine pages") and word_numbers("zero, nineteen, forty") == {0, 19, 40})
    check("J. no number word, no number: 'several', 'a couple of', ordinals and hundreds write none",
          word_numbers("several authors, a couple of editors, the second edition, a hundred pages") == set())

    def literal_run(text, written, condition):
        # A compared value ("younger than...") has its property authorized, as a complete meaning needs.
        # these meanings are structured (a bound, a comparison), never DIRECT: the literal is the count or the value.
        value = [("younger", "PROPERTY", "age")] if "younger" in text else []
        if value:
            reply = {"status": "GROUNDED", "expression": {
                "kind": "COMPARISON", "path": [{"property": "A2"}, {"property": "A3"}], "operator": "<",
                "literal": {"text": written, "datatype": "INTEGER"}}}
        else:
            reply = {"status": "GROUNDED", "expression": {"kind": "CARDINALITY", "path": [{"property": "A2"}],
                                                          "max_count": int(written)}}
        return _ground(_grounding_input(text, ("book", "CLASS", "Book"), ("authors", "PROPERTY", "author"), *value),
                       reply, reply)

    cases = (("A", "Every book may have at most two authors.", "2", True),
             ("B", "Every book may have at most 2 authors.", "2", True),
             ("C", "Every book may have only authors younger than eighteen.", "18", True),
             ("D", "Every book may have only authors younger than 18.", "18", True),
             ("E", "Every book may have at most three authors.", "2", False),
             ("F", "Every book may have several authors.", "2", False))
    for letter, text, written, accepted in cases:
        execution, model = literal_run(text, written, f"For each Book, the decided count or value is compared with "
                                                      f"{written}.")
        expression = _decided(execution).get("expression") or {}
        if accepted:
            check(f"J.{letter}. {text!r}, a literal {written!r}: accepted in one call, the literal kept as written",
                  len(model.calls) == 1 and (expression.get("right_literal") == {"lexical_form": written,
                                                                                  "datatype": "INTEGER"}
                                             or expression.get("max_count") == int(written)))
        else:
            retry = model.calls[1][-1]["content"] if len(model.calls) > 1 else ""
            check(f"J.{letter}. {text!r}, a literal {written!r}: not written, asked again once, then the constraint "
                  f"fails (invalid_literal)", len(model.calls) == 2 and _error(execution) == "invalid_literal"
                  and f"max_count {written} is not written in the constraint" in retry)
    value = _grounding_input("Every book has at most twenty-one authors.", ("book", "CLASS", "Book"),
                             ("authors", "PROPERTY", "author"))

    def most(n):
        return {"status": "GROUNDED", "expression": {"kind": "CARDINALITY", "path": [{"property": "A2"}],
                                                     "max_count": n}}
    execution, model = _ground(value, most(21), most(21))
    check("J.H. a count written as a compound word ('twenty-one') supports max_count 21",
          len(model.calls) == 1 and _decided(execution)["expression"]["max_count"] == 21)
    execution, model = _ground(value, most(20), most(20))
    check("... and never 20, a part of it", len(model.calls) == 2 and _error(execution) == "invalid_literal")
    check("J.I. the comparator guard still reads the word: 'at most two authors' decided as 'fewer than 2 authors' is "
          "a contradiction; as 'at most 2 authors' it is not",
          [(str(c["value"]), c["requirement"]["operator"], c["meaning"]["operator"]) for c in comparator_conflicts(
              "Every book may have at most two authors.",
              {"kind": "COMPLEX_CONDITION", "condition_text": "a Book has fewer than 2 authors"})]
          == [("2", "<=", "<")]
          and comparator_conflicts("Every book may have at most two authors.",
                                   {"kind": "COMPLEX_CONDITION", "condition_text": "a Book has at most 2 authors"}) == [])
    smoke_08 = {"kind": "COMPLEX_CONDITION", "condition_text": "For each Book, the number of associated authors "
                                                              "whose age is less than 18 must be at most 2."}
    check("J.J. the smoke-08 meaning's boundary obligations are unchanged: VALUE < 18, COUNT <= 2",
          [(o["kind"], str(o["threshold"]), o["operator"])
           for o in boundary_obligations(smoke_08, [EX + "age"])] == [("VALUE", "18", "<"), ("COUNT", "2", "<=")])


if __name__ == "__main__":
    main()
