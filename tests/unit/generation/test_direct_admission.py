"""DIRECT_SYNTHESIS_REQUIRED is exceptional — semantics understood, target fixed, terms authorized, and ONE
indispensable semantic feature outside the Semantic IR.

    python tests/unit/generation/test_direct_admission.py [--no-mutations]

Model-free and offline: scripted Grounder replies through the real reader (``ground_constraint`` over real
``ConstraintGroundingInput``s), the deterministic admission of a Direct grounding record (``direct_grounding_problem``,
shared by the reader, the planner and ``system.direct_route_admitted``), and scripted system runs. Canonical
definitions:

  GROUNDED                   the semantics fit the Semantic IR (whatever route compiles it: Core, SPARQL, synthesis
                             from the IR);
  SEMANTIC_GAP               the semantics cannot yet be grounded faithfully (a term, a link, a value, a target);
  DIRECT_SYNTHESIS_REQUIRED  the semantics are grounded, but one indispensable feature is outside the Semantic IR.

Groups:
  A  the Direct taxonomy: one closed source of truth (``direct_feature_support``), obsolete / representable / invalid
     names refused.
  B  genuine Direct: each admissible feature, stated by local words, is admitted.
  C  Core-representable semantics never Direct (feature names, representable readings, the existential GROUNDED).
  D  structured non-Core semantics never Direct (a need for SPARQL is no reason).
  E  gap categories never Direct (authority, link role, value, target).
  F  context never Direct (a question first; the final attempt has no Direct fallback).
  G  malformed IR never escapes into Direct.
  H  compiler gaps and bugs never reach Direct.
  I  defense in depth: a forged Direct grounding is refused by the planner and the system gate.
  J  a genuine Direct run: fixed target, fixed authority, provenance.
  K  prompts and interfaces.
  M  mutations (``tests/support/direct_admission_mutations.py``): each over-admission is caught by the groups above.

Before the production change every check that needs the new contract fails (RED); an exception in a check
counts as a failure and prints where it was raised (the first responsible path).
"""
from tests.support.paths import ROOT as TEST_ROOT

import contextlib
import copy
import json
import os
import sys
import traceback
import typing
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from tests.support.target_selection import configured, term  # noqa: E402
from tests.unit.understanding.test_grounder_contract import (  # noqa: E402
    CLASS, DATATYPE, EX, OBJECT, accepted, g, gi, path, refused, resolve, status,
)

import text2shacl.understanding.grounding.grounder as grounder  # noqa: E402
import tests.support.workflow as s  # noqa: E402
from text2shacl.workflows import state as state_module# noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.generation.planning import planner# noqa: E402
from text2shacl.generation.direct_sparql import synthesizer as direct_module# noqa: E402
from text2shacl.understanding.grounding import registry_classification# noqa: E402
from text2shacl.shacl.constraint_registry import default_constraint_registry  # noqa: E402

CHECKS, FAILED = [], []
QUIET = [False]
REGISTRY = default_constraint_registry()
FEATURES = ("QUALIFIED_VALUE_COUNT", "AGGREGATE", "ARITHMETIC", "CROSS_NODE_COMPARISON", "PATH_CLOSURE",
            "STRING_RELATION", "CHECK_DIGIT")
SKIPPED = {"constraint_id": "C1", "status": "SKIPPED", "plan": None, "skip_reason": "direct_synthesis_required"}


def check(name, condition):
    """``condition``: a value or a zero-argument callable; an exception is a failure, with where it was raised."""
    where = None
    if callable(condition):
        try:
            condition = condition()
        except Exception as exc:  # noqa: BLE001 — RED: an API the contract does not have yet
            frame = traceback.extract_tb(exc.__traceback__)[-1]
            where = f"{type(exc).__name__}: {exc} @ {os.path.relpath(frame.filename, REPO)}:{frame.lineno}"
            condition = False
    CHECKS.append(bool(condition))
    if not condition:
        FAILED.append((name, where))
    if not QUIET[0]:
        print(f"{'ok  ' if condition else 'FAIL'} {name}" + (f"\n     {where}" if where else ""))


# --- fixtures ----------------------------------------------------------------------------------------------------

class Replies:
    """A scripted model: each call answers the next reply (the last one repeats); records the calls."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def invoke(self, messages):
        self.calls.append(copy.deepcopy(messages))
        reply = self.replies[min(len(self.calls), len(self.replies)) - 1]
        return reply if isinstance(reply, str) else json.dumps(reply)


def run(grounding_input, *replies, **kwargs):
    model = Replies(*[resolve(r, grounding_input) for r in replies])
    return grounder.ground_constraint(grounding_input, model=model, **kwargs), model


def direct(condition, properties, feature, phrase, entities=(), values=(), **extra):
    expression = {"kind": "COMPLEX_CONDITION", "condition": condition, "mentioned_properties": list(properties)}
    if entities:
        expression["mentioned_entities"] = list(entities)
    if values:
        expression["values"] = list(values)
    return {"status": "DIRECT_SYNTHESIS_REQUIRED", "reason_code": "unsupported_semantics", "detail": "x",
            "unrepresentable": {"feature": feature, "phrase": phrase}, "expression": expression, **extra}


def is_direct(execution):
    return execution.outcome is not None and execution.outcome["status"] == "DIRECT_SYNTHESIS_REQUIRED"


def refused_as(execution, code):
    """Refused (inadmissible_outcome) with the admission code ``code`` in its message."""
    return refused(execution, "inadmissible_outcome") and f"[{code}]" in execution.error["message"]


def record(execution, cid="C1"):
    """The grounding record the agent would store for ``execution``'s outcome (``semantic_grounder``)."""
    outcome = execution.outcome
    meaning = outcome["semantic_constraint"]
    return {"constraint_id": cid, "status": outcome["status"], "semantic_constraint": meaning,
            "registry_classification": registry_classification.classify(meaning, REGISTRY) if meaning else None,
            "retrieval_request": outcome["retrieval_request"], "reason": outcome["reason"],
            **({"immaterial_mentions": outcome["immaterial_mentions"]} if "immaterial_mentions" in outcome else {})}


def problem(grounding, grounding_input):
    return grounder.direct_grounding_problem(grounding, grounding_input)


def admitted(grounding, plan, grounding_input):
    return bool(system_module.direct_route_admitted(grounding, plan, grounding_input))


def code_of(found):
    return found[0] if found else None


# The genuine feature cases (group B): (name, grounding input, reply). Each states its feature with local words,
# every term it needs authorized, its target fixed.
def genuine_cases():
    book_age = gi("Every Book must have more than one author whose age is over 18.",
                  term("Book", "CLASS", EX + "Book", CLASS), term("author", "PROPERTY", EX + "author", OBJECT),
                  term("age", "PROPERTY", EX + "age", DATATYPE))
    invoice = gi("The sum of the line amounts must equal the invoice total.",
                 term("line amounts", "PROPERTY", EX + "lineAmount", DATATYPE),
                 term("invoice total", "PROPERTY", EX + "invoiceTotal", DATATYPE), focus=("CLASS", EX + "Invoice"))
    period = gi("The end year minus the start year must be at most 4.",
                term("end year", "PROPERTY", EX + "endYear", DATATYPE),
                term("start year", "PROPERTY", EX + "startYear", DATATYPE), focus=("CLASS", EX + "Term"))
    isbn = gi("No two books may share the same ISBN.", term("books", "CLASS", EX + "Book", CLASS),
              term("ISBN", "PROPERTY", EX + "isbn", DATATYPE))
    ancestry = gi("A Taxon must not be its own ancestor through the broader relation, transitively.",
                  term("Taxon", "CLASS", EX + "Taxon", CLASS), term("broader", "PROPERTY", EX + "broader", OBJECT))
    label = gi("The label must start with the value of the code.",
               term("label", "PROPERTY", EX + "label", DATATYPE), term("code", "PROPERTY", EX + "code", DATATYPE),
               focus=("CLASS", EX + "Concept"))
    gtin = gi("The GTIN must have a valid check digit.", term("GTIN", "PROPERTY", EX + "gtin", DATATYPE),
              focus=("CLASS", EX + "Product"))
    return [
        ("QUALIFIED_VALUE_COUNT (more than one value satisfying a condition)", book_age,
         direct("more than one author has an age over 18", ["@author", "@age"], "QUALIFIED_VALUE_COUNT",
                "more than one author whose age is over 18", values=[{"text": "18", "datatype": "INTEGER"}])),
        ("AGGREGATE (a sum over values)", invoice,
         direct("the sum of the line amounts equals the invoice total", ["@lineAmount", "@invoiceTotal"],
                "AGGREGATE", "The sum of the line amounts")),
        ("ARITHMETIC (a value computed from two others)", period,
         direct("endYear minus startYear is at most 4", ["@endYear", "@startYear"], "ARITHMETIC",
                "The end year minus the start year", values=[{"text": "4", "datatype": "INTEGER"}])),
        ("CROSS_NODE_COMPARISON (uniqueness among the focus nodes)", isbn,
         direct("no two books have the same isbn value", ["@isbn"], "CROSS_NODE_COMPARISON",
                "No two books may share")),
        ("PATH_CLOSURE (a path of any length)", ancestry,
         direct("the taxon is not reachable from itself through broader+", ["@broader"], "PATH_CLOSURE",
                "its own ancestor through the broader relation, transitively")),
        ("STRING_RELATION (one value starts with another value)", label,
         direct("the label starts with the code's value", ["@label", "@code"], "STRING_RELATION",
                "start with the value of the code")),
        ("CHECK_DIGIT (a checksum computed from the value's own characters)", gtin,
         direct("the gtin's last digit is its GS1 check digit", ["@gtin"], "CHECK_DIGIT", "a valid check digit")),
    ]


def genuine_record(cid="C1"):
    """A genuine admitted Direct grounding and its input (the qualified count of group B), for constraint ``cid``
    (relabelled from C1: its ids, mention ids and link references)."""
    _, value, reply = genuine_cases()[0]
    execution, _ = run(value, reply)
    pair = (record(execution), value)
    if cid != "C1":
        pair = json.loads(json.dumps(pair).replace('"C1"', f'"{cid}"').replace("C1.M", f"{cid}.M"))
    return tuple(pair)


# --- A: taxonomy -------------------------------------------------------------------------------------------------

def group_a():
    check("A1 one closed taxonomy (DIRECT_FEATURES): exactly the seven features, each with its definition",
          lambda: tuple(grounder.DIRECT_FEATURES) == FEATURES and all(isinstance(v, str) and v
                                                                       for v in grounder.DIRECT_FEATURES.values()))
    check("A2 UNREPRESENTABLE_FEATURES and state.UnrepresentableFeature are that taxonomy (one source of truth)",
          lambda: grounder.UNREPRESENTABLE_FEATURES == FEATURES
          and set(typing.get_args(state_module.UnrepresentableFeature)) == set(FEATURES))
    check("A3 direct_feature_support: every taxonomy feature is GENUINELY_UNREPRESENTABLE",
          lambda: all(grounder.direct_feature_support(f) == "GENUINELY_UNREPRESENTABLE" for f in FEATURES))
    representable = ("CARDINALITY", "NODE_KIND", "CLOSED", "EVERY_VALUE", "FLOAT", "DOUBLE", "ANY_URI", "LANG_STRING",
                     "IF_THEN", "XOR", "NOT", "OR", "AND", "COMPARISON", "STRING_FORM", "VALUE_IN", "INVERSE_PATH",
                     "SEQUENCE_PATH", "PATH_COMPARISON")
    check("A4 an IR construct named as a feature (CARDINALITY, NODE_KIND, CLOSED, EVERY_VALUE, FLOAT, LANG_STRING, "
          "logic, paths, path comparison) is REPRESENTABLE",
          lambda: all(grounder.direct_feature_support(f) == "REPRESENTABLE" for f in representable))
    check("A5 an obsolete feature (EXTERNAL_CHECK, since split) and non-semantic names (SPARQL_REQUIRED, "
          "COMPLEX_EXPRESSION, LONG_SENTENCE, MODEL_UNCERTAIN) are INVALID_FEATURE",
          lambda: all(grounder.direct_feature_support(f) == "INVALID_FEATURE"
                      for f in ("EXTERNAL_CHECK", "SPARQL_REQUIRED", "COMPLEX_EXPRESSION", "LONG_SENTENCE",
                                "MODEL_UNCERTAIN", "", None, 3)))
    check("A6 the admission codes are a closed list of semantic reasons (no 'wrong answer')",
          lambda: {"direct_feature_representable", "direct_feature_invalid", "direct_phrase_not_local",
                   "direct_phrase_without_feature", "direct_representable_reading", "direct_outside_data",
                   "direct_missing_authority", "direct_no_target", "direct_target_mismatch",
                   "direct_not_complex_condition", "direct_unauthorized_term", "direct_reason_missing"}
          <= set(grounder.DIRECT_ADMISSION_CODES))


# --- B: genuine Direct -------------------------------------------------------------------------------------------

def group_b():
    for name, value, reply in genuine_cases():
        check(f"B {name}: admitted DIRECT_SYNTHESIS_REQUIRED, feature and phrase recorded",
              lambda v=value, r=reply: (lambda e: is_direct(e)
                                        and e.outcome["reason"]["feature"] == r["unrepresentable"]["feature"]
                                        and e.outcome["reason"]["phrase"] == r["unrepresentable"]["phrase"])(
                  run(v, r)[0]))
    check("B8 a genuine record passes the shared deterministic admission (direct_grounding_problem None)",
          lambda: problem(*genuine_record()) is None)
    _, value, reply = genuine_cases()[0]
    partial = gi("Every Book must have exactly one title and more than one author whose age is over 18.",
                 term("Book", "CLASS", EX + "Book", CLASS), term("title", "PROPERTY", EX + "title", DATATYPE),
                 term("author", "PROPERTY", EX + "author", OBJECT), term("age", "PROPERTY", EX + "age", DATATYPE))
    check("B9 partial representability: a representable conjunct (exactly one title) beside an indispensable "
          "qualified count — the atomic condition may be Direct as a whole",
          lambda: is_direct(run(partial, direct("exactly one title and more than one adult author",
                                                ["@title", "@author", "@age"], "QUALIFIED_VALUE_COUNT",
                                                "more than one author whose age is over 18"))[0]))


# --- C: Core-representable semantics -----------------------------------------------------------------------------

def group_c():
    total = gi("The sum of the line amounts must equal the invoice total.",
               term("line amounts", "PROPERTY", EX + "lineAmount", DATATYPE),
               term("invoice total", "PROPERTY", EX + "invoiceTotal", DATATYPE), focus=("CLASS", EX + "Invoice"))
    for feature in ("CARDINALITY", "NODE_KIND", "CLOSED", "EVERY_VALUE", "FLOAT", "LANG_STRING", "XOR", "IF_THEN"):
        check(f"C1 a Direct naming the IR construct {feature} -> refused (direct_feature_representable)",
              lambda f=feature: refused_as(run(total, direct("x", ["@lineAmount"], f,
                                                             "The sum of the line amounts"))[0],
                                           "direct_feature_representable"))
    adult = gi("Every Book must have at least one author whose age is over 18.",
               term("Book", "CLASS", EX + "Book", CLASS), term("author", "PROPERTY", EX + "author", OBJECT),
               term("age", "PROPERTY", EX + "age", DATATYPE))
    check("C2 an existential ('at least one author whose ...') is no qualified count: refused "
          "(direct_representable_reading)",
          lambda: refused_as(run(adult, direct("some author is over 18", ["@author", "@age"], "QUALIFIED_VALUE_COUNT",
                                               "at least one author whose age is over 18"))[0],
                             "direct_representable_reading"))
    existential = g({"kind": "LOGICAL", "operator": "NOT", "operands": [
        {"kind": "EVERY_VALUE", "path": path("author"), "condition": {"kind": "LOGICAL", "operator": "NOT", "operands": [
            {"kind": "LOGICAL", "operator": "AND", "operands": [
                {"kind": "CARDINALITY", "path": path("age"), "min_count": 1},
                {"kind": "COMPARISON", "path": path("age"), "operator": ">",
                 "literal": {"text": "18", "datatype": "INTEGER"}}]}]}}]})
    grounded_existential = lambda: run(adult, existential)[0]  # noqa: E731
    check("C3 ... and GROUNDED as NOT(EVERY_VALUE(author, NOT(AND(min 1 age, age > 18)))): admitted without a "
          "negation word (the existential idiom)", lambda: accepted(grounded_existential()))
    check("C3b ... which plans SHACL Core (Core-representable)",
          lambda: planner.semantic_route_family(grounded_existential().outcome["semantic_constraint"])
          == "SHACL_CORE")
    lonely = gi("Every Book must have an author who is a Person.", term("Book", "CLASS", EX + "Book", CLASS),
                term("author", "PROPERTY", EX + "author", OBJECT), term("Person", "CLASS", EX + "Person", CLASS))
    check("C3c a NOT nobody wrote, outside the existential idiom, is still refused (unstated_semantics)",
          lambda: refused(run(lonely, g({"kind": "LOGICAL", "operator": "NOT", "operands": [
              {"kind": "CARDINALITY", "path": path("author"), "max_count": 0}]}))[0], "unstated_semantics"))
    none_ = gi("None of its authors may be younger than 18.", term("authors", "PROPERTY", EX + "author", OBJECT),
               term("younger", "PROPERTY", EX + "age", DATATYPE), focus=("CLASS", EX + "Book"))
    check("C4 a universal ('none of its authors') is EVERY_VALUE: refused as a qualified count",
          lambda: refused(run(none_, direct("no author under 18", ["@author", "@age"], "QUALIFIED_VALUE_COUNT",
                                            "None of its authors"))[0], "inadmissible_outcome"))
    count = gi("The number of authors must be at most 5.", term("authors", "PROPERTY", EX + "author", OBJECT),
               focus=("CLASS", EX + "Book"))
    check("C5 a number of values is a CARDINALITY: 'The number of authors' proves no AGGREGATE",
          lambda: refused(run(count, direct("at most five authors", ["@author"], "AGGREGATE",
                                            "The number of authors"))[0], "inadmissible_outcome"))
    total_count = gi("The total number of authors must be at most 5.",
                     term("authors", "PROPERTY", EX + "author", OBJECT), focus=("CLASS", EX + "Book"))
    check("C5b 'total number of' is a count too, never an AGGREGATE",
          lambda: refused(run(total_count, direct("at most five authors", ["@author"], "AGGREGATE",
                                                  "The total number of authors"))[0], "inadmissible_outcome"))
    unique = gi("Every Book must have a unique identifier.", term("Book", "CLASS", EX + "Book", CLASS),
                term("identifier", "PROPERTY", EX + "identifier", DATATYPE))
    check("C6 'a unique identifier' (one value: max_count 1) proves no CROSS_NODE_COMPARISON",
          lambda: refused(run(unique, direct("exactly one identifier", ["@identifier"], "CROSS_NODE_COMPARISON",
                                             "a unique identifier"))[0], "inadmissible_outcome"))
    times = gi("A keyword may appear at most two times.", term("keyword", "PROPERTY", EX + "keyword", DATATYPE),
               focus=("CLASS", EX + "Book"))
    check("C7 'at most two times' is a CARDINALITY, no ARITHMETIC",
          lambda: refused(run(times, direct("at most two keywords", ["@keyword"], "ARITHMETIC", "at most two times"))[0],
                          "inadmissible_outcome"))
    hierarchy = gi("Each node in the hierarchy must have exactly one parent.",
                   term("node", "CLASS", EX + "Node", CLASS), term("parent", "PROPERTY", EX + "parent", OBJECT))
    check("C8 'in the hierarchy' names no transitive path: no PATH_CLOSURE",
          lambda: refused(run(hierarchy, direct("exactly one parent", ["@parent"], "PATH_CLOSURE",
                                                "in the hierarchy"))[0], "inadmissible_outcome"))
    connected = gi("Every node must be connected to a parent.", term("node", "CLASS", EX + "Node", CLASS),
                   term("parent", "PROPERTY", EX + "parent", OBJECT))
    check("C8b 'connected to a parent' is one step: no PATH_CLOSURE",
          lambda: refused(run(connected, direct("has a parent", ["@parent"], "PATH_CLOSURE",
                                                "connected to a parent"))[0], "inadmissible_outcome"))
    substring = gi("The label must contain the substring 'ABC'.", term("label", "PROPERTY", EX + "label", DATATYPE),
                   focus=("CLASS", EX + "Concept"))
    check("C9 a string against a written constant is a STRING_FORM pattern: no STRING_RELATION",
          lambda: refused(run(substring, direct("label contains ABC", ["@label"], "STRING_RELATION",
                                                "contain the substring 'ABC'"))[0], "inadmissible_outcome"))
    same = gi("The label must be the same text as the title.", term("label", "PROPERTY", EX + "label", DATATYPE),
              term("title", "PROPERTY", EX + "title", DATATYPE), focus=("CLASS", EX + "Concept"))
    check("C9b exact equality of two values is a COMPARISON (=): 'the same text as' proves no STRING_RELATION",
          lambda: refused(run(same, direct("label equals title", ["@label", "@title"], "STRING_RELATION",
                                           "the same text as the title"))[0], "inadmissible_outcome"))
    doi = gi("The DOI must be a registered DOI.", term("DOI", "PROPERTY", EX + "doi", DATATYPE),
             focus=("CLASS", EX + "Article"))
    check("C12 a registry check is not decided by the data: never Direct (direct_outside_data)",
          lambda: refused_as(run(doi, direct("the doi is registered", ["@doi"], "CHECK_DIGIT",
                                             "a registered DOI"))[0], "direct_outside_data"))
    xor = gi("A record must have either a title or a label, but not both.",
             term("record", "CLASS", EX + "Record", CLASS), term("title", "PROPERTY", EX + "title", DATATYPE),
             term("label", "PROPERTY", EX + "label", DATATYPE))
    check("C10 logical structure (XOR) is no Direct, whatever the feature claimed",
          lambda: refused(run(xor, direct("title xor label", ["@title", "@label"], "QUALIFIED_VALUE_COUNT",
                                          "either a title or a label, but not both"))[0], "inadmissible_outcome"))
    closed = gi("A Person may have no properties other than name and email.",
                term("Person", "CLASS", EX + "Person", CLASS), term("name", "PROPERTY", EX + "name", DATATYPE),
                term("email", "PROPERTY", EX + "email", DATATYPE))
    check("C11 closure (CLOSED) is no Direct: 'other than' proves no CROSS_NODE_COMPARISON",
          lambda: refused(run(closed, direct("closed to name and email", ["@name", "@email"],
                                             "CROSS_NODE_COMPARISON", "no properties other than name and email"))[0],
                          "inadmissible_outcome"))


# --- Q: the qualified-count boundary (zero / one) ----------------------------------------------------------------

def qvc_input(phrase):
    """'Every Book must have <phrase>.' over Book, author, age (A1, A2, A3)."""
    return gi(f"Every Book must have {phrase}.", term("Book", "CLASS", EX + "Book", CLASS),
              term("author" if "author " in phrase else "authors", "PROPERTY", EX + "author", OBJECT),
              term("age", "PROPERTY", EX + "age", DATATYPE))


ADULT = {"kind": "LOGICAL", "operator": "AND", "operands": [
    {"kind": "CARDINALITY", "path": path("age"), "min_count": 1},
    {"kind": "COMPARISON", "path": path("age"), "operator": ">", "literal": {"text": "18", "datatype": "INTEGER"}}]}
SOME_ADULT = g({"kind": "LOGICAL", "operator": "NOT", "operands": [
    {"kind": "EVERY_VALUE", "path": path("author"), "condition": {"kind": "LOGICAL", "operator": "NOT",
                                                                  "operands": [ADULT]}}]})
NO_ADULT = g({"kind": "EVERY_VALUE", "path": path("author"), "condition": {"kind": "LOGICAL", "operator": "NOT",
                                                                           "operands": [ADULT]}})
# (phrase, the GROUNDED reading or None when the qualified count is genuinely outside the IR)
QUALIFIED = [
    ("at least one author whose age is over 18", SOME_ADULT),
    ("more than zero authors whose age is over 18", SOME_ADULT),
    ("exactly zero authors whose age is over 18", NO_ADULT),
    ("at most zero authors whose age is over 18", NO_ADULT),
    ("no more than zero authors whose age is over 18", NO_ADULT),
    ("fewer than one author whose age is over 18", NO_ADULT),
    ("less than one author whose age is over 18", NO_ADULT),
    ("more than one author whose age is over 18", None),
    ("at least two authors whose age is over 18", None),
    ("at most one author whose age is over 18", None),
    ("exactly one author whose age is over 18", None),
    ("exactly three authors whose age is over 18", None),
    ("fewer than two authors whose age is over 18", None),
]


def qvc_direct(phrase):
    return direct("the qualified count of adult authors", ["@author", "@age"], "QUALIFIED_VALUE_COUNT", phrase,
                  values=[{"text": "18", "datatype": "INTEGER"}])


def group_q():
    genuine, _ = genuine_record()
    for phrase, reading in QUALIFIED:
        value = qvc_input(phrase)
        if reading is None:
            check(f"Q '{phrase}': a bounded qualified count (no IR construct) -> admitted Direct "
                  f"QUALIFIED_VALUE_COUNT", lambda v=value, p=phrase: is_direct(run(v, qvc_direct(p))[0]))
            continue
        shape = "NOT(EVERY_VALUE(author, NOT(C)))" if reading is SOME_ADULT else "EVERY_VALUE(author, NOT(C))"
        check(f"Q '{phrase}': no Direct (direct_representable_reading)",
              lambda v=value, p=phrase: refused_as(run(v, qvc_direct(p))[0], "direct_representable_reading"))
        check(f"Q '{phrase}': GROUNDED as {shape}, no negation word needed",
              lambda v=value, r=reading: accepted(run(v, r)[0]))
        forged = {**copy.deepcopy(genuine), "reason": {**genuine["reason"], "phrase": phrase}}
        check(f"Q '{phrase}': a forged QUALIFIED_VALUE_COUNT record with it is refused downstream "
              f"(direct_grounding_problem: direct_representable_reading)",
              lambda f=forged, v=value: code_of(problem(f, v)) == "direct_representable_reading")
    check("Q the two readings are not interchangeable: 'exactly zero ... whose' grounded as the existential "
          "NOT(EVERY_VALUE(..., NOT ...)) is refused (its outer NOT is no zero count's)",
          lambda: refused(run(qvc_input("exactly zero authors whose age is over 18"), SOME_ADULT)[0],
                          "unstated_semantics"))
    check("Q ... nor 'at least one ... whose' as EVERY_VALUE(..., NOT ...) (no zero count stated)",
          lambda: refused(run(qvc_input("at least one author whose age is over 18"), NO_ADULT)[0],
                          "unstated_semantics"))
    some = qvc_input("at least one author whose age is over 18")
    check("Q an unrelated NOT beside an existential cue still needs a negation word (the idiom is narrow)",
          lambda: refused(run(some, g({"kind": "LOGICAL", "operator": "NOT", "operands": [
              {"kind": "COMPARISON", "path": path("author", "age"), "operator": ">",
               "literal": {"text": "18", "datatype": "INTEGER"}}]}))[0], "unstated_semantics"))
    zero = qvc_input("exactly zero authors whose age is over 18")
    check("Q ... and beside a zero-count cue too",
          lambda: refused(run(zero, g({"kind": "LOGICAL", "operator": "NOT", "operands": [
              {"kind": "CARDINALITY", "path": path("author"), "min_count": 1}]}))[0], "unstated_semantics"))


# --- D: structured non-Core --------------------------------------------------------------------------------------

def group_d():
    loan = gi("The start date must be the same as the withdrawal date of its copy.",
              term("start date", "PROPERTY", EX + "startDate", DATATYPE),
              term("withdrawal date", "PROPERTY", EX + "withdrawalDate", DATATYPE),
              term("copy", "PROPERTY", EX + "copy", OBJECT), focus=("CLASS", EX + "Loan"))
    check("D1 path = path through two steps (structured non-Core) is no Direct: 'the same as' proves no "
          "STRING_RELATION or CROSS_NODE_COMPARISON",
          lambda: all(refused(run(loan, direct("start = copy/withdrawal", ["@startDate", "@copy", "@withdrawalDate"],
                                               f, "the same as the withdrawal date of its copy"))[0],
                              "inadmissible_outcome") for f in ("STRING_RELATION", "CROSS_NODE_COMPARISON")))
    before = gi("The start date must be before the withdrawal date of its copy.",
                term("start date", "PROPERTY", EX + "startDate", DATATYPE),
                term("withdrawal date", "PROPERTY", EX + "withdrawalDate", DATATYPE),
                term("copy", "PROPERTY", EX + "copy", OBJECT), focus=("CLASS", EX + "Loan"))
    check("D2 a multi-step comparison is no ARITHMETIC ('before')",
          lambda: refused(run(before, direct("start < copy/withdrawal", ["@startDate", "@copy", "@withdrawalDate"],
                                             "ARITHMETIC", "before the withdrawal date of its copy"))[0],
                          "inadmissible_outcome"))
    check("D3 a Direct naming a need for SPARQL (SPARQL_REQUIRED) is refused, never admitted",
          lambda: refused(run(before, direct("x", ["@startDate"], "SPARQL_REQUIRED", "before"))[0]))
    comparison = g({"kind": "COMPARISON", "path": path("startDate"), "operator": "=",
                    "right_path": path("copy", "withdrawalDate")})

    def routed():
        execution = run(loan, comparison)[0]
        plan = planner.plan_constraint(execution.outcome["semantic_constraint"],
                                       registry_classification.classify(execution.outcome["semantic_constraint"],
                                                                        REGISTRY), REGISTRY,
                                       {"implementation_preference": "AUTO"})
        return planner.plan_route(plan)
    check("D4 ... GROUNDED instead: STRUCTURED_NON_CORE -> COMPILED_SPARQL (the route a need for SPARQL has)",
          lambda: (lambda r: (r["semantic_family"], r["route_family"]) == ("STRUCTURED_NON_CORE", "COMPILED_SPARQL"))(
              routed()))


# --- E: gap categories -------------------------------------------------------------------------------------------

def group_e():
    missing = gi("The sum of the line amounts must equal the invoice total.",
                 term("line amounts", "PROPERTY", EX + "lineAmount", DATATYPE),
                 term("invoice total", "PROPERTY", None), focus=("CLASS", EX + "Invoice"))
    check("E1 a needed property without authority (no_link) -> refused (direct_missing_authority), a gap's",
          lambda: refused_as(run(missing, direct("sum equals total", ["@lineAmount"], "AGGREGATE",
                                                 "The sum of the line amounts"))[0], "direct_missing_authority"))
    two = gi("The sum of the line amounts must equal the invoice total.",
             term("line amounts", "PROPERTY", None), term("invoice total", "PROPERTY", None),
             focus=("CLASS", EX + "Invoice"), configured_terms=[configured("property", EX + "lineAmount", 2)])
    check("E2 one configured property covers one unresolved property mention, never two (review audit #5)",
          lambda: refused_as(run(two, direct("sum equals total", ["@lineAmount"], "AGGREGATE",
                                             "The sum of the line amounts"))[0], "direct_missing_authority"))
    linked_elsewhere = gi("The sum of the line amounts must equal the invoice total.",
                          term("line amounts", "PROPERTY", None),
                          term("invoice total", "PROPERTY", EX + "invoiceTotal", DATATYPE),
                          focus=("CLASS", EX + "Invoice"),
                          configured_terms=[configured("property", EX + "invoiceTotal", 2)])
    check("E2c a configured property that an active link already gives to ANOTHER mention (invoice total) never "
          "stands for an unresolved mention (line amounts): refused (direct_missing_authority)",
          lambda: refused_as(run(linked_elsewhere, direct("sum equals total", ["@invoiceTotal"], "AGGREGATE",
                                                          "The sum of the line amounts"))[0],
                             "direct_missing_authority"))
    both = gi("The sum of the line amounts must equal the invoice total.",
              term("line amounts", "PROPERTY", None), term("invoice total", "PROPERTY", None),
              focus=("CLASS", EX + "Invoice"), configured_terms=[configured("property", EX + "lineAmount", 2),
                                                                  configured("property", EX + "invoiceTotal", 3)])
    check("E2d two unresolved property mentions and two configured properties: which stands for which is recorded "
          "nowhere, so neither is covered (ambiguous authority: a gap, never Direct)",
          lambda: refused_as(run(both, direct("sum equals total", ["@lineAmount", "@invoiceTotal"], "AGGREGATE",
                                              "The sum of the line amounts"))[0], "direct_missing_authority"))
    one = gi("The sum of the line amounts must be positive.", term("line amounts", "PROPERTY", None),
             focus=("CLASS", EX + "Invoice"), configured_terms=[configured("property", EX + "lineAmount", 2)])
    check("E2b... the one it covers is still covered (H1c kept)",
          lambda: is_direct(run(one, direct("sum is positive", ["@lineAmount"], "AGGREGATE",
                                            "The sum of the line amounts"))[0]))
    wrong = gi("The sum of the line amounts must equal the invoice total.",
               term("line amounts", "PROPERTY", EX + "lineAmount", DATATYPE),
               term("invoice total", "PROPERTY", EX + "Total", CLASS), focus=("CLASS", EX + "Invoice"))
    check("E3 a wrong-role link (a class where a property is needed) is never a Direct term (invalid_reference); "
          "its gap is accepted (LinkRevision decides)",
          lambda: refused(run(wrong, direct("sum equals total", ["@lineAmount", "@Total"], "AGGREGATE",
                                            "The sum of the line amounts"))[0], "invalid_reference")
          and status(run(wrong, {"status": "SEMANTIC_GAP", "gaps": [
              {"kind": "MISSING_TERM", "mention": "C1.M2", "role": "property", "nominated": [],
               "detail": "invoice total is linked to a class"}]})[0]) == "SEMANTIC_GAP")
    threshold = gi("The price must exceed the minimum threshold.", term("price", "PROPERTY", EX + "price", DATATYPE),
                   focus=("CLASS", EX + "Offer"))
    check("E4 a missing indispensable value is no Direct ('exceed the minimum threshold' states no feature)",
          lambda: refused(run(threshold, direct("price above an unknown threshold", ["@price"], "ARITHMETIC",
                                                "exceed the minimum threshold"))[0], "inadmissible_outcome"))
    check("E4b ... its MISSING_VALUE gap is accepted",
          lambda: status(run(threshold, {"status": "SEMANTIC_GAP", "gaps": [
              {"kind": "MISSING_VALUE", "phrase": "the minimum threshold", "parameter": {"datatype": "DECIMAL"},
               "proposed_value": None, "detail": "not given"}]})[0]) == "SEMANTIC_GAP")
    untargeted = gi("No two records may share the same code.", term("code", "PROPERTY", EX + "code", DATATYPE))
    check("E5 no target: no model call, no Direct (no_target)",
          lambda: (lambda pair: pair[0].error["type"] == "no_target" and not pair[1].calls)(
              run(untargeted, direct("x", ["@code"], "CROSS_NODE_COMPARISON", "No two records"))))
    genuine, value = genuine_record()
    check("E5b a Direct record over an input whose selection has no target -> direct_no_target",
          lambda: code_of(problem(genuine, untargeted)) in ("direct_no_target", "direct_target_mismatch"))


TITLE_EVIDENCE = {"entities": [{"iri": EX + "title", "qname": "ex:title", "kind": "DatatypeProperty", "labels": [],
                                 "comments": [], "definitions": []}], "facts": []}


# --- F: context --------------------------------------------------------------------------------------------------

def group_f():
    count = gi("Every Book must have at most one title.", term("Book", "CLASS", EX + "Book", CLASS),
               term("title", "PROPERTY", EX + "title", DATATYPE))
    check("F1 a question about authorized terms is RETRIEVE_MORE_CONTEXT, never Direct first",
          lambda: status(run(count, {"status": "RETRIEVE_MORE_CONTEXT", "question": "DOMAIN_RANGE",
                                     "term_refs": ["@title"], "detail": "is title single-valued?"},
                             evidence=TITLE_EVIDENCE)[0]) == "RETRIEVE_MORE_CONTEXT")
    check("F2 the final attempt has no Direct fallback: a representable meaning claimed Direct is refused",
          lambda: refused(run(count, direct("one title", ["@title"], "QUALIFIED_VALUE_COUNT", "at most one title"),
                              final_attempt=True)[0], "inadmissible_outcome"))
    check("F3 the final-attempt instructions never make DIRECT the default ('else DIRECT_SYNTHESIS_REQUIRED' gone)",
          lambda: "else DIRECT_SYNTHESIS_REQUIRED" not in grounder.FINAL_ATTEMPT_INSTRUCTIONS
          and "SEMANTIC_GAP" in grounder.FINAL_ATTEMPT_INSTRUCTIONS)


# --- G: malformed IR ---------------------------------------------------------------------------------------------

def group_g():
    count = gi("Every Book must have at most one title.", term("Book", "CLASS", EX + "Book", CLASS),
               term("title", "PROPERTY", EX + "title", DATATYPE))
    bad = g({"kind": "MAXIMUM", "path": path("title"), "max": 1})
    check("G1 invalid IR, then a Direct retry for representable semantics -> refused (no escape from schema errors)",
          lambda: refused(run(count, bad, direct("one title", ["@title"], "QUALIFIED_VALUE_COUNT",
                                                 "at most one title"))[0], "inadmissible_outcome"))
    _, value, reply = genuine_cases()[1]
    check("G2 invalid IR, then an independent valid Direct proof for genuinely unrepresentable semantics -> admitted",
          lambda: is_direct(run(value, g({"kind": "SUM", "path": path("lineAmount")}), reply)[0]))
    _, model = run(count, direct("one title", ["@title"], "CARDINALITY", "at most one title"), g({
        "kind": "CARDINALITY", "path": path("title"), "max_count": 1}))
    check("G3 the retry feedback is specific: it names the admission code and the GROUNDED alternative",
          lambda: len(model.calls) == 2 and "[direct_feature_representable]" in model.calls[1][-1]["content"]
          and "GROUNDED" in model.calls[1][-1]["content"])


# --- H: compiler gaps and bugs -----------------------------------------------------------------------------------

def group_h():
    genuine, value = genuine_record()
    count = gi("Every Book must have at most one title.", term("Book", "CLASS", EX + "Book", CLASS),
               term("title", "PROPERTY", EX + "title", DATATYPE))
    grounded = record(run(count, g({"kind": "CARDINALITY", "path": path("title"), "max_count": 1}))[0])
    planned = {"constraint_id": "C1", "status": "PLANNED", "plan": {"implementation": "CORE"}, "skip_reason": None}
    stop = {"constraint_id": "C1", "status": "SKIPPED", "plan": None, "skip_reason": "direct_synthesis_required"}
    check("H1 a GROUNDED meaning is never admitted to Direct, whatever its plan claims (a lowering gap, a forged "
          "skip)", lambda: not admitted(grounded, planned, count) and not admitted(grounded, stop, count)
          and not admitted({**grounded, "status": "DIRECT_SYNTHESIS_REQUIRED"}, stop, count))

    class Broken:
        def __call__(self, *a, **k):
            raise RuntimeError("compiler bug")

    with _patched(planner, "_unlowered", lambda node, at: f"{at}: {node['kind']} (test seam)"
                  if node["kind"] == "CARDINALITY" else None):
        gap_run = s.Run(s.CORE)
        gap_run.go()
    check("H2 a Core lowering gap stops the constraint: no Direct call",
          lambda: gap_run.calls("direct_synthesizer") == 0)
    with s.forced_synthesis("C1"):
        synth = s.Run(s.SYNTH)
        synth.go()
    check("H3 a SPARQL compilation gap fails safely, never Direct",
          lambda: synth.calls("direct_synthesizer") == 0
          and any(f["reason_code"] == "planning_structured_lowering_unavailable" for f in synth.state.get("constraint_execution_failures") or []))
    from text2shacl.generation import core_generator
    with _patched(core_generator, "generate_core_artifact", Broken()):
        bug = s.Run(s.CORE)
        bug.go()
    check("H4 a compiler runtime error stops the run (system_error), never Direct",
          lambda: bug.calls("direct_synthesizer") == 0 and bug.state.get("system_error") is not None)


@contextlib.contextmanager
def _patched(module, name, value):
    original = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, original)


# --- I: defense in depth -----------------------------------------------------------------------------------------

def forgeries():
    genuine, value = genuine_record()
    reason = genuine["reason"]

    def changed(**reason_changes):
        return {**copy.deepcopy(genuine), "reason": {**reason, **reason_changes}}
    no_feature = copy.deepcopy(genuine)
    no_feature["reason"] = {"reason_code": "unsupported_semantics", "detail": "x"}
    structured = copy.deepcopy(genuine)
    structured["semantic_constraint"]["expression"] = {
        "kind": "CARDINALITY", "path": {"steps": [{"property_iri": EX + "author", "inverse": False}]}, "min_count": 2}
    moved = copy.deepcopy(genuine)
    moved["semantic_constraint"]["focus"] = {**moved["semantic_constraint"]["focus"], "entity_iri": EX + "Person"}
    foreign = copy.deepcopy(genuine)
    foreign["semantic_constraint"]["expression"]["mentioned_properties"] += [EX + "invented"]
    unresolved = gi("Every Book must have more than one author whose age is over 18.",
                    term("Book", "CLASS", EX + "Book", CLASS), term("author", "PROPERTY", EX + "author", OBJECT),
                    term("age", "PROPERTY", None))
    sibling = gi("Every Book's author must have an age.", term("Book", "CLASS", EX + "Book", CLASS),
                 term("author", "PROPERTY", EX + "author", OBJECT), term("age", "PROPERTY", EX + "age", DATATYPE),
                 requirement="Every Book's author must have an age. More than one author whose age is over 18 is "
                             "needed.")
    return value, [
        ("a representable feature (CARDINALITY)", changed(feature="CARDINALITY"), value,
         "direct_feature_representable"),
        ("an obsolete feature (EXTERNAL_CHECK)", changed(feature="EXTERNAL_CHECK"), value, "direct_feature_invalid"),
        ("no feature at all", no_feature, value, "direct_reason_missing"),
        ("a phrase the constraint does not write", changed(phrase="the sum of all ages"), value,
         "direct_phrase_not_local"),
        ("a phrase only a sibling clause writes", genuine, sibling, "direct_phrase_not_local"),
        ("a generic phrase ('author')", changed(phrase="author"), value, "direct_phrase_without_feature"),
        ("an existential phrase", changed(phrase="author whose age is over 18"), value, None),
        ("a structured root (not a COMPLEX_CONDITION)", structured, value, "direct_not_complex_condition"),
        ("a focus that is not the selection's target", moved, value, "direct_target_mismatch"),
        ("a term the input does not authorize", foreign, value, "direct_unauthorized_term"),
        ("an unresolved authority (age: no_link)", genuine, unresolved, None),
    ]


def group_i():
    value, cases = forgeries()
    for name, grounding, grounding_input, code in cases:
        check(f"I1 forged Direct: {name} -> refused by the shared admission"
              + (f" ({code})" if code else ""),
              lambda gr=grounding, gi_=grounding_input, c=code: (lambda found: found is not None
                                                                  and (c is None or found[0] == c))(
                  problem(gr, gi_)))
        check(f"I2 ... and direct_route_admitted refuses it even with a SKIPPED direct_synthesis_required plan "
              f"({name})", lambda gr=grounding, gi_=grounding_input: not admitted(gr, SKIPPED, gi_))
    genuine, value = genuine_record()
    check("I3 the genuine record with its input is admitted; without its input it is not",
          lambda: admitted(genuine, SKIPPED, value) and not admitted(genuine, SKIPPED, None))
    agent = planner.ConstraintPlannerAgent(REGISTRY, direct_admission=grounder.direct_grounding_problem)
    forged = {**genuine, "reason": {**genuine["reason"], "feature": "CARDINALITY"}}
    check("I4 the planner refuses a forged Direct grounding: a constraint-local planning error inadmissible_direct, "
          "never a SKIPPED direct_synthesis_required",
          lambda: (lambda a: a["constraint_plans"] == []
                   and a["constraint_planning_error"]["type"] == "inadmissible_direct")(
              agent({"semantic_groundings": [forged], "constraint_grounding_inputs": [value]})))
    check("I5 ... and skips the genuine one (direct_synthesis_required)",
          lambda: agent({"semantic_groundings": [genuine], "constraint_grounding_inputs": [value]})
          ["constraint_plans"][0]["skip_reason"] == "direct_synthesis_required")
    check("I6 inadmissible_direct is a constraint-local planning stop (a failure of that constraint, not the run)",
          lambda: "inadmissible_direct" in system_module.CONSTRAINT_LOCAL_ERRORS["constraint_planner"]
          and "inadmissible_direct" in typing.get_args(
              typing.get_type_hints(state_module.ConstraintPlanningError)["type"]))

    import ast
    import pathlib
    constructors = []
    for path_ in sorted(pathlib.Path(REPO, "src").rglob("*.py")):
        for node in ast.walk(ast.parse(path_.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", None)) \
                    == "ConstraintPlannerAgent":
                constructors.append((path_.name, {k.arg for k in node.keywords}))
    check("I8 every production constructor of ConstraintPlannerAgent gives it the Direct admission "
          "(direct_admission=...): no production planner trusts the status alone",
          lambda: constructors and all("direct_admission" in keys for _, keys in constructors))
    check("I9 ... and the system gives the Grounder's own direct_grounding_problem",
          lambda: "direct_admission=direct_grounding_problem" in open(system_module.__file__).read())
    def forged_run():
        # A broken reader (its admission removed): a representable meaning claimed Direct reaches the state.
        kit = {**s.DIRECT, "ground": lambda cid: (lambda m: {
            **s.complex_condition(m), "unrepresentable": {"feature": "CARDINALITY",
                                                          "phrase": "more than one author whose age is over 18"}})}
        with _patched(grounder._Reader, "admit_direct", lambda self, *a, **k: None), \
                _patched(grounder._Reader, "unrepresentable", lambda self, v: (v["feature"], v["phrase"])):
            forged_ = s.Run(kit)
            forged_.go()
        return forged_
    check("I7 system run with a broken reader: the forged Direct never reaches the direct synthesizer; its "
          "constraint stops at PLANNING (inadmissible_direct)",
          lambda: (lambda r: r.calls("direct_synthesizer") == 0 and any(
              f["stage"] == "PLANNING" and f["error_type"] == "inadmissible_direct"
              for f in r.state.get("constraint_execution_failures") or []))(forged_run()))


# --- J: a genuine Direct run -------------------------------------------------------------------------------------

def group_j():
    def genuine_run():
        r = s.Run(s.DIRECT).script("direct_synthesizer", s.direct(s.EXISTS_QUERY, "C1")) \
            .script("critic_cases", s.cases("C1")).script("critic_review", s.review("C1"))
        r.go()
        return r
    r = genuine_run()
    grounding = (r.state.get("semantic_groundings") or [{}])[0]
    check("J1 a genuine qualified count: DIRECT_SYNTHESIS_REQUIRED admitted, SKIPPED direct_synthesis_required, "
          "one direct synthesis, SYNTHESIZED_FROM_REQUIREMENT",
          lambda: grounding["status"] == "DIRECT_SYNTHESIS_REQUIRED"
          and grounding["reason"]["feature"] == "QUALIFIED_VALUE_COUNT"
          and [p["skip_reason"] for p in r.state["constraint_plans"]] == ["direct_synthesis_required"]
          and r.calls("direct_synthesizer") == 1
          and r.entry("C1")["generation_mode"] == "SYNTHESIZED_FROM_REQUIREMENT")
    sent = s.sent_payload(r.models["direct_synthesizer"].calls[0]) if r.calls("direct_synthesizer") else {}
    check("J2 the fixed target reaches the synthesizer as authoritative, the decided focus equal to it",
          lambda: sent["verified_evidence"]["target"]["iri"] == s.BOOK
          and sent["verified_evidence"]["target"]["authoritative"] is True
          and sent["decided_meaning"]["semantic_constraint"]["focus"]["entity_iri"] == s.BOOK)
    check("J3 the allowed ontology terms are the grounding input's only (target + linked terms), no other domain IRI",
          lambda: set(sent["verified_evidence"]["allowed_iris"]["target_and_resolved_mentions"])
          == {s.BOOK, s.AUTHOR, s.AGE})
    check("J4 why Direct is necessary reaches the synthesizer: the grounder's feature and local phrase",
          lambda: sent["upstream_grounder"]["reason"]["feature"] == "QUALIFIED_VALUE_COUNT"
          and sent["upstream_grounder"]["reason"]["phrase"] == "more than one author whose age is over 18")
    result = (r.state.get("direct_sparql_synthesis_results") or [{}])[0]
    check("J5 provenance kept with the result: target, generation mode, the grounder's reason (feature, phrase)",
          lambda: result["target"] is not None and result["artifact"]["generation_mode"]
          == "SYNTHESIZED_FROM_REQUIREMENT" and result["trace"]["grounding_reason"]["feature"]
          == "QUALIFIED_VALUE_COUNT" and result["trace"]["grounding_reason"]["phrase"]
          == "more than one author whose age is over 18")
    check("J6 Direct is no reason for review by itself: an approved Direct artifact is READY",
          lambda: r.result.status == "READY" and r.result.valid)
    other_target = {**s.direct(s.EXISTS_QUERY, "C1"),
                    "interpretation": {**s.INTERPRETATION, "target_iri": s.EX + "Person"}}
    r2 = s.Run(s.DIRECT).script("direct_synthesizer", other_target, other_target)
    r2.go()
    check("J7 the synthesizer cannot choose another target: a reply stating another one never becomes an artifact",
          lambda: not any(x.get("status") == "GENERATED"
                          for x in r2.state.get("direct_sparql_synthesis_results") or []))


# --- K: prompts and interfaces -----------------------------------------------------------------------------------

def group_k():
    text = grounder.SEMANTIC_GROUNDER_INSTRUCTIONS
    # bumped /8 -> /9 for the completeness IRI_NODE item only; the text checked below is
    # unchanged.
    check("K1 the Grounder prompt is versioned /9 (/8; /9)",
          lambda: grounder.SEMANTIC_GROUNDER_PROMPT_VERSION == "ontology-semantic-grounder-prompt/9")
    check("K2 the prompt lists exactly the taxonomy features (CHECK_DIGIT in, EXTERNAL_CHECK out)",
          lambda: all(f in text for f in FEATURES) and "EXTERNAL_CHECK" not in text)
    check("K3 the prompt says Direct is no fallback for difficulty and states its four conditions",
          lambda: "not a fallback" in text and "target" in text and "authorized" in text)
    check("K4 the prompt states the existential idiom NOT(EVERY_VALUE(..., NOT ...))",
          lambda: "NOT(EVERY_VALUE(" in text)
    check("K5 the prompt says a need for SPARQL is still GROUNDED",
          lambda: "SPARQL" in text and "still GROUNDED" in text)
    prompt = json.load(open(direct_module.DIRECT_SYNTHESIZER_PROMPT_FILE))["synthesize"][0]["content"]
    check("K6 the Direct synthesizer prompt: Direct is the IR's missing feature, never a failed route ('or failed "
          "to' gone), the target and ontology vocabulary fixed upstream",
          lambda: "or failed to" not in prompt and "fixed upstream" in prompt)


# --- L: the historical census (read-only, no model) ---------------------------------------------------------------



GROUPS = {"A": group_a, "B": group_b, "C": group_c, "Q": group_q, "D": group_d, "E": group_e, "F": group_f, "G": group_g,
          "H": group_h, "I": group_i, "J": group_j, "K": group_k}


def mutation_checks():
    try:
        import tests.support.direct_admission_mutations as direct_admission_mutations
    except ImportError as exc:
        check(f"M0 the mutation runner exists (tests/support/direct_admission_mutations.py): {exc}", False)
        return
    for name, caught in direct_admission_mutations.run(GROUPS, CHECKS, FAILED, QUIET):
        check(f"M {name} is caught", caught)


def main(argv):
    for name, group in GROUPS.items():
        check(f"{name}0 group {name} runs", lambda grp=group: grp() is None)
    if "--no-mutations" not in argv:
        mutation_checks()
    by_group = Counter(name.split(" ")[0][0] for name, _ in FAILED)
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}"
          + (f" — failing by group: {dict(sorted(by_group.items()))}" if FAILED else ""))
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
