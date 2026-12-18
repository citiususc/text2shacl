"""ConstraintPlannerAgent on hand-built Semantic IR — no model, no ontology.

Classifications come from the real registry. The equality, inequality, range
and comparison lowerings are checked against pyshacl, by writing the Core plan
out with ``core_plan_turtle`` (a test-only writer, not the future CoreGenerator).

    python tests/unit/generation/test_constraint_planner.py
"""
from tests.support.paths import ROOT as TEST_ROOT

from tests.support.architecture_contracts import SEMANTIC_ROOT_MODULES
import ast

import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(str(TEST_ROOT), "src")

import tests.support.core_plan_turtle as core_plan_turtle  # noqa: E402
import text2shacl.generation.planning.planner as planner  # noqa: E402
from text2shacl.shacl.constraint_registry import default_constraint_registry  # noqa: E402
from text2shacl.workflows import Agent, GenerationRequest  # noqa: E402
from text2shacl.generation.planning.planner import ConstraintPlannerAgent  # noqa: E402
from text2shacl.generation.planning.planner import (  # noqa: E402
    NotCoreExpressible,
    analyze_core_capability,
    lower_to_core,
    plan_constraint,
)
from text2shacl.understanding.grounding.registry_classification import classify  # noqa: E402

CHECKS = []
EX = "http://example.org/lib#"
XSD = "http://www.w3.org/2001/XMLSchema#"
REGISTRY = default_constraint_registry()


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


# -- Semantic IR fixtures ------------------------------------------------------------

def path(*names):
    """Steps by local name; a leading "^" makes the step inverse."""
    return {"steps": [{"property_iri": EX + n.lstrip("^"), "inverse": n.startswith("^"), "mention_id": None,
                       "supporting_fact_ids": []} for n in names]}


def node(kind, **fields):
    return {"kind": kind, **fields, "mention_ids": [], "supporting_fact_ids": []}


def lit(form, datatype="INTEGER"):
    return {"lexical_form": form, "datatype": datatype}


def card(*steps, low=None, high=None):
    return node("CARDINALITY", path=path(*steps), **{k: v for k, v in (("min_count", low), ("max_count", high))
                                                    if v is not None})


def compare(left, operator, right):
    key = "right_path" if isinstance(right, dict) and "steps" in right else "right_literal"
    return node("COMPARISON", path=left, operator=operator, **{key: right})


def logical(operator, *operands):
    return node("LOGICAL", operator=operator, operands=list(operands))


def constraint(expression, focus="Book", constraint_id="C1"):
    return {"constraint_id": constraint_id,
            "focus": {"entity_iri": EX + focus, "mention_id": "C1.M1", "supporting_fact_ids": [],
                      "target_kind": "CLASS"},
            "expression": expression, "provenance": {"entity_iris": [], "mention_ids": [], "fact_ids": []}}


def plan(expression, preferences=None, registry=REGISTRY):
    sc = constraint(expression)
    return plan_constraint(sc, classify(sc, registry), registry,
                           preferences or {"implementation_preference": "AUTO"})


def grounding(sc, status="GROUNDED"):
    return {"constraint_id": sc["constraint_id"], "status": status,
            "semantic_constraint": sc if status == "GROUNDED" else None,
            "registry_classification": classify(sc, REGISTRY) if status == "GROUNDED" else None,
            "retrieval_request": None, "reason": None}


def codes(result):
    return [r["code"] for r in result["planning_reasons"]]


def components(shape):
    return [c["component"] for c in shape["components"]]


# Reusable leaves
CORE_LEAF = card("author", low=1)
SPARQL_LEAF = compare(path("startDate"), "=", path("endDate"))
EIGHTEEN = compare(path("age"), ">=", lit("18"))


def conforms(result, data):
    return core_plan_turtle.conforms(result, data, EX)


def shapes_turtle(result):
    return core_plan_turtle.shapes_turtle(result)


def values_and_required_value():
    """C: REQUIRED_VALUE and IRI values, lowered to Core (and kept apart from '=')."""
    fiction = {"iri": EX + "Fiction"}
    required = plan(node("REQUIRED_VALUE", path=path("genre"), value=fiction))
    check("REQUIRED_VALUE IRI -> CORE PROPERTY(genre) HAS_VALUE <Fiction>, as a CoreIriValue, no MIN_COUNT",
          required["implementation"] == "CORE" and required["capability"]["core_supported"]
          and required["core_plan"] == {"shape": "PROPERTY", "path": {"steps": [{"property_iri": EX + "genre",
                                                                                  "inverse": False}]},
                                        "components": [{"component": "HAS_VALUE", "value": {"iri": EX + "Fiction"}}],
                                        "expression_path": "$"}
          and "MIN_COUNT" not in json.dumps(required["core_plan"]))
    check("REQUIRED_VALUE: reason core_required_value labelled required-value; the registry agrees (CORE, sh:hasValue)",
          [(r["code"], r["registry_type_id"]) for r in required["planning_reasons"]
           if r["code"].startswith("core_")] == [("core_required_value", "required-value")]
          and not {"registry_hint_overridden", "registry_components_differ"} & set(codes(required)))
    literal = plan(node("REQUIRED_VALUE", path=path("tag"), value=lit("draft", "STRING")))
    typed = plan(node("REQUIRED_VALUE", path=path("age"), value=lit("18")))
    check("REQUIRED_VALUE literal -> HAS_VALUE with a CoreLiteral (STRING plain, INTEGER typed)",
          literal["core_plan"]["components"] == [{"component": "HAS_VALUE",
                                                  "value": {"lexical_form": "draft", "datatype_iri": None}}]
          and typed["core_plan"]["components"] == [{"component": "HAS_VALUE",
                                                    "value": {"lexical_form": "18", "datatype_iri": XSD + "integer"}}])
    inverse = plan(node("REQUIRED_VALUE", path=path("^genre"), value=fiction))
    check("REQUIRED_VALUE on an inverse path stays CORE, the path kept as it is",
          inverse["implementation"] == "CORE"
          and inverse["core_plan"]["path"]["steps"] == [{"property_iri": EX + "genre", "inverse": True}])
    cases = {"no value": "ex:b a ex:Book .", "the value": "ex:b a ex:Book ; ex:genre ex:Fiction .",
             "another value": "ex:b a ex:Book ; ex:genre ex:Other .",
             "the value and another": "ex:b a ex:Book ; ex:genre ex:Fiction , ex:Other .",
             "the IRI as a string": f'ex:b a ex:Book ; ex:genre "{EX}Fiction" .'}
    observed = {case: conforms(required, data) for case, data in cases.items()}
    check(f"pyshacl, REQUIRED_VALUE IRI: {observed}",
          observed == {"no value": False, "the value": True, "another value": False, "the value and another": True,
                       "the IRI as a string": False})
    tags = {"no value": "ex:b a ex:Book .", "the value": 'ex:b a ex:Book ; ex:tag "draft" .',
            "another value": 'ex:b a ex:Book ; ex:tag "final" .',
            "the value and another": 'ex:b a ex:Book ; ex:tag "draft" , "final" .'}
    observed = {case: conforms(literal, data) for case, data in tags.items()}
    check(f"pyshacl, REQUIRED_VALUE literal: {observed}",
          observed == {"no value": False, "the value": True, "another value": False, "the value and another": True})
    sparql = plan(node("REQUIRED_VALUE", path=path("genre"), value=fiction), {"implementation_preference": "PREFER_SPARQL"})
    check("REQUIRED_VALUE with PREFER_SPARQL -> SPARQL_BY_PREFERENCE, compiled (not sent to synthesis)",
          sparql["implementation"] == "SPARQL" and sparql["selection"] == "SPARQL_BY_PREFERENCE"
          and "requires_sparql_synthesis" not in codes(sparql))

    iris = plan(node("VALUE_IN", path=path("genre"), values=[fiction, {"iri": EX + "Poetry"}]))
    mixed = plan(node("VALUE_IN", path=path("genre"), values=[fiction, lit("draft", "STRING")]))
    check("VALUE_IN with IRIs, or mixed -> CORE IN, each member a CoreValue in order",
          iris["core_plan"]["components"] == [{"component": "IN", "values": [{"iri": EX + "Fiction"},
                                                                             {"iri": EX + "Poetry"}]}]
          and mixed["core_plan"]["components"] == [{"component": "IN", "values": [
              {"iri": EX + "Fiction"}, {"lexical_form": "draft", "datatype_iri": None}]}]
          and codes(mixed)[0] == "core_enumeration")
    observed = {case: conforms(mixed, data) for case, data in {
        "no value": "ex:b a ex:Book .", "the IRI member": "ex:b a ex:Book ; ex:genre ex:Fiction .",
        "both members": 'ex:b a ex:Book ; ex:genre ex:Fiction , "draft" .',
        "another IRI": "ex:b a ex:Book ; ex:genre ex:Other ."}.items()}
    check(f"pyshacl, mixed VALUE_IN: {observed}",
          observed == {"no value": True, "the IRI member": True, "both members": True, "another IRI": False})

    equal = plan(compare(path("tag"), "=", lit("draft", "STRING")))
    unequal = plan(compare(path("tag"), "!=", lit("draft", "STRING")))
    check("COMPARISON '=' is still IN [literal] (never HAS_VALUE, never REQUIRED_VALUE's reason); "
          "'!=' still NOT(HAS_VALUE)",
          equal["core_plan"]["components"] == [{"component": "IN",
                                                "values": [{"lexical_form": "draft", "datatype_iri": None}]}]
          and "core_required_value" not in codes(equal) and "core_singleton_enumeration" in codes(equal)
          and unequal["core_plan"]["components"][0]["component"] == "NOT"
          and unequal["core_plan"]["components"][0]["shape"]["components"] == [
              {"component": "HAS_VALUE", "value": {"lexical_form": "draft", "datatype_iri": None}}])
    check("pyshacl: with no value, '=' conforms and REQUIRED_VALUE does not; with {draft, final}, the reverse",
          conforms(equal, tags["no value"]) and not conforms(literal, tags["no value"])
          and not conforms(equal, tags["the value and another"]) and conforms(literal, tags["the value and another"]))


def main():
    check("ConstraintPlannerAgent is an Agent named constraint_planner, built without a model",
          isinstance(ConstraintPlannerAgent(), Agent) and ConstraintPlannerAgent.name == "constraint_planner")

    # -- basic Core families ----------------------------------------------------------
    result = plan(card("author", low=1, high=3))
    check("CARDINALITY -> CORE, MIN_COUNT and MAX_COUNT on the author path",
          result["implementation"] == "CORE" and result["core_plan"]["shape"] == "PROPERTY"
          and result["core_plan"]["components"] == [{"component": "MIN_COUNT", "count": 1},
                                                    {"component": "MAX_COUNT", "count": 3}])
    result = plan(card("author", low=2, high=2))
    check("min == max -> MIN_COUNT and MAX_COUNT, while the registry calls it exact-cardinality",
          components(result["core_plan"]) == ["MIN_COUNT", "MAX_COUNT"]
          and [u["type_id"] for u in result["registry_type_uses"]] == ["exact-cardinality"])
    result = plan(node("VALUE_TYPE", path=path("author"), value_kind="CLASS", class_iri=EX + "Person"))
    check("VALUE_TYPE CLASS -> CORE, CLASS on the value nodes of the path",
          result["core_plan"] == {"shape": "PROPERTY", "path": {"steps": [{"property_iri": EX + "author",
                                                                           "inverse": False}]},
                                  "components": [{"component": "CLASS", "iri": EX + "Person"}], "expression_path": "$"})
    result = plan(node("VALUE_TYPE", path=path("code"), value_kind="DATATYPE", datatype="DATE"))
    check("VALUE_TYPE DATATYPE -> CORE, the enum already translated to its XSD IRI",
          result["core_plan"]["components"] == [{"component": "DATATYPE", "iri": XSD + "date"}])
    result = plan(node("VALUE_TYPE", path={"steps": []}, value_kind="CLASS", class_iri=EX + "Novel"))
    check("VALUE_TYPE with an empty path -> a NODE shape: the constraint is on the focus itself",
          result["core_plan"] == {"shape": "NODE", "components": [{"component": "CLASS", "iri": EX + "Novel"}],
                                  "expression_path": "$"})
    result = plan(node("VALUE_IN", path=path("status"), values=[lit("draft", "STRING"), lit("published", "STRING")]))
    check("VALUE_IN -> CORE IN, the literals kept (STRING as plain literals)",
          result["core_plan"]["components"] == [{"component": "IN", "values": [
              {"lexical_form": "draft", "datatype_iri": None}, {"lexical_form": "published", "datatype_iri": None}]}])
    result = plan(node("STRING_FORM", path=path("code"), pattern="^[A-Z]+$", min_length=3, max_length=9))
    check("STRING_FORM -> CORE PATTERN, MIN_LENGTH, MAX_LENGTH in that order",
          components(result["core_plan"]) == ["PATTERN", "MIN_LENGTH", "MAX_LENGTH"]
          and result["core_plan"]["components"][0]["pattern"] == "^[A-Z]+$")

    # -- literal ranges ------------------------------------------------------------------
    for operator, component in ((">", "MIN_EXCLUSIVE"), (">=", "MIN_INCLUSIVE"), ("<", "MAX_EXCLUSIVE"),
                                ("<=", "MAX_INCLUSIVE")):
        result = plan(compare(path("age"), operator, lit("18")))
        check(f"path {operator} literal -> {component}, typed xsd:integer",
              result["core_plan"]["components"] == [{"component": component,
                                                     "literal": {"lexical_form": "18", "datatype_iri": XSD + "integer"}}])
    result = plan(EIGHTEEN)
    check("age >= 18 -> MIN_INCLUSIVE 18 and no MIN_COUNT (no existence invented)",
          components(result["core_plan"]) == ["MIN_INCLUSIVE"] and "MIN_COUNT" not in json.dumps(result))
    data = {"18": "ex:p a ex:Book ; ex:age 18 .", "17": "ex:p a ex:Book ; ex:age 17 .", "none": "ex:p a ex:Book ."}
    check("pyshacl: age >= 18 accepts 18 and no age, rejects 17",
          [conforms(result, data[k]) for k in ("18", "none", "17")] == [True, True, False])

    # -- = literal and != literal, against real SHACL ----------------------------------------
    cases = {"no value": "ex:b a ex:Book .",
             "equal": 'ex:b a ex:Book ; ex:status "draft" .',
             "different": 'ex:b a ex:Book ; ex:status "final" .',
             "several, all different": 'ex:b a ex:Book ; ex:status "final" , "other" .',
             "several, one is the literal": 'ex:b a ex:Book ; ex:status "draft" , "final" .'}
    equal = plan(compare(path("status"), "=", lit("draft", "STRING")))
    check("path = literal -> CORE IN [literal], never HAS_VALUE, no MIN_COUNT",
          equal["implementation"] == "CORE"
          and equal["core_plan"]["components"] == [{"component": "IN",
                                                    "values": [{"lexical_form": "draft", "datatype_iri": None}]}]
          and "HAS_VALUE" not in json.dumps(equal["core_plan"]) and "MIN_COUNT" not in json.dumps(equal["core_plan"]))
    observed = {case: conforms(equal, data) for case, data in cases.items()}
    check(f"pyshacl, path = literal: {observed}",
          observed == {"no value": True, "equal": True, "different": False,
                       "several, all different": False, "several, one is the literal": False})
    check("pyshacl, path = literal: rdflib does not equate \"draft\" with \"draft\"^^xsd:string (hence plain STRING)",
          conforms(equal, 'ex:b a ex:Book ; ex:status "draft"^^xsd:string .') is False)
    unequal = plan(compare(path("status"), "!=", lit("draft", "STRING")))
    check("path != literal -> CORE: the value nodes must not conform to NODE[HAS_VALUE literal]",
          unequal["implementation"] == "CORE" and unequal["capability"]["core_supported"]
          and unequal["core_plan"]["components"] == [{"component": "NOT", "shape": {
              "shape": "NODE", "components": [{"component": "HAS_VALUE",
                                               "value": {"lexical_form": "draft", "datatype_iri": None}}],
              "expression_path": "$"}}])
    observed = {case: conforms(unequal, data) for case, data in cases.items()}
    check(f"pyshacl, path != literal: {observed}",
          observed == {"no value": True, "equal": False, "different": True,
                       "several, all different": True, "several, one is the literal": False})

    # -- path comparisons -----------------------------------------------------------------
    result = plan(compare(path("startDate"), "<", path("endDate")))
    check("A < direct property -> CORE: LESS_THAN endDate on the startDate path",
          result["implementation"] == "CORE"
          and result["core_plan"]["path"]["steps"][0]["property_iri"] == EX + "startDate"
          and result["core_plan"]["components"] == [{"component": "LESS_THAN", "iri": EX + "endDate"}])
    check("A <= direct property -> CORE LESS_THAN_OR_EQUALS",
          plan(compare(path("startDate"), "<=", path("endDate")))["core_plan"]["components"][0]["component"]
          == "LESS_THAN_OR_EQUALS")
    for label, rhs in (("an inverse path", path("^endDate")), ("a multi-step path", path("loan", "endDate"))):
        result = plan(compare(path("startDate"), "<", rhs))
        check(f"A < {label} -> SPARQL (sparql_complex_comparison_rhs)",
              result["implementation"] == "SPARQL" and result["selection"] == "REQUIRES_SPARQL"
              and "sparql_complex_comparison_rhs" in result["sparql_plan"]["reason_codes"])
    result = plan(compare(path("endDate"), ">", path("loan", "startDate")))
    check("direct property > complex B -> CORE by swapping: LESS_THAN endDate on B's path, swap recorded",
          result["implementation"] == "CORE"
          and [s["property_iri"] for s in result["core_plan"]["path"]["steps"]] == [EX + "loan", EX + "startDate"]
          and result["core_plan"]["components"] == [{"component": "LESS_THAN", "iri": EX + "endDate"}]
          and "comparison_orientation_swap" in codes(result))
    check("direct property >= B -> CORE LESS_THAN_OR_EQUALS after the swap",
          plan(compare(path("endDate"), ">=", path("startDate")))["core_plan"]["components"]
          == [{"component": "LESS_THAN_OR_EQUALS", "iri": EX + "endDate"}])
    result = plan(compare(path("loan", "endDate"), ">", path("startDate")))
    check("multi-step left > B -> SPARQL: the side that must become the compared property is not one forward step",
          result["implementation"] == "SPARQL" and "sparql_complex_comparison_lhs" in result["sparql_plan"]["reason_codes"])
    swapped = plan(compare(path("endDate"), ">", path("startDate")))
    observed = [conforms(swapped, d) for d in ("ex:l a ex:Book ; ex:startDate 1 ; ex:endDate 2 .",
                                               "ex:l a ex:Book ; ex:startDate 2 ; ex:endDate 1 .", "ex:l a ex:Book .")]
    check("pyshacl, endDate > startDate as startDate LESS_THAN endDate: 1<2 ok, 2>1 violation, nothing ok",
          observed == [True, False, True])
    result = plan(compare(path("startDate"), "=", path("endDate")))
    check("path = path -> SPARQL (scalar equality, not sh:equals); no Core plan at all",
          result["implementation"] == "SPARQL" and result["core_plan"] is None
          and "sparql_scalar_path_equality" in result["sparql_plan"]["reason_codes"]
          and "sh:equals" not in json.dumps(result).replace("sh:equals compares", "")
          and [u["type_id"] for u in result["registry_type_uses"]] == ["complex-graph-condition"])
    result = plan(compare(path("startDate"), "!=", path("endDate")))
    check("path != direct property -> CORE DISJOINT (no shared term, universal over value pairs)",
          result["implementation"] == "CORE" and "core_property_disjointness" in codes(result)
          and result["core_plan"]["components"] == [{"component": "DISJOINT", "iri": EX + "endDate"}]
          and [u["type_id"] for u in result["registry_type_uses"]] == ["property-disjointness"])
    pairs = {"no values": "", "left only": "ex:startDate 1 .", "right only": "ex:endDate 1 .",
             "disjoint sets": "ex:startDate 1 , 2 ; ex:endDate 3 , 4 .", "one shared": "ex:startDate 1 , 2 ; ex:endDate 2 , 3 .",
             "all shared": "ex:startDate 1 , 2 ; ex:endDate 1 , 2 .", "single equal": "ex:startDate 1 ; ex:endDate 1 ."}
    observed = {k: conforms(result, f"ex:b a ex:Book {';' if v else ''} {v.rstrip(' .')} .") for k, v in pairs.items()}
    check(f"pyshacl, path != path as sh:disjoint: {observed}",
          observed == {"no values": True, "left only": True, "right only": True, "disjoint sets": True,
                       "one shared": False, "all shared": False, "single equal": False})
    for label, rhs in (("an inverse path", path("^endDate")), ("a multi-step path", path("loan", "endDate"))):
        result = plan(compare(path("startDate"), "!=", rhs))
        check(f"path != {label} -> SPARQL (sparql_complex_comparison_rhs)",
              result["implementation"] == "SPARQL" and "sparql_complex_comparison_rhs" in result["sparql_plan"]["reason_codes"])

    # -- complex paths stay Core where they are the shape's path ---------------------------
    for label, expression in (
            ("multi-step CARDINALITY", card("author", "country", low=1)),
            ("inverse VALUE_TYPE", node("VALUE_TYPE", path=path("^author"), value_kind="CLASS", class_iri=EX + "Book")),
            ("multi-step VALUE_IN", node("VALUE_IN", path=path("author", "status"), values=[lit("x", "STRING")])),
            ("inverse STRING_FORM", node("STRING_FORM", path=path("^cites"), min_length=2)),
            ("complex-path >= literal", compare(path("author", "^wrote", "age"), ">=", lit("18")))):
        result = plan(expression)
        check(f"{label} -> CORE, the complex path kept as the shape's path",
              result["implementation"] == "CORE"
              and result["core_plan"]["path"] == {"steps": [{"property_iri": s["property_iri"], "inverse": s["inverse"]}
                                                            for s in expression["path"]["steps"]]})

    # -- logical composition ------------------------------------------------------------
    for operator in ("AND", "OR"):
        result = plan(logical(operator, CORE_LEAF, EIGHTEEN))
        check(f"{operator}(core, core) -> CORE {operator}",
              result["implementation"] == "CORE" and result["core_plan"]["operator"] == operator
              and [o["expression_path"] for o in result["core_plan"]["operands"]] == ["$.operands[0]", "$.operands[1]"])
        result = plan(logical(operator, CORE_LEAF, SPARQL_LEAF))
        check(f"{operator}(core, sparql) -> the whole constraint SPARQL", result["implementation"] == "SPARQL"
              and "nested_non_core_operand" in codes(result) and result["core_plan"] is None)
    result = plan(logical("NOT", CORE_LEAF))
    check("NOT(core) -> CORE NOT", result["core_plan"]["operator"] == "NOT" and len(result["core_plan"]["operands"]) == 1)
    check("NOT(sparql) -> SPARQL", plan(logical("NOT", SPARQL_LEAF))["implementation"] == "SPARQL")
    result = plan(logical("XOR", CORE_LEAF, EIGHTEEN, card("isbn", low=1)))
    check("XOR(core, core, core) -> CORE XONE with three operands",
          result["core_plan"]["operator"] == "XONE" and len(result["core_plan"]["operands"]) == 3)
    check("XOR with a SPARQL operand -> SPARQL",
          plan(logical("XOR", CORE_LEAF, SPARQL_LEAF))["implementation"] == "SPARQL")
    conditional = node("IF_THEN", condition=compare(path("isElectronic"), "=", lit("true", "BOOLEAN")),
                       consequence=card("downloadURL", low=1))
    result = plan(conditional)
    root = result["core_plan"]
    check("IF core THEN core -> CORE OR(NOT(condition), consequence)",
          root["operator"] == "OR" and root["operands"][0]["operator"] == "NOT"
          and root["operands"][0]["operands"][0]["expression_path"] == "$.condition"
          and root["operands"][1]["expression_path"] == "$.consequence"
          and "core_conditional_lowering" in codes(result)
          and result["registry_type_uses"][0]["type_id"] == "conditional-constraint")
    check("the condition's boolean literal is typed xsd:boolean",
          root["operands"][0]["operands"][0]["components"][0]["values"]
          == [{"lexical_form": "true", "datatype_iri": XSD + "boolean"}])
    books = ('ex:b a ex:Book ; ex:isElectronic true ; ex:downloadURL "u" .', "ex:b a ex:Book ; ex:isElectronic true .",
             "ex:b a ex:Book ; ex:isElectronic false .", "ex:b a ex:Book .")
    # COMPARISON is universal over existing values, so "isElectronic = true" holds
    # vacuously for a book without isElectronic: the lowering keeps that meaning.
    check("pyshacl, IF (isElectronic = true) THEN URL: faithful to the universal condition, a book without "
          "isElectronic must have a URL", [conforms(result, d) for d in books] == [True, False, True, False])
    existential = plan(node("IF_THEN", condition=logical("AND", card("isElectronic", low=1),
                                                         compare(path("isElectronic"), "=", lit("true", "BOOLEAN"))),
                            consequence=card("downloadURL", low=1)))
    check("pyshacl, IF (has isElectronic AND = true) THEN URL: only 'electronic without URL' is a violation",
          [conforms(existential, d) for d in books] == [True, False, True, True])
    check("IF core THEN sparql -> SPARQL",
          plan(node("IF_THEN", condition=CORE_LEAF, consequence=SPARQL_LEAF))["implementation"] == "SPARQL")

    # -- invariants -------------------------------------------------------------------
    fixtures = [card("a", low=1), card("a", "b", high=0), EIGHTEEN, SPARQL_LEAF,
                compare(path("s"), "!=", path("e")), compare(path("s"), "<", path("^e")),
                compare(path("s"), ">", path("e")), compare(path("s", "t"), ">=", path("e")),
                node("VALUE_IN", path=path("^a"), values=[lit("x", "STRING")]),
                logical("AND", CORE_LEAF, logical("OR", EIGHTEEN, SPARQL_LEAF)), conditional,
                logical("NOT", logical("XOR", CORE_LEAF, EIGHTEEN))]

    def lowers(expression):
        try:
            lower_to_core(constraint(expression))
            return True
        except NotCoreExpressible:
            return False

    check("core_supported IFF lower_to_core succeeds, on every fixture",
          all(analyze_core_capability(constraint(e), classify(constraint(e), REGISTRY), REGISTRY)["core_supported"]
              == lowers(e) for e in fixtures))
    check("capability does not depend on preferences",
          all(plan(e)["capability"] == plan(e, {"implementation_preference": "PREFER_SPARQL"})["capability"]
              for e in fixtures))
    check("exactly one of core_plan / sparql_plan, per implementation",
          all((p["core_plan"] is not None) == (p["implementation"] == "CORE") != (p["sparql_plan"] is not None)
              for p in map(plan, fixtures)))
    check("deterministic: same IR, classification, registry and preferences -> equal plans",
          [plan(e) for e in fixtures] == [plan(e) for e in fixtures])
    check("the real registry agrees with every Core lowering (no registry_components_differ)",
          not any("registry_components_differ" in codes(plan(e)) for e in fixtures))
    sc = constraint(logical("AND", CORE_LEAF, EIGHTEEN))
    classification = classify(sc, REGISTRY)
    before = copy.deepcopy((sc, classification))
    plan_constraint(sc, classification, REGISTRY, {"implementation_preference": "AUTO"})
    check("the Semantic IR and the classification are not modified", (sc, classification) == before)

    # -- target and SPARQL plan -----------------------------------------------------------------
    result = plan(CORE_LEAF)
    check("target: the focus class -> TargetPlan CLASS Book", result["target"] == {"kind": "CLASS", "iri": EX + "Book"})
    sc = constraint(SPARQL_LEAF)
    result = plan(SPARQL_LEAF)
    check("SparqlPlan: the meaning unchanged, the target, why Core is not enough, the registry uses",
          result["sparql_plan"] == {"semantic_constraint": sc, "target": {"kind": "CLASS", "iri": EX + "Book"},
                                    "reason_codes": ["sparql_scalar_path_equality"],
                                    "registry_type_uses": classify(sc, REGISTRY)["type_uses"]})

    # -- preferences: selection never falsifies capability ------------------------------------------
    result = plan(CORE_LEAF, {"implementation_preference": "PREFER_SPARQL"})
    check("PREFER_SPARQL on a Core-capable constraint -> SPARQL by preference, capability still Core",
          result["implementation"] == "SPARQL" and result["selection"] == "SPARQL_BY_PREFERENCE"
          and result["capability"]["core_supported"]
          and result["sparql_plan"]["reason_codes"] == ["selected_sparql_by_preference"])
    result = plan(SPARQL_LEAF, {"implementation_preference": "AUTO"})
    check("AUTO (Core first; C03 retired PREFER_CORE, its alias) on a non-Core constraint -> SPARQL (REQUIRES_SPARQL)",
          result["implementation"] == "SPARQL" and result["selection"] == "REQUIRES_SPARQL")
    check("AUTO on a Core-capable constraint -> CORE",
          plan(CORE_LEAF, {"implementation_preference": "AUTO"})["selection"] == "CORE")
    try:
        ConstraintPlannerAgent(preferences={"implementation_preference": "MAYBE"})
        rejected = False
    except ValueError:
        rejected = True
    check("an unknown preference is rejected at construction", rejected)

    # -- the route is the IR's, never a registry hint (planner_hint and registry_hint_overridden retired) --------
    # The checks that only exercised the retired hint (an injected SPARQL hint reported as overridden) are retired with
    # it; the routes they protected are kept.
    result = plan(compare(path("startDate"), "<", path("loan", "endDate")))
    check("a complex compared path (property-less-than) goes to SPARQL, decided by the IR; no hint diagnostic",
          result["implementation"] == "SPARQL" and "registry_hint_overridden" not in codes(result))
    result = plan(EIGHTEEN)
    check("a lowerable minimum-inclusive stays Core; no hint diagnostic",
          result["implementation"] == "CORE" and "registry_hint_overridden" not in codes(result))
    check("property-greater-than is resolved by the IR (swap possible -> CORE)",
          plan(compare(path("endDate"), ">", path("startDate")))["implementation"] == "CORE"
          and "registry_hint_overridden" not in codes(plan(compare(path("endDate"), ">", path("startDate")))))

    # -- the agent ----------------------------------------------------------------------------
    core_sc, sparql_sc = constraint(CORE_LEAF, constraint_id="C1"), constraint(SPARQL_LEAF, constraint_id="C2")
    # A Direct grounding is skipped only once it passes the Direct admission against its grounding input
    # (tests/unit/generation/test_direct_admission.py owns it): a genuine one, with its input.
    from tests.unit.generation.test_direct_admission import genuine_record
    direct, direct_input = genuine_record("C3")
    forged = {**grounding(constraint(CORE_LEAF, constraint_id="C3"), "DIRECT_SYNTHESIS_REQUIRED")}
    more = {**grounding(constraint(CORE_LEAF, constraint_id="C4"), "RETRIEVE_MORE_CONTEXT")}
    state = {"request": GenerationRequest(constraint="r", ontology="o", shacl_generation_guidance="Prefer SPARQL."),
             "semantic_groundings": [grounding(core_sc), grounding(sparql_sc), direct, more],
             "constraint_grounding_inputs": [direct_input]}
    from text2shacl.understanding.grounding.grounder import direct_grounding_problem
    update = ConstraintPlannerAgent(direct_admission=direct_grounding_problem)(state)
    results = update["constraint_plans"]
    check("success returns only {'constraint_plans'}, one result per grounding, in order",
          set(update) == {"constraint_plans"}
          and [r["constraint_id"] for r in results] == ["C1", "C2", "C3", "C4"])
    check("GROUNDED -> PLANNED; free-text guidance is not interpreted (C1 stays CORE)",
          [r["status"] for r in results[:2]] == ["PLANNED", "PLANNED"]
          and results[0]["plan"]["implementation"] == "CORE" and results[1]["plan"]["implementation"] == "SPARQL")
    check("DIRECT_SYNTHESIS_REQUIRED -> SKIPPED(direct_synthesis_required); RETRIEVE_MORE_CONTEXT -> "
          "SKIPPED(upstream_requires_context)",
          [(r["status"], r["skip_reason"], r["plan"]) for r in results[2:]]
          == [("SKIPPED", "direct_synthesis_required", None), ("SKIPPED", "upstream_requires_context", None)])
    refused = ConstraintPlannerAgent(direct_admission=direct_grounding_problem)(
        {"semantic_groundings": [grounding(core_sc), forged], "constraint_grounding_inputs": [direct_input]})
    unwired = ConstraintPlannerAgent()({"semantic_groundings": [direct], "constraint_grounding_inputs": [direct_input]})
    check("a planner given no Direct admission never trusts the status: even a genuine Direct is refused",
          unwired["constraint_plans"] == [] and unwired["constraint_planning_error"]["type"] == "inadmissible_direct")
    check("a Direct grounding whose meaning is a structured IR (no reason, no COMPLEX_CONDITION) is never "
          "skipped to Direct: a constraint error, no plans",
          refused["constraint_plans"] == [] and refused["constraint_planning_error"]["constraint_id"] == "C3"
          and refused["constraint_planning_error"]["type"] in ("invalid_semantic_ir", "inadmissible_direct"))
    retired = ConstraintPlannerAgent()({"semantic_groundings": [
        grounding(core_sc), {**grounding(constraint(CORE_LEAF, constraint_id="C5"), "NOT_GROUNDED")}]})
    check("8. the retired NOT_GROUNDED status is no skip and no terminal state: an operational error "
          "(invalid_semantic_ir), no plans",
          retired["constraint_plans"] == []
          and (retired["constraint_planning_error"]["type"], retired["constraint_planning_error"]["constraint_id"])
          == ("invalid_semantic_ir", "C5"))
    check("the agent needs nothing but the groundings (no request, context or graph in the state)",
          ConstraintPlannerAgent()({"semantic_groundings": [grounding(core_sc)]})["constraint_plans"][0]["status"]
          == "PLANNED")

    def error_of(groundings):
        return ConstraintPlannerAgent()({"semantic_groundings": groundings}).get("constraint_planning_error")

    check("no groundings in the state -> missing_input",
          ConstraintPlannerAgent()({})["constraint_planning_error"]["type"] == "missing_input")
    broken = grounding(core_sc)
    broken["registry_classification"] = None
    check("GROUNDED without a classification -> missing_classification", error_of([broken])["type"] == "missing_classification")
    wrong = grounding(core_sc)
    wrong["registry_classification"] = classify(constraint(node("VALUE_TYPE", path=path("code"), value_kind="DATATYPE",
                                                                datatype="STRING")), REGISTRY)
    error = error_of([wrong])
    check("CARDINALITY with a datatype classification -> classification_mismatch, not repaired",
          error["type"] == "classification_mismatch" and error["constraint_id"] == "C1")
    other = grounding(core_sc)
    other["registry_classification"] = {**other["registry_classification"], "constraint_id": "C9"}
    check("a classification for another constraint -> classification_mismatch",
          error_of([other])["type"] == "classification_mismatch")
    odd = grounding(core_sc)
    odd["semantic_constraint"] = {**core_sc, "expression": {"kind": "AGGREGATE", "path": path("a")}}
    check("an unreadable Semantic IR -> invalid_semantic_ir", error_of([odd])["type"] == "invalid_semantic_ir")
    original = planner.lower_to_core
    planner.lower_to_core = lambda constraint: (_ for _ in ()).throw(NotCoreExpressible("$", "forced"))
    try:
        error = error_of([grounding(core_sc)])
    finally:
        planner.lower_to_core = original
    check("capability and lowering disagreeing -> capability_lowering_mismatch",
          error["type"] == "capability_lowering_mismatch")
    check("an operational error leaves no partial plans",
          set(ConstraintPlannerAgent()({"semantic_groundings": [grounding(core_sc), broken]}))
          == {"constraint_plans", "constraint_planning_error"}
          and ConstraintPlannerAgent()({"semantic_groundings": [grounding(core_sc), broken]})["constraint_plans"] == [])

    # -- what the planner does not touch ----------------------------------------------------------
    source = open(planner.__file__).read()
    imported = {n.module for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ImportFrom)} | {
        a.name for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Import) for a in n.names}
    check("no rdflib, ontology, term matching/ranking, context retrieval or model in the planner",
          not any((m == "text2shacl.inference" or m.split(".")[0] == "rdflib" or m.startswith((*SEMANTIC_ROOT_MODULES, "text2shacl.ontology", "text2shacl.ontology.retrieval.", "text2shacl.inference.providers", "text2shacl.inference.context", "text2shacl.inference.models", "text2shacl.inference.policy", "text2shacl.inference.rate_limit"))
                  or (m in ('text2shacl.understanding.context.node', 'text2shacl.understanding.context.expansion'))) for m in imported)
          and "invoke(" not in source and "context_profiles" not in source
          and "shacl_generation_guidance" not in source.replace("SHACL generation guidance", ""))

    values_and_required_value()

    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
