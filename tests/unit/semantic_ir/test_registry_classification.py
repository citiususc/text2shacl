"""Semantic IR -> constraint registry classification, on hand-built grounded IR.

    python tests/unit/semantic_ir/test_registry_classification.py
"""

import copy
import logging
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from pyshacl import validate as shacl_validate  # noqa: E402
from rdflib import Graph  # noqa: E402

from text2shacl.shacl.constraint_registry import load_constraint_registry  # noqa: E402
from text2shacl.generation.planning.planner import (  # noqa: E402
    PlanningFailure,
    plan_constraint,
)
from text2shacl.generation.core_generator import generate_core_artifact  # noqa: E402
from text2shacl.generation.sparql.generator import generate_sparql_artifact  # noqa: E402
from text2shacl.understanding.grounding.registry_classification import (  # noqa: E402
    REGISTRY_TYPE_IDS,
    classify,
)

CHECKS = []
EX = "http://example.org/lib#"
REGISTRY = load_constraint_registry()


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def path(*names):
    return {"steps": [{"property_iri": EX + n, "inverse": False, "mention_id": None, "supporting_fact_ids": []}
                      for n in names]}


def node(kind, **fields):
    return {"kind": kind, **fields, "mention_ids": [], "supporting_fact_ids": []}


def literal(form, datatype="INTEGER"):
    return {"lexical_form": form, "datatype": datatype}


def card(low=None, high=None, at="author"):
    return node("CARDINALITY", path=path(at), **{k: v for k, v in (("min_count", low), ("max_count", high))
                                                if v is not None})


def compare(operator, right, at="age"):
    key = "right_path" if isinstance(right, dict) and "steps" in right else "right_literal"
    return node("COMPARISON", path=path(at), operator=operator, **{key: right})


def logical(operator, *operands):
    return node("LOGICAL", operator=operator, operands=list(operands))


def classification(expression):
    return classify({"constraint_id": "C1", "focus": {"entity_iri": EX + "Book", "mention_id": None,
                                                      "supporting_fact_ids": []},
                     "expression": expression, "provenance": {}}, REGISTRY)


def uses(expression):
    return [(u["type_id"], u["expression_path"], u["role"]) for u in classification(expression)["type_uses"]]


def types(expression):
    return [u["type_id"] for u in classification(expression)["type_uses"]]


def path_comparison_evidence():
    """Why path-to-path comparisons are classified as they are: the IR's semantics, executed.

    A path comparison holds for every pair of existing values, with sameTerm for = and != (either side empty:
    it holds). So "path != path" is disjointness (sh:disjoint) and "path = path" is pairwise agreement, which is
    not set equality (sh:equals, the registry's property-equality): no registered type expresses it, and it
    stays complex-graph-condition, the registry's fallback."""
    logging.getLogger("pyshacl").setLevel(logging.ERROR)

    def meaning(operator):
        return {"constraint_id": "C1", "focus": {"entity_iri": EX + "Book", "mention_id": None,
                                                 "supporting_fact_ids": [], "target_kind": "CLASS", "origin": "EXPLICIT_MENTION"},
                "expression": compare(operator, path("q"), at="p"), "provenance": {}}

    def implemented(operator):
        """The IR as the system implements it: classified, planned (AUTO), generated."""
        sc = meaning(operator)
        plan = plan_constraint(sc, classify(sc, REGISTRY), REGISTRY, {"implementation_preference": "AUTO"})
        generate = generate_core_artifact if plan["implementation"] == "CORE" else generate_sparql_artifact
        return plan, generate(plan, "http://example.org/shapes/", "R1")["graph"]

    def reference(component):
        return Graph().parse(data=f"@prefix sh: <http://www.w3.org/ns/shacl#> . @prefix ex: <{EX}> . "
                                  f"ex:S a sh:NodeShape ; sh:targetClass ex:Book ; "
                                  f"sh:property [ sh:path ex:p ; {component} ex:q ] .", format="turtle")

    data = {"{1,2}/{1,2}": "ex:p 1, 2 ; ex:q 1, 2", "1/1": "ex:p 1 ; ex:q 1", "-/1": "ex:q 1",
            "{1,2}/{2,3}": "ex:p 1, 2 ; ex:q 2, 3", "1/2": "ex:p 1 ; ex:q 2"}

    def outcomes(shapes):
        result = {}
        for label, triples in data.items():
            graph = Graph().parse(data=f"@prefix ex: <{EX}> . ex:n a ex:Book ; {triples} .", format="turtle")
            copied = Graph()
            copied += shapes
            result[label] = shacl_validate(graph, shacl_graph=copied)[0]
        return result

    equal_plan, equal_graph = implemented("=")
    ir_equal, set_equal = outcomes(equal_graph), outcomes(reference("sh:equals"))
    check(f"path = path is pairwise agreement, not set equality: the implemented IR and sh:equals (property-equality) "
          f"differ on {{1,2}}/{{1,2}} and on an empty side (IR {ir_equal}; sh:equals {set_equal})",
          (ir_equal["{1,2}/{1,2}"], set_equal["{1,2}/{1,2}"]) == (False, True)
          and (ir_equal["-/1"], set_equal["-/1"]) == (True, False))
    unequal_plan, unequal_graph = implemented("!=")
    check("path != path is exactly disjointness: the implemented IR and sh:disjoint (property-disjointness) agree "
          "on every case",
          outcomes(unequal_graph) == outcomes(reference("sh:disjoint")))
    check("the registry agrees: property-equality is set equality (sh:equals); property-not-equal is defined as "
          "NOT equivalent to disjointness, so it is not the IR's !=",
          list(REGISTRY.constraint_type("property-equality")["possible_shacl"]) == ["sh:equals"]
          and "not equivalent to set disjointness" in REGISTRY.constraint_type("property-not-equal")["description"]
          and list(REGISTRY.constraint_type("property-disjointness")["possible_shacl"]) == ["sh:disjoint"])
    for operator, wrong in (("=", "property-equality"), ("!=", "property-not-equal")):
        sc = meaning(operator)
        relabelled = classify(sc, REGISTRY)
        relabelled["type_uses"][0]["type_id"] = wrong
        try:
            plan_constraint(sc, relabelled, REGISTRY, {"implementation_preference": "AUTO"})
            refused = False
        except PlanningFailure:
            refused = True
        check(f"path {operator} path relabelled {wrong} is refused by the planner (the classification would not "
              f"describe the IR)", refused)

    routes = {}
    for operator in ("<", "<=", ">", ">=", "!=", "="):
        plan, _ = implemented(operator)
        routes[operator] = (plan["implementation"], sorted({r["code"] for r in plan["planning_reasons"]
                                                            if r["code"].startswith("registry")}))
    check(f"each specific type leads to the route its registry entry describes, with no registry discrepancy; "
          f"= is SPARQL (pairwise agreement has no Core component): {routes}",
          all(routes[o] == ("CORE", []) for o in ("<", "<=", ">", ">=", "!="))
          and routes["="] == ("SPARQL", []))  # No registry_hint_overridden diagnostic any more
    check("the Core lowering writes the registry's components: sh:lessThan / sh:lessThanOrEquals (> and >= by "
          "swapping the sides) and sh:disjoint",
          all("lessThan " in implemented(o)[1].serialize(format="turtle") for o in ("<", ">"))
          and all("lessThanOrEquals" in implemented(o)[1].serialize(format="turtle") for o in ("<=", ">="))
          and "disjoint" in unequal_graph.serialize(format="turtle"))
    sc = meaning("=")
    before = copy.deepcopy(sc)
    classify(sc, REGISTRY)
    plan_constraint(sc, classify(sc, REGISTRY), REGISTRY, {"implementation_preference": "AUTO"})
    check("classifying and planning leave the decided meaning untouched", sc == before)
    fallback = node("COMPLEX_CONDITION", condition_text="Some open condition.", mentioned_entities=[],
                    mentioned_properties=[EX + "p"])
    check("complex-graph-condition stays the fallback: a COMPLEX_CONDITION, and path = path (no registered type "
          "expresses pairwise agreement)",
          types(fallback) == ["complex-graph-condition"]
          and types(compare("=", path("q"), at="p")) == ["complex-graph-condition"])


def main():
    # added node-kind, closed-shape and shape-conformance (VALUE_TYPE NODE_KIND, CLOSED, EVERY_VALUE).
    check("every registry id the mapping can produce exists in the registry",
          REGISTRY_TYPE_IDS <= set(REGISTRY.constraint_types) and len(REGISTRY_TYPE_IDS) == 29
          and {"node-kind", "closed-shape", "shape-conformance"} <= REGISTRY_TYPE_IDS)

    # CARDINALITY
    check("min only -> minimum-cardinality at $.min_count",
          uses(card(1)) == [("minimum-cardinality", "$.min_count", "min_count")])
    check("max only -> maximum-cardinality at $.max_count",
          uses(card(high=0)) == [("maximum-cardinality", "$.max_count", "max_count")])
    check("min == max -> exact-cardinality only, on the whole node",
          uses(card(2, 2)) == [("exact-cardinality", "$", "min_count+max_count")])
    check("min < max -> minimum-cardinality then maximum-cardinality (no invented bounded type)",
          uses(card(2, 5)) == [("minimum-cardinality", "$.min_count", "min_count"),
                               ("maximum-cardinality", "$.max_count", "max_count")])

    # VALUE_TYPE and VALUE_IN
    check("VALUE_TYPE CLASS -> class-membership",
          types(node("VALUE_TYPE", path=path("author"), value_kind="CLASS", class_iri=EX + "Person"))
          == ["class-membership"])
    check("VALUE_TYPE DATATYPE -> datatype",
          types(node("VALUE_TYPE", path=path("code"), value_kind="DATATYPE", datatype="STRING")) == ["datatype"])
    value_in = node("VALUE_IN", path=path("status"), values=[literal("draft", "STRING"), literal("published", "STRING")])
    check("VALUE_IN -> explicit-enumeration, never required-value",
          types(value_in) == ["explicit-enumeration"] and "required-value" not in types(value_in))
    mixed_in = node("VALUE_IN", path=path("type"), values=[{"iri": EX + "Novel"}, literal("draft", "STRING")])
    check("VALUE_IN with IRI and literal members -> still explicit-enumeration",
          uses(mixed_in) == [("explicit-enumeration", "$", "expression")])

    # REQUIRED_VALUE: the existing required-value type, for a literal or an IRI
    required_iri = node("REQUIRED_VALUE", path=path("type"), value={"iri": EX + "Novel"})
    required_literal = node("REQUIRED_VALUE", path=path("tag"), value=literal("draft", "STRING"))
    check("REQUIRED_VALUE (IRI or literal) -> required-value at the node",
          uses(required_iri) == uses(required_literal) == [("required-value", "$", "expression")])
    check("required-value is the registry's existing type (CORE, sh:hasValue, its context profiles), "
          "and the only id the mapping gained",
          "planner_hint" not in REGISTRY.constraint_type("required-value")  # Retired
          and tuple(REGISTRY.constraint_type("required-value")["possible_shacl"]) == ("sh:hasValue",)
          and classification(required_iri)["context_profiles"]
          == list(REGISTRY.context_profiles_for_types(["required-value"]))
          and "required-value" in REGISTRY_TYPE_IDS
          and len(REGISTRY_TYPE_IDS - {"required-value", "node-kind", "closed-shape", "shape-conformance"}) == 25)
    check("REQUIRED_VALUE nested in IF_THEN: conditional-constraint, then required-value at its path",
          uses(node("IF_THEN", condition=card(1, at="status"), consequence=required_iri))
          == [("conditional-constraint", "$", "expression"), ("minimum-cardinality", "$.condition.min_count",
                                                               "min_count"),
              ("required-value", "$.consequence", "expression")])

    # COMPARISON with a literal
    expected = {">": "minimum-exclusive", ">=": "minimum-inclusive", "<": "maximum-exclusive",
                "<=": "maximum-inclusive", "=": "explicit-enumeration", "!=": "prohibited-value"}
    for operator, type_id in expected.items():
        check(f"path {operator} literal -> {type_id}", types(compare(operator, literal("18"))) == [type_id])
    check("path = literal is a singleton enumeration (role), not required-value",
          uses(compare("=", literal("draft", "STRING"))) == [("explicit-enumeration", "$", "singleton_enumeration")])
    check("age >= 18 -> minimum-inclusive, and no cardinality is invented",
          types(compare(">=", literal("18"))) == ["minimum-inclusive"]
          and not any("cardinality" in t for t in types(compare(">=", literal("18")))))

    # COMPARISON between paths
    expected = {"<": "property-less-than", "<=": "property-less-than-or-equal", ">": "property-greater-than",
                ">=": "property-greater-than-or-equal", "!=": "property-disjointness"}
    for operator, type_id in expected.items():
        check(f"path {operator} path -> {type_id}",
              uses(compare(operator, path("endDate"), at="startDate")) == [(type_id, "$", "path_comparison")])
    check("path != path is disjointness under the universal pairwise contract, never property-not-equal",
          "property-not-equal" not in types(compare("!=", path("endDate"), at="startDate"))
          and "property-not-equal" not in REGISTRY_TYPE_IDS)
    equal = uses(compare("=", path("endDate"), at="startDate"))
    check("path = path -> complex-graph-condition, marked as scalar equality, not set equality",
          equal == [("complex-graph-condition", "$", "scalar_path_equality_not_set_equality")])
    check("path = path is never classified as property-equality (set equality)",
          "property-equality" not in [t for t, _, _ in equal])

    # STRING_FORM
    check("pattern only -> pattern at $.pattern",
          uses(node("STRING_FORM", path=path("code"), pattern="^[A-Z]+$")) == [("pattern", "$.pattern", "pattern")])
    check("min_length only / max_length only",
          types(node("STRING_FORM", path=path("name"), min_length=3)) == ["minimum-length"]
          and types(node("STRING_FORM", path=path("name"), max_length=9)) == ["maximum-length"])
    check("pattern + min_length + max_length -> three uses in that fixed order",
          uses(node("STRING_FORM", path=path("code"), pattern="^[A-Z]+$", min_length=3, max_length=10))
          == [("pattern", "$.pattern", "pattern"), ("minimum-length", "$.min_length", "min_length"),
              ("maximum-length", "$.max_length", "max_length")])

    # LOGICAL, recursively
    member = node("VALUE_TYPE", path=path("author"), value_kind="CLASS", class_iri=EX + "Person")
    check("OR(CARDINALITY, VALUE_TYPE) -> disjunction, then each operand at its own path",
          uses(logical("OR", card(1), member)) == [
              ("disjunction", "$", "expression"), ("minimum-cardinality", "$.operands[0].min_count", "min_count"),
              ("class-membership", "$.operands[1]", "expression")])
    for operator, type_id in (("AND", "conjunction"), ("XOR", "exclusive-disjunction")):
        check(f"{operator} -> {type_id} at the root", types(logical(operator, card(1), member))[0] == type_id)
    check("NOT(AND(=true, =true)) -> negation, conjunction, two singleton enumerations, nested paths",
          uses(logical("NOT", logical("AND", compare("=", literal("true", "BOOLEAN"), at="discontinued"),
                                      compare("=", literal("true", "BOOLEAN"), at="onSale")))) == [
              ("negation", "$", "expression"), ("conjunction", "$.operands[0]", "expression"),
              ("explicit-enumeration", "$.operands[0].operands[0]", "singleton_enumeration"),
              ("explicit-enumeration", "$.operands[0].operands[1]", "singleton_enumeration")])

    # IF_THEN
    conditional = node("IF_THEN", condition=compare("=", literal("true", "BOOLEAN"), at="isElectronic"),
                       consequence=card(1, at="downloadURL"))
    check("IF_THEN -> conditional-constraint, then condition, then consequence (not rewritten as OR/NOT)",
          uses(conditional) == [("conditional-constraint", "$", "expression"),
                                ("explicit-enumeration", "$.condition", "singleton_enumeration"),
                                ("minimum-cardinality", "$.consequence.min_count", "min_count")])

    # context profiles
    check("profiles: the union of the uses' profiles, each once, in first-use order",
          classification(conditional)["context_profiles"] == ["RELATED_PROPERTIES", "PROPERTY_BASIC", "VALUE_SET_CONTEXT"])
    check("profiles of OR(card, class): the composite adds none of its own, operands bring theirs",
          classification(logical("OR", card(1), member))["context_profiles"] == ["PROPERTY_BASIC", "CLASS_HIERARCHY"])
    check("profiles of a path comparison", classification(compare("<", path("endDate"), at="startDate"))
          ["context_profiles"] == ["PROPERTY_BASIC", "RELATED_PROPERTIES", "DATATYPE_CONTEXT"])
    check("the classification holds ids and profile names only (no planner hint, no SHACL)",
          set(classification(conditional)) == {"constraint_id", "type_uses", "context_profiles"}
          and all(set(u) == {"type_id", "expression_path", "role"} for u in classification(conditional)["type_uses"]))
    check("classifying twice gives the same result", classification(conditional) == classification(conditional))

    path_comparison_evidence()

    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
