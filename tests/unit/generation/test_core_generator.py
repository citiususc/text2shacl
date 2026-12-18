"""CoreGeneratorAgent: Core plans from the real planner, written as SHACL and
checked with pySHACL — no model, no ontology.

    python tests/unit/generation/test_core_generator.py
"""
from tests.support.paths import ROOT as TEST_ROOT

from tests.support.architecture_contracts import SEMANTIC_ROOT_MODULES
import ast

import inspect
import copy
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(str(TEST_ROOT), "src")

from pyshacl import validate  # noqa: E402
from rdflib import RDF, SH, XSD, BNode, Graph, Literal, URIRef  # noqa: E402
from rdflib.compare import isomorphic  # noqa: E402

import text2shacl.generation.core_generator as core_generator  # noqa: E402
from text2shacl.shacl.constraint_registry import default_constraint_registry  # noqa: E402
from text2shacl.workflows import Agent, GenerationRequest  # noqa: E402
from text2shacl.generation.core_generator import CoreGeneratorAgent  # noqa: E402
from text2shacl.generation.planning.planner import plan_constraint  # noqa: E402
from text2shacl.generation.core_generator import (  # noqa: E402
    CORE_COMPONENTS,
    GenerationFailure,
    generate_core_artifact,
)
from text2shacl.inference.agent_io import requirement_key  # noqa: E402
from text2shacl.understanding.grounding.registry_classification import classify  # noqa: E402

CHECKS = []
EX = "http://example.org/lib#"
NS = "http://example.org/shapes/"
REGISTRY = default_constraint_registry()
AUTO = {"implementation_preference": "AUTO"}


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


# -- Semantic IR -> real planner -> plan ------------------------------------------

def path(*names):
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
    return node("COMPARISON", path=left, operator=operator,
                **{"right_path" if "steps" in right else "right_literal": right})


def logical(operator, *operands):
    return node("LOGICAL", operator=operator, operands=list(operands))


def plan(expression, constraint_id="C1"):
    sc = {"constraint_id": constraint_id,
          "focus": {"entity_iri": EX + "Book", "mention_id": "C1.M1", "supporting_fact_ids": [],
                    "target_kind": "CLASS"},
          "expression": expression, "provenance": {"entity_iris": [], "mention_ids": [], "fact_ids": []}}
    return plan_constraint(sc, classify(sc, REGISTRY), REGISTRY, AUTO)


def artifact(expression, prefix="shape"):
    return generate_core_artifact(plan(expression), NS, "R1", prefix)


def conforms(result, data):
    data_graph = Graph().parse(data=f"@prefix ex: <{EX}> . @prefix xsd: <{XSD}> .\n{data}", format="turtle")
    return validate(data_graph, shacl_graph=result["graph"])[0]


def source_shapes(result, data):
    data_graph = Graph().parse(data=f"@prefix ex: <{EX}> . @prefix xsd: <{XSD}> .\n{data}", format="turtle")
    report = validate(data_graph, shacl_graph=result["graph"])[1]
    return {str(o) for o in report.objects(None, SH.sourceShape)}


def triples(result):
    """The graph with short names, for structural checks."""
    def short(term):
        if isinstance(term, BNode):
            return "_"
        text = str(term)
        for long, prefix in ((NS, "s:"), (EX, "ex:"), (str(SH), "sh:"), (str(RDF), "rdf:"), (str(XSD), "xsd:")):
            text = text.replace(long, prefix)
        return text
    return {(short(s), short(p), short(o)) for s, p, o in result["graph"]}


def bnodes(result):
    return {n for t in result["graph"] for n in t if isinstance(n, BNode)}


def values_and_required_value():
    """D: CoreValues written as real RDF terms (sh:hasValue, sh:in); ranges stay literal-only."""
    fiction, poetry = URIRef(EX + "Fiction"), URIRef(EX + "Poetry")

    def objects(result, predicate):
        return [o for o in result["graph"].objects(None, predicate)]

    def members(result):
        head = next(iter(objects(result, SH["in"])))
        return list(result["graph"].items(head))

    required = artifact(node("REQUIRED_VALUE", path=path("genre"), value={"iri": EX + "Fiction"}))
    check("REQUIRED_VALUE IRI -> sh:hasValue <Fiction>: a URIRef, never a literal spelling the IRI",
          objects(required, SH.hasValue) == [fiction] and type(objects(required, SH.hasValue)[0]) is URIRef
          and not objects(required, SH.minCount))
    plain = artifact(node("REQUIRED_VALUE", path=path("tag"), value=lit("draft", "STRING")))
    typed = artifact(node("REQUIRED_VALUE", path=path("age"), value=lit("18")))
    check("REQUIRED_VALUE literal -> sh:hasValue \"draft\" (plain) / \"18\"^^xsd:integer, exactly as written",
          objects(plain, SH.hasValue) == [Literal("draft")] and objects(plain, SH.hasValue)[0].datatype is None
          and objects(typed, SH.hasValue) == [Literal("18", datatype=XSD.integer, normalize=False)])
    data = {"no value": "ex:b a ex:Book .", "the value": "ex:b a ex:Book ; ex:genre ex:Fiction .",
            "another value": "ex:b a ex:Book ; ex:genre ex:Other .",
            "the value and another": "ex:b a ex:Book ; ex:genre ex:Fiction , ex:Other ."}
    observed = {case: conforms(required, d) for case, d in data.items()}
    check(f"pyshacl on the written REQUIRED_VALUE IRI shape: {observed}",
          observed == {"no value": False, "the value": True, "another value": False, "the value and another": True})
    inverse = artifact(node("REQUIRED_VALUE", path=path("^genre"), value={"iri": EX + "Fiction"}))
    check("REQUIRED_VALUE on an inverse path: sh:inversePath, and pyshacl requires <Fiction> genre <the focus>",
          objects(inverse, SH.inversePath) == [URIRef(EX + "genre")]
          and conforms(inverse, "ex:b a ex:Book . ex:Fiction ex:genre ex:b .")
          and not conforms(inverse, "ex:b a ex:Book ; ex:genre ex:Fiction ."))

    iris = artifact(node("VALUE_IN", path=path("genre"), values=[{"iri": EX + "Fiction"}, {"iri": EX + "Poetry"}]))
    mixed = artifact(node("VALUE_IN", path=path("genre"), values=[{"iri": EX + "Fiction"}, lit("draft", "STRING")]))
    check("VALUE_IN with IRIs -> sh:in ( <Fiction> <Poetry> ) of URIRefs; mixed -> ( <Fiction> \"draft\" )",
          members(iris) == [fiction, poetry] and all(type(m) is URIRef for m in members(iris))
          and members(mixed) == [fiction, Literal("draft")] and type(members(mixed)[1]) is Literal)
    check("pyshacl on the mixed sh:in: both kinds of member accepted, another IRI rejected, no value accepted",
          conforms(mixed, 'ex:b a ex:Book ; ex:genre ex:Fiction , "draft" .') and conforms(mixed, "ex:b a ex:Book .")
          and not conforms(mixed, "ex:b a ex:Book ; ex:genre ex:Other ."))
    literals = artifact(node("VALUE_IN", path=path("status"), values=[lit("draft", "STRING"), lit("1")]))
    check("a literal-only VALUE_IN is written exactly as before (plain and typed literals)",
          members(literals) == [Literal("draft"), Literal("1", datatype=XSD.integer)])
    equal = artifact(compare(path("tag"), "=", lit("draft", "STRING")))
    unequal = artifact(compare(path("tag"), "!=", lit("draft", "STRING")))
    check("COMPARISON '=' still writes sh:in ( \"draft\" ) and no sh:hasValue; '!=' still sh:not [ sh:hasValue ]",
          members(equal) == [Literal("draft")] and not objects(equal, SH.hasValue)
          and objects(unequal, SH.hasValue) == [Literal("draft")] and len(objects(unequal, SH["not"])) == 1)

    def failure(expression, edit):
        p = plan(expression)
        edit(p["core_plan"]["components"][0])
        try:
            generate_core_artifact(p, NS, "R1")
        except GenerationFailure as exc:
            return exc.type
        return None

    base = node("REQUIRED_VALUE", path=path("genre"), value={"iri": EX + "Fiction"})
    check("a CoreIriValue that is no usable IRI -> invalid_iri; a non-string or ambiguous one -> invalid_core_plan",
          failure(base, lambda c: c.update(value={"iri": "not an iri"})) == "invalid_iri"
          and failure(base, lambda c: c.update(value={"iri": 5})) == "invalid_core_plan"
          and failure(base, lambda c: c.update(value={"iri": EX + "Fiction", "lexical_form": "x",
                                                      "datatype_iri": None})) == "invalid_core_plan"
          and failure(base, lambda c: c.update(value="Fiction")) == "invalid_literal")
    check("an IN member that is no CoreValue -> rejected, never written",
          failure(node("VALUE_IN", path=path("genre"), values=[{"iri": EX + "Fiction"}]),
                  lambda c: c["values"].append({"iri": "a b"})) == "invalid_iri")
    check("ranges stay literal-only: an IRI as a MIN_INCLUSIVE bound -> invalid_literal",
          failure(compare(path("age"), ">=", lit("18")), lambda c: c.update(literal={"iri": EX + "Fiction"}))
          == "invalid_literal")


def main():
    check("CoreGeneratorAgent is an Agent named core_generator, built without a model",
          isinstance(CoreGeneratorAgent(), Agent) and CoreGeneratorAgent.name == "core_generator")

    # -- cardinality ---------------------------------------------------------------
    result = artifact(card("author", low=1))
    check("cardinality: root NodeShape with targetClass, one PropertyShape with path and minCount",
          triples(result) == {("s:R1-C1", "rdf:type", "sh:NodeShape"), ("s:R1-C1", "sh:targetClass", "ex:Book"),
                              ("s:R1-C1", "sh:property", "s:R1-C1-prop"),
                              ("s:R1-C1-prop", "rdf:type", "sh:PropertyShape"),
                              ("s:R1-C1-prop", "sh:path", "ex:author"), ("s:R1-C1-prop", "sh:minCount", "1")}
          and result["root_shape_iri"] == NS + "R1-C1")
    check("pyshacl: a Book without author violates, with an author conforms",
          [conforms(result, d) for d in ("ex:b a ex:Book .", "ex:b a ex:Book ; ex:author ex:a .")] == [False, True])
    check("artifact: implementation CORE, generation mode COMPILED_CORE, the plan's reasons kept, not as triples",
          result["implementation"] == "CORE" and result["generation_mode"] == "COMPILED_CORE" and result["planning_reasons"] == plan(card("author", low=1))["planning_reasons"]
          and not any("core_cardinality" in str(t) for t in result["graph"]))
    result = artifact(card("author", low=2, high=2))
    check("exact cardinality: minCount 2 and maxCount 2 on the same property shape",
          {("s:R1-C1-prop", "sh:minCount", "2"), ("s:R1-C1-prop", "sh:maxCount", "2")} <= triples(result))

    # -- value types and node shapes ---------------------------------------------------------
    result = artifact(node("VALUE_TYPE", path=path("author"), value_kind="CLASS", class_iri=EX + "Person"))
    check("VALUE_TYPE CLASS -> sh:class; pyshacl accepts a Person author, rejects another",
          ("s:R1-C1-prop", "sh:class", "ex:Person") in triples(result)
          and [conforms(result, d) for d in ("ex:b a ex:Book ; ex:author ex:a . ex:a a ex:Person .",
                                             "ex:b a ex:Book ; ex:author ex:a . ex:a a ex:Robot .")] == [True, False])
    result = artifact(node("VALUE_TYPE", path=path("published"), value_kind="DATATYPE", datatype="DATE"))
    check("VALUE_TYPE DATATYPE -> sh:datatype xsd:date; pyshacl accepts a date, rejects a string",
          ("s:R1-C1-prop", "sh:datatype", "xsd:date") in triples(result)
          and [conforms(result, d) for d in ('ex:b a ex:Book ; ex:published "2026-01-01"^^xsd:date .',
                                             'ex:b a ex:Book ; ex:published "soon" .')] == [True, False])
    result = artifact(node("VALUE_TYPE", path={"steps": []}, value_kind="CLASS", class_iri=EX + "Work"))
    check("VALUE_TYPE on the focus -> sh:class on the root node shape, no property shape",
          triples(result) == {("s:R1-C1", "rdf:type", "sh:NodeShape"), ("s:R1-C1", "sh:targetClass", "ex:Book"),
                              ("s:R1-C1", "sh:class", "ex:Work")}
          and [conforms(result, d) for d in ("ex:b a ex:Book , ex:Work .", "ex:b a ex:Book .")] == [True, False])

    # -- IN, string form, bounds -------------------------------------------------------------
    result = artifact(node("VALUE_IN", path=path("status"),
                           values=[lit("draft", "STRING"), lit("published", "STRING"), lit("in review", "STRING")]))
    check("IN: an RDF list of IRI cells, in plan order, ending in rdf:nil, no blank node",
          {("s:R1-C1-prop", "sh:in", "s:R1-C1-prop-c0-0"), ("s:R1-C1-prop-c0-0", "rdf:first", "draft"),
           ("s:R1-C1-prop-c0-0", "rdf:rest", "s:R1-C1-prop-c0-1"), ("s:R1-C1-prop-c0-1", "rdf:first", "published"),
           ("s:R1-C1-prop-c0-1", "rdf:rest", "s:R1-C1-prop-c0-2"), ("s:R1-C1-prop-c0-2", "rdf:first", "in review"),
           ("s:R1-C1-prop-c0-2", "rdf:rest", "rdf:nil")} <= triples(result) and not bnodes(result))
    check("pyshacl IN: draft conforms, final violates",
          [conforms(result, d) for d in ('ex:b a ex:Book ; ex:status "draft" .', 'ex:b a ex:Book ; ex:status "final" .')]
          == [True, False])
    result = artifact(node("STRING_FORM", path=path("code"), pattern="^[A-Z]+$", min_length=3, max_length=5))
    check("STRING_FORM -> sh:pattern, sh:minLength, sh:maxLength",
          {("s:R1-C1-prop", "sh:pattern", "^[A-Z]+$"), ("s:R1-C1-prop", "sh:minLength", "3"),
           ("s:R1-C1-prop", "sh:maxLength", "5")} <= triples(result))
    check("pyshacl STRING_FORM: ABCD conforms; AB (short), ABCDEF (long), abcd (pattern) violate",
          [conforms(result, f'ex:b a ex:Book ; ex:code "{c}" .') for c in ("ABCD", "AB", "ABCDEF", "abcd")]
          == [True, False, False, False])
    for operator, predicate, inside, outside in ((">", "sh:minExclusive", "19", "18"), (">=", "sh:minInclusive", "18", "17"),
                                                 ("<", "sh:maxExclusive", "17", "18"), ("<=", "sh:maxInclusive", "18", "19")):
        result = artifact(compare(path("age"), operator, lit("18")))
        check(f"age {operator} 18 -> {predicate}; pyshacl {inside} conforms, {outside} violates, none conforms",
              ("s:R1-C1-prop", predicate, "18") in triples(result)
              and [conforms(result, f"ex:b a ex:Book ; ex:age {v} .") for v in (inside, outside)] == [True, False]
              and conforms(result, "ex:b a ex:Book .")
              and not any(p == "sh:minCount" for _, p, _ in triples(result)))

    # -- = literal and != literal, as already lowered by the planner -----------------------------
    cases = ("ex:b a ex:Book .", 'ex:b a ex:Book ; ex:status "draft" .', 'ex:b a ex:Book ; ex:status "final" .',
             'ex:b a ex:Book ; ex:status "draft" , "final" .')
    result = artifact(compare(path("status"), "=", lit("draft", "STRING")))
    check("= literal (planned as IN singleton): no value, equal conform; different, mixed violate",
          [conforms(result, d) for d in cases] == [True, True, False, False]
          and ("s:R1-C1-prop", "sh:in", "s:R1-C1-prop-c0-0") in triples(result))
    result = artifact(compare(path("status"), "!=", lit("draft", "STRING")))
    check("!= literal (planned as NOT of a node shape with hasValue): written as given",
          {("s:R1-C1-prop", "sh:not", "s:R1-C1-prop-c0"), ("s:R1-C1-prop-c0", "rdf:type", "sh:NodeShape"),
           ("s:R1-C1-prop-c0", "sh:hasValue", "draft")} <= triples(result))
    check("pyshacl != literal: no value, different conform; equal, mixed violate",
          [conforms(result, d) for d in cases] == [True, False, True, False])
    source = open(core_generator.__file__).read()
    tree = ast.parse(source)
    docstrings = {id(n.body[0].value) for n in ast.walk(tree)
                  if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and n.body
                  and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    constants = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and id(n) not in docstrings}
    check("the generator's code has no comparison or IF_THEN case (it never sees the original meaning)",
          not constants & {"!=", "=", "COMPARISON", "IF_THEN", "XOR", "right_literal", "operator_was"})

    # -- paths ---------------------------------------------------------------------------------
    result = artifact(card("author", low=1))
    check("direct path: sh:path is the property IRI, no helper node", ("s:R1-C1-prop", "sh:path", "ex:author")
          in triples(result) and not bnodes(result))
    result = artifact(card("^wrote", high=0))
    path_node = result["graph"].value(URIRef(NS + "R1-C1-prop"), SH.path)
    check("inverse path: a blank node with sh:inversePath, labelled deterministically",
          isinstance(path_node, BNode) and result["graph"].value(path_node, SH.inversePath) == URIRef(EX + "wrote")
          and artifact(card("^wrote", high=0))["graph"].value(URIRef(NS + "R1-C1-prop"), SH.path) == path_node)
    check("pyshacl inverse: nobody wrote the book conforms; somebody did violates",
          [conforms(result, d) for d in ("ex:b a ex:Book .", "ex:b a ex:Book . ex:p ex:wrote ex:b .")] == [True, False])
    result = artifact(card("author", "country", "name", low=1))
    graph = result["graph"]
    head = graph.value(URIRef(NS + "R1-C1-prop"), SH.path)
    cells = [head, graph.value(head, RDF.rest)]
    cells.append(graph.value(cells[1], RDF.rest))
    check("sequence path: an RDF list author/country/name, ending in rdf:nil",
          [graph.value(c, RDF.first) for c in cells] == [URIRef(EX + p) for p in ("author", "country", "name")]
          and graph.value(cells[2], RDF.rest) == RDF.nil and all(isinstance(c, BNode) for c in cells))
    check("pyshacl sequence: a name three hops away conforms, a chain without it violates",
          [conforms(result, d) for d in ('ex:b a ex:Book ; ex:author ex:a . ex:a ex:country ex:c . ex:c ex:name "C" .',
                                         "ex:b a ex:Book ; ex:author ex:a . ex:a ex:country ex:c .")] == [True, False])
    result = artifact(card("author", "^memberOf", low=1))
    graph = result["graph"]
    head = graph.value(URIRef(NS + "R1-C1-prop"), SH.path)
    second = graph.value(graph.value(head, RDF.rest), RDF.first)
    check("mixed path author / ^memberOf: second cell's first is an inverse path node",
          graph.value(head, RDF.first) == URIRef(EX + "author") and isinstance(second, BNode)
          and graph.value(second, SH.inversePath) == URIRef(EX + "memberOf"))
    check("pyshacl mixed: an author with a member conforms, without violates",
          [conforms(result, d) for d in ("ex:b a ex:Book ; ex:author ex:a . ex:m ex:memberOf ex:a .",
                                         "ex:b a ex:Book ; ex:author ex:a .")] == [True, False])

    # -- logical shapes ----------------------------------------------------------------------------
    result = artifact(logical("AND", card("isbn", low=1), card("title", low=1)))
    check("AND: sh:and on the root, a list of two property shapes in plan order",
          {("s:R1-C1", "sh:and", "s:R1-C1-and-0"), ("s:R1-C1-and-0", "rdf:first", "s:R1-C1-o0"),
           ("s:R1-C1-and-0", "rdf:rest", "s:R1-C1-and-1"), ("s:R1-C1-and-1", "rdf:first", "s:R1-C1-o1"),
           ("s:R1-C1-o0", "rdf:type", "sh:PropertyShape"), ("s:R1-C1-o0", "sh:path", "ex:isbn")} <= triples(result)
          and not any(s == "s:R1-C1-o0" and p == "sh:targetClass" for s, p, _ in triples(result)))
    both, one = 'ex:b a ex:Book ; ex:isbn "1" ; ex:title "T" .', 'ex:b a ex:Book ; ex:isbn "1" .'
    check("pyshacl AND: both conform, one violates", [conforms(result, d) for d in (both, one)] == [True, False])
    result = artifact(logical("OR", card("isbn", low=1), card("issn", low=1)))
    check("OR: sh:or; pyshacl: either conforms, neither violates",
          ("s:R1-C1", "sh:or", "s:R1-C1-or-0") in triples(result)
          and [conforms(result, d) for d in ('ex:b a ex:Book ; ex:issn "2" .', "ex:b a ex:Book .")] == [True, False])
    result = artifact(logical("XOR", card("isbn", low=1), card("issn", low=1)))
    check("XONE: sh:xone; pyshacl: none violates, one conforms, both violate",
          ("s:R1-C1", "sh:xone", "s:R1-C1-xone-0") in triples(result)
          and [conforms(result, d) for d in ("ex:b a ex:Book .", 'ex:b a ex:Book ; ex:isbn "1" .',
                                             'ex:b a ex:Book ; ex:isbn "1" ; ex:issn "2" .')] == [False, True, False])
    result = artifact(logical("NOT", card("discount", low=1)))
    check("NOT of a property shape: sh:not on the root; pyshacl: no discount conforms, a discount violates",
          ("s:R1-C1", "sh:not", "s:R1-C1-o0") in triples(result)
          and [conforms(result, d) for d in ("ex:b a ex:Book .", 'ex:b a ex:Book ; ex:discount "5" .')] == [True, False])
    result = artifact(logical("NOT", node("VALUE_TYPE", path={"steps": []}, value_kind="CLASS", class_iri=EX + "Draft")))
    check("NOT of a nested node shape (no target); pyshacl: a Draft book violates",
          ("s:R1-C1-o0", "rdf:type", "sh:NodeShape") in triples(result)
          and not any(s == "s:R1-C1-o0" and p == "sh:targetClass" for s, p, _ in triples(result))
          and [conforms(result, d) for d in ("ex:b a ex:Book .", "ex:b a ex:Book , ex:Draft .")] == [True, False])

    # -- IF_THEN, as the planner lowered it --------------------------------------------------------
    conditional = node("IF_THEN",
                       condition=logical("AND", card("isElectronic", low=1),
                                         compare(path("isElectronic"), "=", lit("true", "BOOLEAN"))),
                       consequence=card("downloadURL", low=1))
    result = artifact(conditional)
    check("IF_THEN arrives as OR(NOT(AND(card, IN)), card): sh:or, sh:not, sh:and, all named",
          {("s:R1-C1", "sh:or", "s:R1-C1-or-0"), ("s:R1-C1-o0", "sh:not", "s:R1-C1-o0-o0"),
           ("s:R1-C1-o0-o0", "sh:and", "s:R1-C1-o0-o0-and-0"), ("s:R1-C1-o1", "sh:path", "ex:downloadURL")}
          <= triples(result) and not bnodes(result))
    books = ("ex:b a ex:Book .", "ex:b a ex:Book ; ex:isElectronic false .", "ex:b a ex:Book ; ex:isElectronic true .",
             'ex:b a ex:Book ; ex:isElectronic true ; ex:downloadURL "u" .')
    check("pyshacl IF_THEN: missing trigger, false trigger conform; true without URL violates; true with URL conforms",
          [conforms(result, d) for d in books] == [True, True, False, True])
    check("shape nodes map every shape to its expression path, in pre-order",
          [(n["shape_iri"].replace(NS, ""), n["expression_path"], n["role"]) for n in result["shape_nodes"]] == [
              ("R1-C1", "$", "ROOT"), ("R1-C1-o0", "$", "LOGICAL"), ("R1-C1-o0-o0", "$.condition", "LOGICAL"),
              ("R1-C1-o0-o0-o0", "$.condition.operands[0]", "PROPERTY"),
              ("R1-C1-o0-o0-o1", "$.condition.operands[1]", "PROPERTY"), ("R1-C1-o1", "$.consequence", "PROPERTY")])

    # -- traceability, identity, determinism -----------------------------------------------------------
    result = artifact(card("author", low=1))
    by_iri = {n["shape_iri"]: n for n in result["shape_nodes"]}
    sources = source_shapes(result, "ex:b a ex:Book .")
    check("sh:sourceShape of a violation is a shape node, mapped back to its expression path",
          sources == {NS + "R1-C1-prop"} and by_iri[NS + "R1-C1-prop"]["expression_path"] == "$")
    result = artifact(conditional)
    by_iri = {n["shape_iri"]: n for n in result["shape_nodes"]}
    sources = source_shapes(result, books[2])
    check("sh:sourceShape of a logical violation maps to the root's expression path",
          sources and all(by_iri[s]["expression_path"] == "$" for s in sources))
    fixtures = [card("author", low=1), card("^wrote", "name", high=0), conditional,
                logical("XOR", card("isbn", low=1), compare(path("status"), "!=", lit("draft", "STRING"))),
                node("VALUE_IN", path=path("status"), values=[lit("a", "STRING"), lit("b", "STRING")])]
    first, second = [artifact(e) for e in fixtures], [artifact(e) for e in fixtures]
    check("deterministic: same plan and namespace -> same root, shape nodes and triples (blank-node labels too)",
          all(a["root_shape_iri"] == b["root_shape_iri"] and a["shape_nodes"] == b["shape_nodes"]
              and set(a["graph"]) == set(b["graph"]) for a, b in zip(first, second)))
    check("no blank node except the nodes of inverse or sequence property paths",
          all(not bnodes(a) for a in (first[0], first[2], first[3], first[4]))
          and all(any(first[1]["graph"].triples((b, p, None)) for p in (SH.inversePath, RDF.first)) for b in bnodes(first[1])))
    check("every shape IRI is in the namespace, under the requirement and constraint",
          all(n["shape_iri"].startswith(NS + "R1-C1") for a in first for n in a["shape_nodes"]))
    check("the shape prefix only binds a name: the triples do not change",
          set(artifact(conditional, prefix=None)["graph"]) == set(artifact(conditional)["graph"])
          and ("shape", URIRef(NS)) in set(artifact(conditional)["graph"].namespaces()))
    check("serialised to Turtle and parsed again, every artifact is isomorphic",
          all(isomorphic(a["graph"], Graph().parse(data=a["graph"].serialize(format="turtle"), format="turtle"))
              for a in first))
    meta = [validate(Graph(), shacl_graph=a["graph"], meta_shacl=True)[0] for a in first]
    check("pyshacl meta_shacl=True accepts every shapes graph", all(meta))
    p = plan(conditional)
    before = copy.deepcopy(p)
    generate_core_artifact(p, NS, "R1", "shape")
    check("the plan is not modified", p == before)

    # -- literals --------------------------------------------------------------------------------
    result = generate_core_artifact(plan(node("VALUE_IN", path=path("v"), values=[
        lit("1.50", "DECIMAL"), lit("2026-01-01", "DATE"), lit("01", "INTEGER"), lit("draft", "STRING"),
        lit("true", "BOOLEAN")])), NS, "R1")
    graph = result["graph"]
    values, cell = [], graph.value(URIRef(NS + "R1-C1-prop"), SH["in"])
    while cell != RDF.nil:
        values.append(graph.value(cell, RDF.first))
        cell = graph.value(cell, RDF.rest)
    check("literals keep their lexical form and datatype: 1.50 decimal, 2026-01-01 date, 01 integer, plain draft, true",
          [(str(v), v.datatype, v.language) for v in values]
          == [("1.50", XSD.decimal, None), ("2026-01-01", XSD.date, None), ("01", XSD.integer, None),
              ("draft", None, None), ("true", XSD.boolean, None)]
          and all(isinstance(v, Literal) for v in values))
    check("the generated literal keeps 01 as written, unlike a default rdflib Literal",
          values[2].n3() == '"01"^^<http://www.w3.org/2001/XMLSchema#integer>'
          and Literal("01", datatype=XSD.integer).n3() != values[2].n3())

    # -- the agent ----------------------------------------------------------------------------------
    request = GenerationRequest(constraint="Every Book must have an author.", ontology="o", constraint_number="R1",
                                options={"generation": {"shape_namespace": NS, "shape_prefix": "shape"}})
    core_a, core_b = plan(card("author", low=1), "C1"), plan(card("isbn", low=1), "C3")
    sparql = plan(compare(path("startDate"), "=", path("endDate")), "C2")
    results = [{"constraint_id": "C1", "status": "PLANNED", "plan": core_a, "skip_reason": None},
               {"constraint_id": "C2", "status": "PLANNED", "plan": sparql, "skip_reason": None},
               {"constraint_id": "C4", "status": "SKIPPED", "plan": None, "skip_reason": "upstream_unresolved"},
               {"constraint_id": "C3", "status": "PLANNED", "plan": core_b, "skip_reason": None}]
    update = CoreGeneratorAgent()({"request": request, "constraint_plans": results})
    check("the agent writes CORE plans only, in order; SPARQL and SKIPPED are left alone, not errors",
          set(update) == {"core_artifacts"} and [a["constraint_id"] for a in update["core_artifacts"]] == ["C1", "C3"]
          and update["core_artifacts"][1]["root_shape_iri"] == NS + "R1-C3")
    check("no CORE plan -> no artifact and no need for a namespace",
          CoreGeneratorAgent()({"request": GenerationRequest(constraint="r", ontology="o"),
                                "constraint_plans": results[1:3]}) == {"core_artifacts": []})

    def error_of(plans, req=request):
        return CoreGeneratorAgent()({"request": req, "constraint_plans": plans}).get("core_generation_error")

    def planned(p):
        return [{"constraint_id": p["constraint_id"], "status": "PLANNED", "plan": p, "skip_reason": None}]

    check("missing plans or request -> missing_input",
          CoreGeneratorAgent()({"request": request})["core_generation_error"]["type"] == "missing_input")
    check("no shape namespace -> missing_shape_namespace",
          error_of(results, GenerationRequest(constraint="r", ontology="o"))["type"] == "missing_shape_namespace")
    broken = copy.deepcopy(core_a)
    broken["core_plan"]["components"] = [{"component": "UNIQUE_LANG"}]
    check("an unknown component -> unsupported_core_component, never ignored",
          error_of(planned(broken))["type"] == "unsupported_core_component")
    empty = plan(node("VALUE_IN", path=path("status"), values=[lit("a", "STRING")]))
    empty["core_plan"]["components"][0]["values"] = []
    check("an empty IN list -> invalid_core_plan", error_of(planned(empty))["type"] == "invalid_core_plan")
    two = plan(logical("NOT", card("discount", low=1)))
    two["core_plan"]["operands"].append(copy.deepcopy(two["core_plan"]["operands"][0]))
    check("NOT with two operands -> invalid_core_plan", error_of(planned(two))["type"] == "invalid_core_plan")
    bad_literal = plan(compare(path("age"), ">=", lit("18")))
    bad_literal["core_plan"]["components"][0]["literal"] = 18
    check("a literal that is not a CoreLiteral -> invalid_literal", error_of(planned(bad_literal))["type"] == "invalid_literal")
    bad_iri = plan(card("author", low=1))
    bad_iri["core_plan"]["path"]["steps"][0]["property_iri"] = "not an iri"
    check("a property that is not an IRI -> invalid_iri", error_of(planned(bad_iri))["type"] == "invalid_iri")
    update = CoreGeneratorAgent()({"request": request, "constraint_plans": results[:1] + planned(broken)})
    check("an error leaves no partial artifacts", update["core_artifacts"] == [] and "core_generation_error" in update)
    try:
        generate_core_artifact(sparql, NS, "R1")
        refused = False
    except GenerationFailure as failure:
        refused = failure.type == "invalid_core_plan"
    check("a SPARQL plan given to the Core writer is refused", refused)

    # -- identity --------------------------------------------------------------------------------
    check("requirement key: the template number as is, made IRI-safe (with a digest) otherwise",
          requirement_key(request) == "R1"
          and requirement_key(GenerationRequest(constraint="r", ontology="o", constraint_number="R 1/2"))
          .startswith("R-1-2-")
          and requirement_key(GenerationRequest(constraint="r", ontology="o", constraint_number="R 1/2"))
          != requirement_key(GenerationRequest(constraint="r", ontology="o", constraint_number="R-1-2")))
    check("without a number: a digest of the requirement text, stable and distinct per requirement",
          requirement_key(GenerationRequest(constraint="A", ontology="o")) ==
          requirement_key(GenerationRequest(constraint="A", ontology="x"))
          != requirement_key(GenerationRequest(constraint="B", ontology="o")))

    # -- what the generator does not touch --------------------------------------------------------------
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    check("no model, ontology, term matching/ranking, context, registry or planner imports",
          not any((m == "text2shacl.inference" or m.startswith((*SEMANTIC_ROOT_MODULES, "text2shacl.inference.providers", "text2shacl.inference.context", "text2shacl.inference.models", "text2shacl.inference.policy", "text2shacl.inference.rate_limit", "text2shacl.ontology", "text2shacl.ontology.retrieval.", "text2shacl.shacl.constraint_registry"))
                  or (m in ('text2shacl.understanding.context.node', 'text2shacl.understanding.context.expansion', 'text2shacl.generation.planning.planner', 'text2shacl.understanding.grounding.grounder', 'text2shacl.understanding.grounding.node')))
                  for m in imported) and "invoke(" not in source)
    # Sh:closed is written, but only for a planned CLOSED component (the generator's closed()), never added.
    closed_source = inspect.getsource(core_generator._Writer.closed)
    check("no message or severity is added; sh:closed only where the plan holds a CLOSED component",
          not any(term in source for term in ("SH.message", "SH.severity"))
          and source.count("SH.closed") == closed_source.count("SH.closed") == 1)
    check(f"every component the planner can produce is written ({len(CORE_COMPONENTS)})",
          sorted(CORE_COMPONENTS) == sorted(["MIN_COUNT", "MAX_COUNT", "CLASS", "DATATYPE", "NODE_KIND", "IN",
                                              "PATTERN", "MIN_LENGTH", "MAX_LENGTH", "MIN_EXCLUSIVE", "MIN_INCLUSIVE",
                                              "MAX_EXCLUSIVE", "MAX_INCLUSIVE", "LESS_THAN", "LESS_THAN_OR_EQUALS",
                                              "DISJOINT", "HAS_VALUE", "NOT", "NODE", "CLOSED"]))
    result = artifact(compare(path("startDate"), "!=", path("endDate")))
    check("DISJOINT -> sh:disjoint; pyshacl: disjoint sets conform, a shared value violates",
          ("s:R1-C1-prop", "sh:disjoint", "ex:endDate") in triples(result)
          and [conforms(result, d) for d in ("ex:b a ex:Book ; ex:startDate 1 , 2 ; ex:endDate 3 .",
                                             "ex:b a ex:Book ; ex:startDate 1 , 2 ; ex:endDate 2 .")] == [True, False])
    result = artifact(compare(path("endDate"), ">", path("loan", "startDate")))
    check("property comparisons: sh:lessThan with the planner's orientation, written as given",
          ("s:R1-C1-prop", "sh:lessThan", "ex:endDate") in triples(result)
          and [conforms(result, d) for d in ("ex:b a ex:Book ; ex:endDate 5 ; ex:loan ex:l . ex:l ex:startDate 1 .",
                                             "ex:b a ex:Book ; ex:endDate 1 ; ex:loan ex:l . ex:l ex:startDate 5 .")]
          == [True, False])

    values_and_required_value()

    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
