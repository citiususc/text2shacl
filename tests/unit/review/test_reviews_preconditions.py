"""REVIEWS-A: the facts the Reviews design rests on, pinned before REVIEWS-B.

Characterization of the current generators and orchestrator, not new behaviour:

* every shape Text2SHACL generates is a named IRI; blank nodes appear only inside property paths, so a structural anchor
  never needs a blank-node label;
* those IRIs, and the canonical form of every path, survive ``standardize_apart`` and a Turtle round trip;
* a SHACL-SPARQL wrapper keeps the same root and constraint IRIs whatever query it holds, so a corrected query is
  anchored at the same structural identity (section 10);
* the orchestrator creates semantic assumptions at exactly the sites the origin table of section 6 classifies. A new
  site fails here until the table, and REVIEWS-B's classifier, cover it.

    python tests/unit/review/test_reviews_preconditions.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import ast
import collections
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from rdflib import BNode, Graph, RDF, SH, URIRef  # noqa: E402

from text2shacl.generation.core_generator import generate_core_artifact  # noqa: E402
from text2shacl.composition.integrator import standardize_apart  # noqa: E402
from text2shacl.generation.sparql.compiler import build_sparql_artifact  # noqa: E402

CHECKS = []
EX = "http://example.org/onto#"
SHAPES = "http://example.org/shapes/"
SYSTEM = os.path.join(REPO, "src", "text2shacl", "workflows/full/workflow.py")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def core_artifact():
    """OR of an inverse-path property shape and a sequence-path one holding a NOT: every naming branch of the writer."""
    def prop(steps, components, at):
        return {"shape": "PROPERTY", "path": {"steps": steps}, "components": components, "expression_path": at}
    core = {"shape": "LOGICAL", "operator": "OR", "expression_path": "$", "operands": [
        prop([{"property_iri": EX + "p", "inverse": True}], [{"component": "MIN_COUNT", "count": 1}], "$.operands[0]"),
        prop([{"property_iri": EX + "p", "inverse": False}, {"property_iri": EX + "q", "inverse": False}],
             [{"component": "NOT", "shape": {"shape": "NODE", "expression_path": "$.operands[1].not",
                                            "components": [{"component": "HAS_VALUE", "value": {"iri": EX + "x"}}]}},
              {"component": "IN", "values": [{"iri": EX + "x"}, {"iri": EX + "y"}]}], "$.operands[1]")]}
    plan = {"constraint_id": "C1", "implementation": "CORE", "core_plan": core,
            "target": {"kind": "CLASS", "iri": EX + "Book"}, "planning_reasons": []}
    return generate_core_artifact(plan, SHAPES, "R1")


def shapes_of(graph):
    return {s for t in (SH.NodeShape, SH.PropertyShape, SH.SPARQLConstraint) for s in graph.subjects(RDF.type, t)}


def path_form(graph, node):
    """A path as text, from its structure alone: never a blank-node label."""
    if isinstance(node, URIRef):
        return f"<{node}>"
    inverse = graph.value(node, SH.inversePath)
    if inverse is not None:
        return "^" + path_form(graph, inverse)
    return "/".join(path_form(graph, item) for item in graph.items(node))


def paths(graph):
    return {(str(shape), path_form(graph, graph.value(shape, SH.path))) for shape in graph.subjects(SH.path, None)}


def named_shapes():
    artifact = core_artifact()
    graph = artifact["graph"]
    shapes = shapes_of(graph)
    check("the Core writer names every shape it generates with an IRI, nested NOT and logical operands included",
          shapes == {URIRef(SHAPES + "R1-C1" + suffix) for suffix in ("", "-o0", "-o1", "-o1-c0")} and all(isinstance(s, URIRef) for s in shapes))
    allowed = set()
    for shape in graph.subjects(SH.path, None):
        pending = [graph.value(shape, SH.path)]
        while pending:
            node = pending.pop()
            if isinstance(node, BNode) and node not in allowed:
                allowed.add(node)
                pending += [o for p, o in graph.predicate_objects(node) if p in (SH.inversePath, RDF.first, RDF.rest)]
    blanks = {t for triple in graph for t in triple if isinstance(t, BNode)}
    check("blank nodes occur only inside property paths (inverse steps and sequence cells)", blanks and blanks <= allowed)
    mapped = {node["shape_iri"] for node in artifact["shape_nodes"]}
    check("shape_nodes maps every generated shape to its Semantic IR node",
          {str(s) for s in shapes} == mapped and all(n["expression_path"].startswith("$") for n in artifact["shape_nodes"]))
    return artifact


def serialization_keeps_identity(artifact):
    final = standardize_apart(artifact, "C1")
    parsed = Graph().parse(data=final.serialize(format="turtle"), format="turtle")
    check("standardize_apart and a Turtle round trip keep every named shape IRI",
          shapes_of(final) == shapes_of(parsed) == shapes_of(artifact["graph"]))
    check("... and each property shape's path, in a label-free canonical form",
          paths(artifact["graph"]) == paths(final) == paths(parsed)
          and ("http://example.org/shapes/R1-C1-o0", f"^<{EX}p>") in paths(parsed)
          and ("http://example.org/shapes/R1-C1-o1", f"<{EX}p>/<{EX}q>") in paths(parsed))


def sparql_identity():
    target = {"kind": "CLASS", "iri": EX + "Book"}
    first = build_sparql_artifact("C2", target, "SELECT $this WHERE { $this <%sp> ?v . }" % EX, "SYNTHESIZED_FROM_REQUIREMENT",
                                  [], SHAPES, "R1")
    second = build_sparql_artifact("C2", target, "SELECT $this WHERE { $this <%sq> ?v . FILTER(?v > 3) }" % EX,
                                   "SYNTHESIZED_FROM_REQUIREMENT", [], SHAPES, "R1")
    check("a SHACL-SPARQL wrapper keeps its root and constraint IRIs whatever query it holds (a correction included)",
          first["root_shape_iri"] == second["root_shape_iri"] and shapes_of(first["graph"]) == shapes_of(second["graph"])
          == {URIRef(SHAPES + "R1-C2"), URIRef(SHAPES + "R1-C2-sparql")})


# The origin table of the contract, by orchestrator method: the kinds of the assumptions it creates.
# 13 sites (four former ones are not Assumptions: ).
ASSUMPTION_SITES = {
    "_link_ontology": ["TERM"],
    "_automatic_target": ["TARGET"],
    "_link_revision": ["TERM"],
    "_resolve_semantic_gaps": ["INTERPRETATION", "INTERPRETATION", "INTERPRETATION", "VALUE", "TERM",
                               "VALUE", "INTERPRETATION"],
    "_hitl_draft_fallback": ["TERM", "TERM", "VALUE"],
}


def assumption_sites():
    tree = ast.parse(open(SYSTEM, encoding="utf-8").read())
    found = collections.defaultdict(list)
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef):
            continue
        calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == "_assume"]
        for call in sorted(calls, key=lambda c: (c.lineno, c.col_offset)):
            kind = call.args[3].value if len(call.args) > 3 and isinstance(call.args[3], ast.Constant) else None
            found[function.name].append(kind)
    check("the orchestrator creates assumptions at exactly the 13 classified sites",
          dict(found) == ASSUMPTION_SITES and sum(map(len, found.values())) == 13)
    writers = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
               and node.func.id == "validate_semantic_assumption"]
    check("... and every assumption is built in _assume alone (one validate_semantic_assumption call)", len(writers) == 1)


def main():
    serialization_keeps_identity(named_shapes())
    sparql_identity()
    assumption_sites()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    if not all(CHECKS):
        sys.exit(1)


if __name__ == "__main__":
    main()
