"""Path against path, the decided semantics: ``=`` is universal pairwise sameTerm with vacuous truth, never
sh:equals (set equality); ``!=`` is disjointness. One table of cases, held by every place that decides or checks
an implementation: the planner (the route), the compiled SPARQL, Core's sh:disjoint, the oracle (which approves
every artifact of a Semantic IR: compiled, synthesized, a route fallback's direct synthesis, a correction) and
the semantic contract the model-written routes receive.

    A = B  holds iff  for every a in A and every b in B: sameTerm(a, b)      (A or B empty: holds)
    A != B holds iff  no RDF term is in both A and B

No model.

    python tests/unit/semantic_ir/test_path_comparison_semantics.py
"""

import json
import logging
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from pyshacl import validate  # noqa: E402
from rdflib import Graph, URIRef  # noqa: E402

from text2shacl.shacl.constraint_registry import default_constraint_registry  # noqa: E402
from text2shacl.generation.planning.planner import plan_constraint  # noqa: E402
from text2shacl.generation.core_generator import generate_core_artifact  # noqa: E402
from text2shacl.generation.sparql.generator import generate_sparql_artifact  # noqa: E402
from text2shacl.understanding.grounding.registry_classification import classify  # noqa: E402
from text2shacl.semantic_ir.semantics import (  # noqa: E402
    execute_semantic_cases,
    generate_semantic_cases,
    holds,
)
from text2shacl.generation.direct_sparql.synthesis import semantic_contract  # noqa: E402

logging.getLogger("rdflib").setLevel(logging.ERROR)
CHECKS = []
EX = "http://example.org/lib#"
NS = "http://example.org/shapes/"
REGISTRY = default_constraint_registry()
BOOK = URIRef(EX + "b")

# (A, B, expected for "=", expected for "!=")
TABLE = (
    ((), (), True, True),
    ((), ("x",), True, True),
    (("x",), (), True, True),
    (("x",), ("x",), True, False),
    (("x",), ("y",), False, True),
    (("x", "y"), ("x", "y"), False, False),  # "=": sh:equals would say conforms — the case that tells them apart
)


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def path(*names):
    return {"steps": [{"property_iri": EX + n.lstrip("^"), "inverse": n.startswith("^"), "mention_id": None,
                       "supporting_fact_ids": []} for n in names]}


def compare(left, operator, right):
    return {"kind": "COMPARISON", "path": left, "operator": operator, "right_path": right, "mention_ids": [],
            "supporting_fact_ids": []}


def semantic(expression):
    return {"constraint_id": "C1",
            "focus": {"entity_iri": EX + "Book", "mention_id": "C1.M1", "supporting_fact_ids": [],
                      "target_kind": "CLASS"},
            "expression": expression, "provenance": {"entity_iris": [], "mention_ids": [], "fact_ids": []}}


def plan(expression, preference="AUTO"):
    sc = semantic(expression)
    return plan_constraint(sc, classify(sc, REGISTRY), REGISTRY, {"implementation_preference": preference})


def data(lefts, rights, left="s", right="e"):
    lines = ["ex:b a ex:Book ."] + [f"ex:b ex:{left} ex:{v} ." for v in lefts] + \
            [f"ex:b ex:{right} ex:{v} ." for v in rights]
    return Graph().parse(data=f"@prefix ex: <{EX}> .\n" + "\n".join(lines), format="turtle")


def conforms(shapes, graph):
    return validate(graph, shacl_graph=shapes)[0]


def label(a, b):
    return f"A={{{','.join(a)}}} B={{{','.join(b)}}}"


EQUALS = compare(path("s"), "=", path("e"))
DISJOINT = compare(path("s"), "!=", path("e"))
SH_EQUALS = Graph().parse(data=f"@prefix sh: <http://www.w3.org/ns/shacl#> . @prefix ex: <{EX}> .\n"
                               f"<urn:ref> a sh:NodeShape ; sh:targetClass ex:Book ; sh:property "
                               f"[ sh:path ex:s ; sh:equals ex:e ] .", format="turtle")


def main():
    equality()
    disjointness()
    shared_contract()
    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


def equality():
    planned = plan(EQUALS)
    check("planner: path = path is never Core — SPARQL, and no sh:equals anywhere in the plan",
          planned["selection"] != "CORE" and planned.get("core_plan") is None
          and "sh:equals" not in json.dumps(planned).replace("sh:equals compares", ""))
    compiled = generate_sparql_artifact(planned, NS, "R1")["graph"]
    for a, b, expected, _ in TABLE:
        graph = data(a, b)
        observed = (conforms(compiled, graph), holds(EQUALS, graph, BOOK))
        check(f"path = path, {label(a, b)}: {'valid' if expected else 'invalid'} — compiled SPARQL and oracle agree",
              observed == (expected, expected))
    both = data(("x", "y"), ("x", "y"))
    check("A={x,y} B={x,y}: sh:equals (set equality) conforms, the decided semantics does not — they differ",
          conforms(SH_EQUALS, both) and not holds(EQUALS, both, BOOK))
    check("A={} B={x}: sh:equals violates, the decided semantics holds (vacuous) — they differ",
          not conforms(SH_EQUALS, data((), ("x",))) and holds(EQUALS, data((), ("x",)), BOOK))
    cases = generate_semantic_cases(semantic(EQUALS), {"kind": "CLASS", "iri": EX + "Book"})["cases"]
    outcomes, _ = execute_semantic_cases(cases, SH_EQUALS)
    wrong = sorted(c["description"] for c in cases if outcomes[c["case_id"]] != c["expected_conforms"])
    check(f"an implementation as sh:equals (what a correction to set equality would be) fails the oracle's cases "
          f"every IR artifact is held to — never approved ({wrong})",
          "the same two nodes on both sides" in wrong and "left only" in wrong)
    complex_equal = compare(path("s"), "=", path("loan", "e"))
    graph = Graph().parse(data=f"@prefix ex: <{EX}> . ex:b a ex:Book ; ex:s ex:x , ex:y ; ex:loan ex:l . "
                               f"ex:l ex:e ex:x , ex:y .", format="turtle")
    check("a complex right path (sequence): the same pairwise semantics, compiled",
          not conforms(generate_sparql_artifact(plan(complex_equal), NS, "R1")["graph"], graph)
          and not holds(complex_equal, graph, BOOK))


def disjointness():
    planned = plan(DISJOINT)
    check("planner: path != path with a single forward compared property is Core sh:disjoint (exactly "
          "disjointness)", planned["selection"] == "CORE"
          and planned["core_plan"]["components"] == [{"component": "DISJOINT", "iri": EX + "e"}])
    core = generate_core_artifact(planned, NS, "R1")["graph"]
    sparql = generate_sparql_artifact(plan(DISJOINT, "PREFER_SPARQL"), NS, "R1")["graph"]
    for a, b, _, expected in TABLE:
        graph = data(a, b)
        observed = (conforms(core, graph), conforms(sparql, graph), holds(DISJOINT, graph, BOOK))
        check(f"path != path, {label(a, b)}: {'valid' if expected else 'invalid'} — Core sh:disjoint, compiled "
              f"SPARQL and oracle agree", observed == (expected,) * 3)
    inverse = compare(path("s"), "!=", path("^e"))
    planned = plan(inverse)
    check("path != path with an inverse compared path: Core cannot say it exactly (sh:disjoint takes one forward "
          "property) — SPARQL", planned["selection"] != "CORE")
    graph = Graph().parse(data=f"@prefix ex: <{EX}> . ex:b a ex:Book ; ex:s ex:x . ex:x ex:e ex:b .",
                          format="turtle")
    check("... and it is disjointness over the inverse path's values",
          not conforms(generate_sparql_artifact(planned, NS, "R1")["graph"], graph) and not holds(inverse, graph, BOOK))


def shared_contract():
    clause = next(c for c in semantic_contract(EQUALS) if c.startswith("COMPARISON/path-equality"))
    check("the semantic contract every model-written IR route gets (SPARQL synthesizer, corrector) states pairwise "
          "sameTerm, not set equality, and disjointness for !=",
          "sameTerm(a, b)" in clause and "not set equality" in clause and "share no term" in clause)
    from tests.support.workflow import LITERAL, Run

    run = Run(LITERAL)
    run.go()
    check("a GROUNDED IR whose Core route failed never reaches the direct synthesizer (no route fallback), "
          "so no model writes it from the requirement",
          run.calls("direct_synthesizer") == 0 and not run.state.get("implementation_fallbacks"))

if __name__ == "__main__":
    main()
