"""Demonstrable cardinality contradictions between active constraints — deterministic, non-destructive.

    python tests/integration/workflows/test_document_contradictions.py

The unit cases cover: the positive min > max (one shape; two contributions on the same target and path; an sh:and
member), equality and compatible bounds, different paths / targets / same local name in another namespace, sh:or
branches, deactivated shapes, qualified vs total counts, a non-IRI path. The workflow case shows the finding in the
result details, attributed to the constraints, while the document, its validation and the run status are unchanged.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

from rdflib import Graph  # noqa: E402

from text2shacl.shacl.contradictions import cardinality_contradictions  # noqa: E402

CHECKS = []
PREFIXES = """@prefix sh: <http://www.w3.org/ns/shacl#> . @prefix ex: <http://example.org/> .
@prefix other: <http://other.example.org/> . @prefix s: <urn:shapes:> .
"""


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def found(turtle, owners=None):
    return cardinality_contradictions(Graph().parse(data=PREFIXES + turtle, format="turtle"), owners)


def unit_cases():
    one = found("s:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:author ; sh:minCount 3 ; "
                "sh:maxCount 1 ] .", {"urn:shapes:A": "C1"})
    check("min 3 > max 1 in one property shape: DEMONSTRATED, attributed, with target, path and values",
          len(one) == 1 and one[0]["status"] == "DEMONSTRATED" and one[0]["constraint_ids"] == ["C1"]
          and one[0]["path"] == "http://example.org/author" and one[0]["lower_bound"]["value"] == 3
          and one[0]["upper_bound"]["value"] == 1
          and one[0]["targets"] == [{"predicate": "http://www.w3.org/ns/shacl#targetClass",
                                     "object": "http://example.org/Book"}])
    two = found("s:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:author ; sh:minCount 3 ] .\n"
                "s:B a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:author ; sh:maxCount 1 ] .",
                {"urn:shapes:A": "C1", "urn:shapes:B": "C2"})
    check("two contributions (roots) on the same target and path: the joint bounds conflict, both constraints named",
          len(two) == 1 and two[0]["constraint_ids"] == ["C1", "C2"]
          and (two[0]["lower_bound"]["constraint_id"], two[0]["upper_bound"]["constraint_id"]) == ("C1", "C2"))
    joint = found("s:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:author ; sh:minCount 2 ] ;"
                  " sh:property [ sh:path ex:author ; sh:minCount 4 ] .\n"
                  "s:B a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:author ; sh:maxCount 5 ] ;"
                  " sh:property [ sh:path ex:author ; sh:maxCount 3 ] .")
    check("the largest lower bound against the smallest upper bound (4 > 3)",
          len(joint) == 1 and (joint[0]["lower_bound"]["value"], joint[0]["upper_bound"]["value"]) == (4, 3))
    check("an sh:and member at the root applies to the same focus node: compared",
          len(found("s:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:author ; sh:minCount 2 ] ;"
                    " sh:and ( [ sh:property [ sh:path ex:author ; sh:maxCount 1 ] ] ) .")) == 1)
    for name, turtle in (
            ("equal bounds (min 1, max 1) are satisfiable",
             "s:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:a ; sh:minCount 1 ; sh:maxCount 1 ] ."),
            ("compatible bounds (min 1 / max 3 across shapes)",
             "s:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:a ; sh:minCount 1 ] .\n"
             "s:B a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:a ; sh:maxCount 3 ] ."),
            ("different paths are never compared",
             "s:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:a ; sh:minCount 3 ] ;"
             " sh:property [ sh:path ex:b ; sh:maxCount 1 ] ."),
            ("the same local name in another namespace is another path",
             "s:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:a ; sh:minCount 3 ] ;"
             " sh:property [ sh:path other:a ; sh:maxCount 1 ] ."),
            ("different targets are never compared (no hierarchy reasoning)",
             "s:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:a ; sh:minCount 3 ] .\n"
             "s:B a sh:NodeShape ; sh:targetClass ex:Novel ; sh:property [ sh:path ex:a ; sh:maxCount 1 ] ."),
            ("sh:or branches are alternatives, never conjunctive",
             "s:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:or ( [ sh:property [ sh:path ex:a ; sh:minCount 3 ] ]"
             " [ sh:property [ sh:path ex:a ; sh:maxCount 1 ] ] ) ."),
            ("a deactivated property shape is not active",
             "s:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:a ; sh:minCount 3 ] ;"
             " sh:property [ sh:path ex:a ; sh:maxCount 1 ; sh:deactivated true ] ."),
            ("a deactivated root is not active",
             "s:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:deactivated true ; sh:property [ sh:path ex:a ; "
             "sh:minCount 3 ; sh:maxCount 1 ] ."),
            ("a qualified count (conforming values only) is never compared with a total count",
             "s:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:a ; sh:qualifiedValueShape "
             "[ sh:class ex:Person ] ; sh:qualifiedMinCount 3 ] ; sh:property [ sh:path ex:a ; sh:maxCount 1 ] ."),
            ("a non-IRI path is skipped (no unsafe normalization)",
             "s:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ( ex:a ex:b ) ; sh:minCount 3 ; "
             "sh:maxCount 1 ] ."),
            ("a shape without target (no focus nodes) is not compared",
             "s:A a sh:NodeShape ; sh:property [ sh:path ex:a ; sh:minCount 3 ; sh:maxCount 1 ] ."),
            ("a property shape's sh:node constrains the values, not the focus node",
             "s:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:a ; sh:minCount 3 ; sh:node "
             "[ sh:property [ sh:path ex:a ; sh:maxCount 1 ] ] ] .")):
        check(f"no finding: {name}", found(turtle) == [])
    graph = Graph().parse(data=PREFIXES + "s:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:a ;"
                          " sh:minCount 3 ; sh:maxCount 1 ] .", format="turtle")
    before = set(graph)
    cardinality_contradictions(graph)
    check("the document is never changed", set(graph) == before)


def workflow_case():
    """C1 (minCount 1 on author, Core) with a configured extra shape is not easy to inject offline; the workflow's own
    diagnostic is checked on the system test's Core run instead: the key is present, empty and non-destructive."""
    import tests.support.workflow as s
    run = s.Run(s.CORE)
    result = run.go()
    diagnostics = run.details.get("document_diagnostics") or {}
    check("a normal run: document_diagnostics present with no contradiction; policy and limitation stated; the run "
          "status is untouched (valid)",
          diagnostics.get("contradictions") == [] and "diagnostic only" in diagnostics.get("policy", "")
          and "no formal satisfiability" in diagnostics.get("limitation", "") and result.valid)
    from text2shacl.workflows.full.workflow import _document_diagnostics
    turtle = (PREFIXES + "s:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:a ; sh:minCount 3 ] ."
              "\ns:B a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:a ; sh:maxCount 1 ] .")
    out = _document_diagnostics({"turtle_bytes": turtle.encode()}, {"shape_iris": {"C1": "urn:shapes:A",
                                                                                    "C2": "urn:shapes:B"}})
    check("the result's diagnostic attributes a contradiction to the integration report's constraints",
          [f["constraint_ids"] for f in out["contradictions"]] == [["C1", "C2"]])
    check("no document, no diagnostic (None)", _document_diagnostics(None, None) is None)


def main():
    unit_cases()
    workflow_case()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
