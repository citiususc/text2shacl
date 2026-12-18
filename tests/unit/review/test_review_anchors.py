"""REVIEWS-B, the AnchorResolver: structural anchors on the final included artifact, stable under blank-node relabeling and
a Turtle round trip, role-aware, bounded, and SPARQL tokens found in the masked query. Pure, no model.


    python tests/unit/review/test_review_anchors.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from rdflib import BNode, Graph, Literal, RDF, SH, URIRef, XSD  # noqa: E402

from text2shacl.review import semantic_reviews as sr# noqa: E402
from text2shacl.generation.core_generator import generate_core_artifact  # noqa: E402
from text2shacl.composition.integrator import standardize_apart  # noqa: E402
from text2shacl.generation.sparql.compiler import build_sparql_artifact  # noqa: E402
from text2shacl.review.anchors import anchor_order, path_text, resolve_anchors  # noqa: E402
from text2shacl.understanding.grounding.semantic_completion import meaning_sha256  # noqa: E402

CHECKS = []
EX = "http://example.org/lib#"
NS = "http://example.org/shapes/"
PREFIXES = {"ex": EX, "shape": NS, "sh": str(SH), "xsd": str(XSD)}
TEXT = "Every Book must have an emergency contact of at least 18 years."


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def term(iri):
    return {"iri": iri, "label": None}


def candidate(kind, params, cid="C1"):
    sources = [{"type": "assumption", "ref": f"SA:{cid}:1"}]
    return {"candidate_id": f"RC:{cid}:1", "constraint_id": cid, "kind": kind, "params": params, "comment": None,
            "sources": sources, "issue_key": sr.issue_key(cid, kind, params, sources)}


def term_mapping(iri, role="property"):
    return candidate("TERM_MAPPING", {"selected_term": term(iri), "role": role, "selection_basis": "BEST_EFFORT",
                                      "source": "AUTOMATIC_FALLBACK"})


def prop(steps, components, at):
    return {"shape": "PROPERTY", "path": {"steps": steps}, "components": components, "expression_path": at}


def step(iri, inverse=False):
    return {"property_iri": iri, "inverse": inverse}


def core(core_plan, target=None, cid="C1"):
    plan = {"constraint_id": cid, "implementation": "CORE", "core_plan": core_plan,
            "target": target or {"kind": "CLASS", "iri": EX + "Book"}, "planning_reasons": []}
    return generate_core_artifact(plan, NS, "R1")


def item(artifact, version="IN_FORCE", mode=None, of=None):
    selected = {"version": version, "query_sha256": None, "validation_status": "VALID"}
    if of:
        selected["of"] = of
    return {"constraint_id": artifact["constraint_id"], "artifact": artifact, "included": True,
            "generation_mode": mode or artifact["generation_mode"], "selected_version": selected}


def resolve(cand, it, graph=None, **kwargs):
    graph = graph if graph is not None else standardize_apart(it["artifact"], it["constraint_id"])
    return resolve_anchors(cand, it, graph, prefixes=PREFIXES, **kwargs)


def two_properties():
    return core({"shape": "LOGICAL", "operator": "AND", "expression_path": "$", "operands": [
        prop([step(EX + "contactEmail")], [{"component": "MIN_COUNT", "count": 1}], "$.operands[0]"),
        prop([step(EX + "contactPhone")], [{"component": "MIN_COUNT", "count": 1},
                                            {"component": "CLASS", "iri": EX + "Person"}], "$.operands[1]"),
        prop([step(EX + "age")], [{"component": "MIN_INCLUSIVE", "literal": {"lexical_form": "18",
                                                                             "datatype_iri": str(XSD.integer)}}],
             "$.operands[2]")]})


def core_anchors():
    artifact = two_properties()
    it = item(artifact)
    anchors, total = resolve(term_mapping(EX + "contactPhone"), it)
    check("TERM_MAPPING anchors the exact final sh:path of the selected property, not the first property shape",
          total == 1 and anchors[0]["kind"] == "TRIPLE" and anchors[0]["predicate"] == str(SH.path)
          and anchors[0]["shape"]["iri"] == NS + "R1-C1-o1" and anchors[0]["term"] == {"iri": EX + "contactPhone"}
          and anchors[0]["shape"]["expression_path"] == "$.operands[1]" and anchors[0]["shape"]["path"] == f"<{EX}contactPhone>")
    anchors, total = resolve(term_mapping(EX + "Person", "class"), it)
    check("a class term anchors its sh:class, and nothing else", total == 1 and anchors[0]["predicate"] == str(SH["class"])
          and anchors[0]["shape"]["iri"] == NS + "R1-C1-o1")
    anchors, total = resolve(term_mapping(EX + "Person", "property"), it)
    check("  ... a term in a position its role does not have is not an anchor", total == 0 and anchors == [])
    target = candidate("TARGET_SELECTION", {"target": {"kind": "CLASS", "iri": EX + "Book", "label": None},
                                            "strategy": "T2", "source": "ONTOLOGY_SUPPORTED"})
    anchors, _ = resolve(target, it)
    check("TARGET_SELECTION anchors the root's exact target triple",
          len(anchors) == 1 and anchors[0]["predicate"] == str(SH.targetClass) and anchors[0]["shape"]["iri"] == NS + "R1-C1"
          and anchors[0]["shape"]["role"] == "ROOT")
    other = candidate("TARGET_SELECTION", {"target": {"kind": "SUBJECTS_OF", "iri": EX + "Book", "label": None},
                                           "strategy": "T3", "source": "AUTOMATIC_FALLBACK"})
    check("  ... another kind of target on the same IRI does not survive", resolve(other, it) == ([], 0))
    value = candidate("VALUE_ASSUMPTION", {"value": {"lexical_form": "18", "datatype": "INTEGER"},
                                           "value_basis": "RESOLVED_GAP_VALUE", "source": "MODEL_INFERENCE"})
    anchors, _ = resolve(value, it)
    check("VALUE_ASSUMPTION anchors the concrete literal and its component",
          len(anchors) == 1 and anchors[0]["predicate"] == str(SH.minInclusive) and anchors[0]["shape"]["iri"] == NS + "R1-C1-o2"
          and anchors[0]["term"]["lexical_form"] == "18")
    missing = candidate("VALUE_ASSUMPTION", {"value": {"lexical_form": "180", "datatype": "INTEGER"},
                                             "value_basis": "RESOLVED_GAP_VALUE", "source": "MODEL_INFERENCE"})
    check("  ... a value the final artifact does not hold does not survive", resolve(missing, it) == ([], 0))
    impl = candidate("UNVERIFIED_IMPLEMENTATION", {"failed_checks": ["VALIDATOR_FAILED"], "implementation": "CORE",
                                                   "generation_mode": "COMPILED_CORE"})
    anchors, _ = resolve(impl, item(artifact, version=1, of=2))
    check("UNVERIFIED_IMPLEMENTATION anchors the root of the included Core version",
          len(anchors) == 1 and anchors[0]["kind"] == "SHAPE" and anchors[0]["shape"]["iri"] == NS + "R1-C1")
    check("  ... and an approved (in force) contribution has none", resolve(impl, it) == ([], 0))
    check("fragments are presentation: the anchored shape as bounded Turtle",
          "contactPhone" in resolve(term_mapping(EX + "contactPhone"), it)[0][0]["fragment"]["turtle"])


def paths_and_blanks():
    artifact = core({"shape": "LOGICAL", "operator": "OR", "expression_path": "$", "operands": [
        prop([step(EX + "author", True)], [{"component": "MIN_COUNT", "count": 1}], "$.operands[0]"),
        prop([step(EX + "author"), step(EX + "age")], [{"component": "MAX_COUNT", "count": 3}], "$.operands[1]")]})
    it = item(artifact)
    graph = standardize_apart(artifact, "C1")
    anchors, total = resolve(term_mapping(EX + "author"), it, graph)
    check("a term inside an inverse or a sequence path anchors its step, with the canonical path",
          total == 2 and {(a["shape"]["path"], a["path_step"]["index"], a["path_step"]["inverse"]) for a in anchors}
          == {(f"^<{EX}author>", 0, True), (f"<{EX}author>/<{EX}age>", 0, False)})
    parsed = Graph().parse(data=graph.serialize(format="turtle"), format="turtle")
    relabeled = Graph()
    for triple in graph:
        relabeled.add(tuple(BNode("other" + str(t)) if isinstance(t, BNode) else t for t in triple))
    ids = [sorted(a["anchor_id"] for a in resolve(term_mapping(EX + "author"), it, g)[0]) for g in (graph, parsed, relabeled)]
    check("anchor identity is unchanged by blank-node relabeling and a Turtle round trip", ids[0] == ids[1] == ids[2] and ids[0])
    check("path canonicalization: simple, inverse and sequence, from structure only",
          path_text(graph, URIRef(EX + "p")) == f"<{EX}p>"
          and {path_text(parsed, parsed.value(s, SH.path)) for s in parsed.subjects(SH.path, None)}
          == {f"^<{EX}author>", f"<{EX}author>/<{EX}age>"})

    # A blank property shape (no Text2SHACL generator emits one today): identity by parent, route, content and occurrence.
    def blank_graph(label_a, label_b):
        g = Graph()
        root = URIRef(NS + "R1-C9")
        g.add((root, RDF.type, SH.NodeShape))
        g.add((root, SH.targetClass, URIRef(EX + "Book")))
        for label, path in ((label_a, "contactPhone"), (label_b, "contactEmail")):
            node = BNode(label)
            g.add((root, SH.property, node))
            g.add((node, SH.path, URIRef(EX + path)))
            g.add((node, SH.minCount, Literal(1)))
        return g
    blank = {"constraint_id": "C9", "implementation": "CORE", "generation_mode": "COMPILED_CORE", "graph": blank_graph("a", "b"),
             "root_shape_iri": NS + "R1-C9", "shape_nodes": [{"expression_path": "$", "shape_iri": NS + "R1-C9", "role": "ROOT"}],
             "planning_reasons": []}
    it = item(blank)
    one = resolve(term_mapping(EX + "contactPhone"), it, blank_graph("a", "b"))[0]
    two = resolve(term_mapping(EX + "contactPhone"), it, blank_graph("zz", "yy"))[0]
    three = resolve(term_mapping(EX + "contactPhone"), it,
                    Graph().parse(data=blank_graph("q", "r").serialize(format="turtle"), format="turtle"))[0]
    email = resolve(term_mapping(EX + "contactEmail"), it, blank_graph("a", "b"))[0]
    check("a blank PropertyShape keeps its anchor id under relabeling and round trip; its siblings stay distinct",
          one and one[0]["anchor_id"] == two[0]["anchor_id"] == three[0]["anchor_id"] and one[0]["blank_shape"]
          and one[0]["blank_shape"]["parent"] == NS + "R1-C9" and email[0]["anchor_id"] != one[0]["anchor_id"]
          and one[0]["shape"]["iri"] is None)


QUERY = (f'SELECT DISTINCT $this WHERE {{\n'
         f'  $this <{EX}author> ?a .\n'
         f'  ?a <{EX}age> ?age .  # not <{EX}age> 18 here\n'
         f'  FILTER(?age < 18 && ?v_18 != "<{EX}age> 18")\n'
         f'}}')


def sparql():
    target = {"kind": "CLASS", "iri": EX + "Book"}
    artifact = build_sparql_artifact("C2", target, QUERY, "SYNTHESIZED_FROM_REQUIREMENT", [], NS, "R1")
    it = item(artifact)
    anchors, total = resolve(term_mapping(EX + "age"), it)
    tokens = [a for a in anchors if a["kind"] == "SPARQL_TOKEN"]
    check("a SPARQL term anchors each real IRI occurrence; inside a string or a comment it is ignored",
          total == 1 and len(tokens) == 1 and tokens[0]["token"]["occurrence"] == 1 and tokens[0]["token"]["line"] == 3
          and QUERY[tokens[0]["token"]["start"]:tokens[0]["token"]["end"]] == f"<{EX}age>")
    value = candidate("VALUE_ASSUMPTION", {"value": {"lexical_form": "18", "datatype": "INTEGER"},
                                           "value_basis": "RESOLVED_GAP_VALUE", "source": "MODEL_INFERENCE"}, cid="C2")
    anchors, total = resolve(value, it)
    check("a SPARQL literal anchors its numeric token, never digits of a variable, a string or a comment",
          total == 1 and anchors[0]["token"]["line"] == 4 and QUERY[anchors[0]["token"]["start"]:anchors[0]["token"]["end"]] == "18")
    impl = candidate("UNVERIFIED_IMPLEMENTATION", {"failed_checks": ["CRITIC_REJECTED"], "implementation": "SPARQL",
                                                   "generation_mode": "SYNTHESIZED_FROM_REQUIREMENT"}, cid="C2")
    whole, _ = resolve(impl, item(artifact, version=2, of=2))
    corrected = build_sparql_artifact("C2", target, QUERY.replace("< 18", "< 21"), "SYNTHESIZED_FROM_REQUIREMENT", [], NS, "R1")
    again, _ = resolve(impl, item(corrected, version=3, of=3))
    check("the whole sh:sparql constraint is one anchor, the same identity on a corrected query",
          len(whole) == 1 and whole[0]["kind"] == "SPARQL_CONSTRAINT" and whole[0]["shape"]["iri"] == NS + "R1-C2-sparql"
          and whole[0]["anchor_id"] == again[0]["anchor_id"])
    check("  ... and tokens are read on the corrected (final) query only",
          resolve(value, item(corrected)) == ([], 0))
    compiled = build_sparql_artifact("C3", target, f'SELECT $this WHERE {{ $this <{EX}age> ?v . FILTER(?v < "18"^^<{XSD}integer>) }}',
                                     "COMPILED_SPARQL", [], NS, "R1")
    anchors, _ = resolve(candidate("VALUE_ASSUMPTION", {"value": {"lexical_form": "18", "datatype": "INTEGER"},
                                                        "value_basis": "RESOLVED_GAP_VALUE", "source": "MODEL_INFERENCE"},
                                   cid="C3"), item(compiled))
    check("a compiled query's typed literal is a literal token", len(anchors) == 1 and anchors[0]["token"]["text"].startswith('"18"^^'))


def unicode_literal():
    query = f'SELECT $this WHERE {{ $this <{EX}code> ?v . FILTER(?v = "caf\u00e9" || ?v = "na\\u00EFve") }}'
    artifact = build_sparql_artifact("C1", {"kind": "CLASS", "iri": EX + "Book"}, query, "SYNTHESIZED_FROM_REQUIREMENT", [], NS, "R1")
    for text in ("caf\u00e9", "na\u00efve"):
        value = candidate("VALUE_ASSUMPTION", {"value": {"lexical_form": text, "datatype": "STRING"},
                                               "value_basis": "RESOLVED_GAP_VALUE", "source": "MODEL_INFERENCE"})
        check(f'review 4: a non-ASCII SPARQL string literal ({text}) anchors, written plainly or escaped',
              resolve(value, item(artifact))[1] == 1)


def interpretation():
    r4 = core(prop([step(EX + "contactPhone")], [{"component": "MIN_COUNT", "count": 1}], "$"))
    draft = item(r4, version="HITL_DRAFT", mode="HITL_DRAFT_FALLBACK")
    fallback = candidate("INTERPRETATION", {"reason": "DETERMINISTIC_FALLBACK", "source": "AUTOMATIC_FALLBACK",
                                            "property": term(EX + "contactPhone")})
    anchors, _ = resolve(fallback, draft)
    check("INTERPRETATION DETERMINISTIC_FALLBACK anchors the property shape R4 checks",
          len(anchors) == 1 and anchors[0]["kind"] == "SHAPE" and anchors[0]["shape"]["iri"] == NS + "R1-C1-prop")
    check("  ... and does not survive on a non-draft contribution", resolve(fallback, item(r4)) == ([], 0))
    expression = {"kind": "CARDINALITY", "min_count": 1, "path": {"steps": [step(EX + "contactPhone")]}}
    alternative = candidate("INTERPRETATION", {"reason": "AUTOMATIC_ALTERNATIVE", "source": "MODEL_INFERENCE",
                                               "alternative": {"alternative_id": "I1", "count": None,
                                                               "meaning_sha256": meaning_sha256(expression)}})
    grounding = {"semantic_constraint": {"expression": expression}}
    check("AUTOMATIC_ALTERNATIVE survives only while the final grounding is that meaning",
          resolve(alternative, item(r4), grounding=grounding)[0][0]["kind"] == "SHAPE"
          and resolve(alternative, item(r4), grounding={"semantic_constraint": {"expression": {**expression, "min_count": 2}}},
                      ) == ([], 0))
    linking = {"mentions": [{"mention_id": "C1.M2", "text": "emergency contact"}],
               "links": [{"mention_id": "C1.M2", "outcome": "linked", "uri": EX + "contactEmail"}],
               "decisions": [{"decided_by": {"method": "linker"}}]}
    unused = candidate("UNREPRESENTED_MENTION", {"mention": {"mention_id": "C1.M2", "text": "emergency contact"},
                                                 "reason": "LINKED_PROPERTY_UNUSED", "linked_term": term(EX + "contactEmail")})
    used = candidate("UNREPRESENTED_MENTION", {"mention": {"mention_id": "C1.M2", "text": "emergency contact"},
                                               "reason": "LINKED_PROPERTY_UNUSED", "linked_term": term(EX + "contactPhone")})
    used_linking = {**linking, "links": [{**linking["links"][0], "uri": EX + "contactPhone"}]}
    check("UNREPRESENTED_MENTION anchors the whole contribution while the linked term is absent, and is dropped once used",
          resolve(unused, item(r4), linking=linking, grounding={})[0][0]["shape"]["role"] == "ROOT"
          and resolve(used, item(r4), linking=used_linking, grounding={}) == ([], 0))


def bounds():
    many = core({"shape": "LOGICAL", "operator": "AND", "expression_path": "$", "operands": [
        prop([step(EX + "contactPhone")], [{"component": "MIN_COUNT", "count": n}], f"$.operands[{n}]") for n in range(9)]})
    anchors, total = resolve(term_mapping(EX + "contactPhone"), item(many))
    check("one issue in nine fragments: eight anchors in structural order, anchors_total nine",
          len(anchors) == 8 and total == 9 and anchors == sorted(anchors, key=anchor_order)
          and len({a["anchor_id"] for a in anchors}) == 8)


def main():
    core_anchors()
    paths_and_blanks()
    sparql()
    unicode_literal()
    interpretation()
    bounds()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
