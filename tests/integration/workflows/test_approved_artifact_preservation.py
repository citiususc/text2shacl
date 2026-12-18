"""An approved artifact is never replaced by a fallback artifact.

Completion (``composition/review.py`` ``contributions``, ``system._undrafted``) drafts only the constraints that lack a usable
artifact. A constraint whose artifact in force its route approved keeps it, and the HITL draft fallback is not requested for
it. no heuristic made after approval re-judges it — the completion floor is the admission
of a draft, never a check on an approved artifact; before a floor failure set the approved artifact aside (the
historical chemrof-73/C12 loss). The completion floor (``semantic_completion.faithfulness_floor``) reads a SHACL list the same
whether its cells are IRIs or blank nodes (SHACL 1.0, "SHACL lists": a list node is an IRI or a blank node).

Scripted end to end (no provider): the Ontology Linker is the fake runner over the kits' links, every model role answers its
script, and the HITL draft fallback's model has no script, so a request for a draft is visible as a call.

    python tests/integration/workflows/test_approved_artifact_preservation.py
"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))

from rdflib import RDF, SH, XSD, BNode, Graph, Literal, URIRef  # noqa: E402

import tests.unit.generation.test_core_generator as cg  # noqa: E402
from tests.support.workflow import EX, PAGES, Run, ref  # noqa: E402

from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.understanding.grounding.registry_classification import classify  # noqa: E402
from text2shacl.understanding.grounding.semantic_completion import faithfulness_floor  # noqa: E402
from text2shacl.review.semantic_reviews import classify_reason  # noqa: E402

CHECKS = []
DRAFT_ROLE = system_module.HITL_DRAFT_ROLE


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def contribution(run, cid="C1"):
    return next(c for c in run.details["contributions"] if c["constraint_id"] == cid)


def fallback_outcomes(run):
    return [e["outcome"] for e in run.events("hitl_draft_fallback")]


def document(run):
    return Graph().parse(data=run.result.shape, format="turtle")


def pages_step(messages):
    return [{"property": ref(messages, PAGES), "inverse": False, "fact_ids": []}]


# -- A. an approved artifact is preserved ------------------------------------------------------------------------

def bounded_pages(messages):
    """Every Book has between 10 and 500 pages: a root AND, compiled to a Core sh:and list."""
    return {"status": "GROUNDED", "expression": {"kind": "LOGICAL", "operator": "AND", "operands": [
        {"kind": "COMPARISON", "path": pages_step(messages), "operator": ">=", "literal": {"text": "10", "datatype": "INTEGER"}},
        {"kind": "COMPARISON", "path": pages_step(messages), "operator": "<=", "literal": {"text": "500", "datatype": "INTEGER"}}]}}


BOUNDED = {"text": "Every Book must have between 10 and 500 pages.",
           "links": (("Book", "CLASS", EX + "Book", ["class"]), ("pages", "PROPERTY", PAGES, ["datatype_property"])),
           "ground": lambda cid: bounded_pages}


def approved_artifact_is_not_replaced_by_fallback():
    run = Run(BOUNDED)
    run.go()
    entry, item = run.entry("C1"), contribution(run)
    check("A: the normal path approves the Core artifact (VALID, COMPILED_CORE, CORE)",
          entry["approved"] and entry["validation_status"] == "VALID"
          and (entry["generation_mode"], entry["implementation"]) == ("COMPILED_CORE", "CORE"))
    check("A: the approved artifact stays the constraint's contribution: the artifact in force, its route unchanged",
          item["included"] and item["generation_mode"] == "COMPILED_CORE"
          and (item["selected_version"] or {}).get("version") == "IN_FORCE")
    check("A: the HITL draft fallback is not requested for it: no draft, no draft model call, the node not applicable",
          not run.state.get("hitl_drafts") and run.calls(DRAFT_ROLE) == 0 and fallback_outcomes(run) == ["not_applicable"])
    check("A: completion finds nothing to draft", system_module._undrafted({**run.state, "hitl_drafts": []}) == [])
    check("A: no review reason says the constraint has no artifact",
          not any(r["code"] == "no_artifact" for r in item["review_reasons"]))

    # The orchestration guard on its own: a selection that loses an approved artifact without recording a later
    # check that invalidated it never hands the constraint to the fallback.
    original = system_module.contributions

    def silently_lost(state, *args, **kwargs):
        items = original(state, *args, **kwargs)
        return [{**i, "status": "FAILED", "artifact": None, "review_reasons": []} if i["constraint_id"] == "C1" else i
                for i in items]
    system_module.contributions = silently_lost
    try:
        needed = system_module._undrafted({**run.state, "hitl_drafts": []})
    finally:
        system_module.contributions = original
    check("A: an approved artifact lost without an explicit invalidation is never drafted over", needed == [])


# -- A'. a later check may set an approved artifact aside, and says so ------------------------------------------

def optional_pages(messages):
    """Each Book may have pages: "at least zero", which tests nothing."""
    return {"status": "GROUNDED", "expression": {"kind": "CARDINALITY", "path": pages_step(messages), "min_count": 0}}


OPTIONAL = {"text": "Each Book may have pages.",
            "links": (("Book", "CLASS", EX + "Book", ["class"]), ("pages", "PROPERTY", PAGES, ["datatype_property"])),
            "ground": lambda cid: optional_pages}


class vacuous_meaning_reaches_planning:
    """Test seam: the Semantic Grounder no longer emits a lone min_count 0 (it is NO_CONSTRAINT), so a vacuous
    approved artifact cannot come from it any more. The completion floor's invalidation of an approved artifact still
    guards every other route; to keep exercising it end to end, this seam hands planning the meaning a earlier
    Grounder decided for "Each Book may have pages." (CARDINALITY min_count 0 alone) in place of the NO_CONSTRAINT
    grounding."""

    def __enter__(self):
        agent = system_module.SemanticGrounderAgent
        self.original = original = agent.__call__

        def call(agent_self, state):
            result = original(agent_self, state)
            for grounding in result.get("semantic_groundings") or []:
                if grounding["status"] == "NO_CONSTRAINT":
                    grounding_input = result["constraint_grounding_inputs"][0]
                    target = grounding_input["target_selection"]["selection"]["target"]
                    link = next(l for l in grounding_input["links"] if l["uri"] == PAGES)
                    expression = {"kind": "CARDINALITY", "path": {"steps": [{
                        "property_iri": PAGES, "inverse": False, "mention_id": link["mention_id"],
                        "supporting_fact_ids": []}]}, "min_count": 0, "mention_ids": [], "supporting_fact_ids": []}
                    focus = {"entity_iri": target["uri"], "mention_id": "C1.M1", "supporting_fact_ids": [],
                             "target_kind": target["kind"], "origin": "EXPLICIT_MENTION"}
                    meaning = {"constraint_id": grounding["constraint_id"], "focus": focus, "expression": expression,
                               "provenance": {"entity_iris": sorted({target["uri"], PAGES}),
                                              "mention_ids": ["C1.M1", link["mention_id"]], "fact_ids": []}}
                    grounding.update(status="GROUNDED", semantic_constraint=meaning, reason=None,
                                     registry_classification=classify(meaning, agent_self.registry))
            return result
        agent.__call__ = call

    def __exit__(self, *exc):
        system_module.SemanticGrounderAgent.__call__ = self.original


def optional_is_no_constraint():
    run = Run(OPTIONAL)
    run.go()
    entry = run.entry("C1")
    check("A': with the real Grounder, the lone min_count 0 is NO_CONSTRAINT: no artifact, no draft, no "
          "failure",
          entry["status"] == "NO_CONSTRAINT" and not run.state.get("hitl_drafts") and run.calls(DRAFT_ROLE) == 0
          and run.details["completion"]["coverage"]["C1"]["status"] == "NO_CONSTRAINT")


def invalidated_approved_artifact_is_replaced_explicitly():
    """The vacuous approved artifact stays the contribution (was: set aside by the completion floor)."""
    run = Run(OPTIONAL)
    with vacuous_meaning_reaches_planning():
        run.go()
    entry, item = run.entry("C1"), contribution(run)
    drafts = run.state.get("hitl_drafts") or []
    check("A': the vacuous artifact (sh:minCount 0 alone) is approved by the normal path",
          entry["approved"] and entry["generation_mode"] == "COMPILED_CORE")
    check("A': no draft replaces it (no R3 call, no record)", drafts == [] and run.calls(DRAFT_ROLE) == 0)
    check("A': the approved artifact stays the contribution — no later heuristic sets it aside",
          item["included"] and item["generation_mode"] == "COMPILED_CORE"
          and item["selected_version"]["version"] == "IN_FORCE"
          and not any((r["stage"], r["code"]) == ("COMPLETION", "approved_artifact_invalidated")
                      for r in item["review_reasons"])
          and not any(r["code"] == "no_artifact" for r in item["review_reasons"]))
    check("A': the invalidation reason (still used for an IRI-unsafe approved record) is a classified review reason",
          classify_reason("COMPLETION", "approved_artifact_invalidated") is not None)


# -- B. SHACL logical lists: the representation of a cell decides nothing ---------------------------------------

S = "http://example.org/shapes/"


def logical_shape(operator, components, cells, focus=(SH.targetClass, URIRef(EX + "Book"))):
    """A root NodeShape whose sh:<operator> list holds one property shape per component; list cells named or blank."""
    graph, root = Graph(), URIRef(S + "root")
    graph.add((root, RDF.type, SH.NodeShape))
    graph.add((root, *focus))
    members = []
    for i, (predicate, value) in enumerate(components):
        member = URIRef(f"{S}root-o{i}")
        graph.add((member, RDF.type, SH.PropertyShape))
        graph.add((member, SH.path, URIRef(EX + "pages")))
        graph.add((member, predicate, value))
        members.append(member)
    nodes = [URIRef(f"{S}root-{operator}-{i}") if cells == "named" else BNode() for i in range(len(members))]
    for i, (node, member) in enumerate(zip(nodes, members)):
        graph.add((node, RDF.first, member))
        graph.add((node, RDF.rest, nodes[i + 1] if i + 1 < len(nodes) else RDF.nil))
    graph.add((root, SH[operator], nodes[0]))
    return {"graph": graph, "root_shape_iri": str(root)}


def logical_list_faithfulness():
    bounds = [(SH.minInclusive, Literal(10)), (SH.maxInclusive, Literal(500))]
    for operator in ("and", "or", "xone"):
        named, blank = (faithfulness_floor(logical_shape(operator, bounds, cells)) for cells in ("named", "blank"))
        check(f"B: a rooted sh:{operator} of real bounds passes the floor with named and with blank list cells",
              named and blank)
        vacuous = [faithfulness_floor(logical_shape(operator, [(SH.minCount, Literal(0))], cells)) for cells in ("named", "blank")]
        check(f"B: a sh:{operator} of a lone sh:minCount 0 fails the floor either way", vacuous == [False, False])
    entailed = []
    for cells in ("named", "blank"):
        graph, root = Graph(), URIRef(S + "root")
        child, prop = URIRef(S + "root-o0"), URIRef(S + "root-o0-prop")
        head = URIRef(S + "root-and-0") if cells == "named" else BNode()
        graph.add((root, SH.targetSubjectsOf, URIRef(EX + "pages")))
        graph.add((root, SH["and"], head)); graph.add((head, RDF.first, child)); graph.add((head, RDF.rest, RDF.nil))
        graph.add((child, SH.property, prop)); graph.add((prop, SH.path, URIRef(EX + "pages")))
        graph.add((prop, SH.minCount, Literal(1)))
        entailed.append(faithfulness_floor({"graph": graph, "root_shape_iri": str(root)}))
    check("B: a root AND whose only test is the existence its target entails fails the floor either way",
          entailed == [False, False])
    for operator, predicate in (("AND", SH["and"]), ("OR", SH["or"]), ("XOR", SH.xone)):
        artifact = cg.artifact(cg.logical(operator, cg.compare(cg.path("pages"), ">=", cg.lit("10")),
                                          cg.compare(cg.path("pages"), "<=", cg.lit("500"))))
        head = artifact["graph"].value(URIRef(artifact["root_shape_iri"]), predicate)
        check(f"B: the Core generator's {predicate.n3()} artifact (list cells named by plan position) passes the floor",
              isinstance(head, URIRef) and faithfulness_floor(artifact))


# -- C. dbpedia-6: "A film's rating must be an integer between 1 and 5." --------------------------------------

DBO = "http://dbpedia.org/ontology/"
# The case's ontology, as the benchmark gives it (three triples).
FILM_ONTOLOGY = (f"<{DBO}Film> <{RDF.type}> <http://www.w3.org/2000/01/rdf-schema#Class> .\n"
                 f'<{DBO}Film> <http://www.w3.org/2000/01/rdf-schema#label> "movie" .\n'
                 f"<{DBO}rating> <{RDF.type}> <{RDF.Property}> .\n")


def film_rating(messages):
    """The meaning the Semantic Grounder decided in the persisted run (its reply, with this run's refs) — without the
    min_count 1 that reply added: refuses that existence presupposition ("must be an integer" requires no
    value), so the faithful reply is the datatype and the range only."""
    def rating():
        return [{"property": ref(messages, DBO + "rating"), "inverse": False, "fact_ids": []}]
    return {"status": "GROUNDED", "expression": {"kind": "LOGICAL", "operator": "AND", "operands": [
        {"kind": "VALUE_TYPE", "path": rating(), "datatype": "INTEGER"},
        {"kind": "COMPARISON", "path": rating(), "operator": ">=", "literal": {"text": "1", "datatype": "INTEGER"}},
        {"kind": "COMPARISON", "path": rating(), "operator": "<=", "literal": {"text": "5", "datatype": "INTEGER"}}]}}


FILM = {"text": "A film's rating must be an integer between 1 and 5.",
        "links": (("film", "CLASS", DBO + "Film", ["class"]), ("rating", "PROPERTY", DBO + "rating", ["rdf_property"])),
        "ground": lambda cid: film_rating}


def film_rating_stays_compiled_core():
    run = Run(FILM, ontology=FILM_ONTOLOGY, options={"generation": {"shape_namespace": DBO + "shapes/"}})
    run.go()
    entry, item, graph = run.entry("C1"), contribution(run), document(run)
    # the delivered document names the root by its public IRI (the composition's iri_map).
    # (uncomposed without a composer model: the root is its own)
    root = URIRef((run.details["document_composition"].get("iri_map") or {}).get(item["root_shape_iri"] or "",
                                                                                item["root_shape_iri"] or ""))
    rating = URIRef(DBO + "rating")
    shapes = set(graph.subjects(SH.path, rating))

    def values(predicate):
        return {o for s in shapes for o in graph.objects(s, predicate)}
    check("C: GROUNDED -> PLAN:CORE -> COMPILED_CORE -> VALID -> approved",
          entry["approved"] and entry["validation_status"] == "VALID"
          and (entry["generation_mode"], entry["implementation"]) == ("COMPILED_CORE", "CORE"))
    check("C: the final contribution is the approved COMPILED_CORE artifact, included",
          item["included"] and item["generation_mode"] == "COMPILED_CORE"
          and (item["selected_version"] or {}).get("version") == "IN_FORCE")
    check("C: no best-effort draft: none recorded, no draft model call",
          not run.state.get("hitl_drafts") and run.calls(DRAFT_ROLE) == 0 and fallback_outcomes(run) == ["not_applicable"])
    check("C: no sh:sparql in the final document", not any(graph.triples((None, SH.sparql, None))))
    check("C: target dbo:Film", set(graph.objects(root, SH.targetClass)) == {URIRef(DBO + "Film")})
    check("C: every constrained path is dbo:rating", bool(shapes) and set(graph.objects(None, SH.path)) == {rating})
    check("C: datatype xsd:integer, minInclusive 1, maxInclusive 5",
          values(SH.datatype) == {XSD.integer} and values(SH.minInclusive) == {Literal(1, datatype=XSD.integer)}
          and values(SH.maxInclusive) == {Literal(5, datatype=XSD.integer)})


def main():
    approved_artifact_is_not_replaced_by_fallback()
    optional_is_no_constraint()
    invalidated_approved_artifact_is_replaced_explicitly()
    logical_list_faithfulness()
    film_rating_stays_compiled_core()
    failed = len(CHECKS) - sum(CHECKS)
    print(f"{len(CHECKS)} checks, {'all passed' if not failed else f'{failed} FAILED'}")
    assert not failed


if __name__ == "__main__":
    main()
