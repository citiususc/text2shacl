"""The upstream records of one constraint, as the pipeline writes them, for the component suites: its Ontology
Linker result, its target selection, the run's configured terms, its Initial Context and its grounding input.

    records = upstream(text, [("Book", "CLASS", BOOK, ["class"]), ("author", "PROPERTY", AUTHOR, [...])],
                       graph=GRAPH, request=request)
    state.update(records)       # ontology_linking_results, ontology_target_selections, ontology_contexts,
                                # constraint_grounding_inputs (one record each)
    explicit_focus(records)     # the SemanticFocus a decided meaning must carry (the selection's target)

The linking result is a contract-valid fake (each term a mention of ``text``, linked to its URI or ``no_link``
without one); the target selection is the real ``select_target`` (its model answering ``selector_reply``, or the
request's configured target); Initial Context is the real agent; the grounding input is built by the core.
"""

from __future__ import annotations

from text2shacl.understanding.context.node import OntologyContextAgent
from text2shacl.understanding.configured_terms import (
    configured_target_kind,
    configured_terms,
)
from text2shacl.ontology import ontology_entities
from text2shacl.understanding.grounding.grounding_input import build_constraint_grounding_input
from text2shacl.understanding.target_selection.result import constraint_target_selection
from text2shacl.understanding.target_selection.selector import select_target
from tests.support.target_selection import Model, linking, pick, term

RUN_ID = "run-1"


def constraint(text, cid="C1", operator=None):
    return {"constraint_id": cid, "source_requirement": text, "text": text, "logical_operator": operator}


def upstream(text, terms, *, graph, request, cid="C1", selector_reply="T1", run_id=RUN_ID, operator=None):
    """The four upstream records of constraint ``cid`` (see the module docstring). ``terms``: (surface, expected
    kind, URI or None, entity types[, occurrence]) in any order; each surface must occur in ``text``."""
    result = linking(text, *[term(*t) for t in terms], cid=cid)
    configured = list(configured_terms(request, run_id))
    kind = configured_target_kind(request)
    if kind is not None:
        selected = select_target(result, scope_text=text, model=None, configured_terms=configured,
                                 configured_target_kind=kind)
    else:
        selected = select_target(result, scope_text=text,
                                 model=Model(pick(selector_reply) if isinstance(selector_reply, str)
                                             else selector_reply))
    selection = constraint_target_selection(cid, selected)
    view = {"constraints": [constraint(text, cid, operator)], "ontology_linking_results": [result],
            "ontology_target_selections": [selection], "ontology_graph": graph,
            "ontology_terms": ontology_entities(graph)}
    context = OntologyContextAgent(configured)(view)["ontology_contexts"][0]
    grounding_input = build_constraint_grounding_input(constraint=constraint(text, cid, operator),
                                                       linking_result=result, target_selection=selection,
                                                       configured_terms=configured)
    return {"ontology_linking_results": [result], "ontology_target_selections": [selection],
            "ontology_contexts": [context], "constraint_grounding_inputs": [grounding_input]}


def explicit_focus(records):
    """The SemanticFocus the selection decides: its target, kind, origin and (for a linked target) mention."""
    selection = records["ontology_target_selections"][0]["selection"]
    target = selection["target"]
    if selection["source"] == "configured":
        return {"entity_iri": target["uri"], "mention_id": None, "supporting_fact_ids": [],
                "target_kind": target["kind"], "origin": "CONFIGURED"}
    links = {link["link_id"]: link for link in records["ontology_linking_results"][0]["links"]}
    return {"entity_iri": target["uri"], "mention_id": links[selection["link_ids"][0]]["mention_id"],
            "supporting_fact_ids": [], "target_kind": target["kind"], "origin": "EXPLICIT_MENTION"}
