"""A small ontology's whole vocabulary in Initial Context: evidence to ground on, reached by no source.

No model, no network. The ontology is a generic one with no rdfs:domain / rdfs:range.

    python tests/unit/understanding/test_ontology_context_vocabulary.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from rdflib import URIRef  # noqa: E402

import tests.unit.understanding.test_initial_context_agent as base  # noqa: E402
from text2shacl.understanding.context.node import OntologyContextAgent  # noqa: E402
from text2shacl.ontology import ontology_entities, parse_ontology_graph  # noqa: E402

CHECKS = []
NS = "http://example.org/t#"
SMALL = """@prefix t: <http://example.org/t#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
t:Mixture a owl:Class ; rdfs:label "Mixture" .
t:Part a owl:Class ; rdfs:label "Part" .
t:id a owl:DatatypeProperty ; rdfs:label "id" .
t:kind a owl:DatatypeProperty ; rdfs:label "kind" .
t:weight a owl:DatatypeProperty ; rdfs:label "weight" .
"""


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def context(mentions, cid, graph, terms, agent=None):
    view = base.view(cid, mentions, graph)
    if terms is not None:
        view["ontology_terms"] = terms
    return (agent or OntologyContextAgent())(view)["ontology_contexts"][0]


def main():
    graph = parse_ontology_graph(SMALL, "ontology.ttl")
    check("the small ontology declares no rdfs:domain / rdfs:range at all",
          not list(graph.subject_objects(URIRef("http://www.w3.org/2000/01/rdf-schema#domain"))))
    terms = ontology_entities(graph)
    first = context([("C1.M1", "mixture", NS + "Mixture")], "C1", graph, terms)
    second = context([], "C2", graph, terms)
    names = lambda ctx: {e["iri"] for e in ctx["entities"]}  # noqa: E731
    everything = {NS + n for n in ("Mixture", "Part", "id", "kind", "weight")}
    check("a small ontology: every class and property is in each constraint's context",
          names(first) == everything and names(second) == everything)
    check("a constraint with no linked mention is NO_ANCHORS but not empty: it has vocabulary to ground on",
          second["status"] == "NO_ANCHORS" and second["anchor_mentions"] == [] and second["facts"] == [])
    check("the vocabulary is appended after the retrieved entities, beyond the hops, reached by no source — no "
          "pseudo-mention (no .V)",
          first["entities"][0]["iri"] == NS + "Mixture" and first["entities"][0]["distance"] == 0
          and all(e["distance"] == 3 and e["anchor_sources"] == [] for e in first["entities"][1:])
          and ".V" not in str(first) and all("anchor_mention_ids" not in e for e in first["entities"]))
    plain = context([], "C2", graph, terms, OntologyContextAgent(max_entities=3))
    check("an ontology larger than the entity budget is not padded (retrieval around anchors only)",
          plain["entities"] == [] and plain["status"] == "NO_ANCHORS")
    check("no term catalog in the view: no vocabulary", context([], "C2", graph, None)["entities"] == [])
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
