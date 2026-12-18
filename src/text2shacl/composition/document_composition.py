"""The pipeline's side of the final document composition.

The Integrator, the Serializer and the final document validation keep working on Text2SHACL's internal document: one root
shape per constraint, every generated IRI owned once. The delivered ``shapes.ttl`` is that document as the
LLM Document Composer (``composition/agents/document_composer.py``) organized it. Every step of its acceptance is deterministic:

* ``text2shacl.shacl.composition`` validates and applies the plan;
* ``text2shacl.shacl.semantic_equivalence`` verifies the result;
* ``rendered`` checks that the rendered Turtle parses back to exactly the accepted composition.

Each contribution stays traceable through ``Composition.graphs``, ``iri_map`` and the report. Partitions, blocks and
the record are in ``text2shacl.shacl.document_blocks``.
"""

from __future__ import annotations

from typing import List, Mapping, Sequence

from rdflib import Graph
from rdflib.compare import isomorphic

from text2shacl.composition.integrator import owned_iris
from text2shacl.shacl.annotation import annotated_turtle
from text2shacl.shacl.composition import Composition, Contribution
from text2shacl.shacl.profiles import run_profiles
from text2shacl.shacl.document_blocks import (
    COMPOSED,
    DEFERRED,
    FALLBACK,
    NOT_APPLIED,
    composed_blocks,
    composition_record,
    partition,
)


def contributions_of(items: Sequence[dict], graphs: Mapping[str, Graph]) -> List[Contribution]:
    """The included items, in their order, as the composer's contributions: their standardized graphs, roots, owned IRIs
    and partitions."""
    return [Contribution(key=item["constraint_id"], graph=graphs[item["constraint_id"]],
                         root=item["artifact"]["root_shape_iri"], owned=frozenset(owned_iris(item["artifact"])),
                         partition=partition(item))
            for item in items]


def internal_turtle(graphs: Mapping[str, Graph], prefixes: Mapping[str, str]) -> str:
    """Text2SHACL's internal document as the composer reads it: the union of the contributions, plain Turtle."""
    union = Graph()
    for graph in graphs.values():
        union += graph
    return annotated_turtle([([], union)], [], prefixes)


def profiles_acceptance(internal: Graph, profiles):
    """The run's configured SHACL-for-SHACL profiles as part of a composition's acceptance: a composition is refused
    when it has more profile violations than the internal document it organizes (an accepted READY document has none).
    None without profiles. The internal graph is checked once, at the first composition offered."""
    if not profiles:
        return None
    reference = []

    def accept(composition: Composition) -> List[dict]:
        if not reference:
            reference.append(len([r for r in run_profiles(internal, profiles) if r["severity"] == "Violation"]))
        found = [r for r in run_profiles(composition.graph, profiles) if r["severity"] == "Violation"]
        if len(found) <= reference[0]:
            return []
        return [{"code": "profile_violation", "where": r.get("source_shape") or r["profile_id"],
                 "message": f"the composed document violates the configured SHACL-for-SHACL profile {r['profile_id']}"
                            f" at {r.get('focus_node')}: {r.get('message') or r.get('component')}"} for r in found]
    return accept


def rendered(composition: Composition, items: Sequence[dict], head: List[str], prefixes: Mapping[str, str]) -> str:
    """The composed document, one annotated block per public NodeShape, in the plan's sections and order. It must
    parse back to exactly the accepted composition (raises ValueError otherwise)."""
    text = annotated_turtle(composed_blocks(composition, items), head, prefixes)
    if not isomorphic(Graph().parse(data=text, format="turtle"), composition.graph):
        raise ValueError("the rendered document is not the accepted composition")
    return text


__all__ = ["COMPOSED", "NOT_APPLIED", "DEFERRED", "FALLBACK", "partition", "contributions_of", "internal_turtle",
           "profiles_acceptance", "rendered", "composed_blocks", "composition_record"]
