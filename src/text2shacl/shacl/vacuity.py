"""Existence requirements a shape's own targets make vacuous (see the
target-selection design). Deterministic, structural, no model.

``sh:targetSubjectsOf P`` selects exactly the nodes that already have a value of ``P``. A shape whose every target
is ``sh:targetSubjectsOf P``, and which requires at least one value of exactly ``P`` for its focus nodes, can never
report a node missing ``P``: the requirement is satisfied by construction. ``sh:targetObjectsOf P`` with
``[sh:inversePath P]`` is the mirror case.

Rules:
- **Same focus nodes only.** The requirement must apply to the shape's own focus nodes: an ``sh:property`` of the
  shape, a member of a top-level ``sh:and`` list, or a shape reached by ``sh:node``. All of these are conjunctive and
  hold for the same focus nodes.
- **Not vacuous.** A requirement under ``sh:or`` / ``sh:xone`` / ``sh:not``, a qualified count (its values must also
  conform), another path, or a shape with any other target (``sh:targetClass``, ``sh:targetNode``, a different
  property) is never reported.
- **Detection, not prohibition.** ``sh:targetSubjectsOf`` is legitimate for value constraints (a pattern, a datatype,
  a ``maxCount``); only the existence part is vacuous.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import SH

_OTHER_TARGETS = (SH.targetClass, SH.targetNode)


def _targets(graph: Graph, shape) -> Optional[Tuple[str, URIRef]]:
    """("subjects" | "objects", P) when every target of ``shape`` selects by the same property P that way."""
    if any(True for p in _OTHER_TARGETS for _ in graph.objects(shape, p)):
        return None
    subjects = set(graph.objects(shape, SH.targetSubjectsOf))
    objects = set(graph.objects(shape, SH.targetObjectsOf))
    if len(subjects) == 1 and not objects:
        prop = next(iter(subjects))
        return ("subjects", prop) if isinstance(prop, URIRef) else None
    if len(objects) == 1 and not subjects:
        prop = next(iter(objects))
        return ("objects", prop) if isinstance(prop, URIRef) else None
    return None


def _list(graph: Graph, head) -> list:
    try:
        return list(graph.items(head))
    except Exception:  # noqa: BLE001 - not a well-formed list: nothing conjunctive to read
        return []


def _same_focus(graph: Graph, shape) -> List:
    """The shapes whose constraints apply to ``shape``'s own focus nodes: itself, sh:and members, sh:node shapes
    (recursively); never a disjunction, a negation or a qualified shape."""
    out, pending, seen = [], [shape], set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        out.append(node)
        for head in graph.objects(node, SH["and"]):
            pending.extend(_list(graph, head))
        pending.extend(graph.objects(node, SH.node))
    return out


def _min_count(graph: Graph, node) -> int:
    values = [int(o) for o in graph.objects(node, SH.minCount) if isinstance(o, Literal) and str(o).isdigit()]
    return max(values) if values else 0


def _path_is(graph: Graph, node, mode: str, prop: URIRef) -> bool:
    path = graph.value(node, SH.path)
    if mode == "subjects":
        return path == prop
    return isinstance(path, BNode) and graph.value(path, SH.inversePath) == prop


def vacuous_existence(graph: Graph) -> List[Dict[str, str]]:
    """Every existence requirement made vacuous by its shape's own targets: [{shape, property, target, min_count}], in
    a deterministic order (empty when there is none)."""
    findings = []
    for shape in sorted(set(graph.subjects(SH.targetSubjectsOf, None)) | set(graph.subjects(SH.targetObjectsOf, None)),
                        key=lambda n: n.n3()):
        selected = _targets(graph, shape)
        if selected is None:
            continue
        mode, prop = selected
        for owner in _same_focus(graph, shape):
            for member in [owner, *graph.objects(owner, SH.property)]:
                if member == shape and graph.value(member, SH.path) is None:
                    continue
                if _path_is(graph, member, mode, prop) and _min_count(graph, member) >= 1:
                    findings.append({"shape": shape.n3(), "property": str(prop),
                                     "target": "targetSubjectsOf" if mode == "subjects" else "targetObjectsOf",
                                     "min_count": str(_min_count(graph, member))})
    unique = {tuple(sorted(f.items())) for f in findings}
    return [dict(f) for f in sorted(unique)]


__all__ = ["vacuous_existence"]
