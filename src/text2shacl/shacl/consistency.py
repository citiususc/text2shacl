"""Pure, conservative contradiction detection for conjunctive property shapes."""

from __future__ import annotations

from typing import Iterable, List, Optional

from rdflib import RDF, XSD, BNode, Graph, Literal, URIRef
from rdflib.collection import Collection
from rdflib.namespace import SH

RULES = ("MIN_COUNT_ABOVE_MAX_COUNT", "HAS_VALUE_NOT_IN", "HAS_VALUE_NODE_KIND", "HAS_VALUE_DATATYPE",
         "DATATYPES_DISJOINT_WITH_REQUIRED_VALUE")
# sh:nodeKind value -> the term kinds it admits.
_NODE_KINDS = {SH.IRI: {"IRI"}, SH.Literal: {"LITERAL"}, SH.BlankNode: {"BLANK"},
               SH.BlankNodeOrIRI: {"BLANK", "IRI"}, SH.BlankNodeOrLiteral: {"BLANK", "LITERAL"},
               SH.IRIOrLiteral: {"IRI", "LITERAL"}}


def _active(graph: Graph, shape) -> bool:
    """A shape that reports violations: not deactivated, severity sh:Violation (the default)."""
    deactivated = graph.value(shape, SH.deactivated)
    if isinstance(deactivated, Literal) and deactivated.toPython() is True:
        return False
    severity = graph.value(shape, SH.severity)
    return severity is None or severity == SH.Violation


def _integers(graph: Graph, shapes, predicate) -> List[int]:
    values = []
    for shape in shapes:
        for value in graph.objects(shape, predicate):
            if isinstance(value, Literal) and isinstance(value.toPython(), int) and not isinstance(value.toPython(),
                                                                                                  bool):
                values.append(value.toPython())
    return values


def _kind(term) -> Optional[str]:
    if isinstance(term, URIRef):
        return "IRI"
    if isinstance(term, Literal):
        return "LITERAL"
    return None  # a blank node as a required value: no claim


def _literal_datatype(term: Literal) -> URIRef:
    if term.datatype is not None:
        return term.datatype
    return RDF.langString if term.language else XSD.string


def _list_members(graph: Graph, head) -> Optional[set]:
    """The members of a well-formed RDF list, else None (no claim on a broken list)."""
    if head == RDF.nil:
        return set()
    if not isinstance(head, BNode):
        return None
    try:
        return set(Collection(graph, head))
    except Exception:
        return None


def contradictions(graph: Graph, shapes: Iterable) -> List[dict]:
    """The rules ``shapes`` (property shapes on one path of one target, all
    applying to the same value nodes) provably violate together."""
    shapes = [s for s in shapes if _active(graph, s)]
    found = []
    required = sorted({v for s in shapes for v in graph.objects(s, SH.hasValue)}, key=lambda t: t.n3())
    minimum = max(_integers(graph, shapes, SH.minCount) + [len(required)] + [0])
    maxima = _integers(graph, shapes, SH.maxCount)
    if maxima and minimum > min(maxima):
        found.append({"rule": "MIN_COUNT_ABOVE_MAX_COUNT",
                      "detail": f"at least {minimum} value(s) required, at most {min(maxima)} allowed"})
    for value in required:
        for shape in shapes:
            for head in graph.objects(shape, SH["in"]):
                members = _list_members(graph, head)
                if members is not None and value not in members:
                    found.append({"rule": "HAS_VALUE_NOT_IN",
                                  "detail": f"{value.n3()} is required but not in an sh:in list"})
        kind = _kind(value)
        for shape in shapes:
            for node_kind in graph.objects(shape, SH.nodeKind):
                admitted = _NODE_KINDS.get(node_kind)
                if kind is not None and admitted is not None and kind not in admitted:
                    found.append({"rule": "HAS_VALUE_NODE_KIND",
                                  "detail": f"{value.n3()} is required but sh:nodeKind {node_kind.n3()} excludes it"})
            for datatype in graph.objects(shape, SH.datatype):
                if not isinstance(datatype, URIRef) or kind is None:
                    continue
                if kind == "IRI" or _literal_datatype(value) != datatype:
                    found.append({"rule": "HAS_VALUE_DATATYPE",
                                  "detail": f"{value.n3()} is required but every value must have datatype "
                                            f"{datatype.n3()}"})
    datatypes = sorted({d for s in shapes for d in graph.objects(s, SH.datatype) if isinstance(d, URIRef)})
    if len(datatypes) > 1 and minimum >= 1:
        found.append({"rule": "DATATYPES_DISJOINT_WITH_REQUIRED_VALUE",
                      "detail": f"a value is required and every value must have each of "
                                f"{', '.join(d.n3() for d in datatypes)}"})
    unique, seen = [], set()
    for item in found:
        key = (item["rule"], item["detail"])
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


