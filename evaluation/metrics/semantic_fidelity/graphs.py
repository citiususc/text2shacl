"""RDF helpers shared by the semantic objects and the reference reader (evaluation-only)."""

from __future__ import annotations

import contextlib
import logging
import re
from typing import Iterable, List, Set

from rdflib import OWL, RDF, RDFS, SH, BNode, Graph, Literal, URIRef

from text2shacl.shacl.targets import TARGET_KIND_OF, TARGET_PREDICATES

TARGETS = frozenset(TARGET_PREDICATES.values())
SHACL_NS = str(SH)


def parse(graph_or_text) -> Graph:
    """A Graph from a Graph (copied) or Turtle text."""
    out = Graph()
    if isinstance(graph_or_text, Graph):
        out += graph_or_text
        for prefix, ns in graph_or_text.namespaces():
            out.bind(prefix, ns, override=False)
        return out
    return out.parse(data=graph_or_text, format="turtle")


def closure(graph: Graph, roots: Iterable) -> Set:
    """Every node reachable from ``roots`` along outgoing triples (lists included)."""
    seen, stack = set(), list(roots)
    while stack:
        node = stack.pop()
        if node in seen or isinstance(node, Literal):
            continue
        seen.add(node)
        stack.extend(o for o in graph.objects(node, None) if not isinstance(o, Literal))
    return seen


# What a shape's meaning reaches: other shapes, shape lists, value lists (their cells, not their members), paths and
# SPARQL constraint nodes. Never a value: sh:class, sh:hasValue, a target or rdf:type may name an IRI that is also a
# shape (dcat-16: sh:class dcat:CatalogRecord, the target shape's own IRI) without referring to it.
_SHAPE_EDGES = frozenset({SH.node, SH["not"], SH.property, SH.qualifiedValueShape, SH.sparql, SH.prefixes, SH.declare})
_SHAPE_LISTS = frozenset({SH["and"], SH["or"], SH.xone})
_VALUE_LISTS = frozenset({SH["in"], SH.ignoredProperties, SH.languageIn})
_PATH_EDGES = frozenset({SH.path})


def _cells(graph: Graph, head) -> List:
    cells, seen, cell = [], set(), head
    while isinstance(cell, (URIRef, BNode)) and cell != RDF.nil and cell not in seen:
        seen.add(cell)
        cells.append(cell)
        cell = graph.value(cell, RDF.rest)
    return cells


def shape_closure(graph: Graph, roots: Iterable) -> Set:
    """The nodes whose triples make up the meaning of ``roots``: the roots, the shapes they refer to (recursively),
    the cells of their lists, their path structures."""
    seen, stack = set(), [("shape", r) for r in roots]
    while stack:
        role, node = stack.pop()
        if isinstance(node, Literal) or (role, node) in seen:
            continue
        seen.add((role, node))
        if role == "path":  # a path node: every outgoing edge is path structure (inverse, alternative, sequence)
            if isinstance(node, URIRef) and node != RDF.nil and (node, RDF.first, None) not in graph:
                seen.discard((role, node))  # a predicate path: an IRI, nothing of it to copy
                continue
            stack += [("path", o) for o in graph.objects(node, None)]
            continue
        if role == "cells":
            continue
        for p, o in graph.predicate_objects(node):
            if p in _SHAPE_EDGES:
                stack.append(("shape", o))
            elif p in _PATH_EDGES:
                stack.append(("path", o))
            elif p in _SHAPE_LISTS:
                for cell in _cells(graph, o):
                    stack.append(("cells", cell))
                    stack += [("shape", m) for m in graph.objects(cell, RDF.first)]
            elif p in _VALUE_LISTS:
                stack += [("cells", cell) for cell in _cells(graph, o)]
    return {node for _, node in seen}


def isolate(graph: Graph, roots: Iterable) -> Graph:
    """The triples of the shapes reachable from ``roots`` only: a sibling shape that no root refers to never enters,
    and an IRI named as a value (``sh:class``) is never followed."""
    out = Graph()
    for prefix, ns in graph.namespaces():
        out.bind(prefix, ns, override=False)
    for node in shape_closure(graph, roots):
        for p, o in graph.predicate_objects(node):
            out.add((node, p, o))
    return out


CLASS_TYPES = (RDFS.Class, OWL.Class)


def implicit_class_target(graph: Graph, shape) -> bool:
    """A shape that is also a class targets its instances (SHACL 2.1.3.3)."""
    return isinstance(shape, URIRef) and any((shape, RDF.type, c) in graph for c in CLASS_TYPES)


def targets_of(graph: Graph, root) -> List[dict]:
    """The targets of ``root`` as TargetSpec dicts, sorted: the declared ones and an implicit class target."""
    found = [{"kind": TARGET_KIND_OF[p], "iri": str(o)} for p in TARGETS for o in graph.objects(root, p)
             if isinstance(o, URIRef)]
    if implicit_class_target(graph, root):
        found.append({"kind": "CLASS", "iri": str(root)})
    unique = {(t["kind"], t["iri"]): t for t in found}
    return sorted(unique.values(), key=lambda t: (t["kind"], t["iri"]))


def target_shapes(graph: Graph) -> List:
    """Shapes with an explicit target, sorted by IRI; with none, the node shapes no other shape refers to."""
    shapes = {s for p in TARGETS for s in graph.subjects(p, None)}
    shapes |= {s for s in set(graph.subjects(RDF.type, SH.NodeShape)) | set(graph.subjects(SH.property, None))
               if implicit_class_target(graph, s)}
    if not shapes:
        referred = set()
        for p in (SH.node, SH.property, SH["not"], SH.qualifiedValueShape):
            referred |= set(graph.objects(None, p))
        for p in (SH["and"], SH["or"], SH.xone):
            for head in graph.objects(None, p):
                referred |= set(list_items(graph, head) or [])
        shapes = {s for s in graph.subjects(RDF.type, SH.NodeShape) if s not in referred}
    return sorted(shapes, key=str)


def list_items(graph: Graph, head):
    """The members of a well-formed RDF list, or None when ``head`` is not one."""
    items, seen, cell = [], set(), head
    while cell != RDF.nil:
        if cell in seen or isinstance(cell, Literal):
            return None
        seen.add(cell)
        firsts, rests = list(graph.objects(cell, RDF.first)), list(graph.objects(cell, RDF.rest))
        if len(firsts) != 1 or len(rests) != 1:
            return None
        items.append(firsts[0])
        cell = rests[0]
    return items


def relabel_blank_nodes(graph: Graph, prefix: str) -> Graph:
    """The graph with its blank nodes renamed in a content-determined order (a production helper gives a SUBJECTS_OF
    focus a fresh ``BNode()``, whose label is random). Blank nodes with an identical context are interchangeable, so
    any order between them yields the same serialization."""
    blanks = {t for triple in graph for t in triple if isinstance(t, BNode)}
    if not blanks:
        return graph
    masked = sorted((" ".join("_:?" if isinstance(t, BNode) else t.n3() for t in triple), triple) for triple in graph)
    names = {}
    for _, triple in masked:
        for term in triple:
            if isinstance(term, BNode) and term not in names:
                names[term] = BNode(f"{prefix}b{len(names)}")
    out = Graph()
    for triple in graph:
        out.add(tuple(names.get(t, t) for t in triple))
    return out


def ntriples(graph: Graph) -> List[str]:
    return sorted(" ".join(term.n3() for term in triple) + " ." for triple in graph)


_CASE = re.compile(r"urn:text2shacl:case:case-\d+/")
_GENERIC = re.compile(r"urn:text2shacl:step19:generic/\d+/")
_BNODE_CASE = re.compile(r"_:(?:[a-z]\d+)?case\d+")  # a derived witness's relabelled blank nodes


def canonical(graph: Graph, focus) -> str:
    """A witness's content with its own naming removed: the focus, the case namespace and blank-node case prefixes."""
    lines = []
    for triple in graph:
        terms = []
        for term in triple:
            text = "<FOCUS>" if term == focus else term.n3()
            if not isinstance(term, Literal):  # node names only: a literal's lexical form is content, never renamed
                text = _BNODE_CASE.sub("_:", _GENERIC.sub("urn:text2shacl:step19:generic/W/",
                                                          _CASE.sub("urn:text2shacl:case:W/", text)))
            terms.append(text)
        lines.append(" ".join(terms))
    return "\n".join(sorted(lines))


@contextlib.contextmanager
def quiet_engine():
    """pySHACL logs a malformed shapes graph before raising; the evaluator reports it instead."""
    logger = logging.getLogger("pyshacl")
    level, propagate = logger.level, logger.propagate
    logger.setLevel(logging.CRITICAL + 1)
    logger.propagate = False
    try:
        yield
    finally:
        logger.setLevel(level)
        logger.propagate = propagate


def is_shape_node(graph: Graph, node) -> bool:
    return isinstance(node, (URIRef, BNode)) and any(True for _ in graph.predicate_objects(node))
