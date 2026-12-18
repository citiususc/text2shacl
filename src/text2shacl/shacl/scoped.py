"""Deterministic target selectors and canonical SHACL property paths."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

from rdflib import RDF, SH, BNode, Graph, Literal, URIRef
from rdflib.collection import Collection
from rdflib.compare import to_canonical_graph

from text2shacl.shacl.targets import TARGET_DECLARATIONS, TARGET_KIND_OF

Selector = Tuple[str, str]
CanonicalPath = tuple


# -- identities ------------------------------------------------------------------------------------------------

def _closure(graph: Graph, node) -> Graph:
    """``node``'s outgoing triples and those of every blank node it reaches."""
    found, stack, seen = Graph(), [node], set()
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        for p, o in graph.predicate_objects(current):
            found.add((current, p, o))
            if isinstance(o, BNode):
                stack.append(o)
    return found


def _digest(lines: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(lines)).encode("utf-8")).hexdigest()


def node_id(graph: Graph, node) -> str:
    """A stable identity for provenance: an IRI as itself, a blank node as a
    digest of its canonical closure (never its runtime label)."""
    if isinstance(node, URIRef):
        return str(node)
    if isinstance(node, Literal):
        return node.n3()
    canonical = to_canonical_graph(_closure(graph, node))
    return "_:" + _digest(" ".join(t.n3() for t in triple) for triple in canonical)[:16]


def target_selectors(graph: Graph, root) -> FrozenSet[Selector]:
    """The normalized set of target selectors ``root`` declares: (kind, IRI), or
    ("TARGET", digest) for a SHACL-AF ``sh:target``."""
    selectors = set()
    for predicate in TARGET_DECLARATIONS:
        for value in graph.objects(root, predicate):
            kind = TARGET_KIND_OF.get(predicate, "TARGET")
            selectors.add((kind, node_id(graph, value)))
    return frozenset(selectors)


def render_selectors(selectors: Iterable[Selector]) -> List[str]:
    return sorted(f"{kind} <{value}>" for kind, value in selectors)


def shape_roots(graph: Graph) -> List:
    """Every node declaring at least one target, in a deterministic order."""
    roots = {s for predicate in TARGET_DECLARATIONS for s in graph.subjects(predicate, None)}
    return sorted(roots, key=lambda r: node_id(graph, r))


# -- canonical property paths ----------------------------------------------------------------------------------

def canonical_path(graph: Graph, node, _seen: Optional[Set] = None) -> CanonicalPath:
    """A SHACL property path as a structure: ("iri", IRI), ("inverse", p),
    ("sequence", (p, ...)), ("alternative", (p, ...)), ("zeroOrMore", p),
    ("oneOrMore", p), ("zeroOrOne", p); anything else ("opaque", digest).
    Equal structures are the same path, whatever their blank nodes."""
    if isinstance(node, URIRef):
        return ("iri", str(node))
    if not isinstance(node, BNode):
        return ("opaque", str(node))
    seen = set(_seen or ())
    if node in seen:
        return ("opaque", "cycle")
    seen.add(node)
    if (node, RDF.first, None) in graph:
        return ("sequence", tuple(canonical_path(graph, m, seen) for m in Collection(graph, node)))
    for predicate, tag in ((SH.inversePath, "inverse"), (SH.zeroOrMorePath, "zeroOrMore"),
                           (SH.oneOrMorePath, "oneOrMore"), (SH.zeroOrOnePath, "zeroOrOne")):
        value = graph.value(node, predicate)
        if value is not None:
            return (tag, canonical_path(graph, value, seen))
    alternatives = graph.value(node, SH.alternativePath)
    if alternatives is not None:
        return ("alternative", tuple(canonical_path(graph, m, seen) for m in Collection(graph, alternatives)))
    return ("opaque", node_id(graph, node))


def render_path(path: CanonicalPath) -> str:
    tag, value = path
    if tag == "iri":
        return f"<{value}>"
    if tag == "inverse":
        return "^" + render_path(value)
    if tag == "sequence":
        return "(" + " / ".join(render_path(p) for p in value) + ")"
    if tag == "alternative":
        return "(" + " | ".join(render_path(p) for p in value) + ")"
    if tag in ("zeroOrMore", "oneOrMore", "zeroOrOne"):
        return render_path(value) + {"zeroOrMore": "*", "oneOrMore": "+", "zeroOrOne": "?"}[tag]
    return f"opaque:{value}"


def property_groups(graph: Graph, root) -> Dict[CanonicalPath, List]:
    """``root``'s property shapes (``sh:property``, IRI or blank node alike) grouped by canonical path."""
    groups: Dict[CanonicalPath, List] = defaultdict(list)
    for shape in graph.objects(root, SH.property):
        path = graph.value(shape, SH.path)
        if path is not None:
            groups[canonical_path(graph, path)].append(shape)
    return {path: sorted(shapes, key=lambda s: node_id(graph, s)) for path, shapes in groups.items()}


