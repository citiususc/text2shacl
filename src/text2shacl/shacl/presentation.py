"""Deterministic presentation normalization of a contribution before its composition.

Text2SHACL's compilers state a conjunction of property constraints as ``S sh:and ( P1 P2 )``, with every list cell an IRI
of its own. The Document Composer cannot organize such operands: its plan merges direct ``sh:property`` shapes only.
Two rewrites, each applied only under conservative, deterministic preconditions, give the Composer a conventional
structure to organize; whatever they cannot prove safe is kept as it is and recorded:

* ``conjunction_to_property``: a member ``P`` of ``S sh:and (...)`` becomes ``S sh:property P`` when
  - ``S`` is a node shape (no ``sh:path``) without ``sh:closed``, ``sh:ignoredProperties``, ``sh:severity``,
    ``sh:message`` or ``sh:deactivated``, typed at most ``sh:NodeShape``, not a qualified value shape, and no
    ``$currentShape`` is reachable from it;
  - ``S`` has no property shape with ``sh:qualifiedValueShapesDisjoint`` (it reads its siblings);
  - ``P`` has exactly one ``sh:path``, no ``sh:severity``, ``sh:message``, ``sh:deactivated``, target, nested
    ``sh:property`` (whose results would move to ``P``'s value nodes) or qualified value shape, is typed at
    most ``sh:PropertyShape``, is referenced only by that list, and no ``$currentShape`` is reachable from it;
  - the list is well formed: each cell has exactly one ``rdf:first`` and one ``rdf:rest``, nothing else, and is
    referenced once.
  The members that do not qualify stay in a (shorter) ``sh:and`` list, in their order; an empty list is dropped.
  Why it holds: a focus node conforms to ``P`` (``sh:and``) exactly when validating ``P`` against it gives no result
  (``sh:property``), and with no severity on either shape every failure is a Violation in both forms. What changes is
  the report's detail: ``P``'s own results (component, path, value) instead of one ``sh:AndConstraintComponent``
  result. A closed ``S`` is never rewritten, because ``sh:property`` would add ``P``'s path to its allowed properties.
* ``anonymous_list_cells``: the cells of an RDF list whose cells are all owned IRIs, used only as list cells, become
  blank nodes, so Turtle shows ``( a b )``. A list is converted whole or not at all.

The independent verifier (``text2shacl.shacl.semantic_equivalence``) re-establishes the first rewrite on its own normal form
and compares the delivered document with the original internal one; nothing here is trusted by it.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import replace
from typing import List, Sequence, Tuple

from rdflib import BNode, Graph, Literal, RDF, SH, URIRef

CONJUNCTION_TO_PROPERTY = "conjunction_to_property"
ANONYMOUS_LIST_CELLS = "anonymous_list_cells"
APPLIED, REFUSED = "APPLIED", "REFUSED"

_TARGETS = frozenset((SH.targetClass, SH.targetNode, SH.targetSubjectsOf, SH.targetObjectsOf))
_SCOPE_BLOCKERS = frozenset((SH.path, SH.closed, SH.ignoredProperties, SH.severity, SH.message, SH.deactivated))
_MEMBER_BLOCKERS = frozenset((SH.severity, SH.message, SH.deactivated)) | _TARGETS
_CHILDREN = frozenset((SH.property, SH.node, SH['not'], SH.qualifiedValueShape, SH.sparql, SH['and'], SH['or'],
                       SH.xone, RDF.first, RDF.rest))
_CURRENT = re.compile(r'[$?]currentShape\b')
_LIST_VALUED = frozenset((SH['and'], SH['or'], SH.xone, SH['in'], SH.languageIn, SH.ignoredProperties))
# The predicates a shape may carry and still be read by content (text2shacl.shacl.semantic_equivalence: not identity-sensitive).
_KNOWN = frozenset(SH[x] for x in (
    'class', 'datatype', 'nodeKind', 'minCount', 'maxCount', 'minExclusive', 'minInclusive', 'maxExclusive',
    'maxInclusive', 'minLength', 'maxLength', 'pattern', 'flags', 'languageIn', 'uniqueLang', 'equals', 'disjoint',
    'lessThan', 'lessThanOrEquals', 'hasValue', 'in', 'node', 'not', 'and', 'or', 'xone', 'sparql',
    'qualifiedValueShape', 'qualifiedMinCount', 'qualifiedMaxCount', 'path', 'property', 'severity', 'closed',
    'ignoredProperties', 'deactivated', 'name', 'description', 'message', 'order', 'group', 'defaultValue')) | _TARGETS | {
    RDF.type, URIRef('http://www.w3.org/2000/01/rdf-schema#label'), URIRef('http://www.w3.org/2000/01/rdf-schema#comment')}


def _label(*parts) -> BNode:
    return BNode("p" + hashlib.sha256("\n".join(map(str, parts)).encode("utf-8")).hexdigest()[:32])


def _references(graph, node) -> int:
    return len(list(graph.triples((None, None, node))))


def _current(graph, node) -> bool:
    seen, stack = set(), [node]
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        for p, o in graph.predicate_objects(current):
            if p in (SH.select, SH.ask) and isinstance(o, Literal) and _CURRENT.search(str(o)):
                return True
            if p in _CHILDREN:
                stack.append(o)
    return False


def _cells(graph, head):
    """The list's cells and members, or None unless it is a well-formed list whose cells are plain cells referenced once."""
    cells, members, cell = [], [], head
    while cell != RDF.nil:
        if cell in cells or not isinstance(cell, (URIRef, BNode)):
            return None
        first, rest = list(graph.objects(cell, RDF.first)), list(graph.objects(cell, RDF.rest))
        if len(first) != 1 or len(rest) != 1 or set(graph.predicates(cell)) != {RDF.first, RDF.rest} \
                or _references(graph, cell) != 1:
            return None
        cells.append(cell)
        members.append(first[0])
        cell = rest[0]
    return cells, members


def _in_cycle(graph, node) -> bool:
    """Whether a cycle is reachable from ``node`` (the verifier keeps every shape that leads into one by identity)."""
    done = set()

    def visit(current, path):
        if current in path:
            return True
        if current in done:
            return False
        done.add(current)
        return any(visit(o, path | {current}) for p, o in graph.predicate_objects(current) if p in _CHILDREN)
    return visit(node, frozenset())


def _identity_refusal(graph, node, prefix):
    if set(graph.predicates(node)) - _KNOWN or (node, SH.qualifiedValueShapesDisjoint, None) in graph:
        return prefix + "identity_sensitive_component"
    if any(path in set(graph.predicates(node)) for parameter in graph.objects(None, SH.parameter)
           for path in graph.objects(parameter, SH.path)):
        return prefix + "custom_constraint_parameter"
    if _in_cycle(graph, node):
        return prefix + "cycle"
    return None


def _scope_refusal(graph, shape):
    predicates = set(graph.predicates(shape))
    if predicates & _SCOPE_BLOCKERS:
        return "scope_" + sorted(str(p).rsplit("#", 1)[-1] for p in predicates & _SCOPE_BLOCKERS)[0]
    if any(t != SH.NodeShape for t in graph.objects(shape, RDF.type)):
        return "scope_typed_identity"
    if (None, SH.qualifiedValueShape, shape) in graph:
        return "scope_qualified_value_shape"
    # Qualified disjointness reads a shape's sibling property shapes: a lifted conjunct would become one.
    if any((p, SH.qualifiedValueShapesDisjoint, None) in graph for p in graph.objects(shape, SH.property)):
        return "scope_qualified_disjoint"
    if _current(graph, shape):
        return "scope_current_shape"
    return _identity_refusal(graph, shape, "scope_")


def _member_refusal(graph, member):
    if not isinstance(member, (URIRef, BNode)):
        return "member_not_a_shape"
    if len(list(graph.objects(member, SH.path))) != 1:
        return "member_not_a_property_shape"
    predicates = set(graph.predicates(member))
    if predicates & _MEMBER_BLOCKERS:
        return "member_" + sorted(str(p).rsplit("#", 1)[-1] for p in predicates & _MEMBER_BLOCKERS)[0]
    if any(t != SH.PropertyShape for t in graph.objects(member, RDF.type)):
        return "member_typed_identity"
    # Its own property shapes would report on its value nodes, with their severities, once it is a property shape.
    if (member, SH.property, None) in graph:
        return "member_nested_property"
    if (member, SH.qualifiedValueShape, None) in graph:
        return "member_qualified"
    if _references(graph, member) != 1:
        return "member_referenced_elsewhere"
    if _current(graph, member):
        return "member_current_shape"
    return _identity_refusal(graph, member, "member_")


def _lift(key, graph, records):
    for shape, head in sorted(graph.subject_objects(SH['and']), key=lambda pair: (pair[0].n3(), pair[1].n3())):
        record = {"rule": CONJUNCTION_TO_PROPERTY, "contribution": key, "shape": str(shape)}
        structure = _cells(graph, head) if _references(graph, head) == 1 else None
        reason = _scope_refusal(graph, shape) or (None if structure is not None else "malformed_list")
        if reason is not None:
            records.append({**record, "status": REFUSED, "reason": reason})
            continue
        cells, members = structure
        refusals = {str(m): _member_refusal(graph, m) for m in members}
        lifted = [m for m in members if refusals[str(m)] is None]
        kept = [m for m in members if refusals[str(m)] is not None]
        if not lifted:
            records.append({**record, "status": REFUSED, "reason": "no_liftable_member",
                            "kept": [{"member": str(m), "reason": refusals[str(m)]} for m in kept]})
            continue
        graph.remove((shape, SH['and'], head))
        for cell in cells:
            graph.remove((cell, None, None))
        for member in lifted:
            graph.add((shape, SH.property, member))
        if kept:
            new_cells = [_label(key, shape, head, n) for n in range(len(kept))]
            graph.add((shape, SH['and'], new_cells[0]))
            for n, (cell, member) in enumerate(zip(new_cells, kept)):
                graph.add((cell, RDF.first, member))
                graph.add((cell, RDF.rest, new_cells[n + 1] if n + 1 < len(kept) else RDF.nil))
        records.append({**record, "status": APPLIED, "lifted": [str(m) for m in lifted],
                        "kept": [{"member": str(m), "reason": refusals[str(m)]} for m in kept],
                        "removed_cells": [str(c) for c in cells if isinstance(c, URIRef)]})
    return {URIRef(c) for r in records if r["status"] == APPLIED for c in r["removed_cells"]}


def _anonymize(key, graph, owned, records):
    removed = set()
    # Only the values of list-valued parameters are lists by meaning; any other list-shaped value is an RDF term.
    heads = sorted({o for s, p, o in graph if p in _LIST_VALUED and (o, RDF.first, None) in graph},
                   key=lambda t: t.n3())
    texts = [str(o) for _, _, o in graph if isinstance(o, Literal)]
    for head in heads:
        structure = _cells(graph, head)
        if structure is None:
            continue
        cells = structure[0]
        if not any(isinstance(c, URIRef) for c in cells):
            continue
        record = {"rule": ANONYMOUS_LIST_CELLS, "contribution": key, "list": str(head)}
        if not all(isinstance(c, BNode) or (c in owned and not any(str(c) in t for t in texts)) for c in cells):
            records.append({**record, "status": REFUSED, "reason": "cell_not_owned_or_mentioned"})
            continue
        renamed = {c: _label(key, c) for c in cells if isinstance(c, URIRef)}
        for cell, blank in renamed.items():
            for s, p, o in list(graph.triples((None, None, cell))):
                graph.remove((s, p, o))
                graph.add((s, p, blank))
            for s, p, o in list(graph.triples((cell, None, None))):
                graph.remove((s, p, o))
                graph.add((blank, p, o))
        removed.update(renamed)
        records.append({**record, "status": APPLIED, "cells": [str(c) for c in renamed]})
    return removed


def normalize_contribution(contribution) -> Tuple[object, List[dict]]:
    """(the contribution as the Composer organizes it, the rewrites applied and refused). The input is not changed."""
    graph = Graph()
    for triple in contribution.graph:
        graph.add(triple)
    owned = {URIRef(str(x)) for x in contribution.owned}
    records: List[dict] = []
    removed = _lift(contribution.key, graph, records)
    removed |= _anonymize(contribution.key, graph, owned - removed, records)
    kept = frozenset(str(x) for x in owned if x not in removed)
    return replace(contribution, graph=graph, owned=kept), records


def normalize_contributions(contributions: Sequence) -> Tuple[list, List[dict]]:
    normalized, records = [], []
    for contribution in contributions:
        item, found = normalize_contribution(contribution)
        normalized.append(item)
        records.extend(found)
    return normalized, records


__all__ = ["normalize_contribution", "normalize_contributions", "CONJUNCTION_TO_PROPERTY", "ANONYMOUS_LIST_CELLS",
           "APPLIED", "REFUSED"]
