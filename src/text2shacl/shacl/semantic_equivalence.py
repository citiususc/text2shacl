"""Independent, conservative comparison of SHACL validation semantics.

No composer state is used. Canonical recursive content is projected into target /
component atoms; context-sensitive shapes retain their whole content and identity.
Unconsumed RDF remains an exact residual set, never silently disappearing.

Conjunction members. ``S sh:and ( ... P ... )`` and ``S sh:property P`` have the same normal form when both shapes are
plain: ``S`` is a node shape with no closed, ignoredProperties, severity, message or deactivation, typed at most
sh:NodeShape, not a qualified value shape and without a reachable $currentShape; ``P`` has one path, no severity,
message, deactivation, target, nested sh:property or qualified value shape, is typed at most sh:PropertyShape, is
referenced once and is not identity-sensitive; and no property shape of ``S`` is qualified-disjoint.
A focus node then conforms to ``P`` as a conjunct exactly when ``P`` validated on it gives no result, and every failure
is a Violation in both forms. Members that do not qualify stay in the conjunction, in their order.
"""
from collections import Counter
import re
from typing import List

from rdflib import BNode, Graph, Literal, OWL, RDF, RDFS, SH, URIRef

_ANNOTATIONS = frozenset((RDFS.comment, RDFS.label, SH.name, SH.description,
                          SH.message, SH.order, SH.group, SH.defaultValue))
_TYPES = frozenset((SH.NodeShape, SH.PropertyShape, SH.SPARQLConstraint))
_TARGETS = frozenset((SH.targetClass, SH.targetNode, SH.targetSubjectsOf, SH.targetObjectsOf))
_REFS = frozenset((SH.property, SH.node, SH['not'], SH.qualifiedValueShape))
_LOGIC = frozenset((SH['and'], SH['or'], SH.xone))
_COMPONENTS = frozenset(SH[x] for x in (
    'class', 'datatype', 'nodeKind', 'minCount', 'maxCount', 'minExclusive',
    'minInclusive', 'maxExclusive', 'maxInclusive', 'minLength', 'maxLength',
    'pattern', 'flags', 'languageIn', 'uniqueLang', 'equals', 'disjoint',
    'lessThan', 'lessThanOrEquals', 'hasValue', 'in', 'node', 'not', 'and',
    'or', 'xone', 'sparql', 'qualifiedValueShape', 'qualifiedMinCount',
    'qualifiedMaxCount', 'qualifiedValueShapesDisjoint'))
_CURRENT = re.compile(r'[$?]currentShape\b')


def _literal(term):
    if isinstance(term, Literal):
        return ('L', str(term), str(term.datatype or ''), term.language or '')
    return ('I' if isinstance(term, URIRef) else 'B', str(term))


class _NormalForm:
    def __init__(self, graph):
        self.g = graph
        # Graph introspection can observe even supposedly cosmetic rewrites.
        # Its semantics are outside the structural proof and must be refused.
        if any(p in (SH.select, SH.ask) and re.search(r'[$?]shapesGraph\b', str(o))
               for _, p, o in graph):
            raise ValueError('SPARQL shapesGraph introspection is unsupported')
        self.covered = set()
        self.shapes = {s for s, p, o in graph if p in _TARGETS or p == SH.path or
                       (p == RDF.type and o in (SH.NodeShape, SH.PropertyShape))}
        self.shapes.update(o for _, p, o in graph if p in _REFS)
        for _, p, head in graph:
            if p in _LOGIC:
                self.shapes.update(self.members(head))
        self.custom = {path for parameter in graph.objects(None, SH.parameter)
                       for path in graph.objects(parameter, SH.path)}
        self.referenced = {o for _, p, o in graph if p in _REFS}
        for _, p, head in graph:
            if p in _LOGIC:
                self.referenced.update(self.members(head))
        # Qualified disjointness subtracts sibling value shapes by RDF identity,
        # and shared property shapes observe the union of all their parents.
        # Whole content alone cannot distinguish these aliasing changes.
        self.qualified_identity = set()
        if (None, SH.qualifiedValueShapesDisjoint, None) in graph:
            self.qualified_identity.update(graph.subjects(SH.qualifiedValueShapesDisjoint, None))
            self.qualified_identity.update(graph.objects(None, SH.qualifiedValueShape))
        self.cycles = set()
        for shape in self.shapes:
            self.find_cycles(shape, ())
        self.cache = {}
        self.cache_scope = {}

    def members(self, head):
        seen = set()
        while head != RDF.nil and head not in seen:
            seen.add(head)
            first, rest = list(self.g.objects(head, RDF.first)), list(self.g.objects(head, RDF.rest))
            if len(first) != 1 or len(rest) != 1:
                raise ValueError('malformed RDF list')
            yield first[0]
            head = rest[0]
        if head != RDF.nil:
            raise ValueError('cyclic RDF list')

    def children(self, node):
        for p, o in self.g.predicate_objects(node):
            if p in _REFS or p == SH.sparql:
                yield o
            elif p in _LOGIC:
                yield from self.members(o)

    def find_cycles(self, node, stack):
        if node in stack:
            self.cycles.update(stack)
            return
        for child in self.children(node):
            self.find_cycles(child, stack + (node,))

    def current(self, node, seen=frozenset()):
        if node in seen:
            return False
        if any(p in (SH.select, SH.ask) and _CURRENT.search(str(o))
               for p, o in self.g.predicate_objects(node)):
            return True
        return any(self.current(c, seen | {node}) for c in self.children(node))

    def identity(self, node):
        return (node in self.cycles or node in self.qualified_identity or self.current(node) or
                any(t not in _TYPES for t in self.g.objects(node, RDF.type)) or
                any(p in self.custom or p not in (_COMPONENTS | _TARGETS | _ANNOTATIONS |
                    {RDF.type, SH.path, SH.property, SH.severity, SH.closed,
                     SH.ignoredProperties, SH.deactivated}) for p in self.g.predicates(node)))

    def scope_plain(self, node):
        """Whether ``node``'s conjunction members may be read as its property shapes (see the module docstring)."""
        if node not in self.cache_scope:
            predicates = set(self.g.predicates(node))
            self.cache_scope[node] = not (predicates & {SH.path, SH.closed, SH.ignoredProperties, SH.severity,
                                                         SH.message, SH.deactivated}) and \
                all(t == SH.NodeShape for t in self.g.objects(node, RDF.type)) and \
                (None, SH.qualifiedValueShape, node) not in self.g and \
                not any((p, SH.qualifiedValueShapesDisjoint, None) in self.g
                        for p in self.g.objects(node, SH.property)) and \
                node not in self.qualified_identity and not self.identity(node)
        return self.cache_scope[node]

    def member_plain(self, member):
        predicates = set(self.g.predicates(member))
        return (isinstance(member, (URIRef, BNode)) and len(list(self.g.objects(member, SH.path))) == 1 and
                not predicates & ({SH.severity, SH.message, SH.deactivated, SH.property, SH.qualifiedValueShape} |
                                  _TARGETS) and
                all(t == SH.PropertyShape for t in self.g.objects(member, RDF.type)) and
                len(list(self.g.triples((None, None, member)))) == 1 and not self.identity(member))

    def conjunction(self, node, head):
        """(the members read as property shapes, the members kept in the conjunction)."""
        members = list(self.members(head))
        if not self.scope_plain(node):
            return [], members
        return [m for m in members if self.member_plain(m)], [m for m in members if not self.member_plain(m)]

    def properties(self, node):
        found = list(self.g.objects(node, SH.property))
        for head in self.g.objects(node, SH['and']):
            found.extend(self.conjunction(node, head)[0])
        return found

    def cover_list(self, head):
        cell = head
        while cell != RDF.nil:
            first, rest = self.g.value(cell, RDF.first), self.g.value(cell, RDF.rest)
            self.covered.update(((cell, RDF.first, first), (cell, RDF.rest, rest)))
            cell = rest

    def node_pairs(self, node, p, o, stack):
        """The normal-form pairs of one triple of ``node``: a conjunction gives its property members and the rest."""
        if p != SH['and']:
            return [(str(p), self.value(p, o, stack))]
        lifted, kept = self.conjunction(node, o)
        if not lifted:
            return [(str(p), self.value(p, o, stack))]
        self.cover_list(o)
        pairs = [(str(SH.property), self.content(m, stack)) for m in lifted]
        if kept:
            pairs.append((str(p), ('list', tuple(self.content(m, stack) for m in kept))))
        return pairs

    def list_content(self, head, shapes, stack):
        values = []
        for value in self.members(head):
            values.append(self.content(value, stack) if shapes else _literal(value))
        cell = head
        while cell != RDF.nil:
            first = self.g.value(cell, RDF.first)
            rest = self.g.value(cell, RDF.rest)
            self.covered.update(((cell, RDF.first, first), (cell, RDF.rest, rest)))
            cell = rest
        return ('list', tuple(values))

    def value(self, predicate, obj, stack):
        if predicate in _REFS:
            return self.content(obj, stack)
        if predicate in _LOGIC:
            return self.list_content(obj, True, stack)
        if predicate in (SH['in'], SH.languageIn, SH.ignoredProperties):
            return self.list_content(obj, False, stack)
        if predicate == SH.path and isinstance(obj, BNode):
            return self.structure(obj, stack)
        if predicate in (SH.sparql, SH.prefixes, SH.declare):
            return self.structure(obj, stack)
        return _literal(obj)

    def structure(self, node, stack):
        if node in stack:
            return ('structural-cycle', _literal(node))
        if (node, RDF.first, None) in self.g:
            # Path sequences contain paths, not shape references.
            values = []
            for value in self.members(node):
                values.append(self.structure(value, stack + (node,)) if isinstance(value, BNode)
                              else _literal(value))
            cell = node
            while cell != RDF.nil:
                first, rest = self.g.value(cell, RDF.first), self.g.value(cell, RDF.rest)
                self.covered.update(((cell, RDF.first, first), (cell, RDF.rest, rest)))
                cell = rest
            return ('sequence', tuple(values))
        pairs = []
        for p, o in self.g.predicate_objects(node):
            self.covered.add((node, p, o))
            if p in _ANNOTATIONS or (p == RDF.type and o in _TYPES):
                continue
            if p in (SH.inversePath, SH.alternativePath, SH.zeroOrMorePath,
                     SH.oneOrMorePath, SH.zeroOrOnePath) and isinstance(o, BNode):
                value = self.structure(o, stack + (node,))
            else:
                value = self.value(p, o, stack + (node,))
            pairs.append((str(p), value))
        return ('structure', tuple(sorted(pairs, key=repr)))

    def content(self, node, stack=()):
        if node in stack:
            return ('cycle', _literal(node))
        if node in self.cache:
            return self.cache[node]
        pairs = []
        for p, o in self.g.predicate_objects(node):
            self.covered.add((node, p, o))
            if p in _ANNOTATIONS or (p == RDF.type and o in _TYPES):
                continue
            pairs.extend(self.node_pairs(node, p, o, stack + (node,)))
        result = ('shape', _literal(node) if self.identity(node) else None,
                  tuple(sorted(pairs, key=repr)))
        self.cache[node] = result
        return result

    def unsplittable(self, node):
        predicates = set(self.g.predicates(node))
        if predicates - (_COMPONENTS | _TARGETS | _ANNOTATIONS |
                         {RDF.type, SH.path, SH.property, SH.severity}):
            return True
        if self.identity(node):
            return True
        # Qualified disjointness observes siblings. Keep the whole parent scope.
        return any((p, SH.qualifiedValueShapesDisjoint, None) in self.g
                   for p in self.g.objects(node, SH.property))

    def groups(self, node):
        grouped = {}
        for p, o in self.g.predicate_objects(node):
            if p not in _COMPONENTS:
                continue
            key = ('pattern' if p in (SH.pattern, SH.flags) else
                   'qualified' if p in (SH.qualifiedValueShape, SH.qualifiedMinCount,
                                       SH.qualifiedMaxCount, SH.qualifiedValueShapesDisjoint) else None)
            if p == SH['and']:
                pairs = [pair for pair in self.node_pairs(node, p, o, (node,)) if pair[0] == str(p)]
                for pair in pairs:  # what stays a conjunction is a node component; its members read as properties
                    yield (pair,)
                continue
            value = (str(p), self.value(p, o, (node,)))
            if key:
                grouped.setdefault(key, []).append(value)
            else:
                yield (value,)
        for values in grouped.values():
            yield tuple(sorted(values, key=repr))

    def form(self):
        atoms, inert = set(), Counter()
        for node in sorted(self.shapes, key=lambda x: x.n3()):
            content = self.content(node)
            targets = {(str(p), _literal(o)) for p, o in self.g.predicate_objects(node) if p in _TARGETS}
            if any(t in (RDFS.Class, OWL.Class) for t in self.g.objects(node, RDF.type)):
                targets.add((str(SH.targetClass), _literal(node)))
            if not targets and node not in self.referenced:
                inert[content] += 1
            severity = tuple(sorted((_literal(o) for o in self.g.objects(node, SH.severity)), key=repr)) or (_literal(SH.Violation),)
            for target in targets:
                if self.unsplittable(node) or (node, SH.path, None) in self.g:
                    atoms.add((target, 'WHOLE', content))
                    continue
                for group in self.groups(node):
                    atoms.add((target, 'NODE', group, severity))
                for prop in self.properties(node):
                    if self.unsplittable(prop):
                        atoms.add((target, 'PROP-WHOLE', self.content(prop)))
                        continue
                    path = tuple(sorted((self.value(SH.path, o, (prop,))
                                         for o in self.g.objects(prop, SH.path)), key=repr))
                    ps = tuple(sorted((_literal(o) for o in self.g.objects(prop, SH.severity)), key=repr)) or (_literal(SH.Violation),)
                    for group in self.groups(prop):
                        atoms.add((target, 'PROP', path, group, ps))
                    # Nested properties depend on this property's path and scope.
                    nested = tuple(sorted((self.content(o) for o in self.g.objects(prop, SH.property)), key=repr))
                    if nested:
                        atoms.add((target, 'NESTED-PROP', path, nested, ps))
                # Preserve targets even for a shape without constraint components.
                atoms.add((target, 'TARGET', severity))
        residual = frozenset(tuple(_literal(t) for t in triple) for triple in self.g
                             if triple not in self.covered and triple[1] not in _ANNOTATIONS
                             and not (triple[1] == RDF.type and triple[2] in _TYPES))
        return atoms, inert, residual


def equivalence_problems(internal: Graph, composed: Graph) -> List[dict]:
    """Return independent proof failures; malformed/cyclic structures are refused."""
    problems = []
    def problem(code, message, where):
        problems.append({'code': code, 'message': message, 'where': where})
    annotations = []
    for label, graph in (('internal', internal), ('composed', composed)):
        pairs = set()
        for s, p, o in graph:
            if p in _ANNOTATIONS:
                if not isinstance(o, Literal):
                    problem('annotation_not_literal', 'Annotation objects must be literals', f'{label}:{s}:{p}')
                pairs.add((p, o))
        annotations.append(pairs)
    for p, o in sorted(annotations[0] - annotations[1], key=lambda pair: tuple(t.n3() for t in pair)):
        problem('annotation_dropped', f'Existing annotation dropped: {o.n3()}', str(p))
    try:
        before, after = _NormalForm(internal).form(), _NormalForm(composed).form()
        for index, label in enumerate(('atoms', 'inert', 'residual')):
            for direction, left, right in (('Removed', before[index], after[index]),
                                            ('Added', after[index], before[index])):
                difference = left - right
                for item in sorted(difference, key=repr):
                    multiplicity = f' (count {difference[item]})' if isinstance(difference, Counter) else ''
                    problem('semantic_' + label, f'{direction} validation {label}{multiplicity}: {item!r}', label)
    except (ValueError, RecursionError, TypeError) as exc:
        problem('semantic_unsupported', str(exc), 'graph')
    return problems
