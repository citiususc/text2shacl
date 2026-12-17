"""Plan-driven, deterministic and independently verified SHACL composition."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
import re
from typing import Dict, Iterable, List, Sequence

from rdflib import BNode, Graph, Literal, RDF, RDFS, SH, URIRef, OWL
from text2shacl.shacl.profiles import canonical_blank_label, meta_results
from text2shacl.shacl.presentation import normalize_contributions
from text2shacl.shacl.semantic_equivalence import equivalence_problems


@dataclass(frozen=True)
class Contribution:
    key: str
    graph: Graph
    root: str
    owned: frozenset
    partition: str = ""


class CompositionError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class PlanRejected(CompositionError):
    def __init__(self, problems):
        super().__init__('plan_rejected', '; '.join(p['message'] for p in problems))
        self.problems = problems


@dataclass
class Composition:
    graph: Graph
    graphs: Dict[str, Graph]
    iri_map: Dict[str, str]
    named_blank_nodes: Dict[str, Dict[str, str]]
    groups: List[dict]
    property_shapes: List[dict]
    kept_iris: List[dict]
    sections: List[dict]
    unapplied_instructions: List[str]
    normalizations: List[dict] = None

    def group_graph(self, node_shape: str) -> Graph:
        group = next(g for g in self.groups if g['node_shape'] == node_shape)
        graph = _union(self.graphs[k] for k in group['contributions'])
        for annotation in group['annotations']:
            graph.add(_annotation_triple(annotation))
        return graph

    def report(self) -> dict:
        return {key: getattr(self, key) for key in (
            'iri_map', 'named_blank_nodes', 'groups', 'property_shapes', 'kept_iris',
            'sections', 'unapplied_instructions', 'normalizations')}


_TARGETS = frozenset((SH.targetClass, SH.targetNode, SH.targetSubjectsOf, SH.targetObjectsOf))
_LISTS = frozenset((SH['and'], SH['or'], SH.xone))
_STRUCTURAL = frozenset((SH.property, SH.node, SH['not'], SH.sparql, SH.qualifiedValueShape)) | _LISTS
_NODE_ALLOWED = _TARGETS | (_STRUCTURAL - {SH.qualifiedValueShape}) | {
    RDF.type, SH['class'], SH.hasValue, RDFS.label, RDFS.comment}
# ShapeShape / PropertyShapeShape in resources/validation/shacl-shacl.ttl:
# all single-valued parameters (including pattern and path), not just counts.
_SINGLE = frozenset(SH[x] for x in (
    'severity', 'deactivated', 'closed', 'ignoredProperties', 'datatype', 'in',
    'languageIn', 'maxCount', 'maxExclusive', 'maxInclusive', 'maxLength',
    'minCount', 'minExclusive', 'minInclusive', 'minLength', 'nodeKind',
    'pattern', 'flags', 'qualifiedMaxCount', 'qualifiedMinCount',
    'qualifiedValueShape', 'qualifiedValueShapesDisjoint', 'uniqueLang', 'path'))
_REPEAT = frozenset(SH[x] for x in (
    'class', 'node', 'not', 'and', 'or', 'xone', 'hasValue', 'property',
    'equals', 'disjoint', 'lessThan', 'lessThanOrEquals', 'sparql'))
_PROPERTY_BLOCK = frozenset(SH[x] for x in (
    'severity', 'deactivated', 'message', 'flags', 'closed', 'ignoredProperties',
    'name', 'description', 'order', 'group', 'defaultValue', 'qualifiedMaxCount',
    'qualifiedMinCount', 'qualifiedValueShape', 'qualifiedValueShapesDisjoint'))
_TYPES = frozenset((SH.NodeShape, SH.PropertyShape, SH.SPARQLConstraint))
# Node-level constraint components that keep their meaning in a consolidated NodeShape: each constrains the focus node
# itself, independently of the shape it is declared in. Single-valued ones consolidate only with equal values
# (``node_value_conflict``). Severity, deactivation, message, closedness and qualified shapes stay blockers.
_NODE_SAFE = frozenset(SH[x] for x in (
    'nodeKind', 'datatype', 'minExclusive', 'minInclusive', 'maxExclusive', 'maxInclusive', 'minLength',
    'maxLength', 'pattern', 'flags', 'languageIn', 'in', 'equals', 'disjoint', 'lessThan', 'lessThanOrEquals'))
_LIST_ROLE = {SH['and']: 'And', SH['or']: 'Or', SH.xone: 'Xone'}
_CURRENT = re.compile(r'[$?]currentShape\b')


def _camel(value: str, fallback: str = "Untargeted") -> str:
    local = value.rsplit('#', 1)[-1].rsplit('/', 1)[-1]
    words = re.findall(r'[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|[0-9]+', local)
    result = ''.join(w[0].upper() + w.removeprefix(w[0]) for w in words if w) or fallback
    return 'N' + result if result and result[0].isdigit() else result


def _union(graphs) -> Graph:
    result = Graph()
    for graph in graphs:
        result += graph
    return result


def _list_cells(graph, heads):
    found, stack = set(), list(heads)
    while stack:
        cell = stack.pop()
        if cell == RDF.nil or cell in found:
            continue
        found.add(cell)
        stack.extend(graph.objects(cell, RDF.rest))
    return found


def _reachable_current(graph, node):
    seen, stack = set(), [node]
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        for p, o in graph.predicate_objects(current):
            if p in (SH.select, SH.ask) and isinstance(o, Literal) and _CURRENT.search(str(o)):
                return True
            if p in _STRUCTURAL or p in (RDF.first, RDF.rest):
                stack.append(o)
    return False


def _value(graph, subject, predicate):
    """A deterministic representative, even when a malformed input is multi-valued."""
    return next(iter(sorted(graph.objects(subject, predicate), key=lambda t: t.n3())), None)


def _path_stem(graph, node, seen=frozenset()):
    if isinstance(node, URIRef):
        return _camel(str(node), 'Path')
    if node in seen or node is None:
        return 'ComplexPath'
    seen = seen | {node}
    for predicate, prefix in ((SH.inversePath, 'Inverse'), (SH.alternativePath, 'Alternative'),
                              (SH.zeroOrMorePath, 'ZeroOrMore'), (SH.oneOrMorePath, 'OneOrMore'),
                              (SH.zeroOrOnePath, 'Optional')):
        value = _value(graph, node, predicate)
        if value is not None:
            return prefix + _path_stem(graph, value, seen)
    if (node, RDF.first, None) in graph:
        parts, cell, visited = [], node, set()
        while cell != RDF.nil and cell not in visited:
            visited.add(cell)
            parts.append(_path_stem(graph, _value(graph, cell, RDF.first), seen))
            cell = _value(graph, cell, RDF.rest)
            if cell is None:
                return 'ComplexPath'
        return ''.join(parts) if cell == RDF.nil else 'ComplexPath'
    return 'ComplexPath'



_ANNOTATIONS = {'rdfs:comment': RDFS.comment, 'rdfs:label': RDFS.label,
                'sh:name': SH.name, 'sh:description': SH.description, 'sh:message': SH.message}
_LOCAL = re.compile(r'^[A-Za-z_][A-Za-z0-9_.-]*$')
_LANGUAGE = re.compile(r'^[A-Za-z]{1,8}(-[A-Za-z0-9]{1,8})*$')


def _analysis(contributions, shape_namespace, reserved):
    contributions = list(contributions)
    if not isinstance(shape_namespace, str) or not shape_namespace.strip():
        raise CompositionError('invalid_namespace', 'A nonblank shape namespace is required')
    owned, keys = set(), set()
    for c in contributions:
        if not isinstance(c.key, str) or not c.key.strip():
            raise CompositionError('invalid_key', 'Contribution keys must be nonblank strings')
        if c.partition not in ('', 'Review', 'Draft'):
            raise CompositionError('invalid_partition', c.partition)
        if c.key in keys:
            raise CompositionError('duplicate_key', c.key)
        keys.add(c.key)
        if not isinstance(c.root, str) or not c.root.strip():
            raise CompositionError('invalid_root', str(c.root))
        own = {URIRef(str(x)) for x in c.owned}
        if URIRef(c.root) not in own or (URIRef(c.root), None, None) not in c.graph:
            raise CompositionError('invalid_root', c.root)
        if owned & own:
            raise CompositionError('overlapping_owned', c.key)
        owned |= own
    union = _union(c.graph for c in contributions)
    blank_labels = {}

    def order(term):
        if isinstance(term, BNode):
            if term not in blank_labels:
                blank_labels[term] = canonical_blank_label(union, term)
            return ('B', blank_labels[term], str(term))
        return (type(term).__name__, term.n3())

    shape_cells = _list_cells(union, (o for _, p, o in union if p in _LISTS))
    other_cells = _list_cells(union, (o for _, p, o in union
                                     if p not in _LISTS and p not in (RDF.first, RDF.rest)
                                     and (o, RDF.first, None) in union))
    # A custom validator can inspect currentShape without a structural edge
    # from the using shape to that validator. Preserve every parameter user.
    custom_parameters = {path for parameter in union.objects(None, SH.parameter)
                         for path in union.objects(parameter, SH.path)
                         if isinstance(path, URIRef)}
    kept, sensitive = [], set()

    def keep(iri, reason, predicate):
        sensitive.add(iri)
        item = {'iri': str(iri), 'reason': reason, 'predicate': str(predicate)}
        if item not in kept:
            kept.append(item)

    qualified_identity = set()
    if (None, SH.qualifiedValueShapesDisjoint, None) in union:
        qualified_identity.update(union.subjects(SH.qualifiedValueShapesDisjoint, None))
        qualified_identity.update(union.objects(None, SH.qualifiedValueShape))
    for iri in sorted(owned, key=str):
        if iri in qualified_identity:
            keep(iri, 'qualified_disjoint_identity', SH.qualifiedValueShapesDisjoint)
        for s, p, o in sorted(union, key=lambda t: tuple(order(x) for x in t)):
            if p == iri or (o == iri and not (p in _STRUCTURAL or
                    (p in (RDF.first, RDF.rest) and s in shape_cells and s not in other_cells))):
                keep(iri, 'identity_sensitive_position', p)
            for term in (s, o):
                if isinstance(term, Literal):
                    if str(iri) in str(term):
                        keep(iri, 'in_literal', p)
                    if term.datatype == iri:
                        keep(iri, 'literal_datatype', p)
        for predicate in set(union.predicates(iri)) & custom_parameters:
            keep(iri, 'custom_constraint_parameter', predicate)
        for typ in union.objects(iri, RDF.type):
            if typ not in _TYPES:
                keep(iri, 'implicit_class_target' if typ in (RDFS.Class, OWL.Class)
                     else 'typed_identity', RDF.type)
        # currentShape can be compared, stringified or used as a predicate.
        if _reachable_current(union, iri):
            keep(iri, 'current_shape_binding', SH.sparql)

    def node_reason(root):
        if root in sensitive:
            return 'identity_sensitive_iri'
        if (None, None, root) in union:
            return 'referenced_root'
        if (root, SH.closed, None) in union:
            return 'closed_shape'
        if _reachable_current(union, root):
            return 'current_shape_binding'
        if any((p, SH.qualifiedValueShapesDisjoint, None) in union
               for p in union.objects(root, SH.property)):
            return 'qualified_disjoint'
        if any(p not in _NODE_ALLOWED | _NODE_SAFE for p in union.predicates(root)):
            return 'shape_parameter' if (root, SH.path, None) in union else 'node_level_component'
        return None


    used = {str(x) for triple in union for x in triple if isinstance(x, URIRef) and x not in owned}
    used.update(str(x.datatype) for triple in union for x in triple
                if isinstance(x, Literal) and x.datatype is not None and x.datatype not in owned)
    used.update(str(x) for x in reserved)
    used.update(map(str, sensitive))
    return contributions, union, owned, sensitive, kept, order, node_reason, custom_parameters, used


def _value_conflict(graph, nodes) -> bool:
    """Whether consolidating ``nodes`` would give a single-valued parameter two values, or change the flags a pattern
    is read with (sh:pattern and sh:flags are one component: they must agree wherever either is stated)."""
    if any(len({o for n in nodes for o in graph.objects(n, p)}) > 1 for p in _SINGLE):
        return True
    patterns = {(frozenset(graph.objects(n, SH.pattern)), frozenset(graph.objects(n, SH.flags))) for n in nodes
                if (n, SH.pattern, None) in graph or (n, SH.flags, None) in graph}
    return len(patterns) > 1


def _property_reason(graph, prop, owned, sensitive, custom_parameters):
    path = _value(graph, prop, SH.path)
    predicates = set(graph.predicates(prop))
    if prop in sensitive:
        return 'identity_sensitive_iri'
    if isinstance(prop, URIRef) and prop not in owned:
        return 'unowned_iri'
    if predicates & custom_parameters:
        return 'custom_constraint_parameter'
    if any(t not in _TYPES for t in graph.objects(prop, RDF.type)):
        return 'typed_identity'
    if len(list(graph.triples((None, None, prop)))) != 1:
        return 'referenced_property'
    if not isinstance(path, URIRef):
        return 'complex_path'
    if _reachable_current(graph, prop):
        return 'current_shape_binding'
    if any((child, SH.qualifiedValueShapesDisjoint, None) in graph for child in graph.objects(prop, SH.property)):
        return 'qualified_disjoint'
    if predicates & _PROPERTY_BLOCK:
        return 'property_parameter'
    if predicates - (_REPEAT | _SINGLE | {RDF.type}):
        return 'property_component'
    return None


def _inventory(contributions, shape_namespace, reserved):
    state = _analysis(contributions, shape_namespace, reserved)
    contributions, graph, owned, sensitive, kept, order, node_reason, custom, used = state
    constraints, nested, nodes = [], [], {}
    anchors = {URIRef(c.root) for c in contributions}
    anchors.update(p for c in contributions for p in graph.objects(URIRef(c.root), SH.property))
    qualified_blanks = set()
    if (None, SH.qualifiedValueShapesDisjoint, None) in graph:
        qualified_blanks.update(graph.subjects(SH.qualifiedValueShapesDisjoint, None))
        qualified_blanks.update(graph.objects(None, SH.qualifiedValueShape))
    for c in contributions:
        root = URIRef(c.root)
        nodes[('root', c.key)] = root
        targets = sorted(((p, o) for p, o in graph.predicate_objects(root) if p in _TARGETS),
                         key=lambda pair: tuple(order(x) for x in pair))
        reason = node_reason(root)
        blockers = [reason] if reason else []
        if not targets:
            blockers.append('empty_target')
        properties = []
        for n, prop in enumerate(sorted(graph.objects(root, SH.property), key=order), 1):
            handle = f'{c.key}:P{n}'
            nodes[handle] = prop
            path = _value(graph, prop, SH.path)
            reason = _property_reason(graph, prop, owned, sensitive, custom)
            blank_fixed = isinstance(prop, BNode) and (
                prop in qualified_blanks or len(list(graph.triples((None, None, prop)))) != 1 or
                any(t not in _TYPES for t in graph.objects(prop, RDF.type)) or
                _reachable_current(graph, prop) or bool(set(graph.predicates(prop)) & custom))
            fixed = str(prop) if isinstance(prop, URIRef) and (prop in sensitive or prop not in owned) else None
            properties.append({'handle': handle, 'internal': str(prop) if isinstance(prop, URIRef) else None,
                               'path': path.n3() if isinstance(path, URIRef) else _path_stem(graph, path),
                               'path_iri': str(path) if isinstance(path, URIRef) else None,
                               'components': _components(graph, prop, {SH.path}),
                               'merge_blockers': [reason] if reason else [], 'fixed_iri': fixed,
                               'may_be_anonymous': fixed is None,
                               })
            # A fixed blank has no name in the plan language: null preserves that blank.
            if blank_fixed:
                properties[-1]['merge_blockers'] = ([reason] if reason else []) + ['identity_sensitive_blank']
        constraints.append({'key': c.key, 'partition': c.partition, 'internal_iri': c.root,
                            'targets': [{'predicate': str(p), 'value': o.n3()} for p, o in targets],
                            'fixed_iri': c.root if root in sensitive else None,
                            'consolidation_blockers': blockers,
                            'node_components': _components(graph, root, _TARGETS | {SH.property}),
                            'property_shapes': properties})
        queue = [(root, c.key)] + [(nodes[p['handle']], p['handle']) for p in properties]
        visited = set(anchors)
        count = 0
        while queue:
            parent, parent_handle = queue.pop(0)
            for p, o in sorted(graph.predicate_objects(parent), key=lambda pair: tuple(order(x) for x in pair)):
                if p not in _STRUCTURAL and p not in (RDF.first, RDF.rest):
                    continue
                if o == RDF.nil or o in visited or not isinstance(o, (URIRef, BNode)) or (o, None, None) not in graph:
                    continue
                visited.add(o)
                count += 1
                handle = f'{c.key}:S{count}'
                role = ('Sparql' if p == SH.sparql else 'Operand' if p in (RDF.first, SH['not']) else
                        'ListCell' if p == RDF.rest else 'NodeShape' if p == SH.node else
                        'PropertyShape' if p == SH.property else 'ShapeList')
                renameable = (o in owned and o not in sensitive) or (
                    isinstance(o, BNode) and o not in qualified_blanks and len(list(graph.triples((None, None, o)))) == 1 and
                    not any(t not in _TYPES for t in graph.objects(o, RDF.type)) and
                    not _reachable_current(graph, o) and not set(graph.predicates(o)) & custom)
                nested.append({'handle': handle, 'internal': str(o) if isinstance(o, URIRef) else None,
                               'parent': parent_handle, 'role': role,
                               'fixed_iri': str(o) if isinstance(o, URIRef) and not renameable else None,
                               'renameable': renameable})
                nodes[handle] = o
                nodes[('parent', handle)] = parent
                queue.append((o, handle))
        located = set(nodes.values()) | anchors
        for iri in sorted((URIRef(str(x)) for x in c.owned), key=str):
            if iri in located:
                continue
            count += 1
            handle = f'{c.key}:S{count}'
            nodes[handle] = iri
            nodes[('parent', handle)] = root
            nested.append({'handle': handle, 'internal': str(iri), 'parent': c.key, 'role': 'Auxiliary',
                           'fixed_iri': str(iri) if iri in sensitive else None, 'renameable': iri not in sensitive})
    inventory = {'shape_namespace': shape_namespace, 'reserved_iris': sorted(x for x in used if
                 x.startswith(shape_namespace) or x in set(map(str, reserved)) or URIRef(x) in sensitive),
                 'constraints': constraints, 'nested_shapes': nested}
    return inventory, nodes, state


def _components(graph, node, excluded):
    return [{'predicate': str(p), 'value': o.n3() if not isinstance(o, BNode) else _path_stem(graph, o)}
            for p, o in sorted(graph.predicate_objects(node), key=lambda pair: tuple(t.n3() for t in pair))
            if p not in excluded and p != RDF.type]


def composition_inventory(contributions: Sequence[Contribution], shape_namespace: str, *,
                          reserved: Iterable[str] = ()) -> dict:
    """The inventory of the contributions as the Composer organizes them (``text2shacl.shacl.presentation``)."""
    return _inventory(normalize_contributions(list(contributions))[0], shape_namespace, tuple(reserved))[0]


def presentation_graphs(contributions: Sequence[Contribution]) -> Dict[str, Graph]:
    """Each contribution's graph as the Composer organizes it (``text2shacl.shacl.presentation``), by key."""
    return {c.key: c.graph for c in normalize_contributions(list(contributions))[0]}


def _list_owner(graph, cell):
    """(the shape, the logical predicate, the list's head, the 1-based position) of a cell of a shape list, or None."""
    index, seen = 1, set()
    while cell not in seen:
        seen.add(cell)
        owners = sorted(((s, p) for s, p in graph.subject_predicates(cell) if p in _LISTS), key=lambda x: x[0].n3())
        if owners:
            return owners[0][0], owners[0][1], cell, index
        previous = list(graph.subjects(RDF.rest, cell))
        if len(previous) != 1:
            return None
        cell, index = previous[0], index + 1
    return None


def _nested_stem(graph, node, parent, role, stem_of, list_label):
    """A nested shape's derived name: its parent's public name and its position, concisely (``BookShapeOr2``,
    ``BookShapeOr2Not``, ``BookShapeNode``, ``BookShapeNodeTitle``, ``BookShapeSparql``). ``list_label(owner,
    predicate, head)``: ``Or`` for a NodeShape's only sh:or, ``Or1_``, ``Or2_`` ... when it has several."""
    if (parent, RDF.first, node) in graph:
        found = _list_owner(graph, parent)
        if found:
            owner, predicate, head, index = found
            return (stem_of(owner) or 'AnonymousShape') + list_label(owner, predicate, head) + str(index)
    if (node, RDF.first, None) in graph:  # a list cell kept as an IRI
        found = _list_owner(graph, node)
        if found:
            owner, predicate, head, index = found
            return (stem_of(owner) or 'AnonymousShape') + list_label(owner, predicate, head) + 'List' + \
                (str(index) if index > 1 else '')
    parent_stem = stem_of(parent) or 'AnonymousShape'
    for predicate, suffix in ((SH['not'], 'Not'), (SH.node, 'Node'), (SH.sparql, 'Sparql'),
                              (SH.qualifiedValueShape, 'Qualified')):
        if (parent, predicate, node) in graph:
            return parent_stem + suffix
    if (parent, SH.property, node) in graph:
        return parent_stem + _path_stem(graph, _value(graph, node, SH.path))
    return parent_stem + role


def _name_iri(name, namespace):
    return namespace + name if _LOCAL.fullmatch(name) else name


def _annotation_triple(annotation):
    subject = annotation['subject']
    subject = BNode(subject.removeprefix('_:')) if subject.startswith('_:') else URIRef(subject)
    return (subject, URIRef(annotation['predicate']),
            Literal(annotation['value'], lang=annotation['language']))


def validate_plan(contributions, plan, shape_namespace, *, reserved=()) -> List[dict]:
    inventory, nodes, state = _inventory(normalize_contributions(list(contributions))[0], shape_namespace,
                                         tuple(reserved))
    return _validate(plan, inventory, nodes, state)


def _validate(plan, inventory, nodes, state):
    problems = []
    def add(code, message, where):
        problems.append({'code': code, 'message': message, 'where': where})
    def schema(value, required, optional, where):
        if not isinstance(value, Mapping):
            add('schema', 'Expected an object', where)
            return False
        missing, unexpected = sorted(required - set(value)), sorted(map(str, set(value) - (required | optional)))
        if missing or unexpected:  # the keys at fault, named: the model's corrective retry acts on them
            fault = [f'{kind}: {", ".join(keys)}' for kind, keys in (('missing', missing), ('unexpected', unexpected))
                     if keys]
            add('schema', f'Unexpected or missing keys ({"; ".join(fault)})', where)
            return False
        return True
    def strings(value, where, nonempty=False):
        valid = isinstance(value, list) and all(isinstance(x, str) and x.strip() for x in value)
        if not valid or (nonempty and not value):
            add('schema', 'Expected a list of nonblank strings', where)
            return False
        return True
    def annotations(value, where, prop):
        if not isinstance(value, list):
            add('schema', 'Expected annotation list', where)
            return
        for n, a in enumerate(value):
            loc = f'{where}.{n}'
            if not schema(a, {'predicate', 'value'}, {'language'}, loc):  # no language key: no tag
                continue
            p, v, lang = a['predicate'], a['value'], a.get('language')
            if not isinstance(p, str) or p not in _ANNOTATIONS or (not prop and p in ('sh:name', 'sh:description')):
                add('annotation_predicate', 'Annotation predicate is not permitted here', loc)
            if not isinstance(v, str) or not v.strip() or len(v) > 2000:
                add('annotation_value', 'Annotation must be nonblank and at most 2000 characters', loc)
            if lang is not None and (not isinstance(lang, str) or not _LANGUAGE.fullmatch(lang)):
                add('annotation_language', 'Invalid language tag', loc)
    if not schema(plan, {'node_shapes'}, {'shape_names', 'sections', 'unapplied_instructions', 'internal_identifiers_requested'}, 'plan'):
        return problems
    override = plan.get('internal_identifiers_requested')
    if override is not None and (not isinstance(override, str) or not override.strip()):
        add('schema', 'Expected null or a nonblank string', 'internal_identifiers_requested')
    if not isinstance(plan['node_shapes'], list):
        add('schema', 'node_shapes must be a list', 'node_shapes')
        return problems
    namespace = inventory['shape_namespace']
    constraints = {c['key']: c for c in inventory['constraints']}
    props = {p['handle']: p for c in constraints.values() for p in c['property_shapes']}
    nested = {s['handle']: s for s in inventory['nested_shapes']}
    used, seen_keys, seen_props, names = set(), [], [], []
    reserved = set(inventory['reserved_iris'])
    graph, custom = state[1], state[7]
    def name(value, items, where, anonymous=False):
        fixed = {item['fixed_iri'] for item in items if item.get('fixed_iri')}
        own = {item.get('internal_iri', item.get('internal')) for item in items}
        if value is None and anonymous:
            if fixed or any(not i.get('may_be_anonymous', False) for i in items):
                add('anonymous_forbidden', 'This property must retain its IRI', where)
            return
        if not isinstance(value, str) or not value.strip():
            add('name', 'Expected a local name or own IRI', where)
            return
        if not ((_LOCAL.fullmatch(value) and len(value) <= 120) or value in own):
            add('name', 'Invalid public name', where)
            return
        iri = _name_iri(value, namespace)
        if fixed and fixed != {iri}:
            add('fixed_iri', 'Identity-sensitive shape must retain its IRI', where)
        if iri in reserved and iri not in own:
            add('reserved_iri', 'Name takes a reserved IRI', where)
        if iri in used:
            add('duplicate_name', 'Public names must be unique', where)
        used.add(iri)
    for n, entry in enumerate(plan['node_shapes']):
        where = f'node_shapes.{n}'
        if not schema(entry, {'name', 'constraints', 'property_shapes', 'annotations'}, set(), where):
            continue
        if not strings(entry['constraints'], where + '.constraints', True):
            continue
        keys = entry['constraints']
        seen_keys.extend(keys)
        members = [constraints[k] for k in keys if k in constraints]
        for key in keys:
            if key not in constraints:
                add('unknown_constraint', 'Unknown contribution key', where + ':' + key)
        name(entry['name'], members, where + '.name')
        if isinstance(entry['name'], str):
            names.append(entry['name'])
        annotations(entry['annotations'], where + '.annotations', False)
        if len(keys) > 1:
            if len({repr(c['targets']) for c in members}) > 1:
                add('target_mismatch', 'Consolidation requires identical target sets', where)
            if len({c['partition'] for c in members}) > 1:
                add('partition_mismatch', 'Consolidation requires the same partition', where)
            for c in members:
                for blocker in c['consolidation_blockers']:
                    add(blocker, 'Consolidation blocked: ' + blocker, where + ':' + c['key'])
            if _value_conflict(graph, [nodes[('root', k)] for k in keys if k in constraints]):
                add('node_value_conflict', 'Consolidation would give a single-valued node parameter (or a pattern '
                    'and its flags) conflicting values', where)
        if not isinstance(entry['property_shapes'], list):
            add('schema', 'property_shapes must be a list', where)
            continue
        local_props = []
        expected = [p['handle'] for c in members for p in c['property_shapes']]
        for j, pentry in enumerate(entry['property_shapes']):
            loc = f'{where}.property_shapes.{j}'
            if not schema(pentry, {'name', 'sources', 'annotations'}, set(), loc):
                continue
            if not strings(pentry['sources'], loc + '.sources', True):
                continue
            sources = pentry['sources']
            local_props.extend(sources)
            seen_props.extend(sources)
            source_items = [props[h] for h in sources if h in props]
            for handle in sources:
                if handle not in props:
                    add('unknown_handle', 'Unknown property handle', loc + ':' + handle)
                elif handle not in expected:
                    add('foreign_source', 'Property source belongs to another NodeShape', loc + ':' + handle)
            name(pentry['name'], source_items, loc + '.name', True)
            annotations(pentry['annotations'], loc + '.annotations', True)
            # null preserves the identity of non-nameable blank sources.
            for h in sources:
                if h not in nodes:
                    continue
                node = nodes[h]
                if isinstance(node, BNode) and pentry['name'] is not None and (
                    ((None, SH.qualifiedValueShapesDisjoint, None) in graph and
                     ((node, SH.qualifiedValueShapesDisjoint, None) in graph or (None, SH.qualifiedValueShape, node) in graph)) or
                    len(list(graph.triples((None, None, node)))) != 1 or
                    any(t not in _TYPES for t in graph.objects(node, RDF.type)) or
                    _reachable_current(graph, node) or bool(set(graph.predicates(node)) & custom)):
                    add('blank_identity', 'This blank property cannot be named', loc)
            if len(sources) > 1:
                if len({p['path_iri'] for p in source_items}) != 1 or any(p['path_iri'] is None for p in source_items):
                    add('path_mismatch', 'Property merging requires the same IRI path', loc)
                for source in source_items:
                    for blocker in source['merge_blockers']:
                        add(blocker, 'Property merging blocked: ' + blocker, loc + ':' + source['handle'])
                if _value_conflict(graph, [nodes[h] for h in sources if h in nodes]):
                    add('single_value_conflict', 'A single-valued parameter has conflicting values', loc)
        if sorted(local_props) != sorted(expected):
            add('property_coverage', 'Each member direct property must appear exactly once', where)
    if sorted(seen_keys) != sorted(constraints):
        add('constraint_coverage', 'Each contribution must appear exactly once', 'node_shapes')
    shape_names = plan.get('shape_names', {})
    if not isinstance(shape_names, Mapping):
        add('schema', 'shape_names must be an object', 'shape_names')
    else:
        for handle, value in shape_names.items():
            loc = 'shape_names.' + str(handle)
            if handle not in nested:
                add('unknown_handle', 'Unknown nested handle', loc)
            elif not nested[handle]['renameable']:
                add('nested_not_renameable', 'Nested node must retain its identity', loc)
            else:
                name(value, [nested[handle]], loc)
    if 'sections' in plan:
        sections = plan['sections']
        if not isinstance(sections, list):
            add('schema', 'sections must be a list', 'sections')
        else:
            section_names = []
            for n, section in enumerate(sections):
                loc = f'sections.{n}'
                if not schema(section, {'title', 'comment', 'node_shapes'}, set(), loc):
                    continue
                for field in ('title', 'comment'):
                    if section[field] is not None and (not isinstance(section[field], str) or not section[field].strip()):
                        add('schema', 'Section text must be null or nonblank', loc + '.' + field)
                if strings(section['node_shapes'], loc + '.node_shapes'):
                    section_names.extend(section['node_shapes'])
            if sorted(section_names) != sorted(names):
                add('section_coverage', 'Sections must cover each NodeShape name exactly once', 'sections')
    if 'unapplied_instructions' in plan:
        strings(plan['unapplied_instructions'], 'unapplied_instructions')
    # All unowned identities reserve names, even outside the chosen namespace.
    for iri in used:
        if iri in state[8] and URIRef(iri) not in state[2] and URIRef(iri) not in state[3]:
            if iri not in reserved:
                add('reserved_iri', 'Name takes an unowned IRI', iri)
    return problems


def compose_document(contributions: Sequence[Contribution], plan: Mapping, shape_namespace: str, *,
                     reserved: Iterable[str] = ()) -> Composition:
    # The plan organizes the contributions as normalized for presentation; the result is verified against the
    # original internal document, independently of that normalization.
    originals, reserved = list(contributions), tuple(reserved)
    contributions, normalizations = normalize_contributions(originals)
    inventory, nodes, state = _inventory(contributions, shape_namespace, reserved)
    problems = _validate(plan, inventory, nodes, state)
    if problems:
        raise PlanRejected(problems)
    _, union, owned, sensitive, kept, order, _, _, used = state
    used = set(used)
    mapping, stems = {}, {}
    groups, properties = [], []
    constraint_items = {c['key']: c for c in inventory['constraints']}
    owner_of = {p['handle']: c['key'] for c in inventory['constraints'] for p in c['property_shapes']}
    all_annotations = []
    def annotate(subject, entries):
        result = [{'subject': subject.n3() if isinstance(subject, BNode) else str(subject), 'predicate': str(_ANNOTATIONS[a['predicate']]),
                   'value': a['value'], 'language': a.get('language')} for a in entries]
        all_annotations.extend(result)
        return result
    for entry in plan['node_shapes']:
        out = URIRef(_name_iri(entry['name'], shape_namespace))
        used.add(str(out))
        stems[out] = str(out).removeprefix(shape_namespace)
        for key in entry['constraints']:
            mapping[nodes[('root', key)]] = out
        annotations = annotate(out, entry['annotations'])
        groups.append({'node_shape': str(out), 'partition': constraint_items[entry['constraints'][0]]['partition'],
                       'targets': [[t['predicate'], t['value']] for t in constraint_items[entry['constraints'][0]]['targets']],
                       'contributions': list(entry['constraints']), 'consolidated': len(entry['constraints']) > 1,
                       'annotations': annotations})
        for n, pentry in enumerate(entry['property_shapes'], 1):
            source_nodes = [nodes[h] for h in pentry['sources']]
            if pentry['name'] is None:
                # Stable labels guarantee byte-identical output on repeated application.
                prop_out = next((p for p in source_nodes if isinstance(p, BNode)),
                                BNode('composition-' + str(len(properties) + 1)))
                existing = {t for triple in union for t in triple if isinstance(t, BNode)}
                if prop_out not in source_nodes:
                    while prop_out in existing:
                        prop_out = BNode(str(prop_out) + '-new')
            else:
                prop_out = URIRef(_name_iri(pentry['name'], shape_namespace))
                used.add(str(prop_out))
            for prop in source_nodes:
                mapping[prop] = prop_out
            stems[prop_out] = str(prop_out).removeprefix(shape_namespace) if isinstance(prop_out, URIRef) else stems[out] + 'PropertyShape' + str(n)
            annotations.extend(annotate(prop_out, pentry['annotations']))
            properties.append({'property_shape': str(prop_out) if isinstance(prop_out, URIRef) else '_:anonymous',
                               'node_shape': str(out), 'path': _path_stem(union, _value(union, source_nodes[0], SH.path)),
                               'contributions': list(dict.fromkeys(owner_of[h] for h in pentry['sources'])),
                               'merged_from': [str(p) for p in source_nodes], 'anonymous': isinstance(prop_out, BNode)})
    # Reserve explicit nested names before allocating derived descendants.
    for handle, name in plan.get('shape_names', {}).items():
        public = URIRef(_name_iri(name, shape_namespace))
        mapping[nodes[handle]] = public
        stems[public] = str(public).removeprefix(shape_namespace)
        used.add(str(public))
    # A public NodeShape that consolidates several shape lists of one operator numbers them: Or1_1, Or1_2, Or2_1 ...
    lists = defaultdict(list)
    for c in contributions:
        for owner, predicate, head in sorted(((s, p, o) for s, p, o in c.graph if p in _LISTS),
                                             key=lambda t: tuple(order(x) for x in t)):
            lists[(mapping.get(owner, owner), predicate)].append(head)

    def list_label(owner, predicate, head):
        heads = lists.get((mapping.get(owner, owner), predicate), [head])
        return _LIST_ROLE[predicate] + (f'{heads.index(head) + 1}_' if len(heads) > 1 and head in heads else '')
    for item in inventory['nested_shapes']:
        node, parent = nodes[item['handle']], nodes[('parent', item['handle'])]
        stem = _nested_stem(union, node, parent, item['role'], lambda n: stems.get(mapping.get(n, n)), list_label)
        if node not in mapping:
            if node in owned and node not in sensitive:
                candidate, serial = shape_namespace + stem, 1
                while candidate in used:
                    serial += 1
                    candidate = shape_namespace + stem + '_' + str(serial)
                used.add(candidate)
                mapping[node] = URIRef(candidate)
            else:
                mapping[node] = node
        stems.setdefault(mapping[node], stem)
    graphs, named = {}, {}
    for c in contributions:
        graph = Graph()
        for triple in sorted(c.graph, key=lambda t: tuple(order(x) for x in t)):
            graph.add(tuple(mapping.get(t, t) for t in triple))
        root = mapping[URIRef(c.root)]
        if (URIRef(c.root), SH.path, None) not in union:
            graph.add((root, RDF.type, SH.NodeShape))
        for prop in c.graph.objects(URIRef(c.root), SH.property):
            if ((prop, SH.path, None) in union and not
                    (isinstance(mapping[prop], BNode) and any(t not in _TYPES for t in union.objects(prop, RDF.type)))):
                graph.add((mapping[prop], RDF.type, SH.PropertyShape))
        # Named nested PropertyShapes must be explicit as well. Auxiliary
        # declarations and list cells are deliberately not classified as shapes.
        shape_children = {o for _, p, o in c.graph if p in (SH.property, SH.node, SH['not'], SH.qualifiedValueShape)}
        for child in shape_children:
            public = mapping.get(child, child)
            if isinstance(public, URIRef) and (child, SH.path, None) in union:
                graph.add((public, RDF.type, SH.PropertyShape))
        graphs[c.key] = graph
        named[c.key] = {str(b): str(mapping[b]) for b in sorted(
            {t for triple in c.graph for t in triple if isinstance(t, BNode)}, key=order)
            if b in mapping and isinstance(mapping[b], URIRef)}
    graph = _union(graphs.values())
    for annotation in all_annotations:
        graph.add(_annotation_triple(annotation))
    sections = [{'title': s['title'], 'comment': s['comment'],
                 'node_shapes': [_name_iri(n, shape_namespace) for n in s['node_shapes']]}
                for s in plan.get('sections', [{'title': None, 'comment': None,
                                               'node_shapes': [e['name'] for e in plan['node_shapes']]}])]
    by_iri = {group['node_shape']: group for group in groups}
    groups = [by_iri[iri] for section in sections for iri in section['node_shapes']]
    original = _union(c.graph for c in originals)
    if not meta_results(original) and meta_results(graph):
        raise PlanRejected([{'code': 'meta_validation', 'message': 'Composition introduced a SHACL-SHACL violation', 'where': 'graph'}])
    problems = equivalence_problems(original, graph)
    if problems:
        raise PlanRejected(problems)
    return Composition(graph, graphs, {str(k): str(v) for k, v in sorted(mapping.items(), key=lambda pair: order(pair[0]))
                                     if k in owned and k != v}, named, groups, properties,
                       sorted(kept, key=lambda k: (k['iri'], k['reason'], k['predicate'])),
                       sections, list(plan.get('unapplied_instructions', [])), normalizations)
