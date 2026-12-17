"""Deterministic SHACL tuple extraction; no validation, inference or network."""
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import json

from rdflib import BNode, Graph, Literal, RDF, RDFS, OWL, URIRef, Namespace
from rdflib.compare import to_isomorphic

SH = Namespace('http://www.w3.org/ns/shacl#')
CATEGORIES = ('target_classes', 'property_paths', 'value_constraints')
PARAMETERS = '''datatype class nodeKind minCount maxCount minLength maxLength
pattern in hasValue minInclusive maxInclusive minExclusive maxExclusive languageIn
uniqueLang equals disjoint lessThan lessThanOrEquals node closed ignoredProperties'''.split()
UNSUPPORTED = ('or', 'xone', 'not', 'qualifiedValueShape', 'qualifiedMinCount',
               'qualifiedMaxCount', 'qualifiedValueShapesDisjoint', 'sparql', 'js')
NUMERIC = {'integer', 'decimal', 'double', 'float', 'int', 'long', 'short', 'byte',
           'nonNegativeInteger', 'positiveInteger', 'nonPositiveInteger', 'negativeInteger',
           'unsignedInt', 'unsignedLong', 'unsignedShort', 'unsignedByte'}


@dataclass
class Extracted:
    target_classes: set = field(default_factory=set)
    property_paths: set = field(default_factory=set)
    value_constraints: set = field(default_factory=set)
    diagnostics: dict = field(default_factory=dict)


def term(value):
    if isinstance(value, URIRef):
        return str(value)
    if not isinstance(value, Literal):
        raise ValueError('blank node is not a supported constraint term')
    datatype = str(value.datatype or '')
    if datatype == 'http://www.w3.org/2001/XMLSchema#boolean':
        return 'true' if str(value) in ('true', '1') else 'false'
    if datatype.startswith('http://www.w3.org/2001/XMLSchema#') and datatype.split('#')[-1] in NUMERIC:
        try:
            number = Decimal(str(value))
            if not number.is_finite():
                return str(number)
            rendered = format(number, 'f')
            return '0' if number == 0 else (rendered.rstrip('0').rstrip('.') if '.' in rendered else rendered)
        except InvalidOperation as exc:
            raise ValueError('invalid numeric literal') from exc
    # Language tags matter for RDF terms, but not xsd:string vs plain strings.
    return str(value) + ('@' + value.language.lower() if value.language else '')


def items(graph, head):
    result, seen = [], set()
    while head != RDF.nil:
        if head in seen:
            raise ValueError('cyclic RDF list')
        seen.add(head)
        first, rest = list(graph.objects(head, RDF.first)), list(graph.objects(head, RDF.rest))
        if len(first) != 1 or len(rest) != 1:
            raise ValueError('malformed RDF list')
        result.append(first[0])
        head = rest[0]
    return result


def path(graph, node, seen=frozenset(), nested=False):
    if isinstance(node, URIRef):
        return '<' + str(node) + '>' if nested else str(node)
    if node in seen:
        raise ValueError('cyclic SHACL path')
    seen = seen | {node}
    for key, symbol in [('inversePath', '^'), ('zeroOrMorePath', '*'),
                        ('oneOrMorePath', '+'), ('zeroOrOnePath', '?')]:
        values = list(graph.objects(node, SH[key]))
        if values:
            if len(values) != 1:
                raise ValueError('ambiguous path')
            inner = path(graph, values[0], seen, True)
            return symbol + inner if symbol == '^' else inner + symbol
    alternatives = list(graph.objects(node, SH.alternativePath))
    if alternatives:
        parts = sorted(set(path(graph, x, seen, True) for x in items(graph, alternatives[0])))
        return '(' + '|'.join(parts) + ')'
    if (node, RDF.first, None) in graph:
        return '(' + '/'.join(path(graph, x, seen, True) for x in items(graph, node)) + ')'
    raise ValueError('unsupported/malformed property path')


def anonymous_summary(graph, node):
    """Isomorphic hash of outgoing blank-node closure; no parser-assigned labels."""
    subgraph, seen, pending = Graph(), set(), [node]
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        for triple in graph.triples((current, None, None)):
            subgraph.add(triple)
            if isinstance(triple[2], BNode):
                pending.append(triple[2])
    return 'anonymous-shape:' + str(to_isomorphic(subgraph).graph_digest())


def extract(text):
    graph = Graph().parse(data=text, format='turtle', publicID='urn:tuple-metrics:document:')
    result = Extracted()
    explicit = set(graph.subject_objects(SH.targetClass))
    implicit = {(s, s) for s in graph.subjects(RDF.type, SH.NodeShape)
                if (s, RDF.type, RDFS.Class) in graph or (s, RDF.type, OWL.Class) in graph}
    targets = explicit | implicit
    result.target_classes = {str(c) for _, c in targets if isinstance(c, URIRef)}
    other = {key: sorted({term(v) if not isinstance(v, BNode) else 'blank-node' for v in graph.objects(None, SH[key])})
             for key in ('targetNode', 'targetSubjectsOf', 'targetObjectsOf')}
    unsupported = Counter({key: len(list(graph.triples((None, SH[key], None))))
                           for key in UNSUPPORTED})
    # Also expose unknown SHACL predicates instead of silently implying support.
    structural = {'targetClass', 'targetNode', 'targetSubjectsOf', 'targetObjectsOf',
                  'property', 'and', 'path', 'flags', 'inversePath', 'alternativePath',
                  'zeroOrMorePath', 'oneOrMorePath', 'zeroOrOnePath', 'name', 'description',
                  'message', 'severity', 'order', 'group', 'deactivated'}
    for _, predicate, _ in graph:
        if str(predicate).startswith(str(SH)):
            key = str(predicate)[len(str(SH)):]
            if key not in structural and key not in PARAMETERS and key not in UNSUPPORTED:
                unsupported[key] += 1
    result.diagnostics = {'explicit_class_targets': sorted({str(c) for _, c in explicit}),
                          'implicit_class_targets': sorted({str(c) for _, c in implicit}),
                          'other_targets': other,
                          'unsupported_components': {k: v for k, v in sorted(unsupported.items()) if v},
                          'deactivated_shapes': len(list(graph.triples((None, SH.deactivated, None)))),
                          'triple_count': len(graph)}

    def malformed(component, error):
        # A parseable RDF document with an invalid SHACL parameter still has usable
        # targets/paths. Never drop its entire case or pretend a missing list is empty.
        result.diagnostics.setdefault('malformed_components', []).append(
            {'component': component, 'error': str(error)})

    def has_target(shape):
        return any(graph.objects(shape, SH.targetClass)) or any(shape == s for s, _ in implicit) or any(
            any(graph.objects(shape, SH[k])) for k in other)

    def walk(shape, target, current_path='', active=frozenset()):
        # Branch-local guard: cyclic references cannot generate infinite nested paths.
        if shape in active:
            result.diagnostics['cyclic_shape_references'] = True
            return
        active = active | {shape}
        # An and-list may contain a PropertyShape directly, without sh:property.
        # Resolve its own path before recording parameters (also handles named refs).
        own_paths = list(graph.objects(shape, SH.path))
        if own_paths:
            if len(own_paths) != 1:
                malformed('path', 'property shape requires exactly one sh:path')
                return
            try:
                canonical = path(graph, own_paths[0])
                if current_path:
                    outer = '<' + current_path + '>' if not current_path.startswith(('(', '^', '<')) else current_path
                    canonical = '(' + outer + '/' + path(graph, own_paths[0], nested=True) + ')'
            except ValueError as exc:
                malformed('path', exc)
                return
            current_path = canonical
            result.property_paths.add((target, current_path))
        for key in PARAMETERS:
            for value in graph.objects(shape, SH[key]):
                if key in ('in', 'languageIn', 'ignoredProperties'):
                    try:
                        canonical = json.dumps(sorted(set(term(x) for x in items(graph, value))), ensure_ascii=False)
                    except ValueError as exc:
                        malformed(key, exc)
                        continue
                elif key == 'node':
                    canonical = 'named-shape' if isinstance(value, URIRef) else anonymous_summary(graph, value)
                elif key == 'pattern':
                    flags = sorted(set(str(x) for x in graph.objects(shape, SH.flags)))
                    canonical = json.dumps([str(value), flags], ensure_ascii=False)
                else:
                    try:
                        canonical = term(value)
                    except ValueError as exc:
                        malformed(key, exc)
                        continue
                if key == 'closed' and canonical != 'true':
                    continue
                result.value_constraints.add((target, current_path, key, canonical))
        for prop in graph.objects(shape, SH.property):
            paths = list(graph.objects(prop, SH.path))
            if len(paths) != 1:
                malformed('path', 'property shape requires exactly one sh:path')
                continue
            walk(prop, target, current_path, active)
        for conjunction in graph.objects(shape, SH['and']):
            try:
                children = items(graph, conjunction)
            except ValueError as exc:
                malformed('and', exc)
                continue
            for child in children:
                walk(child, target, current_path, active)
        for child in graph.objects(shape, SH.node):
            if isinstance(child, URIRef) and not has_target(child):
                walk(child, target, current_path, active)

    for shape, target in targets:
        if isinstance(target, URIRef):
            walk(shape, str(target))
    return result
