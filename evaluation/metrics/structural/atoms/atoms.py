"""Organization-independent SHACL atoms, with explicit extraction coverage.

Uses _NormalForm for recursive content, lists, identity detection and paths. A
post-normalization makes set-valued lists and logical operand order canonical.
Xone is an unordered multiset (duplicates matter); or is an unordered collection.
Numeric value normalization is limited to numeric bounds and integer count/length
parameters: hasValue/in retain RDF-term identity. No generation code uses gold.
"""
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
import sys

from rdflib import BNode, Graph, Literal, OWL, RDF, RDFS, SH, URIRef, XSD

# Standalone `python -m` works in a source checkout without installing Text2SHACL.
_SRC = str(Path(__file__).resolve().parents[2] / 'src')
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
from text2shacl.shacl.semantic_equivalence import _NormalForm  # noqa: E402

FOCUS = ('focus',)
TARGETS = {SH.targetClass: 'class', SH.targetNode: 'node',
           SH.targetSubjectsOf: 'subjectsOf', SH.targetObjectsOf: 'objectsOf'}
ANNOTATIONS = {RDFS.label, RDFS.comment, SH.name, SH.description, SH.order,
               SH.group, SH.defaultValue, SH.message}
SIMPLE = set('class datatype nodeKind minCount maxCount minExclusive minInclusive '
             'maxExclusive maxInclusive minLength maxLength pattern languageIn '
             'uniqueLang equals disjoint lessThan lessThanOrEquals hasValue in'.split())
INTEGER = {'minCount', 'maxCount', 'minLength', 'maxLength', 'qualifiedMinCount', 'qualifiedMaxCount'}
BOUNDS = {'minInclusive', 'minExclusive', 'maxInclusive', 'maxExclusive'}
NUMERIC = {XSD[n] for n in ('decimal float double integer nonPositiveInteger negativeInteger long int short byte '
                            'nonNegativeInteger unsignedLong unsignedInt unsignedShort unsignedByte positiveInteger').split()}
QUALIFIED = {'qualifiedValueShape', 'qualifiedMinCount', 'qualifiedMaxCount', 'qualifiedValueShapesDisjoint'}
KNOWN = (set(TARGETS) | ANNOTATIONS | {SH[n] for n in SIMPLE | QUALIFIED |
         {'and', 'or', 'xone', 'not', 'node', 'property', 'path', 'severity', 'closed',
          'ignoredProperties', 'deactivated', 'flags', 'sparql', 'target'}} | {RDF.type})
BAD = {'UNSUPPORTED', 'UNSUPPORTED_IDENTITY', 'UNRECOGNIZED'}


@dataclass
class Extraction:
    atoms: set = field(default_factory=set)
    targets: set = field(default_factory=set)
    paths: set = field(default_factory=set)
    coverage: list = field(default_factory=list)
    status: str = 'ok'
    error: str = None
    # Original RDF diagnostics, including the datatype of numeric bounds.
    diagnostics: dict = field(default_factory=dict)


def term(value, component=None):
    if isinstance(value, URIRef):
        return ('I', str(value))
    if isinstance(value, BNode):
        raise ValueError('blank-node value depends on RDF identity')
    if isinstance(value, Literal):
        if value.datatype == XSD.boolean:
            if str(value) not in ('true', 'false', '1', '0'):
                raise ValueError('invalid boolean')
            return ('boolean', str(value) in ('true', '1'))
        if component in INTEGER | BOUNDS and value.datatype in NUMERIC:
            number = Decimal(str(value))
            if not number.is_finite():
                raise ValueError('non-finite numeric parameter')
            if component in INTEGER and number != number.to_integral_value():
                raise ValueError('non-integer count or length')
            # Exact normalization, without Decimal.normalize()'s context rounding.
            sign, digits, exponent = number.as_tuple()
            digits = list(digits)
            if not number:
                number = Decimal(0)
            else:
                while digits[-1] == 0:
                    digits.pop()
                    exponent += 1
                number = Decimal((sign, tuple(digits), exponent))
            return ('number', number)
        return ('L', str(value), str(value.datatype or ''), (value.language or '').lower())
    raise ValueError('invalid RDF term')


def render(value):
    """Complete, deterministic diagnostics; full IRIs and no list limits."""
    if isinstance(value, frozenset):
        return '{' + ', '.join(sorted(render(x) for x in value)) + '}'
    if not isinstance(value, tuple):
        return str(value)
    if value == FOCUS:
        return 'FOCUS'
    if value and value[0] == 'I':
        return '<' + value[1] + '>'
    if value and value[0] == 'L':
        return repr(value[1]) + ('@' + value[3] if value[3] else '^^<' + value[2] + '>' if value[2] else '')
    if value and value[0] in ('number', 'boolean'):
        return str(value[1])
    if value and value[0] == 'sequence':
        return '(' + '/'.join(render(x) for x in value[1]) + ')'
    if value and value[0] == 'structure':
        operators = {str(SH.inversePath): ('^', ''), str(SH.zeroOrMorePath): ('(', ')*'),
                     str(SH.oneOrMorePath): ('(', ')+'), str(SH.zeroOrOnePath): ('(', ')?')}
        if len(value[1]) == 1:
            p, inner = value[1][0]
            if p == str(SH.alternativePath):
                return '(' + '|'.join(render(x) for x in inner[1]) + ')'
            if p in operators:
                before, after = operators[p]
                return before + render(inner) + after
    return '(' + ', '.join(render(x) for x in value) + ')'


class _Extractor:
    def __init__(self, graph):
        self.g = graph
        try:
            self.nf = _NormalForm(graph)
        except ValueError as exc:
            if str(exc) != 'SPARQL shapesGraph introspection is unsupported':
                raise
            # The proof canonicalizer rejects introspection document-wide. GCM
            # instead reports SPARQL as unsupported and retains unrelated atoms.
            # Query bodies never become GCM atoms. Keep the original graph for
            # content/currentShape checks after building its structural inventory.
            inventory_graph = Graph()
            for s, p, o in graph:
                if p not in (SH.select, SH.ask):
                    inventory_graph.add((s, p, o))
            self.nf = _NormalForm(inventory_graph)
            self.nf.g = graph
        self.result = Extraction()
        self.seen_coverage = set()
        self.known = {str(p) for p in KNOWN}

    def record(self, category, node, target=None, path=FOCUS, predicate=None, reason=None, value=None):
        item = {'category': category, 'subject': str(node), 'target': render(target) if target else None,
                'path': render(path), 'predicate': str(predicate) if predicate else None, 'reason': reason,
                'value': value.n3() if value is not None else None}
        key = repr(item)
        if key not in self.seen_coverage:
            self.seen_coverage.add(key)
            self.result.coverage.append(item)

    def inactive(self, node):
        return any(term(v) == ('boolean', True) for v in self.g.objects(node, SH.deactivated))

    def inspect(self, node, target=None, path=FOCUS, seen=frozenset()):
        if node in seen:
            self.record('UNSUPPORTED_IDENTITY', node, target, path, reason='recursive shape identity')
            return False
        if self.inactive(node):
            self.record('DEACTIVATED', node, target, path)
            return True
        safe = True
        for p, obj in self.g.predicate_objects(node):
            if p in ANNOTATIONS:
                self.record('NON_VALIDATING', node, target, path, p, value=obj)
            elif p in (SH.sparql, SH.target):
                self.record('UNSUPPORTED', node, target, path, p, value=obj)
                safe = False
            elif p not in KNOWN:
                if p in self.nf.custom:  # a declared custom constraint component: it validates, GCM cannot compare it
                    self.record('UNSUPPORTED', node, target, path, p, 'custom constraint component parameter', obj)
                    safe = False
                elif str(p).startswith(str(SH)):
                    self.record('UNRECOGNIZED', node, target, path, p, value=obj)
                    safe = False
                else:  # outside SHACL (rdfs:subClassOf, owl:versionInfo, ...): no validation effect, listed
                    self.record('NON_SHACL', node, target, path, p, 'outside SHACL: no validation effect', obj)
        if self.nf.identity(node) and (any(p in self.nf.custom for p in self.g.predicates(node)) or
                not all(t in (SH.NodeShape, SH.PropertyShape, RDFS.Class, OWL.Class)
                        for t in self.g.objects(node, RDF.type))):
            self.record('UNSUPPORTED_IDENTITY', node, target, path, reason='typed or custom-parameter shape identity')
            safe = False
        if node in self.nf.cycles or node in self.nf.qualified_identity or self.nf.current(node):
            self.record('UNSUPPORTED_IDENTITY', node, target, path, reason='normal-form identity sensitivity')
            safe = False
        for child in self.nf.children(node):
            # SPARQL bodies are covered by the unsupported constraint, not shapes.
            if (node, SH.sparql, child) in self.g:
                continue
            child_path = path
            if path == FOCUS and (node, SH.property, child) in self.g:
                child_paths = list(self.g.objects(child, SH.path))
                if len(child_paths) == 1:
                    child_path = self.path(child_paths[0])
            if not self.inspect(child, target, child_path, seen | {node}):
                safe = False
        return safe

    def normalize(self, value, predicate=None):
        if not isinstance(value, tuple):
            return value
        if value[0] in ('I', 'L'):
            obj = URIRef(value[1]) if value[0] == 'I' else Literal(
                value[1], datatype=URIRef(value[2]) if value[2] else None, lang=value[3] or None)
            return term(obj, str(predicate).split('#')[-1] if predicate else None)
        if value[0] in ('cycle', 'structural-cycle', 'B'):
            raise ValueError('identity-dependent recursive content')
        if value[0] == 'shape':
            # Identity is checked separately; shape names never enter an atom.
            pairs = value[2]
            if any(p == str(SH.deactivated) and self.normalize(v) == ('boolean', True) for p, v in pairs):
                return ('inactive',)
            # Non-SHACL metadata on a referenced shape validates nothing: it never enters the canonical content.
            return ('shape', tuple(sorted(((p, self.normalize(v, p)) for p, v in pairs
                                          if p not in {str(SH.deactivated), *map(str, TARGETS)}
                                          and (p.startswith(str(SH)) or p in self.known
                                               or URIRef(p) in self.nf.custom)), key=repr)))
        if value[0] == 'structure':
            return ('structure', tuple((p, self.normalize(v, p)) for p, v in value[1]))
        if value[0] in ('list', 'sequence'):
            values = tuple(self.normalize(v) for v in value[1])
            if predicate in map(str, (SH['in'], SH.languageIn, SH.ignoredProperties)):
                return frozenset(values)
            if predicate in map(str, (SH['or'], SH.xone, SH['and'], SH.alternativePath)):
                # Preserve multiplicity, particularly for xone.
                values = tuple(sorted(values, key=repr))
            return (value[0], values)
        return tuple(self.normalize(v) for v in value)

    def path(self, value):
        result = self.normalize(self.nf.structure(value, ())) if isinstance(value, BNode) else term(value)
        return result

    def composite(self, node):
        return self.normalize(self.nf.content(node))

    def measurable(self, node, target, path, predicate, compute):
        """compute(), or None with the construct listed as UNSUPPORTED when its RDF is malformed (a list that is not an
        RDF list): one malformed construct never hides the rest of the document."""
        try:
            return compute()
        except ValueError as exc:
            self.record('UNSUPPORTED', node, target, path, predicate, f'malformed {predicate.n3()} content: {exc}')
            return None

    def splittable(self, node):
        return not self.nf.unsplittable(node) and not any(self.g.objects(node, SH.severity))

    def flattenable(self, operands, severities, property_scope):
        """Conjunction operands compared by their own components: splittable, no severity of their own or around
        them, and no path or nested property that would re-scope them inside a property scope."""
        return severities == (term(SH.Violation),) and all(
            self.splittable(v) and not (property_scope and (any(self.g.objects(v, SH.path)) or
                                                          any(self.g.objects(v, SH.property)))) for v in operands)

    def emit(self, node, target, path, component, value, severities, original=None):
        for severity in severities:
            atom = (target, path, component, value, severity)
            self.result.atoms.add(atom)
            if original is not None:
                self.result.diagnostics.setdefault(atom, set()).add(original)

    def scope(self, node, target, path=FOCUS, property_scope=False):
        if self.inactive(node):
            self.record('DEACTIVATED', node, target, path)
            return
        paths = list(self.g.objects(node, SH.path))
        if len(paths) > 1:
            raise ValueError('multiple sh:path values')
        if paths:
            path = self.path(paths[0])
            property_scope = True
        if path != FOCUS:
            self.result.paths.add((target, path))
        severities = tuple(term(v) for v in self.g.objects(node, SH.severity)) or (term(SH.Violation),)
        self.inspect(node, target, path)
        for p, obj in self.g.predicate_objects(node):
            name = str(p).removeprefix(str(SH))
            if name in SIMPLE:
                if name in ('in', 'languageIn'):
                    value = self.measurable(node, target, path, p,
                                            lambda obj=obj: frozenset(term(v) for v in self.nf.members(obj)))
                    if value is None:
                        continue
                elif name == 'pattern':
                    flags = tuple(sorted((term(v) for v in self.g.objects(node, SH.flags)), key=repr))
                    value = (term(obj), flags)
                else:
                    try:
                        value = term(obj, name)
                    except ValueError as exc:
                        if not isinstance(obj, BNode):
                            raise
                        self.record('UNSUPPORTED_IDENTITY', node, target, path, p, str(exc))
                        continue
                self.emit(node, target, path, name, value, severities, obj.n3())
            elif p == SH.property:
                if not property_scope:
                    self.scope(obj, target)
                elif self.inspect(obj, target, path):
                    value = self.measurable(node, target, path, p, lambda obj=obj: self.composite(obj))
                    if value is not None:
                        self.emit(node, target, path, 'property', value, severities)
            elif p == SH['and'] or (p == SH.node and self.flattenable([obj], severities, property_scope)):
                # sh:node S means exactly sh:and (S): both flatten under the same conditions.
                operands = list(self.nf.members(obj)) if p == SH['and'] else [obj]
                if self.flattenable(operands, severities, property_scope):
                    for v in operands:
                        self.scope(v, target, path, property_scope)
                elif all(self.inspect(v, target, path) for v in operands):
                    value = self.measurable(node, target, path, p, lambda operands=operands: tuple(
                        sorted((self.composite(v) for v in operands), key=repr)))
                    if value is not None:
                        self.emit(node, target, path, 'and', value, severities)
            elif p in (SH['or'], SH.xone):
                operands = list(self.nf.members(obj))
                if all(self.inspect(v, target, path) for v in operands):
                    value = self.measurable(node, target, path, p, lambda operands=operands: tuple(
                        sorted((self.composite(v) for v in operands), key=repr)))
                    if value is not None:
                        self.emit(node, target, path, name, value, severities)
            elif p in (SH.node, SH['not']):
                if self.inspect(obj, target, path):
                    value = self.measurable(node, target, path, p, lambda obj=obj: self.composite(obj))
                    if value is not None:
                        self.emit(node, target, path, name, value, severities)
            elif p == SH.closed:
                if term(obj) == ('boolean', True):
                    allowed = {term(v) for prop in self.g.objects(node, SH.property)
                               for v in self.g.objects(prop, SH.path) if isinstance(v, URIRef)}
                    ignored = self.measurable(node, target, FOCUS, SH.ignoredProperties, lambda: {
                        term(v) for head in self.g.objects(node, SH.ignoredProperties) for v in self.nf.members(head)})
                    if ignored is None:  # the allowed set is unknown: the closure is listed, never guessed
                        continue
                    self.emit(node, target, FOCUS, 'closed', frozenset(allowed | ignored), severities)
                else:
                    self.record('NON_VALIDATING', node, target, path, p, 'closed false', value=obj)
        group = [(p, o) for p, o in self.g.predicate_objects(node) if str(p).removeprefix(str(SH)) in QUALIFIED]
        if group and self.inspect(node, target, path):
            value = self.measurable(node, target, path, SH.qualifiedValueShape, lambda: tuple(sorted(
                ((str(p), self.composite(o) if p == SH.qualifiedValueShape else term(o, str(p).split('#')[-1]))
                 for p, o in group), key=repr)))
            if value is not None:
                self.emit(node, target, path, 'qualified', value, severities)

    def run(self):
        shapes = self.nf.shapes | set(self.g.subjects(SH.target, None))
        # A class is an implicit-target shape only when it carries SHACL content: an ontology class declared in the
        # document (rdf:type and annotations alone) is not a shape and gives no target.
        shacl = KNOWN - ANNOTATIONS - {RDF.type}
        shapes |= {s for s, _, o in self.g.triples((None, RDF.type, None)) if o in (RDFS.Class, OWL.Class)
                   and any(p in shacl for p in self.g.predicates(s))}
        for node in sorted(shapes, key=str):
            targets = {(kind, term(o)) for p, kind in TARGETS.items() for o in self.g.objects(node, p)}
            if any(t in (RDFS.Class, OWL.Class) for t in self.g.objects(node, RDF.type)):
                targets.add(('class', term(node)))
            if self.inactive(node):
                self.record('DEACTIVATED', node)
                continue
            if not targets:
                if node not in self.nf.referenced:
                    if not any(self.g.objects(node, SH.target)):
                        self.record('INERT', node)
                    self.inspect(node)
                continue
            self.result.targets.update(targets)
            for target in sorted(targets, key=repr):
                self.scope(node, target)
        self.result.coverage.sort(key=repr)
        return self.result


def extract(graph):
    """Project a parsed graph; errors never masquerade as successful empty sets."""
    try:
        return _Extractor(graph).run()
    except (ValueError, TypeError, RecursionError, InvalidOperation) as exc:
        return Extraction(status='error', error=str(exc))


def from_text(text):
    """Parse Turtle offline. None is an absent prediction; empty text is empty RDF."""
    if text is None:
        return Extraction(status='no_prediction')
    try:
        graph = Graph().parse(data=text, format='turtle')
    except Exception as exc:
        return Extraction(status='unparseable', error=str(exc))
    return extract(graph)
