"""Final SHACL document structure and readability.

    python -B tests/unit/composition/test_document_presentation.py

Deterministic contract only: the rewrites and their refusals, the independent verifier's equivalence rule and its
negative cases, real pySHACL validation of positive and negative data graphs (secondary evidence, never a proof), node
consolidation, derived names, the composed Turtle's comments and the documentation filter. Scripted plans
(``composer_models.default_plan``) stand in for the composer's model: nothing here measures a real model.
"""
import copy
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from rdflib import BNode, Graph, Literal, Namespace, RDF, RDFS, SH, URIRef, XSD  # noqa: E402
from pyshacl import validate  # noqa: E402

from tests.support.composer_models import PlanComposer, default_plan  # noqa: E402
from text2shacl.composition.document_composer import DocumentComposerAgent  # noqa: E402
from text2shacl.shacl.annotation import annotated_turtle, composed_header, status_line  # noqa: E402
from text2shacl.shacl.composition import (  # noqa: E402
    Contribution, compose_document, composition_inventory, validate_plan)
from text2shacl.shacl.document_blocks import composed_blocks  # noqa: E402
from text2shacl.shacl.documentation import documentation_sources, documentation_terms, unsupported_annotations  # noqa: E402
from text2shacl.shacl.presentation import normalize_contribution  # noqa: E402
from text2shacl.shacl.profiles import generated_iris, meta_results  # noqa: E402
from text2shacl.shacl.semantic_equivalence import equivalence_problems  # noqa: E402

CHECKS = []
EX = Namespace('http://example.org/onto#')
NS = 'http://example.org/shapes/'
PREFIX = f'@prefix sh: <{SH}> . @prefix ex: <{EX}> . @prefix xsd: <{XSD}> . @prefix s: <{NS}> . ' \
         f'@prefix rdf: <{RDF}> . @prefix rdfs: <{RDFS}> . '


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def contribution(key, turtle, partition=''):
    """A contribution as Text2SHACL's compilers emit it: root s:R-<key>, every generated IRI named from it."""
    root = NS + 'R-' + key
    g = Graph().parse(data=PREFIX + turtle.replace('ROOT', f'<{root}>').replace('R:', f'{NS}R-{key}-'),
                      format='turtle')
    return Contribution(key, g, root, frozenset(generated_iris(g, root)), partition)


def conjunction(key, path, first, second, target='ex:Term', extra='', member_extra=('', '')):
    """ROOT sh:and ( P0 P1 ) on one path, with IRI list cells: Text2SHACL's Core output for 'at most one, of datatype X'."""
    return contribution(key, f"""
        ROOT a sh:NodeShape ; sh:targetClass {target} ; sh:and <R:and-0> {extra} .
        <R:and-0> rdf:first <R:o0> ; rdf:rest <R:and-1> .
        <R:and-1> rdf:first <R:o1> ; rdf:rest () .
        <R:o0> a sh:PropertyShape ; sh:path {path} ; {member_extra[0]} {first} .
        <R:o1> a sh:PropertyShape ; sh:path {path} ; {member_extra[1]} {second} .""")


def union(items):
    g = Graph()
    for c in items:
        g += c.graph
    return g


def verdicts(data, shapes):
    """pySHACL's per-focus-node verdict: (conforms, {(focus node, severity)}). The detail of a report (component,
    path, value) is deliberately not compared: flattening a conjunction makes it finer."""
    d, s = Graph(), Graph()
    d += data
    s += shapes
    conforms, report, _ = validate(d, shacl_graph=s, inference='none', advanced=True)
    # Top-level results only (sh:result): pySHACL also types its nested sh:detail results as sh:ValidationResult.
    return conforms, {(report.value(r, SH.focusNode), report.value(r, SH.resultSeverity))
                      for r in report.objects(None, SH.result)}


def term_graphs(cls=EX.Term, path=EX.flag, values=()):
    """Positive and negative data graphs: no value, one valid value, one invalid, two values, a foreign property."""
    graphs = []
    for vals in ([], [Literal(True)], [Literal('yes')], [Literal(True), Literal(False)], [EX.other]):
        g = Graph()
        g.add((EX.item, RDF.type, cls))
        for v in vals:
            g.add((EX.item, path, v))
        graphs.append(g)
    g = Graph()
    g.add((EX.item, RDF.type, cls))
    g.add((EX.item, EX.unrelated, Literal('x')))
    graphs.append(g)
    for extra in values:
        graphs.append(extra)
    return graphs


def same_verdicts(name, before, after, datasets):
    rows = [(verdicts(d, before), verdicts(d, after)) for d in datasets]
    check(name, all(a == b for a, b in rows) and any(not a[0] for a, _ in rows) and any(a[0] for a, _ in rows))


# -- A. the rewrites --------------------------------------------------------------------------------------------------

def rewrites():
    c1 = conjunction('C1', 'ex:flag', 'sh:maxCount 1', 'sh:datatype xsd:boolean')
    original = set(c1.graph)
    normalized, records = normalize_contribution(c1)
    root = URIRef(c1.root)
    check('A1. a conjunction of plain property shapes becomes direct sh:property declarations, no sh:and, no cell',
          set(normalized.graph.objects(root, SH.property)) == {URIRef(c1.root + '-o0'), URIRef(c1.root + '-o1')}
          and not list(normalized.graph.triples((None, SH['and'], None)))
          and not list(normalized.graph.triples((None, RDF.first, None))))
    check('A2. the record: APPLIED, both members lifted, both cells removed; the removed cells leave the owned set',
          records == [{'rule': 'conjunction_to_property', 'contribution': 'C1', 'shape': c1.root, 'status': 'APPLIED',
                       'lifted': [c1.root + '-o0', c1.root + '-o1'], 'kept': [],
                       'removed_cells': [c1.root + '-and-0', c1.root + '-and-1']}]
          and c1.root + '-and-0' not in normalized.owned and c1.root + '-o0' in normalized.owned)
    check('A3. the input contribution is never changed', set(c1.graph) == original)
    again, again_records = normalize_contribution(c1)
    check('A4. deterministic: the same graph, blank labels included, and the same record',
          set(again.graph) == set(normalized.graph) and again_records == records)
    check('A5. the verifier proves the rewrite on its own normal form', equivalence_problems(c1.graph, normalized.graph) == [])
    same_verdicts('A6. pySHACL: the same per-focus verdict on positive and negative data', c1.graph, normalized.graph,
                  term_graphs())

    refusals = [
        ('closed root', dict(extra='; sh:closed true ; sh:ignoredProperties ( rdf:type )'), 'scope_closed'),
        ('closed root, no ignored properties', dict(extra='; sh:closed true'), 'scope_closed'),
        ('root with ignored properties only', dict(extra='; sh:ignoredProperties ( rdf:type )'), 'scope_ignoredProperties'),
        ('root severity', dict(extra='; sh:severity sh:Warning'), 'scope_severity'),
        ('root message', dict(extra='; sh:message "m"'), 'scope_message'),
        ('root deactivated', dict(extra='; sh:deactivated false'), 'scope_deactivated'),
        ('root typed as a class', dict(extra='; a rdfs:Class'), 'scope_typed_identity'),
        ('root SPARQL bound to $currentShape', dict(extra='; sh:sparql [ sh:select "SELECT $this WHERE { FILTER(STR($currentShape) = \'x\') }" ]'),
         'scope_current_shape'),
    ]
    for label, kwargs, reason in refusals:
        c = conjunction('X', 'ex:flag', 'sh:maxCount 1', 'sh:datatype xsd:boolean', **kwargs)
        n, r = normalize_contribution(c)
        kept = list(n.graph.objects(URIRef(c.root), SH['and']))
        check(f'A7. refused, {label}: the conjunction is kept and the reason recorded ({reason})',
              kept and [x['status'] for x in r if x['rule'] == 'conjunction_to_property'] == ['REFUSED']
              and r[0]['reason'] == reason and not list(n.graph.objects(URIRef(c.root), SH.property)))
    for label, extra, reason in (('severity', ('sh:severity sh:Warning ;', ''), 'member_severity'),
                                 ('message', ('sh:message "m" ;', ''), 'member_message'),
                                 ('deactivated', ('sh:deactivated false ;', ''), 'member_deactivated'),
                                 ('typed', ('a ex:Thing ;', ''), 'member_typed_identity'),
                                 ('target', ('sh:targetNode ex:x ;', ''), 'member_targetNode')):
        c = conjunction('M', 'ex:flag', 'sh:maxCount 1', 'sh:datatype xsd:boolean', member_extra=(extra[0], extra[1]))
        n, r = normalize_contribution(c)
        root = URIRef(c.root)
        members = [m for head in n.graph.objects(root, SH['and']) for m in n.graph.items(head)]
        check(f'A8. partial, member {label}: the plain member is lifted, the other stays in a shorter sh:and ({reason})',
              set(n.graph.objects(root, SH.property)) == {URIRef(c.root + '-o1')} and members == [URIRef(c.root + '-o0')]
              and r[0]['status'] == 'APPLIED' and r[0]['kept'] == [{'member': c.root + '-o0', 'reason': reason}]
              and all(isinstance(h, BNode) for h in n.graph.objects(root, SH['and']))
              and equivalence_problems(c.graph, n.graph) == [])
    shared = conjunction('S', 'ex:flag', 'sh:maxCount 1', 'sh:datatype xsd:boolean')
    shared.graph.add((URIRef(NS + 'R-S-other'), SH.node, URIRef(shared.root + '-o0')))
    n, r = normalize_contribution(shared)
    check('A9. a member referenced elsewhere stays in the conjunction (member_referenced_elsewhere)',
          r[0]['kept'] == [{'member': shared.root + '-o0', 'reason': 'member_referenced_elsewhere'}])
    mixed = contribution('N', """
        ROOT a sh:NodeShape ; sh:targetClass ex:Term ; sh:and ( <R:o0> <R:o1> ) .
        <R:o0> a sh:NodeShape ; sh:nodeKind sh:IRI .
        <R:o1> a sh:PropertyShape ; sh:path ex:flag ; sh:minCount 1 .""")
    n, r = normalize_contribution(mixed)
    check('A10. a node-shape operand is not a property: it stays in sh:and; the property operand is lifted',
          r[0]['kept'] == [{'member': mixed.root + '-o0', 'reason': 'member_not_a_property_shape'}]
          and set(n.graph.objects(URIRef(mixed.root), SH.property)) == {URIRef(mixed.root + '-o1')}
          and equivalence_problems(mixed.graph, n.graph) == [])
    for op in ('or', 'xone'):
        c = contribution('L' + op, f"""ROOT a sh:NodeShape ; sh:targetClass ex:Term ; sh:{op} <R:{op}-0> .
            <R:{op}-0> rdf:first <R:o0> ; rdf:rest <R:{op}-1> . <R:{op}-1> rdf:first <R:o1> ; rdf:rest () .
            <R:o0> a sh:PropertyShape ; sh:path ex:flag ; sh:minCount 1 .
            <R:o1> a sh:PropertyShape ; sh:path ex:other ; sh:minCount 1 .""")
        n, r = normalize_contribution(c)
        check(f'A11. sh:{op} is never rewritten as properties; only its owned IRI cells become blank nodes',
              not list(n.graph.objects(URIRef(c.root), SH.property)) and
              [x['rule'] for x in r] == ['anonymous_list_cells'] and
              all(isinstance(h, BNode) for h in n.graph.objects(URIRef(c.root), SH[op])) and
              equivalence_problems(c.graph, n.graph) == [])
    nested = contribution('Nested', """
        ROOT a sh:NodeShape ; sh:targetClass ex:Term ; sh:property <R:p> .
        <R:p> a sh:PropertyShape ; sh:path ex:link ; sh:node <R:n> .
        <R:n> a sh:NodeShape ; sh:and ( <R:a> <R:b> ) .
        <R:a> a sh:PropertyShape ; sh:path ex:flag ; sh:minCount 1 .
        <R:b> a sh:PropertyShape ; sh:path ex:flag ; sh:datatype xsd:boolean .""")
    n, r = normalize_contribution(nested)
    data = []
    for vals in ([], [Literal(True)], [Literal('x')]):
        g = Graph()
        g.add((EX.item, RDF.type, EX.Term))
        g.add((EX.item, EX.link, EX.linked))
        for v in vals:
            g.add((EX.linked, EX.flag, v))
        data.append(g)
    check('A12. a nested node shape (under sh:node) is rewritten the same way and verified',
          set(n.graph.objects(URIRef(nested.root + '-n'), SH.property)) == {URIRef(nested.root + '-a'), URIRef(nested.root + '-b')}
          and equivalence_problems(nested.graph, n.graph) == [])
    same_verdicts('A13. pySHACL: the nested rewrite keeps every verdict', nested.graph, n.graph, data)
    malformed = conjunction('Bad', 'ex:flag', 'sh:maxCount 1', 'sh:datatype xsd:boolean')
    malformed.graph.add((URIRef(malformed.root + '-and-1'), RDFS.comment, Literal('a cell with a comment')))
    n, r = normalize_contribution(malformed)
    check('A14. a list whose cell carries anything but rdf:first/rdf:rest is left as it is (malformed_list)',
          r[0]['reason'] == 'malformed_list' and set(n.graph) == set(malformed.graph))


# -- B. list cells ------------------------------------------------------------------------------------------------------

def cells():
    c = contribution('In', """ROOT a sh:NodeShape ; sh:targetClass ex:Term ; sh:property <R:p> .
        <R:p> a sh:PropertyShape ; sh:path ex:status ; sh:in <R:c0-0> .
        <R:c0-0> rdf:first ex:a ; rdf:rest <R:c0-1> . <R:c0-1> rdf:first ex:b ; rdf:rest () .""")
    n, r = normalize_contribution(c)
    head = n.graph.value(URIRef(c.root + '-p'), SH['in'])
    check('B1. owned IRI cells of sh:in become blank nodes; the members and their order are kept; verified',
          isinstance(head, BNode) and list(n.graph.items(head)) == [EX.a, EX.b]
          and c.root + '-c0-0' not in n.owned and equivalence_problems(c.graph, n.graph) == [])
    turtle = annotated_turtle([([], n.graph)], [], {'sh': str(SH), 'ex': str(EX), 's': NS})
    check('B2. the Turtle shows a collection', 'sh:in ( ex:a ex:b )' in turtle)
    mentioned = contribution('Mention', """ROOT a sh:NodeShape ; sh:targetClass ex:Term ; sh:property <R:p> .
        <R:p> a sh:PropertyShape ; sh:path ex:status ; sh:in <R:c0-0> ; rdfs:comment "see R:c0-0" .
        <R:c0-0> rdf:first ex:a ; rdf:rest () .""")
    n, r = normalize_contribution(mentioned)
    check('B3. a cell whose IRI a literal mentions keeps its IRI (cell_not_owned_or_mentioned)',
          r and r[0]['status'] == 'REFUSED' and r[0]['reason'] == 'cell_not_owned_or_mentioned'
          and set(n.graph) == set(mentioned.graph))
    foreign = Graph().parse(data=PREFIX + f"""<{NS}R-F> a sh:NodeShape ; sh:targetClass ex:Term ;
        sh:property <{NS}R-F-p> . <{NS}R-F-p> sh:path ex:status ; sh:in ex:cell . ex:cell rdf:first ex:a ; rdf:rest () .""",
                            format='turtle')
    n, r = normalize_contribution(Contribution('F', foreign, NS + 'R-F', frozenset(generated_iris(foreign, NS + 'R-F'))))
    value = contribution('Hv', """ROOT a sh:NodeShape ; sh:targetNode ex:x ; sh:property <R:p> .
        <R:p> sh:path ex:p ; sh:hasValue <R:l> . <R:l> rdf:first ex:a ; rdf:rest () .""")
    nv, rv = normalize_contribution(value)
    check('B5. a list used as a value (sh:hasValue) is an RDF term: never anonymized; composition stays possible',
          set(nv.graph) == set(value.graph) and rv == []
          and compose_document([value], default_plan(composition_inventory([value], NS)), NS) is not None)
    cycle = contribution('Cy', """ROOT a sh:NodeShape ; sh:targetNode ex:x ; sh:and ( <R:p> ) .
        <R:p> sh:path ex:p ; sh:node <R:c> . <R:c> sh:node <R:c> .""")
    nc, rc = normalize_contribution(cycle)
    # (Renaming shapes on a cycle is refused by the verifier, as before this change: a pre-existing limitation.)
    check('B6. a member leading into a cycle is not lifted (the verifier keeps it by identity): the graph is unchanged',
          rc[0]['status'] == 'REFUSED' and rc[0]['reason'] == 'scope_cycle' and set(nc.graph) == set(cycle.graph))
    check('B4. a cell Text2SHACL does not own is never renamed', (EX.cell, RDF.first, EX.a) in n.graph and r[0]['status'] == 'REFUSED')


# -- C. the verifier's negative cases -------------------------------------------------------------------------------------

def verifier():
    def lifted(c):
        g = Graph()
        g += c.graph
        root = URIRef(c.root)
        head = g.value(root, SH['and'])
        members = list(g.items(head))
        g.remove((root, SH['and'], head))
        for cell in [URIRef(c.root + '-and-0'), URIRef(c.root + '-and-1')]:
            g.remove((cell, None, None))
        for m in members:
            g.add((root, SH.property, m))
        return g
    closed = conjunction('Closed', 'ex:flag', 'sh:maxCount 1', 'sh:datatype xsd:boolean',
                         extra='; sh:closed true ; sh:ignoredProperties ( rdf:type )')
    forced = lifted(closed)
    check('C1. a lifted conjunction under a closed root is refused by the verifier', equivalence_problems(closed.graph, forced) != [])
    closed_only = conjunction('ClosedOnly', 'ex:flag', 'sh:maxCount 1', 'sh:datatype xsd:boolean', extra='; sh:closed true')
    check('C1b. the same with sh:closed alone (no sh:ignoredProperties)',
          equivalence_problems(closed_only.graph, lifted(closed_only)) != [])
    data = Graph()
    data.add((EX.item, RDF.type, EX.Term))
    data.add((EX.item, EX.flag, Literal(True)))
    check('C2. pySHACL shows why: the closed root accepts ex:flag only once it is declared through sh:property',
          verdicts(data, closed.graph)[0] is False and verdicts(data, forced)[0] is True)
    warning = conjunction('Warn', 'ex:flag', 'sh:maxCount 1', 'sh:datatype xsd:boolean',
                          member_extra=('sh:severity sh:Warning ;', ''))
    forced = lifted(warning)
    check('C3. lifting a member with its own severity is refused', equivalence_problems(warning.graph, forced) != [])
    two = Graph()
    two.add((EX.item, RDF.type, EX.Term))
    two.add((EX.item, EX.flag, Literal(True)))
    two.add((EX.item, EX.flag, Literal(False)))
    check('C4. pySHACL shows why: the failure is a Violation as a conjunct, a Warning as a property',
          verdicts(two, warning.graph)[1] != verdicts(two, forced)[1])
    root_warning = conjunction('RootWarn', 'ex:flag', 'sh:maxCount 1', 'sh:datatype xsd:boolean',
                               extra='; sh:severity sh:Warning')
    check('C5. lifting under a root with a severity is refused', equivalence_problems(root_warning.graph, lifted(root_warning)) != [])
    plain = conjunction('Plain', 'ex:flag', 'sh:maxCount 1', 'sh:datatype xsd:boolean')
    dropped = lifted(plain)
    dropped.remove((URIRef(plain.root), SH.property, URIRef(plain.root + '-o1')))
    check('C6. a conjunct dropped instead of lifted is refused', equivalence_problems(plain.graph, dropped) != [])
    changed = lifted(plain)
    changed.remove((URIRef(plain.root + '-o0'), SH.maxCount, Literal(1)))
    changed.add((URIRef(plain.root + '-o0'), SH.maxCount, Literal(2)))
    check('C7. a lifted conjunct whose content changed is refused', equivalence_problems(plain.graph, changed) != [])
    referenced = conjunction('Ref', 'ex:flag', 'sh:maxCount 1', 'sh:datatype xsd:boolean')
    referenced.graph.add((URIRef(NS + 'Elsewhere'), SH.node, URIRef(referenced.root + '-o0')))
    forced = lifted(referenced)
    check('C8. lifting a conjunct referenced elsewhere is refused (it would change that shape\'s references)',
          equivalence_problems(referenced.graph, forced) != [])
    # The reverse direction too: a property becoming a conjunct is the same equivalence, and is accepted.
    # review: two unsound cases of the first version (the verifier accepted them), now refused.
    qualified = contribution('Qd', """ROOT a sh:NodeShape ; sh:targetNode ex:x ; sh:and ( <R:p> ) ; sh:property <R:q> .
        <R:p> sh:path ex:p ; sh:qualifiedValueShape <R:v> ; sh:qualifiedMinCount 1 .
        <R:q> sh:path ex:p ; sh:qualifiedValueShape <R:w> ; sh:qualifiedMinCount 1 ; sh:qualifiedValueShapesDisjoint true .
        <R:v> sh:class ex:A . <R:w> sh:class ex:A .""")
    data = Graph().parse(data=PREFIX + 'ex:x ex:p ex:y . ex:y a ex:A .', format='turtle')
    forced = Graph()
    forced += qualified.graph
    head = forced.value(URIRef(qualified.root), SH['and'])
    forced.remove((URIRef(qualified.root), SH['and'], head))
    forced.remove((head, None, None))
    forced.add((URIRef(qualified.root), SH.property, URIRef(qualified.root + '-p')))
    n, r = normalize_contribution(qualified)
    check('C10. qualified-disjoint siblings: pySHACL shows the lifted form differs; rewriter and verifier refuse it',
          verdicts(data, qualified.graph)[0] is True and verdicts(data, forced)[0] is False
          and equivalence_problems(qualified.graph, forced) != [] and set(n.graph) == set(qualified.graph))
    nested = contribution('Np', """ROOT a sh:NodeShape ; sh:targetNode ex:x ; sh:and ( <R:p> ) .
        <R:p> sh:path ex:p ; sh:property <R:r> .
        <R:r> sh:path ex:q ; sh:minCount 1 ; sh:severity sh:Warning .""")
    data = Graph().parse(data=PREFIX + 'ex:x ex:p ex:y .', format='turtle')
    forced = Graph()
    forced += nested.graph
    head = forced.value(URIRef(nested.root), SH['and'])
    forced.remove((URIRef(nested.root), SH['and'], head))
    forced.remove((head, None, None))
    forced.add((URIRef(nested.root), SH.property, URIRef(nested.root + '-p')))
    n, r = normalize_contribution(nested)
    check('C11. a conjunct with nested sh:property: pySHACL reports another focus node and severity once lifted; '
          'rewriter (member_nested_property) and verifier refuse it',
          verdicts(data, nested.graph)[1] == {(EX.x, SH.Violation)} and verdicts(data, forced)[1] == {(EX.y, SH.Warning)}
          and equivalence_problems(nested.graph, forced) != []
          and r[0]['kept'] == [{'member': nested.root + '-p', 'reason': 'member_nested_property'}])
    check('C9. the rule is symmetric: a plain sh:property restated as a conjunct is equivalent',
          equivalence_problems(lifted(plain), plain.graph) == [])


# -- D. epo-10 end to end, and consolidation ---------------------------------------------------------------------------------

def epo10():
    c1 = conjunction('C1', 'ex:isRequired', 'sh:maxCount 1', 'sh:datatype xsd:boolean', target='ex:SecurityTerm')
    c2 = conjunction('C2', 'ex:hasDeadline', 'sh:maxCount 1', 'sh:datatype xsd:dateTime', target='ex:SecurityTerm')
    items = [Contribution(c.key, c.graph, c.root, c.owned, 'Review') for c in (c1, c2)]
    inventory = composition_inventory(items, NS)
    plan = default_plan(inventory)
    result = compose_document(items, plan, NS)
    g = result.graph
    nodes = sorted(set(g.subjects(RDF.type, SH.NodeShape)))
    props = sorted(set(g.subjects(RDF.type, SH.PropertyShape)))
    check('D1. epo-10: the inventory now exposes the conjuncts as property shapes (two per constraint)',
          [len(c['property_shapes']) for c in inventory['constraints']] == [2, 2] and not inventory['nested_shapes'])
    check('D2. epo-10: one NodeShape on the target, two named PropertyShapes, sh:maxCount 1 and sh:datatype together '
          'on each, no sh:and, no list cell',
          len(nodes) == 1 and (nodes[0], SH.targetClass, EX.SecurityTerm) in g and len(props) == 2
          and all(isinstance(p, URIRef) for p in props)
          and set(g.objects(nodes[0], SH.property)) == set(props)
          and all({x for x, _ in g.predicate_objects(p)} >= {SH.maxCount, SH.datatype, SH.path} for p in props)
          and not list(g.triples((None, SH['and'], None))) and not list(g.triples((None, RDF.first, None))))
    check('D3. epo-10: every internal conjunct maps to its public PropertyShape (Review anchors stay resolvable)',
          all(result.iri_map.get(c.root + suffix) in map(str, props) for c in (c1, c2) for suffix in ('-o0', '-o1'))
          and all(c.root + '-and-0' not in result.iri_map for c in (c1, c2)))
    check('D4. epo-10: the composition reports both rewrites', [n['status'] for n in result.normalizations] == ['APPLIED', 'APPLIED']
          and result.report()['normalizations'] == result.normalizations)
    data = []
    for flag, deadline in (([], []), ([Literal(True)], [Literal('2024-01-01T00:00:00', datatype=XSD.dateTime)]),
                           ([Literal('yes')], []), ([Literal(True), Literal(False)], []),
                           ([], [Literal('soon')]), ([], [Literal('2024-01-01T00:00:00', datatype=XSD.dateTime)] * 1 +
                                                     [Literal('2025-01-01T00:00:00', datatype=XSD.dateTime)])):
        d = Graph()
        d.add((EX.item, RDF.type, EX.SecurityTerm))
        for v in flag:
            d.add((EX.item, EX.isRequired, v))
        for v in deadline:
            d.add((EX.item, EX.hasDeadline, v))
        data.append(d)
    same_verdicts('D5. epo-10 pySHACL: same verdicts as the internal document on positive and negative data',
                  union(items), g, data)
    check('D6. epo-10: SHACL-SHACL valid', not meta_results(g))


def consolidation():
    def node(key, body, partition=''):
        return contribution(key, f'ROOT a sh:NodeShape ; sh:targetClass ex:Term ; {body} .', partition)
    a = node('A', 'sh:nodeKind sh:IRI')
    b = contribution('B', """ROOT a sh:NodeShape ; sh:targetClass ex:Term ; sh:property <R:p> .
        <R:p> a sh:PropertyShape ; sh:path ex:flag ; sh:maxCount 1 .""")
    inv = composition_inventory([a, b], NS)
    check('E1. a node-level sh:nodeKind no longer blocks consolidation', all(not c['consolidation_blockers'] for c in inv['constraints']))
    result = compose_document([a, b], default_plan(inv), NS)
    data = []
    for subject in (EX.item, BNode('x')):
        for vals in ([], [Literal(1), Literal(2)]):
            d = Graph()
            d.add((subject, RDF.type, EX.Term))
            for v in vals:
                d.add((subject, EX.flag, v))
            data.append(d)
    check('E2. consolidated into one NodeShape', len(result.groups) == 1 and result.groups[0]['consolidated'])
    same_verdicts('E3. pySHACL: consolidation keeps every verdict', union([a, b]), result.graph, data)
    conflict = [node('A', 'sh:nodeKind sh:IRI'), node('B', 'sh:nodeKind sh:BlankNode')]
    plan = {'node_shapes': [{'name': 'TermShape', 'constraints': ['A', 'B'], 'property_shapes': [], 'annotations': []}]}
    codes = {p['code'] for p in validate_plan(conflict, plan, NS)}
    check('E4. conflicting single-valued node parameters are refused (node_value_conflict)', 'node_value_conflict' in codes)
    check('E5. the test model does not propose it', len(default_plan(composition_inventory(conflict, NS))['node_shapes']) == 2)
    flags = [node('A', 'sh:pattern "^a"'), node('B', 'sh:pattern "^a" ; sh:flags "i"')]
    codes = {p['code'] for p in validate_plan(flags, plan, NS)}
    check('E6. a pattern consolidated with other flags is refused (node_value_conflict)', 'node_value_conflict' in codes)
    props = [contribution(k, f"""ROOT a sh:NodeShape ; sh:targetClass ex:Term ; sh:property <R:p> .
        <R:p> a sh:PropertyShape ; sh:path ex:flag ; {body} .""") for k, body in (('P', 'sh:pattern "^a"'),
                                                                                   ('Q', 'sh:pattern "^a" ; sh:flags "i"'))]
    merged = {'node_shapes': [{'name': 'TermShape', 'constraints': ['P', 'Q'], 'annotations': [],
                               'property_shapes': [{'name': 'TermFlag', 'sources': ['P:P1', 'Q:P1'], 'annotations': []}]}]}
    check('E7. merging property shapes with a pattern and other flags is refused (single_value_conflict)',
          'single_value_conflict' in {p['code'] for p in validate_plan(props, merged, NS)})
    for label, body, code in (('severity', 'sh:severity sh:Warning', 'node_level_component'),
                              ('message', 'sh:message "m"', 'node_level_component'),
                              ('deactivated', 'sh:deactivated true', 'node_level_component'),
                              ('closed', 'sh:closed true', 'closed_shape')):
        items = [node('A', 'sh:nodeKind sh:IRI'), node('B', body)]
        check(f'E8. a node-level {label} still blocks consolidation ({code})',
              code in composition_inventory(items, NS)['constraints'][1]['consolidation_blockers'])
    review = [node('A', 'sh:nodeKind sh:IRI'), node('B', 'sh:nodeKind sh:IRI', partition='Review')]
    check('E9. partitions still never mix', 'partition_mismatch' in {p['code'] for p in validate_plan(review, plan, NS)})


# -- F. names and Turtle ---------------------------------------------------------------------------------------------------

def names_and_turtle():
    c = contribution('Or', """ROOT a sh:NodeShape ; sh:targetClass ex:Term ; sh:or <R:or-0> .
        <R:or-0> rdf:first <R:o0> ; rdf:rest <R:or-1> . <R:or-1> rdf:first <R:o1> ; rdf:rest () .
        <R:o0> a sh:NodeShape ; sh:not <R:o0-o0> . <R:o0-o0> a sh:PropertyShape ; sh:path ex:flag ; sh:minCount 1 .
        <R:o1> a sh:PropertyShape ; sh:path ex:flag ; sh:node <R:o1-c0> .
        <R:o1-c0> a sh:NodeShape ; sh:class ex:Concept .""")
    result = compose_document([c], default_plan(composition_inventory([c], NS)), NS)
    public = sorted(v.removeprefix(NS) for v in result.iri_map.values())
    check('F1. concise derived names: position in the logical list, then Not / Node; no ShapeList, ListCell or Operand',
          public == ['TermShape', 'TermShapeOr1', 'TermShapeOr1Not', 'TermShapeOr2', 'TermShapeOr2Node']
          and equivalence_problems(c.graph, result.graph) == [])
    text = annotated_turtle(composed_blocks(result, [{'constraint_id': 'Or', 'status': 'READY', 'review_reasons': []}]),
                            composed_header('READY'), {'sh': str(SH), 'ex': str(EX), 's': NS})
    check('F2. READY composed document: one header line, no per-shape banner, the sh:or as a collection',
          text.startswith('# Text2SHACL status: READY (all applicable automatic Text2SHACL checks passed)\n\n@prefix')
          and [l for l in text.splitlines() if l.startswith('#')] == [text.splitlines()[0]] and 'sh:or ( s:TermShapeOr1 s:TermShapeOr2 )' in text and '\n\n\n' not in text)
    review = composed_header('REVIEW_REQUIRED', ['Constraint C3'])
    check('F3. REVIEW_REQUIRED header: one status line and the constraints without a proposal',
          review == ['# Text2SHACL status: REVIEW_REQUIRED: human review recommended; reasons and Reviews in result.json',
                     '# No usable SHACL proposal for: Constraint_C3'])
    reasons = [{'stage': 'COMPLETION', 'code': 'semantic_assumption'}] * 2 + \
              [{'stage': 'S', 'code': f'c{n}'} for n in range(4)]
    check('F4. one short status line per NodeShape to review, reasons deduplicated and bounded, counted',
          status_line('REVIEW_REQUIRED', reasons) == ['# REVIEW_REQUIRED: COMPLETION/semantic_assumption, S/c0, S/c1, +2 more']
          and status_line('READY') == [] and status_line('REVIEW_REQUIRED', [], draft=True)
          == ['# REVIEW_REQUIRED: HITL draft, not automatically checked'])
    plan = default_plan(composition_inventory([c], NS))
    plan['sections'] = [{'title': 'Empty', 'comment': None, 'node_shapes': []},
                        {'title': 'Terms', 'comment': None, 'node_shapes': ['TermShape']}]
    result = compose_document([c], plan, NS)
    text = annotated_turtle(composed_blocks(result, [{'constraint_id': 'Or', 'status': 'READY', 'review_reasons': []}]),
                            [], {'sh': str(SH), 'ex': str(EX), 's': NS})
    check('F5. an empty section is not rendered; a titled one opens its first block', '# Empty' not in text
          and '# Terms\ns:TermShape' in text)
    ors = [contribution(k, f"""ROOT a sh:NodeShape ; sh:targetClass ex:Term ; sh:or <R:or-0> .
        <R:or-0> rdf:first <R:o0> ; rdf:rest <R:or-1> . <R:or-1> rdf:first <R:o1> ; rdf:rest () .
        <R:o0> a sh:PropertyShape ; sh:path ex:{k} ; sh:minCount 1 .
        <R:o1> a sh:PropertyShape ; sh:path ex:other{k} ; sh:minCount 1 .""") for k in ('a', 'b')]
    result = compose_document(ors, default_plan(composition_inventory(ors, NS)), NS)
    public = sorted({v.removeprefix(NS) for v in result.iri_map.values()})
    check('F6. a consolidated NodeShape with several sh:or lists numbers them (Or1_1 ... Or2_2), never ambiguously',
          public == ['TermShape', 'TermShapeOr1_1', 'TermShapeOr1_2', 'TermShapeOr2_1', 'TermShapeOr2_2']
          and equivalence_problems(union(ors), result.graph) == [])


# -- G. documentation -------------------------------------------------------------------------------------------------------

ONTOLOGY = Graph().parse(data=PREFIX + """@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
    ex:SecurityTerm rdfs:label "Security Clearance Term"@en ; skos:definition "Conditions about the clearance."@en .
    ex:isRequired rdfs:label "Is security clearance required" ; rdfs:comment "Security Clearance is needed." .""",
                         format='turtle')


def documentation():
    c = conjunction('C1', 'ex:isRequired', 'sh:maxCount 1', 'sh:datatype xsd:boolean', target='ex:SecurityTerm')
    inventory = composition_inventory([c], NS)
    sources = documentation_sources(ONTOLOGY, documentation_terms(inventory))
    check('G1. documentation of the inventory\'s terms only: the target class and the path, with their tags',
          set(sources) == {str(EX.SecurityTerm), str(EX.isRequired)}
          and {'source': 'rdfs:label', 'value': 'Security Clearance Term', 'language': 'en'} in sources[str(EX.SecurityTerm)])
    plan = default_plan(inventory)
    node, prop = plan['node_shapes'][0], plan['node_shapes'][0]['property_shapes'][0]
    node['annotations'] = [{'predicate': 'rdfs:label', 'value': 'Security Clearance Term', 'language': 'en'},
                           {'predicate': 'rdfs:comment', 'value': 'NodeShape for SecurityTerm handling isRequired', 'language': None}]
    prop['annotations'] = [{'predicate': 'sh:name', 'value': 'Is  security clearance required', 'language': None},
                           {'predicate': 'sh:description', 'value': 'Security Clearance is needed.', 'language': 'en'},
                           {'predicate': 'sh:message', 'value': 'At most one value', 'language': None}]
    kept, dropped = unsupported_annotations(plan, inventory, sources)
    check('G2. supported annotations kept (verbatim up to whitespace); a structural comment, an unsupported message and '
          'a wrong language tag are dropped and reported',
          [a['value'] for a in kept['node_shapes'][0]['annotations']] == ['Security Clearance Term']
          and [a['value'] for a in kept['node_shapes'][0]['property_shapes'][0]['annotations']] == ['Is  security clearance required']
          and [d['value'] for d in dropped] == ['NodeShape for SecurityTerm handling isRequired',
                                                 'Security Clearance is needed.', 'At most one value']
          and all(d['reason'] == 'no_documentation_source' for d in dropped) and plan['node_shapes'][0]['annotations'][1])

    def agent_run(user_instructions, ontology):
        model = PlanComposer(lambda inv, _: copy.deepcopy(plan) if inv == inventory else default_plan(inv))
        agent = DocumentComposerAgent(lambda: model)
        turtle = annotated_turtle([([], c.graph)], [], {'sh': str(SH), 'ex': str(EX), 'xsd': str(XSD), 'rdf': str(RDF)})
        composition, record = agent.compose([c], 'guidance', NS, turtle, user_instructions=user_instructions,
                                            ontology=ontology)
        return composition, record, model.payloads()[0]
    composition, record, payload = agent_run((), ONTOLOGY)
    labels = set(composition.graph.objects(None, RDFS.label)) | set(composition.graph.objects(None, SH.name))
    check('G3. agent, default guidance: the payload carries the documentation and the restated Turtle (no sh:and); '
          'the delivered document holds only the supported annotations; the dropped ones are in the record',
          payload['documentation'] == sources and 'sh:and' not in payload['internal_turtle']
          and labels == {Literal('Security Clearance Term', lang='en'), Literal('Is  security clearance required')}
          and not list(composition.graph.objects(None, RDFS.comment)) and len(record['unsupported_annotations']) == 3)
    composition, record, payload = agent_run(('Add explanatory comments.',), ONTOLOGY)
    check('G4. agent, user composition instructions: nothing is filtered',
          record['unsupported_annotations'] == [] and len(list(composition.graph.objects(None, RDFS.comment))) == 1)
    composition, record, payload = agent_run((), None)
    check('G5. agent without an ontology: no documentation offered, nothing filtered (as before)',
          'documentation' not in payload and record['unsupported_annotations'] == []
          and len(list(composition.graph.objects(None, SH.message))) == 1)


def main():
    rewrites()
    cells()
    verifier()
    epo10()
    consolidation()
    names_and_turtle()
    documentation()
    failed = CHECKS.count(False)
    print(f"{len(CHECKS)} checks, {'all passed' if not failed else f'{failed} FAILED'}")
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
