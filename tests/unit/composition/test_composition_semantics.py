"""Independent verifier mutations and enumerated pySHACL agreement.

The oracle checks are secondary evidence, not a proof of soundness.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from rdflib import BNode, Graph, Literal, Namespace, RDF, RDFS, SH, URIRef, XSD  # noqa: E402
from text2shacl.shacl.semantic_equivalence import equivalence_problems  # noqa: E402
from tests.unit.composition.test_document_composition import signature  # noqa: E402

CHECKS = []
EX = Namespace('http://example.org/')
PREFIX = f'@prefix sh: <{SH}> . @prefix ex: <{EX}> . @prefix xsd: <{XSD}> . '


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def graph(body):
    return Graph().parse(data=PREFIX + body, format='turtle')


def copy(source):
    result = Graph()
    result += source
    return result


def renamed(source, mapping):
    result = Graph()
    for triple in source:
        result.add(tuple(mapping.get(t, t) for t in triple))
    return result


def data_graphs():
    graphs = []
    for values in ([], [Literal('x')], [Literal('x'), Literal('y')], [Literal(2)], [EX.other]):
        data = Graph()
        data.add((EX.item, RDF.type, EX.Book))
        for value in values:
            data.add((EX.item, EX.id, value))
            data.add((EX.item, EX.title, value))
        graphs.append(data)
    return graphs + [Graph()]


def compare(name, internal, composed, accepted):
    problems = equivalence_problems(internal, composed)
    check(name, (not problems) == accepted)
    check(name + ': feedback schema', all(set(p) == {'code', 'message', 'where'} for p in problems))
    if accepted:
        # Enumerated agreement is evidence only, never the verifier's decision.
        for n, data in enumerate(data_graphs()):
            check(name + f': pySHACL agreement {n}', signature(data, internal) == signature(data, composed))
    return problems


def mutations():
    base = graph('ex:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:property ex:P . ex:P sh:path ex:title ; sh:maxCount 1 ; sh:datatype xsd:string .')
    changed = copy(base); changed.add((EX.P, SH.minCount, Literal(1)))
    compare('exactly one title adds minCount', base, changed, False)
    check('exactly-one-title mutation changes pySHACL', signature(data_graphs()[0], base) != signature(data_graphs()[0], changed))
    changed = copy(base); changed.remove((EX.P, SH.maxCount, None))
    compare('removed maxCount', base, changed, False)
    changed = copy(base); changed.set((EX.P, SH.datatype, XSD.integer))
    compare('changed datatype', base, changed, False)
    for label, action in (('changed', 'replace'), ('added', 'add'), ('removed', 'remove')):
        changed = copy(base)
        if action != 'add': changed.remove((EX.A, SH.targetClass, EX.Book))
        if action != 'remove': changed.add((EX.A, SH.targetClass, EX.Other))
        compare(label + ' target', base, changed, False)
    changed = copy(base); changed.set((EX.P, SH.path, EX.author))
    compare('changed path', base, changed, False)
    inverse = graph('ex:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path [ sh:inversePath ex:title ] ; sh:maxCount 1 ] .')
    changed = copy(inverse); path = changed.value(None, SH.inversePath)
    for node in list(changed.subjects(SH.inversePath, path)): changed.set((node, SH.inversePath, EX.author))
    compare('changed inverse path', inverse, changed, False)
    changed = copy(base); changed.add((EX.A, SH.sparql, EX.Query)); changed.add((EX.Query, SH.select, Literal('SELECT $this WHERE { FILTER(true) }')))
    compare('added SPARQL', base, changed, False)
    sparql = copy(changed); changed = copy(sparql); changed.set((EX.Query, SH.select, Literal('SELECT $this WHERE { FILTER(false) }')))
    compare('changed select', sparql, changed, False)
    prefix = copy(sparql)
    prefix.add((EX.Query, SH.prefixes, EX.Prefixes)); prefix.add((EX.Prefixes, SH.declare, EX.Decl))
    prefix.add((EX.Decl, SH.prefix, Literal('ex'))); prefix.add((EX.Decl, SH.namespace, Literal(str(EX), datatype=XSD.anyURI)))
    changed = copy(prefix); changed.set((EX.Decl, SH.namespace, Literal('http://other.org/', datatype=XSD.anyURI)))
    compare('changed SPARQL prefixes', prefix, changed, False)
    different = graph('ex:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:class ex:Good . ex:B a sh:NodeShape ; sh:targetClass ex:Other ; sh:class ex:Bad .')
    compare('different target consolidation', different, renamed(different, {EX.B: EX.A}), False)
    for predicate in ('or', 'and', 'xone'):
        logic = graph(f'ex:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:{predicate} ( [ sh:class ex:Good ] [ sh:class ex:Other ] ) .')
        changed = copy(logic)
        operand = next(changed.subjects(SH['class'], EX.Other)); changed.set((operand, SH['class'], EX.Bad))
        compare('changed ' + predicate + ' operand', logic, changed, False)
        changed = copy(logic); head = changed.value(EX.A, SH[predicate]); next_cell = changed.value(head, RDF.rest)
        changed.set((head, RDF.rest, RDF.nil)); changed.remove((next_cell, None, None))
        # Remove the orphan too, to ensure the list itself is compared.
        changed.remove((operand, None, None))
        compare('dropped ' + predicate + ' member', logic, changed, False)
    changed = copy(base); changed.add((EX.A, SH.closed, Literal(True)))
    compare('closed added', base, changed, False)
    closed = graph('ex:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:closed true ; sh:ignoredProperties ( ex:ignored ) .')
    changed = copy(closed); cell = changed.value(EX.A, SH.ignoredProperties); changed.set((cell, RDF.first, EX.otherIgnored))
    compare('ignored properties changed', closed, changed, False)
    for node in (EX.A, EX.P):
        changed = copy(base); changed.add((node, SH.severity, SH.Warning))
        compare('changed severity ' + str(node), base, changed, False)
        changed = copy(base); changed.add((node, SH.deactivated, Literal(True)))
        compare('deactivated added ' + str(node), base, changed, False)
    value = copy(base); value.add((EX.A, SH.hasValue, EX.P))
    compare('renamed shape used as value', value, renamed(value, {EX.P: EX.PublicP}), False)
    value_list = copy(base); value_list.add((EX.A, SH['in'], EX.Cell)); value_list.add((EX.Cell, RDF.first, EX.P)); value_list.add((EX.Cell, RDF.rest, RDF.nil))
    compare('renamed shape in value list', value_list, renamed(value_list, {EX.P: EX.PublicP}), False)
    for cls in (RDFS.Class, URIRef('http://www.w3.org/2002/07/owl#Class')):
        typed = copy(base); typed.add((EX.A, RDF.type, cls))
        compare('renamed class ' + str(cls), typed, renamed(typed, {EX.A: EX.Public}), False)
    current = graph('ex:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:sparql [ sh:select "SELECT $this WHERE { FILTER(STR($currentShape) = \'http://example.org/A\') }" ] .')
    compare('renamed currentShape', current, renamed(current, {EX.A: EX.Public}), False)
    changed = copy(base); changed.add((EX.Good, RDFS.subClassOf, EX.Book))
    compare('added residual subclass', base, changed, False)
    annotated = copy(base); annotated.add((EX.A, RDFS.comment, Literal('Existing', lang='en')))
    compare('dropped existing annotation', annotated, base, False)
    changed = copy(base); changed.add((EX.A, RDFS.comment, EX.NotLiteral))
    compare('nonliteral annotation', base, changed, False)
    # Unknown/custom constraints and cycles must never be split or lose identity.
    custom = copy(base); custom.add((EX.A, EX.custom, Literal(True)))
    changed = copy(custom); changed.set((EX.A, EX.custom, Literal(False)))
    compare('changed custom component', custom, changed, False)
    cyclic = graph('ex:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:node ex:B . ex:B sh:node ex:A .')
    compare('renamed cycle', cyclic, renamed(cyclic, {EX.A: EX.Public}), False)
    inert = graph('ex:A a sh:NodeShape ; sh:class ex:Good .')
    changed = copy(inert); changed.set((EX.A, SH['class'], EX.Bad))
    compare('inert content changed', inert, changed, False)
    changed = copy(inert); changed.add((EX.B, RDF.type, SH.NodeShape)); changed.add((EX.B, SH['class'], EX.Good))
    compare('inert multiplicity changed', inert, changed, False)
    malformed = graph('ex:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:or ex:Cell . ex:Cell a ex:BrokenList .')
    check('malformed list refuses without exception', bool(equivalence_problems(malformed, malformed)))

    disjoint = graph('ex:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:property ex:P, ex:Q . ex:P sh:path ex:id ; sh:qualifiedValueShape ex:V ; sh:qualifiedMinCount 1 ; sh:qualifiedValueShapesDisjoint true . ex:Q sh:path ex:id ; sh:qualifiedValueShape ex:W ; sh:qualifiedMinCount 1 . ex:V sh:class ex:Good . ex:W sh:class ex:Good .')
    changed = copy(disjoint); changed.set((EX.Q, SH.qualifiedValueShape, EX.V)); changed.remove((EX.W, None, None))
    compare('qualified value shape aliasing', disjoint, changed, False)
    d = Graph(); d.add((EX.item, RDF.type, EX.Book)); d.add((EX.item, EX.id, EX.value)); d.add((EX.value, RDF.type, EX.Good))
    check('qualified aliasing changes pySHACL', signature(d, disjoint) != signature(d, changed))
    shared = graph('ex:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:property ex:P . ex:X a sh:NodeShape ; sh:property ex:Q, ex:R . ex:P sh:path ex:id ; sh:qualifiedValueShape ex:V ; sh:qualifiedMinCount 1 ; sh:qualifiedValueShapesDisjoint true . ex:Q sh:path ex:id ; sh:qualifiedValueShape ex:V ; sh:qualifiedMinCount 1 ; sh:qualifiedValueShapesDisjoint true . ex:R sh:path ex:id ; sh:qualifiedValueShape ex:W ; sh:qualifiedMinCount 1 . ex:V sh:class ex:Good . ex:W sh:class ex:Good .')
    changed = copy(shared); changed.remove((EX.X, SH.property, EX.Q)); changed.add((EX.X, SH.property, EX.P))
    # Keep Q referenced by an identical inert parent, so multiplicities alone
    # cannot reveal that the targeted property's sibling context changed.
    shared.add((EX.Y, RDF.type, SH.NodeShape)); shared.add((EX.Y, SH.property, EX.P))
    changed.add((EX.Y, RDF.type, SH.NodeShape)); changed.add((EX.Y, SH.property, EX.Q))
    compare('qualified property sharing', shared, changed, False)
    check('qualified sharing changes pySHACL', signature(d, shared) != signature(d, changed))
    introspection = graph('ex:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:sparql [ sh:select "SELECT $this WHERE { GRAPH $shapesGraph { ?s ?p ?o } }" ] .')
    compare('shapesGraph introspection conservatively refused', introspection, introspection, False)


def accepted():
    base = graph('ex:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:property ex:P . ex:P sh:path ex:id ; sh:maxCount 1 .')
    compare('renaming', base, renamed(base, {EX.A: EX.Public, EX.P: EX.PublicP}), True)
    multi = graph('ex:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:property ex:P . ex:P sh:path ex:id ; sh:minCount 1 . ex:B a sh:NodeShape ; sh:targetClass ex:Book ; sh:property ex:Q . ex:Q sh:path ex:id ; sh:maxCount 1 .')
    consolidated = renamed(multi, {EX.B: EX.A})
    compare('same-target consolidation', multi, consolidated, True)
    merged = renamed(consolidated, {EX.Q: EX.P})
    compare('same-path property merge', multi, merged, True)
    anonymous = renamed(base, {EX.P: BNode('anonymous')})
    compare('property anonymous', base, anonymous, True)
    compare('property named', anonymous, base, True)
    changed = copy(base); changed.add((EX.A, RDFS.comment, Literal('New comment'))); changed.add((EX.P, SH.message, Literal('New message')))
    compare('added annotations', base, changed, True)
    serialized = Graph().parse(data=changed.serialize(format='turtle'), format='turtle')
    compare('section serialization reorganization', changed, serialized, True)
    pattern = graph('ex:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:id ; sh:pattern "X" ; sh:flags "i" ] .')
    compare('pattern and flags retained', pattern, copy(pattern), True)
    inverse = graph('ex:A a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path [ sh:inversePath ex:id ] ; sh:minCount 1 ] .')
    compare('complex path serialization', inverse, Graph().parse(data=inverse.serialize(format='turtle'), format='turtle'), True)
    check('empty graphs', equivalence_problems(Graph(), Graph()) == [])
    # Mutations cannot be masked by identical duplicate property constraints.
    duplicate = renamed(merged, {EX.P: EX.Q})
    duplicate += merged
    compare('duplicate constraints deduplicated', merged, duplicate, True)


def main():
    mutations()
    accepted()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == '__main__':
    sys.exit(main())
