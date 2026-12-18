"""Pure document composition, including differential pySHACL and mutation oracles.

    python -B tests/unit/composition/test_document_composition.py
"""
from tests.support.paths import ROOT as TEST_ROOT
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from rdflib import BNode, Graph, Literal, Namespace, RDF, RDFS, SH, URIRef, XSD  # noqa: E402
from rdflib.compare import isomorphic  # noqa: E402
from pyshacl import validate  # noqa: E402

from text2shacl.shacl.composition import (  # noqa: E402
    CompositionError, Contribution, PlanRejected, compose_document,
    composition_inventory, validate_plan,
    _NODE_ALLOWED, _SINGLE,
)
from text2shacl.shacl.profiles import generated_iris, meta_results, canonical_blank_label  # noqa: E402

CHECKS = []
EX = Namespace('http://example.org/lib#')
CHEM = Namespace('https://w3id.org/chemrof/')
NS = 'http://example.org/shapes/'



def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def union(items):
    g = Graph()
    for c in items:
        g += c.graph
    return g


def fixture(key, body='', *, target=CHEM.Reaction, partition='', property_body=None, blank=False):
    root = URIRef(NS + 'EPO-19-' + key)
    g = Graph()
    g.add((root, RDF.type, SH.NodeShape))
    if target is not None:
        g.add((root, SH.targetClass, target))
    prefix = f'@prefix sh: <{SH}> . @prefix ex: <{EX}> . @prefix xsd: <{XSD}> . '
    if body:
        g.parse(data=prefix + f'<{root}> ' + body + ' .', format='turtle')
    if property_body is not None:
        prop = BNode(key + '-prop') if blank else URIRef(str(root) + '-prop')
        g.add((root, SH.property, prop))
        head = prop.n3()
        g.parse(data=prefix + head + ' sh:path ex:id ; ' + property_body + ' .', format='turtle')
        # Turtle reparsing blank labels has document scope: use the actual parsed node.
        if blank:
            parsed = next(s for s in g.subjects(SH.path, EX.id))
            if parsed != prop:
                for t in list(g.triples((parsed, None, None))):
                    g.remove(t)
                    g.add((prop, t[1], t[2]))
    return Contribution(key, g, str(root), frozenset(generated_iris(g, str(root))), partition)


def generated(key, component):
    # Core-shaped fixture kept local: importing the generator imports callers
    # which are being adapted independently to the approved plan interface.
    predicate = {'MIN_COUNT': SH.minCount, 'MAX_COUNT': SH.maxCount, 'DATATYPE': SH.datatype}[component['component']]
    value = URIRef(component['iri']) if 'iri' in component else Literal(component['count'])
    return fixture(key, property_body=f'{predicate.n3()} {value.n3()}')


def data_graphs(target=CHEM.Reaction):
    results = []
    for values in ([], [Literal('x')], [Literal('x'), Literal('y')], [Literal(2)], [EX.other]):
        g = Graph()
        g.add((EX.item, RDF.type, target))
        for value in values:
            g.add((EX.item, EX.id, value))
        results.append(g)
    results.append(Graph())
    return results


def signature(data, shapes):
    data_copy, shape_copy = Graph(), Graph()
    data_copy += data
    shape_copy += shapes
    conforms, report, _ = validate(data_copy, shacl_graph=shape_copy, inference='none', advanced=True)

    def term(value):
        if isinstance(value, BNode):
            return canonical_blank_label(report, value)
        return value.n3() if value is not None else None

    rows = {tuple(term(report.value(r, p)) for p in
                  (SH.focusNode, SH.resultPath, SH.value, SH.sourceConstraintComponent, SH.resultSeverity))
            for r in report.subjects(RDF.type, SH.ValidationResult)}
    return conforms, rows


def oracle(name, items, composition=None, datasets=None):
    result = composition or compose_document(items, plan_for(items), NS)
    before = union(items)
    for n, data in enumerate(datasets or data_graphs()):
        try:
            same = signature(data, before) == signature(data, result.graph)
        except Exception as exc:
            print(f'oracle exception: {type(exc).__name__}: {exc}')
            same = False
        check(f'{name}: validation equivalence data {n}', same)
    check(name + ': meta-valid', not meta_results(result.graph))
    check(name + ': group graph union', set().union(*(set(result.group_graph(g['node_shape'])) for g in result.groups)) == set(result.graph))
    return result


def plan_for(items, *, consolidate=False, merge=False, anonymous=False, internal=False):
    """Test-only plan builder; production never chooses a document structure."""
    inv = composition_inventory(items, NS)
    buckets = []
    for c in inv['constraints']:
        bucket = next((b for b in buckets if consolidate and not c['consolidation_blockers'] and
                       not b[0]['consolidation_blockers'] and c['targets'] == b[0]['targets'] and
                       c['partition'] == b[0]['partition']), None)
        if bucket is None:
            bucket = []
            buckets.append(bucket)
        bucket.append(c)
    entries = []
    for n, members in enumerate(buckets, 1):
        c = members[0]
        # Unclassified incoming edges are exact residuals in the independent proof.
        name = c['fixed_iri'] or (c['internal_iri'] if internal or 'referenced_root' in c['consolidation_blockers'] else f'Node{n}')
        props = []
        for member in members:
            for p in member['property_shapes']:
                match = None
                if merge and not p['merge_blockers']:
                    for entry, previous in props:
                        if previous['merge_blockers'] or previous['path_iri'] != p['path_iri']:
                            continue
                        nodes = [x for x in inv['constraints'] for x in x['property_shapes'] if x['handle'] in entry['sources'] + [p['handle']]]
                        g = union(items)
                        if any(len({o for x in nodes for o in g.objects(URIRef(x['internal']), pred)}) > 1 for pred in _SINGLE):
                            continue
                        match = entry
                        break
                if match is not None:
                    match['sources'].append(p['handle'])
                    continue
                blank_fixed = p['internal'] is None and any(reason in p['merge_blockers'] for reason in
                    ('referenced_property', 'typed_identity', 'current_shape_binding', 'custom_constraint_parameter', 'identity_sensitive_blank'))
                pname = p['fixed_iri'] or (None if anonymous or blank_fixed else
                         p['internal'] if internal and p['internal'] else f'Property{n}_{len(props) + 1}')
                props.append(({'name': pname, 'sources': [p['handle']], 'annotations': []}, p))
        entries.append({'name': name, 'constraints': [c['key'] for c in members],
                        'property_shapes': [entry for entry, _ in props], 'annotations': []})
    return {'node_shapes': entries}


def rejected(name, items, plan, code):
    problems = validate_plan(items, plan, NS)
    check(name + ': targeted feedback', code in {p['code'] for p in problems})
    try:
        compose_document(items, plan, NS)
    except PlanRejected as exc:
        check(name + ': rejected', exc.code == 'plan_rejected' and code in {p['code'] for p in exc.problems})
    else:
        check(name + ': rejected', False)


def force_roots(items):
    plan = plan_for(items)
    entries = plan['node_shapes']
    first = entries[0]
    for entry in entries[1:]:
        first['constraints'].extend(entry['constraints'])
        first['property_shapes'].extend(entry['property_shapes'])
    plan['node_shapes'] = [first]
    return plan


def force_properties(items):
    plan = force_roots(items)
    props = plan['node_shapes'][0]['property_shapes']
    first = props[0]
    for entry in props[1:]:
        first['sources'].extend(entry['sources'])
    plan['node_shapes'][0]['property_shapes'] = [first]
    return plan


def configuration_and_defaults():
    schema = Graph().parse(str(TEST_ROOT / 'src/text2shacl/resources/validation/shacl-shacl.ttl'))
    shsh = Namespace('http://www.w3.org/ns/shacl-shacl#')
    singles = {schema.value(s, SH.path) for shape in (shsh.ShapeShape, shsh.PropertyShapeShape)
               for s in schema.objects(shape, SH.property) if (s, SH.maxCount, Literal(1)) in schema}
    check('node allowlist excludes singles', not _NODE_ALLOWED & _SINGLE)
    check('single-valued parameters complete', {p for p in singles if isinstance(p, URIRef) and str(p).startswith(str(SH))} <= _SINGLE)
    items = [generated('C1', {'component': 'MIN_COUNT', 'count': 1}),
             generated('C2', {'component': 'MAX_COUNT', 'count': 1}),
             generated('C3', {'component': 'DATATYPE', 'iri': str(XSD.string)}),
             fixture('C4', property_body='sh:minCount 1'),
             fixture('Catalog', target=EX.Catalog, property_body='sh:minCount 1'),
             fixture('OtherNS', target=EX.Reaction, property_body='sh:minCount 1'),
             fixture('Draft', partition='Draft', property_body='sh:maxCount 1'),
             fixture('Review', partition='Review', property_body='sh:maxCount 1')]
    before = [set(c.graph) for c in items]
    plan = plan_for(items, consolidate=True, merge=True)
    result = oracle('consolidated', items, compose_document(items, plan, NS))
    check('target namespace and partitions isolated', len(result.groups) == 5)
    check('same-path duplicate components merged', len(result.property_shapes) == 5)
    check('all three components remain', all((URIRef(NS + 'Property1_1'), p, o) in result.graph for p,o in
          ((SH.minCount, Literal(1)), (SH.maxCount, Literal(1)), (SH.datatype, XSD.string))))
    check('inputs unchanged', before == [set(c.graph) for c in items])
    again = compose_document(items, plan, NS)
    check('byte-identical Turtle', result.graph.serialize(format='turtle') == again.graph.serialize(format='turtle'))
    check('identical report', result.report() == again.report())
    check('JSON inventory', json.loads(json.dumps(composition_inventory(items, NS))) == composition_inventory(items, NS))
    check('JSON report', json.loads(json.dumps(result.report())) == result.report())
    reversed_items = []
    for c in items:
        g = Graph()
        for triple in sorted(c.graph, key=lambda t: tuple(x.n3() for x in t), reverse=True):
            g.add(triple)
        reversed_items.append(Contribution(c.key,g,c.root,c.owned,c.partition))
    reordered = compose_document(reversed_items, plan, NS)
    check('insertion independence', result.report() == reordered.report() and isomorphic(result.graph, reordered.graph))
    oracle('separate', items[:3])
    internal = oracle('keep internal', items[:3], compose_document(items[:3], plan_for(items[:3], internal=True), NS))
    check('iri_map contains only renamed IRIs', not internal.iri_map)
    oracle('empty', [], compose_document([], {'node_shapes': []}, NS), datasets=[Graph()])


def safety():
    normal = fixture('Normal', property_body='sh:minCount 1')
    cases = [('Closed','sh:closed true','closed_shape'),
             ('Severity','sh:severity sh:Warning','node_level_component'),
             ('Parameter','sh:deactivated true','node_level_component'),
             ('Current','sh:sparql [ sh:select "SELECT $this WHERE { FILTER(STR($currentShape) = \'never\') }" ]','identity_sensitive_iri')]
    for key, body, code in cases:
        items = [normal, fixture(key, body, property_body='sh:maxCount 1')]
        rejected(key, items, force_roots(items), code)
        oracle(key + ' safe', items)
    ref = fixture('Referenced', property_body='sh:maxCount 1')
    ref.graph.add((URIRef(ref.root + '-wrapper'), SH.node, URIRef(ref.root)))
    rejected('referenced root', [normal, ref], force_roots([normal, ref]), 'referenced_root')
    oracle('referenced root safe', [normal, ref])
    disjoint = fixture('Qualified', property_body='sh:qualifiedValueShapesDisjoint true ; sh:qualifiedValueShape [ sh:class ex:Allowed ] ; sh:qualifiedMinCount 1')
    rejected('qualified disjoint', [normal, disjoint], force_roots([normal, disjoint]), 'qualified_disjoint')
    oracle('qualified disjoint safe', [normal, disjoint])
    for key, body in (('PSSeverity','sh:severity sh:Warning ; sh:maxCount 1'),
                      ('PSFlags','sh:pattern "x" ; sh:flags "i"'),
                      ('PSMessage','sh:maxCount 1 ; sh:message "limit"'),
                      ('PSQualified','sh:qualifiedValueShape [ sh:class ex:Allowed ] ; sh:qualifiedMinCount 1')):
        items = [normal, fixture(key, property_body=body)]
        rejected(key, items, force_properties(items), 'property_parameter')
        oracle(key + ' safe', items, compose_document(items, plan_for(items, consolidate=True), NS))
    for key,a,b in (('count','sh:maxCount 1','sh:maxCount 2'),
                    ('datatype','sh:datatype xsd:string','sh:datatype xsd:integer'),
                    ('pattern','sh:pattern "x"','sh:pattern "y"')):
        items = [fixture(key+'A', property_body=a), fixture(key+'B', property_body=b)]
        rejected('conflict '+key,items,force_properties(items),'single_value_conflict')
        oracle('conflict safe '+key,items,compose_document(items,plan_for(items,consolidate=True),NS))
    for partition in ('Review','Draft'):
        items=[normal,fixture(partition,partition=partition,property_body='sh:maxCount 1')]
        rejected('partition '+partition,items,force_roots(items),'partition_mismatch')
        oracle('partition safe '+partition,items)
    items=[normal,fixture('OtherTarget',target=EX.Catalog,property_body='sh:maxCount 1')]
    rejected('different targets',items,force_roots(items),'target_mismatch')
    oracle('different targets safe',items,datasets=data_graphs(EX.Catalog))
    empty=fixture('NoTargets',target=None)
    rejected('empty target',[empty,fixture('Empty2',target=None)],force_roots([empty,fixture('Empty2',target=None)]),'empty_target')
    oracle('untargeted safe',[empty])


def identity():
    own=fixture('SelfTarget',target=None,property_body='sh:minCount 1')
    own.graph.add((URIRef(own.root),SH.targetNode,URIRef(own.root)))
    d=Graph(); d.add((URIRef(own.root),EX.id,Literal('x')))
    result=oracle('self target',[own],datasets=[d,Graph()])
    check('self target retained',own.root not in result.iri_map)
    bad=plan_for([own]);bad['node_shapes'][0]['name']='Renamed'
    rejected('fixed root',[own],bad,'fixed_iri')
    for typ in (RDFS.Class,URIRef('http://www.w3.org/2002/07/owl#Class'),EX.CustomType):
        c=fixture('Typed'+str(typ).rsplit('#',1)[-1],target=None,body='sh:class ex:Allowed')
        c.graph.add((URIRef(c.root),RDF.type,typ));d=Graph();d.add((EX.item,RDF.type,URIRef(c.root)))
        result=oracle('typed identity '+str(typ),[c],datasets=[d,Graph()])
        check('typed root retained '+str(typ),c.root not in result.iri_map)
    for kind in ('hasValue','in','literal','path','predicate','datatype'):
        c=fixture('Held'+kind,property_body='sh:maxCount 1');root,prop=URIRef(c.root),URIRef(c.root+'-prop')
        if kind=='hasValue':c.graph.add((root,SH.hasValue,prop))
        elif kind=='in':
            cell=BNode('values');c.graph.add((root,SH['in'],cell));c.graph.add((cell,RDF.first,prop));c.graph.add((cell,RDF.rest,RDF.nil))
        elif kind=='literal':c.graph.add((root,RDFS.comment,Literal('identity: '+str(prop))))
        elif kind=='path':c.graph.set((prop,SH.path,prop))
        elif kind=='predicate':c.graph.add((EX.item,prop,Literal('test')))
        else:c.graph.add((EX.item,EX.note,Literal('test',datatype=prop)))
        inv=composition_inventory([c],NS);p=inv['constraints'][0]['property_shapes'][0]
        check(kind+' fixed inventory',p['fixed_iri']==str(prop))
        bad=plan_for([c]);bad['node_shapes'][0]['property_shapes'][0]['name']='Changed'
        rejected(kind+' fixed property',[c],bad,'fixed_iri')
        result=oracle('identity '+kind,[c]);check(kind+' identity retained',str(prop) not in result.iri_map)
    a,b=fixture('CrossA',property_body='sh:minCount 1'),fixture('CrossB',property_body='sh:maxCount 1')
    b.graph.add((URIRef(b.root),SH.hasValue,URIRef(a.root)))
    result=oracle('cross identity',[a,b]);check('global sensitivity',a.root not in result.iri_map)


def nested_and_sparql():
    blank=fixture('Blank',blank=True,property_body='sh:minCount 1')
    result=oracle('named blank',[blank]);check('named blank map',bool(result.named_blank_nodes['Blank']))
    result=oracle('anonymous property',[blank],compose_document([blank],plan_for([blank],anonymous=True),NS))
    check('anonymous report',result.property_shapes[0]['anonymous'])
    logical=fixture('Logical');root=URIRef(logical.root);g=logical.graph
    cells=[URIRef(logical.root+'-or-'+str(n)) for n in range(2)]
    operands=[URIRef(logical.root+'-o'+str(n)) for n in range(2)]
    g.add((root,SH['or'],cells[0]))
    for n in range(2):
        g.add((cells[n],RDF.first,operands[n]));g.add((cells[n],RDF.rest,cells[n+1] if n==0 else RDF.nil))
        g.add((operands[n],SH['class'],EX.Allowed if n==0 else EX.Other))
    g.add((root,SH['not'],URIRef(logical.root+'-negated')));g.add((URIRef(logical.root+'-negated'),SH['class'],EX.Forbidden))
    logical=Contribution(logical.key,g,logical.root,frozenset(generated_iris(g,logical.root)))
    # Presentation normalization: owned list cells become blank nodes, operands are renamed.
    result=oracle('logical lists',[logical]);check('owned operands renamed, owned list cells anonymous',
        all(str(x) in result.iri_map for x in operands) and not any(str(x) in result.iri_map for x in cells)
        and not any(x in {t for triple in result.graph for t in triple} for x in cells)
        and all(isinstance(o,BNode) for o in result.graph.objects(None,SH['or'])))
    inv=composition_inventory([logical],NS);handle=next(s['handle'] for s in inv['nested_shapes'] if s['role']=='Operand')
    plan=plan_for([logical]);plan['shape_names']={handle:'ExplicitNested'}
    result=oracle('explicit nested name',[logical],compose_document([logical],plan,NS));check('nested name applied',NS+'ExplicitNested' in result.iri_map.values())
    sparql=fixture('Sparql');constraint=URIRef(sparql.root+'-sparql')
    sparql.graph.add((URIRef(sparql.root),SH.sparql,constraint))
    sparql.graph.add((constraint,SH.select,Literal(f'SELECT $this WHERE {{ FILTER NOT EXISTS {{ $this <{EX.id}> ?v }} }}')))
    sparql=Contribution(sparql.key,sparql.graph,sparql.root,frozenset(generated_iris(sparql.graph,sparql.root)))
    oracle('SPARQL',[sparql]);oracle('combined logic and SPARQL',[logical,sparql,blank],compose_document([logical,sparql,blank],plan_for([logical,sparql,blank],consolidate=True),NS))
    for key,path in (('Inverse','[ sh:inversePath ex:publisher ]'),('Sequence','( ex:publisher ex:id )'),('Alternative','[ sh:alternativePath ( ex:id ex:publisher ) ]')):
        c=fixture(key,body=f'sh:property [ sh:path {path} ; sh:minCount 1 ]')
        oracle(key,[c]);items=[c,fixture(key+'Other',property_body='sh:maxCount 1')]
        rejected(key+' merge',items,force_properties(items),'complex_path')
    for typed in (False,True):
        c=fixture('FixedBlank'+str(typed),blank=True,property_body='sh:minCount 1');p=next(c.graph.objects(URIRef(c.root),SH.property))
        if typed:c.graph.add((p,RDF.type,RDFS.Class))
        else:c.graph.add((URIRef(c.root),SH.node,p))
        plan=plan_for([c]);result=compose_document([c],plan,NS)
        if typed:
            oracle('fixed blank '+str(typed),[c],result)
        else:
            # The original shared-blank fixture intentionally points sh:node at
            # a property shape; pySHACL rejects both as ill-formed. Check parity.
            errors=[]
            for graph in (c.graph,result.graph):
                try:signature(data_graphs()[0],graph)
                except Exception as exc:errors.append(type(exc).__name__)
            check('shared blank retains pySHACL rejection',len(errors)==2 and errors[0]==errors[1])
        check('blank retained '+str(typed),not result.named_blank_nodes[c.key])
        plan['node_shapes'][0]['property_shapes'][0]['name']='ForbiddenBlank'
        rejected('blank naming '+str(typed),[c],plan,'blank_identity')


def further_safety():
    nested=[fixture('NestedA',property_body='sh:property [ sh:path ex:publisher ; sh:qualifiedValueShape [ sh:class ex:Allowed ] ; sh:qualifiedValueShapesDisjoint true ; sh:qualifiedMinCount 1 ]'),
            fixture('NestedB',property_body='sh:property [ sh:path ex:publisher ; sh:qualifiedValueShape [ sh:class ex:Other ] ; sh:qualifiedMinCount 1 ]')]
    d=Graph()
    for t in ((EX.item,RDF.type,CHEM.Reaction),(EX.item,EX.id,EX.child),(EX.child,EX.publisher,EX.publisherNode),(EX.publisherNode,RDF.type,EX.Allowed),(EX.publisherNode,RDF.type,EX.Other)):d.add(t)
    rejected('nested qualified merge',nested,force_properties(nested),'qualified_disjoint')
    oracle('nested qualified safe',nested,compose_document(nested,plan_for(nested,consolidate=True),NS),datasets=[d,Graph()])
    custom=fixture('CustomIdentity',body='ex:enabled true',property_body='sh:maxCount 1')
    custom.graph.parse(data=f'''@prefix sh: <{SH}> . @prefix ex: <{EX}> .
        ex:CustomComponent a sh:ConstraintComponent ; sh:parameter [ sh:path ex:enabled ] ;
        sh:nodeValidator [ a sh:SPARQLSelectValidator ; sh:select
        'SELECT $this WHERE {{ FILTER(!STRENDS(STR($currentShape), "CustomIdentity")) }}' ] .''',format='turtle')
    result=oracle('custom parameter',[custom]);check('custom root pinned',custom.root not in result.iri_map)
    check('custom descendants renamed',custom.root+'-prop' in result.iri_map)
    renamed=Graph()
    for t in custom.graph:renamed.add(tuple(URIRef(NS+'Changed') if x==URIRef(custom.root) else x for x in t))
    check('custom currentShape witnesses identity',signature(data_graphs()[1],custom.graph)!=signature(data_graphs()[1],renamed))
    current=fixture('PropertyCurrent',property_body='sh:sparql [ sh:select "SELECT $this WHERE { FILTER(STR($currentShape) = \'never\') }" ]')
    result=oracle('property currentShape',[current]);check('property currentShape pinned',current.root+'-prop' not in result.iri_map)
    for pred in (SH.targetSubjectsOf,SH.targetObjectsOf,SH.targetNode):
        c=fixture('Target'+str(pred).rsplit('#',1)[-1],target=None,property_body='sh:minCount 1');c.graph.add((URIRef(c.root),pred,EX.publisher));oracle('target '+str(pred),[c])
    c=fixture('MultiTarget',property_body='sh:minCount 1');c.graph.add((URIRef(c.root),SH.targetClass,EX.Catalog));oracle('multiple targets',[c])
    closed=fixture('ClosedScope',body='sh:closed true',property_body='sh:maxCount 1');other=fixture('OtherScope',property_body='sh:maxCount 1')
    other.graph.set((URIRef(other.root+'-prop'),SH.path,EX.publisher));d=Graph();d.add((EX.item,RDF.type,CHEM.Reaction));d.add((EX.item,EX.publisher,EX.pub))
    oracle('closed cannot gain paths',[closed,other],datasets=[d,Graph()])


def plan_validation_and_blocks():
    from copy import deepcopy
    from text2shacl.shacl.document_blocks import composed_blocks, composition_record
    from text2shacl.shacl.annotation import annotated_turtle
    c=fixture('Plan',property_body='sh:maxCount 1')
    base=plan_for([c])
    for bad in (None,[],42,{'node_shapes':None},{'node_shapes':[],'extra':1}, {'node_shapes':[None]}, {'node_shapes':[{'name': []}]}):
        rejected('bad schema '+repr(bad),[c],bad,'schema')
    mutations=[('constraint_coverage',lambda p:p['node_shapes'][0].update(constraints=['Plan','Plan'])),
               ('unknown_constraint',lambda p:p['node_shapes'][0].update(constraints=['Unknown'])),
               ('property_coverage',lambda p:p['node_shapes'][0].update(property_shapes=[])),
               ('unknown_handle',lambda p:p['node_shapes'][0]['property_shapes'][0].update(sources=['Unknown:P1'])),
               ('name',lambda p:p['node_shapes'][0].update(name='123 bad')),
               ('name',lambda p:p['node_shapes'][0].update(name='X'*121)),
               ('duplicate_name',lambda p:p['node_shapes'][0]['property_shapes'][0].update(name=p['node_shapes'][0]['name'])),
               ('unknown_handle',lambda p:p.update(shape_names={'Unknown:S1':'Nested'})),
               ('section_coverage',lambda p:p.update(sections=[])),
               ('schema',lambda p:p.update(unapplied_instructions=[None])),
               ('annotation_predicate',lambda p:p['node_shapes'][0].update(annotations=[{'predicate':'sh:minCount','value':'1','language':None}])),
               ('annotation_predicate',lambda p:p['node_shapes'][0].update(annotations=[{'predicate':'sh:name','value':'Title','language':None}])),
               ('annotation_value',lambda p:p['node_shapes'][0].update(annotations=[{'predicate':'rdfs:comment','value':' '*3,'language':None}])),
               ('annotation_language',lambda p:p['node_shapes'][0].update(annotations=[{'predicate':'rdfs:comment','value':'hello','language':'bad_tag'}]))]
    for code,mutate in mutations:
        p=deepcopy(base);mutate(p);rejected(code,[c],p,code)
    p=deepcopy(base)
    check('reserved feedback', 'reserved_iri' in {x['code'] for x in validate_plan([c],p,NS,reserved=[NS+'Node1'])})
    collision=fixture('Collision',target=URIRef(NS+'Node1'),property_body='sh:minCount 1')
    rejected('unowned collision',[collision],plan_for([collision]),'reserved_iri')
    c.graph.add((EX.item,EX.note,Literal('lexical',datatype=URIRef(NS+'Node1'))))
    rejected('literal datatype reservation',[c],base,'reserved_iri')
    c.graph.remove((EX.item,EX.note,None))
    foreign=fixture('Foreign',property_body='sh:minCount 1');p=plan_for([c,foreign]);p['node_shapes'][0]['property_shapes'][0]['sources']=['Foreign:P1']
    rejected('foreign source',[c,foreign],p,'foreign_source')
    # Real-model regression (system.ai.gemma-3-12b, 2026-11-22): the language tag of an annotation is optional, so a
    # plan may omit the key (no tag); a schema rejection names the keys at fault, so the corrective retry can fix them.
    p=deepcopy(base);p['node_shapes'][0]['annotations']=[{'predicate':'rdfs:comment','value':'Sin etiqueta'}]
    check('annotation without language: valid',validate_plan([c],p,NS)==[])
    result=oracle('annotation without language',[c],compose_document([c],p,NS))
    check('annotation without language: untagged',[(str(o),o.language) for o in result.graph.objects(None,RDFS.comment)]==[('Sin etiqueta',None)])
    check('annotation without language: reported as null',[(a['value'],a['language']) for g in result.report()['groups'] for a in g['annotations']]==[('Sin etiqueta',None)])
    p=deepcopy(base);p['node_shapes'][0]['annotations']=[{'predicate':'rdfs:comment','lang':'es'}]
    check('schema feedback names the keys',[x['message'] for x in validate_plan([c],p,NS) if x['code']=='schema']
          ==['Unexpected or missing keys (missing: value; unexpected: lang)'])
    p=deepcopy(base);del p['node_shapes'][0]['property_shapes'][0]['sources']
    check('schema feedback names a missing key',[x['message'] for x in validate_plan([c],p,NS) if x['code']=='schema']
          ==['Unexpected or missing keys (missing: sources)'])
    p=deepcopy(base);p['node_shapes'][0]['annotations']=[{'predicate':'rdfs:comment','value':'Comentario','language':'es'}]
    p['node_shapes'][0]['property_shapes'][0]['annotations']=[{'predicate':'sh:name','value':'Count','language':None}]
    p['sections']=[{'title':'Section\nsecond line','comment':'Comment\nmore','node_shapes':['Node1']}]
    p['unapplied_instructions']=['Unexpressed request']
    result=oracle('annotations',[c],compose_document([c],p,NS))
    check('annotations excluded from fragments',not list(result.graphs[c.key].triples((None,RDFS.comment,None))))
    check('unapplied copied',result.unapplied_instructions==p['unapplied_instructions'])
    items=[{'constraint_id':c.key,'status':'READY','review_reasons':[]}]
    blocks=composed_blocks(result,items);text=annotated_turtle(blocks,[],{'sh':str(SH),'ex':str(EX),'rdfs':str(RDFS)})
    # (final Turtle presentation): a section's title and comment open its first block.
    check('section comment opens its first block',len(blocks)==1 and blocks[0][0][:4]==['# Section','# second line','# Comment','# more'] and '# second line' in text and '# more' in text)
    check('section parse round trip',isomorphic(Graph().parse(data=text,format='turtle'),result.graph))
    check('record contract',composition_record('COMPOSED',result)==dict(status='COMPOSED',reason=None,**result.report()))
    p['node_shapes'][0]['property_shapes'][0]['name']=None
    oracle('anonymous annotations',[c],compose_document([c],p,NS))
    fixed=fixture('Fixed',target=None);fixed.graph.add((URIRef(fixed.root),SH.targetNode,URIRef(fixed.root)))
    p=plan_for([fixed]);p['node_shapes'][0]['name']='NotFixed';rejected('fixed naming',[fixed],p,'fixed_iri')
    c=fixture('Invariants',property_body='sh:minCount 1')
    for name,items,code in (('missing root',[Contribution(c.key,Graph(),c.root,c.owned)],'invalid_root'),
                            ('unowned root',[Contribution(c.key,c.graph,c.root,frozenset())],'invalid_root'),
                            ('overlapping',[c,Contribution('Other',c.graph,c.root,c.owned)],'overlapping_owned'),
                            ('duplicate keys',[c,c],'duplicate_key')):
        try:compose_document(items,{},NS)
        except CompositionError as exc:check(name,exc.code==code)
        else:check(name,False)


def additional_contract_checks():
    from copy import deepcopy
    import subprocess
    from text2shacl.shacl.document_blocks import composed_blocks, composition_record
    from text2shacl.shacl.annotation import annotated_turtle
    normal=fixture('ExtraNormal',property_body='sh:minCount 1')
    # Unowned property IRIs cannot be stolen or anonymized.
    c=fixture('Unowned',property_body='sh:maxCount 1')
    prop=URIRef(c.root+'-prop')
    c=Contribution(c.key,c.graph,c.root,frozenset([c.root]))
    p=force_properties([normal,c]);rejected('unowned merge',[normal,c],p,'unowned_iri')
    p=plan_for([c]);p['node_shapes'][0]['property_shapes'][0]['name']=None
    rejected('fixed cannot be anonymous',[c],p,'anonymous_forbidden')
    oracle('unowned safe',[c])
    # Custom/unknown property parameters keep their separate scope. The safe
    # plan keeps identities too, as the verifier conservatively requires.
    c=fixture('UnknownProperty',property_body='sh:maxCount 1')
    c.graph.add((URIRef(c.root+'-prop'),EX.extension,Literal(True)))
    rejected('unknown property merge',[normal,c],force_properties([normal,c]),'property_component')
    oracle('unknown property safe',[c],compose_document([c],plan_for([c],internal=True),NS))
    # A multiply referenced direct property can still be left anonymous.
    c=fixture('SharedProperty',blank=True,property_body='sh:maxCount 1')
    prop=next(c.graph.objects(URIRef(c.root),SH.property));c.graph.add((URIRef(c.root),SH.node,prop))
    rejected('shared property merge',[normal,c],force_properties([normal,c]),'referenced_property')
    # Inventory forbids explicit names for identity-sensitive nested blanks.
    c=fixture('NestedFixed',property_body='sh:qualifiedValueShapesDisjoint true ; sh:qualifiedValueShape [ sh:class ex:Allowed ] ; sh:qualifiedMinCount 1')
    inv=composition_inventory([c],NS);h=next(s['handle'] for s in inv['nested_shapes'] if not s['renameable'])
    p=plan_for([c]);p['shape_names']={h:'ForbiddenNested'}
    rejected('nested fixed naming',[c],p,'nested_not_renameable')
    # Sections control the public document order, with every comment line safe.
    items=[normal,fixture('SectionReview',partition='Review',property_body='sh:maxCount 1'),
           fixture('SectionDraft',partition='Draft',property_body='sh:maxCount 1')]
    p=plan_for(items);p['sections']=[{'title':'Last first','comment':None,'node_shapes':['Node3','Node2']},
                                  {'title':None,'comment':'Final section','node_shapes':['Node1']}]
    r=oracle('reordered sections',items,compose_document(items,p,NS))
    check('groups are in section order',[g['node_shape'] for g in r.groups]==[NS+'Node3',NS+'Node2',NS+'Node1'])
    metadata=[{'constraint_id':c.key,'status':'READY' if not c.partition else 'REVIEW_REQUIRED',
               'review_reasons':[{'stage':'test','code':'review'}] if c.partition else [],
               'generation_mode':'HITL_DRAFT_FALLBACK' if c.partition=='Draft' else ''} for c in items]
    text=annotated_turtle(composed_blocks(r,metadata),[],{'sh':str(SH),'ex':str(EX)})
    # (final Turtle presentation): one short status line for a NodeShape to review, none for
    # READY; the constraints it holds are in the composition record, not in the Turtle.
    check('status lines and draft line','# REVIEW_REQUIRED: HITL draft, not automatically checked; test/review' in text
          and '# REVIEW_REQUIRED: test/review' in text and 'Constraints:' not in text and '# Text2SHACL STATUS' not in text
          and text.count('# REVIEW_REQUIRED')==2 and any(g['contributions']==['SectionDraft'] for g in r.groups))
    check('record without composition',composition_record('FALLBACK',reason='invalid')=={'status':'FALLBACK','reason':'invalid'})
    # Schema fuzzing covers every field type without silently treating an empty
    # malformed object as an acceptable plan.
    c=normal;base=plan_for([c]);count=0
    for value in (None,False,0,[],{},' ',['unknown'],{'x':1}):
        for field in ('name','constraints','property_shapes','annotations'):
            candidate=deepcopy(base);candidate['node_shapes'][0][field]=value
            feedback=validate_plan([c],candidate,NS);count+=1
            check(f'schema field {field} case {count}',isinstance(feedback,list))
        for field in ('name','sources','annotations'):
            candidate=deepcopy(base);candidate['node_shapes'][0]['property_shapes'][0][field]=value
            feedback=validate_plan([c],candidate,NS);count+=1
            check(f'property schema field {field} case {count}',isinstance(feedback,list))
        for field in ('shape_names','sections','unapplied_instructions'):
            candidate=deepcopy(base);candidate[field]=value
            feedback=validate_plan([c],candidate,NS);count+=1
            check(f'optional schema field {field} case {count}',isinstance(feedback,list))
    # Contribution keys may resemble a generated property/nested handle.
    # Internal root lookup must remain separate from the public handle table.
    items=[fixture('Alias',property_body='sh:minCount 1'),fixture('Alias:P1',property_body='sh:maxCount 1')]
    oracle('key resembling handle',items)
    c=fixture('DisjointBlank',body='sh:property [ sh:path ex:id ; sh:qualifiedValueShape [ sh:class ex:Allowed ] ; sh:qualifiedValueShapesDisjoint true ; sh:qualifiedMinCount 1 ]')
    oracle('identity-sensitive disjoint blank',[c])
    # Fresh processes with different hash seeds exercise output determinism.
    code = """
import json, sys
from tests.unit.composition.test_document_composition import fixture, plan_for, NS
from text2shacl.shacl.composition import compose_document
items=[fixture('SeedA',property_body='sh:minCount 1',blank=True),fixture('SeedB',property_body='sh:maxCount 1')]
r=compose_document(items,plan_for(items,consolidate=True),NS)
print(json.dumps([r.report(),r.graph.serialize(format='turtle')],sort_keys=True))
"""
    outputs=[]
    for seed in ('1','73'):
        process=subprocess.run([sys.executable,'-B','-c',code],env=dict(os.environ,PYTHONHASHSEED=seed),
                               text=True,capture_output=True,check=True)
        outputs.append(process.stdout)
    check('fresh process determinism',outputs[0]==outputs[1])


def main():
    configuration_and_defaults()
    safety()
    identity()
    nested_and_sparql()
    further_safety()
    plan_validation_and_blocks()
    additional_contract_checks()
    public_name_checks()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


# ===== Public name policy: explicit plan names and grounded overrides =====
def public_name_checks():
    from copy import deepcopy
    from text2shacl.shacl.public_names import internal_identifiers, normalized_instruction, public_name_problems

    def production(key, sparql=False):
        root = URIRef(NS + 'R1-' + key)
        prop = URIRef(str(root) + '-prop')
        graph = Graph()
        for triple in ((root, RDF.type, SH.NodeShape), (root, SH.targetClass, CHEM.Reaction),
                       (root, SH.property, prop), (prop, SH.path, EX.id), (prop, SH.minCount, Literal(1))):
            graph.add(triple)
        owned = {str(root), str(prop)}
        if sparql:
            node = URIRef(str(root) + '-sparql')
            graph.add((root, SH.sparql, node))
            graph.add((node, SH.select, Literal('SELECT $this WHERE { FILTER(false) }')))
            owned.add(str(node))
        return Contribution(key, graph, str(root), frozenset(owned), '')

    items = [production('C1', True), production('C2')]
    base = plan_for(items)
    base['node_shapes'][0]['name'] = 'BookShape'
    base['node_shapes'][0]['property_shapes'][0]['name'] = 'BookAuthorPropertyShape'
    base['node_shapes'][1]['name'] = 'CatalogShape'
    base['node_shapes'][1]['property_shapes'][0]['name'] = 'CatalogAuthorPropertyShape'
    check('public names base validates', not validate_plan(items, base, NS))
    check('public names base accepted', not public_name_problems(items, base, NS))
    identifiers = internal_identifiers(items, NS)
    for identifier, kind, constraint in [('C1', 'token', 'C1'), ('R1', 'token', 'C1'),
                                          ('R1-C1', 'full', 'C1'), ('R1-C1-prop', 'full', 'C1'),
                                          ('R1-C1-sparql', 'full', 'C1')]:
        check('identifier record ' + identifier, {'identifier': identifier, 'kind': kind,
                                                'constraint': constraint} in identifiers)
    check('identifier deterministic order', identifiers == internal_identifiers(items, NS))
    for name in ('R1-C1', NS + 'R1-C1', 'BookC1Shape', 'C1Shape', 'Book_C1', 'R1Book',
                 'Book-C1', 'C1', 'BookR1-C1Suffix', 'XR1-C10Shape'):
        plan = deepcopy(base)
        plan['node_shapes'][0]['name'] = name
        problems = public_name_problems(items, plan, NS)
        check('node leak ' + name, len(problems) == 1 and problems[0]['code'] == 'internal_identifier'
              and problems[0]['where'] == 'node_shapes.0.name')
    plan = deepcopy(base)
    plan['node_shapes'][0]['name'] = 'R1-C1-sparql'
    feedback = public_name_problems(items, plan, NS)[0]
    check('feedback exact name identifier constraint location',
          "'R1-C1-sparql'" in feedback['message'] and "'C1'" in feedback['message']
          and 'constraint C1' in feedback['message'] and 'choose a descriptive name' in feedback['message']
          and feedback['where'] == 'node_shapes.0.name')
    for name in ('BookShape', 'BookAuthorPropertyShape', 'LibroAutorFormaPropiedad', 'BookConstraints',
                 'book_constraints', 'C10Shape', 'VitaminC12Shape', 'PC1', 'bookc1Shape'):
        plan = deepcopy(base)
        plan['node_shapes'][0]['name'] = name
        check('descriptive or boundary safe ' + name, not public_name_problems(items, plan, NS))
    plan = deepcopy(base)
    plan['node_shapes'][0]['property_shapes'][0]['name'] = 'R1-C1-prop'
    problems = public_name_problems(items, plan, NS)
    check('property name leak', len(problems) == 1 and problems[0]['where'] == 'node_shapes.0.property_shapes.0.name')
    handle = next(s['handle'] for s in composition_inventory(items, NS)['nested_shapes'] if s['role'] == 'Sparql')
    plan = deepcopy(base)
    plan['shape_names'] = {handle: 'R1-C1-sparql'}
    check('nested leak validates structurally', not validate_plan(items, plan, NS))
    problems = public_name_problems(items, plan, NS)
    check('nested SPARQL public name leak', len(problems) == 1 and problems[0]['where'] == 'shape_names.' + handle)
    instruction = 'Keep internal identifiers in public Shape names'
    for override in (instruction, '  KEEP internal   identifiers in public Shape names.  ', instruction + ';:,!'):
        plan['internal_identifiers_requested'] = override
        check('grounded override ' + repr(override), not public_name_problems(items, plan, NS, user_instructions=[instruction]))
    check('normalization NFC', normalized_instruction('  Cafe\u0301  Names.! ') == normalized_instruction('CAFÉ Names'))
    plan['internal_identifiers_requested'] = 'Keep internal identifiers'
    problems = public_name_problems(items, plan, NS, user_instructions=[instruction])
    check('ungrounded override plus leak', [x['code'] for x in problems] == ['naming_override_unsupported', 'internal_identifier'])
    check('override feedback includes verbatim instructions', bool(problems) and instruction in problems[0]['message']
          and problems[0]['where'] == 'internal_identifiers_requested')
    multiline = 'Please keep C1.\nKeep R1-C1 too.'
    problems = public_name_problems(items, plan, NS, user_instructions=[multiline])
    check('unsupported override preserves verbatim multiline instruction', bool(problems) and multiline in problems[0]['message'])
    plan['internal_identifiers_requested'] = instruction
    problems = public_name_problems(items, plan, NS)
    check('override without instructions plus leak', [x['code'] for x in problems] == ['naming_override_unsupported', 'internal_identifier']
          and 'no user composition instructions' in problems[0]['message'])
    plan['internal_identifiers_requested'] = None
    check('null override retains restriction', len(public_name_problems(items, plan, NS)) == 1)
    # Preserve graphs and all Contribution fields as well as the complete plan.
    before_plan, before_items = deepcopy(plan), deepcopy(items)
    public_name_problems(items, plan, NS, user_instructions=[instruction])
    internal_identifiers(items, NS)
    check('public naming does not mutate inputs', plan == before_plan and all(
        (a.key, a.root, a.owned, a.partition, set(a.graph)) == (b.key, b.root, b.owned, b.partition, set(b.graph))
        for a, b in zip(items, before_items)))
    fixed = production('C1')
    fixed.graph.add((URIRef(fixed.root), SH.targetNode, URIRef(fixed.root)))
    fixed_plan = plan_for([fixed])
    check('fixed root inventory', composition_inventory([fixed], NS)['constraints'][0]['fixed_iri'] == fixed.root)
    check('fixed root full IRI exempt', not public_name_problems([fixed], fixed_plan, NS))
    fixed_plan['node_shapes'][0]['name'] = 'R1-C1'
    check('fixed root local name exempt', not public_name_problems([fixed], fixed_plan, NS))
    fixed_prop = production('C1')
    fixed_prop.graph.add((URIRef(fixed_prop.root), SH.hasValue, URIRef(fixed_prop.root + '-prop')))
    check('fixed property exempt', not public_name_problems([fixed_prop], plan_for([fixed_prop]), NS))
    # A combined batch's contributions are keyed '<item>/<constraint>': the constraint id alone is still an identifier.
    batched = production('C1')
    batched = Contribution('item-1/C1', batched.graph, batched.root, batched.owned, '')
    batch_plan = plan_for([batched])
    batch_plan['node_shapes'][0]['name'] = 'BookC1Shape'
    check('batch key: the constraint id is a token identifier',
          [x['code'] for x in public_name_problems([batched], batch_plan, NS)] == ['internal_identifier']
          and {'identifier': 'C1', 'kind': 'token', 'constraint': 'item-1/C1'} in internal_identifiers([batched], NS))
    for value in (None, instruction):
        candidate = deepcopy(base)
        candidate['internal_identifiers_requested'] = value
        check('override schema accepts ' + repr(value), not validate_plan(items, candidate, NS))
        check('compose ignores override ' + repr(value),
              isomorphic(compose_document(items, candidate, NS).graph, compose_document(items, base, NS).graph))
    for value in ('', '  ', False, 0, [], {}, ['request']):
        candidate = deepcopy(base)
        candidate['internal_identifiers_requested'] = value
        check('override schema rejects ' + repr(value), any(p['code'] == 'schema' and
              p['where'] == 'internal_identifiers_requested' for p in validate_plan(items, candidate, NS)))
    for malformed in (None, [], {}, {'node_shapes': [None, {'name': [], 'constraints': [None, {}],
                            'property_shapes': [None, {'name': {}, 'sources': [None, {}]}]}],
                            'shape_names': {'C1:S1': []}}, {'node_shapes': {}, 'shape_names': []}):
        check('malformed public name plan skipped ' + repr(malformed), public_name_problems(items, malformed, NS) == [])
    outside = Contribution('C3', Graph(), 'https://other.example/#R2-C3',
                           frozenset({'https://other.example/#R2-C3-prop'}), '')
    check('external root local fallback and external owned skipped', internal_identifiers([outside], NS) == [
        {'identifier': 'C3', 'kind': 'token', 'constraint': 'C3'},
        {'identifier': 'R2-C3', 'kind': 'full', 'constraint': 'C3'},
        {'identifier': 'R2', 'kind': 'token', 'constraint': 'C3'}])
    oracle('descriptive public names', items, compose_document(items, base, NS))
# ===== End public name policy tests =====


if __name__=='__main__':
    sys.exit(main())
