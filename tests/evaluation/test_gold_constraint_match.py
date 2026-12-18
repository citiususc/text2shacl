"""Offline structural GCM regression suite; no network, model, or git."""
from tests.support.paths import ROOT as TEST_ROOT
import ast
import hashlib
import json
from pathlib import Path
import tempfile

ROOT = TEST_ROOT
from evaluation.metrics.structural.atoms.atoms import from_text  # noqa: E402
from evaluation.metrics.structural.atoms.compare import compare, relation  # noqa: E402
from evaluation.metrics.structural.atoms.aggregate import aggregate  # noqa: E402
from evaluation.metrics.structural.atoms.run import output_allowed, run  # noqa: E402

CHECKS = []
P = '''@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
'''


# Synthetic records use the canonical persistence writer/loader.
from tests.support.record_support import write_details

def check(name, cond):
    CHECKS.append(bool(cond))
    print(f"{'ok  ' if cond else 'FAIL'} {name}")


def shape(body, path='ex:p', target='sh:targetClass ex:C', name='ex:S'):
    return P + f'{name} a sh:NodeShape; {target}; sh:property [sh:path {path}; {body}].'


def node(body):
    return P + 'ex:S sh:targetClass ex:C; ' + body + '.'


def cmp(gold, pred):
    return compare(from_text(gold), from_text(pred))


def values(result):
    return result['families']['value_constraints']


def equal(name, a, b):
    r = cmp(a, b)
    check(name, values(r)['f1'] == 1 and values(r)['fp'] == values(r)['fn'] == 0
          and r['evaluation_status'] == 'complete')


def basics():
    a = shape('sh:minCount 1; sh:maxCount 2; sh:datatype xsd:string')
    r = cmp(a, a)
    for f, m in r['families'].items():
        check('identical ' + f, m['f1'] == m['precision'] == m['recall'] == 1)
    split = P + '''ex:A sh:targetClass ex:C; sh:property [sh:path ex:p; sh:minCount 1].
    ex:B sh:targetClass ex:C; sh:property [sh:path ex:p; sh:maxCount 2].
    ex:D sh:targetClass ex:C; sh:property [sh:path ex:p; sh:datatype xsd:string].'''
    named = P + '''ex:S sh:targetClass ex:C; sh:property ex:Prop.
    ex:Prop a sh:PropertyShape; sh:path ex:p; sh:minCount 1; sh:maxCount 2; sh:datatype xsd:string.'''
    equal('consolidated/named versus split/anonymous', named, split)
    equal('property shapes split versus merged', a, P + '''ex:S sh:targetClass ex:C;
       sh:property [sh:path ex:p; sh:minCount 1], [sh:path ex:p; sh:maxCount 2; sh:datatype xsd:string].''')
    r = cmp(shape('sh:maxCount 1'), shape('sh:maxCount 2'))
    check('mismatch is FP plus FN', values(r)['fp'] == values(r)['fn'] == 1 and values(r)['tp'] == 0)
    check('maxCount 2 is weaker', r['restrictiveness']['counts']['weaker'] == 1)
    check('maxCount 1 is stronger', cmp(shape('sh:maxCount 2'), shape('sh:maxCount 1'))['restrictiveness']['counts']['stronger'] == 1)
    check('missing constraint', values(cmp(a, shape('sh:minCount 1; sh:maxCount 2')))['fn'] == 1)
    check('additional constraint', values(cmp(shape('sh:minCount 1'), a))['fp'] == 2)
    multiple = shape('sh:class ex:A, ex:B')
    check('all component values counted', values(cmp(multiple, multiple))['gold_count'] == 2)
    equal('in unordered', shape('sh:in (ex:A ex:B)'), shape('sh:in (ex:B ex:A)'))
    equal('languageIn unordered', shape('sh:languageIn ("en" "es")'), shape('sh:languageIn ("es" "en")'))
    equal('integer numeric literal forms', shape('sh:minCount 1'), shape('sh:minCount "1"^^xsd:int'))
    equal('numeric bounds compared by value', shape('sh:minInclusive 1'), shape('sh:minInclusive 1.0'))
    equal('recursive numeric value normalization', shape('sh:node [sh:minInclusive 100]'),
          shape('sh:node [sh:minInclusive 100.0]'))
    equal('recursive set normalization', shape('sh:node [sh:in (ex:A ex:B)]'),
          shape('sh:node [sh:in (ex:B ex:A)]'))
    equal('large numeric values remain exact', shape('sh:minInclusive 1234567890123456789012345678901'),
          shape('sh:minInclusive 1234567890123456789012345678901.0'))
    check('nonintegral count explicit error', from_text(shape('sh:minCount 1.5')).status == 'error')
    r = cmp(shape('sh:minInclusive 1.0'), shape('sh:minInclusive 2.0'))
    check('bound diagnostic retains datatype', 'decimal' in values(r)['missing'][0]['rdf_values'][0])
    check('hasValue retains term datatype', values(cmp(shape('sh:hasValue 1'), shape('sh:hasValue 1.0')))['f1'] == 0)
    equal('booleans normalized', shape('sh:uniqueLang true'), shape('sh:uniqueLang "1"^^xsd:boolean'))
    equal('targeted property shape', shape('sh:minCount 1'), P + 'ex:PS sh:targetClass ex:C; sh:path ex:p; sh:minCount 1.')
    equal('implicit class target', P + 'ex:C a rdfs:Class, sh:NodeShape; sh:class ex:A.',
          P + 'ex:S sh:targetClass ex:C; sh:class ex:A.')
    # An ontology class declared in the document is not a shape: no implicit target, no atom (review fix).
    declared = from_text(shape('sh:minCount 1') + ' ex:Other a owl:Class . ex:Third a rdfs:Class ; rdfs:label "x" .')
    check('declared classes without SHACL content are not implicit targets',
          {t[1][1] for t in declared.targets} == {'http://example.org/C'})
    check('a class with SHACL content but no NodeShape type is an implicit target',
          ('class', ('I', 'http://example.org/K')) in from_text(P + 'ex:K a rdfs:Class; sh:property [sh:path ex:p; sh:minCount 1].').targets)
    for target in ('targetNode', 'targetSubjectsOf', 'targetObjectsOf'):
        s = shape('sh:minCount 1', target=f'sh:{target} ex:C')
        rr = cmp(s, s)
        check(target + ' counted', rr['families']['targets']['f1'] == 1 and rr['families']['target_classes']['vacuous'])
    check('multiple targets retained', len(from_text(shape('sh:minCount 1', target='sh:targetClass ex:C, ex:D')).targets) == 2)
    check('severity participates', values(cmp(shape('sh:minCount 1'), shape('sh:minCount 1; sh:severity sh:Warning')))['f1'] == 0)


def paths_and_logic():
    for path in ('[sh:inversePath ex:p]', '(ex:p ex:q)', '[sh:alternativePath (ex:p ex:q)]',
                 '[sh:zeroOrMorePath ex:p]', '[sh:oneOrMorePath ex:p]', '[sh:zeroOrOnePath ex:p]'):
        equal('path bnode independence ' + path, shape('sh:minCount 1', path), shape('sh:minCount 1', path))
    equal('alternative unordered', shape('sh:minCount 1', '[sh:alternativePath (ex:p ex:q)]'),
          shape('sh:minCount 1', '[sh:alternativePath (ex:q ex:p)]'))
    r = cmp(shape('sh:minCount 1', '(ex:p ex:q)'), shape('sh:minCount 1', '(ex:q ex:p)'))
    check('sequence order matters', values(r)['f1'] == 0 and r['families']['property_paths']['f1'] == 0)
    check('paths rendered readably', '/<http://example.org/q>' in values(r)['missing'][0]['path'])
    or_shape = shape('sh:or ([sh:class ex:A] [sh:class ex:B])')
    r = cmp(or_shape, shape('sh:class ex:A, ex:B'))
    check('or never flattened', values(r)['tp'] == 0 and values(r)['gold_count'] == 1 and 'or' in r['per_constraint_type'])
    equal('or order irrelevant', or_shape, shape('sh:or ([sh:class ex:B] [sh:class ex:A])'))
    equal('xone order irrelevant', shape('sh:xone ([sh:class ex:A] [sh:class ex:B])'),
          shape('sh:xone ([sh:class ex:B] [sh:class ex:A])'))
    check('xone multiplicity retained', values(cmp(shape('sh:xone ([sh:class ex:A])'),
          shape('sh:xone ([sh:class ex:A] [sh:class ex:A])')))['f1'] == 0)
    equal('and flatten in property scope', shape('sh:and ([sh:class ex:A] [sh:class ex:B])'), shape('sh:class ex:A, ex:B'))
    equal('and property operands at node scope', node('sh:and ([sh:path ex:p; sh:minCount 1] [sh:path ex:p; sh:maxCount 2])'),
          shape('sh:minCount 1; sh:maxCount 2'))
    for component in ('node', 'not'):
        a = shape(f'sh:{component} [sh:property [sh:path ex:q; sh:minCount 1]]')
        equal(component + ' recursive whole equal', a, a)
        check(component + ' inner change mismatches whole', values(cmp(a, a.replace('minCount 1', 'minCount 2')))['f1'] == 0)
    a = shape('sh:qualifiedValueShape [sh:class ex:A]; sh:qualifiedMinCount 1; sh:qualifiedMaxCount 2')
    equal('qualified recursive whole equal', a, a)
    r = cmp(a, a.replace('ex:A', 'ex:B'))
    check('qualified one composite, no partial credit', values(r)['gold_count'] == 1 and values(r)['f1'] == 0 and 'qualified' in r['per_constraint_type'])
    a = shape('sh:property [sh:path ex:q; sh:minCount 1]')
    equal('nested property composite equal', a, a)
    check('nested property inner mismatch', values(cmp(a, a.replace('minCount 1', 'minCount 2')))['f1'] == 0)
    # An unsplittable operand keeps its whole content, including closure.
    a = node('sh:and ([sh:closed true; sh:ignoredProperties (rdf:type)] [sh:class ex:A])')
    equal('unsplittable and whole', a, a)
    check('unsplittable and is one atom', len(from_text(a).atoms) == 1)


def node_flattening():
    # sh:node S means exactly sh:and (S): a splittable S compares by its components (pilot: dbpedia-4, where Text2SHACL
    # wrote sh:node [sh:datatype xsd:decimal] for the gold's sh:datatype xsd:decimal).
    equal('sh:node to a splittable shape equals its inline components',
          shape('sh:datatype xsd:decimal; sh:minExclusive 0'), shape('sh:node [sh:datatype xsd:decimal]; sh:minExclusive 0'))
    equal('a named sh:node target shape flattens too', node('sh:class ex:A'),
          P + 'ex:S sh:targetClass ex:C; sh:node ex:N. ex:N a sh:NodeShape; sh:class ex:A.')
    r = cmp(shape('sh:class ex:A'), shape('sh:node [sh:class ex:B]'))
    check('a flattened sh:node still differs when its components differ', values(r)['f1'] == 0)
    r = cmp(shape('sh:node [sh:property [sh:path ex:q; sh:minCount 1]]'), shape('sh:node [sh:property [sh:path ex:q; sh:minCount 2]]'))
    check('an sh:node with nested property scope stays one composite', values(r)['f1'] == 0
          and 'node' in r['per_constraint_type'])


def closure_and_coverage():
    a = node('sh:closed true; sh:ignoredProperties (rdf:type); sh:property [sh:path ex:p; sh:minCount 1], [sh:path ex:q; sh:maxCount 1]')
    b = P + '''ex:X sh:targetClass ex:C; sh:closed true; sh:ignoredProperties (ex:q rdf:type); sh:property ex:P.
    ex:P sh:path ex:p; sh:minCount 1.
    ex:Y sh:targetClass ex:C; sh:property [sh:path ex:q; sh:maxCount 1].'''
    equal('closed allowed set organization invariant', a, b)
    r = cmp(a, a.replace('(rdf:type)', '()'))
    check('closed ignoredProperties matters', r['per_constraint_type']['closed']['f1'] == 0)
    r = cmp(a, a.replace('sh:path ex:q', 'sh:path ex:r'))
    check('closed direct paths matter', r['per_constraint_type']['closed']['f1'] == 0)
    pred = node('sh:sparql [sh:select "SELECT $this WHERE {}"]')
    r = cmp(a, pred)
    check('sparql partial', r['evaluation_status'] == 'partial')
    check('sparql coverage', any(i['category'] == 'UNSUPPORTED' and i['target'] and i['path'] == 'FOCUS' for i in r['coverage']['pred']))
    check('unsupported scope flags every missing atom', all(i['possibly_covered_by_unsupported'] for i in values(r)['missing']))
    r = cmp(shape('sh:minCount 1'), shape('sh:sparql [sh:select "SELECT $this WHERE {}"]', 'ex:q'))
    check('property unsupported does not flag other path', not values(r)['missing'][0]['possibly_covered_by_unsupported'])
    # Contract revised after the pilot (dcat/epo gold carry rdfs:subClassOf, owl:versionInfo, rdfs:isDefinedBy on
    # shapes): a predicate outside SHACL has no validation effect unless it is a declared custom component parameter.
    r = cmp(shape('sh:minCount 1'), shape('sh:minCount 1; sh:custom 1'))
    check('unknown SHACL term reported sh:custom 1', r['evaluation_status'] == 'partial' and
          any(i['category'] == 'UNRECOGNIZED' and i['predicate'] for i in r['coverage']['pred']))
    r = cmp(shape('sh:minCount 1'), shape('sh:minCount 1; ex:custom 1; rdfs:isDefinedBy ex:Onto'))
    check('non-SHACL metadata listed, never degrading the comparison', r['evaluation_status'] == 'complete'
          and values(r)['f1'] == 1 and sum(i['category'] == 'NON_SHACL' for i in r['coverage']['pred']) == 2)
    custom = P + 'ex:Comp a sh:ConstraintComponent; sh:parameter [sh:path ex:custom].' + shape('sh:minCount 1; ex:custom 1')
    r = cmp(shape('sh:minCount 1'), custom)
    check('a declared custom component parameter is unsupported, not metadata', r['evaluation_status'] == 'partial'
          and any(i['category'] == 'UNSUPPORTED' and i['predicate'] == 'http://example.org/custom'
                  for i in r['coverage']['pred']))
    a = shape('sh:minCount 1; sh:deactivated true')
    e = from_text(a)
    check('deactivated property excluded', not e.atoms and any(i['category'] == 'DEACTIVATED' for i in e.coverage))
    e = from_text(node('sh:deactivated true; sh:class ex:A'))
    check('deactivated target excluded', not e.targets and not e.atoms)
    e = from_text(P + 'ex:S a sh:NodeShape; sh:class ex:A.')
    check('inert reported', not e.atoms and any(i['category'] == 'INERT' for i in e.coverage))
    e = from_text(node('sh:closed false'))
    check('closed false recorded', not e.atoms and any(i['reason'] == 'closed false' for i in e.coverage))
    equal('annotations do not validate', shape('sh:minCount 1; sh:name "one"; sh:order 1; rdfs:comment "old"; sh:message "m"'),
          shape('sh:minCount 1; sh:name "two"; sh:order 2; rdfs:comment "new"; sh:message "n"'))
    e = from_text(shape('sh:minCount 1; sh:name "a"; sh:message "b"'))
    check('annotations recorded', sum(i['category'] == 'NON_VALIDATING' for i in e.coverage) == 2)
    e = from_text(shape('sh:minCount 1; sh:name "a", "b"'))
    check('every annotation value listed', sum(i['category'] == 'NON_VALIDATING' and i['value'] is not None for i in e.coverage) == 2)
    e = from_text(node('sh:sparql [sh:select "SELECT $this WHERE {}"], [sh:select "SELECT $this WHERE { FILTER(false) }"]'))
    check('every SPARQL constraint listed', sum(i['category'] == 'UNSUPPORTED' for i in e.coverage) == 2)
    r = cmp(node('sh:class ex:A'), P + 'ex:S sh:targetClass ex:C; sh:node ex:S.')
    check('recursive identity unsupported', r['evaluation_status'] == 'partial' and
          any(i['category'] == 'UNSUPPORTED_IDENTITY' for i in r['coverage']['pred']))
    e = from_text(shape('sh:qualifiedValueShape [sh:class ex:A]; sh:qualifiedValueShapesDisjoint true'))
    check('qualified disjoint identity explicitly refused', any(i['category'] == 'UNSUPPORTED_IDENTITY' for i in e.coverage))
    r = cmp(node('sh:class ex:A'), node('sh:sparql [sh:select "SELECT $this WHERE { BIND($currentShape AS ?s) }"]'))
    check('currentShape explicitly identity sensitive', any(i['category'] == 'UNSUPPORTED_IDENTITY' for i in r['coverage']['pred']))
    e = from_text(P + 'ex:S sh:target [a sh:SPARQLTarget; sh:select "SELECT ?this WHERE {}"].')
    check('SPARQL target unsupported', any(i['category'] == 'UNSUPPORTED' for i in e.coverage))
    r = cmp(shape('sh:minCount 1'), shape('sh:minCount 1; sh:sparql [sh:select "SELECT $this WHERE { GRAPH $shapesGraph { ?s ?p ?o } }"]'))
    check('shapesGraph SPARQL partial without losing supported atoms', r['evaluation_status'] == 'partial' and values(r)['tp'] == 1)
    # Revised after the pilot (snik gold: sh:ignoredProperties names IRIs that are not RDF lists): a malformed list
    # is a local, listed UNSUPPORTED construct; the rest of the document stays measurable.
    e = from_text(shape('sh:in [rdf:first ex:A]; sh:minCount 1'))
    check('malformed sh:in: listed, local, other atoms kept', e.status == 'ok' and len(e.atoms) == 1
          and any(i['category'] == 'UNSUPPORTED' and 'malformed' in (i['reason'] or '') for i in e.coverage))
    e = from_text(P + 'ex:S sh:targetClass ex:C; sh:closed true; sh:ignoredProperties ex:NotAList; '
                      'sh:property [sh:path ex:p; sh:minCount 1].')
    check('closed with a non-list ignoredProperties: no closed atom, listed, the rest measured', e.status == 'ok'
          and {a[2] for a in e.atoms} == {'minCount'}
          and any(i['category'] == 'UNSUPPORTED' and 'ignoredProperties' in (i['reason'] or '') for i in e.coverage))
    bad = P + ('ex:A a sh:NodeShape; sh:closed true; sh:ignoredProperties ex:NotAList. '
               'ex:B a sh:NodeShape; sh:class ex:K. ')
    e = from_text(bad + 'ex:S sh:targetClass ex:C; sh:xone (ex:A ex:B); sh:property [sh:path ex:p; sh:minCount 1].')
    check('a composite whose operand holds a malformed list: listed, local, the rest measured (snik-7)',
          e.status == 'ok' and {a[2] for a in e.atoms} == {'minCount'}
          and any(i['category'] == 'UNSUPPORTED' and 'malformed' in (i['reason'] or '') for i in e.coverage))
    r = cmp(P + 'ex:S a sh:NodeShape; sh:property [sh:path ex:p; sh:minCount 1].', shape('sh:minCount 1'))
    check('an untargeted gold shape makes the comparison partial (its constraints validate nothing, unmeasured)',
          r['evaluation_status'] == 'partial' and any(x['side'] == 'gold' and x['category'] == 'INERT' for x in r['reasons']))
    r = cmp(shape('sh:minCount 1'), shape('sh:minCount 1') + ' ex:Loose a sh:NodeShape; sh:class ex:A.')
    check('an untargeted predicted shape is listed but is the prediction\'s own matter (comparison complete)',
          r['evaluation_status'] == 'complete' and any(i['category'] == 'INERT' for i in r['coverage']['pred']))


def empty_and_aggregate():
    a = shape('sh:minCount 1')
    for pred, status in ((None, 'no_prediction'), ('{ broken', 'unparseable'), ('', 'complete')):
        r = cmp(a, pred)
        check('empty prediction never rewarded ' + str(pred), values(r)['f1'] == 0 and values(r)['recall'] == 0 and values(r)['precision'] is None)
        check('prediction status ' + str(pred), r['evaluation_status'] == status)
    r = cmp('', '')
    check('both empty vacuous', all(m['vacuous'] and m['f1'] is m['precision'] is m['recall'] is None for m in r['families'].values()))
    r = cmp('', a)
    check('empty gold nonempty pred', values(r)['f1'] == 0 and values(r)['precision'] == 0 and values(r)['recall'] is None)
    rows = [cmp(a, a), cmp(shape('sh:minCount 1; sh:maxCount 2'), a), cmp('', '')]
    result = aggregate(rows)
    pooled = result['all']['families']['value_constraints']
    check('micro sums counts', pooled['micro']['tp'] == 2 and pooled['micro']['fn'] == 1 and pooled['micro']['f1'] == 0.8)
    check('macro defined F1 denominator', pooled['macro']['defined_f1_count'] == 2 and abs(pooled['macro']['f1'] - 5 / 6) < 1e-12)
    check('vacuous excluded macro', pooled['vacuous_records'] == 1)
    check('per type aggregate', result['all']['per_constraint_type']['minCount']['macro']['defined_f1_count'] == 2)
    rows.append(cmp(a, node('sh:sparql [sh:select "SELECT $this WHERE {}"]')))
    result = aggregate(rows)
    check('all versus complete only', result['all']['record_count'] == 4 and result['complete_only']['record_count'] == 3 and result['status_counts']['partial'] == 1)
    rows = [{**row, 'subset': str(i % 2)} for i, row in enumerate(rows)]
    check('optional grouping', set(aggregate(rows, 'subset')['by_subset']) == {'0', '1'})
    a = node('sh:class ' + ', '.join(f'ex:C{i}' for i in range(120)))
    r = cmp(a, '')
    check('complete untruncated missing list', len(values(r)['missing']) == 120 and values(r)['fn'] == 120)
    check('complete JSON diagnostic lists', len(json.loads(json.dumps(r))['families']['value_constraints']['missing']) == 120)
    check('in subset stronger', relation('in', frozenset({1, 2}), frozenset({1})) == 'stronger')
    check('in superset weaker', relation('in', frozenset({1}), frozenset({1, 2})) == 'weaker')
    check('nodeKind lattice', relation('nodeKind', ('I', 'http://www.w3.org/ns/shacl#BlankNodeOrIRI'),
                                      ('I', 'http://www.w3.org/ns/shacl#IRI')) == 'stronger')
    check('class change incomparable', cmp(shape('sh:class ex:A'), shape('sh:class ex:B'))['restrictiveness']['counts']['incomparable'] == 1)
    r = cmp(shape('sh:class ex:A, ex:B'), shape('sh:class ex:C'))
    check('multivalued restrictiveness skipped', r['restrictiveness']['compared_keys'] == 0)


def composition_and_real():
    from tests.unit.composition.test_document_composition import fixture, plan_for, NS, union
    from text2shacl.shacl.composition import compose_document
    items = [fixture('A', property_body='sh:minCount 1'), fixture('B', property_body='sh:maxCount 2')]
    internal = union(items)
    result = compose_document(items, plan_for(items, consolidate=True, merge=True, anonymous=True), NS)
    from evaluation.metrics.structural.atoms.atoms import extract
    before = compare(extract(internal), extract(internal))
    after = compare(extract(internal), extract(result.graph))
    check('Text2SHACL composer organization invariance', before['families'] == after['families'] and before['per_constraint_type'] == after['per_constraint_type'])
    # Replace the retired campaign input with an authored fixture.
    # Its denominator is specified independently: twelve minCount atoms plus closed.
    with tempfile.TemporaryDirectory(dir=ROOT) as fixture_dir:
        fixture_root = Path(fixture_dir)
        run_dir = fixture_root / 'run'
        dataset = fixture_root / 'dataset'
        gold = dataset / 'fixture-dataset/shacl/fixture-1.ttl'
        gold.parent.mkdir(parents=True)
        gold.write_text((ROOT / 'tests/fixtures/shacl/closed_gold.ttl').read_text())
        case = run_dir / 'cases/fixture-1'
        case.mkdir(parents=True)
        pred = case / 'shapes.ttl'
        pred.write_text((ROOT / 'tests/fixtures/shacl/sparql_prediction.ttl').read_text())
        write_details(case, {})
        hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (gold, pred)}
        r = cmp(gold.read_text(), pred.read_text())
        check('synthetic closure gold has 13 atoms', values(r)['gold_count'] == 13)
        check('synthetic closure gold closure unsupported flag', r['evaluation_status'] == 'partial' and
              r['per_constraint_type']['closed']['fn'] == 1 and
              r['per_constraint_type']['closed']['missing'][0]['possibly_covered_by_unsupported'])
        check('synthetic closure has SPARQL coverage', any(i['category'] == 'UNSUPPORTED' and i['predicate'].endswith('#sparql') for i in r['coverage']['pred']))
        with tempfile.TemporaryDirectory(dir=ROOT) as output:
            summary = run([run_dir], Path(output), ['fixture-1'], dataset)
            rows = [json.loads(l) for l in (Path(output) / 'per_record.jsonl').read_text().splitlines()]
            check('standalone stage explicit', {r['stage'] for r in rows} == {'delivered', 'internal'})
            check('internal unavailable metrics null', rows[1]['evaluation_status'] == 'unavailable' and rows[1]['families'] is None)
            check('standalone delivered partial', summary['by_stage']['delivered']['status_counts']['partial'] == 1)
            check('standalone provenance structural', 'not semantic equivalence' in summary['provenance']['note'])
            check('pre-composer note', rows[0]['composition_note'].startswith('pre-composer system:'))
        from contextlib import redirect_stderr
        from io import StringIO
        from evaluation.metrics.structural.atoms.run import main as cli
        try:
            with redirect_stderr(StringIO()):
                cli([str(run_dir), '--out', str(run_dir / 'evaluation/gcm')])
        except SystemExit as exc:
            check('CLI rejects frozen output with exit 2', exc.code == 2)
        else:
            check('CLI rejects frozen output', False)
        for out in (run_dir, run_dir / 'evaluation/gcm'):
            try:
                output_allowed(out, [run_dir])
            except ValueError:
                check('frozen output refused ' + str(out), True)
            else:
                check('frozen output refused', False)
        check('frozen inputs byte-identical', all(hashlib.sha256(p.read_bytes()).hexdigest() == h for p, h in hashes.items()))


def stage_checks():
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        base = Path(temp)
        dataset = base / 'dataset'
        gold = dataset / 'fixture-dataset/shacl/fixture-1.ttl'
        gold.parent.mkdir(parents=True)
        text = shape('sh:minCount 1')
        gold.write_text(text)
        runs = []
        for state in ('COMPOSED', 'NOT_APPLIED', 'FALLBACK'):
            run_dir = base / state
            case = run_dir / 'cases/fixture-1'
            case.mkdir(parents=True)
            write_details(case, {'document_composition': {'status': state}})
            (case / 'shapes.ttl').write_text(text)
            (case / 'shape.internal.ttl').write_text(text)
            runs.append(run_dir)
        summary = run(runs, base / 'out', dataset_root=dataset)
        rows = [json.loads(line) for line in (base / 'out/per_record.jsonl').read_text().splitlines()]
        check('persisted internal stages computed', summary['by_stage']['internal']['status_counts']['complete'] == 3)
        check('composition state COMPOSED', rows[0]['composition_note'] == 'delivered is composed')
        check('composition states NOT_APPLIED/FALLBACK', all(r['composition_note'] == 'delivered is uncomposed' for r in rows[2:]))
        absent_run = base / 'absent'
        (absent_run / 'cases/fixture-1').mkdir(parents=True)
        summary = run([absent_run], base / 'absent-out', dataset_root=dataset)
        check('standalone absent delivered prediction', summary['by_stage']['delivered']['status_counts']['no_prediction'] == 1 and
              summary['by_stage']['delivered']['all']['families']['value_constraints']['micro']['recall'] == 0)


def integration_and_guard():
    from evaluation.nl2shacl.evaluate import run_constraint_match
    # Official records can lack prefixes; use its exact full_document convention.
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        s = 'ex:S sh:targetClass ex:C; sh:property [sh:path ex:p; sh:minCount 1].'
        result = run_constraint_match(Path(temp), [{'id': 'example-1', 'reference_shacl': s, 'output_shacl': s},
                                                  {'id': 'example-2', 'reference_shacl': s, 'output_shacl': None}])
        check('integration adds official prefixes', result['all']['families']['value_constraints']['micro']['tp'] == 1)
        check('integration absent output not gated away', result['status_counts']['no_prediction'] == 1)
        check('integration files', (Path(temp) / 'constraint_match/per_record.jsonl').exists() and
              (Path(temp) / 'constraint_match/summary.json').exists())
    # Exercise evaluate() wiring with frozen official results. External scripts
    # and provenance probes are mocked because they are absent here (and use git).
    from evaluation.nl2shacl import evaluate as evaluator
    from unittest.mock import patch
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        run_dir = Path(temp)
        record = {'id': 'example-1', 'status': 'evaluated', 'validity': {'validation_error': None},
                  'structural': {'status': 'success', 'isomorphic': True, 'similarity': {'scores': {'f1_score': 1.0}}},
                  'reference_shacl': s, 'output_shacl': s}
        (run_dir / 'predictions.jsonl').write_text(json.dumps({'id': 'example-1', 'output_shacl': s}) + '\n')
        (run_dir / 'results.jsonl').write_text(json.dumps({'id': 'example-1'}) + '\n')
        (run_dir / 'manifest.json').write_text(json.dumps({
            'status': 'completed', 'ids': {'selected': ['example-1']}, 'system': {'label': 'fixture'},
            'run_id': 'fixture', 'protocol': 'test', 'input_protocol': 'test',
            'config': {'file_sha256': 'fixture', 'normalized': {'benchmark': {
                'structural': {'normalize_rdf_lists': True}, 'aser': {}, 'ler': {}}}}}))
        with patch.object(evaluator, 'run_official', return_value={'example': [record]}), \
             patch.object(evaluator, 'official_csv', return_value={'example': {}, 'overall': {}}), \
             patch.object(evaluator, 'check_against_official', return_value=[]) as consistency, \
             patch.object(evaluator, '_write_official_table'), \
             patch.object(evaluator, 'text2shacl_metrics', return_value={'summary': {}}), \
             patch.object(evaluator.env, 'probe', return_value={}), \
             patch.object(evaluator.env, 'text2shacl_state', return_value={}):
            result = evaluator.evaluate(run_dir, skip_aser=True, skip_ler=True)
            check('evaluate separate GCM summary', result['gold_constraint_match']['all']['families']['value_constraints']['micro']['f1'] == 1 and
                  'gold_constraint_match' not in result['global'])
            check('official consistency receives no GCM', all('gold_constraint_match' not in call.args[0] for call in consistency.call_args_list))
            manifest = json.loads((run_dir / 'evaluation/evaluation_manifest.json').read_text())
            check('manifest GCM not skipped by default', manifest['skipped']['constraint_match'] is False)
            again = evaluator.evaluate(run_dir, skip_aser=True, skip_ler=True, skip_constraint_match=True)
            manifest = json.loads((run_dir / 'evaluation/evaluation_manifest.json').read_text())
            check('skip flag gives null summary and manifest flag', again['gold_constraint_match'] is None and manifest['skipped']['constraint_match'] is True)
            check('official metric meanings unchanged with GCM disabled', result['global'] == again['global'])
    imports = []
    for p in (ROOT / 'src/text2shacl').rglob('*.py'):
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, ast.Import):
                imports.extend(a.name for a in n.names)
            if isinstance(n, ast.ImportFrom):
                imports.append(n.module or '')
                imports.extend((n.module + '.' if n.module else '') + a.name for a in n.names)
            if isinstance(n, ast.Call) and isinstance(n.func, (ast.Name, ast.Attribute)):
                function = n.func.id if isinstance(n.func, ast.Name) else n.func.attr
                if function in ('__import__', 'import_module'):
                    imports.extend(a.value for a in n.args if isinstance(a, ast.Constant) and isinstance(a.value, str))
    check('generation cannot import gold evaluator', not any(i.startswith('evaluation.metrics.structural.atoms') for i in imports))


def main():
    basics()
    paths_and_logic()
    node_flattening()
    closure_and_coverage()
    empty_and_aggregate()
    composition_and_real()
    stage_checks()
    integration_and_guard()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == '__main__':
    raise SystemExit(main())
