"""Offline hand-written fixtures; run directly with the repository interpreter."""
import json
from pathlib import Path
import sys
import tempfile

from evaluation.metrics.structural.tuples.extract import extract
from evaluation.metrics.structural.tuples.metrics import aggregate, counts, evaluate_case
from evaluation.metrics.structural.tuples.run import load_cases, main, read_ids

CHECKS = []
FAILED = []


def check(name, cond):
    CHECKS.append(name)
    if not cond:
        FAILED.append(name)
        print('FAIL:', name)


PREFIX = '''@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <https://example.org/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
'''
BASE = 'ex:S a sh:NodeShape; sh:targetClass ex:C; sh:property [sh:path ex:p; sh:minCount 1] .'


def ttl(body):
    return PREFIX + body


def run_checks():
    a = extract(ttl(BASE))
    b = extract(ttl(BASE).replace('ex:', 'other:'))
    for category in ('target_classes', 'property_paths', 'value_constraints'):
        check('prefix independent ' + category, getattr(a, category) == getattr(b, category))
    conjunction = extract(ttl('ex:S sh:targetClass ex:C; sh:and ([sh:and ([sh:property [sh:path ex:p; sh:minCount 1]])]) .'))
    check('recursive and paths', a.property_paths == conjunction.property_paths)
    check('recursive and constraints', a.value_constraints == conjunction.value_constraints)
    direct_conjunct = extract(ttl('ex:S sh:targetClass ex:C; sh:and ([sh:path ex:p; sh:minCount 1]) .'))
    check('direct PropertyShape in and path', a.property_paths == direct_conjunct.property_paths)
    check('direct PropertyShape in and parameter context', a.value_constraints == direct_conjunct.value_constraints)
    nested = extract(ttl('ex:S sh:targetClass ex:C; sh:property [sh:path ex:p; sh:property [sh:path ex:q; sh:minCount 1]] .'))
    check('nested properties composed', ('https://example.org/C', '(<https://example.org/p>/<https://example.org/q>)') in nested.property_paths)
    named = extract(ttl('ex:S sh:targetClass ex:C; sh:node ex:N . ex:N a sh:NodeShape; sh:property [sh:path ex:p; sh:minCount 1] .'))
    check('named untargeted node flatten', named.property_paths == a.property_paths)
    check('named node parameter', ('https://example.org/C', '', 'node', 'named-shape') in named.value_constraints)
    targeted = extract(ttl('ex:S sh:targetClass ex:C; sh:node ex:N . ex:N sh:targetClass ex:D; sh:property [sh:path ex:p] .'))
    check('targeted reference not inherited', ('https://example.org/C', 'https://example.org/p') not in targeted.property_paths)
    disj = extract(ttl('ex:S sh:targetClass ex:C; sh:or ([sh:property [sh:path ex:p; sh:minCount 1]]) .'))
    check('or excluded paths', not disj.property_paths)
    check('or excluded constraints', not disj.value_constraints)
    check('or diagnostic', disj.diagnostics['unsupported_components'] == {'or': 1})
    for component in ('xone', 'not', 'qualifiedValueShape'):
        obj = '([sh:property [sh:path ex:p]])' if component == 'xone' else '[sh:property [sh:path ex:p]]'
        extracted = extract(ttl(f'ex:S sh:targetClass ex:C; sh:{component} {obj} .'))
        check(component + ' excluded and diagnosed', not extracted.property_paths and component in extracted.diagnostics['unsupported_components'])
    closed = extract(ttl('ex:S sh:targetClass ex:C; sh:closed true; sh:ignoredProperties (ex:b ex:a) .'))
    closed2 = extract(ttl('ex:Other sh:targetClass ex:C; sh:closed "1"^^xsd:boolean; sh:ignoredProperties (ex:a ex:b) .'))
    check('closed canonical and node-level', ('https://example.org/C', '', 'closed', 'true') in closed.value_constraints)
    check('ignoredProperties order', closed.value_constraints == closed2.value_constraints and len(closed.value_constraints) == 2)
    malformed = evaluate_case('snik-1', ttl('ex:S sh:targetClass ex:C; sh:closed true; sh:ignoredProperties ex:missingList .'), ttl(BASE))
    check('parseable gold malformed parameter retains cohort', malformed['status'] == 'ok' and malformed['metrics']['target_classes']['tp'] == 1)
    check('malformed list diagnosed no invented tuple', malformed['diagnostics']['gold']['malformed_components'][0]['component'] == 'ignoredProperties' and malformed['metrics']['value_constraints']['gold_count'] == 1)
    for numeric in ('1.0', '"01"^^xsd:integer', '"1.000"^^xsd:decimal', '1e0'):
        numeric_result = extract(ttl(BASE.replace('minCount 1', 'minCount ' + numeric)))
        check('numeric ' + numeric, a.value_constraints == numeric_result.value_constraints)
    large = '1234567890123456789012345678901234567890.123456789'
    check('Decimal no context precision loss', next(iter(extract(ttl(BASE.replace('minCount 1', 'minCount ' + large))).value_constraints))[3] == large)
    lists = extract(ttl('ex:S sh:targetClass ex:C; sh:property [sh:path ex:p; sh:in (ex:b 1 "a"); sh:pattern "a"; sh:flags "i"] .'))
    lists2 = extract(ttl('ex:S sh:targetClass ex:C; sh:property [sh:path ex:p; sh:in ("a" 1.0 ex:b); sh:pattern "a"; sh:flags "i"] .'))
    check('in canonical set and pattern flags', lists.value_constraints == lists2.value_constraints)
    lists3 = extract(ttl('ex:S sh:targetClass ex:C; sh:property [sh:path ex:p; sh:in ("a" 1 ex:b); sh:pattern "a"; sh:flags "m"] .'))
    check('flags affect matching', lists.value_constraints != lists3.value_constraints)
    targets = extract(ttl('ex:C a sh:NodeShape, rdfs:Class; sh:property [sh:path ex:p] . ex:D a sh:NodeShape, owl:Class . ex:N sh:targetNode ex:n; sh:targetSubjectsOf ex:q; sh:targetObjectsOf ex:r .'))
    check('implicit class targets', targets.target_classes == {'https://example.org/C', 'https://example.org/D'})
    check('other kinds separate', targets.diagnostics['other_targets']['targetNode'] == ['https://example.org/n'])
    check('implicit targets own properties', ('https://example.org/C', 'https://example.org/p') in targets.property_paths)
    complex_result = extract(ttl('''ex:S sh:targetClass ex:C; sh:property
      [sh:path [sh:inversePath ex:p]], [sh:path (ex:a ex:b)],
      [sh:path [sh:alternativePath (ex:b ex:a)]],
      [sh:path [sh:zeroOrMorePath ex:p]], [sh:path [sh:oneOrMorePath ex:p]],
      [sh:path [sh:zeroOrOnePath ex:p]] .'''))
    check('six complex canonical paths', {p for _, p in complex_result.property_paths} == {
        '^<https://example.org/p>', '(<https://example.org/a>/<https://example.org/b>)',
        '(<https://example.org/a>|<https://example.org/b>)', '<https://example.org/p>*',
        '<https://example.org/p>+', '<https://example.org/p>?'})
    anonymous = ttl('ex:S sh:targetClass ex:C; sh:property [sh:path ex:p; sh:node [sh:class ex:C]] .')
    check('anonymous node hash stable', extract(anonymous).value_constraints == extract(anonymous).value_constraints)
    check('empty sets vacuous perfect', all(counts(set(), set())[k] == 1 for k in ('precision', 'recall', 'f1')) and counts(set(), set())['vacuous'])
    miss = counts({'a'}, set())
    check('empty prediction undefined P zero R F1', miss['precision'] is None and miss['recall'] == 0 and miss['f1'] == 0)
    check('empty gold P0 R1 F0', counts(set(), {'a'})['precision'] == 0 and counts(set(), {'a'})['recall'] == 1 and counts(set(), {'a'})['f1'] == 0)
    cases = [evaluate_case('chemrof-1', ttl(BASE), None), evaluate_case('dcat-1', ttl(BASE), ttl(BASE), 'READY')]
    summary = aggregate(cases)
    full = summary['views']['full_cohort']['all']['target_classes']
    successful = summary['views']['successful_only']['all']['target_classes']
    check('missing counts in full cohort', full['micro']['fn'] == 1 and full['n_missing'] == 1 and full['n_cases'] == 2)
    check('successful only explicit coverage', successful['n_cases'] == 1 and successful['n_source_cases'] == 2 and successful['micro']['f1'] == 1)
    check('macro strict treats null as zero', full['macro']['strict']['precision'] == 0.5)
    check('defined P denominator', full['macro']['defined_non_vacuous']['precision'] == {'value': 1.0, 'n_eligible': 1})
    check('subset split', summary['views']['full_cohort']['chemrof']['target_classes']['micro']['fn'] == 1 and summary['views']['full_cohort']['dcat']['target_classes']['micro']['tp'] == 1)
    opposite = aggregate([evaluate_case('a-1', ttl(BASE), ''), evaluate_case('a-2', '', ttl(BASE))])['views']['full_cohort']['all']['target_classes']
    check('micro case boundaries no cancellation same IRI', opposite['micro']['tp'] == 0 and opposite['micro']['fp'] == 1 and opposite['micro']['fn'] == 1)
    vac = aggregate([evaluate_case('a-1', '', ''), cases[0]])['views']['full_cohort']['all']['property_paths']
    check('vacuous denominators', vac['n_vacuous'] == 1 and vac['macro']['strict']['n_eligible'] == 2 and vac['macro']['non_vacuous']['n_eligible'] == 1)
    failed = evaluate_case('a-1', ttl(BASE), ttl(BASE), 'FAILED')
    check('FAILED forces empty prediction', failed['status'] == 'failed_case' and failed['metrics']['target_classes']['fn'] == 1 and not failed['successful'])
    bad = evaluate_case('a-1', ttl(BASE), 'invalid turtle')
    check('unparseable prediction full cohort', bad['status'] == 'unparseable_prediction' and bad['metrics']['property_paths']['fn'] == 1)
    unevaluable = evaluate_case('a-1', 'invalid turtle', ttl(BASE))
    check('unevaluable gold excluded', aggregate([unevaluable])['views']['full_cohort']['all']['target_classes']['n_eligible'] == 0)
    check('missing and extra items saved', cases[0]['metrics']['target_classes']['missing'] == ['https://example.org/C'] and not cases[0]['metrics']['target_classes']['extra'])
    # End-to-end input precedence, dataset reader, CSV outputs and write guard.
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        run = root / 'campaign/runs/chunk'
        case_dir = run / 'cases/chemrof-1'
        case_dir.mkdir(parents=True)
        processed = run / 'evaluation/processed-output'
        processed.mkdir(parents=True)
        (processed / 'a_processed.jsonl').write_text(json.dumps({'id': 'chemrof-1', 'reference_shacl': ttl(BASE), 'output_shacl': ''}) + '\n')
        (case_dir / 'prediction.json').write_text(json.dumps({'output_shacl': ttl(BASE)}))
        (case_dir / 'result.json').write_text(json.dumps({'status': 'REVIEW_REQUIRED'}))
        rows = load_cases(root / 'campaign')
        check('final prediction priority', rows[0]['successful'] and rows[0]['prediction_differs_from_processed'])
        main(['--campaign', str(root / 'campaign'), '--out', str(root / 'out')])
        check('all four CLI artifacts', all((root / 'out' / p).exists() for p in ('per_case.csv', 'per_case.json', 'aggregate.csv', 'aggregate.json')))
        for output in (case_dir / 'out', run, root / 'campaign'):
            try:
                main(['--campaign', str(root / 'campaign'), '--out', str(output)])
            except SystemExit as exc:
                check('write guard ' + str(output.relative_to(root)), exc.code != 0)
            else:
                check('write guard ' + str(output.relative_to(root)), False)
        (root / 'run_alias').symlink_to(run, target_is_directory=True)
        try:
            main(['--campaign', str(root / 'run_alias'), '--out', str(run / 'nested')])
        except SystemExit as exc:
            check('write guard resolves symlink', exc.code != 0)
        else:
            check('write guard resolves symlink', False)
        dataset = root / 'dataset'
        descriptions = dataset / 'chemrof-dataset'
        (descriptions / 'shacl').mkdir(parents=True)
        (descriptions / 'chemrof-descriptions.jsonl').write_text(json.dumps({'id': 'chemrof-2', 'label': 'ex:S', 'description': 'fixture'}) + '\n')
        (descriptions / 'shacl/chemrof-2.ttl').write_text(ttl(BASE))
        rows = load_cases(root / 'campaign', {'chemrof-2'}, dataset)
        check('absent selected ID still in cohort dataset fallback', len(rows) == 1 and rows[0]['status'] == 'missing_prediction' and rows[0]['metrics']['target_classes']['fn'] == 1)
        (root / 'ids.json').write_text(json.dumps({'chunks': [{'kind': 'nl2shacl', 'ids': ['chemrof-1', 'chemrof-2']}]}))
        check('plan union selection', read_ids(root / 'ids.json') == {'chemrof-1', 'chemrof-2'})
        (case_dir / 'prediction.json').write_text('{ broken json')
        rows = load_cases(root / 'campaign')
        check('corrupt delivery never stale fallback', rows[0]['status'] == 'unparseable_prediction' and rows[0]['metrics']['target_classes']['fn'] == 1)


if __name__ == '__main__':
    run_checks()
    print(f'{len(CHECKS)} checks, ' + (f'{len(FAILED)} failed' if FAILED else 'all passed'))
    sys.exit(bool(FAILED))
