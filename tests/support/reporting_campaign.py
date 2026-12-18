"""Authored reporting campaign: 5 primary + 1 diagnostic; no captured model data.

Primary: READY 1, FAILED 1, pending 1, interrupted 1, suspended 1.
Diagnostic: READY 1. One canonical constraint and one unique Review in the
primary READY case; duplicate Review presentations do not add decisions.
"""
import json
from pathlib import Path
from text2shacl.runtime.persistence.records import write_case_records

SHAPE = '@prefix sh: <http://www.w3.org/ns/shacl#> .\n<urn:S> sh:targetClass <urn:C>; sh:property [sh:path <urn:p>; sh:minCount 1] .\n'


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + '\n')


def campaign(root, level='standard', extra=False):
    root = Path(root)
    ids = ['a-1', 'a-2', 'a-3', 'a-4', 'a-5', 'd-1'] + (['b-1'] if extra else [])
    dump(root / 'manifest.json', {
        'run_id': '<script>fixture</script>', 'status': 'interrupted',
        'text2shacl_version': 'synthetic', 'started_at': '2026-01-01T10:00:00+00:00',
        'finished_at': '2026-01-01T10:00:04+00:00',
        'ids': {'selected': ids, 'one_shot_holdouts': ['d-1']},
        'identity': {'dataset_commit': 'fixture-gold'},
        'config': {'file_sha256': 'fixture-config', 'normalized': {'temperature': 0,
                   'databricks_token': 'PRIVATE-SENTINEL', 'base_url': 'PRIVATE-ENDPOINT'}},
    })
    details = {'contributions': [{'constraint_id': 'C1', 'status': 'READY', 'generation_mode': 'COMPILED_CORE'}],
               'reviews': [{'issue_key': 'K1', 'constraint_id': 'C1', 'kind': 'TERM_MAPPING', 'reason_code': 'BEST_EFFORT'}] * 2,
               'review_presentations': [{'review_id': 'R1'}] * 3,
               'completion': {'assumptions': [{'assumption_id': 'A1', 'constraint_id': 'C1'}]},
               'document_diagnostics': {'policy': 'diagnostic_only', 'contradictions': [{'kind': 'CARDINALITY_CONTRADICTION'}]},
               'phase_records': {'understanding': {'constraints': [{'constraint_id': 'C1', 'text': 'Synthetic requirement'}]}},
               'execution_trace': {'run_id': 'R', 'events': [{'agent_id': 'requirement_decomposer', 'seq': 1}]}}
    write_case_records(str(root / 'cases/a-1'), level=level,
        request={'request': {'constraint': 'Synthetic <requirement>'}},
        result={'id': 'a-1', 'status': 'READY', 'duration_seconds': 1.5,
                'telemetry': {'model_calls': 2, 'total_tokens': None}}, shape=SHAPE, details=details)
    write_case_records(str(root / 'cases/a-2'), level='minimal', request={'request': {'constraint': 'Fails'}},
        result={'id': 'a-2', 'status': 'FAILED', 'duration_seconds': 0.5,
                'telemetry': {'model_calls': 0, 'total_tokens': 0}}, shape=None, details={'reviews': [], 'contributions': []})
    write_case_records(str(root / 'cases/d-1'), level='full', request={'request': {'constraint': 'Diagnostic'}},
        result={'id': 'd-1', 'status': 'READY', 'duration_seconds': 0.25,
                'telemetry': {'model_calls': 1, 'total_tokens': 10}}, shape=SHAPE, details={'reviews': [], 'contributions': []})
    dump(root / 'cases/a-4/interruption.json', {'status': 'interrupted'})
    dump(root / 'cases/a-5/suspended_state.json', {'body': {}})
    dump(root / 'cases/a-5/interaction_request.json', {'status': 'SUSPENDED'})
    metrics = {'N': 3, 'RDF_VR': {'canonical': {'numerator': 2, 'denominator': 3, 'value': 2/3}},
               'ASER': {'canonical': {'numerator': 1, 'denominator': 1, 'value': 1}},
               'LER': {'canonical': {'numerator': 0, 'denominator': 0, 'value': None}}}
    dump(root / 'evaluation/metrics/metrics.json', {'global': metrics, 'by_subset': {}})
    dump(root / 'evaluation/evaluation_manifest.json', {'status': 'completed', 'provenance': {'test': 'authored'}})
    rows = [dict(id='a-1', parsing_valid=True, spec_valid=True, vocab_valid=True, emr=True, pms_f1=1,
                 aser_official={'status': 'success', 'equivalent': True},
                 ler={'outcome': 'UNDETERMINED', 'reason': 'unsupported_component'}),
            dict(id='a-2', parsing_valid=False, spec_valid=None, vocab_valid=None, emr=None, pms_f1=None)]
    path = root / 'evaluation/metrics/per_record.jsonl'
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    gold = root / 'evaluation/processed-output/test_processed.jsonl'
    gold.parent.mkdir(parents=True)
    gold.write_text(json.dumps({'id': 'a-1', 'reference_shacl': SHAPE}) + '\n')
    return root
