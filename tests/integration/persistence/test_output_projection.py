"""Deterministic allowlist exports, historical metadata and public recomputation."""
from tests.support.paths import ROOT as TEST_ROOT

ROOT = TEST_ROOT

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from text2shacl.runtime.persistence import records as R
from text2shacl.runtime.persistence import projection as P
from evaluation.nl2shacl.telemetry import aggregate, summarize, text2shacl_record
from evaluation.reporting.loader import load_campaign
from evaluation.metrics.efficiency import call_rows
from tests.integration.persistence.test_run_records import BODY, DETAILS

CHECKS = []


def check(label, condition):
    CHECKS.append(bool(condition))
    print(('ok   ' if condition else 'FAIL ') + label)


def refused(action):
    try:
        action()
    except R.PersistenceError:
        return True
    return False


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        old = root / 'old'
        details = deepcopy(DETAILS)
        details['configuration_warnings'] = []
        details['interaction_history'] = [{'request_type': 'choose_target'}]
        details['completion'] = {'outcome': 'COMPLETE', 'assumptions': [{'kind': 'x', 'source': 'context'}], 'link_revisions': []}
        details['contributions'][0].update(generation_mode='COMPILED_CORE', selected_version={'version': 1})
        result = {'id': 'case-1', 'run_id': 'r1', 'status': 'REVIEW_REQUIRED', 'duration_seconds': 1.25,
                  'valid': False, 'artifact_valid': True, 'document_complete': True, 'review_required': True}
        R.write_case_records(str(old), level='full', request={'constraint': 'Every x must have a p.'},
                             result=result, shape=BODY, details=details)
        usage = {'input_tokens': 8, 'output_tokens': 2, 'total_tokens': 10, 'output_token_details': {'reasoning': 1}}
        attempt = {'call_seq': 1, 'role': 'decomposer', 'status': 'reply', 'duration_ms': 75, 'usage': usage}
        events = [{'record': 'run', 'run_id': 'r1', 'capture_model_io': True, 'status': 'completed'},
                  {'record': 'step', 'step_id': 'S000001', 'run_id': 'r1', 'action': 'DECOMPOSE',
                   'attempts': [{**attempt, 'model_io_ref': 'model_io.jsonl#1'}]}]
        R.write_jsonl_atomic(str(old / 'trace/events.jsonl'), events)
        provider = {'attempts': 2, 'retries': 1, 'retry_statuses': [429], 'retry_wait_seconds': 3,
                    'cooldown_wait_seconds': 0, 'limiter': {'wait_seconds': 4}, 'total_seconds': 5}
        io = {'call_seq': 1, 'response': {'content': 'PRIVATE RAW REPLY', 'usage_metadata': usage,
              'response_metadata': {'provider': {**provider, 'secret': 'PRIVATE SECRET'}}},
              'messages': [{'content': 'PRIVATE PROMPT'}]}
        R.write_jsonl_atomic(str(old / 'trace/model_io.jsonl'), [io])
        canonical = P.read_case(old)
        check('legacy read keeps exact delivered bytes', canonical.shape == BODY.encode())
        check('safe metadata extracted before dropping model exchanges', canonical.call_metadata[0]['provider'] == provider
              and canonical.call_metadata[0]['usage'] == usage)
        check('known state and detail owners covered', not P.unknown_keys(canonical))
        for level in ('OFF', 'SUMMARY', 'FULL'):
            files = P.export_case(canonical, level=level)
            check(f'{level}: byte deterministic', files == P.export_case(canonical, level=level))
            check(f'{level}: no raw exchanges or unknown metadata', all(b'PRIVATE' not in b for b in files.values()))
            check(f'{level}: no continuity files', not any(k in files for k in ('run_config.json', 'manifest.json', 'suspended_state.json')))
            check(f'{level}: delivered Turtle bytes unchanged', files['shapes.ttl'] == BODY.encode())
            concise = json.loads(files['result.json'])
            check(f'{level}: no redundant/operational fields in result', not set(concise) &
                  {'format', 'level', 'records', 'details_in_trace', 'duration_seconds', 'telemetry', 'system'})
            check(f'{level}: distinct verdicts and real assumptions preserved', concise['artifact_valid']
                  and concise['document_complete'] and not concise['valid'] and concise['review_required']
                  and concise['assumptions'] == details['completion']['assumptions'])
            if level == 'OFF':
                check('OFF exact tree', set(files) == {'result.json', 'shapes.ttl'})
            else:
                check(f'{level}: details owners', {'details/request.json', 'details/understanding.json',
                      'details/generation.json', 'details/composition.json', 'details/manifest.json'} <= set(files))
                if level == 'SUMMARY':
                    check('SUMMARY has no trace tree', not any(k.startswith('trace/') for k in files))
                manifest = json.loads(files['details/manifest.json'])
                check(f'{level}: known aggregates independent of I/O capture', manifest['usage']['total_tokens']['value'] == 10
                      and manifest['calls']['physical']['value'] == 2)
                check(f'{level}: all indexed hashes match', all(hashlib.sha256(files[f['path']]).hexdigest() == f['sha256']
                      and len(files[f['path']]) == f['bytes'] for f in manifest['files']))
            destination = root / level
            P.write_export(destination, files)
            check(f'{level}: reader accepts fresh public export', R.load_case_result(str(destination))['scope'] == 'single')
        full = root / 'FULL'
        check('FULL preserves both independent streams', (full / 'trace/execution_trace.jsonl').is_file()
              and (full / 'trace/events.jsonl').is_file())
        check('FULL metadata no longer needs model_io', not (full / 'trace/model_io.jsonl').exists()
              and P.read_case(full).call_metadata[0]['provider'] == provider)
        loaded = load_campaign(full)
        check('reporting consumes public single with joined call metadata', len(loaded.cases) == 1
              and loaded.cases[0]['call_metadata'][0]['provider'] == provider)
        check('efficiency inputs survive without private store or raw I/O', call_rows(loaded.cases[0])[0]['physical_calls'] == 2
              and call_rows(loaded.cases[0])[0]['reasoning_tokens'] == 1)
        before = text2shacl_record(result, R.load_case_details(str(old)), summarize(old / 'trace/events.jsonl'))
        after = text2shacl_record(R.load_case_result(str(full)), R.load_case_details(str(full)), summarize(full / 'trace/events.jsonl'))
        check('every operational per-record field recomputable', before == after)
        check('all 31 operational aggregates recomputable', len(aggregate([before])) == 31 and aggregate([before]) == aggregate([after]))
        copied = deepcopy(canonical)
        copied.details['new_unknown_key'] = {'private': 'PRIVATE'}
        copied.phases['understanding']['new_state_key'] = {'private': 'PRIVATE'}
        check('unknown detail and state keys trigger coverage inventory', P.unknown_keys(copied) ==
              {'details.new_unknown_key', 'understanding.new_state_key'})
        check('unknown keys are never published', all(b'PRIVATE' not in b for b in P.export_case(copied).values()))
        absent = deepcopy(canonical)
        absent.call_metadata = []
        m = json.loads(P.export_case(absent, level='SUMMARY')['details/manifest.json'])
        check('unreported tokens and physical work remain null', m['usage']['total_tokens']['value'] is None
              and m['calls']['physical']['value'] is None)
        empty = deepcopy(absent)
        empty.details['model_call_log'] = []
        m = json.loads(P.export_case(empty, level='SUMMARY')['details/manifest.json'])
        check('recorded empty call log remains measured zero', m['calls']['logical'] == 0)
        failed = deepcopy(canonical)
        failed.result['status'] = 'FAILED'
        failed.shape = b''
        files = P.export_case(failed, level='OFF')
        check('FAILED never publishes empty Turtle', set(files) == {'result.json'} and json.loads(files['result.json'])['shape'] is None)
        capture = P.export_case(canonical, capture_model_io=True)
        check('local FULL explicit capture consolidates once', 'trace/model_io.jsonl' in capture
              and capture['trace/model_io.jsonl'].count(b'PRIVATE RAW REPLY') == 1)
        check('capture refs resolve consolidated lines', b'model_io.jsonl#1' in capture['trace/events.jsonl'])
        check('SUMMARY capture rejected', refused(lambda: P.export_case(canonical, level='SUMMARY', capture_model_io=True)))
        mapped = P.export_case(canonical, identity_map={'r1': 'public-run'})
        check('caller identity map rewrites JSON identities only', json.loads(mapped['result.json'])['run_id'] == 'public-run'
              and mapped['shapes.ttl'] == BODY.encode())
        check('nonempty export target refused', refused(lambda: P.write_export(full, mapped)))
        check('writer refuses arbitrary copy paths before writing', refused(lambda: P.write_export(root / 'unsafe', {'../checkpoint.json': b'{}'}))
              and not (root / 'unsafe').exists())
        check('chat template metadata excludes submitted messages', 'submitted_messages' not in P.safe_call_metadata(
            {'chat_template_profile': {'configured': 'auto', 'submitted_messages': ['PRIVATE']}})['chat_template_profile'])
        typed = deepcopy(canonical)
        typed.result['error'] = {'type': 'ProviderError', 'message': 'PRIVATE PROVIDER BODY'}
        check('public operational error is typed without provider body',
              json.loads(P.export_case(typed, level='OFF')['result.json'])['error'] == {'type': 'ProviderError'})
        legacy_result = json.loads((old / 'result.json').read_text())
        legacy_result.pop('run_id')
        (old / 'result.json').write_text(json.dumps(legacy_result))
        check('legacy benchmark identity comes from recorded run stream', P.read_case(old).result['run_id'] == 'r1')
        events[0]['run_id'] = 'another-run'
        R.write_jsonl_atomic(str(old / 'trace/events.jsonl'), events)
        check('cross-run call metadata ambiguity rejected', refused(lambda: P.read_case(old)))
    print(f'{len(CHECKS)} checks, ' + ('all passed' if all(CHECKS) else 'FAILED'))
    return 0 if all(CHECKS) else 1


if __name__ == '__main__':
    sys.exit(main())
