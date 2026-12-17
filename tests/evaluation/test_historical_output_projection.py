"""Frozen per-case B6 export: offline, deterministic, no private state or raw exchange."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from text2shacl.runtime.persistence import projection as P, records as R
from text2shacl.runtime.persistence.readers import read_result
from tests.integration.persistence.test_run_records import BODY, DETAILS

CHECKS = []


def check(label, condition):
    CHECKS.append(bool(condition))
    print(('ok   ' if condition else 'FAIL ') + label)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        old = Path(tmp) / 'old'
        details = deepcopy(DETAILS)
        details['future_unknown'] = {'lossless': True}
        R.write_case_records(old, level='full', request={'constraint': 'Every x must have p.'}, shape=BODY,
                             details=details, result={'id': 'case-1', 'status': 'REVIEW_REQUIRED', 'run_id': 'r1',
                             'duration_seconds': 1.25, 'started_at': '2026-01-01T00:00:00Z'})
        R.write_jsonl_atomic(str(old / 'trace/events.jsonl'), [{'record': 'run', 'run_id': 'r1', 'capture_model_io': True},
            {'record': 'step', 'attempts': [{'call_seq': 1, 'duration_ms': 25}]}])
        R.write_jsonl_atomic(str(old / 'trace/model_io.jsonl'), [{'call_seq': 1,
            'messages': [{'content': 'PRIVATE EXCHANGE'}], 'response': {'content': 'PRIVATE REPLY',
            'usage_metadata': {'input_tokens': 8, 'output_tokens': 2, 'total_tokens': 10},
            'response_metadata': {'provider': {'attempts': 2, 'retries': 1}}}}])
        with patch('text2shacl.runtime.persistence.state_store.state_root', side_effect=AssertionError('no private store')):
            canonical = P.read_case(old)
            before = deepcopy(canonical)
            first = P.export_case(canonical, level='FULL', capture_model_io=False, identity_map={'r1': 'public-run'})
            second = P.export_case(canonical, level='FULL', capture_model_io=False, identity_map={'r1': 'public-run'})
        check('two independent exports are byte-identical', first == second)
        import os
        relative = os.path.relpath(old, Path.cwd())
        check('relative and absolute source paths have identical exports',
              P.export_case(P.read_case(relative), identity_map={'r1': 'public-run'}) == first)
        check('export does not mutate canonical evidence', canonical == before)
        check('Turtle bytes and digest unchanged', first['shapes.ttl'] == BODY.encode() and
              json.loads(first['result.json'])['shape']['sha256'] == hashlib.sha256(BODY.encode()).hexdigest())
        check('raw exchanges excluded everywhere', 'trace/model_io.jsonl' not in first
              and all(b'PRIVATE EXCHANGE' not in data and b'PRIVATE REPLY' not in data for data in first.values()))
        call = json.loads(first['trace/model_calls.jsonl'].splitlines()[0])
        check('provider metadata extracted before raw omission', call['provider']['attempts'] == 2 and call['usage']['total_tokens'] == 10)
        check('identity rewrite covers result and safe call records', json.loads(first['result.json'])['run_id'] == call['run_id'] == 'public-run')
        manifest = json.loads(first['details/manifest.json'])
        check('recorded time retained without fabricated finish time', manifest['case_record']['started_at'] == '2026-01-01T00:00:00Z'
              and 'finished_at' not in manifest)
        check('new unknown key is an explicit coverage failure and remains private', 'details.future_unknown' in P.unknown_keys(canonical)
              and all(b'future_unknown' not in data for data in first.values()))
        target = Path(tmp) / 'public'
        P.write_export(target, first)
        check('writer produces reader-valid snapshot', read_result(target)[1] == 'public')
        again = P.export_case(P.read_case(target), level='FULL', capture_model_io=False)
        check('public export preserves usable document and provider metadata', again['shapes.ttl'] == first['shapes.ttl']
              and json.loads(again['trace/model_calls.jsonl'].splitlines()[0])['provider'] == call['provider'])
    print(f'{len(CHECKS)} checks, ' + ('all passed' if all(CHECKS) else 'FAILED'))
    return 0 if all(CHECKS) else 1


if __name__ == '__main__':
    sys.exit(main())
