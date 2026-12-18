"""Recorder segments remain local while optional model exchanges consolidate."""
from tests.support.paths import ROOT as TEST_ROOT

ROOT = TEST_ROOT

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from text2shacl.runtime.persistence.projection import CanonicalCase, export_case, write_export
from text2shacl.runtime.persistence.readers import read_result
from text2shacl.runtime.persistence.records import PersistenceError

CHECKS = []


def check(label, condition):
    CHECKS.append(bool(condition))
    print(('ok   ' if condition else 'FAIL ') + label)


def refused(action):
    try:
        action()
    except PersistenceError:
        return True
    return False


def main():
    case = CanonicalCase(result={'run_id': 'r', 'status': 'FAILED'}, details={
        'execution_trace': {'run_id': 'r', 'events': [{'seq': 1, 'node': 'first'}, {'seq': 2, 'node': 'resume'}]},
        'model_call_log': [{'seq': 1, 'role': 'first'}, {'seq': 2, 'role': 'second'}]})
    for number, segment in enumerate(('initial', 'resume-1'), 1):
        case.events[segment] = [{'record': 'run', 'run_id': 'r', 'capture_model_io': True},
            {'record': 'step', 'run_id': 'r', 'step_id': 'S000001', 'seq': 1,
             'attempts': [{'call_seq': number, 'model_io_ref': 'model_io.jsonl#1'}]}]
        case.model_io.append({'segment': segment, 'call_seq': number, 'response': {'content': segment}})
    before = deepcopy(case)
    full = export_case(case)
    events = [json.loads(line) for line in full['trace/events.jsonl'].splitlines()]
    check('export is pure', case == before)
    check('steps with repeated local ids retain distinct segment scopes',
          {(r['segment'], r['step_id']) for r in events if r['record'] == 'step'} ==
          {('initial', 'S000001'), ('resume-1', 'S000001')})
    check('local seq remains local rather than inventing global ordering',
          [r['seq'] for r in events if r['record'] == 'step'] == [1, 1])
    check('lightweight sequence remains its own cumulative stream',
          [json.loads(line)['seq'] for line in full['trace/execution_trace.jsonl'].splitlines()[1:]] == [1, 2])
    check('no capture references remain with capture false', b'model_io_ref' not in full['trace/events.jsonl']
          and 'trace/model_io.jsonl' not in full)
    captured = export_case(case, capture_model_io=True)
    events = [json.loads(line) for line in captured['trace/events.jsonl'].splitlines()]
    check('consolidated exchange references use distinct line numbers',
          [r['attempts'][0]['model_io_ref'] for r in events if r['record'] == 'step'] ==
          ['model_io.jsonl#1', 'model_io.jsonl#2'])
    check('each exchange keeps its segment', {json.loads(line)['segment'] for line in
          captured['trace/model_io.jsonl'].splitlines()} == {'initial', 'resume-1'})
    duplicate = deepcopy(case)
    duplicate.model_io.append(duplicate.model_io[0])
    check('ambiguous exchange identity rejected', refused(lambda: export_case(duplicate, capture_model_io=True)))
    case.artifacts['0' * 64 + '.ttl'] = b'wrong digest'
    check('artifact digest corruption rejected', refused(lambda: export_case(case)))
    case.artifacts = {hashlib.sha256(b'actual').hexdigest() + '.ttl': b'actual'}
    full = export_case(case)
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp) / 'public'
        write_export(directory, full)
        check('complete hash-indexed snapshot accepted', read_result(directory)[1] == 'public')
        (directory / 'trace/events.jsonl').write_bytes(b'changed\n')
        check('mixed snapshot revision rejected before consuming details', refused(lambda: read_result(directory)))
    print(f'{len(CHECKS)} checks, ' + ('all passed' if all(CHECKS) else 'FAILED'))
    return 0 if all(CHECKS) else 1


if __name__ == '__main__':
    sys.exit(main())
