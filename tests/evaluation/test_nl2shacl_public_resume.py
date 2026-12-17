"""Explicit benchmark completeness and compaction accept old and new cases."""
import json
from pathlib import Path
import sys
import tempfile

from evaluation.nl2shacl.runner import case_complete, compact, RunError
from text2shacl.runtime.persistence import projection as P, records as R
from tests.integration.persistence.test_run_records import BODY

CHECKS = []


def check(label, condition):
    CHECKS.append(bool(condition))
    print(('ok   ' if condition else 'FAIL ') + label)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for status in ('READY', 'FAILED'):
            case_id = status.lower()
            old = root / 'old' / 'cases' / case_id
            shape = BODY if status == 'READY' else None
            R.write_case_records(old, level='full', request={'constraint': 'x'}, details={}, shape=shape,
                result={'id': case_id, 'status': status, 'output_shacl_sha256': __import__('hashlib').sha256(BODY.encode()).hexdigest() if shape else None})
            public = root / 'new' / 'cases' / case_id
            P.write_export(public, P.export_case(P.read_case(old)))
            check(status + ': old and new terminal cases complete', case_complete(old) and case_complete(public))
            before = compact(root / 'old', [case_id])[0]
            after = compact(root / 'new', [case_id])[0]
            check(status + ': compact preserves official predictions including null', before == after)
        pending = root / 'new/cases/pending'
        pending.mkdir()
        (pending / 'result.json').write_text(json.dumps({'scope': 'batch', 'mode': 'independent', 'terminal': False,
            'status': 'PENDING', 'items': [], 'shape': None}))
        check('result file alone never establishes completion', not case_complete(pending))
        try:
            compact(root / 'new', ['pending'])
            refused = False
        except RunError:
            refused = True
        check('compact refuses a progressive snapshot', refused)
    print(f'{len(CHECKS)} checks, ' + ('all passed' if all(CHECKS) else 'FAILED'))
    return 0 if all(CHECKS) else 1


if __name__ == '__main__':
    sys.exit(main())
