"""Both output contracts remain readable; malformed public identities fail closed."""
from tests.support.paths import ROOT

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from text2shacl.runtime.persistence import records as R
from text2shacl.runtime.persistence.readers import dispatch, read_result, safe_path

CHECKS = []


def check(label, condition):
    CHECKS.append(bool(condition))
    print(('ok   ' if condition else 'FAIL ') + label)


def refused(action):
    try:
        action()
    except (R.PersistenceError, FileNotFoundError):
        return True
    return False


def main():
    fixture = ROOT / 'tests/fixtures/persistence'
    old = json.loads((fixture / 'legacy_case.json').read_text())
    new = json.loads((fixture / 'public_case.json').read_text())
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, result in (('old', old), ('new', new)):
            directory = root / name
            directory.mkdir()
            (directory / 'result.json').write_text(json.dumps(result))
        before = R.load_case_details(str(root / 'old'))
        after = R.load_case_details(str(root / 'new'))
        check('old and new retain warnings and reviews exactly', all(after[k] == v for k, v in before.items()))
        check('new restores distinct functional verdicts', after['artifact_valid'] and not new['valid']
              and after['document_complete'] and after['review_required'])
        check('minimal phases are absent for both contracts', R.load_phase_records(str(root / 'old')) == {}
              and R.load_phase_records(str(root / 'new')) == {})
        for scope in ('single', 'batch_item'):
            check(f'dispatch {scope}', dispatch({**new, 'scope': scope}) == 'public')
        for key in ('format', 'records', 'details_in_trace'):
            check(f'mixed discriminator rejected: {key}', refused(lambda: dispatch({**new, key: old.get(key)})))
        for key in ('valid', 'document_complete', 'review_required', 'artifact_valid'):
            check(f'invalid flag rejected: {key}', refused(lambda: dispatch({**new, key: 0})))
        for key in ('warnings', 'reviews', 'assumptions', 'constraints'):
            check(f'invalid list rejected: {key}', refused(lambda: dispatch({**new, key: None})))
        check('nullable artifact validity is retained', dispatch({**new, 'artifact_valid': None}) == 'public')
        check('unknown scope rejected', refused(lambda: dispatch({**new, 'scope': 'unknown'})))
        check('pending single cannot masquerade as functional', refused(lambda: dispatch({**new, 'status': 'SUSPENDED'})))
        parent = {'scope': 'batch', 'mode': 'independent', 'terminal': False, 'shape': None,
                  'items': [{'id': 'a', 'safe_id': 'a', 'status': 'SUSPENDED'}]}
        check('nonterminal batch snapshot accepted', dispatch(parent) == 'public')
        check('terminal pending parent rejected', refused(lambda: dispatch({**parent, 'terminal': True})))
        check('terminal flag mandatory for batch', refused(lambda: dispatch({k: v for k, v in parent.items() if k != 'terminal'})))
        check('duplicate item identity rejected', refused(lambda: dispatch({**parent, 'items': parent['items'] * 2})))
        check('colliding safe ids rejected', refused(lambda: dispatch({**parent, 'items': [*parent['items'], {'id': 'b', 'safe_id': 'a'}]})))
        for path in ('../outside.json', '/etc/passwd', 'details/../../outside', 'trace\\events.jsonl', './result.json'):
            check(f'unsafe reference rejected: {path}', refused(lambda: safe_path(root, path)))
        (root / 'link').symlink_to(root / 'new', target_is_directory=True)
        check('symlink case boundary rejected', refused(lambda: safe_path(root / 'link', 'result.json')))
        corrupt = copy.deepcopy(old)
        corrupt['records'] = {'generation': '../outside.json'}
        check('legacy arbitrary reference rejected', refused(lambda: dispatch(corrupt)))
        full = root / 'new'
        (full / 'details').mkdir()
        (full / 'details/understanding.json').write_text(json.dumps({'completion': {'assumptions': []}, 'constraints': []}))
        check('empty recorded phase remains empty', R.load_phase_records(str(full)) == {'understanding': {'constraints': []}})
        check('absent IR never fabricated', 'semantic_groundings' not in R.load_phase_records(str(full))['understanding'])
        (full / 'trace').mkdir()
        R.write_jsonl_atomic(str(full / 'trace/model_calls.jsonl'), [{'record_type': 'call', 'seq': 1}] * 2)
        check('duplicate logical call rejected', refused(lambda: R.load_case_details(str(full))))
        (full / 'trace/model_calls.jsonl').write_text('{"seq":')
        check('partial public call publication rejected', refused(lambda: R.load_case_details(str(full))))
        (full / 'trace/model_calls.jsonl').unlink()
        (full / 'shapes.ttl').write_text('unexpected')
        check('unreferenced shape rejected', refused(lambda: read_result(full)))
        result = {**new, 'shape': {'path': 'shapes.ttl', 'sha256': 'wrong', 'bytes': 10}}
        (full / 'result.json').write_text(json.dumps(result))
        check('shape digest mismatch rejected', refused(lambda: read_result(full)))
        empty = root / 'legacy-empty'
        empty.mkdir()
        (empty / 'shapes.ttl').write_bytes(b'')
        ref = {'path': 'shapes.ttl', 'sha256': hashlib.sha256(b'').hexdigest(), 'bytes': 0}
        (empty / 'result.json').write_text(json.dumps({**old, 'shape': ref}))
        check('legacy empty documents remain inspectable without rewriting their verdict', read_result(empty)[1] == 'legacy')
        (empty / 'result.json').write_text(json.dumps({**new, 'shape': ref}))
        check('new public contract refuses an empty usable document', refused(lambda: read_result(empty)))
    print(f'{len(CHECKS)} checks, ' + ('all passed' if all(CHECKS) else 'FAILED'))
    return 0 if all(CHECKS) else 1


if __name__ == '__main__':
    sys.exit(main())
