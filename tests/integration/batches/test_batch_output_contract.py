"""Observe initial, per-item and terminal batch snapshots and combined privacy."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

from tests.integration.batches import test_batch_runs as b
import text2shacl.runtime.batch_runs as runtime
from text2shacl.runtime.persistence import projection
from text2shacl.runtime.persistence.readers import read_result
from text2shacl.runtime.persistence.state_store import resolve_run

CHECKS = []


def check(label, condition):
    CHECKS.append(bool(condition))
    print(('ok   ' if condition else 'FAIL ') + label)


def _lock_held(path):
    """Whether another open description holds ``batch.lock`` exclusively (a non-blocking probe, released at once)."""
    import fcntl
    with open(path, 'a+', encoding='utf-8') as probe:
        try:
            fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
        return False


def main():
    for mode in ('independent', 'combined'):
        snapshots, locked = [], []
        writer = projection.write_export
        def observe(directory, files, **kwargs):
            record = json.loads(files.get('result.json', b'{}'))
            if record.get('scope') == 'batch':
                snapshots.append(record)
                locked.append(_lock_held(resolve_run(directory).state_dir / 'batch.lock'))
            return writer(directory, files, **kwargs)
        original_run = runtime.CombinedRun.run
        def with_future(self):
            result, shape = original_run(self)
            return {**result, 'future_unowned': 'PRIVATE FUTURE'}, shape
        with patch.object(projection, 'write_export', side_effect=observe), patch.object(runtime.CombinedRun, 'run', with_future):
            outcome, models = b.execute('snapshot-' + mode, mode,
                [{'id': 'first', 'constraint': b.CORE['text']}, {'id': '../last', 'constraint': b.CORE['text']}],
                [(b.CORE,), (b.CORE,)], tracing={'mode': 'FULL'})
        root = Path(outcome.run_directory)
        private = resolve_run(root).state_dir
        parent, kind = read_result(root)
        check(mode + ': initial snapshot has all ordered pending items', len(snapshots) == 4
              and [i['status'] for i in snapshots[0]['items']] == ['PENDING', 'PENDING']
              and all([i['id'] for i in r['items']] == ['first', '../last'] for r in snapshots))
        check(mode + ': each item updates a nonterminal parent', not any(r['terminal'] for r in snapshots[:3])
              and [i['status'] for i in snapshots[1]['items']] == ['READY', 'PENDING']
              and [i['status'] for i in snapshots[2]['items']] == ['READY', 'READY'])
        check(mode + ': every parent snapshot is published under the batch lock', len(locked) == 4 and all(locked))
        check(mode + ': final snapshot is explicitly terminal', kind == 'public' and parent['terminal'] is True
              and parent['status'] == outcome.status and b.unused(models) == {})
        check(mode + ': lock, parent state and configuration are private', (private / 'run_config.json').is_file()
              and not any((root / p).exists() for p in ('run_config.json', 'summary.json', 'batch.lock', 'generated_shapes.ttl')))
        if mode == 'combined':
            check('combined publishes only the final joint document', not list((root / 'items').rglob('shapes.ttl'))
                  and (private / 'generated_shapes.ttl').is_file() and (root / 'shapes.ttl').read_text() == outcome.shape)
            check('unknown combined keys stay lossless privately and outside public output',
                  json.loads((private / 'result.json').read_text())['combined_result']['future_unowned'] == 'PRIVATE FUTURE'
                  and all(b'PRIVATE FUTURE' not in p.read_bytes() for p in root.rglob('*') if p.is_file()))
        else:
            check('independent keeps individual public results and documents', not (root / 'shapes.ttl').exists()
                  and all(read_result(root / 'items' / i.safe_id)[0]['scope'] == 'batch_item' for i in outcome.items))
        check(mode + ': item safe IDs stay confined', all('/' not in i.safe_id and i.safe_id not in ('..', '.') for i in outcome.items))
    print(f'{len(CHECKS)} checks, ' + ('all passed' if all(CHECKS) else 'FAILED'))
    return 0 if all(CHECKS) else 1


if __name__ == '__main__':
    sys.exit(main())
