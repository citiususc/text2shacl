"""Private path registration, move/copy ambiguity, legacy and managed isolation."""
from tests.support.paths import ROOT as TEST_ROOT

ROOT = TEST_ROOT

import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
from unittest.mock import patch

from text2shacl.runtime.persistence import state_store as S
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
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        with patch.dict(os.environ, {'TEXT2SHACL_PROVIDER_STATE_DIR': str(base / 'provider')}):
            check('provider isolation anchor owns runtime namespace', S.state_root() == base / 'provider/runtime')
            public = base / 'public'
            run = S.create_run(public, 'same-id')
            check('state lives outside public output', run.state_dir.is_dir() and not list(public.iterdir())
                  and public not in run.state_dir.parents)
            check('opaque storage id differs from run id', run.storage_id != run.run_id and len(run.storage_id) == 32)
            check('root and run directories are 0700', all(stat.S_IMODE(p.stat().st_mode) == 0o700
                  for p in (S.state_root(), S.state_root() / 'runs', run.state_dir)))
            check('registry is 0600', stat.S_IMODE((S.state_root() / 'registry.sqlite3').stat().st_mode) == 0o600)
            check('exact OFF binding resolves without identity file', S.resolve_run(public) == run)
            check('existing binding cannot be overwritten', refused(lambda: S.create_run(public, 'other')))
            other = S.create_run(base / 'other', 'same-id')
            check('same user run id in distinct directories has distinct state', other.storage_id != run.storage_id)
            (public / 'interaction_request.json').write_text(json.dumps({'run_id': 'same-id'}))
            duplicate = base / 'duplicate'
            shutil.copytree(public, duplicate)
            check('ambiguous reused id refuses before continuity consumption', refused(lambda: S.resolve_run(duplicate)))
            unique = S.create_run(base / 'unique', 'unique-id')
            (unique.public_dir / 'interaction_request.json').write_text(json.dumps({'run_id': 'unique-id'}))
            copy = base / 'copy'
            shutil.copytree(unique.public_dir, copy)
            check('copy cannot claim live original state', refused(lambda: S.resolve_run(copy)))
            moved = base / 'moved'
            unique.public_dir.rename(moved)
            restored = S.resolve_run(moved)
            check('unambiguous move retains same state and locks', restored.state_dir == unique.state_dir
                  and restored.storage_id == unique.storage_id)
            check('registry follows the moved path', S.resolve_run(moved) == restored)
            check('copy remains refused after rebinding', refused(lambda: S.resolve_run(copy)))
            (restored.state_dir / 'consumed-token.json').write_text('{}')
            check('move shares consumption markers', (S.resolve_run(moved).state_dir / 'consumed-token.json').is_file())
            (moved / 'interaction_request.json').write_text(json.dumps({'run_id': 'wrong'}))
            check('identity mismatch refuses exact path', refused(lambda: S.resolve_run(moved)))
            lost = S.create_run(base / 'off-pause', 'off-id')
            lost.public_dir.rename(base / 'off-moved')
            check('moved OFF pause without public identity fails', refused(lambda: S.resolve_run(base / 'off-moved')))
            check('public private overlap refused', refused(lambda: S.create_run(S.state_root() / 'public', 'bad')))
            service = base / 'service'
            with S.managed_private_directory(service):
                paths = S.create_run(service / 'run', 'managed')
                check('explicit service context retains private directory', paths.managed and paths.state_dir == paths.public_dir)
                check('service resolution uses managed context', S.resolve_run(service / 'run').managed)
            check('managed context does not leak', refused(lambda: S.resolve_run(service / 'run')))
            legacy = base / 'legacy'
            legacy.mkdir()
            for name, value in {'run_config.json': {}, 'resolved_config.json': {'run_id': 'legacy'},
                                'manifest.json': {'run_id': 'legacy', 'started_at': '2020-01-01'},
                                'suspended_state.json': {}}.items():
                (legacy / name).write_text(json.dumps(value))
            check('complete legacy layout remains detectable', S.resolve_run(legacy).legacy)
            (legacy / 'manifest.json').unlink()
            check('partial legacy publication rejected', refused(lambda: S.resolve_run(legacy)))
            link = base / 'link'
            link.symlink_to(public, target_is_directory=True)
            check('symlink boundary refused', refused(lambda: S.resolve_run(link)))
        with patch.dict(os.environ, {'TEXT2SHACL_PROVIDER_STATE_DIR': '', 'XDG_STATE_HOME': str(base / 'xdg')}):
            check('XDG durable root respected', S.state_root() == base / 'xdg/text2shacl/runtime')
        with patch.dict(os.environ, {'TEXT2SHACL_PROVIDER_STATE_DIR': '', 'XDG_STATE_HOME': ''}):
            check('default is durable home state', S.state_root() == Path.home() / '.local/state/text2shacl/runtime')
    print(f'{len(CHECKS)} checks, ' + ('all passed' if all(CHECKS) else 'FAILED'))
    return 0 if all(CHECKS) else 1


if __name__ == '__main__':
    sys.exit(main())
