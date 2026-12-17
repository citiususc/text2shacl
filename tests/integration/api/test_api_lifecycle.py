"""Bounded capability tombstones and temporary fixture cleanup; offline and fake clock."""
from pathlib import Path
import sys
from tests.support.api.support import Checks, Clock, ROOT, scratch, scratch_root, settings
from datetime import datetime, timezone
import os
import signal
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from text2shacl.service.db import Database
from text2shacl.service.errors import ServiceError
from text2shacl.service.workspaces import Workspaces


def main():
    c, clock = Checks(), Clock()
    with scratch() as directory:
        config = settings(directory, remote=True, expired_tombstone_days=2)
        db = Database(directory)
        workspaces = Workspaces(db, config, clock)
        created = workspaces.create()
        root = Path(directory) / 'workspaces' / created['workspace_id']
        (root / 'private.txt').write_text('private requirement')
        clock.advance(301)
        c.raises(ServiceError, lambda: workspaces.verify(created['capability']), 'expiry is committed before 410',
                 'WORKSPACE_EXPIRED')
        workspaces.sweep()
        c.check(not root.exists(), 'sweeper removes every private workspace file')
        with db.read() as connection:
            rows = connection.execute('SELECT * FROM expired_workspaces').fetchall()
            c.check(len(rows) == 1 and set(rows[0].keys()) == {'workspace_id', 'capability_sha256', 'expired_on'},
                    'tombstone has exactly the three approved fields')
            record = dict(rows[0])
            c.check(created['capability'] not in str(record) and 'private requirement' not in str(record),
                    'tombstone contains neither plaintext capability nor private content')
            c.check(connection.execute('SELECT count(*) FROM workspaces').fetchone()[0] == 0,
                    'expired live row does not retain timestamps or workspace metadata')
        first_date = record['expired_on']
        clock.advance(86400)
        restarted = Workspaces(Database(directory), config, clock)
        restarted.sweep()
        c.raises(ServiceError, lambda: restarted.verify(created['capability']), 'restart retains unpurged expired capability',
                 'WORKSPACE_EXPIRED')
        with db.read() as connection:
            c.check(connection.execute('SELECT expired_on FROM expired_workspaces').fetchone()[0] == first_date,
                    'restart and repeated sweeps never renew tombstone retention')
        clock.value = datetime(2024, 1, 3, tzinfo=timezone.utc).timestamp() - 0.001
        restarted.sweep()
        c.raises(ServiceError, lambda: restarted.verify(created['capability']), 'retained until UTC date boundary',
                 'WORKSPACE_EXPIRED')
        clock.advance(0.001)
        restarted.sweep()
        c.raises(ServiceError, lambda: restarted.verify(created['capability']), 'purged capability is indistinguishable from unknown',
                 'CAPABILITY_REQUIRED')
        with db.read() as connection:
            c.check(connection.execute('SELECT count(*) FROM expired_workspaces').fetchone()[0] == 0,
                    'purge removes the authentication hash as well as the id')
        c.check(config.expired_tombstone_days == 2 and settings(directory).expired_tombstone_days == 30,
                'retention is configurable and defaults to the approved 30 days')
        for invalid in (0, -1, True, 1.5):
            c.raises(ValueError, lambda v=invalid: settings(directory, expired_tombstone_days=v),
                     'retention rejects nonpositive and noninteger settings')
        live = restarted.create()
        live_root = Path(directory) / 'workspaces' / live['workspace_id']
        clock.advance(301)
        started = threading.Event()
        def cleanup():
            started.set()
            return restarted.sweep()
        with ThreadPoolExecutor(1) as pool:
            with restarted.lease(live['workspace_id']):
                future = pool.submit(cleanup)
                c.check(started.wait(5), 'cleanup thread starts while a file operation owns the lease')
                # Contract reopened by A sweep that waited for a
                # lease stalled the whole maintenance loop (budget reconciliation, resets, rate pruning) for as long
                # as a run held its workspace. The sweep now only tries the lease: it skips the busy workspace,
                # leaving its files intact, and never holds SQLite against other workspaces.
                skipped = future.result(timeout=5)
                another = restarted.create()
                c.check(live['workspace_id'] not in skipped and live_root.exists()
                        and another['workspace_id'] != live['workspace_id'],
                        'expiry never waits for a held lease: the busy workspace is skipped intact, SQLite not held')
            c.check(live['workspace_id'] in restarted.sweep() and not live_root.exists(),
                    'the next sweep after the file operation releases its lease cleans the workspace')
        c.check(len(restarted._locks) == 0, 'idle lease registry retains no expired workspace ids')
        # Deleting a workspace removes its files only when nothing holds them: a holder that is not an active job
        # (a reader, a worker finishing after its status commit) makes the deletion a retryable 409.
        busy = restarted.create()
        busy_root = Path(directory) / 'workspaces' / busy['workspace_id']
        refused = None
        with restarted.lease(busy['workspace_id']):
            try:
                restarted.delete(busy['workspace_id'])
            except ServiceError as exc:
                refused = exc
        c.check(refused is not None and (refused.code, refused.status, refused.retryable) == ('INVALID_TRANSITION',
                409, True) and refused.retry_after and busy_root.exists(),
                'deleting a workspace whose files are held is a retryable 409 and removes nothing')
        restarted.delete(busy['workspace_id'])
        c.check(not busy_root.exists(), 'once the holder releases, the deletion removes the files')
        cleaning = restarted.create()
        entered = threading.Event()

        def reader():
            with restarted.lease(cleaning['workspace_id']):
                entered.set()
        with restarted.exclusive(cleaning['workspace_id']) as held:
            thread = threading.Thread(target=reader, daemon=True)
            thread.start()
            c.check(held and not entered.wait(0.5),
                    'a file operation waits while the workspace files are held exclusively (cleanup)')
        c.check(entered.wait(5), 'it proceeds once the exclusive holder releases')
        thread.join(5)
    c.check(not Path(directory).exists(), 'normal fixture exit removes temporary storage')
    error_path = None
    try:
        with scratch() as error_path:
            raise RuntimeError('synthetic test failure')
    except RuntimeError:
        pass
    c.check(error_path is not None and not Path(error_path).exists(), 'exception exit removes temporary storage')
    with scratch() as directory:
        marker = Path(directory) / 'child-ready'
        script = """from pathlib import Path
import sys, time
from tests.support.api.support import scratch
with scratch() as directory:
    marker = Path(sys.argv[1])
    temporary = marker.with_suffix('.tmp')
    temporary.write_text(directory)
    temporary.replace(marker)
    while True: time.sleep(0.01)
"""
        env = dict(os.environ)
        env['PYTHONPATH'] = os.pathsep.join((str(ROOT), str(ROOT / 'src'),
                                           str(ROOT / 'scripts/_offline_guard')))
        child = subprocess.Popen([sys.executable, '-c', script, str(marker)], env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        child_path = None
        try:
            import time
            deadline = time.monotonic() + 10
            while not marker.exists() and child.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            c.check(marker.exists(), 'subprocess entered its own real scratch fixture')
            candidate = Path(marker.read_text()).resolve()
            c.check(candidate.parent == scratch_root() and candidate.name.startswith('scratch-'),
                    'subprocess cleanup path is confined to its fixture directory')
            child_path = candidate
            child.send_signal(signal.SIGTERM)
            stdout, stderr = child.communicate(timeout=10)
            c.check(child.returncode == 143 and not child_path.exists() and not stdout and not stderr,
                    'SIGTERM unwinds the fixture and removes its private directory')
        finally:
            if child.poll() is None:
                child.kill()
                child.communicate()
            if child_path is not None and child_path.exists():
                import shutil
                shutil.rmtree(child_path)
        import scripts.run_tests as run_tests
        # The runner kills a timed-out child with SIGKILL; its enclosing state
        # directory, rather than a child finally block, must own cleanup.
        marker.unlink()
        child_script = script
        result = run_tests.run_command('api-cleanup-timeout', [sys.executable, '-c', child_script, str(marker)], 10)
        c.check(result['code'] == 124 and marker.exists(), 'real runner times out a child after it creates fixture data')
        candidate = Path(marker.read_text()).resolve()
        c.check(candidate.parent.parent.name.startswith('text2shacl-state-') and not candidate.is_relative_to(ROOT)
                and not candidate.exists(),
                'runner-owned state (never the tree) removes fixture data after SIGKILL, without child cleanup')
    c.finish()


if __name__ == '__main__':
    main()
