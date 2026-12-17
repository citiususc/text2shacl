"""Anonymous bearer capabilities; private workspace storage and inactivity expiry."""
import hashlib
import os
import secrets
import shutil
import time
import uuid
from datetime import datetime, timezone
from contextlib import contextmanager
import threading
import weakref

from .db import private_directory
from .errors import ServiceError, not_found
from .jobs import ACTIVE


class _Lease:
    """One workspace's file lease.

    *Shared* by every operation that uses the workspace's files, a whole run included: shared holders never wait for
    each other, so a long run never delays an upload, a submission or a read in its workspace. The *mutation* mutex
    (taken with a shared hold) serializes catalog mutations and submissions among themselves: duplicate detection,
    store rollback and quota accounting assume one at a time. *Exclusive* only removes the workspace's files; it
    waits for no shared holder beyond its timeout (the sweep only tries it), so cleanup never stalls the service.
    The exclusive holder may take shared holds itself (re-entrant); a shared holder's own exclusive attempt times out.
    """

    def __init__(self):
        self._condition = threading.Condition()
        self._shared = 0
        self._owner, self._depth = None, 0
        self.mutation = threading.RLock()

    def acquire_shared(self):
        me = threading.get_ident()
        with self._condition:
            while self._owner is not None and self._owner != me:
                self._condition.wait()
            self._shared += 1

    def release_shared(self):
        with self._condition:
            self._shared -= 1
            self._condition.notify_all()

    def try_exclusive(self, timeout):
        me = threading.get_ident()
        deadline = time.monotonic() + max(0.0, timeout)
        with self._condition:
            if self._owner == me:
                self._depth += 1
                return True
            while self._shared or self._owner is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            self._owner, self._depth = me, 1
            return True

    def release_exclusive(self):
        with self._condition:
            self._depth -= 1
            if not self._depth:
                self._owner = None
                self._condition.notify_all()


class Workspaces:
    def __init__(self, db, settings, clock=time.time):
        self.db, self.settings, self.clock = db, settings, clock
        self.root = private_directory(db.root / 'workspaces')
        self._locks = weakref.WeakValueDictionary()
        self._locks_guard = threading.Lock()

    @contextmanager
    def lease(self, identifier):
        """Keep private files alive while an admitted operation owns them.

        Every file-using executor/catalog operation must take this lease. Cleanup
        takes the same lock before its DB transaction; this ordering prevents a
        cleanup holding SQLite while waiting for a worker's filesystem lease.
        The lock registry retains no inactive workspace identifiers indefinitely.
        """
        lease = self._lease(identifier)
        lease.acquire_shared()
        try:
            yield
        finally:
            lease.release_shared()

    def _lease(self, identifier):
        with self._locks_guard:
            lease = self._locks.get(identifier)
            if lease is None:
                lease = _Lease()
                self._locks[identifier] = lease
            return lease

    @contextmanager
    def mutation(self, identifier):
        """A shared lease plus the workspace's mutation mutex: catalog registration and deletion, and admission."""
        with self.lease(identifier):
            lease = self._lease(identifier)
            with lease.mutation:
                yield

    @contextmanager
    def exclusive(self, identifier, timeout=0.0):
        """Yield whether the workspace's files are held exclusively (to remove them): False when shared holders
        remain after ``timeout`` seconds. Nothing waits longer: the caller skips (sweep) or refuses (delete)."""
        lease = self._lease(identifier)
        acquired = lease.try_exclusive(timeout)
        try:
            yield acquired
        finally:
            if acquired:
                lease.release_exclusive()

    def _create(self, connection, *, local=False, capability=None):
        identifier, capability, now = 'ws_' + uuid.uuid4().hex, capability or secrets.token_urlsafe(32), self.clock()
        connection.execute('INSERT INTO workspaces(id,capability_hash,created,activity,is_local) VALUES(?,?,?,?,?)',
                           (identifier, hashlib.sha256(capability.encode()).hexdigest(), now, now, int(local)))
        private_directory(self.root / identifier)
        ttl = self.settings.workspace_ttl_seconds if self.settings.deployment_mode == 'remote' else None
        return dict(workspace_id=identifier, capability=capability, expires_at=now + ttl if ttl else None)

    def create(self):
        with self.db.transaction() as connection:
            return self._create(connection)

    def local(self):
        """The plaintext local capability is deliberately stored once, mode 0600.

        Run under the service process lock. DB and capability-file failures are
        fail-closed; an unknown existing secret is never silently replaced.
        """
        if self.settings.deployment_mode != 'local':
            raise ValueError('Local workspace is unavailable in remote mode.')
        path = self.db.root / 'local-capability'
        with self.db.transaction() as connection:
            row = connection.execute('SELECT * FROM workspaces WHERE is_local=1').fetchone()
            if row:
                fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
                try:
                    capability = os.read(fd, 256).decode().strip()
                finally:
                    os.close(fd)
                if not secrets.compare_digest(hashlib.sha256(capability.encode()).hexdigest(), row['capability_hash']):
                    raise ValueError('Local capability file does not match the stored workspace.')
                os.chmod(path, 0o600)
                return row['id']
            capability = secrets.token_urlsafe(32)
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
            try:
                os.write(fd, capability.encode())
                os.fsync(fd)
            finally:
                os.close(fd)
            return self._create(connection, local=True, capability=capability)['workspace_id']

    def _expire(self, connection, row):
        if row['expired']:
            return True
        if self.settings.deployment_mode != 'remote':
            return False
        if self.clock() - row['activity'] <= self.settings.workspace_ttl_seconds:
            return False
        protected = connection.execute('''SELECT 1 FROM jobs WHERE workspace_id=? AND
            status IN ('RUNNING','QUEUED','PAUSE_REQUESTED','CANCEL_REQUESTED') LIMIT 1''', (row['id'],)).fetchone()
        if protected:
            return False
        connection.execute('UPDATE workspaces SET expired=1 WHERE id=?', (row['id'],))
        self._tombstone(connection, row)
        return True

    def _tombstone(self, connection, row):
        connection.execute('INSERT OR IGNORE INTO expired_workspaces VALUES(?,?,?)',
                           (row['id'], row['capability_hash'],
                            datetime.fromtimestamp(self.clock(), timezone.utc).date().isoformat()))

    def _purge_tombstones(self, connection):
        # Compare UTC dates with the injected clock, not SQLite's wall clock.
        connection.execute('''DELETE FROM expired_workspaces WHERE
            julianday(?, 'unixepoch', 'start of day') - julianday(expired_on) >= ?''',
                           (self.clock(), self.settings.expired_tombstone_days))

    def eligible(self, connection, identifier):
        """Check inactivity under a caller's admission transaction without renewing it."""
        row = connection.execute('SELECT * FROM workspaces WHERE id=?', (identifier,)).fetchone()
        return row is not None and not self._expire(connection, row)

    def verify(self, capability, *, touch=True):
        if not isinstance(capability, str) or not capability or len(capability) > 256:
            raise ServiceError('CAPABILITY_REQUIRED', 'A workspace capability is required.', 401)
        expired = False
        with self.db.transaction() as connection:
            self._purge_tombstones(connection)
            digest = hashlib.sha256(capability.encode()).hexdigest()
            tombstone = connection.execute('SELECT 1 FROM expired_workspaces WHERE capability_sha256=?',
                                           (digest,)).fetchone()
            row = connection.execute('SELECT * FROM workspaces WHERE capability_hash=?',
                                     (digest,)).fetchone()
            if row is None and tombstone is None:
                raise ServiceError('CAPABILITY_REQUIRED', 'A workspace capability is required.', 401)
            expired = tombstone is not None or self._expire(connection, row)
            if not expired and touch:
                connection.execute('UPDATE workspaces SET activity=? WHERE id=?', (self.clock(), row['id']))
        # Commit expiry before reporting it.
        if expired:
            raise ServiceError('WORKSPACE_EXPIRED', 'Workspace expired; create a new workspace.', 410)
        return row['id']

    def current(self, identifier):
        with self.db.read() as connection:
            row = connection.execute('SELECT * FROM workspaces WHERE id=? AND expired=0', (identifier,)).fetchone()
            if row is None:
                raise not_found()
            ttl = self.settings.workspace_ttl_seconds if self.settings.deployment_mode == 'remote' else None
            return dict(workspace_id=identifier, expires_at=row['activity'] + ttl if ttl else None)

    def sweep(self):
        """Expire and clean only workspaces with no worker or queued job.

        A minimal capability-hash tombstone is required to distinguish expired
        capabilities (410) from unknown capabilities (401); no private content remains.
        The tombstone expires after expired_tombstone_days.
        """
        cleaned = []
        with self.db.read() as connection:
            identifiers = [row[0] for row in connection.execute('SELECT id FROM workspaces')]
        for identifier in identifiers:
            with self.exclusive(identifier) as held:
                if not held:  # its files are in use now: an active workspace does not expire; the next tick retries
                    continue
                with self.db.transaction() as connection:
                    row = connection.execute('SELECT * FROM workspaces WHERE id=?', (identifier,)).fetchone()
                    if row is not None and self._expire(connection, row):
                        self._clean(connection, identifier)
                        cleaned.append(identifier)
        with self.db.transaction() as connection:
            self._purge_tombstones(connection)
        return cleaned

    def delete(self, identifier):
        with self.exclusive(identifier, timeout=5.0) as held:
            if not held:  # a run (or another operation) still uses the files: never removed under it
                raise ServiceError('INVALID_TRANSITION', 'The workspace is in use; cancel active work and retry.', 409,
                                   retryable=True, retry_after=1)
            self._delete(identifier)

    def _delete(self, identifier):
        with self.db.transaction() as connection:
            row = connection.execute('SELECT * FROM workspaces WHERE id=? AND expired=0', (identifier,)).fetchone()
            if row is None:
                raise not_found()
            if connection.execute('SELECT 1 FROM jobs WHERE workspace_id=? AND status IN (?,?,?) LIMIT 1',
                                  (identifier, *ACTIVE)).fetchone():
                raise ServiceError('INVALID_TRANSITION', 'Cancel active work before deleting this workspace.', 409)
            connection.execute('UPDATE workspaces SET expired=1,is_local=0 WHERE id=?', (identifier,))
            self._tombstone(connection, row)
            self._clean(connection, identifier)
            if row['is_local']:
                (self.db.root / 'local-capability').unlink()

    def _clean(self, connection, identifier):
        # Holding BEGIN IMMEDIATE excludes claims and submissions during cleanup.
        row = connection.execute('SELECT * FROM workspaces WHERE id=?', (identifier,)).fetchone()
        if row is not None:
            # Migrate legacy expired rows on first cleanup, preserving existing
            # tombstone dates on every subsequent sweep or restart.
            self._tombstone(connection, row)
        directory = self.root / identifier
        if directory.is_symlink():
            directory.unlink()
        elif directory.exists():
            shutil.rmtree(directory)
        connection.execute('DELETE FROM jobs WHERE workspace_id=?', (identifier,))
        connection.execute('DELETE FROM rate_requests WHERE key=?', ('ws:' + identifier,))
        connection.execute('DELETE FROM workspaces WHERE id=?', (identifier,))
