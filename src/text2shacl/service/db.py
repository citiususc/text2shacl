"""One SQLite ledger. Every mutation uses BEGIN IMMEDIATE; each operation owns its connection."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import sqlite3

SCHEMA = '''
CREATE TABLE IF NOT EXISTS workspaces (
 id TEXT PRIMARY KEY, capability_hash TEXT NOT NULL UNIQUE,
 created REAL NOT NULL, activity REAL NOT NULL, expired INTEGER NOT NULL DEFAULT 0,
 is_local INTEGER NOT NULL DEFAULT 0);
CREATE UNIQUE INDEX IF NOT EXISTS one_local_workspace ON workspaces(is_local) WHERE is_local=1;
CREATE TABLE IF NOT EXISTS expired_workspaces (
 workspace_id TEXT PRIMARY KEY, capability_sha256 TEXT NOT NULL UNIQUE,
 expired_on TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS jobs (
 seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL UNIQUE,
 workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
 kind TEXT NOT NULL, status TEXT NOT NULL, result_status TEXT,
 pause_reason TEXT, error_code TEXT, created REAL NOT NULL, updated REAL NOT NULL,
 checkpoint INTEGER NOT NULL DEFAULT 0, queue_seq INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS job_queue ON jobs(status,queue_seq);
CREATE TABLE IF NOT EXISTS job_data (
 run_id TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
 payload TEXT NOT NULL, action TEXT NOT NULL DEFAULT 'execute', answer TEXT,
 late_request TEXT, progress_incomplete INTEGER NOT NULL DEFAULT 0, budget_day TEXT);
CREATE TABLE IF NOT EXISTS event_counters (
 run_id TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE, last_seq INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS interactions (
 workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
 run_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE, id TEXT PRIMARY KEY,
 runtime_id TEXT NOT NULL, item_id TEXT, checkpoint_version TEXT NOT NULL,
 UNIQUE(run_id,runtime_id,checkpoint_version));
CREATE TABLE IF NOT EXISTS answered_checkpoints (
 checkpoint_version TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE);
CREATE TABLE IF NOT EXISTS public_events (
 workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
 run_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE, seq INTEGER NOT NULL,
 body TEXT NOT NULL, source_run TEXT, segment TEXT, source_sequence INTEGER, source_digest TEXT,
 PRIMARY KEY(run_id,seq), UNIQUE(run_id,source_run,segment,source_sequence));
CREATE TABLE IF NOT EXISTS ontologies (
 id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
 content_sha256 TEXT NOT NULL, name TEXT NOT NULL, format TEXT NOT NULL,
 identity TEXT NOT NULL, triples INTEGER NOT NULL, terms INTEGER NOT NULL,
 created REAL NOT NULL, deleted INTEGER NOT NULL DEFAULT 0,
 UNIQUE(workspace_id,content_sha256));
CREATE TABLE IF NOT EXISTS ontology_references (
 workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
 run_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
 ontology_id TEXT NOT NULL REFERENCES ontologies(id),
 PRIMARY KEY(workspace_id,run_id,ontology_id));
CREATE TABLE IF NOT EXISTS public_ontologies (
 id TEXT PRIMARY KEY, entry_key TEXT NOT NULL UNIQUE);
CREATE TABLE IF NOT EXISTS public_ontology_references (
 workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
 run_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
 ontology_id TEXT NOT NULL REFERENCES public_ontologies(id),
 PRIMARY KEY(workspace_id,run_id,ontology_id));
CREATE TABLE IF NOT EXISTS rate_requests (key TEXT NOT NULL, at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS rate_window ON rate_requests(key,at);
CREATE TABLE IF NOT EXISTS budget_entries (
 id TEXT PRIMARY KEY, day TEXT NOT NULL, created REAL NOT NULL, state TEXT NOT NULL,
 chat_input_tokens INTEGER NOT NULL, chat_output_tokens INTEGER NOT NULL,
 embedding_tokens INTEGER NOT NULL, physical_attempts INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS budget_day ON budget_entries(day,state);
'''


def private_directory(path):
    """Reject symlink components before accessing admin-owned service storage.

    Parent directories must be trusted by the administrator; this is not a defence
    against another OS user who can replace those directories concurrently.
    """
    path = Path(path).absolute()
    for component in (*reversed(path.parents), path):
        if component.is_symlink():
            raise ValueError('Service storage must not contain symlink components.')
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path, 0o700)
    return path


class Database:
    def __init__(self, data_root):
        self.root = private_directory(data_root)
        self.path = self.root / 'service.sqlite3'
        if self.path.is_symlink():
            raise ValueError('Service database must not be a symlink.')
        # Precreate without following links and with private permissions.
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        os.close(fd)
        os.chmod(self.path, 0o600)
        with self.read() as connection:
            connection.execute('PRAGMA journal_mode=WAL')
            connection.executescript(SCHEMA)
            if 'source_digest' not in {row[1] for row in connection.execute('PRAGMA table_info(public_events)')}:
                connection.execute('ALTER TABLE public_events ADD COLUMN source_digest TEXT')
            if 'budget_day' not in {row[1] for row in connection.execute('PRAGMA table_info(job_data)')}:
                connection.execute('ALTER TABLE job_data ADD COLUMN budget_day TEXT')

    def connect(self):
        connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute('PRAGMA foreign_keys=ON')
        connection.execute('PRAGMA synchronous=FULL')
        connection.execute('PRAGMA secure_delete=ON')
        return connection

    @contextmanager
    def transaction(self):
        connection = self.connect()
        try:
            connection.execute('BEGIN IMMEDIATE')
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    @contextmanager
    def read(self, *, snapshot=False):
        connection = self.connect()
        try:
            if snapshot:
                connection.execute('BEGIN')
            yield connection
        finally:
            connection.close()
