"""Durable FIFO admission and operational transitions, independent of execution algorithms.

These primitives never call a provider: the worker (``service.manager``) runs each claimed job through the
canonical runtime.
"""
from enum import Enum
import time
import uuid
import json
from .db import private_directory

from .errors import ServiceError, not_found


class JobStatus(str, Enum):
    QUEUED = 'QUEUED'
    RUNNING = 'RUNNING'
    PAUSE_REQUESTED = 'PAUSE_REQUESTED'
    CANCEL_REQUESTED = 'CANCEL_REQUESTED'
    PAUSED = 'PAUSED'
    WAITING_FOR_REVIEW = 'WAITING_FOR_REVIEW'
    COMPLETED = 'COMPLETED'
    FAILED = 'FAILED'
    CANCELLED = 'CANCELLED'


TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED'}
ACTIVE = ('RUNNING', 'PAUSE_REQUESTED', 'CANCEL_REQUESTED')
TRANSITIONS = {
    'QUEUED': {'RUNNING', 'CANCELLED'},
    'RUNNING': {'COMPLETED', 'FAILED', 'CANCELLED', 'WAITING_FOR_REVIEW', 'PAUSED',
                'PAUSE_REQUESTED', 'CANCEL_REQUESTED'},
    'PAUSE_REQUESTED': {'PAUSED', 'CANCEL_REQUESTED', 'FAILED', 'COMPLETED', 'WAITING_FOR_REVIEW'},
    'CANCEL_REQUESTED': {'CANCELLED', 'FAILED', 'COMPLETED'},
    'PAUSED': {'QUEUED', 'CANCELLED'},
    'WAITING_FOR_REVIEW': {'QUEUED', 'CANCELLED'},
    **{state: set() for state in TERMINAL},
}


def require_workspace(connection, workspace):
    row = connection.execute('SELECT id,expired FROM workspaces WHERE id=?', (workspace,)).fetchone()
    if row is None:
        raise not_found()
    if row['expired']:
        raise ServiceError('WORKSPACE_EXPIRED', 'Workspace expired; create a new workspace.', 410)


class Jobs:
    def __init__(self, db, quotas, clock=time.time):
        self.db, self.quotas, self.clock = db, quotas, clock
        # ``announce(connection, workspace, run, status)``: the service's ``status_changed``, written inside each
        # transition's transaction. None: no public events (the queue's own unit tests).
        self.announce = None

    def announce_in(self, connection, workspace, run, status):
        if self.announce is not None:
            self.announce(connection, workspace, run, status)

    def _capacity(self, connection):
        count = connection.execute("SELECT count(*) FROM jobs WHERE status='QUEUED'").fetchone()[0]
        if count >= self.quotas.max_queued_jobs:
            raise ServiceError('QUEUE_FULL', 'The job queue is full.', 429, retryable=True, retry_after=1)

    @staticmethod
    def _next_queue(connection):
        return connection.execute('SELECT coalesce(max(queue_seq),0)+1 FROM jobs').fetchone()[0]

    def submit(self, workspace, kind='translation', *, payload=None, references=None, identifier=None):
        if kind not in ('translation', 'batch', 'prepare_ontology'):
            raise ValueError('Unknown job kind.')
        identifier, now = identifier or 'run_' + uuid.uuid4().hex, self.clock()
        with self.db.transaction() as connection:
            require_workspace(connection, workspace)
            self._capacity(connection)
            connection.execute('''INSERT INTO jobs(id,workspace_id,kind,status,created,updated,queue_seq)
                                  VALUES(?,?,?,'QUEUED',?,?,?)''',
                               (identifier, workspace, kind, now, now, self._next_queue(connection)))
            if payload is not None:
                directory = private_directory(self.db.root / 'workspaces' / workspace / 'requests')
                path = directory / (identifier + '.json')
                try:
                    with path.open('x') as handle:
                        json.dump(payload, handle)
                    path.chmod(0o600)
                    connection.execute('INSERT INTO job_data(run_id,payload) VALUES(?,?)', (identifier, path.name))
                except BaseException:
                    path.unlink(missing_ok=True)
                    raise
            if references is not None:
                references(connection, identifier)
            self.announce_in(connection, workspace, identifier, 'QUEUED')
        return self.get(workspace, identifier)

    def get(self, workspace, identifier):
        with self.db.read(snapshot=True) as connection:
            require_workspace(connection, workspace)
            row = connection.execute('SELECT * FROM jobs WHERE workspace_id=? AND id=?',
                                     (workspace, identifier)).fetchone()
            if row is None:
                raise not_found()
            result = dict(row)
            extra = connection.execute('SELECT late_request,progress_incomplete FROM job_data WHERE run_id=?',
                                       (identifier,)).fetchone()
            result.update(late_request=extra['late_request'] if extra else None,
                          progress_incomplete=bool(extra['progress_incomplete']) if extra else False)
            result['queue_position'] = result['workspace_queue_position'] = None
            if row['status'] == 'QUEUED':
                result['queue_position'] = connection.execute(
                    "SELECT count(*) FROM jobs WHERE status='QUEUED' AND queue_seq<=?", (row['queue_seq'],)
                ).fetchone()[0]
                result['workspace_queue_position'] = connection.execute(
                    "SELECT count(*) FROM jobs WHERE status='QUEUED' AND workspace_id=? AND queue_seq<=?",
                    (workspace, row['queue_seq'])).fetchone()[0]
            return result

    def list(self, workspace):
        with self.db.read() as connection:
            require_workspace(connection, workspace)
            ids = [row[0] for row in connection.execute('SELECT id FROM jobs WHERE workspace_id=? ORDER BY seq',
                                                       (workspace,))]
        return [self.get(workspace, identifier) for identifier in ids]

    def claim(self, *, executable_only=False):
        with self.db.transaction() as connection:
            active = connection.execute('SELECT count(*) FROM jobs WHERE status IN (?,?,?)', ACTIVE).fetchone()[0]
            if active >= self.quotas.max_active_jobs:
                return None
            # A workspace at its limit is skipped without changing its queue position.
            row = connection.execute('''SELECT j.id,j.workspace_id FROM jobs j JOIN workspaces w
                ON w.id=j.workspace_id WHERE j.status='QUEUED' AND w.expired=0
                AND (?=0 OR EXISTS(SELECT 1 FROM job_data d WHERE d.run_id=j.id)) AND
                (SELECT count(*) FROM jobs a WHERE a.workspace_id=j.workspace_id
                 AND a.status IN ('RUNNING','PAUSE_REQUESTED','CANCEL_REQUESTED')) < ?
                ORDER BY j.queue_seq LIMIT 1''', (int(executable_only), self.quotas.max_active_jobs_per_workspace,)).fetchone()
            if row is None:
                return None
            connection.execute("UPDATE jobs SET status='RUNNING',updated=? WHERE id=? AND workspace_id=? AND status='QUEUED'",
                               (self.clock(), row['id'], row['workspace_id']))
            self.announce_in(connection, row['workspace_id'], row['id'], 'RUNNING')
            return dict(row)

    def transition(self, workspace, identifier, target, *, checkpoint=False, reason=None, result_status=None,
                   error_code=None, expected=None, review_answer=False, persisted_outcome=False, resume=None):
        """``resume`` (a stop that keeps a checkpoint): ``{'budget_day': day or None}`` records, in this same
        transaction, that the job resumes from its checkpoint and the budget day that stopped it. A stop is never
        visible before how it resumes: a maintenance sweep or a person's resume that reads PAUSED reads both too."""
        if target not in TRANSITIONS:
            raise ValueError('Unknown job status.')
        if resume is not None and set(resume) != {'budget_day'}:
            raise ValueError('A resumable stop records its budget day only.')
        with self.db.transaction() as connection:
            require_workspace(connection, workspace)
            row = connection.execute('SELECT * FROM jobs WHERE workspace_id=? AND id=?',
                                     (workspace, identifier)).fetchone()
            if row is None:
                raise not_found()
            current = row['status']
            if target not in TRANSITIONS[current] or expected is not None and current != expected:
                raise ServiceError('INVALID_TRANSITION', 'Action is not valid for this job state.', 409)
            if target == 'RUNNING':
                raise ServiceError('INVALID_TRANSITION', 'Only atomic queue claim can start a job.', 409)
            if current in ('PAUSE_REQUESTED', 'CANCEL_REQUESTED') and target in ('COMPLETED', 'WAITING_FOR_REVIEW'):
                if not persisted_outcome:
                    raise ValueError('Late completion requires a returned persisted runtime outcome.')
                connection.execute('UPDATE job_data SET late_request=? WHERE run_id=?',
                                   ('pause' if current == 'PAUSE_REQUESTED' else 'cancel', identifier))
            if target == 'PAUSED' and (not checkpoint or reason not in ('manual', 'budget', 'interrupted')):
                raise ValueError('Pause requires a durable checkpoint and a known reason.')
            if target == 'QUEUED':
                if current == 'WAITING_FOR_REVIEW' and not review_answer:
                    raise ServiceError('INVALID_TRANSITION', 'A pending review requires a valid answer.', 409)
                if not row['checkpoint']:
                    raise ServiceError('INVALID_TRANSITION', 'No durable checkpoint is available.', 409)
                self._capacity(connection)
            if target == 'COMPLETED' and result_status not in ('READY', 'REVIEW_REQUIRED', 'FAILED'):
                raise ValueError('Completed jobs require a functional result status.')
            if target != 'COMPLETED' and result_status is not None:
                raise ValueError('Functional result status exists only on completed jobs.')
            connection.execute('''UPDATE jobs SET status=?,pause_reason=?,result_status=?,error_code=?,
                checkpoint=?,updated=?,queue_seq=? WHERE workspace_id=? AND id=?''',
                               (target, reason if target == 'PAUSED' else None, result_status, error_code,
                                int(checkpoint or (target == 'QUEUED' and row['checkpoint'])), self.clock(),
                                row['queue_seq'], workspace, identifier))
            if resume is not None:
                connection.execute("UPDATE job_data SET action='resume',budget_day=? WHERE run_id=?",
                                   (resume['budget_day'], identifier))
            self.announce_in(connection, workspace, identifier, target)
        return self.get(workspace, identifier)

    def recover(self, stopped):
        """Call only with an exclusive server-process lock, before any worker starts.

        ``stopped(workspace, run)`` says where the runtime left the job: 'WAITING_FOR_REVIEW' (it persisted a
        question), 'PAUSED' or True (a resumable checkpoint), or a false value (nothing to resume: FAILED).
        Checkpoint verification belongs to the runtime; an unreadable/corrupt state must never be advertised.
        """
        with self.db.transaction() as connection:
            rows = connection.execute('SELECT * FROM jobs WHERE status IN (?,?,?)', ACTIVE).fetchall()
            for row in rows:
                cancelled = row['status'] == 'CANCEL_REQUESTED'
                found = None if cancelled else stopped(row['workspace_id'], row['id'])
                status = 'CANCELLED' if cancelled else 'WAITING_FOR_REVIEW' if found == 'WAITING_FOR_REVIEW' \
                    else 'PAUSED' if found else 'FAILED'
                checkpoint = status in ('PAUSED', 'WAITING_FOR_REVIEW')
                connection.execute('''UPDATE jobs SET status=?,checkpoint=?,pause_reason=?,error_code=?,updated=?
                    WHERE workspace_id=? AND id=?''', (status, int(checkpoint),
                    'interrupted' if status == 'PAUSED' else None,
                    'PROCESS_INTERRUPTED' if status == 'FAILED' else None, self.clock(), row['workspace_id'], row['id']))
                self.announce_in(connection, row['workspace_id'], row['id'], status)
            return len(rows)

    def requeue_budget(self, workspaces, day=None):
        """Caller invokes only after a verified ledger reset, never after a restart alone."""
        with self.db.transaction() as connection:
            rows = connection.execute('''SELECT j.* FROM jobs j JOIN workspaces w ON w.id=j.workspace_id
                LEFT JOIN job_data d ON d.run_id=j.id
                WHERE j.status='PAUSED' AND j.pause_reason='budget' AND j.checkpoint=1 AND w.expired=0
                AND (? IS NULL OR d.budget_day IS NULL OR d.budget_day!=?)
                ORDER BY j.seq''', (day, day)).fetchall()
            requeued = []
            for row in rows:
                if not workspaces.eligible(connection, row['workspace_id']):
                    continue
                try:
                    self._capacity(connection)
                except ServiceError:
                    break  # leave excess pauses durable; the next sweep may admit them
                connection.execute("UPDATE jobs SET status='QUEUED',pause_reason=NULL,updated=? WHERE workspace_id=? AND id=?",
                                   (self.clock(), row['workspace_id'], row['id']))
                self.announce_in(connection, row['workspace_id'], row['id'], 'QUEUED')
                requeued.append(row['id'])
            return requeued
