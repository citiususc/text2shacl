"""One service process: its workers run the queued jobs through the canonical runtime, its startup recovers the jobs a
previous process left active, its sweeps expire workspaces and requeue budget pauses."""
import fcntl
import os
import threading
import time
import json
import uuid
from .events import Events
from .executor import Executor
from .results import Results
from .reviews import Reviews
from .budget import BudgetInsufficient
from .errors import ServiceError, not_found
from .jobs import ACTIVE
from text2shacl.config import RunConfigError
from text2shacl.runtime.run_control import RunInterrupted
from text2shacl.review.uncertainty_policy import DEFAULT_REVIEW_SENSITIVITY

from .budget import DailyBudgetLimiter
from .catalog import Catalog
from .ingest import Ingest
from .db import Database
from .jobs import Jobs
from .ratelimit import HTTPRateLimiter
from .workspaces import Workspaces


class Service:
    def __init__(self, settings, clock=time.time, *, models_factory=None, embedder_factory=None):
        self.settings, self.clock = settings, clock
        self.db = Database(settings.data_root)
        self.workspaces = Workspaces(self.db, settings, clock)
        self.catalog = Catalog(self.workspaces)
        self.ingest = Ingest(self.catalog)
        self.jobs = Jobs(self.db, settings.quotas, clock)
        self.budget = DailyBudgetLimiter(self.db, settings.budget, clock)
        self.rate = HTTPRateLimiter(self.db, settings.rate_limit, clock)
        self.events = Events(self.db, clock)
        self.events.progress_detail = self.progress_detail()
        self.jobs.announce = self.events.announce_status
        self.executor = Executor(self, models_factory, embedder_factory)
        self.results = Results(self)
        self.reviews = Reviews(self)
        self._workers = []
        self._budget_day = self.budget.period()[0]
        self._process_fd = None
        self._thread = None
        self._stop = threading.Event()

    def start(self):
        if self._process_fd is not None:
            raise RuntimeError('Service is already running.')
        fd = os.open(self.db.root / 'server.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            os.close(fd)
            raise RuntimeError('Another server process owns this service storage.') from None
        self._process_fd = fd
        try:
            self.ingest = Ingest(self.catalog)
            self.catalog.public.load()
            if self.settings.deployment_mode == 'local':
                self.workspaces.local()
            self.budget.reconcile(restart=True)
            self.rate.prune()
            with self.db.read() as connection:  # the jobs a previous process left active, to announce below
                active = [tuple(row) for row in connection.execute(
                    'SELECT workspace_id,id FROM jobs WHERE status IN (?,?,?)', ACTIVE)]
            self.jobs.recover(self.recovered_stop)
            self._stop.clear()
            self.events.start()
            for workspace, run in active:  # PAUSED, WAITING_FOR_REVIEW, CANCELLED or FAILED: a stream sees it
                self._event(workspace, run, self.jobs.get(workspace, run)['status'])
            for index in range(self.settings.quotas.max_active_jobs):
                worker = threading.Thread(target=self._work, name='text2shacl-worker-' + str(index), daemon=True)
                self._workers.append(worker)
                worker.start()
            self._thread = threading.Thread(target=self._sweep, name='text2shacl-expiry', daemon=True)
            self._thread.start()
        except BaseException:
            self.stop()
            raise

    def _sweep(self):
        while not self._stop.wait(1):
            for maintenance in (self.workspaces.sweep, self.budget.reconcile, self.rate.prune, self.reset_budget):
                try:
                    maintenance()
                except Exception:
                    # No provider data or private paths enter logs. Retry durable
                    # work next tick; one failed cleanup cannot retain IP history.
                    continue

    def reset_budget(self):
        day = self.budget.period()[0]
        for run in self.jobs.requeue_budget(self.workspaces, day):
            with self.db.read() as connection:
                row = connection.execute('SELECT workspace_id FROM jobs WHERE id=?', (run,)).fetchone()
            if row:
                self._event(row[0], run, 'QUEUED')

    def progress_detail(self):
        """``steps`` (step events from the trace) or ``lifecycle_only`` (minimal persistence, no trace)."""
        return 'lifecycle_only' if self.settings.persistence_level == 'minimal' else 'steps'

    def _event(self, workspace, run, status):
        """The supplementary event of a transition to ``status``: ``queue_position``
        (QUEUED), ``interaction_requested`` (WAITING_FOR_REVIEW) or ``result_ready`` (COMPLETED). The transition's
        ``status_changed`` is written by the transition itself, in its transaction; this one follows it only while
        ``status`` is still the run's latest announced status, and once."""
        try:
            job = self.jobs.get(workspace, run)
            if job['status'] != status:
                return
            if status == 'QUEUED':
                kind, data = 'queue_position', {'position': job['queue_position'],
                                                'workspace_position': job['workspace_queue_position']}
            elif status == 'WAITING_FOR_REVIEW':
                pending = self.reviews.pending(workspace, run)['pending']  # the same projection as GET /reviews
                kind, data = 'interaction_requested', {
                    'pending': len(pending), 'interaction_ids': sorted(p['interaction_id'] for p in pending),
                    'item_ids': sorted(p['item_id'] for p in pending if p['item_id'] is not None)}
            elif status == 'COMPLETED':
                kind, data = 'result_ready', {'result_status': job['result_status']}
            else:
                return
            self.events.add_following(workspace, run, status, kind, data)
        except Exception:
            self.events.flag(run)

    def recovered_stop(self, workspace, run):
        """Where a job a previous process left active stands, from what the runtime persisted: 'PAUSED' for a resumable
        stop (a preparation boundary, or a run's or a batch's
        pending interruption); 'WAITING_FOR_REVIEW' when the runtime suspended for an answer (a run's interaction
        checkpoint, or a batch whose persisted parent is SUSPENDED); None when the runtime could resume nothing
        (FAILED): a combined batch stopped in its document phase, or a batch interruption already consumed by a
        resume that crashed before archiving it, included. A corrupt or consumed
        checkpoint is never advertised, nor one whose publication the process did not complete:
        every check is the runtime's own — what its resume verifies and reads before it consumes anything."""
        from text2shacl.runtime.batch_runs import checkpoints_agree, pending_interruption_resumable, \
            resume_inputs_published
        from text2shacl.runtime.runs import checkpoint_resumable
        from text2shacl.runtime.run_state import _digest
        directory = self.executor.directory(workspace, run)
        if (directory / 'preparation_checkpoint.json').is_file():
            return 'PAUSED'
        try:
            if not (directory / 'batch_request.json').is_file():  # a single run (a batch writes it first)
                if not checkpoint_resumable(directory):
                    return None
                own = json.loads((directory / 'suspended_state.json').read_text())
                return 'PAUSED' if own['body'].get('interruption') else 'WAITING_FOR_REVIEW'
            interruption = directory / 'interruption.json'
            if interruption.exists() and not pending_interruption_resumable(directory):
                # A cancelled batch, a combined document-phase stop, an interruption already consumed by a resume
                # that crashed before archiving it, or one whose parent records were not all published.
                return None
            records = {}
            for path in directory.glob('items/*/suspended_state.json'):
                record = json.loads(path.read_text())
                if _digest(record['body']) != record['sha256'] or (path.parent / ('consumed-' + record['sha256'] + '.json')).exists():
                    return None
                records[path] = record
            if not checkpoints_agree(directory):
                # The parent does not yet say what each item's checkpoint is: what a resume or an answer selects
                # would skip or misread an item (an answered item interrupted again before its parent was rewritten).
                return None
            if interruption.is_file():
                return 'PAUSED'
            # Only the parent's own interruption resumes a batch (``resume_batch``); items waiting for answers make it
            # wait once the runtime recorded the batch SUSPENDED, with every input an answer's continuation reads.
            asking = any(not record['body'].get('interruption') for record in records.values())
            parent = json.loads((directory / 'result.json').read_text())
            return 'WAITING_FOR_REVIEW' if asking and parent.get('status') == 'SUSPENDED' \
                and resume_inputs_published(directory) else None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def submit(self, workspace, body, *, kind='translation'):
        self.budget.admit_translation()
        with self.workspaces.mutation(workspace):  # never interleaved with a deletion of the ontologies it copies
            payload = self.normalize(body, kind)
            run = 'run_' + uuid.uuid4().hex
            items = payload.get('items') or [payload]
            for item in items:
                self.catalog.get(workspace, item['ontology_id'])
            if kind != 'prepare_ontology':
                try:
                    self.executor.config(workspace, run, payload)
                except RunConfigError:
                    raise ServiceError('VALIDATION_ERROR', 'Run configuration is invalid.', 422) from None
            def references(connection, identifier):
                for item in items:
                    self.catalog.reference(connection, workspace, item['ontology_id'], identifier)
            job = self.jobs.submit(workspace, kind, payload=payload, references=references, identifier=run)
            self._event(workspace, run, 'QUEUED')
            return job

    def normalize(self, body, kind):
        chat = [model for provider in self.settings.providers for model in provider.chat]
        embeddings = [model for provider in self.settings.providers for model in provider.embedding]
        def item(value):
            value = dict(value)
            value['chat_model'] = value.get('chat_model') or (chat[0] if chat else None)
            value['embedding_model'] = value.get('embedding_model') or (embeddings[0] if embeddings else None)
            if value['chat_model'] not in chat or value['embedding_model'] is not None and value['embedding_model'] not in embeddings:
                raise ServiceError('MODEL_NOT_ALLOWED', 'Model is not allowed by this deployment.', 422)
            value.setdefault('temperature', 0.0)
            value['review_sensitivity'] = value.get('review_sensitivity') if value.get('review_sensitivity') is not None else DEFAULT_REVIEW_SENSITIVITY
            value.setdefault('interaction_mode', 'automatic')
            if value['interaction_mode'] not in self.settings.interaction_modes():
                raise ServiceError('INTERACTION_MODE_NOT_ALLOWED',
                                   'This deployment\'s workflow runs in automatic mode only.', 422)
            return value
        if kind == 'prepare_ontology':
            value = dict(body, kind=kind)
            value['embedding_model'] = value.get('embedding_model') or (embeddings[0] if embeddings else None)
            if value['embedding_model'] is not None and value['embedding_model'] not in embeddings:
                raise ServiceError('MODEL_NOT_ALLOWED', 'Model is not allowed by this deployment.', 422)
            return value
        if kind == 'translation':
            return item(body)
        shared = {key: value for key, value in body.items() if key not in ('items', 'mode') and value is not None}
        items = [item({**shared, **value}) for value in body['items']]
        if any(not entry.get('ontology_id') for entry in items):
            raise ServiceError('VALIDATION_ERROR', 'Every item needs an ontology.', 422)
        for field in ('chat_model', 'embedding_model', 'temperature', 'review_sensitivity', 'interaction_mode', 'shape_namespace', 'shape_prefix'):
            if len({json.dumps(entry.get(field)) for entry in items}) != 1:
                raise ServiceError('VALIDATION_ERROR', 'This batch setting must be shared by all items.', 422)
        if body['mode'] == 'combined' and (any(entry['interaction_mode'] != 'automatic' for entry in items)
                                          or len({entry['ontology_id'] for entry in items}) != 1):
            raise ServiceError('COMBINED_REQUIRES_AUTOMATIC', 'Combined batches require one ontology and automatic mode.', 422)
        for entry in items:
            entry['_item_id'] = 'itm_' + uuid.uuid4().hex
        return dict(items=items, mode=body['mode'], embedding_model=items[0]['embedding_model'])

    def control(self, workspace, run, action):
        job = self.jobs.get(workspace, run)
        status = job['status']
        if action == 'resume':
            if status != 'PAUSED':
                raise ServiceError('INVALID_TRANSITION', 'Only a paused job can resume.', 409)
            result = self.jobs.transition(workspace, run, 'QUEUED', expected=status, resume={'budget_day': None})
        elif action == 'pause':
            result = self.jobs.transition(workspace, run, 'PAUSE_REQUESTED', expected=status)
        elif action == 'cancel':
            target = 'CANCEL_REQUESTED' if status in ACTIVE else 'CANCELLED'
            result = self.jobs.transition(workspace, run, target, expected=status)
        else:
            raise not_found()
        self._event(workspace, run, result['status'])
        return result

    def _work(self):
        while not self._stop.is_set():
            claimed = self.jobs.claim(executable_only=True)
            if claimed is None:
                self._stop.wait(0.05)
                continue
            workspace, run = claimed['workspace_id'], claimed['id']  # the claim announced RUNNING in its transaction
            with self.workspaces.lease(workspace):
                try:
                    try:
                        outcome = self.executor.run(workspace, run)
                    finally:
                        # Every step of the segment is stored before the closing transition writes its
                        # status_changed: the observer's queue is drained and the trace reprojected first.
                        self.events.finish_segment(workspace, run, self.executor.directory(workspace, run))
                    job = self.jobs.get(workspace, run)
                    status = getattr(outcome, 'status', None)
                    interruption = getattr(outcome, 'interruption', None)
                    if interruption and interruption.get('phase') == 'combined_document' \
                            and interruption['reason'] != 'cancel':
                        # The runtime refuses to resume a stop inside the combined document phase (no checkpoint of
                        # its own): never advertised as a resumable pause.
                        self.jobs.transition(workspace, run, 'FAILED', error_code='DOCUMENT_PHASE_NOT_RESUMABLE')
                    elif interruption:
                        reason = interruption['reason']
                        target = 'CANCELLED' if reason == 'cancel' else 'PAUSED'
                        self._settle(workspace, run, target, reason=self._pause_reason(job, reason),
                                     checkpoint=target == 'PAUSED', resume=self._resume(target, reason))
                    elif getattr(outcome, 'suspended', False) or status == 'SUSPENDED':
                        target = 'CANCELLED' if job['status'] == 'CANCEL_REQUESTED' else 'WAITING_FOR_REVIEW'
                        if target == 'CANCELLED':
                            self.archive_checkpoints(workspace, run)
                        self._settle(workspace, run, target, checkpoint=target != 'CANCELLED', persisted_outcome=True)
                    else:
                        if status not in ('READY', 'REVIEW_REQUIRED', 'FAILED'):
                            status = 'READY' if outcome is None else 'FAILED'
                        self.jobs.transition(workspace, run, 'COMPLETED', result_status=status, persisted_outcome=True)
                except BudgetInsufficient:
                    self.jobs.transition(workspace, run, 'FAILED', error_code='BUDGET_INSUFFICIENT')
                except RunInterrupted as exc:
                    # Ontology preparation is outside workflow nodes: its safe
                    # restart boundary is index publication, with reusable cache.
                    directory = self.executor.directory(workspace, run)
                    directory.mkdir(parents=True, exist_ok=True)
                    if exc.reason != 'cancel':
                        (directory / 'preparation_checkpoint.json').write_text('{}')
                    target = 'CANCELLED' if exc.reason == 'cancel' else 'PAUSED'
                    self._settle(workspace, run, target, checkpoint=exc.reason != 'cancel',
                                 reason=self._pause_reason(self.jobs.get(workspace, run), exc.reason),
                                 resume=self._resume(target, exc.reason))
                except Exception:
                    self.jobs.transition(workspace, run, 'FAILED', error_code='INTERNAL_ERROR')
                finally:
                    try:
                        self._event(workspace, run, self.jobs.get(workspace, run)['status'])
                    except ServiceError:
                        pass

    def _resume(self, target, reason):
        """How a stop resumes, committed with its transition: from its checkpoint, with the budget
        day that stopped it (a reset of that same day never requeues it). A cancellation resumes nothing."""
        if target == 'CANCELLED':
            return None
        return {'budget_day': self.budget.period()[0] if reason == 'budget' else None}

    def _settle(self, workspace, run, target, **fields):
        """The worker's closing transition to a stop that keeps a checkpoint (PAUSED, WAITING_FOR_REVIEW). A
        cancellation that arrived after the runtime stopped, and before this commit, wins: the job is CANCELLED and
        its checkpoint archived, never FAILED. From CANCEL_REQUESTED no other request can follow,
        so one retry settles it."""
        try:
            return self.jobs.transition(workspace, run, target, **fields)
        except ServiceError as exc:
            if exc.code != 'INVALID_TRANSITION' or target not in ('PAUSED', 'WAITING_FOR_REVIEW') \
                    or self.jobs.get(workspace, run)['status'] != 'CANCEL_REQUESTED':
                raise
        self.archive_checkpoints(workspace, run)
        return self.jobs.transition(workspace, run, 'CANCELLED')

    def archive_checkpoints(self, workspace, run):
        directory = self.executor.directory(workspace, run)
        for path in directory.rglob('suspended_state.json'):
            path.replace(path.with_name('suspended_state.json.cancelled-' + uuid.uuid4().hex))

    @staticmethod
    def _pause_reason(job, runtime_reason):
        """The public pause_reason of a runtime pause: budget; manual when a person asked for it
        (PAUSE_REQUESTED); otherwise interrupted, the service stopping at the run's next safe point."""
        if runtime_reason == 'budget':
            return 'budget'
        return 'manual' if job['status'] == 'PAUSE_REQUESTED' else 'interrupted'

    def stop(self):
        self._stop.set()
        self.ingest.close()
        for worker in self._workers:
            worker.join()
        self._workers.clear()
        self.events.stop()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if self._process_fd is not None:
            os.close(self._process_fd)
            self._process_fd = None
