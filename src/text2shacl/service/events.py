"""Nonblocking canonical trace observer and durable, scoped public event projection."""
import json
import queue
import threading
import time
import hashlib

from .errors import not_found
from .jobs import require_workspace

# Public component and phase names are fixed vocabulary, not strings copied from model output.
PHASES = {'decompose': 'understanding', 'link': 'understanding', 'ground': 'understanding',
          'context': 'understanding', 'target': 'understanding', 'plan': 'generation', 'core': 'generation',
          'sparql': 'generation', 'validate': 'generation', 'critic': 'generation', 'correct': 'generation',
          'integrate': 'composition', 'serialize': 'composition', 'compose': 'composition', 'final': 'composition'}


class Events:
    def __init__(self, db, clock=time.time):
        self.db, self.clock = db, clock
        self.queue = queue.Queue(maxsize=4096)
        self.incomplete = set()
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None
        self.progress_detail = 'steps'  # the service sets it from its persistence level

    def start(self):
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._consume, name='text2shacl-events', daemon=True)
        self.thread.start()

    def flag(self, run):
        with self.lock:
            self.incomplete.add(run)

    def observer(self, workspace, run):
        def observe(payload):
            try:
                self.queue.put_nowait((workspace, run, payload))
            except queue.Full:
                self.flag(run)
        return observe

    def _consume(self):
        while not self.stop_event.is_set() or not self.queue.empty():
            try:
                workspace, run, payload = self.queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self.trace(workspace, run, payload)
            except Exception:
                self.flag(run)
            finally:
                self.queue.task_done()

    def add(self, workspace, run, type, *, data=None, source=None, phase=None, component=None, source_digest=None):
        with self.db.transaction() as connection:
            require_workspace(connection, workspace)
            if connection.execute('SELECT 1 FROM jobs WHERE workspace_id=? AND id=?', (workspace, run)).fetchone() is None:
                raise not_found()
            if source:
                previous = connection.execute('''SELECT source_digest FROM public_events WHERE run_id=? AND source_run=?
                    AND segment=? AND source_sequence=?''', (run, *source)).fetchone()
                if previous:
                    if previous[0] != source_digest:
                        raise ValueError('Canonical observer identity collision')
                    return
            self._append(connection, workspace, run, type, data, source, phase, component, source_digest)

    def _append(self, connection, workspace, run, type, data, source=None, phase=None, component=None,
                source_digest=None):
        connection.execute('INSERT OR IGNORE INTO event_counters VALUES(?,0)', (run,))
        connection.execute('UPDATE event_counters SET last_seq=last_seq+1 WHERE run_id=?', (run,))
        seq = connection.execute('SELECT last_seq FROM event_counters WHERE run_id=?', (run,)).fetchone()[0]
        body = dict(seq=seq, run_id=run, type=type, phase=phase, component=component, data=data or {}, created_at=self.clock())
        connection.execute('INSERT INTO public_events VALUES(?,?,?,?,?,?,?,?)',
                           (workspace, run, seq, json.dumps(body), *(source or (None, None, None)), source_digest))

    def announce_status(self, connection, workspace, run, status):
        """A transition's ``status_changed``, written in the transition's own transaction: the log follows the job's
        commits in order, and nothing stale can follow a later one."""
        extra = connection.execute('SELECT late_request FROM job_data WHERE run_id=?', (run,)).fetchone()
        self._append(connection, workspace, run, 'status_changed', {
            'status': status, 'late_request': extra[0] if extra else None, 'progress_detail': self.progress_detail})

    def add_following(self, workspace, run, status, type, data):
        """A supplementary event of ``status`` (``queue_position``, ``interaction_requested``, ``result_ready``),
        written only while ``status`` is still the run's latest ``status_changed`` and once after it."""
        with self.db.transaction() as connection:
            require_workspace(connection, workspace)
            rows = connection.execute("SELECT seq, body FROM public_events WHERE run_id=? AND workspace_id=? "
                                      "ORDER BY seq DESC", (run, workspace)).fetchall()
            for seq, body in rows:
                event = json.loads(body)
                if event['type'] == type:
                    return False
                if event['type'] == 'status_changed':
                    if event['data'].get('status') != status:
                        return False
                    self._append(connection, workspace, run, type, data)
                    return True
            return False

    def trace(self, workspace, run, payload):
        # Only steps are projected from the trace. Interactions are announced by the service when the job waits for
        # an answer (``interaction_requested``): the trace's interaction records
        # (requested, answered, resumed, rejected) are not public events.
        if payload['kind'] != 'step':
            return
        record = payload['record']
        source = (payload['run_id'], payload['segment'], payload['sequence'])
        # Never publish constraint IDs, arbitrary action/outcome/error text or raw content.
        node = record.get('technical_node', '')
        component = next((name for name in PHASES if node.startswith(name)), None)
        data = {key: record[key] for key in ('llm_calls', 'round', 'duration_ms')
                if type(record.get(key)) in (int, float)}
        data['constraints'] = len(record.get('constraint_ids') or [])
        self.add(workspace, run, 'step',
                 data=data, source=source, phase=PHASES.get(component), component=component,
                 source_digest=hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest())

    def read(self, workspace, run, after=0):
        with self.db.read() as connection:
            require_workspace(connection, workspace)
            if connection.execute('SELECT 1 FROM jobs WHERE workspace_id=? AND id=?', (workspace, run)).fetchone() is None:
                raise not_found()
            return [json.loads(row[0]) for row in connection.execute(
                'SELECT body FROM public_events WHERE workspace_id=? AND run_id=? AND seq>? ORDER BY seq',
                (workspace, run, after))]

    def terminal_seq(self, workspace, run):
        """The sequence of the run's closing event (``result_ready``, or a ``status_changed`` to FAILED/CANCELLED),
        or None while it is not stored. A job's terminal status is committed before its events: a stream closes
        only once it has sent this event."""
        with self.db.read() as connection:
            rows = connection.execute('SELECT seq, body FROM public_events WHERE workspace_id=? AND run_id=? '
                                      'ORDER BY seq DESC LIMIT 3', (workspace, run)).fetchall()
        for seq, body in rows:
            event = json.loads(body)
            if event['type'] == 'result_ready' or event['type'] == 'status_changed' \
                    and event['data'].get('status') in ('FAILED', 'CANCELLED'):
                return seq
        return None

    def finish_segment(self, workspace, run, directory):
        self.queue.join()
        from pathlib import Path
        try:
            # Canonical interaction step_id anchors recover the interleaving that
            # events.jsonl groups as steps followed by interactions.
            # A refused answer's trace (``rejected-<n>``) never reaches the observer: never projected.
            paths = sorted(path for path in Path(directory).rglob('events.jsonl')
                           if not path.parent.name.startswith('rejected-'))
            with self.lock:
                was_incomplete = run in self.incomplete
            if was_incomplete and not paths:
                raise ValueError('Canonical trace not persisted')
            for path in paths:
                records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
                header = next(row for row in records if row.get('record') == 'run')
                steps = [row for row in records if row.get('record') == 'step']
                interactions = [row for row in records if row.get('record') == 'interaction']
                ordered = [row for row in interactions if row.get('step_id') is None]
                for step in steps:
                    ordered.append(step)
                    ordered.extend(row for row in interactions if row.get('step_id') == step['step_id'])
                if len(ordered) != len(steps) + len(interactions):
                    raise ValueError('Unknown interaction anchor')
                # The segment is the trace directory's own label: ``initial`` for a run's (or an
                # item's) first trace, otherwise ``interaction-<n>``, ``resume-<node>-<n>[-k]`` or ``recovery-<round>``.
                label = path.parent.name
                segment = 'initial' if label == 'trace' else label
                for sequence, record in enumerate(ordered, 1):
                    kind = record['record']
                    self.trace(workspace, run, dict(run_id=header['run_id'], segment=segment, sequence=sequence,
                                                   kind=kind, record={k: v for k, v in record.items() if k != 'record'}))
            with self.lock:
                self.incomplete.discard(run)
        except Exception:
            self.flag(run)
        with self.lock:
            incomplete = run in self.incomplete
        try:
            with self.db.transaction() as connection:
                connection.execute('UPDATE job_data SET progress_incomplete=? WHERE run_id=?', (int(incomplete), run))
        except Exception:
            self.flag(run)

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join()
            self.thread = None
