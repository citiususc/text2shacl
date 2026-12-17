"""Persisted HITL projection and atomic answer admission. Runtime retains semantic authority."""
import json
import uuid

from text2shacl.runtime.run_state import _decode, restore_suspended_state
from text2shacl.runtime.human_interaction import InteractionRefused
from text2shacl.runtime.runs import _trace_config
from text2shacl.workflows import create_system
from .errors import ServiceError, not_found
from .db import private_directory
from .results import _held, project


class Reviews:
    def __init__(self, service):
        self.service = service

    @_held
    def pending(self, workspace, run):
        service = self.service
        job = service.jobs.get(workspace, run)
        directory = service.executor.directory(workspace, run)
        pending = []
        if job['status'] != 'WAITING_FOR_REVIEW':
            informative = []
            try:
                informative = service.results.result(workspace, run)['details'].get('reviews', [])
            except ServiceError:
                pass
            return dict(pending=[], informative=informative)
        for path in sorted(directory.rglob('suspended_state.json')):
            record = json.loads(path.read_text())
            if record['body'].get('interruption'):
                continue
            state = _decode(record['body']['state'])
            request = state['pending_interaction']['request']
            item = None
            if path.parent != directory:
                from text2shacl.config.loader import safe_item_id
                payload, _ = service.executor.payload(workspace, run)
                item = next(entry['_item_id'] for entry in payload['items'] if safe_item_id(entry['_item_id']) == path.parent.name)
            with service.db.transaction() as connection:
                row = connection.execute('SELECT id FROM interactions WHERE run_id=? AND runtime_id=? AND checkpoint_version=?',
                                         (run, request['interaction_id'], record['sha256'])).fetchone()
                identifier = row[0] if row else 'int_' + uuid.uuid4().hex
                if row is None:
                    connection.execute('INSERT INTO interactions VALUES(?,?,?,?,?,?)',
                        (workspace, run, identifier, request['interaction_id'], item, record['sha256']))
            options = [dict(option_id=option['option_id'], label=project(option['label']) or 'Option') for option in request['options']]
            if 'confirm' in request['allowed_actions']:
                options.insert(0, dict(option_id='confirm', label='Confirm the proposal'))
            options.append(dict(option_id='other', label='Other', accepts=request.get('accepts', [])))
            pending.append(dict(interaction_id=identifier, item_id=item, kind=request['request_type'],
                question=project(request.get('evidence', {}).get('detail')) or 'Select the intended interpretation.',
                options=options, cardinality='single', free_text_option_id='other', checkpoint_version=record['sha256'], status='PENDING'))
        informative = []
        try:
            informative = service.results.result(workspace, run)['details'].get('reviews', [])
        except ServiceError:
            pass
        return dict(pending=pending, informative=informative)

    def resolve(self, workspace, run, interaction, answer):
        service = self.service
        with service.workspaces.lease(workspace):
            job = service.jobs.get(workspace, run)
            if job['status'] != 'WAITING_FOR_REVIEW':
                raise ServiceError('INVALID_TRANSITION', 'Run is not waiting for an answer.', 409)
            with service.db.read() as connection:
                row = connection.execute('SELECT * FROM interactions WHERE workspace_id=? AND run_id=? AND id=?',
                                         (workspace, run, interaction)).fetchone()
            if row is None:
                raise not_found()
            _, directory = service.results.location(workspace, run, row['item_id'])
            record = json.loads((directory / 'suspended_state.json').read_text())
            if answer['checkpoint_version'] != row['checkpoint_version'] or record['sha256'] != row['checkpoint_version']:
                raise ServiceError('STALE_CHECKPOINT', 'The checkpoint version is stale.', 409)
            if len(answer['option_ids']) != 1:
                raise ServiceError('VALIDATION_ERROR', 'This interaction requires exactly one option.', 422)
            state = _decode(record['body']['state'])
            request = state['pending_interaction']['request']
            selected = answer['option_ids'][0]
            text = answer.get('text')
            response = dict(interaction_id=row['runtime_id'], action='select', option_id=selected, note=None)
            if selected == 'other':
                if not text:
                    raise ServiceError('VALIDATION_ERROR', 'Other requires text.', 422)
                response.update(action='provide' if 'provide' in request['allowed_actions'] else 'decline', option_id=None)
                if response['action'] == 'provide':
                    try:
                        response['supplied'] = json.loads(text)
                    except ValueError:
                        raise ServiceError('VALIDATION_ERROR', 'Supply the typed term or value as JSON.', 422) from None
                else:
                    response['note'] = text
            elif text:
                raise ServiceError('VALIDATION_ERROR', 'Text belongs only to Other.', 422)
            elif selected == 'confirm':
                response.update(action='confirm', option_id=None)
            config = _decode(json.loads((service.executor.directory(workspace, run) / 'run_config.json').read_text()))
            payload, _ = service.executor.payload(workspace, run)
            resources = service.executor.resources(workspace, run, payload)
            models = service.executor.models_factory(payload, resources) if service.executor.models_factory else None
            system = create_system(config.system.name, config, models=models,
                run_id_factory=lambda: request['run_id'], trace_config=_trace_config(config, str(directory)), resources=resources)
            try:
                restored = restore_suspended_state(record, system=system)
                system._accepted(restored, response)
            except InteractionRefused:
                raise ServiceError('VALIDATION_ERROR', 'Answer is not authorized by the runtime interaction.', 422) from None
            answers = private_directory(service.workspaces.root / workspace / 'answers')
            filename = 'answer-' + uuid.uuid4().hex + '.json'
            path = answers / filename
            path.write_text(json.dumps(dict(item_id=row['item_id'], response=response)))
            path.chmod(0o600)
            try:
                with service.db.transaction() as connection:
                    current = connection.execute('SELECT status FROM jobs WHERE workspace_id=? AND id=?', (workspace, run)).fetchone()
                    if current is None or current[0] != 'WAITING_FOR_REVIEW':
                        raise ServiceError('INVALID_TRANSITION', 'The answer was already submitted.', 409)
                    # One answer per checkpoint, decided in the admitting transaction: a batch waits
                    # again for its other items, so the job's status alone cannot tell a consumed checkpoint.
                    if connection.execute('INSERT OR IGNORE INTO answered_checkpoints VALUES(?,?)',
                                          (row['checkpoint_version'], run)).rowcount != 1:
                        raise ServiceError('INVALID_TRANSITION', 'The answer was already submitted.', 409)
                    service.jobs._capacity(connection)
                    connection.execute("UPDATE job_data SET action='review',answer=? WHERE run_id=?", (filename, run))
                    connection.execute("UPDATE jobs SET status='QUEUED',updated=? WHERE workspace_id=? AND id=?", (service.clock(), workspace, run))
                    service.jobs.announce_in(connection, workspace, run, 'QUEUED')
            except BaseException:
                path.unlink(missing_ok=True)
                raise
            service._event(workspace, run, 'QUEUED')
            return service.jobs.get(workspace, run)
