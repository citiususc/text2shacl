"""Publish allowlisted views from authoritative runtime storage.

Managed service trees and legacy continuity trees keep their existing layout.
New local runs publish only through projection.write_export.
"""
from contextlib import contextmanager
from dataclasses import replace
from functools import wraps
import hashlib
import inspect
import json

from . import projection
from .readers import read_object
from .state_store import continuity_directory, paths_for_state
from text2shacl.config import resolved_config


def publish(directory, config=None, *, parent=None):
    paths = paths_for_state(directory)
    if paths is None:
        return
    state, public = paths.state_dir, paths.public_dir
    if config is None:
        from text2shacl.runtime.run_state import _decode
        root = state
        while not (root / 'run_config.json').exists():
            if root.parent == root:
                raise projection.PersistenceError('Private run configuration is missing')
            root = root.parent
        config = _decode(read_object(root / 'run_config.json'))
    level = config.tracing.mode
    if parent is not None or (state / 'batch_request.json').is_file():
        record = parent if parent is not None else read_object(state / 'result.json')
        publish_batch(paths, config, record)
    elif (state / 'result.json').is_file():
        case = projection.read_case(state, scope='batch_item' if state.parent.name == 'items' else 'single')
        if case.config is None:
            case.config = resolved_config(config)
        files = projection.export_case(case, level=level, capture_model_io=config.tracing.capture_model_io)
        projection.write_export(public, files, replace=True)
    else:
        case = projection.read_case(state, scope='batch_item' if state.parent.name == 'items' else 'single')
        if case.config is None:
            case.config = resolved_config(config)
        files = projection.export_case(case, level=level, capture_model_io=config.tracing.capture_model_io)
        question = state / 'interaction_request.json'
        # A question is public only while that checkpoint is pending: not interrupted, not consumed.
        if question.is_file() and _pending_checkpoint(state):
            files['interaction_request.json'] = question.read_bytes()
        if 'details/manifest.json' in files:
            manifest = json.loads(files['details/manifest.json'])
            manifest['files'] = [{'path': k, 'bytes': len(v), 'sha256': hashlib.sha256(v).hexdigest()}
                                 for k, v in sorted(files.items()) if k != 'details/manifest.json']
            files['details/manifest.json'] = projection._json(manifest)
        projection.write_export(public, files, replace=True)


def _pending_checkpoint(state) -> bool:
    checkpoint = state / 'suspended_state.json'
    if not checkpoint.is_file() or (state / 'interruption.json').is_file():
        return False
    try:
        token = read_object(checkpoint).get('sha256')
    except (OSError, ValueError, AttributeError, projection.PersistenceError):
        return False  # unreadable: never advertised
    return isinstance(token, str) and not (state / f'consumed-{token}.json').exists()


def withdraw_question(directory) -> None:
    """Retire the public question of a checkpoint whose consumption is now durable (before any further work)."""
    paths = paths_for_state(directory)
    if paths is not None and paths.public_dir != paths.state_dir:
        (paths.public_dir / 'interaction_request.json').unlink(missing_ok=True)


@contextmanager
def _batch_lock(state):
    """The batch's own exclusive lock (``batch.lock``, as ``batch_runs`` takes it): a batch's public snapshot is
    rebuilt from its parent record under it, so a returning call never publishes an older parent last."""
    import fcntl

    with open(state / 'batch.lock', 'a+', encoding='utf-8') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _publish_serialized(directory) -> None:
    paths = paths_for_state(directory)
    if paths is not None and (paths.state_dir / 'batch_request.json').is_file():
        with _batch_lock(paths.state_dir):
            publish(directory)
    else:
        publish(directory)


def publish_batch(paths, config, parent):
    state, public = paths.state_dir, paths.public_dir
    combined = config.input.batch_mode == 'combined'
    for item in parent['items']:
        item_dir = state / 'items' / item['safe_id']
        if not item_dir.is_dir():
            continue
        if item.get('status') == 'CANCELLED' and not (item_dir / 'result.json').is_file():
            # Cancellation archives the unconsumed checkpoint. Parent status is authoritative;
            # retire the old public question rather than treating an archive as pending.
            projection.write_export(public / 'items' / item['safe_id'], {}, replace=True)
        elif not combined:
            publish(item_dir, config)
        elif (item_dir / 'result.json').is_file():
            case = projection.read_case(item_dir, scope='batch_item')
            case.shape = None  # The only delivered combined document belongs to the parent.
            case.config = resolved_config(config)
            projection.write_export(public / 'items' / item['safe_id'],
                projection.export_case(case, level=config.tracing.mode,
                    capture_model_io=config.tracing.capture_model_io), replace=True)
    record = {k: parent[k] for k in ('run_id', 'mode', 'status', 'valid', 'review_required',
        'document_complete', 'items', 'excluded_items', 'missing_items') if k in parent}
    # Technical identities, checkpoint locations and pending HITL bindings stay private.
    record['items'] = [{k: v for k, v in item.items() if k in ('id', 'line', 'safe_id', 'status', 'valid', 'review_required', 'preflight_failed', 'document_complete', 'artifact_valid', 'error')}
                       for item in record['items']]
    record.update(scope='batch', terminal=parent.get('status') in ('READY', 'REVIEW_REQUIRED', 'FAILED', 'CANCELLED'), shape=None)
    if record.get('status') not in ('READY', 'REVIEW_REQUIRED', 'FAILED'):
        record['execution_phase'] = record.pop('status', 'PENDING')
    for item in record['items']:
        if isinstance(item.get('error'), dict):
            item['error'] = {k: v for k, v in item['error'].items() if k in ('type', 'code', 'scope', 'field')}
    shape = state / 'shapes.ttl'
    data = shape.read_bytes() if combined and record['terminal'] and shape.is_file() else None
    if data and data.strip() and parent.get('status') != 'FAILED':
        record['shape'] = {'path': 'shapes.ttl', 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
    final = parent.get('combined_result') or {}
    for key in ('artifact_valid', 'review_reasons'):
        if key in final:
            record[key] = final[key]
    files = {'result.json': projection._json(record)}
    if record['shape']:
        files['shapes.ttl'] = data
    if str(getattr(config.tracing.mode, 'value', config.tracing.mode)).upper() != 'OFF':
        files['details/config.json'] = projection._json(projection.project_config(resolved_config(config)))
        request = read_object(state / 'batch_request.json')
        def document_ref(value):
            return {k: v for k, v in value.items() if k in ('source', 'filename', 'format', 'sha256', 'ref')} if isinstance(value, dict) else value
        request = {'mode': request['mode'], 'constraints_file': document_ref(request.get('constraints_file')),
            'items': [{k: document_ref(v) if k in ('ontology', 'domain_context', 'shacl_generation_guidance') else v
                       for k, v in item.items() if k in (*projection.REQUEST_KEYS, 'safe_id')}
                      for item in request['items']]}
        files['details/request.json'] = projection._json(projection._public(request))
        if combined and final:
            files['details/composition.json'] = projection._json(projection._public({k: final[k] for k in (
                'status', 'generated_valid', 'final_valid', 'document_rounds', 'items', 'integration',
                'generated_validation', 'terminal', 'recoveries', 'result_status', 'document_complete',
                'artifact_valid', 'review_reasons', 'included_items', 'excluded_items', 'document_composition') if k in final}))
        if str(getattr(config.tracing.mode, 'value', config.tracing.mode)).upper() == 'FULL':
            events_path = state / 'trace/events.jsonl'
            if events_path.is_file():
                events = projection._rows(events_path)
                files['trace/events.jsonl'] = projection._jsonl(projection._public(
                    {**r, 'segment': 'combined_document', **({'attempts': [projection._public_attempt(a) for a in r['attempts']]}
                                                             if isinstance(r.get('attempts'), list) else {})})
                    for r in events)
        manifest_path = state / 'manifest.json'
        manifest = read_object(manifest_path) if manifest_path.is_file() else {'run_id': parent['run_id']}
        manifest = {k: v for k, v in manifest.items() if k in projection.MANIFEST_KEYS}
        manifest.update(scope='batch', files=[{'path': k, 'bytes': len(v), 'sha256': hashlib.sha256(v).hexdigest()}
                                            for k, v in sorted(files.items())])
        files['details/manifest.json'] = projection._json(manifest)
    projection.write_export(public, files, replace=True)


def external_run(function=None, *, resume=False):
    """Translate only disk paths at a runtime entry/exit, preserving outcome objects."""
    def decorate(fn):
        first = next(iter(inspect.signature(fn).parameters))

        @wraps(fn)
        def call(*args, **kwargs):
            if resume:
                if args:
                    args = (continuity_directory(args[0]), *args[1:])
                elif first in kwargs:
                    kwargs = {**kwargs, first: continuity_directory(kwargs[first])}
            outcome = fn(*args, **kwargs)
            if hasattr(outcome, 'run_directory'):
                paths = paths_for_state(outcome.run_directory)
                if paths:
                    _publish_serialized(outcome.run_directory)
                    outcome = replace(outcome, run_directory=str(paths.public_dir))
                    for item in getattr(outcome, 'items', []):
                        item_paths = paths_for_state(item.directory)
                        if item_paths:
                            item.directory = str(item_paths.public_dir)
            elif hasattr(outcome, 'directory'):
                paths = paths_for_state(outcome.directory)
                if paths:
                    outcome = replace(outcome, directory=str(paths.public_dir))
            return outcome
        return call
    return decorate(function) if function else decorate
