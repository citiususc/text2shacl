"""Deterministic, offline case export; public files are an explicit allowlist.

``read_case`` does not consult the private store. It reads legacy or public case
records and extracts safe provider metadata before optional model exchanges are
omitted. Export never generates timestamps or modifies delivered Turtle bytes.
The runtime and benchmark use this same allowlist for public publication.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Callable, Mapping

from . import phases as phase_schema
from .records import (OWNERS, PersistenceError, externalize_bodies, load_case_details,
                      load_phase_records, read_jsonl)
from .readers import PHASES, RESULT_DETAILS, read_object, read_result, safe_path
from text2shacl.runtime.tracing.serialization import json_safe, write_bytes_atomic

PROVIDER_KEYS = ('attempts', 'retries', 'retry_statuses', 'retry_wait_seconds',
                 'cooldown_wait_seconds', 'limiter', 'total_seconds', 'attempt_seconds')
RESULT_KEYS = ('run_id', 'id', 'subset', 'status', 'valid', 'artifact_valid', 'document_complete',
               'review_required', 'review_reasons', 'reviews', 'review_presentations',
               'assumptions', 'document_diagnostics', 'constraints', 'error', 'failures')
MANIFEST_KEYS = ('run_id', 'system', 'workflow', 'text2shacl_version', 'started_at', 'finished_at',
                 'duration_seconds', 'usage', 'calls', 'telemetry', 'execution_phase')
REQUEST_KEYS = ('constraint', 'ontology', 'domain_context', 'shacl_generation_guidance',
                'supplementary_values', 'semantic_clarifications', 'shape_namespace', 'shape_prefix',
                'prefixes', 'target', 'adaptation_audit', 'id', 'line', 'origins')
CONFIG_KEYS = ('system', 'inference', 'ontology_linker', 'ontology_context', 'budgets', 'validation', 'tracing')
PHASE_KEYS = dict(zip(PHASES, (phase_schema.UNDERSTANDING_STATE_KEYS, phase_schema.GENERATION_STATE_KEYS,
                              phase_schema.COMPOSITION_STATE_KEYS)))
# Explicit relocation of legacy result-owned evidence. Functional fields are in result.json.
EXTRA_OWNERS = {'contributions': 'composition', 'uncertainty_policy': 'composition',
                'interaction_history': 'understanding', 'target_selection_history': 'understanding',
                'provisional_decisions': 'understanding', 'system_error': 'composition',
                'operational_failures': 'composition'}


@dataclass
class CanonicalCase:
    result: dict
    details: dict = field(default_factory=dict)
    phases: dict = field(default_factory=dict)
    request: dict | None = None
    config: dict | None = None
    manifest: dict = field(default_factory=dict)
    shape: bytes | None = None
    # Segment names identify local streams; dictionary order is never asserted chronological.
    events: dict[str, list[dict]] = field(default_factory=dict)
    graph: dict | None = None
    artifacts: dict[str, bytes] = field(default_factory=dict)
    model_io: list[dict] = field(default_factory=list)
    call_metadata: list[dict] = field(default_factory=list)
    scope: str = 'single'


def _rows(path: Path) -> list[dict]:
    rows, partial = read_jsonl(str(path))
    if partial is not None or any(not isinstance(r, dict) for r in rows):
        raise PersistenceError(f'{path.name}: incomplete/corrupt export source')
    return rows


def safe_call_metadata(attempt: Mapping, response: Mapping | None = None) -> dict:
    """Finite observation fields; never messages, response content or provider error text."""
    out = {k: attempt[k] for k in ('call_seq', 'role', 'model', 'duration_ms', 'usage', 'chat_template_profile', 'error')
           if k in attempt}
    if isinstance(out.get('chat_template_profile'), Mapping):
        out['chat_template_profile'] = {k: v for k, v in out['chat_template_profile'].items() if k in
            ('configured', 'effective', 'source', 'match', 'original_message_count', 'transformed', 'submitted_message_count')}
    if isinstance(out.get('error'), Mapping):
        out['error'] = {k: v for k, v in out['error'].items() if k in ('type', 'code', 'scope')}
    response = response or {}
    if isinstance(response.get('usage_metadata'), Mapping):
        out['usage'] = dict(response['usage_metadata'])
    provider = (response.get('response_metadata') or {}).get('provider') or attempt.get('provider')
    if isinstance(provider, Mapping):
        out['provider'] = {k: provider[k] for k in PROVIDER_KEYS if k in provider}
        limiter = out['provider'].get('limiter')
        if isinstance(limiter, Mapping):
            out['provider']['limiter'] = {k: limiter[k] for k in
                ('scope_id', 'allowance', 'admissions', 'polls', 'wait_seconds', 'lock_wait_seconds', 'blocked_by',
                 'reserved_output_tokens', 'settled_output_tokens', 'estimated_input_tokens', 'settled_input_tokens',
                 'state_recovered', 'settle_lock_timeouts', 'local_fallback', 'admitted_at_unix', 'settle_errors', 'last_settle_error') if k in limiter}
    return out



def project_config(config):
    """Effective configuration with runtime-local storage paths kept private."""
    out = deepcopy({k: v for k, v in config.items() if k in CONFIG_KEYS})
    rate = (out.get('inference') or {}).get('rate_limit')
    if isinstance(rate, dict):
        rate.pop('state_dir', None)
    demos = (out.get('system') or {}).get('demonstrations')
    if isinstance(demos, dict):
        file = demos.pop('file', None)
        if file:
            demos['filename'] = Path(file).name
    validation = out.get('validation') or {}
    for profile in validation.get('custom_shacl_for_shacl') or []:
        if isinstance(profile, dict) and 'path' in profile:
            profile['filename'] = Path(profile.pop('path')).name
    return out

def unknown_keys(canonical: CanonicalCase) -> set[str]:
    """Coverage gate: a new detail/state key requires an explicit owner decision."""
    unknown = {f'details.{k}' for k in canonical.details if k not in OWNERS}
    for phase, values in canonical.phases.items():
        allowed = set(PHASE_KEYS.get(phase, ()))
        unknown.update(f'{phase}.{k}' for k in values if k not in allowed)
    return unknown


def read_case(directory, *, scope=None) -> CanonicalCase:
    """Build the lossless recorded model from one OLD-layout or public case.

    This is a case API, not a campaign migrator or continuity loader. Batch
    parents are rejected so a snapshot cannot be mistaken for a finished case.
    """
    directory = Path(directory).absolute()
    pending = not safe_path(directory, 'result.json').is_file()
    snapshot = {}
    if pending:
        checkpoint = safe_path(directory, 'suspended_state.json')
        interruption = safe_path(directory, 'interruption.json')
        if checkpoint.is_file():
            from text2shacl.runtime.run_state import _decode
            snapshot = _decode(read_object(checkpoint)['body']['state'])
        manifest_path = safe_path(directory, 'manifest.json')
        manifest = read_object(manifest_path) if manifest_path.is_file() else {}
        if not checkpoint.is_file() and not interruption.is_file() and not manifest.get('execution_phase'):
            raise PersistenceError('No functional result or recorded pending state')
        status = manifest.get('execution_phase', 'SUSPENDED')
        if interruption.is_file():
            status = 'CANCELLED' if read_object(interruption).get('reason') == 'cancel' else 'INTERRUPTED'
        result, kind = {'run_id': snapshot.get('run_id', manifest.get('run_id')), 'status': status}, 'private_pending'
    else:
        result, kind = read_result(directory)
    if kind == 'legacy_batch' or result.get('scope') == 'batch':
        raise PersistenceError('Batch parents are not case records')
    public = kind == 'public'
    scope = scope or result.get('scope', 'single')
    if scope not in ('single', 'batch_item'):
        raise PersistenceError('Invalid case scope')
    def optional(old, new=None):
        path = safe_path(directory, new if public and new else old)
        return read_object(path) if path.is_file() else None
    canonical = CanonicalCase(result=result, scope=scope, details=({k: json_safe(v) for k, v in snapshot.items() if k in OWNERS}
                                              if pending else load_case_details(str(directory))),
        phases=phase_schema.phase_records(snapshot) if pending else load_phase_records(str(directory)), request=optional('request.json', 'details/request.json'),
        config=optional('resolved_config.json', 'details/config.json'),
        manifest=optional('manifest.json', 'details/manifest.json') or {},
        shape=safe_path(directory, 'shapes.ttl').read_bytes() if result.get('shape') else None,
        graph=optional('trace/graph.json'))
    if pending and isinstance(canonical.details.get('execution_trace'), list):
        canonical.details['execution_trace'] = {'run_id': snapshot.get('run_id'),
                                               'events': canonical.details['execution_trace']}
    trace = safe_path(directory, 'trace')
    metadata = {}
    if trace.is_dir():
        for path in sorted(trace.rglob('events.jsonl')):
            relative = path.relative_to(directory).as_posix()
            rows = _rows(safe_path(directory, relative))
            segment = path.parent.relative_to(trace).as_posix()
            segment = 'initial' if segment == '.' else segment
            canonical.events[segment] = rows
            for row in rows:
                for attempt in row.get('attempts') or []:
                    seq = attempt.get('call_seq')
                    if seq is not None:
                        observation = safe_call_metadata(attempt)
                        old = metadata.setdefault(seq, observation)
                        if old != observation:
                            raise PersistenceError('Ambiguous call metadata across recorder segments')
            io_path = path.with_name('model_io.jsonl')
            run = next((r for r in rows if r.get('record') == 'run'), {})
            if io_path.is_file() and run.get('capture_model_io') is True:
                for row in _rows(safe_path(directory, io_path.relative_to(directory).as_posix())):
                    canonical.model_io.append({**row, 'segment': row.get('segment', segment)})
                    seq = row.get('call_seq')
                    if seq is not None:
                        entry = metadata.setdefault(seq, {'call_seq': seq})
                        entry.update(safe_call_metadata(row, row.get('response')))
        for path in sorted(trace.rglob('*')):
            if path.parent.name == 'artifacts' and path.is_file():
                data = safe_path(directory, path.relative_to(directory).as_posix()).read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                ext = path.suffix
                if not re.fullmatch(r'\.[A-Za-z0-9_-]+', ext):
                    raise PersistenceError('Invalid artifact extension')
                if re.fullmatch(r'[0-9a-f]{64}', path.stem) and path.stem != digest:
                    raise PersistenceError('Artifact digest mismatch')
                canonical.artifacts[f'{digest}{ext}'] = data
    if trace.is_dir():
        for path in sorted(trace.rglob('observations.jsonl')):
            for row in _rows(safe_path(directory, path.relative_to(directory).as_posix())):
                if row.get('call_seq') is not None:
                    metadata.setdefault(row['call_seq'], {}).update(row)
    details_path = safe_path(directory, 'canonical_details.json')
    if details_path.is_file() and not public:
        # Private continuity retains the original JSON details, including unknown keys.
        original = read_object(details_path)
        canonical.details = {k: v for k, v in original.items() if k != 'phase_records'}
        canonical.phases = original.get('phase_records') or canonical.phases
    # New calls already contain metadata: no model I/O is needed to read them.
    for call in canonical.details.get('model_call_log') or []:
        if call.get('seq') is not None:
            entry = metadata.setdefault(call['seq'], {'call_seq': call['seq']})
            entry.update(safe_call_metadata(call))
    run_ids = {row['run_id'] for rows in canonical.events.values() for row in rows
               if row.get('record') == 'run' and row.get('run_id') is not None}
    light_id = (canonical.details.get('execution_trace') or {}).get('run_id')
    if light_id is not None:
        run_ids.add(light_id)
    if canonical.result.get('run_id') is not None:
        run_ids.add(canonical.result['run_id'])
    if len(run_ids) > 1:
        raise PersistenceError('Ambiguous run scope for logical call metadata')
    if run_ids:
        canonical.result = {**canonical.result, 'run_id': next(iter(run_ids))}
    canonical.call_metadata = [{**entry, 'run_id': canonical.result.get('run_id')} for entry in metadata.values()]
    return canonical


def _json(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8')


def _jsonl(rows) -> bytes:
    return b''.join((json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n').encode('utf-8') for row in rows)


def _rewrite(value, identity_map):
    if identity_map is None:
        return value
    if callable(identity_map):
        return identity_map(deepcopy(value))
    if isinstance(value, dict):
        return {k: _rewrite(v, identity_map) for k, v in value.items()}
    if isinstance(value, list):
        return [_rewrite(v, identity_map) for v in value]
    return identity_map.get(value, value) if isinstance(value, str) else value


_PRIVATE_INPUT_REF = re.compile(r'(?:\.\./)*inputs/[^/]+')
_PROFILE_KEYS = frozenset(('profile_id', 'scope', 'name', 'sha256'))


def _public(value):
    """Local locations never published: a validation profile is named by its file name and SHA-256 (as in
    ``project_config``), and a run input kept privately (``inputs/...``) by its hash, without a reference."""
    if isinstance(value, list):
        return [_public(v) for v in value]
    if not isinstance(value, dict):
        return value
    out = {k: _public(v) for k, v in value.items()}
    if _PROFILE_KEYS <= out.keys() and 'path' in out:
        path = out.pop('path')
        out['filename'] = Path(path).name if isinstance(path, str) and path else None
    if isinstance(out.get('ref'), str) and _PRIVATE_INPUT_REF.fullmatch(out['ref']) and 'sha256' in out:
        del out['ref']
    return out


def _public_attempt(attempt):
    """An exported call attempt keeps the finite error fields of ``safe_call_metadata``, never the provider's text."""
    if isinstance(attempt, dict) and isinstance(attempt.get('error'), Mapping):
        return {**attempt, 'error': {k: v for k, v in attempt['error'].items() if k in ('type', 'code', 'scope')}}
    return attempt


def export_case(canonical: CanonicalCase, *, level='FULL', capture_model_io=False,
                identity_map: Mapping[str, str] | Callable[[Any], Any] | None = None) -> dict[str, bytes]:
    """Return allowlisted relative files; no I/O, timestamps, state store or model.

    ``identity_map`` rewrites exact JSON string values, or is a caller hook over
    each complete JSON document/record. It never rewrites Turtle/artifact bytes.
    Unknown keys remain in the canonical input and are excluded from export;
    ``unknown_keys`` exposes them to the coverage gate.
    """
    level = str(getattr(level, 'value', level)).upper()
    if level not in ('OFF', 'SUMMARY', 'FULL') or type(capture_model_io) is not bool:
        raise PersistenceError('Invalid projection level/capture flag')
    if capture_model_io and level != 'FULL':
        raise PersistenceError('Model I/O requires FULL')
    result = {k: canonical.result[k] for k in RESULT_KEYS if k in canonical.result}
    functional = result.get('status') in ('READY', 'REVIEW_REQUIRED', 'FAILED')
    result['scope'] = canonical.scope
    details = canonical.details
    for new, old in RESULT_DETAILS.items():
        if new not in result and old in details:
            result[new] = details[old]
    if 'constraints' not in result and 'contributions' in details:
        result['constraints'] = details['contributions']
    if 'assumptions' not in result and isinstance(details.get('completion'), dict) and 'assumptions' in details['completion']:
        result['assumptions'] = details['completion']['assumptions']
    if isinstance(result.get('error'), dict):
        result['error'] = {k: v for k, v in result['error'].items() if k in ('type', 'code', 'scope')}
    if 'error' not in result and 'system_error' in details:
        error = details['system_error']
        result['error'] = {k: error[k] for k in ('type', 'code', 'scope') if k in error} if isinstance(error, dict) else None
    if isinstance(result.get('constraints'), list):
        texts = {c.get('constraint_id'): c.get('text') for c in canonical.phases.get('understanding', {}).get('constraints', []) if isinstance(c, dict)}
        result['constraints'] = [{**{k: v for k, v in c.items() if k in
            ('constraint_id', 'id', 'text', 'status', 'included', 'artifact_valid', 'document_complete',
             'review_required', 'review_reasons', 'reasons')},
            **({'text': texts[c.get('constraint_id')]} if texts.get(c.get('constraint_id')) is not None and 'text' not in c else {})}
            for c in result['constraints'] if isinstance(c, dict)]
    # A functional FAILED does not become an empty successful Turtle artifact.
    shape = canonical.shape if canonical.shape and canonical.shape.strip() and result.get('status') != 'FAILED' else None
    result['shape'] = {'path': 'shapes.ttl', 'sha256': hashlib.sha256(shape).hexdigest(), 'bytes': len(shape)} if shape else None
    files = {'shapes.ttl': shape} if shape is not None else {}
    encode = lambda obj: _json(_public(_rewrite(obj, identity_map)))
    rows_of = lambda rows: _jsonl(_public(_rewrite(r, identity_map)) for r in rows)
    if level != 'OFF':
        manifest = deepcopy({k: canonical.manifest[k] for k in MANIFEST_KEYS if k in canonical.manifest})
        for key in ('run_id', 'system', 'duration_seconds', 'telemetry'):
            if key not in manifest and key in canonical.result:
                manifest[key] = canonical.result[key]
        scientific = {k: canonical.result[k] for k in ('system_label', 'input_protocol', 'request_sha256',
            'ontology_ref', 'started_at', 'finished_at', 'output_shacl_sha256', 'output_shacl_bytes',
            'contributions', 'system_error') if k in canonical.result}
        if scientific:
            manifest['case_record'] = scientific
        manifest['scope'] = canonical.scope
        if 'model_call_log' in details:
            observations = {r['call_seq']: r for r in canonical.call_metadata if r.get('call_seq') is not None}
            invocations = [observations.get(c.get('seq'), {}) for c in details['model_call_log']]
            def known(values):
                values = list(values)
                reported = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
                return {'value': sum(reported) if len(values) == len(reported) else None,
                        'known_sum': sum(reported) if reported else None,
                        'reported': len(reported), 'population': len(values)}
            manifest.setdefault('calls', {'logical': len(invocations),
                'physical': known((r.get('provider') or {}).get('attempts') for r in invocations)})
            manifest.setdefault('usage', {k: known((r.get('usage') or {}).get(k) for r in invocations)
                                         for k in ('input_tokens', 'output_tokens', 'total_tokens')})
            manifest['usage'].setdefault('reasoning_tokens', known(
                (r.get('usage') or {}).get('reasoning_tokens', ((r.get('usage') or {}).get('output_token_details') or {}).get('reasoning'))
                for r in invocations))
            manifest['model_duration_ms'] = known(r.get('duration_ms') for r in invocations)
            manifest['provider'] = {k: known((r.get('provider') or {}).get(k) for r in invocations)
                for k in ('attempts', 'retries', 'retry_wait_seconds', 'cooldown_wait_seconds', 'total_seconds')}
            manifest['provider']['limiter_wait_seconds'] = known(
                ((r.get('provider') or {}).get('limiter') or {}).get('wait_seconds') for r in invocations)
            manifest['provider']['retried_429'] = known(
                sum(status == 429 for status in r['provider']['retry_statuses'])
                if 'retry_statuses' in (r.get('provider') or {}) else None for r in invocations)
        if canonical.events:
            manifest['segments'] = [{'id': segment, 'ordering': 'local'} for segment in sorted({
                row.get('segment', segment) for segment, rows in canonical.events.items() for row in rows})]
        manifest['detail_sources'] = [k for k in ('model_call_log', 'model_call_refusals', 'execution_trace') if k in details]
        if canonical.request is not None:
            source = {**canonical.request, **canonical.request.get('request', {})}
            request = {k: source[k] for k in REQUEST_KEYS if k in source}
            if isinstance(request.get('ontology'), dict):
                request['ontology'] = {k: v for k, v in request['ontology'].items() if k in ('filename', 'format', 'sha256', 'source', 'ref')}
            files['details/request.json'] = encode(request)
        if canonical.config is not None:
            files['details/config.json'] = encode(project_config(canonical.config))
        bodies = {}
        for phase in PHASES:
            data = {k: v for k, v in canonical.phases.get(phase, {}).items() if k in PHASE_KEYS[phase]}
            data.update({k: v for k, v in details.items() if OWNERS.get(k) == phase or EXTRA_OWNERS.get(k) == phase})
            if data:
                files[f'details/{phase}.json'] = encode(externalize_bodies(data, bodies))
        if level == 'FULL':
            metadata = {r['call_seq']: r for r in canonical.call_metadata if r.get('call_seq') is not None}
            calls = []
            if 'model_call_log' in details or 'model_call_refusals' in details:
                for call in details.get('model_call_log') or []:
                    entry = metadata.get(call.get('seq'), {})
                    calls.append({**call, **{k: v for k, v in entry.items() if k != 'call_seq'},
                                  'run_id': canonical.result.get('run_id'), 'record_type': 'call'})
                calls.extend({**r, 'record_type': 'refusal'} for r in details.get('model_call_refusals') or [])
                files['trace/model_calls.jsonl'] = rows_of(calls)
            if 'execution_trace' in details:
                trace = details['execution_trace']
                rows = [{'record_type': 'run', 'run_id': trace.get('run_id')}]
                rows.extend({**r, 'record_type': 'event'} for r in trace.get('events') or [])
                files['trace/execution_trace.jsonl'] = rows_of(rows)
            io_refs = {}
            for index, row in enumerate(canonical.model_io, 1):
                key = (row.get('segment', 'initial'), row.get('call_seq'))
                if key in io_refs:
                    raise PersistenceError('Ambiguous model exchange identity')
                io_refs[key] = f'model_io.jsonl#{index}'
            events = []
            for segment, rows in sorted(canonical.events.items()):
                for row in rows:
                    # No raw model exchange/reference when capture is disabled.
                    def scrub(value):
                        if isinstance(value, dict):
                            return {k: scrub(v) for k, v in value.items() if k != 'model_io_ref'}
                        return [scrub(v) for v in value] if isinstance(value, list) else value
                    row = scrub(row)
                    if isinstance(row.get('attempts'), list):
                        row['attempts'] = [_public_attempt(a) for a in row['attempts']]
                    if row.get('record') == 'run':
                        row['capture_model_io'] = capture_model_io
                    if row.get('record') == 'end' and 'model_io_records' in row:
                        row['model_io_records'] = sum(r.get('segment') == row.get('segment', segment) for r in canonical.model_io) if capture_model_io else 0
                    if capture_model_io:
                        for attempt in row.get('attempts') or []:
                            ref = io_refs.get((row.get('segment', segment), attempt.get('call_seq')))
                            if ref is not None:
                                attempt['model_io_ref'] = ref
                    events.append({**row, 'segment': row.get('segment', segment)})
            if events:
                files['trace/events.jsonl'] = rows_of(events)
            if canonical.graph is not None:
                files['trace/graph.json'] = encode(canonical.graph)
            for name, data in canonical.artifacts.items():
                if not re.fullmatch(r'[0-9a-f]{64}\.[A-Za-z0-9_-]+', name) or not name.startswith(hashlib.sha256(data).hexdigest() + '.'):
                    raise PersistenceError('Invalid canonical artifact')
                files['trace/artifacts/' + name] = data
            for digest, (ext, body) in bodies.items():
                if not any(path.startswith(f'trace/artifacts/{digest}.') for path in files):
                    files[f'trace/artifacts/{digest}.{ext}'] = body.encode('utf-8')
            if capture_model_io and canonical.model_io:
                files['trace/model_io.jsonl'] = _jsonl(_rewrite(r, identity_map) for r in canonical.model_io)
        if functional:
            files['result.json'] = encode(result)
        manifest['files'] = [{'path': path, 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
                             for path, data in sorted(files.items())]
        files['details/manifest.json'] = encode(manifest)
    elif functional:
        files['result.json'] = encode(result)
    return files


def write_export(directory, files: Mapping[str, bytes], *, replace=False) -> None:
    """Write a fresh comparison/export destination, dependencies before result.

    An existing nonempty destination is rejected; this is not yet a runtime
    republisher and cannot silently leave stale artifacts on a level downgrade.
    """
    directory = Path(directory)
    if not replace and directory.exists() and any(directory.iterdir()):
        raise PersistenceError('Export destination must be empty')
    fixed = {'interaction_request.json', 'result.json', 'shapes.ttl', 'details/manifest.json', 'details/request.json', 'details/config.json',
             *{f'details/{phase}.json' for phase in PHASES},
             *{f'trace/{name}.jsonl' for name in ('events', 'model_calls', 'execution_trace', 'model_io')}, 'trace/graph.json'}
    for name in files:
        safe_path(directory, name)
        if name not in fixed and not re.fullmatch(r'trace/artifacts/[0-9a-f]{64}\.[A-Za-z0-9_-]+', name):
            raise PersistenceError('Path outside public export allowlist')
    if replace and directory.exists():
        # Only publisher-owned files are removed. A foreign file is never silently erased.
        for path in directory.rglob('*'):
            if path.is_file():
                name = path.relative_to(directory).as_posix()
                if name not in files and (name in fixed or re.fullmatch(r'trace/artifacts/[0-9a-f]{64}\.[A-Za-z0-9_-]+', name)):
                    safe_path(directory, name).unlink()
        for path in sorted(directory.rglob('*'), key=lambda p: len(p.parts), reverse=True):
            if path.is_dir() and not any(path.iterdir()):
                path.rmdir()
    for name in sorted(files, key=lambda name: (name == 'result.json', name)):
        write_bytes_atomic(str(safe_path(directory, name)), files[name])
