"""Read public records without consulting runtime continuity state.

The structural discriminator is ``scope`` for the public contract and ``format``
for the legacy contract. Paths are a finite contract, never arbitrary file refs.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .records import OWNERS, PERSISTENCE_FORMAT, PersistenceError, read_jsonl

PHASES = ('understanding', 'generation', 'composition')
LEGACY_REFS = {**{p: f'{p}.json' for p in PHASES},
               **{p: f'trace/{p}.jsonl' for p in ('model_calls', 'execution_trace', 'events')}}
SCOPES = ('single', 'batch_item', 'batch')
FUNCTIONAL = ('READY', 'REVIEW_REQUIRED', 'FAILED')
RESULT_DETAILS = {'status': 'status', 'review_required': 'review_required', 'artifact_valid': 'artifact_valid',
                  'document_complete': 'document_complete', 'review_reasons': 'review_reasons',
                  'warnings': 'configuration_warnings', 'reviews': 'reviews',
                  'review_presentations': 'review_presentations', 'document_diagnostics': 'document_diagnostics',
                  'constraints': 'contributions', 'failures': 'failures'}


def safe_path(directory, relative: str) -> Path:
    """Resolve a contract-relative path, rejecting escape and symlink components."""
    root = Path(directory).absolute()
    if not isinstance(relative, str) or not relative or '\\' in relative:
        raise PersistenceError('Invalid record path')
    parts = relative.split('/')
    if any(p in ('', '.', '..') for p in parts) or Path(relative).is_absolute():
        raise PersistenceError('Record path escapes its case')
    path = root
    # Check ancestors too: a symlink case root is not a trusted boundary.
    if any(p.is_symlink() for p in (root, *root.parents)):
        raise PersistenceError('Symlink in case path')
    for part in parts:
        path = path / part
        if path.is_symlink():
            raise PersistenceError('Symlink in record path')
    return path


def read_object(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (ValueError, UnicodeError) as exc:
        raise PersistenceError(f'{path.name}: invalid JSON') from exc
    if not isinstance(value, dict):
        raise PersistenceError(f'{path.name}: expected an object')
    return value


def dispatch(record: dict) -> str:
    """Select a contract before interpreting fields; reject mixed discriminators."""
    if 'scope' in record:
        if 'format' in record or 'records' in record or 'details_in_trace' in record:
            raise PersistenceError('Mixed legacy and public contracts')
        if record['scope'] not in SCOPES:
            raise PersistenceError('Unknown public scope')
        if record['scope'] == 'batch':
            if record.get('mode') not in ('independent', 'combined') or type(record.get('terminal')) is not bool:
                raise PersistenceError('Batch needs modality and explicit terminal state')
            items = record.get('items')
            if not isinstance(items, list):
                raise PersistenceError('Batch items must be an ordered list')
            ids, paths = set(), set()
            for item in items:
                if not isinstance(item, dict) or not isinstance(item.get('id'), str) or item['id'] in ids:
                    raise PersistenceError('Missing or duplicate batch item id')
                ids.add(item['id'])
                safe = item.get('safe_id')
                if safe is not None:
                    if not isinstance(safe, str) or safe in ('', '.', '..') or '/' in safe or '\\' in safe or safe in paths:
                        raise PersistenceError('Invalid or duplicate safe id')
                    paths.add(safe)
            if record['terminal'] and any(i.get('status') in ('PENDING', 'SUSPENDED', 'INTERRUPTED') for i in items):
                raise PersistenceError('Terminal batch contains pending items')
        elif record.get('status') not in FUNCTIONAL:
            raise PersistenceError('Single/item requires a functional result')
        for key in ('valid', 'review_required', 'document_complete'):
            if key in record and type(record[key]) is not bool:
                raise PersistenceError(f'{key}: expected a boolean')
        if 'artifact_valid' in record and record['artifact_valid'] is not None and type(record['artifact_valid']) is not bool:
            raise PersistenceError('artifact_valid: expected boolean or null')
        for key in ('constraints', 'reviews', 'review_presentations', 'assumptions', 'review_reasons', 'warnings'):
            if key in record and not isinstance(record[key], list):
                raise PersistenceError(f'{key}: expected a list')
        if 'shape' not in record:
            raise PersistenceError('Public result requires shape reference or null')
        if record.get('terminal') is True and record.get('execution_phase') in ('SUSPENDED', 'PENDING', 'INTERRUPTED'):
            raise PersistenceError('Terminal result has a pending execution phase')
        return 'public'
    if record.get('format') == PERSISTENCE_FORMAT:
        refs = record.get('records')
        if not isinstance(refs, dict):
            raise PersistenceError('Legacy records must be an object')
        for key, path in refs.items():
            if key not in LEGACY_REFS or path != LEGACY_REFS[key]:
                raise PersistenceError('Invalid legacy persistence reference')
        if not isinstance(record.get('details', {}), dict):
            raise PersistenceError('Legacy details must be an object')
        return 'legacy'
    if record.get('batch') is True and record.get('mode') in ('independent', 'combined'):
        return 'legacy_batch'
    raise PersistenceError('Unsupported persistence contract')


def read_result(directory) -> tuple[dict, str]:
    result = read_object(safe_path(directory, 'result.json'))
    kind = dispatch(result)
    for path in result.get('records', {}).values():
        safe_path(directory, path)
    if kind == 'public':
        manifest_path = safe_path(directory, 'details/manifest.json')
        if manifest_path.is_file():
            manifest = read_object(manifest_path)
            if manifest.get('run_id') is not None and result.get('run_id') != manifest['run_id']:
                raise PersistenceError('Manifest/result identities disagree')
            if 'files' in manifest:
                entries = manifest['files']
                if not isinstance(entries, list):
                    raise PersistenceError('Manifest files must be a list')
                seen = set()
                for entry in entries:
                    if not isinstance(entry, dict) or not isinstance(entry.get('path'), str):
                        raise PersistenceError('Malformed snapshot file entry')
                    path = entry['path']
                    allowed = {'interaction_request.json', 'result.json', 'shapes.ttl', 'details/request.json', 'details/config.json',
                               *{f'details/{phase}.json' for phase in PHASES},
                               *{f'trace/{name}.jsonl' for name in ('model_calls', 'events', 'execution_trace', 'model_io')},
                               'trace/graph.json'}
                    if path not in allowed and not re.fullmatch(r'trace/artifacts/[0-9a-f]{64}\.[A-Za-z0-9_-]+', path):
                        raise PersistenceError('Invalid snapshot file reference')
                    if path in seen:
                        raise PersistenceError('Duplicate snapshot file reference')
                    seen.add(path)
                    data = safe_path(directory, path).read_bytes()
                    if type(entry.get('bytes')) is not int or len(data) != entry['bytes'] or hashlib.sha256(data).hexdigest() != entry.get('sha256'):
                        raise PersistenceError('Public snapshot is incomplete or inconsistent')
    ref = result.get('shape')
    if ref is not None:
        if not isinstance(ref, dict) or ref.get('path') != 'shapes.ttl':
            raise PersistenceError('Invalid delivered shape reference')
        data = safe_path(directory, ref['path']).read_bytes()
        if type(ref.get('bytes')) is not int or len(data) != ref['bytes'] or hashlib.sha256(data).hexdigest() != ref.get('sha256'):
            raise PersistenceError('Delivered shape digest/size mismatch')
        if kind == 'public' and not data.strip():
            raise PersistenceError('An empty document is not a usable shape')
    elif kind == 'public' and safe_path(directory, 'shapes.ttl').exists():
        raise PersistenceError('Unreferenced delivered shape')
    return result, kind


def public_details(directory, result: dict) -> dict[str, Any]:
    out = {old: result[new] for new, old in RESULT_DETAILS.items() if new in result}
    for phase in PHASES:
        path = safe_path(directory, f'details/{phase}.json')
        if path.exists():
            for key, value in read_object(path).items():
                if key in OWNERS and OWNERS[key] != 'trace':
                    if key in out and out[key] != value and key != 'contributions':
                        raise PersistenceError(f'Conflicting detail sources: {key}')
                    out[key] = value
    path = safe_path(directory, 'trace/model_calls.jsonl')
    if path.exists():
        rows, partial = read_jsonl(str(path))
        if partial is not None or any(not isinstance(r, dict) for r in rows):
            raise PersistenceError('Incomplete public call log')
        seen = set()
        for row in rows:
            if row.get('record_type') == 'call':
                identity = (row.get('run_id', result.get('run_id')), row.get('seq'))
                if identity[1] is None or identity in seen:
                    raise PersistenceError('Missing or duplicate logical call identity')
                seen.add(identity)
        for key, kind in (('model_call_log', 'call'), ('model_call_refusals', 'refusal')):
            selected = [{k: v for k, v in r.items() if k != 'record_type'} for r in rows if r.get('record_type') == kind]
            # Empty source presence is recorded by the manifest, not inferred from absence of records.
            manifest_path = safe_path(directory, 'details/manifest.json')
            sources = read_object(manifest_path).get('detail_sources', []) if manifest_path.exists() else []
            if selected or key in sources:
                out[key] = selected
    path = safe_path(directory, 'trace/execution_trace.jsonl')
    if path.exists():
        rows, partial = read_jsonl(str(path))
        if partial is not None or any(not isinstance(r, dict) for r in rows):
            raise PersistenceError('Incomplete public execution trace')
        runs = [r for r in rows if r.get('record_type') == 'run']
        if len(runs) != 1:
            raise PersistenceError('Execution trace needs one stream identity')
        out['execution_trace'] = {'run_id': runs[0].get('run_id'),
                                  'events': [{k: v for k, v in r.items() if k != 'record_type'}
                                             for r in rows if r.get('record_type') == 'event']}
    return out


def public_phases(directory) -> dict:
    out = {}
    for phase in PHASES:
        path = safe_path(directory, f'details/{phase}.json')
        if path.exists():
            out[phase] = {k: v for k, v in read_object(path).items() if k not in OWNERS}
    return out
