"""One offline normalizer for current run records and persisted evaluator outputs.

No evaluator execution, private campaigns, legacy detail files, or inferred phase
state. The canonical persistence loaders own reconstruction of phase/trace data.
"""
import hashlib
import json
from pathlib import Path
from text2shacl.runtime.persistence.records import load_case_details, load_case_result, load_phase_records, read_jsonl
from text2shacl.runtime.persistence.readers import read_result
from .records import Campaign

DIMENSIONS = ('targets', 'target_classes', 'property_paths', 'value_constraints')
PHASE_FILES = {'understanding': 'understanding.json', 'generation': 'generation.json',
               'composition': 'composition.json', 'model_calls': 'trace/model_calls.jsonl',
               'execution_trace': 'trace/execution_trace.jsonl', 'events': 'trace/events.jsonl'}


def snapshot(root):
    """Hash regular input files, refusing symlinks. Never open an environment file."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f'Input directory does not exist: {root}')
    hashes = {}
    for path in sorted(root.rglob('*')):
        if any('.env' in part.lower() for part in path.relative_to(root).parts):
            continue
        if path.is_symlink():
            raise ValueError(f'Symlink in input: {path.relative_to(root)}')
        if path.is_file():
            hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def _json(path):
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'{path}: expected a JSON object')
    return value


def _rows(path, campaign):
    if not path.is_file():
        return []
    rows, partial = read_jsonl(str(path))
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f'{path}: JSONL records must be objects')
    if partial is not None:
        campaign.warnings.append(f'{path.relative_to(campaign.root)}: trailing partial JSONL record discarded')
    return rows


def _index(paths, campaign):
    found = {}
    for path in paths:
        for row in _rows(path, campaign):
            cid = row.get('id')
            if not isinstance(cid, str) or cid in found:
                raise ValueError(f'{path}: missing or duplicate case id {cid!r}')
            found[cid] = row
    return found


def _name(value):
    if not isinstance(value, str) or not value or value in ('.','..') or Path(value).name != value or '\\' in value:
        raise ValueError(f'Invalid case id: {value!r}')
    return value


# A batch item's status as its parent result.json records it (the batch's own record, rewritten under its lock on
# every change), for the states an item reaches without a result record of its own.
PARENT_STATES = {'CANCELLED': 'cancelled', 'INTERRUPTED': 'interrupted', 'SUSPENDED': 'suspended', 'PENDING': 'pending'}


def _operational(case, result, manifest, recorded=None):
    """Where a case stands. ``recorded``: a batch item's status in its parent; it decides for an item without a
    result record — one a stop reached before it had files (cancelled, not pending), or whose checkpoint a cancel
    archived. Otherwise the case's own files say it: an interruption (its runtime ``reason``,
    else a ``status`` or ``kind``, else the manifest's status), a suspended state, or nothing yet."""
    if result is not None:
        return 'completed'
    if recorded in PARENT_STATES:
        return PARENT_STATES[recorded]
    interruption = _json(case / 'interruption.json')
    if interruption is not None:
        text = str(interruption.get('reason') or interruption.get('status') or interruption.get('kind')
                   or manifest.get('status') or '').lower()
        return 'cancelled' if 'cancel' in text else 'interrupted'
    if (case / 'suspended_state.json').is_file():
        return 'suspended'
    return 'pending'


def load_campaign(root):
    root = Path(root).resolve()
    campaign = Campaign(root=root, inputs=snapshot(root))
    manifest = _json(root / 'manifest.json') or _json(root / 'details/manifest.json')
    root_result = _json(root / 'result.json')
    public = root_result is not None and 'scope' in root_result
    if public:
        read_result(root)
    single = (public and root_result['scope'] in ('single', 'batch_item') or (root / 'request.json').is_file() or
              (root / 'details/request.json').is_file() or (root / 'interaction_request.json').is_file()) and (manifest is None or 'ids' not in manifest)
    if manifest is None and not single and not (root / 'batch_request.json').is_file() and not public:
        raise ValueError('A current manifest.json or single-run request.json is required')
    campaign.manifest = dict(manifest or {'run_id': root.name})
    batch = _json(root / 'batch_request.json')
    if public and root_result['scope'] == 'batch':
        batch = _json(root / 'details/request.json') or root_result
    batch_items = {}
    if batch is not None:
        if batch.get('mode') not in ('independent', 'combined'):
            raise ValueError('Unknown batch modality')
        for item in batch.get('items') or []:
            cid, safe = item.get('id'), _name(item.get('safe_id'))
            if not isinstance(cid, str) or cid in batch_items or safe in {v['safe_id'] for v in batch_items.values()}:
                raise ValueError('Missing or duplicate batch item identity')
            batch_items[cid] = item
        campaign.manifest['ids'] = {'selected': list(batch_items)}
        campaign.manifest['modality'] = batch['mode']
        campaign.manifest['batch_result'] = _json(root / 'result.json')
        campaign.manifest['config'] = (_json(root / 'resolved_config.json') or _json(root / 'details/config.json'))
        single = False
    else:
        campaign.manifest['modality'] = 'single'
        if 'config' not in campaign.manifest:
            campaign.manifest['config'] = (_json(root / 'resolved_config.json') or _json(root / 'details/config.json'))
    if single:
        campaign.manifest['ids'] = {'selected': [root.name]}
    declared = campaign.manifest.get('ids') or {}
    ids = declared.get('selected')
    if not isinstance(ids, list) or len(ids) != len(set(ids)):
        raise ValueError('manifest.ids.selected must be a list of unique case ids')
    for cid in ids:
        if not batch_items:
            _name(cid)
    diagnostics = set(declared.get('one_shot_holdouts') or [])
    if set(declared.get('evaluation') or []) & diagnostics:
        raise ValueError('Primary and diagnostic populations overlap')
    evaluation = root / 'evaluation'
    campaign.official = _json(evaluation / 'metrics/metrics.json')
    campaign.evaluator = _json(evaluation / 'evaluation_manifest.json')
    official = _index([evaluation / 'metrics/per_record.jsonl'], campaign)
    gold = _index(sorted((evaluation / 'processed-output').glob('*_processed.jsonl')), campaign)
    parent_items = {entry.get('id'): entry.get('status')
                    for entry in ((campaign.manifest.get('batch_result') or {}).get('items') or [])
                    if isinstance(entry, dict)} if batch_items else {}
    for cid in ids:
        case = root / 'items' / batch_items[cid]['safe_id'] if cid in batch_items else root if single else root / 'cases' / cid
        result = _json(case / 'result.json')
        details, phases = {}, {}
        if result is not None:
            _, contract = read_result(case)
            if contract == 'public':
                result = load_case_result(str(case))
                refs = {k: ('details/' + v if k in ('understanding', 'generation', 'composition') else v)
                        for k, v in PHASE_FILES.items()
                        if (case / ('details/' + v if k in ('understanding', 'generation', 'composition') else v)).is_file()}
                result = {**result, 'records': refs}
            if contract != 'public' and result.get('format') != 'text2shacl-run-record/1':
                raise ValueError(f'{cid}: unsupported persistence format')
            if not isinstance(result.get('records'), dict):
                raise ValueError(f'{cid}: records must be an object')
            # Canonical loaders accept filesystem refs. Validate their finite current
            # contract before invoking them; no arbitrary paths escape the input tree.
            for key, path in (result.get('records') or {}).items():
                if key not in PHASE_FILES or path != ('details/' + PHASE_FILES[key] if contract == 'public' and key in ('understanding', 'generation', 'composition') else PHASE_FILES[key]):
                    raise ValueError(f'{cid}: invalid persistence record reference {key!r}: {path!r}')
            details = load_case_details(str(case))
            phases = load_phase_records(str(case))
            # Disclose truncated trace tails even when canonical reconstruction does
            # not return its warning. Never reconstruct any trace ourselves.
            for ref in (result.get('records') or {}).values():
                if ref.endswith('.jsonl'):
                    _rows(case / ref, campaign)
        status = (result or {}).get('status')
        if result is not None and status not in ('READY','REVIEW_REQUIRED','FAILED'):
            campaign.warnings.append(f'{cid}: unknown functional status {status!r}')
        request = _json(case / 'request.json') or _json(case / 'details/request.json') or batch_items.get(cid)
        # The reader is canonical JSONL. Only metadata leaves this normalizer;
        # raw messages and model responses are never supplied to rendering.
        trace_allowed = result is None or 'events' in result['records']
        trace = _rows(case / 'trace/events.jsonl', campaign) if trace_allowed else []
        run_trace = next((r for r in trace if r.get('record')=='run'), {})
        steps = [r for r in trace if r.get('record') == 'step']
        calls = []
        for step in steps:
            for attempt in step.get('attempts') or []:
                calls.append({k: attempt[k] for k in ('call_seq','role','model','usage','duration_ms') if k in attempt})
        metadata = {r['call_seq']:r for r in calls if r.get('call_seq') is not None}
        # A previous Full run may have left optional files after a later write
        # with lower observability. The final index and capture flag own access.
        io_rows = _rows(case / 'trace/model_io.jsonl', campaign) if run_trace.get('capture_model_io') is True else []
        for io in io_rows:
            seq = io.get('call_seq')
            if seq is None:
                continue
            response = io.get('response') or {}
            meta = response.get('response_metadata') or {}
            entry = metadata.setdefault(seq, {'call_seq':seq})
            entry['usage'] = response.get('usage_metadata') or entry.get('usage')
            provider = meta.get('provider') or {}
            entry['provider'] = {k:provider[k] for k in ('attempts','retries','retry_statuses',
                'retry_wait_seconds','cooldown_wait_seconds','limiter','total_seconds') if k in provider}
        if 'scope' in (result or {}) and 'model_calls' in result['records']:
            for call in _rows(case / 'trace/model_calls.jsonl', campaign):
                if call.get('record_type') == 'call':
                    seq = call.get('seq')
                    entry = metadata.setdefault(seq, {'call_seq': seq})
                    entry.update({k: call[k] for k in ('usage', 'provider', 'duration_ms', 'model', 'role') if k in call})
        calls = list(metadata.values())
        campaign.cases.append(dict(id=cid, case_id=cid, population='diagnostic' if cid in diagnostics else 'primary',
            subset=(result or {}).get('subset') or cid.rsplit('-',1)[0], directory=case,
            request=request, steps=steps, call_metadata=calls,
            run_trace=run_trace, interaction_request=_json(case / 'interaction_request.json'),
            interactions=[r for r in trace if r.get('record') == 'interaction'],
            modality=campaign.manifest['modality'],
            result=result, details=details, phases=phases, official=official.get(cid),
            gold=(gold.get(cid) or {}).get('reference_shacl'),
            prediction=(case / 'shapes.ttl').read_text(encoding='utf-8') if (case / 'shapes.ttl').is_file() else None,
            operational_status=_operational(case, result, campaign.manifest, parent_items.get(cid))))
    unexpected = set(official) - set(ids)
    if unexpected:
        raise ValueError(f'Evaluation cases outside selected cohort: {sorted(unexpected)}')
    if snapshot(root) != campaign.inputs:
        raise ValueError('Inputs changed during loading')
    return campaign
