"""Observed call accounting, without inventing unreported provider work."""
from collections import defaultdict

USAGE = ('input_tokens','output_tokens','total_tokens','reasoning_tokens')
MEASURES = ('physical_calls','provider_retries','retry_wait_seconds','cooldown_wait_seconds',
            'limiter_wait_seconds','retried_429','truncations',*USAGE)


def known_total(values):
    values = list(values)
    known = [v for v in values if isinstance(v,(int,float)) and not isinstance(v,bool)]
    return dict(value=sum(known) if values and len(known)==len(values) else None,
                known_sum=sum(known) if known else None, reported=len(known), population=len(values),
                state='measured' if values and len(known)==len(values) else 'unknown')


def call_rows(case):
    log = case['details'].get('model_call_log')
    if log is None:
        return []
    metadata = {r['call_seq']:r for r in case.get('call_metadata',[]) if r.get('call_seq') is not None}
    seen, rows = set(), []
    for call in log:
        seq = call.get('seq')
        if seq is None or seq in seen:
            raise ValueError(f'{case["id"]}: missing/duplicate logical call seq')
        seen.add(seq)
        meta = metadata.get(seq,{})
        usage, provider = meta.get('usage') or {}, meta.get('provider') or {}
        row = dict(case_id=case['id'], population=case['population'], modality=case['modality'],
            agent=call.get('component'), role=call.get('role'), phase=call.get('node'),
            constraint_id=call.get('constraint_id'), route=None, call_seq=seq,
            operation_id=call.get('operation_id'), call_kind=call.get('call_kind'),
            attempt=call.get('operation_attempt'), recovery_index=call.get('recovery_index'),
            prompt_version=call.get('prompt_version'),
            logical_calls=1, physical_calls=provider.get('attempts'), provider_retries=provider.get('retries'),
            retry_wait_seconds=provider.get('retry_wait_seconds'), cooldown_wait_seconds=provider.get('cooldown_wait_seconds'),
            limiter_wait_seconds=(provider.get('limiter') or {}).get('wait_seconds'),
            retried_429=sum(s==429 for s in provider['retry_statuses']) if 'retry_statuses' in provider else None,
            truncations=int(call['finish']=='LENGTH') if call.get('finish') in ('LENGTH','COMPLETE','OTHER') else None,
            duration_seconds=meta['duration_ms']/1000 if meta.get('duration_ms') is not None else None,
            unit='one logical model invocation; provider attempts counted separately',
            source='trace/model_calls.jsonl + joined trace attempt/model_io metadata by call_seq')
        row.update({k:usage.get(k) for k in USAGE})
        if row['reasoning_tokens'] is None:
            row['reasoning_tokens'] = (usage.get('output_token_details') or {}).get('reasoning')
        row['node'] = row['phase']
        component = row['agent'] or ''
        row['phase'] = ('understanding' if component in ('requirement_decomposer','ontology_mention_extractor',
            'ontology_linker','ontology_target_selector','semantic_grounder','ontology_context') else
            'composition' if component in ('document_composer','constraint_integrator','shapes_serializer','final_document_validator') else
            'generation' if component in ('constraint_planner','core_generator','sparql_generator',
                'direct_sparql_synthesizer','constraint_validator','constraint_critic','constraint_corrector') else None)
        # Common calls remain in a shared bucket: no constraint receives another copy.
        row['attribution'] = 'constraint' if row['constraint_id'] is not None else 'shared_requirement'
        plans = (case['phases'].get('generation') or {}).get('constraint_plans') or {}
        plan = plans.get(row['constraint_id']) if isinstance(plans,dict) else next((p for p in plans
            if p.get('constraint_id')==row['constraint_id']),None)
        if isinstance(plan,dict):
            row['route'] = plan.get('generation_mode') or plan.get('route') or (plan.get('plan') or {}).get('selection')
        rows.append(row)
    return rows


def summarize_calls(cases, rows):
    def aggregate(items):
        return dict(logical_calls=len(items), **{k:known_total(r.get(k) for r in items) for k in MEASURES})
    out = aggregate(rows)
    out['observed_cases'] = sum(c['details'].get('model_call_log') is not None for c in cases)
    out['selected_cases'] = len(cases)
    out['observed_logical_calls'] = len(rows)
    if out['observed_cases'] != len(cases):
        out['logical_calls'] = None
    out['scope'] = 'selected requirement/item calls; shared batch work is separate and may be unpersisted'
    out['batch_total_state'] = 'unknown' if any(c['modality']=='combined' for c in cases) else 'item_scope'
    for dimension in ('agent','phase','route','constraint_id','call_kind','recovery_index','modality'):
        groups = defaultdict(list)
        for row in rows:
            groups[str(row[dimension]) if row[dimension] is not None else 'unknown_or_shared'].append(row)
        out['by_'+dimension] = {key:aggregate(items) for key,items in sorted(groups.items())}
    out['attribution_rule'] = ('Each (case_id,call_seq) counted once. A common prompt stays shared_requirement; '
        'tokens are not apportioned among constraints. Breakdown tables are alternate views, never additive to totals. '
        'Physical calls/retries require provider metadata; call-log format retries are separate logical invocations. '
        'retried_429 counts retry_statuses only, not unrecorded final 429 failures. Evaluation usage is not inferred.')
    out['unavailable'] = ['unpersisted physical failures','embedding cache/request accounting',
                          'preparation/retrieval timings without canonical telemetry','verified monetary tariffs']
    return out
