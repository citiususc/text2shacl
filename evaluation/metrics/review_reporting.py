"""Descriptive uncertainty/HITL views; no policy rerun or causal interpretation."""
from collections import Counter, defaultdict
from .reviews import describe, unique_reviews, COMPONENT_BY_REASON


def case_uncertainty(case):
    details = case['details']
    reviews = unique_reviews(details['reviews'])[0] if details.get('reviews') is not None else None
    assumptions = (details.get('completion') or {}).get('assumptions')
    rows = []
    for kind, records in (('Review',reviews),('Assumption',assumptions)):
        for r in records or []:
            rows.append(dict(case_id=case['id'],constraint_id=r.get('constraint_id'),kind=kind,
                identity=r.get('issue_key') or r.get('review_id') or r.get('assumption_id'),
                category=r.get('kind'),reason_code=r.get('reason_code'),source_kind=r.get('source_kind'),
                component=COMPONENT_BY_REASON.get((r.get('kind'),r.get('reason_code')),'unknown'),
                evidence=r.get('evidence'),source='result.reviews / understanding.completion.assumptions'))
    interactions = {}
    for event in details.get('interaction_history') or []:
        identity = event.get('interaction_id')
        if identity is not None:
            interactions[identity] = dict(case_id=case['id'],interaction_id=identity,
                constraint_id=event.get('constraint_id'),state='resolved' if event.get('status')=='ANSWERED' else
                'invalidated' if event.get('status')=='INVALIDATED' else 'unknown',
                action=event.get('action'),source='result.interaction_history')
    for event in case.get('interactions',[]):
        identity = event.get('interaction_id')
        if identity is None:
            continue
        row = interactions.setdefault(identity,dict(case_id=case['id'],interaction_id=identity,
            constraint_id=event.get('constraint_id'),state='unknown',source='trace.interaction'))
        if event.get('event')=='interaction_requested':
            if row['state'] not in ('resolved','invalidated'):
                row['state']='pending'
        elif event.get('event')=='interaction_answered':
            row.update(state='resolved',action=event.get('action'))
        elif event.get('event')=='interaction_rejected':
            row['rejection_code']=event.get('code')
    pending = case.get('interaction_request')
    if pending and case['operational_status']=='suspended':
        identity = pending.get('interaction_id') or 'unrecorded-id'
        interactions.setdefault(identity,dict(case_id=case['id'],interaction_id=identity,
            constraint_id=pending.get('constraint_id'),state='pending',source='interaction_request.json + suspension marker'))
    return reviews,assumptions,rows,list(interactions.values())


def summarize(requirements,constraints,rows,hitl,cases):
    complete = [r for r in requirements if r['completed']]
    result = dict(unit='unique admitted decision identity per requirement',
        per_requirement=describe(r['reviews'] for r in complete if r['reviews'] is not None),
        assumptions_per_requirement=describe(r['assumptions'] for r in complete if r['assumptions'] is not None),
        per_constraint=describe(r['reviews'] for r in constraints if r['reviews'] is not None),
        assumptions_per_constraint=describe(r['assumptions'] for r in constraints if r['assumptions'] is not None),
        observed_requirements=sum(r['reviews'] is not None for r in complete),
        records=rows,hitl=hitl,hitl_states=dict(Counter(r['state'] for r in hitl)),
        policy=[dict(case_id=c['id'],sensitivity=(c['details'].get('uncertainty_policy') or {}).get('review_sensitivity'),
            decisions=(c['details'].get('uncertainty_policy') or {}).get('decisions'),
            review_audit=c['details'].get('review_audit')) for c in cases],
        unresolved_gaps=[dict(case_id=c['id'],gaps=(c['phases'].get('understanding') or {}).get('semantic_gaps')) for c in cases],
        criterion='Review admission is the persisted policy decision; HITL pending/resolved is a different unit. Correlations are descriptive, not causal.')
    for field in ('kind','component','reason_code','category','source_kind'):
        result['by_'+field]=dict(Counter(str(r[field]) for r in rows))
    groups = defaultdict(list)
    for r in requirements:
        groups[(r['status'],r.get('aser_state'),r.get('ler_state'))].append(r)
    result['outcome_associations']=[dict(status=key[0],aser_state=key[1],ler_state=key[2],requirements=len(group),
        reviews=describe(r['reviews'] for r in group if r['reviews'] is not None),
        assumptions=describe(r['assumptions'] for r in group if r['assumptions'] is not None)) for key,group in groups.items()]
    return result
