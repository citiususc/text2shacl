"""Final canonical constraint census; retries and artifact versions are not units."""
from collections import Counter
from .efficiency import known_total

STAGES = ('extracted','implemented','validated','approved','integrated','without_artifact')


def index(records, case_id, label):
    out = {}
    for record in records or []:
        cid = record.get('constraint_id')
        if cid is None or cid in out:
            raise ValueError(f'{case_id}: missing/duplicate canonical constraint id in {label}')
        out[cid] = record
    return out


def constraint_rows(case, reviews, assumptions):
    details, phases = case['details'], case['phases']
    understanding = phases.get('understanding') or {}
    generation = phases.get('generation') or {}
    extracted = index(understanding.get('constraints'),case['id'],'constraints')
    contributions = index(details.get('contributions'),case['id'],'contributions')
    outcomes = index(generation.get('constraint_outcomes'),case['id'],'constraint_outcomes')
    entries = index((details.get('integration_report') or {}).get('entries'),case['id'],'integration entries')
    rows = []
    for cid in sorted(extracted.keys() | contributions.keys() | outcomes.keys() | entries.keys()):
        contribution, outcome, entry = contributions.get(cid,{}), outcomes.get(cid,{}), entries.get(cid,{})
        selection = contribution.get('selection') or {}
        digest = entry.get('artifact_digest') or outcome.get('artifact_digest') or selection.get('artifact_digest')
        # Only the final selected record establishes validation and approval; an
        # old validated artifact or a Critic's verdict cannot approve a new one.
        validation = entry.get('validation_status') or (contribution.get('selected_version') or {}).get('validation_status')
        validated = None if validation is None else validation == 'VALID'
        implemented = bool(digest) if 'artifact_digest' in entry or 'artifact_digest' in outcome or 'artifact_digest' in selection else None
        root = entry.get('root_shape_iri') or contribution.get('root_shape_iri')
        rows.append(dict(case_id=case['id'],constraint_id=cid,population=case['population'],modality=case['modality'],
            extracted=cid in extracted if 'constraints' in understanding else None,
            implemented=implemented, without_artifact=None if implemented is None else not implemented,
            validated=validated, approved=entry.get('approved',outcome.get('approved')),
            integrated=entry.get('included',contribution.get('included')), status=contribution.get('status'),
            generation_mode=contribution.get('generation_mode') or outcome.get('generation_mode'),
            artifact_digest=digest, root_shape_iri=root,
            reviews=sum(r.get('constraint_id')==cid for r in reviews) if reviews is not None else None,
            assumptions=sum(r.get('constraint_id')==cid for r in assumptions) if assumptions is not None else None,
            contribution=contribution,source='canonical constraints / final integration entries / contributions / outcomes',
            unit='one (case_id,constraint_id); selected final artifact only'))
    return rows


def stage_census(rows):
    return {stage:known_total(int(r[stage]) if isinstance(r[stage],bool) else None for r in rows) for stage in STAGES}


def summarize(requirements, constraints, batch_result=None):
    complete = [r for r in requirements if r['completed']]
    return dict(translation_statuses=dict(Counter(r['status'] or 'unknown' for r in complete)),
        stages=stage_census(constraints),canonical_constraints=len(constraints),
        generated_results=sum(r['generated'] for r in complete),
        valid_results=known_total(int(r['artifact_valid']) if isinstance(r['artifact_valid'],bool) else None for r in complete),
        complete_results=known_total(int(r['document_complete']) if isinstance(r['document_complete'],bool) else None for r in complete),
        by_modality={m:dict(selected=sum(r['modality']==m for r in requirements),
            completed=sum(r['modality']==m for r in complete),
            stages=stage_census([c for c in constraints if c['modality']==m])) for m in sorted({r['modality'] for r in requirements})},
        batch_document={k:batch_result.get(k) for k in ('status','valid','document_complete','combined_result')}
            if batch_result else None,
        criterion='Final selection, not historical artifact versions. Internal coverage is not gold fidelity. Excluded statements are a separate unit.')
