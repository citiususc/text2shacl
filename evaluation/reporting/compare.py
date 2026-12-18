"""Explicit cohort identity, paired descriptive changes and reproducible bootstrap."""
import random
from .loader import DIMENSIONS

FIELDS = ('rdf_valid','spec_valid','vocab_valid','emr','pms_f1',
          'aser_official_equivalent','aser_paper_outcome','ler_outcome') + tuple(
              f'gcm_{d}_{s}' for d in DIMENSIONS for s in ('precision','recall','f1'))


def _number(value):
    if value in ('EQUIVALENT','NON_EQUIVALENT'):
        return int(value=='EQUIVALENT')
    return value if isinstance(value,(int,float)) else None


def _outcome(row,field):
    if field=='aser_official_equivalent' and row.get('aser_official_status')!='success':
        return None
    return _number(row.get(field))


def _quantile(values,q):
    p=(len(values)-1)*q
    lo=int(p)
    return values[lo]+(values[min(lo+1,len(values)-1)]-values[lo])*(p-lo)


def _identity(before,after):
    return dict(baseline=before,current=after,identical=before==after if before is not None and after is not None else None)


def _evaluator_identity(report):
    raw=report['official'].get('evaluator') or {}
    value={k:raw[k] for k in ('evaluator_version','provenance','settings','environment','ler_prover_strategies','postprocessing') if k in raw}
    return value or report['official'].get('provenance')


def _parameters(report):
    config=report['identity'].get('config') or {}
    if 'normalized' in config:
        return config['normalized']
    return {k:config[k] for k in ('config_version','system','target','generation','inference','ontology_linker',
        'ontology_context','budgets','validation') if k in config} or None


def compare_reports(current,baseline,*,seed=20261204,reps=2000):
    if reps<=0:
        raise ValueError('Bootstrap repetitions must be positive')
    left={r['case_id']:r for r in baseline['per_case'] if r['population']=='primary'}
    right={r['case_id']:r for r in current['per_case'] if r['population']=='primary'}
    selected_left={r['case_id']:r for r in baseline['per_requirement'] if r['population']=='primary'}
    selected_right={r['case_id']:r for r in current['per_requirement'] if r['population']=='primary'}
    shared=sorted(left.keys()&right.keys())
    selected_shared=sorted(selected_left.keys()&selected_right.keys())
    compatibility = {}
    for key in ('gold_sha256','ontology_identity','requirement_sha256'):
        pairs={cid:_identity(selected_left[cid].get(key),selected_right[cid].get(key)) for cid in selected_shared}
        compatibility[key]=dict(per_case=pairs,matched=sum(p['identical'] is True for p in pairs.values()),
            mismatched=[cid for cid,p in pairs.items() if p['identical'] is False],
            unknown=[cid for cid,p in pairs.items() if p['identical'] is None])
    compatibility['selected_set']=_identity(sorted(selected_left),sorted(selected_right))
    compatibility['evaluator']=_identity(_evaluator_identity(baseline),_evaluator_identity(current))
    compatibility['relevant_parameters']=_identity(_parameters(baseline),_parameters(current))
    for key in ('identity','ontologies','ontology','protocol','input_protocol','config','system'):
        compatibility[key]=_identity(baseline['identity'].get(key),current['identity'].get(key))
    comparable=[cid for cid in shared if all(compatibility[key]['per_case'][cid]['identical'] is not False
        for key in ('gold_sha256','ontology_identity','requirement_sha256'))]
    # Retain ID-paired descriptive results with identity caveats. They are never
    # silently called matched-gold estimates when identities are unknown/different.
    deltas,summaries=[],[]
    rng=random.Random(seed)
    for field in FIELDS:
        values,before_values,after_values=[],[],[]
        for cid in shared:
            before,after=_outcome(left[cid],field),_outcome(right[cid],field)
            delta=after-before if before is not None and after is not None else None
            deltas.append(dict(case_id=cid,population='primary',baseline_population='primary',
                definition=('structural.' if field.startswith('gcm_') else 'persisted_case.')+field,
                baseline=left[cid].get(field),current=right[cid].get(field),delta=delta,
                relative_delta=delta/before if delta is not None and before!=0 else None,
                relative_base='baseline case value',identity_mismatch=cid not in comparable,
                state='paired' if delta is not None else 'not_evaluable'))
            if delta is not None:
                values.append(delta);before_values.append(before);after_values.append(after)
        samples=sorted(sum(rng.choices(values,k=len(values)))/len(values) for _ in range(reps)) if values else []
        base=sum(before_values)/len(before_values) if before_values else None
        mean=sum(values)/len(values) if values else None
        summaries.append(dict(metric=field,definition=('structural.' if field.startswith('gcm_') else 'persisted_case.')+field,
            numerator=sum(values) if values else None,denominator=len(values),paired_completed=len(shared),n=len(values),
            not_evaluable=len(shared)-len(values),improved=sum(v>0 for v in values),worsened=sum(v<0 for v in values),
            unchanged=sum(v==0 for v in values),baseline_mean=base,
            current_mean=sum(after_values)/len(after_values) if after_values else None,mean_delta=mean,
            relative_delta=mean/base if mean is not None and base else None,relative_base='mean of evaluable baseline pairs',
            ci95=[_quantile(samples,.025),_quantile(samples,.975)] if samples else None))
    return dict(cohorts=dict(intersection=selected_shared,only_current=sorted(selected_right.keys()-selected_left.keys()),
            only_baseline=sorted(selected_left.keys()-selected_right.keys()),baseline_selected=len(selected_left),
            current_selected=len(selected_right),intersection_size=len(selected_shared)),
        compatibility=compatibility,baseline_completion=dict(selected=len(selected_left),completed=len(left),partial=len(left)!=len(selected_left)),
        current_completion=dict(selected=len(selected_right),completed=len(right),partial=len(right)!=len(selected_right)),
        direction='current minus baseline (first CLI run)',seed=seed,bootstrap_repetitions=reps,
        bootstrap_method='percentile bootstrap of paired requirement differences; arithmetic mean; Python random.Random(seed); unit=requirement; descriptive, no significance test',
        paired_completed=len(shared),no_known_identity_mismatch_completed=comparable,
        verified_case_identity_completed=[cid for cid in shared if all(compatibility[key]['per_case'][cid]['identical'] is True
            for key in ('gold_sha256','ontology_identity','requirement_sha256'))],
        only_current=sorted(right.keys()-left.keys()),only_baseline=sorted(left.keys()-right.keys()),
        limitations=['ID-paired descriptions include identity differences explicitly; inspect compatibility before interpreting model effects.',
                    'Stored official aggregates are never recomputed on the intersection. Per-case means are separately labeled descriptive.'],
        per_case=deltas,summary=summaries)
