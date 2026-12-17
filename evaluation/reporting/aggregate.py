"""One canonical report computation for JSON, HTML and all CSV projections."""
from collections import Counter
from datetime import datetime
import hashlib
from .security import public
from evaluation.metrics.reviews import describe, quantile
from evaluation.metrics import execution, components, review_reporting, efficiency
from evaluation.metrics.structural.reporting import case_comparison, dashboard, sparql
from evaluation.metrics.structural.atoms.aggregate import aggregate as aggregate_atoms
from evaluation.metrics.structural.tuples.metrics import evaluate_case, aggregate as aggregate_tuples

FORMAT = 'text2shacl-report/1'
NOTES = [
    'Official values, variants, counts and coverage are copied unchanged from persisted evaluator outputs; no evaluator runs.',
    'Diagnostic cases are separated. A persisted mixed-cohort official aggregate is labeled mixed_selected, never primary accuracy.',
    'ASER samples a gold-derived graph; it is not universal semantic equivalence. LER is a reconstructed procedure with tool-dependent support.',
    'Structural atoms and tuples keep separate definitions and denominators. Discrepancies are structural observations, not hallucination judgments.',
    'READY and internal completeness do not establish fidelity to gold. Component observations are operational, not accuracy.',
    'Reviews, presentations, Assumptions and HITL interventions are different units. Associations do not imply causality.',
    'Unknown values are null, measured zeros are 0, pending, indeterminate and evaluator_failure stay explicit. Currency cost is N/A without verified tariffs.',
    'Minimal persistence may omit phases/calls. Unpersisted fields stay unknown; missing evidence never proves zero work.',
    'Common calls remain shared per requirement. Physical attempts require provider metadata, not inference from logical calls.',
]


def _elapsed(manifest):
    try:
        a, b = [datetime.fromisoformat(manifest[k].replace('Z','+00:00')) for k in ('started_at','finished_at')]
        if a.tzinfo is None or b.tzinfo is None:
            return None
        value = (b-a).total_seconds()
        return value if value >= 0 else None
    except (KeyError, ValueError, TypeError, AttributeError):
        return None


def _digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest() if isinstance(value,str) else None


def _official(row, completed):
    row = row or {}
    out = {name:row.get(key) for name,key in [('rdf_valid','parsing_valid'),('spec_valid','spec_valid'),
        ('vocab_valid','vocab_valid'),('emr','emr'),('pms_f1','pms_f1')]}
    aser, ler = row.get('aser_official') or {}, row.get('ler') or {}
    out.update(aser_official_status=aser.get('status'),aser_official_equivalent=aser.get('equivalent'),
        aser_paper_outcome=(row.get('aser_paper') or {}).get('outcome'),ler_outcome=ler.get('outcome'),ler_reason=ler.get('reason'))
    out['evaluation_state']='pending' if not completed else 'unknown' if not row else 'recorded'
    out['aser_state']=('pending' if not completed else 'unknown' if not aser else
        'evaluator_failure' if aser.get('status')=='failure' else 'evaluated' if isinstance(aser.get('equivalent'),bool) else 'not_evaluated')
    out['aser_outcome']=('equivalent' if aser.get('equivalent') is True else 'non_equivalent') if out['aser_state']=='evaluated' else out['aser_state']
    out['ler_state']=('pending' if not completed else 'unknown' if not ler else
        'evaluator_failure' if ler.get('reason') in ('parse_failure','translation_failure') else
        'undetermined' if ler.get('outcome')=='UNDETERMINED' else
        'evaluated' if ler.get('outcome') in ('EQUIVALENT','NON_EQUIVALENT') else 'not_evaluated')
    return out


def _official_views(requirements):
    primary = [r for r in requirements if r['population']=='primary']
    description = {}
    for metric in ('aser','ler'):
        equivalent = sum((r['aser_state']=='evaluated' and r['aser_official_equivalent'] is True) if metric=='aser'
                         else r['ler_outcome']=='EQUIVALENT' and r['ler_state']=='evaluated' for r in primary)
        description[metric] = dict(label='Descriptive verified equivalent over total selected primary population; not the official metric',
            numerator=equivalent,denominator=len(primary),value=equivalent/len(primary) if primary else None)
    groups = {}
    for subset in sorted({r['subset'] for r in requirements}):
        rows = [r for r in requirements if r['subset']==subset]
        groups[subset] = dict(selected=len(rows),completed=sum(r['completed'] for r in rows),
            evaluation_states=dict(Counter(r['evaluation_state'] for r in rows)),
            aser_states=dict(Counter(r['aser_outcome'] for r in rows)),
            ler_states=dict(Counter(r['ler_outcome'] or r['ler_state'] for r in rows)))
    return dict(descriptive_verified_primary=description,availability_by_subset=groups,
        per_case=[{k:r[k] for k in ('case_id','subset','population','evaluation_state','aser_state','aser_outcome','ler_state','ler_outcome')} for r in requirements])


def _discrepancies(case,comparison):
    rows = []
    refs = dict(prediction=str(case['directory'].relative_to(case['root']))+'/shapes.ttl',
                gold='evaluation/processed-output/*_processed.jsonl#'+case['id'])
    common = dict(case_id=case['id'],population=case['population'],constraint_id=None,
        constraint_identity_state='undecidable: gold atoms do not carry runtime canonical constraint ids',
        artifact_refs=refs,judgement='structural_observation',semantic_error='undecidable')
    for family,metrics in (comparison.get('families') or {}).items():
        if family=='target_classes':
            continue
        for kind in ('missing','additional'):
            for item in metrics[kind]:
                component = item.get('component')
                category = ('target' if family=='targets' else 'path' if family=='property_paths' else
                    'cardinality' if component in ('minCount','maxCount','qualified') else
                    'datatype' if component=='datatype' else 'logic' if component in ('and','or','not','xone','node') else 'value_or_component')
                rows.append(dict(common,family=family,classification='structural_'+kind,category=category,evidence=item,
                    source='canonical atom set difference',criterion='Gold minus prediction (missing), prediction minus gold (additional); not a semantic verdict'))
    for item in (comparison.get('restrictiveness') or {}).get('non_exact',[]):
        rows.append(dict(common,family='value_constraints',classification='structural_'+item['relation'],
            category='same_component_value_difference',evidence=item,source='atoms.compare.restrictiveness',
            criterion='Single-valued same target/path/component and severity; local approximate relation, not universal implication'))
    return rows


def _persisted_findings(case):
    rows=[]
    for validation in (case['phases'].get('generation') or {}).get('constraint_validations') or []:
        for finding in validation.get('checks') or []:
            if finding.get('status') not in ('FAIL','ERROR'):
                continue
            rows.append(dict(case_id=case['id'],population=case['population'],constraint_id=validation.get('constraint_id'),
                classification='persisted_validation_failure',family='validation',
                category='unauthorized_vocabulary' if finding.get('code')=='unauthorized_iri' else 'structural_validation_finding',
                judgement='structural_observation',semantic_error='undecidable',evidence=finding,
                artifact_refs=dict(artifact_digest=validation.get('artifact_digest'),correction_version=validation.get('correction_version')),
                source='generation.constraint_validations.checks',criterion='Explicit persisted FAIL/ERROR; pertains to the referenced artifact, not an automatic gold error judgment'))
    for finding in (case['details'].get('document_diagnostics') or {}).get('contradictions') or []:
        rows.append(dict(case_id=case['id'],population=case['population'],constraint_id=None,
            constraint_ids=finding.get('constraint_ids'),classification='persisted_document_diagnostic',family='document_diagnostic',
            judgement='structural_observation',semantic_error='undecidable',evidence=finding,
            artifact_refs=(case['result'] or {}).get('shape'),source='result.document_diagnostics',
            criterion='Persisted diagnostic only; does not change validation, approval or functional status'))
    return rows


def build_report(campaign):
    requirements, constraints, agents, discrepancies, atoms, tuples, structural_rows, uncertainty, hitl, component_rows = ([] for _ in range(10))
    calls=[]
    for case in campaign.cases:
        case = dict(case,root=campaign.root)
        result,details,phases = case['result'] or {},case['details'],case['phases']
        completed = case['result'] is not None
        revs,assumptions,review_rows,interactions = review_reporting.case_uncertainty(case)
        uncertainty.extend(review_rows);hitl.extend(interactions)
        duration = result.get('duration_seconds')
        if duration is None:
            duration = _elapsed(case.get('run_trace') or {})
        row = dict(id=case['id'],case_id=case['id'],subset=case['subset'],population=case['population'],modality=case['modality'],
            status=result.get('status'),completed=completed,operational_status=case['operational_status'],
            generated=case['prediction'] is not None,duration_seconds=duration,
            duration_source='result.duration_seconds' if result.get('duration_seconds') is not None else 'trace.run timestamps',
            total_tokens=(result.get('telemetry') or {}).get('total_tokens'),
            model_calls=(result.get('telemetry') or {}).get('model_calls'),
            artifact_valid=details.get('artifact_valid',result.get('artifact_valid')),document_complete=details.get('document_complete',result.get('document_complete')),
            reviews=len(revs) if revs is not None else None,
            review_presentations=len(details['review_presentations']) if details.get('review_presentations') is not None else None,
            assumptions=len(assumptions) if assumptions is not None else None,
            excluded_statements=len(phases['understanding']['excluded_statements']) if 'excluded_statements' in phases.get('understanding',{}) else None,
            document_diagnostics=details.get('document_diagnostics'),
            gold_sha256=_digest(case['gold']),gold_constraints=None, **_official(case['official'],completed))
        request = case.get('request') or {}
        request = request.get('request',request)
        text = request.get('constraint')
        row.update(requirement_chars=len(text) if isinstance(text,str) else None,requirement_sha256=_digest(text),
                   ontology_identity=({'sha256':request['ontology']['sha256']} if isinstance(request.get('ontology'),dict)
                       and request['ontology'].get('sha256') else None))
        requirements.append(row)
        own_constraints=execution.constraint_rows(case,revs,assumptions)
        constraints.extend(own_constraints)
        row['atomic_constraints']=len(own_constraints) if phases.get('understanding',{}).get('constraints') is not None else None
        events=(details.get('execution_trace') or {}).get('events')
        if events is not None:
            counts=Counter(e.get('agent_id') or e.get('agent') or 'unknown' for e in events if e.get('action')!='SYNTHESIZE_FROM_IR')
            agents.extend(dict(case_id=case['id'],population=case['population'],agent=agent,execution_events=count,
                granularity='workflow_event_count',unit='persisted workflow events',source='canonical execution_trace') for agent,count in sorted(counts.items()))
        own_calls=efficiency.call_rows(case);calls.extend(own_calls)
        log_known=details.get('model_call_log') is not None
        row['call_usage']={k:efficiency.known_total(r.get(k) for r in own_calls) for k in efficiency.USAGE}
        if log_known:
            if row['model_calls'] is None:
                row['model_calls']=len(own_calls)
            if row['total_tokens'] is None and row['call_usage']['total_tokens']['value'] is not None:
                row['total_tokens']=row['call_usage']['total_tokens']['value']
                row['usage_source']='canonical logical calls joined to usage by call_seq'
        for constraint in own_constraints:
            own=[r for r in own_calls if r['constraint_id']==constraint['constraint_id']]
            constraint['call_usage']={k:efficiency.known_total(r.get(k) for r in own) for k in efficiency.USAGE}
            constraint['usage_attribution']='Dedicated calls only; shared requirement calls are not apportioned or repeated.'
        agents.extend(dict(r,granularity='logical_call') for r in own_calls)
        observations=components.observations(case)
        observations.extend(dict(case_id=case['id'],population=case['population'],modality=case['modality'],
            agent='HITL',measure=state,value=sum(r['state']==state for r in interactions) if interactions else None,
            state='recorded' if interactions else 'unknown',source='canonical interaction history / trace / pending checkpoint',
            unit='unique interaction identities',constraint_id=None,granularity='component_measure') for state in ('pending','resolved','invalidated'))
        component_rows.extend(observations)
        if case['steps']:
            agents.extend(observations)
        # Empty/incomplete authored diagnostics carry no demonstrated evidence.
        findings=_persisted_findings(case)
        discrepancies.extend(r for r in findings if r['classification']!='persisted_document_diagnostic' or
            r['evidence'].get('status')=='DEMONSTRATED')
        if completed and case['gold'] is not None:
            comparison,views=case_comparison(case['gold'],case['prediction'])
            if views['constraints'] is not None:
                row['gold_constraints']=views['constraints']['global']['gold_count']
            record=dict(id=case['id'],subset=case['subset'],**comparison)
            if case['population']=='primary':
                atoms.append(record)
                tuples.append(evaluate_case(case['id'],case['gold'],case['prediction'],result.get('status')))
                structural_rows.append(dict(case_id=case['id'],subset=case['subset'],views=views,
                    status=comparison['evaluation_status'],coverage=comparison['coverage'],reasons=comparison['reasons'],
                    sparql=sparql(case['gold'],case['prediction'])))
            discrepancies.extend(_discrepancies(case,comparison))
            for family,metrics in (comparison.get('families') or {}).items():
                if family!='target_classes':
                    for field in ('precision','recall','f1'):
                        row[f'gcm_{family}_{field}']=metrics[field]
    coverage=dict(declared=len(requirements),**{s:sum(r['operational_status']==s for r in requirements)
        for s in ('completed','pending','interrupted','cancelled','suspended')})
    populations={p:dict(selected=sum(r['population']==p for r in requirements),
        completed=sum(r['completed'] and r['population']==p for r in requirements),
        translation_statuses=dict(Counter(r['status'] or 'unknown' for r in requirements if r['completed'] and r['population']==p)))
        for p in ('primary','diagnostic')}
    complete=[r for r in requirements if r['completed']]
    durations=[r['duration_seconds'] for r in complete if r['duration_seconds'] is not None]
    known=[r['total_tokens'] for r in complete if r['total_tokens'] is not None]
    wall=_elapsed(campaign.manifest)
    official=campaign.official or {}
    group='mixed_selected' if populations['primary']['selected'] and populations['diagnostic']['selected'] else 'diagnostic' if populations['diagnostic']['selected'] else 'primary'
    identity={k:v for k,v in campaign.manifest.items() if k not in ('outputs','batch_result')}
    requested=(campaign.manifest.get('config') or {}).get('inference')
    identity.update(requested_models=campaign.manifest.get('models',requested),served_models=campaign.manifest.get('served_models'),
        prompt_versions=sorted({r['prompt_version'] for r in calls if r.get('prompt_version')}),
        embeddings=campaign.manifest.get('embeddings'),provider=campaign.manifest.get('provider',(requested or {}).get('backend')))
    identity['populations'] = dict(selected=coverage['declared'],completed=coverage['completed'],
        processed_with_evidence=sum(r['completed'] or bool(c['steps']) or r['operational_status']=='suspended'
            for r,c in zip(requirements,campaign.cases)),pending=coverage['pending'],
        diagnostic=populations['diagnostic']['selected'],
        excluded=(campaign.manifest.get('ids') or {}).get('excluded'),
        criterion='Processed evidence: final result, recorded workflow step, or suspended checkpoint. Unobserved activity is not inferred.')
    state='recorded' if official.get('global') is not None else 'evaluator_failure' if (campaign.evaluator or {}).get('status')=='failed' else 'unknown'
    result=execution.summarize(requirements,constraints,campaign.manifest.get('batch_result'))
    result['operational_states']=coverage
    atom_summary=aggregate_atoms(atoms)
    for section in ('all','complete_only'):
        atom_summary[section]['families'].pop('target_classes',None)
    return public(dict(format=FORMAT,contracts=dict(persistence='text2shacl-run-record/1',report=FORMAT),identity=identity,
        coverage=coverage,populations=populations,
        official=dict(state=state,population=group,values=official.get('global'),by_subset=official.get('by_subset'),
            provenance=official.get('provenance'),
            source='evaluation/metrics/metrics.json',evaluator=campaign.evaluator,
            stored_per_case=[dict(case_id=c['id'],record=c['official']) for c in campaign.cases],**_official_views(requirements)),
        structural=dict(population='primary',gold_available=len(atoms),gold_missing=populations['primary']['completed']-len(atoms),
            atoms=atom_summary,tuples=aggregate_tuples(tuples),dashboard=dashboard(structural_rows),per_requirement=structural_rows),
        execution=result,reviews=review_reporting.summarize(requirements,constraints,uncertainty,hitl,campaign.cases),
        efficiency=dict(wall_clock_seconds=wall,accumulated_requirement_seconds=sum(durations) if durations else None,
            duration_seconds={**describe(durations),'p95':quantile(sorted(durations),.95)},
            measured_duration_cases=len(durations),throughput_cases_per_second=len(complete)/wall if wall else None,
            total_tokens=dict(value=sum(known) if complete and len(known)==len(complete) else None,
                known_sum=sum(known) if known else None,reported_cases=len(known),completed_cases=len(complete)),
            calls=efficiency.summarize_calls(campaign.cases,calls),
            currency_cost=dict(value=None,state='not_applicable',reason='No verified tariff supplied'),
            cost_per_verified_equivalent=dict(value=None,state='not_applicable',reason='No verified tariff supplied'),
            complexity=[{k:r[k] for k in ('case_id','requirement_chars','atomic_constraints','gold_constraints','duration_seconds','total_tokens','gold_sha256')} for r in requirements]),
        components=components.summarize(campaign.cases,component_rows),
        per_requirement=requirements,per_case=complete,per_constraint=constraints,per_agent=agents,
        discrepancies=discrepancies,warnings=campaign.warnings,limitations=NOTES))
