"""Evidence-bearing operational component observations, never agent accuracy."""
from collections import Counter


def observations(case):
    u = case['phases'].get('understanding') or {}
    g = case['phases'].get('generation') or {}
    c = case['phases'].get('composition') or {}
    rows = []
    def add(component, measure, value, source, unit='records', constraint_id=None):
        rows.append(dict(case_id=case['id'],population=case['population'],modality=case['modality'],
            agent=component,measure=measure,value=value,state='unknown' if value is None else 'recorded',
            source=source,unit=unit,constraint_id=constraint_id,granularity='component_measure'))
    def count(component, phase, key):
        add(component,key,len(phase[key]) if isinstance(phase.get(key),(list,dict)) else None,'phase.'+key)
    for key in ('constraints','excluded_statements'):
        count('Decomposer',u,key)
    links = u.get('ontology_linking_results')
    add('Mention Extractor','mentions',sum(len(r.get('mentions',[])) for r in links) if links is not None else None,
        'understanding.ontology_linking_results.mentions','unique mentions in final linking snapshots')
    for field in ('linked','ambiguous','unresolved'):
        add('Linker',field,sum(r.get('outcome')==field for record in links for r in record.get('links',[]) if r.get('status')=='active')
            if links is not None else None,'understanding.ontology_linking_results.links','active links in final snapshot')
    add('Linker','candidate_uris',sum(len(d.get('candidate_uris',[])) for r in links for d in r.get('decisions',[]))
        if links is not None else None,'understanding.ontology_linking_results.decisions','candidate appearances per decision')
    add('Linker','outcomes',dict(Counter(r.get('outcome','unknown') for record in links for r in record.get('links',[])
        if r.get('status')=='active')) if links is not None else None,
        'understanding.ontology_linking_results.links','active link outcome labels as stored')
    for component,key in [('Target Selector','ontology_target_selections'),('Grounder','semantic_groundings'),
                          ('Grounder','semantic_gaps'),('Grounder','semantic_reviews'),('Ontology Context','ontology_contexts')]:
        count(component,u,key)
    groundings=u.get('semantic_groundings')
    add('Grounder','statuses',dict(Counter(r.get('status','unknown') for r in groundings)) if groundings is not None else None,
        'understanding.semantic_groundings','final IR outcome snapshots')
    targets = u.get('ontology_target_selections')
    add('Target Selector','sources',dict(Counter((r.get('selection') or {}).get('source','unknown') for r in targets))
        if targets is not None else None,'understanding.ontology_target_selections.selection.source','selections')
    add('Target Selector','selected',sum((r.get('selection') or {}).get('target') is not None for r in targets)
        if targets is not None else None,'understanding.ontology_target_selections.selection.target','final selected targets')
    contexts = u.get('ontology_contexts')
    for field in ('entities','facts'):
        add('Ontology Context',field,sum(len(r.get(field,[])) for r in contexts) if contexts is not None else None,
            'understanding.ontology_contexts.'+field,'final context snapshot records; not prompt delivery')
    context_calls = [call for step in case['steps'] for call in step.get('context_calls',[])]
    add('Ontology Context','calls',len(context_calls) if any('context_calls' in s for s in case['steps']) else None,
        'trace.step.context_calls','observed service invocations; unrecorded is unknown')
    add('Ontology Context','rounds',u.get('context_rounds'),'understanding.context_rounds','recorded round indices by route')
    add('Ontology Context','delivered_context',None,'not persisted as a separate canonical count','unknown; retrieved snapshot is not prompt delivery')
    for component,key in [('Planner','constraint_plans'),('Core','core_artifacts'),('Compiled SPARQL','sparql_artifacts'),
        ('Direct SPARQL','direct_sparql_synthesis_results'),('Validator','constraint_validations'),
        ('Critic','constraint_critiques'),('Corrector','constraint_corrections')]:
        records = g.get(key)
        if key=='sparql_artifacts' and records is not None:
            records=[r for r in records if r.get('generation_mode')=='COMPILED_SPARQL']
        add(component,key,len(records) if records is not None else None,'generation.'+key)
        add(component,'statuses',dict(Counter(r.get('status','unknown') for r in records)) if records is not None else None,
            'generation.'+key,'final snapshots by recorded status')
    validations = g.get('constraint_validations')
    add('Validator','findings_by_layer',dict(Counter(str(check.get('layer'))+'/'+str(check.get('status'))
        for v in validations for check in v.get('checks',[]))) if validations is not None else None,
        'generation.constraint_validations.checks','recorded checks')
    for component,key in [('Corrector','recovery_attempts'),('Composition','composition_plans')]:
        count(component,g if component=='Corrector' else c,key)
    composition = c.get('document_composition')
    add('Composition','status',composition.get('status') if composition else None,'composition.document_composition','document')
    composer = (composition or {}).get('composer') or {}
    for key in ('attempts','rejections','refused_calls'):
        value = composer.get(key)
        add('Composition',key,len(value) if isinstance(value,list) else value,'composition.document_composition.composer.'+key)
    add('Composition','final_validation_status',(c.get('final_document_validation') or {}).get('status'),
        'composition.final_document_validation','document')
    for key in ('hitl_drafts','draft_decisions'):
        count('HITL',g,key)
    outcomes = g.get('constraint_outcomes')
    for mode,component in [('COMPILED_CORE','Core'),('COMPILED_SPARQL','Compiled SPARQL'),
                           ('SYNTHESIZED_FROM_REQUIREMENT','Direct SPARQL')]:
        own = [r for r in outcomes if r.get('generation_mode')==mode] if outcomes is not None else None
        for field in ('approved','emitted','corrected'):
            add(component,field,sum(r[field] is True for r in own) if own is not None and
                all(isinstance(r.get(field),bool) for r in own) else None,
                'generation.constraint_outcomes.'+field,'canonical constraints in final route')
        add(component,'validated',sum(r.get('status')=='VALID' for r in validations if r.get('generation_mode')==mode)
            if validations is not None else None,'generation.constraint_validations','final validation records in this route')
    critiques = g.get('constraint_critiques')
    add('Critic','cases',sum(len(r.get('case_results',[])) for r in critiques) if critiques is not None else None,
        'generation.constraint_critiques.case_results','recorded critique cases, not gold accuracy')
    add('Corrector','accepted_final_corrections',sum(r.get('corrected') is True and r.get('approved') is True for r in outcomes)
        if outcomes is not None else None,'generation.constraint_outcomes','corrected canonical constraints approved in final selection')
    direct=g.get('direct_sparql_synthesis_results')
    add('Direct SPARQL','failure_reasons',dict(Counter(str(r.get('reason_code') or
        (r.get('reason',{}).get('code') if isinstance(r.get('reason'),dict) else r.get('reason')) or 'unrecorded')
        for r in direct if r.get('status') not in ('GENERATED','ACCEPTED'))) if direct is not None else None,
        'generation.direct_sparql_synthesis_results','recorded final synthesis reasons; not inferred causes')
    for field in ('integrated_constraints','approved_constraints','generated_artifacts','validated_artifacts'):
        add('Composition',field,(c.get('integration_report') or {}).get(field),'composition.integration_report.'+field,
            'canonical constraints / final artifacts as labeled')
    # Event/retry statistics have an explicit different unit from final snapshots.
    log = case['details'].get('model_call_log')
    if log is not None:
        for component in sorted({r.get('component') or 'unknown' for r in log}):
            own = [r for r in log if (r.get('component') or 'unknown')==component]
            add(component,'logical_calls',len(own),'trace/model_calls.jsonl','logical invocations')
            add(component,'format_retries',sum(r.get('call_kind')=='FORMAT_RETRY' for r in own),
                'trace/model_calls.jsonl','logical format retry invocations')
    return rows


def summarize(cases, rows):
    return dict(unit='operational observations, with per-row units and sources; never agent accuracy',
        observed_cases=sum(bool(c['phases'] or c['steps']) for c in cases),
        observations=rows,
        limitations=['Final snapshots count final records; event attempts are separate.',
                      'Absent fields remain unknown. Context retrieved is not context delivered to a model.',
                      'No retired IR SPARQL Synthesizer operational category.'])
