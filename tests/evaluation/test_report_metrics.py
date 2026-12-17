"""Exact report-only oracles: structure, absence, accounting and identity."""
from tests.support.paths import ROOT as TEST_ROOT
from pathlib import Path
import tempfile
from copy import deepcopy

ROOT=TEST_ROOT


def main():
    from evaluation.metrics.structural.reporting import case_comparison,dashboard,sparql
    from evaluation.metrics.efficiency import call_rows,summarize_calls
    from evaluation.reporting.aggregate import build_report
    from evaluation.reporting.loader import load_campaign
    from evaluation.reporting.compare import compare_reports
    from evaluation.reporting.render import render
    from tests.support.reporting_campaign import campaign,SHAPE
    checks=0
    def check(value,label):
        nonlocal checks
        assert value,label
        checks+=1
        print('ok '+label)
    different=SHAPE.replace('sh:minCount 1','sh:minCount 2; sh:maxCount 3')
    comparison,views=case_comparison(SHAPE,different)
    v=views['constraints']['global']
    check((v['tp'],v['fp'],v['fn'])==(0,2,1),'C exact TP FP FN')
    d=dashboard([dict(subset='one',views=views)])
    check(d['constraints']['global']['micro']['f1']==0,'C measured zero stays zero')
    check(d['constraints']['by_type']['MinCountConstraintComponent']['macro']['precision']==0,'C macro precision support')
    check(dashboard([])['targets']['global']['micro']['tp'] is None,'C no evaluated gold is unknown')
    # review (2026-12-09), mutations that survived: a vacuous case (no gold, no prediction) has undefined
    # P/R/F1; the macro average excludes it (never a zero) and the pool counts it as an empty-denominator case.
    from evaluation.metrics.structural.atoms.compare import scores
    rows=[dict(subset='s',views={f:{'global':scores(1,0,1),'by_type':{}} for f in ('targets','paths','constraints')}),
          dict(subset='s',views={f:{'global':scores(0,0,0),'by_type':{}} for f in ('targets','paths','constraints')})]
    pooled=dashboard(rows)['constraints']['global']
    check(pooled['macro']['recall']==0.5 and pooled['macro']['recall_support']==1,
          'C macro excludes an undefined (vacuous) case instead of counting it as zero')
    check(pooled['empty_denominator_cases']==1 and pooled['support_cases']==2,
          'C the vacuous case is counted as an empty-denominator case')
    targets='@prefix sh:<http://www.w3.org/ns/shacl#>. <urn:s> sh:targetClass <urn:A>; sh:targetNode <urn:n>; sh:targetSubjectsOf <urn:p>; sh:targetObjectsOf <urn:q>; sh:property [sh:path [sh:inversePath <urn:p>];sh:minCount 1].'
    _,views=case_comparison(targets,targets)
    check(set(views['targets']['by_type'])=={'class','node','subjectsOf','objectsOf'},'C all explicit target types')
    check(views['paths']['by_type']['inversePath']['tp']==4,'C inverse paths scoped by target')
    _,views=case_comparison(SHAPE.replace('sh:path <urn:p>','sh:path (<urn:p> <urn:q>)'),SHAPE.replace('sh:path <urn:p>','sh:path (<urn:p> <urn:q>)'))
    check(views['paths']['by_type']['sequence']['tp']==1,'C sequence path type')
    qualified=SHAPE.replace('sh:minCount 1','sh:qualifiedValueShape [sh:datatype <http://www.w3.org/2001/XMLSchema#string>];sh:qualifiedMinCount 1;sh:qualifiedMaxCount 2;sh:qualifiedValueShapesDisjoint true')
    unsupported,views=case_comparison(qualified,qualified)
    check(unsupported['evaluation_status']=='partial' and any(r['category']=='UNSUPPORTED_IDENTITY' for r in unsupported['reasons']),
          'C disjoint qualified identity explicitly unsupported')
    qualified=qualified.replace(';sh:qualifiedValueShapesDisjoint true','')
    _,views=case_comparison(qualified,qualified)
    check(set(views['constraints']['by_type'])=={'QualifiedMinCountConstraintComponent','QualifiedMaxCountConstraintComponent'},'C qualified components group shared parameters')
    pattern=SHAPE.replace('sh:minCount 1','sh:pattern "a";sh:flags "i"')
    _,views=case_comparison(pattern,pattern)
    check(views['constraints']['global']['tp']==1 and list(views['constraints']['by_type'])==['PatternConstraintComponent'],'C pattern flags not a duplicate metric')
    query='@prefix sh:<http://www.w3.org/ns/shacl#>. <urn:s> sh:targetClass <urn:A>; sh:sparql [sh:select "SELECT $this WHERE { $this ?p ?o }"] .'
    s=sparql(query,query)
    check(s['syntactic_exact']['f1']==1 and s['semantic_equivalence']=='undecidable','C SPARQL syntax does not imply semantics')
    check(sparql(query,None)['state']=='unknown','C missing SPARQL prediction state')
    base=dict(id='x',population='primary',modality='single',details={'model_call_log':[
        dict(seq=1,component='requirement_decomposer',constraint_id=None,finish='COMPLETE',call_kind='INITIAL'),
        dict(seq=2,component='semantic_grounder',constraint_id='C1',finish='LENGTH',call_kind='FORMAT_RETRY')]},
        phases={'generation':{'constraint_plans':[dict(constraint_id='C1',plan={'selection':'CORE'})]}},
        call_metadata=[dict(call_seq=1,usage={'input_tokens':8,'output_tokens':2,'total_tokens':10,'reasoning_tokens':1},
            provider={'attempts':2,'retries':1,'retry_statuses':[429],'retry_wait_seconds':3,'cooldown_wait_seconds':0,'limiter':{'wait_seconds':4}})])
    rows=call_rows(base);e=summarize_calls([base],rows)
    check(len(rows)==2 and e['logical_calls']==2,'G logical calls counted once')
    check(rows[0]['attribution']=='shared_requirement' and rows[0]['constraint_id'] is None,'G common prompt stays shared')
    check(rows[1]['route']=='CORE' and rows[1]['phase']=='understanding','G route and phase attribution')
    check(e['physical_calls']['value'] is None and e['physical_calls']['known_sum']==2,'G incomplete physical accounting disclosed')
    check(e['total_tokens']['known_sum']==10 and e['total_tokens']['reported']==1,'G no prompt token duplication')
    check(e['retried_429']['known_sum']==1 and rows[0]['limiter_wait_seconds']==4,'G 429 and limiter metadata')
    check(e['truncations']['value']==1 and rows[0]['reasoning_tokens']==1,'G truncation and reasoning observed')
    missing=deepcopy(base);missing['details']={}
    check(summarize_calls([missing],[])['logical_calls'] is None,'G missing log not measured zero')
    empty=deepcopy(base);empty['details']={'model_call_log':[]}
    check(summarize_calls([empty],[])['logical_calls']==0,'G empty persisted call log is measured zero')
    duplicate=deepcopy(base);duplicate['details']['model_call_log']*=2
    try:call_rows(duplicate)
    except ValueError:check(True,'G duplicate logical identities refused')
    else:check(False,'G duplicate logical identities refused')
    with tempfile.TemporaryDirectory() as temp:
        source=campaign(Path(temp)/'base')
        c=load_campaign(source)
        c.cases[0]['prediction']=different
        report=build_report(c)
        check(any(r['classification']=='structural_stronger' for r in report['discrepancies']),'D stronger bound evidence')
        check(all(r['semantic_error']=='undecidable' and r['artifact_refs'] and r['criterion'] for r in report['discrepancies']),'D evidence refs criterion and semantic uncertainty')
        check(all(r['constraint_id'] is None for r in report['discrepancies']),'D no invented atom-to-runtime alignment')
        check(report['official']['descriptive_verified_primary']['aser']['value']==1/5,'B descriptive primary denominator')
        check(report['official']['values']['ASER']['canonical']['value']==1,'B official ASER unchanged')
        check(report['official']['availability_by_subset']['a']['ler_states']['UNDETERMINED']==1,'B per ontology indeterminate coverage')
        check(report['efficiency']['currency_cost']['value'] is None,'G no invented currency')
        check(report['reviews']['per_requirement']['total']==1,'F unique review identity retained')
        check(report['reviews']['by_reason_code']['BEST_EFFORT']==1,'F reason breakdown')
        check(report['reviews']['per_constraint']['total']==1,'F per canonical constraint distribution')
        check(report['reviews']['hitl_states']['pending']==1,'F registered review separate from HITL')
        from evaluation.metrics.review_reporting import case_uncertainty
        closed=deepcopy(c.cases[0])
        closed['details']['interaction_history']=[dict(interaction_id='HI:closed',constraint_id='C1',status='ANSWERED')]
        closed['interactions']=[dict(interaction_id='HI:closed',event='interaction_requested')]
        check(case_uncertainty(closed)[3][0]['state']=='resolved','F final answered history cannot be reopened by older trace')
        check(report['execution']['stages']['implemented']['value'] is None,'E absent final artifact data is unknown')
        validation=deepcopy(c.cases[0])
        validation['phases']['generation']={'constraint_validations':[dict(constraint_id='C1',artifact_digest='artifact-1',
            checks=[dict(layer='IRI_SAFETY',code='unauthorized_iri',status='FAIL')])]}
        from evaluation.reporting.aggregate import _persisted_findings
        finding=_persisted_findings(validation)[0]
        check(finding['constraint_id']=='C1' and finding['category']=='unauthorized_vocabulary' and finding['artifact_refs']['artifact_digest']=='artifact-1',
            'D canonical validator finding identity and provenance')
        real=deepcopy(c.cases[0])
        real['details']['contributions'][0].update(included=True,selected_version={'validation_status':'INVALID'},selection={'artifact_digest':'selected'})
        real['phases']['generation']={'artifact_versions':[{'constraint_id':'C1','version':1,'validation_status':'VALID'},
            {'constraint_id':'C1','version':2,'validation_status':'INVALID'}]}
        from evaluation.metrics.execution import constraint_rows
        cr=constraint_rows(real,[],[])
        check(len(cr)==1 and cr[0]['validated'] is False,'E retries versions do not inflate or approve stale artifact')
        identity=compare_reports(report,report,reps=25)
        check(identity['cohorts']['intersection_size']==5 and identity['paired_completed']==2,'Compare declared and completed intersections')
        check(all(r['mean_delta'] in (None,0) for r in identity['summary']),'Compare identity absolute delta')
        zero=next(r for r in identity['summary'] if r['metric']=='ler_outcome')
        check(zero['relative_delta'] is None,'Compare no division by zero or missing base')
        changed=deepcopy(report);changed['per_requirement'][0]['gold_sha256']='different'
        changed['per_requirement'][0]['ontology_identity']={'sha256':'different'}
        compared=compare_reports(changed,report,reps=25)
        check(compared['compatibility']['gold_sha256']['mismatched']==['a-1'],'Compare gold identity mismatch explicit')
        check(compared['compatibility']['ontology_identity']['unknown'],'Compare unknown ontology identity explicit')
        changed['official']['evaluator']={'evaluator_version':'other/2'}
        changed['identity']['config']={'normalized':{'temperature':1}}
        compared=compare_reports(changed,report,reps=25)
        check(compared['compatibility']['evaluator']['identical'] is False,'Compare evaluator version provenance')
        check(compared['compatibility']['relevant_parameters']['identical'] is False,'Compare effective parameter mismatch')
        check(not compared['verified_case_identity_completed'],'Compare unknown identities are not verified matches')
        html=render(report)
        check('<table>' in html and '<svg ' in html and '<pre>' not in html,'HTML tables and inline SVG')
        check('<script>fixture</script>' not in html and '&lt;script&gt;fixture&lt;/script&gt;' in html,'HTML untrusted text escaped')
        check('PRIVATE-SENTINEL' not in html and 'PRIVATE-ENDPOINT' not in html,'A secret configuration redacted')
        check(all(title+'.' in html for title in 'ABCDEFGH'),'HTML all blocks')
        from evaluation.reporting.security import public
        check(public({'error':'https://user:password@private.test/v1?token=hidden'})['error']=='[redacted connection]','A private URL redaction inside errors')
        # An obsolete recorder file is not a canonical source after the final
        # result omits it from records (e.g. a later lower-level persistence).
        trace=source/'cases/a-1/trace'
        (trace/'events.jsonl').write_text('{"record":"step","step_id":"stale","context_calls":[{}]}\n')
        (trace/'model_io.jsonl').write_text('{invalid stale raw IO}\n')
        normalized=load_campaign(source)
        check(normalized.cases[0]['steps']==[],'Loader ignores stale trace outside final record index')
        check(normalized.cases[0]['call_metadata']==[],'Loader does not parse unreferenced raw model IO')
    print(f'{checks} checks, all passed')


if __name__=='__main__':
    main()
