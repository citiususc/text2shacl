"""A–H and exports against actual offline runtime with scripted models."""
from tests.support.paths import ROOT as TEST_ROOT
from pathlib import Path
import tempfile
import os
import shutil
import json
import csv
from contextlib import redirect_stdout
from io import StringIO

ROOT=TEST_ROOT


def main():
    from tests.support.reporting.runtime import native_batch,stopped_batch,suspended_batch
    from evaluation.reporting.loader import load_campaign,snapshot
    from evaluation.reporting.aggregate import build_report
    from evaluation.reporting.compare import compare_reports
    from evaluation.report import main as cli,FILES
    checks=0
    def check(value,label):
        nonlocal checks
        assert value,label
        checks+=1
        print('ok '+label)
    def dump(path,value):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value)+'\n')
    with tempfile.TemporaryDirectory() as temp:
        temp=Path(temp)
        full=native_batch(temp/'independent',usage=True)
        campaign=load_campaign(full);report=build_report(campaign)
        check(report['coverage']['declared']==2 and report['coverage']['completed']==2,'A native independent cohort')
        check(report['identity']['modality']=='independent','E native modality')
        check(len(report['per_constraint'])==2 and all(r['constraint_id']=='C1' for r in report['per_constraint']),'E IDs scoped by item')
        check(all(report['execution']['stages'][s]['value']==2 for s in ('extracted','implemented','validated','approved','integrated')),'E final selected stages exactly two')
        check(report['execution']['stages']['without_artifact']['value']==0,'E measured no-artifact zero')
        check(report['execution']['valid_results']['value']==2 and report['execution']['complete_results']['value']==2,'E real valid complete output')
        calls=report['efficiency']['calls']
        check(calls['logical_calls']==14,'G actual runtime logical call census')
        check(calls['physical_calls']['value']==28 and calls['provider_retries']['value']==14,'G fake provider metadata physical attempts')
        check(calls['total_tokens']['value']==210 and calls['reasoning_tokens']['value']==28,'G real trace usage joined once')
        check(calls['retried_429']['value']==14 and calls['limiter_wait_seconds']['value']==7,'G waits and retry statuses')
        check(report['efficiency']['wall_clock_seconds']>0 and report['efficiency']['accumulated_requirement_seconds']>0,'G wall versus accumulated requirement times')
        check(report['identity']['served_models'] is None,'A do not infer served model')
        obs=report['components']['observations']
        check(sum(r['value'] for r in obs if r['agent']=='Mention Extractor' and r['measure']=='mentions')==4,'H mentions from final snapshots')
        check(sum(r['value'] for r in obs if r['agent']=='Linker' and r['measure']=='linked')==4,'H active links')
        check(all(r['state']=='recorded' for r in obs if r['measure']=='constraint_plans'),'H planner observations with coverage')
        check(not any(r['agent']=='IR SPARQL Synthesizer' for r in report['per_agent']),'H retired route absent')
        # Gold and authored evaluator outputs are attached AFTER runtime generation.
        rows=[];official=[]
        for case in campaign.cases:
            rows.append(dict(id=case['id'],reference_shacl=case['prediction']))
            official.append(dict(id=case['id'],parsing_valid=True,spec_valid=True,vocab_valid=True,emr=True,pms_f1=1,
                aser_official={'status':'success','equivalent':True},ler={'outcome':'UNDETERMINED','reason':'unsupported_component'}))
        gp=full/'evaluation/processed-output/fixture_processed.jsonl';gp.parent.mkdir(parents=True)
        gp.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        mp=full/'evaluation/metrics/per_record.jsonl';mp.parent.mkdir(parents=True)
        mp.write_text(''.join(json.dumps(r)+'\n' for r in official))
        stored={'N':2,'RDF_VR':{'canonical':{'numerator':2,'denominator':2,'value':1}},
            'ASER':{'canonical':{'numerator':2,'denominator':2,'value':1}},
            'LER':{'canonical':{'numerator':0,'denominator':0,'value':None}}}
        dump(full/'evaluation/metrics/metrics.json',{'global':stored,'by_subset':{}})
        dump(full/'evaluation/evaluation_manifest.json',{'status':'completed','evaluator_version':'fixture/1'})
        before=snapshot(full)
        report=build_report(load_campaign(full))
        check(report['official']['values']==stored,'B exact persisted official object')
        check(report['structural']['dashboard']['constraints']['global']['micro']['f1']==1,'C runtime gold identity')
        check(report['discrepancies']==[],'D no invented discrepancies on identical shape')
        for level in ('minimal','standard'):
            p=native_batch(temp/level,level=level)
            r=build_report(load_campaign(p))
            check(r['coverage']['completed']==2,'A persistence '+level)
            check(r['efficiency']['calls']['total_tokens']['value'] is None,'G missing usage '+level)
            check(r['structural']['gold_missing']==2,'C missing gold '+level)
        failed=native_batch(temp/'failed',failed=True)
        r=build_report(load_campaign(failed))
        check(r['execution']['translation_statuses'].get('FAILED')==1,'E real failed runtime result')
        check(r['execution']['generated_results']==1,'E failed is not generated empty shape')
        combined=native_batch(temp/'combined',mode='combined')
        rc=build_report(load_campaign(combined))
        check(rc['coverage']['declared']==2 and len(rc['per_constraint'])==2,'E combined document not an extra requirement')
        check(rc['execution']['batch_document']['status']=='READY','E combined document result separate')
        suspended=suspended_batch(temp/'suspended')
        rs=build_report(load_campaign(suspended))
        check(rs['coverage']['suspended']==2 and rs['coverage']['completed']==0,'E real Minimal suspended items')
        check(rs['reviews']['hitl_states'].get('pending')==2,'F Minimal durable pending HITL')
        resumed=suspended_batch(temp/'resumed',resume_one=True)
        rr=build_report(load_campaign(resumed))
        check(rr['coverage']['suspended']==1 and rr['coverage']['completed']==1,'E partial resumed batch')
        check(rr['reviews']['hitl_states'].get('resolved')==1 and rr['reviews']['hitl_states'].get('pending')==1,'F Minimal HITL resolved versus pending')
        # An item's operational state is what the runtime recorded for it. Items a stop
        # reached before they had files of their own are what their parent says (cancelled, not pending).
        states={'CANCELLED':'cancelled','INTERRUPTED':'interrupted','SUSPENDED':'suspended','PENDING':'pending'}
        for mode,node,reason,expected in [('independent','batch_item','cancel',{'cancelled':2}),
                                          ('combined','batch_item','cancel',{'cancelled':2}),
                                          ('independent','ground','cancel',{'cancelled':2}),
                                          ('independent','ground','manual_pause',{'interrupted':1,'pending':1}),
                                          ('combined','ground','manual_pause',{'interrupted':1,'pending':1})]:
            stopped=stopped_batch(temp/('stopped-'+mode+'-'+node+'-'+reason),mode,node,reason)
            parent=json.loads((stopped/'result.json').read_text())
            stopped_report=build_report(load_campaign(stopped))
            recorded=[states[i['status']] for i in parent['items']]
            reported=[r['operational_status'] for r in stopped_report['per_requirement']]
            coverage={k:v for k,v in stopped_report['coverage'].items() if k!='declared' and v}
            check(reported==recorded and coverage==expected,
                  f'E {mode} stopped at {node} ({reason}): each item as its parent records it '
                  f'({recorded}, {reported}, {coverage})')
        # A controlled interrupted final-write boundary on a real persisted run.
        partial=temp/'partial';shutil.copytree(full,partial)
        request=json.loads((partial/'details/request.json').read_text())
        item=partial/'items'/request['items'][1]['safe_id'];(item/'result.json').unlink()
        dump(item/'interruption.json',{'status':'interrupted'})
        request['items'].append(dict(id='unstarted',safe_id='unstarted'))
        dump(partial/'details/request.json',request)
        parent=json.loads((partial/'result.json').read_text())
        parent['items'].append(dict(id='unstarted',safe_id='unstarted',status='PENDING'))
        parent['terminal']=False
        dump(partial/'result.json',parent)
        # Publish one consistent synthetic snapshot after altering its cohort.
        import hashlib
        manifest=json.loads((partial/'details/manifest.json').read_text())
        for entry in manifest['files']:
            data=(partial/entry['path']).read_bytes()
            entry.update(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        dump(partial/'details/manifest.json',manifest)
        rp=build_report(load_campaign(partial))
        check(rp['coverage']['completed']==1 and rp['coverage']['interrupted']==1 and rp['coverage']['pending']==1,'A E interrupted boundary and unstarted item')
        comparison=compare_reports(rp,report,reps=25)
        check(comparison['cohorts']['only_current']==['unstarted'] and comparison['paired_completed']==1,'Compare differing runtime cohorts intersection')
        check(comparison['current_completion']['partial'] and not comparison['baseline_completion']['partial'],'Compare partial versus complete explicit')
        for mode,args in [('single',['--input',str(full)]),('comparison',['--compare',str(full),str(partial)])]:
            out=temp/('report-'+mode)
            with redirect_stdout(StringIO()):
                check(cli([*args,'--output-dir',str(out)])==0,'CLI '+mode)
            check({p.name for p in out.iterdir()}==FILES,'Seven outputs '+mode)
            summary=json.loads((out/'summary.json').read_text())
            reports=summary.get('campaigns') or [summary]
            for key in ('per_requirement','per_constraint','per_agent','discrepancies'):
                with (out/(key+'.csv')).open(newline='') as f:actual=list(csv.DictReader(f))
                expected=[dict(campaign_index=i,**row) for i,r in enumerate(reports) for row in r[key]]
                check(len(actual)==len(expected),'CSV canonical row count '+mode+' '+key)
                for a,b in zip(actual,expected):
                    for field,value in b.items():
                        if isinstance(value,(dict,list)):
                            assert json.loads(a[field])==value,(key,field)
                        else:
                            assert a[field]==('' if value is None else str(value)),(key,field)
                check(True,'CSV every cell parity '+mode+' '+key)
            html=(out/'report.html').read_text()
            check('<svg ' in html and '<table>' in html and all(f'{letter}.' in html for letter in 'ABCDEFGH'),'HTML blocks and charts '+mode)
        check(snapshot(full)==before,'persisted inputs immutable')
        if os.environ.get('CX8_EXAMPLE_ROOT'):
            target=Path(os.environ['CX8_EXAMPLE_ROOT']);target.mkdir(parents=True,exist_ok=True)
            for name in ('independent','partial','combined','suspended','resumed'):
                shutil.copytree(temp/name,target/name)
    print(f'{checks} checks, all passed')


if __name__=='__main__':
    main()
