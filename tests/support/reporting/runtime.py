"""Actual runtime with scripted models; no captured/provider/gold model input."""
from pathlib import Path
import shutil
import tempfile


def native_batch(destination,mode='independent',level='full',failed=False,usage=False):
    import tests.integration.batches.test_batch_runs as batch
    try:
        name='report-'+mode+'-'+level+'-'+Path(destination).name
        config=batch.load(name,mode,
            [{'id':'book','constraint':batch.CORE['text']},{'id':'pages','constraint':batch.PAGES['text']}],
            tracing={'mode':{'minimal':'OFF','standard':'SUMMARY','full':'FULL'}[level],
                     'capture_model_io':level=='full'})
        models=batch.models_for((batch.CORE,),'fail' if failed else (batch.PAGES,))
        if usage:
            for model in models.values():
                original=model.invoke
                def invoke(*args,_original=original,**kwargs):
                    reply=_original(*args,**kwargs)
                    reply.usage_metadata={'input_tokens':10,'output_tokens':5,'total_tokens':15,
                                          'output_token_details':{'reasoning':2}}
                    reply.response_metadata={**reply.response_metadata,'provider':{
                        'attempts':2,'retries':1,'retry_statuses':[429],'retry_wait_seconds':0.25,
                        'cooldown_wait_seconds':0,'limiter':{'wait_seconds':0.5}}}
                    return reply
                model.invoke=invoke
        outcome=batch.execute_run(config,models=models,cwd=batch.TMP)
        shutil.copytree(outcome.run_directory,destination)
        return Path(destination)
    finally:
        shutil.rmtree(batch.TMP,ignore_errors=True)


def suspended_batch(destination,resume_one=False,level='minimal'):
    import tests.integration.batches.test_batch_suspension as s
    try:
        with tempfile.TemporaryDirectory() as temp:
            config=s.config(temp,'report-hitl',tracing={'minimal':'OFF','standard':'SUMMARY','full':'FULL'}[level])
            outcome=s.execute_batch(config,models=s.models(2),cwd=temp)
            if resume_one:
                items=s.batch_items(outcome.run_directory)
                s.resume_batch_item(outcome.run_directory,'i1',s.t.answer(items[0]['interaction_id']),models=s.models())
            # Minimal continuity/history remains authoritative privately. The public OFF
            # contract intentionally contains only functional output and a pending question.
            from text2shacl.runtime.persistence.state_store import resolve_run
            source = resolve_run(outcome.run_directory).state_dir if level == 'minimal' else outcome.run_directory
            shutil.copytree(source,destination)
    finally:
        # Imported test kits allocate scratch roots even when their main() does
        # not run. They belong to this subprocess and must be cleaned as well.
        for module in (s.t,s.routing,s.routing.batches):
            shutil.rmtree(module.TMP,ignore_errors=True)
    return Path(destination)


def stopped_batch(destination,mode='independent',node='batch_item',reason='cancel'):
    """A real batch of two items stopped by its control the first time ``node`` is reached (``reason``: cancel or
    manual_pause); before the first item (``batch_item``) neither item has files of its own."""
    import tests.integration.batches.test_batch_runs as batch
    from tests.integration.batches.test_batch_control import StopAt
    try:
        config=batch.load('report-stopped-'+mode+'-'+node+'-'+reason,mode,
            [{'id':'book','constraint':batch.CORE['text']},{'id':'pages','constraint':batch.PAGES['text']}])
        outcome=batch.execute_run(config,models=batch.models_for((batch.CORE,),(batch.PAGES,)),cwd=batch.TMP,
                                  control=StopAt(node,reason=reason))
        shutil.copytree(outcome.run_directory,destination)
        return Path(destination)
    finally:
        shutil.rmtree(batch.TMP,ignore_errors=True)
