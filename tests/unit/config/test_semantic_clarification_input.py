"""Upfront clarifications use the normal request/configuration preflight."""
import json, tempfile
from pathlib import Path
from text2shacl.workflows.base import GenerationRequest, SemanticClarificationInput, InvalidRequest
from text2shacl.config.loader import parse_run_config
from text2shacl.config.request import build_generation_request, build_item_request
from text2shacl.config.resolved import resolved_config
from text2shacl.workflows.full.workflow import FullWorkflow
CHECKS=[]
ONTOLOGY='@prefix ex: <https://example.org/> . @prefix owl: <http://www.w3.org/2002/07/owl#> . ex:Person a owl:Class . ex:p a owl:ObjectProperty .'
def check(name,cond):
    CHECKS.append(bool(cond)); print(('PASS' if cond else 'FAIL')+': '+name)
def refused(fn,*a,**kw):
    try: fn(*a,**kw)
    except (ValueError,TypeError): return True
    return False
def term(iri='ex:p',role='property'):
    return {'kind':'TERM','selector':{'mention_text':'parent'},'answer':{'iri':iri,'role':role}}
def config(items):
    return parse_run_config({'inference':{'backend':'databricks','model':'scripted'},'input':{'constraint':'A person needs a parent.','ontology':ONTOLOGY,'semantic_clarifications':items}},base_dir='.')
def main():
    clarification=SemanticClarificationInput(**term())
    request=GenerationRequest('A person needs a parent.',ONTOLOGY, semantic_clarifications=[clarification])
    check('request keeps tuple',request.semantic_clarifications==(clarification,))
    check('closed upfront kinds',refused(SemanticClarificationInput,kind='INTERPRETATION',selector={'phrase':'parent'},answer={}))
    check('closed answer',refused(SemanticClarificationInput,**{**term(),'answer':{'iri':'ex:p','role':'property','confidence':1}}))
    check('closed selector',refused(SemanticClarificationInput,**{**term(),'selector':{'other':'parent'}}))
    check('conflicting request refused',refused(GenerationRequest,'x',ONTOLOGY,semantic_clarifications=[clarification,SemanticClarificationInput(**term('ex:other'))]))
    cfg=config([term()]); built=build_generation_request(cfg)
    check('loader and request building',built.semantic_clarifications==(clarification,))
    check('resolved configuration records inputs',resolved_config(cfg)['input']['semantic_clarifications'][0]['kind']=='TERM')
    check('conflicting configuration refused',refused(config,[term(),term('ex:other')]))
    system=FullWorkflow(models={})
    check('valid QName preflight',system.preflight(built) is None)
    try:
        system.preflight(GenerationRequest('x',ONTOLOGY,semantic_clarifications=[SemanticClarificationInput(**term('ex:p','class'))]))
        bad=False
    except InvalidRequest as exc:
        bad=exc.field=='input.semantic_clarifications'
    check('role mismatch is InvalidRequest',bad)
    check('unknown term refused in preflight',refused(system.preflight,GenerationRequest('x',ONTOLOGY,semantic_clarifications=[SemanticClarificationInput(**term('ex:unknown'))])))
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'items.jsonl'; path.write_text(json.dumps({'id':'a','constraint':'x','semantic_clarifications':[term('ex:Person','class')]})+'\n'+json.dumps({'id':'b','constraint':'x'})+'\n')
        cfg=parse_run_config({'inference':{'backend':'databricks','model':'scripted'},'input':{'batch':True,'batch_mode':'independent','constraints_file':str(path),'ontology':ONTOLOGY,'semantic_clarifications':[term()]}},base_dir=tmp)
        a,b=cfg.input.items
        check('batch item overrides',build_item_request(cfg,a).semantic_clarifications[0].answer['iri']=='ex:Person')
        check('batch item inherits',build_item_request(cfg,b).semantic_clarifications==(clarification,))
    assert all(CHECKS)
    print(f'{len(CHECKS)} checks, all passed')
if __name__=='__main__':main()
