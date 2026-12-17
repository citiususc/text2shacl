"""Expressibility exclusions and deterministic phrase coverage."""
import json
from langchain_core.messages import AIMessage
from text2shacl.workflows.base import GenerationRequest
from text2shacl.understanding.requirement_decomposer import RequirementDecomposerAgent
CHECKS=[]
def check(name,cond):
    CHECKS.append(bool(cond));print(('PASS' if cond else 'FAIL')+': '+name)
class Model:
    def __init__(self,*replies): self.replies=list(replies);self.calls=[]
    def invoke(self,messages):
        self.calls.append(messages);reply=self.replies.pop(0)
        if isinstance(reply,Exception): raise reply
        return AIMessage(content=json.dumps(reply))
def run(text,*replies):
    model=Model(*replies)
    return RequirementDecomposerAgent(model)({'request':GenerationRequest(text,'')}),model
def main():
    exclusion={'constraints':[],'excluded_statements':[{'text':'Hello world.','reason':'NO_CONSTRAINT'}]}
    result,model=run('Hello world.',exclusion)
    check('exclusion-only valid',not result.get('decomposition_error') and result['constraints']==[] and result.get('excluded_statements')==exclusion['excluded_statements'])
    bad={**exclusion,'excluded_statements':[{'text':'not in input','reason':'NO_CONSTRAINT'}]}
    result,_=run('Hello world.',bad,bad)
    check('exclusion must be substring',bool(result.get('decomposition_error')))
    bad={**exclusion,'excluded_statements':[{'text':'Hello world.','reason':'UNKNOWN'}]}
    result,_=run('Hello world.',bad,bad)
    check('closed exclusion reasons',bool(result.get('decomposition_error')))
    initial={'constraints':[{'text':'People need names.','logical_operator':None,'source_text':'People need names.'}]}
    result,model=run('People need names.',initial)
    check('source text preserved',result['constraints'][0].get('source_text')=='People need names.')
    check('covered scripted reply no extra call',len(model.calls)==1 and result.get('unresolved_candidates')==[])
    result,model=run('People need names. Buildings need addresses.',initial,RuntimeError('offline'))
    check('uncovered never fabricated',len(result['constraints'])==1)
    check('uncovered candidate recorded',result.get('unresolved_candidates')==[{'text':'Buildings need addresses.','kind':'UNRESOLVED_VALIDATION_CANDIDATE'}])
    check('classification exactly once',len(model.calls)==2)
    classified={'constraints':[{'text':'Buildings need addresses.','logical_operator':None}],'excluded_statements':[]}
    result,model=run('People need names. Buildings need addresses.',initial,classified)
    check('classified constraint added in order',[c['constraint_id'] for c in result['constraints']]==['C1','C2'] and not result.get('unresolved_candidates'))
    classified={'constraints':[],'excluded_statements':[{'text':'Greetings everyone.','reason':'NO_CONSTRAINT'}]}
    result,model=run('People need names. Greetings everyone.',initial,classified)
    check('classified exclusion added',result.get('excluded_statements')==classified['excluded_statements'] and not result.get('unresolved_candidates'))
    result,model=run('People need names. Buildings need addresses.',initial,{'constraints':[]})
    check('unusable classification no retry',len(model.calls)==2 and len(result.get('unresolved_candidates',[]))==1)
    result,model=run('Buildings need addresses. People need names.',initial,
        {'constraints':[{'text':'Buildings need addresses.','logical_operator':None}]})
    check('classified earlier sentence keeps source order', [c['text'] for c in result['constraints']]==['Buildings need addresses.','People need names.'])
    assert all(CHECKS)
    print(f'{len(CHECKS)} checks, all passed')
if __name__=='__main__':main()
