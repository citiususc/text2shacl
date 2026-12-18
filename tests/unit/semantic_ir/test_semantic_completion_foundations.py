"""Pure semantic completion invariants; no inference services."""
from rdflib import Graph, Namespace, RDF, OWL, Literal, BNode, URIRef
from text2shacl.understanding.grounding import semantic_completion as sc

CHECKS = []
def check(name, cond):
    CHECKS.append((name, bool(cond)))
    print(('PASS' if cond else 'FAIL') + ': ' + name)

def refused(fn, *args, **kw):
    try:
        fn(*args, **kw)
    except (ValueError, TypeError):
        return True
    return False

def main():
    ex, sh = Namespace('https://example.org/'), Namespace('http://www.w3.org/ns/shacl#')
    gap = dict(gap_id=sc.gap_id('C1', 'MISSING_TERM', mention_id='M1'), constraint_id='C1',
               kind='MISSING_TERM', mention_id='M1', phrase=None, role='property', nominated=[],
               parameter=None, proposed_value=None, alternatives=[], detail=None)
    check('valid exact gap', sc.validate_semantic_gap(gap) == gap)
    check('extra gap key refused', refused(sc.validate_semantic_gap, {**gap, 'confidence': 0.9}))
    check('identity must be code identity', refused(sc.validate_semantic_gap, {**gap, 'gap_id': 'free text'}))
    check('bounded detail', refused(sc.validate_semantic_gap, {**gap, 'detail': 'a' * 1001}))
    check('fingerprint excludes prose', sc.gap_fingerprint(gap) == sc.gap_fingerprint({**gap, 'detail': 'different'}))
    check('fixed bounds', sc.MAX_COMPLETION_ROUNDS == sc.MAX_INTERACTIONS_PER_CONSTRAINT == 3)
    assumption = dict(assumption_id=sc.assumption_id('C1', 1), constraint_id='C1', gap_id=gap['gap_id'],
                      kind='TERM', decision={'term': {'iri': str(ex.p), 'role': 'property', 'mention_id': 'M1'}},
                      source='AUTOMATIC_FALLBACK', basis={'origin': 'BEST_EFFORT_TERM', 'detail': 'first catalog property'})
    check('exact assumption', sc.validate_semantic_assumption(assumption) == assumption)
    check('assumption confidence refused', refused(sc.validate_semantic_assumption, {**assumption, 'confidence': 1}))
    clarification = dict(clarification_id=sc.clarification_id(1), origin='REQUEST', constraint_id=None,
                         kind='DIRECTION', selector={'phrase': 'parent'}, answer={'direction': 'inverse'})
    check('exact clarification', sc.validate_semantic_clarification(clarification) == clarification)
    check('closed clarification selector', refused(sc.validate_semantic_clarification,
          {**clarification, 'selector': {'phrase': 'parent', 'anything': 'else'}}))
    graph = Graph()
    graph.add((ex.S, RDF.type, sh.NodeShape)); graph.add((ex.S, sh.targetClass, ex.Person))
    artifact = {'graph': graph, 'root_shape_iri': str(ex.S)}
    check('target only fails floor', not sc.faithfulness_floor(artifact))
    prop = BNode(); graph.add((ex.S, sh.property, prop)); graph.add((prop, sh.path, ex.p))
    graph.add((prop, sh.minCount, Literal(0)))
    check('minCount zero alone fails', not sc.faithfulness_floor(artifact))
    graph.set((prop, sh.minCount, Literal(1)))
    check('reachable component passes', sc.faithfulness_floor(artifact))
    check('coverage audits contributions', sc.completion_audit({'constraints': [{'constraint_id':'C1'}],
          'contributions':[{'constraint_id':'C1', 'artifact':artifact, 'completion_mode':'NORMAL'}]})[0]['status'] == 'CONTRIBUTED')
    check('missing constraint reported', sc.completion_audit({'constraints':[{'constraint_id':'C2'}]})[0]['status'] == 'coverage_invariant_violation')
    check('semantic failure is no operational stop', sc.completion_audit({'constraints':[{'constraint_id':'C1'}],
          'constraint_execution_failures':[{'constraint_id':'C1','reason_code':'missing_term'}]})[0]['status'] == 'coverage_invariant_violation')
    graph.add((ex.S, sh.targetNode, URIRef('urn:text2shacl:assumed:Thing')))
    check('reserved terms refused', not sc.no_synthetic_terms(graph))
    graph.remove((ex.S, sh.targetNode, None))
    meaning = {'focus': {'kind':'SUBJECTS_OF','entity_iri':str(ex.p)},
               'expression': {'kind':'CARDINALITY', 'path': {'steps':[{'property_iri':str(ex.p),'inverse':False}]}, 'min_count':1}}
    check('forward existence vacuous', sc.vacuous_target(meaning))
    check('OR existence not vacuous', not sc.vacuous_target({**meaning, 'expression':{'kind':'LOGICAL', 'operator':'OR', 'operands':[meaning['expression']]}}))
    check('root AND existence vacuous', sc.vacuous_target({**meaning, 'expression':{'kind':'LOGICAL','operator':'AND','operands':[meaning['expression']]}}))
    check('source is not a claim', sc.derive_source(decision={'value':{'lexical_form':'18'}}, basis={'source':'ONTOLOGY_SUPPORTED'}, model_selected=True) == 'MODEL_INFERENCE')
    check('context quote verified', sc.derive_source(decision={}, basis={'quote':'age 18'}, domain_context='minimum age 18 years') == 'CONTEXT_SUPPORTED')
    check('unknown quote falls back', sc.derive_source(decision={}, basis={'quote':'age 19'}, domain_context='age 18') == 'AUTOMATIC_FALLBACK')
    check('sentence coverage', sc.uncovered_sentences('People need names. Buildings need addresses.', [{'text':'People need names'}], []) == ['Buildings need addresses.'])
    ontology = Graph(); ontology.add((ex.Person,RDF.type,OWL.Class)); ontology.add((ex.p,RDF.type,OWL.ObjectProperty))
    check('QName resolved and role checked', sc.check_clarification_term(ontology,'ex:p','property',prefixes={'ex':str(ex)}) == str(ex.p))
    check('role mismatch refused', refused(sc.check_clarification_term,ontology,str(ex.p),'class'))
    check('unknown requires explicit external', refused(sc.check_clarification_term,ontology,str(ex.other),'class'))
    check('explicit external accepted', sc.check_clarification_term(ontology,str(ex.other),'class',external=True) == str(ex.other))
    check('shape namespace refused', refused(sc.check_clarification_term,ontology,str(ex.Person),'class',shape_namespace=str(ex)))
    check('unrecorded material link', bool(sc.unrecorded_material_decisions(links=[{'constraint_id':'C1','mention_id':'M1','method':'automatic_best_effort'}])))
    check('recorded link accounted', not sc.unrecorded_material_decisions(links=[{'constraint_id':'C1','mention_id':'M1','method':'automatic_best_effort'}], assumptions=[assumption]))
    check('operational failure as stored in state', sc.completion_audit({'constraints':[{'constraint_id':'C1'}],
          'constraint_execution_failures':[{'constraint_id':'C1','kind':'OPERATIONAL', 'error_type':'budget_exhausted', 'reason_code':'grounding_backend_failure'}]})[0].get('class') == 'RESOURCE_EXHAUSTED')
    empty = Graph(); empty.add((ex.S, sh.targetClass, ex.Person)); empty.add((ex.S, sh['and'], RDF.nil))
    check('empty logical list fails floor', not sc.faithfulness_floor({'graph':empty,'root_shape_iri':str(ex.S)}))
    disconnected = Graph(); disconnected.add((ex.S, sh.targetClass, ex.Person)); disconnected.add((ex.other,sh.minCount,Literal(1)))
    check('disconnected component fails floor', not sc.faithfulness_floor({'graph':disconnected,'root_shape_iri':str(ex.S)}))
    check('invalid external flag refused', refused(sc.validate_semantic_clarification,
          {**clarification, 'kind':'TERM','answer':{'iri':str(ex.p),'role':'property','external':'yes'}}))
    check('unknown standard datatype refused', refused(sc.check_clarification_term,ontology,
          'http://www.w3.org/2001/XMLSchema#madeUp','datatype'))
    check('assumption role validated', refused(sc.validate_semantic_assumption,
          {**assumption,'decision':{'term':{'iri':str(ex.p),'role':'wrong','mention_id':'M1'}}}))
    check('basis fact ids validated', refused(sc.validate_semantic_assumption,
          {**assumption,'basis':{'origin':'BEST_EFFORT_TERM','fact_ids':'F1'}}))
    check('basis declined flag validated', refused(sc.validate_semantic_assumption,
          {**assumption,'basis':{'origin':'BEST_EFFORT_TERM','declined_interaction':'yes'}}))
    check('nested gap fact ids validated', refused(sc.validate_semantic_gap,
          {**gap,'proposed_value':{'text':'18','datatype':'INTEGER','fact_ids':[18],'context_quote':None}}))
    query_graph = Graph(); query_graph.add((ex.S,sh.targetClass,ex.Person))
    query_node = BNode(); query_graph.add((ex.S,sh.sparql,query_node))
    query_graph.add((query_node,sh.select,Literal('SELECT DISTINCT $this WHERE { FILTER(false) }')))
    check('inert query fails floor', not sc.faithfulness_floor({'graph':query_graph,'root_shape_iri':str(ex.S)}))
    query_graph.set((query_node,sh.select,Literal(f'SELECT DISTINCT $this WHERE {{ $this <{ex.p}> ?v }}')))
    check('data query passes floor', sc.faithfulness_floor({'graph':query_graph,'root_shape_iri':str(ex.S)}))
    hitl = {**clarification,'clarification_id':'SC:HI:run-1:1','origin':'HITL'}
    check('real interaction identity accepted', sc.validate_semantic_clarification(hitl) == hitl)
    check('interaction id derived from runtime id', sc.clarification_id(interaction_id='HI:run-1:1') == 'SC:HI:run-1:1')
    nested = Graph(); nested.add((ex.S,sh.targetSubjectsOf,ex.p))
    head,child,path = BNode(),BNode(),BNode()
    nested.add((ex.S,sh['and'],head)); nested.add((head,RDF.first,child));nested.add((head,RDF.rest,RDF.nil))
    nested.add((child,sh.property,path)); nested.add((path,sh.path,ex.p));nested.add((path,sh.minCount,Literal(1)))
    check('root AND vacuity fails floor',not sc.faithfulness_floor({'graph':nested,'root_shape_iri':str(ex.S)}))
    check('unrelated target assumption does not account a target', bool(sc.unrecorded_material_decisions(
          targets=[{'constraint_id':'C1','iri':str(ex.Person),'method':'automatic_best_effort'}],
          assumptions=[{**assumption,'kind':'TARGET','decision':{'target':{'iri':str(ex.Other),'kind':'CLASS','strategy':'T1'}}}])))
    check('interpretation prose does not account a literal', bool(sc.unrecorded_material_decisions(
          literals=['18'], assumptions=[{**assumption,'kind':'INTERPRETATION','decision':{'detail':'18'}}])))
    check('invalid absolute IRI refused', refused(sc.check_clarification_term,ontology,'https://','class',external=True))
    check('external full IRI permits other schemes', sc.check_clarification_term(ontology,'ftp://example.org/Term','class',external=True)=='ftp://example.org/Term')
    assert all(ok for _,ok in CHECKS), [name for name,ok in CHECKS if not ok]
    print(f'{len(CHECKS)} checks, all passed')
if __name__ == '__main__': main()
