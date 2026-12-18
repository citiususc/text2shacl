"""Offline retirement contracts, including combined integration without a model."""
from tests.support.paths import ROOT as TEST_ROOT
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

from rdflib import Graph
from rdflib.compare import isomorphic
from text2shacl.config.loader import parse_run_config
from text2shacl.workflows.base import GenerationRequest, GenerationResult
from text2shacl.workflows.full import workflow as workflow
from text2shacl.workflows import state as state_contract
from text2shacl.runtime.batch_runs import BatchItemResult, CombinedRun
from text2shacl.generation.planning import planner
from text2shacl.generation.critic.validation import is_approved
from text2shacl.shacl.constraint_registry import default_constraint_registry
from text2shacl.understanding.grounding.registry_classification import classify

CHECKS = []

def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def document(**blocks):
    return {'input': {'constraint': 'Every Book has a title.', 'ontology': '<urn:Book> a <urn:Class> .'},
            'inference': {'backend': 'databricks', 'model': 'scripted'}, **blocks}


def rejected(fn):
    try:
        fn()
    except (ValueError, TypeError) as exc:
        return str(exc)
    return ''


def main():
    for value in (None, {}, {'enabled': False}, {'enabled': True}):
        error = rejected(lambda: parse_run_config(document(generation={'baseline': value}), base_dir='.'))
        check('removed generation option is rejected before file loading', 'baseline' in error and 'unknown' in error)
    with tempfile.TemporaryDirectory(dir=TEST_ROOT, prefix='.retirement-test-') as tmp:
        item = Path(tmp) / 'items.jsonl'
        item.write_text('{"id":"a","constraint":"x","baseline_file":"missing.ttl"}\n')
        for mode in ('independent', 'combined'):
            data = document(input={'batch': True, 'batch_mode': mode, 'constraints_file': str(item),
                                   'ontology': '<urn:Book> a <urn:Class> .'})
            error = rejected(lambda: parse_run_config(data, base_dir=tmp))
            check(f'{mode} rejects removed item field at configuration boundary', 'baseline_file' in error)
    for options in ({'baseline': None}, {'generation': {'baseline': {'enabled': False}}}, {'astrea': {}}):
        check('Python request refuses removed options', 'retired' in rejected(
            lambda: GenerationRequest(constraint='x', ontology='', options=options)))
    for data in (document(system={'context_rounds': {'synthesis': 0}}),
                 document(inference={'backend': 'databricks', 'model': 'scripted',
                                     'agents': {'sparql_synthesizer': {}}})):
        check('retired role and round configuration is refused', 'unknown' in rejected(
            lambda: parse_run_config(data, base_dir='.')))
    check('removed workflow constructor option is refused', 'baseline' in rejected(
        lambda: workflow.FullWorkflow(models={}, baseline=None)))
    check('generation modes are exactly the three surviving routes', state_contract.GenerationMode.__args__ ==
          ('COMPILED_CORE', 'COMPILED_SPARQL', 'SYNTHESIZED_FROM_REQUIREMENT'))
    for mode in state_contract.GenerationMode.__args__:
        check(f'{mode} rejects revoked assurance', not is_approved(
            {'status': 'VALID', 'generation_mode': mode, 'assurance': 'IR_SEMANTICALLY_VERIFIED'}, {'status': 'APPROVED'}))
    check('Direct still requires Critic approval', not is_approved(
        {'status': 'VALID', 'generation_mode': 'SYNTHESIZED_FROM_REQUIREMENT', 'assurance': 'STRUCTURALLY_VERIFIED'}))
    config = workflow.FullWorkflowConfig()
    check('bound derives from retained graph and recovery loops', workflow.graph_step_bound(config) ==
          23 + 7 + 5 + 5 + 20 + 5 * (4 + 20 + 1 + 4) + 3 * (3 + 7) == 235)
    check('zero-recovery bound terminates with three retained loops', workflow.graph_step_bound(
        workflow.FullWorkflowConfig(recovery_max_retries=0)) == 70)
    check('retired role is absent from models, agents and graph',
          'sparql_synthesizer' not in workflow.MODEL_ROLES and 'synthesize_from_ir' not in workflow._LINEAR
          and len(workflow._LOOPS) == 3 and len(workflow._DOCUMENT_STAGE) == 4)
    # The fixture normally used by scripted grounders builds a semantic IR; use the compiler suite's pure IR helpers.
    import tests.unit.semantic_ir.test_semantic_ir_representability as ir
    sc = {'constraint_id': 'C1', 'focus': {'entity_iri': 'urn:Book', 'target_kind': 'CLASS', 'mention_id': None,
                                        'supporting_fact_ids': []},
          'expression': ir.compare('<', ir.path('copy', 'withdrawalDate')),
          'provenance': {'entity_iris': [], 'mention_ids': [], 'fact_ids': []}}
    registry = default_constraint_registry()
    classification = classify(sc, registry)
    core = {**sc, 'expression': ir.card(1)}
    preferred = planner.plan_constraint(core, classify(core, registry), registry, {**planner.AUTO, 'implementation_preference': 'PREFER_SPARQL'})
    from text2shacl.generation.sparql.generator import generate_sparql_artifact
    artifact = generate_sparql_artifact(preferred, 'urn:shapes:', 'R1')
    check('SPARQL by preference still uses the deterministic compiler', preferred['selection'] == 'SPARQL_BY_PREFERENCE'
          and artifact['generation_mode'] == 'COMPILED_SPARQL')
    for stage, (_, expansion, after) in workflow._LOOPS.items():
        router = workflow._loop_router(stage, expansion, after)
        state = {'constraints': [{'constraint_id': 'C1'}],
                 workflow._CONTEXT_RESULTS[stage]: [{'constraint_id': 'C1', 'status': 'RETRIEVE_MORE_CONTEXT'}]}
        check(f'{stage} loop terminates when its constraint exhausts context', router(state) == expansion
              and router({**state, 'constraint_execution_failures': [{'constraint_id': 'C1'}]}) == after
              and router({**state, 'system_error': {'type': 'inconsistent_state'}}) == 'finalize')
    original = planner.structured_lowering_gap
    planner.structured_lowering_gap = lambda _: '$: injected compiler gap'
    try:
        try:
            planner.plan_constraint(sc, classification, registry)
            failure = None
        except planner.PlanningFailure as exc:
            failure = exc
        check('non-compilable structured IR safely fails instead of reaching Direct', failure is not None
              and failure.type == 'structured_lowering_unavailable')
    finally:
        planner.structured_lowering_gap = original
    # This union fixture is independent of every inference, API and ontology-context service.
    prefix = '@prefix sh: <http://www.w3.org/ns/shacl#> .\n'
    texts = [prefix + '<urn:a> a sh:NodeShape ; sh:targetClass <urn:Book> ; sh:property <urn:a-p> . '
             '<urn:a-p> sh:path <urn:title> ; sh:minCount 1 .',
             prefix + '<urn:b> a sh:NodeShape ; sh:targetClass <urn:Book> ; sh:property <urn:b-p> . '
             '<urn:b-p> sh:path <urn:pages> ; sh:minCount 1 .']
    class System:
        def document_roots(self, state): return {'C1': state['root']}
        def document_contributions(self, state): return None
    with tempfile.TemporaryDirectory(dir=TEST_ROOT, prefix='.retirement-test-') as tmp:
        config = parse_run_config(document(validation={'generic_shacl_for_shacl': False}), base_dir=tmp)
        items, runs = [], {}
        for number, (name, text) in enumerate(zip(('a', 'b'), texts), 1):
            items.append(BatchItemResult(name, number, name, 'READY', tmp,
                                         result=GenerationResult(shape=text, valid=True, details={})))
            runs[name] = SimpleNamespace(system=System(), state={'root': f'urn:{name}'}, trace=None)
        combined = CombinedRun(config, tmp, 'fixture', items, runs)
        result, text = combined.run()
        expected = Graph().parse(data=texts[0], format='turtle') + Graph().parse(data=texts[1], format='turtle')
        check('combined document equals the fixed union of the items own documents', result['final_valid']
              and isomorphic(Graph().parse(data=text, format='turtle'), expected))
        check('exact target grouping preserves conjunction and both owners', len(result['integration']['targets']) == 1
              and [r['item'] for r in result['integration']['targets'][0]['roots']] == ['a', 'b'])
        check('combined validates its final graph once', [e['scope'] for e in combined.events if e['record'] == 'validation'] == ['COMBINED'])
    # Use the actual Corrector's Direct payload construction and prompt renderer with scripted model replies.
    import tests.unit.generation.test_corrector as corrector_fixture
    state, _, _ = corrector_fixture.requirement_state(corrector_fixture.UNIVERSAL_QUERY)
    update, model = corrector_fixture.correct(state, corrector_fixture.corrected(
        corrector_fixture.EXISTS_QUERY, corrector_fixture.AGE_IRIS, ['adults_and_minor']))
    check('updated corrector prompt renders the real Direct payload offline', bool(model.calls)
          and update['constraint_corrections'][0]['status'] == 'CORRECTED')
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1

if __name__ == '__main__':
    sys.exit(main())
