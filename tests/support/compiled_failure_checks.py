"""A current failure route shared by mutation detectors."""
from unittest.mock import patch


def rejected_compiled_route(check):
    import tests.support.workflow as s
    from text2shacl.generation.sparql import generator
    original = generator.compile_query
    run = s.Run(s.SPARQL)
    with patch.object(generator, 'compile_query',
                      lambda constraint: original(constraint).replace('$this', '?unbound')):
        result = run.go()
    validation = next((v for v in run.state.get('constraint_validations', [])
                       if v['constraint_id'] == 'C1'), {})
    check('a rejected compiled artifact remains final, with no reinterpretation, correction or draft',
          validation.get('status') == 'INVALID' and not result.valid
          and validation.get('generation_mode') == 'COMPILED_SPARQL'
          and all(run.calls(role) == 0 for role in ('direct_synthesizer', 'corrector', 'hitl_draft_fallback'))
          and not run.state.get('hitl_drafts') and not run.state.get('implementation_fallbacks'))
    return run


def declared_gap_stops(check):
    import tests.support.workflow as s
    from text2shacl.generation.planning import planner
    with patch.object(planner, 'sparql_compilation_gap', lambda constraint: 'declared_test_gap'):
        run = s.Run(s.SPARQL)
        result = run.go()
    failure = next((f for f in run.state.get('constraint_execution_failures', [])
                    if f['constraint_id'] == 'C1'), {})
    check('a declared compilation gap stops in planning without Corrector, Direct or HITL',
          failure.get('stage') == 'PLANNING' and failure.get('error_type') == 'structured_lowering_unavailable'
          and not result.valid and all(run.calls(role) == 0
              for role in ('direct_synthesizer', 'corrector', 'hitl_draft_fallback'))
          and not run.state.get('hitl_drafts')
          and not run.system._repairable({**run.state, 'recovery_attempts': []}))
    return run
