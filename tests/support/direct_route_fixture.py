"""Admitted Direct replacement for generic repair/budget/trace scenarios formerly using removed repair."""
import copy


def wrong_query(index):
    import tests.support.workflow as s
    return s.STILL_WRONG.replace('WHERE {', 'WHERE' + ' ' * (index + 2) + '{', 1)


def repair_run(budget, queries, *, draft=False, malformed=(), trace=None):
    import tests.support.workflow as s
    from text2shacl.workflows.full.workflow import FullWorkflowConfig, FullWorkflow
    run = s.Run(s.CORE, s.DIRECT, config=FullWorkflowConfig(recovery_max_retries=budget))
    run.script('direct_synthesizer', s.direct(s.UNIVERSAL_QUERY, 'C2'))
    run.script('critic_cases', s.cases('C2')).script('critic_review', s.review('C2'))
    run.script('corrector', *malformed, *(s.correction(query, s.AGE_IRIS) for query in queries))
    if draft:
        run.script('hitl_draft_fallback', {**copy.deepcopy(s.ADULT_DRAFT), 'constraint_id': 'C2'})
    if trace is None:
        run.go()
    else:
        run.system = FullWorkflow(run.config, models=run.models,
            run_id_factory=lambda: run.run_id, ontology_linker_runner_factory=run.linker_factory, trace_config=trace)
        run.result, run.state = run.system.generate_with_state(run.request)
    return run
