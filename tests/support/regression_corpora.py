"""Current deterministic builders for immutable regression pins; no capture or baseline writer."""

def corpora() -> dict:
    import tests.support.expected_pipeline_corpus as corpus
    import tests.support.assumptions_reviews_checks as assumptions_reviews_checks_module
    import tests.support.review_presentation_checks as review_presentation_checks_module
    import tests.support.truncation_checks as truncation_checks_module
    import tests.support.lifecycle_checks as lifecycle_checks_module
    import tests.support.redundancy_checks as redundancy_checks_module
    return {
        "step29_focused": dict(redundancy_checks_module.SCENARIOS),
        "step23": {i["id"]: (lambda sid=i["id"]: assumptions_reviews_checks_module._corpus(sid)) for i in corpus.SCENARIOS},
        "step25_step26_presented": {sid: (lambda sid=sid: review_presentation_checks_module.presented(sid)) for sid in sorted(review_presentation_checks_module.BUILDERS)},
        "step27_stress": dict(truncation_checks_module.STRESS),
        "step28_fixtures": {sid: (lambda b=b: lifecycle_checks_module.fresh(b)) for sid, b in lifecycle_checks_module.FIXTURES.items()},
    }
