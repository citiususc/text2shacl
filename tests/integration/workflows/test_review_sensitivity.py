"""Review sensitivity end to end, with scripted models: configuration,
the five sensitivity levels on real runs, status and provisional decisions, artifact integrity, Assumption invisibility,
HITL decision points, the final review checkpoint with CONFIRM / CORRECT / I DON'T KNOW, duplicate answers, and
template-first presentation.

    python -B tests/integration/workflows/test_review_sensitivity.py

Scripted models only: nothing here measures a real model.
"""
import copy
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.integration.workflows.test_generalized_hitl as g  # noqa: E402
import tests.support.workflow as s  # noqa: E402
import tests.integration.workflows.test_semantic_completion_pipeline as p  # noqa: E402
from tests.support.workflow import Run  # noqa: E402
from tests.support.composer_models import PlanComposer  # noqa: E402

from rdflib import Graph  # noqa: E402
from rdflib.compare import isomorphic  # noqa: E402

from text2shacl.runtime.human_interaction import HITL, InteractionRefused  # noqa: E402
from text2shacl.workflows.full.workflow import FullWorkflow as System  # noqa: E402
from text2shacl.review.presentation import PresentationContract, _Refused, present_review  # noqa: E402
from text2shacl.config.loader import parse_run_config  # noqa: E402
from text2shacl.config.resolved import resolved_config  # noqa: E402
from text2shacl.config.schema import RunConfigError  # noqa: E402

CHECKS = []
LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
VERIFIED = "Every Book must have a verified author."
LEAKS = ("ASSUMPTION", "Assumption", "provisional", "USER_DELEGATED", "risk", "sensitivity", "SA:C")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def reviews(run):
    return (run.result.details or {}).get('reviews') or []


def decisions(run):
    return ((run.result.details or {}).get('uncertainty_policy') or {}).get('decisions') or []


def graph(run):
    return Graph().parse(data=run.result.shape, format='turtle')


# -- the scenarios: each one admitted uncertainty of a known kind -------------------------------------------------------

def term_run(composer=False, **options):
    """A best-effort property for "emergency contact" (TERM_MAPPING, risk 4/7)."""
    run = Run(g.term_kit(), ontology=p.EXTRA, grounder=[p.contact_gap("C1.M2"), p.has_property, p.has_property])
    if composer:  # the delivered document composed
        run.models['document_composer'] = PlanComposer()
    return p.execute(run, **options)


def target_run(**options):
    """The single declared domain of a linked property as target (TARGET_SELECTION T2, risk 3/7)."""
    return p.execute(Run(p.kit("Must have pages.", ("pages", "PROPERTY", s.PAGES, s.DATATYPE)),
                         grounder=[p.has_property]), **options)


def value_run(**options):
    """A value the text leaves open, proposed by the reading with no cited fact (VALUE_ASSUMPTION, risk 6/7)."""
    links = (("pages", "PROPERTY", s.PAGES, s.DATATYPE),)
    return p.execute(Run(p.book("Every Book must have an adequate number of pages.", *links),
                         grounder=[p.value_gap("adequate"), lambda m: p.compared(m, "100")]), **options)


def mention_kit():
    return p.book(VERIFIED, ("author", "PROPERTY", s.AUTHOR, s.OBJECT), ("verified", "PROPERTY", None, ()))


def mention_run(**options):
    """A mention the reading leaves out (UNREPRESENTED_MENTION: a missing semantic constraint, never assumable)."""
    return p.execute(Run(mention_kit(), ontology=p.EXTRA, grounder=[p.has_property]), **options)


def clean_run(**options):
    """A fully grounded constraint: nothing uncertain."""
    return p.execute(Run(s.CORE), **options)


SCENARIOS = {"term": term_run, "target": target_run, "value": value_run, "mention": mention_run, "clean": clean_run}
# The outcome each level must give (REVIEW / ASSUMPTION / None: nothing admitted), from the documented rules.
EXPECTED = {"term": ("A", "A", "R", "R", "R"), "target": ("A", "A", "A", "R", "R"),
            "value": ("A", "R", "R", "R", "R"), "mention": ("R", "R", "R", "R", "R"), "clean": (None,) * 5}


def config_of(system=None):
    document = {'input': {'constraint': 'Every Book must have a title.', 'ontology': s.ONTOLOGY},
                'inference': {'backend': 'databricks', 'model': 'gpt-oss-120b'}}
    if system is not None:
        document['system'] = system
    return parse_run_config(document, base_dir=HERE)


def configuration():
    default = config_of()
    check('C1. review_sensitivity defaults to 1.0 (the behaviour before the policy) and is in the resolved configuration',
          getattr(getattr(default, 'system', None), 'review_sensitivity', None) == 1.0
          and resolved_config(default)['system']['review_sensitivity'] == 1.0)
    accepted = []
    for value in (0, 0.0, 0.25, 0.5, 0.75, 1, 1.0):
        config = config_of({'review_sensitivity': value})
        accepted.append(config.system.review_sensitivity == float(value))
    check('C2. every value in [0, 1] is accepted, bounds included', all(accepted))
    refused = []
    for value in (-0.01, 1.01, 2, True, 'high', float('nan')):
        try:
            config_of({'review_sensitivity': value})
            refused.append(False)
        except RunConfigError as exc:
            refused.append(exc.path == 'system.review_sensitivity')
    check('C3. invalid values are refused clearly, naming system.review_sensitivity (out of range, bool, text, NaN); '
          'null is the default, as for every key', all(refused)
          and config_of({'review_sensitivity': None}).system.review_sensitivity == 1.0)
    try:
        System(review_sensitivity=1.5)
        raised = False
    except ValueError:
        raised = True
    check('C4. the system refuses an invalid sensitivity too; a default system is 1.0', raised
          and System().review_sensitivity == 1.0)


def levels():
    runs = {name: {level: build(review_sensitivity=level) for level in LEVELS} for name, build in SCENARIOS.items()}
    defaults = {name: build() for name, build in SCENARIOS.items()}
    for name, by_level in runs.items():
        got = []
        for level in LEVELS:
            found = decisions(by_level[level])
            got.append(None if not found else "R" if found[0]['outcome'] == 'REVIEW' else "A")
        check(f'L1. {name}: outcome per sensitivity {got} is the documented one {list(EXPECTED[name])}',
              tuple(got) == EXPECTED[name])
    counts = [sum(len(reviews(runs[n][level])) for n in runs) for level in LEVELS]
    check(f'L2. Reviews over the scenarios per sensitivity {counts}: never fewer at a higher sensitivity',
          all(a <= b for a, b in zip(counts, counts[1:])))
    same = all(defaults[n].result.status == runs[n][1.0].result.status
               and [(r['review_id'], r['kind'], r['params'], r['comment']) for r in reviews(defaults[n])]
               == [(r['review_id'], r['kind'], r['params'], r['comment']) for r in reviews(runs[n][1.0])]
               and 'review_sensitivity' not in defaults[n].state for n in runs)
    check('L3. sensitivity 1.0 is the default: same status and Reviews, and no sensitivity recorded in a default state',
          same)
    check('L4. at 1.0 every admitted uncertainty is a Review (REVIEW_REQUIRED), as before the policy',
          all(runs[n][1.0].result.status == 'REVIEW_REQUIRED' for n in ('term', 'target', 'value', 'mention')))
    ready = [runs['term'][0.0], runs['target'][0.5], runs['value'][0.0]]
    check('L5. only accepted Assumptions left: READY, no Review, no review reason, details.provisional_decisions = 1',
          all(r.result.status == 'READY' and not reviews(r) and not r.result.details.get('review_reasons')
              and r.result.details.get('provisional_decisions') == 1 for r in ready))
    check('L6. READY never by fewer Reviews when a semantic constraint is missing: the omitted mention stays '
          'REVIEW_REQUIRED at 0.0', runs['mention'][0.0].result.status == 'REVIEW_REQUIRED'
          and [r['kind'] for r in reviews(runs['mention'][0.0])] == ['UNREPRESENTED_MENTION']
          and decisions(runs['mention'][0.0])[0]['not_assumable'] == 'MISSING_SEMANTICS')
    check('L7. a fully justified decision never becomes a Review: the clean run is READY with nothing assessed at 1.0',
          runs['clean'][1.0].result.status == 'READY' and not decisions(runs['clean'][1.0])
          and 'provisional_decisions' not in runs['clean'][1.0].result.details)
    integrity = all(isomorphic(graph(by_level[level]), graph(by_level[1.0])) for by_level in runs.values()
                    for level in LEVELS)
    check('L8. artifact integrity: the sensitivity never changes the SHACL (isomorphic documents at every level)',
          integrity)
    leaked = [n for n in runs for level in LEVELS if any(word in runs[n][level].result.shape for word in LEAKS)]
    check('L9. no Assumption, risk or sensitivity in any Turtle document', not leaked)
    text = runs['term'][0.0].result.shape
    composed = term_run(review_sensitivity=0.0, composer=True).result.shape
    comments = [line for line in composed.splitlines() if line.startswith('#')]
    check('L10. a READY document with provisional decisions: the composed one has only the plain READY header; the '
          'uncomposed one says READY for the document and the constraint, never review or an assumption',
          comments == ['# Text2SHACL status: READY (all applicable automatic Text2SHACL checks passed)']
          and 'REVIEW_REQUIRED' not in text and 'semantic_assumption' not in text and '# Text2SHACL STATUS: READY' in text)
    record = decisions(runs['term'][0.25])[0]
    check('L11. the internal record carries the decision, its alternatives, factors, risk, sensitivity, outcome and why',
          record['outcome'] == 'ASSUMPTION' and record['reason'] == 'WITHIN_SENSITIVITY' and record['risk'] == '4/7'
          and record['review_sensitivity'] == 0.25 and record['proposed']['selected_term']['iri']
          and record['evidence'] and record['ambiguity'] and record['impact'] and record['notes']
          # deliberate contract changes: policy /2 (review_sensitivity_risk_analysis.md) adds focus coherence, /3
          # the VACUOUS_TARGET rule; the record names the deciding version
          and runs['term'][0.25].result.details['uncertainty_policy']['policy_version'] == 'uncertainty-policy/3')
    comments = [r['comment'] for by_level in runs.values() for level in LEVELS for r in reviews(by_level[level])]
    check('L12. no Review text names an Assumption, a risk or a sensitivity',
          not any(word in c for c in comments for word in LEAKS))
    check('L13. AUTOMATIC never pauses: every run finished with a result',
          all(by_level[level].result is not None and not by_level[level].state.get('pending_interaction')
              for by_level in runs.values() for level in LEVELS))
    assumed = runs['term'][0.0].result.details['review_audit'] if 'review_audit' in runs['term'][0.0].result.details \
        else None
    check('L14. READY results are not reviewed: no review_audit, no ReviewAgent work', assumed is None)


def mixed():
    kit = p.book("Every Book must have a verified emergency contact.", ("verified", "PROPERTY", None, ()),
                 ("emergency contact", "PROPERTY", None, ()))
    runs = {level: p.execute(Run(kit, ontology=p.EXTRA, grounder=[p.contact_gap("C1.M3"), p.has_property, p.has_property]),
                             review_sensitivity=level) for level in (0.0, 1.0)}
    low, high = runs[0.0], runs[1.0]
    assumed = (low.result.details.get('review_audit') or {}).get('assumed') or []
    check('L15. one run, two uncertainties: at 0.0 the admissible term is assumed (review_audit.assumed, one '
          'provisional decision) while the omitted mention stays the only Review (REVIEW_REQUIRED); at 1.0 both are',
          low.result.status == 'REVIEW_REQUIRED' and [r['kind'] for r in reviews(low)] == ['UNREPRESENTED_MENTION']
          and [a['kind'] for a in assumed] == ['TERM_MAPPING'] and low.result.details.get('provisional_decisions') == 1
          and sorted(r['kind'] for r in reviews(high)) == ['TERM_MAPPING', 'UNREPRESENTED_MENTION']
          and isomorphic(graph(low), graph(high)))


def decision_points():
    asked = g.hitl(Run(g.term_kit(), ontology=p.EXTRA, grounder=[p.contact_gap("C1.M2"), p.has_property, p.has_property]))
    check('H1. HITL at 1.0 asks at the decision point, as before (clarify_term)',
          asked.result is None and g.pending(asked)['request_type'] == 'clarify_term')
    quiet = g.hitl(Run(g.term_kit(), ontology=p.EXTRA, grounder=[p.contact_gap("C1.M2"), p.has_property, p.has_property]),
                   review_sensitivity=0.25)
    check('H2. HITL at 0.25 does not ask what the policy may assume: no question, READY, one provisional decision',
          quiet.result is not None and quiet.result.status == 'READY' and not quiet.state.get('interaction_history')
          and quiet.result.details.get('provisional_decisions') == 1)
    middle = g.hitl(Run(g.term_kit(), ontology=p.EXTRA, grounder=[p.contact_gap("C1.M2"), p.has_property, p.has_property]),
                    review_sensitivity=0.5)
    request = g.pending(middle)
    check('H4. the decision-point question is judged conservatively (the weakest admissible evidence): at 0.5 the term '
          'question is still asked (risk 5/7 with its two candidates)', middle.result is None
          and request['request_type'] == 'clarify_term' and len(request['options']) == 2)
    g.answer(asked, action='decline')
    check('H3. I DON\'T KNOW at a decision point delegates: the automatic best effort is kept as an Assumption '
          '(USER_DELEGATED), READY, not asked again', asked.result is not None and asked.result.status == 'READY'
          and decisions(asked)[0]['reason'] == 'USER_DELEGATED' and len(asked.state['interaction_history']) == 1)


def mention_hitl(**options):
    return g.hitl(Run(mention_kit(), ontology=p.EXTRA, grounder=[p.has_property, p.has_property]), **options)


def at_checkpoint(build, sensitivity=1.0):
    """FAULT-INJECTION seam (as ``resume_at``): an automatic run's final state finished again by a HITL system
    of the same configuration, entering at finalize — the final review checkpoint's own entry. Every decision after it is
    production's."""
    run = build()
    system = System(run.config, models=run.models, run_id_factory=lambda: run.run_id,
                    ontology_linker_runner_factory=run.linker_factory, interaction_mode=HITL,
                    review_sensitivity=sensitivity)
    state = {k: v for k, v in run.state.items() if k != 'generation_result'}
    state['interaction_mode'] = HITL
    if sensitivity != 1.0:
        state['review_sensitivity'] = sensitivity
    meter = system._meter(state['run_id'], None, state.get('budget_usage'), state.get('model_call_log'))
    agents = system._agents(state['request'], None, state['run_id'], meter)
    final = system._build_graph(entry='finalize').compile().invoke(state, {
        'recursion_limit': system.recursion_limit, 'configurable': {'agents': agents, 'recorder': None, 'budget': meter}})
    run.system, run.state, run.result = system, final, final.get('generation_result')
    return run


def calls(run):
    return {role: len(model.calls) for role, model in run.models.items() if hasattr(model, 'calls')}


def checkpoint():
    run = mention_hitl()
    request = g.pending(run)
    check('K1. the final checkpoint asks about an actionable Review left by the policy (an omitted mention), with the '
          'three responses', run.result is None and request['request_type'] == 'confirm_review'
          and request['stage'] == 'REVIEW' and request['reason_code'] == 'UNREPRESENTED_MENTION'
          and set(request['allowed_actions']) == {'confirm', 'provide', 'decline'})
    check('K2. the question is code-written from the Review: no Assumption, risk or sensitivity in it',
          '"verified"' in request['evidence']['detail']
          and not any(word in str(request) for word in LEAKS))
    before = calls(run)
    g.answer(run, action='confirm')
    check('K3. CONFIRM: READY, no Review, the Assumption retired by the person, resolution CONFIRMED, nothing regenerated',
          run.result.status == 'READY' and not reviews(run) and calls(run) == before
          and run.state['review_resolutions'][0]['response'] == 'CONFIRMED' and not run.state['semantic_assumptions']
          and any(h['retired'] and h['retired']['reason'] == 'RESOLVED_BY_PERSON'
                  for h in __import__('text2shacl.understanding.grounding.semantic_completion', fromlist=['x']).assumption_lifecycle(
                      run.state['assumption_history'], run.state['semantic_assumptions'])))
    run = mention_hitl()
    g.answer(run, action='decline')
    check('K4. I DON\'T KNOW on a missing constraint: nothing to assume, so it stays a Review (REVIEW_REQUIRED), '
          'DELEGATED, never asked again', run.result is not None and run.result.status == 'REVIEW_REQUIRED'
          and [r['kind'] for r in reviews(run)] == ['UNREPRESENTED_MENTION']
          and run.state['review_resolutions'][0]['response'] == 'DELEGATED'
          and len(run.state['interaction_history']) == 1 and not run.state.get('pending_interaction'))

    run = at_checkpoint(term_run)
    request = g.pending(run)
    check('K5. a TERM_MAPPING at the checkpoint offers its recorded alternatives as options (CORRECT by select)',
          request['reason_code'] == 'TERM_MAPPING' and [o['option_id'] for o in request['options']] == ['H1']
          and 'contactPhone' in request['options'][0]['label'] and 'confirm' in request['allowed_actions'])
    before = calls(run)
    g.answer(run, action='select', option_id='H1')
    delta = {role: n - before.get(role, 0) for role, n in calls(run).items() if n != before.get(role, 0)}
    check('K6. CORRECT: the Linker applies the person\'s term, only that constraint is regrounded (one Grounder call), '
          'regenerated and validated, READY', run.result.status == 'READY' and delta == {'grounder': 1}
          and p.paths(run) == {s.EX + 'contactPhone'}
          and [v['status'] for v in run.state['constraint_validations']] == ['VALID']
          and run.state['review_resolutions'][0]['response'] == 'CORRECTED')
    check('K7. the correction keeps its history: the old Assumption retired, the person\'s term a HITL clarification',
          not run.state['semantic_assumptions']
          and any(c['origin'] == 'HITL' and c['answer']['iri'] == s.EX + 'contactPhone'
                  for c in run.state['semantic_clarifications']))
    run = at_checkpoint(term_run)
    state = copy.deepcopy({k: v for k, v in run.state.items() if k not in ('ontology_graph', 'request')})
    state['ontology_graph'], state['request'] = run.state['ontology_graph'], run.state['request']
    before = calls(run)
    try:
        run.system.resume_with_interaction(state, {'interaction_id': g.pending(run)['interaction_id'],
                                                   'action': 'provide', 'option_id': None, 'note': None,
                                                   'supplied': {'term': {'iri': s.EX + 'contactPhone', 'role': 'class'}}})
        code = None
    except InteractionRefused as exc:
        code = exc.code
    g.answer(run, action='confirm')
    check('K8. a CORRECT the owner refuses (a term of another role) is refused (invalid_response) with no model call, '
          'and the same state can still be answered', code == 'invalid_response' and calls(run) == before
          and run.result is not None and run.result.status == 'READY')
    run = at_checkpoint(term_run)
    g.answer(run, action='decline')
    check('K9. I DON\'T KNOW on an admissible decision: kept as an Assumption (USER_DELEGATED), READY, not asked again',
          run.result.status == 'READY' and decisions(run)[0]['reason'] == 'USER_DELEGATED'
          and run.result.details.get('provisional_decisions') == 1 and len(run.state['interaction_history']) == 1)
    run = at_checkpoint(term_run)
    suspended = run.state
    g.answer(run, action='confirm')
    try:
        run.system.resume_with_interaction(suspended, {'interaction_id': suspended['pending_interaction']['request'][
            'interaction_id'], 'action': 'confirm', 'option_id': None, 'note': None})
        again = None
    except InteractionRefused as exc:
        again = exc.code
    check('K10. a duplicate answer to a consumed checkpoint is refused (interaction_consumed), its work not repeated',
          again == 'interaction_consumed')
    automatic = term_run()
    check('K11. AUTOMATIC never reaches the checkpoint: the same run finishes REVIEW_REQUIRED without a question',
          automatic.result.status == 'REVIEW_REQUIRED' and not automatic.state.get('interaction_history'))
    low = at_checkpoint(term_run, sensitivity=0.25)
    check('K12. the checkpoint applies the same sensitivity: at 0.25 the best effort is an Assumption, nothing is asked',
          low.result is not None and low.result.status == 'READY' and not low.state.get('interaction_history'))
    try:
        System(interaction_mode=HITL, review_sensitivity=0.5).resume_with_interaction(
            mention_hitl().state, {'interaction_id': 'HI:run-fixed:1', 'action': 'confirm', 'option_id': None,
                                   'note': None})
        mismatch = None
    except InteractionRefused as exc:
        mismatch = exc.code
    check('K13. a run resumed by a system of another sensitivity is refused (review_sensitivity_mismatch)',
          mismatch == 'review_sensitivity_mismatch')


def presentation():
    run = term_run(review_presentation='MODEL')
    template = term_run()
    review = reviews(template)[0]
    shown = template.result.details['review_presentations'][0]
    check('P1. template-first: a TERM_MAPPING is presented by code (TEMPLATE), with its fragments, and no ReviewAgent call',
          review['comment_source'] == 'TEMPLATE' and shown['presenter'] == 'TEMPLATE' and shown['status'] == 'PRESENTED'
          and shown['fragment_ids'] and template.result.details['review_audit']['presentation']['model_calls'] == 0
          and template.result.details['review_audit']['presentation']['deterministic'] == 1)
    check('P2. the template presentation changes no semantic field: the same Review as the model-presented one',
          {k: v for k, v in review.items() if k not in ('comment', 'comment_source', 'fallback_reason')}
          == {k: v for k, v in reviews(run)[0].items() if k not in ('comment', 'comment_source', 'fallback_reason')})
    seen = []

    def ask(contract):
        seen.append(contract.request['review']['kind'])
        return {'value': {'review_id': contract.review_id, 'fragment_ids': [next(iter(contract.labels))],
                          'comment': 'The reading was chosen automatically; confirm the intended meaning.'},
                'attempts': 1}
    from text2shacl.review.presentation import review_source
    items, graphs, prefixes = (lambda r: (r['items'], r['graphs'], r['prefixes']))(
        template.system._review(template.state, False, '', False))
    interpretation = {**copy.deepcopy(review), 'kind': 'INTERPRETATION',
                      'params': {'reason': 'AUTOMATIC_ALTERNATIVE', 'source': 'MODEL_INFERENCE',
                                 'alternative': {'alternative_id': 'I1', 'count': None, 'meaning_sha256': '0' * 64}}}
    present_review(interpretation, review_source(review, items, graphs), ask, state=template.state, prefixes=prefixes,
                   template_kinds=('TERM_MAPPING',))
    present_review(review, review_source(review, items, graphs), ask, state=template.state, prefixes=prefixes,
                   template_kinds=('TERM_MAPPING',))
    check('P3. the ReviewAgent is still asked for a kind the template does not cover (INTERPRETATION), never for a '
          'templated one', seen == ['INTERPRETATION'])
    contract = PresentationContract(review, review_source(review, items, graphs),
                                    __import__('text2shacl.review.presentation', fromlist=['x'])._fragments(
                                        review, review_source(review, items, graphs), prefixes),
                                    state=template.state, prefixes=prefixes)
    try:
        contract.validate({'review_id': review['review_id'], 'fragment_ids': ['F1'],
                           'comment': 'The shape only defines an AND list and no constraint for the contact.'})
        refused = False
    except _Refused:
        refused = True
    check('P4. a model comment describing SHACL structure (an AND list) is refused: the Composer rewrites structure '
          '(epo-10)', refused)


def main():
    configuration()
    levels()
    mixed()
    decision_points()
    checkpoint()
    presentation()
    failed = CHECKS.count(False)
    print(f"{len(CHECKS)} checks, {'all passed' if not failed else f'{failed} FAILED'}")
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
