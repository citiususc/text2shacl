"""Final HITL review contract and adversarial regressions; scripted models only.

Run: python -B tests/integration/workflows/test_hitl_final_review.py
A FAIL labelled PRODUCTION DEFECT is intentionally retained for investigation.
Only this file is created; graphify update is omitted under the task's write restriction.
"""
import copy
import hashlib
import json
import os
import re
import sys
import traceback
from dataclasses import replace
from unittest.mock import patch

# Do this before importing Text2SHACL or any fixture. Never load .env.
for key in list(os.environ):
    if key.startswith('DATABRICKS_'):
        del os.environ[key]
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))

import tests.integration.workflows.test_document_review_integration as a
import tests.integration.workflows.test_generalized_hitl as g
import tests.integration.workflows.test_review_sensitivity as r
import tests.unit.composition.test_document_presentation as d
from tests.support.composer_models import PlanComposer
from rdflib import BNode, Graph, Variable
from rdflib.namespace import SH
from rdflib.compare import isomorphic
from text2shacl.runtime.human_interaction import InteractionRefused, validate_pending_interaction
from text2shacl.composition.document_composer import DocumentComposerAgent
from text2shacl.review.presentation import NotLocalized
from text2shacl.runtime.run_state import suspended_state_record, restore_suspended_state

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}", flush=True)


def checkpoint(build=a.term_run):
    return r.at_checkpoint(build)


def artifact(run):
    return g.pending(run)['evidence']['artifact']


def response(run, action='confirm', option_id=None):
    return dict(interaction_id=g.pending(run)['interaction_id'], action=action, option_id=option_id, note=None)


def refused(fn, code=None):
    try:
        fn()
    except InteractionRefused as exc:
        return code is None or exc.code == code
    return False


def fragments_in(fragments, turtle):
    """Existential subgraph matching: fragment blank nodes need not share serializer labels."""
    delivered = Graph().parse(data=turtle, format='turtle')
    prefixes = '\n'.join(f'@prefix {p}: <{ns}> .' for p, ns in delivered.namespaces())
    for f in fragments:
        if f['truncated']:
            return False  # these small fixtures must be fully checkable
        if f['format'] == 'SPARQL':
            if not any(f['text'] in str(o) for o in delivered.objects(None, SH.select)):
                return False
        else:
            fragment = Graph().parse(data=prefixes + '\n' + f['text'], format='turtle')
            blanks = {}
            def term(x):
                return blanks.setdefault(x, Variable('b' + str(len(blanks)))) if isinstance(x, BNode) else x
            triples = [' '.join(term(x).n3() for x in triple) + ' .' for triple in fragment]
            if not fragment or not bool(delivered.query('ASK { ' + '\n'.join(triples) + ' }')):
                return False
    return bool(fragments)


def h1_h2_h11():
    run = checkpoint()
    shown = copy.deepcopy(artifact(run))
    identifier = g.pending(run)['interaction_id']
    bound = run.state['review_interaction_bindings'][identifier]['presented']
    suspended = run.state
    reply = response(run)
    check('H1 post-composition question and binding digests', run.result is None
          and shown['composition'] == 'COMPOSED' and shown['localization'] == 'LOCALIZED'
          and all(f['shape_iri'].startswith(a.SHAPES) and 'req-' not in f['text'] for f in shown['fragments'])
          and bound['document_sha256'] == shown['document_sha256']
          and all(re.fullmatch('[0-9a-f]{64}', bound[k]) for k in ('document_sha256', 'artifact_sha256'))
          and bound['composition'] == shown['composition'] and bound['localization'] == shown['localization']
          and bound['fragment_ids'] == [f['fragment_id'] for f in shown['fragments']])
    g.answer(run, action='confirm')
    check('H1 fragments are subgraphs of the unchanged CONFIRM delivery', fragments_in(shown['fragments'], run.result.shape))
    automatic = a.term_run()
    resolutions = run.state['review_resolutions']
    check('H2 CONFIRM READY, attributed document, automatic constraints preserved', run.result.status == 'READY'
          and len(resolutions) == 1 and resolutions[0]['response'] == 'CONFIRMED'
          and resolutions[0]['presented_document_sha256'] == shown['document_sha256']
          and isomorphic(a.anonymous(a.delivered(run)), a.anonymous(a.delivered(automatic))))
    before = copy.deepcopy(resolutions)
    calls = r.calls(run)
    check('H11 duplicate response refused without resolution or model calls',
          refused(lambda: run.system.resume_with_interaction(suspended, reply), 'interaction_consumed')
          and run.state['review_resolutions'] == before and r.calls(run) == calls)


def h3_h4():
    run = checkpoint()
    shown = copy.deepcopy(artifact(run))
    automatic = a.term_run()
    old_paths = set(a.delivered(automatic).objects(None, SH.path))
    check('H3 presented fragment truthfully shows old term', fragments_in(shown['fragments'], automatic.result.shape)
          and any(str(path).split('#')[-1] in f['text'] for path in old_paths for f in shown['fragments']))
    old_review = r.reviews(automatic)[0]
    g.answer(run, option_id='H1')
    built, _ = a.internal(run)
    check('H3 CORRECT uses owner, regenerates valid contactPhone, retires stale Review', run.result.status == 'READY'
          and {str(x) for x in a.delivered(run).objects(None, SH.path)} == {a.s.EX + 'contactPhone'}
          and all(v['status'] == 'VALID' for v in run.state['constraint_validations'])
          and not run.result.details.get('reviews') and a.stale(old_review, built)
          and run.state['review_resolutions'][0]['response'] == 'CORRECTED')
    run = checkpoint()
    original = a.anonymous(a.delivered(a.term_run()))
    g.answer(run, action='decline')
    check("H4 I DON'T KNOW delegates, never repeats, invents no constraint", run.result.status == 'READY'
          and r.decisions(run)[0]['reason'] == 'USER_DELEGATED'
          and run.state['review_resolutions'][0]['response'] == 'DELEGATED'
          and len(run.state['interaction_history']) == 1 and not g.pending(run)
          and isomorphic(original, a.anonymous(a.delivered(run))))


def h5():
    original, fresh = checkpoint(), checkpoint()
    record = json.loads(json.dumps(suspended_state_record(original.state, system=original.system)))
    restored = restore_suspended_state(record, system=fresh.system)
    check('H5 JSON round trip preserves artifact, bindings and nonempty plans',
          restored['pending_interaction'] == original.state['pending_interaction']
          and restored['review_interaction_bindings'] == original.state['review_interaction_bindings']
          and bool(restored['composition_plans']) and restored['composition_plans'] == original.state['composition_plans'])
    bad = copy.deepcopy(restored)
    iid = g.pending(original)['interaction_id']
    bad['review_interaction_bindings'][iid]['presented']['artifact_sha256'] = '0' * 64
    check('H5 tampered artifact digest refused as stale after persistence',
          refused(lambda: fresh.system.resume_with_interaction(bad, response(original)), 'stale_interaction'))
    bad = copy.deepcopy(original.state)
    bad['review_interaction_bindings'][iid]['presented']['artifact_sha256'] = '0' * 64
    check('H5 in-memory tampering refused atomically',
          refused(lambda: original.system.resume_with_interaction(bad, response(original)), 'stale_interaction')
          and not bad.get('review_resolutions'))
    expected, _ = original.system.resume_with_interaction(original.state, response(original))
    actual, state = fresh.system.resume_with_interaction(restored, response(original))
    check('H5 untampered persisted state resumes to identical delivered bytes',
          actual.status == expected.status == 'READY' and actual.shape == expected.shape
          and state['review_resolutions'][0]['presented_document_sha256'] == artifact(original)['document_sha256'])


def h14_accounting_feedback():
    run = checkpoint()
    before = len(run.models['document_composer'].calls)
    # The automatic prefix and this final checkpoint each composed once.
    log = run.state['model_call_log']
    role_calls = [x for x in log if x.get('role') == 'document_composer']
    # Budget includes every instrumented call, including the checkpoint compose.
    check('H14 checkpoint calls charged to run budget',
          run.state['budget_usage']['run']['model_calls'] == len(log)
          and len(role_calls) == before
          and role_calls[-1]['node'] == 'compose_document'
          and len(log) == sum(len(m.calls) for m in run.models.values()))
    bound = copy.deepcopy(next(iter(run.state['review_interaction_bindings'].values())))
    review_calls = sum(x['component'] == 'review_agent' for x in log)
    g.answer(run, action='confirm')
    feedback = run.result.details['review_feedback'][0]
    check('H14 feedback preserves decision-time, excludes artifact text, correctness unknown',
          feedback['decision_time'] == bound['decision_time']
          and 'fragments' not in json.dumps(feedback)
          and run.state['constraints'][0]['text'] not in json.dumps(feedback)
          and feedback['label']['correctness'] == 'UNKNOWN'
          and sum(x['component'] == 'review_agent' for x in run.state['model_call_log']) == review_calls == 0
          and len(run.models['document_composer'].calls) >= before)


def h6():
    for label, build in [('term', a.term_run), ('target', a.target_run), ('value', a.value_run)]:
        left, right = build(), build()
        check('H6 AUTOMATIC ' + label + ': no pause/plans, deterministic delivery', left.result is not None
              and not g.pending(left) and not left.state.get('interaction_history')
              and 'composition_plans' not in left.state and left.result.shape == right.result.shape
              and isomorphic(a.delivered(left), a.delivered(right)))


def h7():
    item = d.contribution('C1', 'ROOT a sh:NodeShape ; sh:targetClass ex:Book ; sh:property '
                          '[ sh:path ex:pages ; sh:minCount 1 ] .')
    model, plans = PlanComposer(), {}
    agent = DocumentComposerAgent(lambda: model)
    args = ([item], '', d.NS, item.graph.serialize(format='turtle'))
    first, one = agent.compose(*args, plans=plans)
    count = len(model.calls)
    second, two = agent.compose(*args, plans=plans)
    check('H7 identical inputs reuse accepted plan without model call', first is not None and second is not None
          and one['attempts'] == 1 and two['attempts'] == 0 and two.get('reused_plan') in plans
          and len(model.calls) == count and isomorphic(first.graph, second.graph) and first.iri_map == second.iri_map)
    changed, three = agent.compose([replace(item, partition='Review')], *args[1:], plans=plans)
    check('H7 changed partition is composed afresh', changed is not None and three['attempts'] == 1
          and not three.get('reused_plan') and len(model.calls) == count + 1)
    # A resumed agent has a new factory, but the accepted plan is durable data.
    # PRODUCTION DEFECT: _model_or_error currently returns NO_MODEL before looking
    # in plans. A valid cached plan should still pass deterministic acceptance.
    restored_plans = json.loads(json.dumps(plans))
    cold = DocumentComposerAgent(lambda: None)
    cached, cold_record = cold.compose(*args, plans=restored_plans)
    print('H13 evidence: cached plans=' + str(len(restored_plans)) + ', cold error='
          + json.dumps(cold_record['error']), flush=True)
    check('H13 regression (defect found by the review, fixed 2026-11-27): a persisted accepted plan is reused when the model is unavailable',
          cached is not None and cold_record['attempts'] == 0
          and cold_record.get('reused_plan') in restored_plans
          and isomorphic(first.graph, cached.graph) and first.iri_map == cached.iri_map)
    # Same payload, changed acceptance: a cached plan must be judged again.
    rejected, four = agent.compose(*args, plans=plans, accept=lambda _: [{'code': 'test_reject', 'message': 'reject'}])
    check('H7 reused plan is rejudged against current acceptance', rejected is None and not four.get('reused_plan')
          and four['attempts'] > 0 and four['error'] is not None)


def h8():
    valid = copy.deepcopy(checkpoint().state['pending_interaction'])
    validate_pending_interaction(valid)
    mutations = [('LOCALIZED empty', lambda x: x.update(fragments=[])),
                 ('NOT_LOCALIZED populated', lambda x: x.update(localization='NOT_LOCALIZED')),
                 ('unknown composition', lambda x: x.update(composition='OTHER')),
                 ('unknown localization', lambda x: x.update(localization='OTHER')),
                 ('bad digest', lambda x: x.update(document_sha256='xyz'))]
    for label, mutate in mutations:
        bad = copy.deepcopy(valid)
        mutate(bad['request']['evidence']['artifact'])
        check('H8 rejects ' + label, refused(lambda: validate_pending_interaction(bad)))
    # Start with a valid non-review request so rejection specifically exercises artifact admission.
    nonreview = g.hitl(a.Run(g.term_kit(), ontology=a.p.EXTRA, grounder=[a.p.contact_gap('C1.M2')]))
    bad = copy.deepcopy(nonreview.state['pending_interaction'])
    validate_pending_interaction(bad)
    bad['request']['evidence']['artifact'] = valid['request']['evidence']['artifact']
    check('H8 rejects artifact on clarify_term', refused(lambda: validate_pending_interaction(bad)))
    del valid['request']['evidence']['artifact']
    check('H8 legacy evidence accepted', validate_pending_interaction(valid) == valid)


def h9_h10():
    with patch('text2shacl.review.presentation.fragment_candidates', side_effect=NotLocalized('test')):
        run = checkpoint()
    check('H9 NOT_LOCALIZED still asks without fragments', run.result is None
          and artifact(run)['localization'] == 'NOT_LOCALIZED' and artifact(run)['fragments'] == [])
    g.answer(run, action='confirm')
    check('H9 unlocalized answer succeeds', run.result.status == 'READY')
    def broken():
        run = a.term_run()
        run.models['document_composer'] = PlanComposer(fallback=lambda *_: (_ for _ in ()).throw(RuntimeError('scripted failure')))
        return run
    run = checkpoint(broken)
    shown = copy.deepcopy(artifact(run))
    check('H10 failed composer yields answerable UNCOMPOSED artifact', run.result is None
          and shown['composition'] == 'UNCOMPOSED' and shown['localization'] == 'LOCALIZED'
          and all(f['localization'] == 'EXACT' for f in shown['fragments']))
    g.answer(run, action='confirm')
    check('H10 fallback fragments are in actual uncomposed delivery', run.result.status == 'READY'
          and fragments_in(shown['fragments'], run.result.shape))


def h12():
    def two():
        kit = g.value_kit()
        return a.p.execute(a.composed(a.Run(g.term_kit(), kit, ontology=a.p.EXTRA,
            grounder=[a.p.contact_gap('C1.M2'), a.p.value_gap('adequate'), a.p.has_property,
                      lambda m: a.p.compared(m, '100'), a.p.has_property])))
    run = checkpoint(two)
    first = copy.deepcopy(g.pending(run))
    first_binding = copy.deepcopy(run.state['review_interaction_bindings'][first['interaction_id']])
    check('H12 two actionable final decisions exist', len([x for x in run.state['uncertainty_decisions']
          if x['outcome'] == 'REVIEW']) == 2 and first['constraint_id'] == 'C1')
    g.answer(run, option_id='H1')
    second = copy.deepcopy(g.pending(run))
    # Recreate what the second checkpoint would deliver now using its saved plans.
    plans = run.state['composition_plans']
    agent = DocumentComposerAgent(lambda: run.models['document_composer'])
    def composer(items, guidance, namespace, turtle, accept=None, ontology=None):
        return agent.compose(items, guidance.text, namespace, turtle, accept=accept, ontology=ontology,
                             user_instructions=guidance.user_instructions, plans=plans)
    delivered = run.system._result(run.state, present=None, composer=composer)
    check('H12 second artifact recomputed after correction, current document digest and fresh fragments',
          second['constraint_id'] == 'C2' and second['interaction_id'] != first['interaction_id']
          and second['evidence']['artifact']['document_sha256'] != first['evidence']['artifact']['document_sha256']
          and second['evidence']['artifact']['document_sha256'] == hashlib.sha256(delivered.shape.encode()).hexdigest()
          and fragments_in(second['evidence']['artifact']['fragments'], delivered.shape))
    g.answer(run, action='confirm')
    bindings = list(run.state['review_interaction_bindings'].values())
    check('H12 completes, issues never repeated, first binding unchanged', run.result.status == 'READY'
          and len(run.state['interaction_history']) == 2 and len(bindings) == 2
          and len({b['issue_key'] for b in bindings}) == 2
          and run.state['review_interaction_bindings'][first['interaction_id']] == first_binding)


def main():
    for test in (h1_h2_h11, h3_h4, h5, h6, h7, h8, h9_h10, h12, h14_accounting_feedback):
        try:
            test()
        except Exception:
            check(test.__name__ + ' unexpected exception (investigate test/production)', False)
            traceback.print_exc()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == '__main__':
    sys.exit(main())
