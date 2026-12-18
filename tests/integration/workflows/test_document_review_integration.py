"""Joint integration of the composed document with review sensitivity, Assumptions, Reviews and HITL.

Each suite of A runs without the uncertainty policy's choices, and most of B's run without a Composer. This one runs
both on the same scripted runs: a composed document with no Review, with unresolved Reviews and with accepted internal
Assumptions; seven sensitivities on the same decisions; CONFIRM / CORRECT / I DON'T KNOW at the final checkpoint followed
by composition; a non-admissible open gap; a disjunction the Composer must keep; Review anchors after composition and
after a correction; restart from a persisted state; a Composer failure and a ReviewAgent failure.

    python -B tests/integration/workflows/test_document_review_integration.py

Scripted models only: nothing here measures a real model.
"""
import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.integration.workflows.test_generalized_hitl as g  # noqa: E402
import tests.support.workflow as s  # noqa: E402
import tests.integration.workflows.test_review_sensitivity as r  # noqa: E402
import tests.integration.workflows.test_semantic_completion_pipeline as p  # noqa: E402
from tests.support.composer_models import PlanComposer  # noqa: E402
from tests.support.workflow import Run  # noqa: E402

from rdflib import BNode, Graph, URIRef  # noqa: E402
from rdflib.compare import isomorphic  # noqa: E402
from rdflib.namespace import SH  # noqa: E402

from text2shacl.review.presentation import present_review, review_source  # noqa: E402
from text2shacl.runtime.run_state import restore_suspended_state, suspended_state_record  # noqa: E402

CHECKS = []
LEVELS = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
SHAPES = 'http://example.org/shapes/'


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def composed(run, composer=None):
    run.models['document_composer'] = composer if composer is not None else PlanComposer()
    return run


def composition(run):
    return (run.result.details or {}).get('document_composition') or {}


def delivered(run):
    return Graph().parse(data=run.result.shape, format='turtle')


def anonymous(graph):
    """The graph with every public shape IRI made a blank node: the constraints, whatever the shapes are named."""
    names = {}

    def node(term):
        if isinstance(term, URIRef) and str(term).startswith(SHAPES):
            return names.setdefault(term, BNode())
        return term
    out = Graph()
    for triple in graph:
        out.add(tuple(node(t) for t in triple))
    return out


def internal(run):
    """Text2SHACL's internal per-constraint graphs of the run (what every check and Review anchor reads), as one graph."""
    built = run.system._review(run.state, False, '', False)
    union = Graph()
    for graph in built['graphs'].values():
        union += graph
    return built, union


def leaks(run):
    text = run.result.shape or ''
    shown = json.dumps([x.get('comment') for x in (run.result.details or {}).get('reviews') or []])
    return [w for w in r.LEAKS if w in text or w in shown]


def term_run(**options):
    return p.execute(composed(Run(g.term_kit(), ontology=p.EXTRA,
                                  grounder=[p.contact_gap("C1.M2"), p.has_property, p.has_property])), **options)


def target_run(**options):
    return p.execute(composed(Run(p.kit("Must have pages.", ("pages", "PROPERTY", s.PAGES, s.DATATYPE)),
                                  grounder=[p.has_property])), **options)


def value_run(**options):
    links = (("pages", "PROPERTY", s.PAGES, s.DATATYPE),)
    return p.execute(composed(Run(p.book("Every Book must have an adequate number of pages.", *links),
                                  grounder=[p.value_gap("adequate"), lambda m: p.compared(m, "100")])), **options)


def mention_run(**options):
    return p.execute(composed(Run(r.mention_kit(), ontology=p.EXTRA, grounder=[p.has_property])), **options)


def clean_run(**options):
    return p.execute(composed(Run(s.CORE)), **options)


def mention_hitl(**options):
    return g.hitl(composed(Run(r.mention_kit(), ontology=p.EXTRA, grounder=[p.has_property, p.has_property])),
                  **options)


def open_gap_run(**options):
    gap = {"status": "SEMANTIC_GAP", "gaps": [{"kind": "MISSING_VALUE", "phrase": "adequate",
                                                "parameter": {"datatype": "INTEGER"}, "proposed_value": None,
                                                "detail": "no threshold is written"}]}
    links = (("pages", "PROPERTY", s.PAGES, s.DATATYPE),)
    return p.execute(composed(Run(p.book("Every Book must have an adequate number of pages.", *links),
                                  grounder=[copy.deepcopy(gap) for _ in range(4)])), **options)


def either(messages):
    """A disjunction of two cardinalities (a complex structure the Composer must keep as an sh:or)."""
    refs = [t['ref'] for t in p.grounder_input(messages)['authorized_terms']
            if set(t.get('entity_types') or ()) & {'object_property', 'datatype_property', 'property'}]
    return {"status": "GROUNDED", "expression": {"kind": "LOGICAL", "operator": "OR", "operands": [
        {"kind": "CARDINALITY", "min_count": 1, "path": [{"property": refs[0]}]},
        {"kind": "CARDINALITY", "min_count": 1, "path": [{"property": refs[1]}]}]}}


def either_run(**options):
    kit = p.book("Every Book must have pages or a verified author.", ("pages", "PROPERTY", s.PAGES, s.DATATYPE),
                 ("author", "PROPERTY", s.AUTHOR, s.OBJECT), ("verified", "PROPERTY", None, ()))
    return p.execute(composed(Run(kit, ontology=p.EXTRA, grounder=[either])), **options)


def anchors_delivered(run):
    """Every anchored shape of every Review, where the composition says it is in the delivered document, is there."""
    graph, mapped = delivered(run), composition(run).get('review_anchor_shapes') or {}
    subjects = {str(x) for x in graph.subjects() if isinstance(x, URIRef)}
    return bool(mapped) and all(iri is None or iri in subjects or not str(iri).startswith(SHAPES)
                                for anchors in mapped.values() for iri in anchors.values()) \
        and set(mapped) == {x['review_id'] for x in run.result.details.get('reviews') or []}


# -- 1-3: composed documents with no Review, unresolved Reviews, accepted internal Assumptions -------------------------

def documents():
    clean = clean_run()
    check('I1. composed, no Review: READY, COMPOSED, only the plain READY header, no Review record',
          clean.result.status == 'READY' and composition(clean).get('status') == 'COMPOSED'
          and [x for x in clean.result.shape.splitlines() if x.startswith('#')]
          == ['# Text2SHACL status: READY (all applicable automatic Text2SHACL checks passed)']
          and not clean.result.details.get('reviews') and 'review_audit' not in clean.result.details)

    reviewed = mention_run()
    shown = reviewed.result.details.get('review_presentations') or []
    check('I2. composed, unresolved Review (omitted mention, s 1.0): REVIEW_REQUIRED, COMPOSED, one status line, the '
          'Review anchored in the delivered document, presented by template with its fragment',
          reviewed.result.status == 'REVIEW_REQUIRED' and composition(reviewed).get('status') == 'COMPOSED'
          and sum(x.startswith('# REVIEW_REQUIRED:') for x in reviewed.result.shape.splitlines()) == 1
          and anchors_delivered(reviewed)
          and [(x['status'], x['presenter']) for x in shown] == [('PRESENTED', 'TEMPLATE')] and shown[0]['fragment_ids'])
    low = mention_run(review_sensitivity=0.0)
    check('I2b. the omitted mention stays a Review at s 0.0 in the composed document too (MISSING_SEMANTICS)',
          low.result.status == 'REVIEW_REQUIRED' and [x['kind'] for x in low.result.details['reviews']]
          == ['UNREPRESENTED_MENTION'] and anchors_delivered(low)
          and [(d['outcome'], d['not_assumable']) for d in r.decisions(low)] == [('REVIEW', 'MISSING_SEMANTICS')])

    assumed, reviewed = term_run(review_sensitivity=0.0), term_run()
    check('I3. composed, accepted internal Assumption (s 0.0): READY, COMPOSED, provisional 1, the plain READY header '
          'only, no Review partition, no anchor map, nothing of the Assumption in the Turtle or result Reviews',
          assumed.result.status == 'READY' and composition(assumed).get('status') == 'COMPOSED'
          and assumed.result.details.get('provisional_decisions') == 1
          and [x for x in assumed.result.shape.splitlines() if x.startswith('#')]
          == ['# Text2SHACL status: READY (all applicable automatic Text2SHACL checks passed)']
          and all(gr['partition'] == '' for gr in composition(assumed)['groups'])
          and 'review_anchor_shapes' not in composition(assumed) and not leaks(assumed)
          and 'semantic_assumption' not in assumed.result.shape)
    check('I3b. the same decision at s 1.0 is a Review in the Review partition; the constraints are the same '
          '(composed graphs isomorphic once shape names are ignored; the internal graphs identical)',
          reviewed.result.status == 'REVIEW_REQUIRED'
          and any(gr['partition'] == 'Review' for gr in composition(reviewed)['groups'])
          and isomorphic(anonymous(delivered(assumed)), anonymous(delivered(reviewed)))
          and isomorphic(internal(assumed)[1], internal(reviewed)[1]))


# -- 4: seven sensitivities on the same decisions -----------------------------------------------------------------------

def sensitivities():
    runs = {name: {level: build(review_sensitivity=level) for level in LEVELS}
            for name, build in (('term', term_run), ('target', target_run), ('value', value_run),
                                ('mention', mention_run))}
    counts = {name: [len(by[level].result.details.get('reviews') or []) for level in LEVELS] for name, by in runs.items()}
    check('I4. Reviews never decrease as the sensitivity rises (7 levels, 4 decisions, composed runs): '
          + json.dumps(counts), all(c == sorted(c) for c in counts.values()))
    check('I4b. every level composes (COMPOSED) and the constraints never change with the sensitivity',
          all(composition(by[level]).get('status') == 'COMPOSED' for by in runs.values() for level in LEVELS)
          and all(isomorphic(anonymous(delivered(by[level])), anonymous(delivered(by[1.0])))
                  and isomorphic(internal(by[level])[1], internal(by[1.0])[1]) for by in runs.values() for level in LEVELS))
    check('I4c. the status follows the Reviews: READY exactly when no Review is left, REVIEW_REQUIRED otherwise; no '
          'Assumption, risk or sensitivity in any composed document',
          all((by[level].result.status == 'READY') == (not by[level].result.details.get('reviews'))
              and by[level].result.status in ('READY', 'REVIEW_REQUIRED') and not leaks(by[level])
              for by in runs.values() for level in LEVELS))
    check('I4d. at s 1.0 every admitted decision is a Review, as before the policy (no accepted Assumption)',
          all(not by[1.0].state.get('accepted_assumption_ids') and by[1.0].result.status == 'REVIEW_REQUIRED'
              for by in runs.values()))


# -- 5-7, 10: the final checkpoint followed by composition; anchors after composition and after a correction ------------

def checkpoint():
    confirm = r.at_checkpoint(lambda: term_run())
    composer = confirm.models['document_composer']
    before = len(composer.calls)
    request = g.pending(confirm)
    # Deliberate contract change (2026-11-27):
    # this check said the checkpoint paused before any document; the question is now asked over the composed document.
    artifact = request['evidence'].get('artifact') or {}
    check('I5. the checkpoint pauses before any result, over the composed document: no result, the question shows the '
          'decision\'s fragment as delivered (public shape name, COMPOSED, LOCALIZED), no further Composer call while '
          'suspended',
          confirm.result is None and request['request_type'] == 'confirm_review' and len(composer.calls) == before
          and artifact.get('composition') == 'COMPOSED' and artifact.get('localization') == 'LOCALIZED'
          and all(f['shape_iri'].startswith(SHAPES) and 'req-' not in f['text'] for f in artifact['fragments']))
    g.answer(confirm, action='confirm')
    check('I5b. CONFIRM then composition: READY, COMPOSED once (one Composer call), plain header, no provisional '
          'decision (a person confirmed it), the document is the automatic one\'s constraints',
          confirm.result.status == 'READY' and composition(confirm).get('status') == 'COMPOSED'
          and len(composer.calls) == before + 1 and 'provisional_decisions' not in confirm.result.details
          and [x for x in confirm.result.shape.splitlines() if x.startswith('#')]
          == ['# Text2SHACL status: READY (all applicable automatic Text2SHACL checks passed)']
          and isomorphic(anonymous(delivered(confirm)), anonymous(delivered(term_run()))))

    correct = r.at_checkpoint(lambda: term_run())
    old = r.reviews(term_run())[0]
    g.answer(correct, action='select', option_id='H1')
    paths = {str(o) for o in delivered(correct).objects(None, SH.path)}
    check('I6. CORRECT then regeneration and composition: READY, COMPOSED, the delivered document has the person\'s '
          'term (contactPhone) and not the replaced one, validated VALID, no Review left',
          correct.result.status == 'READY' and composition(correct).get('status') == 'COMPOSED'
          and paths == {s.EX + 'contactPhone'}
          and [v['status'] for v in correct.state['constraint_validations']] == ['VALID']
          and not correct.result.details.get('reviews'))
    built, union = internal(correct)
    check('I10. after the correction no stale Review or anchor remains, and the old Review\'s source no longer serves '
          'its fragment (STALE_SOURCE): a Review never shows a fragment that is not in force',
          not correct.result.details.get('reviews')
          and 'review_anchor_shapes' not in composition(correct)
          and stale(old, built))

    delegated = r.at_checkpoint(lambda: term_run())
    g.answer(delegated, action='decline')
    decision = r.decisions(delegated)[0]
    check('I7. I DON\'T KNOW then an admissible Assumption: READY, COMPOSED, provisional 1, USER_DELEGATED with the '
          'person\'s answer in its record (provenance), nothing of it in the Turtle',
          delegated.result.status == 'READY' and composition(delegated).get('status') == 'COMPOSED'
          and delegated.result.details.get('provisional_decisions') == 1 and decision['reason'] == 'USER_DELEGATED'
          and decision['review_answers'] and decision['review_answers'][0]['response'] == 'DELEGATED'
          and not leaks(delegated))


def stale(review, built):
    """The Review's fragment is not served from the run's graphs in force: no source, or a STALE_SOURCE presentation."""
    try:
        source = review_source(review, built['items'], built['graphs'])
    except Exception:
        source = None
    if not source:
        return True
    record = present_review(review, source, None, state={}, prefixes=built['prefixes'])
    return record['status'] == 'UNAVAILABLE' and record['failure_reason'] == 'STALE_SOURCE'


# -- 8-9: a non-admissible open gap; a disjunction the Composer keeps --------------------------------------------------

def protected():
    gaps = {level: open_gap_run(review_sensitivity=level) for level in (0.0, 1.0)}
    assessed = {level: policy_of(x) for level, x in gaps.items()}
    check('I8. a non-admissible open gap (no value proposed): the same result at s 0.0 and 1.0 (FAILED, its Review), '
          'never an Assumption (the policy finds it not assumable at both levels), nothing composed from an absent artifact',
          all(x.result.status == 'FAILED' and [v['kind'] for v in x.result.details['reviews']] == ['INTERPRETATION']
              and not x.state.get('accepted_assumption_ids') and 'assumed' not in x.result.details['review_audit']
              and composition(x).get('status') != 'COMPOSED' for x in gaps.values())
          and all(a and all(d['outcome'] == 'REVIEW' and d['reason'] == 'NOT_ASSUMABLE' and d['not_assumable'] for d in a)
                  for a in assessed.values()))
    complex_ = either_run()
    graph = delivered(complex_)
    lifted = [n for n in composition(complex_).get('normalizations') or ()
              if n.get('rule') == 'conjunction_to_property' and n.get('status') == 'APPLIED']
    check('I9. a disjunction with an unresolved Review: COMPOSED, the sh:or kept with its two operands, not '
          'consolidated into a conjunction, the Review anchored in the delivered document',
          complex_.result.status == 'REVIEW_REQUIRED' and composition(complex_).get('status') == 'COMPOSED'
          and len(list(graph.objects(None, SH['or']))) == 1 and not lifted and anchors_delivered(complex_)
          and isomorphic(anonymous(graph), anonymous(delivered(either_run()))))


def policy_of(run):
    """The policy's decisions on the run's admitted issues, recomputed by admission itself (a run with no material
    Assumption records none in its details: finding F2)."""
    from text2shacl.review.semantic_reviews import admit_reviews
    built = run.system._review(run.state, False, '', False)
    _, audit = admit_reviews(run.state, built['items'], graphs=built['graphs'],
                             in_force_sha=run.system._in_force_sha(run.state), prefixes=built['prefixes'])
    return audit['decisions']


# -- 11: restart from a persisted state ----------------------------------------------------------------------------------

def restart():
    original, fresh = mention_hitl(), mention_hitl()
    record = json.loads(json.dumps(suspended_state_record(original.state, system=original.system)))
    restored = restore_suspended_state(record, system=fresh.system)
    response = {'interaction_id': g.pending(original)['interaction_id'], 'action': 'confirm', 'option_id': None,
                'note': None}
    a, _ = original.system.resume_with_interaction(original.state, response)
    b, _ = fresh.system.resume_with_interaction(restored, response)
    check('I11. the final checkpoint persisted to JSON and resumed by a fresh system: the same READY composed document '
          '(bytes) and composition record as the in-process resume',
          a.status == b.status == 'READY' and a.shape.encode() == b.shape.encode()
          and (a.details.get('document_composition') or {}).get('status') == 'COMPOSED'
          and json.dumps(a.details['document_composition'], sort_keys=True)
          == json.dumps(b.details['document_composition'], sort_keys=True))


# -- 12: a Composer failure; a ReviewAgent failure ----------------------------------------------------------------------

def failures():
    broken = p.execute(composed(Run(r.mention_kit(), ontology=p.EXTRA, grounder=[p.has_property]),
                                PlanComposer(fallback=RuntimeError('composer backend down'))))
    good = mention_run()
    check('I12. a Composer failure: the uncomposed document (FALLBACK), the same status, the same Reviews (ids, '
          'kinds, anchors), and the same constraints',
          composition(broken).get('status') == 'FALLBACK' and broken.result.status == good.result.status
          and [(x['review_id'], x['kind'], x['anchors']) for x in broken.result.details['reviews']]
          == [(x['review_id'], x['kind'], x['anchors']) for x in good.result.details['reviews']]
          and isomorphic(anonymous(delivered(broken)), anonymous(delivered(good)))
          and not composition(broken).get('review_anchor_shapes'))
    garbage = p.execute(composed(Run(r.mention_kit(), ontology=p.EXTRA, grounder=[p.has_property])),
                        review_presentation='MODEL')
    garbage_shown = garbage.result.details.get('review_presentations') or []
    check('I12b. a ReviewAgent failure (MODEL presentation, no usable reply): the presentation is UNAVAILABLE, the '
          'Review keeps its code-written comment, and the status, document and Reviews are those of the template run',
          garbage_shown and all(x['status'] == 'UNAVAILABLE' for x in garbage_shown)
          and garbage.result.status == good.result.status and garbage.result.shape == good.result.shape
          and [(x['review_id'], x['kind'], x['comment']) for x in garbage.result.details['reviews']]
          == [(x['review_id'], x['kind'], x['comment']) for x in good.result.details['reviews']])


def main():
    documents()
    sensitivities()
    checkpoint()
    protected()
    restart()
    failures()
    passed = sum(CHECKS)
    print(f"\n{passed}/{len(CHECKS)} checks passed")
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == '__main__':
    sys.exit(main())
