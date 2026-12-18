"""the HITL draft fallback (R3)
binds a term only with evidence of meaning, never authorizes a property ranked against the whole constraint, and the
unresolved mention's gap Review carries bounded suggestions (none selected), also beside a partial draft. Scripted
models only.

    python tests/unit/generation/test_r3_term_evidence.py

Written by review from review contract; completed and fixed by review (the partial-draft fixture).
"""
import contextlib
import copy
import json
import logging
import os
import sys
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))
import tests.integration.workflows.test_semantic_completion_pipeline as p  # noqa: E402
import tests.support.workflow as s  # noqa: E402
from text2shacl.workflows.full import workflow as runtime# noqa: E402
from text2shacl.understanding.linking.decision import LinkSelectionError, MAX_COMPLETION_CANDIDATES  # noqa: E402
from text2shacl.review.semantic_reviews import decision_key, issue_key, validate_params  # noqa: E402
from text2shacl.runtime.run_state import _decode, _encode  # noqa: E402
from rdflib import SH, URIRef  # noqa: E402
from text2shacl.review import semantic_reviews as reviews_module# noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


@contextlib.contextmanager
def force_r3():
    """Refuse R1 at its own seam so supported mappings really exercise R3."""
    original = runtime.best_effort_link
    def bind(*args, **kwargs):
        if 'considered' in kwargs:
            raise LinkSelectionError('test', 'R1 deliberately abstains to exercise R3')
        return original(*args, **kwargs)
    with patch.object(runtime, 'best_effort_link', bind):
        yield


def reviews(run):
    return [r for r in run.details.get('reviews') or [] if r['reason_code'] == 'UNAUTHORIZED_MENTION']


def unsupported(ontology=p.EXTRA, draft=None):
    run = s.Run(p.book('Every Book must have an emergency contact.',
                      ('emergency contact', 'PROPERTY', None, ())),
                ontology=ontology, grounder=[p.term_gap('C1.M2')])
    if draft:
        run.script('hitl_draft_fallback', draft, draft)
    return p.execute(run)


def supported_r3_mapping_still_binds():
    for phrase, gap in [('contact email', p.term_gap('C1.M2')),
                        ('emergency contact', p.nominating('C1.M2', p.EX + 'contactEmail'))]:
        with force_r3():
            run = p.execute(s.Run(p.book(f'Every Book must have a {phrase}.',
                          (phrase, 'PROPERTY', None, ())), ontology=p.EXTRA, grounder=[gap]))
        terms = p.assumptions(run, 'TERM')
        link = run.state['ontology_linking_results'][0]['links'][-1]
        checks = run.state['ontology_linking_results'][0]['decisions'][-1]['policy_checks']
        check('supported R3 binds with existing revision and FALLBACK_TERM bookkeeping: ' + phrase,
              link['outcome'] == 'linked' and link['revision'] == 2 and len(terms) == 1
              and terms[0]['basis']['origin'] == 'FALLBACK_TERM'
              and any(c['rule_id'].startswith('best_effort_evidence:') for c in checks))


def unsupported_r3_candidate_stays_unresolved():
    run = unsupported()
    gap = reviews(run)
    check('unsupported candidate stays no_link; no fallback revision, TERM or selected_term',
          run.state['ontology_linking_results'][0]['links'][-1]['outcome'] == 'no_link'
          and not p.assumptions(run, 'TERM') and not run.state.get('link_revision_log')
          and len(gap) == 1 and 'selected_term' not in gap[0]['params'])
    check('multiple candidates include rank one and remain explicitly unselected',
          [c['iri'] for c in gap[0]['params']['candidates']] == [p.EX+'contactEmail', p.EX+'contactPhone']
          and 'Suggestions, none selected' in gap[0]['comment'])
    check('AUTOMATIC never pauses or adds interaction history',
          run.result.status == 'FAILED' and not run.state.get('pending_interaction')
          and not run.state.get('interaction_history'))
    check('unresolved gap has NOT_GENERATED materiality and R3 unresolved trace',
          gap[0]['materiality']['contribution'] == 'NOT_GENERATED'
          and any(e['node'] == 'hitl_draft_fallback' and e['outcome'] == 'completion_gap_unresolved'
                  for e in run.state['execution_trace']))
    # Ranking/labels/count are display only and cannot redefine the issue.
    params = copy.deepcopy(gap[0]['params'])
    params['candidates'].reverse()
    params['candidates'][0]['label'] = 'changed display label'
    check('unresolved Review decision and issue identity stable under candidate reorder and labels',
          decision_key('UNREPRESENTED_MENTION', params) == decision_key('UNREPRESENTED_MENTION', gap[0]['params'])
          and issue_key('C1', 'UNREPRESENTED_MENTION', params) == gap[0]['issue_key'])
    check('run_state codec JSON roundtrip preserves candidate-bearing Review and old records',
          _decode(json.loads(json.dumps(_encode(gap[0])))) == gap[0]
          and _decode(_encode({'params': {'mention': params['mention'], 'reason': 'UNAUTHORIZED_MENTION'}}))
          == {'params': {'mention': params['mention'], 'reason': 'UNAUTHORIZED_MENTION'}})
    return run


def empty_supported_set_is_gap():
    ontology = s.PREFIXES + 'ex:Book a owl:Class ; rdfs:label "Book" .'
    run = unsupported(ontology)
    check('empty supported property set: FAILED gap, no exception or rdf:value escape',
          run.result.status == 'FAILED' and not p.paths(run) and not p.assumptions(run, 'TERM')
          and reviews(run)[0]['materiality']['contribution'] == 'NOT_GENERATED')


def partial_r3_preserves_gap_review():
    """A partial R3 draft (author presence) beside an unresolved property mention: the obligation it leaves out stays
    visible as its own Review, with unselected suggestions, anchored to the whole draft."""
    query = f'SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{s.AUTHOR}> ?a . }} }}'
    reply = {'status': 'DRAFTED', 'constraint_id': 'C1', 'select_query': query, 'used_iris': [s.AUTHOR],
             'summary': 'Author presence only.', 'uncertainties': []}
    run = p.execute(s.Run(p.book('Every Book must have an author and an emergency contact.',
                                 ('author', 'PROPERTY', s.AUTHOR, s.OBJECT), ('emergency contact', 'PROPERTY', None, ())),
                          ontology=p.EXTRA, grounder=[p.term_gap('C1.M3')]).script('hitl_draft_fallback', reply))
    gap = reviews(run)
    check('partial draft keeps the specific unresolved Review with suggestions and whole-draft anchors, no KeyError',
          run.result.status == 'REVIEW_REQUIRED' and len(gap) == 1 and gap[0]['anchors']
          and [c['iri'] for c in gap[0]['params']['candidates']] == [p.EX + 'contactEmail', p.EX + 'contactPhone']
          and 'selected_term' not in gap[0]['params'] and gap[0]['materiality']['contribution'] == 'HITL_DRAFT'
          and p.draft_review(run, 'BEST_EFFORT_DRAFT') and not p.assumptions(run, 'TERM'))
    check('  ... the wording says none was selected', 'none selected' in (gap[0].get('comment') or gap[0].get('text') or
                                                                           json.dumps(gap[0])))
    check('suggestions never enter delivered SHACL triples or SPARQL text',
          all(URIRef(p.EX+'contactEmail') not in t and URIRef(p.EX+'contactPhone') not in t for t in p.graph_of(run))
          and all(p.EX+c not in str(q) for q in p.graph_of(run).objects(None, SH.select)
                  for c in ('contactEmail', 'contactPhone')))
    with patch.object(runtime, 'R3_REQUIRES_EVIDENCE', False), patch.object(reviews_module, 'GAP_SUGGESTIONS', False):
        old = p.execute(s.Run(p.book('Every Book must have an author and an emergency contact.',
                                     ('author', 'PROPERTY', s.AUTHOR, s.OBJECT),
                                     ('emergency contact', 'PROPERTY', None, ())),
                              ontology=p.EXTRA, grounder=[p.term_gap('C1.M3')]).script('hitl_draft_fallback', reply))
    # (the legacy run then re-grounds over the bound term, which this script does not answer: only the binding is read)
    check('characterization: with the pre-R3 (switches off) the same run bound the unsupported rank-one candidate',
          [(a['basis']['origin'], a['decision']['term']['iri']) for a in p.assumptions(old, 'TERM')]
          == [('FALLBACK_TERM', p.EX + 'contactEmail')])


def whole_constraint_property_cannot_bypass_mention_gate():
    # The property is written elsewhere in the sentence, not in this mention.
    run = p.execute(s.Run(p.book('Every Book must have an emergency contact, unlike contact email.',
                    ('emergency contact', 'PROPERTY', None, ())), ontology=p.EXTRA,
                    grounder=[p.term_gap('C1.M2')]))
    check('whole-constraint property cannot bypass mention evidence gate',
          not p.assumptions(run, 'TERM') and not p.paths(run)
          and all(l['outcome'] == 'no_link' for l in run.state['ontology_linking_results'][0]['links'][1:]))


def bounded_candidates():
    ontology = p.EXTRA + '\n'.join(f'ex:contact{i} a owl:DatatypeProperty ; rdfs:label "contact option {i}" .'
                                      for i in range(MAX_COMPLETION_CANDIDATES + 4))
    run = unsupported(ontology)
    params = reviews(run)[0]['params']
    check('bounded candidates retain rank one and disclose total when truncated',
          len(params['candidates']) == MAX_COMPLETION_CANDIDATES
          and params['candidates_total'] == MAX_COMPLETION_CANDIDATES + 6)
    validate_params('UNREPRESENTED_MENTION', params, constraint_text=run.text, known_terms=p.catalog(ontology))
    changed = copy.deepcopy(params)
    changed.pop('candidates_total')
    changed['candidates'] = []
    check('candidate truncation does not affect unresolved decision identity',
          decision_key('UNREPRESENTED_MENTION', params) == decision_key('UNREPRESENTED_MENTION', changed))


def main():
    logging.disable(logging.CRITICAL)
    supported_r3_mapping_still_binds()
    unsupported_r3_candidate_stays_unresolved()
    empty_supported_set_is_gap()
    partial_r3_preserves_gap_review()
    whole_constraint_property_cannot_bypass_mention_gate()
    bounded_candidates()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == '__main__':
    sys.exit(main())
