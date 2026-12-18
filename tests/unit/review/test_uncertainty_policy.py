"""The uncertainty policy: admissibility, the deterministic risk
assessment, the sensitivity threshold and its boundaries, delegation, and the shared input builder.

    python -B tests/unit/review/test_uncertainty_policy.py

Pure functions over recorded evidence: no model, no run. The run-level behaviour (admission, status, HITL) is in
``test_review_sensitivity.py``.
"""
import copy
import itertools
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from rdflib import Graph, Namespace, RDF, RDFS, SH, URIRef  # noqa: E402

from text2shacl.review.uncertainty_policy import (  # noqa: E402
    ASSUMPTION, REVIEW, Ontology, assess, assumability, decide, outcome, policy_issue, threshold,
    validate_review_sensitivity)

CHECKS = []
EX = Namespace('http://example.org/onto#')
LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def ontology():
    g = Graph()
    g.add((EX.Term, RDF.type, URIRef('http://www.w3.org/2002/07/owl#Class')))
    g.add((EX.SubTerm, RDFS.subClassOf, EX.Term))
    g.add((EX.Other, RDF.type, URIRef('http://www.w3.org/2002/07/owl#Class')))
    g.add((EX.hasDeadline, RDFS.label, __import__('rdflib').Literal('has deadline')))
    g.add((EX.hasDeadline, RDFS.domain, EX.Term))
    g.add((EX.endDate, RDFS.label, __import__('rdflib').Literal('end date')))
    return g


def term(basis='NOMINATION_REVISION', source='CONTEXT_SUPPORTED', iri=EX.endDate, mention='closing day', role='property',
         **extra):
    issue = {'constraint_id': 'C1', 'kind': 'TERM_MAPPING', 'source_kind': 'ASSUMPTION', 'contribution': 'APPROVED_ARTIFACT',
             'params': {'selected_term': {'iri': str(iri), 'label': None}, 'role': role, 'selection_basis': basis,
                        'source': source, **({'mention': {'mention_id': 'C1.M1', 'text': mention}} if mention else {})},
             'target_classes': [str(EX.Term)], 'anchor_predicates': [str(SH.path)], 'dependent_constraints': 0}
    issue.update(extra)
    return issue


def target(strategy='T1', classes=1, **extra):
    issue = {'constraint_id': 'C1', 'kind': 'TARGET_SELECTION', 'source_kind': 'ASSUMPTION',
             'contribution': 'APPROVED_ARTIFACT', 'candidate_classes': classes,
             'params': {'target': {'kind': 'CLASS', 'iri': str(EX.Term), 'label': None}, 'strategy': strategy,
                        'source': 'AUTOMATIC_FALLBACK'}, 'anchor_predicates': [str(SH.targetClass)]}
    issue.update(extra)
    return issue


def value(basis='RESOLVED_GAP_VALUE', evidence=True):
    return {'constraint_id': 'C1', 'kind': 'VALUE_ASSUMPTION', 'source_kind': 'ASSUMPTION',
            'contribution': 'APPROVED_ARTIFACT', 'anchor_predicates': [str(SH.minInclusive)],
            'params': {'value': {'lexical_form': '30000', 'datatype': 'INTEGER'}, 'value_basis': basis,
                       'source': 'MODEL_INFERENCE', **({'evidence': [{'fact_id': 'F1', 'text': 'x'}]} if evidence else {})}}


def risk(issue):
    return assess(issue, ontology=ontology())


def scoring():
    o = ontology()
    strong = risk(term(basis='LINKER_DEGRADED_EXACT_LABEL', source='ONTOLOGY_SUPPORTED', iri=EX.hasDeadline,
                       mention='has deadline', alternatives_considered=0))
    check('R1. strong evidence, low ambiguity: STRONG / NONE / MEDIUM, the lowest risk of a path decision',
          strong['assumable'] and (strong['evidence'], strong['ambiguity'], strong['impact']) == ('STRONG', 'NONE', 'MEDIUM')
          and strong['risk'] == '2/7')
    weak = risk(term(basis='BEST_EFFORT', source='MODEL_INFERENCE', mention='closing day', alternatives_considered=0))
    check('R2. weak but admissible evidence (a model best effort, no label, no domain): WEAK, assumable',
          weak['assumable'] and weak['evidence'] == 'WEAK' and weak['risk'] == '4/7')
    many = risk(term(basis='BEST_EFFORT', source='MODEL_INFERENCE', alternatives_considered=3))
    one = risk(term(basis='BEST_EFFORT', source='MODEL_INFERENCE', alternatives_considered=1))
    check('R3. several plausible mappings: more candidates considered, higher ambiguity and risk',
          (weak['ambiguity'], one['ambiguity'], many['ambiguity']) == ('NONE', 'LOW', 'HIGH')
          and weak['points'] < one['points'] < many['points'])
    t1, t1_many, t3 = risk(target('T1', 1)), risk(target('T1', 3)), risk(target('T3', 1))
    check('R4. uncertain target selection: always HIGH impact; a weaker strategy or more linked classes, more risk',
          t1['impact'] == t1_many['impact'] == 'HIGH' and t1['points'] < t1_many['points'] and t1['points'] < t3['points'])
    path = risk(term())
    shaped = risk(term(anchor_predicates=[str(SH.targetClass)], role='class'))
    shared = risk(term(dependent_constraints=2))
    check('R5. high-impact decisions: a term deciding a target, or one other constraints share, is riskier',
          path['impact'] == 'MEDIUM' and shaped['impact'] == 'HIGH' and shared['impact'] == 'HIGH'
          and path['points'] < shaped['points'] and path['points'] < shared['points'])
    unknown = risk(term())
    check('R6. missing evidence is conservative: no record of the candidates considered counts as LOW, not NONE',
          unknown['ambiguity'] == 'LOW' and any('conservative' in n for n in unknown['notes']))
    no_classes = risk(target('T1', None))
    check('R6b. a target with no record of its candidate classes counts as HIGH ambiguity (conservative)',
          no_classes['ambiguity'] == 'HIGH')
    contradicted = risk(term(iri=EX.hasDeadline, mention='deadline', target_classes=[str(EX.Other)]))
    check('R7. contradictory evidence: a property whose declared domain admits none of the targets is not assumable',
          not contradicted['assumable'] and contradicted['not_assumable'] == 'CONTRADICTED_BY_ONTOLOGY'
          and decide(term(iri=EX.hasDeadline, target_classes=[str(EX.Other)]), 0.0, ontology=o)['outcome'] == REVIEW)
    sub = risk(term(iri=EX.hasDeadline, mention=None, target_classes=[str(EX.SubTerm)]))
    check('R7b. a target subclass of the declared domain fits it: supporting evidence, one level stronger',
          sub['assumable'] and sub['evidence'] == 'STRONG')
    label = risk(term(iri=EX.endDate, mention='End-Date'))
    check('R8. an exact label match (case, separators) is ontology evidence; a mere overlap is not',
          label['evidence'] == 'STRONG' and risk(term(iri=EX.endDate, mention='end of the date'))['evidence'] == 'MODERATE')
    check('R9. values: a value the text leaves open is HIGH ambiguity; cited facts make its evidence MODERATE',
          risk(value())['ambiguity'] == 'HIGH' and risk(value())['evidence'] == 'MODERATE'
          and risk(value(evidence=False))['evidence'] == 'WEAK'
          and risk(value('UNWRITTEN_BOOLEAN'))['ambiguity'] == 'LOW')
    alternative = {'constraint_id': 'C1', 'kind': 'INTERPRETATION', 'source_kind': 'ASSUMPTION',
                   'contribution': 'APPROVED_ARTIFACT',
                   'params': {'reason': 'AUTOMATIC_ALTERNATIVE', 'source': 'MODEL_INFERENCE',
                              'alternative': {'alternative_id': 'I1', 'count': None, 'meaning_sha256': '0' * 64}}}
    check('R10. an automatically chosen reading is assumable but at the highest risk (WEAK / HIGH / HIGH)',
          risk(alternative)['assumable'] and risk(alternative)['risk'] == '1/1')
    every = [term(), term(basis='BEST_EFFORT', source='MODEL_INFERENCE', alternatives_considered=2), target('T2'),
             target('T4', 2), value(), value('UNWRITTEN_BOOLEAN'), alternative]
    check('R11. every admitted assumable issue has a risk strictly above 0 and at most 1',
          all(0 < risk(i)['risk_value'] <= 1 for i in every))
    check('R12. deterministic: the same evidence, the same assessment (notes included), whatever is computed between',
          all(risk(copy.deepcopy(i)) == risk(i) for i in every))
    check('R13. explainable: each factor names its rule in the notes',
          all(len(risk(i)['notes']) >= 3 for i in every))


def admissibility():
    cases = {
        'a missing semantic constraint': ({'kind': 'UNREPRESENTED_MENTION', 'params': {'reason': 'UNRESOLVED_MENTION_DISMISSED'}},
                                          'MISSING_SEMANTICS'),
        'an unsettled gap': ({'kind': 'INTERPRETATION', 'params': {'reason': 'UNSETTLED_GAP'}}, 'UNSETTLED_GAP'),
        'a best-effort draft reading': ({'kind': 'INTERPRETATION', 'params': {'reason': 'BEST_EFFORT_DRAFT'}},
                                        'UNVERIFIED_DRAFT'),
        'a term of a draft': ({'kind': 'TERM_MAPPING', 'params': {'selection_basis': 'DRAFT_FALLBACK'}}, 'UNVERIFIED_DRAFT'),
        'a draft value': ({'kind': 'VALUE_ASSUMPTION', 'params': {'value_basis': 'DRAFT_VALUE'}}, 'UNVERIFIED_DRAFT'),
        'an automatic fallback term': ({'kind': 'TERM_MAPPING', 'params': {'selection_basis': 'BEST_EFFORT',
                                                                          'source': 'AUTOMATIC_FALLBACK'}}, 'NO_EVIDENCE'),
        'the generic standard term': ({'kind': 'TERM_MAPPING', 'params': {'selection_basis': 'BEST_EFFORT',
                                                                         'source': 'MODEL_INFERENCE',
                                                                         'standard_fallback': True}}, 'NO_EVIDENCE'),
        'every typed node as target': ({'kind': 'TARGET_SELECTION', 'params': {'strategy': 'GLOBAL_TYPED_NODES_FALLBACK'}},
                                       'NO_EVIDENCE'),
        'an unresolved target': ({'kind': 'TARGET_SELECTION', 'params': {'strategy': 'UNRESOLVED_TARGET'}}, 'NO_EVIDENCE'),
        'an unclassified record': ({'kind': 'OTHER', 'params': {}}, 'UNCLASSIFIED'),
    }
    for name, (partial, code) in cases.items():
        issue = {'constraint_id': 'C1', 'source_kind': 'ASSUMPTION', 'contribution': 'APPROVED_ARTIFACT', **partial}
        never = all(decide(issue, s)['outcome'] == REVIEW for s in LEVELS)
        never_delegated = decide({**issue, 'delegated': True}, 0.0)['outcome'] == REVIEW
        check(f'A. {name} is never assumed ({code}), at any sensitivity, even delegated',
              assumability(issue) == code and never and never_delegated)
    for source_kind in ('DRAFT', 'GAP', 'CONFIGURED_TARGET', 'IMPLEMENTATION', 'REVIEW_REASON'):
        issue = {**term(), 'source_kind': source_kind}
        check(f'A. a {source_kind} Review is not Text2SHACL\'s own decision: never assumed',
              assumability(issue) == 'NOT_A_DECISION' and decide(issue, 0.0)['outcome'] == REVIEW)
    check('A. an assumable decision on a HITL draft contribution is not assumed (the artifact is unverified)',
          assumability(term(contribution='HITL_DRAFT')) == 'UNVERIFIED_DRAFT')


def sensitivity():
    o = ontology()
    issues = [term(), term(basis='BEST_EFFORT', source='MODEL_INFERENCE', alternatives_considered=3),
              term(basis='LINKER_DEGRADED_EXACT_LABEL', source='ONTOLOGY_SUPPORTED', iri=EX.hasDeadline,
                   mention='has deadline', alternatives_considered=0),
              target('T1', 1), target('T2'), target('T4', 3), value(), value('UNWRITTEN_BOOLEAN'),
              {'constraint_id': 'C1', 'kind': 'UNREPRESENTED_MENTION', 'source_kind': 'ASSUMPTION',
               'contribution': 'APPROVED_ARTIFACT', 'params': {'reason': 'UNRESOLVED_MENTION_DISMISSED'}}]
    counts = [sum(decide(i, s, ontology=o)['outcome'] == REVIEW for i in issues) for s in LEVELS]
    check(f'S1. the five levels: Reviews {counts} never decrease as sensitivity rises',
          all(a <= b for a, b in zip(counts, counts[1:])))
    check('S2. sensitivity 1.0 keeps every admitted issue a Review (the behaviour before the policy)',
          counts[-1] == len(issues))
    check('S3. sensitivity 0.0 assumes every admissible issue, and only those',
          counts[0] == sum(not assess(i, ontology=o)['assumable'] for i in issues))
    grid = [round(x / 100, 2) for x in range(101)]
    monotone = all(
        not (decide(i, a, ontology=o)['outcome'] == REVIEW and decide(i, b, ontology=o)['outcome'] == ASSUMPTION)
        for i in issues for a, b in itertools.combinations(grid, 2))
    check('S4. per issue, over 101 sensitivities: once a Review at some sensitivity, a Review at every higher one',
          monotone)
    tie = {'assumable': True, 'risk': '3/7'}
    exact = 1 - 3 / 7
    check('S5. a tie (risk exactly 1 - sensitivity) is an ASSUMPTION; any sensitivity above it, a REVIEW',
          outcome({'assumable': True, 'risk': '1/2'}, 0.5)['outcome'] == ASSUMPTION
          and outcome({'assumable': True, 'risk': '1/2'}, 0.51)['outcome'] == REVIEW
          and outcome({'assumable': True, 'risk': '1/4'}, 0.75)['outcome'] == ASSUMPTION
          and outcome(tie, 0.58)['outcome'] == REVIEW and outcome(tie, 0.57)['outcome'] == ASSUMPTION
          and outcome(tie, exact)['outcome'] in (ASSUMPTION, REVIEW))
    check('S6. the threshold is exact decimal arithmetic: 1 - 0.1 is 9/10, not a binary approximation',
          str(threshold(0.1)) == '9/10' and str(threshold(1.0)) == '0' and str(threshold(0.0)) == '1')
    check('S7. the highest risk (1) is a Review at any sensitivity above 0 and an Assumption at 0',
          outcome({'assumable': True, 'risk': '7/7'}, 0.01)['outcome'] == REVIEW
          and outcome({'assumable': True, 'risk': '7/7'}, 0.0)['outcome'] == ASSUMPTION)
    rejected = []
    for bad in (-0.01, 1.01, float('nan'), float('inf'), True, '0.5', None):
        try:
            validate_review_sensitivity(bad)
        except ValueError:
            rejected.append(bad)
    check('S8. invalid sensitivities are rejected clearly (out of range, NaN, infinite, bool, text, none)',
          len(rejected) == 7 and validate_review_sensitivity(0) == 0.0 and validate_review_sensitivity(1) == 1.0)
    delegated = {**term(basis='BEST_EFFORT', source='MODEL_INFERENCE', alternatives_considered=3), 'delegated': True}
    check('S9. a delegated ("I don\'t know") admissible decision is an ASSUMPTION at any sensitivity (USER_DELEGATED)',
          all(decide(delegated, s, ontology=o)['outcome'] == ASSUMPTION
              and decide(delegated, s, ontology=o)['reason'] == 'USER_DELEGATED' for s in LEVELS))
    record = decide(term(), 0.5, ontology=o)
    check('S10. the policy record carries the factors, the risk, the sensitivity, the threshold, the outcome and why',
          {'evidence', 'ambiguity', 'impact', 'risk', 'review_sensitivity', 'threshold', 'outcome', 'reason',
           'policy_version', 'notes'} <= set(record) and record['review_sensitivity'] == 0.5)


def builder():
    graph = Graph()
    graph.add((URIRef('http://example.org/shapes/S'), SH.targetClass, EX.Term))
    graph.add((URIRef('http://example.org/shapes/P'), SH.path, EX.endDate))
    other = Graph()
    other.add((URIRef('http://example.org/shapes/Q'), SH.path, EX.endDate))
    review = {'constraint_id': 'C1', 'kind': 'TERM_MAPPING', 'source_kind': 'ASSUMPTION',
              'assumption_ids': ['SA:C1:1'], 'materiality': {'contribution': 'APPROVED_ARTIFACT'},
              'anchors': [{'kind': 'TRIPLE', 'predicate': str(SH.path)}],
              'params': {'selected_term': {'iri': str(EX.endDate), 'label': None}, 'role': 'property',
                         'selection_basis': 'BEST_EFFORT', 'source': 'MODEL_INFERENCE'}}
    issue = policy_issue(review, bases={'SA:C1:1': {'origin': 'BEST_EFFORT_TERM', 'alternatives': ['a', 'b']}},
                         linking=None, graphs={'C1': graph, 'C2': other})
    check('B1. the builder reads the shape\'s targets, the anchors, the dependents and the considered candidates',
          issue['target_classes'] == [str(EX.Term)] and issue['anchor_predicates'] == [str(SH.path)]
          and issue['dependent_constraints'] == 1 and issue['alternatives_considered'] == 2)
    empty = policy_issue(review, bases={'SA:C1:1': {'origin': 'BEST_EFFORT_TERM'}}, linking=None, graphs={'C1': graph})
    nomination = policy_issue(review, bases={'SA:C1:1': {'origin': 'NOMINATION_REVISION'}}, linking=None, graphs={})
    check('B2. a best effort records its candidates only when there were some: absent means none; for another origin '
          'absent means unknown', empty['alternatives_considered'] == 0 and 'alternatives_considered' not in nomination)
    target_review = {**review, 'kind': 'TARGET_SELECTION', 'params': {'target': {'kind': 'CLASS', 'iri': str(EX.Term)},
                                                                      'strategy': 'T1', 'source': 'AUTOMATIC_FALLBACK'}}
    linking = {'links': [{'outcome': 'linked', 'status': 'active', 'uri': str(EX.Term), 'entity_types': ['class']},
                         {'outcome': 'linked', 'status': 'active', 'uri': str(EX.Other), 'entity_types': ['class']},
                         {'outcome': 'linked', 'status': 'superseded', 'uri': str(EX.SubTerm), 'entity_types': ['class']},
                         {'outcome': 'linked', 'status': 'active', 'uri': str(EX.endDate),
                          'entity_types': ['datatype_property']}]}
    check('B3. a target\'s candidate classes are the constraint\'s active class links',
          policy_issue(target_review, bases={}, linking=linking, graphs={})['candidate_classes'] == 2)
    check('B4. a declined question marks the issue delegated',
          policy_issue({**review, 'params': {**review['params'], 'declined_interaction': True}}, bases={}, linking=None,
                       graphs={})['delegated'] is True)
    check('B5. Ontology without a graph: no labels, domains or superclasses beyond the class itself',
          Ontology().labels(str(EX.Term)) == [] and Ontology().domains(str(EX.hasDeadline)) == []
          and Ontology().superclasses(str(EX.Term)) == {str(EX.Term)})


def coherence():
    """Policy /2: the request's other constraints as evidence of a target's focus (uncertainty_policy.md section 4)."""
    def shape(focus, predicate=SH.targetClass):
        g = Graph()
        g.add((URIRef('http://example.org/shapes/S'), predicate, focus))
        return g
    review = {'constraint_id': 'C1', 'kind': 'TARGET_SELECTION', 'source_kind': 'ASSUMPTION', 'assumption_ids': [],
              'materiality': {'contribution': 'APPROVED_ARTIFACT'}, 'anchors': [],
              'params': {'target': {'kind': 'CLASS', 'iri': str(EX.Term)}, 'strategy': 'T1',
                         'source': 'AUTOMATIC_FALLBACK'}}
    linking = {'links': [{'outcome': 'linked', 'status': 'active', 'uri': str(EX.Term), 'entity_types': ['class']}]}

    def built(**graphs):
        return policy_issue(review, bases={}, linking=linking, graphs={'C1': shape(EX.Term), **graphs})
    alone, agreeing, diverging = built(), built(C2=shape(EX.Term), C3=shape(EX.Other)), built(C2=shape(EX.Other))
    two = built(C2=shape(EX.Other), C3=shape(EX.SubTerm, SH.targetNode))
    check('V1. the builder counts the other constraints\' foci only when none of them is the selected focus: alone 0, '
          'agreeing 0, one other focus 1, two (any target predicate) 2',
          (alone['competing_targets'], agreeing['competing_targets'], diverging['competing_targets'],
           two['competing_targets']) == (0, 0, 1, 2))
    shared = policy_issue(review, bases={}, linking={'links': linking['links'] + [
        {'outcome': 'linked', 'status': 'active', 'uri': str(EX.Other), 'entity_types': ['class']}]},
        graphs={'C1': shape(EX.Term), 'C2': shape(EX.Other)})
    check('V2. a sibling focus already among the constraint\'s own linked classes is not counted twice',
          shared['candidate_classes'] == 2 and shared['competing_targets'] == 0)
    base, one, many = (risk(target('T1', 1, competing_targets=n)) for n in (0, 1, 2))
    check('V3. a T1 focus the request\'s other constraints never target is more ambiguous: NONE -> LOW -> HIGH, risk '
          '4/7 -> 5/7 -> 6/7, and the notes say why',
          (base['ambiguity'], one['ambiguity'], many['ambiguity']) == ('NONE', 'LOW', 'HIGH')
          and (base['risk'], one['risk'], many['risk']) == ('4/7', '5/7', '6/7')
          and any('other constraints target 1 other focus' in n for n in one['notes']))
    t2, t2_diverging = risk(target('T2')), risk(target('T2', competing_targets=1))
    check('V4. T2 (a property\'s single declared domain) stays NONE unless the request disagrees: then LOW',
          t2['ambiguity'] == 'NONE' and t2_diverging['ambiguity'] == 'LOW')
    unknown = risk(target('T1', None))
    check('V5. no record of the candidate classes is still HIGH (conservative), whatever the siblings say',
          unknown['ambiguity'] == 'HIGH' and risk(target('T1', None, competing_targets=2))['ambiguity'] == 'HIGH')
    pairs = [(target(st, c), target(st, c, competing_targets=n)) for st in ('T1', 'T2', 'T3', 'T4')
             for c in (0, 1, 2, 3) for n in (1, 2, 4)]
    check('V6. the signal only ever raises a target\'s risk (never lowers it), and never changes admissibility',
          all(risk(b)['risk'] is not None and __import__('fractions').Fraction(risk(b)['risk'])
              >= __import__('fractions').Fraction(risk(a)['risk']) and risk(a)['assumable'] == risk(b)['assumable']
              for a, b in pairs))
    levels = [i / 100 for i in range(101)]
    check('V7. with the signal, sensitivity 1.0 is still a Review and 0.0 an Assumption for every target, and over 101 '
          'sensitivities a Review stays a Review as the sensitivity rises',
          all(outcome(risk(b), 1.0)['outcome'] == REVIEW and outcome(risk(b), 0.0)['outcome'] == ASSUMPTION
              and all(not (outcome(risk(b), x)['outcome'] == REVIEW and outcome(risk(b), y)['outcome'] == ASSUMPTION)
                      for x, y in zip(levels, levels[1:])) for _, b in pairs))
    term_issue = policy_issue({**review, 'kind': 'TERM_MAPPING', 'params': {
        'selected_term': {'iri': str(EX.endDate), 'label': None}, 'role': 'property', 'selection_basis': 'BEST_EFFORT',
        'source': 'MODEL_INFERENCE'}}, bases={}, linking=linking, graphs={'C1': shape(EX.Term), 'C2': shape(EX.Other)})
    check('V8. only targets read the signal: a TERM issue has no competing_targets', 'competing_targets' not in term_issue)
    # deliberate contract change: policy /3 adds the VACUOUS_TARGET admissibility rule; the
    # scoring rules are policy /2's, unchanged
    check('V9. the policy version names the rules: uncertainty-policy/3',
          __import__('text2shacl.review.uncertainty_policy', fromlist=['x']).POLICY_VERSION == 'uncertainty-policy/3'
          and assess(target())['policy_version'] == 'uncertainty-policy/3')


def main():
    scoring()
    admissibility()
    sensitivity()
    builder()
    coherence()
    failed = CHECKS.count(False)
    print(f"{len(CHECKS)} checks, {'all passed' if not failed else f'{failed} FAILED'}")
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
