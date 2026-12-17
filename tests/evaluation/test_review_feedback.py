"""Human feedback from the final review checkpoint, and the offline calibration tooling
.

Scripted models and SCRIPTED human answers only. Nothing here is real user feedback or real-model evidence.

    python -B tests/evaluation/test_review_feedback.py
"""
import json
import os
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.integration.workflows.test_document_review_integration as t  # noqa: E402
import tests.integration.workflows.test_generalized_hitl as g  # noqa: E402
import tests.support.workflow as s  # noqa: E402
import tests.integration.workflows.test_review_sensitivity as r  # noqa: E402

from evaluation.metrics import feedback_dataset as dataset, feedback as evaluate  # noqa: E402
from text2shacl.review.feedback import DECISION_TIME_FIELDS, feedback_records, sha256_text  # noqa: E402
from text2shacl.runtime.run_state import restore_suspended_state, suspended_state_record  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def feedback(run):
    return (run.result.details or {}).get('review_feedback') or []


def answered(action, **extra):
    run = r.at_checkpoint(lambda: t.term_run())
    g.answer(run, action=action, **extra)
    return run


def records():
    confirm, correct, decline = answered('confirm'), answered('select', option_id='H1'), answered('decline')
    c, k, d = feedback(confirm), feedback(correct), feedback(decline)
    check('FB1. CONFIRM is recorded as USER ACCEPTANCE, never as correctness: response CONFIRMED, user_acceptance true, '
          'correctness UNKNOWN, signal ACCEPTANCE_SIGNAL, no independent verification',
          len(c) == 1 and c[0]['response'] == 'CONFIRMED' and c[0]['label']['user_acceptance'] is True
          and c[0]['label']['correctness'] == 'UNKNOWN' and c[0]['label']['signal'] == 'ACCEPTANCE_SIGNAL'
          and c[0]['label']['independent_verification'] is None and c[0]['label']['reference_agreement'] is None)
    check('FB2. CORRECT is a user correction with its validated outcome: the person\'s term, automated_validation '
          'PASSED (the regenerated constraint is VALID), still correctness UNKNOWN',
          len(k) == 1 and k[0]['response'] == 'CORRECTED' and k[0]['label']['user_correction'] is True
          and k[0]['label']['automated_validation'] == 'PASSED' and k[0]['label']['correctness'] == 'UNKNOWN'
          and s.EX + 'contactPhone' in json.dumps(k[0]['correction']))
    check('FB3. I DON\'T KNOW carries no label: DELEGATED, user_acceptance null, signal NONE',
          len(d) == 1 and d[0]['response'] == 'DELEGATED' and d[0]['label']['user_acceptance'] is None
          and d[0]['label']['signal'] == 'NONE' and not d[0]['label']['user_correction'])
    times = [x[0]['decision_time'] for x in (c, k, d)]
    check('FB4. decision-time features were captured when the question was asked (policy /3, outcome REVIEW, risk '
          '4/7, its evidence inputs), identical for the three answers, with no post-answer field',
          all(x == times[0] for x in times) and times[0]['outcome'] == 'REVIEW' and times[0]['risk'] == '4/7'
          and times[0]['policy_version'] == 'uncertainty-policy/3' and set(times[0]) == set(DECISION_TIME_FIELDS))
    flat = json.dumps(c + k + d)
    text = confirm.state['constraints'][0]['text']
    check('FB5. references, not user text: the constraint text and the mention text are absent; the requirement is '
          'its sha256, the ontology its digest',
          text not in flat and 'emergency contact' not in flat and c[0]['requirement_ref'] == sha256_text(text)
          and c[0]['ontology_ref'] == sha256_text(confirm.state['request'].ontology))
    automatic = t.term_run()
    check('FB6. internal only: never in the Turtle, and absent from an AUTOMATIC run (nobody was asked)',
          'FB:' not in confirm.result.shape and 'review_feedback' not in (automatic.result.details or {}))
    check('FB7. stable identities and provenance: the feedback id names the run and interaction, the decision id is the '
          'Review\'s issue key, the outcome cites the final document and artifact',
          c[0]['feedback_id'] == f"FB:{confirm.state['run_id']}:{confirm.state['review_resolutions'][0]['interaction_id']}"
          and c[0]['decision_id'] == confirm.state['review_resolutions'][0]['issue_key']
          and c[0]['outcome']['document_sha256'] == confirm.result.details['document_sha256'])
    original, fresh = r.at_checkpoint(lambda: t.term_run()), r.at_checkpoint(lambda: t.term_run())
    restored = restore_suspended_state(json.loads(json.dumps(suspended_state_record(original.state,
                                                                                    system=original.system))),
                                       system=fresh.system)
    response = {'interaction_id': g.pending(original)['interaction_id'], 'action': 'confirm', 'option_id': None,
                'note': None}
    a, _ = original.system.resume_with_interaction(original.state, response)
    b, _ = fresh.system.resume_with_interaction(restored, response)
    check('FB8. the decision-time capture survives a restart: the resumed run records the same feedback',
          a.details.get('review_feedback') and a.details['review_feedback'] == b.details['review_feedback'])
    state = {'run_id': 'R', 'constraints': [{'constraint_id': 'C1', 'text': 'x'}], 'review_interaction_bindings': {
        'I1': {'proposed': {}, 'decision_time': times[0]}, 'I2': {'proposed': {}, 'decision_time': times[0]}},
        'review_resolutions': [{'interaction_id': 'I1', 'issue_key': 'K', 'constraint_id': 'C1', 'kind': 'TERM_MAPPING',
                                'response': 'DELEGATED'},
                               {'interaction_id': 'I2', 'issue_key': 'K', 'constraint_id': 'C1', 'kind': 'TERM_MAPPING',
                                'response': 'CONFIRMED'}]}
    twice = feedback_records(state, {})
    check('FB9. a later answer on the same decision supersedes the earlier record (kept, marked superseded)',
          [x['superseded'] for x in twice] == [True, False])
    noted = feedback_records({**state, 'review_resolutions': [{
        'interaction_id': 'I1', 'issue_key': 'K', 'constraint_id': 'C1', 'kind': 'TERM_MAPPING', 'response': 'CORRECTED',
        'correction': {'term': {'iri': s.EX + 'contactPhone', 'label': 'Contact phone'},
                       'note': 'private user remark', 'mention': {'mention_id': 'C1.M2', 'text': 'emergency contact'}}}]},
        {})
    check('FB17. a correction is kept as references only: its IRI and mention id stay, a person\'s note, labels and '
          'mention text are dropped', s.EX + 'contactPhone' in json.dumps(noted) and 'C1.M2' in json.dumps(noted)
          and not any(x in json.dumps(noted) for x in ('private user remark', 'emergency contact', 'Contact phone')))
    return confirm, correct, decline


def tooling(confirm, correct, decline):
    with tempfile.TemporaryDirectory() as root:
        for name, run in (('confirm', confirm), ('correct', correct), ('decline', decline), ('auto', t.term_run(
                review_sensitivity=0.0))):
            os.makedirs(os.path.join(root, name))
            # The feedback loader reads canonical phase records.
            from tests.support.record_support import write_details
            write_details(Path(root) / name, run.result.details)
        rows, population, sources = dataset.build([root])
        by = {row['response']: row for row in rows}
        check('FB10. dataset labels: CONFIRMED -> 0 (USER_ACCEPTANCE), CORRECTED and validated -> 1 '
              '(USER_CORRECTION_VALIDATED), DELEGATED excluded (NO_LABEL_DELEGATED)',
              (by['CONFIRMED']['label'], by['CONFIRMED']['label_provenance']) == (0, 'USER_ACCEPTANCE')
              and (by['CORRECTED']['label'], by['CORRECTED']['label_provenance']) == (1, 'USER_CORRECTION_VALIDATED')
              and not by['DELEGATED']['usable'] and by['DELEGATED']['exclusion'] == 'NO_LABEL_DELEGATED')
        check('FB11. no leakage: every row\'s features are exactly the decision-time fields',
              all(set(row['features']) == set(DECISION_TIME_FIELDS) for row in rows))
        unobserved = sum(n for key, n in population.items() if key[-1] == 'unobserved')
        check('FB12. the population keeps the decisions nobody was asked about (the accepted Assumption of the automatic '
              'run is unobserved): the selection-bias picture', unobserved >= 1 and len(sources) == 3)
        adjudicated, _, _ = dataset.build([root], {by['CONFIRMED']['feedback_id']: 'INCORRECT'})
        check('FB13. an independent adjudication overrides the label, with provenance ADJUDICATED',
              any(row['label_provenance'] == 'ADJUDICATED' and row['label'] == 1 for row in adjudicated))
        report = evaluate.evaluate(rows, candidate=lambda f: Fraction(1, 2))
        term = report['categories']['TERM_MAPPING']
        check('FB14. evaluation per category: two labels are far from enough, so calibration is NOT feasible, each reason '
              'is stated, and nothing is promoted', report['calibration_feasible'] is False and term['infeasible_because']
              and report['promotion'].startswith('NOT_CONSIDERED'))
        check('FB15. wrong automatic acceptances are counted against the labels: the corrected decision (risk 4/7) would '
              'have been accepted at 0.25, not at 0.5',
              term['scorers']['current']['levels']['0.25']['wrong_automatic_acceptances'] == 1
              and term['scorers']['current']['levels']['0.5']['wrong_automatic_acceptances'] == 0)
        check('FB16. a candidate scorer is compared on the same rows and labels, its risks checked within [0, 1]',
              term['scorers']['candidate']['scored'] == term['scorers']['current']['scored']
              and term['candidate_checks']['risks_in_unit_interval'])


def main():
    confirm, correct, decline = records()
    tooling(confirm, correct, decline)
    failed = CHECKS.count(False)
    print(f"{len(CHECKS)} checks, {'all passed' if not failed else f'{failed} FAILED'}")
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
