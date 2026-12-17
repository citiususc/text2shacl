"""Pending OFF questions stay public; lossless continuity and consumption stay private."""
import json
from pathlib import Path
import sys
import tempfile

from tests.integration.workflows import test_interaction_resume as t
from text2shacl.runtime.runs import execute_run, resume_run
from text2shacl.runtime.persistence.state_store import resolve_run
from text2shacl.runtime.human_interaction import InteractionRefused

CHECKS = []


def check(label, condition):
    CHECKS.append(bool(condition))
    print(('ok   ' if condition else 'FAIL ') + label)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        config = t.routing.document_for(t.routing.TWO_TEXT, 'pending-contract', system={'interaction_mode': 'hitl'},
                                        tracing={'mode': 'OFF'})
        models = t.routing.models_for(t.TWO_CLASSES, selector=[t.none('ambiguous_focus')])
        models['grounder'].replies += [t.AUTHOR_GROUNDING('C1')]
        outcome = execute_run(config, models=models, cwd=tmp)
        public = Path(outcome.run_directory)
        state = resolve_run(public).state_dir
        check('OFF pending exact public tree', {p.name for p in public.iterdir()} == {'interaction_request.json'})
        check('public question is unchanged and legible', json.loads((public / 'interaction_request.json').read_text()) == outcome.interaction)
        check('lossless continuity is private', all((state / name).is_file() for name in
              ('suspended_state.json', 'run_config.json', 'resolved_config.json', 'manifest.json')))
        answer = t.answer(outcome.interaction['interaction_id'])
        fresh = t.routing.models_for(t.TWO_CLASSES, selector=[])
        fresh['decomposer'].replies.clear()
        fresh['grounder'].replies = [t.AUTHOR_GROUNDING('C1')]
        resumed = resume_run(public, answer, models=fresh)
        check('fresh executor resumes from public path', resumed.result is not None and resumed.run_directory == str(public))
        check('question retired only after answer', not (public / 'interaction_request.json').exists())
        check('consumption marker stays private', len(list(state.glob('consumed-*.json'))) == 1 and not list(public.glob('consumed-*')))
        try:
            resume_run(public, answer, models=fresh)
            code = None
        except InteractionRefused as exc:
            code = exc.code
        check('replay refused', code == 'interaction_consumed')
        for level in ('SUMMARY', 'FULL'):
            config = t.routing.document_for(t.routing.TWO_TEXT, 'pending-' + level, system={'interaction_mode': 'hitl'},
                                            tracing={'mode': level})
            models = t.routing.models_for(t.TWO_CLASSES, selector=[t.none('ambiguous_focus')])
            outcome = execute_run(config, models=models, cwd=tmp)
            public = Path(outcome.run_directory)
            check(level + ': pending has recorded details but no functional result',
                  all((public / 'details' / (name + '.json')).is_file() for name in ('manifest', 'request', 'config'))
                  and not (public / 'result.json').exists() and (public / 'interaction_request.json').is_file())
            check(level + ': traces follow the selected public level', (public / 'trace/events.jsonl').is_file() == (level == 'FULL'))
    print(f'{len(CHECKS)} checks, ' + ('all passed' if all(CHECKS) else 'FAILED'))
    return 0 if all(CHECKS) else 1


if __name__ == '__main__':
    sys.exit(main())
