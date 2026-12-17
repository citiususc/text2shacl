"""Public exports keep local locations and provider text private; resume entry points accept keywords; a consumed
question is never advertised again; a batch snapshot is published under the batch's own lock."""
from tests.support.paths import ROOT as TEST_ROOT

import fcntl
import json
from pathlib import Path
import sys
import tempfile
from dataclasses import dataclass, field

from tests.integration.workflows import test_interaction_resume as t
from text2shacl.runtime import batch_runs
from text2shacl.runtime.persistence import projection as P
from text2shacl.runtime.persistence import publication
from text2shacl.runtime.persistence.state_store import RunPaths, resolve_run
from text2shacl.runtime.runs import execute_run, resume_run

ROOT = TEST_ROOT
CHECKS = []


def check(label, condition):
    CHECKS.append(bool(condition))
    print(('ok   ' if condition else 'FAIL ') + label)


@dataclass
class BatchOutcome:
    run_directory: str
    items: list = field(default_factory=list)


class Crash(BaseException):
    """Stands for the process stopping: nothing in the run catches it."""


class CrashingModel:
    def __init__(self):
        self.calls = []

    def invoke(self, messages, *args, **kwargs):
        raise Crash()


def public_text(directory: Path) -> str:
    return '\n'.join(p.read_text(encoding='utf-8') for p in sorted(directory.rglob('*'))
                     if p.is_file() and p.suffix in ('.json', '.jsonl'))


def suspended(tmp, name, level='OFF'):
    config = t.routing.document_for(t.routing.TWO_TEXT, name, system={'interaction_mode': 'hitl'},
                                    tracing={'mode': level})
    models = t.routing.models_for(t.TWO_CLASSES, selector=[t.none('ambiguous_focus')])
    models['grounder'].replies += [t.AUTHOR_GROUNDING('C1')]
    return execute_run(config, models=models, cwd=tmp)


def fresh_models():
    fresh = t.routing.models_for(t.TWO_CLASSES, selector=[])
    fresh['decomposer'].replies.clear()
    fresh['grounder'].replies = [t.AUTHOR_GROUNDING('C1')]
    return fresh


def keyword_checks(tmp):
    outcome = suspended(tmp, 'keyword-resume')
    public = Path(outcome.run_directory)
    answer = t.answer(outcome.interaction['interaction_id'])
    try:
        resumed, raised = resume_run(run_directory=str(public), response=answer, models=fresh_models()), None
    except Exception as exc:  # the regression raised IndexError from the publication wrapper
        resumed, raised = None, exc
    check('resume_run accepts run_directory by keyword', raised is None and resumed.result is not None
          and resumed.run_directory == str(public))
    for function, extra in ((batch_runs.resume_batch, {}), (batch_runs.resume_batch_item,
                                                            {'item_id': 'x', 'response': answer})):
        try:
            function(run_directory=str(Path(tmp) / 'no-such-run'), **extra)
            raised = None
        except Exception as exc:
            raised = exc
        check(f'{function.__name__} by keyword reaches its own checks (no wrapper IndexError)',
              raised is not None and not isinstance(raised, IndexError))


def consumed_checks(tmp):
    outcome = suspended(tmp, 'consumed-question')
    public = Path(outcome.run_directory)
    state = resolve_run(public).state_dir
    models = fresh_models()
    models['grounder'] = CrashingModel()
    try:
        resume_run(public, t.answer(outcome.interaction['interaction_id']), models=models)
        stopped = False
    except Crash:
        stopped = True
    check('a resume stopped after consuming its state ...', stopped and len(list(state.glob('consumed-*.json'))) == 1)
    check('  ... no longer advertises the consumed question', not (public / 'interaction_request.json').exists())
    publication.publish(state)
    check('  ... and publishing again does not bring it back', not (public / 'interaction_request.json').exists()
          and (state / 'interaction_request.json').is_file())
    pending = suspended(tmp, 'still-pending')
    pending_public = Path(pending.run_directory)
    publication.publish(resolve_run(pending_public).state_dir)
    check('a question still pending stays public after a republication',
          (pending_public / 'interaction_request.json').is_file())


def location_checks(tmp):
    config = t.routing.document_for(t.routing.TWO_TEXT, 'full-hygiene', tracing={'mode': 'FULL'})
    models = t.routing.models_for(t.TWO_CLASSES, selector=[t.pick('T1')])
    models['grounder'].replies += [t.AUTHOR_GROUNDING('C1')]
    outcome = execute_run(config, models=models, cwd=tmp)
    public = Path(outcome.run_directory)
    text = public_text(public)
    composition = json.loads((public / 'details/composition.json').read_text(encoding='utf-8'))
    profiles = composition.get('validation_profiles') or []
    check('FULL run finished with a public composition record', outcome.result is not None and profiles)
    check('validation profiles are named by file name and SHA-256, not by path',
          all('path' not in p and p.get('filename') and p.get('sha256') for p in profiles))
    check('no absolute local location of the repository or the temporary directory in public JSON',
          str(ROOT) not in text and str(tmp) not in text)
    check('no reference to a privately kept run input', 'inputs/ontology' not in text
          and not (public / 'trace' / 'inputs').exists() and not (public / 'inputs').exists())
    inputs = []

    def collect(value):
        if isinstance(value, dict):
            if {'filename', 'sha256', 'bytes'} <= value.keys():
                inputs.append(value)
            for v in value.values():
                collect(v)
        elif isinstance(value, list):
            for v in value:
                collect(v)
    for line in (public / 'trace/events.jsonl').read_text(encoding='utf-8').splitlines():
        collect(json.loads(line))
    check('  ... the ontology input stays identified by name, size and hash, without a reference',
          inputs and all('ref' not in i and len(i['sha256']) == 64 for i in inputs))


def attempt_error_checks():
    canonical = P.CanonicalCase(
        result={'id': 'c', 'run_id': 'r', 'status': 'FAILED', 'valid': False},
        events={'initial': [{'record': 'run', 'run_id': 'r', 'capture_model_io': False},
                            {'record': 'step', 'step_id': 'S1', 'run_id': 'r', 'action': 'GROUND', 'attempts': [
                                {'call_seq': 1, 'role': 'grounder', 'status': 'error',
                                 'error': {'type': 'ProviderError', 'code': 'http_400', 'scope': 'call',
                                           'message': 'PRIVATE PROMPT EXCERPT /home/someone/secret.ttl'}}],
                             'input': {'ontology': {'filename': 'o.ttl', 'sha256': '0' * 64, 'bytes': 3,
                                                    'ref': '../../inputs/ontology.ttl'}},
                             'decision': {'ref': 'L:C1.M1#1'}}]})
    events = P.export_case(canonical, level='FULL')['trace/events.jsonl'].decode('utf-8')
    step = [json.loads(line) for line in events.splitlines()][1]
    check('an exported attempt keeps its error type, code and scope ...',
          step['attempts'][0]['error'] == {'type': 'ProviderError', 'code': 'http_400', 'scope': 'call'})
    check('  ... never the provider error text', 'PRIVATE' not in events and '/home/someone' not in events)
    check('a private input reference is dropped, its hash kept; other references are untouched',
          'ref' not in step['input']['ontology'] and step['input']['ontology']['sha256'] == '0' * 64
          and step['decision'] == {'ref': 'L:C1.M1#1'})


def lock_checks(tmp):
    state, public = Path(tmp) / 'lock-state', Path(tmp) / 'lock-public'
    state.mkdir()
    (state / 'batch_request.json').write_text('{}', encoding='utf-8')
    seen = []

    def probe(directory, config=None, *, parent=None):
        with open(state / 'batch.lock', 'a+', encoding='utf-8') as other:
            try:
                fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(other.fileno(), fcntl.LOCK_UN)
                seen.append('free')
            except BlockingIOError:
                seen.append('held')

    original = (publication.publish, publication.paths_for_state)
    publication.publish = probe
    publication.paths_for_state = lambda d: RunPaths(public, state, 'id', 'run', 'independent')
    try:
        @publication.external_run
        def run_batch(directory):
            return BatchOutcome(str(state))
        run_batch(str(state))
    finally:
        publication.publish, publication.paths_for_state = original
    check("a batch's returning call publishes under the batch's own lock", seen == ['held'])


def main():
    with tempfile.TemporaryDirectory() as tmp:
        keyword_checks(tmp)
        consumed_checks(tmp)
        location_checks(tmp)
        lock_checks(tmp)
    attempt_error_checks()
    print(f'{len(CHECKS)} checks, ' + ('all passed' if all(CHECKS) else 'FAILED'))
    return 0 if all(CHECKS) else 1


if __name__ == '__main__':
    sys.exit(main())
