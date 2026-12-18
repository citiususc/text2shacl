"""HTTP API contract (completed by): translations, batches and runs over HTTP through the
canonical runtime, offline. Every model is scripted, nothing reaches a provider or the network, and timestamps come
from a fake clock. Workers are real threads.

    python scripts/run_tests.py --suite test_api_runs   (venv with the api extra)
"""
from pathlib import Path
import json
import sys
import threading
import time

from tests.support.api.support import Checks, Clock, scratch, settings, test_loop  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import tests.integration.workflows.test_cli_generate as cli  # noqa: E402
from tests.support.workflow import CORE, ONTOLOGY  # noqa: E402
from text2shacl.api.app import create_app  # noqa: E402
from text2shacl.service.manager import Service  # noqa: E402

CHAT = 'gpt-oss-120b'
PROVIDERS = ({'provider': 'databricks', 'chat': (CHAT,), 'embedding': ()},)
TERMINAL = ('COMPLETED', 'FAILED', 'CANCELLED')


class Models:
    """The service's models factory: per worker execution, the next kit a test handed over (else a fresh scripted
    one), after the gate when one is set; each call logged. Other threads (an answer's admission check) get a kit
    of their own and never wait or consume one."""

    def __init__(self):
        self.kits, self.calls, self.gate = [], [], None

    def __call__(self, payload, resources):
        worker = threading.current_thread().name.startswith('text2shacl-worker')
        self.calls.append((payload.get('kind') or 'translation', worker))
        if not worker:  # an answer's admission builds the system only to check the answer: it calls no model
            return cli.scripted()
        if self.gate is not None:
            self.gate.wait(30)
        return self.kits.pop(0) if self.kits else cli.scripted()


def wait(client, run, headers, until=TERMINAL, seconds=60):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        body = client.get('/runs/' + run, headers=headers).json()
        if body['status'] in until:
            return body
        time.sleep(0.05)
    raise AssertionError(f'run {run} never reached {until}: {body}')


def _owner(service, run):
    with service.db.read() as connection:
        return connection.execute('SELECT workspace_id FROM jobs WHERE id=?', (run,)).fetchone()[0], run


def service_for(directory, clock, models, **changes):
    config = settings(directory, providers=PROVIDERS, **changes)
    return config, Service(config, clock, models_factory=models)


def upload(client, headers):
    response = client.post('/ontologies', files={'file': ('Books.ttl', ONTOLOGY.encode('utf-8'), 'text/turtle')},
                           headers=headers)
    assert response.status_code in (200, 201), response.text
    return response.json()['ontology_id']


def single_checks(c, directory):
    clock, models = Clock(), Models()
    config, service = service_for(directory, clock, models)
    with TestClient(create_app(config, service), base_url='http://localhost', client=('127.0.0.1', 1234),
                    backend_options={'loop_factory': test_loop}) as client:
        headers = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
        ontology = upload(client, headers)
        models.gate = threading.Event()
        accepted = client.post('/translations', json={'requirement': CORE['text'], 'ontology_id': ontology},
                               headers=headers)
        c.check(accepted.status_code == 202 and accepted.json()['status'] in ('QUEUED', 'RUNNING'),
                f'202 before the model answers ({accepted.status_code} {accepted.json().get("status")})')
        run = accepted.json()['run_id']
        c.check(client.get('/health').status_code == 200 and client.get('/runs/' + run, headers=headers).status_code
                == 200, 'HTTP stays responsive while the job waits on its model')
        wait(client, run, headers, until=('RUNNING',))
        # A running job owns its workspace's files (a shared lease): other work in the same workspace goes on, and
        # only removing the workspace's files waits for it.
        responses = {}

        def attempt(name, call):
            thread = threading.Thread(target=lambda: responses.__setitem__(name, call()), daemon=True)
            thread.start()
            thread.join(5)
            return not thread.is_alive()

        second = attempt('second', lambda: client.post('/translations', json={'requirement': CORE['text'],
                                                                             'ontology_id': ontology}, headers=headers))
        c.check(second and responses['second'].status_code == 202,
                'a second translation in the workspace of a running job is accepted (202) without waiting for it')
        c.check(attempt('metadata', lambda: client.get('/ontologies/' + ontology, headers=headers))
                and responses['metadata'].status_code == 200,
                'ontology metadata of the workspace of a running job is read without waiting for it')
        c.check(attempt('sweep', service.workspaces.sweep),
                'the expiry sweep (with budget reconciliation and resets after it) never waits for a running job')
        workspace = client.get('/workspaces/current', headers=headers).json()['workspace_id']
        submitted = threading.Event()

        def submit():
            responses['serialized'] = client.post('/translations', json={'requirement': CORE['text'],
                                                                         'ontology_id': ontology}, headers=headers)
            submitted.set()
        with service.workspaces.mutation(workspace):  # e.g. an ontology deletion in progress
            threading.Thread(target=submit, daemon=True).start()
            c.check(not submitted.wait(0.5), 'a submission waits for a catalog mutation of its workspace')
        c.check(submitted.wait(5) and responses['serialized'].status_code == 202,
                'and is accepted once the mutation ends')
        models.gate.set()
        models.gate = None
        done = wait(client, run, headers)
        c.check(done['status'] == 'COMPLETED' and done['result_status'] in ('READY', 'REVIEW_REQUIRED'),
                f'the job completes through the canonical runtime ({done["status"]}, {done["result_status"]}, '
                f'{done["error_code"]})')
        for name in ('second', 'serialized'):
            if responses.get(name) is not None and responses[name].status_code == 202:
                wait(client, responses[name].json()['run_id'], headers)
        outputs_checks(c, client, service, headers, run, directory)


def announced(service, run, kind, timeout=10):
    """The data of the run's ``kind`` events once one is stored: the service writes its events right after the
    status commit that ``wait`` observes."""
    deadline = time.monotonic() + timeout
    while True:
        found = [e['data'] for e in service.events.read(*_owner(service, run)) if e['type'] == kind]
        if found or time.monotonic() > deadline:
            return found
        time.sleep(0.05)


def sse(client, url, headers):
    """(id, event, data) of every frame a finished stream sends."""
    frames, frame = [], {}
    with client.stream('GET', url, headers=headers) as response:
        assert response.status_code == 200, response.read()
        for line in response.iter_lines():
            if not line:
                if frame:
                    frames.append((frame.get('id'), frame.get('event'), json.loads(frame.get('data', '{}'))))
                frame = {}
                continue
            key, _, value = line.partition(': ')
            frame[key] = value
    return frames


def outputs_checks(c, client, service, headers, run, directory):
    """results and phases, events, isolation, and the raw-leak scan, on a completed translation."""
    texts = []
    result = client.get(f'/runs/{run}/result', headers=headers)
    body = result.json()
    texts.append(result.text)
    c.check(result.status_code == 200 and body['status'] == 'READY' and body['valid'] is True
            and body['document_complete'] is True and body['partial'] is False,
            'the result projection: READY, valid, complete, not partial')
    shacl = client.get(f'/runs/{run}/result/shacl', headers=headers)
    persisted = (service.executor.directory(_owner(service, run)[0], run) / 'shapes.ttl').read_text()
    c.check(shacl.status_code == 200 and shacl.headers['content-type'].startswith('text/turtle')
            and shacl.text == persisted, 'the SHACL download is the persisted shapes.ttl, as text/turtle')
    for phase in ('understanding', 'generation', 'composition'):
        projected = client.get(f'/runs/{run}/{phase}', headers=headers)
        texts.append(projected.text)
        c.check(projected.status_code == 200 and projected.json()['persisted'] is True
                and projected.json()['data'], f'the {phase} phase is projected from its persisted record')
    frames = sse(client, f'/runs/{run}/events', headers)
    texts.append(json.dumps(frames))
    ids = [int(f[0]) for f in frames if f[0] is not None]
    kinds = [f[1] for f in frames if f[0] is not None]
    statuses = [f[2]['data'].get('status') for f in frames if f[1] == 'status_changed']
    c.check(ids == list(range(1, len(ids) + 1)) and 'step' in kinds and statuses[:2] == ['QUEUED', 'RUNNING']
            and statuses[-1] == 'COMPLETED',
            f'events: a gapless sequence from 1, QUEUED, RUNNING, steps, COMPLETED ({len(ids)} events)')
    # queue_position is written only while QUEUED is still the latest status: a worker that claims the job
    # first leaves none. When there is one, it follows QUEUED, once. That a job left waiting gets one is checked
    # deterministically, with a job queued behind a running one (control_checks).
    positions = [i for i, kind in enumerate(kinds) if kind == 'queue_position']
    c.check(positions in ([], [kinds.index('status_changed') + 1]) and kinds[-1] == 'result_ready'
            and [f[2]['data'] for f in frames if f[1] == 'result_ready'] == [{'result_status': 'READY'}]
            and 'interaction_requested' not in kinds
            and {f[2]['data'].get('progress_detail') for f in frames if f[1] == 'status_changed'} == {'steps'}
            and client.get('/runs/' + run, headers=headers).json()['progress_detail'] == 'steps',
            'service events: a queue_position only right after QUEUED, result_ready last, progress_detail steps; an '
            'automatic run requests no interaction')
    steps = [f[2] for f in frames if f[1] == 'step']
    c.check(all(set(step['data']) <= {'llm_calls', 'round', 'duration_ms', 'constraints'}
                and step['phase'] in ('understanding', 'generation', 'composition', None) for step in steps),
            'step events carry public counts and a phase only (no constraint ids, actions or text)')
    half = ids[len(ids) // 2]
    replay = sse(client, f'/runs/{run}/events', dict(headers, **{'Last-Event-ID': str(half)}))
    c.check([int(f[0]) for f in replay if f[0] is not None] == [i for i in ids if i > half],
            'Last-Event-ID replays exactly the events after the cursor')
    c.check(client.get(f'/runs/{run}/events?after=-1', headers=headers).status_code == 422,
            'a negative cursor is refused (422)')
    with service.db.transaction() as connection:  # retention: the oldest events are gone
        connection.execute('DELETE FROM public_events WHERE run_id=? AND seq<=?', (run, 2))
    expired = sse(client, f'/runs/{run}/events', dict(headers, **{'Last-Event-ID': '1'}))
    c.check(expired and expired[0][1] == 'reset' and expired[0][2] == {'snapshot': '/runs/' + run},
            'a cursor older than retention gets event: reset with the snapshot link')

    other = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
    foreign = [client.get(f'/runs/{run}{suffix}', headers=other).status_code
               for suffix in ('', '/result', '/result/shacl', '/understanding', '/events', '/reviews', '/items')]
    foreign += [client.post(f'/runs/{run}/{action}', headers=other).status_code for action in ('pause', 'resume',
                                                                                              'cancel')]
    c.check(set(foreign) == {404}, f'another workspace sees none of the run, its outputs or controls ({foreign})')
    c.check(run not in client.get('/runs', headers=other).text, 'another workspace does not list the run')

    leak_checks(c, texts, directory, headers, 'standard')


def leak_checks(c, texts, directory, headers, level):
    for name, forbidden in (('a home path', '/home/'), ('the data root', str(directory)), ('model_io', 'model_io'),
                            ('messages', '"messages"'), ('raw responses', 'raw_response'), ('Bearer', 'Bearer'),
                            ('prompts', '"prompt'), ('the capability', headers['Authorization'][7:])):
        c.check(all(forbidden not in text for text in texts), f'{level}: public outputs never contain {name}')


def level_checks(c, directory):
    """results at minimal and full (standard: ``outputs_checks``): the projections each level persists, the
    same raw-leak scan, and a disconnected stream that never cancels its run."""
    for level, phases in (('full', True), ('minimal', False)):
        clock, models = Clock(), Models()
        config, service = service_for(str(Path(directory) / level), clock, models, persistence_level=level)
        with TestClient(create_app(config, service), base_url='http://localhost', client=('127.0.0.1', 1234),
                        backend_options={'loop_factory': test_loop}) as client:
            headers = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
            ontology = upload(client, headers)
            models.gate = threading.Event()
            run = client.post('/translations', json={'requirement': CORE['text'], 'ontology_id': ontology},
                              headers=headers).json()['run_id']
            wait(client, run, headers, until=('RUNNING',))
            with client.stream('GET', f'/runs/{run}/events', headers=headers) as response:
                next(response.iter_lines())  # read one frame, then disconnect
            models.gate.set()
            models.gate = None
            done = wait(client, run, headers)
            c.check(done['status'] == 'COMPLETED',
                    f'{level}: a client disconnecting from the stream never cancels the run ({done["status"]})')
            texts = [client.get(f'/runs/{run}{suffix}', headers=headers).text
                     for suffix in ('', '/result', '/reviews')]
            persisted = {}
            for phase in ('understanding', 'generation', 'composition'):
                projected = client.get(f'/runs/{run}/{phase}', headers=headers)
                persisted[phase] = projected.json()['persisted']
                texts.append(projected.text)
            texts.append(json.dumps(sse(client, f'/runs/{run}/events', headers)))
            c.check(json.loads(texts[1])['status'] == 'READY' and set(persisted.values()) == {phases},
                    f'{level}: the result is served; phase records persisted: {phases} ({persisted})')
            leak_checks(c, texts, Path(directory) / level, headers, level)
            if phases:
                planted_checks(c, client, service, headers, run)


def planted_checks(c, client, service, headers, run):
    """The scans above only prove something if the records hold private data: plant some in the persisted result
    and phase records (an allowed key carrying a private path; unknown keys carrying a prompt and model I/O) and
    read the projections again."""
    workspace = client.get('/workspaces/current', headers=headers).json()['workspace_id']
    directory = service.executor.directory(workspace, run)
    planted = [{'reason': '/home/planted/private', 'prompt': 'PLANTED-PROMPT',
                'model_io': {'messages': ['PLANTED-MESSAGE']}, 'code': 'PUBLIC-CODE'}]
    result = json.loads((directory / 'result.json').read_text())
    result.setdefault('details', {})['reviews'] = planted
    (directory / 'result.json').write_text(json.dumps(result))
    record = directory / result['records']['understanding']
    data = json.loads(record.read_text())
    data['decisions'] = planted
    record.write_text(json.dumps(data))
    projected = [client.get(f'/runs/{run}/result', headers=headers), client.get(f'/runs/{run}/understanding',
                                                                                 headers=headers)]
    text = ' '.join(r.text for r in projected)
    c.check(all(r.status_code == 200 for r in projected) and 'PUBLIC-CODE' in text,
            'planted records are read (their public field is projected)')
    c.check('PLANTED' not in text and '/home/planted' not in text and 'model_io' not in text,
            'planted private data is never projected: unknown keys dropped, private strings withheld')


def control_checks(c, directory):
    """transitions over HTTP (late requests included): pause/resume equals the uninterrupted document; cancel
    queued, running and paused jobs; invalid transitions are 409."""
    clock, models = Clock(), Models()
    config, service = service_for(directory, clock, models)
    with TestClient(create_app(config, service), base_url='http://localhost', client=('127.0.0.1', 1234),
                    backend_options={'loop_factory': test_loop}) as client:
        headers = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
        ontology = upload(client, headers)
        workspace = client.get('/workspaces/current', headers=headers).json()['workspace_id']
        request = {'requirement': CORE['text'], 'ontology_id': ontology}

        def submit():
            response = client.post('/translations', json=request, headers=headers)
            assert response.status_code == 202, response.text
            return response.json()['run_id']

        def act(run, action):
            return client.post(f'/runs/{run}/{action}', headers=headers)

        def shapes(run):
            return (service.executor.directory(workspace, run) / 'shapes.ttl').read_text()

        reference = submit()
        wait(client, reference, headers)

        models.gate = threading.Event()
        paused = submit()
        wait(client, paused, headers, until=('RUNNING',))
        requested = act(paused, 'pause')
        c.check(requested.status_code == 200 and requested.json()['status'] == 'PAUSE_REQUESTED',
                'pause on a running job: PAUSE_REQUESTED until its next safe point')
        models.gate.set()
        models.gate = None
        state = wait(client, paused, headers, until=('PAUSED',) + TERMINAL)
        c.check(state['status'] == 'PAUSED' and state['pause_reason'] == 'manual',
                f'the job stops at a safe point with a checkpoint: PAUSED, manual ({state["status"]})')
        resumed = act(paused, 'resume')  # the snapshot is read after the transition: a worker may have claimed it
        c.check(resumed.status_code == 200 and resumed.json()['status'] in ('QUEUED', 'RUNNING', 'COMPLETED'),
                f'resume requeues a paused job ({resumed.json().get("status")})')
        done = wait(client, paused, headers)
        c.check(done['status'] == 'COMPLETED' and shapes(paused) == shapes(reference),
                'pause then resume ends as the uninterrupted job: the same document')
        c.check(act(paused, 'pause').status_code == 409 and act(paused, 'resume').status_code == 409,
                'a completed job can be neither paused nor resumed (409)')

        models.gate = threading.Event()
        running = submit()
        wait(client, running, headers, until=('RUNNING',))
        queued = submit()
        c.check(client.get('/runs/' + queued, headers=headers).json()['queue_position'] == 1,
                'a second job waits in the queue behind the running one (position 1)')
        waiting = [(e['type'], e['data']) for e in service.events.read(_owner(service, queued)[0], queued)]
        c.check(waiting[:2] == [('status_changed', waiting[0][1]), ('queue_position', {'position': 1,
                                                                                     'workspace_position': 1})]
                and waiting[0][1]['status'] == 'QUEUED',
                f'a job left waiting announces its queue_position right after QUEUED ({waiting[:2]})')
        c.check(act(queued, 'resume').status_code == 409, 'a queued job cannot be resumed (409)')
        c.check(act(queued, 'cancel').json()['status'] == 'CANCELLED', 'cancel on a queued job is immediate')
        c.check(act(running, 'resume').status_code == 409, 'a running job cannot be resumed (409)')
        c.check(act(running, 'cancel').json()['status'] == 'CANCEL_REQUESTED', 'cancel on a running job is requested')
        models.gate.set()
        models.gate = None
        state = wait(client, running, headers)
        c.check(state['status'] == 'CANCELLED' and act(running, 'resume').status_code == 409
                and client.get(f'/runs/{running}/result', headers=headers).status_code == 409,
                'the running job is cancelled at its next safe point: terminal, no result')

        models.gate = threading.Event()
        held = submit()
        wait(client, held, headers, until=('RUNNING',))
        act(held, 'pause')
        models.gate.set()
        models.gate = None
        wait(client, held, headers, until=('PAUSED',))
        c.check(act(held, 'cancel').json()['status'] == 'CANCELLED' and act(held, 'resume').status_code == 409,
                'cancel on a paused job is terminal: it is never resumed')

        original = service.executor.run
        late = {}

        def finishing(workspace_id, run_id):
            outcome = original(workspace_id, run_id)
            if run_id == late.get('run'):  # after the last safe point: the run returned its persisted result
                late['status'] = service.control(workspace_id, run_id, 'pause')['status']
            return outcome
        service.executor.run = finishing
        late['run'] = submit()
        state = wait(client, late['run'], headers)
        service.executor.run = original
        c.check(late.get('status') == 'PAUSE_REQUESTED' and state['status'] == 'COMPLETED'
                and state['late_request'] == 'pause',
                'a pause after the last safe point: the run ends COMPLETED with its result, late_request pause')


def minimal_checks(c, directory):
    """Minimal persistence runs untraced; its stream carries lifecycle events only and says so."""
    clock, models = Clock(), Models()
    config, service = service_for(directory, clock, models, persistence_level='minimal')
    with TestClient(create_app(config, service), base_url='http://localhost', client=('127.0.0.1', 1234),
                    backend_options={'loop_factory': test_loop}) as client:
        headers = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
        ontology = upload(client, headers)
        accepted = client.post('/translations', json={'requirement': CORE['text'], 'ontology_id': ontology},
                               headers=headers)
        c.check(accepted.status_code == 202, 'minimal persistence accepts translations (no longer refused)')
        run = accepted.json()['run_id']
        done = wait(client, run, headers)
        frames = sse(client, f'/runs/{run}/events', headers)
        kinds = [f[1] for f in frames if f[0] is not None]
        workspace = client.get('/workspaces/current', headers=headers).json()['workspace_id']
        directory_of_run = service.executor.directory(workspace, run)
        c.check(done['status'] == 'COMPLETED' and done['progress_detail'] == 'lifecycle_only'
                and 'step' not in kinds and kinds[-1] == 'result_ready'
                and {f[2]['data'].get('progress_detail') for f in frames if f[1] == 'status_changed'}
                == {'lifecycle_only'} and not done['progress_incomplete'],
                f'minimal: lifecycle events only, said by progress_detail, never progress_incomplete ({kinds})')
        c.check(not list(directory_of_run.rglob('events.jsonl')) and (directory_of_run / 'result.json').exists(),
                'minimal: no trace persisted, the result is')
        result = client.get(f'/runs/{run}/result', headers=headers)
        c.check(result.status_code == 200 and result.json()['status'] == 'READY',
                'minimal: the result projection is served')
        add = service.events.add

        def late(workspace, run, kind, **fields):  # the worker commits COMPLETED, then writes result_ready late
            if kind == 'result_ready':
                time.sleep(1.5)
            return add(workspace, run, kind, **fields)
        service.events.add = late
        late_run = client.post('/translations', json={'requirement': CORE['text'], 'ontology_id': ontology},
                               headers=headers).json()['run_id']
        frames = sse(client, f'/runs/{late_run}/events', headers)
        service.events.add = add
        c.check([f[1] for f in frames if f[0] is not None][-1:] == ['result_ready'],
                'a stream that sees COMPLETED before result_ready is stored stays open and ends on result_ready')


def hitl_checks(c, directory):
    """HITL over HTTP: one pending interaction announced when the job waits; stale, multiple and textless
    Other answers refused; the answer resumes the job once; another workspace cannot see or answer it."""
    import tests.integration.batches.test_batch_suspension as hitl
    clock, models = Clock(), Models()
    config, service = service_for(directory, clock, models)
    with TestClient(create_app(config, service), base_url='http://localhost', client=('127.0.0.1', 1234),
                    backend_options={'loop_factory': test_loop}) as client:
        headers = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
        ontology = upload(client, headers)
        models.kits = [hitl.models(1), hitl.models(1)]
        accepted = client.post('/translations', json={'requirement': hitl.routing.TWO_TEXT, 'ontology_id': ontology,
                                                      'interaction_mode': 'hitl'}, headers=headers)
        run = accepted.json()['run_id']
        state = wait(client, run, headers, until=('WAITING_FOR_REVIEW',) + TERMINAL)
        c.check(state['status'] == 'WAITING_FOR_REVIEW', f'a HITL job waits for a person ({state["status"]})')
        asked = announced(service, run, 'interaction_requested')
        listed = client.get(f'/runs/{run}/reviews', headers=headers).json()
        pending = listed['pending']
        c.check(asked == [{'pending': 1, 'interaction_ids': [pending[0]['interaction_id']], 'item_ids': []}],
                f'one interaction_requested, announced by the service as the job waits, naming the interaction '
                f'GET /reviews lists ({asked})')
        c.check(len(pending) == 1 and pending[0]['cardinality'] == 'single'
                and pending[0]['options'][-1]['option_id'] == 'other',
                'GET /reviews lists the pending interaction: single choice, with Other')
        interaction, version = pending[0]['interaction_id'], pending[0]['checkpoint_version']
        option = next(o['option_id'] for o in pending[0]['options'] if o['option_id'] not in ('confirm', 'other'))
        url = f'/runs/{run}/reviews/{interaction}/resolve'
        other = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
        c.check(client.get(f'/runs/{run}/reviews', headers=other).status_code == 404
                and client.post(url, json={'option_ids': [option], 'checkpoint_version': version},
                                headers=other).status_code == 404,
                'another workspace can neither read nor answer the interaction (404)')
        stale = client.post(url, json={'option_ids': [option], 'checkpoint_version': '0' * 64}, headers=headers)
        c.check(stale.status_code == 409 and stale.json()['code'] == 'STALE_CHECKPOINT', 'a stale checkpoint is 409')
        c.check(client.post(url, json={'option_ids': [option, 'other'], 'checkpoint_version': version},
                            headers=headers).status_code == 422, 'two options for a single interaction are 422')
        c.check(client.post(url, json={'option_ids': ['other'], 'checkpoint_version': version},
                            headers=headers).status_code == 422, 'Other without text is 422')
        c.check(client.post(url, json={'option_ids': [option], 'text': 'why', 'checkpoint_version': version},
                            headers=headers).status_code == 422, 'text outside Other is 422')
        c.check(client.get('/runs/' + run, headers=headers).json()['status'] == 'WAITING_FOR_REVIEW',
                'refused answers consume nothing: the job still waits')
        answered = client.post(url, json={'option_ids': [option], 'checkpoint_version': version}, headers=headers)
        c.check(answered.status_code == 202, 'a valid answer is accepted (202) and requeues the job')
        repeated = client.post(url, json={'option_ids': [option], 'checkpoint_version': version}, headers=headers)
        c.check(repeated.status_code == 409, 'the same answer again is refused (409): consumed once')
        done = wait(client, run, headers)
        c.check(done['status'] == 'COMPLETED' and done['result_status'] in ('READY', 'REVIEW_REQUIRED'),
                f'the answered job completes ({done["status"]}, {done["result_status"]}, {done["error_code"]})')
        workspace = client.get('/workspaces/current', headers=headers).json()['workspace_id']
        traced = [json.loads(line) for path in service.executor.directory(workspace, run).rglob('events.jsonl')
                  if not path.parent.name.startswith('rejected-') for line in path.read_text().splitlines() if line]
        published = service.events.read(workspace, run)
        c.check(sum(r.get('record') == 'interaction' for r in traced) >= 2
                and sum(e['type'] == 'step' for e in published) == sum(r.get('record') == 'step' for r in traced)
                and sum(e['type'] == 'interaction_requested' for e in published) == 1,
                'the trace\'s interaction records (requested, answered, resumed) are never public events: one step '
                'event per traced step, one interaction_requested (the service\'s)')


def batch_checks(c, directory):
    """batches over HTTP: independent and combined runs, item projections, and several pending interactions
    answered one by one (an independent HITL batch)."""
    import tests.integration.batches.test_batch_runs as b
    import tests.integration.batches.test_batch_suspension as hitl
    clock, models = Clock(), Models()
    config, service = service_for(directory, clock, models)
    with TestClient(create_app(config, service), base_url='http://localhost', client=('127.0.0.1', 1234),
                    backend_options={'loop_factory': test_loop}) as client:
        headers = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
        ontology = upload(client, headers)
        two = [{'requirement': CORE['text'], 'ontology_id': ontology}] * 2
        models.kits = [b.models_for((b.CORE,), (b.CORE,))]
        accepted = client.post('/batches', json={'mode': 'independent', 'items': two}, headers=headers)
        run, item_ids = accepted.json()['run_id'], [i['item_id'] for i in accepted.json()['items']]
        c.check(accepted.status_code == 202 and len(set(item_ids)) == 2, 'a batch is accepted with two item ids')
        done = wait(client, run, headers)
        items = client.get(f'/runs/{run}/items', headers=headers).json()
        c.check(done['status'] == 'COMPLETED' and [i['item_id'] for i in items] == item_ids
                and {i['status'] for i in items} == {'READY'} and not any(i['partial'] for i in items)
                and done['progress'] == {'total': 2, 'completed': 2},
                f'the independent batch completes, both items READY, progress 2/2 ({done["progress"]})')
        first = item_ids[0]
        result = client.get(f'/runs/{run}/items/{first}/result', headers=headers)
        shacl = client.get(f'/runs/{run}/items/{first}/result/shacl', headers=headers)
        c.check(result.status_code == 200 and result.json()['item_id'] == first and result.json()['valid']
                and shacl.status_code == 200 and 'sh:' in shacl.text,
                "an item's result and SHACL document are served")
        c.check(client.get(f'/runs/{run}/items/itm_{"0" * 32}', headers=headers).status_code == 404
                and client.get(f'/runs/{run}/items/itm_{"0" * 32}/result', headers=headers).status_code == 404,
                'an unknown item is 404')

        models.kits = [b.models_for((b.CORE,), (b.CORE,))]
        combined = client.post('/batches', json={'mode': 'combined', 'items': two}, headers=headers).json()['run_id']
        done = wait(client, combined, headers)
        composition = client.get(f'/runs/{combined}/composition', headers=headers)
        c.check(done['status'] == 'COMPLETED' and client.get(f'/runs/{combined}/result/shacl', headers=headers)
                .status_code == 200 and composition.status_code == 200 and composition.json()['persisted'] is True
                and composition.json()['data'],
                f'a combined batch completes with one document and its composition ({done["status"]}, '
                f'{composition.status_code})')
        independent = client.get(f'/runs/{run}/composition', headers=headers)
        c.check(independent.status_code == 200 and independent.json() == {'persisted': False, 'data': None}
                and client.get(f'/runs/{run}/items/{first}/composition', headers=headers).json()['persisted'],
                "an independent batch's parent has no composition of its own; its items do")
        c.check(client.post('/batches', json={'mode': 'combined', 'items': [dict(two[0], interaction_mode='hitl'),
                                                                            two[1]]}, headers=headers)
                .status_code == 422, 'a combined batch with a HITL item is refused (422)')

        hitl_two = [{'requirement': hitl.routing.TWO_TEXT, 'ontology_id': ontology, 'interaction_mode': 'hitl'}] * 2
        models.kits = [hitl.models(2), hitl.models(1), hitl.models(1), hitl.models(1)]
        accepted = client.post('/batches', json={'mode': 'independent', 'items': hitl_two}, headers=headers).json()
        run, item_ids = accepted['run_id'], [i['item_id'] for i in accepted['items']]
        wait(client, run, headers, until=('WAITING_FOR_REVIEW',) + TERMINAL)
        asked = announced(service, run, 'interaction_requested')
        pending = client.get(f'/runs/{run}/reviews', headers=headers).json()['pending']
        c.check(asked == [{'pending': 2, 'interaction_ids': sorted(p['interaction_id'] for p in pending),
                           'item_ids': sorted(item_ids)}] and len(pending) == 2
                and {p['item_id'] for p in pending} == set(item_ids),
                f'an independent HITL batch announces both pending items and lists them ({len(asked)}, {len(pending)})')
        for round_, entry in enumerate(pending, 1):
            option = next(o['option_id'] for o in entry['options'] if o['option_id'] not in ('confirm', 'other'))
            if round_ == 1:
                models.gate = threading.Event()
            answered = client.post(f'/runs/{run}/reviews/{entry["interaction_id"]}/resolve',
                                   json={'option_ids': [option], 'checkpoint_version': entry['checkpoint_version']},
                                   headers=headers)
            if round_ == 1:  # the answered item is paused inside its own resumption: the job is the batch, PAUSED
                wait(client, run, headers, until=('RUNNING',))
                client.post(f'/runs/{run}/pause', headers=headers)
                models.gate.set()
                models.gate = None
                paused = wait(client, run, headers, until=('PAUSED',) + TERMINAL)
                c.check(paused['status'] == 'PAUSED' and paused['pause_reason'] == 'manual',
                        f'an item paused inside its own resumption pauses the batch job ({paused["status"]})')
                c.check(client.post(f'/runs/{run}/resume', headers=headers).status_code == 200,
                        'the paused batch job resumes')
            state = wait(client, run, headers, until=('WAITING_FOR_REVIEW',) + TERMINAL
                         if round_ == 1 else TERMINAL)
            left = client.get(f'/runs/{run}/reviews', headers=headers).json()['pending']
            c.check(answered.status_code == 202 and (state['status'], len(left)) == (
                ('WAITING_FOR_REVIEW', 1) if round_ == 1 else ('COMPLETED', 0)),
                f'answer {round_} of 2: the item resumes, {2 - round_} interaction(s) left ({state["status"]})')


def recovery_checks(c, directory):
    """restart recovery and the budget reset scheduler: a stopped service leaves its running job PAUSED at a safe
    point (resumable after restart); a job found RUNNING with a checkpoint after a crash is PAUSED, without one
    FAILED; a budget stop is PAUSED(budget) and requeued by the next period's reset only; WAITING jobs cancel."""
    import tests.integration.batches.test_batch_suspension as hitl
    from tests.integration.workflows.test_run_control import BudgetRefusal
    clock, models = Clock(), Models()
    config, service = service_for(directory, clock, models)
    request = None
    with TestClient(create_app(config, service), base_url='http://localhost', client=('127.0.0.1', 1234),
                    backend_options={'loop_factory': test_loop}) as client:
        headers = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
        ontology = upload(client, headers)
        request = {'requirement': CORE['text'], 'ontology_id': ontology}
        models.gate = threading.Event()
        stopped = client.post('/translations', json=request, headers=headers).json()['run_id']
        wait(client, stopped, headers, until=('RUNNING',))
        workspace = client.get('/workspaces/current', headers=headers).json()['workspace_id']
        stopper = threading.Thread(target=service.stop)
        stopper.start()  # the stop is observed at the job's next safe point, once its model call returns
        time.sleep(0.2)
        models.gate.set()
        models.gate = None
        stopper.join(30)
        c.check(not stopper.is_alive() and service.jobs.get(workspace, stopped)['status'] == 'PAUSED',
                'stopping the service pauses its running job at a safe point, with its checkpoint')
        reason = service.jobs.get(workspace, stopped)['pause_reason']
        c.check(reason == 'interrupted', f'a pause caused by the service stopping says interrupted, not manual (nobody asked for it) ({reason})')
    restarted = Service(config, clock, models_factory=models)
    with TestClient(create_app(config, restarted), base_url='http://localhost', client=('127.0.0.1', 1234),
                    backend_options={'loop_factory': test_loop}) as client:
        c.check(client.post(f'/runs/{stopped}/resume', headers=headers).status_code == 200
                and wait(client, stopped, headers)['status'] == 'COMPLETED',
                'after a restart the paused job resumes and completes')

        models.kits = [hitl.models(1)]
        waiting = client.post('/translations', json=dict(request, requirement=hitl.routing.TWO_TEXT,
                                                         interaction_mode='hitl'), headers=headers).json()['run_id']
        wait(client, waiting, headers, until=('WAITING_FOR_REVIEW',))
        c.check(client.post(f'/runs/{waiting}/cancel', headers=headers).json()['status'] == 'CANCELLED'
                and client.get(f'/runs/{waiting}/reviews', headers=headers).json()['pending'] == [],
                'a job waiting for a person cancels at once; its interaction is gone')

        kit = cli.scripted()
        kit['decomposer'] = BudgetRefusal(kit['decomposer'])
        models.kits = [kit]
        budget = client.post('/translations', json=request, headers=headers).json()['run_id']
        state = wait(client, budget, headers, until=('PAUSED',) + TERMINAL)
        c.check(state['status'] == 'PAUSED' and state['pause_reason'] == 'budget',
                f'a budget refusal pauses the job: PAUSED, budget ({state["status"]}, {state["pause_reason"]})')
        restarted.reset_budget()
        c.check(client.get('/runs/' + budget, headers=headers).json()['status'] == 'PAUSED',
                'a reset within the same budget period requeues nothing')
        clock.advance(86400)
        restarted.reset_budget()
        c.check(wait(client, budget, headers)['status'] == 'COMPLETED',
                "the next period's reset requeues the budget pause, which completes")
        models.gate = threading.Event()
        held = client.post('/translations', json=request, headers=headers).json()['run_id']
        wait(client, held, headers, until=('RUNNING',))
        client.post(f'/runs/{held}/pause', headers=headers)
        models.gate.set()
        models.gate = None
        wait(client, held, headers, until=('PAUSED',))
    # A crash: the database still says RUNNING. ``held`` has its real, unconsumed checkpoint on disk; ``budget``
    # completed (its checkpoints consumed and archived).
    with restarted.db.transaction() as connection:
        connection.execute("UPDATE jobs SET status='RUNNING' WHERE id IN (?,?)", (held, budget))
    crashed = Service(config, clock, models_factory=models)
    with TestClient(create_app(config, crashed), base_url='http://localhost', client=('127.0.0.1', 1234),
                    backend_options={'loop_factory': test_loop}) as client:  # the real startup runs the recovery
        c.check(crashed.jobs.get(workspace, held)['status'] == 'PAUSED'
                and crashed.jobs.get(workspace, held)['pause_reason'] == 'interrupted',
                'after a crash, a job RUNNING with its resumable checkpoint is PAUSED (interrupted)')
        c.check(crashed.jobs.get(workspace, budget)['status'] == 'FAILED'
                and crashed.jobs.get(workspace, budget)['error_code'] == 'PROCESS_INTERRUPTED',
                'after a crash, a job RUNNING without a resumable checkpoint is FAILED (PROCESS_INTERRUPTED)')
        last = {run: [e['data'].get('status') for e in crashed.events.read(workspace, run)
                      if e['type'] == 'status_changed'][-1] for run in (held, budget)}
        frames = sse(client, f'/runs/{budget}/events', headers)
        c.check(last == {held: 'PAUSED', budget: 'FAILED'} and frames and frames[-1][1] == 'status_changed'
                and frames[-1][2]['data']['status'] == 'FAILED',
                f'the recovery announces each changed job; the failed job\'s stream ends on it ({last})')


def reprojection_checks(c, directory):
    """Live observer events and the end-of-segment reprojection from the persisted trace share one identity
    per step, a combined recovery round's segment included: reprojecting adds no duplicate."""
    import tests.integration.batches.test_batch_runs as b
    from text2shacl.runtime.execution import ExecutionResources
    from text2shacl.runtime.runs import execute_run
    clock = Clock()
    config, service = service_for(directory, clock, Models())
    workspace = service.workspaces.create()['workspace_id']
    run = service.jobs.submit(workspace)['id']
    service.events.start()
    try:
        observer = service.events.observer(workspace, run)
        handed = []
        resources = ExecutionResources(trace_observer=lambda payload: (handed.append(payload), observer(payload)))
        batch = b.load('api-recovery', 'combined', b.RECOVERY_ITEMS, files={'rules.ttl': b.COMBINED_LAYOUT},
                       validation={'custom_shacl_for_shacl': ['rules.ttl']})
        outcome = execute_run(batch, models=b.recovery_models(), cwd=b.TMP, resources=resources)
        service.events.finish_segment(workspace, run, outcome.run_directory)
        steps = [e for e in service.events.read(workspace, run) if e['type'] == 'step']
        live = [p for p in handed if p['kind'] == 'step']
        c.check(outcome.combined['recoveries'] and any(p['segment'].startswith('recovery-') for p in live)
                and len(steps) == len(live) and not service.jobs.get(workspace, run)['progress_incomplete'],
                f'reprojection after a combined recovery adds no duplicate step ({len(steps)} stored, {len(live)} live)')
    finally:
        service.events.stop()


def packaging_checks(c, directory):
    """The installable package is self-contained (the service runs from an install), and the
    preinstalled manifest's pinned paths resolve against the administrator's base_dir, never the install location."""
    import ast
    from unittest.mock import patch
    from tests.support.api.support import ROOT
    from text2shacl.service import settings as service_settings
    from text2shacl.service.settings import DeploymentSettings, Preinstalled
    offenders = []
    for path in sorted((ROOT / 'src' / 'text2shacl').rglob('*.py')):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                [node.module] if isinstance(node, ast.ImportFrom) and node.module and node.level == 0 else [])
            offenders += [f'{path.relative_to(ROOT)}: {n}' for n in names
                          if n.split('.')[0] in ('evaluation', 'tests', 'scripts', 'experiments')]
    c.check(not offenders, f'no module of the installable package imports evaluation, tests or scripts {offenders}')
    with patch.object(service_settings, 'source_checkout', return_value=None):
        c.check(Preinstalled().locations() == (None, None),
                'an installed package declares no preinstalled ontology by default (no repository assumed)')
        c.raises(ValueError, lambda: Preinstalled(manifest=str(ROOT / 'tests/fixtures/configurations/api_preinstalled.json'))
                 .locations(), 'an installed package refuses a manifest without its base_dir')
    # Contract reopened (2026-12-09 21:15): a source checkout no longer defaults to the benchmark's manifest,
    # because the runtime package names no benchmark (test_nl2shacl_ontology_adapter). An explicit manifest still
    # takes the checkout as its base_dir.
    c.check(Preinstalled().locations() == (None, None),
            'from the source checkout too, no manifest is assumed: no preinstalled ontology unless declared')
    declared = Preinstalled(manifest=str(ROOT / 'tests/fixtures/configurations/api_preinstalled.json')).locations()
    c.check(declared == ((ROOT / 'tests/fixtures/configurations/api_preinstalled.json').resolve(), ROOT.resolve()),
            'from the source checkout an explicit manifest takes the checkout as its base_dir')
    c.check(Preinstalled(manifest=None).locations() == (None, None), 'manifest: null declares none explicitly')
    remote = settings(directory, remote=True).model_dump()
    for missing in ('base_dir', 'manifest'):
        raw = dict(remote, preinstalled={k: v for k, v in remote['preinstalled'].items() if k != missing})
        c.raises(ValueError, lambda r=raw: DeploymentSettings.model_validate(r),
                 f'remote refuses a preinstalled block without an explicit {missing}')
    clock = Clock()
    config, service = service_for(directory, clock, Models(), preinstalled=Preinstalled(manifest=None))
    service.start()
    try:
        workspace = service.workspaces.create()['workspace_id']
        c.check(service.catalog.list(workspace, include_preinstalled=True) == [],
                'a service with no declared manifest starts and lists no preinstalled ontology')
    finally:
        service.stop()


PLANTED_PROVIDER = 'PLANTED-PROVIDER-ECHO of the operator prompt at /srv/operator-private/cache'


def provider_failure_checks(c, directory):
    """A provider's error text is the operator's diagnostic, never public. A
    provider failure is planted once for the whole run (the Decomposer: a SYSTEM reason) and once for one constraint
    (the Grounder: an operational execution failure); the persisted record keeps the text, no projection shows it."""
    clock, models = Clock(), Models()
    config, service = service_for(directory, clock, models)
    with TestClient(create_app(config, service), base_url='http://localhost', client=('127.0.0.1', 1234),
                    backend_options={'loop_factory': test_loop}) as client:
        headers = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
        ontology = upload(client, headers)
        workspace = client.get('/workspaces/current', headers=headers).json()['workspace_id']
        for role, scope in (('decomposer', 'run'), ('grounder', 'constraint')):
            kit = cli.scripted()
            kit[role].replies[0] = RuntimeError('Databricks API error 400: ' + PLANTED_PROVIDER)
            models.kits.append(kit)
            run = client.post('/translations', json={'requirement': CORE['text'], 'ontology_id': ontology},
                              headers=headers).json()['run_id']
            done = wait(client, run, headers)
            persisted = ' '.join(path.read_text() for path in service.executor.directory(workspace, run).rglob('*.json'))
            c.check(PLANTED_PROVIDER in persisted,
                    f'a {scope}-level provider failure is kept in the private record ({done["status"]})')
            texts = {suffix or '/': client.get(f'/runs/{run}{suffix}', headers=headers).text
                     for suffix in ('', '/result', '/understanding', '/generation', '/composition', '/reviews')}
            texts['/events'] = ' '.join(json.dumps(frame[2]) for frame in sse(client, f'/runs/{run}/events', headers))
            leaking = [name for name, text in texts.items()
                       if 'PLANTED-PROVIDER' in text or '/srv/operator-private' in text]
            c.check(not leaking, f'a {scope}-level provider failure\'s text reaches no public projection {leaking}')


def informative_checks(c, directory):
    """A result's Reviews are its informative reviews. A constraint whose
    Grounder fails falls back to a deterministic shape and the run persists one Review for it; ``GET /reviews`` and the
    result both serve it with the fields a person needs: its id, the comment, the anchored shape and its Turtle."""
    clock, models = Clock(), Models()
    config, service = service_for(directory, clock, models)
    with TestClient(create_app(config, service), base_url='http://localhost', client=('127.0.0.1', 1234),
                    backend_options={'loop_factory': test_loop}) as client:
        headers = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
        ontology = upload(client, headers)
        workspace = client.get('/workspaces/current', headers=headers).json()['workspace_id']
        kit = cli.scripted()
        kit['grounder'].replies[0] = RuntimeError('a grounder failure')
        models.kits.append(kit)
        run = client.post('/translations', json={'requirement': CORE['text'], 'ontology_id': ontology},
                          headers=headers).json()['run_id']
        wait(client, run, headers)
        persisted = json.loads((service.executor.directory(workspace, run) / 'result.json').read_text())
        review = (persisted.get('details') or {}).get('reviews') or []
        c.check(len(review) == 1 and review[0].get('comment'), 'the run persists one Review with a comment')
        body = client.get(f'/runs/{run}/reviews', headers=headers).json()
        informative = body['informative']
        c.check(body['pending'] == [] and len(informative) == 1
                and informative[0].get('review_id') == review[0]['review_id']
                and informative[0].get('comment') == review[0]['comment']
                and informative[0].get('anchors', [{}])[0].get('shape', {}).get('iri')
                == review[0]['anchors'][0]['shape']['iri']
                and informative[0]['anchors'][0].get('fragment', {}).get('turtle')
                == review[0]['anchors'][0]['fragment']['turtle'],
                f'GET /reviews serves the persisted Review as informative: id, comment, anchor, Turtle ({informative})')
        result = client.get(f'/runs/{run}/result', headers=headers).json()
        c.check(result['details'].get('reviews') == informative,
                'the result and GET /reviews project the same Review')


def duplicate_answer_checks(c, directory):
    """finding 2 (single consumption): an answer that passed validation and is admitted only
    after the same checkpoint's answer was consumed is refused, even though the batch waits again (for its other
    item). Without that, the obsolete answer would requeue the job against a consumed checkpoint and fail it."""
    import tests.integration.batches.test_batch_suspension as hitl
    import text2shacl.service.reviews as reviews_module
    from text2shacl.service.errors import ServiceError
    clock, models = Clock(), Models()
    config, service = service_for(directory, clock, models)
    with TestClient(create_app(config, service), base_url='http://localhost', client=('127.0.0.1', 1234),
                    backend_options={'loop_factory': test_loop}) as client:
        headers = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
        ontology = upload(client, headers)
        workspace = client.get('/workspaces/current', headers=headers).json()['workspace_id']
        items = [{'requirement': hitl.routing.TWO_TEXT, 'ontology_id': ontology, 'interaction_mode': 'hitl'}] * 2
        models.kits = [hitl.models(2), hitl.models(1), hitl.models(1)]
        run = client.post('/batches', json={'mode': 'independent', 'items': items}, headers=headers).json()['run_id']
        wait(client, run, headers, until=('WAITING_FOR_REVIEW',) + TERMINAL)
        first, second = client.get(f'/runs/{run}/reviews', headers=headers).json()['pending']
        answer = {'option_ids': [next(o['option_id'] for o in first['options']
                                      if o['option_id'] not in ('confirm', 'other'))],
                  'checkpoint_version': first['checkpoint_version']}
        reached, release, outcome = threading.Event(), threading.Event(), {}
        original = reviews_module.private_directory

        def stalled_directory(path):  # the answer's last step before its admission transaction
            if threading.current_thread().name == 'delayed-answer':
                reached.set()
                release.wait(30)
            return original(path)

        def delayed():
            try:
                outcome['job'] = service.reviews.resolve(workspace, run, first['interaction_id'], dict(answer))
            except ServiceError as exc:
                outcome['error'] = (exc.status, exc.code)
        reviews_module.private_directory = stalled_directory
        try:
            thread = threading.Thread(target=delayed, name='delayed-answer')
            thread.start()
            reached.wait(30)
            prompt = client.post(f'/runs/{run}/reviews/{first["interaction_id"]}/resolve', json=answer,
                                 headers=headers)
            waiting = wait(client, run, headers, until=('WAITING_FOR_REVIEW',) + TERMINAL)
            release.set()
            thread.join(30)
        finally:
            reviews_module.private_directory = original
        c.check(prompt.status_code == 202 and waiting['status'] == 'WAITING_FOR_REVIEW',
                f'the first answer is admitted and the batch waits again for its other item ({waiting["status"]})')
        c.check(outcome.get('error') == (409, 'INVALID_TRANSITION') and 'job' not in outcome,
                f'the delayed duplicate of a consumed checkpoint is refused (409) ({outcome})')
        state = client.get('/runs/' + run, headers=headers).json()
        left = client.get(f'/runs/{run}/reviews', headers=headers).json()['pending']
        c.check(state['status'] == 'WAITING_FOR_REVIEW' and [p['interaction_id'] for p in left]
                == [second['interaction_id']], f'the refusal consumes nothing: the batch still waits for its other '
                f'item ({state["status"]}, {len(left)})')
        last = {'option_ids': [next(o['option_id'] for o in second['options']
                                    if o['option_id'] not in ('confirm', 'other'))],
                'checkpoint_version': second['checkpoint_version']}
        client.post(f'/runs/{run}/reviews/{second["interaction_id"]}/resolve', json=last, headers=headers)
        done = wait(client, run, headers)
        c.check(done['status'] == 'COMPLETED', f'the batch completes once its other item is answered ({done["status"]}, '
                f'{done["error_code"]})')


def late_cancel_checks(c, directory):
    """A cancellation that arrives after the runtime stopped (a manual pause's
    checkpoint, or a suspension for an answer) and before the worker commits that stop wins: the job is CANCELLED,
    its checkpoint archived, never FAILED. The race is pinned: the cancellation is applied right after the worker
    reads the job back."""
    import tests.integration.batches.test_batch_suspension as hitl
    clock, models = Clock(), Models()
    config, service = service_for(directory, clock, models)
    with TestClient(create_app(config, service), base_url='http://localhost', client=('127.0.0.1', 1234),
                    backend_options={'loop_factory': test_loop}) as client:
        headers = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
        ontology = upload(client, headers)
        workspace = client.get('/workspaces/current', headers=headers).json()['workspace_id']
        run_original, get_original, armed = service.executor.run, service.jobs.get, set()

        def run_then_arm(workspace_id, run_id):
            outcome = run_original(workspace_id, run_id)
            armed.add(run_id)
            return outcome

        def get_then_cancel(workspace_id, run_id):
            job = get_original(workspace_id, run_id)
            if run_id in armed and threading.current_thread().name.startswith('text2shacl-worker'):
                armed.discard(run_id)
                service.control(workspace_id, run_id, 'cancel')
            return job
        service.executor.run, service.jobs.get = run_then_arm, get_then_cancel
        try:
            models.gate = threading.Event()
            paused = client.post('/translations', json={'requirement': CORE['text'], 'ontology_id': ontology},
                                 headers=headers).json()['run_id']
            wait(client, paused, headers, until=('RUNNING',))
            client.post(f'/runs/{paused}/pause', headers=headers)
            models.gate.set()
            models.gate = None
            after_pause = wait(client, paused, headers)
            models.kits = [hitl.models(1)]
            asked = client.post('/translations', json={'requirement': hitl.routing.TWO_TEXT, 'ontology_id': ontology,
                                                       'interaction_mode': 'hitl'}, headers=headers).json()['run_id']
            after_question = wait(client, asked, headers)
        finally:
            service.executor.run, service.jobs.get = run_original, get_original
        for run, done, stop in ((paused, after_pause, 'a manual pause'), (asked, after_question, 'a suspension')):
            live = list(service.executor.directory(workspace, run).rglob('suspended_state.json'))
            c.check(done['status'] == 'CANCELLED' and done['error_code'] is None and not live,
                    f'a cancellation after {stop} was produced wins: CANCELLED, checkpoint archived '
                    f'({done["status"]}, {done["error_code"]}, {len(live)} live)')
            c.check(client.post(f'/runs/{run}/resume', headers=headers).status_code == 409,
                    f'the job cancelled after {stop} cannot resume (409)')


def crash_waiting_checks(c, directory):
    """A crash after the runtime persisted a question and before the worker
    committed WAITING_FOR_REVIEW recovers as WAITING_FOR_REVIEW, its interactions listed and answerable, never as a
    PAUSED job that cannot resume without an answer. Both for a run and an independent batch."""
    import tests.integration.batches.test_batch_suspension as hitl
    clock, models = Clock(), Models()
    config, service = service_for(directory, clock, models)
    with TestClient(create_app(config, service), base_url='http://localhost', client=('127.0.0.1', 1234),
                    backend_options={'loop_factory': test_loop}) as client:
        headers = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
        ontology = upload(client, headers)
        workspace = client.get('/workspaces/current', headers=headers).json()['workspace_id']
        item = {'requirement': hitl.routing.TWO_TEXT, 'ontology_id': ontology, 'interaction_mode': 'hitl'}
        models.kits = [hitl.models(1), hitl.models(2)]
        single = client.post('/translations', json=item, headers=headers).json()['run_id']
        wait(client, single, headers, until=('WAITING_FOR_REVIEW',) + TERMINAL)
        batch = client.post('/batches', json={'mode': 'independent', 'items': [item] * 2},
                            headers=headers).json()['run_id']
        wait(client, batch, headers, until=('WAITING_FOR_REVIEW',) + TERMINAL)
    with service.db.transaction() as connection:  # the crash: the database still says RUNNING
        connection.execute("UPDATE jobs SET status='RUNNING' WHERE id IN (?,?)", (single, batch))
    models.kits = [hitl.models(1), hitl.models(1), hitl.models(1)]
    crashed = Service(config, clock, models_factory=models)
    with TestClient(create_app(config, crashed), base_url='http://localhost', client=('127.0.0.1', 1234),
                    backend_options={'loop_factory': test_loop}) as client:
        for run, expected in ((single, 1), (batch, 2)):
            state = crashed.jobs.get(workspace, run)
            pending = client.get(f'/runs/{run}/reviews', headers=headers).json()['pending']
            asked = announced(crashed, run, 'interaction_requested')
            c.check(state['status'] == 'WAITING_FOR_REVIEW' and len(pending) == expected and asked
                    and asked[-1]['pending'] == expected,
                    f'after a crash, a job whose runtime persisted a question waits for it: WAITING_FOR_REVIEW, '
                    f'{expected} interaction(s) listed and announced ({state["status"]}, {len(pending)})')
            for entry in pending:
                option = next(o['option_id'] for o in entry['options'] if o['option_id'] not in ('confirm', 'other'))
                answered = client.post(f'/runs/{run}/reviews/{entry["interaction_id"]}/resolve',
                                       json={'option_ids': [option], 'checkpoint_version': entry['checkpoint_version']},
                                       headers=headers)
                wait(client, run, headers, until=('WAITING_FOR_REVIEW',) + TERMINAL)
            done = wait(client, run, headers)
            c.check(answered.status_code == 202 and done['status'] == 'COMPLETED',
                    f'answered after the crash, it completes ({done["status"]}, {done["error_code"]})')


def event_order_checks(c, directory):
    """The stored events follow the job's transitions in commit
    order. The submission's announcement is delayed until a worker has run the job to completion: the log still
    reads QUEUED, RUNNING, ..., COMPLETED, result_ready and nothing stale follows its closing event."""
    clock, models = Clock(), Models()
    config, service = service_for(directory, clock, models)
    with TestClient(create_app(config, service), base_url='http://localhost', client=('127.0.0.1', 1234),
                    backend_options={'loop_factory': test_loop}) as client:
        headers = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
        ontology = upload(client, headers)
        workspace = client.get('/workspaces/current', headers=headers).json()['workspace_id']
        original, delayed = service._event, []

        def late_announcement(workspace_id, run_id, status):
            if status == 'QUEUED' and not delayed and not threading.current_thread().name.startswith('text2shacl'):
                delayed.append(run_id)
                deadline = time.monotonic() + 30
                while service.jobs.get(workspace_id, run_id)['status'] != 'COMPLETED' and time.monotonic() < deadline:
                    time.sleep(0.02)
            return original(workspace_id, run_id, status)
        service._event = late_announcement
        try:
            run = client.post('/translations', json={'requirement': CORE['text'], 'ontology_id': ontology},
                              headers=headers).json()['run_id']
            wait(client, run, headers)
        finally:
            service._event = original
        events = service.events.read(workspace, run)
        statuses = [e['data']['status'] for e in events if e['type'] == 'status_changed']
        c.check(delayed == [run] and statuses == ['QUEUED', 'RUNNING', 'COMPLETED']
                and events[-1]['type'] == 'result_ready' and [e['seq'] for e in events] == list(range(1, len(events) + 1)),
                f'a late announcement never reorders the log: QUEUED, RUNNING, COMPLETED, result_ready last '
                f'({statuses}, {[e["type"] for e in events][-3:]})')
        # The narrower window: the announcement reads the job while it is QUEUED, and only writes its queue_position
        # once the job has completed. The supplementary event must still not follow a later status.
        get, local, stale = service.jobs.get, threading.local(), []

        def announcing(workspace_id, run_id, status):
            local.announcing = status == 'QUEUED' and not stale
            try:
                return original(workspace_id, run_id, status)
            finally:
                local.announcing = False

        def read_then_wait(workspace_id, run_id):
            job = get(workspace_id, run_id)
            if getattr(local, 'announcing', False) and job['status'] == 'QUEUED':
                local.announcing = False
                stale.append(run_id)
                deadline = time.monotonic() + 30
                while get(workspace_id, run_id)['status'] != 'COMPLETED' and time.monotonic() < deadline:
                    time.sleep(0.02)
            return job
        service._event, service.jobs.get = announcing, read_then_wait
        try:
            second = client.post('/translations', json={'requirement': CORE['text'], 'ontology_id': ontology},
                                 headers=headers).json()['run_id']
            wait(client, second, headers)
        finally:
            service._event, service.jobs.get = original, get
        events = service.events.read(workspace, second)
        c.check(stale == [second] and events[-1]['type'] == 'result_ready'
                and not any(e['type'] == 'queue_position' for e in events),
                f'a supplementary event read before a later transition is not written after it: no queue_position '
                f'once the job ran ({[e["type"] for e in events][-3:]})')


def reader_lease_checks(c, directory):
    """Reading a result holds the workspace's files. A deletion that
    arrives in the middle of a read neither removes them under it nor turns the read into an error: it is the
    retryable 409 of a workspace in use, and the read completes."""
    import text2shacl.service.results as results_module
    from text2shacl.service.errors import ServiceError
    clock, models = Clock(), Models()
    config, service = service_for(directory, clock, models)
    with TestClient(create_app(config, service), base_url='http://localhost', client=('127.0.0.1', 1234),
                    backend_options={'loop_factory': test_loop}) as client:
        headers = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
        ontology = upload(client, headers)
        workspace = client.get('/workspaces/current', headers=headers).json()['workspace_id']
        run = client.post('/translations', json={'requirement': CORE['text'], 'ontology_id': ontology},
                          headers=headers).json()['run_id']
        wait(client, run, headers)
        original, outcome = results_module.load_case_details, {}

        def deleted_meanwhile(path):  # the read has found result.json; now a deletion arrives
            def remove():
                try:
                    service.workspaces.delete(workspace)
                    outcome['delete'] = 'deleted'
                except ServiceError as exc:
                    outcome['delete'] = (exc.status, exc.retryable)
            remover = threading.Thread(target=remove)
            remover.start()
            remover.join(30)
            return original(path)
        results_module.load_case_details = deleted_meanwhile
        try:
            try:
                outcome['read'] = service.results.result(workspace, run)['status']
            except Exception as exc:  # noqa: BLE001 - the defect: a vanished file under the read
                outcome['read'] = type(exc).__name__
        finally:
            results_module.load_case_details = original
        c.check(outcome == {'delete': (409, True), 'read': 'READY'},
                f'a deletion during a result read is a retryable 409 and the read completes ({outcome})')


def combined_document_checks(c, directory):
    """A budget stop inside a combined batch's document phase is not
    resumable (the runtime refuses it with document_phase_not_resumable). The service never advertises it as a
    resumable PAUSED job: neither when the worker settles it, nor when a restart recovers it."""
    from unittest.mock import patch
    from text2shacl.runtime.run_control import RunInterrupted
    clock, models = Clock(), Models()
    config, service = service_for(directory, clock, models)
    with TestClient(create_app(config, service), base_url='http://localhost', client=('127.0.0.1', 1234),
                    backend_options={'loop_factory': test_loop}) as client:
        headers = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
        ontology = upload(client, headers)
        workspace = client.get('/workspaces/current', headers=headers).json()['workspace_id']
        item = {'requirement': CORE['text'], 'ontology_id': ontology}
        with patch('text2shacl.runtime.batch_runs.CombinedRun.run', side_effect=RunInterrupted('budget', 'document')):
            settled = client.post('/batches', json={'mode': 'combined', 'items': [item]},
                                  headers=headers).json()['run_id']
            state = wait(client, settled, headers, until=('PAUSED',) + TERMINAL)
            crashed = client.post('/batches', json={'mode': 'combined', 'items': [item]},
                                  headers=headers).json()['run_id']
            wait(client, crashed, headers, until=('PAUSED',) + TERMINAL)
        items = client.get(f'/runs/{settled}/items', headers=headers)
        resumed = client.post(f'/runs/{settled}/resume', headers=headers)
        c.check(state['status'] == 'FAILED' and state['error_code'] == 'DOCUMENT_PHASE_NOT_RESUMABLE'
                and state['pause_reason'] is None and items.status_code == 200 and len(items.json()) == 1
                and resumed.status_code == 409,
                f'a budget stop in the combined document phase fails as DOCUMENT_PHASE_NOT_RESUMABLE, never PAUSED; '
                f'its item records stay readable and it cannot be resumed ({state["status"]}, {state["error_code"]}, '
                f'{items.status_code}, {resumed.status_code})')
    with service.db.transaction() as connection:  # the crash: the runtime persisted the stop, the database did not
        connection.execute("UPDATE jobs SET status='RUNNING', error_code=NULL WHERE id=?", (crashed,))
    restarted = Service(config, clock, models_factory=models)
    with TestClient(create_app(config, restarted), base_url='http://localhost', client=('127.0.0.1', 1234),
                    backend_options={'loop_factory': test_loop}) as client:
        state = restarted.jobs.get(workspace, crashed)
        resumed = client.post(f'/runs/{crashed}/resume', headers=headers)
        c.check(restarted.recovered_stop(workspace, crashed) is None and state['status'] == 'FAILED'
                and state['error_code'] == 'PROCESS_INTERRUPTED' and resumed.status_code == 409,
                f'after a crash, a combined document-phase stop recovers FAILED (PROCESS_INTERRUPTED), not a PAUSED '
                f'job whose resume fails ({state["status"]}, {state["error_code"]}, {resumed.status_code})')


def accepted_lease_checks(c, directory):
    """The 202 of an admission reads the request it admitted
    while holding the workspace's files. A deletion arriving in the middle is the retryable 409 of a workspace in use;
    the admission answers 202, never a 500 from a request file vanishing under the read."""
    from text2shacl.service.errors import ServiceError
    clock, models = Clock(), Models()
    config, service = service_for(directory, clock, models)
    with TestClient(create_app(config, service), base_url='http://localhost', client=('127.0.0.1', 1234),
                    backend_options={'loop_factory': test_loop}) as client:
        headers = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
        ontology = upload(client, headers)
        workspace = client.get('/workspaces/current', headers=headers).json()['workspace_id']
        original, outcome = Path.read_text, {}

        def deleted_meanwhile(path, *args, **kwargs):  # the response has found its request file; a deletion arrives
            # Only the read the response makes itself (accepted -> payload): the snapshot's item listing before it is
            # a reader with its own hold. The check below requires that the deletion did happen here.
            caller = sys._getframe(1)
            if path.parent.name == 'requests' and caller.f_code.co_name == 'payload' \
                    and caller.f_back.f_code.co_name == 'accepted' and 'delete' not in outcome:
                run = path.stem
                deadline = time.monotonic() + 30
                while service.jobs.get(workspace, run)['status'] not in TERMINAL and time.monotonic() < deadline:
                    time.sleep(0.02)

                def remove():
                    try:
                        service.workspaces.delete(workspace)
                        outcome['delete'] = 'deleted'
                    except ServiceError as exc:
                        outcome['delete'] = (exc.status, exc.retryable)
                remover = threading.Thread(target=remove)
                remover.start()
                remover.join(30)
            return original(path, *args, **kwargs)
        Path.read_text = deleted_meanwhile
        try:
            response = client.post('/translations', json={'requirement': CORE['text'], 'ontology_id': ontology},
                                   headers=headers)
        finally:
            Path.read_text = original
        c.check(outcome == {'delete': (409, True)} and response.status_code == 202 and response.json().get('run_id'),
                f'a deletion during the response to an admission is a retryable 409 and the admission answers 202 '
                f'({outcome}, {response.status_code})')


def consumed_interruption_checks(c, directory):
    """finding: a crash after the runtime made a batch's pending interruption
    consumed (its durable consumption marker) and before it archived the interruption leaves a stop the runtime
    refuses to resume. Restart never advertises it as a resumable PAUSED job, for an independent or a combined batch."""
    from unittest.mock import patch
    import text2shacl.runtime.batch_runs as batch_runs
    from text2shacl.runtime.run_control import RunInterrupted
    from text2shacl.service.executor import JobControl
    clock, models = Clock(), Models()
    config, service = service_for(directory, clock, models)
    runs = {}
    with TestClient(create_app(config, service), base_url='http://localhost', client=('127.0.0.1', 1234),
                    backend_options={'loop_factory': test_loop}) as client:
        headers = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
        ontology = upload(client, headers)
        workspace = client.get('/workspaces/current', headers=headers).json()['workspace_id']
        before, archive = JobControl.before_node, batch_runs._archive_checkpoint
        for mode in ('independent', 'combined'):
            def pause_at_item(self, node):
                if node == 'batch_item':
                    raise RunInterrupted('manual_pause', node)
                return before(self, node)
            with patch.object(JobControl, 'before_node', pause_at_item):
                run = client.post('/batches', json={'mode': mode, 'items': [
                    {'requirement': CORE['text'], 'ontology_id': ontology}]}, headers=headers).json()['run_id']
                paused = wait(client, run, headers, until=('PAUSED',) + TERMINAL)['status']
            cut = []

            def crash_after_consumption(path, read, run=run):
                if Path(path) == service.executor.directory(workspace, run):
                    cut.append(bool(list(Path(path).glob('consumed-batch-*.json'))))
                    raise RuntimeError('the process dies here: the consumption is durable, the archive is not')
                return archive(path, read)
            with patch.object(batch_runs, '_archive_checkpoint', crash_after_consumption):
                client.post(f'/runs/{run}/resume', headers=headers)
                wait(client, run, headers)
            runs[mode] = (run, paused, cut)
    with service.db.transaction() as connection:  # the crash: the database still says RUNNING
        for run, _, _ in runs.values():
            connection.execute("UPDATE jobs SET status='RUNNING', error_code=NULL WHERE id=?", (run,))
    restarted = Service(config, clock, models_factory=models)
    with TestClient(create_app(config, restarted), base_url='http://localhost', client=('127.0.0.1', 1234),
                    backend_options={'loop_factory': test_loop}) as client:
        for mode, (run, paused, cut) in runs.items():
            state = restarted.jobs.get(workspace, run)
            resumed = client.post(f'/runs/{run}/resume', headers=headers)
            c.check(paused == 'PAUSED' and cut == [True] and state['status'] == 'FAILED'
                    and state['error_code'] == 'PROCESS_INTERRUPTED' and resumed.status_code == 409,
                    f'after a crash between consuming a {mode} batch\'s interruption and archiving it, restart '
                    f'recovers FAILED (PROCESS_INTERRUPTED), not a PAUSED job the runtime refuses '
                    f'({paused}, {cut}, {state["status"]}, {state["error_code"]}, {resumed.status_code})')


def main():
    c = Checks()
    with scratch() as directory:
        packaging_checks(c, directory)
    with scratch() as directory:
        single_checks(c, directory)
    with scratch() as directory:
        reprojection_checks(c, directory)
    with scratch() as directory:
        control_checks(c, directory)
    with scratch() as directory:
        minimal_checks(c, directory)
    with scratch() as directory:
        level_checks(c, directory)
    with scratch() as directory:
        hitl_checks(c, directory)
    with scratch() as directory:
        batch_checks(c, directory)
    with scratch() as directory:
        recovery_checks(c, directory)
    with scratch() as directory:
        provider_failure_checks(c, directory)
    with scratch() as directory:
        informative_checks(c, directory)
    with scratch() as directory:
        duplicate_answer_checks(c, directory)
    with scratch() as directory:
        late_cancel_checks(c, directory)
    with scratch() as directory:
        crash_waiting_checks(c, directory)
    with scratch() as directory:
        event_order_checks(c, directory)
    with scratch() as directory:
        reader_lease_checks(c, directory)
    with scratch() as directory:
        combined_document_checks(c, directory)
    with scratch() as directory:
        accepted_lease_checks(c, directory)
    with scratch() as directory:
        consumed_interruption_checks(c, directory)
    c.finish()


if __name__ == '__main__':
    main()
