"""Stops, restarts and their publication (review
findings 2, 3 and 4).

- A budget pause is published whole: the job is PAUSED(budget) in the same transaction that records how it resumes
  (``action=resume``) and the budget day that stopped it; a reset of that same day never requeues it.
- Restart advertises only what the runtime resumes: for every crash boundary while a stop is being published (single,
  independent and combined), a job recovered PAUSED resumes to completion, and one whose publication did not complete
  is FAILED (PROCESS_INTERRUPTED) — never a PAUSED job whose resumption fails. The same for an answer to a suspended
  item whose continuation is paused: the parent must say what ``resume_batch`` will continue.
- A paused run on a preinstalled ontology resumes, in a new process, on the administrator's prepared entry and its
  vector index: no private store, no document embedding.

Offline: scripted models, fake clock, synthetic embedding vectors; one check resumes in a child interpreter.

    python scripts/run_tests.py --suite test_api_restart   (venv with the api extra)
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from unittest.mock import patch

from tests.support.api.support import Checks, Clock, scratch, test_loop  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
import numpy as np  # noqa: E402

from tests.integration.api.test_api_runs import Models, service_for, upload, wait  # noqa: E402
from tests.integration.batches.test_batch_control import StopAt  # noqa: E402
from tests.integration.workflows.test_cli_generate import scripted  # noqa: E402
from tests.support.workflow import CORE, ONTOLOGY  # noqa: E402
from text2shacl.api.app import create_app  # noqa: E402


def _client(config, service):
    return TestClient(create_app(config, service), base_url='http://localhost', client=('127.0.0.1', 1234),
                      backend_options={'loop_factory': test_loop})


class _Budgeted:
    """A scripted model whose every call is one physical attempt admitted by the job's daily budget."""

    def __init__(self, model, limiter):
        self.model, self.attempt_limiter = model, limiter

    def invoke(self, *args, **kwargs):
        from text2shacl.inference.rate_limit import Reservation
        ticket = self.attempt_limiter.acquire(Reservation(input_tokens=10, output_tokens=10))
        try:
            answer = self.model.invoke(*args, **kwargs)
        except BaseException:
            self.attempt_limiter.settle(ticket)
            raise
        self.attempt_limiter.settle(ticket, succeeded=True, usage={'prompt_tokens': 10, 'completion_tokens': 10})
        return answer


def budget_publication_checks(c, directory):
    """the maintenance sweep runs between the worker's PAUSED and anything after it; two workers."""
    from text2shacl.service.settings import Budget, Quotas
    clock = Clock()
    config, service = service_for(
        directory, clock, lambda payload, resources: {role: _Budgeted(model, resources.attempt_limiter)
                                                      for role, model in scripted().items()},
        quotas=Quotas(max_active_jobs=2, max_active_jobs_per_workspace=2),
        budget=Budget(enabled=True, chat_input_tokens=1000000, chat_output_tokens=1000000, embedding_tokens=1000000,
                      physical_attempts=3))
    paused, proceed = threading.Event(), threading.Event()
    settle = service._settle

    def sweep_after_pause(workspace, run, target, **fields):
        result = settle(workspace, run, target, **fields)
        if target == 'PAUSED' and fields.get('reason') == 'budget':
            paused.set()
            proceed.wait(30)
        return result
    service._settle = sweep_after_pause
    try:
        with _client(config, service) as client:
            created = client.post('/workspaces').json()
            workspace, headers = created['workspace_id'], {'Authorization': 'Bearer ' + created['capability']}
            ontology = upload(client, headers)
            run = client.post('/translations', json={'requirement': CORE['text'], 'ontology_id': ontology},
                              headers=headers).json()['run_id']
            c.check(paused.wait(30), 'the third physical attempt exhausts the daily budget: the job pauses')
            with service.workspaces.lease(workspace):
                _, data = service.executor.payload(workspace, run)
            day = service.budget.period()[0]
            c.check(data['action'] == 'resume' and data['budget_day'] == day,
                    f'PAUSED(budget) is committed with how it resumes and the day that stopped it '
                    f'({data["action"]}, {data["budget_day"]}, {day})')
            service.reset_budget()  # the periodic maintenance, the clock not advanced
            state = service.jobs.get(workspace, run)
            c.check(state['status'] == 'PAUSED' and state['pause_reason'] == 'budget',
                    f'a reset of the same budget day requeues nothing ({state["status"]}, {state["pause_reason"]})')
            proceed.set()
            # Each later day's reset resumes it from its checkpoint; three attempts a day, it may pause again — on
            # that day, published with it — until it completes.
            days, stamped = 0, True
            while days < 10:
                clock.advance(86400)
                service.reset_budget()
                days += 1
                state = wait(client, run, headers, until=('PAUSED',) + ('COMPLETED', 'FAILED', 'CANCELLED'))
                if state['status'] != 'PAUSED':
                    break
                with service.workspaces.lease(workspace):
                    _, data = service.executor.payload(workspace, run)
                stamped = stamped and data['action'] == 'resume' and data['budget_day'] == service.budget.period()[0]
            c.check(state['status'] == 'COMPLETED' and days > 1 and stamped,
                    f'each later day\'s reset resumes it from its checkpoint, every new budget pause stamped with its '
                    f'own day, until it completes ({state["status"]}, {state["error_code"]}, {days} days)')
    finally:
        proceed.set()


class _Crash(BaseException):
    pass


# The files written after a stop's checkpoint, in the runtime's order: a crash before any of them leaves the stop
# partly published.
_SINGLE = ('interruption.json', 'run_config.json', 'resolved_config.json', 'request.json', 'manifest.json')
_BATCH = ('items/{item}/interruption.json', 'interruption.json', 'summary.json', 'result.json', 'manifest.json')
# The same for a question to a person: the files written after the run's (or the item's) suspended state.
_SINGLE_ASKING = ('run_config.json', 'interaction_request.json', 'resolved_config.json', 'request.json',
                  'manifest.json')
_BATCH_ASKING = ('items/{item}/interaction_request.json', 'summary.json', 'result.json', 'manifest.json')


def _crashed_stop(directory, mode, boundary, asking=False):
    """A service whose job stopped at a safe point (``asking``: suspended on a question to a person) and whose
    process died just before writing ``boundary``."""
    import tests.integration.batches.test_batch_suspension as hitl
    import text2shacl.runtime.batch_runs as batch_runs
    import text2shacl.runtime.runs as runs
    from text2shacl.config.loader import safe_item_id
    config, service = service_for(directory, Clock(), (lambda payload, resources: hitl.models(1)) if asking
                                  else Models())
    created = service.workspaces.create()
    workspace = created['workspace_id']
    staging = service.workspaces.root / workspace / 'ontology.ttl'
    staging.write_text(ONTOLOGY)
    ontology, _ = service.catalog.register(workspace, staging, format='turtle')
    item = {'requirement': CORE['text'], 'ontology_id': ontology['ontology_id']}
    if asking:
        item.update(requirement=hitl.routing.TWO_TEXT, interaction_mode='hitl')
    job = service.submit(workspace, item if mode == 'single' else {'mode': mode, 'items': [item]},
                         kind='translation' if mode == 'single' else 'batch')
    run = job['id']
    service.jobs.claim(executable_only=True)
    folder = service.executor.directory(workspace, run)
    if mode != 'single' and boundary:
        with service.workspaces.lease(workspace):
            payload, _ = service.executor.payload(workspace, run)
        boundary = boundary.format(item=safe_item_id(payload['items'][0]['_item_id']))
    stop_file = folder / boundary if boundary else None
    writes = {module: module.write_json for module in (runs, batch_runs)}
    reached = []

    def crashing(module):
        def write(path, value):
            if Path(path) == stop_file:
                reached.append(True)
                raise _Crash()
            return writes[module](path, value)
        return write
    try:
        with service.workspaces.lease(workspace), patch.object(runs, 'write_json', crashing(runs)), \
                patch.object(batch_runs, 'write_json', crashing(batch_runs)), \
                patch('text2shacl.service.executor.JobControl',
                      **({} if asking else {'return_value': StopAt('ground')})):
            service.executor.run(workspace, run)
    except _Crash:
        pass
    return config, service, created, run, bool(reached) or boundary is None


def recovery_publication_checks(c, directory):
    """every crash boundary of a stop's publication; the database still says RUNNING."""
    for mode, boundaries in (('single', _SINGLE), ('independent', _BATCH), ('combined', _BATCH)):
        for boundary in boundaries + (None,):
            root = Path(directory) / f'{mode}-{(boundary or "none").replace("/", "_").replace("{item}", "item")}'
            config, service, created, run, reached = _crashed_stop(root, mode, boundary)
            advertised = service.recovered_stop(created['workspace_id'], run)
            with _client(config, service) as client:  # the real startup runs the recovery
                headers = {'Authorization': 'Bearer ' + created['capability']}
                recovered = client.get('/runs/' + run, headers=headers).json()
                resumed = client.post('/runs/' + run + '/resume', headers=headers)
                final = wait(client, run, headers) if resumed.status_code == 200 else recovered
            consistent = (recovered['status'] == 'PAUSED' and resumed.status_code == 200
                          and final['status'] == 'COMPLETED') or \
                         (recovered['status'] == 'FAILED' and recovered['error_code'] == 'PROCESS_INTERRUPTED'
                          and resumed.status_code == 409)
            if boundary is None:  # the control: a stop published whole is advertised, and resumes
                consistent = consistent and advertised == 'PAUSED' and recovered['status'] == 'PAUSED'
            c.check(reached and consistent,
                    f'{mode}, crash before {boundary or "nothing (published whole)"}: restart advertises only what '
                    f'resumes ({advertised}, '
                    f'{recovered["status"]}/{recovered["error_code"]}, resume {resumed.status_code}, '
                    f'{final["status"]}/{final["error_code"]})')


def waiting_publication_checks(c, directory):
    """for a question to a person: a job recovered WAITING_FOR_REVIEW is answered and completes; one whose
    suspension was not published whole is FAILED (PROCESS_INTERRUPTED), with nothing to answer."""
    for mode, boundaries in (('single', _SINGLE_ASKING), ('independent', _BATCH_ASKING)):
        for boundary in boundaries + (None,):
            root = Path(directory) / f'{mode}-{(boundary or "none").replace("/", "_").replace("{item}", "item")}'
            config, service, created, run, reached = _crashed_stop(root, mode, boundary, asking=True)
            advertised = service.recovered_stop(created['workspace_id'], run)
            with _client(config, service) as client:
                headers = {'Authorization': 'Bearer ' + created['capability']}
                recovered = client.get('/runs/' + run, headers=headers).json()
                pending = client.get(f'/runs/{run}/reviews', headers=headers).json()['pending'] \
                    if recovered['status'] == 'WAITING_FOR_REVIEW' else []
                answers = []
                for entry in pending:
                    option = next(o['option_id'] for o in entry['options'] if o['option_id'] not in ('confirm', 'other'))
                    answers.append(client.post(f'/runs/{run}/reviews/{entry["interaction_id"]}/resolve',
                                               json={'option_ids': [option],
                                                     'checkpoint_version': entry['checkpoint_version']},
                                               headers=headers).status_code)
                final = wait(client, run, headers) if answers else recovered
            consistent = (recovered['status'] == 'WAITING_FOR_REVIEW' and pending and answers == [202] * len(pending)
                          and final['status'] == 'COMPLETED') or \
                         (recovered['status'] == 'FAILED' and recovered['error_code'] == 'PROCESS_INTERRUPTED')
            if boundary is None:
                consistent = consistent and advertised == 'WAITING_FOR_REVIEW'
            c.check(reached and consistent,
                    f'{mode}, asking, crash before {boundary or "nothing (published whole)"}: restart advertises only '
                    f'what an answer continues ({advertised}, {recovered["status"]}/{recovered["error_code"]}, '
                    f'answers {answers}, {final["status"]}/{final["error_code"]})')


# The files an answer to a suspended item writes once the answered item stopped at a safe point (after archiving the
# consumed question), in the runtime's order: the item's checkpoint and interruption, the parent's interruption, then
# the parent's records.
_ANSWERED = ('items/{item}/suspended_state.json', 'items/{item}/interruption.json', 'interruption.json',
             'result.json', 'summary.json')


def answered_publication_checks(c, directory):
    """An answer whose continuation is paused, crashed while that stop is published. A job recovered
    PAUSED resumes the answered item to completion; one whose parent does not yet say the item is interrupted (what
    ``resume_batch`` selects) is FAILED (PROCESS_INTERRUPTED) — never PAUSED to a continuation that skips the item,
    nor WAITING_FOR_REVIEW with nothing to answer."""
    import tests.integration.batches.test_batch_suspension as hitl
    import text2shacl.runtime.batch_runs as batch_runs
    for boundary in _ANSWERED + (None,):
        root = Path(directory) / f'answered-{(boundary or "none").replace("/", "_").replace("{item}", "item")}'
        config, service, created, run, reached = _crashed_stop(root, 'independent', None, asking=True)
        folder = service.executor.directory(created['workspace_id'], run)
        parent = json.loads((folder / 'result.json').read_text())
        item = parent['items'][0]
        stop_file = folder / boundary.format(item=item['safe_id']) if boundary else None
        writes = {name: getattr(batch_runs, name) for name in ('write_json', 'write_json_atomic')}
        crashed = []

        def crashing(name):
            def write(path, value):
                if Path(path) == stop_file:
                    crashed.append(True)
                    raise _Crash()
                return writes[name](path, value)
            return write
        stopped = None
        try:
            with patch.object(batch_runs, 'write_json', crashing('write_json')), \
                    patch.object(batch_runs, 'write_json_atomic', crashing('write_json_atomic')):
                stopped = batch_runs.resume_batch_item(folder, item['id'], hitl.t.answer(item['interaction_id']),
                                                       models=hitl.models(), control=StopAt('plan')).status
        except _Crash:
            pass
        advertised = service.recovered_stop(created['workspace_id'], run)
        with _client(config, service) as client:
            headers = {'Authorization': 'Bearer ' + created['capability']}
            recovered = client.get('/runs/' + run, headers=headers).json()
            resumed = client.post(f'/runs/{run}/resume', headers=headers).status_code \
                if recovered['status'] == 'PAUSED' else None
            final = wait(client, run, headers, until=('WAITING_FOR_REVIEW', 'COMPLETED', 'FAILED')) \
                if resumed == 200 else recovered
        consistent = (recovered['status'] == 'PAUSED' and resumed == 200 and final['status'] == 'COMPLETED') or \
                     (recovered['status'] == 'FAILED' and recovered['error_code'] == 'PROCESS_INTERRUPTED')
        if boundary is None:
            consistent = consistent and stopped == 'INTERRUPTED' and advertised == 'PAUSED'
        c.check((bool(crashed) or boundary is None) and consistent,
                f'an answered item paused, crash before {boundary or "nothing (published whole)"}: restart advertises '
                f'only what the runtime continues ({advertised}, {recovered["status"]}/{recovered["error_code"]}, '
                f'resume {resumed}, {final["status"]}/{final["error_code"]})')


_EMBEDDINGS = {'TEXT2SHACL_ONTOLOGY_EMBEDDINGS': 'on'}  # synthetic vectors only


def _embedding_spec():
    from text2shacl.service.settings import EmbeddingSpec
    return EmbeddingSpec(provider='databricks', endpoint='restart-fake-embedding', dimensions=8,
                         revision='restart-fake-v1')


class _Vectors:
    """A synthetic embedding transport; counts the document texts it embeds."""
    documents = 0

    def __init__(self, spec):
        self.spec, self.batch_size, self.document_mode = spec, 24, False

    def embed(self, texts):
        from text2shacl.ontology.embeddings.embeddings import ProviderBatch
        if self.document_mode:
            type(self).documents += len(texts)
        return ProviderBatch(np.ones((len(texts), 8), dtype=np.float32) / np.sqrt(8), 'restart-fake-v1', len(texts))


def _embedder_factory(spec, cache, limiter):
    from text2shacl.ontology.embeddings.embeddings import Embedder

    class Counting(Embedder):
        def embed_documents(self, texts):
            self.provider.document_mode = True
            try:
                return super().embed_documents(texts)
            finally:
                self.provider.document_mode = False
    return Counting(_Vectors(spec), cache)


def _child(root):
    """The restarted process: recovery, resume over HTTP, and what the resumption embedded and prepared."""
    from text2shacl.service.manager import Service
    from text2shacl.service.settings import DeploymentSettings
    config = DeploymentSettings.model_validate_json((root / 'settings.json').read_text())
    saved = json.loads((root / 'run.json').read_text())
    service = Service(config, Clock(), models_factory=lambda *args: scripted(), embedder_factory=_embedder_factory)
    with _client(config, service) as client:
        headers = {'Authorization': 'Bearer ' + saved['capability']}
        recovered = client.get('/runs/' + saved['run'], headers=headers).json()['status']
        resumed = client.post('/runs/' + saved['run'] + '/resume', headers=headers).status_code
        final = wait(client, saved['run'], headers)['status']
    private = service.workspaces.root / saved['workspace_id'] / 'ontology_store'
    print(json.dumps({'recovered': recovered, 'resumed': resumed, 'final': final, 'documents': _Vectors.documents,
                      'private_entries': len(list(private.glob('ont-*')))}))


def preinstalled_resume_checks(c, directory):
    """a run paused before linking, on a preinstalled ontology whose index the administrator prepared."""
    from text2shacl.ontology.embeddings.embeddings import Embedder
    from text2shacl.ontology.embeddings.vector_index import ensure_vector_index
    from text2shacl.ontology.loader import OntologyDocument, OntologySpec
    from text2shacl.ontology.store import OntologyStore
    from text2shacl.service.manager import Service
    from text2shacl.service.settings import DeploymentSettings, Preinstalled
    root = Path(directory)
    source = root / 'ontology.ttl'
    source.write_text(ONTOLOGY)
    shared = root / 'shared'
    previous = {key: os.environ.get(key) for key in _EMBEDDINGS}
    os.environ.update(_EMBEDDINGS)
    try:
        entry = OntologyStore(shared).prepare(OntologySpec('public', (OntologyDocument(str(source), 'turtle'),),
                                                           str(root), imports='none'))
        prepared = ensure_vector_index(entry, Embedder(_Vectors(_embedding_spec().runtime()))) is not None
        manifest = root / 'manifest.json'
        manifest.write_text(json.dumps({'manifest_version': 'nl2shacl-ontologies/2', 'datasets': {'public': {
            'status': 'verified', 'documents': [{'path': 'ontology.ttl', 'format': 'turtle',
                                                 'sha256': hashlib.sha256(source.read_bytes()).hexdigest()}],
            'imports': 'none', 'import_map': {}, 'unresolved_imports': 'record'}}}))
        config = DeploymentSettings(
            data_root=str(root / 'data'),
            preinstalled=Preinstalled(manifest=str(manifest), base_dir=str(root), store_roots=(str(shared),)),
            providers=({'provider': 'databricks', 'chat': ('restart-chat',), 'embedding': ('restart-fake-embedding',)},),
            embedding_specs={'restart-fake-embedding': _embedding_spec()})
        service = Service(config, Clock(), models_factory=lambda *args: scripted(),
                          embedder_factory=_embedder_factory)
        service.catalog.public.load()
        public = next(iter(service.catalog.public.entries.values()))
        created = service.workspaces.create()
        job = service.submit(created['workspace_id'], {'requirement': CORE['text'],
                                                       'ontology_id': public['ontology_id']})
        service.jobs.claim(executable_only=True)
        _Vectors.documents = 0
        with service.workspaces.lease(created['workspace_id']), \
                patch('text2shacl.service.executor.JobControl', return_value=StopAt('link_ontology')):
            outcome = service.executor.run(created['workspace_id'], job['id'])
        c.check(prepared and public['indexes'][0]['status'] == 'READY' and outcome.interrupted
                and _Vectors.documents == 0,
                'the administrator prepared the entry and its index; the run paused before linking, embedding nothing')
        (root / 'settings.json').write_text(config.model_dump_json())
        (root / 'run.json').write_text(json.dumps({'run': job['id'], **created}))
        child = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--child', str(root)],
                               capture_output=True, text=True, timeout=600)
    finally:
        for key, value in previous.items():
            os.environ.pop(key) if value is None else os.environ.__setitem__(key, value)
    lines = [line for line in child.stdout.splitlines() if line.startswith('{')]
    seen = json.loads(lines[-1]) if child.returncode == 0 and lines else {}
    c.check(seen.get('recovered') == 'PAUSED' and seen.get('resumed') == 200 and seen.get('final') == 'COMPLETED',
            f'a new process recovers the paused run and resumes it to completion ({seen or child.stderr[-2000:]})')
    c.check(seen.get('documents') == 0 and seen.get('private_entries') == 0,
            f'the resumption links on the preinstalled entry and its prepared index: no document embedded, no '
            f'private store ({seen})')


def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--child':
        _child(Path(sys.argv[2]))
        return
    c = Checks()
    with scratch() as directory:
        budget_publication_checks(c, directory)
    with scratch() as directory:
        recovery_publication_checks(c, directory)
    with scratch() as directory:
        waiting_publication_checks(c, directory)
    with scratch() as directory:
        answered_publication_checks(c, directory)
    with scratch() as directory:
        preinstalled_resume_checks(c, directory)
    c.finish()


if __name__ == '__main__':
    main()
