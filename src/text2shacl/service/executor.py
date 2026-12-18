"""Translate admitted jobs through the canonical synchronous runtime, with execution-owned resources."""
import json

from text2shacl.config import parse_run_config
from text2shacl.runtime.execution import ExecutionResources, OntologyStoreBinding
from text2shacl.runtime.persistence.state_store import managed_private_directory
from text2shacl.runtime.human_interaction import SUSPENDED
from text2shacl.runtime.run_control import RunControl
from text2shacl.runtime.runs import execute_run, resume_run
from text2shacl.runtime.batch_runs import resume_batch, resume_batch_item
from text2shacl.ontology.embeddings.embeddings import Embedder, EmbeddingCache, DatabricksEmbeddingProvider, ProviderBatch
from text2shacl.ontology.embeddings.vector_index import ensure_vector_index
from text2shacl.ontology.store import OntologyStore
from .db import private_directory
from .errors import ServiceError


class JobControl(RunControl):
    def __init__(self, service, workspace, run):
        super().__init__()
        self.service, self.workspace, self.run = service, workspace, run

    def before_node(self, node):
        status = self.service.jobs.get(self.workspace, self.run)['status']
        if status == 'CANCEL_REQUESTED':
            self.request_cancel()
        elif status == 'PAUSE_REQUESTED' or self.service._stop.is_set():
            self.request_pause()
        super().before_node(node)


class Executor:
    def __init__(self, service, models_factory=None, embedder_factory=None):
        self.service, self.models_factory, self.embedder_factory = service, models_factory, embedder_factory

    def directory(self, workspace, run):
        return self.service.workspaces.root / workspace / 'runs' / run

    def payload(self, workspace, run):
        """A job's admitted request. Callers hold the workspace lease (the worker, the held readers, an answer's
        admission and the 202 of an admission): the lookup and the file read are one read of the workspace."""
        with self.service.db.read() as connection:
            row = connection.execute('''SELECT d.* FROM job_data d JOIN jobs j ON j.id=d.run_id
                WHERE j.workspace_id=? AND j.id=?''', (workspace, run)).fetchone()
        if row is None:
            raise ServiceError('SERVICE_UNAVAILABLE', 'Job has no execution input.', 503)
        path = self.service.workspaces.root / workspace / 'requests' / row['payload']
        return json.loads(path.read_text()), dict(row)

    def resources(self, workspace, run, payload, control=None):
        service = self.service
        root = service.workspaces.root / workspace
        binding = OntologyStoreBinding(root / 'ontology_store', service.settings.shared_store_roots())
        model = payload.get('embedding_model')
        limiter = service.budget
        if payload.get('kind') == 'prepare_ontology' and control is not None:
            from .budget import DailyBudgetLimiter
            limiter = DailyBudgetLimiter(service.db, service.settings.budget, service.clock,
                                         before_attempt=lambda: control.before_node('prepare_ontology'))
        embedder = None
        if model:
            spec = service.settings.embedding_spec(model)
            cache = EmbeddingCache(root / 'query_cache' / (spec.space_key() + '.sqlite'), spec)
            if self.embedder_factory:
                embedder = self.embedder_factory(spec, cache, limiter)
            elif spec.provider == 'databricks':
                embedder = Embedder(DatabricksEmbeddingProvider(spec, attempt_limiter=limiter), cache)
            else:
                from text2shacl.inference.models import build_embeddings
                from text2shacl.inference.policy import RetryPolicy, TimeoutPolicy
                client = build_embeddings(backend='hugging_face', model=spec.endpoint,
                                          retry=RetryPolicy(), timeouts=TimeoutPolicy())
                embedder = Embedder(_LocalEmbedding(spec, client, limiter), cache)
        # Minimal persistence traces nothing (tracing OFF), so it has no observer: lifecycle events only.
        observer = None if service.settings.persistence_level == 'minimal' else service.events.observer(workspace, run)
        return ExecutionResources(attempt_limiter=limiter, linker_embedder=embedder,
            ontology_store=binding, trace_observer=observer)

    def config(self, workspace, run, payload):
        service = self.service
        inputs = private_directory(service.workspaces.root / workspace / 'inputs' / run)
        common = payload['items'][0] if payload.get('items') else payload
        model = common['chat_model']
        provider = next(provider.provider for provider in service.settings.providers if model in provider.chat)
        def fields(item, index):
            data, format, _ = service.catalog.content(workspace, item['ontology_id'])
            extension = {'turtle': 'ttl', 'nt': 'nt', 'xml': 'rdf', 'n3': 'n3', 'json-ld': 'jsonld'}[format]
            name = ('public-' if item['ontology_id'] in service.catalog.public.entries else workspace + '-') + item['ontology_id']
            path = inputs / (name + '.' + extension)
            path.write_bytes(data)
            path.chmod(0o600)
            values = dict(constraint=item['requirement'], ontology_file=str(path))
            for public, internal in (('domain_context', 'domain_context'), ('generation_guidance', 'shacl_generation_guidance')):
                if item.get(public) is not None:
                    values[internal] = item[public]
            if item.get('target'):
                values['target'] = item['target']
            if index is not None:
                values['id'] = item['_item_id']
            return values
        document = dict(inference={'backend': 'hugging_face' if provider == 'huggingface' else provider,
                                   'model': model, 'temperature': common['temperature']},
            system={'interaction_mode': common['interaction_mode'], 'review_sensitivity': common['review_sensitivity']},
            generation={key: common[key] for key in ('shape_namespace', 'shape_prefix') if common.get(key) is not None},
            ontology_linker={'semantic': {'enabled': bool(payload.get('embedding_model'))}},
            tracing={'mode': {'full': 'FULL', 'standard': 'SUMMARY', 'minimal': 'OFF'}[service.settings.persistence_level],
                     'capture_model_io': False},
            output={'run_id': run, 'output_dir': str(self.directory(workspace, run))})
        if payload.get('items'):
            lines = [fields(item, index) for index, item in enumerate(payload['items'])]
            shared_ontology = lines[0]['ontology_file']
            if payload['mode'] == 'combined':
                for line in lines:
                    line.pop('ontology_file')
            path = inputs / 'items.jsonl'
            path.write_text(''.join(json.dumps(line) + '\n' for line in lines))
            document['input'] = {'batch': True, 'batch_mode': payload['mode'], 'constraints_file': str(path)}
            if payload['mode'] == 'combined':
                document['input']['ontology_file'] = shared_ontology
        else:
            document['input'] = fields(common, None)
            document['target'] = document['input'].pop('target', {})
        settings = service.settings
        if settings.workflow != 'full':  # full's run configuration stays as it was (its default name)
            document['system']['name'] = settings.workflow
            if settings.demonstrations is not None:
                document['system']['demonstrations'] = {'file': settings.demonstrations.file,
                                                        'set': settings.demonstrations.set}
        return parse_run_config(document, base_dir=str(inputs))

    def run(self, workspace, run):
        with managed_private_directory(self.directory(workspace, run)):
            return self._run(workspace, run)

    def _run(self, workspace, run):
        payload, state = self.payload(workspace, run)
        control = JobControl(self.service, workspace, run)
        resources = self.resources(workspace, run, payload, control)
        models = self.models_factory(payload, resources) if self.models_factory else None
        directory = self.directory(workspace, run)
        if payload.get('kind') == 'prepare_ontology':
            if payload['ontology_id'] in self.service.catalog.public.entries:
                raise ServiceError('PREINSTALLED_READ_ONLY', 'Administrator preparation is required.', 403)
            metadata = self.service.catalog.get(workspace, payload['ontology_id'])
            prepared = OntologyStore(resources.ontology_store.root)._validate(metadata['identity'])
            if resources.linker_embedder:
                ensure_vector_index(prepared, resources.linker_embedder)
            return None
        action = state['action']
        if action != 'execute':
            # A continuation reads its inputs from the run directory, never through ``config``: the preinstalled
            # ontologies it links on are registered here, in whichever process resumes it.
            public = self.service.catalog.public
            for item in payload.get('items') or [payload]:
                if item['ontology_id'] in public.entries:
                    public.register(item['ontology_id'])
        if action == 'execute':
            return execute_run(self.config(workspace, run, payload), models=models, control=control, resources=resources)
        if action == 'review':
            answer = json.loads((self.service.workspaces.root / workspace / 'answers' / state['answer']).read_text())
            if answer.get('item_id'):
                # The job is the batch: after one item's resumption its state is the parent's (another item may
                # still wait, or the answered one may have been paused), never the answered item's own status.
                resume_batch_item(directory, answer['item_id'], answer['response'], models=models,
                                  control=control, resources=resources)
                return _ParentOutcome(json.loads((directory / 'result.json').read_text()))
            return resume_run(directory, answer['response'], models=models, control=control, resources=resources)
        if payload.get('items'):
            return resume_batch(directory, models=models, control=control, resources=resources)
        return resume_run(directory, models=models, control=control, resources=resources)


class _ParentOutcome:
    """What the worker reads of a batch after one item's resumption: its parent record's status and interruption."""

    def __init__(self, record):
        self.status = record.get('status')
        self.interruption = record.get('interruption')
        self.suspended = self.status == SUSPENDED


class _LocalEmbedding:
    """One locally configured embedding batch, admitted before local model computation."""
    def __init__(self, spec, client, limiter):
        self.spec, self.client, self.limiter = spec, client, limiter
        self.batch_size = 24

    def embed(self, texts):
        import numpy as np
        from text2shacl.inference.rate_limit import Reservation, estimate_input_tokens
        estimate = estimate_input_tokens([{'content': text} for text in texts])
        ticket = self.limiter.acquire(Reservation(0, estimate, kind='embedding'))
        try:
            vectors = self.client.embed_documents(texts)
        except BaseException:
            self.limiter.settle(ticket)
            raise
        self.limiter.settle(ticket, succeeded=True)
        return ProviderBatch(np.asarray(vectors, dtype=np.float32), self.spec.revision, None)
