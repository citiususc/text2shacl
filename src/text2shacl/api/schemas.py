"""Public schemas never accept provider credentials, paths, prompts or deployment policy.

Every model, field and example below is part of the published OpenAPI document: English, and the examples
validate against their own model (``tests/integration/api/test_api_http.py``)."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

_RUN = 'run_' + '0' * 32
_ITEM = 'itm_' + '0' * 32
_ONTOLOGY = 'ont_' + '0' * 32
_INTERACTION = 'int_' + '0' * 32
_STATUS = ('QUEUED', 'RUNNING', 'PAUSE_REQUESTED', 'CANCEL_REQUESTED', 'COMPLETED', 'FAILED', 'CANCELLED',
           'WAITING_FOR_REVIEW', 'PAUSED')


def _examples(*examples):
    return ConfigDict(extra='forbid', strict=True, json_schema_extra={'examples': list(examples)})


class PublicModel(BaseModel):
    """Base of every public model: unknown fields are refused and values are never coerced."""
    model_config = ConfigDict(extra='forbid', strict=True)


class Error(PublicModel):
    """The one error body of every refused request."""
    code: Literal['VALIDATION_ERROR', 'UNKNOWN_FIELD', 'MODEL_NOT_ALLOWED', 'CAPABILITY_REQUIRED',
                  'NOT_FOUND', 'INVALID_TRANSITION', 'STALE_CHECKPOINT', 'ONTOLOGY_IN_USE',
                  'PAYLOAD_TOO_LARGE', 'RATE_LIMITED', 'QUEUE_FULL', 'DAILY_BUDGET_EXCEEDED',
                  'WORKSPACE_EXPIRED', 'SERVICE_UNAVAILABLE', 'INTERNAL_ERROR', 'METHOD_NOT_ALLOWED',
                  'HTTP_ERROR', 'BUDGET_INSUFFICIENT', 'PROCESS_INTERRUPTED', 'COMBINED_REQUIRES_AUTOMATIC',
                  'PREINSTALLED_READ_ONLY'] = Field(description='Stable machine-readable error code.')
    message: str = Field(description='Human-readable English explanation; never contains paths or secrets.')
    retryable: bool = Field(description='Whether the same request may succeed later (see the Retry-After header).')
    details: dict = Field(default_factory=dict, description='Public details, e.g. a correlation id for an '
                                                            'internal error or the offending field.')
    model_config = _examples({'code': 'NOT_FOUND', 'message': 'Resource not found.', 'retryable': False,
                              'details': {}})


class Health(PublicModel):
    """Liveness of the service process."""
    status: Literal['ok'] = Field(default='ok', description='Always ok when the process answers.')
    execution_available: bool = Field(default=False, description='Whether a chat model provider is configured, '
                                                                 'so translations can run.')
    model_config = _examples({'status': 'ok', 'execution_available': False})


class WorkspaceCreateRequest(PublicModel):
    """Creating a workspace takes no parameters: its limits are the deployment's."""
    model_config = _examples({})


class Workspace(PublicModel):
    """An anonymous workspace: the private scope of ontologies, runs and results."""
    workspace_id: str = Field(description='Workspace identifier (ws_ followed by 32 hex digits).')
    expires_at: float | None = Field(description='Unix time after which an inactive workspace expires; null when '
                                                 'it does not expire (the local default workspace).')
    model_config = _examples({'workspace_id': 'ws_' + '0' * 32, 'expires_at': None})


class WorkspaceCreated(Workspace):
    """A new workspace and its capability, returned once and never stored in clear by the service."""
    capability: str = Field(description='Bearer secret for this workspace. Send it as "Authorization: Bearer '
                                        '<capability>"; it cannot be recovered.')
    model_config = _examples({'workspace_id': 'ws_' + '0' * 32, 'expires_at': None,
                              'capability': 'synthetic-example-only'})


class Capabilities(PublicModel):
    """What this deployment allows a request to choose."""
    deployment_mode: Literal['local', 'remote'] = Field(description='local (loopback, one user) or remote.')
    workflow: Literal['full', 'without_understanding', 'without_decomposer', 'without_semantic_ir',
                      'without_correction', 'few_shot'] = Field(
        description='The workflow every run executes, fixed by the deployment (full, or an ablation or few-shot '
                    'variant for experiments).')
    chat_models: list[str] = Field(description='Chat model names a request may select.')
    embedding_models: list[str] = Field(description='Embedding model names a request may select.')
    interaction_modes: list[str] = Field(description='automatic, and hitl when people may answer interactions (full '
                                                     'only).')
    batch_modes: list[str] = Field(description='independent (one result per item) and combined (one document).')
    execution_available: bool = Field(default=False, description='Whether translations can run now.')
    model_config = _examples({'deployment_mode': 'local', 'workflow': 'full', 'chat_models': [],
                              'embedding_models': [], 'interaction_modes': ['automatic', 'hitl'],
                              'batch_modes': ['independent', 'combined'], 'execution_available': False})


class OntologyPreparation(PublicModel):
    """The state of an ontology's prepared store (catalog and search indexes)."""
    status: Literal['NOT_PREPARED', 'PREPARING', 'READY', 'FAILED'] = Field(description='Preparation state.')
    error: str | None = Field(default=None, description='Public reason of a failed preparation.')
    model_config = _examples({'status': 'READY', 'error': None})


class OntologyIndex(PublicModel):
    """One embedding index of an ontology."""
    embedding_model: str = Field(description='The embedding model of the index.')
    status: Literal['NOT_PREPARED', 'PREPARING', 'READY', 'FAILED'] = Field(description='Index state.')
    model_config = _examples({'embedding_model': 'synthetic-embedding', 'status': 'NOT_PREPARED'})


class Ontology(PublicModel):
    """An ontology visible to the workspace: preinstalled (shared, read-only) or privately uploaded."""
    ontology_id: str = Field(description='Ontology identifier (ont_ followed by 32 hex digits).')
    name: str = Field(description='Display name.')
    origin: Literal['preinstalled', 'private'] = Field(description='preinstalled (administrator) or private '
                                                                   '(uploaded to this workspace).')
    content_sha256: str = Field(description='SHA-256 of the uploaded bytes.')
    identity: str = Field(description='Content identity of the prepared store.')
    format: str = Field(description='RDF serialization of the upload, e.g. turtle.')
    triples: int = Field(description='Triples parsed from the upload.')
    terms: int | None = Field(description='Catalog entities of the prepared store; null for a preinstalled '
                                          'ontology the administrator has not prepared yet.')
    preparation: OntologyPreparation = Field(description='Store preparation state.')
    indexes: list[OntologyIndex] = Field(description='Embedding indexes and their states.')
    created_at: float = Field(description='Unix time of registration.')
    model_config = _examples({'ontology_id': _ONTOLOGY, 'name': 'Books', 'origin': 'private',
                              'content_sha256': '0' * 64, 'identity': 'ont-' + '0' * 64, 'format': 'turtle',
                              'triples': 2, 'terms': 1, 'preparation': {'status': 'READY', 'error': None},
                              'indexes': [], 'created_at': 1704067200.0})


class TranslationRequest(PublicModel):
    """One natural-language requirement to translate into SHACL against one visible ontology."""
    requirement: str = Field(min_length=1, examples=['Every book has an ISBN.'],
                             description='The requirement, in natural language. Never truncated.')
    ontology_id: str = Field(pattern=r'^ont_[0-9a-f]{32}$', description='A visible ontology (GET /ontologies).')
    chat_model: str | None = Field(default=None, description='One of the capabilities\' chat_models; null for '
                                                             'the deployment default.')
    embedding_model: str | None = Field(default=None, description='One of the capabilities\' embedding_models; '
                                                                  'null for the deployment default.')
    temperature: float = Field(default=0.0, ge=0.0, le=2.0, allow_inf_nan=False,
                               description='Sampling temperature of the chat model.')
    review_sensitivity: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False,
                                             description='How readily uncertain decisions become reviews '
                                                         '(0 to 1); null for the workflow default.')
    interaction_mode: Literal['automatic', 'hitl'] = Field(
        default='automatic', description='automatic, or hitl: the run may wait for a person to answer an '
                                         'interaction (GET /runs/{run_id}/reviews).')
    domain_context: str | None = Field(default=None, description='Optional domain background for the models.')
    generation_guidance: str | None = Field(default=None, description='Optional guidance on the generated shapes.')
    shape_namespace: str | None = Field(default=None, description='Namespace IRI of the generated shapes.')
    shape_prefix: str | None = Field(default=None, description='Prefix bound to shape_namespace.')
    model_config = _examples({'requirement': 'Every book has an ISBN.', 'ontology_id': _ONTOLOGY,
                              'interaction_mode': 'automatic'})


class BatchRequest(PublicModel):
    """Several requirements in one run. A combined batch is automatic and shares one ontology."""
    mode: Literal['independent', 'combined'] = Field(description='independent: one result per item; combined: '
                                                                 'one composed SHACL document.')
    items: list[TranslationRequest] = Field(min_length=1, description='The requirements, in order.')
    model_config = _examples({'mode': 'independent', 'items': [
        {'requirement': 'Every book has an ISBN.', 'ontology_id': _ONTOLOGY},
        {'requirement': 'Every book has exactly one title.', 'ontology_id': _ONTOLOGY}]})

    @model_validator(mode='after')
    def combined(self):
        if self.mode == 'combined':
            if any(item.interaction_mode != 'automatic' for item in self.items):
                raise ValueError('COMBINED_REQUIRES_AUTOMATIC')
            if len({item.ontology_id for item in self.items}) != 1:
                raise ValueError('Combined batches require one shared ontology.')
        return self


class RunSnapshot(PublicModel):
    """The durable state of a run."""
    run_id: str = Field(description='Run identifier (run_ followed by 32 hex digits).')
    kind: Literal['translation', 'batch', 'prepare_ontology'] = Field(description='What the run does.')
    status: Literal[_STATUS] = Field(description='Lifecycle status.')
    result_status: Literal['READY', 'REVIEW_REQUIRED', 'FAILED'] | None = Field(
        default=None, description='Verdict of a completed run; null before.')
    pause_reason: str | None = Field(default=None, description='manual, budget or interrupted, when PAUSED.')
    late_request: Literal['pause', 'cancel'] | None = Field(
        default=None, description='A pause or cancel that arrived after the last safe point: the run ended '
                                  'normally instead.')
    error_code: str | None = Field(default=None, description='Public error code of a FAILED run.')
    queue_position: int | None = Field(default=None, description='Position in the service queue when QUEUED.')
    workspace_queue_position: int | None = Field(default=None, description='Position among the workspace\'s '
                                                                           'queued runs when QUEUED.')
    progress_incomplete: bool = Field(default=False, description='Some step events could not be recorded; the '
                                                                 'status and result are unaffected.')
    progress_detail: Literal['steps', 'lifecycle_only'] = Field(
        default='steps', description='steps: step events from the run trace; lifecycle_only: minimal persistence '
                                     'keeps no trace, so only status, queue, interaction and result events.')
    created_at: float = Field(description='Unix time of submission.')
    updated_at: float = Field(description='Unix time of the last status change.')
    progress: dict[str, int] = Field(description='total and completed requirements (batch items, or 1).')
    links: dict[str, str] = Field(description='Relative links: self, events, result.')
    model_config = _examples({'run_id': _RUN, 'kind': 'translation', 'status': 'COMPLETED',
                              'result_status': 'READY', 'pause_reason': None, 'late_request': None,
                              'error_code': None, 'queue_position': None, 'workspace_queue_position': None,
                              'progress_incomplete': False, 'progress_detail': 'steps',
                              'created_at': 1704067200.0, 'updated_at': 1704067260.0,
                              'progress': {'total': 1, 'completed': 1},
                              'links': {'self': '/runs/' + _RUN, 'events': '/runs/' + _RUN + '/events',
                                        'result': '/runs/' + _RUN + '/result'}})


class Accepted(PublicModel):
    """A queued run (202): follow its links for status, events and result."""
    run_id: str = Field(description='The queued run.')
    status: str = Field(description='Its status when answered, normally QUEUED.')
    items: list[dict[str, str]] = Field(default_factory=list, description='Batch items in request order, each '
                                                                          'with its item_id.')
    links: dict[str, str] = Field(description='Relative links: self, events, result.')
    model_config = _examples({'run_id': _RUN, 'status': 'QUEUED', 'items': [],
                              'links': {'self': '/runs/' + _RUN, 'events': '/runs/' + _RUN + '/events',
                                        'result': '/runs/' + _RUN + '/result'}})


class ItemState(PublicModel):
    """One batch item's stable state."""
    item_id: str = Field(description='Item identifier (itm_ followed by 32 hex digits).')
    status: str = Field(description='READY, REVIEW_REQUIRED or FAILED once decided; otherwise the item\'s '
                                    'current phase, e.g. PENDING or SUSPENDED.')
    partial: bool = Field(description='True while the batch run has not completed.')
    model_config = _examples({'item_id': _ITEM, 'status': 'READY', 'partial': False})


class ResultProjection(PublicModel):
    """The public projection of a persisted result: verdicts and public details, never raw model input or output."""
    run_id: str = Field(description='The run.')
    item_id: str | None = Field(default=None, description='The batch item, or null for the run itself.')
    status: str | None = Field(default=None, description='READY, REVIEW_REQUIRED or FAILED.')
    valid: bool = Field(description='Whether the delivered SHACL passed every applicable automatic check.')
    document_complete: bool = Field(description='Whether every requirement is represented in the document.')
    partial: bool = Field(description='True for a batch result read before the batch completed.')
    details: dict = Field(description='Public details: routes, reasons, reviews and assumptions.')
    model_config = _examples({'run_id': _RUN, 'item_id': None, 'status': 'READY', 'valid': True,
                              'document_complete': True, 'partial': False, 'details': {}})


class PhaseProjection(PublicModel):
    """A phase's persisted records (understanding, generation or composition), projected to public fields."""
    persisted: bool = Field(description='Whether the run persisted records for this phase.')
    data: dict | None = Field(description='The projected records; null when not persisted.')
    model_config = _examples({'persisted': False, 'data': None})


class ReviewOption(PublicModel):
    """One answer a person may choose."""
    option_id: str = Field(description='Send it in option_ids. confirm accepts the proposal; other takes text.')
    label: str = Field(description='What choosing it means.')
    accepts: list[str] | None = Field(default=None, description='For other: what its text may supply.')
    model_config = _examples({'option_id': 'H1', 'label': 'ex:Book', 'accepts': None})


class PendingInteraction(PublicModel):
    """An interaction the run waits on."""
    interaction_id: str = Field(description='Interaction identifier (int_ followed by 32 hex digits).')
    item_id: str | None = Field(description='The batch item that waits, or null for a single run.')
    kind: str = Field(description='The kind of decision asked.')
    question: str = Field(description='The question, in public terms.')
    options: list[ReviewOption] = Field(description='The answers; exactly one is chosen.')
    cardinality: Literal['single'] = Field(description='How many options one answer selects.')
    free_text_option_id: Literal['other'] = Field(description='The option that takes text.')
    checkpoint_version: str = Field(description='Send it back: an answer for another version is refused (409).')
    status: Literal['PENDING'] = Field(description='Always PENDING while listed.')
    model_config = _examples({'interaction_id': _INTERACTION, 'item_id': None, 'kind': 'ambiguous_focus',
                              'question': 'Select the intended interpretation.',
                              'options': [{'option_id': 'H1', 'label': 'ex:Book', 'accepts': None},
                                          {'option_id': 'other', 'label': 'Other', 'accepts': ['term']}],
                              'cardinality': 'single', 'free_text_option_id': 'other',
                              'checkpoint_version': '0' * 64, 'status': 'PENDING'})


class Reviews(PublicModel):
    """A run's pending interactions (while WAITING_FOR_REVIEW) and its informative reviews (once a result exists)."""
    pending: list[PendingInteraction] = Field(description='Interactions to answer.')
    informative: list = Field(description='Public semantic reviews of the result; no answer needed.')
    model_config = _examples({'pending': [], 'informative': []})


class ResolveRequest(PublicModel):
    """The answer to one pending interaction."""
    option_ids: list[str] = Field(min_length=1, description='Exactly one option_id of the interaction.')
    text: str | None = Field(default=None, description='Only with the other option: the person\'s answer.')
    checkpoint_version: str = Field(description='The checkpoint_version listed with the interaction.')
    model_config = _examples({'option_ids': ['H1'], 'text': None, 'checkpoint_version': '0' * 64})


class PrepareRequest(PublicModel):
    """Preparation of a private ontology's embedding index."""
    embedding_model: str | None = Field(default=None, description='One of the capabilities\' embedding_models; '
                                                                  'null for the deployment default.')
    model_config = _examples({'embedding_model': None})
