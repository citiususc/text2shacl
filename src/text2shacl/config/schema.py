"""The typed run configuration v1: what one reproducible ``text2shacl generate`` run is.

Every block of ``examples/single/advanced.yaml`` has its own frozen dataclass, and
the loader (``text2shacl.config.loader``) is the only way to build them from a
file. Nothing here is an options bag: each consumer gets the typed part it
needs — the semantic request, the system configuration, the inference
configuration resolved per agent, validation, tracing and output.

Secrets never appear here: credentials stay in the process environment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Tuple

from text2shacl.inference.defaults import DEFAULT_TEMPERATURE
from text2shacl.inference.chat_template import CHAT_TEMPLATE_PROFILES, DEFAULT_CHAT_TEMPLATE_PROFILE
from text2shacl.runtime.execution_budget import BudgetLimits
from text2shacl.ontology.retrieval.rank_fusion import LINKER_DEFAULTS
from text2shacl.runtime.human_interaction import DEFAULT_INTERACTION_MODE
from text2shacl.review.uncertainty_policy import DEFAULT_REVIEW_SENSITIVITY
from text2shacl.workflows.base import SupplementaryValue, SemanticClarificationInput

# The LLM roles a run configures (inference.agents.<role>): the pipeline's, the Ontology Linker's two and the
# Ontology Target Selector's — every one resolved, checked and built for every run.
AGENT_ROLES = ("decomposer", "grounder", "direct_synthesizer", "critic_cases",
               "critic_review", "corrector", "ontology_mention_extractor", "ontology_linker",
               "ontology_target_selector")
# Roles built only when needed, never with every run: configured and
# inherited exactly like the roles above (inference.agents.<role>), resolved whether configured or not.
ON_DEMAND_AGENT_ROLES = ("review_agent", "guidance_resolver", "planner", "document_composer")
INFERENCE_BACKENDS = ("databricks", "hugging_face")
# inference.chat_template_profile (global and per agent): text2shacl.inference.chat_template.
CHAT_TEMPLATE_PROFILE_VALUES = CHAT_TEMPLATE_PROFILES
# There is no run-wide implementation preference (system.implementation_preference retired, refused as an unknown
# key). Routing is always Core first; a Core meaning may still be compiled as SPARQL (SPARQL_BY_PREFERENCE) only when
# the request's planning guidance chooses that admissible route.
MAX_CONTEXT_ROUNDS = 5
TRACE_MODES = ("OFF", "SUMMARY", "FULL")
# target.type (public) -> the internal target kind.
TARGET_TYPES = {"class": "CLASS", "node": "NODE", "subjects_of": "SUBJECTS_OF", "objects_of": "OBJECTS_OF"}
TARGET_PROPERTY_TYPES = ("object_property", "datatype_property", "annotation_property", "property")
# input.batch_mode (public).
BATCH_MODES = ("independent", "combined")
# The fields a batch item (one JSONL line) may have: the semantic problem and its own inputs — never
# operational settings (models, retries, timeouts, recovery, validation, tracing, output, merge).
BATCH_ITEM_FIELDS = ("id", "constraint", "ontology", "ontology_file", "domain_context", "domain_context_file",
                     "shacl_generation_guidance", "shacl_generation_guidance_file", "supplementary_values", "semantic_clarifications", "target")
# What a combined batch shares and its items may not override.
COMBINED_FORBIDDEN_FIELDS = ("ontology", "ontology_file")
XSD = "http://www.w3.org/2001/XMLSchema#"
# supplementary_values[].datatype (public, an IRI) -> the core's literal datatype names.
SUPPLEMENTARY_DATATYPES = {f"{XSD}string": "STRING", f"{XSD}integer": "INTEGER", f"{XSD}decimal": "DECIMAL",
                           f"{XSD}boolean": "BOOLEAN", f"{XSD}date": "DATE", f"{XSD}dateTime": "DATETIME"}
# Bounds shared with the inference layer.
MAX_TEMPERATURE = 2.0
MAX_NEW_TOKENS = 25_000
DEFAULT_MAX_NEW_TOKENS = 3000
# An agent's own default output budget, used only when neither the agent nor the global inference settings set
# max_new_tokens explicitly. critic_cases writes several cases of triples in one JSON reply (and its repair writes
# them again): 3000 tokens cut real replies short (finish_reason "length"). document_composer:
# A plan for a large document needs 3.6k-4.7k tokens; at 3000, 87 of 298 measured replies were cut short, and a 40-call
# A/B replay at 5000 took truncations from 15 to 0 and accepted plans from 5 to 17 of 20.
ROLE_DEFAULT_MAX_NEW_TOKENS = {"critic_cases": 5000, "document_composer": 5000}


class RunConfigError(ValueError):
    """An invalid run configuration (``invalid_configuration``), raised before any model call.
    ``path`` is the dotted YAML location at fault."""

    code = "invalid_configuration"

    def __init__(self, path: str, message: str):
        self.path = path
        super().__init__(f"{path}: {message}" if path else message)


@dataclass(frozen=True)
class ContextRounds:
    grounding: int = 2
    direct: int = 1
    critic: int = 1


@dataclass(frozen=True)
class DemonstrationSettings:
    """``system.demonstrations`` (the ``few_shot`` workflow only; every other workflow refuses it): the demonstrations
    file as read (path, content, SHA-256) and the set of the evaluated ontology (None: the file's only set)."""

    path: str
    content: str
    sha256: str
    set: Optional[str] = None


@dataclass(frozen=True)
class SystemSettings:
    name: str = "full"
    context_rounds: ContextRounds = field(default_factory=ContextRounds)
    # Recovery attempts after the initial artifact of a constraint (0 disables recovery).
    recovery_max_retries: int = 5
    # automatic (never waits for a person) or hitl (``text2shacl.runtime.human_interaction``).
    interaction_mode: str = DEFAULT_INTERACTION_MODE
    # How little semantic uncertainty Text2SHACL accepts without a person, 0.0 (most autonomy) .. 1.0 (every admitted
    # uncertainty is a Review, the default): ``text2shacl.review.uncertainty_policy``. Independent of the interaction mode.
    review_sensitivity: float = DEFAULT_REVIEW_SENSITIVITY
    # The few_shot workflow's demonstrations (``text2shacl.workflows.few_shot``); None: zero-shot, as every other workflow.
    demonstrations: Optional[DemonstrationSettings] = None


@dataclass(frozen=True)
class InputDocument:
    """One textual input: its content and where it came from (``inline`` or a file)."""

    content: str
    source: str  # "inline" | "file"
    path: Optional[str] = None
    sha256: Optional[str] = None


@dataclass(frozen=True)
class ShadowedInput:
    """An input given twice: the file the inline value took precedence over."""

    field: str
    path: str
    sha256: Optional[str]


@dataclass(frozen=True)
class InputSettings:
    """The inputs. Single mode (``batch`` false): one constraint and its
    ontology. Batch mode: the items of ``constraints_file`` (JSONL), each with
    its effective inputs resolved; the shared values here are their defaults
    (a combined batch requires the shared ontology)."""

    constraint: Optional[InputDocument] = None
    ontology: Optional[InputDocument] = None
    # The RDF syntax the ontology is parsed as: "turtle" for inline content,
    # inferred from the file name otherwise (None: rdflib guesses).
    ontology_format: Optional[str] = None
    ontology_filename: Optional[str] = None
    domain_context: Optional[InputDocument] = None
    shacl_generation_guidance: Optional[InputDocument] = None
    supplementary_values: Tuple[SupplementaryValue, ...] = ()
    semantic_clarifications: Tuple[SemanticClarificationInput, ...] = ()
    shadowed: Tuple[ShadowedInput, ...] = ()
    batch: bool = False
    # independent | combined (batch mode only).
    batch_mode: Optional[str] = None
    constraints_file: Optional[InputDocument] = None
    items: Tuple["BatchItem", ...] = ()


@dataclass(frozen=True)
class TargetSettings:
    iri: Optional[str] = None
    # Internal kind: CLASS, NODE, SUBJECTS_OF, OBJECTS_OF.
    kind: Optional[str] = None
    property_iri: Optional[str] = None
    # object_property | datatype_property | annotation_property | property; None: derived from the ontology.
    property_type: Optional[str] = None


@dataclass(frozen=True)
class BatchItem:
    """One top-level constraint of a batch (one JSONL line) with its effective
    inputs: the item's own value, else the shared one (``origins`` says which:
    "item", "shared" or "none"). Its paths were resolved against the JSONL
    file. ``error``: (field, message) when the item cannot run (an input of its
    own is missing or invalid) — the batch still runs its other items.
    ``safe_id``: its directory name — deterministic, filesystem-safe; ``id`` is
    never changed."""

    id: str
    line: int
    safe_id: str
    constraint: str
    ontology: Optional[InputDocument] = None
    ontology_format: Optional[str] = None
    ontology_filename: Optional[str] = None
    domain_context: Optional[InputDocument] = None
    shacl_generation_guidance: Optional[InputDocument] = None
    supplementary_values: Tuple[SupplementaryValue, ...] = ()
    semantic_clarifications: Tuple[SemanticClarificationInput, ...] = ()
    target: TargetSettings = field(default_factory=TargetSettings)
    origins: Mapping[str, str] = field(default_factory=dict)
    shadowed: Tuple[ShadowedInput, ...] = ()
    error: Optional[Tuple[str, str]] = None




@dataclass(frozen=True)
class GenerationSettings:
    shape_namespace: Optional[str] = None
    shape_prefix: Optional[str] = None
    prefixes: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrySettings:
    """Technical retries of a transient provider failure (never a correction of model output)."""

    max_retries: int = 3
    initial_delay_seconds: float = 1.0
    backoff_multiplier: float = 2.0
    max_delay_seconds: float = 30.0
    respect_retry_after: bool = True
    jitter_fraction: float = 0.0
    coordinate_cooldown: bool = False


@dataclass(frozen=True)
class RateLimitSettings:
    """Preventive admission of provider requests, shared by every process of one quota scope
    (``text2shacl.inference.rate_limit``). Global (one quota), never per agent. Off by default: no limit is known
    a priori; the limits are the caller's choice for its workspace."""

    enabled: bool = False
    scope: Optional[str] = None
    output_tokens_per_minute: Optional[int] = None
    input_tokens_per_minute: Optional[int] = None
    requests_per_minute: Optional[int] = None
    requests_per_second: Optional[int] = None
    safety_fraction: float = 0.9
    max_wait_seconds: float = 600.0
    lock_timeout_seconds: float = 5.0
    state_dir: Optional[str] = None
    on_state_error: str = "fail"


@dataclass(frozen=True)
class TimeoutSettings:
    """``connect_seconds`` and ``read_seconds`` apply to each attempt; ``model_seconds``
    is the deadline of one logical model call, retries and backoff included."""

    connect_seconds: float = 60.0
    read_seconds: float = 1800.0
    model_seconds: float = 1800.0


@dataclass(frozen=True)
class AgentOverride:
    """What one agent sets explicitly; every None field is inherited."""

    backend: Optional[str] = None
    model: Optional[str] = None
    temperature: Optional[float] = None
    max_new_tokens: Optional[int] = None
    model_timeout_seconds: Optional[float] = None
    # Only the retry fields the agent sets (partial inheritance, field by field).
    retries: Mapping[str, float] = field(default_factory=dict)
    chat_template_profile: Optional[str] = None


@dataclass(frozen=True)
class InferenceSettings:
    backend: str
    model: str
    temperature: float = DEFAULT_TEMPERATURE
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    timeouts: TimeoutSettings = field(default_factory=TimeoutSettings)
    retries: RetrySettings = field(default_factory=RetrySettings)
    agents: Mapping[str, AgentOverride] = field(default_factory=dict)
    rate_limit: RateLimitSettings = field(default_factory=RateLimitSettings)
    # Whether max_new_tokens was set explicitly (yaml or cli): then every agent inherits it, and no agent's own
    # default (ROLE_DEFAULT_MAX_NEW_TOKENS) applies.
    max_new_tokens_set: bool = False
    # How messages are shaped for the model's chat template: auto (the default), multi_system or single_system.
    chat_template_profile: str = DEFAULT_CHAT_TEMPLATE_PROFILE


@dataclass(frozen=True)
class ModelSettings:
    """The effective inference configuration of one agent, after inheritance."""

    role: str
    backend: str
    model: str
    temperature: float
    max_new_tokens: int
    timeouts: TimeoutSettings
    retries: RetrySettings
    rate_limit: RateLimitSettings = field(default_factory=RateLimitSettings)
    # The configured profile, inherited (the agent's own, else the global one); ``auto`` is resolved for this agent's
    # effective backend and model: ``effective_chat_template_profile``.
    chat_template_profile: str = DEFAULT_CHAT_TEMPLATE_PROFILE

    @property
    def effective_chat_template_profile(self) -> str:
        """The profile the agent's requests are submitted with (never ``auto``)."""
        from text2shacl.inference.chat_template import effective_chat_template_profile
        return effective_chat_template_profile(self.chat_template_profile, self.backend, self.model)


@dataclass(frozen=True)
class LexicalRetrievalSettings:
    """``ontology_linker.non_hybrid_lexical``: the lexical channel's own retention whenever the hybrid policy does not
    run (the semantic channel disabled by configuration or by ``TEXT2SHACL_ONTOLOGY_EMBEDDINGS=off``, or the in-run
    semantic index) — at most ``limit`` candidates, from ``min_score`` (normalized Levenshtein similarity, [0, 1]; its
    own scale, never compared with the semantic one; 0: no threshold). Under the hybrid policy the lexical channel is
    read to ``hybrid.depth`` instead and these are not used."""

    # Five lexical candidates per mention, and no threshold.
    limit: Optional[int] = 5
    min_score: Optional[float] = 0.0


@dataclass(frozen=True)
class HybridRetrievalSettings:
    """``ontology_linker.hybrid``: the production hybrid policy (linker-hybrid/2) of the vector-index channel — the
    exact, lexical and three-representation semantic rankings fused by Reciprocal Rank Fusion: at most
    ``candidate_limit`` non-exact candidates (exact matches always kept), each ranked channel read to ``depth``, RRF
    constant ``rrf_k``, the three vector rankings fused ``vector_fusion`` (grouped / max / flat)."""

    # One source of its defaults: the fusion core (LinkerHybridPolicy too).
    candidate_limit: int = LINKER_DEFAULTS["candidate_limit"]
    depth: int = LINKER_DEFAULTS["depth"]
    rrf_k: int = LINKER_DEFAULTS["rrf_k"]
    vector_fusion: str = LINKER_DEFAULTS["vector_fusion"]


@dataclass(frozen=True)
class InRunSemanticSettings:
    """``ontology_linker.semantic.in_run``: the earlier in-run semantic index of an embedding model (``backend``,
    ``model``; not inherited from inference) with its own retention — at most ``limit`` candidates, from ``min_score``
    (cosine, [-1, 1]) — and its embedding calls' ``timeout_seconds`` / ``retries``. No RRF fusion."""

    backend: str
    model: str
    limit: int
    min_score: float
    timeout_seconds: float = 3600.0
    retries: RetrySettings = field(default_factory=RetrySettings)


@dataclass(frozen=True)
class SemanticRetrievalSettings:
    """``ontology_linker.semantic``: the semantic channel (ON by default). ``source`` ``vector_index`` (the default):
    the ontology's persistent vector index (Qwen3 Embedding 0.6B on Databricks, three representations per eligible
    term, ``text2shacl.ontology.embeddings.vector_index``) under ``ontology_linker.hybrid``. ``source`` ``in_run``:
    ``in_run`` (required then, None otherwise). ``enabled`` false: exact + lexical only (an explicit ablation /
    historical reproduction)."""

    enabled: bool = True
    source: str = "vector_index"
    in_run: Optional[InRunSemanticSettings] = None


@dataclass(frozen=True)
class LinkerContextSettings:
    """``enabled``: the Linker may ask Ontology Context (describe / compare) once per decision.
    ``record_evidence``: the context service records evidence of what it returned (false: context still runs
    and still informs the decision, but creates no evidence id or record)."""

    enabled: bool = True
    record_evidence: bool = True


@dataclass(frozen=True)
class OntologyContextConsumerSettings:
    """``enabled``: the agents after the Linker with Ontology Context among their operations (Semantic Grounder, both
    synthesizers, Critic, Corrector) may each make one on-demand request per decision. The Linker's own switch is
    ``ontology_linker.ontology_context``. ``record_evidence``: the service records evidence of what it returned."""

    enabled: bool = True
    record_evidence: bool = True


@dataclass(frozen=True)
class OntologyLinkerSettings:
    """The Ontology Linker's retrieval (it runs in every run, after the Decomposer): the lexical retention outside the
    hybrid policy, the optional semantic channel, the hybrid policy, and its Ontology Context requests. Its models are the
    ``ontology_mention_extractor`` and ``ontology_linker`` roles of inference.agents."""

    non_hybrid_lexical: LexicalRetrievalSettings = field(default_factory=LexicalRetrievalSettings)
    semantic: SemanticRetrievalSettings = field(default_factory=SemanticRetrievalSettings)
    # The hybrid policy's settings, exactly when it is configured (semantic channel on, vector-index source); None
    # otherwise: a value of one mode is never shown, nor accepted, for another.
    hybrid: Optional[HybridRetrievalSettings] = field(default_factory=HybridRetrievalSettings)
    ontology_context: LinkerContextSettings = field(default_factory=LinkerContextSettings)


@dataclass(frozen=True)
class ValidationProfile:
    path: str
    content: str
    sha256: str


@dataclass(frozen=True)
class ValidationSettings:
    generic_shacl_for_shacl: bool = True
    custom_shacl_for_shacl: Tuple[ValidationProfile, ...] = ()


@dataclass(frozen=True)
class TracingSettings:
    mode: str = "SUMMARY"
    capture_model_io: bool = False


@dataclass(frozen=True)
class OutputSettings:
    run_id: Optional[str] = None
    # The run directory itself; None: <cwd>/runs/<run_id>/.
    output_dir: Optional[str] = None


@dataclass(frozen=True)
class RunConfig:
    """One validated run configuration. ``sources`` says, for every leaf the
    configuration knows, whether its value is a ``default``, came from the
    ``yaml`` or from a ``cli`` override."""

    system: SystemSettings
    input: InputSettings
    target: TargetSettings
    generation: GenerationSettings
    inference: InferenceSettings
    validation: ValidationSettings
    tracing: TracingSettings
    output: OutputSettings
    ontology_linker: OntologyLinkerSettings = field(default_factory=OntologyLinkerSettings)
    ontology_context: OntologyContextConsumerSettings = field(default_factory=OntologyContextConsumerSettings)
    # Execution budgets (``text2shacl.runtime.execution_budget``): by default nothing is limited beyond the local limits.
    budgets: BudgetLimits = field(default_factory=BudgetLimits)
    config_path: Optional[str] = None
    sources: Mapping[str, str] = field(default_factory=dict)

    @property
    def agent_models(self) -> Dict[str, ModelSettings]:
        """Each role of the pipeline, with its effective settings."""
        from text2shacl.config.inference import resolve_agent_models
        return resolve_agent_models(self.inference, AGENT_ROLES)

    @property
    def on_demand_models(self) -> Dict[str, ModelSettings]:
        """Each on-demand role (ON_DEMAND_AGENT_ROLES), with its effective settings: built only when used."""
        from text2shacl.config.inference import resolve_agent_models
        return resolve_agent_models(self.inference, ON_DEMAND_AGENT_ROLES)
