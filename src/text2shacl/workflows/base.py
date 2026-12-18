"""The contract every SHACL-authoring system in Text2SHACL implements.

One data constraint in natural language, inside the context of one ontology,
produces one SHACL document. Everything an implementation needs to do that is in
``GenerationRequest``; everything a caller needs back is in ``GenerationResult``.

The contract knows nothing about HTTP, SSE, Astrea, Databricks or the internals
of any implementation. It deliberately exposes a single operation: a caller asks
for a shape, not for a target resolution, a grounding or a review.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Generic, List, Literal, Mapping, Optional, Tuple, TypedDict, TypeVar, get_args

# The literal datatypes a caller may name, in Text2SHACL's common vocabulary (an
# implementation maps them to its own representation).
LiteralDatatype = Literal["STRING", "INTEGER", "DECIMAL", "BOOLEAN", "DATE", "DATETIME"]
LITERAL_DATATYPES: Tuple[str, ...] = get_args(LiteralDatatype)
# What a caller asserts about the RDF term a supplementary value stands for.
# AMBIGUOUS is an input state only: the source does not say whether the value is
# an IRI or a literal, and the system resolves it to one of the two.
RdfTermKind = Literal["IRI", "LITERAL", "AMBIGUOUS"]
RDF_TERM_KINDS: Tuple[str, ...] = get_args(RdfTermKind)


@dataclass(frozen=True)
class SupplementaryValue:
    """An exact value a caller supplies as evidence for interpreting the
    constraint, although the ontology does not declare it (a status code, a
    vocabulary identifier, a normative value). It is supplementary evidence,
    never an ontology entity: a system may use it or ignore it.

    ``rdf_term_kind`` is what the caller asserts: ``IRI`` (``value`` is an
    IRI), ``LITERAL`` (``value`` is a literal's lexical form, of ``datatype``
    when given) or ``AMBIGUOUS`` (the source does not say whether it is an IRI
    or a literal). AMBIGUOUS is an input state only: a system that uses the
    value resolves it to an IRI or a literal before it means anything. A
    ``datatype`` presupposes a literal: a ``LITERAL`` may carry one, and so may
    an ``AMBIGUOUS`` value (which it then resolves as a literal), never an
    ``IRI``. ``value`` is kept exactly as given; whether it is a well-formed IRI
    or a valid lexical form is left to the system that uses it.
    """

    value: str
    rdf_term_kind: RdfTermKind = "AMBIGUOUS"
    datatype: LiteralDatatype | None = None

    def __post_init__(self):
        if not isinstance(self.value, str) or not self.value.strip():
            raise ValueError("a supplementary value is a non-empty string")
        if self.rdf_term_kind not in RDF_TERM_KINDS:
            raise ValueError(f"rdf_term_kind must be one of {', '.join(RDF_TERM_KINDS)}, "
                             f"not {self.rdf_term_kind!r}")
        if self.datatype is not None:
            if self.datatype not in LITERAL_DATATYPES:
                raise ValueError(f"datatype must be one of {', '.join(LITERAL_DATATYPES)}, not {self.datatype!r}")
            if self.rdf_term_kind == "IRI":
                raise ValueError("an IRI supplementary value has no datatype: a datatype presupposes a literal")


@dataclass(frozen=True)
class SemanticClarificationInput:
    """An explicit answer supplied before generation, scoped by text and constraint."""

    kind: Literal["TERM", "VALUE", "DATATYPE", "DIRECTION"]
    selector: Mapping[str, str]
    answer: Mapping[str, Any]
    constraint_id: str | None = None

    def __post_init__(self):
        import json
        import re

        if self.kind not in ("TERM", "VALUE", "DATATYPE", "DIRECTION"):
            raise ValueError("upfront clarification kind must be TERM, VALUE, DATATYPE or DIRECTION")
        selector, answer = dict(self.selector), dict(self.answer)
        if len(selector) != 1 or not set(selector) <= {"mention_text", "phrase", "gap_id"}:
            raise ValueError("clarification has exactly one text selector")
        fields = {"TERM": {"iri", "role"}, "VALUE": {"lexical_form", "datatype"},
                  "DATATYPE": {"datatype"}, "DIRECTION": {"direction"}}[self.kind]
        optional = {"external"} if self.kind == "TERM" else set()
        if not fields <= set(answer) <= fields | optional:
            raise ValueError("unexpected clarification answer fields")
        for value in [*selector.values(), *(answer[key] for key in fields)]:
            if not isinstance(value, str) or not value.strip() or len(value) > 1000:
                raise ValueError("clarification text must be non-empty and at most 1000 characters")
        if self.constraint_id is not None and (not isinstance(self.constraint_id, str)
                or not re.fullmatch(r"[A-Za-z0-9_.-]+", self.constraint_id)):
            raise ValueError("constraint_id must be an identifier")
        if self.kind == "TERM" and (answer["role"] not in ("property", "class", "individual")
                or "external" in answer and type(answer["external"]) is not bool):
            raise ValueError("TERM requires a semantic role and a boolean external flag")
        if self.kind == "DIRECTION" and answer["direction"] not in ("forward", "inverse"):
            raise ValueError("direction must be forward or inverse")
        json.dumps(answer, allow_nan=False)
        object.__setattr__(self, "selector", selector)
        object.__setattr__(self, "answer", answer)


def check_clarification_conflicts(values):
    """Reject two different explicit answers to the same semantic question."""
    import json
    seen = {}
    for value in values:
        if not isinstance(value, SemanticClarificationInput):
            raise TypeError("semantic_clarifications holds SemanticClarificationInput objects only")
        selector = tuple(value.selector.items())
        key = (value.constraint_id, value.kind, selector)
        answer = json.dumps(dict(value.answer), sort_keys=True)
        if key in seen and seen[key] != answer:
            raise ValueError("conflicting semantic clarifications for the same selector and kind")
        seen[key] = answer


# The kinds of a requested SHACL target, and the types of a requested property.
TARGET_KINDS = ("CLASS", "NODE", "SUBJECTS_OF", "OBJECTS_OF")
TARGET_PROPERTY_TYPES = ("object_property", "datatype_property", "annotation_property", "property")


@dataclass(frozen=True)
class RequestedTarget:
    """What the caller fixes about the constraint's subject, authoritative for
    every constraint of the request: the SHACL target (``iri`` with its
    ``kind``: CLASS, NODE, SUBJECTS_OF or OBJECTS_OF), the main ontology
    property of the requirement (``property_iri``, with its ``property_type``;
    None: derived from the ontology), or both. A property is an anchor the
    meaning must use, not necessarily the shape's path."""

    iri: str | None = None
    kind: str | None = None
    property_iri: str | None = None
    property_type: str | None = None

    def __post_init__(self):
        if (self.iri is None) != (self.kind is None):
            raise ValueError("a requested target has both an IRI and a kind, or neither")
        if self.kind is not None and self.kind not in TARGET_KINDS:
            raise ValueError(f"unknown target kind {self.kind!r}; expected one of {', '.join(TARGET_KINDS)}")
        if self.property_type is not None and (self.property_iri is None
                                               or self.property_type not in TARGET_PROPERTY_TYPES):
            raise ValueError(f"a property type ({self.property_type!r}) needs a property IRI and is one of "
                             f"{', '.join(TARGET_PROPERTY_TYPES)}")
        if self.iri is None and self.property_iri is None:
            raise ValueError("a requested target fixes a target, a property or both")


class InvalidRequest(ValueError):
    """A request a system refuses before generating anything: ``field`` names
    the input or setting at fault (in the run configuration's terms), ``detail`` why."""

    def __init__(self, field: str, detail: str):
        super().__init__(f"{field}: {detail}")
        self.field, self.detail = field, detail


@dataclass(frozen=True)
class GenerationRequest:
    """One data constraint to express as SHACL against one ontology.

    ``options`` carries the generation configuration in Text2SHACL's canonical
    vocabulary: the ``inference``, ``generation``, ``resolver``, ``validation``
    sections read by ``text2shacl.config.request_sections``. It is a plain
    mapping so the contract stays independent of the API schema, and
    implementations are free to ignore sections they do not understand.

    ``supplementary_values`` are exact values the caller offers as evidence for
    interpreting the constraint (see ``SupplementaryValue``), in the caller's
    order; empty by default. A system may use them or ignore them.

    ``ontology_format`` names the ontology's RDF syntax when the caller knows
    it (it is then parsed in that syntax only); None lets the system guess
    from ``ontology_filename``. ``shape_namespace``, ``shape_prefix`` and
    ``prefixes`` (prefix -> namespace IRI) name the generated shapes; None
    and empty mean "derive them". ``target`` (``RequestedTarget``) fixes the
    target and/or the main property; None lets the system identify them.
    """

    constraint: str
    ontology: str
    ontology_filename: str = "ontology.ttl"
    constraint_number: str = ""
    constraint_title: str = ""
    domain_context: str | None = None
    shacl_generation_guidance: str | None = None
    options: Mapping[str, Any] = field(default_factory=dict)
    supplementary_values: Tuple[SupplementaryValue, ...] = ()
    semantic_clarifications: Tuple[SemanticClarificationInput, ...] = ()
    ontology_format: str | None = None
    shape_namespace: str | None = None
    shape_prefix: str | None = None
    prefixes: Mapping[str, str] = field(default_factory=dict)
    target: RequestedTarget | None = None

    def __post_init__(self):
        from text2shacl.config.request_sections import reject_retired_options
        reject_retired_options(self.options)
        # Any sequence is accepted and kept as a tuple, so the request stays immutable.
        clarifications = tuple(self.semantic_clarifications)
        check_clarification_conflicts(clarifications)
        object.__setattr__(self, "semantic_clarifications", clarifications)
        values = tuple(self.supplementary_values)
        if not all(isinstance(value, SupplementaryValue) for value in values):
            raise TypeError("supplementary_values holds SupplementaryValue objects only")
        object.__setattr__(self, "supplementary_values", values)
        object.__setattr__(self, "prefixes", dict(self.prefixes or {}))
        if self.target is not None and not isinstance(self.target, RequestedTarget):
            raise TypeError("target is a RequestedTarget")


# What a result says about its SHACL — a human-in-the-loop verdict, never a guarantee of correctness:
#   READY            usable SHACL, all automatic Text2SHACL checks applicable to it passed, no unresolved issue detected;
#   REVIEW_REQUIRED  usable SHACL, but one or more checks failed, could not complete or found an issue that needs a
#                    knowledge engineer's explicit attention;
#   FAILED           no structurally usable SHACL at that scope.
# A knowledge engineer may review and modify any generated shape, READY included.
ResultStatus = Literal["READY", "REVIEW_REQUIRED", "FAILED"]
RESULT_STATUSES: Tuple[str, ...] = get_args(ResultStatus)


@dataclass(frozen=True)
class GenerationResult:
    """The SHACL produced for one constraint, plus what an evaluation needs.

    ``shape``: the best structurally usable SHACL document available ("" only
    when there is none, ``status`` FAILED). ``status``: READY, REVIEW_REQUIRED
    or FAILED (``ResultStatus``). ``valid``: the compatibility boolean, True
    exactly when ``status`` is READY. ``review_required``: Text2SHACL detected an
    issue requiring a knowledge engineer's explicit attention.
    ``artifact_valid``: the document is structurally usable SHACL (None when no
    document exists) — never a statement about its meaning.
    ``document_complete``: every required top-level constraint has a
    structurally usable contribution in the document. ``review_reasons``:
    document-level reasons (each constraint's own are in ``details``).

    Omitted, they are derived from ``valid`` and ``shape`` (an older system):
    READY when valid, REVIEW_REQUIRED with a document, FAILED without.
    ``details`` holds whatever the implementation recorded on the way, as plain
    JSON; its keys are implementation-specific by design.
    """

    shape: str
    valid: bool
    details: Dict[str, Any] = field(default_factory=dict)
    status: Optional[str] = None
    review_required: Optional[bool] = None
    artifact_valid: Optional[bool] = None
    document_complete: Optional[bool] = None
    review_reasons: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self):
        has_shape = bool((self.shape or "").strip())
        status = self.status or ("READY" if self.valid else "REVIEW_REQUIRED" if has_shape else "FAILED")
        if status not in RESULT_STATUSES:
            raise ValueError(f"status must be one of {', '.join(RESULT_STATUSES)}, not {status!r}")
        object.__setattr__(self, "status", status)
        if self.review_required is None:
            object.__setattr__(self, "review_required", status == "REVIEW_REQUIRED")
        if self.document_complete is None:
            object.__setattr__(self, "document_complete", bool(self.valid))
        if self.artifact_valid is None and self.valid:
            object.__setattr__(self, "artifact_valid", True)
        object.__setattr__(self, "review_reasons", list(self.review_reasons or []))
        # valid => READY => complete, structurally usable, nothing to review, a document; FAILED => no document.
        if self.valid != (status == "READY"):
            raise ValueError(f"valid={self.valid} contradicts status={status}: valid holds exactly for READY")
        if self.valid and not (self.document_complete and self.artifact_valid and not self.review_required
                               and has_shape):
            raise ValueError("a READY result is complete, structurally usable, needs no review and has a document")
        if status == "FAILED" and has_shape:
            raise ValueError("a FAILED result has no document")
        if status == "REVIEW_REQUIRED" and not (self.review_required and has_shape):
            raise ValueError("a REVIEW_REQUIRED result has a document and requires review")


class TranslationWorkflow(ABC):
    """A complete system that turns a natural-language constraint into SHACL.

    A system built from a run configuration implements ``from_run_config``
    (a classmethod): it reads the typed sections it understands and refuses
    a configuration it cannot honor."""

    name: str = ""

    @abstractmethod
    def generate(self, request: GenerationRequest) -> GenerationResult:
        """Generate one SHACL document for ``request``."""

    def preflight(self, request: GenerationRequest) -> None:
        """Everything about ``request`` a system can check before generating —
        its inputs against each other, never a model call. Raises
        ``InvalidRequest``; a system without such checks accepts every request."""



class CombinedBatchCapable(ABC):
    """An optional, internal capability (not a public API): what a system offers
    so a combined batch (``text2shacl.runtime.batch_runs``) can combine its items. An
    independent batch needs only ``generate``; a combined one also needs to

    * generate an item's validated document, keeping its run state;
    * say which generated root belongs to which of the item's constraints, and
      the shape namespace it wrote them in;
    * resume one item's run when the combined document fails through shapes
      only that item's constraints own.

    ``state`` is opaque to the caller: what ``generate_with_state`` returned,
    passed back unchanged. A system that does not implement this capability
    runs independent batches only (``text2shacl.workflows.registry
    .supports_capability``)."""

    @abstractmethod
    def generate_with_state(self, request: GenerationRequest) -> Tuple[Optional["GenerationResult"], Any]:
        """``generate``, and the run's final state (None when the run never started). No result: the run is
        suspended, waiting for a person, and its state says on what (``text2shacl.runtime.human_interaction``)."""

    @abstractmethod
    def document_roots(self, state: Any) -> Mapping[str, str]:
        """Constraint id -> the root IRI of its shapes in the run's document (empty without one)."""

    @abstractmethod
    def shape_namespace(self, state: Any) -> Optional[str]:
        """The shape namespace the run's document was written in."""

    def document_contributions(self, state: Any) -> Optional[Tuple[Any, list]]:
        """(the run's composition guidance — ``text2shacl.shacl.generation_guidance.CompositionGuidance``: its text and the user's
        original COMPOSITION instructions —, the contributions of the run's document as the batch may compose them) —
        None (the default): the system offers none, and the combined document is
        delivered as its items' documents are."""
        return None

    def compose_combined(self, contributions: list, guidance: Any, shape_namespace: str, internal_turtle: str,
                         request: Any, run_id: str, profiles: Any = ()) -> Tuple[Any, dict]:
        """A combined batch's one document composed by this system's Document Composer: (the accepted composition or
        None, the composer's record). The default: no composer, so the document stays uncomposed."""
        return None, {"error": {"type": "no_document_composer", "message": "the system has no Document Composer"}}

    @abstractmethod
    def recover_document(self, state: Any, findings: Mapping[str, List[dict]], graph: Any, scope: str,
                         trace_config: Any = None, *, segment: str = "document-recovery"
                         ) -> Optional[Tuple["GenerationResult", Any]]:
        """A document-level recovery round for the constraints in ``findings``
        (constraint id -> the violations it alone owns, on ``graph``), from each
        one's remaining budget: (the new result, the new state), or None when
        none of them can be recovered. ``segment``: the round's own label for the
        execution's trace observer, unique per round (the caller's round label)."""

class AgentState(TypedDict, total=False):
    """The one field every system's state shares: the request being served.

    A concrete system extends this with whatever flows between its own agents
    (``WorkflowState``, for instance). This base
    stays minimal on purpose: it exists so ``Agent`` can be generic over a state
    without assuming what any particular system's workflow looks like.
    """

    request: GenerationRequest


StateT = TypeVar("StateT", bound=AgentState)


class Agent(ABC, Generic[StateT]):
    """One node of a system's workflow: state in, partial state update out.

    An ``Agent`` knows its own responsibility and the shape of the state it
    reads and writes. It knows nothing about LangGraph — a concrete
    ``TranslationWorkflow`` wires agents into a graph and calls them as plain
    callables (``graph.add_node(agent.name, agent)``), so this class imports
    nothing beyond the standard library.
    """

    name: str = ""

    @abstractmethod
    def __call__(self, state: StateT) -> dict:
        """Return only the state fields this agent updates."""
