"""The state that flows between the ontology-grounded system's agents.

It holds only what an agent already writes. Fields are added here as the agents
that write them are added; nothing is declared in advance.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, NotRequired, Optional, TypedDict, Union, get_args

from rdflib import Graph

from text2shacl.runtime.execution_budget import BudgetCause
from text2shacl.workflows.base import AgentState
from text2shacl.understanding.context.retrieval import ContextRetrievalAnchor
from text2shacl.understanding.grounding.grounding_input import ConstraintGroundingInput, InheritedScope
from text2shacl.understanding.linking.result import ConstraintLinkingResult, RequirementLinkingResult
from text2shacl.understanding.target_selection.result import ConstraintTargetSelection

# The operators that keep a constraint composite: splitting it would change its
# meaning. A conjunction is not one of them — separable parts are split instead.
CompositeOperator = Literal["OR", "XOR", "NOT", "IF_THEN"]
COMPOSITE_OPERATORS = get_args(CompositeOperator)


class AtomicConstraint(TypedDict):
    """One constraint that can be validated on its own.

    "Atomic" means it cannot be split further without changing its meaning, so
    a composite constraint (an OR, XOR, NOT or IF_THEN that must stay whole)
    is atomic too; ``logical_operator`` says which operator holds it together,
    and is ``None`` for a simple constraint.
    """

    # "C1", "C2", ...: assigned by code, in decomposition order.
    constraint_id: str
    # The whole requirement this constraint was taken from, verbatim.
    source_requirement: str
    # This constraint alone, as a self-contained sentence.
    text: str
    logical_operator: Optional[CompositeOperator]
    source_text: NotRequired[str]
    # The requirement's opening frame ("When defining a Book, ..." -> "a Book"), when this constraint's text
    # does not restate it: written by the Decomposer's code, never by the model, never a condition (see
    # ``requirement_decomposer.requirement_frame``). Absent: no frame, or the text restates it.
    inherited_scope: NotRequired[InheritedScope]


class DecompositionError(TypedDict):
    """Why a requirement produced no constraints."""

    # backend: the model call failed. malformed_json / invalid_schema: the
    # reply was not the JSON the prompt asks for, even after a format retry.
    # empty: the reply was valid but listed no constraint. qualifier_split: it split off, even after a retry, a
    # clause that only grants a permission ("other values are also allowed") from the constraint it qualifies; never a
    # prohibition ("no other values are allowed") or a bound ("may also have a single title").
    type: Literal["backend", "malformed_json", "invalid_schema", "empty", "qualifier_split"]
    message: str


class RequirementLinkingError(TypedDict):
    """A failure of the Ontology Linker on one requirement's requirement-level mentions (``R.M<k>``): nothing was
    decided for them (no link, no no_link). It stops no constraint: a scope link is focus evidence, and the
    constraints keep their own linking. ``type``: runner_failure (the runner raised: retrieval, the Linker, its
    context, a model), budget_exhausted, runner_unavailable (the run's runner cannot link requirement mentions) or
    inconsistent_result (an answer that breaks the record's invariants)."""

    requirement_ref: str
    type: Literal["runner_failure", "budget_exhausted", "runner_unavailable", "inconsistent_result"]
    message: str


class OntologyLinkingError(TypedDict):
    """A failure of the Ontology Linker node on one constraint — never a lack of mentions or of candidates
    (a constraint without mentions has a result): it stops that constraint (LINKING)."""

    # missing_input: the view holds no single constraint. inconsistent_input: the constraint has no C<n> id or
    # no text. runner_failure: the linking runner raised (mention extraction, retrieval, the Linker, Ontology
    # Context, the run's runner not built); ``message`` starts with the exception's class. inconsistent_result:
    # the runner answered for another constraint, or with a result that breaks its invariants against the
    # constraint's text.
    type: Literal["missing_input", "inconsistent_input", "runner_failure", "inconsistent_result"]
    message: str
    # In the state, always the constraint the node linked (the orchestrator keys it; the agent leaves it None
    # only when its view holds no single constraint).
    constraint_id: Optional[str]


class OntologyTargetSelectionError(TypedDict):
    """A failure of the Target Selector on one constraint: a runner failure or an off-contract
    result stops that constraint (TARGET_SELECTION); never a selection without a target (that is a result). Not an
    Ontology Linker failure: a constraint the Linker failed on is stopped and not selected at all (its
    ``ontology_linking_errors`` entry says why)."""

    # missing_input: the constraint has no Ontology Linker result and no Linker error. inconsistent_input: the
    # view holds no single constraint, or several linking records. runner_failure: the selection runner raised
    # (``message`` starts with the exception's class). inconsistent_result: the runner answered off-contract,
    # or for another constraint.
    type: Literal["missing_input", "inconsistent_input", "runner_failure", "inconsistent_result"]
    message: str
    constraint_id: Optional[str]


# --- ontology context: the evidence around each constraint's linked and configured terms ---

RestrictionKind = Literal[
    "SOME_VALUES_FROM", "ALL_VALUES_FROM",
    "MIN_CARDINALITY", "MAX_CARDINALITY", "CARDINALITY",
    "MIN_QUALIFIED_CARDINALITY", "MAX_QUALIFIED_CARDINALITY", "QUALIFIED_CARDINALITY",
    "HAS_VALUE",
]


class ContextIriValue(TypedDict):
    """An IRI used as a value (an enumeration member, a hasValue, a type):
    evidence only, not a context entity, so never selectable as one."""

    iri: str
    qname: str


class ContextLiteral(TypedDict):
    """An RDF literal as the graph holds it: no semantic normalisation here."""

    lexical_form: str
    datatype_iri: Optional[str]
    language: Optional[str]


ContextValue = Union[ContextIriValue, ContextLiteral]


class DatatypeFacet(TypedDict):
    # An XSD facet predicate IRI (xsd:minInclusive, xsd:pattern, ...).
    predicate: str
    value: ContextLiteral


class ClassExpression(TypedDict, total=False):
    """An anonymous OWL class expression (a blank node in the graph), as structure.

    UNION / INTERSECTION: ``members``, in RDF list order. RESTRICTION:
    ``on_property``, ``restriction`` and ``value`` — a class or datatype IRI,
    a nested expression, a count for the cardinalities or, for HAS_VALUE, a
    ``ContextValue`` — plus ``qualified_on`` (``owl:onClass`` /
    ``owl:onDataRange``) for the qualified ones. ONE_OF: ``members`` are
    ``ContextValue``s. DATATYPE_RESTRICTION: ``on_datatype`` and ``facets``.
    Named classes appear as IRIs; blank nodes never appear. The initial
    retrieval reads UNION, INTERSECTION and RESTRICTION without HAS_VALUE; the
    rest comes only from a context expansion whose profiles ask for it.
    """

    operator: Literal["UNION", "INTERSECTION", "RESTRICTION", "ONE_OF", "DATATYPE_RESTRICTION"]
    members: List[Union[str, ClassExpression, ContextValue]]
    on_property: str
    restriction: RestrictionKind
    value: Union[str, int, ClassExpression, ContextValue]
    qualified_on: Union[str, ClassExpression]
    on_datatype: ContextIriValue
    facets: List[DatatypeFacet]


class Annotation(TypedDict):
    value: str
    # The literal's language tag, or None.
    language: Optional[str]


class ContextEntity(TypedDict):
    """A named entity of the context, once, however many paths reach it."""

    iri: str
    qname: str
    # From its rdf:type in the graph: Class, ObjectProperty, DatatypeProperty,
    # AnnotationProperty, Property, Datatype — or Unknown when undeclared.
    kind: str
    # rdfs:label and skos:prefLabel / rdfs:comment / skos:definition, every
    # value, sorted by (language, value).
    labels: List[Annotation]
    comments: List[Annotation]
    definitions: List[Annotation]
    # Fewest schema hops from an anchor (0 for an anchor).
    distance: int
    # The typed retrieval sources that reach it within the hop budget (``ontology_context_retrieval``):
    # {source: "link", mention_id, link_id} or {source: "configured", configured_term_id, role} — a configured
    # term reaches an entity without any mention. Empty for an entity only the small vocabulary brought.
    anchor_sources: List[Dict[str, str]]


ContextFactKind = Literal[
    "DOMAIN", "RANGE", "SUBCLASS_OF", "SUBPROPERTY_OF", "EQUIVALENT_CLASS", "EQUIVALENT_PROPERTY",
    # Read only by a context expansion whose profiles ask for these predicates.
    "INVERSE_OF", "DISJOINT_WITH", "ONE_OF", "TYPE", "DEPRECATED",
]


class _ContextFactFields(TypedDict):
    """One triple of the graph: ``subject predicate object``, where the object
    is a named entity (``object``), a class expression (``expression``) or,
    for TYPE and DEPRECATED, a plain RDF value (``value``)."""

    # "<constraint_id>.F<n>", in the context's final order.
    fact_id: str
    kind: ContextFactKind
    subject: str
    # The predicate IRI exactly as in the graph (rdfs:domain, schema:domainIncludes, ...).
    predicate: str
    object: Optional[str]
    expression: Optional[ClassExpression]
    # Hops from the nearest anchor to the entity the fact was read from.
    distance: int
    # The retrieval priority it was kept under: a CONTEXT_PRIORITIES name for
    # the initial retrieval, the profile edge's priority (critical, high,
    # medium, low) for an expansion.
    priority: str


class ContextFact(_ContextFactFields, total=False):
    value: ContextValue


class ContextAnchor(TypedDict):
    mention_id: str
    text: str
    iri: str


class ContextUnresolvedMention(TypedDict):
    mention_id: str
    text: str
    unresolved_reason: Optional[str]


class ContextTruncation(TypedDict):
    omitted_entities: int
    omitted_facts: int
    # The priorities of the omitted facts, in priority order.
    omitted_priorities: List[str]
    # Initial retrieval only, present when > 0: Linker alternatives the adaptive vocabulary budget
    # left out (a total=False key in practice; TypedDict here documents it).
    omitted_vocabulary_alternatives: int


class UnsupportedContextFeature(TypedDict):
    """A part of a requested profile the expansion could not execute — reported,
    never silently dropped, and never an error."""

    kind: Literal["EDGE", "SPECIAL_HANDLER", "STRATEGY", "START_FROM_ROLE"]
    identifier: str
    profile: Optional[str]
    detail: Optional[str]


class ContextFactSource(TypedDict):
    """Why a new fact entered: the profile and the edge or strategy that found it."""

    fact_id: str
    profile: str
    via: Literal["EDGE", "STRATEGY"]
    # The edge predicate as the profile writes it (``owl:inverseOf``) or the strategy name.
    identifier: str
    # The edge direction; None for a strategy.
    direction: Optional[str]


class ContextExpansion(TypedDict):
    """One profile-driven expansion of a context, and what it added."""

    # Given by the caller (the orchestrator counts rounds), or None.
    round: Optional[int]
    request: ContextRetrievalRequest
    new_fact_ids: List[str]
    new_entity_iris: List[str]
    fact_sources: List[ContextFactSource]
    # Facts found again: already in the context, left exactly as they were.
    matched_existing_fact_ids: List[str]
    unsupported_features: List[UnsupportedContextFeature]
    # The expansion's own budget, separate from the initial retrieval's.
    truncated: bool
    truncation: ContextTruncation
    # Nothing new was added (facts already known do not count).
    no_new_evidence: bool


class _OntologyContextFields(TypedDict):
    """The ontology evidence around one constraint's retrieval anchors (its linked and configured terms):
    evidence only, never an authorization."""

    # The ``AtomicConstraint``'s id, unchanged.
    constraint_id: str
    # READY: every mention linked, and context around them. PARTIAL: some
    # mentions unlinked (listed in ``unresolved_mentions``). NO_ANCHORS: no
    # anchor at all, so an empty context — not an error. Diagnostic only.
    status: Literal["READY", "PARTIAL", "NO_ANCHORS"]
    # "no_resolved_anchors" for NO_ANCHORS, otherwise None.
    reason: Optional[str]
    # The canonical retrieval anchors it was retrieved from (one URI, every typed source —
    # ``context_retrieval_anchors`` of the constraint's linking result, target selection and configured terms).
    # The ground phase checks them against the current linking and selection before grounding on it.
    retrieval_anchors: List[ContextRetrievalAnchor]
    anchor_mentions: List[ContextAnchor]
    unresolved_mentions: List[ContextUnresolvedMention]
    entities: List[ContextEntity]
    facts: List[ContextFact]
    # The initial retrieval's budget; each expansion reports its own.
    truncated: bool
    truncation: ContextTruncation


class OntologyContext(_OntologyContextFields, total=False):
    # Present once the context has been expanded: every expansion, in order.
    # Facts and entities are only ever appended, so ids and positions persist.
    expansions: List[ContextExpansion]


class OntologyContextError(TypedDict):
    """An operational failure of context retrieval — never a lack of context."""

    # missing_input: the view lacks its constraint, linking result, target selection or the run's ontology graph.
    # inconsistent_input: a target selection or seed that contradicts the linking result or the configured
    # terms. traversal: reading the graph failed.
    type: Literal["missing_input", "inconsistent_input", "traversal"]
    message: str
    constraint_id: Optional[str]


# --- semantic grounding: what each constraint means, independently of SHACL ---

DatatypeName = Literal["STRING", "INTEGER", "DECIMAL", "BOOLEAN", "DATE", "DATETIME"]
DATATYPE_NAMES = get_args(DatatypeName)
# The code-controlled translation of a datatype name, for whoever needs an IRI.
DATATYPE_IRIS = {
    name: f"http://www.w3.org/2001/XMLSchema#{local}"
    for name, local in zip(DATATYPE_NAMES, ("string", "integer", "decimal", "boolean", "date", "dateTime"))
}
ComparisonOperator = Literal["<", "<=", ">", ">=", "=", "!="]


def literal_datatype_iri(datatype: DatatypeName) -> Optional[str]:
    """The datatype IRI a SemanticLiteral is written with in SHACL or SPARQL: None
    for STRING, a plain literal (what data holds; rdflib does not equate it with
    ^^xsd:string)."""
    return None if datatype == "STRING" else DATATYPE_IRIS[datatype]


# The datatypes a VALUE_TYPE may require of a path's values: the literal datatypes above, plus the XSD / RDF
# datatypes data commonly holds that Text2SHACL never writes as a literal of its own (no lexical rule for FLOAT /
# DOUBLE / ANY_URI it would need, and a LANG_STRING literal needs a language tag a SemanticLiteral does not carry).
# A literal is always one of DATATYPE_NAMES; this wider set is only what a value is required to be.
ValueDatatypeName = Literal["STRING", "INTEGER", "DECIMAL", "BOOLEAN", "DATE", "DATETIME", "FLOAT", "DOUBLE",
                            "ANY_URI", "LANG_STRING"]
VALUE_DATATYPE_NAMES = get_args(ValueDatatypeName)
VALUE_DATATYPE_IRIS = {
    **DATATYPE_IRIS,
    "FLOAT": "http://www.w3.org/2001/XMLSchema#float",
    "DOUBLE": "http://www.w3.org/2001/XMLSchema#double",
    "ANY_URI": "http://www.w3.org/2001/XMLSchema#anyURI",
    "LANG_STRING": "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString",
}
# The RDF node kind a VALUE_TYPE may require (SHACL 1.0 2.1.3.1's six), and the code-controlled IRI of each.
NodeKindName = Literal["IRI", "BLANK_NODE", "LITERAL", "BLANK_NODE_OR_IRI", "BLANK_NODE_OR_LITERAL", "IRI_OR_LITERAL"]
NODE_KINDS = get_args(NodeKindName)
NODE_KIND_IRIS = {
    name: f"http://www.w3.org/ns/shacl#{local}"
    for name, local in zip(NODE_KINDS, ("IRI", "BlankNode", "Literal", "BlankNodeOrIRI", "BlankNodeOrLiteral",
                                        "IRIOrLiteral"))
}
LogicalOperator = Literal["AND", "OR", "XOR", "NOT"]


class SemanticLiteral(TypedDict):
    """A value taken from the constraint text (true/false aside), never invented."""

    lexical_form: str
    datatype: DatatypeName


class SemanticIriValue(TypedDict):
    """An IRI used as a value (an RDF term among a path's values, not a property
    or a class to walk or test). It comes from an entity of the constraint's
    OntologyContext, justified like any entity the meaning uses."""

    iri: str


# An RDF term a value constraint names: a literal or an IRI. The two are told
# apart by their keys (``lexical_form`` / ``iri``), see ``is_iri_value``.
SemanticValue = Union[SemanticLiteral, SemanticIriValue]


def is_iri_value(value) -> bool:
    """Whether a SemanticValue (or a CoreValue) is an IRI rather than a literal."""
    return "iri" in value


class SemanticPathStep(TypedDict):
    """One property traversed from the focus; ``inverse`` walks it backwards."""

    property_iri: str
    inverse: bool
    # The mention that names the property, or None when context facts justify it.
    mention_id: Optional[str]
    supporting_fact_ids: List[str]


class SemanticPath(TypedDict):
    # Empty: the focus itself (only VALUE_TYPE uses that, to say what it is).
    steps: List[SemanticPathStep]


# A SHACL target's kind: CLASS, the instances of ``iri``; NODE, ``iri`` itself;
# SUBJECTS_OF / OBJECTS_OF, the subjects / objects of the property ``iri``.
TargetKind = Literal["CLASS", "NODE", "SUBJECTS_OF", "OBJECTS_OF"]
TARGET_KINDS = ("CLASS", "NODE", "SUBJECTS_OF", "OBJECTS_OF")


class TargetSpec(TypedDict):
    """Which nodes a constraint applies to: one SHACL target. Only
    ``shared/targets.py`` maps a kind to its SHACL predicate."""

    kind: TargetKind
    iri: str


# Where an authoritative target comes from: the run's configured target (a ConfiguredTerm, role target) or the
# Target Selector's choice among the Ontology Linker's links (a mention). A focus is never inferred.
TargetOrigin = Literal["CONFIGURED", "EXPLICIT_MENTION", "AUTOMATIC_BEST_EFFORT", "EXPLICIT", "INHERITED_SCOPE"]


class SemanticFocus(TypedDict):
    """The concept the constraint is about — not yet a SHACL target, and the one
    record of where it came from.

    The Target Selector's selection, exactly (set by code, never by the model):
    CONFIGURED, the run's configured target (no mention); EXPLICIT_MENTION, a
    linked term the Target Selector chose (its mention); INHERITED_SCOPE, the class the
    Linker linked to the requirement scope the constraint inherits (R.M1), which the
    Target Selector chose — no mention of the constraint (the selection cites the
    scope link and holds it).
    """

    entity_iri: str
    # The mention of the selected link, or None for a configured target.
    mention_id: Optional[str]
    supporting_fact_ids: List[str]
    # Which focus nodes the entity stands for — CLASS (its instances) unless the run configured another kind.
    target_kind: TargetKind
    origin: TargetOrigin


class SemanticExpression(TypedDict, total=False):
    """One node of the constraint's meaning; ``kind`` says which fields it has.

    CARDINALITY: ``path``, ``min_count`` and/or ``max_count``.
    VALUE_TYPE: ``path``, ``value_kind`` CLASS (``class_iri``), DATATYPE (``datatype``, a
    ValueDatatypeName) or NODE_KIND (``node_kind``): three independent tests, never one
    field standing for another (a literal string is NODE_KIND LITERAL and DATATYPE STRING,
    two nodes).
    VALUE_IN: ``path``, ``values`` (RDF terms: literals and/or IRIs).
    REQUIRED_VALUE: ``path``, ``value`` (one RDF term: a literal or an IRI).
    COMPARISON: ``path`` ``operator`` ``right_literal`` or ``right_path``.
    STRING_FORM: ``path`` and ``pattern``, ``min_length`` and/or ``max_length``.
    LOGICAL: ``operator`` AND / OR / XOR (two or more ``operands``) or NOT (one).
    IF_THEN: ``condition``, ``consequence``.
    EVERY_VALUE: ``path`` and ``condition``: every existing value of the path satisfies the
    condition, which is evaluated on that value (its paths walk from the value; an empty
    path is the value itself). No value, it holds. Not a sequence path: a cardinality inside
    counts per value ("each author has one name"), and a LOGICAL inside decides per value
    ("each value is a string or a language string", not "all are strings or all are").
    CLOSED: ``declared_properties`` and ``ignored_properties`` (IRIs, each once, disjoint):
    the node (the focus, or a value inside EVERY_VALUE) has no outgoing property outside
    both lists. Declared are the closed model's own properties, ignored the exceptions the
    requirement tolerates (rdf:type is one only when it says so). Not a cardinality: no
    maxCount 0 on any property expresses it. An open model is no node at all.
    COMPLEX_CONDITION: the registry's complex-graph-condition, for a condition
    with one indispensable feature no specific kind expresses (one of
    the Direct features, never a fallback for difficulty). The
    root of a DIRECT_SYNTHESIS_REQUIRED meaning only, never nested and never
    GROUNDED: ``condition_text`` (the condition, stated so that it can be
    implemented without reinterpretation: what is checked, on which
    properties, in which direction, with which quantification and negation),
    ``mentioned_entities`` and ``mentioned_properties`` (the verified IRIs it
    involves, each justified like any IR term) and, optionally, ``values``
    (the RDF terms it compares with, supplementary values already resolved).
    Every node may carry the mentions and context facts it rests on.

    COMPARISON, VALUE_TYPE, VALUE_IN and STRING_FORM constrain the values that
    exist on the path: with no value they hold. They never imply existence. Two
    constructs do: a CARDINALITY with min_count >= 1 requires that some value
    exists (whichever), present only when the meaning says a value is there —
    typically a condition that triggers on a value, written as
    AND(CARDINALITY min_count 1, COMPARISON); a REQUIRED_VALUE requires that one
    given RDF term occurs. AND(CARDINALITY min_count 1, COMPARISON) means "a
    value exists and every value satisfies the comparison", not "some value
    satisfies it". An existential over the values (some value satisfies a
    predicate P) is NOT(EVERY_VALUE(path, NOT(P))) (GROUNDED); only a
    bounded qualified count (more than one, at most N, exactly N values
    satisfying P) has no construct, and the grounder answers
    DIRECT_SYNTHESIS_REQUIRED (QUALIFIED_VALUE_COUNT) for one.

    VALUE_IN, exactly: every existing value of the path is the same RDF term
    (sameTerm) as one of ``values``; no value, it holds.

    REQUIRED_VALUE, exactly: ``value`` is sameTerm one of the existing values of
    the path. No value violates it, and so does a value set without that term;
    other values may occur beside it. It is not COMPARISON ``=``, which demands
    every existing value be the literal and holds with no value.

    COMPARISON, exactly. With ``right_literal``: every existing value v of the
    path satisfies ``v op literal``. With ``right_path``: for every existing a
    of ``path`` and every existing b of ``right_path``, ``a op b`` — universal
    over the Cartesian product, so either side empty makes it true. ``=`` and
    ``!=`` are RDF term equality (sameTerm: "1" and "01" as integers, or "x"
    and "x"^^xsd:string, are different terms). Hence path ``=`` path is not
    set equality ({1,2} = {1,2} fails on the pair 1, 2), and path ``!=`` path
    is disjointness: the two value sets share no term.
    """

    kind: Literal["CARDINALITY", "VALUE_TYPE", "VALUE_IN", "REQUIRED_VALUE", "COMPARISON", "STRING_FORM",
                  "LOGICAL", "IF_THEN", "EVERY_VALUE", "CLOSED", "COMPLEX_CONDITION"]
    path: SemanticPath
    min_count: int
    max_count: int
    value_kind: Literal["CLASS", "DATATYPE", "NODE_KIND"]
    class_iri: str
    datatype: ValueDatatypeName
    node_kind: NodeKindName
    values: List[SemanticValue]
    value: SemanticValue
    operator: Union[ComparisonOperator, LogicalOperator]
    right_literal: SemanticLiteral
    right_path: SemanticPath
    pattern: str
    min_length: int
    max_length: int
    operands: List[SemanticExpression]
    condition: SemanticExpression
    consequence: SemanticExpression
    declared_properties: List[str]
    ignored_properties: List[str]
    condition_text: str
    mentioned_entities: List[str]
    mentioned_properties: List[str]
    mention_ids: List[str]
    supporting_fact_ids: List[str]


# How a supplementary value's term kind was decided: the caller's own IRI or
# LITERAL (EXPLICIT), or the level that resolved an AMBIGUOUS one.
TermResolution = Literal["EXPLICIT", "DATATYPE", "ONTOLOGY", "LANGUAGE", "QUOTED_LITERAL", "LEXICAL_FALLBACK"]


# What the conservative lexical fallback rested on (LEXICAL_FALLBACK only):
# the exact IRI in the verified ontology, a declared prefix, a safe scheme
# (http, https, urn), or nothing, hence a literal.
LexicalEvidence = Literal["URIREF_IN_CONTEXT", "DECLARED_PREFIX", "SAFE_SCHEME", "DEFAULT_LITERAL"]


class _SupplementaryValueUseBase(TypedDict):
    value: str
    interpreted_as: Literal["IRI", "LITERAL"]
    resolved_by: TermResolution


class SupplementaryValueUse(_SupplementaryValueUseBase, total=False):
    """A supplementary value of the request the meaning uses: its exact value
    (as supplied, kept for audit), the RDF term kind it was resolved to and how
    that was decided (never the prompt's SV id). ``iri``: the IRI it names when
    that is not the value itself (a declared prefixed name, expanded);
    ``lexical_evidence``: what the lexical fallback rested on. Provenance,
    beside the meaning: the IR holds the term."""

    iri: str
    lexical_evidence: LexicalEvidence


class _SemanticProvenanceBase(TypedDict):
    entity_iris: List[str]
    mention_ids: List[str]
    fact_ids: List[str]


class SemanticProvenance(_SemanticProvenanceBase, total=False):
    """Everything the constraint's meaning rests on, collected by code, sorted.
    ``supplementary_values`` is present only when the meaning uses one; they
    are never entities, so never in ``entity_iris`` on their account."""

    supplementary_values: List[SupplementaryValueUse]


class SemanticConstraint(TypedDict):
    """The meaning of one constraint: who it is about, what it requires, and why."""

    constraint_id: str
    focus: SemanticFocus
    expression: SemanticExpression
    provenance: SemanticProvenance


# The kinds of evidence a grounder may ask for (text2shacl.shacl.constraint_registry.CONTEXT_NEEDS).
ContextNeed = Literal["PROPERTY_SCHEMA", "CLASS_HIERARCHY", "DATATYPE_CONTEXT", "VALUE_SET",
                      "RELATED_PROPERTIES", "PATH_CONTEXT", "SCHEMA_STATUS", "GRAPH_NEIGHBORHOOD"]


# The questions the Semantic Grounder's RETRIEVE_MORE_CONTEXT may ask, each about authorized terms
# (``ontology_semantic_grounder.CONTEXT_QUESTIONS``, kept equal by a test).
ContextQuestion = Literal["TERM_ROLE", "DOMAIN_RANGE", "HIERARCHY", "RELATION_BETWEEN_TERMS"]


class ContextRetrievalRequest(TypedDict):
    """More graph evidence around entities that are already resolved. ``question`` (the Semantic Grounder's
    requests only): the structured question it asks about its anchors, from which code derived the needs, profiles
    and hops — the model writes none of them."""

    constraint_id: str
    # Entities of the constraint's current context, never new candidates.
    additional_anchor_iris: List[str]
    requested_max_hops: int
    # Why the grounder (or, for the implementation reasons, the SPARQL
    # synthesizer) cannot finish.
    reason_code: Literal["missing_path_context", "missing_type_context",
                         "missing_relation_context", "ambiguous_context"]
    # What kind of evidence it thinks would help: the model's validated answer,
    # each need once, in its order.
    context_needs: List[ContextNeed]
    # The registry profiles that may supply those needs — derived by code from
    # the registry, never written by the model.
    context_profiles: List[str]
    detail: Optional[str]
    question: NotRequired[ContextQuestion]


# Why a constraint is DIRECT_SYNTHESIS_REQUIRED: its meaning is decided — a
# focus and a COMPLEX_CONDITION — but no specific Semantic IR kind expresses it
# faithfully, so the direct synthesizer implements that decided meaning.
DIRECT_SYNTHESIS_REASONS = ("unsupported_semantics",)
# The semantic feature a DIRECT_SYNTHESIS_REQUIRED grounding names
# (``ontology_semantic_grounder.DIRECT_FEATURES``, kept equal by a test). One semantic operation outside the
# Semantic IR each; EXTERNAL_CHECK retired (a checksum is CHECK_DIGIT, a registry lookup is no Direct).
UnrepresentableFeature = Literal["QUALIFIED_VALUE_COUNT", "AGGREGATE", "ARITHMETIC", "CROSS_NODE_COMPARISON",
                                 "PATH_CLOSURE", "STRING_RELATION", "CHECK_DIGIT"]
# Why a grounding is NO_CONSTRAINT (``ontology_semantic_grounder.NO_CONSTRAINT_REASONS``).
NoConstraintReasonCode = Literal["PERMISSION_ONLY", "OPEN_SHAPE"]


class GroundingReason(TypedDict):
    """Why a grounding is DIRECT_SYNTHESIS_REQUIRED: ``reason_code`` unsupported_semantics and the
    unrepresentable ``feature`` with the local ``phrase`` stating it."""

    reason_code: Literal["unsupported_semantics"]
    detail: Optional[str]
    feature: NotRequired[UnrepresentableFeature]
    phrase: NotRequired[str]


class NoConstraintReason(TypedDict):
    """Why a grounding is NO_CONSTRAINT: PERMISSION_ONLY / OPEN_SHAPE and the local ``phrase``;
    ``derived_from`` vacuous_expression when code read a lone min_count 0 as nothing to enforce."""

    reason_code: NoConstraintReasonCode
    phrase: str
    detail: Optional[str]
    derived_from: NotRequired[Literal["vacuous_expression"]]


class ConstraintTypeUse(TypedDict):
    """One registry constraint type, and the part of the Semantic IR it describes."""

    # An id of constraint_types.yaml.
    type_id: str
    # Where in the expression: "$" is the root, "$.operands[0]", "$.condition"
    # (IF_THEN's, or EVERY_VALUE's) and "$.consequence" its children; a trailing ".min_count", ".pattern"...
    # names the one field of a node the type stands for.
    expression_path: str
    # Which part of the node the type covers: "expression" (all of it), a field
    # ("min_count", "pattern", ...), or a qualifier spelling out a semantic
    # difference ("scalar_path_equality_not_set_equality").
    role: str


class ConstraintTypeClassification(TypedDict):
    """How a grounded meaning fits the constraint registry: 0..n type uses
    (one node can need several types), and the context profiles they declare."""

    constraint_id: str
    # In preorder: a node's own uses, then its children's.
    type_uses: List[ConstraintTypeUse]
    # The union of the uses' context profiles, each once, in first-use order.
    context_profiles: List[str]


class SemanticGrounding(TypedDict):
    """The outcome for one constraint, per ``status``. There is no "not
    grounded": the grounder always decides a meaning (best evidence, never an
    invented term); a reply it cannot make usable is an operational error.

    GROUNDED: the meaning, as a Semantic IR of specific kinds (with its
      registry classification).
    RETRIEVE_MORE_CONTEXT: more evidence is needed first (``retrieval_request``);
      never on a final attempt.
    DIRECT_SYNTHESIS_REQUIRED (canonical): the semantics are grounded
      — understood, the target fixed, every term authorized — but one
      indispensable feature is outside the Semantic IR (``reason``: that
      feature and the local phrase stating it); the meaning is a focus and a
      COMPLEX_CONDITION (registry complex-graph-condition), and the direct
      synthesizer implements it. Never a fallback for difficulty.
    NO_CONSTRAINT: the statement is understood and imposes nothing
      to enforce — a pure permission, an open shape (``reason``); no meaning,
      no artifact, never a failure and never a fallback.
    SEMANTIC_GAP: a necessary decision lacks authoritative information
      (``gaps``), settled by the completion cycle — the semantics cannot yet be
      grounded faithfully (a term, a link, a value, the evidence).
    GROUNDED, in those terms: the semantics fit the Semantic IR, whatever
      route (Core or compiled SPARQL) implements them.
    """

    constraint_id: str
    status: Literal["GROUNDED", "RETRIEVE_MORE_CONTEXT", "DIRECT_SYNTHESIS_REQUIRED", "NO_CONSTRAINT",
                    "SEMANTIC_GAP"]
    semantic_constraint: Optional[SemanticConstraint]
    # Set with ``semantic_constraint``: its place in the constraint registry,
    # derived by code. Kept beside the meaning, never inside it.
    registry_classification: Optional[ConstraintTypeClassification]
    retrieval_request: Optional[ContextRetrievalRequest]
    # DIRECT_SYNTHESIS_REQUIRED (GroundingReason) or NO_CONSTRAINT (NoConstraintReason): why.
    reason: Optional[Union[GroundingReason, NoConstraintReason]]


class SemanticGroundingError(TypedDict):
    """An operational failure of semantic grounding — never a grounding outcome."""

    # backend / malformed_json / invalid_schema / invalid_reference (a ref the prompt did not list) /
    # invalid_fact_reference / invalid_literal / invalid_logical_structure / invalid_supplementary_value /
    # configured_property_missing (a decided meaning without the configured property) / comparator_mismatch (a
    # threshold the meaning puts on the other side than the constraint's wording, e.g. "older than 18" as >= 18) /
    # ungrounded_condition_term (a COMPLEX_CONDITION whose text needs an ontology term its structured terms do not
    # hold) / unauthorized_term (a meaning naming a URI its grounding input does not authorize for the condition) /
    # unstated_semantics (a construct the constraint's own words do not state — a sibling's datatype, count,
    # closure or logic, an existence it never required) / invalid_path (a SUBJECTS_OF focus's property walked
    # backwards) / inadmissible_outcome (a NO_CONSTRAINT or DIRECT_SYNTHESIS_REQUIRED the local words do not
    # admit): the model call
    # failed, or its reply stayed unusable after one retry. no_target: the target selection has none — nothing to
    # ground on, and none is inferred (no model call). missing_input: the view lacks its records.
    # inconsistent_state: a grounding input or context that is not the current linking's and selection's.
    type: Literal["backend", "malformed_json", "invalid_schema", "invalid_reference", "invalid_fact_reference",
                  "invalid_literal", "invalid_logical_structure", "invalid_supplementary_value",
                  "configured_property_missing", "comparator_mismatch", "ungrounded_condition_term",
                  "unauthorized_term", "unstated_semantics", "invalid_path", "inadmissible_outcome", "no_target",
                  "missing_input", "inconsistent_state"]
    message: str
    constraint_id: Optional[str]


# --- constraint planning: how each grounded meaning will be implemented ---

ImplementationKind = Literal["CORE", "SPARQL"]
ImplementationPreference = Literal["AUTO", "PREFER_SPARQL"]
IMPLEMENTATION_PREFERENCES = get_args(ImplementationPreference)
# What the planner agent runs with: AUTO (Core first) only — no run configures a preference (retired
# system.implementation_preference and its CORE alias of AUTO). PREFER_SPARQL — Core semantics compiled as SPARQL
# (SPARQL_BY_PREFERENCE) — is never run-wide: in production it is applied to one constraint when the request's PLANNING
# guidance chose the admissible SPARQL route (the planner agent's route preference); tests also call
# ``plan_constraint`` with it to compare compiled SPARQL with Core.
PRODUCTION_IMPLEMENTATION_PREFERENCES = ("AUTO",)


class GenerationPreferences(TypedDict):
    # A preference never makes Core implement what Core cannot express, and in production never moves Core semantics
    # away from Core (PRODUCTION_IMPLEMENTATION_PREFERENCES).
    implementation_preference: ImplementationPreference


class PlanningReason(TypedDict):
    """One observation behind a plan: what was decided where, and why."""

    # core_cardinality, core_literal_range, sparql_scalar_path_equality,
    # comparison_orientation_swap, registry_components_differ, ... (see the planner).
    code: str
    # The Semantic IR node it is about ("$", "$.operands[1]", "$.condition").
    expression_path: str
    registry_type_id: Optional[str]
    detail: Optional[str]


class CapabilityResult(TypedDict):
    """Whether SHACL Core can express the meaning exactly — from the IR's shape."""

    # The semantic route family: True is SHACL_CORE, False STRUCTURED_NON_CORE. Never the current
    # lowering's coverage (``PlanningRoute.core_lowering``).
    core_supported: bool
    reasons: List[PlanningReason]


class TargetPlan(TargetSpec):
    """The SHACL target: the SemanticFocus's entity as a ``TargetSpec``, so the
    authoritative target when there is one. Generators materialise it on the
    root (``shared/targets.py``); a class-like focus is a CLASS target."""


class CorePathStep(TypedDict):
    property_iri: str
    inverse: bool


class CorePathPlan(TypedDict):
    """A property path: one forward step is a predicate, several a sequence;
    each step may be inverse."""

    steps: List[CorePathStep]


class CoreLiteral(TypedDict):
    lexical_form: str
    # The datatype IRI, already translated; None for STRING, emitted as a plain
    # literal (what data holds, and rdflib does not equate it with ^^xsd:string).
    datatype_iri: Optional[str]


class CoreIriValue(TypedDict):
    iri: str


# A parameter that is any RDF term (sh:hasValue, a member of sh:in).
CoreValue = Union[CoreLiteral, CoreIriValue]


class CoreComponentPlan(TypedDict, total=False):
    """One SHACL Core constraint component, with its parameter resolved.

    MIN_COUNT, MAX_COUNT, MIN_LENGTH, MAX_LENGTH: ``count``. CLASS, DATATYPE (any
    VALUE_DATATYPE_IRIS IRI), NODE_KIND (a NODE_KIND_IRIS IRI): ``iri``. LESS_THAN,
    LESS_THAN_OR_EQUALS, DISJOINT: ``iri``, the other property.
    MIN_/MAX_EXCLUSIVE/INCLUSIVE: ``literal`` (ranges compare literals only).
    HAS_VALUE: ``value`` and IN: ``values``, RDF terms (CoreLiteral or CoreIriValue).
    PATTERN: ``pattern``. NOT: ``shape``, which each value node must not conform to.
    NODE: ``shape``, which each value node must conform to (sh:node: EVERY_VALUE).
    CLOSED (on a node shape only): ``declared_properties`` and ``ignored_properties``
    (IRIs): sh:closed true, sh:ignoredProperties, and one path-only property shape per
    declared property — what sh:closed allows, never a requirement (no sh:minCount).
    """

    component: Literal["MIN_COUNT", "MAX_COUNT", "CLASS", "DATATYPE", "NODE_KIND", "IN", "PATTERN", "MIN_LENGTH",
                       "MAX_LENGTH", "MIN_EXCLUSIVE", "MIN_INCLUSIVE", "MAX_EXCLUSIVE", "MAX_INCLUSIVE",
                       "LESS_THAN", "LESS_THAN_OR_EQUALS", "DISJOINT", "HAS_VALUE", "NOT", "NODE", "CLOSED"]
    count: int
    iri: str
    literal: CoreLiteral
    value: CoreValue
    values: List[CoreValue]
    pattern: str
    shape: CoreShapePlan
    declared_properties: List[str]
    ignored_properties: List[str]


class CoreShapePlan(TypedDict, total=False):
    """A shape of the Core implementation.

    PROPERTY: ``components`` on the value nodes of ``path``. NODE:
    ``components`` on the node itself (the focus, or a value node inside NOT or
    sh:node). LOGICAL: ``operator`` AND / OR / XONE over two or more ``operands``,
    NOT over one.
    """

    shape: Literal["PROPERTY", "NODE", "LOGICAL"]
    path: CorePathPlan
    components: List[CoreComponentPlan]
    operator: Literal["AND", "OR", "XONE", "NOT"]
    operands: List[CoreShapePlan]
    # The Semantic IR node this shape implements, for provenance.
    expression_path: str


class SparqlPlan(TypedDict):
    """What a SPARQL generator needs: the meaning itself, its target, and why
    Core was not used. No query yet."""

    semantic_constraint: SemanticConstraint
    target: TargetPlan
    # Why SPARQL: the sparql_* capability codes, requires_sparql_synthesis, or selected_sparql_by_preference (planning guidance chose SPARQL for a Core meaning).
    reason_codes: List[str]
    registry_type_uses: List[ConstraintTypeUse]


class ConstraintPlan(TypedDict):
    """How one grounded constraint will be implemented: exactly one of
    ``core_plan`` / ``sparql_plan``, per ``implementation``."""

    constraint_id: str
    implementation: ImplementationKind
    # Deterministic generation route selected for this grounded meaning.
    selection: Literal["CORE", "REQUIRES_SPARQL", "SPARQL_BY_PREFERENCE"]
    target: TargetPlan
    capability: CapabilityResult
    # The root shape, attached to the target's node shape.
    core_plan: Optional[CoreShapePlan]
    sparql_plan: Optional[SparqlPlan]
    # The capability reasons, then registry cross-checks and the selection.
    planning_reasons: List[PlanningReason]
    registry_type_uses: List[ConstraintTypeUse]
    # Only in a run with planning guidance: which routes were admissible, which one the
    # guidance preferred, and how the decision was made (NO_ALTERNATIVE, APPLIED, NOT_APPLICABLE, REFUSED, FAILED).
    route_preference: NotRequired[Dict[str, Any]]


class PlanningResult(TypedDict):
    """The planner's outcome for one grounding: a plan, or why it was not planned."""

    constraint_id: str
    status: Literal["PLANNED", "SKIPPED"]
    plan: Optional[ConstraintPlan]
    # Not an error: the grounding was not GROUNDED.
    # direct_synthesis_required: the grounding's route is the direct synthesizer.
    # implementation_route_fallback: set by the orchestrator when it moved a
    # GROUNDED constraint whose planned route failed to the direct synthesizer.
    # No longer produced (a GROUNDED meaning never moves to the direct
    # synthesizer); kept so that earlier runs' records stay readable.
    skip_reason: Optional[Literal["direct_synthesis_required", "upstream_requires_context",
                                  "implementation_route_fallback"]]


# The semantic route family of a valid Semantic IR, from its shape alone (``constraint_planner``):
# SHACL_CORE (SHACL Core expresses it exactly) or STRUCTURED_NON_CORE (structured, but SHACL-SPARQL). Never
# the current compiler's coverage, never the text.
SemanticRouteFamily = Literal["SHACL_CORE", "STRUCTURED_NON_CORE"]
# The structured generation route a meaning is planned for (ConstraintPlan.selection, by family). The direct
# synthesizer (SYNTHESIZED_FROM_REQUIREMENT) is never planned: the grounder decides it (DIRECT_SYNTHESIS_REQUIRED).
PlannedRouteFamily = Literal["COMPILED_CORE", "COMPILED_SPARQL"]


class PlanningRoute(TypedDict):
    """Why a meaning has the route it has: its semantic family, the route that family takes, and
    whether the deterministic lowering that route needs implements it today — kept apart, never one boolean."""

    semantic_family: SemanticRouteFamily
    route_family: PlannedRouteFamily
    # AVAILABLE: the lowering implements every construct. UNAVAILABLE: ``lowering_gap`` names the first one it
    # does not ("$.operands[1]: CLOSED") — a compiler capability gap, not a semantic outcome.
    core_lowering: Literal["AVAILABLE", "UNAVAILABLE"]
    lowering_gap: Optional[str]
    registry_type_ids: List[str]
    # A STRUCTURED_NON_CORE plan only: whether the SPARQL compiler declares this IR compiled (AVAILABLE:
    # COMPILED_SPARQL); a gap prevents planning.
    deterministic_sparql: NotRequired[Literal["AVAILABLE", "UNAVAILABLE"]]
    sparql_lowering_gap: NotRequired[Optional[str]]
    # A planned route (``plan_route``): the plan's ConstraintPlan.selection.
    selection: NotRequired[str]


class ConstraintPlanningError(TypedDict):
    """An operational failure of planning — never a SPARQL plan or a skip."""

    # missing_input: no semantic groundings. missing_classification /
    # classification_mismatch: a GROUNDED result without, or with a different,
    # registry classification. invalid_semantic_ir: an IR that breaks the IR
    # contract (generation/semantic_ir.validate_semantic_constraint).
    # core_lowering_unavailable: SHACL Core semantics the Core lowering
    # does not implement yet — a compiler capability gap, constraint-local, never
    # rerouted (no Direct synthesis). structured_lowering_unavailable:
    # structured non-Core semantics holding such a construct — no deterministic
    # stage implements it yet; constraint-local, never rerouted.
    # capability_lowering_mismatch: capability and lowering disagree (a planner bug).
    # inadmissible_direct: a DIRECT_SYNTHESIS_REQUIRED grounding that fails the deterministic Direct
    # admission against its grounding input (``ontology_semantic_grounder.direct_grounding_problem``) — forged,
    # altered or stale; constraint-local, never skipped to the direct synthesizer.
    type: Literal["missing_input", "missing_classification", "classification_mismatch",
                  "invalid_semantic_ir", "core_lowering_unavailable", "structured_lowering_unavailable",
                  "capability_lowering_mismatch", "inadmissible_direct"]
    message: str
    constraint_id: Optional[str]
    # core_lowering_unavailable / structured_lowering_unavailable: the route the meaning was planned for.
    route: NotRequired[PlanningRoute]


# --- generation: one constraint's SHACL, as RDF -----------------------------

class ArtifactShapeNode(TypedDict):
    """A shape of an artifact and the Semantic IR node it implements, so a
    validation result's sh:sourceShape leads back to the meaning."""

    expression_path: str
    shape_iri: str
    # ROOT: the target node shape. PROPERTY: a property shape. NODE / LOGICAL:
    # a nested node shape holding components / a logical operator.
    # DECLARED_PROPERTY: a path-only property shape a closed node shape declares so
    # that sh:closed allows the property — structural support of a CLOSED node, never a
    # requirement of its own (no existence, datatype or cardinality).
    role: Literal["ROOT", "PROPERTY", "NODE", "LOGICAL", "DECLARED_PROPERTY"]


# How an artifact was produced, which says what can be checked about it and
# What to do when it is invalid (one hierarchy):
# COMPILED_CORE: deterministic implementation of the IR with SHACL Core.
# COMPILED_SPARQL: deterministic implementation of the IR with SHACL-SPARQL.
# Both regenerated exactly by the validator.
# GENERATED_WITHOUT_IR: SHACL (Core or SPARQL) a model wrote from the constraint's text and its authorized terms, with
# no Semantic IR; produced only by the ablation workflows that remove the IR approach (``without_semantic_ir``,
# ``without_understanding``). Like a direct synthesis, at most STRUCTURALLY_VERIFIED; approved only by the critic.
# It is kept apart from ``GenerationMode`` (full's three routes, unchanged): ``AnyGenerationMode`` is either.
GenerationMode = Literal["COMPILED_CORE", "COMPILED_SPARQL", "SYNTHESIZED_FROM_REQUIREMENT"]
GENERATION_MODES = get_args(GenerationMode)
IrFreeGenerationMode = Literal["GENERATED_WITHOUT_IR"]
IR_FREE_MODE = "GENERATED_WITHOUT_IR"
AnyGenerationMode = Union[GenerationMode, IrFreeGenerationMode]
ALL_GENERATION_MODES = (*GENERATION_MODES, IR_FREE_MODE)
# The origin of an IR-free target the generator chose among the retrieved candidate classes (``without_understanding``).
RETRIEVED_TARGET_ORIGIN = "RETRIEVED_CANDIDATE"


class ConstraintArtifact(TypedDict):
    """The SHACL generated for one constraint, by either generator."""

    constraint_id: str
    # What the SHACL is (Core shapes or one SPARQL constraint); independent of
    # how it was produced (generation_mode).
    implementation: ImplementationKind
    generation_mode: AnyGenerationMode
    # The constraint's shapes, as triples (not a serialisation).
    graph: Graph
    root_shape_iri: str
    shape_nodes: List[ArtifactShapeNode]
    # The plan's reasons, kept for diagnosis downstream (never written as triples).
    planning_reasons: List[PlanningReason]


class ArtifactGenerationError(TypedDict):
    """An operational failure of a generator: an input it cannot materialise."""

    # missing_input / missing_shape_namespace: the state or the request lacks
    # what generation needs. invalid_core_plan / unsupported_core_component /
    # invalid_literal / invalid_iri: the plan cannot be written as given.
    # internal_generation_error: anything else.
    type: Literal["missing_input", "missing_shape_namespace", "invalid_core_plan", "unsupported_core_component",
                  "invalid_literal", "invalid_iri", "internal_generation_error",
                  # The SPARQL generator: a plan it cannot compile, or a query that fails its checks.
                  "invalid_sparql_plan", "unsupported_semantic_expression", "query_compilation_error",
                  "query_parse_error"]
    message: str
    constraint_id: Optional[str]


# --- direct synthesis: a model interprets and implements what the IR cannot hold ---

class DirectPathStep(TypedDict):
    property_iri: str
    inverse: bool


class DirectPathBinding(TypedDict):
    """A path the interpretation relies on: a role name, its steps, what it denotes."""

    role: str
    path: List[DirectPathStep]
    meaning: str


class DirectQuantification(TypedDict):
    # A path binding's role, or "target" (the focus node).
    role: str
    kind: Literal["FORALL", "EXISTS", "EXACTLY_N", "AT_LEAST_N", "AT_MOST_N", "AGGREGATE", "OTHER"]
    # The count for EXACTLY_N / AT_LEAST_N / AT_MOST_N, otherwise None.
    n: Optional[int]
    # Required for OTHER.
    detail: Optional[str]


class DirectExistenceCondition(TypedDict):
    role: str
    # MUST_EXIST: a value is required. MAY_BE_ABSENT: no value is allowed.
    # UNCONSTRAINED: values of this role are allowed whatever they are (e.g.
    # authors who do not qualify).
    requirement: Literal["MUST_EXIST", "MAY_BE_ABSENT", "UNCONSTRAINED"]
    detail: Optional[str]


class DirectEqualitySemantics(TypedDict):
    kind: Literal["RDF_TERM", "SPARQL_VALUE", "IDENTITY_NOT_APPLICABLE", "OTHER"]
    detail: Optional[str]


class DirectVacuitySemantics(TypedDict):
    # VACUOUSLY_SATISFIED: a focus without values conforms. NO_VALUE_VIOLATES:
    # existence is required, so it violates. NOT_APPLICABLE / OTHER (with detail).
    kind: Literal["VACUOUSLY_SATISFIED", "NO_VALUE_VIOLATES", "NOT_APPLICABLE", "OTHER"]
    detail: Optional[str]


class DirectSemanticInterpretation(TypedDict):
    """What the direct synthesizer's model says its query means.

    A claim, not evidence: the same model wrote the query, so it is never an
    oracle and never yields an approval by itself. It is kept for tracing,
    for a person, and as the main input of a future critic. Small and open
    (OTHER, free details): not a second Semantic IR.
    """

    semantic_summary: str
    # Must be the authoritative target.
    target_iri: str
    path_bindings: List[DirectPathBinding]
    quantification: List[DirectQuantification]
    existence_conditions: List[DirectExistenceCondition]
    equality_semantics: DirectEqualitySemantics
    vacuity_semantics: DirectVacuitySemantics
    implementation_notes: List[str]


# The model's reasons (the meaning is decided: none of them chooses among
# meanings), then the code's: invalid_synthesis_response when no reply passed
# the preflight. A constraint without an authoritative target never gets here:
# that state is inconsistent (an error), not a result.
DirectSynthesisFailureReason = Literal["unsupported_semantics_not_realizable", "insufficient_verified_evidence",
                                       "invalid_required_assumption", "invalid_synthesis_response"]


class _DirectSparqlSynthesisTraceBase(TypedDict):
    # Always "model": every routed constraint has a decided meaning and its target.
    decided_by: Literal["model", "code"]
    model: Optional[str]
    prompt_sha256: str
    # None when no model was called.
    input_sha256: Optional[str]
    attempt_count: int
    preflight_codes: List[str]
    # Why this route: the grounder's reason (DIRECT_SYNTHESIS_REQUIRED). None only in
    # An earlier run's implementation route fallback (no longer produced).
    grounding_reason: Optional[GroundingReason]


class DirectSparqlSynthesisTrace(_DirectSparqlSynthesisTraceBase, total=False):
    # Only when the query uses supplementary values: each one used, by its exact
    # value and how it was read (never the prompt's SV id).
    supplementary_values: List[SupplementaryValueUse]


class _DirectSparqlSynthesisResultBase(TypedDict):
    constraint_id: str
    status: Literal["GENERATED", "RETRIEVE_MORE_CONTEXT", "FAILED"]
    artifact: Optional[ConstraintArtifact]
    # The authoritative target used, when there is one: the Target Selector's (a linked mention:
    # EXPLICIT_MENTION) or the run's configured target (CONFIGURED).
    target: Optional[TargetSpec]
    target_origin: Optional[TargetOrigin]
    interpretation: Optional[DirectSemanticInterpretation]
    used_iris: List[str]
    supporting_fact_ids: List[str]
    assumptions: List[str]
    retrieval_request: Optional[ContextRetrievalRequest]
    reason_code: Optional[DirectSynthesisFailureReason]
    detail: Optional[str]
    trace: DirectSparqlSynthesisTrace


class DirectSparqlSynthesisResult(_DirectSparqlSynthesisResultBase, total=False):
    """The direct synthesizer's decision for one constraint routed to it: a
    DIRECT_SYNTHESIS_REQUIRED grounding (never a GROUNDED one).

    GENERATED means the query passed the preflight. Validated (the validator:
    VALID / VALID_WITH_WARNINGS, at most STRUCTURALLY_VERIFIED) is a later,
    separate state, and approved — the requirement's meaning confirmed by an
    independent critic — a later one still, which nothing records yet. A
    GENERATED or validated result is never an approved one.

    ``authorized_terms``, present only when the query uses any: the exact terms
    (SemanticValue form: an IRI, or a literal with its datatype) the preflight
    admitted beyond the context from checked selections, without their origin.
    The validator, the critic and the corrector authorize them from here.
    """

    authorized_terms: List[SemanticValue]


class IrFreeAuthority(TypedDict):
    """What one constraint's IR-free implementation may rest on, decided by code before any generation (never by
    the model): ``source`` ``grounding_input`` (the Linker's links and the Target Selector's target, as the grounding
    input of ``full`` would hold them: ``without_semantic_ir``) or ``requirement_retrieval`` (the deterministic retrieval
    of the whole requirement: ``without_understanding``). ``target``: the fixed target {kind, iri, origin, mention_id,
    ...} or None when the generator chooses it among ``target_candidates`` (classes of ``terms``); ``terms``: the
    domain terms an artifact may name (with ``STANDARD_QUERY_IRIS``, ``ontology_iris``); ``term_details``: each term's
    label and kind, as the model sees them; ``mentions`` / ``unresolved``: the linked and unlinked mentions (none for a
    retrieval); ``retrieval``: how the terms were retrieved (query, limits, ranks), for a retrieval only."""

    constraint_id: str
    source: Literal["grounding_input", "requirement_retrieval"]
    target: Optional[Dict[str, Any]]
    target_candidates: List[str]
    terms: List[str]
    ontology_iris: List[str]
    term_details: List[Dict[str, Any]]
    mentions: List[Dict[str, Any]]
    unresolved: List[Dict[str, Any]]
    retrieval: Optional[Dict[str, Any]]


class ConstraintStrategy(TypedDict):
    """The implementation strategy an LLM planner chose for one constraint without a Semantic IR
    (``without_semantic_ir``): CORE or SPARQL, and why. A choice of implementation language only, never a meaning:
    no condition, path, count or value is recorded here."""

    constraint_id: str
    status: Literal["PLANNED", "FAILED"]
    implementation: Optional[Literal["CORE", "SPARQL"]]
    rationale: Optional[str]
    reason_code: Optional[str]
    trace: Optional[Dict[str, Any]]


class IrFreeGenerationResult(TypedDict):
    """The IR-free generator's decision for one constraint: GENERATED (an artifact that passed its preflight, of mode
    GENERATED_WITHOUT_IR, aimed at an authorized target) or FAILED (``reason_code``, ``detail``). ``target``: the
    artifact's TargetSpec {kind, iri} (the authority's, or the authorized class the model chose) and ``target_origin``
    where it comes from (the authority's origin, or RETRIEVED_CANDIDATE); ``strategy``: the
    planner's implementation when one was planned; ``interpretation``: the model's claim about what it implemented
    (the direct synthesizer's interpretation schema), which the critic checks as a claim; ``used_iris``: the domain
    IRIs the artifact names."""

    constraint_id: str
    status: Literal["GENERATED", "FAILED"]
    artifact: Optional[ConstraintArtifact]
    implementation: Optional[Literal["CORE", "SPARQL"]]
    strategy: Optional[Literal["CORE", "SPARQL"]]
    target: Optional[TargetSpec]
    target_origin: Optional[str]
    interpretation: Optional[Dict[str, Any]]
    used_iris: List[str]
    supporting_fact_ids: List[str]
    reason_code: Optional[str]
    detail: Optional[str]
    trace: Optional[Dict[str, Any]]


class DirectSparqlSynthesisError(TypedDict):
    """An operational failure of the direct synthesizer — never a FAILED result."""

    type: Literal["missing_input", "inconsistent_state", "backend", "internal_synthesizer_error"]
    message: str
    constraint_id: Optional[str]


# --- validation: is an artifact a faithful implementation of its constraint ---

# The Constraint Validator's five layers, and the categories a check list may hold — those layers plus the
# SHACL-for-SHACL profile checks (a separate, later mechanism). One vocabulary: ``text2shacl.shacl.validation``.
ValidationLayer = Literal["RDF_STRUCTURE", "SHACL_META", "PLAN_CONSISTENCY", "IRI_SAFETY", "PROVENANCE"]
ValidationCategory = Literal["RDF_STRUCTURE", "SHACL_META", "PLAN_CONSISTENCY", "IRI_SAFETY", "PROVENANCE",
                             "SHACL_PROFILE"]
VALIDATION_LAYERS = get_args(ValidationLayer)
VALIDATION_CATEGORIES = get_args(ValidationCategory)


class ValidationCheck(TypedDict):
    """One check a layer (or the profile validation) ran on an artifact, and its outcome."""

    layer: ValidationCategory
    code: str
    # NOT_APPLICABLE: the check does not apply to this artifact (e.g. exact
    # regeneration of a synthesized artifact).
    status: Literal["PASS", "WARNING", "FAIL", "NOT_APPLICABLE"]
    detail: str


class ValidationIssue(TypedDict):
    """A WARNING or FAIL check, as a finding a later agent can route on."""

    layer: ValidationCategory
    code: str
    severity: Literal["ERROR", "WARNING"]
    # Who should look at it: IMPLEMENTATION_BUG (a compiler produced it, so
    # retrying is useless), SYNTHESIS_ERROR (a model produced it),
    # SEMANTIC_MISMATCH (it does not implement its decided meaning: a direct
    # artifact's decided terms; historically also the former witness validator's
    # behaviour mismatches), SAFETY_VIOLATION (forbidden SPARQL or IRIs outside
    # the constraint), PROVENANCE_ERROR (its shapes do not lead back to the IR).
    # None: a warning with nothing to route.
    category: Optional[Literal["IMPLEMENTATION_BUG", "SYNTHESIS_ERROR", "SEMANTIC_MISMATCH", "SAFETY_VIOLATION",
                               "PROVENANCE_ERROR"]]
    # The IR node concerned, and the shape, when known.
    expression_path: Optional[str]
    shape_iri: Optional[str]
    detail: str


class ConstraintValidationResult(TypedDict):
    """The verdict on one constraint's artifact.

    An INVALID artifact is a result, not an operational error. ``assurance``
    is separate from ``status``: COMPILED_FROM_IR when the
    artifact is the deterministic compilation of the grounded IR (COMPILED_CORE
    or COMPILED_SPARQL) and passed every layer, exact regeneration included —
    no behavioural claim: the compilers' agreement with the IR semantics is
    tested offline; STRUCTURALLY_VERIFIED for any other valid artifact.
    revoked historical assurance (the retired former witness validator: the artifact
    behaved as the IR on witness graphs) is no longer emitted;
    records written before keep it and are read as such.
    """

    constraint_id: str
    status: Literal["VALID", "VALID_WITH_WARNINGS", "INVALID", "NOT_APPLICABLE"]
    assurance: Optional[Literal["COMPILED_FROM_IR", "STRUCTURALLY_VERIFIED"]]
    # None for NOT_APPLICABLE (no artifact).
    implementation: Optional[ImplementationKind]
    generation_mode: Optional[AnyGenerationMode]
    # Why NOT_APPLICABLE: "upstream_skipped"; "synthesis_failed" /
    # "synthesis_retrieve_more_context" (or "direct_synthesis_failed" /
    # "direct_synthesis_retrieve_more_context") when synthesis produced no
    # artifact; None otherwise.
    reason: Optional[str]
    checks: List[ValidationCheck]
    issues: List[ValidationIssue]
    # Historical (records from before former witness validator retirement only): how many cases were run against the artifact.
    semantic_case_count: NotRequired[int]
    # Which artifact this verdict is about: the SHA-256 of its query (SHACL-SPARQL
    # artifacts; None for Core ones and NOT_APPLICABLE). A later stage checks it
    # against the artifact in force before trusting the verdict.
    artifact_query_sha256: Optional[str]
    # The exact artifact this verdict is about (``artifact_lineage.artifact_digest``, for every generation
    # mode, Core included); an approval resting on this record is bound to it (None: NOT_APPLICABLE).
    artifact_digest: Optional[str]


# --- critique: an independent semantic review of a direct synthesis ----------

# The critic compares the decided meaning with what the implementation claims
# and does: target, paths (properties, entities), values, direction,
# quantification and counts, existence, vacuity, equality, negation, logical
# scope, no added condition, and the whole condition covered.
CriticAxis = Literal["TARGET", "PATHS", "VALUES", "DIRECTION", "QUANTIFICATION", "EXISTENCE", "VACUITY", "EQUALITY",
                     "NEGATION", "LOGICAL_SCOPE", "ADDED_CONDITIONS", "CONDITION_COVERAGE"]
CRITIC_AXES = get_args(CriticAxis)
CaseRole = Literal["ABSENCE", "SATISFYING", "VIOLATING", "DISCRIMINATING", "BOUNDARY", "MIXED", "OTHER"]
CASE_ROLES = get_args(CaseRole)


class CriticLiteral(TypedDict):
    lexical_form: str
    # At most one of the two: a controlled datatype IRI, or a language tag.
    datatype_iri: Optional[str]
    language: Optional[str]


class CriticObject(TypedDict, total=False):
    """Exactly one of: a local node, an authorized IRI, a literal."""

    node: str
    iri: str
    literal: CriticLiteral


class CriticTriple(TypedDict):
    # A local node name ("focus", "a1", ...): code maps it into its own namespace.
    subject: str
    predicate_iri: str
    object: CriticObject


class CriticCitations(TypedDict):
    # Substrings of the constraint text, and context fact ids: both checked by code.
    requirement_quotes: List[str]
    fact_ids: List[str]


class CriticBehavioralCase(TypedDict):
    """A data situation around one instance of the target ("focus"; code adds its
    rdf:type), and whether the requirement says it conforms. Written by the
    critic's case phase without seeing the query or the interpretation."""

    case_id: str
    description: str
    expected: Literal["SHOULD_CONFORM", "SHOULD_VIOLATE"]
    roles: List[CaseRole]
    triples: List[CriticTriple]
    axes: List[CriticAxis]
    citations: CriticCitations


class CriticCaseResult(TypedDict):
    """One case, materialized by code and run through pySHACL against the real artifact."""

    case_id: str
    description: str
    expected: Literal["SHOULD_CONFORM", "SHOULD_VIOLATE"]
    # None when the case could not be materialized or run.
    actual: Optional[Literal["CONFORMS", "VIOLATES"]]
    passed: Optional[bool]
    materialized: bool
    # Why not materialized (e.g. an ill-typed literal) or not run; None otherwise.
    problem: Optional[str]
    roles: List[CaseRole]
    axes: List[CriticAxis]
    # The data graph, as N-Triples lines in a fixed order: a regression case for a corrector.
    data_triples: List[str]


class CriticAxisReview(TypedDict):
    axis: CriticAxis
    verdict: Literal["MATCH", "MISMATCH", "UNCLEAR", "NOT_APPLICABLE"]
    # Optional evidence the reviewer gave; when given, verified (an exact phrase, an existing fact).
    requirement_quotes: List[str]
    fact_ids: List[str]
    # Required for MISMATCH (what differs), UNCLEAR and NOT_APPLICABLE (why).
    detail: Optional[str]
    # What the review rests on, recorded by code: always DECIDED_MEANING (the authoritative reference, in the
    # payload), plus REQUIREMENT_QUOTES / ONTOLOGY_FACTS when the reviewer cited them.
    evidence: List[str]


class CoverageRepairTrace(TypedDict):
    # The valid cases of a reply that missed only boundary obligations (kept as they were), and the cases the one
    # repair added to them.
    kept_case_ids: List[str]
    added_case_ids: List[str]


class _CriticPhaseTraceFields(TypedDict):
    model: str
    prompt_sha256: str
    input_sha256: str
    attempt_count: int
    preflight_codes: List[str]


class CriticPhaseTrace(_CriticPhaseTraceFields, total=False):
    # Only when the case phase's repair added cases to kept ones.
    coverage_repair: CoverageRepairTrace


class ConstraintCritiqueTrace(TypedDict):
    # None for a phase that did not run.
    case_phase: Optional[CriticPhaseTrace]
    review_phase: Optional[CriticPhaseTrace]
    case_ids: List[str]
    # The roles the materialized cases cover.
    coverage_roles: List[CaseRole]
    axis_verdicts: Dict[str, str]
    # executed / passed / failed / unmaterializable
    execution_summary: Dict[str, int]
    # Set when the frozen cases and reviews were re-run, without a model, on a
    # corrected artifact: that artifact's query SHA-256. None otherwise.
    reevaluated_query_sha256: Optional[str]
    # Why the critic ran and on what — route, the deterministic validation's status and assurance, the
    # reviewed artifact's query SHA-256, the semantic authority (ADMITTED_DIRECT_CONTRACT), the admitted feature and
    # the prompt versions (``constraint_critic.review_scope``).
    review_scope: Dict[str, Any]


CritiqueCategory = Literal["SEMANTIC_MISMATCH", "IMPLEMENTATION_DEFECT", "INSUFFICIENT_EVIDENCE",
                           "INSUFFICIENT_BEHAVIORAL_COVERAGE", "CRITIC_OUTPUT_INVALID"]


class ConstraintCritiqueResult(TypedDict):
    """The critic's verdict on one constraint, decided by code.

    APPROVED: the artifact passed an independent semantic review (by axes, of
    the synthesizer's interpretation against the requirement and the evidence)
    and discriminating behavioural cases written without seeing the query —
    not a proof of equivalence over every RDF graph. REJECTED carries a
    category; RETRIEVE_MORE_CONTEXT a request; NOT_APPLICABLE a reason (no
    critique needed, or no validated artifact to critique).
    """

    constraint_id: str
    status: Literal["APPROVED", "REJECTED", "RETRIEVE_MORE_CONTEXT", "NOT_APPLICABLE"]
    category: Optional[CritiqueCategory]
    # NOT_APPLICABLE: ir_semantically_verified, artifact_not_validated,
    # no_artifact, ir_route_not_semantically_verified. REJECTED: the deciding
    # reason (a model FAILED reason, mismatching_axes, failing_cases, ...).
    reason_code: Optional[str]
    detail: Optional[str]
    # The authoritative target reviewed: {kind, iri, origin}.
    target: Optional[Dict[str, str]]
    cases: List[CriticBehavioralCase]
    case_results: List[CriticCaseResult]
    axis_reviews: List[CriticAxisReview]
    retrieval_request: Optional[ContextRetrievalRequest]
    trace: Optional[ConstraintCritiqueTrace]


class ConstraintCriticError(TypedDict):
    """An operational failure of the critic — never a REJECTED critique."""

    type: Literal["missing_input", "inconsistent_state", "backend", "internal_critic_error"]
    message: str
    constraint_id: Optional[str]


# --- correction: one repair of a synthesized query's implementation -----------

# WITHOUT_IR: the IR-free route of the ablation workflows (``text2shacl.generation.ir_free``) only.
CorrectionRoute = Literal["FROM_REQUIREMENT", "WITHOUT_IR"]


class CorrectionTrace(TypedDict):
    model: str
    prompt_sha256: str
    input_sha256: str
    attempt_count: int
    preflight_codes: List[str]
    # The lineage: the query corrected, and the one that replaced it (None if none did).
    correction_of_query_sha256: str
    corrected_query_sha256: Optional[str]
    # Every query of the chain, by hash: the generated artifact's first, then
    # each correction's in turn; the last is the artifact in force.
    lineage: List[str]
    # What the correction says it addressed: validator issue codes (or the
    # critique's reason) and regression case ids, all checked to exist.
    addressed_issue_codes: List[str]
    addressed_case_ids: List[str]
    # The decided meaning the correction received (and had to keep), by hash,
    # and what motivated it: the validation's status and failed checks, and for
    # FROM_REQUIREMENT the critique's category (IMPLEMENTATION_DEFECT or
    # SEMANTIC_MISMATCH).
    decided_meaning_sha256: str
    motivated_by: Dict[str, Any]


class _ConstraintCorrectionResultBase(TypedDict):
    """The corrector's outcome for one constraint.

    CORRECTED: ``artifact`` is a new artifact — same constraint, root, target,
    implementation and generation_mode; only its query differs (and, after a
    SEMANTIC_MISMATCH, the interpretation it declares). The original
    artifact is left untouched; ``trace`` records the lineage. A constraint
    may be corrected again (the orchestrator's recovery budget decides): each
    correction repairs the artifact in force, the latest corrected one.
    FAILED: the model answered FAILED, or no reply passed the preflight.
    NOT_APPLICABLE: ``reason_code`` says why no correction was attempted.
    FAILED and NOT_APPLICABLE carry an earlier correction in force forward
    (its artifact, IRIs, facts, interpretation and lineage).
    A correction never carries or changes a meaning: the decided meaning stays
    the grounding's.
    """

    constraint_id: str
    status: Literal["CORRECTED", "FAILED", "NOT_APPLICABLE"]
    route: Optional[CorrectionRoute]
    # The corrected artifact in force for the constraint, or None.
    artifact: Optional[ConstraintArtifact]
    reason_code: Optional[str]
    detail: Optional[str]
    change_summary: Optional[str]
    used_iris: List[str]
    supporting_fact_ids: List[str]
    assumptions: List[str]
    trace: Optional[CorrectionTrace]


class ConstraintCorrectionResult(_ConstraintCorrectionResultBase, total=False):
    # Only a FROM_REQUIREMENT repair of a SEMANTIC_MISMATCH: the interpretation
    # the corrected query claims, reviewed again by the critic against the same
    # decided meaning.
    interpretation: "DirectSemanticInterpretation"


class ConstraintCorrectionError(TypedDict):
    """An operational failure of the corrector — never a FAILED correction."""

    type: Literal["missing_input", "inconsistent_state", "duplicate_correction", "backend",
                  "internal_corrector_error"]
    message: str
    constraint_id: Optional[str]


# --- integration: the approved artifacts as one document ----------------------

# Integration is complete-only: the reference is every AtomicConstraint the
# decomposer produced. COMPLETE: each one has an approved artifact, and the
# document holds them all. INCOMPLETE: at least one has none — nothing is
# emitted (the approved artifacts stay in the report, for diagnosis only).
IntegrationStatus = Literal["COMPLETE", "INCOMPLETE"]


# --- execution failures: a constraint the orchestrator stopped ------------------

# Where a constraint stopped for a reason no agent result records, and why:
# OPERATIONAL (its model call failed, or its reply stayed unusable after the
# agent's own retry), CONTEXT_ROUNDS_EXHAUSTED (it still asked for context when
# its stage had no expansion round left) or CONTEXT_REQUEST_REPEATED (it asked
# again for a retrieval already done). Written by the orchestrator, never by an
# agent; a semantic FAILED stays in the agent's own result.
ExecutionStage = Literal["LINKING", "TARGET_SELECTION", "GROUNDING", "PLANNING", "GENERATION",
                         "DIRECT_SYNTHESIS", "CRITIC", "CORRECTION"]
ExecutionFailureKind = Literal["OPERATIONAL", "CONTEXT_ROUNDS_EXHAUSTED", "CONTEXT_REQUEST_REPEATED"]


class ConstraintExecutionFailure(TypedDict):
    constraint_id: str
    stage: ExecutionStage
    kind: ExecutionFailureKind
    # <stage>_backend_failure | _runner_failure | _output_invalid | _no_target | _unauthorized_term |
    # _context_exhausted | _context_repeated | _core_lowering_unavailable | _structured_lowering_unavailable, with
    # stage linking, target_selection, grounding, planning, generation, synthesis, direct_synthesis, critic or
    # corrector.
    reason_code: str
    error_type: Optional[str]
    detail: Optional[str]
    # Only when error_type is budget_exhausted: which budget stopped it.
    budget: NotRequired[BudgetCause]
    # Only for a PLANNING stop of a valid meaning (core_lowering_unavailable /
    # structured_lowering_unavailable): the route it was planned for and why it stopped there. A compiler capability
    # gap is the constraint's final diagnosis: never rerouted to the direct synthesizer, never drafted (R3/R4).
    # A run-stopping failure of a planned structured route's implementer (SystemRunError.constraint_failure):
    # the plan's route (``plan_route``).
    route: NotRequired[PlanningRoute]
    # That same record: the generation mode the failing implementer attempted (COMPILED_CORE,
    # COMPILED_SPARQL).
    generation_mode: NotRequired[str]


class ConstraintLineage(TypedDict):
    corrected: bool
    # SHA-256 of the generated artifact's query, and of the correction in force (SPARQL only).
    original_query_sha256: Optional[str]
    corrected_query_sha256: Optional[str]
    # How many corrections lead from the generated query to the one in force.
    correction_count: int


class ConstraintIntegrationEntry(TypedDict):
    """One AtomicConstraint in the document: whether it is in, and why (not)."""

    constraint_id: str
    # INCLUDED; APPROVED_NOT_EMITTED (approved, but the document is incomplete:
    # nothing is emitted); NOT_APPROVED (an artifact, not approved); FAILED (an
    # explicit failure, no artifact); NO_ARTIFACT (no artifact and no terminal
    # outcome: not grounded, pending or not reached).
    status: Literal["INCLUDED", "APPROVED_NOT_EMITTED", "NOT_APPROVED", "NO_ARTIFACT", "FAILED"]
    approved: bool
    included: bool
    attempted: bool
    generation_mode: Optional[AnyGenerationMode]
    implementation: Optional[ImplementationKind]
    corrected: bool
    validation_status: Optional[str]
    assurance: Optional[str]
    critique_status: Optional[str]
    # The critique's category when it rejected the artifact.
    failure_category: Optional[str]
    # The most downstream reason a non-included constraint has (None if included);
    # an execution failure's reason comes first.
    reason_code: Optional[str]
    execution_failure: Optional[ConstraintExecutionFailure]
    root_shape_iri: Optional[str]
    target: Optional[TargetSpec]
    lineage: ConstraintLineage
    # Why the artifact in force is the constraint's selected artifact (approved_compiled_core,
    # approved_corrected_direct, ...; None when not approved) and its identity (the graph digest; None: no artifact).
    selection_reason: Optional[str]
    artifact_digest: Optional[str]
    # The admitted Direct feature of a SYNTHESIZED_FROM_REQUIREMENT artifact (None for any other route).
    admitted_direct_feature: NotRequired[Optional[str]]


class IntegrationAssembly(TypedDict):
    """The manifest of the union: how many selected artifacts it holds, their triples before and the
    document's after, the identical vocabulary triples kept once (``shared_triples`` = before - after; shape content
    is never shared), and the blank nodes standardized apart."""

    emitted: bool
    selected_artifacts: int
    triples_before: int
    triples_after: int
    shared_triples: int
    blank_nodes_remapped: int


class IntegrationReport(TypedDict):
    """Plain JSON: counts, coverage (fractions of all AtomicConstraints), per
    generation mode counts, the constraint -> shape / target maps and one entry
    per constraint, in constraint order. ``expected_constraint_ids``: every
    AtomicConstraint, the reference; ``approved_constraint_ids``: those with an
    approved artifact; ``missing_constraint_ids``: the difference, which makes
    the document incomplete."""

    total_constraints: int
    attempted_constraints: int
    generated_artifacts: int
    validated_artifacts: int
    approved_constraints: int
    integrated_constraints: int
    corrected_constraints: int
    corrections_approved: int
    corrections_not_approved: int
    coverage: Dict[str, float]
    by_generation_mode: Dict[str, Dict[str, int]]
    document_complete: bool
    expected_constraint_ids: List[str]
    approved_constraint_ids: List[str]
    missing_constraint_ids: List[str]
    approved_but_not_emitted_ids: List[str]
    shape_iris: Dict[str, str]
    targets: Dict[str, TargetSpec]
    assembly: IntegrationAssembly
    entries: List[ConstraintIntegrationEntry]


class IntegrationResult(TypedDict):
    status: IntegrationStatus
    # COMPLETE: the approved artifacts' union, blank nodes kept apart per artifact. No
    # prefixes: namespace bindings are the serializer's business.
    graph: Graph
    # (empty when INCOMPLETE). rdflib's canonical digest of ``graph`` (all zeros when empty).
    graph_digest: str
    document_complete: bool
    report: IntegrationReport


class IntegrationError(TypedDict):
    """A state the integrator cannot assemble — never an incomplete document."""

    # coverage_mismatch: a COMPLETE graph that does not hold every constraint's root. Artifact selection:
    # artifact_constraint_mismatch (an artifact of another constraint), invalid_artifact_graph (no graph, or a
    # selected one without its root shape), artifact_identity_mismatch (a validation about this artifact by mode and
    # lineage, bound to another graph), assembly_not_lossless (shape content shared by two artifacts).
    type: Literal["missing_input", "duplicate_constraint_id", "duplicate_artifact", "shape_iri_collision",
                  "validation_artifact_mismatch", "critique_artifact_mismatch", "inconsistent_correction_lineage",
                  "coverage_mismatch", "artifact_constraint_mismatch", "invalid_artifact_graph",
                  "artifact_identity_mismatch", "assembly_not_lossless", "internal_integration_error"]
    message: str
    constraint_id: Optional[str]


# --- serialization: the document as Turtle bytes --------------------------------

# SERIALIZED: Turtle bytes for a COMPLETE integration. NOT_APPLICABLE:
# INCOMPLETE, so there is no document — a result, not an error.
SerializationStatus = Literal["SERIALIZED", "NOT_APPLICABLE"]


class SerializationPreferences(TypedDict, total=False):
    # Prefixes the domain ontology declares (prefix -> namespace), bound only
    # when the document uses the namespace. The shape namespace and prefix come
    # from the request's generation options; the well-known ones from the registry.
    domain_prefixes: Dict[str, str]


class SerializationResult(TypedDict):
    status: SerializationStatus
    # UTF-8 Turtle, no BOM, LF line ends; None when NOT_APPLICABLE.
    turtle_bytes: Optional[bytes]
    # Representation identity: SHA-256 of ``turtle_bytes`` (lowercase hex).
    byte_sha256: Optional[str]
    # Semantic identity, carried from the IntegrationResult (never recomputed here).
    graph_digest: str
    # Same graph + same prefix map + same rdflib version -> same bytes.
    rdflib_version: str
    # The prefixes the bytes declare (prefix -> namespace); empty when NOT_APPLICABLE.
    prefix_map: Dict[str, str]
    integration_status: IntegrationStatus
    document_complete: bool
    # Why there are no bytes: integration_incomplete.
    reason: Optional[str]


class SerializationError(TypedDict):
    """A configuration or state the serializer cannot honour — never an INCOMPLETE integration."""

    # missing_input: no integration result or no shape namespace.
    # invalid_prefix_configuration: a malformed prefix or namespace, a reserved
    # prefix (rdf, rdfs, xsd, sh) bound elsewhere, or a namespace the document's
    # predicates use and no prefix covers (rdflib would invent ``ns1``).
    # prefix_collision: one prefix for two namespaces, or two prefixes for one.
    # invalid_shape_prefix: not a Turtle PN_PREFIX, empty or reserved.
    # shape_namespace_mismatch: an integrated root outside the shape namespace.
    type: Literal["missing_input", "invalid_prefix_configuration", "prefix_collision", "invalid_shape_prefix",
                  "shape_namespace_mismatch", "serialization_failure", "internal_serializer_error"]
    message: str


# --- final document validation: the emitted bytes, checked --------------------------

# NOT_APPLICABLE: no document (INCOMPLETE). Only a complete document is ever
# serialized, so only a complete document is ever validated.
FinalDocumentValidationStatus = Literal["VALID", "VALID_WITH_WARNINGS", "INVALID", "NOT_APPLICABLE"]
FinalDocumentLayer = Literal["SERIALIZATION_INTEGRITY", "RDF_ROUNDTRIP", "DOCUMENT_DIGEST", "GLOBAL_SHACL_META",
                             "GLOBAL_SPARQL", "SHAPE_OWNERSHIP", "ROOT_TARGET_CONSISTENCY"]


class FinalDocumentCheck(TypedDict):
    layer: FinalDocumentLayer
    code: str
    status: Literal["PASS", "WARNING", "FAIL", "NOT_APPLICABLE"]
    detail: str


class FinalDocumentIssue(TypedDict):
    layer: FinalDocumentLayer
    code: str
    severity: Literal["ERROR", "WARNING"]
    # The constraint (and shape) the problem is attributable to, when it is.
    constraint_id: Optional[str]
    shape_iri: Optional[str]
    detail: str


class FinalDocumentValidationResult(TypedDict):
    status: FinalDocumentValidationStatus
    checks: List[FinalDocumentCheck]
    issues: List[FinalDocumentIssue]
    graph_digest: str
    byte_sha256: Optional[str]
    document_complete: bool
    integration_status: IntegrationStatus
    # Why it is NOT_APPLICABLE (the serialization's reason), else None.
    reason: Optional[str]


class FinalDocumentValidationError(TypedDict):
    """Inputs the final validator cannot read — never an invalid document."""

    # missing_input: no serialization or integration result. inconsistent_state:
    # the serialization does not belong to the integration result (status,
    # digest, completeness) or the report contradicts itself.
    type: Literal["missing_input", "inconsistent_state", "internal_final_validator_error"]
    message: str


class ConstraintValidationError(TypedDict):
    """An operational failure of the validator — never an invalid artifact."""

    # missing_input: no plans or groundings. inconsistent_state: a PLANNED
    # constraint without its artifact or grounding, or an artifact without a
    # plan. duplicate_artifact: two artifacts for one constraint.
    # internal_validator_error: the validator itself failed.
    type: Literal["missing_input", "inconsistent_state", "duplicate_artifact", "internal_validator_error"]
    message: str
    constraint_id: Optional[str]


class ImplementationFallback(TypedDict):
    """A GROUNDED constraint an earlier orchestrator moved to the direct
    synthesizer: its planned route (``from_generation_mode`` /
    ``from_selection``) ended without an approved artifact (``reason_code``).
    no longer produced — a GROUNDED meaning is decided as structured IR
    and a failure of its route stays that route's failure; the type is kept so
    that earlier runs' records stay readable."""

    constraint_id: str
    # The planned route's selection (always one — only a route that ran and produced no approved
    # artifact falls back; a planning or generation stop never does).
    from_selection: str
    from_generation_mode: Optional[str]
    reason_code: str


class WorkflowState(AgentState, total=False):
    """State shared by the ontology-grounded system's agents for one requirement.

    No model clients or embedding indexes here: each agent owns the model
    and the rankers it calls.
    """

    # Written by the orchestrator once per request, before any agent runs: the request's
    # one guidance record (``text2shacl.shacl.generation_guidance``):
    # - status DEFAULT or RESOLVED, whether the user gave guidance, the user's original text, the complete effective
    #   English text, sources and resolution;
    # - its distribution to planning, generation and composition.
    # Read by the Planner (planning), the LLM generators, the Critic's review and the Corrector (generation), and the
    # Document Composer (composition). It is never rewritten.
    generation_guidance: Dict[str, Any]
    # Written by RequirementDecomposer: the requirement's constraints in the
    # order they appear in it; empty when the decomposition failed. The
    # authoritative list: a valid document implements every one of them.
    constraints: List[AtomicConstraint]
    excluded_statements: List[dict]
    unresolved_candidates: List[dict]
    # Written by an earlier orchestrator: the GROUNDED constraints moved to the
    # direct synthesizer after their planned route failed. Always empty
    # (no route fallback); kept so that earlier runs' records stay readable.
    implementation_fallbacks: List[ImplementationFallback]
    # Set by the orchestrator in one constraint's view only: its context budget
    # for the stage is spent, so the agent must decide without asking for more.
    final_context_attempt: bool
    # Written by RequirementDecomposer only when it failed.
    decomposition_error: Optional[DecompositionError]

    # Written by OntologyLinker: one result per constraint, in constraint order — the current snapshot of its
    # mentions, decisions, links and evidence, spans over the constraint's ``text``. Read by the Target Selector,
    # Initial Context and the ground phase.
    ontology_linking_results: List[ConstraintLinkingResult]
    # Written by OntologyLinker when it failed on a constraint: one per constraint, in constraint order. A
    # constraint's latest attempt is a result XOR an error, never both; the failure stops the constraint (a
    # LINKING ConstraintExecutionFailure).
    ontology_linking_errors: List[OntologyLinkingError]
    # Written by OntologyLinker, once per requirement (the node skips a requirement whose record holds its mentions):
    # the requirement-level mentions (``R.M<k>``: the inherited scope) and their one active decision each, keyed by
    # ``requirement_ref`` — owned by the requirement, never copied into a constraint's record. Read through
    # ``ontology_linking_result.scope_links`` (only by the constraints that inherit the scope): the Target Selector's
    # input. Not a per-constraint record: no constraint's invalidation drops it. ``requirement_linking_errors``: why a
    # requirement's mentions were not decided (one per requirement; stops nothing).
    requirement_linking_results: List[RequirementLinkingResult]
    requirement_linking_errors: List[RequirementLinkingError]
    # Written by OntologyTargetSelector: per constraint, in constraint order, the target selected among the linked
    # and configured terms — or none, with its reason, which is a selection, never an error — or why the selection
    # failed. A constraint's latest attempt is a selection XOR an error; neither when its Linker failed. The one
    # source of the focus; a failure stops the constraint (a TARGET_SELECTION ConstraintExecutionFailure).
    ontology_target_selections: List[ConstraintTargetSelection]
    ontology_target_selection_errors: List[OntologyTargetSelectionError]
    # Written by the ground phase (single writer): per constraint, in constraint order, the
    # ConstraintGroundingInput its latest grounding attempt was given — built from the current linking result,
    # target selection and configured terms right before the call, and kept even when that grounding failed
    # (the input of THE attempt, never an earlier one). The source of the post-grounding consumers' authority
    # (``constraint_authority``): target, authorized terms, configured provenance.
    constraint_grounding_inputs: List[ConstraintGroundingInput]

    # The run's ontology resources, written by no agent: installed in the run's
    # initial state from its preparation — the request's ontology, parsed once
    # (the shared parse's private copy, ``text2shacl.ontology.shared_ontology_graph``)
    # — and its class/property catalog (``text2shacl.ontology.ontology_entities``).
    # Read by Ontology Context, the grounder, the direct synthesizer and the
    # context expansions.
    ontology_graph: Graph
    ontology_terms: List[Dict[str, Any]]

    # Written by OntologyContext: one context per constraint, in constraint
    # order (retrieved around its linked and configured terms).
    ontology_contexts: List[OntologyContext]
    # Written by OntologyContext only when it failed.
    ontology_context_error: Optional[OntologyContextError]

    # Written by SemanticGrounder: one grounding per constraint, in constraint
    # order; empty when grounding failed.
    semantic_groundings: List[SemanticGrounding]
    # Written by SemanticGrounder only when it failed.
    semantic_grounding_error: Optional[SemanticGroundingError]

    # Written by ConstraintPlanner: one result per semantic grounding, in order;
    # empty when planning failed.
    constraint_plans: List[PlanningResult]
    # Written by ConstraintPlanner only when it failed.
    constraint_planning_error: Optional[ConstraintPlanningError]

    # Written by CoreGenerator: one artifact per CORE plan, in plan order;
    # empty when generation failed. (The SPARQL generator will write its own.)
    core_artifacts: List[ConstraintArtifact]
    # Written by CoreGenerator only when it failed.
    core_generation_error: Optional[ArtifactGenerationError]
    # Written by SparqlGenerator: one artifact per SPARQL plan, in plan order;
    # empty when generation failed.
    sparql_artifacts: List[ConstraintArtifact]
    # Written by SparqlGenerator only when it failed.
    sparql_generation_error: Optional[ArtifactGenerationError]
    # Written by DirectSparqlSynthesizer: one result per constraint routed to it
    # (DIRECT_SYNTHESIS_REQUIRED only), in constraint order; empty when it failed
    # operationally.
    direct_sparql_synthesis_results: List[DirectSparqlSynthesisResult]
    # Written by DirectSparqlSynthesizer only when it failed operationally.
    direct_sparql_synthesis_error: Optional[DirectSparqlSynthesisError]

    # The ablation workflows without a Semantic IR only (``text2shacl.generation.ir_free``): each constraint's
    # authority, decided by code; the LLM planner's implementation strategy (``without_semantic_ir``); the IR-free
    # generator's results; and the operational error of each, when one stopped.
    ir_free_authorities: List[IrFreeAuthority]
    ir_free_authority_error: Optional[Dict[str, Any]]
    constraint_strategies: List[ConstraintStrategy]
    constraint_strategy_error: Optional[Dict[str, Any]]
    ir_free_generation_results: List[IrFreeGenerationResult]
    ir_free_generation_error: Optional[Dict[str, Any]]

    # Written by ConstraintValidator: one result per planning result, in plan
    # order; empty when validation failed.
    constraint_validations: List[ConstraintValidationResult]
    # Written by ConstraintValidator only when it failed.
    constraint_validation_error: Optional[ConstraintValidationError]

    # Written by ConstraintCritic: one critique per validation result, in the
    # same (constraint) order; empty when it failed operationally.
    constraint_critiques: List[ConstraintCritiqueResult]
    # Written by ConstraintCritic only when it failed operationally.
    constraint_critic_error: Optional[ConstraintCriticError]

    # Written by Corrector: one result per validation result, in the same
    # (constraint) order; empty when it failed operationally.
    constraint_corrections: List[ConstraintCorrectionResult]
    # Written by Corrector only when it failed operationally.
    constraint_correction_error: Optional[ConstraintCorrectionError]

    # Written by the orchestrator (not an agent): the constraints it stopped, in
    # constraint order, at most one each. Read by the Integrator.
    constraint_execution_failures: List[ConstraintExecutionFailure]

    # Written by Integrator: the document and its report.
    integration_result: Optional[IntegrationResult]
    # Written by Integrator only when it failed operationally.
    integration_error: Optional[IntegrationError]

    # Written by Serializer: the document's Turtle bytes, or why there are none.
    serialization_result: Optional[SerializationResult]
    # Written by Serializer only when it failed operationally.
    serialization_error: Optional[SerializationError]

    # Written by FinalDocumentValidator: the verdict on the serialized bytes.
    final_document_validation: Optional[FinalDocumentValidationResult]
    # Written by FinalDocumentValidator only when it failed operationally.
    final_document_validation_error: Optional[FinalDocumentValidationError]
