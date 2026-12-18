"""Ontology Context as an on-demand service: request/response envelopes and result types — contracts only.

The Ontology Linker asks these requests (``text2shacl.understanding.context.service``
executes them); Initial Context and its expansions keep their own records
(``state.ContextRetrievalRequest`` / ``OntologyContext``) and the retrieval
profiles of ``context_profiles.yaml``. The operations an agent may request, and
their parameters, are declared once in
``resources/registries/ontology_context_operations.yaml`` and validated
by ``text2shacl.understanding.context.registry``; the result types the YAML names are the
TypedDicts below (``RESULT_TYPES``), never redefined in the YAML.

Two requests: what an agent may write (``AgentContextRequest``: exactly
request_type, purpose, parameters) and what the runtime executes
(``EffectiveContextRequest``), whose identity fields — request id, execution,
constraint, requester, ontology, budget — the runtime injects and a model never
chooses. Retrieval is not authorization: a URI in a result is evidence, usable
in the IR only through the Ontology Linker.

A result carries two independent layers of provenance. Structural provenance is
part of the result and never depends on evidence being recorded: the RDF fact's
``fact_key``, or the ``Declaration`` itself. ``evidence_id`` / ``evidence_ids``
point to Evidence materialized by the run: absent when none is recorded
(``record_evidence: false``), and when present they must name a record of the
response, at any depth (``validate_response``). No evidence is ever made up to
fill them.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Dict, List, Literal, Mapping, Optional, TypedDict, Union, get_args

from text2shacl.understanding.linking.contracts import MENTION_KINDS, MentionKind
from text2shacl.understanding.ontology_contracts import (
    DERIVED_NAME_METHODS,
    AnnotationValue,
    ContractViolation,
    Declaration,
    DerivedNameMethod,
    EntityCard,
    EntityType,
    Evidence,
    OntologyExpression,
    PROPERTY_CHARACTERISTICS,
    PROPERTY_ENTITY_TYPES,
    PropertyCharacteristic,
    RestrictedProperty,
    _choice,
    _count,
    _iri,
    _keys,
    _optional_fact_key,
    _optional_text,
    _text,
    _unique_list,
    fact_key,
    is_language_tag,
    validate_annotation,
    validate_declaration,
    validate_entity_card,
    validate_entity_types,
    validate_evidence,
    validate_evidence_id,
    validate_expression,
    validate_literal,
    validate_restricted_property,
)

# --- requests ------------------------------------------------------------------------------------------

AGENT_REQUEST_FIELDS = ("request_type", "purpose", "parameters")
# What the runtime injects; an agent request carrying any of them is rejected.
RUNTIME_REQUEST_FIELDS = ("request_id", "execution_id", "constraint_id", "requester", "ontology_ref", "budget")


class AgentContextRequest(TypedDict):
    """What an agent (its model) may ask: exactly these three fields. ``purpose`` is diagnostic."""

    request_type: str
    purpose: str
    parameters: Dict[str, Any]


class OntologyRef(TypedDict):
    snapshot_id: str
    filename: str
    format: Optional[str]


class RequestBudget(TypedDict):
    """What one request knows of its budget, as a view: which call it is and how many more could really follow it, under
    the local limit and the execution budget together, the smallest of them (None: nothing limits them). Never more than
    can run. No limit or usage lives here, and the service enforces nothing with it (``text2shacl.runtime.execution_budget``)."""

    call_index: int
    remaining_calls: Optional[int]


# Where an EffectiveContextRequest parameter's value comes from (provenance, not a registry default kind):
# agent    the agent's request chose it — also when the runtime translated it safely (candidate refs -> URIs);
# default  the agent did not give it; the registry's default filled it;
# runtime  the agent could never give it: the runtime injected it from trusted state (e.g. compare_entities'
#          mention, the current mention id). An agent request cannot set or replace a runtime parameter.
ParameterSource = Literal["agent", "default", "runtime"]
PARAMETER_SOURCES = get_args(ParameterSource)


class EffectiveContextRequest(TypedDict):
    """The request the runtime executes. Injected by the runtime: ``request_id``, ``execution_id``,
    ``constraint_id`` (None for a requirement-scope query), ``requester`` (the calling component's
    Agent.name), ``ontology_ref``, ``budget``, ``parameter_sources`` and ``alias_resolution`` (prompt
    aliases such as ``E3`` -> URI). From the agent: ``request_type``, ``purpose`` and ``parameters``
    (validated, defaults applied)."""

    request_id: str
    execution_id: str
    constraint_id: Optional[str]
    requester: str
    ontology_ref: OntologyRef
    budget: RequestBudget
    request_type: str
    purpose: str
    parameters: Dict[str, Any]
    parameter_sources: Dict[str, ParameterSource]
    alias_resolution: Dict[str, str]


def validate_agent_request(value: Any, where: str = "request") -> AgentContextRequest:
    """Exactly request_type, purpose and parameters; a runtime field is named as such in the error."""
    if not isinstance(value, Mapping):
        raise ContractViolation(where, "must be a mapping")
    injected = sorted(set(value) & set(RUNTIME_REQUEST_FIELDS))
    if injected:
        raise ContractViolation(where, f"{', '.join(injected)} are set by the runtime, never by the agent")
    _keys(value, where, AGENT_REQUEST_FIELDS)
    _text(value["request_type"], f"{where}.request_type")
    _text(value["purpose"], f"{where}.purpose")
    if not isinstance(value["parameters"], Mapping):
        raise ContractViolation(f"{where}.parameters", "must be a mapping")
    return value


def validate_effective_request(value: Any, where: str = "effective_request") -> EffectiveContextRequest:
    _keys(value, where, ("request_id", "execution_id", "constraint_id", "requester", "ontology_ref", "budget",
                         "request_type", "purpose", "parameters", "parameter_sources", "alias_resolution"))
    for key in ("request_id", "execution_id", "requester", "request_type", "purpose"):
        _text(value[key], f"{where}.{key}")
    _optional_text(value["constraint_id"], f"{where}.constraint_id")
    ref = _keys(value["ontology_ref"], f"{where}.ontology_ref", ("snapshot_id", "filename", "format"))
    _text(ref["snapshot_id"], f"{where}.ontology_ref.snapshot_id")
    budget = _keys(value["budget"], f"{where}.budget", ("call_index", "remaining_calls"))
    _count(budget["call_index"], f"{where}.budget.call_index", 1)
    if budget["remaining_calls"] is not None:
        _count(budget["remaining_calls"], f"{where}.budget.remaining_calls")
    if not isinstance(value["parameters"], Mapping):
        raise ContractViolation(f"{where}.parameters", "must be a mapping")
    sources = value["parameter_sources"]
    if not isinstance(sources, Mapping) or set(sources) != set(value["parameters"]):
        raise ContractViolation(f"{where}.parameter_sources", "names the source of every parameter, exactly")
    for name, source in sources.items():
        _choice(source, PARAMETER_SOURCES, f"{where}.parameter_sources.{name}")
    aliases = value["alias_resolution"]
    if not isinstance(aliases, Mapping) or not all(isinstance(k, str) and isinstance(v, str)
                                                   for k, v in aliases.items()):
        raise ContractViolation(f"{where}.alias_resolution", "maps prompt aliases to URIs")
    return value


# --- response ------------------------------------------------------------------------------------------

ResponseStatus = Literal["success", "empty", "partial", "error"]
RESPONSE_STATUSES = get_args(ResponseStatus)
# found: the input is what the operation reads. not_found: absent from the ontology (makes a response partial).
# not_applicable: there, but not something the operation reads as an entity — a structural term such as xsd:string
# or owl:Thing, present in the graph and never a catalog entry — or an input the request did not need.
CoverageStatus = Literal["found", "not_found", "not_applicable"]
COVERAGE_STATUSES = get_args(CoverageStatus)


def uri_coverage(*, catalogued: bool, in_graph: bool) -> CoverageStatus:
    """A URI input's coverage: no catalog entry is not "not found" while the graph holds the URI."""
    return "found" if catalogued else "not_applicable" if in_graph else "not_found"


class TruncationRecord(TypedDict):
    """A limit reached: what was left out could have been stated, and a higher limit would show it. A structure no
    contract can state is no truncation, whatever the limit: it is an ``UNSUPPORTED_STRUCTURE`` warning."""

    dimension: str
    limit: int
    omitted: Optional[int]


class InputCoverage(TypedDict):
    """What became of one input: an input URI absent from the ontology is ``not_found`` — a partial
    result and a warning, never by itself an error of the whole request (``CoverageStatus``)."""

    input: str
    status: CoverageStatus


class ResponseMetadata(TypedDict):
    ontology_ref: str
    truncated: bool
    truncation: List[TruncationRecord]
    input_coverage: List[InputCoverage]
    # Fixed per operation, e.g. "asserted triples only; absence is not negation".
    scope_note: str


# The code of a warning that says the result is incomplete for a reason no limit explains: a structure exists that the
# contracts or the operation cannot state or evaluate. It makes a response with results partial, as a truncation does,
# and stays told apart from one: ``item`` names the input, when one is concerned, and the message what was left out.
UNSUPPORTED_STRUCTURE = "unsupported_structure"


class ResponseWarning(TypedDict):
    code: str
    message: str
    item: Optional[str]


class ResponseError(TypedDict):
    code: str
    message: str
    retryable: bool
    parameter: Optional[str]


class ContextResponse(TypedDict):
    """status: ``success`` results and nothing incomplete; ``empty`` executed, nothing found with these
    criteria and this scope — never "does not exist" (an ``UNSUPPORTED_STRUCTURE`` warning or a truncation may
    say why the search itself was incomplete); ``partial`` results, but truncated, with an unresolved input or
    with an unsupported structure; ``error`` not executed (``error`` set, no results). ``results`` items cite
    ``evidence`` by id; the request's parameters are not repeated here."""

    request_id: str
    request_type: str
    status: ResponseStatus
    results: List[Dict[str, Any]]
    evidence: List[Evidence]
    metadata: ResponseMetadata
    warnings: List[ResponseWarning]
    error: Optional[ResponseError]


_CITATION_KEYS = frozenset({"evidence_id", "evidence_ids", "declaration_evidence_ids"})


def _citations(value: Any, where: str):
    # (evidence id, where it is cited) for every citation in ``value``, at any depth.
    if isinstance(value, Mapping):
        for key, item in value.items():
            here = f"{where}.{key}"
            if key not in _CITATION_KEYS:
                yield from _citations(item, here)
            elif isinstance(item, str):
                yield item, here
            elif isinstance(item, list):
                yield from ((cited, here) for cited in item)
            elif item is not None:
                raise ContractViolation(here, "must be an evidence id, a list of them or null")
    elif isinstance(value, list):
        for n, item in enumerate(value):
            yield from _citations(item, f"{where}[{n}]")


def validate_response(value: Any, where: str = "response") -> ContextResponse:
    """The envelope, the status semantics and the results' citations, at any depth: a cited id is a record of
    this response (results' own types are checked by their producers, ``RESULT_VALIDATORS``)."""
    _keys(value, where, ("request_id", "request_type", "status", "results", "evidence", "metadata", "warnings",
                         "error"))
    _text(value["request_id"], f"{where}.request_id")
    _text(value["request_type"], f"{where}.request_type")
    status = _choice(value["status"], RESPONSE_STATUSES, f"{where}.status")
    results = value["results"]
    if not isinstance(results, list):
        raise ContractViolation(f"{where}.results", "must be a list")
    ids = set()
    for n, item in enumerate(_unique_list(value["evidence"], f"{where}.evidence")):
        validate_evidence(item, f"{where}.evidence[{n}]")
        ids.add(item["evidence_id"])
    if len(ids) != len(value["evidence"]):
        raise ContractViolation(f"{where}.evidence", "lists an evidence id twice")
    meta = _keys(value["metadata"], f"{where}.metadata",
                 ("ontology_ref", "truncated", "truncation", "input_coverage", "scope_note"))
    _text(meta["ontology_ref"], f"{where}.metadata.ontology_ref")
    _text(meta["scope_note"], f"{where}.metadata.scope_note")
    for n, cut in enumerate(_unique_list(meta["truncation"], f"{where}.metadata.truncation")):
        _keys(cut, f"{where}.metadata.truncation[{n}]", ("dimension", "limit", "omitted"))
        _text(cut["dimension"], f"{where}.metadata.truncation[{n}].dimension")
        _count(cut["limit"], f"{where}.metadata.truncation[{n}].limit", 1)  # a limit that was reached: no such thing as 0
        if cut["omitted"] is not None:
            _count(cut["omitted"], f"{where}.metadata.truncation[{n}].omitted")
    if meta["truncated"] is not bool(meta["truncation"]):
        raise ContractViolation(f"{where}.metadata.truncated", "is true exactly when truncation lists a limit")
    coverage = _unique_list(meta["input_coverage"], f"{where}.metadata.input_coverage")
    for n, item in enumerate(coverage):
        _keys(item, f"{where}.metadata.input_coverage[{n}]", ("input", "status"))
        _text(item["input"], f"{where}.metadata.input_coverage[{n}].input")
        _choice(item["status"], COVERAGE_STATUSES, f"{where}.metadata.input_coverage[{n}].status")
    for n, warning in enumerate(_unique_list(value["warnings"], f"{where}.warnings")):
        _keys(warning, f"{where}.warnings[{n}]", ("code", "message", "item"))
        _text(warning["code"], f"{where}.warnings[{n}].code")
        _text(warning["message"], f"{where}.warnings[{n}].message")
        _optional_text(warning["item"], f"{where}.warnings[{n}].item")
    error = value["error"]
    unresolved = any(item["status"] == "not_found" for item in coverage)
    unsupported = any(warning["code"] == UNSUPPORTED_STRUCTURE for warning in value["warnings"])
    if status == "error":
        _keys(error, f"{where}.error", ("code", "message", "retryable", "parameter"))
        _text(error["code"], f"{where}.error.code")
        _text(error["message"], f"{where}.error.message")
        if not isinstance(error["retryable"], bool):
            raise ContractViolation(f"{where}.error.retryable", "must be true or false")
        _optional_text(error["parameter"], f"{where}.error.parameter")
        if results or value["evidence"]:
            raise ContractViolation(where, "an error response has no results and no evidence")
        return value
    if error is not None:
        raise ContractViolation(f"{where}.error", f"only an error response carries an error, not {status}")
    if status == "empty" and results:
        raise ContractViolation(where, "an empty response has no results")
    if status == "success" and (not results or meta["truncated"] or unresolved or unsupported):
        raise ContractViolation(where, "success: results, nothing truncated or unsupported, every input resolved")
    if status == "partial" and (not results or not (meta["truncated"] or unresolved or unsupported)):
        raise ContractViolation(where, "partial: results, and a truncation, an unresolved input or an unsupported "
                                       "structure")
    for evidence, here in _citations(results, f"{where}.results"):
        validate_evidence_id(evidence, here)
        if evidence not in ids:
            raise ContractViolation(here, f"{evidence} is not in the response's evidence")
    return value


# --- result types (the names the YAML's response_schema.result_type refers to) --------------------------------

# --- CandidateComparison (compare_entities): structured facts per candidate and aspect, never a verdict -------

# The aspects with a result shape here: exactly the registry's available comparison_aspects (a test keeps the
# two, and the service's executors, equal). compatibility_with_linked_entities is designed (allowed_values) but gets
# a shape when it is implemented.
ComparisonAspect = Literal["lexical_alignment", "entity_type_fit", "declared_domain_range", "annotations"]
COMPARISON_ASPECTS = get_args(ComparisonAspect)

# How a candidate's name aligns with the mention text: identical strings; equal after
# exact-normalization/1; equal after lexical-normalization/1 (the retrieval normalizations).
MatchKind = Literal["literal_exact", "normalized_exact", "lexical_normalized"]
MATCH_KINDS = get_args(MatchKind)
_MATCH_NORMALIZATION = {"literal_exact": None, "normalized_exact": "exact-normalization/1",
                        "lexical_normalized": "lexical-normalization/1"}
AlignmentSource = Literal["label", "alias", "derived_name"]
ALIGNMENT_SOURCES = get_args(AlignmentSource)


class NameAlignment(TypedDict):
    """One name of the candidate that aligns with the mention text, with its provenance: a label or alias
    (``predicate``, ``language``, ``fact_key`` of its triple) or a derived name (``derived_method``,
    ``derived_method_version``; no triple, no fact key)."""

    source_kind: AlignmentSource
    text: str
    language: Optional[str]
    match_kind: MatchKind
    # The normalization the match needed (None for literal_exact).
    normalization: Optional[str]
    predicate: Optional[str]
    fact_key: Optional[str]
    derived_method: Optional[DerivedNameMethod]
    derived_method_version: Optional[str]


class LexicalAlignmentData(TypedDict):
    # Every aligned name; empty: no name aligns with the mention text under these normalizations.
    alignments: List[NameAlignment]


class EntityTypeFitData(TypedDict):
    entity_types: List[EntityType]
    expected_kind: MentionKind
    # Deterministic: KIND_COMPATIBILITY allows these entity types for the expected kind. Not a link decision.
    compatible: bool


class DeclaredDomainRangeData(TypedDict):
    # The catalog's declarations, unmerged. An empty list: no declaration found — never a negation.
    domain_declarations: List[Declaration]
    range_declarations: List[Declaration]


class AnnotationsData(TypedDict):
    # The catalog's annotation values with their provenance; an empty list: nothing asserted.
    labels: List[AnnotationValue]
    aliases: List[AnnotationValue]
    definitions: List[AnnotationValue]
    annotations: List[AnnotationValue]


class _AspectResultBase(TypedDict):
    """``shared_with``: the other found candidates whose result for this aspect is structurally equal
    (the aspect's equality, documented per aspect in the service); ``different_from``: the remaining
    ones. Both in the request's order, never the candidate itself. ``evidence_ids``: optional audit
    evidence; the data carries its provenance without it."""

    shared_with: List[str]
    different_from: List[str]
    evidence_ids: List[str]


class LexicalAlignmentResult(_AspectResultBase):
    aspect: Literal["lexical_alignment"]
    data: LexicalAlignmentData


class EntityTypeFitResult(_AspectResultBase):
    aspect: Literal["entity_type_fit"]
    data: EntityTypeFitData


class DeclaredDomainRangeResult(_AspectResultBase):
    aspect: Literal["declared_domain_range"]
    data: DeclaredDomainRangeData


class AnnotationsResult(_AspectResultBase):
    aspect: Literal["annotations"]
    data: AnnotationsData


AspectResult = Union[LexicalAlignmentResult, EntityTypeFitResult, DeclaredDomainRangeResult, AnnotationsResult]


class CandidateComparison(TypedDict):
    """Structured ontology facts about one candidate for one mention (``mention_id``: a reference; its text
    is not copied), one result per requested aspect. Never a score, rank, winner or selection."""

    candidate_uri: str
    mention_id: str
    aspects: List[AspectResult]


def _alignment(value: Any, where: str) -> None:
    _keys(value, where, ("source_kind", "text", "language", "match_kind", "normalization", "predicate", "fact_key",
                         "derived_method", "derived_method_version"))
    source = _choice(value["source_kind"], ALIGNMENT_SOURCES, f"{where}.source_kind")
    _text(value["text"], f"{where}.text")
    match = _choice(value["match_kind"], MATCH_KINDS, f"{where}.match_kind")
    if value["normalization"] != _MATCH_NORMALIZATION[match]:
        raise ContractViolation(f"{where}.normalization", f"a {match} match names {_MATCH_NORMALIZATION[match]!r}")
    if value["language"] is not None and not is_language_tag(value["language"]):
        raise ContractViolation(f"{where}.language", f"{value['language']!r} is not a language tag")
    if source == "derived_name":
        if value["predicate"] is not None or value["fact_key"] is not None or value["language"] is not None:
            raise ContractViolation(where, "a derived name has no predicate, fact key or language")
        _choice(value["derived_method"], DERIVED_NAME_METHODS, f"{where}.derived_method")
        _text(value["derived_method_version"], f"{where}.derived_method_version")
    else:
        _iri(value["predicate"], f"{where}.predicate")
        _optional_fact_key(value["fact_key"], f"{where}.fact_key")
        if value["derived_method"] is not None or value["derived_method_version"] is not None:
            raise ContractViolation(where, "an asserted name has no derived method")


def _aspect_data(aspect: str, data: Any, where: str) -> None:
    if aspect == "lexical_alignment":
        _keys(data, where, ("alignments",))
        for n, item in enumerate(_unique_list(data["alignments"], f"{where}.alignments")):
            _alignment(item, f"{where}.alignments[{n}]")
    elif aspect == "entity_type_fit":
        _keys(data, where, ("entity_types", "expected_kind", "compatible"))
        validate_entity_types(data["entity_types"], f"{where}.entity_types")
        _choice(data["expected_kind"], MENTION_KINDS, f"{where}.expected_kind")
        if not isinstance(data["compatible"], bool):
            raise ContractViolation(f"{where}.compatible", "must be true or false")
    elif aspect == "declared_domain_range":
        _keys(data, where, ("domain_declarations", "range_declarations"))
        for field in ("domain_declarations", "range_declarations"):
            for n, item in enumerate(_unique_list(data[field], f"{where}.{field}")):
                validate_declaration(item, f"{where}.{field}[{n}]")
    else:
        _keys(data, where, ("labels", "aliases", "definitions", "annotations"))
        for field in ("labels", "aliases", "definitions", "annotations"):
            for n, item in enumerate(_unique_list(data[field], f"{where}.{field}")):
                validate_annotation(item, f"{where}.{field}[{n}]")


def validate_candidate_comparison(value: Any, compared: Optional[List[str]] = None,
                                  where: str = "candidate_comparison") -> CandidateComparison:
    """The whole shape: exactly the contract's keys (no score, rank or verdict can ride along), each aspect
    once with its typed data, valid URIs and evidence ids. ``shared_with`` / ``different_from`` never name the
    candidate, never overlap; with ``compared`` (the found candidates of the comparison, in request order),
    together they are exactly the other compared candidates, in that order."""
    _keys(value, where, ("candidate_uri", "mention_id", "aspects"))
    uri = _iri(value["candidate_uri"], f"{where}.candidate_uri")
    _text(value["mention_id"], f"{where}.mention_id")
    seen = set()
    for n, result in enumerate(_unique_list(value["aspects"], f"{where}.aspects")):
        here = f"{where}.aspects[{n}]"
        _keys(result, here, ("aspect", "data", "shared_with", "different_from", "evidence_ids"))
        aspect = _choice(result["aspect"], COMPARISON_ASPECTS, f"{here}.aspect")
        if aspect in seen:
            raise ContractViolation(f"{here}.aspect", f"{aspect} is listed twice")
        seen.add(aspect)
        _aspect_data(aspect, result["data"], f"{here}.data")
        for field in ("shared_with", "different_from"):
            for m, other in enumerate(_unique_list(result[field], f"{here}.{field}")):
                _iri(other, f"{here}.{field}[{m}]")
                if other == uri:
                    raise ContractViolation(f"{here}.{field}[{m}]", "a candidate is not compared with itself")
        if set(result["shared_with"]) & set(result["different_from"]):
            raise ContractViolation(here, "a candidate is either shared or different, not both")
        if compared is not None:
            others = [other for other in compared if other != uri]
            if sorted(result["shared_with"] + result["different_from"]) != sorted(others):
                raise ContractViolation(here, "shared_with and different_from are exactly the other compared "
                                              "candidates")
            order = {other: k for k, other in enumerate(others)}
            for field in ("shared_with", "different_from"):
                if [order[o] for o in result[field]] != sorted(order[o] for o in result[field]):
                    raise ContractViolation(f"{here}.{field}", "lists candidates in the comparison's order")
        for m, evidence_id in enumerate(_unique_list(result["evidence_ids"], f"{here}.evidence_ids")):
            validate_evidence_id(evidence_id, f"{here}.evidence_ids[{m}]")
    return value


# --- result types read from the graph -------------------------------------------------------------------------
#
# Validated in full by RESULT_VALIDATORS. A fact's key is recomputed from the fact the result states, so it cannot
# name another triple; an object that is an anonymous expression has no key in this version (``fact_key``), and the
# result's structure is then its provenance.

_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_RDFS = "http://www.w3.org/2000/01/rdf-schema#"
_OWL = "http://www.w3.org/2002/07/owl#"
_SUBCLASS_OF, _SUBPROPERTY_OF = _RDFS + "subClassOf", _RDFS + "subPropertyOf"
_EQUIVALENT_CLASS, _EQUIVALENT_PROPERTY = _OWL + "equivalentClass", _OWL + "equivalentProperty"
_DISJOINT_WITH, _ONE_OF = _OWL + "disjointWith", _OWL + "oneOf"


def _term_of(expression: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    # The fact object of an expression's root: {"uri"} or {"literal"}; None for an anonymous one.
    kind = expression["expression_type"]
    if kind == "named_entity":
        return {"uri": expression["uri"]}
    if kind == "literal":
        return {"literal": {key: expression[key] for key in ("lexical_form", "datatype", "language")}}
    return None


def _triple_object(value: Any, where: str, allow_expression: bool = True) -> Optional[Mapping[str, Any]]:
    # A triple's object as results state it: {"uri"}, {"literal": {...}} or, when allowed, {"expression"} for an
    # anonymous one. Returns the fact object (None for an expression).
    forms = ("uri", "literal", "expression") if allow_expression else ("uri", "literal")
    if not isinstance(value, Mapping) or len(value) != 1 or next(iter(value)) not in forms:
        raise ContractViolation(where, f"must be exactly one of {', '.join(forms)}")
    if "uri" in value:
        _iri(value["uri"], f"{where}.uri")
        return value
    if "literal" in value:
        _keys(value["literal"], f"{where}.literal", ("lexical_form", "datatype", "language"))
        validate_literal({"expression_type": "literal", **value["literal"]}, f"{where}.literal")
        return value
    validate_expression(value["expression"], f"{where}.expression")
    if value["expression"]["expression_type"] in ("named_entity", "literal"):
        raise ContractViolation(f"{where}.expression", "an IRI or a literal is stated as uri or literal")
    return None


def _checked_fact_key(value: Any, subject: str, predicate: str, term: Optional[Mapping[str, Any]], where: str) -> None:
    # The key of exactly this fact; None exactly when its object is anonymous.
    expected = None if term is None else fact_key(subject, predicate, term)
    if value != expected:
        raise ContractViolation(where, f"{value!r} is not this fact's key ({expected!r})")


def _optional_evidence_id(value: Any, where: str) -> None:
    if value is not None:
        validate_evidence_id(value, where)


def _evidence_ids(value: Any, where: str) -> None:
    for n, item in enumerate(_unique_list(value, where)):
        validate_evidence_id(item, f"{where}[{n}]")


def _property_types(value: Any, where: str) -> None:
    # A property, or a predicate the ontology uses without declaring it.
    validate_entity_types(value, where)
    if not set(value) & {*PROPERTY_ENTITY_TYPES, "undeclared"}:
        raise ContractViolation(where, f"{value} names no property")


# --- HierarchyEdge (get_hierarchy) ------------------------------------------------------------------------------

HierarchyRelation = Literal["subclass_of", "subproperty_of", "equivalent_class", "equivalent_property"]
HIERARCHY_RELATIONS = get_args(HierarchyRelation)
HIERARCHY_PREDICATES = MappingProxyType({
    "subclass_of": _SUBCLASS_OF, "subproperty_of": _SUBPROPERTY_OF,
    "equivalent_class": _EQUIVALENT_CLASS, "equivalent_property": _EQUIVALENT_PROPERTY})


class HierarchyEdge(TypedDict):
    """One asserted triple, as written (whichever way the walk reached it). An anonymous ``object`` is returned and
    never walked: a walk goes on from a named object only, and ``subject`` is always an IRI. ``fact_key``: the
    triple's; None for an anonymous object."""

    subject: str
    relation: HierarchyRelation
    object: OntologyExpression
    depth: int
    fact_key: Optional[str]
    evidence_id: Optional[str]


def validate_hierarchy_edge(value: Any, where: str = "hierarchy_edge") -> HierarchyEdge:
    _keys(value, where, ("subject", "relation", "object", "depth", "fact_key", "evidence_id"))
    subject = _iri(value["subject"], f"{where}.subject")
    relation = _choice(value["relation"], HIERARCHY_RELATIONS, f"{where}.relation")
    validate_expression(value["object"], f"{where}.object")
    if value["object"]["expression_type"] == "literal":
        raise ContractViolation(f"{where}.object", "a hierarchy relation does not end in a literal")
    _count(value["depth"], f"{where}.depth", 1)
    _checked_fact_key(value["fact_key"], subject, HIERARCHY_PREDICATES[relation], _term_of(value["object"]),
                      f"{where}.fact_key")
    _optional_evidence_id(value["evidence_id"], f"{where}.evidence_id")
    return value


# --- PropertyStructure (get_property_structure) -------------------------------------------------------------------

# A value of the operation's ``include`` -> the field it fills (a test keeps the keys and the YAML equal).
PROPERTY_STRUCTURE_FIELDS = MappingProxyType({
    "domain": "domain_declarations", "range": "range_declarations", "inverse_of": "inverse_of",
    "characteristics": "characteristics", "sub_properties": "sub_properties", "super_properties": "super_properties",
    "equivalent_properties": "equivalent_properties", "property_chains": "property_chains",
    "disjoint_properties": "disjoint_properties"})
# A URI-valued field -> its predicate and how the triple reads: out (property, predicate, value), in (value,
# predicate, property), or either way for a symmetric relation.
_PROPERTY_FACTS = MappingProxyType({
    "inverse_of": (_OWL + "inverseOf", ("out", "in")), "sub_properties": (_SUBPROPERTY_OF, ("in",)),
    "super_properties": (_SUBPROPERTY_OF, ("out",)), "equivalent_properties": (_EQUIVALENT_PROPERTY, ("out", "in")),
    "disjoint_properties": (_OWL + "propertyDisjointWith", ("out", "in"))})
# A characteristic -> the rdf:type that states it (a test keeps it equal to the catalog's).
CHARACTERISTIC_CLASSES = MappingProxyType({
    "functional": _OWL + "FunctionalProperty", "inverse_functional": _OWL + "InverseFunctionalProperty",
    "transitive": _OWL + "TransitiveProperty", "symmetric": _OWL + "SymmetricProperty",
    "asymmetric": _OWL + "AsymmetricProperty", "reflexive": _OWL + "ReflexiveProperty",
    "irreflexive": _OWL + "IrreflexiveProperty"})


class _PropertyStructureBase(TypedDict):
    property_uri: str
    entity_types: List[EntityType]
    # The structure requested (``include`` values); one not listed was not asked for, and its field
    # (``PROPERTY_STRUCTURE_FIELDS``) is absent.
    fields_included: List[str]
    # The keys of the triples behind the URI-valued fields and the characteristics; a Declaration carries its own,
    # and a chain, an RDF list, has none.
    support_fact_keys: List[str]
    evidence_ids: List[str]


class PropertyStructure(_PropertyStructureBase, total=False):
    domain_declarations: List[Declaration]
    range_declarations: List[Declaration]
    inverse_of: List[str]
    characteristics: List[PropertyCharacteristic]
    sub_properties: List[str]
    super_properties: List[str]
    equivalent_properties: List[str]
    # Each chain in order: a member is a property, or the inverse of one (``inverse: true``).
    property_chains: List[List[RestrictedProperty]]
    disjoint_properties: List[str]


def _property_fact_keys(uri: str, field: str, item: str) -> List[str]:
    if field == "characteristics":
        return [fact_key(uri, _RDF + "type", {"uri": CHARACTERISTIC_CLASSES[item]})]
    predicate, readings = _PROPERTY_FACTS[field]
    return [fact_key(uri, predicate, {"uri": item}) if reading == "out" else fact_key(item, predicate, {"uri": uri})
            for reading in readings]


def validate_property_structure(value: Any, where: str = "property_structure") -> PropertyStructure:
    """Exactly the fields of ``fields_included``, typed; every chain of at least two members; every URI-valued item
    and characteristic supported by a key of ``support_fact_keys``, which holds nothing else."""
    if not isinstance(value, Mapping):
        raise ContractViolation(where, "must be a mapping")
    included = _unique_list(value.get("fields_included"), f"{where}.fields_included")
    for item in included:
        _choice(item, tuple(PROPERTY_STRUCTURE_FIELDS), f"{where}.fields_included")
    fields = [PROPERTY_STRUCTURE_FIELDS[item] for item in included]
    _keys(value, where, ("property_uri", "entity_types", "fields_included", "support_fact_keys", "evidence_ids",
                         *fields))
    uri = _iri(value["property_uri"], f"{where}.property_uri")
    _property_types(value["entity_types"], f"{where}.entity_types")
    support = _unique_list(value["support_fact_keys"], f"{where}.support_fact_keys")
    for n, key in enumerate(support):
        _text(key, f"{where}.support_fact_keys[{n}]")
        _optional_fact_key(key, f"{where}.support_fact_keys[{n}]")
    expected = set()
    for field in fields:
        here = f"{where}.{field}"
        if field in ("domain_declarations", "range_declarations"):
            if not isinstance(value[field], list):  # one per triple: two may expand alike (Declaration)
                raise ContractViolation(here, "must be a list")
            for n, item in enumerate(value[field]):
                validate_declaration(item, f"{here}[{n}]")
            continue
        items = _unique_list(value[field], here)
        if field == "property_chains":
            for n, chain in enumerate(items):
                if not isinstance(chain, list) or len(chain) < 2:
                    raise ContractViolation(f"{here}[{n}]", "a property chain has at least two members")
                for m, member in enumerate(chain):
                    validate_restricted_property(member, f"{here}[{n}][{m}]")
            continue
        for n, item in enumerate(items):
            if field == "characteristics":
                _choice(item, PROPERTY_CHARACTERISTICS, f"{here}[{n}]")
            else:
                _iri(item, f"{here}[{n}]")
            keys = _property_fact_keys(uri, field, item)
            if not set(keys) & set(support):
                raise ContractViolation(f"{here}[{n}]", "no key of support_fact_keys supports it")
            expected.update(keys)
    if set(support) - expected:
        raise ContractViolation(f"{where}.support_fact_keys", "holds a key of no listed fact")
    _evidence_ids(value["evidence_ids"], f"{where}.evidence_ids")
    return value


# --- PropertyMatch (find_properties) --------------------------------------------------------------------------------

MatchCriterion = Literal["domain", "range"]
MATCH_CRITERIA = get_args(MatchCriterion)
_SCHEMA_ORG = ("http://schema.org/", "https://schema.org/")
# The predicates a criterion reads (a test keeps them equal to text2shacl.ontology's DOMAIN_ and RANGE_PREDICATES).
MATCH_PREDICATES = MappingProxyType({
    "domain": (_RDFS + "domain", *(base + "domainIncludes" for base in _SCHEMA_ORG)),
    "range": (_RDFS + "range", *(base + "rangeIncludes" for base in _SCHEMA_ORG))})


class MatchedDeclaration(TypedDict):
    """One declaration that matched, whole: its ``fact_key`` is None for a union (a blank node), so a key alone
    could not trace it. ``matched_uris``: the requested URIs it matches directly."""

    criterion: MatchCriterion
    declaration: Declaration
    matched_uris: List[str]


class PropertyMatch(TypedDict):
    property_uri: str
    entity_types: List[EntityType]
    # Which criteria it matched (domain, range), in that order.
    matched_on: List[MatchCriterion]
    # The declarations behind them: the structural provenance.
    matched_declarations: List[MatchedDeclaration]
    # The Evidence recorded for them (empty when none is recorded).
    declaration_evidence_ids: List[str]


def direct_match_uris(expression: Mapping[str, Any]) -> List[str]:
    """The URIs a declaration matches under ``match_mode: direct``: its root, when named, or the named direct
    members of a root union. A member of an intersection does not match, nor does anything deeper: no hierarchy,
    no similarity."""
    if expression["expression_type"] == "named_entity":
        return [expression["uri"]]
    if expression["expression_type"] == "union":
        return [item["uri"] for item in expression["operands"] if item["expression_type"] == "named_entity"]
    return []


def validate_property_match(value: Any, where: str = "property_match") -> PropertyMatch:
    """Each declaration read by its criterion's predicates and matching its ``matched_uris`` directly
    (``direct_match_uris``); ``matched_on`` exactly the criteria of the declarations, in order."""
    _keys(value, where, ("property_uri", "entity_types", "matched_on", "matched_declarations",
                         "declaration_evidence_ids"))
    _iri(value["property_uri"], f"{where}.property_uri")
    _property_types(value["entity_types"], f"{where}.entity_types")
    if not isinstance(value["matched_declarations"], list) or not value["matched_declarations"]:
        raise ContractViolation(f"{where}.matched_declarations", "a match rests on at least one declaration")
    criteria = set()
    for n, item in enumerate(value["matched_declarations"]):
        here = f"{where}.matched_declarations[{n}]"
        _keys(item, here, ("criterion", "declaration", "matched_uris"))
        criterion = _choice(item["criterion"], MATCH_CRITERIA, f"{here}.criterion")
        criteria.add(criterion)
        declaration = validate_declaration(item["declaration"], f"{here}.declaration")
        if declaration["predicate"] not in MATCH_PREDICATES[criterion]:
            raise ContractViolation(f"{here}.declaration.predicate", f"is not a {criterion} predicate")
        _checked_fact_key(declaration["fact_key"], value["property_uri"], declaration["predicate"],
                          _term_of(declaration["expression"]), f"{here}.declaration.fact_key")
        matched = _unique_list(item["matched_uris"], f"{here}.matched_uris")
        direct = direct_match_uris(declaration["expression"])
        if not matched or any(uri not in direct for uri in matched):
            raise ContractViolation(f"{here}.matched_uris", f"must be URIs the declaration matches directly: {direct}")
    if value["matched_on"] != [criterion for criterion in MATCH_CRITERIA if criterion in criteria]:
        raise ContractViolation(f"{where}.matched_on", "is exactly the criteria of the declarations, in order")
    _evidence_ids(value["declaration_evidence_ids"], f"{where}.declaration_evidence_ids")
    return value


# --- NeighborhoodTriple (get_neighborhood) --------------------------------------------------------------------------

class NeighborhoodTriple(TypedDict):
    subject: str
    predicate: str
    # {"uri"}, {"literal": {...}} or {"expression": OntologyExpression}.
    object: Dict[str, Any]
    direction: Literal["outgoing", "incoming"]
    distance: int
    # None for an {"expression"} object.
    fact_key: Optional[str]
    evidence_id: Optional[str]


def validate_neighborhood_triple(value: Any, where: str = "neighborhood_triple") -> NeighborhoodTriple:
    _keys(value, where, ("subject", "predicate", "object", "direction", "distance", "fact_key", "evidence_id"))
    subject, predicate = _iri(value["subject"], f"{where}.subject"), _iri(value["predicate"], f"{where}.predicate")
    term = _triple_object(value["object"], f"{where}.object")
    _choice(value["direction"], ("outgoing", "incoming"), f"{where}.direction")
    _count(value["distance"], f"{where}.distance", 1)
    _checked_fact_key(value["fact_key"], subject, predicate, term, f"{where}.fact_key")
    _optional_evidence_id(value["evidence_id"], f"{where}.evidence_id")
    return value


# --- ConnectionPath (find_connections) ------------------------------------------------------------------------------

class ConnectionStep(TypedDict):
    subject: str
    predicate: str
    object: str
    # How the path walks the triple: forward (subject to object) or backward.
    direction: Literal["forward", "backward"]
    fact_key: str
    evidence_id: Optional[str]


class ConnectionPath(TypedDict):
    source_uri: str
    target_uri: str
    steps: List[ConnectionStep]


def validate_connection_path(value: Any, where: str = "connection_path") -> ConnectionPath:
    """At least one step; every step a fact with its key; together they walk from ``source_uri`` to ``target_uri``,
    each step starting where the last one ended, in its own direction."""
    _keys(value, where, ("source_uri", "target_uri", "steps"))
    at = _iri(value["source_uri"], f"{where}.source_uri")
    _iri(value["target_uri"], f"{where}.target_uri")
    if not isinstance(value["steps"], list) or not value["steps"]:
        raise ContractViolation(f"{where}.steps", "a path has at least one step")
    for n, step in enumerate(value["steps"]):
        here = f"{where}.steps[{n}]"
        _keys(step, here, ("subject", "predicate", "object", "direction", "fact_key", "evidence_id"))
        subject, predicate = _iri(step["subject"], f"{here}.subject"), _iri(step["predicate"], f"{here}.predicate")
        obj = _iri(step["object"], f"{here}.object")
        direction = _choice(step["direction"], ("forward", "backward"), f"{here}.direction")
        _checked_fact_key(step["fact_key"], subject, predicate, {"uri": obj}, f"{here}.fact_key")
        _optional_evidence_id(step["evidence_id"], f"{here}.evidence_id")
        start, end = (subject, obj) if direction == "forward" else (obj, subject)
        if start != at:
            raise ContractViolation(here, f"starts at {start}, not where the path is ({at})")
        at = end
    if at != value["target_uri"]:
        raise ContractViolation(f"{where}.steps", f"end at {at}, not at the target")
    return value


# --- Axiom (get_axioms) ---------------------------------------------------------------------------------------------

AxiomType = Literal["subclass_of_expression", "equivalent_class_expression", "restriction", "one_of",
                    "disjoint_with", "datatype_definition"]
AXIOM_TYPES = get_args(AxiomType)
_AXIOM_TYPES_BY_PREDICATE = MappingProxyType({
    _SUBCLASS_OF: ("subclass_of_expression", "restriction", "one_of"),
    _EQUIVALENT_CLASS: ("equivalent_class_expression", "restriction", "one_of", "datatype_definition"),
    _DISJOINT_WITH: ("disjoint_with",), _ONE_OF: ("one_of",)})


def axiom_type_of(predicate: str, expression: Mapping[str, Any]) -> Optional[AxiomType]:
    """The one classification of a triple, from its predicate and its object's root form (the whole expression:
    classify before any depth cut). None: not an axiom of this operation — a named superclass or equivalent class
    is a hierarchy edge (``get_hierarchy``)."""
    root = expression["expression_type"]
    if root == "literal":
        return None
    if predicate == _DISJOINT_WITH:
        return "disjoint_with"
    if predicate == _ONE_OF:
        return "one_of" if root == "one_of" else None
    if predicate not in (_SUBCLASS_OF, _EQUIVALENT_CLASS) or root == "named_entity":
        return None
    if root in ("restriction", "one_of"):
        return root
    if predicate == _SUBCLASS_OF:
        return "subclass_of_expression"
    return "datatype_definition" if root == "datatype_restriction" else "equivalent_class_expression"


class Axiom(TypedDict):
    subject: str
    axiom_type: AxiomType
    predicate: str
    expression: OntologyExpression
    # None for an anonymous object, and for owl:oneOf, whose object is an RDF list.
    fact_key: Optional[str]
    evidence_id: Optional[str]


def validate_axiom(value: Any, where: str = "axiom") -> Axiom:
    """``axiom_type`` is the triple's one classification (``axiom_type_of``); a root cut by a depth limit no longer
    shows its form, so it only has to be a type of its predicate."""
    _keys(value, where, ("subject", "axiom_type", "predicate", "expression", "fact_key", "evidence_id"))
    subject = _iri(value["subject"], f"{where}.subject")
    axiom_type = _choice(value["axiom_type"], AXIOM_TYPES, f"{where}.axiom_type")
    predicate = _choice(value["predicate"], tuple(_AXIOM_TYPES_BY_PREDICATE), f"{where}.predicate")
    expression = validate_expression(value["expression"], f"{where}.expression")
    expected = _AXIOM_TYPES_BY_PREDICATE[predicate] if expression["expression_type"] == "truncated" \
        else (axiom_type_of(predicate, expression),)
    if axiom_type not in expected:
        raise ContractViolation(f"{where}.axiom_type", f"{axiom_type} does not classify this triple ({expected})")
    term = None if predicate == _ONE_OF else _term_of(expression)
    _checked_fact_key(value["fact_key"], subject, predicate, term, f"{where}.fact_key")
    _optional_evidence_id(value["evidence_id"], f"{where}.evidence_id")
    return value


# --- RelationCheck (check_relation) ---------------------------------------------------------------------------------

RelationStatus = Literal["asserted", "inferred", "not_found"]
RELATION_STATUSES = get_args(RelationStatus)
EVIDENCE_SCOPES = ("asserted", "entailed")


class RelationCheck(TypedDict):
    """``not_found`` means not found in ``evidence_scope``, never false. ``fact_key``: the triple's, exactly when it
    is ``asserted``."""

    subject_uri: str
    predicate_uri: str
    object: Dict[str, Any]
    relation_status: RelationStatus
    evidence_scope: Literal["asserted", "entailed"]
    fact_key: Optional[str]
    evidence_ids: List[str]


def validate_relation_check(value: Any, where: str = "relation_check") -> RelationCheck:
    """``inferred`` only in the ``entailed`` scope; ``not_found`` cites nothing, since nothing was found."""
    _keys(value, where, ("subject_uri", "predicate_uri", "object", "relation_status", "evidence_scope", "fact_key",
                         "evidence_ids"))
    subject = _iri(value["subject_uri"], f"{where}.subject_uri")
    predicate = _iri(value["predicate_uri"], f"{where}.predicate_uri")
    term = _triple_object(value["object"], f"{where}.object", allow_expression=False)
    status = _choice(value["relation_status"], RELATION_STATUSES, f"{where}.relation_status")
    scope = _choice(value["evidence_scope"], EVIDENCE_SCOPES, f"{where}.evidence_scope")
    if status == "inferred" and scope != "entailed":
        raise ContractViolation(f"{where}.relation_status", "inferred exists only in the entailed scope")
    _checked_fact_key(value["fact_key"], subject, predicate, term if status == "asserted" else None,
                      f"{where}.fact_key")
    _evidence_ids(value["evidence_ids"], f"{where}.evidence_ids")
    if status == "not_found" and value["evidence_ids"]:
        raise ContractViolation(f"{where}.evidence_ids", "not_found cites no evidence")
    return value


# The result types an operation may declare (response_schema.result_type), by name.
RESULT_TYPES = MappingProxyType({
    "EntityCard": EntityCard,
    "CandidateComparison": CandidateComparison,
    "HierarchyEdge": HierarchyEdge,
    "PropertyStructure": PropertyStructure,
    "PropertyMatch": PropertyMatch,
    "NeighborhoodTriple": NeighborhoodTriple,
    "ConnectionPath": ConnectionPath,
    "Axiom": Axiom,
    "RelationCheck": RelationCheck,
})
# The whole-shape check of each (a test keeps the names equal).
RESULT_VALIDATORS = MappingProxyType({
    "EntityCard": validate_entity_card,
    "CandidateComparison": validate_candidate_comparison,
    "HierarchyEdge": validate_hierarchy_edge,
    "PropertyStructure": validate_property_structure,
    "PropertyMatch": validate_property_match,
    "NeighborhoodTriple": validate_neighborhood_triple,
    "ConnectionPath": validate_connection_path,
    "Axiom": validate_axiom,
    "RelationCheck": validate_relation_check,
})
