"""Ontology contracts shared by the Ontology Linker and Ontology Context: no runtime, no graph, no model.

Plain data (``TypedDict`` + ``Literal``, like ``ontology_grounded/state.py``) and
pure validators. Importing this module imports neither rdflib, LangGraph, an
agent nor a model client (``text2shacl.ontology.catalog`` builds the catalog records
from RDF). Initial Context keeps its own record shapes (``state.ContextEntity``,
``ContextFact``, ``ClassExpression``).

* ``Span``: ``[start, end)`` over the exact, unnormalised text.
* ``OntologyEntity``: the canonical catalog record of one term (identity: its
  full URI). ``EntityCard``: a requested projection of it — ``fields_included``
  and ``truncation`` belong to the projection, never to the record.
* ``OntologyExpression``: anonymous RDF/OWL structure, kept as structure; a
  limit, a cycle or an unknown construct is an explicit node, never a silent gap.
* ``Evidence``: a verifiable fact. It carries no authorization: whether a fact
  can support a use depends on the decision citing it, its type, the component
  and the policy rules — never on the evidence alone.
* ``fact_key``: a deterministic key for simple RDF facts (IRI or literal object).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Literal, Mapping, Optional, TypedDict, Union, get_args

# The generic contracts live in text2shacl.ontology.model; every name is re-exported here.
from text2shacl.ontology.model import (  # noqa: F401
    ContractViolation,
    _IRI,
    _LANGUAGE,
    _EVIDENCE_ID,
    is_iri,
    is_language_tag,
    _keys,
    _iri,
    _optional_iri,
    _text,
    _optional_text,
    _choice,
    _unique_list,
    _count,
    EntityType,
    ENTITY_TYPES,
    PROPERTY_ENTITY_TYPES,
    PropertyCharacteristic,
    PROPERTY_CHARACTERISTICS,
    _AnnotationValueBase,
    AnnotationValueKind,
    ANNOTATION_VALUE_KINDS,
    AnnotationValue,
    DerivedNameMethod,
    DERIVED_NAME_METHODS,
    DerivedName,
    validate_entity_types,
    validate_annotation,
    validate_derived_name,
    ExpressionType,
    EXPRESSION_TYPES,
    RestrictionType,
    RESTRICTION_TYPES,
    CARDINALITY_RESTRICTIONS,
    TruncationReason,
    TRUNCATION_REASONS,
    NamedEntityExpression,
    LiteralExpression,
    UnionExpression,
    IntersectionExpression,
    ComplementExpression,
    OneOfExpression,
    RestrictedProperty,
    _RestrictionExpressionBase,
    RestrictionQualifier,
    RESTRICTION_QUALIFIERS,
    RestrictionExpression,
    DatatypeFacet,
    DatatypeRestrictionExpression,
    TruncatedExpression,
    CycleRefExpression,
    UnsupportedExpression,
    OntologyExpression,
    MAX_VALIDATED_EXPRESSION_DEPTH,
    validate_literal,
    validate_expression,
    validate_restricted_property,
    _validate_restriction,
    Declaration,
    validate_declaration,
    OntologyEntity,
    ENTITY_FIELDS,
    _validate_entity_field,
    validate_entity,
    FACT_KEY_VERSION,
    FactIri,
    FactLiteral,
    FactBlankNode,
    FactObject,
    fact_key,
    _FACT_KEY,
    _optional_fact_key,
)



# --- Span ----------------------------------------------------------------------------------------------

class Span(TypedDict):
    """``[start, end)`` in characters of the exact, unnormalised scope text."""

    start: int
    end: int


def validate_span(span: Any, scope_text: str, mention_text: str, where: str = "span") -> Span:
    """``span`` locates exactly ``mention_text`` in ``scope_text``: 0 <= start < end <= len(scope_text) and
    ``scope_text[start:end] == mention_text``. No normalisation of any kind (a normalised fallback, if any,
    is a later policy, never this check)."""
    _keys(span, where, ("start", "end"))
    start, end = span["start"], span["end"]
    _count(start, f"{where}.start")
    if not isinstance(end, int) or isinstance(end, bool) or end <= start:
        raise ContractViolation(f"{where}.end", f"must be an integer greater than start ({start})")
    if end > len(scope_text):
        raise ContractViolation(f"{where}.end", f"{end} is beyond the text ({len(scope_text)} characters)")
    if scope_text[start:end] != mention_text:
        raise ContractViolation(where, f"the text at [{start}, {end}) is {scope_text[start:end]!r}, "
                                       f"not {mention_text!r}")
    return span


# The fields an EntityCard may project beyond its identity (uri, entity_types).
ENTITY_CARD_FIELDS = ("qname", "declared_types", "labels", "aliases", "definitions", "annotations",
                      "derived_names", "domain_declarations", "range_declarations", "characteristics", "deprecated")


class _EntityCardBase(TypedDict):
    uri: str
    entity_types: List[EntityType]
    # The projected fields (beyond uri and entity_types), as requested: a field not listed was not asked
    # for, which is not the same as a listed field that is empty.
    fields_included: List[str]
    # What a limit cut: [{"field", "reason", "omitted"}].
    truncation: List[Dict[str, Any]]
    evidence_ids: List[str]


class EntityCard(_EntityCardBase, total=False):
    """A projection of an OntologyEntity (``describe_entities``): exactly the fields of
    ``fields_included`` are present, with the record's types."""

    qname: Optional[str]
    declared_types: List[str]
    labels: List[AnnotationValue]
    aliases: List[AnnotationValue]
    definitions: List[AnnotationValue]
    annotations: List[AnnotationValue]
    derived_names: List[DerivedName]
    domain_declarations: List[Declaration]
    range_declarations: List[Declaration]
    characteristics: List[PropertyCharacteristic]
    deprecated: Optional[bool]


def validate_entity_card(value: Any, where: str = "entity_card") -> EntityCard:
    if not isinstance(value, Mapping):
        raise ContractViolation(where, "must be a mapping")
    included = value.get("fields_included")
    _unique_list(included, f"{where}.fields_included")
    for field in included:
        _choice(field, ENTITY_CARD_FIELDS, f"{where}.fields_included")
    _keys(value, where, ("uri", "entity_types", "fields_included", "truncation", "evidence_ids", *included))
    _iri(value["uri"], f"{where}.uri")
    validate_entity_types(value["entity_types"], f"{where}.entity_types")
    for field in included:
        _validate_entity_field(field, value[field], f"{where}.{field}")
    for n, cut in enumerate(_unique_list(value["truncation"], f"{where}.truncation")):
        _keys(cut, f"{where}.truncation[{n}]", ("field", "reason", "omitted"))
        _choice(cut["field"], included, f"{where}.truncation[{n}].field")
        _text(cut["reason"], f"{where}.truncation[{n}].reason")
        if cut["omitted"] is not None:
            _count(cut["omitted"], f"{where}.truncation[{n}].omitted")
    for n, evidence_id in enumerate(_unique_list(value["evidence_ids"], f"{where}.evidence_ids")):
        validate_evidence_id(evidence_id, f"{where}.evidence_ids[{n}]")
    return value


# --- Evidence ------------------------------------------------------------------------------------------

def evidence_id(execution_id: str, seq: int) -> str:
    """``ev:<execution_id>:<seq>``: the id an evidence store assigns, in order, within one execution."""
    if not isinstance(execution_id, str) or not re.fullmatch(r"[^:\s]+", execution_id):
        raise ContractViolation("execution_id", "must be a non-empty string without ':' or whitespace")
    _count(seq, "seq", 1)
    return f"ev:{execution_id}:{seq}"


def validate_evidence_id(value: Any, where: str = "evidence_id") -> str:
    if not isinstance(value, str) or not _EVIDENCE_ID.fullmatch(value):
        raise ContractViolation(where, f"{value!r} is not an evidence id (ev:<execution_id>:<seq>)")
    return value


EvidenceKind = Literal["text_span", "lexical_match", "ontology_annotation", "ontology_assertion",
                       "structural_relation", "context_fact", "operation_result", "configuration",
                       "retrieval_signal"]
EVIDENCE_KINDS = get_args(EvidenceKind)


class EvidenceProducer(TypedDict):
    # The runtime component name (Agent.name or a system component); set by the system, never by a model.
    component: str
    request_id: Optional[str]


class _EvidenceBase(TypedDict):
    """A verifiable fact — never an authorization. What a fact may support is decided by the decision
    that cites it (its type, its component) and the policy rules."""

    evidence_id: str
    kind: EvidenceKind
    # The store returns the id already registered for an equal key (deduplication), when there is one.
    dedupe_key: Optional[str]
    # The RDF fact's key, for ontology facts that have one.
    fact_key: Optional[str]
    # The ontology snapshot the fact is about, when it is about one.
    ontology_ref: Optional[str]
    produced_by: EvidenceProducer


class TextSpanEvidence(_EvidenceBase):
    text_scope: Literal["constraint", "requirement"]
    scope_ref: str
    span: Span
    text: str


class LexicalMatchEvidence(_EvidenceBase):
    mention_id: str
    uri: str
    matched_text: str
    matched_source: Literal["annotation", "derived_name"]
    annotation_fact_key: Optional[str]
    method: str
    method_version: str


class OntologyAnnotationEvidence(_EvidenceBase):
    subject: str
    predicate: str
    value: str
    language: Optional[str]
    datatype: Optional[str]


class OntologyAssertionEvidence(_EvidenceBase):
    subject: str
    predicate: str
    # {"uri"}, {"literal": {...}} or {"expression": OntologyExpression}.
    object: Dict[str, Any]


class StructuralRelationEvidence(_EvidenceBase):
    relation: str
    subject: str
    object: str
    # The evidence each step rests on, in order.
    steps: List[str]
    rule_id: str
    rule_version: str


class ContextFactEvidence(_EvidenceBase):
    """Bridge to a ``state.ContextFact`` of Initial Context (``C<n>.F<k>``)."""

    context_fact_id: str
    assertion_evidence_id: str


class OperationResultEvidence(_EvidenceBase):
    """A pointer into an archived Ontology Context response; it supports only through its supporting
    evidence, never by itself."""

    request_id: str
    result_pointer: str
    supporting_evidence_ids: List[str]


class ConfigurationEvidence(_EvidenceBase):
    config_path: str
    value: Any
    config_sha256: str


class RetrievalSignalEvidence(_EvidenceBase):
    """A retrieval method returned this URI for this mention (a score is a ranking signal, comparable only
    within its method): it may support a Linker decision, never the use of a URI by itself."""

    mention_id: str
    uri: str
    method: str
    score: Optional[float]
    method_version: str


Evidence = Union[TextSpanEvidence, LexicalMatchEvidence, OntologyAnnotationEvidence, OntologyAssertionEvidence,
                 StructuralRelationEvidence, ContextFactEvidence, OperationResultEvidence, ConfigurationEvidence,
                 RetrievalSignalEvidence]

_EVIDENCE_COMMON = ("evidence_id", "kind", "dedupe_key", "fact_key", "ontology_ref", "produced_by")
_EVIDENCE_PAYLOAD = {
    "text_span": ("text_scope", "scope_ref", "span", "text"),
    "lexical_match": ("mention_id", "uri", "matched_text", "matched_source", "annotation_fact_key", "method",
                      "method_version"),
    "ontology_annotation": ("subject", "predicate", "value", "language", "datatype"),
    "ontology_assertion": ("subject", "predicate", "object"),
    "structural_relation": ("relation", "subject", "object", "steps", "rule_id", "rule_version"),
    "context_fact": ("context_fact_id", "assertion_evidence_id"),
    "operation_result": ("request_id", "result_pointer", "supporting_evidence_ids"),
    "configuration": ("config_path", "value", "config_sha256"),
    "retrieval_signal": ("mention_id", "uri", "method", "score", "method_version"),
}


def validate_evidence(value: Any, where: str = "evidence") -> Evidence:
    """The common fields and the kind's payload fields (shape only: whether the fact holds is for the
    kind's verifier, against the ontology or the run, later)."""
    if not isinstance(value, Mapping):
        raise ContractViolation(where, "must be a mapping")
    kind = _choice(value.get("kind"), EVIDENCE_KINDS, f"{where}.kind")
    _keys(value, where, (*_EVIDENCE_COMMON, *_EVIDENCE_PAYLOAD[kind]))
    validate_evidence_id(value["evidence_id"], f"{where}.evidence_id")
    _optional_text(value["dedupe_key"], f"{where}.dedupe_key")
    _optional_fact_key(value["fact_key"], f"{where}.fact_key")
    _optional_text(value["ontology_ref"], f"{where}.ontology_ref")
    producer = _keys(value["produced_by"], f"{where}.produced_by", ("component", "request_id"))
    _text(producer["component"], f"{where}.produced_by.component")
    _optional_text(producer["request_id"], f"{where}.produced_by.request_id")
    if kind in ("ontology_annotation", "ontology_assertion", "structural_relation"):
        _iri(value["subject"], f"{where}.subject")
    if kind in ("ontology_annotation", "ontology_assertion"):
        _iri(value["predicate"], f"{where}.predicate")
    if kind in ("lexical_match", "retrieval_signal"):
        _iri(value["uri"], f"{where}.uri")
    if kind == "text_span":
        _choice(value["text_scope"], ("constraint", "requirement"), f"{where}.text_scope")
        _keys(value["span"], f"{where}.span", ("start", "end"))
    if kind == "retrieval_signal" and value["score"] is not None and \
            (isinstance(value["score"], bool) or not isinstance(value["score"], (int, float))):
        raise ContractViolation(f"{where}.score", "must be a number or null")
    for key in ("steps", "supporting_evidence_ids"):
        if key in value:
            for n, item in enumerate(_unique_list(value[key], f"{where}.{key}")):
                validate_evidence_id(item, f"{where}.{key}[{n}]")
    if kind == "context_fact":
        validate_evidence_id(value["assertion_evidence_id"], f"{where}.assertion_evidence_id")
    return value


# Every name this module ever defined: the generic ones (re-exported from text2shacl.ontology.model), then its own.
__all__ = [
    'ContractViolation',
    '_IRI',
    '_LANGUAGE',
    '_EVIDENCE_ID',
    'is_iri',
    'is_language_tag',
    '_keys',
    '_iri',
    '_optional_iri',
    '_text',
    '_optional_text',
    '_choice',
    '_unique_list',
    '_count',
    'EntityType',
    'ENTITY_TYPES',
    'PROPERTY_ENTITY_TYPES',
    'PropertyCharacteristic',
    'PROPERTY_CHARACTERISTICS',
    '_AnnotationValueBase',
    'AnnotationValueKind',
    'ANNOTATION_VALUE_KINDS',
    'AnnotationValue',
    'DerivedNameMethod',
    'DERIVED_NAME_METHODS',
    'DerivedName',
    'validate_entity_types',
    'validate_annotation',
    'validate_derived_name',
    'ExpressionType',
    'EXPRESSION_TYPES',
    'RestrictionType',
    'RESTRICTION_TYPES',
    'CARDINALITY_RESTRICTIONS',
    'TruncationReason',
    'TRUNCATION_REASONS',
    'NamedEntityExpression',
    'LiteralExpression',
    'UnionExpression',
    'IntersectionExpression',
    'ComplementExpression',
    'OneOfExpression',
    'RestrictedProperty',
    '_RestrictionExpressionBase',
    'RestrictionQualifier',
    'RESTRICTION_QUALIFIERS',
    'RestrictionExpression',
    'DatatypeFacet',
    'DatatypeRestrictionExpression',
    'TruncatedExpression',
    'CycleRefExpression',
    'UnsupportedExpression',
    'OntologyExpression',
    'MAX_VALIDATED_EXPRESSION_DEPTH',
    'validate_literal',
    'validate_expression',
    'validate_restricted_property',
    '_validate_restriction',
    'Declaration',
    'validate_declaration',
    'OntologyEntity',
    'ENTITY_FIELDS',
    '_validate_entity_field',
    'validate_entity',
    'FACT_KEY_VERSION',
    'FactIri',
    'FactLiteral',
    'FactBlankNode',
    'FactObject',
    'fact_key',
    '_FACT_KEY',
    '_optional_fact_key',
    'Span',
    'validate_span',
    'ENTITY_CARD_FIELDS',
    '_EntityCardBase',
    'EntityCard',
    'validate_entity_card',
    'evidence_id',
    'validate_evidence_id',
    'EvidenceKind',
    'EVIDENCE_KINDS',
    'EvidenceProducer',
    '_EvidenceBase',
    'TextSpanEvidence',
    'LexicalMatchEvidence',
    'OntologyAnnotationEvidence',
    'OntologyAssertionEvidence',
    'StructuralRelationEvidence',
    'ContextFactEvidence',
    'OperationResultEvidence',
    'ConfigurationEvidence',
    'RetrievalSignalEvidence',
    'Evidence',
    '_EVIDENCE_COMMON',
    '_EVIDENCE_PAYLOAD',
    'validate_evidence',
]
