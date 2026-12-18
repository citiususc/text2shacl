"""The generic ontology contracts: no runtime, no graph, no model, no workflow.

Plain data (``TypedDict`` + ``Literal``) and pure validators. The compatibility module ``text2shacl/ontology_model.py``
re-exports every name defined here:

* ``ContractViolation`` and the shared checks (``is_iri``, ``is_language_tag``, ...).
* ``OntologyEntity``: the canonical catalog record of one term (identity: its full URI), its entity types,
  annotations, derived names and ``Declaration``s.
* ``OntologyExpression``: anonymous RDF/OWL structure, kept as structure; a limit, a cycle or an unknown construct
  is an explicit node, never a silent gap.
* ``fact_key``: a deterministic key for simple RDF facts (IRI or literal object).

The Text2SHACL Linker/Context contracts (``Span``, ``EntityCard``, ``Evidence``) stay in ``text2shacl.understanding.ontology_contracts``.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Literal, Mapping, Optional, TypedDict, Union, get_args


class ContractViolation(ValueError):
    """A record that breaks its contract: ``where`` locates the problem."""

    def __init__(self, where: str, message: str):
        super().__init__(f"{where}: {message}")
        self.where = where


# --- shared checks -------------------------------------------------------------------------------------

# An absolute IRI as the contracts carry it: a scheme, then no whitespace and no angle brackets.
_IRI = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:[^\s<>\"{}|\\^`]+")
_LANGUAGE = re.compile(r"[A-Za-z]{1,8}(-[A-Za-z0-9]{1,8})*")
_EVIDENCE_ID = re.compile(r"ev:([^:\s]+):([1-9]\d*)")


def is_iri(value: Any) -> bool:
    return isinstance(value, str) and _IRI.fullmatch(value) is not None


def is_language_tag(value: Any) -> bool:
    return isinstance(value, str) and _LANGUAGE.fullmatch(value) is not None


def _keys(record: Any, where: str, required, optional=()) -> Mapping:
    if not isinstance(record, Mapping):
        raise ContractViolation(where, "must be a mapping")
    missing = [key for key in required if key not in record]
    if missing:
        raise ContractViolation(where, f"missing {', '.join(missing)}")
    unknown = sorted(set(record) - set(required) - set(optional))
    if unknown:
        raise ContractViolation(where, f"unknown field(s) {', '.join(unknown)}")
    return record


def _iri(value: Any, where: str) -> str:
    if not is_iri(value):
        raise ContractViolation(where, f"{value!r} is not an absolute IRI")
    return value


def _optional_iri(value: Any, where: str) -> Optional[str]:
    return None if value is None else _iri(value, where)


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractViolation(where, "must be a non-empty string")
    return value


def _optional_text(value: Any, where: str) -> Optional[str]:
    return None if value is None else _text(value, where)


def _choice(value: Any, allowed, where: str):
    if value not in allowed:
        raise ContractViolation(where, f"{value!r} is not one of {', '.join(allowed)}")
    return value


def _unique_list(value: Any, where: str) -> list:
    if not isinstance(value, list):
        raise ContractViolation(where, "must be a list")
    if len({json.dumps(item, sort_keys=True) for item in value}) != len(value):
        raise ContractViolation(where, "lists an item twice")
    return value


def _count(value: Any, where: str, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ContractViolation(where, f"must be an integer >= {minimum}")
    return value


# --- entity types and annotations -------------------------------------------------------------------------

# Normalized from rdf:type, never converted into one another: an owl:AnnotationProperty is an
# annotation_property and a bare rdf:Property an rdf_property — neither ever a datatype_property.
# ``undeclared``: used by the ontology, with no rdf:type at all.
EntityType = Literal["class", "datatype", "object_property", "datatype_property", "annotation_property",
                     "rdf_property", "individual", "undeclared"]
ENTITY_TYPES = get_args(EntityType)
PROPERTY_ENTITY_TYPES = ("object_property", "datatype_property", "annotation_property", "rdf_property")

PropertyCharacteristic = Literal["functional", "inverse_functional", "transitive", "symmetric", "asymmetric",
                                 "reflexive", "irreflexive"]
PROPERTY_CHARACTERISTICS = get_args(PropertyCharacteristic)


class _AnnotationValueBase(TypedDict):
    predicate: str
    value: str
    language: Optional[str]
    datatype: Optional[str]
    fact_key: Optional[str]


AnnotationValueKind = Literal["literal", "iri"]
ANNOTATION_VALUE_KINDS = get_args(AnnotationValueKind)


class AnnotationValue(_AnnotationValueBase, total=False):
    """One asserted annotation, as the ontology states it: never invented, never translated.
    ``fact_key``: the triple's key (``fact_key``), None when there is none. ``value_kind``: ``iri`` when
    the annotation's object is an IRI (``rdfs:seeAlso <...>``) — ``value`` is then that IRI, with no
    language or datatype; absent or ``literal``: a literal's lexical form."""

    value_kind: AnnotationValueKind


DerivedNameMethod = Literal["local_name", "split_local_name"]
DERIVED_NAME_METHODS = get_args(DerivedNameMethod)


class DerivedName(TypedDict):
    """A name computed from the URI (never an annotation, never a label), reproducible by ``method`` in
    ``method_version``."""

    value: str
    method: DerivedNameMethod
    method_version: str


def validate_entity_types(value: Any, where: str = "entity_types", allow_empty: bool = False) -> List[str]:
    _unique_list(value, where)
    if not value and not allow_empty:
        raise ContractViolation(where, "must list at least one entity type")
    for item in value:
        _choice(item, ENTITY_TYPES, where)
    return value


def validate_annotation(value: Any, where: str = "annotation") -> AnnotationValue:
    _keys(value, where, ("predicate", "value", "language", "datatype", "fact_key"), ("value_kind",))
    _iri(value["predicate"], f"{where}.predicate")
    if not isinstance(value["value"], str):
        raise ContractViolation(f"{where}.value", "must be a string")
    if _choice(value.get("value_kind", "literal"), ANNOTATION_VALUE_KINDS, f"{where}.value_kind") == "iri":
        _iri(value["value"], f"{where}.value")
        if value["language"] is not None or value["datatype"] is not None:
            raise ContractViolation(where, "an IRI value has no language and no datatype")
    if value["language"] is not None and not is_language_tag(value["language"]):
        raise ContractViolation(f"{where}.language", f"{value['language']!r} is not a language tag")
    _optional_iri(value["datatype"], f"{where}.datatype")
    if value["language"] is not None and value["datatype"] is not None:
        raise ContractViolation(where, "a language-tagged value has no datatype")
    _optional_fact_key(value["fact_key"], f"{where}.fact_key")
    return value


def validate_derived_name(value: Any, where: str = "derived_name") -> DerivedName:
    _keys(value, where, ("value", "method", "method_version"))
    _text(value["value"], f"{where}.value")
    _choice(value["method"], DERIVED_NAME_METHODS, f"{where}.method")
    _text(value["method_version"], f"{where}.method_version")
    return value


# --- OntologyExpression ---------------------------------------------------------------------------------

ExpressionType = Literal["named_entity", "literal", "union", "intersection", "complement", "one_of",
                         "restriction", "datatype_restriction", "truncated", "cycle_ref", "unsupported"]
EXPRESSION_TYPES = get_args(ExpressionType)
RestrictionType = Literal["some_values_from", "all_values_from", "has_value", "has_self", "min_cardinality",
                          "max_cardinality", "exact_cardinality"]
RESTRICTION_TYPES = get_args(RestrictionType)
CARDINALITY_RESTRICTIONS = ("min_cardinality", "max_cardinality", "exact_cardinality")
TruncationReason = Literal["max_depth", "max_nodes"]
TRUNCATION_REASONS = get_args(TruncationReason)


class NamedEntityExpression(TypedDict):
    expression_type: Literal["named_entity"]
    uri: str
    # A hint from the graph; may be empty.
    entity_types: List[EntityType]


class LiteralExpression(TypedDict):
    expression_type: Literal["literal"]
    lexical_form: str
    datatype: Optional[str]
    language: Optional[str]


class UnionExpression(TypedDict):
    expression_type: Literal["union"]
    # At least two, in RDF list order: a union is never flattened into an operator-less list.
    operands: List["OntologyExpression"]


class IntersectionExpression(TypedDict):
    expression_type: Literal["intersection"]
    operands: List["OntologyExpression"]


class ComplementExpression(TypedDict):
    expression_type: Literal["complement"]
    operand: "OntologyExpression"


class OneOfExpression(TypedDict):
    expression_type: Literal["one_of"]
    # Named entities and/or literals.
    members: List["OntologyExpression"]


class RestrictedProperty(TypedDict):
    uri: str
    inverse: bool


class _RestrictionExpressionBase(TypedDict):
    expression_type: Literal["restriction"]
    on_property: RestrictedProperty
    restriction_type: RestrictionType
    cardinality: Optional[int]
    filler: Optional["OntologyExpression"]


RestrictionQualifier = Literal["on_class", "on_data_range"]
RESTRICTION_QUALIFIERS = get_args(RestrictionQualifier)


class RestrictionExpression(_RestrictionExpressionBase, total=False):
    """``cardinality`` only for the cardinality types; ``filler``: the class or data range of
    some/all_values_from, the value of has_value, a qualification of a cardinality (None: unqualified),
    None for has_self. ``qualifier``: on a qualified cardinality, whether OWL qualified it with
    ``owl:onClass`` or ``owl:onDataRange`` (the RDF says which; a filler alone may not)."""

    qualifier: RestrictionQualifier


class DatatypeFacet(TypedDict):
    facet: str
    value: LiteralExpression


class DatatypeRestrictionExpression(TypedDict):
    expression_type: Literal["datatype_restriction"]
    on_datatype: str
    facets: List[DatatypeFacet]


class TruncatedExpression(TypedDict):
    """A limit was reached here: the structure below is omitted, not absent. ``expression_id``: how to ask
    for it later (None until expressions get ids)."""

    expression_type: Literal["truncated"]
    reason: TruncationReason
    expression_id: Optional[str]
    omitted_node_count: Optional[int]


class CycleRefExpression(TypedDict):
    """A node already visited on this branch: ``expression_id`` names it."""

    expression_type: Literal["cycle_ref"]
    expression_id: str


class UnsupportedExpression(TypedDict):
    """A construct this model does not represent (``construct``: its predicate or form), reported."""

    expression_type: Literal["unsupported"]
    construct: str
    expression_id: Optional[str]


OntologyExpression = Union[NamedEntityExpression, LiteralExpression, UnionExpression, IntersectionExpression,
                           ComplementExpression, OneOfExpression, RestrictionExpression,
                           DatatypeRestrictionExpression, TruncatedExpression, CycleRefExpression,
                           UnsupportedExpression]

# A nesting bound for the validator itself (the producer has its own, smaller, limits).
MAX_VALIDATED_EXPRESSION_DEPTH = 64


def validate_literal(value: Any, where: str = "literal") -> LiteralExpression:
    _keys(value, where, ("expression_type", "lexical_form", "datatype", "language"))
    if value["expression_type"] != "literal":
        raise ContractViolation(f"{where}.expression_type", "must be 'literal'")
    if not isinstance(value["lexical_form"], str):
        raise ContractViolation(f"{where}.lexical_form", "must be a string")
    _optional_iri(value["datatype"], f"{where}.datatype")
    if value["language"] is not None and not is_language_tag(value["language"]):
        raise ContractViolation(f"{where}.language", f"{value['language']!r} is not a language tag")
    if value["language"] is not None and value["datatype"] is not None:
        raise ContractViolation(where, "a language-tagged literal has no datatype")
    return value


def validate_expression(value: Any, where: str = "expression", _depth: int = 0) -> OntologyExpression:
    """The structure of an OntologyExpression, recursively (types, required fields, operand counts)."""
    if _depth > MAX_VALIDATED_EXPRESSION_DEPTH:
        raise ContractViolation(where, "nested too deeply")
    if not isinstance(value, Mapping):
        raise ContractViolation(where, "must be a mapping")
    kind = _choice(value.get("expression_type"), EXPRESSION_TYPES, f"{where}.expression_type")
    nested = lambda item, here: validate_expression(item, here, _depth + 1)  # noqa: E731
    if kind == "named_entity":
        _keys(value, where, ("expression_type", "uri", "entity_types"))
        _iri(value["uri"], f"{where}.uri")
        validate_entity_types(value["entity_types"], f"{where}.entity_types", allow_empty=True)
    elif kind == "literal":
        validate_literal(value, where)
    elif kind in ("union", "intersection"):
        _keys(value, where, ("expression_type", "operands"))
        if not isinstance(value["operands"], list) or len(value["operands"]) < 2:
            raise ContractViolation(f"{where}.operands", f"a {kind} has at least two operands")
        for n, operand in enumerate(value["operands"]):
            nested(operand, f"{where}.operands[{n}]")
    elif kind == "complement":
        _keys(value, where, ("expression_type", "operand"))
        nested(value["operand"], f"{where}.operand")
    elif kind == "one_of":
        _keys(value, where, ("expression_type", "members"))
        if not isinstance(value["members"], list) or not value["members"]:
            raise ContractViolation(f"{where}.members", "an enumeration has at least one member")
        for n, member in enumerate(value["members"]):
            nested(member, f"{where}.members[{n}]")
            if member["expression_type"] not in ("named_entity", "literal"):
                raise ContractViolation(f"{where}.members[{n}]", "a member is a named entity or a literal")
    elif kind == "restriction":
        _validate_restriction(value, where, nested)
    elif kind == "datatype_restriction":
        _keys(value, where, ("expression_type", "on_datatype", "facets"))
        _iri(value["on_datatype"], f"{where}.on_datatype")
        if not isinstance(value["facets"], list) or not value["facets"]:
            raise ContractViolation(f"{where}.facets", "must be a non-empty list")
        for n, facet in enumerate(value["facets"]):
            _keys(facet, f"{where}.facets[{n}]", ("facet", "value"))
            _iri(facet["facet"], f"{where}.facets[{n}].facet")
            validate_literal(facet["value"], f"{where}.facets[{n}].value")
    elif kind == "truncated":
        _keys(value, where, ("expression_type", "reason", "expression_id", "omitted_node_count"))
        _choice(value["reason"], TRUNCATION_REASONS, f"{where}.reason")
        _optional_text(value["expression_id"], f"{where}.expression_id")
        if value["omitted_node_count"] is not None:
            _count(value["omitted_node_count"], f"{where}.omitted_node_count", 1)
    elif kind == "cycle_ref":
        _keys(value, where, ("expression_type", "expression_id"))
        _text(value["expression_id"], f"{where}.expression_id")
    else:  # unsupported
        _keys(value, where, ("expression_type", "construct", "expression_id"))
        _text(value["construct"], f"{where}.construct")
        _optional_text(value["expression_id"], f"{where}.expression_id")
    return value


def validate_restricted_property(value: Any, where: str = "restricted_property") -> RestrictedProperty:
    _keys(value, where, ("uri", "inverse"))
    _iri(value["uri"], f"{where}.uri")
    if not isinstance(value["inverse"], bool):
        raise ContractViolation(f"{where}.inverse", "must be true or false")
    return value


def _validate_restriction(value, where, nested) -> None:
    _keys(value, where, ("expression_type", "on_property", "restriction_type", "cardinality", "filler"),
          ("qualifier",))
    validate_restricted_property(value["on_property"], f"{where}.on_property")
    kind = _choice(value["restriction_type"], RESTRICTION_TYPES, f"{where}.restriction_type")
    if kind in CARDINALITY_RESTRICTIONS:
        _count(value["cardinality"], f"{where}.cardinality")
    elif value["cardinality"] is not None:
        raise ContractViolation(f"{where}.cardinality", f"only a cardinality restriction has one, not {kind}")
    filler = value["filler"]
    if kind in ("some_values_from", "all_values_from", "has_value") and filler is None:
        raise ContractViolation(f"{where}.filler", f"{kind} needs a filler")
    if kind == "has_self" and filler is not None:
        raise ContractViolation(f"{where}.filler", "has_self has no filler")
    if filler is not None:
        nested(filler, f"{where}.filler")
        if kind == "has_value" and filler["expression_type"] not in ("named_entity", "literal"):
            raise ContractViolation(f"{where}.filler", "has_value's filler is a named entity or a literal")
    if "qualifier" in value:
        _choice(value["qualifier"], RESTRICTION_QUALIFIERS, f"{where}.qualifier")
        if kind not in CARDINALITY_RESTRICTIONS or filler is None:
            raise ContractViolation(f"{where}.qualifier", "only a qualified cardinality restriction has one")


# --- declarations and OntologyEntity ------------------------------------------------------------------------

class Declaration(TypedDict):
    """One structural declaration (one rdfs:domain triple, one rdfs:range triple, ...), never merged with
    another: two domain declarations are two Declarations, not a union. ``fact_key`` is None when the
    object has no deterministic key yet (a blank node, in this version)."""

    predicate: str
    expression: OntologyExpression
    fact_key: Optional[str]


def validate_declaration(value: Any, where: str = "declaration") -> Declaration:
    _keys(value, where, ("predicate", "expression", "fact_key"))
    _iri(value["predicate"], f"{where}.predicate")
    validate_expression(value["expression"], f"{where}.expression")
    _optional_fact_key(value["fact_key"], f"{where}.fact_key")
    return value


class OntologyEntity(TypedDict):
    """The canonical, complete catalog record of one term for one ontology snapshot.

    Identity: ``uri`` (full, canonical). An empty list means the ontology asserts nothing of that kind;
    ``deprecated`` None means not asserted. ``labels``, ``aliases`` and ``definitions`` are explicit and
    carry their provenance; ``annotations`` holds every other annotation. Nothing is invented: no label,
    alias, definition or translation that the ontology does not state. ``derived_names`` are computed
    from the URI and are never labels. A requested, possibly partial view is an ``EntityCard``.
    """

    uri: str
    qname: Optional[str]
    entity_types: List[EntityType]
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


ENTITY_FIELDS = ("uri", "qname", "entity_types", "declared_types", "labels", "aliases", "definitions",
                 "annotations", "derived_names", "domain_declarations", "range_declarations", "characteristics",
                 "deprecated")


def _validate_entity_field(field: str, value: Any, where: str) -> None:
    if field == "uri":
        _iri(value, where)
    elif field == "qname":
        _optional_text(value, where)
    elif field == "entity_types":
        validate_entity_types(value, where)
    elif field == "declared_types":
        for n, iri in enumerate(_unique_list(value, where)):
            _iri(iri, f"{where}[{n}]")
    elif field in ("labels", "aliases", "definitions", "annotations"):
        for n, item in enumerate(_unique_list(value, where)):
            validate_annotation(item, f"{where}[{n}]")
    elif field == "derived_names":
        for n, item in enumerate(_unique_list(value, where)):
            validate_derived_name(item, f"{where}[{n}]")
    elif field in ("domain_declarations", "range_declarations"):
        # One Declaration per asserted triple: two independent triples may expand to identical declarations,
        # and both are kept (no uniqueness here, unlike every other list of the record).
        if not isinstance(value, list):
            raise ContractViolation(where, "must be a list")
        for n, item in enumerate(value):
            validate_declaration(item, f"{where}[{n}]")
    elif field == "characteristics":
        for item in _unique_list(value, where):
            _choice(item, PROPERTY_CHARACTERISTICS, where)
    elif field == "deprecated":
        if value is not None and not isinstance(value, bool):
            raise ContractViolation(where, "must be true, false or null (not asserted)")


def validate_entity(value: Any, where: str = "entity") -> OntologyEntity:
    _keys(value, where, ENTITY_FIELDS)
    for field in ENTITY_FIELDS:
        _validate_entity_field(field, value[field], f"{where}.{field}")
    return value


# --- fact_key ------------------------------------------------------------------------------------------

FACT_KEY_VERSION = "fact_key/1"


class FactIri(TypedDict):
    uri: str


class FactLiteral(TypedDict):
    lexical_form: str
    datatype: Optional[str]
    language: Optional[str]


class FactBlankNode(TypedDict):
    blank_node: str


# A fact's object: {"uri"}, {"literal": {...}} — or {"blank_node"}, which has no key in this version.
FactObject = Union[FactIri, Dict[str, FactLiteral], FactBlankNode]


def fact_key(subject: str, predicate: str, obj: Mapping[str, Any]) -> Optional[str]:
    """``fk:<sha256>`` of one simple RDF fact: an IRI subject, an IRI predicate and an IRI (``{"uri"}``) or
    literal (``{"literal": {"lexical_form", "datatype", "language"}}``) object.

    The hashed text is the compact JSON array
    ``["fact_key/1", subject, predicate, ["iri", uri]]`` or
    ``["fact_key/1", subject, predicate, ["literal", lexical_form, datatype or "", language or ""]]``
    (UTF-8, no spaces): the "iri"/"literal" tag keeps an IRI and a literal with the same text apart.
    Literals are compared as written: a missing datatype is not xsd:string, and the language tag is
    lower-cased (RDF compares tags case-insensitively).

    Blank nodes have no key in this version: a ``{"blank_node": ...}`` object or a ``_:`` subject returns
    None — documented absence, never a guess. Anything else malformed raises ContractViolation."""
    if isinstance(subject, str) and subject.startswith("_:"):
        return None
    _iri(subject, "fact.subject")
    _iri(predicate, "fact.predicate")
    if not isinstance(obj, Mapping) or len(obj) != 1:
        raise ContractViolation("fact.object", 'must be {"uri"}, {"literal"} or {"blank_node"}')
    if "blank_node" in obj:
        return None
    if "uri" in obj:
        term = ["iri", _iri(obj["uri"], "fact.object.uri")]
    elif "literal" in obj:
        literal = _keys(obj["literal"], "fact.object.literal", ("lexical_form",), ("datatype", "language"))
        if not isinstance(literal["lexical_form"], str):
            raise ContractViolation("fact.object.literal.lexical_form", "must be a string")
        datatype = _optional_iri(literal.get("datatype"), "fact.object.literal.datatype")
        language = literal.get("language")
        if language is not None and not is_language_tag(language):
            raise ContractViolation("fact.object.literal.language", f"{language!r} is not a language tag")
        if language is not None and datatype is not None:
            raise ContractViolation("fact.object.literal", "a language-tagged literal has no datatype")
        term = ["literal", literal["lexical_form"], datatype or "", (language or "").lower()]
    else:
        raise ContractViolation("fact.object", 'must be {"uri"}, {"literal"} or {"blank_node"}')
    text = json.dumps([FACT_KEY_VERSION, subject, predicate, term], ensure_ascii=False, separators=(",", ":"))
    return "fk:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


_FACT_KEY = re.compile(r"fk:[0-9a-f]{64}")


def _optional_fact_key(value: Any, where: str) -> Optional[str]:
    if value is not None and (not isinstance(value, str) or not _FACT_KEY.fullmatch(value)):
        raise ContractViolation(where, f"{value!r} is not a fact key (fk:<sha256>)")
    return value
