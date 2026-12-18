"""The Semantic IR contract: which structures the IR has, and a structural validator for them.

The Semantic IR (``state.SemanticExpression``) states what a constraint means, independently of SHACL; this
module is where its structure is written down once: the kinds, each kind's fields, and the closed vocabularies
its fields take. ``validate_semantic_expression`` / ``validate_semantic_constraint`` answer "is this a
well-formed Semantic IR?" deterministically and raise ``SemanticIRError`` (with the expression path of the
offending node) otherwise. They validate structure and contract — field presence, operand types and counts,
IRIs, literal forms, logical arity, where an empty path may stand — never meaning: no ontology, no text, no
theorem proving, no authorization (which terms a meaning may name is the Grounder's input).

What the IR represents is not what the rest of the pipeline implements: a valid IR may hold a construct the
Grounder does not emit yet or the Core lowering does not compile yet; the planner says so explicitly
(``core_lowering_unavailable``: a compiler capability gap, never a reroute). What the IR cannot represent has no kind here, and an unknown kind is refused: there
is no catch-all. COMPLEX_CONDITION is the one free-text kind, and only as the root of a DIRECT_SYNTHESIS_REQUIRED
meaning (``complex_root=True``), never inside a GROUNDED one.

The constraint registry (``constraint_registry``) stays the source of truth for the semantic taxonomy (types,
families, context profiles, planner hints, possible SHACL); ``registry_classification.classify`` maps every IR
construct listed here onto it.
"""

from __future__ import annotations

import re
from typing import Any, FrozenSet, Mapping, Tuple, get_args

from text2shacl.text.literal_forms import lexically_valid
from text2shacl.workflows.state import (
    DATATYPE_NAMES,
    NODE_KINDS,
    TARGET_KINDS,
    VALUE_DATATYPE_NAMES,
    ComparisonOperator,
    LogicalOperator,
)

COMPARISON_OPERATORS = get_args(ComparisonOperator)
LOGICAL_OPERATORS = get_args(LogicalOperator)
VALUE_KINDS = ("CLASS", "DATATYPE", "NODE_KIND")
# The field a VALUE_TYPE carries for each value_kind (and only that one).
VALUE_KIND_FIELDS = {"CLASS": "class_iri", "DATATYPE": "datatype", "NODE_KIND": "node_kind"}

# kind -> (required fields, optional fields), beside "kind" and the provenance annotations.
IR_FIELDS: Mapping[str, Tuple[FrozenSet[str], FrozenSet[str]]] = {
    "CARDINALITY": (frozenset({"path"}), frozenset({"min_count", "max_count"})),
    "VALUE_TYPE": (frozenset({"path", "value_kind"}), frozenset(VALUE_KIND_FIELDS.values())),
    "VALUE_IN": (frozenset({"path", "values"}), frozenset()),
    "REQUIRED_VALUE": (frozenset({"path", "value"}), frozenset()),
    "COMPARISON": (frozenset({"path", "operator"}), frozenset({"right_literal", "right_path"})),
    "STRING_FORM": (frozenset({"path"}), frozenset({"pattern", "min_length", "max_length"})),
    "LOGICAL": (frozenset({"operator", "operands"}), frozenset()),
    "IF_THEN": (frozenset({"condition", "consequence"}), frozenset()),
    "EVERY_VALUE": (frozenset({"path", "condition"}), frozenset()),
    "CLOSED": (frozenset({"declared_properties", "ignored_properties"}), frozenset()),
    "COMPLEX_CONDITION": (frozenset({"condition_text", "mentioned_entities", "mentioned_properties"}),
                          frozenset({"values"})),
}
IR_KINDS = tuple(IR_FIELDS)
# What every node may carry about where it comes from (never part of the meaning).
ANNOTATION_FIELDS = frozenset({"mention_ids", "supporting_fact_ids"})
_STEP_REQUIRED, _STEP_OPTIONAL = frozenset({"property_iri", "inverse"}), frozenset({"mention_id", "supporting_fact_ids"})
_LITERAL_KEYS = frozenset({"lexical_form", "datatype"})
# An absolute IRI, structurally (RFC 3987): the rules of the request values' IRI check, kept here so the IR contract
# depends on no reader of request values.
_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")
_IRI_FORBIDDEN = re.compile(r'[\s\x00-\x20<>"{}|\\^`\x7f-\x9f]')
_BAD_PERCENT = re.compile(r"%(?![0-9A-Fa-f]{2})")
_AUTHORITY_SCHEMES = {"http", "https", "ftp", "ftps", "ws", "wss"}

ERROR_CODES = ("unknown_kind", "missing_field", "unexpected_field", "invalid_field", "invalid_path", "invalid_value",
               "invalid_literal", "invalid_iri", "invalid_logical_structure", "misplaced_complex_condition")


class SemanticIRError(ValueError):
    """A structure that is not well-formed Semantic IR: ``code`` (one of ERROR_CODES) and the expression path
    ("$", "$.operands[1]", "$.condition", ...) of the node it is about."""

    def __init__(self, code: str, expression_path: str, message: str):
        super().__init__(f"{expression_path}: {message}")
        self.code = code
        self.expression_path = expression_path


def is_iri(value: Any) -> bool:
    """An absolute IRI: a scheme, ``:`` and a non-empty rest; no space, control or character an IRI excludes;
    well-formed percent escapes; for the web schemes, ``//`` and a host. No normalization."""
    if not isinstance(value, str):
        return False
    scheme, colon, rest = value.partition(":")
    if not colon or not _SCHEME.fullmatch(scheme) or not rest:
        return False
    if _IRI_FORBIDDEN.search(value) or _BAD_PERCENT.search(value):
        return False
    if scheme.lower() in _AUTHORITY_SCHEMES:
        if not rest.startswith("//"):
            return False
        host = re.split(r"[/?#]", rest[2:], maxsplit=1)[0].rsplit("@", 1)[-1]
        if not host or host.startswith(":"):
            return False
    return True


def validate_semantic_expression(expression: Any, *, complex_root: bool = False) -> None:
    """Raise SemanticIRError unless ``expression`` is a well-formed Semantic IR expression. ``complex_root``:
    the expression is the meaning of a DIRECT_SYNTHESIS_REQUIRED grounding, so its root may be a
    COMPLEX_CONDITION (and only its root)."""
    _Validator().node(expression, "$", complex_root)


def validate_semantic_constraint(constraint: Any, *, complex_root: bool = False) -> None:
    """Raise SemanticIRError unless ``constraint`` is a well-formed SemanticConstraint: a constraint id, a
    focus (an IRI and a target kind, as the Target Selector decided them), a valid expression and provenance."""
    if not isinstance(constraint, Mapping):
        raise SemanticIRError("invalid_field", "constraint", "a SemanticConstraint is a mapping")
    for field in ("constraint_id", "focus", "expression", "provenance"):
        if field not in constraint:
            raise SemanticIRError("missing_field", "constraint", f"a SemanticConstraint has {field}")
    if not isinstance(constraint["constraint_id"], str) or not constraint["constraint_id"]:
        raise SemanticIRError("invalid_field", "constraint", "constraint_id is a non-empty string")
    focus = constraint["focus"]
    if not isinstance(focus, Mapping) or not is_iri(focus.get("entity_iri")):
        raise SemanticIRError("invalid_iri", "focus", "the focus is a mapping whose entity_iri is an IRI")
    if focus.get("target_kind") not in TARGET_KINDS:
        raise SemanticIRError("invalid_field", "focus", f"target_kind is one of {', '.join(TARGET_KINDS)}")
    if not isinstance(constraint["provenance"], Mapping):
        raise SemanticIRError("invalid_field", "provenance", "provenance is a mapping")
    validate_semantic_expression(constraint["expression"], complex_root=complex_root)


class _Validator:
    def node(self, node: Any, at: str, complex_root: bool = False) -> None:
        if not isinstance(node, Mapping):
            raise SemanticIRError("invalid_field", at, "an expression is a mapping")
        kind = node.get("kind")
        if not isinstance(kind, str) or kind not in IR_FIELDS:
            raise SemanticIRError("unknown_kind", at, f"unknown expression kind {kind!r}; the IR has "
                                                      f"{', '.join(IR_KINDS)}")
        if kind == "COMPLEX_CONDITION" and not complex_root:
            raise SemanticIRError("misplaced_complex_condition", at, "a COMPLEX_CONDITION is only the root of a "
                                                                     "DIRECT_SYNTHESIS_REQUIRED meaning")
        required, optional = IR_FIELDS[kind]
        fields = set(node) - {"kind"}
        missing = sorted(required - fields)
        if missing:
            raise SemanticIRError("missing_field", at, f"a {kind} has {', '.join(missing)}")
        unexpected = sorted(fields - required - optional - ANNOTATION_FIELDS)
        if unexpected:
            raise SemanticIRError("unexpected_field", at, f"a {kind} has no {', '.join(unexpected)}")
        for annotation in ANNOTATION_FIELDS & fields:
            self.strings(node[annotation], at, annotation)
        getattr(self, kind.lower())(node, at)

    # -- kinds --------------------------------------------------------------------------------------------------

    def cardinality(self, node, at):
        self.path(node["path"], at)
        low, high = (self.count(node, field, at) for field in ("min_count", "max_count"))
        if low is None and high is None:
            raise SemanticIRError("missing_field", at, "a CARDINALITY has min_count and/or max_count")
        if low is not None and high is not None and low > high:
            raise SemanticIRError("invalid_field", at, f"min_count {low} is above max_count {high}")

    def value_type(self, node, at):
        self.path(node["path"], at, allow_empty=True)  # the empty path: the node itself (the focus, or a value)
        value_kind = node["value_kind"]
        if value_kind not in VALUE_KINDS:
            raise SemanticIRError("invalid_field", at, f"value_kind is one of {', '.join(VALUE_KINDS)}")
        own = VALUE_KIND_FIELDS[value_kind]
        others = sorted(set(VALUE_KIND_FIELDS.values()) & set(node) - {own})
        if own not in node or others:
            raise SemanticIRError("invalid_field", at, f"a VALUE_TYPE {value_kind} carries {own} and no "
                                                       f"{', '.join(others) or 'other value-kind field'}")
        value = node[own]
        if value_kind == "CLASS" and not is_iri(value):
            raise SemanticIRError("invalid_iri", at, f"class_iri {value!r} is not an IRI")
        if value_kind == "DATATYPE" and value not in VALUE_DATATYPE_NAMES:
            raise SemanticIRError("invalid_field", at, f"datatype {value!r} is not one of "
                                                       f"{', '.join(VALUE_DATATYPE_NAMES)}")
        if value_kind == "NODE_KIND" and value not in NODE_KINDS:
            raise SemanticIRError("invalid_field", at, f"node_kind {value!r} is not one of {', '.join(NODE_KINDS)}")

    def value_in(self, node, at):
        self.path(node["path"], at)
        values = node["values"]
        if not isinstance(values, list) or not values:
            raise SemanticIRError("invalid_field", at, "VALUE_IN values is a non-empty list of RDF terms")
        for value in values:
            self.value(value, at)

    def required_value(self, node, at):
        self.path(node["path"], at)
        self.value(node["value"], at)

    def comparison(self, node, at):
        self.path(node["path"], at)
        if node["operator"] not in COMPARISON_OPERATORS:
            raise SemanticIRError("invalid_field", at, f"operator is one of {' '.join(COMPARISON_OPERATORS)}")
        sides = [side for side in ("right_literal", "right_path") if side in node]
        if not sides:
            raise SemanticIRError("missing_field", at, "a COMPARISON has right_literal or right_path")
        if len(sides) == 2:
            raise SemanticIRError("invalid_field", at, "a COMPARISON has right_literal or right_path, not both")
        if sides == ["right_literal"]:
            self.literal(node["right_literal"], at)
        else:
            self.path(node["right_path"], at)

    def string_form(self, node, at):
        self.path(node["path"], at)
        if not {"pattern", "min_length", "max_length"} & set(node):
            raise SemanticIRError("missing_field", at, "a STRING_FORM has a pattern, min_length or max_length")
        if "pattern" in node:
            pattern = node["pattern"]
            if not isinstance(pattern, str) or not pattern:
                raise SemanticIRError("invalid_field", at, "a pattern is a non-empty string")
            try:  # the same acceptance as the Grounder's reading of a pattern
                re.compile(pattern)
            except (re.error, RecursionError, OverflowError) as exc:
                raise SemanticIRError("invalid_field", at, f"the pattern is not a regular expression ({exc})")
        # min_length above max_length is unsatisfiable, not malformed: it stays representable (the Grounder's
        # reading accepts it), unlike a CARDINALITY's min above max, which that reading already refuses.
        for field in ("min_length", "max_length"):
            self.count(node, field, at)

    def logical(self, node, at):
        operator, operands = node["operator"], node["operands"]
        if operator not in LOGICAL_OPERATORS:
            raise SemanticIRError("invalid_field", at, f"operator is one of {', '.join(LOGICAL_OPERATORS)}")
        if not isinstance(operands, list):
            raise SemanticIRError("invalid_field", at, "operands is a list of expressions")
        if (operator == "NOT") != (len(operands) == 1) or len(operands) == 0:
            raise SemanticIRError("invalid_logical_structure", at, f"NOT takes one operand, AND / OR / XOR two or "
                                                                   f"more; {operator} has {len(operands)}")
        for n, operand in enumerate(operands):
            self.node(operand, f"{at}.operands[{n}]")

    def if_then(self, node, at):
        self.node(node["condition"], f"{at}.condition")
        self.node(node["consequence"], f"{at}.consequence")

    def every_value(self, node, at):
        self.path(node["path"], at)
        if not isinstance(node["condition"], Mapping):
            raise SemanticIRError("invalid_field", at, "EVERY_VALUE has one condition, an expression")
        self.node(node["condition"], f"{at}.condition")

    def closed(self, node, at):
        declared = self.iris(node["declared_properties"], at, "declared_properties")
        ignored = self.iris(node["ignored_properties"], at, "ignored_properties")
        both = sorted(set(declared) & set(ignored))
        if both:
            raise SemanticIRError("invalid_field", at, f"{', '.join(both)} is declared and ignored")

    def complex_condition(self, node, at):
        text = node["condition_text"]
        if not isinstance(text, str) or not text.strip():
            raise SemanticIRError("invalid_field", at, "condition_text is a non-empty string")
        entities = self.iris(node["mentioned_entities"], at, "mentioned_entities")
        properties = self.iris(node["mentioned_properties"], at, "mentioned_properties")
        if not entities and not properties:
            raise SemanticIRError("missing_field", at, "a COMPLEX_CONDITION lists the terms it involves")
        if "values" in node:
            if not isinstance(node["values"], list):
                raise SemanticIRError("invalid_field", at, "values is a list of RDF terms")
            for value in node["values"]:
                self.value(value, at)

    # -- fields -------------------------------------------------------------------------------------------------

    @staticmethod
    def count(node, field, at):
        """An optional count: absent, or a non-negative integer (a present null is not an absent bound)."""
        if field not in node:
            return None
        value = node[field]
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise SemanticIRError("invalid_field", at, f"{field} is a non-negative integer, not {value!r}")
        return value

    @staticmethod
    def strings(value, at, field):
        if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            raise SemanticIRError("invalid_field", at, f"{field} is a list of strings")

    @staticmethod
    def iris(value, at, field):
        if not isinstance(value, list):
            raise SemanticIRError("invalid_field", at, f"{field} is a list of IRIs")
        for item in value:
            if not is_iri(item):
                raise SemanticIRError("invalid_iri", at, f"{field}: {item!r} is not an IRI")
        if len(set(value)) != len(value):
            raise SemanticIRError("invalid_field", at, f"{field} lists an IRI twice")
        return value

    @staticmethod
    def path(path, at, allow_empty=False):
        if not isinstance(path, Mapping) or set(path) != {"steps"} or not isinstance(path["steps"], list):
            raise SemanticIRError("invalid_path", at, 'a path is {"steps": [...]}')
        if not path["steps"] and not allow_empty:
            raise SemanticIRError("invalid_path", at, "only a VALUE_TYPE tests the node itself: this path has steps")
        for n, step in enumerate(path["steps"], start=1):
            if not isinstance(step, Mapping) or not _STEP_REQUIRED <= set(step) <= _STEP_REQUIRED | _STEP_OPTIONAL:
                raise SemanticIRError("invalid_path", at, f"step {n} is {{property_iri, inverse, mention_id?, "
                                                          f"supporting_fact_ids?}}")
            if not is_iri(step["property_iri"]):
                raise SemanticIRError("invalid_path", at, f"step {n}: property_iri is not an IRI")
            if not isinstance(step["inverse"], bool):
                raise SemanticIRError("invalid_path", at, f"step {n}: inverse is true or false")
            if step.get("mention_id") is not None and not isinstance(step["mention_id"], str):
                raise SemanticIRError("invalid_path", at, f"step {n}: mention_id is a string or null")
            if "supporting_fact_ids" in step:
                _Validator.strings(step["supporting_fact_ids"], at, f"step {n} supporting_fact_ids")

    @staticmethod
    def literal(literal, at):
        if not isinstance(literal, Mapping) or set(literal) != _LITERAL_KEYS:
            raise SemanticIRError("invalid_literal", at, "a literal is exactly {lexical_form, datatype}")
        form, datatype = literal["lexical_form"], literal["datatype"]
        if datatype not in DATATYPE_NAMES:
            raise SemanticIRError("invalid_literal", at, f"a literal's datatype is one of {', '.join(DATATYPE_NAMES)}"
                                                         f", not {datatype!r}")
        if not isinstance(form, str) or not lexically_valid(form, datatype):
            raise SemanticIRError("invalid_literal", at, f"{form!r} is not a valid {datatype}")

    @staticmethod
    def value(value, at):
        """A SemanticValue: an IRI {iri} or a literal {lexical_form, datatype}, told apart by their keys."""
        if not isinstance(value, Mapping):
            raise SemanticIRError("invalid_value", at, f"a value is {{iri}} or {{lexical_form, datatype}}, "
                                                       f"not {value!r}")
        if "iri" in value:
            if set(value) != {"iri"}:
                raise SemanticIRError("invalid_value", at, "an IRI value is exactly {iri}")
            if not is_iri(value["iri"]):
                raise SemanticIRError("invalid_iri", at, f"{value['iri']!r} is not an IRI")
            return
        if set(value) != _LITERAL_KEYS:
            raise SemanticIRError("invalid_value", at, "a literal value is exactly {lexical_form, datatype}")
        _Validator.literal(value, at)

