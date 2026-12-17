"""Where a grounded Semantic IR fits the constraint registry.

Pure code over an already validated ``SemanticConstraint``: no model, no graph.
One node can need several registry types — a CARDINALITY with min < max is a
minimum- and a maximum-cardinality — so a constraint gets a list of type uses,
each pointing at the part of the expression it describes. The registry YAML
stays the source of truth for what a type is and which context profiles it
needs; this module only maps the IR's kinds to registry ids.
"""

from __future__ import annotations

from typing import List

from text2shacl.shacl.constraint_registry import ConstraintRegistry
from text2shacl.workflows.state import (
    ConstraintTypeClassification,
    ConstraintTypeUse,
    SemanticConstraint,
    SemanticExpression,
)

_VALUE_TYPE = {"CLASS": "class-membership", "DATATYPE": "datatype", "NODE_KIND": "node-kind"}
# COMPARISON is universal over the value nodes: "= literal" means every value
# is that one (a singleton enumeration, not required-value, which only asks
# that it occur), "!= literal" that it never occurs.
_LITERAL_COMPARISON = {
    ">": "minimum-exclusive", ">=": "minimum-inclusive",
    "<": "maximum-exclusive", "<=": "maximum-inclusive",
    "=": "explicit-enumeration", "!=": "prohibited-value",
}
# Path comparisons are universal over the pairs of existing values (see
# SemanticExpression). "path = path" is then not the registry's
# property-equality (equal value sets), so it falls back; "path != path" is
# exactly property-disjointness (no shared term).
_PATH_COMPARISON = {
    "<": "property-less-than", "<=": "property-less-than-or-equal",
    ">": "property-greater-than", ">=": "property-greater-than-or-equal",
    "!=": "property-disjointness", "=": "complex-graph-condition",
}
_STRING_FORM = (("pattern", "pattern"), ("min_length", "minimum-length"), ("max_length", "maximum-length"))
_LOGICAL = {"AND": "conjunction", "OR": "disjunction", "XOR": "exclusive-disjunction", "NOT": "negation"}

# Every registry id the mapping can produce, checked against the registry
# before any constraint is classified.
REGISTRY_TYPE_IDS = frozenset({
    "minimum-cardinality", "maximum-cardinality", "exact-cardinality", "explicit-enumeration",
    "required-value", "conditional-constraint", *_VALUE_TYPE.values(), *_LITERAL_COMPARISON.values(),
    *_PATH_COMPARISON.values(), *(type_id for _, type_id in _STRING_FORM), *_LOGICAL.values(),
    "complex-graph-condition", "shape-conformance", "closed-shape",
})


def classify(constraint: SemanticConstraint, registry: ConstraintRegistry) -> ConstraintTypeClassification:
    """The registry type uses of a grounded constraint and the context profiles they need."""
    uses = _uses(constraint["expression"], "$")
    return {
        "constraint_id": constraint["constraint_id"],
        "type_uses": uses,
        "context_profiles": list(registry.context_profiles_for_types(use["type_id"] for use in uses)),
    }


def _use(type_id: str, expression_path: str, role: str) -> ConstraintTypeUse:
    return {"type_id": type_id, "expression_path": expression_path, "role": role}


def _uses(node: SemanticExpression, at: str) -> List[ConstraintTypeUse]:
    """A node's own uses (its fields in a fixed order), then its children's: preorder."""
    kind = node["kind"]
    if kind == "CARDINALITY":
        low, high = node.get("min_count"), node.get("max_count")
        if low is not None and low == high:
            return [_use("exact-cardinality", at, "min_count+max_count")]
        return ([_use("minimum-cardinality", f"{at}.min_count", "min_count")] if low is not None else []) + \
               ([_use("maximum-cardinality", f"{at}.max_count", "max_count")] if high is not None else [])
    if kind == "VALUE_TYPE":
        return [_use(_VALUE_TYPE[node["value_kind"]], at, "expression")]
    if kind == "VALUE_IN":
        return [_use("explicit-enumeration", at, "expression")]
    if kind == "REQUIRED_VALUE":
        # Existential over the value nodes: the term occurs, others may too.
        return [_use("required-value", at, "expression")]
    if kind == "COMPARISON":
        operator = node["operator"]
        if "right_literal" in node:
            return [_use(_LITERAL_COMPARISON[operator], at,
                         "singleton_enumeration" if operator == "=" else "literal_comparison")]
        return [_use(_PATH_COMPARISON[operator], at,
                     "scalar_path_equality_not_set_equality" if operator == "=" else "path_comparison")]
    if kind == "STRING_FORM":
        return [_use(type_id, f"{at}.{field}", field) for field, type_id in _STRING_FORM if field in node]
    if kind == "LOGICAL":
        return [_use(_LOGICAL[node["operator"]], at, "expression")] + [
            use for n, operand in enumerate(node["operands"]) for use in _uses(operand, f"{at}.operands[{n}]")]
    if kind == "COMPLEX_CONDITION":
        # The registry's semantic fallback: no more specific type applies.
        return [_use("complex-graph-condition", at, "expression")]
    if kind == "IF_THEN":
        return [_use("conditional-constraint", at, "expression"),
                *_uses(node["condition"], f"{at}.condition"), *_uses(node["consequence"], f"{at}.consequence")]
    if kind == "EVERY_VALUE":
        # Each value conforms to the condition (sh:node's meaning); the condition's own uses follow.
        return [_use("shape-conformance", at, "expression"), *_uses(node["condition"], f"{at}.condition")]
    if kind == "CLOSED":
        # Closedness, never a cardinality: no property's maxCount 0 says "no other property".
        return [_use("closed-shape", at, "expression")]
    raise ValueError(f"no registry mapping for expression kind {kind!r}")
