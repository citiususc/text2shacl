"""Plan deterministic generation routes for grounded meanings."""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Callable, Dict, List, Optional, Tuple

from text2shacl.inference.calls import provenance as call_provenance
from text2shacl.shacl.constraint_registry import ConstraintRegistry, default_constraint_registry
from text2shacl.shacl.generation_guidance import planning_guidance, sha256_text
from text2shacl.runtime.log import logger
from text2shacl.workflows.base import Agent
from text2shacl.inference.agent_io import PROMPTS_DIR, CountedModel, ask_json
from text2shacl.inference.prompts import load_prompt_from_json
from text2shacl.understanding.grounding.registry_classification import classify
from text2shacl.generation.sparql.compiler import sparql_compilation_gap
from text2shacl.shacl.target_specs import target_spec
from text2shacl.semantic_ir.models import SemanticIRError, validate_semantic_constraint
from text2shacl.workflows.state import (
    NODE_KIND_IRIS,
    PRODUCTION_IMPLEMENTATION_PREFERENCES,
    VALUE_DATATYPE_IRIS,
    CapabilityResult,
    ConstraintPlan,
    ConstraintPlanningError,
    CoreShapePlan,
    GenerationPreferences,
    WorkflowState,
    PlanningReason,
    PlanningResult,
    PlanningRoute,
    SemanticRouteFamily,
    is_iri_value,
    literal_datatype_iri,
)

AUTO: GenerationPreferences = {"implementation_preference": "AUTO"}

_LEAF_CODES = {"CARDINALITY": "core_cardinality", "VALUE_TYPE": "core_value_type",
               "VALUE_IN": "core_enumeration", "REQUIRED_VALUE": "core_required_value",
               "STRING_FORM": "core_string_form"}
_LITERAL_RANGES = {">": "MIN_EXCLUSIVE", ">=": "MIN_INCLUSIVE", "<": "MAX_EXCLUSIVE", "<=": "MAX_INCLUSIVE"}
# path-to-path comparisons Core can express: the component, and whether the
# sides swap (A > B is B < A). The compared property (the component's parameter)
# must then be a single forward property; the other side becomes the shape's path.
# "!=" over all value pairs is disjointness: sh:disjoint, checked with pySHACL.
_PATH_COMPARISONS = {"<": ("LESS_THAN", False), "<=": ("LESS_THAN_OR_EQUALS", False),
                     ">": ("LESS_THAN", True), ">=": ("LESS_THAN_OR_EQUALS", True),
                     "!=": ("DISJOINT", False)}
_LOGICAL_OPERATORS = {"AND": "AND", "OR": "OR", "XOR": "XONE", "NOT": "NOT"}
_COMPONENT_FIELDS = ("min_count", "max_count", "pattern", "min_length", "max_length")
# The SHACL term each planned construct will be written as, to cross-check the
# registry's possible_shacl.
_SHACL_TERMS = {
    "MIN_COUNT": "sh:minCount", "MAX_COUNT": "sh:maxCount", "CLASS": "sh:class", "DATATYPE": "sh:datatype",
    "NODE_KIND": "sh:nodeKind", "NODE": "sh:node", "CLOSED": "sh:closed",
    "IN": "sh:in", "PATTERN": "sh:pattern", "MIN_LENGTH": "sh:minLength", "MAX_LENGTH": "sh:maxLength",
    "MIN_EXCLUSIVE": "sh:minExclusive", "MIN_INCLUSIVE": "sh:minInclusive", "MAX_EXCLUSIVE": "sh:maxExclusive",
    "MAX_INCLUSIVE": "sh:maxInclusive", "LESS_THAN": "sh:lessThan", "LESS_THAN_OR_EQUALS": "sh:lessThanOrEquals",
    "DISJOINT": "sh:disjoint",
    "HAS_VALUE": "sh:hasValue", "NOT": "sh:not", "AND": "sh:and", "OR": "sh:or", "XONE": "sh:xone",
}


class PlanningFailure(Exception):
    """An operational failure: the input contradicts itself or the planner. ``route``: for a stop of a valid
    meaning (core_lowering_unavailable / structured_lowering_unavailable), the route it was planned for."""

    def __init__(self, error_type: str, message: str, route: Optional[PlanningRoute] = None):
        super().__init__(message)
        self.type = error_type
        self.route = route


class NotCoreExpressible(Exception):
    """Raised by ``lower_to_core`` for a node Core cannot implement exactly."""

    def __init__(self, expression_path: str, code: str):
        super().__init__(f"{expression_path}: {code}")
        self.expression_path = expression_path
        self.code = code


class CoreLoweringUnavailable(Exception):
    """Raised by ``lower_to_core`` for a SHACL Core construct the lowering does not implement yet: a compiler
    capability gap, never a reason to read the meaning as non-Core or to synthesize it."""

    def __init__(self, gap: str):
        super().__init__(gap)
        self.gap = gap


# The planner's compiler capability stops — a valid structured meaning whose deterministic implementation
# does not exist yet. Each is the constraint's final technical diagnosis until that implementation exists: never
# Direct, never a HITL draft, never a semantic review. Only core_lowering_unavailable is produced: a
# A missing deterministic lowering stops the structured route before generation.
LOWERING_UNAVAILABLE = frozenset({"core_lowering_unavailable", "structured_lowering_unavailable"})


def _unlowered(node, at: str) -> Optional[str]:
    """The Core lowering's own capability, declared once: what ``lower_to_core`` cannot write for this node
    (never its children), as "path: what", or None. Representable is not compiled, and Core is not compiled
    either: a SHACL Core meaning (``_analyze``) the lowering had no component for was a gap here.
    The lowering writes every Core construct of the IR; what remains is a value the IR names
    without the code-controlled IRI the lowering writes (a datatype or node kind added to the IR alone)."""
    kind = node["kind"]
    if kind == "VALUE_TYPE" and node["value_kind"] == "DATATYPE" and node["datatype"] not in VALUE_DATATYPE_IRIS:
        return f"{at}: VALUE_TYPE DATATYPE {node['datatype']}"
    if kind == "VALUE_TYPE" and node["value_kind"] == "NODE_KIND" and node["node_kind"] not in NODE_KIND_IRIS:
        return f"{at}: VALUE_TYPE NODE_KIND {node['node_kind']}"
    return None


def _children(node, at: str):
    kind = node["kind"]
    found = [(o, f"{at}.operands[{n}]") for n, o in enumerate(node.get("operands") or ())]
    found += [(node[key], f"{at}.{key}") for key in ("condition", "consequence") if kind == "IF_THEN"]
    found += [(node["condition"], f"{at}.condition")] if kind == "EVERY_VALUE" else []
    return found


def _first_gap(constraint, own) -> Optional[str]:
    """The first node (preorder) for which ``own(node, at)`` names a gap, recursively through every child."""

    def walk(node, at):
        return own(node, at) or next(
            (found for child, where in _children(node, at) for found in [walk(child, where)] if found), None)

    return walk(constraint["expression"], "$")


def core_lowering_gap(constraint) -> Optional[str]:
    """Whether the current Core lowering implements every construct of a valid Semantic IR: None when it does,
    else the first construct (preorder) it does not, as "path: what". Compiler capability only — independent of
    the semantic route family (``semantic_route_family``): a SHACL Core meaning may have a gap here. Recursive: an
    EVERY_VALUE, LOGICAL or IF_THEN is lowerable only with every node beneath it."""
    return _first_gap(constraint, lambda node, at: _unlowered(node, at))


def structured_lowering_gap(constraint) -> Optional[str]:
    """For a structured non-Core meaning: the deterministic SPARQL lowering's capability — the first
    construct (preorder) the SPARQL compiler declares it does not compile (``sparql_compilation_gap``), else None.
    One source of truth: the compiler's own declaration, never the Core lowering's and never a run of the compiler.
    A gap here stops this structured route before generation."""
    return sparql_compilation_gap(constraint)


def _reason(code, at, type_id=None, detail=None) -> PlanningReason:
    return {"code": code, "expression_path": at, "registry_type_id": type_id, "detail": detail}


def _node_of(expression_path: str) -> str:
    """The node a type use belongs to: "$.operands[0].min_count" -> "$.operands[0]"."""
    head, _, last = expression_path.rpartition(".")
    return head if last in _COMPONENT_FIELDS else expression_path


def _uses_by_node(classification) -> Dict[str, list]:
    index: Dict[str, list] = {}
    for use in classification["type_uses"]:
        index.setdefault(_node_of(use["expression_path"]), []).append(use)
    return index


def _single_forward(path) -> bool:
    return len(path["steps"]) == 1 and not path["steps"][0]["inverse"]


# -- capability ------------------------------------------------------------------

def _analyze(constraint, classification) -> Tuple[CapabilityResult, Dict[str, bool]]:
    uses = _uses_by_node(classification)
    reasons: List[PlanningReason] = []
    node_core: Dict[str, bool] = {}

    def visit(node, at) -> bool:
        def note(code, detail=None):
            for use in uses.get(at) or [None]:
                reasons.append(_reason(code, at, use and use["type_id"], detail))

        kind = node["kind"]
        if kind in _LEAF_CODES:
            note(_LEAF_CODES[kind])
            core = True
        elif kind == "COMPARISON" and "right_literal" in node:
            operator = node["operator"]
            note("core_literal_range" if operator in _LITERAL_RANGES else
                 "core_singleton_enumeration" if operator == "=" else "core_prohibited_value")
            core = True
        elif kind == "COMPARISON":
            operator = node["operator"]
            if operator == "=":
                note("sparql_scalar_path_equality",
                     "every value pair must be equal; sh:equals compares value sets")
                core = False
            else:
                _, swap = _PATH_COMPARISONS[operator]
                compared = node["path"] if swap else node["right_path"]
                core = _single_forward(compared)
                if core:
                    note("core_property_disjointness" if operator == "!=" else "core_property_comparison")
                    if swap:
                        reasons.append(_reason("comparison_orientation_swap", at, None,
                                               f"A {operator} B is written as B {'<' if operator == '>' else '<='} A"))
                else:
                    note("sparql_complex_comparison_lhs" if swap else "sparql_complex_comparison_rhs",
                         f"the compared property must be one forward property, not "
                         f"{len(compared['steps'])} step(s){' with an inverse' if any(s['inverse'] for s in compared['steps']) else ''}")
        elif kind == "LOGICAL":
            results = [visit(operand, f"{at}.operands[{n}]") for n, operand in enumerate(node["operands"])]
            core = all(results)
            note("core_logical" if core else "nested_non_core_operand", node["operator"])
        elif kind == "IF_THEN":
            results = [visit(node["condition"], f"{at}.condition"), visit(node["consequence"], f"{at}.consequence")]
            core = all(results)
            note("core_conditional_lowering" if core else "nested_non_core_operand",
                 "IF A THEN B as OR(NOT A, B)" if core else None)
        elif kind == "EVERY_VALUE":
            # Each value conforms to the condition: a property shape whose values a node shape constrains
            # (sh:node), Core exactly when the condition is.
            core = visit(node["condition"], f"{at}.condition")
            note("core_every_value" if core else "nested_non_core_operand")
        elif kind == "CLOSED":
            note("core_closed")  # sh:closed with sh:ignoredProperties
            core = True
        else:
            raise PlanningFailure("invalid_semantic_ir", f"{at}: unknown expression kind {kind!r}")
        node_core[at] = core
        return core

    try:
        supported = visit(constraint["expression"], "$")
    except (KeyError, TypeError) as exc:
        raise PlanningFailure("invalid_semantic_ir", f"unreadable Semantic IR: {type(exc).__name__}: {exc}")
    return {"core_supported": supported, "reasons": reasons}, node_core


def analyze_core_capability(constraint, classification, registry: ConstraintRegistry) -> CapabilityResult:
    """Whether SHACL Core can express ``constraint`` exactly, with the reasons,
    node by node. Decided by the Semantic IR's shape; the classification only
    labels the reasons with registry types. (``registry`` is accepted so the
    signature stays stable; capability reads nothing from it.)"""
    return _analyze(constraint, classification)[0]


def semantic_route_family(constraint) -> SemanticRouteFamily:
    """The semantic route family of a valid Semantic IR: SHACL_CORE when SHACL Core expresses it exactly,
    STRUCTURED_NON_CORE otherwise. From the IR alone — no text, no registry hint, no compiler: what the Core
    lowering implements today (``core_lowering_gap``) never changes it."""
    return "SHACL_CORE" if _analyze(constraint, {"type_uses": []})[0]["core_supported"] else "STRUCTURED_NON_CORE"


_ROUTE_FAMILIES = {"CORE": "COMPILED_CORE", "REQUIRES_SPARQL": "COMPILED_SPARQL",
                   "SPARQL_BY_PREFERENCE": "COMPILED_SPARQL"}


def _route(constraint, classification, family: SemanticRouteFamily, route_family: str,
           gap: Optional[str]) -> PlanningRoute:
    return {"semantic_family": family, "route_family": route_family,
            "core_lowering": "UNAVAILABLE" if gap else "AVAILABLE", "lowering_gap": gap,
            "registry_type_ids": sorted({use["type_id"] for use in classification["type_uses"]})}


def plan_route(plan: ConstraintPlan) -> PlanningRoute:
    """The route provenance of a plan, read from what it already records: its capability (the semantic family),
    its selection (kept, and the route family it selects) and its type uses. A plan always had its route's lowering: AVAILABLE. A
    structured non-Core plan also says whether the deterministic SPARQL lowering exists for it:
    Every produced non-Core plan has deterministic SPARQL lowering."""
    route: PlanningRoute = {
        "semantic_family": "SHACL_CORE" if plan["capability"]["core_supported"] else "STRUCTURED_NON_CORE",
        "route_family": _ROUTE_FAMILIES[plan["selection"]], "core_lowering": "AVAILABLE", "lowering_gap": None,
        "registry_type_ids": sorted({use["type_id"] for use in plan["registry_type_uses"]}),
        "selection": plan["selection"]}
    if route["semantic_family"] == "STRUCTURED_NON_CORE":
        route["deterministic_sparql"] = "AVAILABLE"
        route["sparql_lowering_gap"] = None
    return route


# -- lowering -------------------------------------------------------------------

def _core_path(path):
    return {"steps": [{"property_iri": s["property_iri"], "inverse": s["inverse"]} for s in path["steps"]]}


def _core_literal(literal):
    return {"lexical_form": literal["lexical_form"], "datatype_iri": literal_datatype_iri(literal["datatype"])}


def _core_value(value):
    """A SemanticValue as a CoreValue: an IRI stays an IRI, a literal gets its datatype IRI."""
    return {"iri": value["iri"]} if is_iri_value(value) else _core_literal(value)


def _property(path, components, at) -> CoreShapePlan:
    return {"shape": "PROPERTY", "path": _core_path(path), "components": components, "expression_path": at}


def _value_type_component(node):
    """A VALUE_TYPE's one component, its IRI code-controlled: CLASS, DATATYPE (any value datatype: xsd:float stays
    xsd:float, rdf:langString never becomes xsd:string) or NODE_KIND (sh:IRI ... sh:IRIOrLiteral). A datatype and a
    node kind are separate tests: xsd:anyURI is a datatype of literals, never sh:IRI."""
    if node["value_kind"] == "CLASS":
        return {"component": "CLASS", "iri": node["class_iri"]}
    if node["value_kind"] == "DATATYPE":
        return {"component": "DATATYPE", "iri": VALUE_DATATYPE_IRIS[node["datatype"]]}
    return {"component": "NODE_KIND", "iri": NODE_KIND_IRIS[node["node_kind"]]}


def lower_to_core(constraint) -> CoreShapePlan:
    """The Core shapes implementing ``constraint``'s expression. Raises
    NotCoreExpressible at the first node Core cannot implement exactly, and
    CoreLoweringUnavailable at the first Core construct it has no lowering for
    yet (``_unlowered``)."""

    def lower(node, at) -> CoreShapePlan:
        gap = _unlowered(node, at)
        if gap:
            raise CoreLoweringUnavailable(gap)
        kind = node["kind"]
        if kind == "CARDINALITY":
            return _property(node["path"], [{"component": c, "count": node[f]} for c, f in
                                            (("MIN_COUNT", "min_count"), ("MAX_COUNT", "max_count")) if f in node], at)
        if kind == "VALUE_TYPE":
            component = _value_type_component(node)
            if not node["path"]["steps"]:  # the node itself (the focus, or a value inside EVERY_VALUE)
                return {"shape": "NODE", "components": [component], "expression_path": at}
            return _property(node["path"], [component], at)
        if kind == "VALUE_IN":
            return _property(node["path"], [{"component": "IN",
                                             "values": [_core_value(v) for v in node["values"]]}], at)
        if kind == "REQUIRED_VALUE":  # the term occurs among the values; others may too
            return _property(node["path"], [{"component": "HAS_VALUE", "value": _core_value(node["value"])}], at)
        if kind == "STRING_FORM":
            components = ([{"component": "PATTERN", "pattern": node["pattern"]}] if "pattern" in node else []) + \
                         [{"component": c, "count": node[f]} for c, f in
                          (("MIN_LENGTH", "min_length"), ("MAX_LENGTH", "max_length")) if f in node]
            return _property(node["path"], components, at)
        if kind == "COMPARISON" and "right_literal" in node:
            operator, literal = node["operator"], _core_literal(node["right_literal"])
            # "=" and "!=" are universal over the values, never REQUIRED_VALUE.
            if operator in _LITERAL_RANGES:
                component = {"component": _LITERAL_RANGES[operator], "literal": literal}
            elif operator == "=":  # every value is the literal; none required
                component = {"component": "IN", "values": [literal]}
            else:  # no value is the literal; none required
                component = {"component": "NOT", "shape": {
                    "shape": "NODE", "components": [{"component": "HAS_VALUE", "value": literal}],
                    "expression_path": at}}
            return _property(node["path"], [component], at)
        if kind == "COMPARISON":
            operator = node["operator"]
            if operator not in _PATH_COMPARISONS:
                raise NotCoreExpressible(at, "sparql_scalar_path_equality")
            component, swap = _PATH_COMPARISONS[operator]
            shape_path, compared = (node["right_path"], node["path"]) if swap else (node["path"], node["right_path"])
            if not _single_forward(compared):
                raise NotCoreExpressible(at, "sparql_complex_comparison_lhs" if swap else "sparql_complex_comparison_rhs")
            return _property(shape_path, [{"component": component, "iri": compared["steps"][0]["property_iri"]}], at)
        if kind == "LOGICAL":
            return {"shape": "LOGICAL", "operator": _LOGICAL_OPERATORS[node["operator"]],
                    "operands": [lower(o, f"{at}.operands[{n}]") for n, o in enumerate(node["operands"])],
                    "expression_path": at}
        if kind == "IF_THEN":
            # The NOT belongs to the conditional's own lowering, so it carries its path.
            negated = {"shape": "LOGICAL", "operator": "NOT", "operands": [lower(node["condition"], f"{at}.condition")],
                       "expression_path": at}
            return {"shape": "LOGICAL", "operator": "OR",
                    "operands": [negated, lower(node["consequence"], f"{at}.consequence")], "expression_path": at}
        if kind == "EVERY_VALUE":
            # Each value of the whole path (in its own direction) conforms to the condition, lowered by this same
            # lowering and applied to that value (sh:node): a LOGICAL inside decides per value, a CARDINALITY
            # inside counts per value. No sh:minCount: with no value it holds.
            return _property(node["path"], [{"component": "NODE", "shape": lower(node["condition"], f"{at}.condition")}],
                             at)
        if kind == "CLOSED":
            # The node itself (the focus, or a value inside EVERY_VALUE): sh:closed, with each declared property
            # declared on this same node shape (path-only: allowed, never required) and the ignored ones listed.
            # Self-sufficient: what sh:closed allows never depends on another constraint's property shapes.
            return {"shape": "NODE", "expression_path": at, "components": [{
                "component": "CLOSED", "declared_properties": list(node["declared_properties"]),
                "ignored_properties": list(node["ignored_properties"])}]}
        raise PlanningFailure("invalid_semantic_ir", f"{at}: unknown expression kind {kind!r}")

    return lower(constraint["expression"], "$")


# -- registry cross-checks (traceability, never a decision) ---------------------------

def _shacl_terms(shape, terms: Dict[str, set]):
    """The SHACL terms each IR node's lowering writes, by expression path."""
    own = terms.setdefault(shape["expression_path"], set())
    if shape["shape"] == "LOGICAL":
        own.add(_SHACL_TERMS[shape["operator"]])
        for operand in shape["operands"]:
            _shacl_terms(operand, terms)
        return
    for component in shape["components"]:
        own.add(_SHACL_TERMS[component["component"]])
        if component["component"] == "CLOSED" and component["ignored_properties"]:
            own.add("sh:ignoredProperties")
        if component["component"] in ("NOT", "NODE"):
            _shacl_terms(component["shape"], terms)


def _registry_checks(classification, node_core, core_plan, registry) -> List[PlanningReason]:
    reasons = []
    uses = _uses_by_node(classification)
    if core_plan is not None:
        terms: Dict[str, set] = {}
        _shacl_terms(core_plan, terms)
        for at, used in sorted(terms.items()):
            allowed = {term for use in uses.get(at, ()) for term in registry.constraint_type(use["type_id"])["possible_shacl"]}
            if used - allowed:
                reasons.append(_reason("registry_components_differ", at, None,
                                       f"lowering writes {', '.join(sorted(used - allowed))}, outside possible_shacl"))
    return reasons


# -- one constraint -------------------------------------------------------------------

def plan_constraint(constraint, classification, registry: ConstraintRegistry,
                    preferences: GenerationPreferences = AUTO) -> ConstraintPlan:
    """The plan for one GROUNDED constraint. Raises PlanningFailure on inconsistent input."""
    try:
        validate_semantic_constraint(constraint)
    except SemanticIRError as exc:
        raise PlanningFailure("invalid_semantic_ir", f"not a well-formed Semantic IR: {exc}")
    if classification is None:
        raise PlanningFailure("missing_classification", "a GROUNDED result has no registry classification")
    try:
        expected = classify(constraint, registry)
    except (KeyError, TypeError, ValueError) as exc:
        raise PlanningFailure("invalid_semantic_ir", f"unreadable Semantic IR: {type(exc).__name__}: {exc}")
    if classification != expected:
        raise PlanningFailure("classification_mismatch",
                              "the registry classification does not describe this Semantic IR")

    # 1. the semantic route family, from the IR alone; 2. the compiler capability, apart from it.
    capability, node_core = _analyze(constraint, classification)
    family: SemanticRouteFamily = "SHACL_CORE" if capability["core_supported"] else "STRUCTURED_NON_CORE"
    preference = preferences["implementation_preference"]
    if family == "SHACL_CORE":
        gap = core_lowering_gap(constraint)
        if gap:
            raise PlanningFailure("core_lowering_unavailable",
                                  f"SHACL Core semantics the Core lowering does not implement yet: {gap}",
                                  _route(constraint, classification, family, "COMPILED_CORE", gap))
    try:
        core_plan, failure = lower_to_core(constraint), None
    except NotCoreExpressible as exc:
        core_plan, failure = None, exc
    except CoreLoweringUnavailable as exc:  # a non-Core meaning: its Core lowering is never its route
        core_plan, failure = None, exc
    if capability["core_supported"] != (core_plan is not None):
        raise PlanningFailure("capability_lowering_mismatch",
                              f"capability says {'Core' if capability['core_supported'] else 'not Core'}, "
                              f"lowering {'succeeded' if core_plan else f'stopped at {failure}'}")

    if family == "SHACL_CORE":
        # Core first. PREFER_SPARQL is never a run's configured preference; it is reached in production only through
        # the request's PLANNING guidance (``ConstraintPlannerAgent._preferred``: the model chose SPARQL among the
        # admissible routes) — and by tests. A Core meaning then compiles as SPARQL only where the SPARQL compiler
        # declares it compiled, never synthesized; otherwise Core stays.
        gap = sparql_compilation_gap(constraint) if preference == "PREFER_SPARQL" else None
        if preference == "PREFER_SPARQL" and not gap:
            implementation, selection, code = "SPARQL", "SPARQL_BY_PREFERENCE", "selected_sparql_by_preference"
        else:
            implementation, selection, code = "CORE", "CORE", "selected_core"
    else:
        # Structured non-Core: deterministic SPARQL where the compiler declares it, else synthesis from the IR.
        gap = structured_lowering_gap(constraint)
        if gap:
            raise PlanningFailure("structured_lowering_unavailable", str(gap),
                                  _route(constraint, classification, family, "COMPILED_SPARQL", gap))
        else:
            implementation, selection, code = "SPARQL", "REQUIRES_SPARQL", "requires_sparql"
    target = target_spec(constraint["focus"]["target_kind"], constraint["focus"]["entity_iri"])
    reasons = (copy.deepcopy(capability["reasons"])
               + _registry_checks(classification, node_core, core_plan if implementation == "CORE" else None, registry)
               + [_reason(code, "$", None, f"preference {preference}" + (f"; not compiled: {gap}" if gap else ""))])
    sparql_plan = None
    if implementation == "SPARQL":
        codes = [r["code"] for r in capability["reasons"] if r["code"].startswith("sparql_")]
        codes += ["selected_sparql_by_preference"] if selection == "SPARQL_BY_PREFERENCE" else []
        sparql_plan = {"semantic_constraint": copy.deepcopy(constraint), "target": dict(target),
                       "reason_codes": list(dict.fromkeys(codes)),
                       "registry_type_uses": copy.deepcopy(classification["type_uses"])}
    return {
        "constraint_id": constraint["constraint_id"],
        "implementation": implementation,
        "selection": selection,
        "target": target,
        "capability": copy.deepcopy(capability),
        "core_plan": core_plan if implementation == "CORE" else None,
        "sparql_plan": sparql_plan,
        "planning_reasons": reasons,
        "registry_type_uses": copy.deepcopy(classification["type_uses"]),
    }


# Why a grounding that is not GROUNDED is SKIPPED: nothing to plan.
_SKIP_REASONS = {"DIRECT_SYNTHESIS_REQUIRED": "direct_synthesis_required",
                 "RETRIEVE_MORE_CONTEXT": "upstream_requires_context"}


# The Direct admission of a grounding record against its grounding input — (code, message) or None. The
# Grounder owns it (``ontology_semantic_grounder.direct_grounding_problem``); the orchestrator hands it to the planner,
# which reads the IR only and never the ontology or the words itself.
DirectAdmission = Callable[[dict, Optional[dict]], Optional[Tuple[str, str]]]


def _no_direct_admission(grounding, grounding_input) -> Tuple[str, str]:
    return ("direct_no_admission", "no Direct admission was given to the planner: a DIRECT_SYNTHESIS_REQUIRED status "
                                   "alone is never trusted")


def _direct_refusal(grounding, grounding_input, admission: DirectAdmission = _no_direct_admission) -> Optional[tuple]:
    """Route admission: why a DIRECT_SYNTHESIS_REQUIRED grounding may not be skipped to the direct
    synthesizer — (error type, message) — or None. Its meaning is a well-formed Semantic IR whose root is the
    COMPLEX_CONDITION (``invalid_semantic_ir`` otherwise), and it passes the Direct ``admission`` against its
    constraint's grounding input (``inadmissible_direct`` otherwise): the reader's decision is checked again, never
    trusted from its status alone."""
    meaning = grounding.get("semantic_constraint")
    try:
        validate_semantic_constraint(meaning, complex_root=True)
    except SemanticIRError as exc:
        return "invalid_semantic_ir", f"a Direct meaning that is no Semantic IR: {exc}"
    found = admission(grounding, grounding_input)
    if found is not None:
        return "inadmissible_direct", f"[{found[0]}] {found[1]}"
    return None


# -- hybrid planning: route preferences from the request's planning guidance -----------

PLANNER_ROUTE_PROMPT_FILE = PROMPTS_DIR / "generation/constraint_planner_route_preference.json"
# The prompt's identity (``model_call_provenance``); bump it whenever the file changes.
PLANNER_ROUTE_PROMPT_VERSION = "constraint-planner-route-preference-prompt/2"
# The planner's model: Text2SHACL's normal on-demand resolution of this role, built only when a consultation is needed.
PLANNER_ROLE = "planner"
# The route ids the model chooses among, and the selection each one plans.
_ROUTE_OF_SELECTION = {"CORE": "CORE", "SPARQL_BY_PREFERENCE": "SPARQL", "REQUIRES_SPARQL": "SPARQL"}
_ROUTE_DESCRIPTIONS = {
    "CORE": "SHACL Core constraint components (sh:minCount, sh:datatype, sh:or, ...), compiled deterministically from "
            "the decided meaning",
    "SPARQL": "one SHACL-SPARQL constraint (sh:sparql with a SELECT query), compiled deterministically from the same "
              "decided meaning"}
_ADVICE_KEYS = {"route", "guidance_applies", "unsatisfied_preferences", "rationale"}


def admissible_routes(plan: ConstraintPlan, constraint) -> List[str]:
    """The routes Text2SHACL's deterministic rules admit for this planned meaning, the deterministic one first. A SHACL_CORE
    meaning admits CORE and, where the SPARQL compiler declares every construct, SPARQL. Every other plan admits only
    its own route."""
    own = _ROUTE_OF_SELECTION[plan["selection"]]
    if plan["selection"] == "CORE" and sparql_compilation_gap(constraint) is None:
        return [own, "SPARQL"]
    return [own]


def parse_route_advice(content, routes: List[str], deterministic: str) -> Tuple[Optional[dict], Optional[dict]]:
    """A route-preference reply -> (value, None) or (None, {"type", "message"}) (format errors: asked again once)."""
    from text2shacl.inference.calls.output import decode_model_json
    value, error = decode_model_json(content, allow_fence=True)
    if error is not None:
        return None, error
    if not isinstance(value, dict) or set(value) != _ADVICE_KEYS:
        return None, {"type": "invalid_schema", "message": f"the reply must be one JSON object with exactly "
                                                           f"{', '.join(sorted(_ADVICE_KEYS))}"}
    if value["route"] not in routes:
        return None, {"type": "invalid_schema", "message": f"route must be one of the admissible routes "
                                                           f"{', '.join(routes)}, not {value['route']!r}"}
    if not isinstance(value["guidance_applies"], bool):
        return None, {"type": "invalid_schema", "message": "guidance_applies must be true or false"}
    if not value["guidance_applies"] and value["route"] != deterministic:
        return None, {"type": "invalid_schema", "message": f"a guidance that does not apply cannot change the route: "
                                                           f"route must be {deterministic}"}
    for key in ("unsatisfied_preferences", "rationale"):
        if not isinstance(value[key], str):
            return None, {"type": "invalid_schema", "message": f"{key} must be a string"}
    return {"route": value["route"], "guidance_applies": value["guidance_applies"],
            "unsatisfied_preferences": value["unsatisfied_preferences"].strip() or None,
            "rationale": value["rationale"].strip() or None}, None


class RouteAdvisor:
    """The planner's model consultation: one decision per constraint (the call and its one format retry)."""

    def __init__(self, model_factory: Callable[[], Any]):
        self._factory, self._model, self._built = model_factory, None, False
        self._prompt = load_prompt_from_json(PLANNER_ROUTE_PROMPT_FILE, "advise")
        self._format_retry_prompt = load_prompt_from_json(PLANNER_ROUTE_PROMPT_FILE, "format_retry")
        self.prompt_sha256 = hashlib.sha256(PLANNER_ROUTE_PROMPT_FILE.read_bytes()).hexdigest()

    def model(self):
        if not self._built:
            self._built = True
            self._model = self._factory()
        return self._model

    def advise(self, constraint, family: str, routes: List[str], instructions: str) -> Tuple[Optional[dict], dict]:
        """(the validated advice or None, the consultation's provenance with its error, if any)."""
        record = {"model_role": PLANNER_ROLE, "prompt_version": PLANNER_ROUTE_PROMPT_VERSION,
                  "prompt_sha256": self.prompt_sha256, "attempts": 0, "refused_calls": 0, "error": None}
        try:
            model = self.model()
        except Exception as exc:
            model, record["error"] = None, {"type": "no_model", "message": f"{type(exc).__name__}: {exc}"}
        if model is None:
            record["error"] = record["error"] or {"type": "no_model", "message": f"no model for the role {PLANNER_ROLE}"}
            return None, record
        model = CountedModel(model)
        payload = json.dumps({
            "planning_guidance": instructions, "constraint_id": constraint["constraint_id"],
            "semantic_constraint": constraint, "semantic_route_family": family,
            "admissible_routes": [{"route": r, "produces": _ROUTE_DESCRIPTIONS[r]} for r in routes],
            "deterministic_route": routes[0]}, ensure_ascii=False, sort_keys=True)

        with call_provenance.prompt(PLANNER_ROUTE_PROMPT_VERSION):
            value, error = ask_json(model, self._prompt.format_messages(payload=payload),
                                    lambda content: parse_route_advice(content, routes, routes[0]),
                                    self._format_retry_prompt, "plan")
        record.update(attempts=model.calls, refused_calls=model.refused)
        if error is not None:
            record["error"] = {"type": error["type"], "message": error.get("message")}
            return None, record
        return value, record


class ConstraintPlannerAgent(Agent[WorkflowState]):
    """Semantic groundings -> implementation plans, deterministically.

    Reads only ``semantic_groundings`` (each GROUNDED meaning and its registry
    classification). Not GROUNDED is SKIPPED, not an error — except a
    DIRECT_SYNTHESIS_REQUIRED grounding that ``direct_admission`` refuses against its
    ``constraint_grounding_inputs`` record (the one other thing read, for Direct only):
    ``inadmissible_direct``, that constraint's stop. ``preferences`` is
    structured (AUTO: Core first, the only run-wide preference). The
    request's planning guidance (only the resolver's PLANNING group, never the
    raw user text) may prefer another admissible route for a constraint; see
    the module docstring, "Hybrid planning".
    """

    name = "constraint_planner"

    def __init__(self, registry: Optional[ConstraintRegistry] = None,
                 preferences: Optional[GenerationPreferences] = None,
                 direct_admission: Optional[DirectAdmission] = None,
                 model_factory: Optional[Callable[[], Any]] = None):
        self.registry = registry if registry is not None else default_constraint_registry()
        # Hybrid planning: consulted only for a run with planning guidance and a constraint with a choice to make.
        self.route_advisor = RouteAdvisor(model_factory or (lambda: None))
        # The Grounder's Direct admission, given by the orchestrator; without it no Direct is skipped.
        self.direct_admission = direct_admission or _no_direct_admission
        self.preferences = copy.deepcopy(preferences) if preferences is not None else dict(AUTO)
        # A run configures only the production preferences: PREFER_SPARQL (Core semantics as SPARQL) as a run-wide
        # preference would defeat Core first. It is applied per constraint only when the planning guidance chose the
        # admissible SPARQL route (``_preferred``).
        if self.preferences.get("implementation_preference") not in PRODUCTION_IMPLEMENTATION_PREFERENCES:
            raise ValueError(f"implementation_preference must be one of "
                             f"{', '.join(PRODUCTION_IMPLEMENTATION_PREFERENCES)}")

    def __call__(self, state: WorkflowState) -> dict:
        groundings = state.get("semantic_groundings")
        if groundings is None:
            return self._failed("missing_input", "the state has no semantic groundings", None)
        # A Direct grounding is admitted against its constraint's grounding input (read for Direct only).
        inputs = {item["constraint_id"]: item for item in state.get("constraint_grounding_inputs") or ()}
        instructions = planning_guidance(state)
        results: List[PlanningResult] = []
        for grounding in groundings:
            constraint_id = grounding["constraint_id"]
            if grounding["status"] != "GROUNDED":
                reason = _SKIP_REASONS.get(grounding["status"])
                if reason is None:  # no other grounding status exists: an unknown one is never a skip
                    return self._failed("invalid_semantic_ir", f"unknown grounding status {grounding['status']!r}",
                                        constraint_id)
                if grounding["status"] == "DIRECT_SYNTHESIS_REQUIRED":
                    refused = _direct_refusal(grounding, inputs.get(constraint_id), self.direct_admission)
                    if refused is not None:
                        return self._failed(*refused, constraint_id)
                results.append({"constraint_id": constraint_id, "status": "SKIPPED", "plan": None,
                                "skip_reason": reason})
                logger.info(f"[plan] {constraint_id} SKIPPED: {reason}")
                continue
            try:
                plan = plan_constraint(grounding["semantic_constraint"], grounding.get("registry_classification"),
                                       self.registry, self.preferences)
            except PlanningFailure as failure:
                return self._failed(failure.type, str(failure), constraint_id, failure.route)
            if instructions:
                plan = self._preferred(grounding, plan, instructions)
            results.append({"constraint_id": constraint_id, "status": "PLANNED", "plan": plan, "skip_reason": None})
            logger.info(f"[plan] {constraint_id} {plan['implementation']} ({plan['selection']})"
                        + (f", route preference {plan['route_preference']['status']}" if instructions else ""))
        return {"constraint_plans": results}

    def _preferred(self, grounding, plan: ConstraintPlan, instructions: str) -> ConstraintPlan:
        """``plan`` under the request's planning guidance, with its ``route_preference`` record. Only an admissible
        route can be chosen, and the deterministic planning function plans it again: it stays the authority."""
        constraint = grounding["semantic_constraint"]
        routes = admissible_routes(plan, constraint)
        family = "SHACL_CORE" if plan["capability"]["core_supported"] else "STRUCTURED_NON_CORE"
        record = {"status": "NO_ALTERNATIVE", "admissible_routes": routes, "deterministic_route": routes[0],
                  "selected_route": routes[0], "guidance_applies": None, "unsatisfied_preferences": None,
                  "rationale": None, "planning_guidance_sha256": sha256_text(instructions), "consultation": None,
                  # A single admissible route: the guidance is not evaluated for this constraint, and whatever it asks
                  # of another route cannot be satisfied here; said, never left implicit.
                  "note": None if len(routes) > 1 else (
                      f"only {routes[0]} is admissible for this constraint: the planning guidance was not evaluated "
                      f"for it and cannot change its route; a preference for any other route is not satisfied")}
        if len(routes) > 1:
            advice, consultation = self.route_advisor.advise(constraint, family, routes, instructions)
            record["consultation"] = consultation
            if advice is None:
                record["status"] = "FAILED"
                logger.warn(f"[plan] {plan['constraint_id']}: the route preference could not be consulted "
                            f"({consultation['error']['type']}); the deterministic route {routes[0]} is kept")
            else:
                record.update(status="APPLIED" if advice["guidance_applies"] else "NOT_APPLICABLE",
                              selected_route=advice["route"], guidance_applies=advice["guidance_applies"],
                              unsatisfied_preferences=advice["unsatisfied_preferences"],
                              rationale=advice["rationale"])
                if advice["route"] != routes[0]:
                    preferred = plan_constraint(constraint, grounding.get("registry_classification"), self.registry,
                                                {**self.preferences, "implementation_preference": "PREFER_SPARQL"})
                    if _ROUTE_OF_SELECTION[preferred["selection"]] == advice["route"]:
                        plan = preferred
                    else:  # the deterministic rules refused it after all: they are the authority
                        record.update(status="REFUSED", selected_route=routes[0])
        if record["unsatisfied_preferences"] or (len(routes) == 1 and record["status"] == "NO_ALTERNATIVE"):
            logger.info(f"[plan] {plan['constraint_id']}: route preference {record['status']}"
                        + (f"; unsatisfied: {record['unsatisfied_preferences']}"
                           if record["unsatisfied_preferences"] else f" (only {routes[0]} is admissible)"))
        return {**plan, "route_preference": record}

    @staticmethod
    def _failed(error_type: str, message: str, constraint_id: Optional[str],
                route: Optional[PlanningRoute] = None) -> dict:
        error: ConstraintPlanningError = {"type": error_type, "message": message, "constraint_id": constraint_id}
        if route is not None:
            error["route"] = route
        logger.warn(f"[plan] failed ({constraint_id or 'all constraints'}): {error_type}: {message}")
        return {"constraint_plans": [], "constraint_planning_error": error}
