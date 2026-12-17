"""The Ontology Context operation registry (``ontology_context_operations.yaml``), request validation,
requester checks and the request/response envelopes.

Error cases use mutated copies written to temporary files; the packaged YAML is never modified. Nothing
executes an operation.

    python tests/unit/understanding/test_ontology_context_registry.py
"""

import copy
import inspect
import os
import sys
import tempfile
from pathlib import Path

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))

from text2shacl.understanding.context.contracts import (  # noqa: E402
    RESULT_TYPES,
    validate_agent_request,
    validate_effective_request,
    validate_response,
)
from text2shacl.understanding.context.registry import (  # noqa: E402
    OPERATION_NAMES,
    OPERATIONS_FILE,
    RESERVED_COMPONENTS,
    RUNTIME_COMPONENTS,
    OperationRegistryError,
    OperationRequestError,
    default_operation_registry,
    load_operation_registry,
    requester_allowed,
    validate_operation_request,
)
from text2shacl.understanding.ontology_contracts import ContractViolation  # noqa: E402

CHECKS = []
EX = "http://example.org/"
LINKER, GROUNDER, PLANNER = "ontology_linker", "semantic_grounder", "constraint_planner"
DIRECT, CRITIC, CORRECTOR =  "direct_sparql_synthesizer", "constraint_critic", "corrector"
ALL = (LINKER, GROUNDER, DIRECT, CRITIC, CORRECTOR)
AFTER_THE_LINKER = (GROUNDER, DIRECT, CRITIC, CORRECTOR)
# The matrix the runtime honors (Paso 6G): the Linker asks about its candidates, by their refs, and only what helps
# tell them apart; the planner calls no model, so it asks nothing.
MATRIX = {
    "describe_entities": set(ALL),
    "compare_entities": {LINKER},
    "get_hierarchy": {LINKER, *AFTER_THE_LINKER},
    "get_property_structure": set(AFTER_THE_LINKER),
    "find_properties": {LINKER},
    "get_neighborhood": {GROUNDER, CRITIC},
    "find_connections": {GROUNDER, DIRECT, CRITIC},
    "get_axioms": set(AFTER_THE_LINKER),
    "check_relation": set(AFTER_THE_LINKER),
}
PACKAGED = yaml.safe_load(OPERATIONS_FILE.read_text(encoding="utf-8"))


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def variant(change=None, raw=None, **kwargs):
    """The packaged YAML after ``change(document)`` (or ``raw`` text), loaded from a temporary file: the
    registry, or the OperationRegistryError message."""
    document = copy.deepcopy(PACKAGED)
    if change:
        change(document)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "ops.yaml"
        path.write_text(raw if raw is not None else yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
        try:
            return load_operation_registry(path, **kwargs)
        except OperationRegistryError as exc:
            return str(exc)


def refused(result, *fragments):
    return isinstance(result, str) and all(fragment in result for fragment in fragments)


def request_error(operation, parameters, **kwargs):
    try:
        validate_operation_request(operation, parameters, **kwargs)
    except OperationRequestError as exc:
        return exc
    return None


def main():
    packaged_checks()
    loader_failure_checks()
    request_checks()
    requester_checks()
    envelope_checks()
    contract_closure_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


def packaged_checks():
    registry = default_operation_registry()
    check("the packaged YAML loads; exactly the nine operations, in declaration order",
          tuple(registry.operations) == OPERATION_NAMES and len(OPERATION_NAMES) == 9)
    check("allowed_requesters are exactly the approved matrix",
          {name: set(spec.allowed_requesters) for name, spec in registry.operations.items()} == MATRIX)
    check("no formal validator, compiler or other component has access",
          not any({"constraint_validator", "core_generator", "sparql_generator", "final_document_validator"}
                  & set(spec.allowed_requesters) for spec in registry.operations.values()))
    check("every result_type is a real TypedDict of RESULT_TYPES",
          {spec.result_type for spec in registry.operations.values()} == set(RESULT_TYPES)
          and all(isinstance(t, type) and hasattr(t, "__annotations__") for t in RESULT_TYPES.values()))
    check("every operation declares typed parameters with descriptions",
          all(spec.parameters and all(p.description and p.type for p in spec.parameters.values())
              for spec in registry.operations.values()))
    check("find_properties: domain_uris/range_uris/property_kinds/match_mode/limit, at least one of domain or range",
          list(registry.operation("find_properties").parameters) == ["domain_uris", "range_uris", "property_kinds",
                                                                     "match_mode", "limit"]
          and registry.operation("find_properties").constraints[0].parameters == ("domain_uris", "range_uris"))
    check("find_connections: no disjointness constraint between sources and targets",
          registry.operation("find_connections").constraints == ())
    check("the registry is frozen (mappings read-only, specs immutable)",
          _immutable(lambda: registry.operations.__setitem__("x", None))
          and _immutable(lambda: setattr(registry.operation("find_properties"), "result_type", "x")))
    runtime = _runtime_agent_names()
    check(f"RUNTIME_COMPONENTS are exactly the ontology-grounded agents' Agent.name ({len(runtime)})",
          RUNTIME_COMPONENTS == runtime)
    check("ontology_linker, once reserved, is a runtime agent now; nothing is reserved",
          RESERVED_COMPONENTS == frozenset() and "ontology_linker" in runtime)
    profiles = yaml.safe_load((OPERATIONS_FILE.parent / "context_profiles.yaml")  # Resources/registries/
                              .read_text(encoding="utf-8"))
    check("a separate file from context_profiles.yaml, which keeps its own sections",
          OPERATIONS_FILE.name == "ontology_context_operations.yaml"
          and set(profiles) == {"metadata", "context_profiles", "special_handlers", "context_needs"})
    check("the PROPOSED DEFAULT values are marked in the YAML",
          OPERATIONS_FILE.read_text(encoding="utf-8").count("# PROPOSED DEFAULT") >= 30)


def loader_failure_checks():
    def param(operation, name):
        return lambda doc: doc["operations"][operation]["parameters"][name]

    def mutate(path, function):
        def change(document):
            function(path(document))
        return change

    check("an unknown parameter type is refused",
          refused(variant(mutate(param("get_axioms", "max_results"), lambda p: p.update(type="count"))),
                  "unknown parameter type 'count'"))
    check("a declared parameter type with no validator is refused",
          refused(variant(lambda d: d["parameter_types"].update(regex={"json": "string", "description": "r"})),
                  "no validator"))
    check("a parameter type declared with another json shape than its validator is refused",
          refused(variant(lambda d: d["parameter_types"]["entity_uri_list"].update(items="string")),
                  "the implementation"))
    check("an unknown requester is refused (no generic names)",
          refused(variant(lambda d: d["operations"]["get_axioms"]["allowed_requesters"].append("grounder")),
                  "unknown requester(s) grounder"))
    check("a requester must be explicitly known (without ontology_linker among the known ones, it is refused)",
          refused(variant(known_requesters=RUNTIME_COMPONENTS - {"ontology_linker"}),
                  "unknown requester(s) ontology_linker"))
    duplicate = OPERATIONS_FILE.read_text(encoding="utf-8").replace(
        "  compare_entities:", "  describe_entities:\n    description: again\n  compare_entities:", 1)
    check("a duplicate operation declaration is refused", refused(variant(raw=duplicate), "duplicate key"))
    check("a missing or extra operation is refused",
          refused(variant(lambda d: d["operations"].pop("check_relation")), "missing check_relation")
          and refused(variant(lambda d: d["operations"].update(run_sparql=copy.deepcopy(
              d["operations"]["get_axioms"]))), "unknown run_sparql"))
    check("execution logic cannot be declared (unknown operation key)",
          refused(variant(lambda d: d["operations"]["get_axioms"].update(handler="text2shacl.x.run")), "unknown key"))
    check("a parameter without a type is refused",
          refused(variant(mutate(param("get_axioms", "entity_uris"), lambda p: p.pop("type"))), "missing type"))
    check("a default of the wrong type is refused",
          refused(variant(mutate(param("get_axioms", "max_results"), lambda p: p.update(default="ten"))),
                  "default 'ten' is invalid"))
    check("an enum default outside allowed_values is refused",
          refused(variant(mutate(param("find_properties", "match_mode"), lambda p: p.update(default="fuzzy"))),
                  "default 'fuzzy' is invalid"))
    check("a default above its maximum is refused",
          refused(variant(mutate(param("find_properties", "limit"), lambda p: p.update(default=51))), "maximum"))
    check("minimum > maximum is refused",
          refused(variant(mutate(param("find_properties", "limit"), lambda p: p.update(minimum=60))),
                  "minimum 60 > maximum 50"))
    check("min_items > max_items is refused",
          refused(variant(mutate(param("compare_entities", "candidate_uris"), lambda p: p.update(min_items=11))),
                  "min_items 11 > max_items 10"))
    check("a bound on the wrong kind of parameter is refused",
          refused(variant(mutate(param("get_hierarchy", "direction"), lambda p: p.update(maximum=3))),
                  "only for integer"))
    check("a required parameter with a default is refused",
          refused(variant(mutate(param("get_axioms", "entity_uris"), lambda p: p.update(default=[EX + "A"]))),
                  "required parameter has no default"))
    check("available_values outside allowed_values are refused",
          refused(variant(mutate(param("check_relation", "evidence_scope"),
                                 lambda p: p.update(available_values=["inferred"]))), "among allowed_values"))
    check("enum_list: available_values outside allowed_values are refused",
          refused(variant(mutate(param("compare_entities", "comparison_aspects"),
                                 lambda p: p.update(available_values=["telepathy"]))), "among allowed_values"))
    check("available_values on a parameter that is not an enum or enum_list is refused",
          refused(variant(mutate(param("find_properties", "limit"), lambda p: p.update(available_values=["1"]))),
                  "only for enum and enum_list"))
    check("enum_list: a default with a declared but unavailable value is refused",
          refused(variant(mutate(param("compare_entities", "comparison_aspects"),
                                 lambda p: p.update(default=["entity_type_fit", "compatibility_with_linked_entities"]))),
                  "is invalid"))
    check("a constraint on an unknown parameter is refused",
          refused(variant(lambda d: d["operations"]["find_properties"]["constraints"][0].update(
              parameters=["domain_uris", "range_iris"])), "unknown parameter 'range_iris'"))
    check("an unimplemented constraint kind is refused (no generic DSL)",
          refused(variant(lambda d: d["operations"]["find_connections"]["constraints"].append(
              {"kind": "distinct_lists", "parameters": ["source_uris", "target_uris"]})), "unknown constraint kind"))
    check("an unknown result_type is refused",
          refused(variant(lambda d: d["operations"]["get_axioms"]["response_schema"].update(result_type="AxiomSet")),
                  "unknown result_type 'AxiomSet'"))
    check("describe_entities may only project EntityCard fields",
          refused(variant(mutate(param("describe_entities", "fields"),
                                 lambda p: p["allowed_values"].append("fields_included"))), "EntityCard fields"))


def request_checks():
    describe = validate_operation_request("describe_entities", {"entity_uris": [EX + "Book"]})
    check("describe_entities: a valid request, defaults applied and marked",
          describe["parameters"]["fields"] == ["labels", "definitions", "domain_declarations", "range_declarations"]
          and describe["parameter_sources"] == {"entity_uris": "agent", "fields": "default",
                                                "preferred_languages": "default", "max_expression_depth": "default"})
    check("describe_entities: entity_uris=[] fails",
          getattr(request_error("describe_entities", {"entity_uris": []}), "code", None) == "invalid_parameter")
    check("describe_entities: an unknown field fails",
          getattr(request_error("describe_entities", {"entity_uris": [EX + "A"], "fields": ["colour"]}), "parameter",
                  None) == "fields")
    check("describe_entities: a prompt alias is not a URI (aliases are resolved before validation)",
          request_error("describe_entities", {"entity_uris": ["E3"]}) is not None)
    check("compare_entities: two candidates valid; one candidate fails",
          validate_operation_request("compare_entities", {"candidate_uris": [EX + "a", EX + "b"], "mention": "C1.M2"})
          and request_error("compare_entities", {"candidate_uris": [EX + "a"], "mention": "C1.M2"}) is not None)
    check("compare_entities: a mention reference is a mention id, never free text",
          request_error("compare_entities", {"candidate_uris": [EX + "a", EX + "b"], "mention": "author"}) is not None)
    check("find_properties: domain only valid",
          validate_operation_request("find_properties", {"domain_uris": [EX + "Book"]}))
    check("find_properties: range only valid",
          validate_operation_request("find_properties", {"range_uris": [EX + "Person"]}))
    both = validate_operation_request("find_properties", {"domain_uris": [EX + "Book", EX + "Volume"],
                                                          "range_uris": [EX + "Person"],
                                                          "property_kinds": ["object_property"]})
    check("find_properties: domain + range (+ kind filter) valid",
          both["parameters"]["domain_uris"] == [EX + "Book", EX + "Volume"])
    error = request_error("find_properties", {"property_kinds": ["object_property"]})
    check("find_properties: property_kinds alone is invalid",
          getattr(error, "code", None) == "constraint_violation")
    check("find_properties: domain and range both empty is invalid",
          getattr(request_error("find_properties", {"domain_uris": [], "range_uris": []}), "code", None)
          == "constraint_violation")
    check("find_properties: limit above its maximum is invalid",
          getattr(request_error("find_properties", {"domain_uris": [EX + "A"], "limit": 51}), "parameter", None)
          == "limit")
    check("find_properties: an unknown match_mode is invalid",
          request_error("find_properties", {"domain_uris": [EX + "A"], "match_mode": "fuzzy"}) is not None)
    check("find_connections: source == target is valid",
          validate_operation_request("find_connections", {"source_uris": [EX + "A"], "target_uris": [EX + "A"]}))
    check("find_connections: max_hops out of range is invalid",
          request_error("find_connections", {"source_uris": [EX + "A"], "target_uris": [EX + "B"], "max_hops": 0})
          is not None and request_error("find_connections", {"source_uris": [EX + "A"], "target_uris": [EX + "B"],
                                                             "max_hops": 6}) is not None)
    relation = {"subject_uri": EX + "Novel", "predicate_uri": "http://www.w3.org/2000/01/rdf-schema#subClassOf",
                "object": {"uri": EX + "Book"}}
    check("check_relation: asserted valid (the default)",
          validate_operation_request("check_relation", relation)["parameters"]["evidence_scope"] == "asserted")
    entailed = {**relation, "evidence_scope": "entailed"}
    check("check_relation: entailed is schema-valid but not available (unsupported_parameter_value)",
          validate_operation_request("check_relation", entailed, enforce_availability=False)
          and getattr(request_error("check_relation", entailed), "code", None) == "unsupported_parameter_value")
    check("check_relation: an unknown evidence_scope fails",
          getattr(request_error("check_relation", {**relation, "evidence_scope": "guessed"}), "code", None)
          == "invalid_parameter")
    check("check_relation: a literal object, normalized",
          validate_operation_request("check_relation", {**relation, "object": {"literal": {"lexical_form": "18"}}})
          ["parameters"]["object"] == {"literal": {"lexical_form": "18", "datatype": None, "language": None}})
    check("an unknown operation fails", getattr(request_error("run_sparql", {}), "code", None) == "unknown_operation")
    check("an unknown parameter fails",
          getattr(request_error("get_axioms", {"entity_uris": [EX + "A"], "depth": 3}), "code", None)
          == "unknown_parameter")
    check("a missing required parameter fails",
          getattr(request_error("get_hierarchy", {"entity_uris": [EX + "A"]}), "code", None) == "missing_parameter")
    check("a boolean is not an integer",
          request_error("get_axioms", {"entity_uris": [EX + "A"], "max_results": True}) is not None)
    first = validate_operation_request("get_hierarchy", {"entity_uris": [EX + "A"], "hierarchy_kind": "class"})
    first["parameters"]["entity_uris"].append("mutated")
    second = validate_operation_request("get_hierarchy", {"hierarchy_kind": "class", "entity_uris": [EX + "A"]})
    check("deterministic: declaration order, plain JSON, defaults never shared between results",
          list(second["parameters"]) == ["entity_uris", "hierarchy_kind", "direction", "include_equivalents",
                                         "max_expression_depth", "max_depth", "max_results"] and second["parameters"]["entity_uris"]
          == [EX + "A"] and isinstance(second["parameters"]["entity_uris"], list))
    check("every one of the nine operations accepts a minimal valid request",
          all(validate_operation_request(name, params) for name, params in _minimal_requests().items()))


def requester_checks():
    check("compare_entities: only ontology_linker",
          requester_allowed("compare_entities", LINKER)
          and not any(requester_allowed("compare_entities", r) for r in ALL if r != LINKER))
    check("constraint_planner: nothing, it calls no model",
          not any(requester_allowed(name, PLANNER) for name in OPERATION_NAMES))
    check("ontology_linker: describe, compare, find_properties and get_hierarchy; nothing else",
          {name for name in OPERATION_NAMES if requester_allowed(name, LINKER)}
          == {"describe_entities", "compare_entities", "find_properties", "get_hierarchy"})
    check("a generic or model-role name is never allowed",
          not any(requester_allowed(name, r) for name in OPERATION_NAMES for r in ("grounder", "critic", "synthesis",
                                                                                   "planner")))
    check("requester_allowed on an unknown operation raises",
          isinstance(_raises(lambda: requester_allowed("run_sparql", LINKER)), OperationRequestError))


def envelope_checks():
    agent = {"request_type": "find_properties", "purpose": "properties of mixtures",
             "parameters": {"domain_uris": [EX + "Mixture"]}}
    check("agent request: exactly request_type, purpose, parameters", validate_agent_request(agent))
    check("agent request: constraint_id (and every runtime field) is refused",
          all(isinstance(_raises(lambda f=field: validate_agent_request({**agent, f: "x"})), ContractViolation)
              for field in ("request_id", "execution_id", "constraint_id", "requester", "ontology_ref", "budget")))
    effective = {"request_id": "Q:run-1:1", "execution_id": "run-1", "constraint_id": None,
                 "requester": "ontology_linker", "ontology_ref": {"snapshot_id": "onto:1", "filename": "o.ttl",
                                                                  "format": "turtle"},
                 "budget": {"call_index": 1, "remaining_calls": None}, "request_type": "find_properties",
                 "purpose": "properties of mixtures", "parameters": {"domain_uris": [EX + "Mixture"]},
                 "parameter_sources": {"domain_uris": "agent"}, "alias_resolution": {}}
    check("effective request: runtime fields, constraint_id None for a requirement-scope query",
          validate_effective_request(effective))
    check("effective request: parameter sources agent, default and runtime are valid",
          validate_effective_request({**effective, "parameters": {"domain_uris": [EX + "Mixture"], "limit": 50,
                                                                  "mention": "C1.M1"},
                                      "parameter_sources": {"domain_uris": "agent", "limit": "default",
                                                            "mention": "runtime"}}))
    check("effective request: an unknown parameter source is refused",
          isinstance(_raises(lambda: validate_effective_request({**effective, "parameter_sources": {
              "domain_uris": "model"}})), ContractViolation))
    evidence = {"evidence_id": "ev:run-1:1", "kind": "ontology_assertion", "dedupe_key": None, "fact_key": None,
                "ontology_ref": "onto:1", "produced_by": {"component": "ontology_context", "request_id": "Q:run-1:1"},
                "subject": EX + "id", "predicate": "http://www.w3.org/2000/01/rdf-schema#domain",
                "object": {"uri": EX + "Mixture"}}
    metadata = {"ontology_ref": "onto:1", "truncated": False, "truncation": [],
                "input_coverage": [{"input": EX + "Mixture", "status": "found"}],
                "scope_note": "asserted declarations only"}
    result = {"property_uri": EX + "id", "entity_types": ["datatype_property"], "matched_on": ["domain"],
              "declaration_evidence_ids": ["ev:run-1:1"]}
    response = {"request_id": "Q:run-1:1", "request_type": "find_properties", "status": "success",
                "results": [result], "evidence": [evidence], "metadata": metadata, "warnings": [], "error": None}
    check("response: success", validate_response(response))
    empty = {**response, "status": "empty", "results": [], "evidence": []}
    check("response: empty (executed, nothing found in scope)", validate_response(empty))
    missing = {**metadata, "input_coverage": [{"input": EX + "Mixture", "status": "found"},
                                              {"input": EX + "Nothing", "status": "not_found"}]}
    check("response: an input not in the ontology makes a partial response, not an error",
          validate_response({**response, "status": "partial", "metadata": missing,
                             "warnings": [{"code": "uri_not_in_ontology", "message": "not found",
                                           "item": EX + "Nothing"}]})
          and isinstance(_raises(lambda: validate_response({**response, "metadata": missing})), ContractViolation))
    truncated = {**metadata, "truncated": True, "truncation": [{"dimension": "limit", "limit": 10, "omitted": None}]}
    check("response: truncation makes it partial",
          validate_response({**response, "status": "partial", "metadata": truncated}))
    error = {**empty, "status": "error", "error": {"code": "invalid_parameters", "message": "bad", "retryable": False,
                                                   "parameter": "limit"}}
    check("response: error carries the error and no results; others carry none",
          validate_response(error)
          and isinstance(_raises(lambda: validate_response({**response, "error": error["error"]})), ContractViolation))
    check("response: results cite only evidence present in the response",
          isinstance(_raises(lambda: validate_response({**response, "results": [
              {**result, "declaration_evidence_ids": ["ev:run-1:9"]}]})), ContractViolation))


def contract_closure_checks():
    registry = default_operation_registry()
    uri = [EX + "A"]
    check("find_properties.match_mode declares only direct",
          registry.operation("find_properties").parameters["match_mode"].allowed_values == ("direct",))
    check("find_properties: direct is the default and valid",
          validate_operation_request("find_properties", {"domain_uris": uri})["parameters"]["match_mode"] == "direct"
          and validate_operation_request("find_properties", {"domain_uris": uri, "match_mode": "direct"}))
    error = request_error("find_properties", {"domain_uris": uri, "match_mode": "hierarchy_aware"})
    check("find_properties: hierarchy_aware is refused", error is not None and error.code == "invalid_parameter"
          and error.parameter == "match_mode")
    error = request_error("find_properties", {"domain_uris": uri, "match_mode": "hierarchy_aware"},
                          enforce_availability=False)
    check("find_properties: hierarchy_aware is refused by the schema itself, not only by availability",
          error is not None and error.code == "invalid_parameter")
    axiom_types = registry.operation("get_axioms").parameters["axiom_types"]
    check("get_axioms: has_key is not declared, in the values or in the default",
          "has_key" not in axiom_types.allowed_values and "has_key" not in axiom_types.default)
    error = request_error("get_axioms", {"entity_uris": uri, "axiom_types": ["has_key"]})
    check("get_axioms: a request for has_key is refused", error is not None and error.code == "invalid_parameter"
          and error.parameter == "axiom_types")
    depth = registry.operation("get_hierarchy").parameters["max_expression_depth"]
    others = [registry.operation(name).parameters["max_expression_depth"]
              for name in ("describe_entities", "get_property_structure", "get_axioms")]
    check("get_hierarchy.max_expression_depth follows the other operations' limits (integer, default, bounds)",
          all((depth.type, depth.default, depth.minimum, depth.maximum, depth.required)
              == (other.type, other.default, other.minimum, other.maximum, other.required) for other in others))
    hierarchy = {"entity_uris": uri, "hierarchy_kind": "class"}
    check("get_hierarchy: max_expression_depth defaults to 4, source default",
          validate_operation_request("get_hierarchy", hierarchy)["parameters"]["max_expression_depth"] == 4
          and validate_operation_request("get_hierarchy", hierarchy)["parameter_sources"]["max_expression_depth"]
          == "default")
    check("get_hierarchy: max_expression_depth 1 and 8 are valid",
          all(validate_operation_request("get_hierarchy", {**hierarchy, "max_expression_depth": n}) for n in (1, 8)))
    check("get_hierarchy: max_expression_depth 0, 9 and a boolean are refused",
          all(request_error("get_hierarchy", {**hierarchy, "max_expression_depth": n}) is not None
              for n in (0, 9, True)))
    for operation, name in (("get_neighborhood", "predicate_filters"), ("find_connections", "allowed_predicates")):
        spec = registry.operation(operation).parameters[name]
        base = _minimal_requests()[operation]
        predicates = [f"{EX}p{n}" for n in range(spec.max_items + 1)]
        check(f"{operation}.{name}: bounded ({spec.max_items}), still empty by default",
              spec.max_items == 20 and validate_operation_request(operation, base)["parameters"][name] == [])
        check(f"{operation}.{name}: exactly the bound is valid, one more is refused",
              validate_operation_request(operation, {**base, name: predicates[:-1]})
              and request_error(operation, {**base, name: predicates}).code == "invalid_parameter")
    open_ended = {(operation, name) for operation, spec in registry.operations.items()
                  for name, param in spec.parameters.items()
                  if param.is_list and param.allowed_values is None and param.max_items is None}
    check("every list of open values is bounded, but describe_entities.preferred_languages (in production, unchanged)",
          open_ended == {("describe_entities", "preferred_languages")})
    check("the operations and the requester matrix are the approved ones",
          tuple(registry.operations) == OPERATION_NAMES
          and {name: set(spec.allowed_requesters) for name, spec in registry.operations.items()} == MATRIX)


def _minimal_requests():
    uri = [EX + "A"]
    return {"describe_entities": {"entity_uris": uri},
            "compare_entities": {"candidate_uris": [EX + "A", EX + "B"], "mention": "R.M1"},
            "get_hierarchy": {"entity_uris": uri, "hierarchy_kind": "property"},
            "get_property_structure": {"property_uris": uri},
            "find_properties": {"range_uris": uri},
            "get_neighborhood": {"entity_uris": uri},
            "find_connections": {"source_uris": uri, "target_uris": uri},
            "get_axioms": {"entity_uris": uri},
            "check_relation": {"subject_uri": EX + "A", "predicate_uri": EX + "p", "object": {"uri": EX + "B"}}}


def _runtime_agent_names():
    """Every ontology-grounded agent's Agent.name (importing the runtime is fine in a test)."""
    from text2shacl.workflows.full import workflow
    from text2shacl.workflows.base import Agent
    return {cls.name for _, cls in inspect.getmembers(workflow, inspect.isclass)
            if issubclass(cls, Agent) and cls.name}


def _immutable(function):
    try:
        function()
    except (TypeError, AttributeError):
        return True
    return False


def _raises(function):
    try:
        function()
    except Exception as exc:  # the caller checks which
        return exc
    return None


if __name__ == "__main__":
    sys.exit(main())
