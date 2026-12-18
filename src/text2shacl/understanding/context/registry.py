"""The Ontology Context operation registry: ``ontology_context_operations.yaml``, loaded, checked, frozen.

The YAML declares the capabilities agents may request from Ontology Context —
each operation's allowed requesters, its parameters (their only definition) and
the result type it returns. It is not ``context_profiles.yaml``: that file
describes Text2SHACL's internal retrieval mechanisms and is read by
``text2shacl.shacl.constraint_registry``; this one is the API agents see. Nothing here
executes an operation, reads a graph or checks that a URI exists: only the
declaration, the shape of a request's parameters and who may ask.

* ``load_operation_registry`` / ``default_operation_registry``: strict loading
  (unknown keys, duplicate keys, inconsistent bounds or defaults are errors).
* ``validate_operation_request``: a request's parameters against the declaration
  — unknown, missing, typed, bounded, enumerated, declarative constraints, then
  defaults — as a deterministic, plain-JSON result.
* ``requester_allowed``: whether a runtime component may request an operation.
  The requester is the runtime's identity of the calling component, never a
  value a model wrote.

Requester names are runtime component names (``Agent.name``). This module does
not import the agents (that would build the multi-agent system): it names them
in ``RUNTIME_COMPONENTS`` — kept equal to the agents' ``name`` by a test — plus
``RESERVED_COMPONENTS``, components the architecture plans but that do not exist
yet (none now: ``ontology_linker``, once reserved, is an agent).
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, FrozenSet, Iterable, Mapping, Optional, Tuple

import yaml

from text2shacl.understanding.context.contracts import RESULT_TYPES
from text2shacl.understanding.ontology_contracts import ENTITY_CARD_FIELDS, is_iri, is_language_tag

OPERATIONS_FILE = Path(__file__).resolve().parents[2] / "resources" / "registries" / \
    "ontology_context_operations.yaml"

# The operations the architecture defines; the YAML declares exactly these.
OPERATION_NAMES = ("describe_entities", "compare_entities", "get_hierarchy", "get_property_structure",
                   "find_properties", "get_neighborhood", "find_connections", "get_axioms", "check_relation")
# The ontology-grounded system's components, by their Agent.name (equality checked by a test).
RUNTIME_COMPONENTS = frozenset({
    "requirement_decomposer", "ontology_linker", "ontology_target_selector", "ontology_context", "semantic_grounder",
    "constraint_planner", "core_generator", "sparql_generator", "direct_sparql_synthesizer",
    "constraint_validator", "constraint_critic", "corrector", "integrator", "serializer",
    "final_document_validator", "hitl_draft_fallback", "review_agent", "generation_guidance_resolver",
    "document_composer"})
# Planned components that do not exist yet: named explicitly, never pretended to exist.
RESERVED_COMPONENTS: frozenset = frozenset()

# Declarative constraint kinds this loader implements (and nothing more).
CONSTRAINT_KINDS = ("at_least_one_non_empty",)
CARDINALITIES = ("one_per_found_input", "one_per_candidate", "many", "exactly_one")

_TOP_KEYS = ("metadata", "parameter_types", "operations")
_METADATA_KEYS = ("name", "version", "principle", "absence_semantics", "requester_identity")
_OPERATION_KEYS = ("description", "allowed_requesters", "parameters", "constraints", "response_schema")
_PARAMETER_KEYS = ("type", "required", "description", "default", "minimum", "maximum", "min_items", "max_items",
                   "allowed_values", "available_values")
_NAME = re.compile(r"[a-z][a-z0-9_]*")
_MENTION_ID = re.compile(r"(?:C[1-9]\d*|R)\.M[1-9]\d*")


class OperationRegistryError(Exception):
    """The operation registry file is missing, unreadable or inconsistent: a configuration problem."""


class OperationRequestError(ValueError):
    """A request the declaration refuses. ``code``: unknown_operation, unknown_parameter, missing_parameter,
    invalid_parameter, constraint_violation or unsupported_parameter_value; ``parameter``: the one at fault."""

    def __init__(self, code: str, message: str, parameter: Optional[str] = None):
        super().__init__(message)
        self.code, self.parameter = code, parameter


# --- parameter types: the implemented ones (the YAML declares them, and must agree) ----------------------

class _Invalid(Exception):
    pass


def _string(value):
    if not isinstance(value, str) or not value.strip():
        raise _Invalid("must be a non-empty string")
    return value


def _integer(value):
    if not isinstance(value, int) or isinstance(value, bool):
        raise _Invalid("must be an integer")
    return value


def _boolean(value):
    if not isinstance(value, bool):
        raise _Invalid("must be true or false")
    return value


def _entity_uri(value):
    if not is_iri(value):
        raise _Invalid(f"{value!r} is not an absolute IRI")
    return value


def _language_tag(value):
    if not is_language_tag(value):
        raise _Invalid(f"{value!r} is not a language tag")
    return value


def _mention_ref(value):
    if not isinstance(value, str) or not _MENTION_ID.fullmatch(value):
        raise _Invalid(f"{value!r} is not a mention id (C<n>.M<k> or R.M<k>)")
    return value


def _rdf_term(value):
    if not isinstance(value, Mapping) or len(value) != 1 or not ({"uri", "literal"} & set(value)):
        raise _Invalid('must be {"uri": ...} or {"literal": {...}}')
    if "uri" in value:
        return {"uri": _entity_uri(value["uri"])}
    literal = value["literal"]
    if not isinstance(literal, Mapping) or "lexical_form" not in literal or \
            set(literal) - {"lexical_form", "datatype", "language"}:
        raise _Invalid('a literal is {"lexical_form", "datatype"?, "language"?}')
    if not isinstance(literal["lexical_form"], str):
        raise _Invalid("a literal's lexical_form is a string")
    datatype, language = literal.get("datatype"), literal.get("language")
    if datatype is not None:
        _entity_uri(datatype)
    if language is not None:
        _language_tag(language)
    if datatype is not None and language is not None:
        raise _Invalid("a language-tagged literal has no datatype")
    return {"literal": {"lexical_form": literal["lexical_form"], "datatype": datatype, "language": language}}


# name -> (json kind, item checker name or None, checker of a scalar value)
_SCALARS = {"string": _string, "integer": _integer, "boolean": _boolean, "entity_uri": _entity_uri,
            "mention_ref": _mention_ref, "rdf_term": _rdf_term, "language_tag": _language_tag, "enum": _string}
_IMPLEMENTED_TYPES = {
    "string": ("string", None), "integer": ("integer", None), "boolean": ("boolean", None),
    "enum": ("string", None), "enum_list": ("array", "enum"), "entity_uri": ("string", None),
    "entity_uri_list": ("array", "entity_uri"), "mention_ref": ("string", None),
    "language_tag_list": ("array", "language_tag"), "rdf_term": ("object", None),
}
_LIST_TYPES = frozenset(name for name, (kind, _) in _IMPLEMENTED_TYPES.items() if kind == "array")
_ENUM_TYPES = frozenset({"enum", "enum_list"})


# --- the frozen registry -------------------------------------------------------------------------------

@dataclass(frozen=True)
class ParameterSpec:
    name: str
    type: str
    required: bool
    description: str
    has_default: bool
    default: Any
    minimum: Optional[int]
    maximum: Optional[int]
    min_items: Optional[int]
    max_items: Optional[int]
    allowed_values: Optional[Tuple[str, ...]]
    available_values: Optional[Tuple[str, ...]]

    @property
    def is_list(self) -> bool:
        return self.type in _LIST_TYPES


@dataclass(frozen=True)
class ConstraintSpec:
    kind: str
    parameters: Tuple[str, ...]


@dataclass(frozen=True)
class OperationSpec:
    name: str
    description: str
    allowed_requesters: FrozenSet[str]
    # In declaration order (the order a validated request lists them).
    parameters: Mapping[str, ParameterSpec]
    constraints: Tuple[ConstraintSpec, ...]
    result_type: str
    cardinality: str


@dataclass(frozen=True)
class OperationRegistry:
    operations: Mapping[str, OperationSpec]
    parameter_types: Mapping[str, Mapping[str, Any]]
    metadata: Mapping[str, Any]

    def operation(self, name: str) -> OperationSpec:
        spec = self.operations.get(name) if isinstance(name, str) else None
        if spec is None:
            raise OperationRequestError("unknown_operation", f"unknown operation {name!r}; expected one of "
                                                             f"{', '.join(self.operations)}")
        return spec


# --- loading -------------------------------------------------------------------------------------------

class _UniqueKeyLoader(yaml.SafeLoader):
    """safe_load that refuses a mapping with a key twice (yaml.safe_load keeps the last silently)."""


def _no_duplicate_keys(loader, node, deep=False):
    keys = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in keys:
            raise OperationRegistryError(f"duplicate key {key!r} (line {key_node.start_mark.line + 1})")
        keys.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _no_duplicate_keys)


def _read(path: Path) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = yaml.load(handle, Loader=_UniqueKeyLoader)  # noqa: S506 - a SafeLoader subclass
    except FileNotFoundError:
        raise OperationRegistryError(f"missing operation registry file {path}") from None
    except yaml.YAMLError as exc:
        raise OperationRegistryError(f"{path.name} is not valid YAML: {exc}") from None
    if not isinstance(data, dict):
        raise OperationRegistryError(f"{path.name}: the root must be a mapping")
    return data


def _mapping(value, where: str, required=(), allowed=None) -> dict:
    if not isinstance(value, dict):
        raise OperationRegistryError(f"{where} must be a mapping")
    missing = [key for key in required if key not in value]
    if missing:
        raise OperationRegistryError(f"{where}: missing {', '.join(missing)}")
    if allowed is not None:
        unknown = sorted(set(value) - set(allowed))
        if unknown:
            raise OperationRegistryError(f"{where}: unknown key(s) {', '.join(map(str, unknown))}")
    return value


def _string_list(value, where: str, allow_empty: bool = False) -> Tuple[str, ...]:
    if not isinstance(value, list) or (not value and not allow_empty) \
            or not all(isinstance(item, str) and item for item in value):
        raise OperationRegistryError(f"{where} must be a {'' if allow_empty else 'non-empty '}list of strings")
    if len(set(value)) != len(value):
        raise OperationRegistryError(f"{where} lists a value twice")
    return tuple(value)


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value):
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(item) for item in value]
    return copy.deepcopy(value)


def _check_value(spec: ParameterSpec, value, *, enforce_availability: bool):
    """``value`` for ``spec``, as plain JSON; raises _Invalid (or OperationRequestError for an unavailable
    value)."""
    kind, item = _IMPLEMENTED_TYPES[spec.type]
    if kind == "array":
        if not isinstance(value, (list, tuple)):
            raise _Invalid("must be a list")
        items = [_SCALARS[item](element) for element in value]
        if spec.type == "enum_list":
            unknown = [element for element in items if element not in spec.allowed_values]
            if unknown:
                raise _Invalid(f"{', '.join(map(repr, unknown))} not among {', '.join(spec.allowed_values)}")
        if len({repr(element) for element in items}) != len(items):
            raise _Invalid("lists a value twice")
        if spec.min_items is not None and len(items) < spec.min_items:
            raise _Invalid(f"needs at least {spec.min_items} item(s), not {len(items)}")
        if spec.max_items is not None and len(items) > spec.max_items:
            raise _Invalid(f"allows at most {spec.max_items} item(s), not {len(items)}")
        if enforce_availability and spec.available_values is not None:
            unavailable = [element for element in items if element not in spec.available_values]
            if unavailable:
                raise OperationRequestError("unsupported_parameter_value",
                                            f"{spec.name}: {', '.join(map(repr, unavailable))} declared but not "
                                            f"available yet; available: {', '.join(spec.available_values)}",
                                            spec.name)
        return items
    checked = _SCALARS[spec.type](value)
    if spec.type == "integer":
        if spec.minimum is not None and checked < spec.minimum:
            raise _Invalid(f"{checked} is below the minimum {spec.minimum}")
        if spec.maximum is not None and checked > spec.maximum:
            raise _Invalid(f"{checked} is above the maximum {spec.maximum}")
    if spec.type == "enum":
        if checked not in spec.allowed_values:
            raise _Invalid(f"{checked!r} is not one of {', '.join(spec.allowed_values)}")
        if enforce_availability and spec.available_values is not None and checked not in spec.available_values:
            raise OperationRequestError("unsupported_parameter_value",
                                        f"{spec.name}: {checked!r} is declared but not available yet; available: "
                                        f"{', '.join(spec.available_values)}", spec.name)
    return _thaw(checked)


def _parameter(name, entry, where, types) -> ParameterSpec:
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise OperationRegistryError(f"{where}: {name!r} is not a parameter name (lower_snake_case)")
    _mapping(entry, where, ("type", "required", "description"), _PARAMETER_KEYS)
    type_name = entry["type"]
    if type_name not in types:
        raise OperationRegistryError(f"{where}: unknown parameter type {type_name!r}")
    if not isinstance(entry["required"], bool):
        raise OperationRegistryError(f"{where}: required must be true or false")
    if not isinstance(entry["description"], str) or not entry["description"].strip():
        raise OperationRegistryError(f"{where}: description must be a non-empty string")
    is_list, is_enum = type_name in _LIST_TYPES, type_name in _ENUM_TYPES
    allowed = available = None
    if is_enum:
        if "allowed_values" not in entry:
            raise OperationRegistryError(f"{where}: an {type_name} parameter needs allowed_values")
        allowed = _string_list(entry["allowed_values"], f"{where}: allowed_values")
    elif "allowed_values" in entry:
        raise OperationRegistryError(f"{where}: allowed_values only for enum and enum_list parameters")
    if "available_values" in entry:
        if not is_enum:
            raise OperationRegistryError(f"{where}: available_values only for enum and enum_list parameters")
        available = _string_list(entry["available_values"], f"{where}: available_values")
        if set(available) - set(allowed):
            raise OperationRegistryError(f"{where}: available_values must be among allowed_values")
    bounds = {}
    for key in ("minimum", "maximum"):
        if key in entry:
            if type_name != "integer":
                raise OperationRegistryError(f"{where}: {key} only for integer parameters")
            if not isinstance(entry[key], int) or isinstance(entry[key], bool):
                raise OperationRegistryError(f"{where}: {key} must be an integer")
            bounds[key] = entry[key]
    for key in ("min_items", "max_items"):
        if key in entry:
            if not is_list:
                raise OperationRegistryError(f"{where}: {key} only for list parameters")
            if not isinstance(entry[key], int) or isinstance(entry[key], bool) or entry[key] < 0:
                raise OperationRegistryError(f"{where}: {key} must be a non-negative integer")
            bounds[key] = entry[key]
    if bounds.get("minimum") is not None and bounds.get("maximum") is not None \
            and bounds["minimum"] > bounds["maximum"]:
        raise OperationRegistryError(f"{where}: minimum {bounds['minimum']} > maximum {bounds['maximum']}")
    if bounds.get("min_items") is not None and bounds.get("max_items") is not None \
            and bounds["min_items"] > bounds["max_items"]:
        raise OperationRegistryError(f"{where}: min_items {bounds['min_items']} > max_items {bounds['max_items']}")
    has_default = "default" in entry
    if has_default and entry["required"]:
        raise OperationRegistryError(f"{where}: a required parameter has no default")
    spec = ParameterSpec(name=name, type=type_name, required=entry["required"], description=entry["description"],
                         has_default=has_default, default=None, minimum=bounds.get("minimum"),
                         maximum=bounds.get("maximum"), min_items=bounds.get("min_items"),
                         max_items=bounds.get("max_items"), allowed_values=allowed, available_values=available)
    if has_default:
        try:
            default = _check_value(spec, entry["default"], enforce_availability=True)
        except (_Invalid, OperationRequestError) as exc:
            raise OperationRegistryError(f"{where}: default {entry['default']!r} is invalid: {exc}") from None
        spec = ParameterSpec(**{**spec.__dict__, "default": _freeze(default)})
    return spec


def _operation(name, entry, types, requesters) -> OperationSpec:
    where = f"operations.{name}"
    _mapping(entry, where, _OPERATION_KEYS, _OPERATION_KEYS)
    if not isinstance(entry["description"], str) or not entry["description"].strip():
        raise OperationRegistryError(f"{where}: description must be a non-empty string")
    allowed = _string_list(entry["allowed_requesters"], f"{where}: allowed_requesters")
    unknown = sorted(set(allowed) - requesters)
    if unknown:
        raise OperationRegistryError(f"{where}: unknown requester(s) {', '.join(unknown)}; requesters are "
                                     f"runtime component names (or reserved ones)")
    raw_parameters = _mapping(entry["parameters"], f"{where}.parameters")
    if not raw_parameters:
        raise OperationRegistryError(f"{where}: declares no parameter")
    parameters = {param: _parameter(param, spec, f"{where}.parameters.{param}", types)
                  for param, spec in raw_parameters.items()}
    if not isinstance(entry["constraints"], list):
        raise OperationRegistryError(f"{where}: constraints must be a list")
    constraints = []
    for n, raw in enumerate(entry["constraints"]):
        here = f"{where}.constraints[{n}]"
        _mapping(raw, here, ("kind", "parameters"), ("kind", "parameters"))
        if raw["kind"] not in CONSTRAINT_KINDS:
            raise OperationRegistryError(f"{here}: unknown constraint kind {raw['kind']!r}; implemented: "
                                         f"{', '.join(CONSTRAINT_KINDS)}")
        names = _string_list(raw["parameters"], f"{here}: parameters")
        for param in names:
            if param not in parameters:
                raise OperationRegistryError(f"{here}: references unknown parameter {param!r}")
            if not parameters[param].is_list:
                raise OperationRegistryError(f"{here}: {raw['kind']} applies to list parameters, not {param!r}")
        constraints.append(ConstraintSpec(raw["kind"], names))
    schema = _mapping(entry["response_schema"], f"{where}.response_schema", ("result_type", "cardinality"),
                      ("result_type", "cardinality"))
    if schema["result_type"] not in RESULT_TYPES:
        raise OperationRegistryError(f"{where}.response_schema: unknown result_type {schema['result_type']!r}; "
                                     f"defined: {', '.join(RESULT_TYPES)}")
    if schema["cardinality"] not in CARDINALITIES:
        raise OperationRegistryError(f"{where}.response_schema: cardinality must be one of "
                                     f"{', '.join(CARDINALITIES)}")
    return OperationSpec(name=name, description=entry["description"], allowed_requesters=frozenset(allowed),
                         parameters=MappingProxyType(parameters), constraints=tuple(constraints),
                         result_type=schema["result_type"], cardinality=schema["cardinality"])


def load_operation_registry(path: Path = OPERATIONS_FILE,
                            known_requesters: Optional[Iterable[str]] = None) -> OperationRegistry:
    """Read, check and freeze the operation registry. ``known_requesters``: the component names an
    ``allowed_requesters`` entry may use (default: ``RUNTIME_COMPONENTS`` and ``RESERVED_COMPONENTS``)."""
    path = Path(path)
    data = _read(path)
    _mapping(data, path.name, _TOP_KEYS, _TOP_KEYS)
    metadata = _mapping(data["metadata"], "metadata", ("name", "version"), _METADATA_KEYS)
    requesters = frozenset(known_requesters) if known_requesters is not None \
        else RUNTIME_COMPONENTS | RESERVED_COMPONENTS

    types = _mapping(data["parameter_types"], "parameter_types")
    for name, entry in types.items():
        where = f"parameter_types.{name}"
        _mapping(entry, where, ("json", "description"), ("json", "items", "description"))
        if name not in _IMPLEMENTED_TYPES:
            raise OperationRegistryError(f"{where}: no validator implements this type; implemented: "
                                         f"{', '.join(_IMPLEMENTED_TYPES)}")
        if (entry["json"], entry.get("items")) != _IMPLEMENTED_TYPES[name]:
            expected = _IMPLEMENTED_TYPES[name]
            raise OperationRegistryError(f"{where}: declared as json {entry['json']!r} items {entry.get('items')!r}; "
                                         f"the implementation is json {expected[0]!r} items {expected[1]!r}")

    operations = _mapping(data["operations"], "operations")
    if set(operations) != set(OPERATION_NAMES):
        missing, unknown = set(OPERATION_NAMES) - set(operations), set(operations) - set(OPERATION_NAMES)
        raise OperationRegistryError(
            f"operations must declare exactly {', '.join(OPERATION_NAMES)}"
            + (f"; missing {', '.join(sorted(missing))}" if missing else "")
            + (f"; unknown {', '.join(sorted(map(str, unknown)))}" if unknown else ""))
    specs = {name: _operation(name, entry, types, requesters) for name, entry in operations.items()}
    # describe_entities projects EntityCard fields: its ``fields`` values are EntityCard's projectable fields.
    fields = specs["describe_entities"].parameters.get("fields")
    if fields is None or set(fields.allowed_values) - set(ENTITY_CARD_FIELDS):
        raise OperationRegistryError("operations.describe_entities.parameters.fields: allowed_values must be "
                                     f"EntityCard fields ({', '.join(ENTITY_CARD_FIELDS)})")
    return OperationRegistry(operations=MappingProxyType(specs), parameter_types=_freeze(types),
                             metadata=_freeze(metadata))


@lru_cache(maxsize=1)
def default_operation_registry() -> OperationRegistry:
    """The packaged registry, loaded once per process (read-only)."""
    return load_operation_registry()


# --- requests ------------------------------------------------------------------------------------------

def validate_operation_request(operation_name: str, parameters: Any, registry: Optional[OperationRegistry] = None,
                               *, enforce_availability: bool = True) -> Dict[str, Any]:
    """A request's parameters against the declaration, as ``{"request_type", "parameters",
    "parameter_sources"}`` — parameters in declaration order, defaults applied, plain JSON. Schema only:
    no URI is looked up, nothing is executed. ``enforce_availability``: refuse a declared value that is not
    available yet (``unsupported_parameter_value``); off, only the schema is checked."""
    spec = (registry or default_operation_registry()).operation(operation_name)
    if not isinstance(parameters, Mapping):
        raise OperationRequestError("invalid_parameter", "parameters must be a mapping")
    unknown = sorted(set(parameters) - set(spec.parameters), key=str)
    if unknown:
        raise OperationRequestError("unknown_parameter", f"{operation_name}: unknown parameter(s) "
                                    f"{', '.join(map(str, unknown))}; declared: {', '.join(spec.parameters)}",
                                    str(unknown[0]))
    values, sources = {}, {}
    for name, param in spec.parameters.items():
        if name in parameters:
            try:
                values[name] = _check_value(param, parameters[name], enforce_availability=enforce_availability)
            except _Invalid as exc:
                raise OperationRequestError("invalid_parameter", f"{operation_name}.{name}: {exc}", name) from None
            sources[name] = "agent"
        elif param.required:
            raise OperationRequestError("missing_parameter", f"{operation_name}: {name} is required", name)
        elif param.has_default:
            values[name], sources[name] = _thaw(param.default), "default"
    for constraint in spec.constraints:
        if constraint.kind == "at_least_one_non_empty" and \
                not any(values.get(name) for name in constraint.parameters):
            raise OperationRequestError("constraint_violation", f"{operation_name}: at least one of "
                                        f"{', '.join(constraint.parameters)} must be a non-empty list",
                                        constraint.parameters[0])
    return {"request_type": operation_name, "parameters": values, "parameter_sources": sources}


def requester_allowed(operation_name: str, requester: str, registry: Optional[OperationRegistry] = None) -> bool:
    """Whether the runtime component ``requester`` (its Agent.name, from the runtime — never from a model)
    may request ``operation_name``; an unknown operation raises OperationRequestError."""
    return requester in (registry or default_operation_registry()).operation(operation_name).allowed_requesters
