"""Load and validate one run configuration v1 (``examples/single/advanced.yaml``).

Strict by design: an unknown key, a wrong type, a value out of range or two
settings that contradict each other is an ``invalid_configuration`` error,
raised before anything is written or any model is called. Relative input
paths resolve against the YAML file's directory (never the working
directory); an inline value takes precedence over its ``*_file`` twin, and
the file it shadows is recorded, never mixed in.

Precedence: defaults -> YAML -> CLI overrides (dotted paths, applied to the
YAML document before validation).
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

import yaml
from rdflib import RDF, SH, Graph
from rdflib.util import guess_format

from text2shacl.inference.defaults import DEFAULT_TEMPERATURE
from text2shacl.inference.chat_template import DEFAULT_CHAT_TEMPLATE_PROFILE
from text2shacl.runtime.execution_budget import BUDGET_RESOURCES, BUDGET_SCOPES, UNLIMITED, BudgetLimits, ResourceLimits
from text2shacl.runtime.human_interaction import DEFAULT_INTERACTION_MODE, INTERACTION_MODES
from text2shacl.review.uncertainty_policy import DEFAULT_REVIEW_SENSITIVITY, validate_review_sensitivity
from text2shacl.workflows.base import SupplementaryValue, SemanticClarificationInput, check_clarification_conflicts
from text2shacl.config.schema import (
    AGENT_ROLES,
    ON_DEMAND_AGENT_ROLES,
    BATCH_ITEM_FIELDS,
    BATCH_MODES,
    COMBINED_FORBIDDEN_FIELDS,
    INFERENCE_BACKENDS,
    CHAT_TEMPLATE_PROFILE_VALUES,
    MAX_CONTEXT_ROUNDS,
    DEFAULT_MAX_NEW_TOKENS,
    MAX_NEW_TOKENS,
    MAX_TEMPERATURE,
    SUPPLEMENTARY_DATATYPES,
    TARGET_PROPERTY_TYPES,
    TARGET_TYPES,
    TRACE_MODES,
    AgentOverride,
    BatchItem,
    ContextRounds,
    DemonstrationSettings,
    GenerationSettings,
    InferenceSettings,
    InputDocument,
    InputSettings,
    HybridRetrievalSettings,
    InRunSemanticSettings,
    LexicalRetrievalSettings,
    LinkerContextSettings,
    OntologyContextConsumerSettings,
    OntologyLinkerSettings,
    OutputSettings,
    RateLimitSettings,
    RetrySettings,
    RunConfig,
    RunConfigError,
    SemanticRetrievalSettings,
    ShadowedInput,
    SystemSettings,
    TargetSettings,
    TimeoutSettings,
    TracingSettings,
    ValidationProfile,
    ValidationSettings,
)

_ROOT_KEYS = ("system", "input", "target", "generation", "inference", "ontology_linker", "ontology_context",
             "budgets", "validation", "tracing",
              "output")
_RETRY_KEYS = ("max_retries", "initial_delay_seconds", "backoff_multiplier", "max_delay_seconds",
               "respect_retry_after", "jitter_fraction", "coordinate_cooldown")
_AGENT_KEYS = ("backend", "model", "temperature", "max_new_tokens", "model_timeout_seconds", "retries",
               "chat_template_profile")
# An IRI: a scheme, ":", and no character an IRI excludes.
_IRI = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:[^\s<>\"{}|\\^`]+$")
_PREFIX_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*$|^$")
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_MISSING = object()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _Reader:
    """Reads one mapping of the document, recording where each value came from
    and refusing keys the contract does not define."""

    def __init__(self, data: Any, path: str, sources: Dict[str, str], cli_paths: set):
        if data is None:
            data = {}
        if not isinstance(data, Mapping):
            raise RunConfigError(path, "must be a mapping")
        self.data, self.path, self.sources, self.cli = data, path, sources, cli_paths

    def where(self, key: str) -> str:
        return f"{self.path}.{key}" if self.path else key

    def check_keys(self, allowed):
        unknown = sorted(str(k) for k in self.data if k not in allowed)
        if unknown:
            raise RunConfigError(self.path, f"unknown key(s): {', '.join(unknown)}; allowed: {', '.join(allowed)}")

    def raw(self, key: str, default: Any = None) -> Any:
        """The value, or ``default`` when absent or null (null means "not specified")."""
        value = self.data.get(key, _MISSING)
        where = self.where(key)
        if value is _MISSING or value is None:
            self.sources[where] = "default"
            return default
        self.sources[where] = "cli" if where in self.cli else "yaml"
        return value

    def given(self, key: str) -> bool:
        return self.data.get(key) is not None

    def child(self, key: str) -> "_Reader":
        return _Reader(self.data.get(key), self.where(key), self.sources, self.cli)

    def string(self, key: str, default: Optional[str] = None, *, allow_empty=False) -> Optional[str]:
        value = self.raw(key, default)
        if value is default:
            return value
        if not isinstance(value, str) or (not allow_empty and not value.strip()):
            raise RunConfigError(self.where(key), "must be a non-empty string")
        return value

    def boolean(self, key: str, default: bool) -> bool:
        value = self.raw(key, default)
        if not isinstance(value, bool):
            raise RunConfigError(self.where(key), "must be true or false")
        return value

    def integer(self, key: str, default: Optional[int], minimum=None, maximum=None) -> Optional[int]:
        value = self.raw(key, default)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise RunConfigError(self.where(key), "must be an integer")
        if (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
            raise RunConfigError(self.where(key), f"must be between {minimum} and {maximum}"
                                 if maximum is not None else f"must be at least {minimum}")
        return value

    def number(self, key: str, default: Optional[float], *, minimum=None, maximum=None, positive=False
               ) -> Optional[float]:
        value = self.raw(key, default)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RunConfigError(self.where(key), "must be a number")
        value = float(value)
        if positive and value <= 0:
            raise RunConfigError(self.where(key), "must be greater than 0")
        if minimum is not None and value < minimum:
            raise RunConfigError(self.where(key), f"must be at least {minimum}")
        if maximum is not None and value > maximum:
            raise RunConfigError(self.where(key), f"must be at most {maximum}")
        return value

    def choice(self, key: str, allowed, default: Optional[str] = None) -> Optional[str]:
        value = self.raw(key, default)
        if value is None:
            return None
        if value not in allowed:
            raise RunConfigError(self.where(key), f"must be one of {', '.join(allowed)}, not {value!r}")
        return value

    def iri(self, key: str) -> Optional[str]:
        value = self.string(key)
        if value is not None and not _IRI.match(value):
            raise RunConfigError(self.where(key), f"{value!r} is not an absolute IRI")
        return value


# -- document-level helpers --------------------------------------------------------------------------

def _apply_overrides(document: Dict[str, Any], overrides: Mapping[str, Any]) -> set:
    """CLI overrides, as dotted paths into the document (after the YAML, before validation)."""
    paths = set()
    for dotted, value in overrides.items():
        if value is None:
            continue
        keys = dotted.split(".")
        node = document
        for key in keys[:-1]:
            if not isinstance(node.get(key), dict):
                node[key] = {}
            node = node[key]
        node[keys[-1]] = value
        paths.add(dotted)
    return paths


def _resolve_path(base_dir: str, value: str) -> str:
    path = os.path.expanduser(value)
    return os.path.normpath(path if os.path.isabs(path) else os.path.join(base_dir, path))


def _read_file(where: str, base_dir: str, value: str) -> Tuple[str, bytes]:
    path = _resolve_path(base_dir, value)
    if not os.path.isfile(path):
        raise RunConfigError(where, f"file not found: {path}")
    try:
        with open(path, "rb") as handle:
            return path, handle.read()
    except OSError as exc:
        raise RunConfigError(where, f"cannot read {path}: {exc}")


def _text(where: str, data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise RunConfigError(where, "the file is not UTF-8 text")


_SHAPE_TYPES = (SH.NodeShape, SH.PropertyShape)


def _shapes_graph(where: str, path: str, text: str) -> Graph:
    """A SHACL file, parsed now (its syntax guessed from its name, else Turtle):
    a malformed file, or one without a single shape, is a configuration error."""
    graph = Graph()
    try:
        graph.parse(data=text, format=guess_format(path) or "turtle")
    except Exception as exc:
        raise RunConfigError(where, f"{path} is not valid RDF: {str(exc).splitlines()[0] if str(exc) else exc}")
    if not any((None, RDF.type, kind) in graph for kind in _SHAPE_TYPES) \
            and not any(str(predicate).startswith(str(SH)) for predicate in graph.predicates()):
        raise RunConfigError(where, f"{path} holds no SHACL shape")
    return graph


def _document(reader: _Reader, key: str, base_dir: str, shadowed: List[ShadowedInput], *,
              required: bool) -> Optional[InputDocument]:
    """``key`` inline, or ``key_file``: inline wins and the shadowed file is recorded."""
    inline = reader.string(key)
    file_value = reader.string(f"{key}_file")
    if inline is not None:
        if file_value is not None:
            path = _resolve_path(base_dir, file_value)
            digest = None
            if os.path.isfile(path):
                with open(path, "rb") as handle:
                    digest = _sha256(handle.read())
            shadowed.append(ShadowedInput(field=f"{reader.where(key)}_file", path=path, sha256=digest))
        return InputDocument(content=inline, source="inline")
    if file_value is not None:
        path, data = _read_file(reader.where(f"{key}_file"), base_dir, file_value)
        content = _text(reader.where(f"{key}_file"), data)
        if not content.strip():
            raise RunConfigError(reader.where(f"{key}_file"), "the file is empty")
        return InputDocument(content=content, source="file", path=path, sha256=_sha256(data))
    if required:
        raise RunConfigError(reader.where(key), f"either {key} or {key}_file must be provided")
    return None


def _retries(reader: _Reader, *, partial=False) -> Any:
    reader.check_keys(_RETRY_KEYS)
    defaults = RetrySettings()
    values = {
        "max_retries": reader.integer("max_retries", None if partial else defaults.max_retries, minimum=0),
        "initial_delay_seconds": reader.number("initial_delay_seconds",
                                               None if partial else defaults.initial_delay_seconds, minimum=0.0),
        "backoff_multiplier": reader.number("backoff_multiplier", None if partial else defaults.backoff_multiplier,
                                            minimum=1.0),
        "max_delay_seconds": reader.number("max_delay_seconds", None if partial else defaults.max_delay_seconds,
                                           minimum=0.0),
    }
    values["jitter_fraction"] = reader.number("jitter_fraction", None if partial else defaults.jitter_fraction,
                                              minimum=0.0, maximum=1.0)
    if values["jitter_fraction"] is not None and not 0 <= values["jitter_fraction"] <= 1:
        raise RunConfigError(reader.where("jitter_fraction"), "must be between 0 and 1")
    for key in ("respect_retry_after", "coordinate_cooldown"):
        values[key] = reader.boolean(key, getattr(defaults, key)) if not partial or reader.given(key) else None
    if partial:
        return {k: v for k, v in values.items() if v is not None}
    return RetrySettings(**values)


# -- the blocks -------------------------------------------------------------------------------------

def _system(reader: _Reader, base_dir: str = ".") -> SystemSettings:
    reader.check_keys(("name", "context_rounds", "recovery", "interaction_mode", "review_sensitivity",
                       "demonstrations"))
    rounds = reader.child("context_rounds")
    rounds.check_keys(("grounding", "direct", "critic"))
    defaults = ContextRounds()
    context_rounds = ContextRounds(**{stage: rounds.integer(stage, getattr(defaults, stage), 0, MAX_CONTEXT_ROUNDS)
                                      for stage in ("grounding", "direct", "critic")})
    recovery = reader.child("recovery")
    recovery.check_keys(("max_retries",))
    return SystemSettings(
        name=reader.string("name", "full"),
        context_rounds=context_rounds,
        recovery_max_retries=recovery.integer("max_retries", 5, minimum=0),
        interaction_mode=reader.choice("interaction_mode", INTERACTION_MODES, DEFAULT_INTERACTION_MODE),
        review_sensitivity=_review_sensitivity(reader),
        demonstrations=_demonstrations(reader, base_dir))


def _demonstrations(reader: _Reader, base_dir: str) -> Optional[DemonstrationSettings]:
    """``system.demonstrations``: ``file`` (required) and ``set`` (optional), read here; its content is validated by the
    workflow that takes it (``few_shot``), and refused by every other."""
    if reader.data.get("demonstrations") is None:  # absent: nothing recorded, so other workflows' configs are unchanged
        return None
    section = reader.child("demonstrations")
    section.check_keys(("file", "set"))
    value = section.string("file")
    if not value:
        raise RunConfigError(section.where("file"), "is required (the demonstrations file)")
    path, data = _read_file(section.where("file"), base_dir, value)
    return DemonstrationSettings(path=path, content=_text(section.where("file"), data), sha256=_sha256(data),
                                 set=section.string("set"))


def _review_sensitivity(reader: _Reader) -> float:
    """``system.review_sensitivity``: a number in [0.0, 1.0] (``text2shacl.review.uncertainty_policy``); NaN and booleans refused."""
    value = reader.number("review_sensitivity", DEFAULT_REVIEW_SENSITIVITY, minimum=0.0, maximum=1.0)
    try:
        return validate_review_sensitivity(value)
    except ValueError as exc:
        raise RunConfigError(reader.where("review_sensitivity"), "must be a number between 0.0 and 1.0") from exc


def _supplementary_values(reader: _Reader) -> Tuple[SupplementaryValue, ...]:
    items = reader.raw("supplementary_values", [])
    where = reader.where("supplementary_values")
    if not isinstance(items, list):
        raise RunConfigError(where, "must be a list")
    values = []
    for n, item in enumerate(items):
        item_reader = _Reader(item, f"{where}[{n}]", reader.sources, reader.cli)
        item_reader.check_keys(("value", "rdf_term_kind", "datatype"))
        value = item_reader.string("value")
        if value is None:
            raise RunConfigError(item_reader.where("value"), "is required")
        kind = item_reader.choice("rdf_term_kind", ("IRI", "LITERAL", "AMBIGUOUS"), "AMBIGUOUS")
        datatype_iri = item_reader.string("datatype")
        datatype = None
        if datatype_iri is not None:
            if datatype_iri not in SUPPLEMENTARY_DATATYPES:
                raise RunConfigError(item_reader.where("datatype"),
                                     f"{datatype_iri!r} is not supported in v1; allowed: "
                                     f"{', '.join(SUPPLEMENTARY_DATATYPES)}")
            datatype = SUPPLEMENTARY_DATATYPES[datatype_iri]
        try:
            values.append(SupplementaryValue(value=value, rdf_term_kind=kind, datatype=datatype))
        except ValueError as exc:
            raise RunConfigError(f"{where}[{n}]", str(exc))
    return tuple(values)


def _semantic_clarifications(reader: _Reader) -> Tuple[SemanticClarificationInput, ...]:
    items = reader.raw("semantic_clarifications", [])
    where = reader.where("semantic_clarifications")
    if not isinstance(items, list):
        raise RunConfigError(where, "must be a list")
    values = []
    for n, item in enumerate(items):
        if not isinstance(item, dict) or not {"kind", "selector", "answer"} <= set(item) <= {"kind", "selector", "answer", "constraint_id"}:
            raise RunConfigError(f"{where}[{n}]", "requires kind, selector, answer and optionally constraint_id")
        try:
            values.append(SemanticClarificationInput(**item))
        except (ValueError, TypeError) as exc:
            raise RunConfigError(f"{where}[{n}]", str(exc)) from exc
    try:
        check_clarification_conflicts(values)
    except ValueError as exc:
        raise RunConfigError(where, str(exc)) from exc
    return tuple(values)


def _ontology_syntax(ontology: Optional[InputDocument]) -> Tuple[Optional[str], Optional[str]]:
    """(format, filename): inline content is Turtle in v1, never guessed; a file's is inferred from its name."""
    if ontology is None:
        return None, None
    if ontology.source == "inline":
        return "turtle", "ontology.ttl"
    return guess_format(ontology.path), os.path.basename(ontology.path)


def _input(reader: _Reader, base_dir: str) -> InputSettings:
    """The input section. ``batch`` false (the default): exactly the single-run
    rules (a constraint, an ontology); batch true: ``batch_mode`` and
    ``constraints_file`` instead of a constraint (its items are read later,
    once the generation settings are known)."""
    reader.check_keys(("batch", "batch_mode", "constraints_file", "constraint", "constraint_file", "ontology",
                       "ontology_file", "domain_context", "domain_context_file", "shacl_generation_guidance",
                       "shacl_generation_guidance_file", "supplementary_values", "semantic_clarifications"))
    batch = reader.boolean("batch", False)
    mode = reader.choice("batch_mode", BATCH_MODES)
    constraints_value = reader.string("constraints_file")
    shadowed: List[ShadowedInput] = []
    constraints_file = constraint = None
    if not batch:
        for key, value in (("constraints_file", constraints_value), ("batch_mode", mode)):
            if value is not None:
                raise RunConfigError(reader.where(key), "must be null when input.batch is false")
        constraint = _document(reader, "constraint", base_dir, shadowed, required=True)
    else:
        if mode is None:
            raise RunConfigError(reader.where("batch_mode"), f"is required when input.batch is true "
                                                             f"({' or '.join(BATCH_MODES)})")
        if constraints_value is None:
            raise RunConfigError(reader.where("constraints_file"), "is required when input.batch is true")
        for key in ("constraint", "constraint_file"):
            if reader.given(key):
                raise RunConfigError(reader.where(key), "must be null when input.batch is true: the constraints "
                                                        "come from input.constraints_file")
        path, data = _read_file(reader.where("constraints_file"), base_dir, constraints_value)
        constraints_file = InputDocument(content=_text(reader.where("constraints_file"), data), source="file",
                                         path=path, sha256=_sha256(data))
    ontology = _document(reader, "ontology", base_dir, shadowed, required=not batch)
    if batch and mode == "combined" and ontology is None:
        raise RunConfigError(reader.where("ontology"), "a combined batch requires its one shared ontology here: "
                                                       "either ontology or ontology_file")
    ontology_format, filename = _ontology_syntax(ontology)
    return InputSettings(
        constraint=constraint, ontology=ontology, ontology_format=ontology_format, ontology_filename=filename,
        domain_context=_document(reader, "domain_context", base_dir, shadowed, required=False),
        shacl_generation_guidance=_document(reader, "shacl_generation_guidance", base_dir, shadowed,
                                            required=False),
        supplementary_values=_supplementary_values(reader), semantic_clarifications=_semantic_clarifications(reader), shadowed=tuple(shadowed), batch=batch,
        batch_mode=mode, constraints_file=constraints_file)


def safe_item_id(item_id: str) -> str:
    """An item's directory name: a filesystem-safe slug of its id and a digest
    of the id itself — deterministic, unique per id, never a path traversal."""
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", item_id).strip("-")[:48] or "item"
    return f"{slug}-{hashlib.sha256(item_id.encode('utf-8')).hexdigest()[:8]}"


def _batch_items(inputs: InputSettings, target: TargetSettings) -> InputSettings:
    """The batch's items, read from ``constraints_file`` (JSONL, one JSON object
    per non-empty line; blank lines are skipped). A malformed line, an unknown
    field, a missing, empty or repeated id, a missing or empty constraint, a
    combined item overriding the shared ontology, an empty batch:
    the batch cannot start (RunConfigError, with the line). An item's own input
    that cannot be read or is invalid only stops that item (``BatchItem.error``).
    Paths inside the JSONL resolve against the JSONL file's directory."""
    source = inputs.constraints_file
    base_dir, where_file = os.path.dirname(source.path), "input.constraints_file"
    items, seen = [], {}
    for number, line in enumerate(source.content.splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{where_file}:{number}"
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RunConfigError(where, f"not valid JSON ({exc.msg}, column {exc.colno})")
        if not isinstance(data, dict):
            raise RunConfigError(where, "must be a JSON object")
        unknown = sorted(str(k) for k in data if k not in BATCH_ITEM_FIELDS)
        if unknown:
            raise RunConfigError(where, f"unknown field(s): {', '.join(unknown)}; an item has only "
                                        f"{', '.join(BATCH_ITEM_FIELDS)} (operational settings are shared, in the "
                                        f"YAML)")
        item_id = data.get("id")
        if not isinstance(item_id, str) or not item_id.strip():
            raise RunConfigError(f"{where}.id", "is required: a non-empty string")
        if item_id in seen:
            raise RunConfigError(f"{where}.id", f"duplicate id {item_id!r} (first on line {seen[item_id]})")
        seen[item_id] = number
        constraint = data.get("constraint")
        if not isinstance(constraint, str) or not constraint.strip():
            raise RunConfigError(f"{where}.constraint", "is required: a non-empty string")
        if inputs.batch_mode == "combined":
            for key in COMBINED_FORBIDDEN_FIELDS:
                if data.get(key) is not None:
                    raise RunConfigError(f"{where}.{key}", "is not allowed in a combined batch: its items share "
                                                           "one ontology (input.ontology*)")
        items.append(_batch_item(data, number, where, base_dir, inputs, target))
    if not items:
        raise RunConfigError(where_file, "the batch is empty: no item in the file")
    return dataclasses.replace(inputs, items=tuple(items))


def _batch_item(data, number, where, base_dir, inputs: InputSettings, target: TargetSettings) -> BatchItem:
    """One item with its effective inputs (the item's own, else the shared ones)."""
    reader = _Reader(data, where, {}, set())
    common = {"id": data["id"], "line": number, "safe_id": safe_item_id(data["id"]), "constraint": data["constraint"]}
    shadowed: List[ShadowedInput] = []
    try:
        own = {key: _document(reader, key, base_dir, shadowed, required=False)
               for key in ("ontology", "domain_context", "shacl_generation_guidance")}
        values = _supplementary_values(reader) if data.get("supplementary_values") is not None else None
        clarifications = _semantic_clarifications(reader) if data.get("semantic_clarifications") is not None else None
        item_target = _target(reader.child("target")) if data.get("target") is not None else None
    except RunConfigError as exc:
        return BatchItem(**common, error=(exc.path, str(exc)))
    shared = {"ontology": inputs.ontology, "domain_context": inputs.domain_context,
              "shacl_generation_guidance": inputs.shacl_generation_guidance}
    effective = {key: own[key] or shared[key] for key in own}
    origins = {key: "item" if own[key] else "shared" if shared[key] else "none" for key in own}
    origins["supplementary_values"] = "item" if values is not None else "shared"
    if clarifications is not None or inputs.semantic_clarifications:
        origins["semantic_clarifications"] = "item" if clarifications is not None else "shared"
    origins["target"] = "item" if item_target is not None else "shared"
    if effective["ontology"] is None:
        return BatchItem(**common, error=(f"{where}.ontology", f"{where}.ontology: no ontology — neither the item "
                                                               f"nor input.ontology / ontology_file gives one"))
    ontology_format, filename = _ontology_syntax(effective["ontology"])
    return BatchItem(**common, ontology=effective["ontology"], ontology_format=ontology_format,
                     ontology_filename=filename, domain_context=effective["domain_context"],
                     shacl_generation_guidance=effective["shacl_generation_guidance"],
                     supplementary_values=values if values is not None else inputs.supplementary_values,
                     semantic_clarifications=clarifications if clarifications is not None else inputs.semantic_clarifications,
                     target=item_target if item_target is not None else target,
                     origins=origins, shadowed=tuple(shadowed))


def _target(reader: _Reader) -> TargetSettings:
    reader.check_keys(("iri", "type", "property"))
    iri = reader.iri("iri")
    target_type = reader.choice("type", tuple(TARGET_TYPES))
    if iri is not None and target_type is None:
        raise RunConfigError(reader.where("type"), "is required when target.iri is provided")
    if iri is None and target_type is not None:
        raise RunConfigError(reader.where("type"), "is given without target.iri")
    prop = reader.child("property")
    prop.check_keys(("iri", "type"))
    property_iri = prop.iri("iri")
    property_type = prop.choice("type", TARGET_PROPERTY_TYPES)
    if property_type is not None and property_iri is None:
        raise RunConfigError(prop.where("type"), "is given without target.property.iri")
    return TargetSettings(iri=iri, kind=TARGET_TYPES[target_type] if target_type else None,
                          property_iri=property_iri, property_type=property_type)


def _generation(reader: _Reader, base_dir: str) -> GenerationSettings:
    reader.check_keys(("shape_namespace", "shape_prefix", "prefixes"))
    namespace = reader.iri("shape_namespace")
    prefix = reader.string("shape_prefix")
    if prefix is not None and not _PREFIX_NAME.match(prefix):
        raise RunConfigError(reader.where("shape_prefix"), f"{prefix!r} is not a Turtle prefix name")
    prefixes = reader.raw("prefixes", {})
    if not isinstance(prefixes, Mapping):
        raise RunConfigError(reader.where("prefixes"), "must be a mapping of prefix -> namespace IRI")
    checked = {}
    for name, value in prefixes.items():
        where = f"{reader.where('prefixes')}.{name}"
        if not isinstance(name, str) or not _PREFIX_NAME.match(name):
            raise RunConfigError(where, f"{name!r} is not a Turtle prefix name")
        if not isinstance(value, str) or not _IRI.match(value):
            raise RunConfigError(where, f"{value!r} is not an absolute IRI")
        checked[name] = value
    return GenerationSettings(shape_namespace=namespace, shape_prefix=prefix, prefixes=dict(prefixes))


_RATE_LIMITS = ("output_tokens_per_minute", "input_tokens_per_minute", "requests_per_minute", "requests_per_second")


def _rate_limit(reader: _Reader) -> RateLimitSettings:
    """``inference.rate_limit``: validated whether enabled or not; an enabled block needs a limit."""
    reader.check_keys(("enabled", "scope", *_RATE_LIMITS, "safety_fraction", "max_wait_seconds",
                       "lock_timeout_seconds", "state_dir", "on_state_error"))
    defaults = RateLimitSettings()
    settings = RateLimitSettings(
        enabled=reader.boolean("enabled", defaults.enabled),
        scope=reader.string("scope"),
        **{key: reader.integer(key, None, 1) for key in _RATE_LIMITS},
        safety_fraction=reader.number("safety_fraction", defaults.safety_fraction, maximum=1.0, positive=True),
        max_wait_seconds=reader.number("max_wait_seconds", defaults.max_wait_seconds, positive=True),
        lock_timeout_seconds=reader.number("lock_timeout_seconds", defaults.lock_timeout_seconds, positive=True),
        state_dir=reader.string("state_dir"),
        on_state_error=reader.choice("on_state_error", ("fail", "local"), defaults.on_state_error))
    for key in ("safety_fraction", "max_wait_seconds", "lock_timeout_seconds"):
        value = getattr(settings, key)
        if value != value or value in (float("inf"), float("-inf")):
            raise RunConfigError(reader.where(key), "must be a finite number")
    if settings.enabled and all(getattr(settings, key) is None for key in _RATE_LIMITS):
        raise RunConfigError(reader.where("enabled"), f"an enabled rate limit needs at least one of "
                                                      f"{', '.join(_RATE_LIMITS)}")
    return settings


def _check_rate_limit(reader: _Reader, settings: InferenceSettings) -> None:
    """An enabled limit must admit every agent's requests: databricks only, and no role's output reservation
    (max_new_tokens) above the output allowance — such a request could never be sent."""
    limit = settings.rate_limit
    if not limit.enabled:
        return
    import math
    from text2shacl.config.inference import resolve_agent_models
    roles = resolve_agent_models(settings, (*AGENT_ROLES, *ON_DEMAND_AGENT_ROLES))
    for role, model in roles.items():
        if model.backend != "databricks":
            raise RunConfigError(reader.where("rate_limit"), f"the preventive rate limit supports only the "
                                                             f"databricks backend; {role} uses {model.backend}")
    if limit.output_tokens_per_minute is not None:
        allowance = max(1, math.floor(limit.output_tokens_per_minute * limit.safety_fraction))
        largest = max(roles.values(), key=lambda m: m.max_new_tokens)
        if largest.max_new_tokens > allowance:
            raise RunConfigError(reader.where("rate_limit.output_tokens_per_minute"),
                                 f"the output allowance {allowance} (limit x safety_fraction) is below "
                                 f"{largest.role}'s max_new_tokens {largest.max_new_tokens}: its requests could "
                                 f"never be admitted")
    for key in ("requests_per_minute", "requests_per_second"):
        value = getattr(limit, key)
        if value is not None and math.floor(value * limit.safety_fraction) < 1:
            raise RunConfigError(reader.where(f"rate_limit.{key}"), "admits no request after safety_fraction")


def _inference(reader: _Reader) -> InferenceSettings:
    reader.check_keys(("backend", "model", "temperature", "max_new_tokens", "timeouts", "retries", "agents",
                       "rate_limit", "chat_template_profile"))
    backend = reader.choice("backend", INFERENCE_BACKENDS)
    if backend is None:
        raise RunConfigError(reader.where("backend"), "is required")
    model = reader.string("model")
    if model is None:
        raise RunConfigError(reader.where("model"), "is required")
    timeouts = reader.child("timeouts")
    timeouts.check_keys(("connect_seconds", "read_seconds", "model_seconds"))
    defaults = TimeoutSettings()
    timeout_settings = TimeoutSettings(**{key: timeouts.number(key, getattr(defaults, key), positive=True)
                                          for key in ("connect_seconds", "read_seconds", "model_seconds")})
    agents_reader = reader.child("agents")
    agents_reader.check_keys((*AGENT_ROLES, *ON_DEMAND_AGENT_ROLES))
    agents = {}
    for role in (*AGENT_ROLES, *ON_DEMAND_AGENT_ROLES):
        agent = agents_reader.child(role)
        agent.check_keys(_AGENT_KEYS)
        override = AgentOverride(
            backend=agent.choice("backend", INFERENCE_BACKENDS), model=agent.string("model"),
            temperature=agent.number("temperature", None, minimum=0.0, maximum=MAX_TEMPERATURE),
            max_new_tokens=agent.integer("max_new_tokens", None, 1, MAX_NEW_TOKENS),
            model_timeout_seconds=agent.number("model_timeout_seconds", None, positive=True),
            retries=_retries(agent.child("retries"), partial=True),
            chat_template_profile=agent.choice("chat_template_profile", CHAT_TEMPLATE_PROFILE_VALUES))
        if override.backend is not None and override.backend != backend and override.model is None:
            raise RunConfigError(agent.where("model"),
                                 f"is required: the agent changes the backend to {override.backend}")
        agents[role] = override
    settings = InferenceSettings(
        backend=backend, model=model,
        temperature=reader.number("temperature", DEFAULT_TEMPERATURE, minimum=0.0, maximum=MAX_TEMPERATURE),
        max_new_tokens=reader.integer("max_new_tokens", DEFAULT_MAX_NEW_TOKENS, 1, MAX_NEW_TOKENS),
        max_new_tokens_set=reader.given("max_new_tokens"),
        timeouts=timeout_settings, retries=_retries(reader.child("retries")), agents=agents,
        rate_limit=_rate_limit(reader.child("rate_limit")),
        chat_template_profile=reader.choice("chat_template_profile", CHAT_TEMPLATE_PROFILE_VALUES,
                                            DEFAULT_CHAT_TEMPLATE_PROFILE))
    _check_rate_limit(reader, settings)
    return settings


def _score(reader: _Reader, key: str, minimum: float, default: Optional[float] = None) -> Optional[float]:
    # A channel threshold within [minimum, 1] — never NaN (no comparison would refuse it).
    value = reader.number(key, default, minimum=minimum, maximum=1.0)
    if value is not None and value != value:
        raise RunConfigError(reader.where(key), "must be a number, not NaN")
    return value


def _ontology_linker(reader: _Reader) -> OntologyLinkerSettings:
    """The Ontology Linker's retrieval (the Linker runs in every run), in one block per mode:
    ``non_hybrid_lexical`` (the lexical retention whenever the hybrid policy does not run), ``semantic`` (``enabled``,
    ``source`` and, for the in-run index only, ``in_run``: backend, model, limit and min_score together, its timeout
    and retries) and ``hybrid`` (the vector-index channel's RRF policy). A key of one mode given for another is
    refused, never ignored. Score ranges are each channel's own: lexical [0, 1], semantic cosine [-1, 1]."""
    reader.check_keys(("non_hybrid_lexical", "semantic", "hybrid", "ontology_context"))
    lexical, semantic, context = (reader.child("non_hybrid_lexical"), reader.child("semantic"),
                                  reader.child("ontology_context"))
    hybrid_reader = reader.child("hybrid")
    lexical.check_keys(("limit", "min_score"))
    semantic.check_keys(("enabled", "source", "in_run"))
    hybrid_keys = ("candidate_limit", "depth", "rrf_k", "vector_fusion")
    hybrid_reader.check_keys(hybrid_keys)
    in_run_keys = ("backend", "model", "limit", "min_score")
    in_run_reader = semantic.child("in_run")
    in_run_reader.check_keys((*in_run_keys, "timeout_seconds", "retries"))
    context.check_keys(("enabled", "record_evidence"))
    defaults = LexicalRetrievalSettings()  # absent or null: these
    lexical_settings = LexicalRetrievalSettings(limit=lexical.integer("limit", defaults.limit, 1),
                                                min_score=_score(lexical, "min_score", 0.0, defaults.min_score))
    semantic_enabled = semantic.boolean("enabled", True)
    in_run = semantic.given("in_run")
    hybrid = [key for key in hybrid_keys if hybrid_reader.given(key)]
    # ``source`` may be said explicitly; otherwise an ``in_run`` block selects in_run, else vector_index.
    source = semantic.choice("source", ("vector_index", "in_run"))
    if not semantic_enabled and (in_run or source):
        raise RunConfigError(semantic.where("in_run" if in_run else "source"),
                             "is given while ontology_linker.semantic.enabled is false")
    if source == "vector_index" and in_run:
        raise RunConfigError(semantic.where("in_run"), "belongs to the in-run semantic index (source: in_run), not "
                                                       "to the vector-index channel")
    if source == "in_run" and not in_run:
        raise RunConfigError(semantic.where("in_run"), "is required for the in-run semantic index (backend, model, "
                                                       "limit and min_score go together)")
    if hybrid and (not semantic_enabled or in_run):
        raise RunConfigError(hybrid_reader.where(hybrid[0]),
                             "belongs to the hybrid policy of the vector-index channel, not to "
                             + ("the in-run semantic index" if in_run else "a run whose semantic channel is disabled"))
    in_run_settings = None
    if in_run:
        for key in in_run_keys:
            if not in_run_reader.given(key):
                raise RunConfigError(in_run_reader.where(key), "is required for the in-run semantic index (backend, "
                                                               "model, limit and min_score go together)")
        in_run_settings = InRunSemanticSettings(
            backend=in_run_reader.choice("backend", INFERENCE_BACKENDS), model=in_run_reader.string("model"),
            limit=in_run_reader.integer("limit", None, 1), min_score=_score(in_run_reader, "min_score", -1.0),
            timeout_seconds=in_run_reader.number("timeout_seconds", 3600.0, positive=True),
            retries=_retries(in_run_reader.child("retries")))
    hybrid_settings = None
    if semantic_enabled and not in_run:
        base = HybridRetrievalSettings()
        depth = hybrid_reader.integer("depth", base.depth, 1)
        candidate_limit = hybrid_reader.integer("candidate_limit", base.candidate_limit, 1)
        if candidate_limit > depth:
            raise RunConfigError(hybrid_reader.where("candidate_limit"), f"must not exceed depth ({depth})")
        hybrid_settings = HybridRetrievalSettings(
            candidate_limit=candidate_limit, depth=depth, rrf_k=hybrid_reader.integer("rrf_k", base.rrf_k, 0),
            vector_fusion=hybrid_reader.choice("vector_fusion", ("grouped", "max", "flat")) or base.vector_fusion)
    return OntologyLinkerSettings(
        non_hybrid_lexical=lexical_settings,
        semantic=SemanticRetrievalSettings(enabled=semantic_enabled, source="in_run" if in_run else "vector_index",
                                           in_run=in_run_settings),
        hybrid=hybrid_settings,
        ontology_context=LinkerContextSettings(enabled=context.boolean("enabled", True),
                                               record_evidence=context.boolean("record_evidence", True)))


def _ontology_context(reader: _Reader) -> OntologyContextConsumerSettings:
    reader.check_keys(("enabled", "record_evidence"))
    return OntologyContextConsumerSettings(enabled=reader.boolean("enabled", True),
                                           record_evidence=reader.boolean("record_evidence", True))


def _resource_limits(reader: _Reader) -> ResourceLimits:
    # Absent or null: no limit, and only that. 0: none at all.
    reader.check_keys(BUDGET_RESOURCES)
    return ResourceLimits(**{name: reader.integer(name, UNLIMITED, 0) for name in BUDGET_RESOURCES})


def _budgets(reader: _Reader) -> BudgetLimits:
    reader.check_keys(BUDGET_SCOPES)
    return BudgetLimits(run=_resource_limits(reader.child("run")), constraint=_resource_limits(reader.child("constraint")))


def _validation(reader: _Reader, base_dir: str) -> ValidationSettings:
    reader.check_keys(("generic_shacl_for_shacl", "custom_shacl_for_shacl"))
    paths = reader.raw("custom_shacl_for_shacl", [])
    where = reader.where("custom_shacl_for_shacl")
    if not isinstance(paths, list):
        raise RunConfigError(where, "must be a list of file paths")
    profiles = []
    for n, value in enumerate(paths):
        if not isinstance(value, str) or not value.strip():
            raise RunConfigError(f"{where}[{n}]", "must be a file path")
        path, data = _read_file(f"{where}[{n}]", base_dir, value)
        profile = ValidationProfile(path=path, content=_text(f"{where}[{n}]", data), sha256=_sha256(data))
        _shapes_graph(f"{where}[{n}]", path, profile.content)
        profiles.append(profile)
    return ValidationSettings(generic_shacl_for_shacl=reader.boolean("generic_shacl_for_shacl", True),
                              custom_shacl_for_shacl=tuple(profiles))


def _tracing(reader: _Reader) -> TracingSettings:
    reader.check_keys(("mode", "capture_model_io"))
    mode = reader.choice("mode", TRACE_MODES, "SUMMARY")
    capture = reader.boolean("capture_model_io", False)
    if capture and mode != "FULL":
        raise RunConfigError(reader.where("capture_model_io"), "requires tracing.mode FULL")
    return TracingSettings(mode=mode, capture_model_io=capture)


def _output(reader: _Reader) -> OutputSettings:
    reader.check_keys(("run_id", "output_dir"))
    run_id = reader.string("run_id")
    if run_id is not None and (not _RUN_ID.match(run_id) or run_id in (".", "..")):
        raise RunConfigError(reader.where("run_id"), "must be 1-128 characters of letters, digits, '.', '_' or "
                                                     "'-', starting with a letter or digit")
    output_dir = reader.string("output_dir")
    # An output path is relative to the working directory (only inputs are relative to the YAML).
    return OutputSettings(run_id=run_id, output_dir=os.path.abspath(os.path.expanduser(output_dir))
                          if output_dir else None)


# -- entry points ------------------------------------------------------------------------------------

def parse_run_config(document: Any, *, base_dir: str, config_path: Optional[str] = None,
                     overrides: Optional[Mapping[str, Any]] = None) -> RunConfig:
    """A validated ``RunConfig`` from a parsed YAML document."""
    if document is None:
        document = {}
    if not isinstance(document, Mapping):
        raise RunConfigError("", "the run configuration must be a YAML mapping")
    document = copy.deepcopy(dict(document))
    cli_paths = _apply_overrides(document, overrides or {})
    sources: Dict[str, str] = {}
    root = _Reader(document, "", sources, cli_paths)
    root.check_keys(_ROOT_KEYS)
    inputs, target = _input(root.child("input"), base_dir), _target(root.child("target"))
    generation = _generation(root.child("generation"), base_dir)
    if inputs.batch:
        inputs = _batch_items(inputs, target)
    return RunConfig(
        system=_system(root.child("system"), base_dir), input=inputs,
        target=target, generation=generation,
        inference=_inference(root.child("inference")),
        ontology_linker=_ontology_linker(root.child("ontology_linker")),
        ontology_context=_ontology_context(root.child("ontology_context")),
        budgets=_budgets(root.child("budgets")),
        validation=_validation(root.child("validation"), base_dir), tracing=_tracing(root.child("tracing")),
        output=_output(root.child("output")), config_path=config_path, sources=dict(sorted(sources.items())))


def load_run_config(path: str, *, overrides: Optional[Mapping[str, Any]] = None) -> RunConfig:
    """Read ``path`` (YAML) and validate it; relative inputs resolve against its directory."""
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(path):
        raise RunConfigError("", f"configuration file not found: {path}")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            document = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise RunConfigError("", f"the configuration is not valid YAML: {exc}")
    return parse_run_config(document, base_dir=os.path.dirname(path), config_path=path, overrides=overrides)
