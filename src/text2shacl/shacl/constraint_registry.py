"""The constraint registry: Text2SHACL's declarative taxonomy of constraint types.

Three YAML files in ``resources/registries`` are the source of truth:
``constraint_types.yaml`` (what each type means, the context profiles it needs,
a planner hint and the SHACL it may become), ``context_profiles.yaml`` (how to
retrieve ontology context for a profile, and which profiles answer each kind of
missing evidence, a context need) and ``namespaces.yaml`` (the standard
prefixes both use). ``load_constraint_registry`` reads them with
``yaml.safe_load``, checks that they agree with each other, and returns one
read-only ``ConstraintRegistry`` meant to be loaded once and shared.

Nothing here interprets constraints or walks a graph: this module only loads,
checks and looks up.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Tuple

import yaml

REGISTRY_DIR = Path(__file__).resolve().parents[1] / "resources" / "registries"

# The closed values the registry's structure depends on.
KINDS = ("atomic", "composite")
CONTEXT_POLICIES = ("direct", "inherit-operands")
EDGE_DIRECTIONS = ("out", "in", "both")
EDGE_PRIORITIES = ("critical", "high", "medium", "low")
# The kinds of missing evidence a grounder may ask for; context_profiles.yaml
# maps each, and only these, to retrieval profiles.
CONTEXT_NEEDS = ("PROPERTY_SCHEMA", "CLASS_HIERARCHY", "DATATYPE_CONTEXT", "VALUE_SET",
                 "RELATED_PROPERTIES", "PATH_CONTEXT", "SCHEMA_STATUS", "GRAPH_NEIGHBORHOOD")

_TYPE_FIELDS = ("family", "kind", "description", "required_fields", "context_profiles",
                "context_policy", "possible_shacl")
# A type's route hint is retired — the planner decides from the IR and the compilers' declarations. Refused by
# name if a registry still carries it (never silently ignored).
_RETIRED_TYPE_FIELDS = ("planner_hint",)
_CURIE = re.compile(r"([A-Za-z][\w-]*):[\w.-]+")


class ConstraintRegistryError(Exception):
    """The registry files are missing, unreadable or inconsistent — a
    configuration problem of the system, not of any one constraint."""


@dataclass(frozen=True)
class ConstraintRegistry:
    """The three registry files, checked and frozen (mappings are read-only,
    lists are tuples)."""

    constraint_types: Mapping[str, Mapping[str, Any]]
    context_profiles: Mapping[str, Mapping[str, Any]]
    special_handlers: Mapping[str, Mapping[str, Any]]
    # Context need -> {"description", "profiles"}.
    context_needs: Mapping[str, Mapping[str, Any]]
    # context_profiles.yaml's metadata: default depths and annotation predicates.
    context_settings: Mapping[str, Any]
    namespaces: Mapping[str, str]

    def constraint_type(self, type_id: str) -> Mapping[str, Any]:
        return self._lookup(self.constraint_types, type_id, "constraint type")

    def context_profile(self, profile_id: str) -> Mapping[str, Any]:
        return self._lookup(self.context_profiles, profile_id, "context profile")

    def namespace(self, prefix: str) -> str:
        return self._lookup(self.namespaces, prefix, "namespace prefix")

    def expand(self, curie: str) -> str:
        """The IRI of a standard CURIE such as ``rdfs:domain``."""
        prefix, _, local = curie.partition(":")
        return self.namespace(prefix) + local

    def context_profiles_for_types(self, type_ids: Iterable[str]) -> Tuple[str, ...]:
        """The profiles the given types declare, each once, in first-use order.

        A type whose ``context_policy`` is ``inherit-operands`` adds only its
        own profiles here: its operands' profiles come from their own types,
        which the caller lists alongside it.
        """
        profiles = {}
        for type_id in type_ids:
            for profile in self.constraint_type(type_id)["context_profiles"]:
                profiles.setdefault(profile, None)
        return tuple(profiles)

    def context_profiles_for_needs(self, needs: Iterable[str]) -> Tuple[str, ...]:
        """The profiles that may supply the given kinds of missing evidence,
        each once, in first-use order. (Unlike ``context_profiles_for_types``,
        this is about evidence still to find, not a meaning already known.)"""
        profiles = {}
        for need in needs:
            for profile in self._lookup(self.context_needs, need, "context need")["profiles"]:
                profiles.setdefault(profile, None)
        return tuple(profiles)

    def require_types(self, type_ids: Iterable[str]) -> None:
        """Fail now, not mid-run, if code relies on a type the registry lacks."""
        missing = sorted(set(type_ids) - set(self.constraint_types))
        if missing:
            raise ConstraintRegistryError(f"the registry has no constraint type {', '.join(missing)}")

    @staticmethod
    def _lookup(table, key, what):
        try:
            return table[key]
        except KeyError:
            raise ConstraintRegistryError(f"unknown {what} {key!r}") from None


def load_constraint_registry(directory: Path = REGISTRY_DIR) -> ConstraintRegistry:
    """Read, check and freeze the three registry files in ``directory``."""
    directory = Path(directory)
    namespaces = _section(directory, "namespaces.yaml", "namespaces")
    types = _section(directory, "constraint_types.yaml", "constraint_types")
    profiles_file = _read(directory / "context_profiles.yaml")
    profiles = _section(directory, "context_profiles.yaml", "context_profiles", profiles_file)
    handlers = _section(directory, "context_profiles.yaml", "special_handlers", profiles_file)
    needs = _section(directory, "context_profiles.yaml", "context_needs", profiles_file)
    settings = profiles_file.get("metadata") or {}
    if not isinstance(settings, dict):
        raise ConstraintRegistryError("context_profiles.yaml: metadata must be a mapping")

    for prefix, iri in namespaces.items():
        if not isinstance(iri, str) or not iri:
            raise ConstraintRegistryError(f"namespaces.yaml: prefix {prefix!r} has no IRI")
    curie = _curie_checker(namespaces)

    for type_id, entry in types.items():
        where = f"constraint_types.yaml: {type_id}"
        _require(entry, _TYPE_FIELDS, where)
        _one_of(entry["kind"], KINDS, f"{where}: kind")
        retired = [field for field in _RETIRED_TYPE_FIELDS if field in entry]
        if retired:
            raise ConstraintRegistryError(f"{where}: retired field {', '.join(retired)}")
        _one_of(entry["context_policy"], CONTEXT_POLICIES, f"{where}: context_policy")
        for profile in _list(entry["context_profiles"], f"{where}: context_profiles"):
            if profile not in profiles:
                raise ConstraintRegistryError(f"{where}: unknown context profile {profile!r}")
        for term in _list(entry["possible_shacl"], f"{where}: possible_shacl"):
            curie(term, f"{where}: possible_shacl")

    for profile_id, profile in profiles.items():
        where = f"context_profiles.yaml: {profile_id}"
        _require(profile, ("start_from", "edges"), where)
        _list(profile["start_from"], f"{where}: start_from")
        for edge in _list(profile["edges"], f"{where}: edges"):
            _require(edge, ("predicate", "direction", "max_depth", "priority"), f"{where}: edge")
            curie(edge["predicate"], f"{where}: edge")
            _one_of(edge["direction"], EDGE_DIRECTIONS, f"{where}: edge direction")
            _one_of(edge["priority"], EDGE_PRIORITIES, f"{where}: edge priority")
            if not isinstance(edge["max_depth"], int) or isinstance(edge["max_depth"], bool) or edge["max_depth"] < 1:
                raise ConstraintRegistryError(f"{where}: edge max_depth must be a positive integer")
        for handler in _list(profile.get("special_handlers") or [], f"{where}: special_handlers"):
            if handler not in handlers:
                raise ConstraintRegistryError(f"{where}: unknown special handler {handler!r}")

    for handler_id, handler in handlers.items():
        where = f"context_profiles.yaml: special handler {handler_id}"
        if not isinstance(handler, dict):
            raise ConstraintRegistryError(f"{where} must be a mapping")
        for term in _list(handler.get("triggers") or [], f"{where}: triggers"):
            curie(term, f"{where}: triggers")
        for dependency in _list(handler.get("depends_on") or [], f"{where}: depends_on"):
            if dependency not in handlers:
                raise ConstraintRegistryError(f"{where}: depends on unknown handler {dependency!r}")

    if set(needs) != set(CONTEXT_NEEDS):
        missing, unknown = set(CONTEXT_NEEDS) - set(needs), set(needs) - set(CONTEXT_NEEDS)
        raise ConstraintRegistryError(
            "context_profiles.yaml: context_needs must declare exactly "
            f"{', '.join(CONTEXT_NEEDS)}" + (f"; missing {', '.join(sorted(missing))}" if missing else "")
            + (f"; unknown {', '.join(sorted(unknown))}" if unknown else ""))
    for need, entry in needs.items():
        where = f"context_profiles.yaml: context need {need}"
        _require(entry, ("profiles",), where)
        need_profiles = _list(entry["profiles"], f"{where}: profiles")
        if not need_profiles:
            raise ConstraintRegistryError(f"{where}: needs at least one profile")
        if len(set(need_profiles)) != len(need_profiles):
            raise ConstraintRegistryError(f"{where}: lists a profile twice")
        for profile in need_profiles:
            if profile not in profiles:
                raise ConstraintRegistryError(f"{where}: unknown context profile {profile!r}")

    for key in ("annotations_default", "annotations_excluded_by_default"):
        for term in _list(settings.get(key) or [], f"context_profiles.yaml: metadata.{key}"):
            curie(term, f"context_profiles.yaml: metadata.{key}")

    return ConstraintRegistry(
        constraint_types=_freeze(types), context_profiles=_freeze(profiles),
        special_handlers=_freeze(handlers), context_needs=_freeze(needs), context_settings=_freeze(settings),
        namespaces=_freeze(namespaces),
    )


@lru_cache(maxsize=1)
def default_constraint_registry() -> ConstraintRegistry:
    """The packaged registry, loaded once per process (it is read-only)."""
    return load_constraint_registry()


def _read(path: Path) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except FileNotFoundError:
        raise ConstraintRegistryError(f"missing registry file {path}") from None
    except yaml.YAMLError as exc:
        raise ConstraintRegistryError(f"{path.name} is not valid YAML: {exc}") from None
    if not isinstance(data, dict):
        raise ConstraintRegistryError(f"{path.name}: the root must be a mapping")
    return data


def _section(directory: Path, filename: str, key: str, data: dict = None) -> dict:
    data = _read(directory / filename) if data is None else data
    section = data.get(key)
    if not isinstance(section, dict) or not section:
        raise ConstraintRegistryError(f"{filename}: {key!r} must be a non-empty mapping")
    for name, value in section.items():
        if key != "namespaces" and not isinstance(value, dict):
            raise ConstraintRegistryError(f"{filename}: {key}.{name} must be a mapping")
    return section


def _require(entry, fields, where):
    if not isinstance(entry, dict):
        raise ConstraintRegistryError(f"{where} must be a mapping")
    missing = [field for field in fields if field not in entry]
    if missing:
        raise ConstraintRegistryError(f"{where}: missing {', '.join(missing)}")


def _one_of(value, allowed, where):
    if value not in allowed:
        raise ConstraintRegistryError(f"{where} is {value!r}; expected one of {', '.join(allowed)}")


def _list(value, where) -> list:
    if not isinstance(value, list):
        raise ConstraintRegistryError(f"{where} must be a list")
    return value


def _curie_checker(namespaces):
    def check(term, where):
        match = _CURIE.fullmatch(term) if isinstance(term, str) else None
        if match is None or match.group(1) not in namespaces:
            raise ConstraintRegistryError(f"{where}: {term!r} is not a CURIE with a prefix of namespaces.yaml")
    return check


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value
