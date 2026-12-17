"""The constraint registry loader: the packaged YAML files, and what it rejects.

Error cases use small fixtures written to temporary directories; the packaged
files are never modified.

    python tests/unit/shacl/test_constraint_registry.py
"""

import copy
import os
import sys
import tempfile
from typing import get_args

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))

from text2shacl.shacl.constraint_registry import (  # noqa: E402
    CONTEXT_NEEDS,
    REGISTRY_DIR,
    ConstraintRegistryError,
    default_constraint_registry,
    load_constraint_registry,
)
from text2shacl.workflows.state import ContextNeed  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


MINIMAL = {
    "namespaces.yaml": {"namespaces": {"rdfs": "http://www.w3.org/2000/01/rdf-schema#",
                                       "sh": "http://www.w3.org/ns/shacl#"}},
    "context_profiles.yaml": {
        "metadata": {"annotations_default": ["rdfs:label"]},
        "context_profiles": {
            "BASIC": {"start_from": ["targetProperty"],
                      "edges": [{"predicate": "rdfs:domain", "direction": "out", "max_depth": 1, "priority": "high"}],
                      "special_handlers": ["LIST"]},
            "EXTRA": {"start_from": ["targetClass"], "edges": []},
        },
        "special_handlers": {"LIST": {"description": "lists", "triggers": ["rdfs:member"]}},
        "context_needs": {need: {"profiles": ["BASIC", "EXTRA"] if need == "PATH_CONTEXT" else ["BASIC"]}
                          for need in CONTEXT_NEEDS},
    },
    "constraint_types.yaml": {"constraint_types": {
        "minimum": {"family": "cardinality", "kind": "atomic", "description": "at least n",
                    "required_fields": ["value"], "context_profiles": ["BASIC"], "context_policy": "direct",
                    "possible_shacl": ["sh:minCount"]},
        "both": {"family": "logical", "kind": "composite", "description": "all of",
                 "required_fields": ["constraints"], "context_profiles": ["EXTRA", "BASIC"],
                 "context_policy": "inherit-operands", "possible_shacl": ["sh:and"]},
    }},
}


def load_variant(change=None, remove=None, raw=None):
    """Load a copy of MINIMAL after ``change(files)``, without ``remove``, or with
    one file's raw text replaced; return the registry or the error."""
    files = copy.deepcopy(MINIMAL)
    if change:
        change(files)
    with tempfile.TemporaryDirectory() as directory:
        for name, content in files.items():
            if name == remove:
                continue
            with open(os.path.join(directory, name), "w") as f:
                f.write(raw[1] if raw and raw[0] == name else yaml.safe_dump(content))
        try:
            return load_constraint_registry(directory)
        except ConstraintRegistryError as exc:
            return exc


def rejected(result, *fragments):
    return isinstance(result, ConstraintRegistryError) and all(f in str(result) for f in fragments)


def main():
    # -- the packaged registry --------------------------------------------------
    registry = load_constraint_registry()
    check("REGISTRY_DIR is src/text2shacl/resources/registries",
          REGISTRY_DIR.parts[-3:] == ("text2shacl", "resources", "registries"))
    check("the packaged files load: 79 constraint types, 16 context profiles, 10 handlers, 11 namespaces",
          (len(registry.constraint_types), len(registry.context_profiles), len(registry.special_handlers),
           len(registry.namespaces)) == (79, 16, 10, 11))
    check("constraint type lookup reads the YAML entry",
          registry.constraint_type("class-membership")["context_profiles"] == ("PROPERTY_BASIC", "CLASS_HIERARCHY")
          and "planner_hint" not in registry.constraint_type("class-membership"))  # Retired
    check("context profile lookup",
          registry.context_profile("PROPERTY_BASIC")["edges"][0]["predicate"] == "rdfs:domain")
    check("namespace lookup and CURIE expansion",
          registry.namespace("owl") == "http://www.w3.org/2002/07/owl#"
          and registry.expand("rdfs:subClassOf") == "http://www.w3.org/2000/01/rdf-schema#subClassOf")
    check("constraint types -> context profiles, each once, in first-use order",
          registry.context_profiles_for_types(["minimum-cardinality", "class-membership", "datatype",
                                               "maximum-cardinality"])
          == ("PROPERTY_BASIC", "CLASS_HIERARCHY", "DATATYPE_CONTEXT"))
    check("a composite type contributes only its own profiles (operands are listed separately)",
          registry.context_profiles_for_types(["disjunction"]) == ()
          and registry.context_profiles_for_types(["conditional-constraint"]) == ("RELATED_PROPERTIES",))
    check("unknown lookups raise ConstraintRegistryError",
          all(rejected(_raises(f), what) for f, what in (
              (lambda: registry.constraint_type("bounded-cardinality"), "constraint type"),
              (lambda: registry.context_profile("NOPE"), "context profile"),
              (lambda: registry.namespace("ex"), "namespace prefix"))))
    check("require_types names what is missing",
          rejected(_raises(lambda: registry.require_types(["datatype", "bounded-cardinality"])),
                   "bounded-cardinality") and registry.require_types(["datatype"]) is None)
    check("the registry is read-only (frozen mappings, tuples)",
          isinstance(_raises(lambda: _assign(registry.constraint_types, "x", {})), TypeError)
          and isinstance(registry.constraint_type("datatype")["possible_shacl"], tuple)
          and isinstance(_raises(lambda: setattr(registry, "namespaces", {})), AttributeError))
    check("context needs: the eight declared, matching the state's ContextNeed",
          tuple(registry.context_needs) == CONTEXT_NEEDS and len(CONTEXT_NEEDS) == 8
          and CONTEXT_NEEDS == get_args(ContextNeed))
    for need, profiles in (("PROPERTY_SCHEMA", ("PROPERTY_BASIC",)), ("CLASS_HIERARCHY", ("CLASS_HIERARCHY",)),
                           ("DATATYPE_CONTEXT", ("DATATYPE_CONTEXT",)), ("VALUE_SET", ("VALUE_SET_CONTEXT",)),
                           ("RELATED_PROPERTIES", ("RELATED_PROPERTIES",)),
                           ("PATH_CONTEXT", ("PATH_CONTEXT", "RELATED_PROPERTIES")),
                           ("SCHEMA_STATUS", ("ONTOLOGY_SCHEMA_CONTEXT",)),
                           ("GRAPH_NEIGHBORHOOD", ("GRAPH_NEIGHBORHOOD",))):
        check(f"need {need} -> {' + '.join(profiles)}", registry.context_profiles_for_needs([need]) == profiles)
    check("[PATH_CONTEXT, RELATED_PROPERTIES] -> profiles deduplicated, first-use order",
          registry.context_profiles_for_needs(["PATH_CONTEXT", "RELATED_PROPERTIES"])
          == ("PATH_CONTEXT", "RELATED_PROPERTIES")
          and registry.context_profiles_for_needs(["RELATED_PROPERTIES", "PATH_CONTEXT", "CLASS_HIERARCHY"])
          == ("RELATED_PROPERTIES", "PATH_CONTEXT", "CLASS_HIERARCHY"))
    check("an unknown need raises ConstraintRegistryError",
          rejected(_raises(lambda: registry.context_profiles_for_needs(["PROPERTY_BASIC"])), "context need"))
    check("needs and types are separate lookups",
          registry.context_profiles_for_needs(["GRAPH_NEIGHBORHOOD"]) == ("GRAPH_NEIGHBORHOOD",)
          and rejected(_raises(lambda: registry.context_profiles_for_types(["PATH_CONTEXT"])), "constraint type"))
    check("default_constraint_registry loads once and is shared",
          default_constraint_registry() is default_constraint_registry())

    # -- the minimal fixture and its broken variants -----------------------------------
    minimal = load_variant()
    check("a minimal consistent fixture loads",
          not isinstance(minimal, Exception) and minimal.context_profiles_for_types(["both", "minimum"])
          == ("EXTRA", "BASIC"))
    check("a missing file is rejected", rejected(load_variant(remove="namespaces.yaml"), "missing registry file"))
    check("invalid YAML is rejected",
          rejected(load_variant(raw=("constraint_types.yaml", "constraint_types: [unclosed")), "not valid YAML"))
    check("a root that is not a mapping is rejected",
          rejected(load_variant(raw=("namespaces.yaml", "- rdfs\n- owl\n")), "root must be a mapping"))
    check("a missing section is rejected",
          rejected(load_variant(lambda f: f["context_profiles.yaml"].pop("special_handlers")), "special_handlers"))
    check("a type referencing a missing context profile is rejected",
          rejected(load_variant(lambda f: f["constraint_types.yaml"]["constraint_types"]["minimum"]
                                .__setitem__("context_profiles", ["BASIC", "GHOST"])), "unknown context profile"))
    check("a profile using an undeclared special handler is rejected",
          rejected(load_variant(lambda f: f["context_profiles.yaml"]["context_profiles"]["BASIC"]
                                .__setitem__("special_handlers", ["GHOST"])), "unknown special handler"))
    check("a handler depending on an undeclared handler is rejected",
          rejected(load_variant(lambda f: f["context_profiles.yaml"]["special_handlers"]["LIST"]
                                .__setitem__("depends_on", ["GHOST"])), "unknown handler"))
    check("possible_shacl with an unknown prefix is rejected",
          rejected(load_variant(lambda f: f["constraint_types.yaml"]["constraint_types"]["minimum"]
                                .__setitem__("possible_shacl", ["shx:minCount"])), "possible_shacl", "shx:minCount"))
    check("an edge predicate with an unknown prefix is rejected",
          rejected(load_variant(lambda f: f["context_profiles.yaml"]["context_profiles"]["BASIC"]["edges"][0]
                                .__setitem__("predicate", "owl:inverseOf")), "owl:inverseOf"))
    check("a handler trigger that is not a CURIE is rejected",
          rejected(load_variant(lambda f: f["context_profiles.yaml"]["special_handlers"]["LIST"]
                                .__setitem__("triggers", ["member"])), "triggers"))
    for field, value in (("kind", "molecular"), ("context_policy", "inherit")):
        check(f"a {field} outside the closed values is rejected",
              rejected(load_variant(lambda f, field=field, value=value: f["constraint_types.yaml"]["constraint_types"]
                                    ["minimum"].__setitem__(field, value)), field))
    check("kind and context_policy are checked independently (an atomic type may inherit, a composite be direct)",
          not isinstance(load_variant(lambda f: (
              f["constraint_types.yaml"]["constraint_types"]["minimum"].__setitem__("context_policy", "inherit-operands"),
              f["constraint_types.yaml"]["constraint_types"]["both"].__setitem__("context_policy", "direct"))),
              Exception))
    check("a type missing a declared field is rejected",
          rejected(load_variant(lambda f: f["constraint_types.yaml"]["constraint_types"]["minimum"]
                                .pop("possible_shacl")), "missing possible_shacl"))
    # The route hint is retired; an entry that still carries it is refused, never read or ignored.
    check("a type carrying the retired planner_hint field is rejected",
          rejected(load_variant(lambda f: f["constraint_types.yaml"]["constraint_types"]["minimum"]
                                .__setitem__("planner_hint", "CORE")), "retired field planner_hint"))
    check("an edge with an invalid direction or depth is rejected",
          rejected(load_variant(lambda f: f["context_profiles.yaml"]["context_profiles"]["BASIC"]["edges"][0]
                                .__setitem__("direction", "sideways")), "direction")
          and rejected(load_variant(lambda f: f["context_profiles.yaml"]["context_profiles"]["BASIC"]["edges"][0]
                                    .__setitem__("max_depth", 0)), "max_depth"))

    needs_section = lambda f: f["context_profiles.yaml"]["context_needs"]  # noqa: E731
    check("context_needs: a missing section is rejected",
          rejected(load_variant(lambda f: f["context_profiles.yaml"].pop("context_needs")), "context_needs"))
    check("context_needs: an unknown need is rejected",
          rejected(load_variant(lambda f: needs_section(f).__setitem__("FOO", {"profiles": ["BASIC"]})), "unknown FOO"))
    check("context_needs: an undeclared need is rejected",
          rejected(load_variant(lambda f: needs_section(f).pop("VALUE_SET")), "missing VALUE_SET"))
    check("context_needs: a need mapped to a missing profile is rejected",
          rejected(load_variant(lambda f: needs_section(f)["VALUE_SET"].__setitem__("profiles", ["GHOST"])),
                   "VALUE_SET", "unknown context profile"))
    check("context_needs: an empty profile list is rejected",
          rejected(load_variant(lambda f: needs_section(f)["VALUE_SET"].__setitem__("profiles", [])),
                   "at least one profile"))
    check("context_needs: a profile listed twice is rejected",
          rejected(load_variant(lambda f: needs_section(f)["PATH_CONTEXT"].__setitem__("profiles", ["BASIC", "BASIC"])),
                   "twice"))
    check("context_needs: an entry without profiles is rejected",
          rejected(load_variant(lambda f: needs_section(f).__setitem__("SCHEMA_STATUS", {"description": "x"})),
                   "missing profiles"))

    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


def _assign(mapping, key, value):
    mapping[key] = value


def _raises(function):
    try:
        function()
    except Exception as exc:
        return exc
    return None


if __name__ == "__main__":
    main()
