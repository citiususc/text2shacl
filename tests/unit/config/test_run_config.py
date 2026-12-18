"""Run configuration v1: loading, defaults, precedence, validation, resolved configuration.

No model, no network: every check builds a YAML document (or reads the
repository's template) and inspects the typed configuration.

    python tests/unit/config/test_run_config.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import copy
import dataclasses
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

import yaml  # noqa: E402

from text2shacl.workflows.base import RequestedTarget  # noqa: E402
from text2shacl.config import (  # noqa: E402
    AGENT_ROLES,
    RetrySettings,
    build_generation_request,
    RunConfigError,
    input_files,
    load_run_config,
    parse_run_config,
    resolved_config,
    resolve_agent_model,
)
from text2shacl.config.schema import ROLE_DEFAULT_MAX_NEW_TOKENS, InferenceSettings, OntologyLinkerSettings  # noqa: E402

CHECKS = []
TMP = tempfile.mkdtemp(prefix="text2shacl-run-config-")
# The every-key template is the advanced single-run example, runnable on examples/data.
TEMPLATE = os.path.join(REPO, "examples", "single", "advanced.yaml")
MINIMAL_EXAMPLE = os.path.join(REPO, "examples", "single", "minimal.yaml")
ONTOLOGY = "@prefix ex: <http://example.org/lib#> . ex:Book a <http://www.w3.org/2002/07/owl#Class> ."


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def minimal(**blocks):
    document = {"input": {"constraint": "Every Book must have an author.", "ontology": ONTOLOGY},
                "inference": {"backend": "databricks", "model": "gpt-oss-120b"}}
    for key, value in blocks.items():
        document[key] = {**document.get(key, {}), **value}
    return document


def parse(document, **kwargs):
    return parse_run_config(document, base_dir=TMP, **kwargs)


def error(document, **kwargs):
    try:
        parse(document, **kwargs)
    except RunConfigError as exc:
        return exc.path, str(exc)
    return None


def write(name, content):
    path = os.path.join(TMP, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(content)
    return path


def main():
    # -- the template ------------------------------------------------------------------------------------
    template = yaml.safe_load(open(TEMPLATE, encoding="utf-8"))
    check("the repository template's root blocks are exactly the v1 blocks, every one documented (C17)",
          list(template) == ["system", "input", "target", "generation", "inference", "ontology_linker",
                             "ontology_context", "budgets", "validation", "tracing", "output"])
    # The template is now a runnable example: it loads as shipped, on the repository's example data.
    config = load_run_config(TEMPLATE, overrides={"output.run_id": "template-check"})
    check("the template loads as shipped; outside its example data (input files, target, custom profile, FULL "
          "tracing, run id) its values are the documented defaults",
          config.system.name == "full" and not hasattr(config.system, "implementation_preference")
          and (config.system.context_rounds.grounding,
               config.system.context_rounds.direct, config.system.context_rounds.critic) == (2, 1, 1)
          and config.system.recovery_max_retries == 5
          and (config.inference.backend, config.inference.model) == ("databricks", "gpt-oss-120b")
          and (config.inference.temperature, config.inference.max_new_tokens) == (0.0, 3000)
          and (config.inference.timeouts.connect_seconds, config.inference.timeouts.read_seconds,
               config.inference.timeouts.model_seconds) == (60.0, 1800.0, 1800.0)
          and config.inference.retries == RetrySettings(3, 1.0, 2.0, 30.0)
          and (config.ontology_linker.non_hybrid_lexical.limit,
               config.ontology_linker.non_hybrid_lexical.min_score) == (5, 0.0)
          and config.ontology_linker.semantic.enabled is True
          and config.ontology_linker.semantic.source == "vector_index"
          and config.ontology_linker.hybrid == OntologyLinkerSettings().hybrid
          and config.validation.generic_shacl_for_shacl is True and len(config.validation.custom_shacl_for_shacl) == 1
          and (config.tracing.mode, config.tracing.capture_model_io) == ("FULL", False)
          and (config.target.iri, config.target.kind) == ("http://example.org/smoke/library#Book", "CLASS"))
    check("CLI overrides are recorded as such; template values as yaml",
          config.sources["output.run_id"] == "cli" and config.sources["inference.backend"] == "yaml")

    # -- defaults without the optional blocks ---------------------------------------------------------------
    config = parse(minimal())
    check("a minimal document (input + inference backend/model): every other block takes its default",
          config.system.recovery_max_retries == 5 and config.tracing.mode == "SUMMARY"
          and config.sources["system.recovery.max_retries"] == "default"
          and config.sources["inference.backend"] == "yaml"
          and config.target.iri is None and config.output.run_id is None)
    for missing in ("backend", "model"):
        document = minimal()
        del document["inference"][missing]
        check(f"inference.{missing} is required (no default)", error(document)[0] == f"inference.{missing}")

    # -- inputs: files, precedence, relative paths ---------------------------------------------------------
    os.makedirs(os.path.join(TMP, "cfg"), exist_ok=True)
    write("data/constraint.txt", "From the file.")
    write("data/ontology.owl", "<?xml version='1.0'?><rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'/>")
    write("data/context.md", "Library domain.")
    config_path = write("cfg/run.yaml", yaml.safe_dump({
        "input": {"constraint_file": "../data/constraint.txt", "ontology_file": "../data/ontology.owl",
                  "domain_context_file": "../data/context.md"},
        "inference": {"backend": "databricks", "model": "m"}}))
    cwd = os.getcwd()
    os.chdir(REPO)  # anywhere but the YAML's directory
    try:
        config = load_run_config(config_path)
    finally:
        os.chdir(cwd)
    check("relative input paths resolve against the YAML's directory, not the working directory",
          config.input.constraint.content == "From the file."
          and config.input.constraint.path == os.path.join(TMP, "data", "constraint.txt")
          and config.input.domain_context.content == "Library domain.")
    check("ontology_file: its format inferred from the file (RDF/XML), its file name kept internally",
          (config.input.ontology_format, config.input.ontology_filename) == ("xml", "ontology.owl"))
    check("inline ontology content is Turtle in v1 (never guessed)",
          parse(minimal()).input.ontology_format == "turtle")
    document = minimal()
    document["input"]["constraint_file"] = os.path.join(TMP, "data", "constraint.txt")
    config = parse(document)
    check("inline wins over its file: the file's content is not mixed in, and it is recorded as shadowed (path, "
          "SHA-256)",
          config.input.constraint.content == "Every Book must have an author."
          and [s.field for s in config.input.shadowed] == ["input.constraint_file"]
          and config.input.shadowed[0].sha256 is not None)
    document = minimal()
    document["input"]["ontology_file"] = "missing.ttl"
    del document["input"]["ontology"]
    check("a missing input file -> invalid_configuration", error(document)[0] == "input.ontology_file")
    document = minimal()
    del document["input"]["ontology"]
    check("neither ontology nor ontology_file -> invalid_configuration", error(document)[0] == "input.ontology")

    # -- supplementary values ---------------------------------------------------------------------------------
    document = minimal(input={"supplementary_values": [
        {"value": "Active", "rdf_term_kind": "LITERAL", "datatype": "http://www.w3.org/2001/XMLSchema#string"},
        {"value": "https://example.org/ActiveStatus", "rdf_term_kind": "IRI", "datatype": None},
        {"value": "some value"}]})
    values = parse(document).input.supplementary_values
    check("supplementary values: datatype IRIs normalized to the core's names; AMBIGUOUS by default",
          [(v.value, v.rdf_term_kind, v.datatype) for v in values]
          == [("Active", "LITERAL", "STRING"), ("https://example.org/ActiveStatus", "IRI", None),
              ("some value", "AMBIGUOUS", None)])
    for label, item, path in (
            ("a datatype outside the six v1 XSD IRIs", {"value": "2020", "datatype":
                                                        "http://www.w3.org/2001/XMLSchema#gYear"},
             "input.supplementary_values[0].datatype"),
            ("a short datatype name instead of an IRI", {"value": "1", "datatype": "INTEGER"},
             "input.supplementary_values[0].datatype"),
            ("an IRI value with a datatype", {"value": "http://x.org/a", "rdf_term_kind": "IRI",
                                              "datatype": "http://www.w3.org/2001/XMLSchema#string"},
             "input.supplementary_values[0]"),
            ("a missing value", {"rdf_term_kind": "LITERAL"}, "input.supplementary_values[0].value")):
        check(f"supplementary values: {label} -> invalid_configuration",
              error(minimal(input={"supplementary_values": [item]}))[0] == path)

    # -- target ----------------------------------------------------------------------------------------------
    config = parse(minimal(target={"iri": "http://example.org/lib#Book", "type": "class",
                                   "property": {"iri": "http://example.org/lib#author"}}))
    check("target: iri + type -> internal kind CLASS; property type left to derive (None)",
          (config.target.iri, config.target.kind, config.target.property_type)
          == ("http://example.org/lib#Book", "CLASS", None))
    for public, kind in (("node", "NODE"), ("subjects_of", "SUBJECTS_OF"), ("objects_of", "OBJECTS_OF")):
        check(f"target.type {public} -> {kind}",
              parse(minimal(target={"iri": "http://example.org/x", "type": public})).target.kind == kind)
    for label, target, path in (
            ("an iri without type", {"iri": "http://example.org/lib#Book"}, "target.type"),
            ("a type without iri", {"type": "class"}, "target.type"),
            ("an unknown type", {"iri": "http://example.org/lib#Book", "type": "Class"}, "target.type"),
            ("a relative IRI", {"iri": "Book", "type": "class"}, "target.iri"),
            ("a property type without property iri", {"property": {"type": "property"}}, "target.property.type"),
            ("an unknown property type", {"property": {"iri": "http://example.org/p", "type": "rdf_property"}},
             "target.property.type")):
        check(f"target: {label} -> invalid_configuration", error(minimal(target=target))[0] == path)
    from text2shacl.config.schema import TARGET_TYPES

    check("the public v1 target types are exactly class, node, subjects_of, objects_of — a SHACL-AF custom "
          "target (sh:target), recognized by SHACL, is never a public type",
          sorted(TARGET_TYPES) == ["class", "node", "objects_of", "subjects_of"]
          and all(error(minimal(target={"iri": "http://example.org/lib#Book", "type": kind}))[0] == "target.type"
                  for kind in ("custom", "target", "sparql", "TARGET")))

    # -- generation -------------------------------------------------------------------------------
    config = parse(minimal(generation={"prefixes": {"ex": "https://example.org/", "schema": "https://schema.org/"}}))
    check("generation.prefixes: a mapping prefix -> namespace IRI",
          dict(config.generation.prefixes) == {"ex": "https://example.org/", "schema": "https://schema.org/"})
    check("generation.prefixes with a bad IRI or prefix name -> invalid_configuration",
          error(minimal(generation={"prefixes": {"ex": "not an iri"}}))[0] == "generation.prefixes.ex"
          and error(minimal(generation={"prefixes": {"1x": "https://example.org/"}}))[0] == "generation.prefixes.1x")
    for value in (None, {}, {"enabled": False}, {"enabled": True}):
        failure = error(minimal(generation={"baseline": value}))
        check("removed generation field is refused even when disabled or null",
              failure is not None and failure[0] == "generation" and "baseline" in failure[1] and "unknown" in failure[1].lower())

    # -- inference: ranges, agents, inheritance ------------------------------------------------------------------
    for label, inference, path in (
            ("backend huggingface (the v1 name is hugging_face)", {"backend": "huggingface"}, "inference.backend"),
            ("temperature above 2", {"temperature": 2.5}, "inference.temperature"),
            ("max_new_tokens 0", {"max_new_tokens": 0}, "inference.max_new_tokens"),
            ("a zero timeout", {"timeouts": {"model_seconds": 0}}, "inference.timeouts.model_seconds"),
            ("negative retries", {"retries": {"max_retries": -1}}, "inference.retries.max_retries"),
            ("a backoff multiplier below 1", {"retries": {"backoff_multiplier": 0.5}},
             "inference.retries.backoff_multiplier"),
            ("an unknown agent role", {"agents": {"navigator": {}}}, "inference.agents"),
            ("an unknown agent key", {"agents": {"grounder": {"top_p": 0.9}}}, "inference.agents.grounder"),
            ("a backend change without model", {"agents": {"grounder": {"backend": "hugging_face"}}},
             "inference.agents.grounder.model")):
        check(f"inference: {label} -> invalid_configuration", error(minimal(inference=inference))[0] == path)
    config = parse(minimal(inference={
        "retries": {"max_retries": 3, "initial_delay_seconds": 1, "backoff_multiplier": 2, "max_delay_seconds": 30},
        "agents": {"grounder": {"backend": "hugging_face", "model": "openai/gpt-oss-20b", "max_new_tokens": 6000,
                                "model_timeout_seconds": 2400, "retries": {"max_retries": 5}},
                   "corrector": {"model": "another-model", "temperature": 0.1},
                   "decomposer": {"backend": "databricks"}}}))
    models = config.agent_models
    check("per-agent inheritance: every role of the pipeline resolved (the Ontology Linker's and the Target "
          "Selector's included); an empty override inherits everything",
          list(models) == list(AGENT_ROLES) and "target_identifier" not in AGENT_ROLES
          and (models["critic_review"].backend, models["critic_review"].model, models["critic_review"].temperature)
          == ("databricks", "gpt-oss-120b", 0.0))
    check("grounder: its backend, model, tokens and model timeout; retries merged field by field "
          "(max_retries 5, the rest inherited); connect/read inherited",
          (models["grounder"].backend, models["grounder"].model, models["grounder"].max_new_tokens)
          == ("hugging_face", "openai/gpt-oss-20b", 6000)
          and models["grounder"].timeouts.model_seconds == 2400.0
          and models["grounder"].timeouts.connect_seconds == 60.0
          and models["grounder"].retries == RetrySettings(5, 1.0, 2.0, 30.0))
    check("corrector: another model and temperature on the inherited backend; decomposer naming the same backend "
          "needs no model",
          (models["corrector"].backend, models["corrector"].model, models["corrector"].temperature)
          == ("databricks", "another-model", 0.1) and models["decomposer"].model == "gpt-oss-120b")

    # -- an agent's own default output budget (critic_cases) ----------------------------------------------------------
    def tokens(inference=None):
        models_ = parse(minimal(inference=inference or {})).agent_models
        return {role: settings.max_new_tokens for role, settings in models_.items()}

    budget = tokens()
    check("I. no max_new_tokens anywhere: critic_cases gets its own default (5000, ROLE_DEFAULT_MAX_NEW_TOKENS); "
          "every other agent the global default (3000), critic_review included",
          budget["critic_cases"] == ROLE_DEFAULT_MAX_NEW_TOKENS["critic_cases"] == 5000
          and all(n == 3000 for role, n in budget.items() if role != "critic_cases"))
    check("J. an explicit critic_cases max_new_tokens wins (above or below its default, whatever the global)",
          tokens({"agents": {"critic_cases": {"max_new_tokens": 2500}}})["critic_cases"] == 2500
          and tokens({"max_new_tokens": 4000, "agents": {"critic_cases": {"max_new_tokens": 7000}}})["critic_cases"]
          == 7000)
    explicit = tokens({"max_new_tokens": 3000})
    check("K. an explicit global max_new_tokens is inherited by every agent without an override, as documented — "
          "critic_cases included (even when it equals the global default); the role default only fills a gap",
          set(explicit.values()) == {3000} and set(tokens({"max_new_tokens": 8000}).values()) == {8000})
    resolved = resolve_agent_model(InferenceSettings(backend="databricks", model="m"), "critic_cases")
    check("K. ... the same precedence for settings built in code: without an explicit global, critic_cases 5000; "
          "with max_new_tokens_set, the global",
          resolved.max_new_tokens == 5000
          and resolve_agent_model(InferenceSettings(backend="databricks", model="m", max_new_tokens=2000,
                                                    max_new_tokens_set=True), "critic_cases").max_new_tokens == 2000)

    # -- removed fields: strict, never accepted silently ----------------------------------------------------------
    for label, document, path in (
            ("ontology_linker.enabled (the Linker always runs)", minimal(ontology_linker={"enabled": True}),
             "ontology_linker"),
            ("ontology_linker.enabled false (no pipeline without it)", minimal(ontology_linker={"enabled": False}),
             "ontology_linker"),
            ("the ontology_target_selector block (the Target Selector always runs)",
             minimal(ontology_target_selector={"enabled": True}), ""),
            ("inference.agents.target_identifier (no such role)",
             minimal(inference={"agents": {"target_identifier": {"model": "m"}}}), "inference.agents"),
            ("the semantic_ranking block (it ranked the removed identifier's candidates)",
             minimal(semantic_ranking={"enabled": False}), "")):
        check(f"removed: {label} -> invalid_configuration (unknown key) at {path or 'the root'}",
              (error(document) or (None, ""))[0] == path and "unknown key" in error(document)[1])

    # -- validation, tracing, output, system ----------------------------------------------------------------------
    profile = write("rules/project.ttl", "@prefix sh: <http://www.w3.org/ns/shacl#> . <urn:s> a sh:NodeShape .")
    config = parse(minimal(validation={"custom_shacl_for_shacl": [profile]}))
    check("custom SHACL-for-SHACL profiles: read, with path and SHA-256",
          [p.path for p in config.validation.custom_shacl_for_shacl] == [profile]
          and len(config.validation.custom_shacl_for_shacl[0].sha256) == 64)
    check("a missing custom profile -> invalid_configuration",
          error(minimal(validation={"custom_shacl_for_shacl": ["nope.ttl"]}))[0]
          == "validation.custom_shacl_for_shacl[0]")
    check("capture_model_io without FULL -> invalid_configuration; with FULL accepted",
          error(minimal(tracing={"capture_model_io": True}))[0] == "tracing.capture_model_io"
          and parse(minimal(tracing={"mode": "FULL", "capture_model_io": True})).tracing.capture_model_io)
    check("tracing.mode outside OFF/SUMMARY/FULL -> invalid_configuration",
          error(minimal(tracing={"mode": "DEBUG"}))[0] == "tracing.mode")
    check("output.run_id must be a safe directory name",
          error(minimal(output={"run_id": "../escape"}))[0] == "output.run_id"
          and parse(minimal(output={"run_id": "epo-19_run.1"})).output.run_id == "epo-19_run.1")
    for label, system, path in (
            ("implementation_preference PREFER_SPARQL (retired, C03)", {"implementation_preference": "PREFER_SPARQL"},
             "system"),
            ("context rounds above 5", {"context_rounds": {"grounding": 6}}, "system.context_rounds.grounding"),
            ("context rounds as a boolean", {"context_rounds": {"critic": True}}, "system.context_rounds.critic"),
            ("negative recovery retries", {"recovery": {"max_retries": -1}}, "system.recovery.max_retries"),
            ("integration_policy (no longer configurable)", {"integration_policy": "STRICT"}, "system")):
        check(f"system: {label} -> invalid_configuration", error(minimal(system=system))[0] == path)
    check("recovery.max_retries 0 is valid (recovery disabled)",
          parse(minimal(system={"recovery": {"max_retries": 0}})).system.recovery_max_retries == 0)
    check("an unknown root block -> invalid_configuration (no flat parameters)",
          error({**minimal(), "temperature": 0.2})[0] == "")

    # -- resolved configuration and manifest inputs -------------------------------------------------------------------
    document = minimal(inference={"agents": {"grounder": {"retries": {"max_retries": 5}}}})
    document["input"]["constraint_file"] = os.path.join(TMP, "data", "constraint.txt")
    config = parse(document, config_path=os.path.join(TMP, "run.yaml"))
    resolved = resolved_config(config, derived={"shape_prefix": {"value": "shape", "derivation": "default"}})
    text = json.dumps(resolved)
    check("resolved_config: every block, the effective per-agent inference, the sources and the derived values",
          set(resolved) >= {"system", "input", "target", "generation", "inference", "ontology_linker", "validation",
                            "tracing", "output", "sources", "derived"}
          and not {"semantic_ranking", "ontology_target_selector"} & set(resolved)
          and resolved["inference"]["agents"]["grounder"]["retries"]["max_retries"] == 5
          and resolved["inference"]["agents"]["corrector"]["retries"]["max_retries"] == 3
          and resolved["derived"]["shape_prefix"]["value"] == "shape"
          and resolved["sources"]["inference.model"] == "yaml")
    # C23: the persisted effective configuration covers the 13 roles (9 built with every run, 4 on demand), from the
    # resolver the execution uses, and the global preventive rate limit once — never per agent.
    from text2shacl.config import (AGENT_ROLES as C23_ROLES, ON_DEMAND_AGENT_ROLES as C23_ON_DEMAND,
                                   resolve_agent_models as c23_resolve)
    inference = resolved["inference"]
    check("C23 resolved_config: agents = the 9 roles every run builds, on_demand_agents = the 4 built only when used "
          "(review_agent, guidance_resolver, planner, document_composer), disjoint",
          tuple(inference["agents"]) == tuple(C23_ROLES) and tuple(inference["on_demand_agents"])
          == tuple(C23_ON_DEMAND) == ("review_agent", "guidance_resolver", "planner", "document_composer")
          and not set(inference["agents"]) & set(inference["on_demand_agents"]))
    expected = {role: {k: v for k, v in dataclasses.asdict(m).items() if k != "rate_limit"}
                for role, m in c23_resolve(config.inference, (*C23_ROLES, *C23_ON_DEMAND)).items()}
    check("C23 every role's entry is exactly the execution's resolver output (backend, model, temperature, "
          "max_new_tokens, timeouts, retries), the rate limit written once globally",
          json.loads(json.dumps({**inference["agents"], **inference["on_demand_agents"]})) == json.loads(json.dumps(expected))
          and inference["rate_limit"] == dataclasses.asdict(config.inference.rate_limit)
          and inference["rate_limit"]["enabled"] is False
          and not any("rate_limit" in e for e in (*inference["agents"].values(), *inference["on_demand_agents"].values())))
    check("C23 defaults: no explicit max_new_tokens -> critic_cases and document_composer keep their 5000, the "
          "others 3000; temperature 0.0 everywhere",
          inference["max_new_tokens_explicit"] is False
          and inference["agents"]["critic_cases"]["max_new_tokens"] == 5000
          and inference["on_demand_agents"]["document_composer"]["max_new_tokens"] == 5000
          and inference["on_demand_agents"]["planner"]["max_new_tokens"] == 3000
          and all(e["temperature"] == 0.0 for e in (*inference["agents"].values(),
                                                    *inference["on_demand_agents"].values())))
    overridden = resolved_config(parse(minimal(inference={
        "max_new_tokens": 2000, "agents": {"review_agent": {"model": "synthetic-review-model", "temperature": 0.2},
                                           "document_composer": {"max_new_tokens": 6000}},
        "rate_limit": {"enabled": True, "requests_per_minute": 30}})))["inference"]
    check("C23 overrides: an on-demand role's own settings and the explicit global max_new_tokens are what is "
          "persisted; the enabled global rate limit is recorded once",
          overridden["max_new_tokens_explicit"] is True
          and overridden["on_demand_agents"]["review_agent"]["model"] == "synthetic-review-model"
          and overridden["on_demand_agents"]["review_agent"]["temperature"] == 0.2
          and overridden["on_demand_agents"]["document_composer"]["max_new_tokens"] == 6000
          and overridden["on_demand_agents"]["guidance_resolver"]["max_new_tokens"] == 2000
          and overridden["agents"]["critic_cases"]["max_new_tokens"] == 2000
          and overridden["rate_limit"]["enabled"] is True and overridden["rate_limit"]["requests_per_minute"] == 30)
    previous = {k: os.environ.get(k) for k in ("DATABRICKS_TOKEN", "HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN")}
    try:
        for k in previous:
            os.environ[k] = f"dapi-SYNTHETIC-{k}-c23"
        with_env = json.dumps(resolved_config(parse(minimal())))
    finally:
        for k, v in previous.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    check("C23 no credential from the environment reaches resolved_config", "SYNTHETIC" not in with_env)
    check("resolved_config holds no input content and no secret: inputs by source, path and SHA-256",
          "Every Book must have an author." not in text and ONTOLOGY not in text
          and resolved["input"]["constraint"] == {"source": "inline", "path": None, "sha256": None}
          and resolved["input"]["shadowed_inputs"][0]["field"] == "input.constraint_file"
          and not any(word in text.lower() for word in ("secret", "password", "api_key", "bearer")))
    check("manifest inputs: every external file with its SHA-256, shadowed ones included",
          [f["role"] for f in input_files(config)] == ["shadowed:input.constraint_file"])
    os.environ["DATABRICKS_TOKEN"] = "do-not-leak"
    try:
        leaked = "do-not-leak" in json.dumps(resolved_config(parse(minimal())))
    finally:
        del os.environ["DATABRICKS_TOKEN"]
    check("an environment secret never reaches the resolved configuration", not leaked)
    check("parsing never mutates the given document",
          (lambda d: (parse(d), d)[1] == copy.deepcopy(d))(minimal(output={"run_id": "x"})))

    # -- the semantic request and the system, built from the configuration ------------------------------------
    document = minimal(input={"domain_context": "Library domain.", "supplementary_values": [{"value": "A-17"}]},
                       generation={"shape_namespace": "https://example.org/shapes/", "shape_prefix": "sh2",
                                   "prefixes": {"ex": "http://example.org/lib#"}},
                       inference={"temperature": 0.3}, tracing={"mode": "OFF"})
    config = parse(document)
    request = build_generation_request(config)
    check("the GenerationRequest holds the inputs and the generation naming as typed fields; options stays empty "
          "(no YAML copied into it)",
          request.constraint == "Every Book must have an author." and request.ontology == ONTOLOGY
          and (request.ontology_format, request.ontology_filename) == ("turtle", "ontology.ttl")
          and request.domain_context == "Library domain."
          and [v.value for v in request.supplementary_values] == ["A-17"]
          and (request.shape_namespace, request.shape_prefix) == ("https://example.org/shapes/", "sh2")
          and dict(request.prefixes) == {"ex": "http://example.org/lib#"} and dict(request.options) == {})
    from text2shacl.workflows import FullWorkflow, create_system
    from text2shacl.workflows.full.workflow import (
        LINKER_MODEL_ROLES,
        MODEL_ROLES,
        PIPELINE_MODEL_ROLES as system_pipeline_roles,
        TARGET_SELECTOR_MODEL_ROLES,
    )
    check("the public agent roles are exactly the system's model roles: the pipeline's, then the Ontology Linker's "
          "two, then the Target Selector's",
          tuple(AGENT_ROLES) == MODEL_ROLES
          == (*system_pipeline_roles, *LINKER_MODEL_ROLES, *TARGET_SELECTOR_MODEL_ROLES)
          and LINKER_MODEL_ROLES == ("ontology_mention_extractor", "ontology_linker")
          and TARGET_SELECTOR_MODEL_ROLES == ("ontology_target_selector",))
    system = create_system(config.system.name, config)
    check("create_system(name, run_config): the system built from its sections (rounds, recovery, preference) and "
          "each role's resolved model settings",
          isinstance(system, FullWorkflow) and system.config.recovery_max_retries == 5
          and system.config.grounding_context_rounds == 2
          and system.model_settings["grounder"].temperature == 0.3 and system.models is None)
    # system.implementation_preference is retired (AUTO and CORE were the same Core first; SPARQL was already
    # refused). Every value is an explicit invalid_configuration naming the key — never a silent alias.
    for value in ("AUTO", "CORE", "SPARQL"):
        refused = error(minimal(system={"implementation_preference": value}))
        check(f"implementation_preference {value} (retired, C03) -> invalid_configuration naming the key",
              refused is not None and refused[0] == "system" and "unknown key(s): implementation_preference"
              in refused[1])
    check("the built system has no run-wide implementation preference (C03): the planner is Core first",
          "implementation_preference" not in system.config.as_dict())
    built = create_system("full", parse(minimal(system={"recovery": {"max_retries": 0},
                                                                       "context_rounds": {"critic": 0}})))
    check("system.recovery.max_retries and context_rounds reach the system configuration",
          (built.config.recovery_max_retries, built.config.critic_context_rounds) == (0, 0))
    import text2shacl.inference.models as inference_models
    built_with, original = [], inference_models.build_chat_model
    inference_models.build_chat_model = lambda **kwargs: built_with.append(kwargs) or object()
    try:
        system = create_system("full", parse(minimal(inference={
            "retries": {"max_retries": 2},
            "agents": {"grounder": {"backend": "hugging_face", "model": "openai/gpt-oss-20b",
                                    "retries": {"initial_delay_seconds": 4}, "model_timeout_seconds": 99}}})))
        for role in MODEL_ROLES:
            system._model(role, request)
    finally:
        inference_models.build_chat_model = original
    by_role = {kwargs["role"]: kwargs for kwargs in built_with}
    check("each role's model is built explicitly from its resolved settings (backend, model, retries merged field by "
          "field, model deadline), never from request options",
          set(by_role) == set(MODEL_ROLES)
          and (by_role["grounder"]["backend"], by_role["grounder"]["model"]) == ("hugging_face", "openai/gpt-oss-20b")
          and (by_role["grounder"]["retry"].max_retries, by_role["grounder"]["retry"].initial_delay_seconds) == (2, 4)
          and by_role["grounder"]["timeouts"].model_seconds == 99
          and (by_role["corrector"]["backend"], by_role["corrector"]["model"]) == ("databricks", "gpt-oss-120b")
          and by_role["corrector"]["retry"].max_retries == 2 and by_role["corrector"]["timeouts"].model_seconds == 1800)
    built = create_system("full", parse(minimal(validation={"custom_shacl_for_shacl": [profile]})))
    check("custom profiles reach the workflow after the generic profile",
          [p.profile_id for p in built.validation_profiles] == ["generic:shacl-shacl.ttl", "custom[0]:project.ttl"])
    check("node / subjects_of / objects_of targets: the system is built (the ontology checks them at run time)",
          all(isinstance(create_system("full", parse(minimal(target={
              "iri": "http://example.org/lib#b1", "type": kind}))), FullWorkflow)
              for kind in ("node", "subjects_of", "objects_of")))
    config = parse(minimal(target={"iri": "http://example.org/lib#Book", "type": "class",
                                   "property": {"iri": "http://example.org/lib#author"}}))
    request = build_generation_request(config)
    check("an explicit class target and a property: the system is built; the request carries them typed "
          "(RequestedTarget), the property type left to derive",
          isinstance(create_system("full", config), FullWorkflow)
          and request.target == RequestedTarget(iri="http://example.org/lib#Book", kind="CLASS",
                                                property_iri="http://example.org/lib#author", property_type=None)
          and build_generation_request(parse(minimal())).target is None)

    legacy = {"DATABRICKS_CHAT_MAX_RETRIES": "99", "DATABRICKS_CHAT_RETRY_DELAY": "77",
              "DATABRICKS_EMBED_MAX_RETRIES": "99", "HTTP_CONNECT_TIMEOUT_SECONDS": "1",
              "HTTP_READ_TIMEOUT_SECONDS": "1", "MODEL_TIMEOUT_SECONDS": "1", "EMBEDDING_TIMEOUT_SECONDS": "1"}
    saved = {key: os.environ.get(key) for key in legacy}
    os.environ.update(legacy)
    in_run = {"backend": "databricks", "model": "embed", "limit": 5, "min_score": 0.5}  # Semantic.in_run
    try:
        config = parse(minimal(ontology_linker={"semantic": {"source": "in_run", "in_run": in_run}}))
        grounder = config.agent_models["grounder"]
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    check("no run behaviour from the environment: the old retry and timeout variables, set, change nothing — "
          "explicit YAML, then the configuration's defaults",
          (grounder.retries.max_retries, grounder.retries.initial_delay_seconds) == (3, 1.0)
          and (grounder.timeouts.connect_seconds, grounder.timeouts.read_seconds, grounder.timeouts.model_seconds)
          == (60, 1800, 1800)
          and (config.ontology_linker.semantic.in_run.retries.max_retries,
               config.ontology_linker.semantic.in_run.timeout_seconds) == (3, 3600.0))

    # The examples are runnable as shipped on examples/data (no placeholders); loading reads, never
    # writes. tests/end_to_end/test_examples.py preflights every example offline.
    minimal_example = load_run_config(MINIMAL_EXAMPLE)
    check("the minimal example loads as shipped (input files from examples/data): defaults everywhere else",
          (minimal_example.inference.backend, minimal_example.inference.model) == ("databricks", "gpt-oss-120b")
          and minimal_example.system.recovery_max_retries == 5 and minimal_example.tracing.mode == "SUMMARY"
          and minimal_example.target.iri is None)
    advanced = load_run_config(TEMPLATE)
    check("the advanced example: a class target without property, every agent inheriting the inference settings, "
          "the hybrid vector-index Linker, a custom profile, FULL tracing without model I/O, no fixed run id (C16)",
          advanced.target.kind == "CLASS" and advanced.target.property_iri is None
          and all(m.retries == advanced.inference.retries and m.timeouts == advanced.inference.timeouts
                  for m in advanced.agent_models.values())
          and advanced.ontology_linker.semantic.source == "vector_index" and advanced.ontology_linker.hybrid is not None
          and len(advanced.validation.custom_shacl_for_shacl) == 1
          and (advanced.tracing.mode, advanced.tracing.capture_model_io) == ("FULL", False)
          and advanced.output.run_id is None)

    shutil.rmtree(TMP, ignore_errors=True)
    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
