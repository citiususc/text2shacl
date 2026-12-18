"""The Ontology Linker from the run configuration: the ``ontology_linker`` section (lexical retention with its
defaults, the optional semantic channel, the context toggle) and its two model roles, ``from_run_config`` always
building the productive runner factory, the semantic channel's embeddings through the real builder and the
``SemanticEmbedder`` adapter, the lazy per-run runner (one per run, none on ``recover_document``), the request's
ontology with a run-local reference, the real run id, the context toggle, tracing roles.

Fake chat models and a fake embeddings client only: no provider is called.

    python tests/unit/understanding/test_ontology_linker_config.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import dataclasses
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

import tests.support.workflow as scenarios  # noqa: E402
from tests.unit.understanding.test_ontology_linker_node import ExactPicker, MentionTerms, ResumeGraph  # noqa: E402

import text2shacl.inference.models as inference_models  # noqa: E402
import text2shacl.understanding.linking.agent as linker_agent  # noqa: E402
import text2shacl.understanding.linking.runner as runner_module  # noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.understanding.linking import factory as linker_runtime# noqa: E402
from text2shacl.runtime.tracing import recorder as recorder_module# noqa: E402
from text2shacl.ontology.retrieval.candidates import (  # noqa: E402
    build_lexical_index,
    retrieve_lexical_candidates,
)
from text2shacl.understanding.linking.mention_extractor import MENTION_EXTRACTOR_INSTRUCTIONS  # noqa: E402
from text2shacl.config import AGENT_ROLES, RunConfigError, parse_run_config, resolved_config  # noqa: E402
from rdflib import Graph  # noqa: E402

CHECKS = []
EX = scenarios.EX
System = system_module.FullWorkflow
LINKER_ROLES = ("ontology_mention_extractor", "ontology_linker")
# (authorized contract): one block per mode — non_hybrid_lexical, semantic.in_run (the in-run index), hybrid.
LEXICAL = {"non_hybrid_lexical": {"limit": 5, "min_score": 0.8}}
IN_RUN = {"backend": "databricks", "model": "embed-model", "limit": 3, "min_score": 0.5}
SEMANTIC = {**LEXICAL, "semantic": {"enabled": True, "source": "in_run", "in_run": IN_RUN}}


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def document(linker=None, **blocks):
    doc = {"input": {"constraint": "Every Book must have an author.", "ontology": scenarios.ONTOLOGY},
           "inference": {"backend": "databricks", "model": "gpt-oss-120b"}, **blocks}
    if linker is not None:
        doc["ontology_linker"] = linker
    return doc


def parse(linker=None, **blocks):
    return parse_run_config(document(linker, **blocks), base_dir=HERE)


def config_error(linker):
    try:
        parse(linker)
    except RunConfigError as exc:
        return exc.path
    return None


class Embeddings:
    """A fake embeddings client (the shape of inference.models.build_embeddings'): counts both operations."""

    def __init__(self):
        self.documents, self.queries = [], []

    def embed_documents(self, texts):
        self.documents.append(list(texts))
        return [[1.0, 0.0] if "Book" in text else [0.0, 1.0] for text in texts]

    def embed_query(self, text):
        self.queries.append(text)
        return [1.0, 0.0]


class Builds:
    """Wraps linker_runtime.build_constraint_linking_runner: records every runner built and its arguments."""

    def __enter__(self):
        self.calls, self.runners, self.original = [], [], linker_runtime.build_constraint_linking_runner

        def build(graph, **kwargs):
            self.calls.append((graph, kwargs))
            runner = self.original(graph, **kwargs)
            self.runners.append(runner)
            return runner

        linker_runtime.build_constraint_linking_runner = build
        return self

    def __exit__(self, *exc):
        linker_runtime.build_constraint_linking_runner = self.original


class Catalogs:
    """Counts catalog builds (the runner's first resource)."""

    def __enter__(self):
        self.count, self.original = 0, runner_module.build_ontology_catalog

        def build(*args, **kwargs):
            self.count += 1
            return self.original(*args, **kwargs)

        runner_module.build_ontology_catalog = build
        return self

    def __exit__(self, *exc):
        runner_module.build_ontology_catalog = self.original


def linker_models(mention=None, linker=None):
    return {"ontology_mention_extractor": mention or MentionTerms(), "ontology_linker": linker or ExactPicker()}


def configured_run(linker_section, *kits, models=None, embeddings=None, run_id="run-fixed", request=None):
    """A scripted run (the system suite's), with a system built by from_run_config."""
    run = scenarios.Run(*(kits or (scenarios.CORE,)))
    run.models.update(models or linker_models())
    run.system = System.from_run_config(parse(linker_section), models=run.models,
                                        run_id_factory=(lambda: run_id) if run_id else None,
                                        ontology_linker_embeddings=embeddings)
    run.result, run.state = run.system.generate_with_state(request or run.request)
    return run


# What the links decide (the validations differ by configuration: from_run_config adds the generic profile).
OUTCOME = ("constraints", "ontology_target_selections", "ontology_contexts", "semantic_groundings",
           "constraint_plans", "constraint_execution_failures")


def outcome(run):
    return json.dumps({key: run.state.get(key) for key in OUTCOME}, default=str, sort_keys=True)


def downstream_calls(run):
    return {role: n for role, n in run.calls().items() if role not in LINKER_ROLES}


def main():
    loader_checks()
    error_checks()
    range_checks()
    role_checks()
    activation_checks()
    semantic_wiring_checks()
    wiring_checks()
    lifecycle_checks()
    recover_checks()
    ontology_ref_checks()
    run_id_checks()
    separate_role_checks()
    context_checks()
    tracing_checks()
    isolation_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


def loader_checks():
    absent = parse()
    # Contract change 2026-12-04 (decision D6): ontology embeddings are ON by default — the semantic channel
    # reads the ontology's persistent vector index (source vector_index); it was off before.
    check("no ontology_linker section: its documented defaults — lexical limit 5 and no threshold (0.0), semantic "
          "on from the persistent vector index, context on with evidence",
          (absent.ontology_linker.non_hybrid_lexical.limit, absent.ontology_linker.non_hybrid_lexical.min_score) == (5, 0.0)
          and absent.ontology_linker.semantic.enabled is True
          and absent.ontology_linker.semantic.source == "vector_index"
          and absent.ontology_linker.ontology_context.enabled
          and absent.ontology_linker.ontology_context.record_evidence)
    check("settings with a default may stay documented (context, the hybrid policy): the same settings",
          parse({"ontology_context": {"enabled": True, "record_evidence": True},
                 "hybrid": {"candidate_limit": 10, "depth": 50, "rrf_k": 0, "vector_fusion": "flat"}}).ontology_linker
          == absent.ontology_linker)
    check("non_hybrid_lexical null is \"not specified\" (the loader's rule): the defaults",
          parse({"non_hybrid_lexical": {"limit": None, "min_score": None}}).ontology_linker == absent.ontology_linker)
    lexical = parse(LEXICAL).ontology_linker
    check("exact + lexical: the lexical retention as given, semantic on by default (vector index), context on by "
          "default",
          (lexical.non_hybrid_lexical.limit, lexical.non_hybrid_lexical.min_score) == (5, 0.8)
          and lexical.semantic.enabled is True and lexical.semantic.source == "vector_index"
          and lexical.ontology_context.enabled
          and lexical.ontology_context.record_evidence)
    semantic = parse(SEMANTIC).ontology_linker.semantic
    check("with the in-run semantic index: backend, model and its own retention (semantic.in_run)",
          (semantic.enabled, semantic.source, semantic.in_run.backend, semantic.in_run.model, semantic.in_run.limit,
           semantic.in_run.min_score) == (True, "in_run", "databricks", "embed-model", 3, 0.5)
          and parse(SEMANTIC).ontology_linker.hybrid is None)
    check("the resolved configuration records the section, with no enabled flag",
          resolved_config(parse(LEXICAL))["ontology_linker"]["non_hybrid_lexical"] == {"limit": 5, "min_score": 0.8}
          and "enabled" not in resolved_config(parse())["ontology_linker"])


def error_checks():
    cases = {
        "enabled (removed: the Linker runs in every run)": ({"enabled": True}, "ontology_linker"),
        "enabled false (removed)": ({"enabled": False}, "ontology_linker"),
        "non_hybrid_lexical.limit 0": ({**LEXICAL, "non_hybrid_lexical": {"limit": 0, "min_score": 0.5}},
                                       "ontology_linker.non_hybrid_lexical.limit"),
        "non_hybrid_lexical.limit true": ({**LEXICAL, "non_hybrid_lexical": {"limit": True, "min_score": 0.5}},
                                          "ontology_linker.non_hybrid_lexical.limit"),
        "non_hybrid_lexical.limit '5'": ({**LEXICAL, "non_hybrid_lexical": {"limit": "5", "min_score": 0.5}},
                                         "ontology_linker.non_hybrid_lexical.limit"),
        "non_hybrid_lexical.min_score 1.5": ({**LEXICAL, "non_hybrid_lexical": {"limit": 5, "min_score": 1.5}},
                                             "ontology_linker.non_hybrid_lexical.min_score"),
        "non_hybrid_lexical.min_score -0.1 (lexical scores are in [0, 1])": (
            {**LEXICAL, "non_hybrid_lexical": {"limit": 5, "min_score": -0.1}},
            "ontology_linker.non_hybrid_lexical.min_score"),
        "non_hybrid_lexical.min_score NaN": ({**LEXICAL, "non_hybrid_lexical": {"limit": 5, "min_score": float("nan")}},
                                             "ontology_linker.non_hybrid_lexical.min_score"),
        "the retired key lexical (H019)": ({"lexical": {"limit": 5, "min_score": 0.8}}, "ontology_linker"),
        "in-run index without a backend": ({**LEXICAL, "semantic": {"in_run": {**IN_RUN, "backend": None}}},
                                           "ontology_linker.semantic.in_run.backend"),
        "in-run index without a model": ({**LEXICAL, "semantic": {"in_run": {k: v for k, v in IN_RUN.items()
                                                                              if k != "model"}}},
                                         "ontology_linker.semantic.in_run.model"),
        "in-run index without a limit": ({**SEMANTIC, "semantic": {"in_run": {**IN_RUN, "limit": None}}},
                                         "ontology_linker.semantic.in_run.limit"),
        "semantic.in_run.min_score 1.5": ({**SEMANTIC, "semantic": {"in_run": {**IN_RUN, "min_score": 1.5}}},
                                          "ontology_linker.semantic.in_run.min_score"),
        "semantic.in_run.min_score -1.5 (cosine is in [-1, 1])": (
            {**SEMANTIC, "semantic": {"in_run": {**IN_RUN, "min_score": -1.5}}},
            "ontology_linker.semantic.in_run.min_score"),
        "an unknown in-run backend": ({**SEMANTIC, "semantic": {"in_run": {**IN_RUN, "backend": "openai"}}},
                                      "ontology_linker.semantic.in_run.backend"),
        "the retired flat semantic keys (H019)": ({**LEXICAL, "semantic": {"backend": "databricks"}},
                                                  "ontology_linker.semantic"),
        # (semantic is on by default since D6: disabled must now be said)
        "an in-run index while semantic is disabled": ({**LEXICAL, "semantic": {"enabled": False, "in_run": IN_RUN}},
                                                       "ontology_linker.semantic.in_run"),
        "an unknown key": ({**LEXICAL, "mode": "authoritative"}, "ontology_linker"),
        "a non-boolean context toggle": ({**LEXICAL, "ontology_context": {"enabled": "yes"}},
                                         "ontology_linker.ontology_context.enabled"),
    }
    for label, (section, path) in cases.items():
        check(f"invalid configuration refused at load ({label}) at {path}", config_error(section) == path)


def range_checks():
    from text2shacl.ontology.retrieval.candidates import SymmetricSemanticEmbedder, build_semantic_index, retrieve_semantic_candidates
    from text2shacl.ontology.catalog import build_ontology_catalog

    catalog = build_ontology_catalog(Graph().parse(data=scenarios.ONTOLOGY, format="turtle"))
    mention = {"mention_id": "C1.M1", "text": "Book", "expected_kind": "CLASS", "text_scope": "constraint",
               "scope_ref": "C1", "span": {"start": 0, "end": 4}}
    lexical = build_lexical_index(catalog)
    embedder = SymmetricSemanticEmbedder("m", lambda texts: [[1.0, 0.5] for _ in texts])
    semantic = build_semantic_index(catalog, embedder)

    def accepted(function):
        try:
            function()
            return True
        except ValueError:
            return False

    check("the loader's ranges are the retrieval functions': lexical [0, 1], semantic [-1, 1] (bounds accepted, "
          "beyond refused by both)",
          all(accepted(lambda s=s: retrieve_lexical_candidates(mention, lexical, min_score=s)) for s in (0, 1))
          and not accepted(lambda: retrieve_lexical_candidates(mention, lexical, min_score=-0.1))
          and all(accepted(lambda s=s: retrieve_semantic_candidates(mention, semantic, embedder, min_score=s))
                  for s in (-1, 1))
          and not accepted(lambda: retrieve_semantic_candidates(mention, semantic, embedder, min_score=1.01))
          and config_error({**LEXICAL, "non_hybrid_lexical": {"limit": 5, "min_score": 0}}) is None
          and config_error({**SEMANTIC, "semantic": {"in_run": {**IN_RUN, "min_score": -1}}}) is None)


def role_checks():
    check("two model roles of their own: ontology_mention_extractor and ontology_linker",
          AGENT_ROLES[-3:-1] == LINKER_ROLES and system_module.LINKER_MODEL_ROLES == LINKER_ROLES)
    config = parse(LEXICAL, inference={"backend": "databricks", "model": "gpt-oss-120b",
                                       "agents": {"ontology_linker": {"model": "linker-model"}}})
    models = config.agent_models
    check("each role inherits the inference settings unless overridden (inference.agents.ontology_linker.model)",
          models["ontology_linker"].model == "linker-model" and models["ontology_mention_extractor"].model
          == "gpt-oss-120b")


def _nodes(system):
    graph = system._graph.get_graph()
    return set(graph.nodes), {(e.source, e.target) for e in graph.edges}


def activation_checks():
    for label, section in (("no section", None), ("a lexical section", LEXICAL)):
        system = System.from_run_config(parse(section))
        nodes, edges = _nodes(system)
        check(f"{label}: a factory; decompose -> link_ontology -> select_ontology_target; the Ontology Linker "
              f"described; the model settings carry the two linker roles (resolved from the configuration)",
              system.ontology_linker_runner_factory is not None
              and {("decompose", "link_ontology"), ("link_ontology", "select_ontology_target")} <= edges
              and ("decompose", "select_ontology_target") not in edges
              and "ontology_linker" in {a["agent_id"] for a in system.describe_execution_graph()["agents"]}
              and set(system.model_settings) == set(system_module.MODEL_ROLES) and set(LINKER_ROLES)
              <= set(system.model_settings))
    built, original = [], inference_models.build_chat_model
    inference_models.build_chat_model = lambda **kwargs: built.append(kwargs) or object()
    try:
        configured = System.from_run_config(parse(LEXICAL, inference={
            "backend": "databricks", "model": "gpt-oss-120b", "agents": {"ontology_linker": {"model": "linker-m"}}}))
        configured._agents(scenarios.Run(scenarios.CORE).request, None, "run-x")
    finally:
        inference_models.build_chat_model = original
    by_role = {kwargs["role"]: kwargs for kwargs in built}
    check("each linker role's model is built by the real builder from its own settings, under its role name",
          {"ontology_mention_extractor", "ontology_linker"} <= set(by_role)
          and by_role["ontology_linker"]["model"] == "linker-m"
          and by_role["ontology_mention_extractor"]["model"] == "gpt-oss-120b")


def semantic_wiring_checks():
    made, original = [], inference_models.build_embeddings
    client = Embeddings()
    inference_models.build_embeddings = lambda **kwargs: made.append(kwargs) or client
    try:
        with Catalogs() as catalogs:
            system = System.from_run_config(parse(SEMANTIC))
    finally:
        inference_models.build_embeddings = original
    check("semantic: the embeddings client comes from the real builder (inference.models.build_embeddings) with the "
          "configured backend and model, once, at configuration",
          len(made) == 1 and (made[0]["backend"], made[0]["model"]) == ("databricks", "embed-model")
          and system.ontology_linker_runner_factory is not None)
    check("semantic: from_run_config embeds nothing and builds no catalog (all per-run work is lazy)",
          client.documents == [] and client.queries == [] and catalogs.count == 0)
    inference_models.build_embeddings = lambda **kwargs: (_ for _ in ()).throw(RuntimeError("no endpoint"))
    try:
        error = None
        try:
            System.from_run_config(parse(SEMANTIC))
        except RunConfigError as exc:
            error = exc
    finally:
        inference_models.build_embeddings = original
    check("semantic: embeddings that cannot be built are a configuration error (ontology_linker.semantic)",
          error is not None and error.path == "ontology_linker.semantic")

    class DocumentsOnly:
        def embed_documents(self, texts):
            return [[1.0] for _ in texts]

    error = None
    try:
        System.from_run_config(parse(SEMANTIC), ontology_linker_embeddings=DocumentsOnly())
    except RunConfigError as exc:
        error = exc
    check("semantic: a client without embed_query is refused (no silent symmetric fallback)",
          error is not None and error.path == "ontology_linker.semantic")


def wiring_checks():
    scripted = scenarios.Run(scenarios.CORE, scenarios.SPARQL)
    scripted.go()
    configured = configured_run(LEXICAL, scenarios.CORE, scenarios.SPARQL)
    results = configured.state.get("ontology_linking_results") or []
    check("configuration wiring: ontology_linking_results for C1 and C2, through the real runner",
          [r["constraint_id"] for r in results] == ["C1", "C2"]
          and [link["uri"] for link in results[0]["links"]] == [EX + "Book", EX + "author"])
    check("the configured runner's links decide what the scripted runner's do: the same selections, groundings, "
          "plans and failures, the same downstream model calls",
          outcome(configured) == outcome(scripted) and downstream_calls(configured) == scripted.calls()
          and configured.result.valid == scripted.result.valid and not configured.unused())


def lifecycle_checks():
    client = Embeddings()
    with Builds() as builds, Catalogs() as catalogs:
        run_a = configured_run(SEMANTIC, scenarios.CORE, scenarios.SPARQL, embeddings=client, run_id="run-A")
        after_a = len(client.documents)
        run_b = configured_run(SEMANTIC, scenarios.CORE, embeddings=client, run_id="run-B")
    # Contract change 2026-12-04: the catalog is a shared read-only resource of the ontology content —
    # built once and reused by every run over the same content (it was rebuilt per run before).
    check("one runner per run: run-A and run-B each built one (2 builds), distinct instances; the catalog is built at "
          "most once and shared by both (same content)",
          len(builds.runners) == 2 and catalogs.count <= 1 and builds.runners[0] is not builds.runners[1]
          and builds.runners[0].resources.catalog is builds.runners[1].resources.catalog)
    check("within a run, C1 and C2 share the runner: embed_documents once per run (2 in all), queries per mention",
          after_a == 1 and len(client.documents) == 2 and len(client.queries) == 6 + 2)
    ids_a = {e["evidence_id"] for r in run_a.state["ontology_linking_results"] for e in r["evidence"]}
    ids_b = {e["evidence_id"] for r in run_b.state["ontology_linking_results"] for e in r["evidence"]}
    check("each run's own execution id and counters: ev:run-A:<n> and ev:run-B:<n>, both from 1",
          all(i.startswith("ev:run-A:") for i in ids_a) and all(i.startswith("ev:run-B:") for i in ids_b)
          and "ev:run-A:1" in ids_a and "ev:run-B:1" in ids_b
          and [kwargs["execution_id"] for _, kwargs in builds.calls] == ["run-A", "run-B"])


def recover_checks():
    client = Embeddings()
    plain = configured_run(None, scenarios.CORE)
    models = {**plain.models, **linker_models()}
    system = System.from_run_config(parse(SEMANTIC), models=models, ontology_linker_embeddings=client)
    resume = ResumeGraph()
    system._resume_graph = resume
    system._recoverable = lambda state, cids: True
    originals = system_module.profile_report, system_module.with_profile_report
    system_module.profile_report = lambda *args, **kwargs: {"profiles": []}
    system_module.with_profile_report = lambda validation, report: validation
    try:
        with Builds() as builds, Catalogs() as catalogs:
            outcome = system.recover_document(plain.state, {"C1": []}, Graph(), "Text2SHACL")
    finally:
        system_module.profile_report, system_module.with_profile_report = originals
    check("recover_document with the configured Linker (semantic on): no runner built, no catalog, no embedding",
          outcome is not None and resume.agents is not None and "ontology_linker" in resume.agents
          and builds.calls == [] and catalogs.count == 0 and client.documents == [] and client.queries == [])


def ontology_ref_checks():
    run = scenarios.Run(scenarios.CORE)
    request = dataclasses.replace(run.request, ontology_filename="library.ttl", ontology_format="turtle")
    with Builds() as builds:
        configured_run(LEXICAL, scenarios.CORE, request=request, run_id="run-ref")
    graph, kwargs = builds.calls[0]
    expected = Graph().parse(data=scenarios.ONTOLOGY, format="turtle")
    check("ontology_ref: a run-local snapshot id and the request's own file name and syntax",
          kwargs["ontology_ref"] == {"snapshot_id": "run-local:run-ref", "filename": "library.ttl",
                                     "format": "turtle"})
    check("the graph is the request's ontology (the shared parse of the same content), not another source",
          isinstance(graph, Graph) and len(graph) == len(expected)
          and set(graph) == set(expected))


def run_id_checks():
    with Builds() as builds:
        run = configured_run(LEXICAL, scenarios.CORE, run_id=None)
    run_id = run.state["run_id"]
    ids = [e["evidence_id"] for r in run.state["ontology_linking_results"] for e in r["evidence"]]
    check(f"the real run id (the production uuid factory) reaches the runner unchanged as execution_id ({run_id})",
          builds.calls[0][1]["execution_id"] == run_id and len(run_id) == 36)
    check("evidence ids carry the real run id: ev:<run_id>:<n>", ids and all(i.startswith(f"ev:{run_id}:") for i in ids))
    with Builds() as builds:
        named = configured_run(LEXICAL, scenarios.CORE, run_id="my.run_01-A")
    check("a configured output.run_id (letters, digits, '.', '_', '-') is a valid execution id too",
          builds.calls[0][1]["execution_id"] == "my.run_01-A" and named.state["ontology_linking_results"])


class Dispatcher:
    """One backend for both roles: answers as the mention extractor or the linker by the prompt it gets."""

    def __init__(self):
        self.mention, self.linker, self.calls, self.replies = MentionTerms(), ExactPicker(), [], []

    def invoke(self, messages):
        self.calls.append(messages)
        role = self.mention if messages[0]["content"] == MENTION_EXTRACTOR_INSTRUCTIONS else self.linker
        return role.invoke(messages)


def separate_role_checks():
    mention, linker = MentionTerms(), ExactPicker()
    run = configured_run(LEXICAL, scenarios.CORE, models=linker_models(mention, linker))
    check("separate roles: the mention model gets only mention extraction, the linker model only decisions",
          len(mention.calls) == 1 and all(c[0]["content"] == MENTION_EXTRACTOR_INSTRUCTIONS for c in mention.calls)
          and len(linker.calls) == 2 and all(c[0]["content"] != MENTION_EXTRACTOR_INSTRUCTIONS for c in linker.calls)
          and run.state["ontology_linking_results"][0]["links"][0]["uri"] == EX + "Book")
    shared = Dispatcher()
    run = configured_run(LEXICAL, scenarios.CORE, models={"ontology_mention_extractor": shared,
                                                          "ontology_linker": shared})
    check("one backend for both roles is valid too (two dependencies, the same object)",
          len(shared.calls) == 3 and run.state["ontology_linking_results"][0]["links"][1]["uri"] == EX + "author")


class Comparer(ExactPicker):
    """A linker model that asks for a comparison first (illegal without a context runtime)."""

    def invoke(self, messages):
        self.calls.append(messages)
        return json.dumps({"request_type": "compare_entities", "candidate_refs": ["K1", "K2"],
                           "comparison_aspects": ["annotations"], "purpose": "compare"})


def context_checks():
    calls, original = [], linker_agent.execute_context_request
    linker_agent.execute_context_request = lambda *a, **k: calls.append(a) or original(*a, **k)
    try:
        run = configured_run({**LEXICAL, "ontology_context": {"enabled": False}}, scenarios.CORE,
                             models=linker_models(linker=Comparer()))
    finally:
        linker_agent.execute_context_request = original
    errors = run.state.get("ontology_linking_errors") or []
    # the failure no longer ends the constraint: the Linker's degraded record, with the cause recorded.
    check("context disabled: a context request is the model's invalid output (no context runtime), never executed — "
          "the Linker recovers with a degraded record and says why, never a system error",
          not errors and calls == [] and run.state.get("system_error") is None
          and any("runner_failure" in str(a["basis"]) for a in run.state.get("semantic_assumptions") or []))
    with Builds() as builds:
        configured_run({**LEXICAL, "ontology_context": {"record_evidence": False}}, scenarios.CORE)
    check("context.record_evidence false reaches the runner (context runs, records no evidence); context stays on",
          builds.calls[0][1]["context_evidence"] is False and builds.calls[0][1]["ontology_context"] is True)


class Recorder:
    def __init__(self):
        self.roles = []

    def wrap_model(self, model, role):
        self.roles.append(role)
        return model


def tracing_checks():
    run = scenarios.Run(scenarios.CORE)
    run.models.update(linker_models())
    system = System.from_run_config(parse(LEXICAL), models=run.models)
    recorder = Recorder()
    system._agents(run.request, recorder, "run-x")
    check("tracing: the linker models are wrapped like every agent's, under their own role names",
          {"ontology_mention_extractor", "ontology_linker"} <= set(recorder.roles)
          and "ontology_target_selector" in recorder.roles)
    check("tracing: role/content messages are recorded with their role and content",
          recorder_module._message({"role": "system", "content": "x"}) == {"type": "system", "content": "x"})


def isolation_checks():
    # Current module paths. The provider-neutral call/output helpers of text2shacl.inference (agent_io, calls,
    # prompts) are allowed, as in the other Linker isolation guards; providers, the facade, the request context,
    # model construction, policy and rate limiting are not.
    modules = ("understanding.ontology_contracts", "ontology.retrieval.candidates", "ontology.retrieval.combination",
               "understanding.linking.mention_extractor", "understanding.linking.decision",
               "understanding.linking.agent", "understanding.context.service", "understanding.linking.runner",
               "understanding.linking.result")
    forbidden = ("text2shacl.config", "text2shacl.workflows", "text2shacl.inference.providers",
                 "text2shacl.inference.facade", "text2shacl.inference.context", "text2shacl.inference.models",
                 "text2shacl.inference.policy", "text2shacl.inference.rate_limit")
    code = ("import sys\n" + "".join(f"import text2shacl.{m}\n" for m in modules)
            + "print(sorted(m for m in sys.modules if m.split('.')[0] in ('langgraph', 'langchain_core', 'openai') "
              f"or m.startswith({forbidden!r})))")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.path.join(REPO, "src"), "PYTHONDONTWRITEBYTECODE": "1"})
    check("the core modules import no configuration, inference, LangGraph or multi-agent code",
          done.returncode == 0 and done.stdout.strip() == "[]")


if __name__ == "__main__":
    sys.exit(main())
