"""The Target Selector from the run configuration: its model role (``inference.agents.ontology_target_selector``,
resolved, preflighted and built like every role), ``from_run_config`` installing the productive runner factory, the
request's RequestedTarget projected to a requirement-scoped ConfiguredTerm, the lazy per-run runner (one per run,
none on ``recover_document``), tracing under its own role. The selection is each constraint's one focus; the
removed ``ontology_target_selector`` section is refused.

Fake chat models only (the Linker's real runner over fake mention and linker models): no provider is called.

    python tests/unit/understanding/test_ontology_target_selector_config.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import dataclasses
import inspect
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

import tests.support.workflow as scenarios  # noqa: E402
from tests.unit.understanding.test_ontology_linker_node import MentionTerms, ResumeGraph  # noqa: E402
from tests.unit.understanding.test_ontology_linker_config import LEXICAL, document, linker_models  # noqa: E402
from tests.end_to_end.test_ontology_pipeline import cardinality, nodes_of, ref_of  # noqa: E402

import text2shacl.inference.models as inference_models  # noqa: E402
import text2shacl.understanding.target_selection.runner as runner_module  # noqa: E402
from text2shacl.workflows.base import RequestedTarget  # noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.understanding.target_selection import node as selector_agent# noqa: E402
from text2shacl.understanding.target_selection import factory as runtime# noqa: E402
from text2shacl.runtime.tracing import TraceConfig  # noqa: E402
from text2shacl.understanding.target_selection.result import validate_constraint_target_selection  # noqa: E402
from text2shacl.understanding.target_selection.selector import TARGET_SELECTOR_INSTRUCTIONS  # noqa: E402
from text2shacl.config import (  # noqa: E402
    AGENT_ROLES,
    RunConfigError,
    build_generation_request,
    parse_run_config,
    resolved_config,
)
from rdflib import Graph  # noqa: E402

CHECKS = []
EX = scenarios.EX
CORE, SPARQL, LITERAL = scenarios.CORE, scenarios.SPARQL, scenarios.LITERAL
System = system_module.FullWorkflow
ROLE = "ontology_target_selector"
LINKER_ROLES = ("ontology_mention_extractor", "ontology_linker")
SELECTIONS, SELECTION_ERRORS = "ontology_target_selections", "ontology_target_selection_errors"
NODE = "select_ontology_target"
TMP = tempfile.mkdtemp(prefix="text2shacl-target-selector-config-")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def parse(linker=LEXICAL, **blocks):
    return parse_run_config(document(linker, **blocks), base_dir=HERE)


def config_error(document_):
    try:
        parse_run_config(document_, base_dir=HERE)
    except RunConfigError as exc:
        return exc.path
    return None


# -- fakes and runs ----------------------------------------------------------------------------------------

class Chooser:
    """The target-selector model: the first candidate whose URI is one of ``uris`` (else no target,
    not_mentioned); ``fail``: raises it; ``raw``: replies it as it is. Records each call's messages."""

    def __init__(self, *uris, fail=None, raw=None):
        self.uris, self.fail, self.raw, self.calls, self.replies = set(uris), fail, raw, [], []

    def invoke(self, messages):
        self.calls.append(messages)
        if self.fail is not None:
            raise self.fail
        if self.raw is not None:
            return self.raw
        data = json.loads(messages[1]["content"][len("INPUT\n"):])
        ref = next((c["target_ref"] for c in data["target_candidates"] if c["uri"] in self.uris), None)
        return json.dumps({"target_ref": ref, "no_target_reason": None if ref else "not_mentioned",
                           "rationale": "the focus"})


class NoLink:
    """A linker model that links nothing (every mention no_link)."""

    def __init__(self):
        self.calls, self.replies = [], []

    def invoke(self, messages):
        self.calls.append(messages)
        return json.dumps({"outcome": "no_link", "candidate_ref": None, "no_link_reason": "no_suitable_candidate",
                           "rationale": "nothing fits"})


class MentionsWithPerson(MentionTerms):
    TERMS = MentionTerms.TERMS + (("Person", "CLASS"),)


class Garbage:
    """A mention model whose reply is not JSON: the Linker fails on every constraint."""

    def __init__(self):
        self.calls, self.replies = [], []

    def invoke(self, messages):
        self.calls.append(messages)
        return "not json"


class Factories:
    """Wraps the productive factory ``from_run_config`` installs: records each (request, run id, models) and the
    runner it built."""

    def __enter__(self):
        self.calls, self.runners, self.original = [], [], system_module.target_selection_runner_factory

        def factory(request, run_id, models):
            runner = self.original(request, run_id, models)
            self.calls.append((request, run_id, models))
            self.runners.append(runner)
            return runner

        system_module.target_selection_runner_factory = factory
        return self

    def __exit__(self, *exc):
        system_module.target_selection_runner_factory = self.original


def run(*kits, chooser=None, target=None, mention=None, linker_model=None, run_id="run-fixed", trace_config=None,
        ontology=None, grounder=()):
    """A scripted run (the system suite's) with a system built by from_run_config: the Linker's real runner over
    fake models, the Target Selector's model ``chooser``, the grounder answering ``grounder`` (none scripted by
    default); ``target``: the request's RequestedTarget."""
    scenario = scenarios.Run(*(kits or (CORE,)), grounder=list(grounder),
                             **({"ontology": ontology} if ontology else {}))
    scenario.models.update(linker_models(mention, linker_model))
    scenario.models[ROLE] = chooser if chooser is not None else Chooser(EX + "Book", EX + "Loan")
    scenario.system = System.from_run_config(parse(), models=scenario.models, run_id_factory=lambda: run_id,
                                             trace_config=trace_config)
    request = scenario.request
    if target is not None:
        request = dataclasses.replace(request, target=target)
    scenario.result, scenario.state = scenario.system.generate_with_state(request)
    return scenario


def uses(iri):
    """The grounder's reply: CARDINALITY on ``iri`` (its ref read from the request it is given)."""
    return lambda messages: cardinality(ref_of(json.loads(messages[1]["content"][len("INPUT\n"):]), iri))


def focus_of(scenario, cid="C1"):
    """The constraint's grounding input selection target: the one source of the focus."""
    found = {i["constraint_id"]: i for i in scenario.state.get("constraint_grounding_inputs") or []}
    return found[cid]["target_selection"]["selection"]["target"] if cid in found else None


def by_id(scenario, key=SELECTIONS):
    return {item["constraint_id"]: item for item in scenario.state[key]}


def errors(scenario):
    return [(e["constraint_id"], e["type"]) for e in scenario.state[SELECTION_ERRORS]]


def projected(run_id="run-fixed", uri=EX + "Book"):
    return {"role": "target", "uri": uri, "scope": {"type": "requirement"}, "config_path": "request.target",
            "evidence_id": f"ev:{run_id}.configuration:1"}


def main():
    loader_checks()
    error_checks()
    graph_checks()
    model_checks()
    adaptation_checks()
    textual_checks()
    configured_checks()
    kind_checks()
    property_checks()
    no_class_checks()
    failure_checks()
    linker_unavailable_checks()
    different_target_checks()
    lifecycle_checks()
    recover_checks()
    tracing_checks()
    isolation_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


# -- configuration -----------------------------------------------------------------------------------------

def loader_checks():
    config = parse()
    check("its role always resolved, inherited from inference like every agent's, and recorded",
          (config.agent_models[ROLE].backend, config.agent_models[ROLE].model) == ("databricks", "gpt-oss-120b")
          and resolved_config(config)["inference"]["agents"][ROLE]["model"] == "gpt-oss-120b"
          and ROLE not in resolved_config(config) and "ontology_target_selector" not in resolved_config(config))
    inference = {"backend": "databricks", "model": "gpt-oss-120b",
                 "agents": {ROLE: {"model": "selector-model", "temperature": 0.2}}}
    overridden = parse(inference=inference)
    check("inference.agents.ontology_target_selector: its own settings, the Linker's roles untouched",
          (overridden.agent_models[ROLE].model, overridden.agent_models[ROLE].temperature) == ("selector-model", 0.2)
          and overridden.agent_models["ontology_linker"].model == "gpt-oss-120b")
    from text2shacl.runtime import runs

    checked, original = [], inference_models.check_model_available
    inference_models.check_model_available = lambda backend, model: checked.append(model)
    try:
        runs.preflight_models(overridden)
    finally:
        inference_models.check_model_available = original
    check("its model preflighted like every role's", "selector-model" in checked)


def error_checks():
    for label, section in (("enabled: true", {"enabled": True}), ("enabled: false", {"enabled": False}),
                           ("empty", {})):
        check(f"the removed ontology_target_selector section ({label}): refused at load as an unknown root key",
              config_error({**document(LEXICAL), "ontology_target_selector": section}) == "")
    cases = {
        "its role changes the backend without a model (no usable model)": (
            {"backend": "databricks", "model": "gpt-oss-120b", "agents": {ROLE: {"backend": "hugging_face"}}},
            "inference.agents.ontology_target_selector.model"),
        "an unknown key in its role": (
            {"backend": "databricks", "model": "gpt-oss-120b", "agents": {ROLE: {"threshold": 1}}},
            "inference.agents.ontology_target_selector"),
    }
    for label, (inference, path) in cases.items():
        check(f"invalid configuration refused at load ({label}) at {path}",
              config_error(document(LEXICAL, inference=inference)) == path)


def _graph(system):
    graph = system._graph.get_graph()
    return set(graph.nodes), {(e.source, e.target, bool(e.conditional)) for e in graph.edges}


def _agents(system):
    return {(a["agent_id"], a["display_name"]) for a in system.describe_execution_graph()["agents"]}


def graph_checks():
    configured = System.from_run_config(parse())
    reference = System(models={"default": scenarios.ScriptedModel()})
    nodes, edges = _graph(configured)
    chain = ("decompose", "link_ontology", NODE, "initial_context")
    check("from_run_config: exactly the system's one graph — decompose -> link_ontology -> select_ontology_target -> "
          "initial_context",
          _graph(configured) == _graph(reference)
          and all((x, y) in {(source, target) for source, target, _ in edges} for x, y in zip(chain, chain[1:]))
          and configured.recursion_limit == reference.recursion_limit)
    check("the productive factory installed, the selector's role in the model settings with every other role",
          configured.ontology_target_selector_runner_factory is runtime.target_selection_runner_factory
          and set(configured.model_settings) == set(system_module.MODEL_ROLES)
          and configured.model_settings[ROLE].role == ROLE)
    check("the description shows 'Ontology Target Selector'", (ROLE, "Ontology Target Selector") in _agents(configured))
    check("no injected selector runner: the factory is the one seam",
          "ontology_target_selector_runner" not in inspect.signature(System.__init__).parameters
          and "ontology_target_selector_runner_factory" in inspect.signature(System.__init__).parameters)


def model_checks():
    inference = {"backend": "databricks", "model": "gpt-oss-120b", "agents": {ROLE: {"model": "selector-m"}}}
    request = scenarios.Run(CORE).request
    built, original = [], inference_models.build_chat_model
    inference_models.build_chat_model = lambda **kwargs: built.append(kwargs) or object()
    try:
        with Factories() as factories:
            agents = System.from_run_config(parse(inference=inference))._agents(request, None, "run-x")
    finally:
        inference_models.build_chat_model = original
    by_role = {kwargs["role"]: kwargs for kwargs in built}
    check("its model built by the real builder (build_chat_model) from its own settings, under its own role; one "
          "model per role, every role the pipeline's",
          ROLE in by_role and by_role[ROLE]["model"] == "selector-m"
          and by_role["ontology_linker"]["model"] == "gpt-oss-120b" and set(by_role) == set(system_module.MODEL_ROLES))
    check("building the run's agents builds no runner (the agent holds a lazy one)",
          isinstance(agents[ROLE], selector_agent.OntologyTargetSelectorAgent) and factories.calls == [])
    exact = {role: scenarios.ScriptedModel() for role in system_module.MODEL_ROLES}
    system = System.from_run_config(parse(), models=exact)
    system.preflight(request)
    agents = system._agents(request, None, "run-x")
    check("models for exactly the pipeline's roles (no default): built, preflighted, its agents built",
          "default" not in exact and system.model_roles == system_module.MODEL_ROLES and ROLE in agents)


# -- the RequestedTarget -> ConfiguredTerm projection ------------------------------------------------------

def adaptation_checks():
    ontology = scenarios.ONTOLOGY + "ex:b1 a ex:Book ; rdfs:label \"b1\" .\n"
    config = parse(input={"constraint": "The book b1 must have an author.", "ontology": ontology},
                   target={"iri": EX + "b1", "type": "node", "property": {"iri": EX + "author"}})
    request = build_generation_request(config)
    system = System.from_run_config(config, models={"default": scenarios.ScriptedModel()})
    prepared, _, _ = system._prepare(request)
    terms, kind = runtime.configured_target_terms(prepared, "run-A")
    check("a real request's RequestedTarget (run configuration target: node b1, property author): iri -> "
          "ConfiguredTerm.uri, exactly; kind NODE -> configured_target_kind; requirement scope, request.target, "
          "a run-scoped id",
          request.target == RequestedTarget(iri=EX + "b1", kind="NODE", property_iri=EX + "author")
          and terms == (projected("run-A", EX + "b1"),) and kind == "NODE")
    check("the configured property is not projected (no property term, its IRI in no term)",
          [t["role"] for t in terms] == ["target"] and all(t["uri"] != EX + "author" for t in terms))
    only_property = dataclasses.replace(prepared, target=RequestedTarget(property_iri=EX + "author"))
    check("no requested target IRI (a property only, or no target at all): no configured terms, no kind",
          runtime.configured_target_terms(only_property, "run-A") == ((), None)
          and runtime.configured_target_terms(dataclasses.replace(prepared, target=None), "run-A") == ((), None))
    check("the id: deterministic for the run (the same twice), the run's own (another run, another id), never a "
          "Linker evidence id (ev:<run_id>:<n>)",
          runtime.configured_target_terms(prepared, "run-A") == (terms, kind)
          and runtime.configured_target_terms(prepared, "run-B")[0][0]["evidence_id"] == "ev:run-B.configuration:1"
          and not terms[0]["evidence_id"].startswith("ev:run-A:"))
    source = inspect.getsource(runtime) + inspect.getsource(runner_module)
    code = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith(("#", "``", "-")))
    check("structural: the projection and the runner read no other target source (.T/.P, target_identifications, "
          "target_mention, a Grounder resolution) and search no URI",
          all(word not in code for word in ("target_identifications", "target_mention", "target_entity", ".T\"",
                                            ".P\"", "grounder", "resolution", "catalog", "shared_ontology_graph",
                                            "check_configured_target")))


# -- runs ----------------------------------------------------------------------------------------------------

def textual_checks():
    chooser = Chooser(EX + "Book", EX + "Loan")
    scenario = run(CORE, SPARQL, chooser=chooser, grounder=[uses(EX + "author"), uses(EX + "startDate")])
    selections = by_id(scenario)
    check("no configured target: ontology_target_selections for C1 and C2, chosen among the Linker's class links by "
          "the selector's model",
          [(cid, s["selection"]["source"], s["selection"]["target"]) for cid, s in selections.items()]
          == [("C1", "link", {"kind": "CLASS", "uri": EX + "Book"}),
              ("C2", "link", {"kind": "CLASS", "uri": EX + "Loan"})]
          and all(s["decision"]["decided_by"]["method"] == "model_selection" and s["configured_terms"] == []
                  for s in selections.values()) and errors(scenario) == [])
    check("textual: one call of the ontology_target_selector model per constraint that decides, with the core's "
          "own request (its instructions, its candidates)",
          len(chooser.calls) == 2 and all(c[0]["content"] == TARGET_SELECTOR_INSTRUCTIONS for c in chooser.calls)
          and [json.loads(c[1]["content"][len("INPUT\n"):])["constraint_id"] for c in chooser.calls] == ["C1", "C2"])
    check("the selector runs between the Linker and Initial Context, for each constraint — nothing in between",
          all(nodes_of(scenario, cid)[:3] == ["link_ontology", NODE, "initial_context"] for cid in ("C1", "C2")))
    check("the selection decides: each constraint's grounding input holds it (the focus), the Core constraint READY "
          "on Book",
          focus_of(scenario, "C1") == {"kind": "CLASS", "uri": EX + "Book"}
          and focus_of(scenario, "C2") == {"kind": "CLASS", "uri": EX + "Loan"}
          and "sh:targetClass ex:Book" in (scenario.result.shape or ""))


def configured_checks():
    kits = (CORE, LITERAL)
    target = RequestedTarget(iri=EX + "Book", kind="CLASS")
    chooser = Refusing()
    with Factories() as factories:
        scenario = run(*kits, chooser=chooser, target=target)
    selections = by_id(scenario)
    linking = {r["constraint_id"]: r for r in scenario.state["ontology_linking_results"]}
    check("configured target: both constraints selected deterministically (method configuration), the target the "
          "RequestedTarget's IRI and kind, 0 model calls (the role is built, never invoked)",
          sorted(selections) == ["C1", "C2"] and chooser.calls == [] and errors(scenario) == []
          and all(s["selection"]["source"] == "configured" and s["selection"]["target"] == {"kind": "CLASS",
                                                                                          "uri": EX + "Book"}
                  and s["decision"]["decided_by"] == {"component": "target_selector", "method": "configuration",
                                                      "model_call_ref": None}
                  for s in selections.values()))
    check("requirement scope: C1 and C2 cite one ConfiguredTerm, by one id (ev:<run_id>.configuration:1), each "
          "record keeping exactly the term the factory projected",
          {s["selection"]["configured_term"] for s in selections.values()} == {"ev:run-fixed.configuration:1"}
          and all(s["configured_terms"] == [projected()] for s in selections.values())
          and runtime.configured_target_terms(factories.calls[0][0], "run-fixed") == ((projected(),), "CLASS"))
    record = selections["C1"]
    cited = [t for t in record["configured_terms"] if t["evidence_id"] == record["selection"]["configured_term"]]
    check("provenance persisted: from ontology_target_selections[C1] alone the cited term resolves (no request); "
          "the record valid against the run's linking result and its terms",
          cited == [projected()] and record["decision"]["evidence_ids"] == [cited[0]["evidence_id"]]
          and validate_constraint_target_selection(record, linking_result=linking["C1"],
                                                   configured_terms=[projected()]) is record)
    check("one runner for the run: built once, used for C1 and C2",
          len(factories.calls) == 1 and factories.calls[0][1] == "run-fixed")
    check("the factory reads the prepared request (its RequestedTarget the one _prepare checked)",
          factories.calls[0][0].target == target and factories.calls[0][0].options.get("generation"))
    check("configured: each grounding input's focus is the configured target",
          focus_of(scenario, "C1") == focus_of(scenario, "C2") == {"kind": "CLASS", "uri": EX + "Book"})


class Refusing:
    def __init__(self):
        self.calls, self.replies = [], []

    def invoke(self, messages):
        self.calls.append(messages)
        raise AssertionError("the target-selector model must not be called")


def kind_checks():
    ontology = scenarios.ONTOLOGY + "ex:b1 a ex:Book ; rdfs:label \"b1\" .\n"
    kit = {"text": "The book b1 must have an author.", "links": (), "ground": None}
    target = RequestedTarget(iri=EX + "b1", kind="NODE")
    chooser = Refusing()
    scenario = run(kit, chooser=chooser, target=target, ontology=ontology, grounder=[uses(EX + "author")])
    selection = by_id(scenario)["C1"]["selection"]
    check("a NODE target: its kind reaches TargetSelection.target.kind intact (never degraded to CLASS), 0 calls",
          selection["target"] == {"kind": "NODE", "uri": EX + "b1"} and selection["source"] == "configured"
          and chooser.calls == [] and by_id(scenario)["C1"]["decision"]["target_kind"] == "NODE")
    check("NODE: the selected NODE target is the focus — the run valid, its document's sh:targetNode ex:b1",
          scenario.result.valid and "sh:targetNode ex:b1" in scenario.result.shape
          and scenario.state["semantic_groundings"][0]["semantic_constraint"]["focus"]["target_kind"] == "NODE")


def property_checks():
    target = RequestedTarget(property_iri=EX + "author")
    chooser = Chooser(EX + "Book")
    with Factories() as factories:
        scenario = run(CORE, chooser=chooser, target=target, grounder=[uses(EX + "author")])
    record = by_id(scenario)["C1"]
    check("a configured property and no requested target: no configured target (no term, no kind); the selection "
          "textual, among the class links only (Book, never the property), one call",
          runtime.configured_target_terms(factories.calls[0][0], "run-fixed") == ((), None)
          and record["selection"]["source"] == "link"
          and record["selection"]["target"] == {"kind": "CLASS", "uri": EX + "Book"}
          and record["configured_terms"] == [] and record["decision"]["evidence_ids"] == []
          and len(chooser.calls) == 1
          and [c["uri"] for c in json.loads(chooser.calls[0][1]["content"][len("INPUT\n"):])["target_candidates"]]
          == [EX + "Book"])
    check("property: the configured property is a property term of the grounding input (never a target), the run "
          "READY on Book",
          [t["uri"] for t in scenario.state["constraint_grounding_inputs"][0]["property_terms"]] == [EX + "author"]
          and focus_of(scenario) == {"kind": "CLASS", "uri": EX + "Book"} and scenario.result.status == "READY")


def no_class_checks():
    chooser = Refusing()
    scenario = run(CORE, chooser=chooser, linker_model=NoLink())
    record = by_id(scenario)["C1"]
    # no class term is no stop: the Selector's own table decides, with no model call.
    check("no linked class term: the Selector's table decides a real target with no model call, a success, recorded",
          record["selection"]["target"] is not None and record["decision"]["decided_by"]["method"] == "automatic_best_effort"
          and chooser.calls == [] and errors(scenario) == [])
    check("no linked class term: the Grounder is then called, and the result is never READY",
          scenario.calls("grounder") >= 1 and scenario.result.status != "READY")


def failure_checks():
    for label, chooser, expected in (
            ("the model raises", Chooser(fail=ConnectionError(f"selector down at {EX}Book")), "ConnectionError"),
            ("the model's reply is not JSON", Chooser(raw="I think Book."), "TargetSelectorOutputError"),
            ("the model answers a URI, not a reference", Chooser(raw=json.dumps(
                {"target_ref": EX + "Book", "no_target_reason": None, "rationale": "x"})),
             "TargetSelectorOutputError")):
        scenario = run(CORE, SPARQL, chooser=chooser)
        messages = [e["message"] for e in scenario.state[SELECTION_ERRORS]]
        # the errors stay as diagnostics; the Selector's table decides; the constraints go on.
        check(f"{label}: ontology_target_selection_errors runner_failure for C1 and C2 ({expected}), a best-effort "
              f"selection for each, no system error",
              errors(scenario) == [("C1", "runner_failure"), ("C2", "runner_failure")]
              and all(expected in m for m in messages) and len(scenario.state[SELECTIONS]) == 2
              and all(r["decision"]["decided_by"]["method"] == "automatic_best_effort" for r in scenario.state[SELECTIONS])
              and scenario.state.get("system_error") is None)


def linker_unavailable_checks():
    kits, target = (CORE, LITERAL), RequestedTarget(iri=EX + "Book", kind="CLASS")
    chooser = Refusing()
    with Factories():
        scenario = run(*kits, chooser=chooser, target=target, mention=Garbage())
    # the Linker's degraded record lets selection go on: a configured target needs neither runner nor model.
    check("the Linker failed on every constraint: its degraded records; with a configured target, no model call; no "
          "system error",
          chooser.calls == [] and len(scenario.state[SELECTIONS]) == 2
          and scenario.state.get("system_error") is None)
    check("Linker failure: recorded, never READY", scenario.result.status != "READY"
          and any("the Linker failed" in str(a["basis"]) for a in scenario.state.get("semantic_assumptions") or []))


def different_target_checks():
    kit = {**CORE, "text": "Every Book must have an author who is a Person."}
    chooser = Chooser(EX + "Person")
    scenario = run(kit, chooser=chooser, mention=MentionsWithPerson(), grounder=[uses(EX + "author")])
    check("the selector chooses Person, not the first class (Book): the selection decides alone — the focus and the "
          "document's target are Person",
          by_id(scenario)["C1"]["selection"]["target"] == {"kind": "CLASS", "uri": EX + "Person"}
          and scenario.result.valid and "sh:targetClass ex:Person" in scenario.result.shape)


# -- lifecycle ---------------------------------------------------------------------------------------------

def lifecycle_checks():
    kits, target = (CORE, LITERAL), RequestedTarget(iri=EX + "Book", kind="CLASS")
    with Factories() as factories:
        run_a = run(*kits, chooser=Refusing(), target=target, run_id="run-A")
        run_b = run(*kits, chooser=Refusing(), target=target, run_id="run-B")
    check("one runner per run: run-A and run-B each built one (with their own run id), distinct runners and models "
          "mappings",
          [call[1] for call in factories.calls] == ["run-A", "run-B"]
          and factories.runners[0] is not factories.runners[1] and factories.calls[0][2] is not factories.calls[1][2])
    ids = {name: {s["selection"]["configured_term"] for s in r.state[SELECTIONS]}
           for name, r in (("A", run_a), ("B", run_b))}
    check("no provenance shared between runs: each run's records cite its own term, under its own run id",
          ids == {"A": {"ev:run-A.configuration:1"}, "B": {"ev:run-B.configuration:1"}}
          and all(s["configured_terms"] == [projected("run-B")] for s in run_b.state[SELECTIONS]))
    trace_a, trace_b = (TraceConfig(level="SUMMARY", output_dir=os.path.join(TMP, name)) for name in ("a", "b"))
    with Factories() as factories:
        run(CORE, trace_config=trace_a, run_id="run-TA")
        run(CORE, trace_config=trace_b, run_id="run-TB")
    wrapped = [call[2][ROLE] for call in factories.calls]
    check("tracing context per run: each run's runner gets its model wrapped by that run's own recorder",
          # Inside the run's budget: a call the budget refuses is no call for the trace to record.
          len(wrapped) == 2 and all(type(m).__name__ == "BudgetedModel" and type(m._model).__name__ == "RecordingModel"
                                    for m in wrapped)
          and wrapped[0]._recorder is not wrapped[1]._recorder
          and [m._recorder.run_id for m in wrapped] == ["run-TA", "run-TB"] and all(m._role == ROLE for m in wrapped))


def recover_checks():
    plain = run(CORE, grounder=[uses(EX + "author")])
    chooser = Refusing()
    models = {**plain.models, **linker_models(), ROLE: chooser}
    system = System.from_run_config(parse(), models=models)
    resume = ResumeGraph()
    system._resume_graph = resume
    system._recoverable = lambda state, cids: True
    originals = system_module.profile_report, system_module.with_profile_report
    system_module.profile_report = lambda *args, **kwargs: {"profiles": []}
    system_module.with_profile_report = lambda validation, report: validation
    try:
        with Factories() as factories:
            outcome = system.recover_document(plain.state, {"C1": []}, Graph(), "Text2SHACL")
    finally:
        system_module.profile_report, system_module.with_profile_report = originals
    check("recover_document: the selector's agent is there, but no runner is built, no model called, no selection "
          "made",
          outcome is not None and ROLE in resume.agents and factories.calls == [] and chooser.calls == [])


def tracing_checks():
    scenario = run(CORE, trace_config=TraceConfig(level="FULL", output_dir=os.path.join(TMP, "full")))
    trace = json.load(open(scenario.result.details["trace"]["path"], encoding="utf-8"))
    roles = {}
    for step in trace["steps"]:
        for attempt in step.get("attempts") or []:
            roles.setdefault(step["technical_node"], set()).add(attempt["role"])
    step = next(s for s in trace["steps"] if s["technical_node"] == NODE)
    check("tracing: the textual call is under the ontology_target_selector role, in the selector's step — not the "
          "Linker's",
          roles.get(NODE) == {ROLE} and ROLE not in roles.get("link_ontology", set()) and step["llm_calls"] == 1)
    check("tracing: the selection step still records its structure only (no URI, text or rationale)",
          step["output"]["selection"] == {"selected": True, "source": "link", "target_kind": "CLASS",
                                          "decided_by": "model_selection"}
          and "http" not in json.dumps(step) and "the focus" not in json.dumps(step))
    configured = run(CORE, chooser=Refusing(), target=RequestedTarget(iri=EX + "Book", kind="CLASS"),
                     trace_config=TraceConfig(level="FULL", output_dir=os.path.join(TMP, "configured")))
    trace = json.load(open(configured.result.details["trace"]["path"], encoding="utf-8"))
    step = next(s for s in trace["steps"] if s["technical_node"] == NODE)
    check("tracing: a configured selection makes no model call (llm_calls 0, no attempt)",
          step["llm_calls"] == 0 and step["attempts"] == []
          and step["output"]["selection"]["decided_by"] == "configuration")


def isolation_checks():
    import subprocess

    code = ("import sys, text2shacl.understanding.target_selection.runner, text2shacl.understanding.target_selection.selector, "
            "text2shacl.understanding.target_selection.result\n"
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('langgraph', 'langchain_core', 'openai') "
            # The provider-neutral helpers of text2shacl.inference (calls, agent_io, prompts) are allowed, as in the
            # Linker isolation guards; providers, the facade, request context, model construction, policy and rate
            # limiting are not (layout).
            "or m.startswith(('text2shacl.config', 'text2shacl.workflows', 'text2shacl.inference.providers', "
            "'text2shacl.inference.facade', 'text2shacl.inference.context', 'text2shacl.inference.models', "
            "'text2shacl.inference.policy', 'text2shacl.inference.rate_limit'))))")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.path.join(REPO, "src"), "PYTHONDONTWRITEBYTECODE": "1"})
    check("core isolation: the selector, its record and its runner import no configuration, inference, LangGraph "
          "or multi-agent code", done.returncode == 0 and done.stdout.strip() == "[]")
    check("the roles: inference.agents knows ontology_target_selector, the system's TARGET_SELECTOR_MODEL_ROLES too, "
          "apart from the Linker's; every role a model role of the system",
          AGENT_ROLES[-1] == ROLE and system_module.TARGET_SELECTOR_MODEL_ROLES == (ROLE,)
          and ROLE not in system_module.LINKER_MODEL_ROLES and tuple(AGENT_ROLES) == system_module.MODEL_ROLES)


if __name__ == "__main__":
    sys.exit(main())
