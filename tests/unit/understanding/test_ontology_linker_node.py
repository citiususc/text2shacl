"""The Ontology Linker node: OntologyLinkerAgent on one constraint's view, the ``ontology_linking_results`` /
``ontology_linking_errors`` state fields, the orchestrator's keyed view and replace-by-constraint merge, the graph
Decomposer -> Ontology Linker -> Target Selector, a Linker failure stopping its constraint (LINKING), the runner
built lazily, and the productive runner inside the graph.

The linking runner is a deterministic fake built on the real contracts (no model, no retrieval), except in the
productive-runner checks. The full runs reuse the scripted scenarios of the system suite.

    python tests/unit/understanding/test_ontology_linker_node.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import copy
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

import tests.support.workflow as scenarios  # noqa: E402
from text2shacl.workflows import Agent  # noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.understanding.linking.node import OntologyLinkerAgent  # noqa: E402
from text2shacl.understanding.requirement_decomposer import atomic_constraints  # noqa: E402
from text2shacl.workflows.state import WorkflowState  # noqa: E402
from text2shacl.ontology.retrieval.combination import combine_candidate_retrievals  # noqa: E402
from text2shacl.ontology.retrieval.candidates import EXACT_NORMALIZATION_VERSION, ExactRetrieval  # noqa: E402
from text2shacl.understanding.linking.decision import finalize_link_selection  # noqa: E402
from text2shacl.understanding.linking.result import (  # noqa: E402
    ConstraintLinkingInput,
    build_constraint_linking_result,
    validate_constraint_linking_result,
)
from text2shacl.understanding.linking.runner import RetrievalPolicy, build_constraint_linking_runner  # noqa: E402
from text2shacl.understanding.linking.mention_extractor import extract_mentions  # noqa: E402
from rdflib import Graph  # noqa: E402

CHECKS = []
EX = scenarios.EX
CORE_TEXT, LITERAL_TEXT = scenarios.CORE_TEXT, scenarios.LITERAL_TEXT


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


class Replies:
    def __init__(self, reply):
        self.reply = reply

    def invoke(self, messages):
        return json.dumps(self.reply)


def linked_result(linking_input: ConstraintLinkingInput):
    """A real result: the first word-like 'Book' of the text, linked to ex:Book (or no mention at all)."""
    text = linking_input.scope_text
    if "Book" not in text:
        extraction = extract_mentions(text, constraint_id=linking_input.constraint_id, model=Replies({"mentions": []}))
        return build_constraint_linking_result(linking_input, extraction, [], [])
    start = text.index("Book")
    extraction = extract_mentions(text, constraint_id=linking_input.constraint_id, model=Replies(
        {"mentions": [{"text": "Book", "start": start, "end": start + 4, "expected_kind": "CLASS"}]}))
    mention = extraction.mentions[0]
    combined = combine_candidate_retrievals([ExactRetrieval(
        {"mention_id": mention["mention_id"], "methods_run": [{"method": "exact", "truncated": False}],
         "candidates": [{"mention_id": mention["mention_id"], "uri": EX + "Book", "entity_types": ["class"],
                         "display": {"qname": "ex:Book", "label": "Book"},
                         "retrieval_evidence": [{"method": "exact", "score": 1.0, "matched_text": "Book",
                                                 "matched_source": "annotation", "evidence_id": None,
                                                 "method_version": EXACT_NORMALIZATION_VERSION}]}]}, (), ())])
    link = finalize_link_selection(mention, combined, {"outcome": "linked", "uri": EX + "Book", "evidence_ids": [],
                                                       "rationale": "the class", "no_link_reason": None},
                                   scope_text=text, decision_id=f"D:link:{mention['mention_id']}#1")
    return build_constraint_linking_result(linking_input, extraction, [link], [])


class FakeRunner:
    """Records its inputs; answers with ``answer(input)`` (default: a real result for that input)."""

    def __init__(self, answer=linked_result):
        self.answer, self.inputs = answer, []

    def __call__(self, linking_input):
        self.inputs.append(linking_input)
        return self.answer(linking_input)


class Factory:
    """The system's ontology_linker_runner_factory: (request, run id) -> this run's runner; records its calls."""

    def __init__(self, runner=None):
        self.runner, self.requests, self.run_ids = runner or FakeRunner(), [], []

    def __call__(self, request, run_id, models):
        self.requests.append(request)
        self.run_ids.append(run_id)
        self.models = models
        return self.runner


CONSTRAINTS = atomic_constraints("Every Book must have an author. Every Book must have exactly 01 pages.",
                                 [(CORE_TEXT, None), (LITERAL_TEXT, None)])
STATE = {"constraints": CONSTRAINTS, "execution_trace": [], "constraint_execution_failures": [], "ontology_graph": Graph(),
         "run_id": "run-fixed"}


def view(cid="C1", state=STATE):
    return system_module._view(state, cid)


def main():
    agent_checks()
    state_checks()
    graph_checks()
    run_checks()
    lazy_checks()
    real_runner_checks()
    isolation_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


def agent_checks():
    runner = FakeRunner()
    agent = OntologyLinkerAgent(runner)
    update = agent(view("C1"))
    check("agent: an Agent named ontology_linker", isinstance(agent, Agent) and agent.name == "ontology_linker")
    check("agent: the runner gets exactly ConstraintLinkingInput(C1, the constraint's text) — not the requirement",
          runner.inputs == [ConstraintLinkingInput("C1", CORE_TEXT)]
          and runner.inputs[0].scope_text != CONSTRAINTS[0]["source_requirement"])
    check("agent: a valid result is written under ontology_linking_results, no error",
          set(update) == {"ontology_linking_results"} and len(update["ontology_linking_results"]) == 1
          and update["ontology_linking_results"][0]["constraint_id"] == "C1"
          and validate_constraint_linking_result(update["ontology_linking_results"][0], scope_text=CORE_TEXT))

    def failed(answer=None, state_view=None, error_type="inconsistent_result"):
        update = OntologyLinkerAgent(FakeRunner(answer) if answer else FakeRunner())(state_view or view("C1"))
        error = (update.get("ontology_linking_errors") or [{}])[0]
        return update.get("ontology_linking_results") == [] and error.get("type") == error_type

    check("agent: a C2 result while linking C1 is refused (inconsistent_result), nothing written",
          failed(lambda linking_input: linked_result(ConstraintLinkingInput("C2", LITERAL_TEXT))))

    def off_span(linking_input):
        result = copy.deepcopy(linked_result(linking_input))
        result["mentions"][0]["span"]["start"] += 1
        return result

    check("agent: a result whose spans do not hold over the text is refused before the state",
          failed(off_span))
    check("agent: a result that is not a record is refused", failed(lambda linking_input: ["not", "a", "result"]))
    check("agent: a record the validator cannot even read is refused (inconsistent_result), the agent never raises",
          failed(lambda linking_input: {"constraint_id": "C1"}))

    def boom(linking_input):
        raise RuntimeError("model backend down")

    error = OntologyLinkerAgent(FakeRunner(boom))(view("C1"))
    check("agent: a runner failure is the constraint's error (runner_failure), never an empty result",
          error == {"ontology_linking_results": [],
                    "ontology_linking_errors": [{"type": "runner_failure", "message": "RuntimeError: model backend down",
                                                 "constraint_id": "C1"}]})
    plain_constraint = {"constraint_id": "C3", "source_requirement": "Values must be unique.",
                        "text": "Values must be unique.", "logical_operator": None}
    empty = OntologyLinkerAgent(FakeRunner())({**view("C1"), "constraints": [plain_constraint]})
    check("agent: zero mentions is a real, written result (the linker ran and found none)",
          empty == {"ontology_linking_results": [{"constraint_id": "C3", "mentions": [], "decisions": [], "links": [],
                                                  "evidence": []}]})
    check("agent: a view without exactly one constraint is missing_input",
          failed(state_view={**view("C1"), "constraints": []}, error_type="missing_input")
          and failed(state_view={**view("C1"), "constraints": CONSTRAINTS}, error_type="missing_input"))
    check("agent: a constraint without a C<n> id is inconsistent_input",
          failed(state_view={**view("C1"), "constraints": [{**CONSTRAINTS[0], "constraint_id": "constraint-1"}]},
                 error_type="inconsistent_input"))


def _config(agent):
    return {"configurable": {"agents": {"ontology_linker": agent}, "recorder": None}}


def state_checks():
    annotations = WorkflowState.__annotations__
    check("state: ontology_linking_results and ontology_linking_errors (a list, one per constraint) are declared; "
          "no single error field that a second failure would overwrite",
          {"ontology_linking_results", "ontology_linking_errors"} <= set(annotations)
          and "ontology_linking_error" not in annotations)
    check("orchestration: ontology_linker runs in the snapshot stage (_SNAPSHOT_OUTPUTS), outside _OUTPUTS; its "
          "local errors (runner_failure, inconsistent_result) stop its constraint; both its lists are keyed by "
          "constraint (_KEYED)",
          system_module._SNAPSHOT_OUTPUTS["ontology_linker"][:2] == ("ontology_linking_results",
                                                                     "ontology_linking_errors")
          and "ontology_linker" not in system_module._OUTPUTS
          and system_module.CONSTRAINT_LOCAL_ERRORS["ontology_linker"] == {"runner_failure", "inconsistent_result",
                                                                         "budget_exhausted"}
          and {"ontology_linking_results", "ontology_linking_errors"} <= set(system_module._KEYED))
    system = system_module.FullWorkflow(models={"default": scenarios.ScriptedModel()},
                                                            ontology_linker_runner_factory=Factory())
    agent = OntologyLinkerAgent(FakeRunner())
    update = system._link_ontology(STATE, _config(agent))
    results = update["ontology_linking_results"]
    check("merge (_link_ontology + _merged): C1 and C2 both kept, in constraint order, one each; no diagnostic, "
          "no stopped constraint",
          [r["constraint_id"] for r in results] == ["C1", "C2"] and update["ontology_linking_errors"] == []
          and update["constraint_execution_failures"] == [] and "system_error" not in update
          and [e["node"] for e in update["execution_trace"]] == ["link_ontology", "link_ontology"])

    def no_mention_for_c1(linking_input):
        if linking_input.constraint_id != "C1":
            return linked_result(linking_input)
        return build_constraint_linking_result(linking_input, extract_mentions(
            linking_input.scope_text, constraint_id="C1", model=Replies({"mentions": []})), [], [])

    rerun_agent = OntologyLinkerAgent(FakeRunner(no_mention_for_c1))
    again = system._link_ontology({**STATE, "ontology_linking_results": results},
                                  _config(rerun_agent))["ontology_linking_results"]
    check("upsert: linking again replaces each constraint's entry (one C1, the new one; C2 the same)",
          [r["constraint_id"] for r in again] == ["C1", "C2"] and again[0]["mentions"] == []
          and again[1] == results[1])
    keyed = view("C1", {**STATE, "ontology_linking_results": results})
    check("_view of C1 holds only C1's result", [r["constraint_id"] for r in keyed["ontology_linking_results"]]
          == ["C1"])
    other = OntologyLinkerAgent(FakeRunner(lambda linking_input: linked_result(ConstraintLinkingInput("C2",
                                                                                                    LITERAL_TEXT))))
    isolated = system._link_ontology(STATE, _config(other))
    # a linker error no longer stops its constraint: the Linker answers with a degraded record, recorded.
    check("a linker error (inconsistent_result for C1) is recovered by the Linker's degraded record, with its cause "
          "recorded, never a system_error; C2's own answer kept",
          "system_error" not in isolated and isolated["constraint_execution_failures"] == []
          and not isolated["ontology_linking_errors"]
          and [r["constraint_id"] for r in isolated["ontology_linking_results"]] == ["C1", "C2"]
          # A Linker failure with no exact match is operational (``linker_degradations``), never an Assumption
          and [(d["constraint_id"], d["cause"], d["terms"]) for d in isolated["linker_degradations"]]
          == [("C1", "inconsistent_result", 0)] and not isolated.get("semantic_assumptions"))


def _graph(system):
    graph = system._graph.get_graph()
    return set(graph.nodes) - {"__start__", "__end__"}, {(e.source, e.target) for e in graph.edges}


def graph_checks():
    system = system_module.FullWorkflow(models={"default": None})
    nodes, edges = _graph(system)
    check("always installed, without any argument: Decomposer -> link_ontology -> select_ontology_target, no edge "
          "skipping the linker; the production runner factory",
          {("decompose", "link_ontology"), ("link_ontology", "select_ontology_target")} <= edges
          and ("decompose", "select_ontology_target") not in edges and "link_ontology" in nodes
          and system.ontology_linker_runner_factory is not None)
    check("link_ontology goes on to the Target Selector, or to finalize on a system error only; the bound is the "
          "node-execution bound + 2",
          {t for src, t in edges if src == "link_ontology"} == {"select_ontology_target", "finalize"}
          and system.recursion_limit == system_module.graph_step_bound(system.config) + 2)
    description = system.describe_execution_graph()
    agents = {a["agent_id"]: a for a in description["agents"]}
    check("the description shows ontology_linker's node and the agent edges around it",
          agents["ontology_linker"]["technical_nodes"] == ["link_ontology"]
          and agents["ontology_linker"]["actions"] == ["LINK_ONTOLOGY"]
          and {(e["source"], e["target"]) for e in description["edges"]}
          >= {("requirement_decomposer", "ontology_linker"), ("ontology_linker", "ontology_target_selector")})


LINKER_ROLES = ("ontology_mention_extractor", "ontology_linker")


def _go(run, factory=None, linker_models=None):
    if linker_models:
        run.models.update(linker_models)
    run.system = system_module.FullWorkflow(run.config, models=run.models,
                                                                run_id_factory=lambda: run.run_id,
                                                                ontology_linker_runner_factory=factory
                                                                or run.linker_factory)
    run.result, run.state = run.system.generate_with_state(run.request)
    return run


def _outcome(run):
    return json.dumps({key: run.state.get(key) for key in ("constraints", "ontology_target_selections",
                                                           "semantic_groundings", "constraint_plans",
                                                           "core_artifacts", "constraint_validations",
                                                           "constraint_execution_failures")},
                      default=str, sort_keys=True)


def run_checks():
    scripted = scenarios.Run(scenarios.CORE, scenarios.SPARQL)
    factory = Factory(FakeRunner(scripted.linker))
    run = _go(scripted, factory)
    check("a run: one result per constraint, in constraint order, no linking error",
          [r["constraint_id"] for r in run.state["ontology_linking_results"]] == ["C1", "C2"]
          and run.state["ontology_linking_errors"] == [])
    check("a run: the factory built one runner for the run's request; the runner got each constraint's text",
          len(factory.requests) == 1 and factory.requests[0].constraint == run.request.constraint
          and factory.run_ids == ["run-fixed"]
          and factory.runner.inputs == [ConstraintLinkingInput("C1", CORE_TEXT),
                                        ConstraintLinkingInput("C2", scenarios.SPARQL_TEXT)])
    order = [e["node"] for e in run.events()]
    check("a run: decompose, then link_ontology for C1 and C2, then select_ontology_target",
          order[:4] == ["decompose", "link_ontology", "link_ontology", "select_ontology_target"])

    def boom(linking_input):
        raise RuntimeError("linker backend down")

    failing = _go(scenarios.Run(scenarios.CORE), Factory(FakeRunner(boom)))
    # a runner failure no longer ends the constraint: the Linker's degraded record, with the cause recorded.
    check("a runner failure is recovered by the Linker's degraded record: no system_error, the cause recorded, the run "
          "not valid", failing.state.get("system_error") is None and not failing.result.valid
          and [r["constraint_id"] for r in failing.state["ontology_linking_results"]] == ["C1"]
          and failing.state["constraint_execution_failures"] == []
          and any("runner_failure" in str(a["basis"]) for a in failing.state.get("semantic_assumptions") or []))



class Refusing:
    """A factory that must never be called."""

    def __init__(self):
        self.calls = 0

    def __call__(self, request, run_id, models):
        self.calls += 1
        raise AssertionError("the linking runner was built on a path that does not link")


class ResumeGraph:
    """Stands in for the compiled resume graph: records the agents it is given."""

    def __init__(self):
        self.agents = None

    def invoke(self, state, config):
        self.agents = config["configurable"]["agents"]
        return {"generation_result": "resumed"}


def lazy_checks():
    refusing = Refusing()
    plain = _go(scenarios.Run(scenarios.CORE))
    system = system_module.FullWorkflow(
        models={**plain.models, **{role: scenarios.ScriptedModel() for role in LINKER_ROLES}},
        ontology_linker_runner_factory=refusing)
    agents = system._agents(plain.request, None, "run-x")
    check("lazy: building the run's agents builds no linking runner (the agent holds a lazy one)",
          "ontology_linker" in agents and refusing.calls == 0)
    resume = ResumeGraph()
    system._resume_graph = resume
    system._recoverable = lambda state, cids: True
    originals = system_module.profile_report, system_module.with_profile_report
    system_module.profile_report = lambda *args, **kwargs: {"profiles": []}
    system_module.with_profile_report = lambda validation, report: validation
    try:
        outcome = system.recover_document(plain.state, {"C1": []}, Graph(), "Text2SHACL")
    finally:
        system_module.profile_report, system_module.with_profile_report = originals
    check("recover_document: its path never links, so the runner factory is never called (0 calls)",
          outcome == ("resumed", {"generation_result": "resumed"}) and resume.agents is not None
          and "ontology_linker" in resume.agents and refusing.calls == 0)


class MentionTerms:
    """The mention model: the fixture's domain terms found in the scope text, with their real spans."""

    TERMS = (("withdrawal date", "PROPERTY"), ("start date", "PROPERTY"), ("Book", "CLASS"),
             ("author", "PROPERTY"), ("Loan", "CLASS"), ("copy", "PROPERTY"))

    def __init__(self):
        self.calls, self.replies = [], []  # replies: none scripted (the system suite's Run reads it)

    def invoke(self, messages):
        self.calls.append(messages)
        text = json.loads(messages[1]["content"][len("INPUT\n"):])["scope_text"]
        taken, mentions = [], []
        for term, kind in self.TERMS:
            start = text.find(term)
            if start >= 0 and not any(start < end and begin < start + len(term) for begin, end in taken):
                taken.append((start, start + len(term)))
                mentions.append({"text": term, "start": start, "end": start + len(term), "expected_kind": kind})
        return json.dumps({"mentions": mentions})


class ExactPicker:
    """The linker model: the first candidate with an exact signal, else no_link."""

    def __init__(self):
        self.calls, self.replies = [], []  # replies: none scripted (the system suite's Run reads it)

    def invoke(self, messages):
        self.calls.append(messages)
        content = messages[-1]["content"]
        data = json.loads(content[content.rindex("INPUT\n") + len("INPUT\n"):])
        ref = next((c["candidate_ref"] for c in data["candidates"]
                    if any(s["method"] == "exact" for s in c["retrieval_signals"])), None)
        if ref is None:
            return json.dumps({"outcome": "no_link", "candidate_ref": None, "no_link_reason": "no_suitable_candidate",
                               "rationale": "no exact candidate"})
        return json.dumps({"outcome": "linked", "candidate_ref": ref, "no_link_reason": None, "rationale": "exact"})


class RealFactory:
    """(request, run id, the run's linker models) -> the productive runner over the request's ontology."""

    def __init__(self):
        self.run_ids, self.mention, self.linker = [], MentionTerms(), ExactPicker()

    def models(self):
        return {"ontology_mention_extractor": self.mention, "ontology_linker": self.linker}

    def __call__(self, request, run_id, models):
        self.run_ids.append(run_id)
        return build_constraint_linking_runner(
            Graph().parse(data=request.ontology, format="turtle"), execution_id=run_id,
            ontology_ref={"snapshot_id": "fixture-lib", "filename": "lib.ttl", "format": "turtle"},
            mention_model=models["ontology_mention_extractor"], linker_model=models["ontology_linker"],
            retrieval=RetrievalPolicy(lexical_limit=5, lexical_min_score=0.8, semantic_limit=None,
                                      semantic_min_score=None))


def real_runner_checks():
    plain = _go(scenarios.Run(scenarios.CORE, scenarios.SPARQL))
    factory = RealFactory()
    real = _go(scenarios.Run(scenarios.CORE, scenarios.SPARQL), factory, factory.models())
    results = real.state["ontology_linking_results"]
    check("real runner in the graph: one productive runner per run, built with the run id",
          factory.run_ids == ["run-fixed"] and [r["constraint_id"] for r in results] == ["C1", "C2"])
    check("real runner in the graph: C1's mentions linked through real retrieval (Book, author)",
          [(m["text"], link["uri"]) for m, link in zip(results[0]["mentions"], results[0]["links"])]
          == [("Book", EX + "Book"), ("author", EX + "author")])
    texts = {c["constraint_id"]: c["text"] for c in real.state["constraints"]}
    check("real runner in the graph: every result valid against its constraint's text, with its evidence",
          all(validate_constraint_linking_result(r, scope_text=texts[r["constraint_id"]]) for r in results)
          and all(r["evidence"] for r in results) and len(results[1]["mentions"]) == 4)
    check("real runner in the graph: its models were called (mentions and decisions)",
          len(factory.mention.calls) == 2 and len(factory.linker.calls) == 6)
    check("real runner in the graph: the selections, groundings, plans and outcome those links decide are the "
          "scripted runner's, with the same downstream model calls",
          _outcome(real) == _outcome(plain) and not real.unused()
          and {role: n for role, n in real.calls().items() if role not in LINKER_ROLES} == plain.calls()
          and real.result.valid == plain.result.valid)


def isolation_checks():
    for module in ("text2shacl.understanding.linking.result", "text2shacl.understanding.linking.decision", "text2shacl.understanding.linking.agent",
                   "text2shacl.understanding.linking.mention_extractor"):
        code = (f"import sys, {module}; print(sorted(m for m in sys.modules if m.split('.')[0] in ('langgraph', "
                f"'langchain_core') or m.startswith('text2shacl.workflows')))")
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                              env={**os.environ, "PYTHONPATH": os.path.join(REPO, "src"),
                                   "PYTHONDONTWRITEBYTECODE": "1"})
        check(f"{module} imports neither LangGraph nor the multi-agent system (the integration depends on the core)",
              done.returncode == 0 and done.stdout.strip() == "[]")

if __name__ == "__main__":
    sys.exit(main())
