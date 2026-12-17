"""Execution budgets in a real run: every model call and every execution of the Ontology Context service is charged, once,
before it happens; a refused charge stops the action and changes nothing; usage survives re-execution and recovery
within a run, and no two runs share it. Scripted models only.

    python tests/integration/workflows/test_execution_budget_runtime.py
"""

import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

from langchain_core.messages import AIMessage  # noqa: E402
from rdflib import Graph  # noqa: E402

import tests.support.ontology_pipeline_regression_corpus as corpus  # noqa: E402
import tests.integration.workflows.test_ontology_context_consumers as T  # noqa: E402
import tests.support.workflow as scenarios  # noqa: E402
import tests.unit.understanding.test_ontology_linker_config as linker_config  # noqa: E402

from text2shacl.runtime.execution_budget import (  # noqa: E402
    BUDGET_EXHAUSTED,
    BudgetedModel,
    BudgetExhausted,
    BudgetLedger,
    BudgetLimits,
    BudgetMeter,
    ResourceLimits,
)
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.generation.critic.agent import ConstraintCriticAgent  # noqa: E402
from text2shacl.generation.corrector import CorrectorAgent  # noqa: E402
from text2shacl.generation.direct_sparql.synthesizer import DirectSparqlSynthesizerAgent  # noqa: E402
from text2shacl.runtime.tracing import TraceConfig  # noqa: E402
from text2shacl.understanding.context.consultation import ContextPort  # noqa: E402
from text2shacl.understanding.linking.agent import LinkerContextLimitError, LinkerModelOutputError  # noqa: E402
from text2shacl.understanding.grounding.grounder import ground_constraint  # noqa: E402

CHECKS = []
G, D, C, K, L = T.G, T.D, T.C, T.K, T.L
s = scenarios
AUTHOR = corpus.AUTHOR


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def raises(function, kind=Exception):
    try:
        function()
    except kind as exc:
        return exc
    return None


def limits(run_model=None, run_context=None, constraint_model=None, constraint_context=None):
    return BudgetLimits(run=ResourceLimits(model_calls=run_model, context_calls=run_context),
                        constraint=ResourceLimits(model_calls=constraint_model, context_calls=constraint_context))


def meter_of(budget=None, on_event=None, usage=None):
    return BudgetMeter(BudgetLedger(budget, usage=usage), execution_id="run-1", on_event=on_event)


def used(meter, resource="model_calls", cid="C1"):
    return meter.ledger.used(resource, "run"), meter.ledger.used(resource, "constraint", cid)


class Replying:
    """Answers its replies as they are, reply objects included."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def invoke(self, messages):
        self.calls.append(messages)
        return self.replies.pop(0)


class Failing:
    model_name = "failing"

    def __init__(self):
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        raise ConnectionError("provider down")


# --- one model call -------------------------------------------------------------------------------------------------

def model_checks():
    meter = meter_of(limits(run_model=5))
    model = Replying("one", AIMessage(content="x", usage_metadata={"input_tokens": 7, "output_tokens": 2, "total_tokens": 9}))
    wrapped = BudgetedModel(model, meter, "corrector")
    check("a model call returns what the model returns", wrapped.invoke(["m"]) == "one")
    check("and is charged: 1, in the run alone with no constraint", used(meter) == (1, 0) and len(model.calls) == 1)
    with meter.constraint("C1"):
        wrapped.invoke(["m"])
    check("inside a constraint: both scopes", used(meter) == (2, 1))
    check("outside again, the run alone: no '__document__' constraint", meter.constraint_id is None
          and set(meter.snapshot()["constraints"]) == {"C1"})
    check("a reply reporting tokens: observed", meter.ledger.tokens("C1")["input_tokens"] == 7
          and meter.ledger.tokens("C1")["total_tokens"] == 9)
    check("a reply reporting none: counted as such, nothing estimated", meter.ledger.tokens()["calls_not_reporting"] == 1
          and meter.ledger.tokens()["complete"] is False)

    failing_meter = meter_of(limits(run_model=2))
    failing = Failing()
    wrapped = BudgetedModel(failing, failing_meter, "corrector")
    failure = raises(lambda: wrapped.invoke(["m"]), ConnectionError)
    check("a call that fails raises what the model raised, and spent its unit", failure is not None
          and failing_meter.ledger.used("model_calls", "run") == 1 and failing.calls == 1)
    check("its tokens are unknown, never a measured zero", failing_meter.ledger.tokens()["calls_reporting"] == 0
          and failing_meter.ledger.tokens()["calls_not_reporting"] == 1 and failing_meter.ledger.tokens()["complete"] is False)

    zero = meter_of(limits(run_model=0))
    never = T.Script("x")
    refused = raises(lambda: BudgetedModel(never, zero, "corrector").invoke(["m"]), BudgetExhausted)
    check("run limit 0: refused before the model: no call", refused and never.calls == [] and refused.signal["scope"] == "run")
    zero_constraint = meter_of(limits(constraint_model=0))
    with zero_constraint.constraint("C1"):
        refused = raises(lambda: BudgetedModel(never, zero_constraint, "corrector").invoke(["m"]), BudgetExhausted)
    check("constraint limit 0: the same, naming the constraint", refused and never.calls == []
          and refused.signal["scope"] == "constraint" and refused.signal["constraint_id"] == "C1")
    check("a refused call observes no tokens", zero.ledger.tokens()["calls_not_reporting"] == 0)

    narrow = meter_of(limits(run_model=5, constraint_model=0))
    with narrow.constraint("C1"):
        raises(lambda: BudgetedModel(never, narrow, "corrector").invoke(["m"]), BudgetExhausted)
    check("constraint out, run left: neither charged, no call", used(narrow) == (0, 0) and never.calls == [])
    wide = meter_of(limits(run_model=0, constraint_model=5))
    with wide.constraint("C1"):
        raises(lambda: BudgetedModel(never, wide, "corrector").invoke(["m"]), BudgetExhausted)
    check("run out, constraint left: neither charged, no call", used(wide) == (0, 0) and never.calls == [])
    both = meter_of(limits(run_model=0, constraint_model=0))
    with both.constraint("C1"):
        order = raises(lambda: BudgetedModel(never, both, "corrector").invoke(["m"]), BudgetExhausted)
    check("both out: the narrower scope is reported", order.signal["scope"] == "constraint")

    restored = meter_of(limits(run_model=10), usage={"run": {"model_calls": 3, "context_calls": 0}, "constraints": {},
                                                     "tokens": {"run": BudgetLedger().snapshot()["tokens"]["run"], "constraints": {}}})
    BudgetedModel(T.Script("x"), restored, "corrector").invoke(["m"])
    check("usage restored at 3, a new call: 4, never back to zero", restored.ledger.used("model_calls", "run") == 4)
    identity = BudgetedModel(T.Script("x"), meter_of(), "corrector")
    check("an agent sees the same model name", identity.model_name == "scripted")
    check("what the model has beyond invoke still reaches it", callable(identity.record_context_call))


def retry_checks():
    meter = meter_of()
    with meter.constraint("C1"):
        model = BudgetedModel(T.Script("not json", G.grounded(G.cardinality())), meter, "semantic_grounder")
        execution = ground_constraint(G.BASIC, model=model)
    check("grounder: a malformed reply and its retry are 2 model calls", execution.outcome is not None and used(meter) == (2, 2))
    meter = meter_of()
    with meter.constraint("C1"):
        cases = BudgetedModel(T.Script("not json", C.cases()), meter, "constraint_critic")
        review = BudgetedModel(T.Script("not json", C.review()), meter, "constraint_critic")
        update = ConstraintCriticAgent(cases, review)(C.GOOD)
    check("critic: two phases, each with its retry: 4", C.only(update)["status"] == "APPROVED" and used(meter) == (4, 4))
    meter = meter_of(limits(run_model=1))
    model = T.Script("not json", G.grounded(G.cardinality()))
    execution = ground_constraint(G.BASIC, model=BudgetedModel(model, meter, "semantic_grounder"))
    check("a retry with nothing left never reaches the model, and nothing succeeds without it",
          len(model.calls) == 1 and execution.outcome is None and "budget" in execution.error["message"])


# --- one context call -----------------------------------------------------------------------------------------------

def book(messages):
    return [T.ref_of(messages, T.LIB + "Book")]


HIERARCHY = T.asking("get_hierarchy", entity_uris=book, hierarchy_kind="class", direction="up", max_depth=1)


def direct(meter, port, *replies):
    model = T.Script(*replies)
    with meter.constraint("C1"):
        update = DirectSparqlSynthesizerAgent(BudgetedModel(model, meter, "direct_sparql_synthesizer"), context_port=port)(D.BASE)
    return update["direct_sparql_synthesis_results"][0], model


def context_checks():
    good = D.generated(D.EXISTS_QUERY, D.EXISTS_IRIS)
    meter, port = meter_of(), T.port_over(D.ONTOLOGY)
    result, _ = direct(meter, port, HIERARCHY, good)
    check("a request that runs: exactly 1 context call, however many helpers it passes through",
          used(meter, "context_calls") == (1, 1) and len(port.calls) == 1 and result["status"] == "GENERATED")
    check("and the model calls are the model's: 2", used(meter) == (2, 2))

    def spending(meter, cid=None):
        # The model asks, having been offered; by then the budget has none.
        def reply(messages):
            ask = HIERARCHY(messages)
            meter.ledger.consume("context_calls", component="test", constraint_id=cid)
            return ask
        return reply

    meter, port = meter_of(limits(run_context=1, constraint_context=5)), T.port_over(D.ONTOLOGY)
    result, model = direct(meter, port, spending(meter), good)
    check("run out, constraint left, at the moment of running: the service does not run, and neither is charged",
          port.calls == [] and used(meter, "context_calls") == (1, 0))
    meter, port = meter_of(limits(run_context=5, constraint_context=1)), T.port_over(D.ONTOLOGY)
    direct(meter, port, spending(meter, "C1"), good)
    check("constraint out, run left: the same", port.calls == [] and used(meter, "context_calls") == (1, 1))

    uri = T.LIB + "Book"
    for label, reply in (("malformed", {"status": "CONTEXT_REQUEST", "request_type": "get_axioms", "purpose": "p", "parameters": ["A1"]}),
                         ("a forbidden operation", {"status": "CONTEXT_REQUEST", "request_type": "compare_entities", "purpose": "p", "parameters": {}}),
                         ("a raw URI", T.asking("describe_entities", entity_uris=[uri])),
                         ("a forged requester", lambda m: {**T.asking("describe_entities", entity_uris=book)(m), "requester": "ontology_linker"}),
                         ("an invalid ref", T.asking("describe_entities", entity_uris=["A999"]))):
        meter, port = meter_of(limits(run_context=1)), T.port_over(D.ONTOLOGY)
        result, _ = direct(meter, port, reply, good)
        check(f"{label}: rejected before the service, charges nothing", port.calls == [] and used(meter, "context_calls") == (0, 0)
              and result["status"] == "GENERATED")

    meter, port = meter_of(limits(run_context=1)), T.port_over(D.ONTOLOGY)
    result, _ = direct(meter, port, HIERARCHY, HIERARCHY)
    check("over the local limit with a budget also spent: the local limit is what is said, and it charged only the first",
          "context_limit_exceeded" in json.dumps(result, default=str) and used(meter, "context_calls") == (1, 1))
    meter, port = meter_of(limits(run_context=9)), T.port_over(D.ONTOLOGY)
    direct(meter, port, HIERARCHY, HIERARCHY)
    check("over the local limit with budget to spare: a second request is never charged nor run",
          used(meter, "context_calls") == (1, 1) and len(port.calls) == 1)

    def broken():
        raise RuntimeError("graph store closed")

    meter = meter_of(limits(run_context=1))
    result, _ = direct(meter, ContextPort(broken, execution_id="run-1", ontology_ref=T.REF), HIERARCHY, good)
    check("the service fails after the charge: the unit stays spent", used(meter, "context_calls") == (1, 1)
          and "context_failure" in json.dumps(result, default=str))

    meter, port = meter_of(), T.port_over(T.GROUNDER_ONTOLOGY)
    # A question the Grounder may ask (the hierarchy of an authorized class; its role is already known).
    model = T.Script(T.asking("get_hierarchy", entity_uris=lambda m: [T.ref_of(m, G.EX + "Book")],
                              hierarchy_kind="class"), G.grounded(G.cardinality()))
    ground_constraint(G.BASIC, model=BudgetedModel(model, meter, "semantic_grounder"), context_port=port)
    check("grounder: charged once", meter.ledger.used("context_calls", "run") == 1)
    meter = meter_of()
    with meter.constraint("C1"):
        CorrectorAgent(BudgetedModel(T.Script(HIERARCHY, T.CorrectorDriver().good()), meter, "corrector"),
                       context_port=T.port_over(K.ONTOLOGY))(T.CorrectorDriver.base)
    check("corrector: charged once", used(meter, "context_calls") == (1, 1))
    meter = meter_of()
    with meter.constraint("C1"):
        cases = BudgetedModel(T.Script(HIERARCHY, C.cases()), meter, "constraint_critic")
        review = BudgetedModel(T.Script(HIERARCHY, C.review()), meter, "constraint_critic")
        ConstraintCriticAgent(cases, review, context_port=T.port_over(C.ONTOLOGY))(C.GOOD)
    check("critic: once per phase", used(meter, "context_calls") == (2, 2))


def linker_checks():
    def spy_run(meter, runtime, *replies):
        script = L.ScriptedModel(*replies)
        model = BudgetedModel(script, meter, "ontology_linker")
        with L.ServiceSpy() as spy:
            failure = raises(lambda: L.run(model, context_runtime=runtime))
        return failure, script, spy

    for label, runtime, reply in (("the describe form", lambda: L.runtime()[0], L.describe("K1")),
                                  ("the compare form", lambda: L.runtime()[0], L.compare("K1", "K2")),
                                  ("find_properties", T.linker_runtime, T.find(domain_uris=["K1"]))):
        meter = meter_of()
        with meter.constraint("C1"):
            failure, _, _ = spy_run(meter, runtime(), reply, L.linked("K1"))
        check(f"linker, {label}: exactly 1 context call", failure is None and used(meter, "context_calls") == (1, 1)
              and used(meter) == (2, 2))
        meter = meter_of(limits(run_context=0))
        with meter.constraint("C1"):
            failure, script, spy = spy_run(meter, runtime(), L.linked("K1"))
        check(f"linker, {label}, nothing left: not offered, the service does not run, nothing charged",
              failure is None and used(meter, "context_calls") == (0, 0) and len(script.calls) == 1 and spy.requests == [])
    meter = meter_of()
    with meter.constraint("C1"):
        # An invalid context request gets ONE repair call; the repair repeats it, so it is still refused.
        failure, _, _ = spy_run(meter, T.linker_runtime(), T.find(domain_uris=["K99"]), T.find(domain_uris=["K99"]), L.linked("K1"))
    check("linker: a request refused charges nothing", isinstance(failure, LinkerModelOutputError) and used(meter, "context_calls") == (0, 0))
    meter = meter_of()
    with meter.constraint("C1"):
        failure, _, _ = spy_run(meter, L.runtime()[0], L.describe("K99"), L.describe("K99"), L.linked("K1"))
    check("linker: its old forms too", isinstance(failure, LinkerModelOutputError) and used(meter, "context_calls") == (0, 0))
    meter = meter_of(limits(run_context=9))
    with meter.constraint("C1"):
        failure, _, _ = spy_run(meter, L.runtime()[0], L.describe("K1"), L.describe("K1"))
    check("linker: a second request is its local limit, and charges only the first",
          isinstance(failure, LinkerContextLimitError) and used(meter, "context_calls") == (1, 1))


# --- whole runs -----------------------------------------------------------------------------------------------------

def go(*kits, grounder=None, budgets=None, script=(), config=None, productive=False, trace=None, seam=None, **system_options):
    run = s.Run(*kits, grounder=grounder, config=config)
    for role, reply in script:
        run.script(role, reply)
    run.linker = s.Linker(run.linker.links)
    factory = {} if productive else {"ontology_linker_runner_factory": s.builds(run.linker)}
    run.system = system_module.FullWorkflow(
        run.config, models=run.models, run_id_factory=lambda: run.run_id, budgets=budgets,
        **({"trace_config": TraceConfig(level="SUMMARY", output_dir=trace)} if trace else {}), **factory, **system_options)
    if seam is not None:
        with seam():
            run.result, run.state = run.system.generate_with_state(run.request)
    else:
        run.result, run.state = run.system.generate_with_state(run.request)
    return run


def real_calls(run):
    return sum(len(model.calls) for model in run.models.values() if hasattr(model, "calls"))


def usage(run):
    return run.state["budget_usage"]


def corpus_checks():
    total_seen = 0
    for scenario in corpus.scenarios_list():
        run = scenario.run()
        got = usage(run)
        total_seen += got["run"]["model_calls"]
        counted = real_calls(run)
        check(f"{scenario.name}: model_calls is exactly the calls the models received ({counted})",
              got["run"]["model_calls"] == counted)
        constrained = sum(item["model_calls"] for item in got["constraints"].values())
        check(f"{scenario.name}: every call but the Decomposer's belongs to a constraint",
              constrained == got["run"]["model_calls"] - len(run.models["decomposer"].calls))
        check(f"{scenario.name}: nothing asked Context, so no context call", got["run"]["context_calls"] == 0)
    check("the corpus did make model calls", total_seen > 50)


def role_checks():
    with tempfile.TemporaryDirectory() as folder:
        run = go(s.CORE, grounder=[corpus.cardinality(AUTHOR)], productive=True, trace=folder)
        trace = json.load(open(run.result.details["trace"]["path"], encoding="utf-8"))
    events = trace["budget_events"]
    consumed = [e for e in events if e["event"] == "consumed"]
    check("the productive Linker's two models, the Target Selector, the Decomposer and the Grounder are all charged",
          {e["component"] for e in consumed} == {"requirement_decomposer", "ontology_linker", "ontology_target_selector", "semantic_grounder"})
    check("the Decomposer: the run alone", all(e["scope"] == "run" and e["constraint_id"] is None for e in consumed
                                               if e["component"] == "requirement_decomposer"))
    others = [e for e in consumed if e["component"] != "requirement_decomposer"]
    check("every other: two records, constraint and run, for C1", others and all(e["constraint_id"] == "C1" for e in others)
          and {e["scope"] for e in others} == {"constraint", "run"})
    check("a consumption says all a trace needs", set(consumed[0]) == {"step_id", "event", "execution_id", "component", "constraint_id", "scope",
                                                                       "resource", "amount", "before", "after", "limit"})
    check("no prompt or reply in a budget event", "Every Book" not in json.dumps(events))
    steps = {step["step_id"] for step in trace["steps"]}
    check("each event belongs to the step that made it", all(e["step_id"] in steps for e in events))
    check("the trace's run-level count equals the state's", sum(e["scope"] == "run" for e in consumed) == usage(run)["run"]["model_calls"])
    check("usage is in the state, as plain JSON", json.loads(json.dumps(usage(run))) == usage(run))


def mechanism_checks():
    plain = go(s.CORE, grounder=[corpus.cardinality(AUTHOR)])
    check("Initial Context ran and charged no context call", plain.state["ontology_contexts"] and usage(plain)["run"]["context_calls"] == 0)
    retrieve = next(x for x in corpus.scenarios_list() if x.name == "retrieve_more_context").run()
    rounds = retrieve.state["context_rounds"]["GROUNDING"]
    check("an expansion ran and charged no context call", rounds.get("C1") == 1 and usage(retrieve)["run"]["context_calls"] == 0)
    check("the Grounder run again is one more model call", usage(retrieve)["constraints"]["C1"]["model_calls"]
          == usage(plain)["constraints"]["C1"]["model_calls"] + 1 and len(retrieve.models["grounder"].calls) == 2)
    check("usage is no pipeline record: invalidation does not touch it", "budget_usage" not in system_module._PIPELINE_RECORDS
          and "budget_usage" not in system_module._KEYED
          and "budget_usage" not in system_module._invalidated(retrieve.state, ["C1"], 0))
    check("a node run again spends more, and nothing comes back: the run's total keeps growing",
          usage(retrieve)["run"]["model_calls"] > usage(plain)["run"]["model_calls"])
    repaired = next(x for x in corpus.scenarios_list() if x.name == "corrector_repairs_synthesis").run()
    check("a recovery in the run shares its usage: the corrector's call is in the same account",
          usage(repaired)["constraints"]["C2"]["model_calls"] >= 3 and real_calls(repaired) == usage(repaired)["run"]["model_calls"])

    def asks(messages):
        return {"status": "CONTEXT_REQUEST", "request_type": "get_property_structure", "purpose": "its domain",
                "parameters": {"property_uris": [s.ref(messages, AUTHOR)], "include": ["domain"]}}

    asked = go(s.CORE, grounder=[asks, corpus.cardinality(AUTHOR)], budgets=limits(run_context=1, constraint_context=1))
    check("a request in a real run: one context call, on budget; the run ends READY",
          usage(asked)["run"]["context_calls"] == 1 and usage(asked)["constraints"]["C1"]["context_calls"] == 1 and asked.result.status == "READY")
    spent = []

    def asks_with_none_left(messages):
        ask = asks(messages)
        spent[0].ledger.consume("context_calls", component="test") if spent else None
        return ask

    original_meter = system_module.FullWorkflow._meter

    def keeping(self, run_id, recorder, usage=None):
        spent[:] = [original_meter(self, run_id, recorder, usage)]
        return spent[0]

    system_module.FullWorkflow._meter = keeping
    try:
        with tempfile.TemporaryDirectory() as folder:
            out = go(s.CORE, grounder=[asks_with_none_left, corpus.cardinality(AUTHOR)], budgets=limits(run_context=1), trace=folder)
            trace = json.load(open(out.result.details["trace"]["path"], encoding="utf-8"))
        silent = go(s.CORE, grounder=[asks_with_none_left, corpus.cardinality(AUTHOR)], budgets=limits(run_context=1))
    finally:
        system_module.FullWorkflow._meter = original_meter
    blocked = [e for e in trace["budget_events"] if e["event"] == BUDGET_EXHAUSTED]
    check("a request with none left when it runs: the Grounder decides without it, and the run goes on",
          out.result.status == "READY" and out.state["constraint_execution_failures"] == [])
    check("the attempt is traced as refused, with no consumption of the service beside it",
          len(blocked) == 1 and {k: blocked[0][k] for k in ("scope", "resource", "limit", "used", "requested", "component", "constraint_id", "execution_id")}
          == {"scope": "run", "resource": "context_calls", "limit": 1, "used": 1, "requested": 1, "component": "semantic_grounder",
              "constraint_id": "C1", "execution_id": out.run_id}
          and not any(e["event"] == "consumed" and e["resource"] == "context_calls" for e in trace["budget_events"]))
    off = go(s.CORE, grounder=[corpus.cardinality(AUTHOR)], context_consumers=False, budgets=limits(run_context=9))
    check("ontology_context off with budget to spare: nothing offered, nothing charged",
          not any(T.OFFER_MARK in T.text_of(m) for m in off.models["grounder"].calls[0]) and usage(off)["run"]["context_calls"] == 0)
    check("tracing off: the same refusal, the same usage", usage(silent) == usage(out) and silent.result.status == "READY")


def enforcement_checks():
    direct_route = next(x for x in corpus.scenarios_list() if x.name == "direct_critic_approved")
    free = direct_route.run()
    needed = usage(free)["run"]["model_calls"]
    check("the route takes several calls, unbudgeted", needed >= 4 and free.result.status == "READY")

    def budgeted(budget):
        run = s.Run(*direct_route.kits, grounder=list(direct_route.grounder))
        for role, reply in direct_route.script:
            run.script(role, reply)
        run.linker = s.Linker(run.linker.links)
        run.system = system_module.FullWorkflow(
            run.config, models=run.models, run_id_factory=lambda: run.run_id,
            ontology_linker_runner_factory=s.builds(run.linker), budgets=budget)
        run.result, run.state = run.system.generate_with_state(run.request)
        return run

    for limit in range(0, needed + 1):
        run = budgeted(limits(run_model=limit))
        calls = real_calls(run)
        check(f"run limit {limit}: {calls} real calls, never beyond it, all charged",
              calls <= limit and usage(run)["run"]["model_calls"] == calls)
        if limit < needed:
            check(f"run limit {limit}: and no valid document was made without them", not run.result.valid)
    check("with exactly what it needs, the run succeeds as without a budget", budgeted(limits(run_model=needed)).result.status == "READY")
    constrained = needed - len(free.models["decomposer"].calls)
    for limit in (0, 1, constrained):
        run = budgeted(limits(constraint_model=limit))
        check(f"constraint limit {limit}: never beyond it", usage(run)["constraints"].get("C1", {}).get("model_calls", 0) <= limit
              and usage(run)["run"]["model_calls"] == real_calls(run))
    zero = budgeted(limits(run_model=0))
    check("run limit 0: no model is ever called, and the run says so", real_calls(zero) == 0 and not zero.result.valid
          and zero.state["system_error"]["type"] == BUDGET_EXHAUSTED)


def isolation_checks():
    one = go(s.CORE, grounder=[corpus.cardinality(AUTHOR)], budgets=limits(run_model=100))
    run = s.Run(s.CORE, grounder=[corpus.cardinality(AUTHOR), corpus.cardinality(AUTHOR)])
    run.linker = s.Linker(run.linker.links)
    system = system_module.FullWorkflow(
        run.config, models=run.models, run_id_factory=lambda: run.run_id, ontology_linker_runner_factory=s.builds(run.linker))
    run.models["decomposer"].replies.append(run.models["decomposer"].replies[0])
    _, first = system.generate_with_state(run.request)
    _, second = system.generate_with_state(run.request)
    check("each run of a system (each batch item is one) has its own ledger: the second starts from zero",
          first["budget_usage"]["run"]["model_calls"] == second["budget_usage"]["run"]["model_calls"] > 0)
    check("the limits are per run: no global state", usage(one)["run"]["model_calls"] < 100)

    class Resume:
        seen = None

        def invoke(self, state, config):
            Resume.seen = config["configurable"]
            Resume.seen["agents"]["corrector"].model.invoke(["again"])
            return {"generation_result": "resumed", "budget_usage": Resume.seen["budget"].snapshot()}

    system = one.system
    system._resume_graph = Resume()
    corrector = one.models["corrector"]
    corrector.replies.append("x")
    originals = system_module.profile_report, system_module.with_profile_report
    system_module.profile_report = lambda *args, **kwargs: {"profiles": []}
    system_module.with_profile_report = lambda validation, report: validation
    # C1 is compiled Core: never corrected and never rerouted to the direct synthesizer, so nothing would
    # recover it; this check is about the ledger a recovery goes on from, so the owner is declared recoverable here.
    system._recoverable = lambda state, cids: list(cids)
    try:
        outcome = system.recover_document(one.state, {"C1": []}, Graph(), "Text2SHACL")
    finally:
        system_module.profile_report, system_module.with_profile_report = originals
        del system._recoverable
    check("recover_document goes on from the run's usage, with the run's limits: one more call, no new ledger",
          outcome is not None and outcome[1]["budget_usage"]["run"]["model_calls"] == usage(one)["run"]["model_calls"] + 1
          and Resume.seen["budget"].ledger.limits == limits(run_model=100))


def configuration_checks():
    run = s.Run(s.CORE, grounder=[corpus.cardinality(AUTHOR)])
    build = system_module.FullWorkflow.from_run_config
    for label, section, expected in (
            ("finite run only", {"run": {"model_calls": 10, "context_calls": 4}}, limits(run_model=10, run_context=4)),
            ("finite constraint only", {"constraint": {"model_calls": 3, "context_calls": 1}}, limits(constraint_model=3, constraint_context=1)),
            ("both", {"run": {"model_calls": 10, "context_calls": 4}, "constraint": {"model_calls": 3, "context_calls": 1}},
             limits(10, 4, 3, 1)),
            ("zero", {"run": {"model_calls": 0}}, limits(run_model=0)),
            ("unlimited", {"run": {"model_calls": None}}, BudgetLimits()),
            ("mixed", {"run": {"model_calls": 5, "context_calls": None}, "constraint": {"context_calls": 2}},
             limits(run_model=5, constraint_context=2))):
        system = build(linker_config.parse(None, budgets=section), models=run.models)
        check(f"{label}: accepted, and the system holds them", system.budgets == expected)
    check("no section: nothing limited", build(linker_config.parse(), models=run.models).budgets.unlimited)
    enforced = s.Run(s.CORE, grounder=[corpus.cardinality(AUTHOR)])
    system = build(linker_config.parse(None, budgets={"run": {"model_calls": 1}}), models=enforced.models,
                   run_id_factory=lambda: enforced.run_id)
    result, state = system.generate_with_state(enforced.request)
    check("from a run configuration they are enforced: only the Decomposer's call, then nothing",
          state["budget_usage"]["run"]["model_calls"] == 1 and real_calls(enforced) == 1 and not result.valid)
    default = go(s.CORE, grounder=[corpus.cardinality(AUTHOR)])
    nulls = go(s.CORE, grounder=[corpus.cardinality(AUTHOR)], budgets=BudgetLimits())
    check("no budget and an unlimited one are the same run", default.result.status == nulls.result.status == "READY"
          and usage(default) == usage(nulls) and default.result.shape == nulls.result.shape)


def main():
    model_checks()
    retry_checks()
    context_checks()
    linker_checks()
    corpus_checks()
    role_checks()
    mechanism_checks()
    enforcement_checks()
    isolation_checks()
    configuration_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
