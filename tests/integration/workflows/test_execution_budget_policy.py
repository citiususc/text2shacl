"""What exhausting a budget means, agent by agent: a model call that cannot be made stops the work that needs it, under its
own cause, with no retry and no other route; a context call that cannot be made is less evidence, and the decision goes
on without it, allowed exactly what it was. Scripted models only.

    python tests/integration/workflows/test_execution_budget_policy.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import ast
import dataclasses
import hashlib
import json
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.integration.workflows.test_execution_budget_runtime as R  # noqa: E402

from text2shacl.understanding.context import consultation as consultation_module# noqa: E402
import text2shacl.runtime.execution_budget as budget_module  # noqa: E402
import text2shacl.understanding.linking.agent as linker_module  # noqa: E402
from text2shacl.runtime.execution_budget import (  # noqa: E402
    BUDGET_EXHAUSTED,
    BudgetedModel,
    BudgetExhausted,
    BudgetLedger,
    most_restrictive,
)
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.generation.critic.agent import ConstraintCriticAgent  # noqa: E402
from text2shacl.generation.corrector import CorrectorAgent  # noqa: E402
from text2shacl.generation.direct_sparql.synthesizer import DirectSparqlSynthesizerAgent  # noqa: E402
from text2shacl.understanding.linking.node import OntologyLinkerAgent  # noqa: E402
from text2shacl.understanding.target_selection.node import (  # noqa: E402
    OntologyTargetSelectorAgent,
)
from text2shacl.understanding.context.consultation import Consultation  # noqa: E402
from text2shacl.understanding.linking.agent import LinkerContextLimitError, LinkerModelOutputError  # noqa: E402
from text2shacl.understanding.grounding.grounder import ground_constraint  # noqa: E402

T, G, D, C, K, L, s, corpus = R.T, R.G, R.D, R.C, R.K, R.L, R.s, R.corpus
limits, meter_of, used, raises, go, usage, real_calls = R.limits, R.meter_of, R.used, R.raises, R.go, R.usage, R.real_calls
CHECKS = R.CHECKS
check = R.check
AUTHOR = R.AUTHOR
UNAVAILABLE = '"status": "unavailable"'


def text(result):
    return json.dumps(result, default=str)


def wrapped(meter, component, *replies):
    script = T.Script(*replies)
    return BudgetedModel(script, meter, component), script


class Grounder:
    name, ok, ontology = "semantic_grounder", "GROUNDED", T.GROUNDER_ONTOLOGY
    term = G.EX + "Book"
    good = staticmethod(lambda: G.grounded(G.cardinality()))

    def naming(self, iri):
        return G.grounded(G.cardinality(ref=iri))

    def run(self, meter, port, *replies):
        model, script = wrapped(meter, self.name, *replies)
        with meter.constraint("C1"):
            execution = ground_constraint(G.BASIC, model=model, context_port=port)
        return (execution.outcome or {"status": "ERROR", "error": execution.error}), script, None




class Direct:
    name, ok, ontology = "direct_sparql_synthesizer", "GENERATED", D.ONTOLOGY
    term = T.LIB + "Book"
    good = staticmethod(lambda: D.generated(D.EXISTS_QUERY, D.EXISTS_IRIS))

    def naming(self, iri):
        return D.generated(T.query_naming(iri), [iri])

    def run(self, meter, port, *replies):
        model, script = wrapped(meter, self.name, *replies)
        with meter.constraint("C1"):
            update = DirectSparqlSynthesizerAgent(model, context_port=port)(D.BASE)
        results = update.get("direct_sparql_synthesis_results")
        return (results[0] if results else {"status": "ERROR"}), script, update.get("direct_sparql_synthesis_error")


class Critic:
    name, ok, ontology = "constraint_critic", "APPROVED", C.ONTOLOGY
    term = T.LIB + "Book"
    good = staticmethod(lambda: C.cases())

    def naming(self, iri):
        return json.loads(json.dumps(C.cases()).replace(T.LIB + "age", iri))

    def run(self, meter, port, *replies):
        model, script = wrapped(meter, self.name, *replies)
        review, self.review_script = wrapped(meter, self.name, C.review())
        with meter.constraint("C1"):
            update = ConstraintCriticAgent(model, review, context_port=port)(C.GOOD)
        results = update.get("constraint_critiques")
        return (results[0] if results else {"status": "ERROR"}), script, update.get("constraint_critic_error")


class Corrector:
    name, ok, ontology = "corrector", "CORRECTED", K.ONTOLOGY
    term = T.LIB + "Book"
    helper = T.CorrectorDriver()
    good = staticmethod(lambda: Corrector.helper.good())

    def naming(self, iri):
        return self.helper.naming(iri)

    def run(self, meter, port, *replies):
        model, script = wrapped(meter, self.name, *replies)
        with meter.constraint("C1"):
            update = CorrectorAgent(model, context_port=port)(self.helper.base)
        results = update.get("constraint_corrections")
        return (results[0] if results else {"status": "ERROR"}), script, update.get("constraint_correction_error")


DRIVERS = (Grounder(), Direct(), Critic(), Corrector())


def request_with_drain(meter, driver, scope="run"):
    """The model asks, having been offered; by then the budget has none: the request is refused when it is about to run."""
    def reply(messages):
        ask = T.asking("get_hierarchy", entity_uris=lambda m: [T.ref_of(m, driver.term)], hierarchy_kind="class",
                       direction="up", max_depth=1)(messages)
        ledger = meter.ledger
        left = ledger.remaining("context_calls", scope, "C1")
        if left:
            ledger.consume("context_calls", component="test", constraint_id="C1" if scope == "constraint" else None, amount=left)
        return ask
    return reply


def model_checks():
    for driver in DRIVERS:
        n = driver.name
        meter = meter_of(limits(run_model=0))
        result, script, error = driver.run(meter, T.port_over(driver.ontology), driver.good())
        cause = (error or result.get("error") or {}).get("type")
        check(f"{n}: no model call left: no call, and the cause is the budget's, not a backend's",
              script.calls == [] and cause == BUDGET_EXHAUSTED and "backend" not in text(result))
        check(f"{n}: nothing is made up: no outcome", result["status"] == "ERROR")
        events = []
        meter = meter_of(limits(run_model=0), on_event=events.append)
        driver.run(meter, T.port_over(driver.ontology), driver.good())
        check(f"{n}: refused once: asking again cannot help, so it does not",
              len([e for e in events if e["event"] == BUDGET_EXHAUSTED]) == 1)
        meter = meter_of(limits(run_model=1))
        result, script, error = driver.run(meter, T.port_over(driver.ontology), "not json", driver.good())
        cause = (error or result.get("error") or {}).get("type")
        check(f"{n}: a retry the budget refuses: one call only, and the budget's cause, not the malformed reply's",
              len(script.calls) == 1 and cause == BUDGET_EXHAUSTED and meter.ledger.used("model_calls", "run") == 1)
        meter = meter_of(limits(constraint_model=0))
        result, script, error = driver.run(meter, T.port_over(driver.ontology), driver.good())
        check(f"{n}: the constraint's budget: the same", script.calls == []
              and (error or result.get("error") or {}).get("type") == BUDGET_EXHAUSTED)

    no_target = scenario("no_target_no_inferred_focus")
    free = go(*no_target.kits, grounder=[], productive=True)
    needed = usage(free)["run"]["model_calls"]
    kept = go(*no_target.kits, grounder=[], productive=True, budgets=limits(run_model=needed))
    # no target is no outcome any more: the Selector's table needs no model, nor does R4. HITL_DRAFT_FALLBACK
    # R4 domain (tests/integration/workflows/test_fallback_admission.py B): "at least 18" is a number R4 cannot represent, so it abstains
    # and the constraint stays FAILED, the refusal recorded — never a weaker Shape to review.
    drafts = kept.state.get("hitl_drafts") or []
    check("no class term needs no model to go on: with none left, R4 still answers with no call: it abstains on "
          "'at least 18', a number outside its domain (FAILED, unsupported_fallback_semantics), nothing overspent",
          needed >= 2 and kept.result.status == "FAILED" and not kept.result.shape
          and [(d["status"], d["reason_code"]) for d in drafts] == [("FAILED", "unsupported_fallback_semantics")]
          and bool(drafts[0]["trace"].get("r4_admission_failures"))
          and usage(kept)["run"]["model_calls"] <= needed),
    budget = BudgetExhausted({"code": BUDGET_EXHAUSTED, "execution_id": "r", "component": "x", "constraint_id": "C1",
                              "scope": "run", "resource": "model_calls", "limit": 1, "used": 1, "requested": 1})

    def refusing(_):
        raise budget

    linked = OntologyLinkerAgent(refusing)({"constraints": [{"constraint_id": "C1", "text": "Every Book.", "source_requirement": "x",
                                                             "logical_operator": None}]})
    check("Linker: its own cause, never runner_failure, and no link and no no_link",
          linked["ontology_linking_errors"][0]["type"] == BUDGET_EXHAUSTED and linked["ontology_linking_results"] == [])
    selected = OntologyTargetSelectorAgent(refusing)({"constraints": [{"constraint_id": "C1", "text": "x"}],
                                                      "ontology_linking_results": [{"constraint_id": "C1"}],
                                                      "ontology_linking_errors": []})
    check("Target Selector: its own cause, and no target and no none_reason",
          selected["ontology_target_selection_errors"][0]["type"] == BUDGET_EXHAUSTED and selected["ontology_target_selections"] == [])


def degradation_checks():
    for driver in DRIVERS:
        n = driver.name
        meter, port = meter_of(limits(run_context=1)), T.port_over(driver.ontology)
        result, script, _ = driver.run(meter, port, request_with_drain(meter, driver), driver.good())
        check(f"{n}: a request refused: the service does not run", port.calls == [])
        check(f"{n}: the model is told it is unavailable, and why", len(script.calls) == 2 and UNAVAILABLE in T.text_of(script.calls[1][-1])
              and BUDGET_EXHAUSTED in T.text_of(script.calls[1][-1]))
        check(f"{n}: and decides: the same decision as ever", result["status"] == driver.ok)
        again = request_with_drain(meter_of(), driver)
        meter, port = meter_of(limits(run_context=1)), T.port_over(driver.ontology)
        # the Grounder gets one final attempt without context instead of losing the constraint.
        if n == "semantic_grounder":
            result, script, _ = driver.run(meter, port, request_with_drain(meter, driver), again, driver.good())
            check(f"{n}: a second request after it is no second chance at the service: a final attempt without it decides",
                  port.calls == [] and len(script.calls) == 3 and result["status"] == driver.ok)
        else:
            result, script, _ = driver.run(meter, port, request_with_drain(meter, driver), again)
            check(f"{n}: a second request after it is no second chance: the local limit, no service, no third call",
                  port.calls == [] and len(script.calls) == 2 and "context_limit_exceeded" in text(result) + text(_))
        meter, port = meter_of(limits(constraint_context=1)), T.port_over(driver.ontology)
        result, script, _ = driver.run(meter, port, request_with_drain(meter, driver, "constraint"), driver.good())
        check(f"{n}: the constraint's budget: the same", port.calls == [] and result["status"] == driver.ok)
        meter, port = meter_of(limits(run_context=1, run_model=1)), T.port_over(driver.ontology)
        result, script, error = driver.run(meter, port, request_with_drain(meter, driver), driver.good())
        check(f"{n}: and no model call left for the final decision: the model budget's stop",
              len(script.calls) == 1 and (error or result.get("error") or {}).get("type") == BUDGET_EXHAUSTED)
    for driver in (Direct(), Corrector()):
        meter, port = meter_of(limits(run_context=1)), T.port_over(driver.ontology)
        bad = driver.naming(T.DISCOVERED)
        result, _, _ = driver.run(meter, port, request_with_drain(meter, driver), bad, bad)
        check(f"{driver.name}: no context does not widen what it may name: refused as ever",
              result["status"] != driver.ok and "unauthorized_iri" in text(result))
    driver = Grounder()
    meter, port = meter_of(limits(run_context=1)), T.port_over(driver.ontology)
    result, _, _ = driver.run(meter, port, request_with_drain(meter, driver), driver.naming("X1"), driver.naming(G.EX + "Person"))
    check("semantic_grounder: no context is no permission: an X<n> or a URI in the condition is refused",
          result["status"] == "ERROR" and result["error"]["type"] in ("invalid_reference", "unauthorized_term"))
    evidence = G.grounding_evidence({"entities": [G.entity(G.EX + "Person", "ObjectProperty")], "facts": []})
    meter, port = meter_of(limits(run_context=1)), T.port_over(driver.ontology)
    bad = driver.naming("X1")
    script = T.Script(request_with_drain(meter, driver), bad, bad)
    execution = ground_constraint(G.BASIC, model=BudgetedModel(script, meter, driver.name), evidence=evidence, context_port=port)
    check("semantic_grounder: its real X1, an evidence entity, stays out of the condition when Context is refused",
          T.offer_of(script.calls[0])["refs"]["X1"] == G.EX + "Person" and execution.outcome is None
          and execution.error["type"] in ("invalid_reference", "unauthorized_term") and len(script.calls) == 3)
    critic = Critic()
    meter, port = meter_of(limits(run_context=1)), T.port_over(critic.ontology)
    critic.run(meter, port, request_with_drain(meter, critic), C.cases())
    check("critic: the review after a refused request is not offered Context either",
          not any(T.OFFER_MARK in T.text_of(m) for m in critic.review_script.calls[0]))


def offer_checks():
    for driver in DRIVERS:
        n = driver.name
        events = []
        meter = meter_of(limits(run_context=0), on_event=events.append)
        port = T.port_over(driver.ontology)
        result, script, _ = driver.run(meter, port, driver.good())
        check(f"{n}: nothing left before deciding: nothing offered, and it decides in one call",
              T.offer_of(script.calls[0]) is None and result["status"] == driver.ok and len(script.calls) == 1)
        check(f"{n}: no attempt, so no exhaustion: it says the offer was withheld",
              not [e for e in events if e["event"] == BUDGET_EXHAUSTED and e["resource"] == "context_calls"]
              and [e["event"] for e in events if e.get("resource") == "context_calls"][:1] == ["context_offer_withheld"])
        meter = meter_of(limits(constraint_context=0))
        _, script, _ = driver.run(meter, T.port_over(driver.ontology), driver.good())
        check(f"{n}: the constraint's budget withholds it too", T.offer_of(script.calls[0]) is None)
        meter = meter_of(limits(run_context=5))
        _, script, _ = driver.run(meter, T.port_over(driver.ontology), driver.good())
        check(f"{n}: with some left it is offered", T.offer_of(script.calls[0]) is not None)
    meter = meter_of(limits(constraint_context=1))
    meter.ledger.consume("context_calls", component="x", constraint_id="C1")
    check("a constraint out: withheld in it, and not in another", meter_available(meter, "C1") is False and meter_available(meter, "C2") is True)
    meter = meter_of(limits(run_context=1))
    meter.ledger.consume("context_calls", component="x", constraint_id="C1")
    check("the run out: withheld in every constraint", meter_available(meter, "C1") is False and meter_available(meter, "C2") is False)


def meter_available(meter, cid):
    model = BudgetedModel(T.Script(), meter, "corrector")
    return bool(Consultation(T.port_over(C.ONTOLOGY), "corrector", cid, {"A1": T.LIB + "Book"}, budget=model).forms)


def request_budget_checks():
    def budget_of(meter, maximum=None):
        model = BudgetedModel(T.Script(), meter, "corrector")
        consultation = Consultation(T.port_over(C.ONTOLOGY), "corrector", "C1", {"A1": T.LIB + "Book"}, budget=model)
        call = consultation.read_request({"status": "CONTEXT_REQUEST", "request_type": "get_axioms", "purpose": "p",
                                           "parameters": {"entity_uris": ["A1"]}})
        original = consultation_module.MAX_CONTEXT_REQUESTS
        if maximum is not None:
            consultation_module.MAX_CONTEXT_REQUESTS = maximum
        try:
            return consultation.effective(call)["budget"]
        finally:
            consultation_module.MAX_CONTEXT_REQUESTS = original

    check("remaining_calls: nothing can follow the decision's one request, whatever the budget", budget_of(meter_of(limits(run_context=9)))["remaining_calls"] == 0)
    check("with a local limit of 3 and no budget: its 2", budget_of(meter_of(), 3)["remaining_calls"] == 2)
    check("with a local limit of 3 and 1 in the run: 1, never more than can run", budget_of(meter_of(limits(run_context=1)), 3)["remaining_calls"] == 1)
    check("with a local limit of 3 and 1 in the constraint: 1", budget_of(meter_of(limits(constraint_context=1)), 3)["remaining_calls"] == 1)


# --- the Linker ------------------------------------------------------------------------------------------------------

def linker_run(meter, runtime, *replies):
    script = L.ScriptedModel(*replies)
    model = BudgetedModel(script, meter, "ontology_linker")
    with meter.constraint("C1"), L.ServiceSpy() as spy:
        outcome = {}
        try:
            outcome["selection"] = L.run(model, context_runtime=runtime)
        except Exception as exc:
            outcome["failure"] = exc
    return outcome, script, spy


def linker_checks():
    for label, runtime, request in (("describe", lambda: L.runtime()[0], L.describe("K1")), ("compare", lambda: L.runtime()[0], L.compare("K1", "K2")),
                                    ("find_properties", T.linker_runtime, T.find(domain_uris=["K1"]))):
        meter = meter_of(limits(run_context=1))
        script = L.ScriptedModel(request, L.linked("K1"))
        model = BudgetedModel(script, meter, "ontology_linker")
        first = script.invoke

        def invoke(messages, first=first, meter=meter):
            reply = first(messages)
            if meter.ledger.remaining("context_calls", "run"):
                meter.ledger.consume("context_calls", component="test")
            return reply

        script.invoke = invoke
        with meter.constraint("C1"), L.ServiceSpy() as spy:
            selection = L.run(model, context_runtime=runtime())
        final = json.loads(script.calls[1][1]["content"].split("INPUT\n", 1)[1])["context"]
        check(f"linker, {label}: a request refused: no service, told so, and it decides over its candidates",
              spy.requests == [] and final["response"]["status"] == "unavailable" and final["response"]["reason"] == BUDGET_EXHAUSTED
              and selection.link["uri"] == L.COMBINED.candidate_set["candidates"][0]["uri"] and len(script.calls) == 2)
    meter = meter_of(limits(run_context=1))
    script = L.ScriptedModel(L.describe("K1"), L.describe("K1"))
    first = script.invoke

    def invoke(messages):
        reply = first(messages)
        if meter.ledger.remaining("context_calls", "run"):
            meter.ledger.consume("context_calls", component="test")
        return reply

    script.invoke = invoke
    with meter.constraint("C1"), L.ServiceSpy() as spy:
        failure = raises(lambda: L.run(BudgetedModel(script, meter, "ontology_linker"), context_runtime=L.runtime()[0]))
    check("linker: no second request after it: its limit, no service", isinstance(failure, LinkerContextLimitError) and spy.requests == [])
    outcome, script, spy = linker_run(meter_of(limits(run_context=0)), L.runtime()[0], L.linked("K1"))
    check("linker: nothing left before deciding: not offered, one call, as without context",
          outcome["selection"].link["uri"] == L.COMBINED.candidate_set["candidates"][0]["uri"] and len(script.calls) == 1
          and "CONTEXT OPERATIONS" not in script.calls[0][1]["content"] and spy.requests == [])
    outcome, script, _ = linker_run(meter_of(limits(run_model=0)), L.runtime()[0], L.linked("K1"))
    check("linker: no model call: BudgetExhausted reaches its boundary: no no_link", isinstance(outcome["failure"], BudgetExhausted) and script.calls == [])
    outcome, script, _ = linker_run(meter_of(limits(run_context=1, run_model=1)), L.runtime()[0], L.describe("K1"), L.linked("K1"))
    check("linker: context runs and the final call does not fit: BudgetExhausted, never no_link",
          isinstance(outcome["failure"], BudgetExhausted) and len(script.calls) == 1)
    meter = meter_of(limits(run_context=1))
    script = L.ScriptedModel(T.find(domain_uris=["K1"]), {"outcome": "linked", "candidate_ref": "http://example.org/creator",
                                                          "no_link_reason": None, "rationale": "x"})
    first_find = script.invoke

    def invoke_find(messages):
        reply = first_find(messages)
        if meter.ledger.remaining("context_calls", "run"):
            meter.ledger.consume("context_calls", component="test")
        return reply

    script.invoke = invoke_find
    with meter.constraint("C1"):
        failure = raises(lambda: L.run(BudgetedModel(script, meter, "ontology_linker"), context_runtime=T.linker_runtime()))
    check("linker: no context does not widen its choice: only a candidate ref", isinstance(failure, LinkerModelOutputError))


# --- whole runs ------------------------------------------------------------------------------------------------------

def scenario(name):
    return next(x for x in corpus.scenarios_list() if x.name == name)


def budgeted(name, budget, trace=None, **options):
    x = scenario(name)
    run = s.Run(*x.kits, grounder=list(x.grounder), config=x.config, ontology=x.ontology)
    for role, reply in x.script:
        run.script(role, reply)
    if x.target is not None or x.values:
        run.request = dataclasses.replace(run.request, target=x.target, supplementary_values=tuple(x.values))
    run.linker = s.Linker(run.linker.links)
    trace_options = {"trace_config": R.TraceConfig(level="SUMMARY", output_dir=trace)} if trace else {}
    run.system = system_module.FullWorkflow(
        run.config, models=run.models, run_id_factory=lambda: run.run_id,
        ontology_linker_runner_factory=s.builds(run.linker), budgets=budget, **trace_options, **options)
    with x.seam():
        run.result, run.state = run.system.generate_with_state(run.request)
    return run


def failures(run):
    return [(f["constraint_id"], f["stage"], f["error_type"], f["reason_code"]) for f in run.state["constraint_execution_failures"]]


def calls(run, role):
    return len(run.models[role].calls)


def run_checks():
    zero = budgeted("core_textual", limits(run_model=0))
    check("Decomposer with no call: the run ends on the budget's cause, not a backend's",
          zero.state["system_error"]["type"] == BUDGET_EXHAUSTED and "backend" not in text(zero.state["system_error"])
          and "model_calls" in zero.state["system_error"]["message"] and real_calls(zero) == 0 and not zero.result.valid)

    one = budgeted("two_constraints_core_direct", limits(run_model=1))
    stops = failures(one)
    check("run budget out after the Decomposer: every constraint stops on it, no model called",
          real_calls(one) == 1 == usage(one)["run"]["model_calls"] and {f[2] for f in stops} == {BUDGET_EXHAUSTED} and len(stops) == 2)
    check("under the stage it reached, and never as a linker, selector or backend failure",
          all("budget_exhausted" in f[3] for f in stops) and not any("backend" in f[3] or "runner_failure" in f[3] for f in stops))
    with tempfile.TemporaryDirectory() as folder:
        traced = budgeted("two_constraints_core_direct", limits(run_model=1), trace=folder)
        trace = json.load(open(traced.result.details["trace"]["path"], encoding="utf-8"))
    refused = [e for e in trace["budget_events"] if e["event"] == BUDGET_EXHAUSTED]
    # a Linker failure no longer ends a constraint, so each constraint may meet the refusal once, never twice.
    check("a short circuit: no refused attempt repeated once it is known",
          len(refused) <= 2 and len({e["constraint_id"] for e in refused}) == len(refused))
    steps = [step for step in trace["steps"] if step.get("error") and step["error"]["type"] == BUDGET_EXHAUSTED]
    check("each stop's step says it: its agent, its cause, the resource and scope, and what came of it",
          # (the Target Selector's messages may hold a URI: only their type is traced)
          steps and all(step["outcome"] == "operational_failure" and step["agent_id"] and (
              step["agent_id"] == "ontology_target_selector"
              or ("model_calls" in step["error"]["message"] and "run budget" in step["error"]["message"])) for step in steps))

    free = scenario("two_constraints_core_direct").run()
    check("(the constraints take these calls unbudgeted)", usage(free)["constraints"]["C1"]["model_calls"] >= 1 and usage(free)["constraints"]["C2"]["model_calls"] > 2)
    core_calls = usage(free)["constraints"]["C1"]["model_calls"]
    per_constraint = budgeted("two_constraints_core_direct", limits(constraint_model=core_calls))
    stops = failures(per_constraint)
    check("constraint budget: only the constraint that needs more stops", [f[0] for f in stops] == ["C2"] and stops[0][2] == BUDGET_EXHAUSTED)
    check("the other one finished its work", usage(per_constraint)["constraints"]["C1"]["model_calls"] == core_calls
          and [v["constraint_id"] for v in per_constraint.state["constraint_validations"] if v["constraint_id"] == "C1"])
    check("no call beyond its budget, in any constraint", all(
        item["model_calls"] <= core_calls for item in usage(per_constraint)["constraints"].values())
        and usage(per_constraint)["run"]["model_calls"] == real_calls(per_constraint))
    check("nothing routes around it: no direct, critic or corrector call for it",
          calls(per_constraint, "critic_cases") + calls(per_constraint, "critic_review") + calls(per_constraint, "corrector") == 0)


def futile_checks():
    route = "route_failure_stays_structured"
    free = scenario(route).run()
    # The route keeps failing on its own route — its corrections, never a direct synthesis of the GROUNDED meaning.
    check("(a failed structured route invokes neither Corrector nor Direct synthesizer)",
          calls(free, "direct_synthesizer") == 0 and calls(free, "corrector") == 0)
    # The normal path's calls. C2's last artifact is not approved: keeps that GROUNDED meaning on its structured
    # route, so the free run asks no HITL draft (a budget stop, below, still may: an infrastructure stop).
    drafts = calls(free, system_module.HITL_DRAFT_ROLE)
    spent = usage(free)["constraints"]["C2"]["model_calls"]
    check("(C2's unapproved artifact is withheld and final on its route: the free run asks no draft)", drafts == 0)
    for limit in range(1, spent):
        run = budgeted(route, limits(constraint_model=limit))
        got = usage(run)["constraints"]["C2"]["model_calls"]
        check(f"constraint limit {limit}: never beyond it, and the run's calls are what the models got",
              got <= limit and usage(run)["run"]["model_calls"] == real_calls(run))
        stops = [f for f in failures(run) if f[0] == "C2"]
        check(f"constraint limit {limit}: stopped on the budget", stops and stops[0][2] == BUDGET_EXHAUSTED)
    exact = budgeted(route, limits(constraint_model=spent))
    check("a limit of exactly the normal path's calls: no stop on the budget, and the draft does not even try",
          not [f for f in failures(exact) if f[0] == "C2"] and calls(exact, system_module.HITL_DRAFT_ROLE) == 0)
    low = budgeted(route, limits(constraint_model=2))
    check("stopped early: no second route, corrector, critic or draft model",
          calls(low, "direct_synthesizer") == 0 and calls(low, "corrector") == 0 and calls(low, "critic_cases") == 0
          and calls(low, system_module.HITL_DRAFT_ROLE) == 0)
    with tempfile.TemporaryDirectory() as folder:
        traced = budgeted(route, limits(constraint_model=2), trace=folder)
        events = json.load(open(traced.result.details["trace"]["path"], encoding="utf-8"))["budget_events"]
    check("the draft does not even try: no refused attempt of its model",
          not [e for e in events if e["event"] == BUDGET_EXHAUSTED and e["component"] == "hitl_draft_fallback"])
    # Compiled failures never use a draft; test the draft's budget refusal on the CURRENT Direct route.
    direct_route = "corrector_repairs_synthesis"
    direct_free = scenario(direct_route).run()
    direct_spent = usage(direct_free)["constraints"]["C2"]["model_calls"]
    direct_low = budgeted(direct_route, limits(constraint_model=direct_spent - 1))
    drafts = {d["constraint_id"]: d for d in direct_low.state.get("hitl_drafts") or []}
    check("a current Direct draft fallback records the exhausted budget without attempting its model",
          drafts.get("C2", {}).get("trace", {}).get("r3_outcome") == BUDGET_EXHAUSTED
          and drafts["C2"]["trace"]["attempt_count"] == 0
          and calls(direct_low, system_module.HITL_DRAFT_ROLE) == 0)
    out = budgeted(route, limits(run_model=3))
    check("run budget out: no draft model either", calls(out, system_module.HITL_DRAFT_ROLE) == 0
          and usage(out)["run"]["model_calls"] == real_calls(out) <= 3)


def context_mechanism_checks():
    asks = lambda messages: {"status": "CONTEXT_REQUEST", "request_type": "get_property_structure", "purpose": "its domain",  # noqa: E731
                             "parameters": {"property_uris": [s.ref(messages, AUTHOR)], "include": ["domain"]}}
    plain = go(s.CORE, grounder=[corpus.cardinality(AUTHOR)], budgets=limits(run_context=0))
    check("run context budget 0: Initial Context still runs, the run ends as it would", plain.state["ontology_contexts"] and plain.result.status == "READY")
    check("and nothing was offered", T.offer_of(plain.models["grounder"].calls[0]) is None)
    rounds = budgeted("retrieve_more_context", limits(run_context=0))
    check("run context budget 0: an expansion still runs, and is no context call", rounds.state["context_rounds"]["GROUNDING"].get("C1") == 1
          and rounds.result.status == "READY" and usage(rounds)["run"]["context_calls"] == 0)
    needed = usage(scenario("retrieve_more_context").run())["run"]["model_calls"]
    stopped = budgeted("retrieve_more_context", limits(run_model=needed - 1))
    check("no model call for the Grounder's re-run after an expansion: the budget's stop, not a backend's",
          [f[2] for f in failures(stopped)] == [BUDGET_EXHAUSTED] and failures(stopped)[0][1] == "GROUNDING"
          and stopped.state["context_rounds"]["GROUNDING"].get("C1") == 1)
    off = go(s.CORE, grounder=[corpus.cardinality(AUTHOR)], context_consumers=False, budgets=limits(run_context=0))
    with tempfile.TemporaryDirectory() as folder:
        disabled = go(s.CORE, grounder=[corpus.cardinality(AUTHOR)], context_consumers=False, budgets=limits(run_context=0), trace=folder)
        trace_off = json.load(open(disabled.result.details["trace"]["path"], encoding="utf-8"))
        withheld = go(s.CORE, grounder=[corpus.cardinality(AUTHOR)], budgets=limits(run_context=0), trace=folder)
        trace_on = json.load(open(withheld.result.details["trace"]["path"], encoding="utf-8"))
    check("disabled and exhausted are told apart: only exhausted says the budget withheld it",
          off.result.status == "READY" and not [e for e in trace_off["budget_events"] if e["event"] == "context_offer_withheld"]
          and [e["component"] for e in trace_on["budget_events"] if e["event"] == "context_offer_withheld"] == ["semantic_grounder"])
    check("neither is an exhaustion: nothing was attempted", not [e for e in trace_on["budget_events"] if e["event"] == BUDGET_EXHAUSTED])
    degraded = go(s.CORE, grounder=[corpus.cardinality(AUTHOR)], budgets=limits(run_context=0))
    check("no ConstraintExecutionFailure for a context budget: the constraint went on", degraded.state["constraint_execution_failures"] == [])
    asked = go(s.CORE, grounder=[asks, corpus.cardinality(AUTHOR)], budgets=limits(run_context=5))
    check("with some left a request runs and the run is READY", usage(asked)["run"]["context_calls"] == 1 and asked.result.status == "READY")


def state_checks():
    run = budgeted("core_textual", limits(run_model=1))
    state = run.state["budget_usage"]
    check("call 1 consumed, call 2 refused, out through the failure path: the state keeps 1",
          state["run"]["model_calls"] == 1 and calls(run, "decomposer") == 1)
    restored = BudgetLedger(limits(run_model=1), usage=json.loads(json.dumps(state)))
    check("restored from that state it shows 1, and nothing left", restored.used("model_calls", "run") == 1 and not restored.can_consume("model_calls"))

    original = consultation_module.execute_context_request

    def broken(*args, **kwargs):
        raise RuntimeError("store closed")

    asks = lambda messages: {"status": "CONTEXT_REQUEST", "request_type": "get_property_structure", "purpose": "x",  # noqa: E731
                             "parameters": {"property_uris": [s.ref(messages, AUTHOR)], "include": ["domain"]}}
    consultation_module.execute_context_request = broken
    try:
        failed = go(s.CORE, grounder=[asks], budgets=limits(run_context=1))
    finally:
        consultation_module.execute_context_request = original
    check("the service raises after the charge: the state keeps it, serializable, with no refund",
          failed.state["budget_usage"]["run"]["context_calls"] == 1
          and json.loads(json.dumps(failed.state["budget_usage"]))["constraints"]["C1"]["context_calls"] == 1)
    check("and its cause is the service's, not the budget's", BUDGET_EXHAUSTED not in text(failed.state.get("system_error")))

    keeping = system_module._keeping_budget_usage
    meter = meter_of(limits(run_model=1))
    config = {"configurable": {"budget": meter}}

    def consumes_then_fails(state, config):
        BudgetedModel(T.Script("x"), meter, "corrector").invoke(["m"])
        raise ValueError("unrelated")

    failure = raises(lambda: keeping(consumes_then_fails)({}, config), ValueError)
    check("a node leaving by an exception: what was consumed leaves with it, as plain JSON",
          failure.budget_usage["run"]["model_calls"] == 1 and json.loads(json.dumps(failure.budget_usage)) == failure.budget_usage)

    def stops(state, config):
        return {"constraint_execution_failures": [{"constraint_id": "C1"}]}

    check("a node ending on a failure path says the usage too",
          keeping(stops)({}, config)["budget_usage"]["run"]["model_calls"] == 1)

    def refused_inside(state, config):
        BudgetedModel(T.Script("x"), meter, "corrector").invoke(["m"])

    update = keeping(refused_inside)({}, config)
    check("a refusal no agent handled: the run stops on the budget's cause, the usage in the update",
          update["system_error"]["type"] == BUDGET_EXHAUSTED and update["budget_usage"]["run"]["model_calls"] == 1)

    class Resume:
        seen = None

        def invoke(self, state, config):
            Resume.seen = config["configurable"]["budget"]
            return {"generation_result": "resumed", "budget_usage": Resume.seen.snapshot()}

    stopped = budgeted("core_textual", limits(run_model=5))
    usage_before = stopped.state["budget_usage"]
    stopped.system._resume_graph = Resume()
    originals = system_module.profile_report, system_module.with_profile_report
    system_module.profile_report = lambda *args, **kwargs: {"profiles": []}
    system_module.with_profile_report = lambda validation, report: validation
    # C1 is compiled Core: never corrected and never rerouted to the direct synthesizer, so nothing would
    # recover it; this check is about the ledger a recovery goes on from, so the owner is declared recoverable here.
    stopped.system._recoverable = lambda state, cids: list(cids)
    try:
        stopped.system.recover_document(stopped.state, {"C1": []}, R.Graph(), "Text2SHACL")
    finally:
        system_module.profile_report, system_module.with_profile_report = originals
        del stopped.system._recoverable
    check("recovery goes on from the state's usage, the real one, not a lower one",
          Resume.seen.snapshot() == usage_before and usage_before["run"]["model_calls"] > 0)


# --- closing the point: what is checked in the code itself, and what holds however a run goes --------------------------

SRC = os.path.join(str(TEST_ROOT), "src", "text2shacl")
# ontology-linker-prompt/10: /8 (candidate_search rule; /6 was, sha256 9c5d76e2...) with only the predecessor name changed to
# Text2SHACL (pre-closure; verified: the old text with that substitution is the new text).
LINKER_PROMPT_SHA256 = "fae725c4385fde2132230aabc235a88b2e1ffd6e6baabcc02ff3212c69bfad77"


def sources():
    for root, _, files in os.walk(SRC):
        for name in files:
            if name.endswith(".py"):
                path = os.path.join(root, name)
                yield os.path.relpath(path, SRC), ast.parse(open(path, encoding="utf-8").read())


def audit_checks():
    invokes, services, translated = set(), set(), []
    for path, tree in sources():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "invoke":
                invokes.add((path, ast.unparse(node.func)))
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "execute_context_request":
                services.add(path)
            if isinstance(node, ast.ExceptHandler) and node.type is not None and "BudgetExhausted" in ast.unparse(node.type):
                body = " ".join(ast.unparse(item) for item in node.body)
                if "backend" in body or "runner_failure" in body:
                    translated.append(path)
    agents = "inference/agent_io.py"
    check("every model call of a run is one of these, on the model the run handed over",
          {path for path, call in invokes if call == "model.invoke"} == {
              "understanding/target_selection/selector.py", "understanding/grounding/grounder.py", "understanding/linking/agent.py",
              "understanding/linking/decision.py",  # best_effort_link's one choice among K<n>, on the run's budgeted model
              "understanding/linking/mention_extractor.py", agents})
    check("no other call of a model: the wrappers' and the graph's only", {call for path, call in invokes} == {
        "model.invoke", "self._model.invoke", "self.invoke", "self._graph.invoke", "self._resume_graph.invoke",
        "self._interaction_graph[entry].invoke"}
        and {path for path, call in invokes if call == "self._model.invoke"}
        # the few_shot workflow's DemonstratingModel wraps the recorded, budgeted model: every call still charged
        == {"runtime/execution_budget.py", "runtime/tracing/recorder.py", "inference/demonstrations.py"})
    graphs = {call: {path for path, found in invokes if found == call} for call in
              ("self._graph.invoke", "self._resume_graph.invoke", "self._interaction_graph[entry].invoke")}
    check("and a graph is invoked by the orchestrator alone", set().union(*graphs.values())
          == {"workflows/full/workflow.py"})
    used = [path for path, tree in sources() if path.startswith("workflows") and "target_resolution" in ast.unparse(tree)]
    check("resolve_template's model call is outside any run: no run reaches it, and no budget of a run covers it", used == [])
    check("the service runs from two places only, and each charges first", services == {"understanding/context/consultation.py", "understanding/linking/agent.py"})
    for path, marker in (("understanding/context/consultation.py", "response = execute_context_request("),
                         ("understanding/linking/agent.py", "context = execute_context_request(")):
        text_ = open(os.path.join(SRC, path), encoding="utf-8").read()
        charge = text_.rfind("charge_context_call(", 0, text_.index(marker))
        check(f"{path}: the charge comes before the service, in the same function",
              charge != -1 and "\ndef " not in text_[charge:text_.index(marker)] and "\n    def " not in text_[charge:text_.index(marker)])
    check("no handler of a budget's exhaustion translates it to a backend or runner failure", translated == [])
    source = open(budget_module.__file__, encoding="utf-8").read()
    check("no refund: nothing in the budget's module subtracts from a usage, and nothing grants",
          "-=" not in source and not any(hasattr(BudgetLedger, name) or hasattr(budget_module.BudgetMeter, name)
                                         for name in ("refund", "release", "reset", "grant", "extend")))
    run = s.Run(s.CORE, grounder=[])
    system = system_module.FullWorkflow(run.config, models=run.models)
    agents_ = system._agents(run.request, None, "run-x")
    models = [agents_["decomposer"].model, agents_["semantic_grounder"].runner.model, agents_["direct_sparql_synthesizer"].model, agents_["constraint_critic"].case_model,
              agents_["constraint_critic"].review_model, agents_["corrector"].model, agents_["hitl_draft_fallback"].model,
              *agents_["ontology_linker"].runner._models.values(), *agents_["ontology_target_selector"].runner._models.values()]
    check(f"all {len(models)} models the agents hold are the budget's", len(models) == 10 and all(isinstance(m, BudgetedModel) for m in models))
    meters = {id(m._meter) for m in models}
    check("and one meter: one ledger for the run", len(meters) == 1)


def failure_structure_checks():
    constraint = budgeted("two_constraints_core_direct", limits(constraint_model=1))
    records = constraint.state["constraint_execution_failures"]
    check("a budget's stop says it in the state, with tracing off: no text to parse",
          records and all(f["budget"] == {"code": BUDGET_EXHAUSTED, "resource": "model_calls", "scope": "constraint"} for f in records))
    run_out = budgeted("two_constraints_core_direct", limits(run_model=1))
    check("the run's: the same, its own scope", all(
        f["budget"] == {"code": BUDGET_EXHAUSTED, "resource": "model_calls", "scope": "run"} for f in run_out.state["constraint_execution_failures"]))
    zero = budgeted("core_textual", limits(run_model=0))
    check("the Decomposer: its system_error says it too",
          zero.state["system_error"]["budget"] == {"code": BUDGET_EXHAUSTED, "resource": "model_calls", "scope": "run"})
    check("and it is plain JSON", json.loads(json.dumps(records)) == records)
    with tempfile.TemporaryDirectory() as folder:
        traced = budgeted("two_constraints_core_direct", limits(constraint_model=1), trace=folder)
    check("the same with tracing on: it depends on no trace", traced.state["constraint_execution_failures"] == records)
    for name in ("linker_failure", "selector_failure", "grounder_backend_failure", "no_target_no_inferred_focus"):
        others = scenario(name).run().state["constraint_execution_failures"]
        # the first ones are recovered by their owners, so only the Grounder's stop remains to record.
        check(f"{name}: a failure of no budget keeps its exact record", (others or name != "grounder_backend_failure") and all(
            set(f) == {"constraint_id", "stage", "kind", "reason_code", "error_type", "detail"} for f in others))
    meter = meter_of(limits(run_context=0))
    meter.last_exhaustion = meter.ledger.exhaustion("context_calls", component="x")
    config = {"configurable": {"budget": meter}}
    check("a context request refused earlier does not mark a later failure of another cause",
          system_module._budget_field(config, {"type": "backend"}) == {}
          and system_module._budget_field(config, {"type": BUDGET_EXHAUSTED})["budget"]["resource"] == "context_calls")
    backend = T.Script()
    backend.invoke = lambda messages: (_ for _ in ()).throw(ConnectionError("down"))
    run = s.Run(s.CORE, grounder=[])
    run.models["grounder"] = backend
    run.linker = s.Linker(run.linker.links)
    system = system_module.FullWorkflow(run.config, models=run.models, ontology_linker_runner_factory=s.builds(run.linker),
                                                            budgets=limits(run_model=50))
    _, state = system.generate_with_state(run.request)
    check("a backend failure under a budget with room stays a backend failure, with no budget field",
          [f["error_type"] for f in state["constraint_execution_failures"]] == ["backend"]
          and "budget" not in state["constraint_execution_failures"][0])


def fatal_checks():
    class Failing(system_module.FullWorkflow):
        def _finalize(self, state, config):
            raise ValueError("unrelated")

    def failing(trace=None):
        run = s.Run(s.CORE, grounder=[corpus.cardinality(AUTHOR)])
        run.linker = s.Linker(run.linker.links)
        options = {"trace_config": R.TraceConfig(level="SUMMARY", output_dir=trace)} if trace else {}
        system = Failing(run.config, models=run.models, ontology_linker_runner_factory=s.builds(run.linker), **options)
        return raises(lambda: system.generate_with_state(run.request), ValueError), run

    failure, run = failing()
    check("a fatal exception reaches the caller, itself, carrying the usage up to then", isinstance(failure, ValueError)
          and failure.budget_usage["run"]["model_calls"] == real_calls(run) > 0)
    check("as plain JSON, restorable", BudgetLedger(usage=json.loads(json.dumps(failure.budget_usage))).used("model_calls", "run") == real_calls(run))
    with tempfile.TemporaryDirectory() as folder:
        traced, run = failing(folder)
    check("the run's boundary, trace closing included, neither drops nor overwrites it",
          traced.budget_usage["run"]["model_calls"] == real_calls(run) > 0)


def recovery_checks():
    name = "corrector_repairs_synthesis"
    free = scenario(name).run()
    before_corrector = usage(free)["constraints"]["C2"]["model_calls"] - calls(free, "corrector")
    run = budgeted(name, limits(constraint_model=before_corrector))
    attempts = run.state["recovery_attempts"]
    check("a correction with no model call left: asked for, so an attempt, and its outcome says it never ran",
          [a["outcome"] for a in attempts] == ["OPERATIONAL_FAILURE"] and calls(run, "corrector") == 0)
    check("no model call for it: a recovery unit is not a model call", usage(run)["constraints"]["C2"]["model_calls"] == before_corrector)
    check("the stop names the budget", [f["budget"]["scope"] for f in run.state["constraint_execution_failures"]] == ["constraint"]
          and run.state["constraint_execution_failures"][0]["stage"] == "CORRECTION")
    check("and no second one is asked for: the constraint stopped", len(attempts) == 1)


def prompt_version_checks():
    instructions = (linker_module.LINKER_CONTEXT_INSTRUCTIONS + linker_module.LINKER_FINAL_INSTRUCTIONS
                    + linker_module.LINKER_PARAMETERS_INSTRUCTIONS + linker_module.LINKER_FIND_PROPERTIES_INSTRUCTIONS
                    + linker_module.LINKER_HIERARCHY_INSTRUCTIONS)
    check("the Linker's context prompt is the one its version names: a new text is a new version",
          linker_module.LINKER_CONTEXT_PROMPT_VERSION == "ontology-linker-prompt/10"
          and hashlib.sha256(instructions.encode()).hexdigest() == LINKER_PROMPT_SHA256)
    check("the final call states what unavailable means: it is only ever sent after a request, which may come back so",
          "unavailable" in linker_module.LINKER_FINAL_INSTRUCTIONS and "unavailable" not in linker_module.LINKER_CONTEXT_INSTRUCTIONS)
    check("without context, the prompt and its version are /7", linker_module.LINKER_PROMPT_VERSION == "ontology-linker-prompt/9"
          and "unavailable" not in linker_module.LINKER_INSTRUCTIONS)


def availability_checks():
    check("min: local no limit, budget finite", most_restrictive(None, 2) == 2)
    check("min: constraint no limit, run finite", most_restrictive(1, None, 3) == 1 and most_restrictive(None, None, 3) == 3)
    check("min: constraint finite, run no limit", most_restrictive(9, 2, None) == 2)
    check("min: both finite", most_restrictive(9, 2, 5) == 2)
    check("min: zero at either", most_restrictive(9, 0, 5) == 0 and most_restrictive(9, 5, 0) == 0)

    def remaining(budget, maximum, spend=0):
        meter = meter_of(budget)
        if spend:
            meter.ledger.consume("context_calls", component="x", constraint_id="C1", amount=spend)
        model = BudgetedModel(T.Script(), meter, "corrector")
        consultation = Consultation(T.port_over(C.ONTOLOGY), "corrector", "C1", {"A1": T.LIB + "Book"}, budget=model)
        if not consultation.forms:
            return "withheld"
        original = consultation_module.MAX_CONTEXT_REQUESTS
        consultation_module.MAX_CONTEXT_REQUESTS = maximum
        try:
            call = consultation.read_request({"status": "CONTEXT_REQUEST", "request_type": "get_axioms", "purpose": "p",
                                               "parameters": {"entity_uris": ["A1"]}})
            return consultation.effective(call)["budget"]["remaining_calls"]
        finally:
            consultation_module.MAX_CONTEXT_REQUESTS = original

    for label, budget, expected in (("no budget", limits(), 9), ("run 4", limits(run_context=4), 4), ("constraint 3", limits(constraint_context=3), 3),
                                    ("both", limits(run_context=4, constraint_context=3), 3), ("both, the other", limits(run_context=2, constraint_context=3), 2),
                                    ("zero in the run", limits(run_context=0, constraint_context=3), "withheld"),
                                    ("zero in the constraint", limits(run_context=3, constraint_context=0), "withheld")):
        check(f"remaining_calls, {label}: {expected}", remaining(budget, 10) == expected)
    check("remaining_calls under spending: what is left, not the limit", remaining(limits(run_context=5), 10, spend=3) == 2)
    check("the local limit as it is: 1, so nothing can follow", remaining(limits(run_context=5), 1) == 0)

    events = []
    meter = meter_of(limits(run_context=0), on_event=events.append)
    driver = Grounder()
    result, _, _ = driver.run(meter, T.port_over(driver.ontology), driver.good())
    check("a withheld offer consumes nothing, raises nothing, and the decision is made",
          result["status"] == driver.ok and meter.ledger.used("context_calls", "run") == 0 and not meter.ledger.snapshot()["constraints"]["C1"]["context_calls"]
          and meter.last_exhaustion is None)
    check("and is one event of its own", [e["event"] for e in events].count("context_offer_withheld") == 1)
    run = go(s.CORE, grounder=[corpus.cardinality(AUTHOR)], budgets=limits(run_context=0))
    check("it is no failure in a run", run.state["constraint_execution_failures"] == [] and run.result.status == "READY"
          and usage(run)["run"]["context_calls"] == 0)


def deterministic_work_checks():
    needed = usage(scenario("core_textual").run())["run"]["model_calls"]
    exact = budgeted("core_textual", limits(run_model=needed))
    check("no model call left, and none needed: planning, generation, validation, critic and document go on",
          exact.result.status == "READY" and usage(exact)["run"]["model_calls"] == needed)
    check("the Critic's NOT_APPLICABLE stands", [c["status"] for c in exact.state["constraint_critiques"]] == ["NOT_APPLICABLE"])
    configured = scenario("configured_class_and_property").run()
    budget = usage(configured)["run"]["model_calls"]
    kept = budgeted("configured_class_and_property", limits(run_model=budget))
    check("a configured target: the Selector needs no model, and does not stop, with none left after it",
          calls(configured, s.SELECTOR_ROLE) == 0 and kept.result.status == "READY" == configured.result.status)
    selections = kept.state["ontology_target_selections"]
    check("its selection is the configured one", selections and selections[0]["selection"]["source"] == "configured")
    check("no agent without a model is in the short circuit", not system_module._MODEL_DRIVEN & {
        "ontology_target_selector", "constraint_critic", "constraint_planner", "constraint_validator", "ontology_context",
        "core_generator", "sparql_generator", "integrator", "serializer", "final_document_validator"})


def state_invariant_checks():
    check("the usage is declared in the state, apart from every record of the pipeline",
          "budget_usage" in system_module.FullWorkflowState.__annotations__
          and "budget_usage" not in system_module._PIPELINE_RECORDS and "budget_usage" not in system_module._KEYED
          and "budget_usage" not in system_module._CONSTRAINT_HISTORIES)
    rng = random.Random(7)
    ledger = BudgetLedger(limits(run_model=40, run_context=15, constraint_model=9, constraint_context=4))
    previous = ledger.snapshot()
    monotonic = True

    def flat(snapshot):
        items = {("run", r): v for r, v in snapshot["run"].items()}
        items.update({(cid, r): v for cid, usage_ in snapshot["constraints"].items() for r, v in usage_.items()})
        return items

    for _ in range(600):
        resource = rng.choice(("model_calls", "context_calls"))
        cid = rng.choice((None, "C1", "C2", "C3"))
        raises(lambda: ledger.consume(resource, component="x", constraint_id=cid, amount=rng.choice((1, 1, 2))), BudgetExhausted)
        current = ledger.snapshot()
        old, new = flat(previous), flat(current)
        monotonic = monotonic and all(new.get(key, 0) >= value for key, value in old.items())
        previous = current
    check("under any sequence of charges, usage never goes down, per resource and scope", monotonic)
    check("and never past its limit", flat(previous)[("run", "model_calls")] <= 40 and all(
        value <= (9 if key[1] == "model_calls" else 4) for key, value in flat(previous).items() if key[0] != "run"))
    for bad in (0, -1):
        check(f"no negative charge: amount {bad} refused", raises(lambda: ledger.consume("model_calls", component="x", amount=bad), ValueError) is not None)
    with tempfile.TemporaryDirectory() as folder:
        run = budgeted("route_failure_stays_structured", limits(run_model=100), trace=folder)
        events = json.load(open(run.result.details["trace"]["path"], encoding="utf-8"))["budget_events"]
    accounts = {}
    steady = True
    for event in events:
        if event["event"] == "consumed":
            key = (event["scope"], event["constraint_id"] if event["scope"] == "constraint" else None, event["resource"])
            steady = steady and event["before"] == accounts.get(key, 0) and event["after"] == event["before"] + event["amount"]
            accounts[key] = event["after"]
    check("a whole run with re-execution and recovery: each charge starts where the last one ended", steady and events)
    check("and the state ends where they do", accounts[("run", None, "model_calls")] == usage(run)["run"]["model_calls"])
    with tempfile.TemporaryDirectory() as folder:
        on = budgeted("two_constraints_core_direct", limits(run_model=2), trace=folder)
    off = budgeted("two_constraints_core_direct", limits(run_model=2))
    check("tracing off: the same usage, the same stops, the same causes", usage(on) == usage(off)
          and on.state["constraint_execution_failures"] == off.state["constraint_execution_failures"])
    check("usage is serializable as the state holds it", json.loads(json.dumps(usage(on))) == usage(on))


def main():
    model_checks()
    degradation_checks()
    offer_checks()
    request_budget_checks()
    linker_checks()
    run_checks()
    futile_checks()
    context_mechanism_checks()
    state_checks()
    audit_checks()
    failure_structure_checks()
    fatal_checks()
    recovery_checks()
    prompt_version_checks()
    availability_checks()
    deterministic_work_checks()
    state_invariant_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
