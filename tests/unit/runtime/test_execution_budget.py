"""Execution budgets (``text2shacl.runtime.execution_budget``), their contract and their configuration: limits and usage, scopes and
resources, what each event of a run consumes, tokens as an observation, the exhaustion signal, serialization. A run's
charges are ``test_execution_budget_runtime``'s.

    python tests/unit/runtime/test_execution_budget.py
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
import tests.unit.understanding.test_ontology_linker_config as linker_config  # noqa: E402

from text2shacl.runtime.execution_budget import (  # noqa: E402
    BUDGET_EXHAUSTED,
    BUDGET_RESOURCES,
    BUDGET_SCOPES,
    CHARGES,
    UNLIMITED,
    BudgetExhausted,
    BudgetLedger,
    BudgetLimits,
    ResourceLimits,
    most_restrictive,
)
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.understanding.context.consultation import MAX_CONTEXT_REQUESTS  # noqa: E402
from text2shacl.understanding.context.contracts import validate_effective_request  # noqa: E402
from text2shacl.config import RunConfigError, resolved_config  # noqa: E402

CHECKS = []
CORE = dict(component="semantic_grounder", execution_id="run-1")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def raises(function, kind=Exception):
    try:
        function()
    except kind as exc:
        return exc
    return None


def ledger(run=None, constraint=None, resource="model_calls"):
    return BudgetLedger(BudgetLimits(run=ResourceLimits(**{resource: run}), constraint=ResourceLimits(**{resource: constraint})))


def limit_checks():
    default = BudgetLimits()
    check("the default limits nothing", default.unlimited and all(
        default.limit(r, s) is UNLIMITED for r in BUDGET_RESOURCES for s in BUDGET_SCOPES))
    check("a limit of zero is a limit", not BudgetLimits(run=ResourceLimits(model_calls=0)).unlimited)
    for label, value in (("-1", -1), ("a boolean", True), ("a float", 1.5), ("text", "5"), ("the old 999999's kin, -999", -999)):
        check(f"{label} is refused as a limit", raises(lambda: ResourceLimits(model_calls=value), ValueError) is not None)
    check("an unknown resource is refused", raises(lambda: BudgetLimits().limit("tokens", "run"), ValueError) is not None)
    check("an unknown scope is refused: a decision is no account",
          raises(lambda: BudgetLimits().limit("model_calls", "decision"), ValueError) is not None)
    check("no token, cost or price is a resource", set(BUDGET_RESOURCES) == {"model_calls", "context_calls"})


def consumption_checks():
    unlimited = ledger()
    for _ in range(1000):
        unlimited.consume("model_calls", **CORE)
    check("None is unlimited: as much as asked, and remaining stays None, never 0",
          unlimited.used("model_calls", "run") == 1000 and unlimited.remaining("model_calls", "run") is None
          and unlimited.can_consume("model_calls"))
    zero = ledger(run=0)
    check("0 is none at all: nothing can be consumed", zero.remaining("model_calls", "run") == 0
          and not zero.can_consume("model_calls"))
    check("and consuming raises", isinstance(raises(lambda: zero.consume("model_calls", **CORE)), BudgetExhausted))
    finite = ledger(run=3)
    records = finite.consume("model_calls", **CORE)
    check("within the limit: used 1, remaining 2", finite.used("model_calls", "run") == 1
          and finite.remaining("model_calls", "run") == 2 and len(records) == 1)
    finite.consume("model_calls", amount=2, **CORE)
    check("exactly to zero is allowed", finite.remaining("model_calls", "run") == 0 and finite.used("model_calls", "run") == 3)
    failure = raises(lambda: finite.consume("model_calls", **CORE), BudgetExhausted)
    check("beyond it, refused", failure is not None)
    check("and a refused charge changes nothing", finite.used("model_calls", "run") == 3)
    check("can_consume and consume agree", not finite.can_consume("model_calls") and ledger(run=1).can_consume("model_calls"))
    check("can_consume changes nothing", (lambda l: (l.can_consume("model_calls"), l.used("model_calls", "run"))[1] == 0)(ledger(run=1)))
    for label, amount in (("0", 0), ("-1", -1), ("True", True), ("1.5", 1.5)):
        check(f"an amount of {label} is refused", raises(lambda: ledger().consume("model_calls", amount=amount, **CORE), ValueError) is not None)
    two = ledger(run=1)
    check("more than what is left is refused whole", raises(lambda: two.consume("model_calls", amount=2, **CORE), BudgetExhausted) is not None
          and two.used("model_calls", "run") == 0)


def scope_checks():
    both = BudgetLedger(BudgetLimits(run=ResourceLimits(model_calls=5), constraint=ResourceLimits(model_calls=2)))
    both.consume("model_calls", constraint_id="C1", **CORE)
    check("a charge for a constraint counts in it and in the run",
          both.used("model_calls", "constraint", "C1") == 1 and both.used("model_calls", "run") == 1)
    check("and not in another constraint", both.used("model_calls", "constraint", "C2") == 0
          and both.remaining("model_calls", "constraint", "C2") == 2)
    both.consume("model_calls", **CORE)
    check("a charge for no constraint counts in the run alone",
          both.used("model_calls", "run") == 2 and both.used("model_calls", "constraint", "C1") == 1)
    both.consume("model_calls", constraint_id="C1", **CORE)
    failure = raises(lambda: both.consume("model_calls", constraint_id="C1", **CORE), BudgetExhausted)
    check("a constraint's budget stops it alone: C1 is out, the run and C2 are not",
          failure and failure.signal["scope"] == "constraint" and failure.signal["constraint_id"] == "C1"
          and both.can_consume("model_calls", constraint_id="C2"))
    check("and the refused charge reached neither scope: all or none",
          both.used("model_calls", "run") == 3 and both.used("model_calls", "constraint", "C1") == 2)
    tight = BudgetLedger(BudgetLimits(run=ResourceLimits(model_calls=1), constraint=ResourceLimits(model_calls=9)))
    tight.consume("model_calls", constraint_id="C1", **CORE)
    failure = raises(lambda: tight.consume("model_calls", constraint_id="C2", **CORE), BudgetExhausted)
    check("the run's budget stops every constraint, naming the run",
          failure and failure.signal["scope"] == "run" and failure.signal["limit"] == 1 and failure.signal["used"] == 1)
    check("and left the constraint's account untouched", tight.used("model_calls", "constraint", "C2") == 0)
    out = BudgetLedger(BudgetLimits(run=ResourceLimits(model_calls=0), constraint=ResourceLimits(model_calls=0)))
    check("both spent: the narrower scope is reported, a fixed order",
          raises(lambda: out.consume("model_calls", constraint_id="C1", **CORE), BudgetExhausted).signal["scope"] == "constraint")
    check("a constraint's scope needs its id", raises(lambda: ledger().used("model_calls", "constraint"), ValueError) is not None)
    resources = BudgetLedger(BudgetLimits(run=ResourceLimits(model_calls=1, context_calls=1)))
    resources.consume("model_calls", **CORE)
    check("resources are apart: a model call spends no context call",
          resources.remaining("context_calls", "run") == 1 and resources.remaining("model_calls", "run") == 0)
    check("each exhausts alone", resources.can_consume("context_calls") and not resources.can_consume("model_calls"))
    failure = raises(lambda: resources.consume("model_calls", **CORE), BudgetExhausted)
    check("and the signal names which", failure.signal["resource"] == "model_calls")


def event_checks():
    one = ledger(run=10)
    one.charge("model_invocation", **CORE)
    one.charge("model_format_retry", **CORE)
    check("an attempt and its format retry are two model calls, not one decision", one.used("model_calls", "run") == 2)
    capped = ledger(run=1)
    capped.charge("model_invocation", **CORE)
    check("a retry is refused like any call when nothing is left",
          isinstance(raises(lambda: capped.charge("model_format_retry", **CORE)), BudgetExhausted))
    context = ledger(run=1, resource="context_calls")
    check("an execution of the service is one context call",
          [r["resource"] for r in context.charge("context_service_execution", **CORE)] == ["context_calls"]
          and context.remaining("context_calls", "run") == 0)
    free = ledger(run=0, constraint=0, resource="context_calls")
    for event in ("context_request_rejected", "provider_transport_retry", "operation_internal_step",
                  "initial_context_retrieval", "context_expansion"):
        check(f"{event} costs nothing, and is possible with nothing left",
              free.charge(event, constraint_id="C1", **CORE) == [] and free.used("context_calls", "run") == 0)
    model_free = ledger(run=0)
    check("nor does a rejected request cost a model call", model_free.charge("context_request_rejected", **CORE) == [])
    check("initial context and expansion are no context calls: the two concepts stay two",
          CHARGES["initial_context_retrieval"] is None and CHARGES["context_expansion"] is None
          and CHARGES["context_service_execution"] == "context_calls")
    check("what a model call costs is never a context call, and the other way round",
          CHARGES["model_invocation"] == CHARGES["model_format_retry"] == "model_calls")
    check("an unknown event is refused, never free", raises(lambda: ledger().charge("bfs_step", **CORE), ValueError) is not None)
    check("every event's charge is a resource or nothing", set(CHARGES.values()) <= {*BUDGET_RESOURCES, None})


def local_limit_checks():
    check("a local limit and a budget: the most restrictive", most_restrictive(1, 0) == 0 and most_restrictive(0, 1) == 0)
    check("the local limit when the budget is larger", most_restrictive(MAX_CONTEXT_REQUESTS, 5) == 1)
    check("None limits nothing: the other bound stands", most_restrictive(1, UNLIMITED) == 1 and most_restrictive(UNLIMITED, 0) == 0)
    check("none of them limits: None, never 0", most_restrictive(UNLIMITED, UNLIMITED) is UNLIMITED)
    check("the local limit stays its own: 1", MAX_CONTEXT_REQUESTS == 1)
    budget = ledger(run=0, resource="context_calls")
    view = {"call_index": 1, "remaining_calls": most_restrictive(MAX_CONTEXT_REQUESTS - 1, budget.remaining("context_calls", "run"))}
    check("a RequestBudget stays the view it is: no limit or usage in it, still valid", view == {"call_index": 1, "remaining_calls": 0}
          and validate_effective_request({
              "request_id": "Q1", "execution_id": "X", "constraint_id": None, "requester": "corrector",
              "ontology_ref": {"snapshot_id": "s", "filename": "f", "format": None}, "budget": view,
              "request_type": "get_axioms", "purpose": "p", "parameters": {}, "parameter_sources": {},
              "alias_resolution": {}}))


def signal_checks():
    failure = raises(lambda: ledger(run=0, resource="context_calls").consume(
        "context_calls", constraint_id="C1", component="corrector", execution_id="run-9"), BudgetExhausted)
    signal = failure.signal
    check("one signal, whatever the resource or scope", signal["code"] == BUDGET_EXHAUSTED == "budget_exhausted")
    check("it says what, where and who", {k: signal[k] for k in ("scope", "resource", "limit", "used", "requested",
                                                                 "component", "constraint_id", "execution_id")}
          == {"scope": "run", "resource": "context_calls", "limit": 0, "used": 0, "requested": 1, "component": "corrector",
              "constraint_id": "C1", "execution_id": "run-9"})
    check("it is plain JSON", json.loads(json.dumps(signal)) == signal)
    check("no local limit's code: apart from context_limit_exceeded", signal["code"] != "context_limit_exceeded"
          and "context_limit_exceeded" not in json.dumps(signal))
    check("one exception for all: no class per resource", type(raises(lambda: ledger(run=0).consume("model_calls", **CORE))) is BudgetExhausted)
    check("no status: it decides neither FAILED nor REVIEW_REQUIRED", not {"status", "FAILED", "REVIEW_REQUIRED"} & set(signal))
    probe = ledger(run=0).exhaustion("model_calls", **CORE)
    check("exhaustion reads it without raising", probe["scope"] == "run")
    check("and is None with something left", ledger(run=1).exhaustion("model_calls", **CORE) is None)


def trace_checks():
    both = BudgetLedger(BudgetLimits(run=ResourceLimits(context_calls=5), constraint=ResourceLimits(context_calls=2)))
    both.consume("context_calls", constraint_id="C1", **CORE)
    records = both.consume("context_calls", constraint_id="C1", **CORE)
    check("one record per scope charged, narrower first", [r["scope"] for r in records] == ["constraint", "run"])
    check("each with what a trace needs, and nothing else",
          records[0] == {"execution_id": "run-1", "component": "semantic_grounder", "constraint_id": "C1",
                         "scope": "constraint", "resource": "context_calls", "amount": 1, "before": 1, "after": 2, "limit": 2}
          and records[1]["before"] == 1 and records[1]["limit"] == 5)
    check("an unlimited scope's record says None", ledger().consume("model_calls", **CORE)[0]["limit"] is None)
    check("no content of a prompt or a request", not {"messages", "prompt", "parameters", "content"} & set(records[0]))


def token_checks():
    tokens = BudgetLedger()
    check("nothing observed: zero counts, and completeness unknown, not true", tokens.tokens()["complete"] is None
          and tokens.tokens()["total_tokens"] == 0)
    tokens.record_tokens({"input_tokens": 10, "output_tokens": 3, "total_tokens": 13}, constraint_id="C1")
    observed = tokens.tokens()
    check("a call that reports: input, output, their sum", (observed["input_tokens"], observed["output_tokens"], observed["total_tokens"]) == (10, 3, 13)
          and observed["complete"] is True and tokens.tokens("C1")["total_tokens"] == 13)
    check("no constraint: the run alone", (lambda l: (l.record_tokens({"input_tokens": 1, "output_tokens": 1}), l.tokens("C1")["calls_reporting"])[1] == 0)(BudgetLedger()))
    for label, usage in (("none", None), ("an empty one", {}), ("half of it", {"input_tokens": 5}),
                         ("text", {"input_tokens": "5", "output_tokens": 1}), ("a negative", {"input_tokens": -1, "output_tokens": 1}),
                         ("a boolean", {"input_tokens": True, "output_tokens": 1})):
        marked = copy.deepcopy(tokens)
        marked.record_tokens(usage)
        check(f"a call reporting {label}: not reported, nothing estimated, the total marked incomplete",
              marked.tokens()["calls_not_reporting"] == 1 and marked.tokens()["total_tokens"] == 13
              and marked.tokens()["complete"] is False)
    limited = BudgetLedger(BudgetLimits(run=ResourceLimits(model_calls=1)))
    limited.record_tokens({"input_tokens": 10 ** 9, "output_tokens": 10 ** 9})
    check("tokens limit nothing: the model call is still available", limited.can_consume("model_calls"))
    check("and consume nothing", limited.used("model_calls", "run") == 0)
    source = open(os.path.join(REPO, "src", "text2shacl", "runtime/execution_budget.py"), encoding="utf-8").read()
    check("no estimation and no price in the module", not any(word in source for word in ("tiktoken", "len(text)", "USD", "usd", "pricing")))


def serialization_checks():
    limits = BudgetLimits(run=ResourceLimits(model_calls=5), constraint=ResourceLimits(model_calls=2))
    used = BudgetLedger(limits)
    used.consume("model_calls", constraint_id="C1", **CORE)
    used.consume("context_calls", constraint_id="C2", **CORE)
    used.record_tokens({"input_tokens": 1, "output_tokens": 1}, constraint_id="C1")
    snapshot = used.snapshot()
    check("the usage is plain JSON", json.loads(json.dumps(snapshot)) == snapshot)
    resumed = BudgetLedger(limits, usage=json.loads(json.dumps(snapshot)))
    check("restored, it continues: what was spent stays spent", resumed.remaining("model_calls", "run") == 4
          and resumed.remaining("model_calls", "constraint", "C1") == 1 and resumed.used("context_calls", "constraint", "C2") == 1
          and resumed.tokens("C1") == used.tokens("C1") and resumed.snapshot() == snapshot)
    check("a snapshot is a copy", (lambda s: (s["run"].update(model_calls=99), used.used("model_calls", "run"))[1] == 1)(used.snapshot()))
    check("the limits are not in it: they are the configuration's", "limits" not in snapshot and "limit" not in json.dumps(snapshot))
    rerun = BudgetLedger(limits, usage=used.snapshot())
    rerun.consume("model_calls", constraint_id="C1", **CORE)
    check("a node run again spends more: nothing is given back", rerun.used("model_calls", "constraint", "C1") == 2)
    for label, usage in (("not a mapping", []), ("a missing part", {"run": {}}),
                         ("a negative count", {**snapshot, "run": {"model_calls": -1, "context_calls": 0}}),
                         ("a null count", {**snapshot, "run": {"model_calls": None, "context_calls": 0}}),
                         ("an unknown resource", {**snapshot, "run": {"tokens": 1}})):
        check(f"a usage with {label} is refused", raises(lambda: BudgetLedger(limits, usage=usage), ValueError) is not None)


def configuration_checks():
    default = linker_config.parse()
    check("no section: nothing limited", default.budgets == BudgetLimits() and default.budgets.unlimited)
    config = linker_config.parse(None, budgets={"run": {"model_calls": 200, "context_calls": 0},
                                                "constraint": {"context_calls": 5}})
    check("by scope and resource", config.budgets == BudgetLimits(run=ResourceLimits(model_calls=200, context_calls=0),
                                                                  constraint=ResourceLimits(context_calls=5)))
    check("null is no limit", linker_config.parse(None, budgets={"run": {"model_calls": None}}).budgets.unlimited)
    for label, section in (("an unknown scope", {"decision": {"model_calls": 1}}), ("an unknown resource", {"run": {"tokens": 1}}),
                           ("a per-agent limit", {"run": {"max_critic_calls": 1}}), ("a negative", {"run": {"model_calls": -1}}),
                           ("a boolean", {"run": {"model_calls": True}}), ("text", {"constraint": {"context_calls": "5"}}),
                           ("a cost", {"run": {"monetary_cost": 1}})):
        check(f"{label} is refused", isinstance(raises(lambda: linker_config.parse(None, budgets=section)), RunConfigError))
    check("the resolved configuration says them", resolved_config(config)["budgets"]["run"] == {"model_calls": 200, "context_calls": 0}
          and resolved_config(default)["budgets"]["constraint"]["model_calls"] is None)
    check("where each came from is kept", config.sources.get("budgets.run.model_calls") == "yaml"
          and default.sources.get("budgets.run.model_calls") == "default")
    run = scenarios.Run(scenarios.CORE)
    built = system_module.FullWorkflow.from_run_config(default, models=run.models)
    check("unset: a system is built, as before", built is not None)
    check("a limit reaches the system", system_module.FullWorkflow.from_run_config(
        config, models=run.models).budgets == config.budgets)
    off = linker_config.parse(None, ontology_context={"enabled": False})
    check("ontology_context off stays off with budget to spare: nothing in budgets can turn it on",
          system_module.FullWorkflow.from_run_config(off, models=run.models).context_consumers is False
          and off.budgets.unlimited and not hasattr(off.budgets, "enabled"))
    check("a ledger only denies: nothing to grant, extend or enable",
          not any(hasattr(BudgetLedger, name) for name in ("grant", "extend", "refund", "reset", "enable", "authorize")))


def isolation_checks():
    code = ("import sys, text2shacl.runtime.execution_budget\nprint(sorted((m for m in sys.modules if m.split('.')[0] in ('langgraph', 'langchain_core', 'rdflib', 'openai') or m.startswith(('text2shacl.workflows', 'text2shacl.ontology', 'text2shacl.inference.providers', 'text2shacl.inference.context', 'text2shacl.inference.models', 'text2shacl.inference.policy', 'text2shacl.inference.rate_limit', 'text2shacl.ontology.retrieval.candidates', 'text2shacl.ontology.retrieval.combination', 'text2shacl.ontology.retrieval.hybrid', 'text2shacl.ontology.retrieval.rank_fusion', 'text2shacl.understanding.context.consultation', 'text2shacl.understanding.context.contracts', 'text2shacl.understanding.context.registry', 'text2shacl.understanding.context.retrieval', 'text2shacl.understanding.context.seed', 'text2shacl.understanding.context.service', 'text2shacl.understanding.grounding.grounder', 'text2shacl.understanding.grounding.grounding_input', 'text2shacl.understanding.linking.agent', 'text2shacl.understanding.linking.contracts', 'text2shacl.understanding.linking.decision', 'text2shacl.understanding.linking.mention_extractor', 'text2shacl.understanding.linking.result', 'text2shacl.understanding.linking.runner', 'text2shacl.understanding.linking.scope_links', 'text2shacl.understanding.ontology_contracts', 'text2shacl.understanding.target_selection.result', 'text2shacl.understanding.target_selection.runner', 'text2shacl.understanding.target_selection.selector')))))")

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.path.join(REPO, "src"), "PYTHONDONTWRITEBYTECODE": "1"})
    check("the contract imports no agent, service, graph or model", done.returncode == 0 and done.stdout.strip() == "[]")


def main():
    limit_checks()
    consumption_checks()
    scope_checks()
    event_checks()
    local_limit_checks()
    signal_checks()
    trace_checks()
    token_checks()
    serialization_checks()
    configuration_checks()
    isolation_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
