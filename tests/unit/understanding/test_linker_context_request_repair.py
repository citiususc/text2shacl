"""One bounded repair of an invalid Ontology Context request in the Linker's first reply
(``text2shacl.understanding.linking.agent._link_with_context``).

Contract:
- eligible: the first reply is a JSON object with ``request_type`` that the request reader refuses (unknown operation,
  unavailable option value, null/empty/repeated list, bounds, unknown ref, extra/missing fields, blank purpose);
- the model is asked ONCE more, with its rejected reply and the reader's diagnostic; the repaired reply is read by the
  same strict reader (decision or context request; a context request then runs and the final call decides);
- a second invalid reply raises (no loop); a budget refusal of the repair raises the ORIGINAL error;
- not eligible (unchanged behaviour, one call): malformed JSON, an invalid decision, an internal reader failure, a
  final-call error, the Linker without a context runtime; valid replies cost no extra call.

Real catalog, registry and context service; scripted fake models only (no inference).

    python tests/unit/understanding/test_linker_context_request_repair.py
"""

import copy
import json
import os
import sys
from collections import UserDict
from types import MappingProxyType

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.unit.understanding.test_ontology_linker_context as base  # noqa: E402  (fixtures only; its main() is not run)
import text2shacl.understanding.linking.agent as agent  # noqa: E402
from text2shacl.runtime.execution_budget import BudgetedModel, BudgetLedger, BudgetLimits, BudgetMeter, ResourceLimits  # noqa: E402
from text2shacl.inference.calls.lifecycle import validate_model_attempt_lifecycle  # noqa: E402
from text2shacl.understanding.linking.agent import LinkerContextLimitError, LinkerModelOutputError  # noqa: E402

CHECKS = []
EX = base.EX
compare, describe, linked, no_link = base.compare, base.describe, base.linked, base.no_link


def check(name, condition):
    CHECKS.append(bool(condition))
    print(("PASS " if condition else "FAIL ") + name)


def attempt(fn):
    try:
        return fn(), None
    except Exception as exc:  # noqa: BLE001
        return None, exc


def run(model, **options):
    context_runtime, requests = base.runtime()
    with base.ServiceSpy() as service:
        result, error = attempt(lambda: base.run(model, context_runtime=context_runtime, **options))
    return result, error, service, requests


def budgeted(model, limits=None):
    meter = BudgetMeter(BudgetLedger(limits or BudgetLimits()), execution_id="lk-robust")
    return meter, BudgetedModel(model, meter, "ontology_linker")


INVALID_REQUESTS = {
    "fields null (Phase-10 chemrof-19/30/68)": {"request_type": "describe_entities", "candidate_refs": ["K1", "K2"],
                                               "fields": None, "purpose": "Need definitions."},
    "an invented field (15.2 dcat-13 entity_types)": describe("K1", "K2", fields=["labels", "entity_types"]),
    "an empty aspect list": compare("K1", "K2", aspects=[]),
    "an unknown aspect": compare("K1", "K2", aspects=["hierarchy_position"]),
    "an operation not offered": {"request_type": "get_hierarchy", "candidate_refs": ["K1"], "fields": ["labels"],
                                 "purpose": "x"},
    "an unknown ref K99": compare("K1", "K99"),
    "a URI as a candidate ref": compare(EX + "author", "K2"),
    "a repeated ref": compare("K1", "K1"),
    "compare with one candidate": compare("K1"),
    "a runtime parameter from the model": {**compare("K1", "K2"), "mention_ref": "C1.M1"},
    "a blank purpose": compare("K1", "K2", purpose="  "),
}


def repair_success_checks():
    for label, bad in INVALID_REQUESTS.items():
        model = base.ScriptedModel(bad, linked("K1"))
        result, error, service, requests = run(model)
        check(f"repair → decision: {label} (2 calls, no context call, linked K1)",
              error is None and len(model.calls) == 2 and service.requests == [] and requests == []
              and result.link is not None and result.link["uri"] == EX + "author")
    # the repair message: same system/input, the rejected reply as assistant, the diagnostic as user
    bad = INVALID_REQUESTS["an invented field (15.2 dcat-13 entity_types)"]
    model = base.ScriptedModel(bad, linked("K1"))
    run(model)
    first, second = model.calls
    check("repair keeps the first call's system and input messages unchanged", second[:2] == first[:2])
    check("repair shows the rejected reply as the assistant turn", second[2]["role"] == "assistant"
          and json.loads(second[2]["content"]) == bad)
    check("repair diagnostic names the refused value and the repair note", second[3]["role"] == "user"
          and "entity_types" in second[3]["content"]
          and agent.LINKER_CONTEXT_REPAIR_NOTE.split("{")[0].strip()[:40] in second[3]["content"])
    check("repair adds no candidate and no new input data", len(second) == 4
          and base.user_input(second[:2]) == base.user_input(first))
    # repair → valid context request → context runs → final decision (3 calls, 1 context call)
    model = base.ScriptedModel(bad, describe("K1", "K2"), linked("K2"))
    result, error, service, requests = run(model)
    check("repair → valid context request → context executed → final decision (3 calls, 1 context call)",
          error is None and len(model.calls) == 3 and len(service.requests) == 1 and requests == ["ctxreq-1"]
          and result.link["uri"] == EX + "creator")
    # repair → no_link stays a legitimate decision
    model = base.ScriptedModel(bad, no_link())
    result, error, _, _ = run(model)
    check("repair → no_link is a legitimate decision", error is None and len(model.calls) == 2
          and result.decision["outcome"] == "no_link" and result.link["outcome"] == "no_link")


def repair_failure_checks():
    bad = INVALID_REQUESTS["fields null (Phase-10 chemrof-19/30/68)"]
    for label, second in (("the same invalid request", bad), ("another invalid request", compare("K1", "K9")),
                          ("malformed JSON", "{"), ("a non-candidate decision", linked("K9")),
                          ("a URI decision", {"outcome": "linked", "candidate_ref": EX + "author",
                                              "no_link_reason": None, "rationale": "x"})):
        model = base.ScriptedModel(bad, second, linked("K1"))
        _, error, service, requests = run(model)
        check(f"repair invalid ({label}): LinkerModelOutputError after exactly 2 calls, no context call",
              isinstance(error, LinkerModelOutputError) and len(model.calls) == 2 and service.requests == []
              and requests == [])
    # repaired request, then the final call asks context again: the existing limit still applies, no fourth call
    model = base.ScriptedModel(bad, compare("K1", "K2"), describe("K1"), linked("K1"))
    _, error, service, _ = run(model)
    check("repaired request then a second request at the final call: LinkerContextLimitError, 3 calls",
          isinstance(error, LinkerContextLimitError) and len(model.calls) == 3 and len(service.requests) == 1)


def not_eligible_checks():
    for label, first in (("malformed JSON", "{"), ("prose", "I pick K1"), ("an invalid decision ref", linked("K9")),
                         ("a decision with a missing field", {"outcome": "linked", "candidate_ref": "K1"})):
        model = base.ScriptedModel(first, linked("K1"))
        _, error, _, _ = run(model)
        check(f"not eligible ({label}): unchanged, LinkerModelOutputError after 1 call",
              isinstance(error, LinkerModelOutputError) and len(model.calls) == 1)
    # an internal failure of the request reader (reader_guard conversion) is never presented as a repairable reply
    original = agent._context_call

    def broken(*args, **kwargs):
        raise KeyError("internal")
    agent._context_call = broken
    try:
        model = base.ScriptedModel(compare("K1", "K2"), linked("K1"))
        _, error, _, _ = run(model)
    finally:
        agent._context_call = original
    check("internal reader exception: not repaired (1 call)", isinstance(error, LinkerModelOutputError)
          and len(model.calls) == 1)
    # the final call's errors are unchanged
    model = base.ScriptedModel(compare("K1", "K2"), "{", linked("K1"))
    _, error, service, _ = run(model)
    check("an invalid final reply: unchanged (2 calls, no repair)", isinstance(error, LinkerModelOutputError)
          and len(model.calls) == 2 and len(service.requests) == 1)
    # the Linker without a context runtime (one call, decision only) is unchanged
    model = base.ScriptedModel(describe("K1"), linked("K1"))
    _, error = attempt(lambda: base.run(model))
    check("no context runtime: a context request is refused after 1 call (unchanged)",
          isinstance(error, LinkerModelOutputError) and len(model.calls) == 1)


def valid_reply_checks():
    for label, script, calls, contexts in (("a direct decision", (linked("K1"),), 1, 0),
                                           ("a direct no_link", (no_link(),), 1, 0),
                                           ("a valid describe request", (describe("K1", "K2"), linked("K1")), 2, 1),
                                           ("a valid compare request", (compare("K1", "K2"), linked("K2")), 2, 1)):
        model = base.ScriptedModel(*script, linked("K1"), linked("K1"))
        _, error, service, _ = run(model)
        check(f"valid first reply ({label}): no extra call ({calls} calls, {contexts} context calls)",
              error is None and len(model.calls) == calls and len(service.requests) == contexts)


def lifecycle_checks():
    bad = INVALID_REQUESTS["an invented field (15.2 dcat-13 entity_types)"]
    meter, model = budgeted(inner := base.ScriptedModel(bad, linked("K1")))
    with meter.constraint("C1"):
        _, error, _, _ = run(model)
    log = meter.call_log()
    check("lifecycle (repaired): valid, INITIAL then FORMAT_RETRY in one operation, RETRIED then NOT_NEEDED",
          error is None and validate_model_attempt_lifecycle(log) == []
          and [(r["call_kind"], r["attempt"]) for r in log] == [("INITIAL", 1), ("FORMAT_RETRY", 2)]
          and log[0]["operation_id"] == log[1]["operation_id"]
          and [r["retry_disposition"] for r in log] == ["RETRIED", "NOT_NEEDED"]
          and log[1]["retry_reason"] == log[0]["rejection_code"] and len(inner.calls) == 2)
    meter, model = budgeted(base.ScriptedModel(bad, bad))
    with meter.constraint("C1"):
        _, error, _, _ = run(model)
    log = meter.call_log()
    check("lifecycle (repair invalid): RETRIED then RETRY_LIMIT_REACHED, valid",
          isinstance(error, LinkerModelOutputError) and validate_model_attempt_lifecycle(log) == []
          and [r["retry_disposition"] for r in log] == ["RETRIED", "RETRY_LIMIT_REACHED"])
    meter, model = budgeted(base.ScriptedModel(linked("K1"), linked("K1")))
    with meter.constraint("C1"):
        _, error, _, _ = run(model)
    check("lifecycle (direct valid): one INITIAL record, NOT_NEEDED",
          error is None and [(r["call_kind"], r["retry_disposition"]) for r in meter.call_log()]
          == [("INITIAL", "NOT_NEEDED")])
    # budget: one model call allowed per constraint → the repair is refused → the ORIGINAL error, 1 provider call
    limits = BudgetLimits(constraint=ResourceLimits(model_calls=1))
    meter, model = budgeted(inner := base.ScriptedModel(bad, linked("K1")), limits)
    with meter.constraint("C1"):
        _, error, _, _ = run(model)
    check("budget refuses the repair: the original LinkerModelOutputError (entity_types), 1 provider call",
          isinstance(error, LinkerModelOutputError) and "entity_types" in str(error) and len(inner.calls) == 1
          and validate_model_attempt_lifecycle(meter.call_log(), meter.refusal_log()) == []
          and [r["retry_disposition"] for r in meter.call_log()] == ["BUDGET_EXHAUSTED"])


class Structured(base.ScriptedModel):
    """Replies with the scripted objects AS structured content (no JSON text): the reader accepts any Mapping."""

    def invoke(self, messages):
        self.calls.append(copy.deepcopy(messages))
        return base.Reply(self.replies.pop(0))


def adversarial_review_checks():
    """review findings: F1 a structured Mapping reply that is not a dict, F2 an adapter that
    mutates the messages it is given."""
    bad = INVALID_REQUESTS["an invented field (15.2 dcat-13 entity_types)"]
    for name, wrap in (("MappingProxyType", MappingProxyType), ("UserDict", UserDict)):
        meter, model = budgeted(inner := Structured(wrap(bad), linked("K1")))
        with meter.constraint("C1"):
            result, error, _, _ = run(model)
        check(f"F1 an invalid request as a structured {name}: repaired in 2 calls (its JSON echoed), valid lifecycle",
              error is None and len(inner.calls) == 2 and result.link["outcome"] == "linked"
              and json.loads(inner.calls[1][-2]["content"]) == bad
              and validate_model_attempt_lifecycle(meter.call_log(), meter.refusal_log()) == [])
    inner = base.ScriptedModel(bad, linked("K1"), mutate=True)
    result, error, _, _ = run(inner)
    check("F2 an adapter that mutates its messages: the repair still carries the original messages (4, same first 2)",
          error is None and len(inner.calls) == 2 and len(inner.calls[1]) == 4
          and inner.calls[1][:2] == inner.calls[0] and inner.calls[1][2]["role"] == "assistant")


def main():
    repair_success_checks()
    repair_failure_checks()
    not_eligible_checks()
    valid_reply_checks()
    lifecycle_checks()
    adversarial_review_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
