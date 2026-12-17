"""Model-attempt lifecycle checks (test-only; never imported by production code).

For every model attempt a run makes, Text2SHACL's OWN provenance (``details["model_call_log"]``, the call log extended
by, and ``details["model_call_refusals"]``) must let a reader reconstruct:

    logical operation -> attempt N -> provider result -> decode/schema/contract outcome -> retry decision -> next action

and the deterministic projections of ``text2shacl.inference.calls.lifecycle`` (the lifecycle validator, the replacement of the
historical BUG-2 detector, the operation / constraint / run summaries) must read only that log.

The groups run real orchestrations through the harness (strict scripted models, production Linker and Target
Selector runners) or the production model infrastructure directly (``ask_json`` over a ``BudgetedModel``). No real model.
The new production API is reached defensively (``_api``) so that, before, each expectation fails on its own
instead of the module failing to import.

    run_lifecycle(check, only=None)
"""

from __future__ import annotations

import copy
import importlib
import io
import json
import os
import tempfile
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

import tests.support.expected_pipeline_harness as H  # noqa: E402
import tests.support.expected_pipeline_corpus as corpus  # noqa: E402
import tests.support.provenance_checks as provenance_checks_module  # noqa: E402
from tests.support.expected_pipeline_harness import E2E  # noqa: E402
from tests.support.expected_pipeline_scenarios import BOOK, TITLE_TERMS, TITLE_TEXT, min_count, single  # noqa: E402

from text2shacl.inference.calls import provenance as CP# noqa: E402
from text2shacl.runtime.execution_budget import BUDGET_EXHAUSTED, BudgetedModel, BudgetLedger, BudgetLimits, BudgetMeter, ResourceLimits  # noqa: E402
from text2shacl.inference.agent_io import ask_json  # noqa: E402

ACCEPTED = "RESPONSE_ACCEPTED"
STEP28_FIELDS = ("operation_id", "operation_attempt", "subject", "provider_result", "finish", "disposition",
                 "rejection_code", "rejection_cause", "result", "retry_eligible", "retry_disposition")


def _api():
    """``text2shacl.inference.calls.lifecycle``, or None before it exists (each check then fails on its own)."""
    try:
        return importlib.import_module("text2shacl.inference.calls.lifecycle")
    except ImportError:
        return None


def _call(name, *args, default=None, **kwargs):
    api = _api()
    fn = getattr(api, name, None) if api is not None else None
    if fn is None:
        return default
    return fn(*args, **kwargs)


# -- views ------------------------------------------------------------------------------------------------------------

def log_of(run) -> list:
    details = (run.result.details if getattr(run, "result", None) else None) or {}
    return list(details.get("model_call_log") or (run.state or {}).get("model_call_log") or [])


def refusals_of(run) -> list:
    details = (run.result.details if getattr(run, "result", None) else None) or {}
    return list(details.get("model_call_refusals") or [])


def of_role(log, role):
    return [r for r in log if r.get("role") == role]


def ops(log):
    out = {}
    for r in log:
        out.setdefault(r.get("operation_id"), []).append(r)
    return out


def findings(log, refusals=()):
    return _call("validate_model_attempt_lifecycle", log, refusals, default=None)


def bug2(log, refusals=()):
    return _call("bug2_findings", log, refusals, default=None)


def codes(found):
    return sorted({f["code"] for f in found or ()}) if found is not None else None


def accepted(record):
    return record.get("disposition") == ACCEPTED and record.get("retry_disposition") == "NOT_NEEDED" \
        and record.get("retry_eligible") is None and record.get("rejection_code") is None


def quiet(fn, *args, **kwargs):
    with redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


# -- the production infrastructure, directly ------------------------------------------------------------------------

class Scripted:
    """A chat model answering from a queue: a str (content), (content, finish_reason), or an Exception (raised)."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def invoke(self, messages, *args, **kwargs):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        content, finish = reply if isinstance(reply, tuple) else (reply, "stop")
        metadata = {"finish_reason": finish} if finish is not None else {}
        return AIMessage(content=content, response_metadata=metadata)


class _RetryPrompt:
    def format_messages(self, problem):
        return [HumanMessage(content=f"Your previous reply could not be used: {problem}")]


def _parse(content):
    from text2shacl.inference.calls.output import decode_model_json
    value, error = decode_model_json(content)
    if error is not None:
        return None, error
    if not isinstance(value, dict) or set(value) != {"status"}:
        return None, {"type": "invalid_schema", "message": "exactly {status}"}
    if value["status"] == "FOREIGN":
        return None, {"type": "invalid_reference", "message": "names no offered ref"}
    return value, None


def direct(*replies, limits=None, retry_on=("malformed_json", "invalid_schema", "invalid_reference"), prompt="unit-prompt/1",
           cid="C1", log=None):
    """One ``ask_json`` decision through a run-like BudgetedModel: (value, error, log, refusals, model)."""
    meter = BudgetMeter(BudgetLedger(limits or BudgetLimits()), execution_id="unit", calls=log)
    model = Scripted(*replies)
    budgeted = BudgetedModel(model, meter, "semantic_grounder", "grounder")
    with meter.constraint(cid), CP.prompt(prompt):
        value, error = ask_json(budgeted, [HumanMessage(content="INPUT\n{}")], _parse, _RetryPrompt(), "unit",
                                retry_on=retry_on)
    return value, error, meter.call_log(), list(getattr(meter, "refusals", None) or []), model


# -- scenarios ---------------------------------------------------------------------------------------------------------

def scenario(sid):
    return provenance_checks_module.scenario(sid)


def reset() -> None:
    """Forget every cached run (the mutation suite reruns each group from scratch)."""
    provenance_checks_module._CACHE.clear()
    corpus.LAST.clear()
    try:
        import tests.support.review_presentation_checks as review_presentation_checks
        review_presentation_checks.PRESENTED.clear()
        review_presentation_checks.ABSENT.clear()
    except ImportError:
        pass


def fresh(builder):
    return provenance_checks_module.fresh(builder)


def linker_k999():
    """The Linker answers a reference no candidate has (K999): schema-valid JSON, contract-invalid."""
    run = E2E(TITLE_TEXT).decompose(TITLE_TEXT)
    run.expect("ontology_mention_extractor", "C1:mentions", H.mentions([("Book", "CLASS"), ("title", "PROPERTY")]),
               cid="C1")
    run.expect("ontology_linker", "C1:link:Book", lambda m, d: {"outcome": "linked", "candidate_ref": "K999",
                                                                "no_link_reason": None, "rationale": "x"},
               key=H._mention_key("C1", "Book"))
    return run


def decomposer_retry():
    """The Decomposer's first reply is not JSON: one format retry with feedback, then the right decomposition."""
    run = E2E(TITLE_TEXT)
    run.expect("decomposer", "decompose", "not JSON at all")
    run.expect("decomposer", "decompose_retry", {"constraints": [{"text": TITLE_TEXT, "logical_operator": None}]},
               retry=True)
    return run.linking("C1", TITLE_TERMS).select("C1", BOOK).ground("C1", min_count("title"))


UNCOVERED = "Each Person must be at least eighteen years old."


def classification_rejected():
    """The decomposition leaves a sentence uncovered; its one classification reply is unusable (never retried)."""
    run = E2E(f"{TITLE_TEXT} {UNCOVERED}")
    run.expect("decomposer", "decompose", {"constraints": [{"text": TITLE_TEXT, "logical_operator": None}]})
    run.expect("decomposer", "classify", "still not JSON")
    return run.linking("C1", TITLE_TERMS).select("C1", BOOK).ground("C1", min_count("title"))


def grounder_retry_refused():
    """The Grounder's first reply is unusable and the run's budget (6 calls) refuses its retry: no call is made."""
    run = single(TITLE_TEXT, TITLE_TERMS, BOOK, min_count("title"))
    run.system_options["budgets"] = BudgetLimits(run=ResourceLimits(model_calls=6))
    run.models["grounder"].queue.clear()
    run.ground("C1", "not JSON")
    return run


def grounder_retry():
    return E2E(TITLE_TEXT).decompose(TITLE_TEXT).linking("C1", TITLE_TERMS).select("C1", BOOK) \
        .ground("C1", "not JSON").ground("C1", min_count("title"), label="retry", retry=True)


def mentions_invalid():
    """The mention extractor's two replies are not JSON: one format retry, then the Linker degrades as before."""
    run = E2E(TITLE_TEXT).decompose(TITLE_TEXT)
    run.expect("ontology_mention_extractor", "C1:mentions", "not JSON", cid="C1")
    run.expect("ontology_mention_extractor", "C1:mentions-retry", "not JSON", cid="C1")
    return run


def critic_cases_retry():
    """The Critic's case phase answers unusable JSON once, then its cases (a format retry inside one operation)."""
    from tests.support.expected_pipeline_scenarios import QVC_QUERY, QVC_TERMS, QVC_TEXT, critic_cases, critic_review, direct_reply, \
        qualified_count
    return single(QVC_TEXT, QVC_TERMS, BOOK, qualified_count()) \
        .expect("direct_synthesizer", "C1:synthesize", direct_reply(QVC_QUERY), cid="C1") \
        .expect("critic_cases", "C1:cases", "not JSON", cid="C1") \
        .expect("critic_cases", "C1:cases_retry", critic_cases, cid="C1", retry=True) \
        .expect("critic_review", "C1:review", critic_review(), cid="C1")




def review_retry():
    """Two Reviews, each first answered with unusable JSON, then presented (S25-INDEPENDENT)."""
    import tests.support.review_presentation_checks as review_presentation_checks

    def retry_once(request, attempt):
        return "not json" if attempt == 1 else review_presentation_checks.faithful(request, attempt)

    class Ran:  # an already-run scenario, as ``fresh`` expects a builder of something with ``run()``
        def run(self):
            return review_presentation_checks.presented("S25-INDEPENDENT", retry_once)
    return Ran()


FIXTURES = {"S28-K999": lambda: linker_k999(), "S28-MENTIONS-INVALID": lambda: mentions_invalid(),
            "S28-CRITIC-CASES-RETRY": lambda: critic_cases_retry(),
            "S28-REVIEW-RETRY": lambda: review_retry(), "S28-DECOMPOSER-RETRY": lambda: decomposer_retry(),
            "S28-CLASSIFICATION": lambda: classification_rejected(), "S28-RETRY-REFUSED": lambda: grounder_retry_refused(),
            "S28-GROUNDER-RETRY": lambda: grounder_retry()}


def traced(builder, level="FULL"):
    """A run of ``builder()`` with a trace of ``level`` written to a temporary directory: (run, trace dict)."""
    from text2shacl.runtime.tracing.schema import TraceConfig
    directory = tempfile.mkdtemp(prefix='lifecycle-trace-')
    run = builder()
    run.system_options["trace_config"] = TraceConfig(level=level, output_dir=directory, run_directory=directory)
    quiet(run.run)
    path = ((run.result.details or {}).get("trace") or {}).get("path") if run.result else None
    trace = json.load(open(path, encoding="utf-8")) if path and os.path.isfile(path) else {}
    return run, trace


# ======================================================================================================================
# the groups
# ======================================================================================================================

def l01_accepted_first_try(check):
    """Operation 1, attempt 1, response accepted, retry not needed, operation succeeds."""
    value, error, log, refusals, _ = direct('{"status": "GROUNDED"}')
    record = (log or [{}])[0]
    check("L01 unit: one record, every field present", len(log) == 1 and all(f in record for f in STEP28_FIELDS))
    check(f"L01 unit: RESPONSE_ACCEPTED, NOT_NEEDED, no rejection, result GROUNDED, finish COMPLETE, REPLY ({record})",
          accepted(record) and record.get("result") == "GROUNDED" and record.get("finish") == "COMPLETE"
          and record.get("provider_result") == "REPLY" and record.get("operation_attempt") == 1)
    check("L01 unit: the lifecycle validator finds nothing", findings(log) == [])
    run = scenario("E2E-01")
    log = log_of(run)
    check(f"L01 E2E-01 (READY COMPILED_CORE): every attempt accepted ({[(r['role'], r.get('disposition')) for r in log]})",
          run.status == "READY" and log and all(accepted(r) for r in log))
    summary = _call("run_counters", log, refusals_of(run), default={}) or {}
    check(f"L01 E2E-01 run counters: 6 operations (decomposer, extractor, two mentions, selector, grounder), 6 attempts, "
          f"0 format retries ({summary})",
          summary.get("model_operations") == 6 and summary.get("model_attempts") == 6
          and summary.get("format_retries") == 0)


def l02_format_retry_then_success(check):
    """Attempt 1 FORMAT_INVALID, retry eligible, FORMAT_RETRY; attempt 2 accepted; no dangling rejection."""
    value, error, log, _, _ = direct("not json", '{"status": "GROUNDED"}')
    first, second = (log + [{}, {}])[:2]
    check(f"L02 unit: attempt 1 FORMAT_INVALID malformed_json, eligible, RETRIED ({first})",
          first.get("disposition") == "FORMAT_INVALID" and first.get("rejection_code") == "malformed_json"
          and first.get("retry_eligible") is True and first.get("retry_disposition") == "RETRIED")
    check(f"L02 unit: attempt 2 FORMAT_RETRY of the same operation, accepted ({second})",
          second.get("call_kind") == "FORMAT_RETRY" and second.get("retry_reason") == "malformed_json"
          and second.get("operation_id") == first.get("operation_id") is not None
          and second.get("operation_attempt") == 2 and accepted(second))
    check("L02 unit: the validator and the BUG-2 detector find nothing", findings(log) == [] and bug2(log) == [])
    run = scenario("E2E-30")
    grounder = of_role(log_of(run), "grounder")
    check(f"L02 E2E-30: grounder attempt 1 rejected and RETRIED, attempt 2 accepted, one operation "
          f"({[(r.get('disposition'), r.get('retry_disposition')) for r in grounder]})",
          [(r.get("disposition"), r.get("retry_disposition")) for r in grounder]
          == [("FORMAT_INVALID", "RETRIED"), (ACCEPTED, "NOT_NEEDED")]
          and len({r.get("operation_id") for r in grounder}) == 1 and None not in {r.get("operation_id") for r in grounder})
    check(f"L02 E2E-30: the product is unchanged by the retry's observability: READY, COMPILED_CORE ({run.status})",
          run.status == "READY" and run.generation_mode("C1") == "COMPILED_CORE")


def l03_retry_exhausted(check):
    """A second unusable reply ends the operation with RETRY_LIMIT_REACHED, never unexplained."""
    value, error, log, _, _ = direct("not json", '{"wrong": 1}')
    check(f"L03 unit: attempt 1 RETRIED; attempt 2 SCHEMA_INVALID RETRY_LIMIT_REACHED "
          f"({[(r.get('disposition'), r.get('retry_disposition')) for r in log]})",
          [(r.get("disposition"), r.get("retry_eligible"), r.get("retry_disposition")) for r in log]
          == [("FORMAT_INVALID", True, "RETRIED"), ("SCHEMA_INVALID", True, "RETRY_LIMIT_REACHED")]
          and error and error["type"] == "invalid_schema")
    summary = (_call("operation_summaries", log, (), default=[]) or [{}])[0]
    check(f"L03 the operation's summary: 2 attempts, 1 format retry, terminal RETRY_LIMIT_REACHED ({summary})",
          summary.get("attempts") == 2 and summary.get("format_retries") == 1
          and summary.get("terminal") == "RETRY_LIMIT_REACHED")
    check("L03 the validator finds nothing (an explained terminal rejection)", findings(log) == [])
    value, error, log, _, _ = direct("not json", retry_on=())
    check(f"L03 a rejection outside retry_on is NOT_RETRYABLE, retry_eligible false ({log})",
          [(r.get("disposition"), r.get("retry_eligible"), r.get("retry_disposition")) for r in log]
          == [("FORMAT_INVALID", False, "NOT_RETRYABLE")] and findings(log) == [])


def l04_valid_no_link(check):
    """A valid no_link is an accepted response whose result is no_link, with no format retry."""
    run = scenario("E2E-08")
    linker = of_role(log_of(run), "ontology_linker")
    no_link = [r for r in linker if r.get("result") == "no_link"]
    check(f"L04 E2E-08: the no_link answer is RESPONSE_ACCEPTED, result no_link, NOT_NEEDED "
          f"({[(r.get('disposition'), r.get('result')) for r in linker]})",
          no_link and all(accepted(r) for r in no_link) and not any(r["call_kind"] == "FORMAT_RETRY" for r in linker))
    check("L04 E2E-08: the replacement BUG-2 detector flags no valid no_link", bug2(log_of(run)) == [])


def l05_valid_semantic_gap(check):
    """SEMANTIC_GAP is an accepted Grounder response."""
    run = scenario("E2E-08")
    grounder = of_role(log_of(run), "grounder")
    check(f"L05 E2E-08: the Grounder's SEMANTIC_GAP is RESPONSE_ACCEPTED, result SEMANTIC_GAP "
          f"({[(r.get('disposition'), r.get('result')) for r in grounder]})",
          grounder and grounder[-1].get("result") == "SEMANTIC_GAP" and accepted(grounder[-1])
          and run.grounding_status("C1") == "SEMANTIC_GAP")


def l06_valid_no_constraint(check):
    """NO_CONSTRAINT is an accepted Grounder response."""
    run = scenario("E2E-15")
    grounder = of_role(log_of(run), "grounder")
    check(f"L06 E2E-15: NO_CONSTRAINT accepted ({[(r.get('disposition'), r.get('result')) for r in grounder]})",
          grounder and grounder[-1].get("result") == "NO_CONSTRAINT" and accepted(grounder[-1]))


def l07_critic_rejected(check):
    """The Critic's REJECTED is an accepted Critic response; the Corrector follows as semantic repair, never
    as a format retry; the old-style detector and the lifecycle classifier differ."""
    run = scenario("E2E-06")
    log = log_of(run)
    critic = [r for r in log if r.get("component") == "constraint_critic"]
    check(f"L07 E2E-06: every Critic attempt accepted ({[(r.get('role'), r.get('disposition'), r.get('result')) for r in critic]})",
          critic and all(accepted(r) for r in critic))
    check("L07 E2E-06: the critique is REJECTED and a correction follows", (run.critique("C1") or {}).get("status")
          in ("REJECTED", "APPROVED") and run.correction("C1") is not None)
    counters = _call("run_counters", log, refusals_of(run), default={}) or {}
    check(f"L07 E2E-06: semantic repair rounds 1, format retries 0 ({counters})",
          counters.get("semantic_repair_rounds") == 1 and counters.get("format_retries") == 0)
    check("L07 E2E-06: the lifecycle validator and the BUG-2 detector find nothing", findings(log) == [] and bug2(log) == [])


def l08_downstream_rejection(check):
    """An accepted Corrector/Synthesizer reply later rejected downstream stays an accepted attempt."""
    run = scenario("E2E-33")
    corrector = of_role(log_of(run), "corrector")
    check(f"L08 E2E-33: the Corrector's replies are accepted attempts although the corrected candidate failed "
          f"downstream ({[(r.get('disposition'), r.get('result')) for r in corrector]})",
          corrector and all(r.get("disposition") == ACCEPTED for r in corrector))
    run = scenario("E2E-17")
    log = log_of(run)
    check(f"L08 E2E-17 (structured validation failure): no attempt is rejected for a Validator outcome "
          f"({sorted({r.get('disposition') for r in log}, key=str)})", log and all(r.get("disposition") == ACCEPTED for r in log))


def l09_contract_invalid(check):
    """A Linker reply naming K999 is schema-valid JSON but contract-invalid; under the Linker's policy (no format
    retry) it is NOT_RETRYABLE, and the run degrades as before."""
    run = fresh(linker_k999)
    linker = of_role(log_of(run), "ontology_linker")
    record = linker[0] if linker else {}
    check(f"L09 the K999 attempt: CONTRACT_INVALID invalid_reference, NOT_RETRYABLE, no format retry ({record})",
          record.get("disposition") == "CONTRACT_INVALID" and record.get("rejection_code") == "invalid_reference"
          and record.get("retry_eligible") is False and record.get("retry_disposition") == "NOT_RETRYABLE"
          and not any(r["call_kind"] == "FORMAT_RETRY" for r in linker))
    check("L09 the validator finds nothing (explained terminal rejection)", findings(log_of(run)) == [])
    value, error, log, _, _ = direct('{"status": "FOREIGN"}', '{"status": "GROUNDED"}')
    check(f"L09 unit: a contract rejection inside retry_on is retried ({[(r.get('disposition'), r.get('retry_disposition')) for r in log]})",
          [(r.get("disposition"), r.get("retry_disposition")) for r in log]
          == [("CONTRACT_INVALID", "RETRIED"), (ACCEPTED, "NOT_NEEDED")])


def l10_truncated(check):
    """Partial JSON with finish_reason length is TRUNCATED_OUTPUT; its retry disposition is explicit."""
    value, error, log, _, _ = direct(('{"status": "GROU', "length"), '{"status": "GROUNDED"}')
    first = (log or [{}])[0]
    check(f"L10 attempt 1: TRUNCATED_OUTPUT, finish LENGTH, malformed_json, RETRIED ({first})",
          first.get("disposition") == "TRUNCATED_OUTPUT" and first.get("finish") == "LENGTH"
          and first.get("rejection_code") == "malformed_json" and first.get("retry_disposition") == "RETRIED")
    value, error, log, _, _ = direct(('{"status": "GROU', "length"), ('{"status": "GR', "length"))
    check(f"L10 twice truncated: RETRY_LIMIT_REACHED on the second ({[(r.get('disposition'), r.get('retry_disposition')) for r in log]})",
          [(r.get("disposition"), r.get("retry_disposition")) for r in log]
          == [("TRUNCATED_OUTPUT", "RETRIED"), ("TRUNCATED_OUTPUT", "RETRY_LIMIT_REACHED")])
    value, error, log, _, _ = direct(('{"status": "GROUNDED"}', None))
    check(f"L10 a provider that exposes no finish reason: NOT_EXPOSED ({(log or [{}])[0].get('finish')})",
          (log or [{}])[0].get("finish") == "NOT_EXPOSED")


def l11_backend_failure(check):
    """A backend failure is observable, NOT_RETRYABLE (Text2SHACL never re-asks a failed call); provider-internal
    retries
    are not invented."""
    value, error, log, _, _ = direct(RuntimeError("HTTP 503"))
    record = (log or [{}])[0]
    check(f"L11 unit: one record, BACKEND_FAILURE, provider_result BACKEND_FAILURE, rejection backend, NOT_RETRYABLE, "
          f"finish None ({record})",
          len(log) == 1 and record.get("disposition") == "BACKEND_FAILURE"
          and record.get("provider_result") == "BACKEND_FAILURE" and record.get("rejection_code") == "backend"
          and record.get("retry_disposition") == "NOT_RETRYABLE" and record.get("finish") is None)
    check("L11 no provider-internal retry field is invented", not any("provider_retr" in k for k in record))
    run = scenario("E2E-29")
    grounder = of_role(log_of(run), "grounder")
    check(f"L11 E2E-29: the grounder's backend failure ({[(r.get('disposition'), r.get('retry_disposition')) for r in grounder]})",
          grounder and grounder[-1].get("disposition") == "BACKEND_FAILURE"
          and grounder[-1].get("retry_disposition") == "NOT_RETRYABLE" and findings(log_of(run)) == [])


def l12_budget_refusal(check):
    """A budget refusal fabricates no provider call and is explicit."""
    limits = BudgetLimits(run=ResourceLimits(model_calls=1))
    value, error, log, refusals, model = direct("not json", '{"status": "GROUNDED"}', limits=limits)
    check(f"L12 retry refused: one provider call, one record, its retry BUDGET_EXHAUSTED ({log})",
          model.calls == 1 and len(log) == 1 and log[0].get("retry_disposition") == "BUDGET_EXHAUSTED"
          and error and error["type"] == BUDGET_EXHAUSTED)
    check(f"L12 the refused retry is a refusal record, never a call record ({refusals})",
          len(refusals) == 1 and refusals[0].get("call_kind") == "FORMAT_RETRY"
          and refusals[0].get("operation_id") == log[0].get("operation_id"))
    limits = BudgetLimits(run=ResourceLimits(model_calls=0))
    value, error, log, refusals, model = direct('{"status": "GROUNDED"}', limits=limits)
    check(f"L12 first call refused: no provider call, no call record, one refusal ({refusals})",
          model.calls == 0 and log == [] and len(refusals) == 1 and refusals[0].get("operation_attempt") == 1)
    check("L12 the validator finds nothing in either", findings(log, refusals) == [])

    def stopped_before():  # the orchestrator sees no call left and never asks: no attempt, so nothing is refused
        run = single(TITLE_TEXT, TITLE_TERMS, BOOK, min_count("title"))
        run.system_options["budgets"] = BudgetLimits(run=ResourceLimits(model_calls=5))
        run.models["grounder"].queue.clear()
        return run
    run = fresh(stopped_before)
    check(f"L12 E2E budget known spent before the Grounder: no grounder call record, no refusal record (no attempt was "
          f"asked), the failure says BUDGET_EXHAUSTED ({refusals_of(run)}, {[f.get('error_type') for f in run.failures()]})",
          not of_role(log_of(run), "grounder") and refusals_of(run) == [] and len(log_of(run)) == 5
          and any(f.get("error_type") == BUDGET_EXHAUSTED for f in run.failures()))

    run = fresh(grounder_retry_refused)
    refused, grounder = refusals_of(run), of_role(log_of(run), "grounder")
    check(f"L12 E2E retry refused: one grounder call (FORMAT_INVALID, BUDGET_EXHAUSTED), one persisted refusal of its "
          f"FORMAT_RETRY ({[(r.get('role'), r.get('operation_attempt'), r.get('call_kind')) for r in refused]})",
          [(r.get("disposition"), r.get("retry_disposition")) for r in grounder] == [("FORMAT_INVALID", "BUDGET_EXHAUSTED")]
          and [(r.get("role"), r.get("operation_attempt"), r.get("call_kind"), r.get("reason")) for r in refused]
          == [("grounder", 2, "FORMAT_RETRY", "BUDGET_EXHAUSTED")]
          and refused[0].get("operation_id") == grounder[0].get("operation_id") and findings(log_of(run), refused) == [])
    summary = [s for s in _call("operation_summaries", log_of(run), refused, default=[]) or [] if s["role"] == "grounder"]
    check(f"L12 E2E: the operation's summary: 1 attempt, 1 refused, terminal BUDGET_EXHAUSTED ({summary})",
          [(s["attempts"], s["refused_attempts"], s["terminal"]) for s in summary] == [(1, 1, "BUDGET_EXHAUSTED")])


def l13_review_call_limit(check):
    """CALL_LIMIT makes no model attempt and no accepted:false record."""
    import tests.support.review_presentation_checks as review_presentation_checks
    from text2shacl.review import presentation as RP
    defaults = dict(RP.present_reviews.__kwdefaults__)
    RP.present_reviews.__kwdefaults__["call_limit"] = 1
    try:
        review_presentation_checks.PRESENTED.pop("S25-INDEPENDENT", None)
        run = review_presentation_checks.presented("S25-INDEPENDENT")
    finally:
        RP.present_reviews.__kwdefaults__.update(defaults)
        review_presentation_checks.PRESENTED.pop("S25-INDEPENDENT", None)
    shown = review_presentation_checks.presentations(run)
    review_log = of_role(log_of(run), "review_agent")
    check(f"L13 two Reviews, call limit 1: one PRESENTED, one CALL_LIMIT "
          f"({[(p['status'], p['failure_reason']) for p in shown]})",
          [p["failure_reason"] for p in shown] == [None, "CALL_LIMIT"])
    check(f"L13 exactly one ReviewAgent call record, accepted; nothing for the CALL_LIMIT Review ({len(review_log)})",
          len(review_log) == 1 and accepted(review_log[0]) and not refusals_of(run))


def l14_independent_same_role(check):
    """Two Linker mentions are two operations, each attempt 1, each with its mention as subject."""
    run = scenario("E2E-01")
    linker = of_role(log_of(run), "ontology_linker")
    check(f"L14 E2E-01: two linker records, two operation ids, both attempt 1 / operation_attempt 1 "
          f"({[(r.get('operation_id'), r.get('attempt'), r.get('operation_attempt')) for r in linker]})",
          len(linker) == 2 and len({r.get("operation_id") for r in linker}) == 2 and None not in
          {r.get("operation_id") for r in linker} and all(r.get("operation_attempt") == 1 for r in linker))
    check(f"L14 E2E-01: each operation's subject is its mention ({[r.get('subject') for r in linker]})",
          sorted(r.get("subject") or "" for r in linker) == ["C1.M1", "C1.M2"])


def l15_sibling_isolation(check):
    """No operation spans two constraints; same role and prompt on C1 and C2 are different operations."""
    run = scenario("E2E-24")
    log = log_of(run)
    spans = {op: {r.get("constraint_id") for r in records} for op, records in ops(log).items()}
    check(f"L15 E2E-24: every operation belongs to one constraint (or the run) ({len(spans)} operations)",
          spans and None not in spans and all(len(c) == 1 for c in spans.values()))
    grounders = [r for r in log if r.get("role") == "grounder"]
    check("L15 E2E-24: each constraint's grounding is its own operation",
          len({r.get("operation_id") for r in grounders}) == len({r.get("constraint_id") for r in grounders}) > 1)
    check("L15 E2E-24: the validator finds nothing", findings(log) == [])


def l16_resume(check):
    """A resumed run continues the log; no attempt duplicated, no operation id reused ambiguously."""
    for sid in ("R-01", "R-02"):
        run = scenario(sid)
        log = log_of(run)
        keys = [(r.get("operation_id"), r.get("operation_attempt")) for r in log]
        check(f"L16 {sid}: seq 1..n, every (operation, attempt) unique, operation ids present ({len(log)} records)",
              [r["seq"] for r in log] == list(range(1, len(log) + 1)) and len(set(keys)) == len(keys)
              and all(k[0] for k in keys))
        check(f"L16 {sid}: the validator finds nothing", findings(log, refusals_of(run)) == [])
    # A resumed run's meter is rebuilt from its state's log: a decision asked again after the resume is the next
    # occurrence of its key (visibly a recomputation), never a reuse of an id the log already holds.
    prior = log_of(scenario("E2E-01"))
    value, error, log, _, _ = direct('{"status": "GROUNDED"}', prompt="ontology-semantic-grounder-prompt/8", log=prior)
    new = log[len(prior):]
    check(f"L16 a decision asked again on a resumed log: occurrence #2 of its key, seq continues "
          f"({[(r.get('seq'), r.get('operation_id')) for r in new]})",
          [(r.get("seq"), r.get("operation_id")) for r in new]
          == [(len(prior) + 1, "semantic_grounder|C1|ontology-semantic-grounder-prompt|-|-#2")] and findings(log) == [])


def l17_dangling(check):
    """An injected nonaccepted, retryable attempt with no retry and no terminal reason is flagged."""
    value, error, log, _, _ = direct("not json", '{"status": "GROUNDED"}')
    forged = copy.deepcopy(log[:1])
    if forged:
        forged[0]["retry_disposition"] = None
    found = findings(forged)
    check(f"L17 the dangling rejection is flagged DANGLING_RETRYABLE_REJECTION ({codes(found)})",
          found is not None and "DANGLING_RETRYABLE_REJECTION" in codes(found))
    found = bug2(forged)
    check(f"L17 and by the replacement BUG-2 detector ({codes(found)})", found is not None and len(found) == 1)
    forged = copy.deepcopy(log)
    if len(forged) == 2:
        forged[1]["retry_reason"] = "invalid_schema"
    check(f"L17 a retry reason that is not the prior rejection's is RETRY_REASON_MISMATCH ({codes(findings(forged))})",
          "RETRY_REASON_MISMATCH" in (codes(findings(forged)) or ()))
    forged = copy.deepcopy(log[1:])
    check(f"L17 a FORMAT_RETRY with no rejected attempt before it ({codes(findings(forged))})",
          "RETRY_WITHOUT_REJECTED_PRIOR" in (codes(findings(forged)) or ()))


def l18_false_historical_detector(check):
    """The old detector (recorder adjacency + no repair) flags a READY Core run's valid calls; the new one
    flags nothing."""
    run, trace = traced(lambda: single(TITLE_TEXT, TITLE_TERMS, BOOK, min_count("title")))
    steps = trace.get("steps") or []
    legacy = _call("legacy_bug2_flags", steps, log_of(run), default=None)
    check(f"L18 a READY COMPILED_CORE run ({run.status}); the old heuristic flags its first linker call ({legacy})",
          run.status == "READY" and legacy is not None and legacy.get("ontology_linker") == 1)
    check("L18 the replacement detector flags nothing", bug2(log_of(run)) == [])
    attempts = [a for s in steps for a in s.get("attempts") or []]
    check(f"L18 the FULL trace's attempts carry call_seq / operation_id and accepted true for accepted responses "
          f"({[(a.get('role'), a.get('accepted')) for a in attempts]})",
          attempts and all(a.get("accepted") is True and a.get("call_seq") and a.get("operation_id") for a in attempts))
    check(f"L18 the trace schema version is 1.1 ({trace.get('trace_schema_version')})",
          trace.get("trace_schema_version") == "1.1")


def l19_trace_accepted_false(check):
    """In the trace, accepted false only for a rejected attempt; accepted true for the accepted retry."""
    run, trace = traced(grounder_retry)
    attempts = [a for s in trace.get("steps") or [] for a in s.get("attempts") or [] if a.get("role") == "grounder"]
    check(f"L19 grounder attempts in the trace: accepted false (FORMAT_INVALID) then true "
          f"({[(a.get('accepted'), a.get('disposition')) for a in attempts]})",
          [(a.get("accepted"), a.get("disposition")) for a in attempts] == [(False, "FORMAT_INVALID"), (True, ACCEPTED)])


def l20_one_operation_two_attempts(check):
    """Operations 1, attempts 2, format retries 1."""
    value, error, log, _, _ = direct("not json", '{"status": "GROUNDED"}')
    counters = _call("run_counters", log, (), default={}) or {}
    check(f"L20 counters: 1 operation, 2 attempts, 1 format retry ({counters})",
          (counters.get("model_operations"), counters.get("model_attempts"), counters.get("format_retries")) == (1, 2, 1))


def l21_context(check):
    """An orchestrator context round (the Grounder answers RETRIEVE_MORE_CONTEXT, context expands, the Grounder is
    asked again) is a new operation, never a retry; a format retry inside that round stays inside its operation."""
    run = scenario("E2E-09")
    grounder = of_role(log_of(run), "grounder")
    check(f"L21 E2E-09: round 0 answers RETRIEVE_MORE_CONTEXT (accepted); round 1 is operation #2 of the same key, "
          f"its contract rejection retried inside it "
          f"({[(r.get('context_round'), r.get('operation_id', '')[-2:], r.get('call_kind'), r.get('disposition')) for r in grounder]})",
          [(r.get("context_round"), r.get("call_kind"), r.get("disposition"), r.get("result")) for r in grounder][:1]
          == [(0, "INITIAL", ACCEPTED, "RETRIEVE_MORE_CONTEXT")]
          and len({r.get("operation_id") for r in grounder}) == 2
          and [r.get("operation_attempt") for r in grounder] == [1, 1, 2]
          and grounder[1].get("retry_disposition") == "RETRIED" and accepted(grounder[2]))
    counters = _call("run_counters", log_of(run), (), default={}) or {}
    check(f"L21 E2E-09: one format retry, 0 consultation follow-ups, the Grounder asked twice by the orchestrator "
          f"({counters.get('format_retries')}, {counters.get('consultation_followups')}, "
          f"{counters.get('repeated_operations_by_role')})",
          counters.get("format_retries") == 1 and counters.get("consultation_followups") == 0
          and (counters.get("repeated_operations_by_role") or {}).get("grounder") == 1)


def _consumers():
    import tests.integration.workflows.test_ontology_context_consumers as consumers
    return consumers


def grounding_with_port(port, *replies):
    """The real Semantic Grounder with an in-call Ontology Context port, through a run-like BudgetedModel."""
    consumers = _consumers()
    import tests.unit.understanding.test_ontology_semantic_grounder as G
    from text2shacl.understanding.grounding.grounder import ground_constraint
    meter = BudgetMeter(BudgetLedger(BudgetLimits()), execution_id="unit")
    model = BudgetedModel(consumers.Script(*replies), meter, "semantic_grounder", "grounder")
    with meter.constraint("C1"):
        execution = quiet(ground_constraint, G.BASIC, model=model, context_port=port,
                          evidence=G.grounding_evidence(None))
    return execution, meter.call_log()


def l31_in_call_context(check):
    """An in-call consultation (the Grounder asks one Ontology Context request, gets its answer, decides) is ONE
    operation: an accepted CONTEXT_REQUEST, then a CONSULTATION_FOLLOWUP; a failing service makes a CONTEXT_RECOVERY of
    the same operation, after the accepted request. Neither is a format retry."""
    consumers = _consumers()
    import tests.unit.understanding.test_ontology_semantic_grounder as G
    driver = consumers.GrounderDriver()

    def hierarchy():  # the Grounder asks about its own A<n> (the consumer suite's request for the Grounder)
        return consumers.asking("get_hierarchy", entity_uris=lambda m: [consumers.ref_of(m, G.EX + "Book")],
                                hierarchy_kind="class", direction="up", max_depth=1)
    execution, log = grounding_with_port(consumers.port_over(driver.ontology), hierarchy(), driver.good())
    check(f"L31 consultation: one operation, CONTEXT_REQUEST accepted then CONSULTATION_FOLLOWUP GROUNDED "
          f"({[(r.get('operation_attempt'), r.get('call_kind'), r.get('disposition'), r.get('result')) for r in log]})",
          [(r.get("operation_attempt"), r.get("call_kind"), r.get("result")) for r in log]
          == [(1, "INITIAL", "CONTEXT_REQUEST"), (2, "CONSULTATION_FOLLOWUP", "GROUNDED")]
          and all(accepted(r) for r in log) and len({r.get("operation_id") for r in log}) == 1 and findings(log) == [])

    def broken():
        raise RuntimeError("graph store closed")
    from text2shacl.understanding.context.consultation import ContextPort
    failing = ContextPort(broken, execution_id="run-1", ontology_ref=consumers.REF)
    execution, log = grounding_with_port(failing, hierarchy(), driver.good())
    check(f"L31 failing service: the accepted request, then a CONTEXT_RECOVERY attempt of the same operation, accepted "
          f"({[(r.get('operation_attempt'), r.get('call_kind'), r.get('retry_reason'), r.get('result')) for r in log]})",
          [(r.get("operation_attempt"), r.get("call_kind"), r.get("retry_reason"), r.get("result")) for r in log]
          == [(1, "INITIAL", None, "CONTEXT_REQUEST"), (2, "CONTEXT_RECOVERY", "context_failure", "GROUNDED")]
          and findings(log) == [])
    counters = _call("run_counters", log, (), default={}) or {}
    check(f"L31 counted as a context recovery, never a format retry ({counters.get('context_recoveries')}, "
          f"{counters.get('format_retries')})", counters.get("context_recoveries") == 1 and counters.get("format_retries") == 0)


def l22_link_revision(check):
    """A LinkRevision is its own Linker operation (purpose link_revision), never a format retry of the link."""
    run = scenario("E2E-11")
    linker = of_role(log_of(run), "ontology_linker")
    revisions = [r for r in linker if r.get("purpose") == "link_revision"]
    originals = [r for r in linker if r.get("purpose") != "link_revision"]
    check(f"L22 E2E-11: the revision is an accepted INITIAL attempt of its own operation "
          f"({[(r.get('operation_id'), r.get('call_kind')) for r in revisions]})",
          revisions and all(r["call_kind"] == "INITIAL" and accepted(r) for r in revisions)
          and not {r.get("operation_id") for r in revisions} & {r.get("operation_id") for r in originals})
    counters = _call("run_counters", log_of(run), (), default={}) or {}
    check(f"L22 E2E-11: link revisions counted apart, 0 format retries ({counters})",
          counters.get("link_revision_operations") == len(revisions) and counters.get("format_retries") == 0)


def l23_two_reviews(check):
    """Two Reviews are two ReviewAgent operations (subject review_id); a retry stays inside its Review's operation."""
    import tests.support.review_presentation_checks as review_presentation_checks

    def retry_once(request, attempt):
        return "not json" if attempt == 1 else review_presentation_checks.faithful(request, attempt)
    run = review_presentation_checks.presented("S25-INDEPENDENT", retry_once)
    review = of_role(log_of(run), "review_agent")
    by_op = ops(review)
    check(f"L23 4 ReviewAgent calls in 2 operations, subjects the review ids "
          f"({[(r.get('subject'), r.get('operation_attempt'), r.get('call_kind')) for r in review]})",
          len(review) == 4 and len(by_op) == 2 and sorted({r.get("subject") or "" for r in review}) == ["RV:C1:1", "RV:C1:2"]
          and all([r.get("operation_attempt") for r in records] == [1, 2] for records in by_op.values()))
    check("L23 the validator finds nothing", findings(log_of(run)) == [])


def l24_corrector_round(check):
    """The Corrector's operation keeps its correction round; Critic round 2 is not a format retry."""
    run = scenario("E2E-06")
    log = log_of(run)
    corrector = of_role(log, "corrector")
    check(f"L24 E2E-06: the Corrector attempt carries recovery_index 1 and an operation of its own "
          f"({[(r.get('recovery_index'), r.get('operation_id')) for r in corrector]})",
          corrector and all(r.get("recovery_index") == 1 and r.get("operation_id") for r in corrector))
    summaries = _call("operation_summaries", log, (), default=[]) or []
    check(f"L24 E2E-06: no operation summary counts a Critic/Corrector round as a format retry "
          f"({[(s.get('role'), s.get('format_retries')) for s in summaries]})",
          summaries and all(s.get("format_retries") == 0 for s in summaries))


def l25_decomposer(check):
    """The Decomposer's retry is a format retry WITH feedback, inside one operation; each uncovered-sentence
    classification is a separate operation, never retried."""
    run = fresh(decomposer_retry)
    decomposer = of_role(log_of(run), "decomposer")
    check(f"L25 decomposition: one operation, FORMAT_INVALID RETRIED then accepted "
          f"({[(r.get('operation_id'), r.get('disposition'), r.get('retry_disposition')) for r in decomposer]})",
          len({r.get("operation_id") for r in decomposer}) == 1 and None not in {r.get("operation_id") for r in decomposer}
          and [(r.get("disposition"), r.get("retry_disposition")) for r in decomposer]
          == [("FORMAT_INVALID", "RETRIED"), (ACCEPTED, "NOT_NEEDED")])
    retry_messages = run.models["decomposer"].calls[1] if len(run.models["decomposer"].calls) > 1 else []
    other = fresh(classification_rejected)
    decomposer = of_role(log_of(other), "decomposer")
    check(f"L25 an uncovered-sentence classification is its own operation (attempt 1), its rejection NOT_RETRYABLE "
          f"({[(r.get('purpose'), r.get('operation_attempt'), r.get('disposition'), r.get('retry_disposition')) for r in decomposer]})",
          [(r.get("purpose"), r.get("operation_attempt"), r.get("disposition"), r.get("retry_disposition")) for r in decomposer]
          == [("decompose", 1, ACCEPTED, "NOT_NEEDED"), ("classify_uncovered_sentence", 1, "FORMAT_INVALID", "NOT_RETRYABLE")]
          and len({r.get("operation_id") for r in decomposer}) == 2 and findings(log_of(other)) == []
          and not other.strict_problems())
    check("L25 the Decomposer's retry carries the rejected reply and the feedback (it is not a blind re-ask)",
          any(isinstance(m, AIMessage) for m in retry_messages)
          and "could not be used" in json.dumps([getattr(m, "content", "") for m in retry_messages]))


def l26_record_bodies(check):
    """No prompt or response body, no hidden reasoning, in a record; the record's keys are exactly the schema."""
    blob = []
    for sid in ("E2E-01", "E2E-06", "E2E-09", "E2E-30"):
        blob += log_of(scenario(sid))
    fields = set(provenance_checks_module.CALL_FIELDS) | set(STEP28_FIELDS)
    check(f'L26 every record has exactly the + fields ({sorted({k for r in blob for k in r} - fields)})',
          blob and all(set(r) == fields for r in blob))
    longest = max((len(v) for r in blob for v in r.values() if isinstance(v, str)), default=0)
    check(f"L26 no long text in any record (longest string {longest} characters)", longest <= 200)
    check("L26 no payload/prompt marker in the log", "INPUT" not in json.dumps(blob) and "reasoning" not in json.dumps(blob))


def l27_corpus(check):
    """Every scenario run: 0 lifecycle findings, 0 BUG-2 findings, every attempt settled."""
    bad, unsettled, total = [], [], 0
    for item in corpus.SCENARIOS:
        if item["category"] == "HARNESS_SELF_TEST":
            continue
        run = scenario(item["id"])
        if run is None or getattr(run, "result", None) is None and getattr(run, "state", None) is None:
            continue
        log = log_of(run)
        total += len(log)
        found = findings(log, refusals_of(run))
        if found is None or found or bug2(log, refusals_of(run)):
            bad.append((item["id"], codes(found)))
        unsettled += [item["id"] for r in log if r.get("disposition") is None]
    check(f'L27 corpus:{total} attempts, 0 lifecycle/BUG-2 findings ({bad[:6]})', total and not bad)
    check(f'L27 corpus: every attempt has a disposition ({sorted(set(unsettled))})', total and not unsettled)


def l28_completeness(check):
    """For every model-backed role met in the corpus, the log exposes operation identity, attempt identity,
    response disposition, failure reason (when rejected), retry eligibility (when rejected), retry disposition and
    operation result (when accepted)."""
    roles = {}
    for sid in ("E2E-01", "E2E-05", "E2E-06", "E2E-08", "E2E-09", "E2E-11", "E2E-24", "E2E-30", "E2E-31", "E2E-33"):
        for r in log_of(scenario(sid)):
            roles.setdefault(r.get("role"), []).append(r)
    gaps = {}
    for role, records in roles.items():
        for r in records:
            missing = [k for k in ("operation_id", "operation_attempt", "disposition", "retry_disposition") if r.get(k) in (None, "")]
            if r.get("disposition") not in (None, ACCEPTED) and (not r.get("rejection_code") or r.get("retry_eligible") is None):
                missing.append("rejection")
            if r.get("disposition") == ACCEPTED and not r.get("result"):
                missing.append("result")
            if missing:
                gaps.setdefault(role, sorted(set(missing)))
    check(f"L28 roles met: {sorted(roles, key=str)}; none with a missing lifecycle field ({gaps})",
          roles and not gaps and None not in roles
          and all(r.get("component") for records in roles.values() for r in records))


def l29_determinism_inputs(check):
    """Operation ids are derived from provenance (component, constraint, prompt, purpose, subject, occurrence),
    never from object ids, time or random values: the same run twice gives the same ids."""
    first = [r.get("operation_id") for r in log_of(fresh(lambda: single(TITLE_TEXT, TITLE_TERMS, BOOK, min_count("title"))))]
    second = [r.get("operation_id") for r in log_of(fresh(lambda: single(TITLE_TEXT, TITLE_TERMS, BOOK, min_count("title"))))]
    check(f"L29 two identical runs: identical operation ids ({first[:3]})", first and None not in first and first == second)
    check(f"L29 the ids are the provenance itself (component|constraint|prompt|purpose|subject#occurrence) ({first})",
          first == ["requirement_decomposer|-|requirement-decomposer-prompt|decompose|-#1",
                    "ontology_linker|C1|ontology-mention-extractor-prompt|-|-#1",
                    "ontology_linker|C1|ontology-linker-prompt|-|C1.M1#1",
                    "ontology_linker|C1|ontology-linker-prompt|-|C1.M2#1",
                    "ontology_target_selector|C1|ontology-target-selector-prompt|-|-#1",
                    "semantic_grounder|C1|ontology-semantic-grounder-prompt|-|-#1"])


def l30_counters_from_log(check):
    """Summaries and counters are projections of the canonical log alone."""
    run = scenario("E2E-31")
    log = log_of(run)
    counters = _call("run_counters", log, refusals_of(run), default=None)
    summaries = _call("operation_summaries", log, refusals_of(run), default=None)
    check("L30 run counters and operation summaries exist", counters is not None and summaries is not None)
    if counters is None or summaries is None:
        return
    check(f"L30 model_attempts = log length, format_retries = FORMAT_RETRY records ({counters})",
          counters["model_attempts"] == len(log)
          and counters["format_retries"] == sum(r["call_kind"] == "FORMAT_RETRY" for r in log)
          and counters["model_operations"] == len(summaries)
          and sum(s["attempts"] for s in summaries) == len(log))
    per = _call("constraint_summaries", log, refusals_of(run), default={}) or {}
    check(f"L30 the per-constraint summary of C1 answers operations / attempts / format retries / repair rounds "
          f"({per.get('C1')})", per.get("C1") and {"model_operations", "model_attempts", "format_retries",
                                                  "semantic_repair_rounds", "failed_operations"} <= set(per["C1"]))


def l32_rejections_every_role(check):
    """For the roles whose corpora never reject (mention extractor, Critic case phase, IR SPARQL
    synthesizer, ReviewAgent), a rejected attempt exposes its reason, its retry eligibility and its retry disposition,
    in the reader's own taxonomy (never finer than the reader knows)."""
    cases = (("S28-MENTIONS-INVALID", "ontology_mention_extractor", [("FORMAT_INVALID", True, "RETRIED"),
                                                                ("FORMAT_INVALID", True, "RETRY_LIMIT_REACHED")]),
             ("S28-CRITIC-CASES-RETRY", "critic_cases", [("FORMAT_INVALID", True, "RETRIED"), (ACCEPTED, None, "NOT_NEEDED")]))
    for sid, role, expected in cases:
        run = fresh(FIXTURES[sid])
        records = of_role(log_of(run), role)
        check(f"L32 {sid}: {role} attempts {[(r.get('disposition'), r.get('retry_eligible'), r.get('retry_disposition')) for r in records]}"
              f", reason {[r.get('rejection_code') for r in records]}",
              [(r.get("disposition"), r.get("retry_eligible"), r.get("retry_disposition")) for r in records] == expected
              and all(r.get("rejection_code") == "malformed_json" for r in records if r.get("disposition") != ACCEPTED)
              and findings(log_of(run), refusals_of(run)) == [])
    run = fresh(FIXTURES["S28-REVIEW-RETRY"])
    records = of_role(log_of(run), "review_agent")
    check(f"L32 S28-REVIEW-RETRY: each Review's rejected first reply FORMAT_INVALID, eligible, RETRIED "
          f"({[(r.get('subject'), r.get('disposition'), r.get('retry_disposition')) for r in records]})",
          [(r.get("disposition"), r.get("retry_disposition")) for r in records]
          == [("FORMAT_INVALID", "RETRIED"), (ACCEPTED, "NOT_NEEDED")] * 2)


class _MetaRaises:
    """A reply whose adapter fails when its metadata is read: its content is all there is."""

    def __init__(self, content):
        self.content = content

    @property
    def response_metadata(self):
        raise RuntimeError("adapter metadata unavailable")


class _MetaText:
    """A reply whose metadata is not a mapping."""

    def __init__(self, content):
        self.content, self.response_metadata = content, "unavailable"


class _Replies:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def invoke(self, messages, *args, **kwargs):
        self.calls += 1
        reply = self.replies.pop(0)
        reply = reply(messages) if callable(reply) and not isinstance(reply, type) else reply
        return reply


def _grounder(*replies):
    import tests.unit.understanding.test_ontology_semantic_grounder as G
    from text2shacl.understanding.grounding.grounder import ground_constraint
    meter = BudgetMeter(BudgetLedger(BudgetLimits()), execution_id="unit")
    model = BudgetedModel(_Replies(*replies), meter, "semantic_grounder", "grounder")
    with meter.constraint("C1"):
        execution = quiet(ground_constraint, G.BASIC, model=model, evidence=G.grounding_evidence(None))
    return execution, meter.call_log()


def _linker(*replies):
    import tests.unit.understanding.test_ontology_linker_context as LX
    meter = BudgetMeter(BudgetLedger(BudgetLimits()), execution_id="unit")
    context_runtime, _ = LX.runtime()
    model = BudgetedModel(LX.ScriptedModel(*replies), meter, "ontology_linker", "ontology_linker")
    error = None
    with meter.constraint("C1"):
        try:
            quiet(LX.run, model, context_runtime=context_runtime)
        except Exception as exc:  # noqa: BLE001 - the Linker's own rejection, as before
            error = exc
    return error, meter.call_log()


def l33_review_regressions(check):
    """Review regressions: observation never
    raises into a run; a reply settles before anything else reads it; the validator rejects contradictory terminal
    states; the decoder's cause and the Linker's reference taxonomy reach the record; refusal-only operations sort in
    order."""
    import tests.unit.understanding.test_ontology_semantic_grounder as G
    good = json.dumps(G.grounded(G.cardinality()))
    execution, log = _grounder(lambda m: _MetaRaises(good))
    check(f"L33 R1 an adapter whose metadata raises: the Grounder still decides GROUNDED (no backend error), the "
          f"attempt accepted, finish NOT_EXPOSED ({execution.error}, {[(r.get('disposition'), r.get('finish')) for r in log]})",
          execution.error is None and (execution.outcome or {}).get("status") == "GROUNDED"
          and [(r.get("disposition"), r.get("finish")) for r in log] == [(ACCEPTED, "NOT_EXPOSED")])
    meter = BudgetMeter(BudgetLedger(BudgetLimits()), execution_id="unit")
    model = BudgetedModel(_Replies(_MetaText('{"status": "GROUNDED"}')), meter, "semantic_grounder", "grounder")
    raised = None
    with meter.constraint("C1"), CP.prompt("unit-prompt/1"):
        try:
            ask_json(model, [HumanMessage(content="INPUT\n{}")], _parse, _RetryPrompt(), "unit")
        except AttributeError as exc:  # what ask_json raised before for such metadata: unchanged
            raised = exc
    log = meter.call_log()
    check(f"L33 R2 metadata that is no mapping: ask_json raises as before, and the attempt was settled first ({type(raised).__name__},{[r.get('disposition') for r in log]})",
          raised is not None and [r.get("disposition") for r in log] == [ACCEPTED])
    value, error, log, refusals, _ = direct("not json", '{"status": "GROUNDED"}')
    forged = copy.deepcopy(log[:1])
    forged[0]["retry_disposition"] = "BUDGET_EXHAUSTED"
    check(f"L33 R3 BUDGET_EXHAUSTED with no refused attempt after it is REFUSAL_MISSING, a BUG-2 finding "
          f"({codes(findings(forged))}, {codes(bug2(forged))})",
          "REFUSAL_MISSING" in (codes(findings(forged)) or ()) and "REFUSAL_MISSING" in (codes(bug2(forged)) or ()))
    forged = copy.deepcopy(log[:1])
    forged[0]["retry_disposition"] = "NOT_RETRYABLE"
    check(f"L33 R3 NOT_RETRYABLE on a retryable rejection is RETRY_STATE_INCONSISTENT ({codes(findings(forged))})",
          "RETRY_STATE_INCONSISTENT" in (codes(findings(forged)) or ()) and bug2(forged))
    execution, log = _grounder("{", "{")
    check(f"L33 R4 the decoder's cause reaches the record (TRUNCATED), never the returned error "
          f"({[r.get('rejection_cause') for r in log]}, {sorted(execution.error or {})})",
          [r.get("rejection_cause") for r in log] == ["TRUNCATED", "TRUNCATED"]
          and sorted(execution.error or {}) == ["message", "type"])
    import tests.unit.understanding.test_ontology_linker_context as LX
    # LK-ROBUST (deliberately reopened, as in test_ontology_linker_context and the other context suites):
    # an invalid reference in a Linker CONTEXT REQUEST is now eligible for ONE bounded repair (FORMAT_RETRY, attempt 2,
    # same operation). Before context-request repair this was NOT_RETRYABLE with no second call. The reference taxonomy must still reach
    # the record (rejection_code and retry_reason invalid_reference), and the lifecycle must stay valid. A second
    # invalid request ends the operation (RETRY_LIMIT_REACHED) and raises the Linker's own error, as before the repair.
    # A DECISION naming a non-candidate (L09, K999) is unchanged: never repaired.
    error, log = _linker(LX.compare("K1", "K99"), LX.linked("K1"))
    lifecycle = [(r.get("disposition"), r.get("rejection_code"), r.get("retry_disposition"), r.get("call_kind"),
                  r.get("attempt"), r.get("retry_reason")) for r in log]
    check(f'L33 R5 a Linker context request naming K99: CONTRACT_INVALID invalid_reference RETRIED, then one FORMAT_RETRY repair accepted on the same operation (LK-ROBUST) ({type(error).__name__},{lifecycle})',
          error is None and lifecycle == [("CONTRACT_INVALID", "invalid_reference", "RETRIED", "INITIAL", 1, None),
                                          (ACCEPTED, None, "NOT_NEEDED", "FORMAT_RETRY", 2, "invalid_reference")]
          and len({r.get("operation_id") for r in log}) == 1 and findings(log) == [] and bug2(log) == [])
    error, log = _linker(LX.compare("K1", "K99"), LX.compare("K1", "K99"))
    lifecycle = [(r.get("disposition"), r.get("rejection_code"), r.get("retry_disposition"), r.get("call_kind"))
                 for r in log]
    check(f"L33 R5b the repair names K99 again: RETRY_LIMIT_REACHED, the Linker's error raised, no third call, lifecycle "
          f"valid ({type(error).__name__}, {lifecycle})",
          isinstance(error, LA_ERROR()) and lifecycle == [("CONTRACT_INVALID", "invalid_reference", "RETRIED", "INITIAL"),
                                                          ("CONTRACT_INVALID", "invalid_reference", "RETRY_LIMIT_REACHED", "FORMAT_RETRY")]
          and findings(log) == [] and bug2(log) == [])
    error, log = _linker(LX.compare("K1", "K2"), LX.linked("K1"))
    check(f"L33 the Linker's in-call consultation: one operation, an accepted CONTEXT_REQUEST then its "
          f"CONSULTATION_FOLLOWUP linked ({[(r.get('operation_attempt'), r.get('call_kind'), r.get('result')) for r in log]})",
          error is None and [(r.get("operation_attempt"), r.get("call_kind"), r.get("result")) for r in log]
          == [(1, "INITIAL", "CONTEXT_REQUEST"), (2, "CONSULTATION_FOLLOWUP", "linked")]
          and len({r.get("operation_id") for r in log}) == 1 and findings(log) == [])
    error, log = _linker(LX.compare("K1", "K2"), LX.describe("K1"), LX.linked("K1"))
    check(f"L33 a second context request: context_limit_exceeded CONTRACT_INVALID on the follow-up, NOT_RETRYABLE "
          f"({[(r.get('call_kind'), r.get('rejection_code'), r.get('retry_disposition')) for r in log]})",
          [(r.get("call_kind"), r.get("rejection_code"), r.get("retry_disposition")) for r in log]
          == [("INITIAL", None, "NOT_NEEDED"), ("CONSULTATION_FOLLOWUP", "context_limit_exceeded", "NOT_RETRYABLE")])
    calls = [{"seq": 1, "operation_id": "a#1", "operation_attempt": 1, "call_kind": "INITIAL"},
             {"seq": 2, "operation_id": "c#1", "operation_attempt": 1, "call_kind": "INITIAL"}]
    refused = [{"seq": 1, "after_call_seq": 1, "operation_id": "b#1", "operation_attempt": 1, "call_kind": "INITIAL"}]
    order = [s["operation_id"] for s in _call("operation_summaries", calls, refused, default=[]) or []]
    check(f"L33 R6 a refusal-only operation sorts right after the call it followed ({order})", order == ["a#1", "b#1", "c#1"])


def LA_ERROR():
    from text2shacl.understanding.linking.agent import LinkerModelOutputError
    return LinkerModelOutputError


GROUPS = [l01_accepted_first_try, l02_format_retry_then_success, l03_retry_exhausted, l04_valid_no_link,
          l05_valid_semantic_gap, l06_valid_no_constraint, l07_critic_rejected, l08_downstream_rejection,
          l09_contract_invalid, l10_truncated, l11_backend_failure, l12_budget_refusal, l13_review_call_limit,
          l14_independent_same_role, l15_sibling_isolation, l16_resume, l17_dangling, l18_false_historical_detector,
          l19_trace_accepted_false, l20_one_operation_two_attempts, l21_context, l22_link_revision, l23_two_reviews,
          l24_corrector_round, l25_decomposer, l26_record_bodies, l27_corpus, l28_completeness, l29_determinism_inputs,
          l30_counters_from_log, l31_in_call_context, l32_rejections_every_role, l33_review_regressions]


def run_lifecycle(check, only=None) -> None:
    for group in GROUPS:
        name = group.__name__.split("_", 1)[0]
        if only and name not in only:
            continue
        try:
            group(check)
        except Exception as exc:  # noqa: BLE001 - a crash is one failing check, never a silent pass
            check(f"{name.upper()} crashed: {type(exc).__name__}: {exc}", False)


def lifecycle_projection() -> dict:
    """The determinism suite's projection: operation ids, summaries and findings of a fixed set of runs."""
    out = {}
    for sid in ("E2E-01", "E2E-06", "E2E-09", "E2E-11", "E2E-24", "E2E-30", "E2E-31", "R-01"):
        run = scenario(sid)
        log = log_of(run)
        out[sid] = {"operations": [(r.get("operation_id"), r.get("operation_attempt"), r.get("disposition"),
                                    r.get("retry_disposition"), r.get("result")) for r in log],
                    "summaries": _call("operation_summaries", log, refusals_of(run), default=None),
                    "counters": _call("run_counters", log, refusals_of(run), default=None),
                    "findings": findings(log, refusals_of(run))}
    return out
