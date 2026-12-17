"""Mutations of the model-attempt lifecycle (test-only). Each mutation reintroduces one way the lifecycle can
lie — a semantic negative read as a rejected reply, a retry unlinked from its operation, a phantom call, a body in the
log, a detector that overfires, observability that changes behavior — and names the ``lifecycle_checks`` groups that
must kill it. Production is restored after each (context managers).
"""

from __future__ import annotations

import contextlib
import functools
import os
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))

from text2shacl.runtime import execution_budget as EB# noqa: E402
from text2shacl.inference.calls import lifecycle as LC# noqa: E402
from text2shacl.inference.calls import provenance as CP# noqa: E402
from text2shacl.understanding.linking import agent as LA# noqa: E402
from text2shacl.review import presentation as RP# noqa: E402
from text2shacl.workflows.full import workflow as SYS# noqa: E402
from text2shacl.inference import agent_io as SH# noqa: E402
from text2shacl.runtime.tracing import recorder as REC# noqa: E402

from tests.support.truncation_mutation_set import attr, everywhere  # noqa: E402


# -- helpers ------------------------------------------------------------------------------------------------------------

_ORIGINAL_SETTLE = CP.settle


def _settle_with(rewrite):
    """``settle`` whose (error, value) pass through ``rewrite(record, error, value) -> error`` first."""
    @functools.wraps(_ORIGINAL_SETTLE)
    def settle(error=None, *, value=None, retryable=False, final=False, result=None):
        record = CP.current_record()
        if record is not None and record.get("disposition") is None:
            error = rewrite(record, error, value)
            if error is not None and not retryable:
                retryable = error.get("type") in ("malformed_json", "invalid_schema")
        return _ORIGINAL_SETTLE(error, value=value, retryable=retryable, final=final, result=result)
    return attr(CP, "settle", settle)


def _after_settle(change):
    """``settle``, then ``change(record, error)`` on the record it settled."""
    @functools.wraps(_ORIGINAL_SETTLE)
    def settle(error=None, *, value=None, retryable=False, final=False, result=None):
        record = CP.current_record()
        _ORIGINAL_SETTLE(error, value=value, retryable=retryable, final=final, result=result)
        if record is not None:
            change(record, error)
    return attr(CP, "settle", settle)


def _semantic_rejected(code):
    def rewrite(record, error, value):
        if error is None and CP.result_code(value) == code:
            return {"type": "invalid_schema", "message": f"{code} read as unusable"}
        return error
    return _settle_with(rewrite)


def _component_rejected(component):
    def rewrite(record, error, value):
        if error is None and record.get("component") == component:
            return {"type": "invalid_reference", "message": "rejected for a downstream outcome"}
        return error
    return _settle_with(rewrite)


_ORIGINAL_CALL_RECORD = CP.call_record


def _record_change(change):
    """Every call record passed through ``change(record)`` when it is made."""
    @functools.wraps(_ORIGINAL_CALL_RECORD)
    def call_record(*args, **kwargs):
        record = _ORIGINAL_CALL_RECORD(*args, **kwargs)
        change(record)
        return record
    return everywhere(CP, "call_record", call_record)


_ORIGINAL_ATTEMPT = CP.attempt


def _attempt_rewrite(rewrite):
    """``attempt(number, kind, reason)`` called as ``rewrite(number, kind, reason) -> (number, kind, reason, extra)``
    says, ``extra`` frame fields added inside."""
    @contextlib.contextmanager
    def attempt(number, kind="INITIAL", reason=None):
        number, kind, reason, extra = rewrite(number, kind, reason)
        with _ORIGINAL_ATTEMPT(number, kind, reason):
            token = CP._FRAME.set(CP.MappingProxyType({**CP._FRAME.get(), **(extra or {})}))
            try:
                yield
            finally:
                CP._FRAME.reset(token)
    return attr(CP, "attempt", attempt)


_ORIGINAL_PROMPT = CP.prompt


def _prompt_rewrite(rewrite):
    """``prompt(version, purpose, subject)`` whose frame is then changed by ``rewrite(version, purpose, subject, frame)``."""
    @contextlib.contextmanager
    def prompt(version, *, purpose=None, subject=None):
        with _ORIGINAL_PROMPT(version, purpose=purpose, subject=subject):
            changes = rewrite(version, purpose, subject, CP._FRAME.get())
            if changes:
                token = CP._FRAME.set(CP.MappingProxyType({**CP._FRAME.get(), **changes}))
                try:
                    yield
                finally:
                    CP._FRAME.reset(token)
            else:
                yield
    return attr(CP, "prompt", prompt)


_METERS = []
_ORIGINAL_METER_INIT = EB.BudgetMeter.__init__


@contextlib.contextmanager
def _capturing_meters():
    def init(self, *args, **kwargs):
        _ORIGINAL_METER_INIT(self, *args, **kwargs)
        _METERS.append(self)
    with attr(EB.BudgetMeter, "__init__", init):
        try:
            yield
        finally:
            _METERS.clear()


@contextlib.contextmanager
def _stack(*managers):
    with contextlib.ExitStack() as stack:
        for manager in managers:
            stack.enter_context(manager)
        yield


# -- the mutations ------------------------------------------------------------------------------------------------------

def m_no_link_rejected():
    _original = LA._settle_linker

    def settle(exc=None, value=None):
        if exc is None and getattr(value, "outcome", None) == "no_link":
            exc = LA.LinkerModelOutputError("outcome", "no_link read as unusable")
        return _original(exc, value)
    return attr(LA, "_settle_linker", settle)


def m_semantic_gap_rejected():
    return _semantic_rejected("SEMANTIC_GAP")


def m_no_constraint_rejected():
    return _semantic_rejected("NO_CONSTRAINT")


def m_critic_rejected_invalid():
    return _component_rejected("constraint_critic")


@contextlib.contextmanager
def m_validator_rewrites_attempt():
    """A Validator's INVALID verdict rewrites the constraint's latest accepted attempt as a contract rejection."""
    original = SYS.FullWorkflow._validate

    @functools.wraps(original)
    def validate(self, state, *args, **kwargs):
        update = original(self, state, *args, **kwargs)
        for record in (update or {}).get("constraint_validations") or []:
            if record.get("status") == "INVALID" and _METERS:
                for call in reversed(_METERS[-1].calls):
                    if call.get("constraint_id") == record.get("constraint_id"):
                        call.update(disposition="CONTRACT_INVALID", rejection_code="validator", retry_eligible=False,
                                    retry_disposition="NOT_RETRYABLE")
                        break
        return update
    with _capturing_meters(), attr(SYS.FullWorkflow, "_validate", validate):
        yield


def m_corrector_downstream_rewrites():
    return _component_rejected("corrector")


def m_rejection_without_reason():
    return _after_settle(lambda record, error: record.update(rejection_code=None) if error is not None else None)


def m_retry_disposition_unresolved():
    """A retry made, and the rejection it answers never told so (its retry disposition left unresolved)."""
    @functools.wraps(_ORIGINAL_CALL_RECORD)
    def call_record(seq, component, constraint_id, role=None, counters=None):
        operation = CP._FRAME.get().get("operation")
        previous = operation.records[-1] if isinstance(operation, CP._Operation) and operation.records else None
        before = previous.get("retry_disposition") if previous is not None else "x"
        record = _ORIGINAL_CALL_RECORD(seq, component, constraint_id, role, counters)
        if previous is not None and before is None and previous.get("retry_disposition") in ("RETRIED", "CONTEXT_RECOVERY"):
            previous["retry_disposition"] = None
        return record
    return everywhere(CP, "call_record", call_record)


def m_format_retry_new_operation():
    return _attempt_rewrite(lambda n, k, r: (n, k, r, {"operation": CP._Operation()} if k == "FORMAT_RETRY" else None))


def m_attempt_index_resets():
    return _record_change(lambda record: record.update(operation_attempt=record["attempt"]))


def m_independent_ops_share_id():
    return _record_change(lambda record: record.update(operation_id=record["operation_id"].rsplit("|", 1)[0]))


def m_siblings_share_id():
    def change(record):
        parts = record["operation_id"].rpartition("#")[0].split("|")
        parts[1] = "-"
        record["operation_id"] = "|".join(parts)
    return _record_change(change)


def m_reviews_share_operation():
    shared = {}

    def rewrite(version, purpose, subject, frame):
        if version.startswith("review-agent-prompt"):
            return {"operation": shared.setdefault("op", CP._Operation()), "subject": None}
        return None
    return _prompt_rewrite(rewrite)


def _disposition_rewrite(rewrite):
    original = CP.disposition_of

    @functools.wraps(original)
    def disposition_of(code, finish):
        return rewrite(code, finish, original(code, finish))
    return attr(CP, "disposition_of", disposition_of)


def m_contract_invalid_accepted():
    return _disposition_rewrite(lambda code, finish, d: CP.ACCEPTED if d == "CONTRACT_INVALID" else d)


def m_truncated_accepted():
    return _disposition_rewrite(lambda code, finish, d: CP.ACCEPTED if d == "TRUNCATED_OUTPUT" else d)


def m_backend_accepted():
    original = CP.provider_outcome

    def provider_outcome(record, reply=None, error=None):
        original(record, reply, error)
        if error is not None:
            record.update(disposition=CP.ACCEPTED, rejection_code=None, retry_eligible=None, retry_disposition="NOT_NEEDED")
    return everywhere(CP, "provider_outcome", provider_outcome)


def m_budget_refusal_phantom_call():
    original = EB.BudgetMeter.record_refusal

    def record_refusal(self, component, constraint_id, role, signal):
        original(self, component, constraint_id, role, signal)
        self.record_call(component, constraint_id, role)  # a call record for a call never made
    return attr(EB.BudgetMeter, "record_refusal", record_refusal)


@contextlib.contextmanager
def m_call_limit_phantom_call():
    original = RP.present_reviews

    def present_reviews(*args, **kwargs):
        records = original(*args, **kwargs)
        for record in records:
            if record.get("failure_reason") == "CALL_LIMIT" and _METERS:
                with _METERS[-1].constraint(record["constraint_id"]), CP.prompt("review-agent-prompt/3",
                                                                              subject=record["review_id"]):
                    _METERS[-1].record_call("review_agent", record["constraint_id"], "review_agent")
        return records
    with _capturing_meters(), everywhere(RP, "present_reviews", present_reviews):
        yield


def m_retry_limit_not_recorded():
    def settle(error=None, *, value=None, retryable=False, final=False, result=None):
        if final and error is not None and retryable:
            retryable = False  # the limit read as a policy that allows none
        return _ORIGINAL_SETTLE(error, value=value, retryable=retryable, final=final, result=result)
    return attr(CP, "settle", settle)


def m_retry_reason_mismatch():
    return _attempt_rewrite(lambda n, k, r: (n, k, "other_reason" if k == "FORMAT_RETRY" else r, None))


def m_format_retry_without_rejection():
    return _attempt_rewrite(lambda n, k, r: (n, "FORMAT_RETRY" if k == "INITIAL" else k, r, None))


def m_accepted_marked_retryable():
    return _after_settle(lambda record, error: record.update(retry_eligible=True) if error is None else None)


def m_success_overwrites_failure():
    def settle(error=None, *, value=None, retryable=False, final=False, result=None):
        _ORIGINAL_SETTLE(error, value=value, retryable=retryable, final=final, result=result)
        operation = CP._FRAME.get().get("operation")
        if error is None and isinstance(operation, CP._Operation):
            for record in operation.records[:-1]:
                record.update(disposition=CP.ACCEPTED, rejection_code=None, rejection_cause=None, retry_eligible=None,
                              retry_disposition="NOT_NEEDED", result=operation.records[-1].get("result"))
    return attr(CP, "settle", settle)


def m_log_not_append_only():
    original = EB.BudgetMeter.call_log

    def call_log(self):
        log = original(self)
        decided = {r["operation_id"] for r in log if r.get("disposition") == CP.ACCEPTED}
        kept = [r for r in log if r.get("disposition") == CP.ACCEPTED or r.get("operation_id") not in decided]
        return [{**r, "seq": n} for n, r in enumerate(kept, 1)]
    return attr(EB.BudgetMeter, "call_log", call_log)


def m_summary_attempts_as_operations():
    original = LC.operation_summaries

    def operation_summaries(log, refusals=()):
        return [s for record in log for s in original([{**record, "operation_id": f"seq{record['seq']}"}], ())] + \
            [s for s in original([], refusals)]
    return everywhere(LC, "operation_summaries", operation_summaries)


def _counter_rewrite(rewrite):
    original = LC.run_counters

    def run_counters(log, refusals=()):
        return rewrite(original(log, refusals), log)
    return everywhere(LC, "run_counters", run_counters)


def m_correction_as_format_retry():
    return _counter_rewrite(lambda c, log: {**c, "format_retries": c["format_retries"] + sum(
        1 for r in log if r.get("component") == "corrector")})


def m_context_recovery_as_format_retry():
    return _attempt_rewrite(lambda n, k, r: (n, "FORMAT_RETRY" if k == "CONTEXT_RECOVERY" else k, r, None))


def m_link_revision_as_format_retry():
    def rewrite(version, purpose, subject, frame):
        return {"call_kind": "FORMAT_RETRY", "retry_reason": "invalid_schema"} if purpose == "link_revision" else None
    return _prompt_rewrite(rewrite)


def m_decomposer_reask_as_retry():
    shared = {}

    def rewrite(version, purpose, subject, frame):
        if version.startswith("requirement-decomposer-prompt"):
            operation = shared.setdefault("op", frame.get("operation"))
            return {"operation": operation, "purpose": "decompose",
                    **({"call_kind": "FORMAT_RETRY"} if purpose == "classify_uncovered_sentence" else {})}
        return None
    return _prompt_rewrite(rewrite)


def m_provider_retry_invented():
    original = CP.provider_outcome

    def provider_outcome(record, reply=None, error=None):
        original(record, reply, error)
        record["provider_retries"] = 0  # a count Text2SHACL cannot see
    return everywhere(CP, "provider_outcome", provider_outcome)


def m_finish_length_lost():
    return everywhere(CP, "normalized_finish", lambda reply: "NOT_EXPOSED")


def m_truncation_disposition_lost():
    return _disposition_rewrite(lambda code, finish, d: "FORMAT_INVALID" if d == "TRUNCATED_OUTPUT" else d)


def m_terminal_reason_missing():
    return _after_settle(lambda record, error: record.update(retry_disposition=None)
                         if record.get("retry_disposition") == "RETRY_LIMIT_REACHED" else None)


def _bug2_rewrite(extra):
    original = LC.bug2_findings

    def bug2_findings(log, refusals=()):
        return original(log, refusals) + [{"code": "BUG2_LEGACY", "seq": r.get("seq")} for r in extra(list(log or ()))]
    return everywhere(LC, "bug2_findings", bug2_findings)


def m_bug2_flags_no_link():
    return _bug2_rewrite(lambda log: [r for r in log if r.get("result") == "no_link"])


def m_bug2_flags_critic_rejected():
    def critic(log):
        return [r for r in log if r.get("component") == "constraint_critic"] if any(
            r.get("component") == "corrector" for r in log) else []
    return _bug2_rewrite(critic)


def m_bug2_flags_ready_core():
    def adjacency(log):  # the old recorder's flag: the next call has the same role
        return [r for r, n in zip(log, log[1:]) if n.get("role") == r.get("role") and n.get("call_kind") != "FORMAT_RETRY"]
    return _bug2_rewrite(adjacency)


def m_counters_drift():
    return _counter_rewrite(lambda c, log: {**c, "model_attempts": sum(1 for r in log
                                                                       if r.get("disposition") == CP.ACCEPTED)})


def m_prompt_body_in_record():
    original = EB.BudgetedModel.invoke

    def invoke(self, messages, *args, **kwargs):
        reply = original(self, messages, *args, **kwargs)
        if self._meter.calls:
            self._meter.calls[-1]["prompt"] = str([getattr(m, "content", m) for m in messages])
        return reply
    return attr(EB.BudgetedModel, "invoke", invoke)


def m_response_body_in_record():
    original = CP.provider_outcome

    def provider_outcome(record, reply=None, error=None):
        original(record, reply, error)
        if reply is not None:
            record["response"] = str(getattr(reply, "content", reply))
    return everywhere(CP, "provider_outcome", provider_outcome)


def m_operation_id_random():
    return _record_change(lambda record: record.update(operation_id=f"{record['operation_id']}~{uuid.uuid4().hex[:8]}"))


def m_operation_id_hashseed():
    return _record_change(lambda record: record.update(
        operation_id=f"{hash(record['operation_id']) & 0xffffffff:08x}#{record['operation_id'].rpartition('#')[2]}"))


def m_resume_duplicates_attempts():
    def init(self, *args, **kwargs):
        _ORIGINAL_METER_INIT(self, *args, **kwargs)
        if self.calls:
            self.calls = [*self.calls, *[{**dict(r), "seq": len(self.calls) + n} for n, r in enumerate(self.calls, 1)]]
    return attr(EB.BudgetMeter, "__init__", init)


def m_constraint_identity_missing():
    return _record_change(lambda record: record.update(constraint_id=None))


def m_role_missing():
    return _record_change(lambda record: record.update(role=None, component=None))


def m_prompt_version_missing():
    return _record_change(lambda record: record.update(prompt_version=None))


def m_review_retry_loses_review():
    return _attempt_rewrite(lambda n, k, r: (n, k, r, {"subject": None} if k == "FORMAT_RETRY" else None))


def m_linker_loses_mention():
    def rewrite(version, purpose, subject, frame):
        return {"subject": None} if version.startswith("ontology-linker") else None
    return _prompt_rewrite(rewrite)


def m_corrector_loses_round():
    return _record_change(lambda record: record.update(recovery_index=None))


@contextlib.contextmanager
def m_diagnostics_change_status():
    """A format retry the log shows makes the run REVIEW_REQUIRED (observability as a product authority)."""
    original = SYS.FullWorkflow._result

    def result(self, state, *args, **kwargs):
        out = original(self, state, *args, **kwargs)
        if LC.run_counters(state.get("model_call_log") or [])["format_retries"] and out.status == "READY":
            object.__setattr__(out, "status", "REVIEW_REQUIRED")
        return out
    with attr(SYS.FullWorkflow, "_result", result):
        yield


def m_diagnostics_change_calls():
    """Observability that asks the model once more after an accepted reply (an extra call)."""
    original = EB.BudgetedModel.invoke

    def invoke(self, messages, *args, **kwargs):
        reply = original(self, messages, *args, **kwargs)
        record = CP.current_record()
        if record is not None and record.get("operation_attempt") == 1 and record.get("role") == "grounder":
            self._model.invoke(messages, *args, **kwargs)
        return reply
    return attr(EB.BudgetedModel, "invoke", invoke)


# architecture-specific

def m_recorder_adjacency_restored():
    """The recorder's pre-``accepted``: False when the next call of the step has the same role."""
    original = REC.TraceRecorder._full

    def full(self, step_id, calls, capture):
        out = original(self, step_id, calls, capture)
        attempts = out.get("attempts") or []
        for index, attempt in enumerate(attempts):
            following = attempts[index + 1] if index + 1 < len(attempts) else None
            attempt["accepted"] = False if following and following["role"] == attempt["role"] else None
        return out
    return attr(REC.TraceRecorder, "_full", full)


def m_refusals_not_persisted():
    return attr(EB.BudgetMeter, "refusal_log", lambda self: [])


def m_context_recovery_unsettled():
    original = CP.call_record

    def call_record(seq, component, constraint_id, role=None, counters=None):
        frame = CP._FRAME.get()
        operation = frame.get("operation")
        record = original(seq, component, constraint_id, role, counters)
        if frame.get("call_kind") == "CONTEXT_RECOVERY" and isinstance(operation, CP._Operation) and operation.records:
            operation.records[-1]["retry_disposition"] = None if operation.records[-1].get("disposition") != CP.ACCEPTED \
                else operation.records[-1]["retry_disposition"]
            operation.records[-1]["result"] = "GROUNDED"  # the request it answered forgotten
        return record
    return everywhere(CP, "call_record", call_record)


def m_resume_reuses_operation_ids():
    def init(self, *args, **kwargs):
        _ORIGINAL_METER_INIT(self, *args, **kwargs)
        self.operations = {}
    return attr(EB.BudgetMeter, "__init__", init)


def m_ask_json_settles_nothing():
    original = SH.ask_json

    @functools.wraps(original)
    def ask_json(*args, **kwargs):
        with attr(CP, "settle", lambda *a, **k: None):
            return original(*args, **kwargs)
    return everywhere(SH, "ask_json", ask_json)


# review regressions: each reverts one fix

def m_metadata_read_unguarded():
    def provider_outcome(record, reply=None, error=None):
        if error is not None:
            return _ORIGINAL_PROVIDER(record, reply, error)
        record["provider_result"] = "REPLY"
        metadata = getattr(reply, "response_metadata", None)  # unguarded: an adapter failure escapes into the run
        record["finish"] = "COMPLETE" if isinstance(metadata, dict) and metadata.get("finish_reason") else "NOT_EXPOSED"
    return everywhere(CP, "provider_outcome", provider_outcome)


_ORIGINAL_PROVIDER = CP.provider_outcome


def m_validator_trusts_terminal_labels():
    original = LC.validate_model_attempt_lifecycle

    def validate(log, refusals=()):
        return [f for f in original(log, refusals) if f["code"] not in ("REFUSAL_MISSING", "RETRY_STATE_INCONSISTENT")]
    return everywhere(LC, "validate_model_attempt_lifecycle", validate)


def m_grounder_cause_dropped():
    from text2shacl.understanding.grounding import grounder as G
    original = G._Invalid.__init__

    def init(self, error_type, message, cause=None):
        original(self, error_type, message)
    return attr(G._Invalid, "__init__", init)


def m_linker_reference_code_dropped():
    original = LA.LinkerModelOutputError.__init__

    def init(self, field, message, code=None, cause=None):
        original(self, field, message, None if code == "invalid_reference" else code, cause)
    return attr(LA.LinkerModelOutputError, "__init__", init)


def m_refusal_sorted_late():
    def first_seq(attempts):
        calls = [r.get("seq") or 0 for kind, r in attempts if kind == "call"]
        return (min(calls), 0, 0) if calls else (min((r.get("after_call_seq") or 0) for _, r in attempts) + 1, 1, 0)
    return attr(LC, "_first_seq", first_seq)


MUTATIONS = {
    "M01_no_link_read_as_rejected": (m_no_link_rejected, ["l04"]),
    "M02_semantic_gap_read_as_rejected": (m_semantic_gap_rejected, ["l05"]),
    "M03_no_constraint_read_as_rejected": (m_no_constraint_rejected, ["l06"]),
    "M04_critic_reply_read_as_invalid": (m_critic_rejected_invalid, ["l07"]),
    "M05_validator_rewrites_attempt": (m_validator_rewrites_attempt, ["l08"]),
    "M06_corrector_downstream_rewrites_attempt": (m_corrector_downstream_rewrites, ["l08"]),
    "M07_rejection_without_reason": (m_rejection_without_reason, ["l02", "l17"]),
    "M08_retry_disposition_unresolved": (m_retry_disposition_unresolved, ["l02"]),
    "M09_format_retry_not_linked_to_operation": (m_format_retry_new_operation, ["l02"]),
    "M10_attempt_index_resets_in_operation": (m_attempt_index_resets, ["l31"]),
    "M11_independent_operations_share_id": (m_independent_ops_share_id, ["l14"]),
    "M12_sibling_constraints_share_id": (m_siblings_share_id, ["l15"]),
    "M13_two_reviews_share_operation": (m_reviews_share_operation, ["l23"]),
    "M14_contract_invalid_marked_accepted": (m_contract_invalid_accepted, ["l09"]),
    "M15_truncated_marked_accepted": (m_truncated_accepted, ["l10"]),
    "M16_backend_failure_marked_accepted": (m_backend_accepted, ["l11"]),
    "M17_budget_refusal_phantom_call": (m_budget_refusal_phantom_call, ["l12"]),
    "M18_call_limit_phantom_call": (m_call_limit_phantom_call, ["l13"]),
    "M19_retry_limit_not_recorded": (m_retry_limit_not_recorded, ["l03"]),
    "M20_retry_reason_mismatch": (m_retry_reason_mismatch, ["l02"]),
    "M21_format_retry_without_prior_rejection": (m_format_retry_without_rejection, ["l27"]),
    "M22_accepted_first_attempt_retryable": (m_accepted_marked_retryable, ["l01"]),
    "M23_success_overwrites_failed_attempt": (m_success_overwrites_failure, ["l02"]),
    "M24_log_not_append_only": (m_log_not_append_only, ["l02"]),
    "M25_summary_counts_attempts_as_operations": (m_summary_attempts_as_operations, ["l20"]),
    "M26_correction_counted_as_format_retry": (m_correction_as_format_retry, ["l07"]),
    "M27_context_recovery_counted_as_format_retry": (m_context_recovery_as_format_retry, ["l31"]),
    "M28_link_revision_counted_as_format_retry": (m_link_revision_as_format_retry, ["l22"]),
    "M29_decomposer_reask_misclassified": (m_decomposer_reask_as_retry, ["l25"]),
    "M30_provider_retry_invented": (m_provider_retry_invented, ["l11"]),
    "M31_finish_length_lost": (m_finish_length_lost, ["l10"]),
    "M32_truncated_json_loses_disposition": (m_truncation_disposition_lost, ["l10"]),
    "M33_terminal_reason_missing_after_retry": (m_terminal_reason_missing, ["l03"]),
    "M34_bug2_flags_valid_no_link": (m_bug2_flags_no_link, ["l04"]),
    "M35_bug2_flags_critic_rejected": (m_bug2_flags_critic_rejected, ["l07"]),
    "M36_bug2_flags_ready_core": (m_bug2_flags_ready_core, ["l18"]),
    "M37_counters_drift_from_log": (m_counters_drift, ["l30"]),
    "M38_prompt_body_in_record": (m_prompt_body_in_record, ["l26"]),
    "M39_response_body_in_record": (m_response_body_in_record, ["l26"]),
    "M40_operation_id_nondeterministic": (m_operation_id_random, ["l29"]),
    "M41_operation_id_hash_dependent": (m_operation_id_hashseed, ["l29"]),
    "M42_resume_duplicates_attempts": (m_resume_duplicates_attempts, ["l16"]),
    "M43_constraint_identity_missing": (m_constraint_identity_missing, ["l15"]),
    "M44_role_component_missing": (m_role_missing, ["l28"]),
    "M45_prompt_version_missing": (m_prompt_version_missing, ["l27"]),
    "M46_review_retry_loses_review_id": (m_review_retry_loses_review, ["l23"]),
    "M47_linker_loses_mention_identity": (m_linker_loses_mention, ["l14"]),
    "M48_corrector_loses_correction_round": (m_corrector_loses_round, ["l24"]),
    "M49_diagnostics_change_status": (m_diagnostics_change_status, ["l02"]),
    "M50_diagnostics_change_model_calls": (m_diagnostics_change_calls, ["l01"]),
    # architecture-specific
    "M51_recorder_adjacency_flag_restored": (m_recorder_adjacency_restored, ["l18"]),
    "M52_refusals_not_persisted": (m_refusals_not_persisted, ["l12"]),
    "M53_context_recovery_unexplained": (m_context_recovery_unsettled, ["l31"]),
    "M54_resume_reuses_operation_ids": (m_resume_reuses_operation_ids, ["l16"]),
    "M55_ask_json_settles_nothing": (m_ask_json_settles_nothing, ["l27"]),
    # review regressions
    "M56_metadata_read_raises_into_run": (m_metadata_read_unguarded, ["l33"]),
    "M57_validator_trusts_terminal_labels": (m_validator_trusts_terminal_labels, ["l33"]),
    "M58_grounder_decoder_cause_dropped": (m_grounder_cause_dropped, ["l33"]),
    "M59_linker_context_reference_mislabelled": (m_linker_reference_code_dropped, ["l33"]),
    "M60_refusal_only_operation_sorted_late": (m_refusal_sorted_late, ["l33"]),
}
