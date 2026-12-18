"""Model-call provenance: for every call a run's model actually receives, which prompt it was asked with, which
attempt of its decision it was, and why it was asked again. Observational only.

An agent states the prompt of a decision (``prompt``) around the calls that decision makes; a loop that asks again states
the attempt and its kind (``attempt``) around each call. The run's budgeted model (``execution_budget.BudgetedModel``),
the one place every call of a run passes, reads that frame when it charges the call and appends one record to the
run's call log (``BudgetMeter.calls``), which the state keeps as ``model_call_log``.

Nothing reads a frame to decide anything: a frame changes no message, no reply, no retry and no budget. Outside a run
(an agent called directly, a model that is not budgeted) a frame is set and read by nobody. A record holds identifiers
and codes only — never a prompt body, a reply, a credential or any evaluation material.

Call kinds (``call_kind``), never conflated:

* ``INITIAL``: the first call of a decision;
* ``FORMAT_RETRY``: the same decision asked again because its reply was unusable (``retry_reason``: the reader's error
  code of the reply before, e.g. ``malformed_json``, ``invalid_schema``, ``invalid_reference``);
* ``CONSULTATION_FOLLOWUP``: the decision asked again with the answer of the Ontology Context request it made — a new
  decision over more evidence, not a retry;
* ``CONTEXT_RECOVERY``: the decision asked again from the start, without Context, after the Context request failed.

A semantic round (a context expansion round, a correction round) is the orchestrator's, recorded beside the call
(``context_round``, ``recovery_index``), never counted as a retry.

Attempt lifecycle. Every ``prompt`` frame is one logical
OPERATION (one decision): its calls share an ``operation_id`` (component, constraint, prompt name, purpose, subject and
the occurrence of that key in the run: deterministic, never an object id, a time or a random value) and are numbered
``operation_attempt`` 1..n (``attempt`` stays the format-attempt number inside one phase). Each record then
says what came of ITS attempt, written once and never by a later attempt:

* ``provider_result``: ``REPLY`` or ``BACKEND_FAILURE`` (the backend raised; what a provider retries inside one call is
  not seen); ``finish``: ``COMPLETE`` / ``LENGTH`` / ``OTHER`` / ``NOT_EXPOSED`` (the provider's finish reason, normalized;
  None without a reply);
* ``disposition``: how the reply was judged by the reader that consumed it — ``RESPONSE_ACCEPTED`` or why not
  (``FORMAT_INVALID``, ``SCHEMA_INVALID``, ``CONTRACT_INVALID``, ``TRUNCATED_OUTPUT``, ``BACKEND_FAILURE``), with the
  reader's own ``rejection_code`` / ``rejection_cause``. An accepted reply may be a negative semantic answer (no_link,
  SEMANTIC_GAP, NO_CONSTRAINT, a Critic's REJECTED): ``result`` is that answer's code, and what later rejects an accepted
  reply (a Validator, the Critic, frozen cases) never touches the record;
* ``retry_eligible`` (rejected attempts only): whether the reader's policy in force allowed another attempt for that
  rejection; ``retry_disposition``: ``NOT_NEEDED`` (accepted), ``RETRIED`` (a FORMAT_RETRY followed), ``CONTEXT_RECOVERY``
  (a context recovery followed), ``NOT_RETRYABLE``, ``RETRY_LIMIT_REACHED``, ``BUDGET_EXHAUSTED`` (the retry was asked and
  refused: no call was made, and a refusal record says so).

A call the budget refuses is never a call record: it is a REFUSAL record (``BudgetMeter.refusals``). All of it is
written by the call sites' readers through ``settle`` and by ``BudgetedModel`` — observation only: nothing reads it to
decide a retry, a result, a route, a Review or a status.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from types import MappingProxyType
from typing import Any, Dict, Iterator, List, Literal, Mapping, Optional, TypedDict, get_args

CallKind = Literal["INITIAL", "FORMAT_RETRY", "CONSULTATION_FOLLOWUP", "CONTEXT_RECOVERY"]
CALL_KINDS = get_args(CallKind)

# How one attempt's reply was judged (the reader's, never an evaluation's), and what came of a rejection.
Disposition = Literal["RESPONSE_ACCEPTED", "FORMAT_INVALID", "SCHEMA_INVALID", "CONTRACT_INVALID", "TRUNCATED_OUTPUT",
                      "BACKEND_FAILURE"]
DISPOSITIONS = get_args(Disposition)
ACCEPTED = "RESPONSE_ACCEPTED"
RetryDisposition = Literal["NOT_NEEDED", "RETRIED", "CONTEXT_RECOVERY", "NOT_RETRYABLE", "RETRY_LIMIT_REACHED",
                           "BUDGET_EXHAUSTED"]
RETRY_DISPOSITIONS = get_args(RetryDisposition)
Finish = Literal["COMPLETE", "LENGTH", "OTHER", "NOT_EXPOSED"]
FINISHES = get_args(Finish)
# The provider finish reasons, as Text2SHACL's backends report them, normalized: never a semantic authority.
_LENGTH_FINISH = {"length", "max_tokens", "max_output_tokens", "model_length", "max_tokens_reached"}
_COMPLETE_FINISH = {"stop", "end_turn", "stop_sequence", "eos", "eos_token", "complete", "completed", "tool_calls"}
# The reader codes whose class is fixed: the rest a reader reports are contract rejections (its own taxonomy, never
# made finer than it is).
MALFORMED, SCHEMA, BACKEND = "malformed_json", "invalid_schema", "backend"
CALL_FIELDS_STEP24 = ("seq", "component", "role", "constraint_id", "node", "prompt_name", "prompt_version", "purpose",
                      "call_kind", "attempt", "retry_reason", "context_round", "recovery_index")
LIFECYCLE_FIELDS = ("operation_id", "operation_attempt", "subject", "provider_result", "finish", "disposition",
                    "rejection_code", "rejection_cause", "result", "retry_eligible", "retry_disposition")

_EMPTY: Mapping[str, Any] = MappingProxyType({})
_FRAME: ContextVar[Mapping[str, Any]] = ContextVar("text2shacl_model_call_frame", default=_EMPTY)


class ModelCallRecord(TypedDict):
    """One call a run's model received, in the run's order (``seq``, 1-based, run-local and deterministic)."""

    seq: int
    # The budget component the call was charged to (``semantic_grounder``, ``ontology_linker``, ...).
    component: str
    # The model role the call was made with (``grounder``, ``ontology_mention_extractor``, ``critic_cases``, ...).
    role: Optional[str]
    constraint_id: Optional[str]
    # The workflow node the call was made in (None outside a node).
    node: Optional[str]
    # The prompt's name and its version (``<name>/<n>``); None only for a call no agent stated (a defect to report).
    prompt_name: Optional[str]
    prompt_version: Optional[str]
    # What the call was for, when one prompt serves several decisions (e.g. ``classify_uncovered_sentence``).
    purpose: Optional[str]
    call_kind: CallKind
    # 1-based within the decision's format attempts: attempt 1, then attempt 2 (its retry 1), ...
    attempt: int
    retry_reason: Optional[str]
    # The orchestrator's semantic rounds the call was made in (None: not in one).
    context_round: Optional[int]
    recovery_index: Optional[int]
    # The operation and this attempt's place in it, and what came of the attempt.
    operation_id: Optional[str]
    operation_attempt: int
    # What the operation is about when one prompt serves several independent decisions in one constraint: the mention
    # (``C1.M2``), the Review (``RV:C1:1``), ... None otherwise.
    subject: Optional[str]
    provider_result: Optional[str]
    finish: Optional[str]
    disposition: Optional[str]
    rejection_code: Optional[str]
    rejection_cause: Optional[str]
    result: Optional[str]
    retry_eligible: Optional[bool]
    retry_disposition: Optional[str]


class _Operation:
    """One ``prompt`` frame's decision: its id (given by the run's call log at its first call or refusal) and the
    records of its attempts, in order. Mutable, and only ever reached through the frame it belongs to."""

    __slots__ = ("operation_id", "records", "requested")

    def __init__(self):
        self.operation_id: Optional[str] = None
        self.records: List[Dict[str, Any]] = []
        self.requested = 0  # attempts asked of the budget (made or refused)


def _frame(**fields) -> Iterator[None]:
    token = _FRAME.set(MappingProxyType({**_FRAME.get(), **fields}))
    try:
        yield
    finally:
        _FRAME.reset(token)


def prompt_name_of(version: str) -> str:
    """The prompt's name in a ``<name>/<n>`` version string (the version itself when it has no ``/``)."""
    return version.rsplit("/", 1)[0]


@contextmanager
def prompt(version: str, *, purpose: Optional[str] = None, subject: Optional[str] = None) -> Iterator[None]:
    """The calls made inside are one decision (one operation) asked with the prompt ``version``
    (``<name>/<n>``): its first call is attempt 1, INITIAL, unless an ``attempt`` frame inside says otherwise.
    ``subject``: what the decision is about when the same prompt serves independent decisions of one constraint (the
    mention, the Review), so that they are never read as retries of one another."""
    if not isinstance(version, str) or not version:
        raise ValueError("a prompt version is a non-empty string")
    yield from _frame(prompt_name=prompt_name_of(version), prompt_version=version, purpose=purpose,
                      call_kind="INITIAL", attempt=1, retry_reason=None, subject=subject, operation=_Operation())


@contextmanager
def attempt(number: int, kind: CallKind = "INITIAL", reason: Optional[str] = None) -> Iterator[None]:
    """The call made inside is attempt ``number`` (1-based) of the current decision, of ``kind``; ``reason``: the error
    code that made a FORMAT_RETRY (or a CONTEXT_RECOVERY) necessary."""
    if kind not in CALL_KINDS:
        raise ValueError(f"{kind!r} is no call kind ({', '.join(CALL_KINDS)})")
    if not isinstance(number, int) or isinstance(number, bool) or number < 1:
        raise ValueError("an attempt number is a positive integer")
    yield from _frame(call_kind=kind, attempt=number, retry_reason=reason)


@contextmanager
def orchestration(**fields) -> Iterator[None]:
    """The orchestrator's own facts about the calls made inside: ``node``, ``context_round``, ``recovery_index``."""
    unknown = set(fields) - {"node", "context_round", "recovery_index"}
    if unknown:
        raise ValueError(f"unknown orchestration fields: {sorted(unknown)}")
    yield from _frame(**fields)


def current() -> Mapping[str, Any]:
    """The frame in force (read-only)."""
    return _FRAME.get()


def operation_key(component: str, constraint_id: Optional[str], prompt_name: Optional[str], purpose: Optional[str],
                  subject: Optional[str]) -> str:
    """The provenance an operation id is derived from (its occurrence in the run is appended: ``<key>#<n>``)."""
    return "|".join(str(part) if part is not None else "-"
                    for part in (component, constraint_id, prompt_name, purpose, subject))


def occurrences(records) -> Dict[str, int]:
    """How many operations of each key a run's records (calls and refusals) already hold: a resumed run goes on from
    there, so an operation id is never reused, and a decision recomputed after a resume is visibly a new occurrence."""
    seen: Dict[str, set] = {}
    for record in records or ():
        op = record.get("operation_id") if isinstance(record, Mapping) else None
        if isinstance(op, str) and "#" in op:
            key, _, number = op.rpartition("#")
            seen.setdefault(key, set()).add(number)
    return {key: len(numbers) for key, numbers in seen.items()}


def _operation(frame) -> "_Operation":
    operation = frame.get("operation")
    return operation if isinstance(operation, _Operation) else _Operation()  # a call no agent stated: its own operation


def _identify(operation: "_Operation", frame, component, constraint_id, counters: Dict[str, int]) -> None:
    if operation.operation_id is None:
        key = operation_key(component, constraint_id, frame.get("prompt_name"), frame.get("purpose"), frame.get("subject"))
        counters[key] = counters.get(key, 0) + 1
        operation.operation_id = f"{key}#{counters[key]}"


def call_record(seq: int, component: str, constraint_id: Optional[str], role: Optional[str] = None,
                counters: Optional[Dict[str, int]] = None) -> ModelCallRecord:
    """The record of the call being charged now, from the frame in force. ``counters``: the run's operation
    occurrences (``BudgetMeter``), which the first call of an operation advances. The record joins its operation; a
    rejection of the attempt before it that was waiting for its retry is settled by what this call is."""
    frame = _FRAME.get()
    operation = _operation(frame)
    _identify(operation, frame, component, constraint_id, counters if counters is not None else {})
    kind = frame.get("call_kind") or "INITIAL"
    if operation.records:
        previous = operation.records[-1]
        if previous.get("retry_eligible") is True and previous.get("retry_disposition") is None:
            if kind == "FORMAT_RETRY":
                previous["retry_disposition"] = "RETRIED"
            elif kind == "CONTEXT_RECOVERY":
                previous["retry_disposition"] = "CONTEXT_RECOVERY"
    operation.requested += 1
    record: ModelCallRecord = {
        "seq": seq, "component": component, "role": role or component, "constraint_id": constraint_id,
        "node": frame.get("node"), "prompt_name": frame.get("prompt_name"), "prompt_version": frame.get("prompt_version"),
        "purpose": frame.get("purpose"), "call_kind": kind, "attempt": frame.get("attempt") or 1,
        "retry_reason": frame.get("retry_reason"), "context_round": frame.get("context_round"),
        "recovery_index": frame.get("recovery_index"),
        "operation_id": operation.operation_id, "operation_attempt": operation.requested,
        "subject": frame.get("subject"), "provider_result": None, "finish": None, "disposition": None,
        "rejection_code": None, "rejection_cause": None, "result": None, "retry_eligible": None,
        "retry_disposition": None}
    return record


def attach(record: Dict[str, Any]) -> None:
    """``record`` (the run's own dict, in its call log) is the current operation's latest attempt: what ``settle`` and
    the provider's outcome write to. A call no agent stated (no ``prompt`` frame) is an operation of its own that no
    reader settles: the lifecycle validator reports it."""
    operation = _FRAME.get().get("operation")
    if isinstance(operation, _Operation):
        operation.records.append(record)


def current_record() -> Optional[Dict[str, Any]]:
    """The latest attempt record of the operation in force (None outside one, or before its first call)."""
    operation = _FRAME.get().get("operation")
    return operation.records[-1] if isinstance(operation, _Operation) and operation.records else None


def refusal_record(seq: int, after_seq: int, component: str, constraint_id: Optional[str], role: Optional[str],
                   signal: Optional[Mapping[str, Any]], counters: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """The record of an attempt the budget refused (no call was made): which operation and attempt it would have been.
    A rejection waiting for this retry is settled ``BUDGET_EXHAUSTED``."""
    frame = _FRAME.get()
    operation = _operation(frame)
    _identify(operation, frame, component, constraint_id, counters if counters is not None else {})
    if operation.records:
        previous = operation.records[-1]
        if previous.get("retry_eligible") is True and previous.get("retry_disposition") is None:
            previous["retry_disposition"] = "BUDGET_EXHAUSTED"
    operation.requested += 1
    signal = signal or {}
    return {"seq": seq, "after_call_seq": after_seq, "operation_id": operation.operation_id,
            "operation_attempt": operation.requested, "component": component, "role": role or component,
            "constraint_id": constraint_id, "node": frame.get("node"), "prompt_version": frame.get("prompt_version"),
            "purpose": frame.get("purpose"), "subject": frame.get("subject"),
            "call_kind": frame.get("call_kind") or "INITIAL", "attempt": frame.get("attempt") or 1,
            "retry_reason": frame.get("retry_reason"), "reason": "BUDGET_EXHAUSTED",
            "scope": signal.get("scope"), "resource": signal.get("resource")}


def normalized_finish(reply) -> str:
    """The provider's finish reason of ``reply``, normalized (``NOT_EXPOSED`` when it gives none, or when reading it
    fails: observation never raises into a run)."""
    try:
        metadata = getattr(reply, "response_metadata", None)
    except Exception:
        return "NOT_EXPOSED"
    reason = metadata.get("finish_reason") if isinstance(metadata, Mapping) else None
    if reason is None and isinstance(metadata, Mapping):
        reason = metadata.get("stop_reason")
    if not isinstance(reason, str) or not reason:
        return "NOT_EXPOSED"
    lowered = reason.strip().lower()
    if lowered in _LENGTH_FINISH:
        return "LENGTH"
    return "COMPLETE" if lowered in _COMPLETE_FINISH else "OTHER"


def provider_outcome(record: Dict[str, Any], reply=None, error: Optional[BaseException] = None) -> None:
    """What the backend gave for ``record``'s call. A backend failure is also the attempt's disposition: Text2SHACL never asks
    a failed call again (whatever a provider retries inside one call is not seen)."""
    if error is not None:
        record["provider_result"] = "BACKEND_FAILURE"
        if record.get("disposition") is None:
            record.update(disposition="BACKEND_FAILURE", rejection_code=BACKEND, rejection_cause=type(error).__name__,
                          retry_eligible=False, retry_disposition="NOT_RETRYABLE")
        return
    record["provider_result"] = "REPLY"
    try:
        record["finish"] = normalized_finish(reply)
    except Exception:  # observation never raises into a run
        record["finish"] = "NOT_EXPOSED"


def disposition_of(code: Optional[str], finish: Optional[str]) -> str:
    """The class of a reader's rejection code (``RESPONSE_ACCEPTED`` for none)."""
    if code is None:
        return ACCEPTED
    if code == BACKEND:
        return "BACKEND_FAILURE"
    if code == MALFORMED:
        return "TRUNCATED_OUTPUT" if finish == "LENGTH" else "FORMAT_INVALID"
    return "SCHEMA_INVALID" if code == SCHEMA else "CONTRACT_INVALID"


def result_code(value) -> str:
    """A short code for what an accepted reply answered (its status / outcome; a context request), never its body."""
    if hasattr(value, "request_type"):
        return "CONTEXT_REQUEST"
    for name in ("status", "outcome"):
        found = value.get(name) if isinstance(value, Mapping) else getattr(value, name, None)
        if isinstance(found, str) and found:
            return found
    return "VALUE"


def settle(error: Optional[Mapping[str, Any]] = None, *, value=None, retryable: bool = False, final: bool = False,
           result: Optional[str] = None) -> None:
    """The reader's judgment of the current operation's latest attempt, written once: ``error`` None (accepted,
    ``value`` the reply read, ``result`` its code if given) or the reader's error ``{"type", "message", "cause"?}``;
    ``retryable``: the policy in force allows another attempt for it; ``final``: none is left (the retry limit). A retry
    that is allowed and left is settled by the next call (``RETRIED`` / ``CONTEXT_RECOVERY``) or its refusal
    (``BUDGET_EXHAUSTED``). Outside an operation, or with no unsettled attempt, nothing happens."""
    operation = _FRAME.get().get("operation")
    if not isinstance(operation, _Operation) or not operation.records:
        return
    record = operation.records[-1]
    if record.get("disposition") is not None:
        return
    if error is None:
        record.update(disposition=ACCEPTED, result=result or result_code(value), retry_disposition="NOT_NEEDED")
        return
    code = str(error.get("type") or SCHEMA)
    cause = error.get("cause")
    record.update(disposition=disposition_of(code, record.get("finish")), rejection_code=code,
                  rejection_cause=str(cause) if cause else None, retry_eligible=bool(retryable))
    if not retryable:
        record["retry_disposition"] = "NOT_RETRYABLE"
    elif final:
        record["retry_disposition"] = "RETRY_LIMIT_REACHED"


def calls_by(log: List[Mapping[str, Any]], key: str = "role") -> Dict[str, int]:
    """How many calls each role (or ``component``) received (a view of the log, for reports and checks)."""
    counted: Dict[str, int] = {}
    for record in log or ():
        counted[record[key]] = counted.get(record[key], 0) + 1
    return counted


def format_retries(log: List[Mapping[str, Any]], role: Optional[str] = None) -> int:
    """How many FORMAT_RETRY calls the log holds (of one role, when given)."""
    return sum(1 for r in log or () if r["call_kind"] == "FORMAT_RETRY" and (role is None or r["role"] == role))


def decision_attempts(calls: List[Mapping[str, Any]]) -> Optional[dict]:
    """A compact summary of the calls one agent made for one decision: how many, how many format retries and why, the
    prompt versions used, and the call seqs (the references into the run's call log). None when no call was made."""
    if not calls:
        return None
    return {"model_calls": len(calls),
            "format_retries": sum(c["call_kind"] == "FORMAT_RETRY" for c in calls),
            "retry_reasons": [c["retry_reason"] for c in calls if c["call_kind"] == "FORMAT_RETRY"],
            "call_kinds": [c["call_kind"] for c in calls],
            "prompt_versions": sorted({c["prompt_version"] for c in calls if c["prompt_version"]}),
            "call_seqs": [c["seq"] for c in calls]}


__all__ = ["ACCEPTED", "CALL_FIELDS_STEP24", "CALL_KINDS", "CallKind", "DISPOSITIONS", "FINISHES", "LIFECYCLE_FIELDS", "ModelCallRecord",
           "RETRY_DISPOSITIONS", "attach", "attempt", "call_record", "calls_by", "current", "current_record",
           "decision_attempts", "disposition_of", "format_retries", "normalized_finish", "occurrences", "operation_key",
           "orchestration", "prompt", "prompt_name_of", "provider_outcome", "refusal_record", "result_code", "settle"]
