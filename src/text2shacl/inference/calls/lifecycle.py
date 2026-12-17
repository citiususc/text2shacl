"""Model-attempt lifecycle diagnostics: deterministic projections of a run's call log, never an authority.

A run's canonical records are its call log (``details["model_call_log"]``: one ``ModelCallRecord`` per call a model
received, including its operation, its attempt and what came of it) and its refusals
(``details["model_call_refusals"]``: the attempts the budget refused, no call made). Everything here is a pure function
of those two lists:

* ``validate_model_attempt_lifecycle(log, refusals)``: the impossible or dangling combinations, as findings with stable
  codes (``FINDING_CODES``). An empty list is a consistent lifecycle;
* ``bug2_findings(log, refusals)``: unexplained rejections — an attempt the reader actually
  rejected, whose rejection allowed another attempt, with neither that attempt nor a recorded reason for its absence.
  A rejected attempt without a retry is not a bug by itself: it is one only when the trace cannot explain it;
* ``legacy_bug2_flags(steps, log)``: the historical detector as it ran (the recorder's same-role adjacency, then
  "no repair call next"), kept only to show where it overfired;
* ``operation_summaries`` / ``constraint_summaries`` / ``run_counters`` / ``trace_lines``: what a developer or reuse analysis
  reads instead of parsing logs.

Nothing in production reads these to decide anything: no retry, link, target, grounding, route, artifact, Review,
Assumption or status depends on them, and a finding never fails a generation.
No dependency on any agent: only ``text2shacl.inference.calls.provenance``.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from text2shacl.inference.calls.provenance import ACCEPTED, CALL_FIELDS_STEP24, DISPOSITIONS, FINISHES, LIFECYCLE_FIELDS, \
    RETRY_DISPOSITIONS

Record = Mapping[str, Any]

# Components whose every call is about one constraint (a run-level call there is a provenance defect). The Decomposer
# reads the requirement; the Linker also links requirement-level mentions (no constraint).
_CONSTRAINT_SCOPED = ("semantic_grounder", "ontology_target_selector", "constraint_critic", "corrector",
                      "direct_sparql_synthesizer", "hitl_draft_fallback", "review_agent")
# The retry dispositions that end an operation with a rejected attempt, each a recorded reason for no further attempt.
TERMINAL_REJECTIONS = ("NOT_RETRYABLE", "RETRY_LIMIT_REACHED", "BUDGET_EXHAUSTED")
# A call record contains provenance and attempt-lifecycle keys only (no prompt or reply body).
RECORD_FIELDS = (*CALL_FIELDS_STEP24, *LIFECYCLE_FIELDS)
# Long enough for every identifier and code a record holds; a longer string is a body that has no place in the log.
_MAX_RECORD_TEXT = 200

FINDING_CODES = (
    "RECORD_SCHEMA",                 # keys other than the record's fields, or an unknown enum value
    "RECORD_BODY",                   # a string too long for an identifier or a code (a body in the log)
    "SEQ_ORDER",                     # seq not 1..n in order
    "MISSING_IDENTITY",              # no operation, role, component or prompt version; no constraint where one is due
    "OPERATION_IDENTITY_SPLIT",      # one operation id over two components, roles, constraints or prompts
    "ATTEMPT_SEQUENCE_BROKEN",       # an operation's attempts not 1..n (counting its refusals)
    "UNSETTLED_ATTEMPT",             # a call whose reader never said what came of it
    "PROVIDER_RESULT_MISSING",       # a settled call with no provider result
    "BACKEND_ACCEPTED",              # a backend failure with an accepted disposition
    "ACCEPTED_WITH_RETRY_STATE",     # an accepted attempt carrying a rejection, a retry eligibility or a retry outcome
    "REJECTION_WITHOUT_REASON",      # a rejected attempt with no rejection code
    "TRUNCATION_LOST",               # a malformed reply cut at the length limit not recorded as truncated
    "RETRY_DISPOSITION_MISSING",     # a non-retryable rejection with no retry disposition
    "DANGLING_RETRYABLE_REJECTION",  # a retryable rejection with no retry, no refusal and no terminal reason
    "RETRIED_WITHOUT_RETRY",         # RETRIED / CONTEXT_RECOVERY not followed by that call in its operation
    "RETRY_WITHOUT_REJECTED_PRIOR",  # a FORMAT_RETRY whose previous attempt is no retryable rejection
    "RETRY_REASON_MISMATCH",         # a retry's reason not the previous attempt's rejection code
    "CONTEXT_RECOVERY_UNEXPLAINED",  # a CONTEXT_RECOVERY after neither a context request nor a recoverable rejection
    "FOLLOWUP_WITHOUT_REQUEST",      # a CONSULTATION_FOLLOWUP not after an accepted context request
    "CALL_AFTER_TERMINAL",           # an attempt after one that ended its operation
    "REFUSAL_WITH_CALL",             # a refused attempt that also has a call record
    "REFUSAL_UNLINKED",              # a refused retry whose rejected attempt does not say BUDGET_EXHAUSTED
    "REFUSAL_MISSING",               # a rejection that says BUDGET_EXHAUSTED with no refused attempt after it
    "RETRY_STATE_INCONSISTENT",      # a retry disposition its retry eligibility contradicts
)
# The codes that flag an unexplained rejection: a rejection the trace cannot explain.
BUG2_CODES = ("REJECTION_WITHOUT_REASON", "RETRY_DISPOSITION_MISSING", "DANGLING_RETRYABLE_REJECTION",
              "RETRIED_WITHOUT_RETRY", "UNSETTLED_ATTEMPT", "REFUSAL_MISSING", "RETRY_STATE_INCONSISTENT")
# What a retry disposition says of the rejection's eligibility: a retry made, limited or refused needs a retryable
# rejection; NOT_RETRYABLE needs one the policy did not allow to retry.
_NEEDS_ELIGIBLE = {"RETRIED": True, "CONTEXT_RECOVERY": True, "RETRY_LIMIT_REACHED": True, "BUDGET_EXHAUSTED": True,
                   "NOT_RETRYABLE": False}


def _finding(code: str, record: Optional[Record], detail: str) -> Dict[str, Any]:
    return {"code": code, "seq": (record or {}).get("seq"), "operation_id": (record or {}).get("operation_id"),
            "role": (record or {}).get("role"), "constraint_id": (record or {}).get("constraint_id"), "detail": detail}


def _operations(log: Sequence[Record], refusals: Sequence[Record] = ()) -> Dict[str, List[Tuple[str, Record]]]:
    """Each operation's attempts in attempt order: ("call" | "refusal", record)."""
    grouped: Dict[str, List[Tuple[str, Record]]] = {}
    for kind, records in (("call", log), ("refusal", refusals)):
        for record in records or ():
            grouped.setdefault(record.get("operation_id") or f"?seq{record.get('seq')}", []).append((kind, record))
    for attempts in grouped.values():
        attempts.sort(key=lambda item: (item[1].get("operation_attempt") or 0, item[0] == "refusal"))
    return dict(sorted(grouped.items(), key=lambda item: _first_seq(item[1])))


def _first_seq(attempts) -> Tuple[int, int]:
    calls = [r.get("seq") or 0 for kind, r in attempts if kind == "call"]
    if calls:
        return min(calls), 0, 0
    # A refusal-only operation: right after the call it followed, before the next call (and in refusal order).
    return min((r.get("after_call_seq") or 0) for _, r in attempts), 1, min((r.get("seq") or 0) for _, r in attempts)


def _rejected(record: Record) -> bool:
    return record.get("disposition") not in (None, ACCEPTED)


def validate_model_attempt_lifecycle(log: Sequence[Record], refusals: Sequence[Record] = ()) -> List[Dict[str, Any]]:
    """Every lifecycle inconsistency of a run's call log and refusals (``FINDING_CODES``), in log order. Diagnostic only:
    an empty list is a consistent lifecycle; a finding never changes a result."""
    found: List[Dict[str, Any]] = []
    log, refusals = list(log or ()), list(refusals or ())
    if [r.get("seq") for r in log] != list(range(1, len(log) + 1)):
        found.append(_finding("SEQ_ORDER", None, "the call log's seq is not 1..n in order"))
    for record in log:
        extra = sorted(set(record) - set(RECORD_FIELDS))
        missing = sorted(set(RECORD_FIELDS) - set(record))
        enums = [(k, record.get(k), allowed) for k, allowed in (("disposition", DISPOSITIONS), ("finish", FINISHES),
                                                                ("retry_disposition", RETRY_DISPOSITIONS))
                 if record.get(k) is not None and record.get(k) not in allowed]
        if extra or missing or enums:
            found.append(_finding("RECORD_SCHEMA", record, f"extra {extra}, missing {missing}, unknown values {enums}"))
        long = [k for k, v in record.items() if isinstance(v, str) and len(v) > _MAX_RECORD_TEXT]
        if long:
            found.append(_finding("RECORD_BODY", record, f"text too long for a record field: {long}"))
        absent = [k for k in ("operation_id", "role", "component", "prompt_version") if not record.get(k)]
        if record.get("component") in _CONSTRAINT_SCOPED and not record.get("constraint_id"):
            absent.append("constraint_id")
        if absent:
            found.append(_finding("MISSING_IDENTITY", record, f"no {absent}"))
        _attempt_checks(record, found)
    for operation_id, attempts in _operations(log, refusals).items():
        _operation_checks(operation_id, attempts, found)
    return found


def _attempt_checks(record: Record, found: List[Dict[str, Any]]) -> None:
    disposition, retry = record.get("disposition"), record.get("retry_disposition")
    if disposition is None:
        found.append(_finding("UNSETTLED_ATTEMPT", record, "no reader said what came of this call"))
        return
    if record.get("provider_result") is None:
        found.append(_finding("PROVIDER_RESULT_MISSING", record, "a settled call with no provider result"))
    if record.get("provider_result") == "BACKEND_FAILURE" and disposition != "BACKEND_FAILURE":
        found.append(_finding("BACKEND_ACCEPTED", record, f"a backend failure judged {disposition}"))
    if disposition == ACCEPTED:
        if retry != "NOT_NEEDED" or record.get("retry_eligible") is not None or record.get("rejection_code"):
            found.append(_finding("ACCEPTED_WITH_RETRY_STATE", record,
                                  f"accepted, yet retry {retry}, eligible {record.get('retry_eligible')}, "
                                  f"rejection {record.get('rejection_code')}"))
        return
    if not record.get("rejection_code"):
        found.append(_finding("REJECTION_WITHOUT_REASON", record, f"{disposition} with no rejection code"))
    if record.get("rejection_code") == "malformed_json" and record.get("finish") == "LENGTH" \
            and disposition != "TRUNCATED_OUTPUT":
        found.append(_finding("TRUNCATION_LOST", record, "a malformed reply cut at the length limit"))
    expected = _NEEDS_ELIGIBLE.get(retry)
    if expected is not None and record.get("retry_eligible") is not expected:
        found.append(_finding("RETRY_STATE_INCONSISTENT", record, f"{retry} with retry_eligible "
                                                                  f"{record.get('retry_eligible')}"))
    if retry is None:
        if record.get("retry_eligible") is True:
            found.append(_finding("DANGLING_RETRYABLE_REJECTION", record,
                                  "a retryable rejection: no retry, no refusal, no terminal reason"))
        else:
            found.append(_finding("RETRY_DISPOSITION_MISSING", record, "a rejection with no retry disposition"))


def _operation_checks(operation_id: str, attempts, found: List[Dict[str, Any]]) -> None:
    calls = [r for kind, r in attempts if kind == "call"]
    identities = {(r.get("component"), r.get("role"), r.get("constraint_id"), r.get("prompt_version"))
                  for _, r in attempts}
    if len(identities) > 1:
        found.append(_finding("OPERATION_IDENTITY_SPLIT", calls[0] if calls else attempts[0][1],
                              f"{operation_id} spans {sorted(map(str, identities))}"))
    numbers = [r.get("operation_attempt") for _, r in attempts]
    if numbers != list(range(1, len(attempts) + 1)):
        found.append(_finding("ATTEMPT_SEQUENCE_BROKEN", calls[0] if calls else attempts[0][1],
                              f"{operation_id}: attempts {numbers}"))
    called = {r.get("operation_attempt") for r in calls}
    for kind, record in attempts:
        if kind == "refusal" and record.get("operation_attempt") in called:
            found.append(_finding("REFUSAL_WITH_CALL", record, "a refused attempt that is also a call"))
    first_kind, first = attempts[0]
    if first_kind == "call" and first.get("call_kind") != "INITIAL":
        code = {"FORMAT_RETRY": "RETRY_WITHOUT_REJECTED_PRIOR", "CONTEXT_RECOVERY": "CONTEXT_RECOVERY_UNEXPLAINED",
                "CONSULTATION_FOLLOWUP": "FOLLOWUP_WITHOUT_REQUEST"}.get(first.get("call_kind"), "RECORD_SCHEMA")
        found.append(_finding(code, first, f"a {first.get('call_kind')} opens its operation"))
    previous: Optional[Tuple[str, Record]] = None
    for kind, record in attempts:
        if previous is not None:
            _transition(previous, (kind, record), found)
        previous = (kind, record)
    if previous is not None and previous[0] == "call":
        last = previous[1]
        if last.get("retry_disposition") in ("RETRIED", "CONTEXT_RECOVERY"):
            found.append(_finding("RETRIED_WITHOUT_RETRY", last,
                                  f"{last.get('retry_disposition')} but no further attempt in its operation"))
        if last.get("retry_disposition") == "BUDGET_EXHAUSTED" and _rejected(last):
            found.append(_finding("REFUSAL_MISSING", last, "BUDGET_EXHAUSTED, yet no refused attempt follows it"))


def _transition(before: Tuple[str, Record], after: Tuple[str, Record], found: List[Dict[str, Any]]) -> None:
    kind_before, prior = before
    kind_after, record = after
    call_kind = record.get("call_kind")
    if kind_before == "refusal":
        found.append(_finding("CALL_AFTER_TERMINAL", record, "an attempt after a refused one"))
        return
    retry = prior.get("retry_disposition")
    if retry in TERMINAL_REJECTIONS and _rejected(prior) and not (retry == "BUDGET_EXHAUSTED" and kind_after == "refusal"):
        found.append(_finding("CALL_AFTER_TERMINAL", record, f"an attempt after a {retry} rejection"))
    if kind_after == "refusal":
        if _rejected(prior) and prior.get("retry_eligible") and retry != "BUDGET_EXHAUSTED":
            found.append(_finding("REFUSAL_UNLINKED", prior, "its retry was refused, yet it says " + str(retry)))
        return
    if call_kind == "FORMAT_RETRY":
        if not (_rejected(prior) and prior.get("retry_eligible")):
            found.append(_finding("RETRY_WITHOUT_REJECTED_PRIOR", record, "the attempt before was no retryable rejection"))
        elif record.get("retry_reason") != prior.get("rejection_code"):
            found.append(_finding("RETRY_REASON_MISMATCH", record, f"reason {record.get('retry_reason')!r}, the "
                                                                   f"rejection was {prior.get('rejection_code')!r}"))
        if retry not in (None, "RETRIED") and _rejected(prior):
            found.append(_finding("RETRY_REASON_MISMATCH", prior, f"followed by a FORMAT_RETRY, yet it says {retry}"))
    elif call_kind == "CONTEXT_RECOVERY":
        context_request = prior.get("disposition") == ACCEPTED and prior.get("result") == "CONTEXT_REQUEST"
        recoverable = _rejected(prior) and prior.get("retry_disposition") == "CONTEXT_RECOVERY"
        if not (context_request or recoverable):
            found.append(_finding("CONTEXT_RECOVERY_UNEXPLAINED", record, "after neither a context request nor a "
                                                                          "recoverable rejection"))
    elif call_kind == "CONSULTATION_FOLLOWUP":
        if not (prior.get("disposition") == ACCEPTED and prior.get("result") == "CONTEXT_REQUEST"):
            found.append(_finding("FOLLOWUP_WITHOUT_REQUEST", record, "not after an accepted context request"))
    else:  # an INITIAL attempt never follows another one in its operation
        found.append(_finding("CALL_AFTER_TERMINAL", record, f"a {call_kind} attempt inside an operation already begun"))


def bug2_findings(log: Sequence[Record], refusals: Sequence[Record] = ()) -> List[Dict[str, Any]]:
    """Rejected attempts the trace cannot explain — a rejection with no
    reason or no retry disposition, a retryable rejection left dangling, a retry announced and never made, an attempt no
    reader settled. A rejection whose policy allowed no retry (or whose retry limit or budget ended it) is explained."""
    return [f for f in validate_model_attempt_lifecycle(log, refusals) if f["code"] in BUG2_CODES]


def legacy_bug2_flags(steps: Iterable[Mapping[str, Any]], log: Sequence[Record] = ()) -> Dict[str, int]:
    """The historical rejection detector, over a FULL trace's steps: the recorder
    marked a reply ``accepted: false`` when the NEXT call of its step had the same role, and the detector flagged it
    unless the next same-role call was a repair. A repair is read here from the call log (``call_kind`` FORMAT_RETRY of
    the attempt's ``call_seq``), where the historical report read the repair feedback in model I/O. Kept to show where it overfires."""
    by_seq = {r.get("seq"): r for r in log or ()}
    flagged: Dict[str, int] = {}
    for step in steps or ():
        attempts = list(step.get("attempts") or ())
        for index, attempt in enumerate(attempts):
            if attempt.get("status") != "reply":
                continue
            following = attempts[index + 1] if index + 1 < len(attempts) else None
            if following is None or following.get("role") != attempt.get("role"):
                continue  # the old recorder's flag: next call of the step, same role
            repair = (by_seq.get(following.get("call_seq")) or {}).get("call_kind") == "FORMAT_RETRY"
            if not repair:
                role = attempt.get("role") or "?"
                flagged[role] = flagged.get(role, 0) + 1
    return dict(sorted(flagged.items()))


def _terminal(attempts) -> str:
    kind, last = attempts[-1]
    if kind == "refusal":
        return "BUDGET_EXHAUSTED"
    if last.get("disposition") is None:
        return "UNSETTLED"
    if last.get("disposition") == ACCEPTED:
        return "CONTEXT_REQUEST_UNANSWERED" if last.get("result") == "CONTEXT_REQUEST" else "RESULT"
    return last.get("retry_disposition") or "UNEXPLAINED"


def operation_summaries(log: Sequence[Record], refusals: Sequence[Record] = ()) -> List[Dict[str, Any]]:
    """One line per operation, in the order of its first attempt: who (role, component, constraint, prompt, purpose,
    subject), how many attempts / format retries / refused attempts, the call kinds and dispositions in order, what the
    operation answered (``result``: the last accepted reply's code, None if none), and how it ended (``terminal``:
    RESULT, CONTEXT_REQUEST_UNANSWERED, NOT_RETRYABLE, RETRY_LIMIT_REACHED, BUDGET_EXHAUSTED, ...). No body."""
    out = []
    for operation_id, attempts in _operations(log, refusals).items():
        calls = [r for kind, r in attempts if kind == "call"]
        head = (calls or [attempts[0][1]])[0]
        accepted_results = [r.get("result") for r in calls if r.get("disposition") == ACCEPTED]
        out.append({
            "operation_id": operation_id, "role": head.get("role"), "component": head.get("component"),
            "constraint_id": head.get("constraint_id"), "prompt_version": head.get("prompt_version"),
            "purpose": head.get("purpose"), "subject": head.get("subject"), "node": head.get("node"),
            "context_round": head.get("context_round"), "recovery_index": head.get("recovery_index"),
            "attempts": len(calls), "refused_attempts": len(attempts) - len(calls),
            "format_retries": sum(r.get("call_kind") == "FORMAT_RETRY" for r in calls),
            "call_kinds": [r.get("call_kind") for r in calls],
            "dispositions": [r.get("disposition") for r in calls],
            "retry_dispositions": [r.get("retry_disposition") for r in calls],
            "call_seqs": [r.get("seq") for r in calls],
            "final_disposition": calls[-1].get("disposition") if calls else None,
            "result": accepted_results[-1] if accepted_results else None,
            "terminal": _terminal(attempts)})
    return out


def _counters(summaries: Sequence[Mapping[str, Any]], log: Sequence[Record], refusals: Sequence[Record]) -> Dict[str, Any]:
    dispositions: Dict[str, int] = {}
    for record in log:
        dispositions[str(record.get("disposition"))] = dispositions.get(str(record.get("disposition")), 0) + 1
    rounds = {(r.get("constraint_id"), r.get("recovery_index")) for r in log if r.get("recovery_index") is not None}
    keys: Dict[Tuple[str, str], int] = {}
    for s in summaries:
        key = (str(s["role"]), str(s["operation_id"]).rpartition("#")[0])
        keys[key] = keys.get(key, 0) + 1
    repeated: Dict[str, int] = {}
    for (role, _), count in keys.items():
        if count > 1:
            repeated[role] = repeated.get(role, 0) + count - 1
    return {
        "model_operations": len(summaries),
        "model_attempts": len(log),
        "format_retries": sum(r.get("call_kind") == "FORMAT_RETRY" for r in log),
        "consultation_followups": sum(r.get("call_kind") == "CONSULTATION_FOLLOWUP" for r in log),
        "context_recoveries": sum(r.get("call_kind") == "CONTEXT_RECOVERY" for r in log),
        "accepted_responses": dispositions.get(ACCEPTED, 0),
        "format_rejections": dispositions.get("FORMAT_INVALID", 0),
        "schema_rejections": dispositions.get("SCHEMA_INVALID", 0),
        "contract_rejections": dispositions.get("CONTRACT_INVALID", 0),
        "truncated_outputs": dispositions.get("TRUNCATED_OUTPUT", 0),
        "backend_failures": dispositions.get("BACKEND_FAILURE", 0),
        "budget_refusals": len(refusals),
        "semantic_repair_rounds": len(rounds),
        "link_revision_operations": sum(s.get("purpose") == "link_revision" for s in summaries),
        "failed_operations": sum(s["terminal"] not in ("RESULT",) for s in summaries),
        "repeated_operations_by_role": dict(sorted(repeated.items())),
    }


def run_counters(log: Sequence[Record], refusals: Sequence[Record] = ()) -> Dict[str, Any]:
    """The run's counters, every one a projection of the canonical records (never incremented at a call site), plus
    the attempts and operations of each role. ``semantic_repair_rounds``: distinct (constraint, correction round) the
    log saw a call in; ``repeated_operations_by_role``: further occurrences of an operation key (the same decision
    asked again in a later round or after a resume) — input to reuse analysis, never optimized here."""
    log, refusals = list(log or ()), list(refusals or ())
    summaries = operation_summaries(log, refusals)
    counters = _counters(summaries, log, refusals)
    attempts_by_role: Dict[str, int] = {}
    operations_by_role: Dict[str, int] = {}
    for record in log:
        attempts_by_role[str(record.get("role"))] = attempts_by_role.get(str(record.get("role")), 0) + 1
    for s in summaries:
        operations_by_role[str(s["role"])] = operations_by_role.get(str(s["role"]), 0) + 1
    return {**counters, "attempts_by_role": dict(sorted(attempts_by_role.items())),
            "operations_by_role": dict(sorted(operations_by_role.items()))}


def constraint_summaries(log: Sequence[Record], refusals: Sequence[Record] = ()) -> Dict[str, Dict[str, Any]]:
    """Per constraint (``"-"``: the run's own operations): its counters (``run_counters``' definitions) and the
    operations that did not end in a result, with how they ended."""
    log, refusals = list(log or ()), list(refusals or ())
    out: Dict[str, Dict[str, Any]] = {}
    for cid in sorted({str(r.get("constraint_id") or "-") for r in [*log, *refusals]}):
        own_log = [r for r in log if str(r.get("constraint_id") or "-") == cid]
        own_refusals = [r for r in refusals if str(r.get("constraint_id") or "-") == cid]
        summaries = operation_summaries(own_log, own_refusals)
        counters = _counters(summaries, own_log, own_refusals)
        counters["stopped_operations"] = [{"operation_id": s["operation_id"], "role": s["role"],
                                           "terminal": s["terminal"]} for s in summaries if s["terminal"] != "RESULT"]
        out[cid] = counters
    return out


def trace_lines(log: Sequence[Record], refusals: Sequence[Record] = ()) -> List[str]:
    """Short human-readable lines, one per attempt (``[role] C2 op=... attempt=1 FORMAT_INVALID(malformed_json) ->
    RETRIED``): never a prompt or a reply."""
    lines = []
    for operation_id, attempts in _operations(log, refusals).items():
        for kind, r in attempts:
            where = r.get("constraint_id") or "-"
            if kind == "refusal":
                lines.append(f"[{r.get('role')}] {where} op={operation_id} attempt={r.get('operation_attempt')} "
                             f"{r.get('call_kind')} REFUSED (BUDGET_EXHAUSTED)")
                continue
            judged = r.get("disposition") or "UNSETTLED"
            if r.get("rejection_code"):
                judged += f"({r['rejection_code']})"
            elif r.get("result"):
                judged += f" {r['result']}"
            lines.append(f"[{r.get('role')}] {where} op={operation_id} attempt={r.get('operation_attempt')} "
                         f"{r.get('call_kind')} {judged} -> {r.get('retry_disposition')}")
    return lines


__all__ = ["BUG2_CODES", "FINDING_CODES", "RECORD_FIELDS", "TERMINAL_REJECTIONS", "bug2_findings",
           "constraint_summaries", "legacy_bug2_flags", "operation_summaries", "run_counters", "trace_lines",
           "validate_model_attempt_lifecycle"]
