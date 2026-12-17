"""Text2SHACL's operational metrics per case and aggregated — read from what a run wrote, never estimated.

Two sources per case:

* the Text2SHACL trace (``cases/<id>/trace/events.jsonl``, tracing SUMMARY or
  FULL): each ``step`` lists its model ``attempts`` (role, status,
  ``duration_ms`` and, when the provider reported it, ``usage``). ``summarize``
  adds them up per role and in total. A HITL_DRAFT_FALLBACK step's calls are
  real Text2SHACL calls: they are counted like any other (and also on their own).
  When an attempt carries no usage, the token totals it belongs to are
  ``null`` — never zero, never estimated — and ``tokens_reported`` keeps the
  sum of what was reported, with ``attempts_without_usage``;
* the result's details (rebuilt from the case's run record by
  ``text2shacl.runtime.persistence.records.load_case_details``, the full workflow's own record): each contribution's generation mode and selected
  artifact version, the recovery attempts (corrections among them), the
  HITL draft fallback.

``text2shacl_record`` combines them with the case's result (status, valid, review,
artifact validity, completeness, timings); ``aggregate`` summarizes records
(statuses and rates over every case; costs over the cases that have them,
always saying over how many).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

TOKEN_KEYS = ("input_tokens", "output_tokens", "total_tokens")
CORE_MODES = frozenset({"COMPILED_CORE"})
SPARQL_MODES = frozenset({"COMPILED_SPARQL", "SYNTHESIZED_FROM_IR", "SYNTHESIZED_FROM_REQUIREMENT"})


def _seconds_between(start: Optional[str], end: Optional[str]) -> Optional[float]:
    try:
        return round((datetime.fromisoformat(end.replace("Z", "+00:00"))
                      - datetime.fromisoformat(start.replace("Z", "+00:00"))).total_seconds(), 3)
    except (AttributeError, ValueError):
        return None


def _role_totals() -> Dict[str, Any]:
    return {"calls": 0, "duration_ms": 0.0, "statuses": Counter(), "attempts_without_usage": 0,
            **{f"{k}_reported": 0 for k in TOKEN_KEYS}}


def _with_nulls(data: Mapping[str, Any]) -> Dict[str, Any]:
    """Token totals: the sum when every attempt reported usage, else null (the reported sum kept apart)."""
    complete = data["attempts_without_usage"] == 0
    return {**{k: (data[f"{k}_reported"] if complete else None) for k in TOKEN_KEYS},
            "tokens_reported": {k: data[f"{k}_reported"] for k in TOKEN_KEYS}}


def summarize(events_path: Path) -> Dict[str, Any]:
    """The trace part of one case's metrics (``{"available": False}`` without a trace)."""
    events_path = Path(events_path)
    if not events_path.is_file():
        return {"available": False}
    rows = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    run = next((r for r in rows if r.get("record") == "run"), {})
    roles: Dict[str, Dict[str, Any]] = defaultdict(_role_totals)
    total = _role_totals()
    actions, context = Counter(), Counter()
    fallback_calls = 0
    for row in rows:
        if row.get("record") != "step":
            continue
        action = row.get("action") or "?"
        actions[action] += 1
        if action == "EXPAND_CONTEXT":
            context[row.get("stage") or "?"] += 1
        if "attempts" not in row:
            # A SUMMARY trace has no attempts: the step's llm_calls are calls without reported usage (tokens null, never 0).
            calls = int(row.get("llm_calls") or 0)
            if action == "HITL_DRAFT_FALLBACK":
                fallback_calls += calls
            for bucket in (roles[row.get("agent_id") or "?"], total):
                bucket["calls"] += calls
                bucket["attempts_without_usage"] += calls
            continue
        for attempt in row.get("attempts") or []:
            if action == "HITL_DRAFT_FALLBACK":
                fallback_calls += 1
            for bucket in (roles[attempt.get("role") or "?"], total):
                bucket["calls"] += 1
                bucket["duration_ms"] += float(attempt.get("duration_ms") or 0.0)
                bucket["statuses"][attempt.get("status") or "?"] += 1
                usage = attempt.get("usage")
                if not isinstance(usage, Mapping):
                    bucket["attempts_without_usage"] += 1
                    continue
                for key in TOKEN_KEYS:
                    bucket[f"{key}_reported"] += int(usage.get(key) or 0)
    by_role = {name: {"calls": data["calls"], "latency_seconds": round(data["duration_ms"] / 1000.0, 3),
                      "statuses": dict(sorted(data["statuses"].items())),
                      "attempts_without_usage": data["attempts_without_usage"], **_with_nulls(data)}
               for name, data in sorted(roles.items())}
    return {"available": True, "trace_status": run.get("status"), "system_error": run.get("system_error"),
            "wall_seconds": _seconds_between(run.get("started_at"), run.get("finished_at")),
            "steps": sum(actions.values()), "actions": dict(sorted(actions.items())),
            "model_calls": total["calls"], "model_seconds": round(total["duration_ms"] / 1000.0, 3),
            "attempts_without_usage": total["attempts_without_usage"], **_with_nulls(total),
            "by_role": by_role, "corrector_calls": by_role.get("corrector", {}).get("calls", 0),
            "critic_calls": sum(r["calls"] for name, r in by_role.items() if name.startswith("critic")),
            "hitl_fallback_calls": fallback_calls,
            "context_expansions": dict(sorted(context.items())), "context_rounds": sum(context.values())}


def implementation(modes: Iterable[str]) -> Optional[str]:
    """CORE, SPARQL or MIXED from the contributions' generation modes (None without a classified one)."""
    kinds = {"CORE" if m in CORE_MODES else "SPARQL" for m in modes if m in CORE_MODES | SPARQL_MODES}
    return None if not kinds else kinds.pop() if len(kinds) == 1 else "MIXED"


def completion_record(details: Mapping[str, Any]) -> Dict[str, Any]:
    """What ``details.completion`` says of one case. A record from before semantic completion has none: every field null, so
    such runs stay comparable on what they do have, and their absence is never read as a zero."""
    completion = details.get("completion")
    if not isinstance(completion, Mapping):
        return {"completion_outcome": None, "assumptions": None, "assumption_kinds": None, "assumption_sources": None,
                "completion_stops": None, "link_revisions": None, "interactions": len(details.get("interaction_history") or [])}
    assumptions = [a for a in completion.get("assumptions") or [] if isinstance(a, Mapping)]
    revisions = [r for r in completion.get("link_revisions") or [] if isinstance(r, Mapping)]
    coverage = (completion.get("coverage") or {}).values()
    asked = [r for r in revisions if r.get("source") == "link_revision"]
    return {"completion_outcome": completion.get("outcome"), "assumptions": len(assumptions),
            "assumption_kinds": dict(sorted(Counter(a.get("kind") for a in assumptions).items())),
            "assumption_sources": dict(sorted(Counter(a.get("source") for a in assumptions).items())),
            "completion_stops": dict(sorted(Counter(c.get("class") or c.get("stop_class") for c in coverage
                                                    if isinstance(c, Mapping) and c.get("status") != "CONTRIBUTED").items(), key=str)),
            "link_revisions": {"requests": len(asked), **dict(sorted(Counter(r.get("status") for r in asked).items())),
                               "nomination_driven": sum(bool(r.get("nomination_driven")) for r in asked)},
            "interactions": len(details.get("interaction_history") or [])}


def text2shacl_record(result: Mapping[str, Any], details: Mapping[str, Any],
                 trace: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """One case's Text2SHACL metrics (``result``: its results.jsonl record; ``details``: its details.json)."""
    trace = trace if trace is not None else (result.get("telemetry") or {"available": False})
    contributions = [c for c in details.get("contributions") or [] if isinstance(c, Mapping)]
    modes = [c.get("generation_mode") for c in contributions if c.get("generation_mode")]
    recovery = details.get("recovery") or {}
    attempts = [a for a in recovery.get("attempts") or [] if isinstance(a, Mapping)]
    drafts = list(details.get("hitl_drafts") or [])
    available = bool(trace.get("available"))
    return {
        "id": result["id"], "subset": result.get("subset"),
        "status": result.get("status"), "valid": result.get("valid"), "review_required": result.get("review_required"),
        "artifact_valid": result.get("artifact_valid"), "document_complete": result.get("document_complete"),
        "error": (result.get("error") or {}).get("type"),
        "generation_modes": modes, "implementation": implementation(modes),
        "hitl_draft_fallback": bool(drafts), "hitl_drafts": len(drafts),
        "selected_versions": [{"constraint_id": c.get("constraint_id"), **dict(c.get("selected_version") or {})}
                              for c in contributions if c.get("selected_version")],
        "correction_count": sum(1 for a in attempts if str(a.get("mechanism") or "").startswith("CORRECT")),
        "recovery_count": len(attempts) + int(recovery.get("document_rounds") or 0),
        "context_rounds": trace.get("context_rounds") if available else None,
        "model_calls": trace.get("model_calls") if available else None,
        "hitl_fallback_calls": trace.get("hitl_fallback_calls") if available else None,
        "calls_by_role": {r: v["calls"] for r, v in (trace.get("by_role") or {}).items()} if available else None,
        **{key: trace.get(key) if available else None for key in TOKEN_KEYS},
        "attempts_without_usage": trace.get("attempts_without_usage") if available else None,
        "latency_seconds": result.get("duration_seconds"),
        "latency_by_role_seconds": {r: v["latency_seconds"] for r, v in (trace.get("by_role") or {}).items()}
        if available else None,
        **completion_record(details),
    }


def _mean(values: List[float]) -> Optional[Dict[str, Any]]:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    return {"mean": round(sum(ordered) / len(ordered), 3), "median": round(median, 3), "sum": round(sum(ordered), 3),
            "min": ordered[0], "max": ordered[-1], "n": len(ordered)}


def _rate(count: int, n: int) -> Dict[str, Any]:
    return {"count": count, "rate": round(count / n, 4) if n else None, "of": n}


def aggregate(records: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    """Text2SHACL metrics over ``text2shacl_record`` records: statuses and implementation rates over every case, averages
    over the cases where the value exists (``n`` says how many)."""
    records = list(records)
    n = len(records)
    statuses = Counter(r.get("status") for r in records)
    kinds = Counter(r.get("implementation") for r in records)
    roles: Dict[str, int] = Counter()
    for r in records:
        roles.update(r.get("calls_by_role") or {})
    completed = [r for r in records if r.get("assumptions") is not None]
    revising = [r["link_revisions"] for r in completed if r.get("link_revisions") and r["link_revisions"]["requests"]]
    return {
        "cases": n,
        "with_completion": len(completed),
        "with_assumptions": _rate(sum(1 for r in completed if r["assumptions"]), len(completed)),
        "assumptions": _mean([r["assumptions"] for r in completed]),
        "assumption_kinds": dict(sorted(sum((Counter(r["assumption_kinds"]) for r in completed), Counter()).items())),
        "assumption_sources": dict(sorted(sum((Counter(r["assumption_sources"]) for r in completed), Counter()).items())),
        "completion_outcomes": dict(sorted(Counter(r["completion_outcome"] for r in completed).items(), key=str)),
        "link_revision_activation": _rate(len(revising), len(completed)),
        "link_revision_outcomes": dict(sorted(sum((Counter({k: v for k, v in r.items()}) for r in revising), Counter()).items())),
        "with_interactions": _rate(sum(1 for r in records if r.get("interactions")), n),
        **{s: _rate(statuses.get(s, 0), n) for s in ("READY", "REVIEW_REQUIRED", "FAILED")},
        "hitl_fallback": _rate(sum(1 for r in records if r.get("hitl_draft_fallback")), n),
        "sparql": _rate(kinds.get("SPARQL", 0), n), "core": _rate(kinds.get("CORE", 0), n),
        "mixed": _rate(kinds.get("MIXED", 0), n), "no_contribution": _rate(kinds.get(None, 0), n),
        "exceptions": _rate(sum(1 for r in records if r.get("error")), n),
        "with_trace": sum(1 for r in records if r.get("model_calls") is not None),
        "model_calls": _mean([r["model_calls"] for r in records if r.get("model_calls") is not None]),
        **{key: _mean([r[key] for r in records if r.get(key) is not None]) for key in TOKEN_KEYS},
        "cases_with_unreported_tokens": sum(1 for r in records if r.get("attempts_without_usage")),
        "latency_seconds": _mean([r["latency_seconds"] for r in records if r.get("latency_seconds") is not None]),
        "corrections": _mean([r["correction_count"] for r in records]),
        "recoveries": _mean([r["recovery_count"] for r in records]),
        "context_rounds": _mean([r["context_rounds"] for r in records if r.get("context_rounds") is not None]),
        "hitl_fallback_calls": sum(r.get("hitl_fallback_calls") or 0 for r in records),
        "calls_by_role": dict(sorted(roles.items())),
    }
