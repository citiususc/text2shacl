"""Live progress of a run for a person watching it: what each workflow step just did, as it happens.

A caller that wants progress installs an observer with ``observing(callback)`` around a run; every graph node of the
workflow then hands ``node_finished`` its input state and update, and the observer receives a small, detached JSON view
of what that step decided (its light-trace events, and the constraint texts, links and targets they concern). Without an
observer nothing is built. The observer only observes: it never sees live state, a failure detaches it for the rest of
the run, and nothing it does changes the run, its records, its model calls or its budget.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Iterator, List, Mapping, Optional

ProgressObserver = Callable[[Mapping[str, Any]], None]

_OBSERVER: ContextVar[Optional[List[Optional[ProgressObserver]]]] = ContextVar("text2shacl_progress_observer",
                                                                                default=None)


@contextmanager
def observing(observer: ProgressObserver) -> Iterator[None]:
    """Install ``observer`` for the runs started in this context (LangGraph copies the context into its tasks)."""
    if not callable(observer):
        raise TypeError("observer must be callable")
    token = _OBSERVER.set([observer])
    try:
        yield
    finally:
        _OBSERVER.reset(token)


def active() -> bool:
    holder = _OBSERVER.get()
    return bool(holder) and holder[0] is not None


def _detached(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def _constraint_ids(events: List[Mapping[str, Any]]) -> List[str]:
    seen: List[str] = []
    for event in events:
        for cid in event.get("constraint_ids") or []:
            if cid not in seen:
                seen.append(cid)
    return seen


def _links(results: Any, wanted: List[str]) -> dict:
    """Per constraint: each mention's text, expected kind and its active decision (a linked IRI, or the outcome)."""
    out = {}
    for result in results if isinstance(results, list) else []:
        if not isinstance(result, Mapping) or result.get("constraint_id") not in wanted:
            continue
        active = {link.get("mention_id"): link for link in result.get("links") or []
                  if isinstance(link, Mapping) and link.get("status") == "active"}
        mentions = []
        for mention in result.get("mentions") or []:
            if not isinstance(mention, Mapping):
                continue
            link = active.get(mention.get("mention_id")) or {}
            mentions.append({"text": mention.get("text"), "kind": mention.get("expected_kind"),
                             "outcome": link.get("outcome") or "unresolved",
                             "uri": link.get("uri") if link.get("outcome") == "linked" else None})
        out[result["constraint_id"]] = mentions
    return out


def _targets(selections: Any, wanted: List[str]) -> dict:
    """Per constraint: the selected target (IRI and kind), or no target and its reason."""
    out = {}
    for record in selections if isinstance(selections, list) else []:
        if not isinstance(record, Mapping) or record.get("constraint_id") not in wanted:
            continue
        selection = record.get("selection") if isinstance(record.get("selection"), Mapping) else {}
        target = selection.get("target") if isinstance(selection.get("target"), Mapping) else {}
        out[record["constraint_id"]] = {"uri": target.get("uri"), "kind": target.get("kind"),
                                        "reason": selection.get("reason") or selection.get("none_reason")}
    return out


def node_finished(node: str, state: Mapping[str, Any], update: Optional[Mapping[str, Any]]) -> None:
    """Called by every workflow node after it ran: hand the observer, if any, what the step decided."""
    holder = _OBSERVER.get()
    if not holder or holder[0] is None or not isinstance(update, Mapping):
        return
    try:
        before = len(state.get("execution_trace") or []) if isinstance(state, Mapping) else 0
        events = list(update.get("execution_trace") or [])[before:]
        wanted = _constraint_ids(events)
        view = {"node": node, "run_id": (state or {}).get("run_id") or update.get("run_id"), "events": events,
                "prefixes": (state or {}).get("domain_prefixes") or update.get("domain_prefixes") or {}}
        if isinstance(update.get("constraints"), list) and any(e.get("node") == "decompose" for e in events):
            view["constraints"] = [{"constraint_id": c.get("constraint_id"), "text": c.get("text")}
                                   for c in update["constraints"] if isinstance(c, Mapping)]
            view["excluded_statements"] = len(update.get("excluded_statements") or [])
        if "ontology_linking_results" in update:
            view["links"] = _links(update["ontology_linking_results"], wanted)
        if "ontology_target_selections" in update:
            view["targets"] = _targets(update["ontology_target_selections"], wanted)
        if update.get("system_error"):
            view["system_error"] = {k: update["system_error"].get(k) for k in ("node", "type", "message")}
        if not events and "system_error" not in view:
            return
        holder[0](_detached(view))
    except (Exception, SystemExit):  # noqa: BLE001 - progress never breaks, stops or changes a run
        # (KeyboardInterrupt is not caught: Ctrl+C while a line is printed still interrupts the run, as anywhere else.)
        holder[0] = None


__all__ = ["ProgressObserver", "active", "node_finished", "observing"]
