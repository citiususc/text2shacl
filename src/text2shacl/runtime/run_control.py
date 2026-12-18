"""Cooperative control of a running translation: pause, cancel, and the stop a spent budget imposes.

A run is never stopped mid-step. The workflow asks its ``RunControl`` at every safe point — before each graph node
(``before_node``) — and a provider limiter may refuse a physical attempt (a daily budget, ``RunInterrupted`` with
reason ``budget``). Either way ``RunInterrupted`` unwinds the run to the boundary of the node it was in: the state at
that boundary is the checkpoint, and resuming re-enters that node. Calls already made inside the interrupted node stay
in the run's call log and budget (what was consumed is never forgotten); their work is done again on resume.

``RunInterrupted`` is a ``BaseException``: no agent's ``except Exception`` can turn a pause into a constraint failure.
Without a control (Python and CLI by default) nothing here is consulted and a run behaves exactly as before.
"""
from __future__ import annotations

import threading
from typing import Any, Dict, Literal, Optional

Reason = Literal["manual_pause", "cancel", "budget"]
REASONS = ("manual_pause", "cancel", "budget")


class RunInterrupted(BaseException):
    """The run stopped at a safe point. ``checkpoint`` is filled by the workflow's node wrapper: the node to re-enter
    (``entry_node``), the state at its boundary, and the latest consumption (``budget_usage``, ``model_call_log``,
    ``model_call_refusals``)."""

    def __init__(self, reason: Reason, detail: Optional[str] = None):
        if reason not in REASONS:
            raise ValueError(f"unknown interruption reason: {reason!r}")
        super().__init__(f"run interrupted: {reason}" + (f" ({detail})" if detail else ""))
        self.reason: Reason = reason
        self.detail = detail
        self.checkpoint: Optional[Dict[str, Any]] = None


class RunControl:
    """Thread-safe requests from outside the run (a service worker's API calls) observed at the run's safe points.
    A cancel request wins over a pause request; requests are sticky until the run observes them."""

    def __init__(self):
        self._lock = threading.Lock()
        self._requested: Optional[Reason] = None
        self.observed_at: Optional[str] = None  # the node at which the request took effect

    def request_pause(self) -> None:
        with self._lock:
            if self._requested != "cancel":
                self._requested = "manual_pause"

    def request_cancel(self) -> None:
        with self._lock:
            self._requested = "cancel"

    @property
    def requested(self) -> Optional[Reason]:
        with self._lock:
            return self._requested

    def before_node(self, node: str) -> None:
        """Raise ``RunInterrupted`` when a pause or cancel was requested: ``node`` has not started."""
        with self._lock:
            reason = self._requested
        if reason is not None:
            self.observed_at = node
            raise RunInterrupted(reason, f"before {node}")
