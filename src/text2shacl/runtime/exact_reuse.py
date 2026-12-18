"""Exact reuse of deterministic results within one run.

Reuse may eliminate only work the current architecture proves redundant. Within one run the deterministic SPARQL
inspections (``sparql_inspection``, ``semantic_completion.query_inert``) are asked about the very same query text again
and again — by the generator's preflight, the Validator, the Critic's cases, the Corrector, the HITL draft, the final
document validation — and each asks rdflib to parse it anew. Their result is a pure function of that exact text: this
module lets a run compute it once and reuse it.

The contract:

* a scope is one run (``run_scope``, opened by the system around each run it executes: ``_traced``): it is a
  ``ContextVar``, so a run's nodes see it (LangGraph runs them in a copy of the run's context), two runs — sequential,
  nested or in two threads — never share one, and nothing is left behind when the run returns or raises;
* outside a scope nothing is reused: every call computes, exactly as before;
* the key is ``(kind, the exact text, environment)`` — the full string, compared for equality, never a digest, a
  prefix, a normalization, ``hash()``, ``id()``, a UUID or the clock; a kind names one inspection, so two inspections
  never share a result; ``environment`` is the caller's exact snapshot of the ambient state its computation reads
  besides the text (for the SPARQL inspections: rdflib's default prefix tables, its custom SPARQL functions, the decimal
  context — ``sparql_inspection.inspection_environment``), so a changed ambient state is a miss;
* ``compute()`` returns ``(value, exact)``: ``exact`` False means the inspection swallowed an exception (a parse
  failure), ``STACK`` that the exception was a RecursionError (a failure that depends on where it happens). Neither is
  ever stored: every failure is computed again;
* a computation that logged anything (``loggers``) is not stored either: a reuse would silence that record;
* the stack: a parse can succeed with room to spare and fail with less (the recursion limit). A stored success
  carries the smallest headroom (recursion limit minus stack depth) at which it is known to succeed, and is reused
  only where at least that much headroom is left. A text's first computation is made ``CERTIFIED_MARGIN`` frames
  deeper than its caller: its success is then known for every call with at least that much less headroom (a run's
  calls of one text differ by a few frames), at no extra cost. Success depends on headroom monotonically and its value
  does not (rdflib and pyparsing re-raise a RecursionError, never take it for a failed alternative), so that success is
  exactly what the caller would have computed. If that deeper computation fails, the computation is made again where
  the caller asked, as without reuse (a success there is stored with that headroom); a call with less headroom than a
  stored bound computes again too, and a success there lowers the bound;
* stored values are immutable (str, int, bool, None, tuple, frozenset); a caller rebuilds the mutable value it returns,
  so a reused result is always a fresh object;
* it is never model work: no call record, attempt, refusal or budget is touched, and no model result is ever stored.

It decides nothing: it answers only "was this exact computation already made in this run?". It imports nothing of
Text2SHACL.
"""

from __future__ import annotations

import contextlib
import logging
import sys
from contextvars import ContextVar
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

# The reuse key is the exact text, so the scope's statistics reflect exact matches.
KEY_IS_EXACT_TEXT = True

# ``compute()``'s ``exact`` for a failure caused by the recursion limit (a RecursionError it swallowed).
STACK = "STACK"

# How many frames deeper a first success is certified (a run's repeated inspections of one text differ by at most 14
# frames measured in full runs, with ~970 frames of headroom).
CERTIFIED_MARGIN = 100


class RunScope:
    """One run's exactly reusable results and its statistics (per kind: ``hits`` reused, ``misses`` computed and
    stored, ``uncached`` computed and not storable)."""

    __slots__ = ("_results", "hits", "misses", "uncached")

    def __init__(self) -> None:
        # (kind, text, environment) -> (value, the smallest stack headroom it was computed with)
        self._results: Dict[Tuple[str, str, Any], Tuple[Any, int]] = {}
        self.hits: Dict[str, int] = {}
        self.misses: Dict[str, int] = {}
        self.uncached: Dict[str, int] = {}

    def stats(self) -> Dict[str, Dict[str, int]]:
        """Plain, sorted counters (deterministic: a function of what the run inspected)."""
        return {"hits": dict(sorted(self.hits.items())), "misses": dict(sorted(self.misses.items())),
                "uncached": dict(sorted(self.uncached.items()))}


_SCOPE: ContextVar[Optional[RunScope]] = ContextVar("text2shacl_exact_reuse_scope", default=None)


@contextlib.contextmanager
def run_scope() -> Iterator[RunScope]:
    """A fresh scope for one run, closed (the previous one restored) when the run returns or raises."""
    scope = RunScope()
    token = _SCOPE.set(scope)
    try:
        yield scope
    finally:
        _SCOPE.reset(token)


def current_scope() -> Optional[RunScope]:
    return _SCOPE.get()


def _count(counter: Dict[str, int], kind: str) -> None:
    counter[kind] = counter.get(kind, 0) + 1


def _headroom() -> int:
    """How many more frames this thread's stack allows here (the recursion limit minus the current depth)."""
    depth, frame = 0, sys._getframe(1)
    while frame is not None:
        depth, frame = depth + 1, frame.f_back
    return sys.getrecursionlimit() - depth


class _Logged(logging.Handler):
    """Counts what the watched loggers emit while a computation runs. The records still reach every handler they reached
    before; one that found no other handler goes to ``logging.lastResort`` exactly as it would have (being watched never
    changes where a record is written)."""

    def __init__(self) -> None:
        super().__init__(logging.NOTSET)
        self.count = 0

    def emit(self, record) -> None:
        self.count += 1
        logger = logging.getLogger(record.name)
        while logger is not None:
            if any(handler is not self for handler in logger.handlers):
                return
            if not logger.propagate:
                break
            logger = logger.parent
        if logging.lastResort is not None and record.levelno >= logging.lastResort.level:
            logging.lastResort.handle(record)


def _observed(compute: Callable[[], Tuple[Any, bool]], loggers: Tuple[str, ...]) -> Tuple[Any, bool, int]:
    """``(value, exact, records logged by loggers meanwhile)``."""
    if not loggers:
        return (*compute(), 0)
    watch = _Logged()
    watched = [logging.getLogger(name) for name in loggers]
    for logger in watched:
        logger.addHandler(watch)
    try:
        value, exact = compute()
    finally:
        for logger in watched:
            logger.removeHandler(watch)
    return value, exact, watch.count


def reuse(kind: str, text: Any, compute: Callable[[], Tuple[Any, bool]], *, environment: Any = None,
          loggers: Tuple[str, ...] = ()) -> Any:
    """The value ``compute()`` gives for ``text`` in ``environment``, computed at most once per run while it is exact.
    ``compute`` returns ``(immutable value, exact)``; ``environment`` is hashable and compared by equality; a record
    from one of ``loggers`` during the computation makes it not storable. No scope, or a ``text`` that is not a str:
    computed, never stored."""
    scope = _SCOPE.get()
    if scope is None or type(text) is not str:
        return compute()[0]
    key = (kind, text, environment)
    headroom = _headroom()
    stored = scope._results.get(key)
    if stored is not None and headroom >= stored[1]:
        _count(scope.hits, kind)
        return stored[0]
    if stored is None:
        try:
            value, exact, logged = _deeper(CERTIFIED_MARGIN, lambda: _observed(compute, loggers))
        except RecursionError:
            value, exact, logged = None, STACK, 0
        if exact is True:
            # a success CERTIFIED_MARGIN frames deeper: the caller's own success, known down to that headroom
            if logged:  # its records were written once, as a fresh computation writes them; a reuse would not
                _count(scope.uncached, kind)
            else:
                scope._results[key] = (value, headroom - CERTIFIED_MARGIN)
                _count(scope.misses, kind)
            return value
        if exact is not STACK:
            # a failure that is not the recursion limit's is the same failure at any depth: never stored
            _count(scope.uncached, kind)
            return value
    # Computed where the caller asked, exactly as without reuse
    value, exact, logged = _observed(compute, loggers)
    if exact is True and not logged:
        scope._results[key] = (value, headroom if stored is None else min(headroom, stored[1]))
        _count(scope.misses, kind)
    else:
        _count(scope.uncached, kind)
    return value


def _deeper(frames: int, fn: Callable[[], Any]) -> Any:
    return _deeper(frames - 1, fn) if frames else fn()


__all__ = ["CERTIFIED_MARGIN", "KEY_IS_EXACT_TEXT", "STACK", "RunScope", "current_scope", "reuse", "run_scope"]
