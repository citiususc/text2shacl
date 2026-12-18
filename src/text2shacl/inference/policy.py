"""Provider retries and timeouts: one policy, the same for every backend.

``RetryPolicy`` retries a call that failed for a *transient provider reason*
(a connection error, a timeout, HTTP 429, a recoverable 5xx); it never retries
an invalid model output or any other error. ``max_retries`` counts retries
after the initial call. Delays grow exponentially, capped by
``max_delay_seconds``.

``TimeoutPolicy``: ``connect_seconds`` and ``read_seconds`` bound each attempt;
``model_seconds`` is the deadline of the whole logical call — initial attempt,
retries and the delays between them included — so more retries never extend
the longest a call can take.

Both come from run configuration; cooldown storage is explicitly opt-in.
"""

from __future__ import annotations

import time
import os
import json
import math
import random
import hashlib
import tempfile
import fcntl
from urllib.parse import urlsplit
from email.utils import parsedate_to_datetime
from dataclasses import dataclass
from typing import Callable, Optional, TypeVar

from text2shacl.runtime.log import scrub_exception

T = TypeVar("T")


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 3
    initial_delay_seconds: float = 1.0
    backoff_multiplier: float = 2.0
    max_delay_seconds: float = 30.0

    respect_retry_after: bool = True
    jitter_fraction: float = 0.0
    coordinate_cooldown: bool = False

    def delay(self, retry_index: int) -> float:
        """The delay before retry number ``retry_index`` (0 for the first retry)."""
        return min(self.initial_delay_seconds * self.backoff_multiplier ** retry_index, self.max_delay_seconds)


@dataclass(frozen=True)
class TimeoutPolicy:
    connect_seconds: float = 60.0
    read_seconds: float = 1800.0
    model_seconds: float = 1800.0


class ProviderError(RuntimeError):
    """A provider call that failed. ``transient`` failures may be retried."""

    def __init__(self, message: str, *, transient: bool, status: Optional[int] = None,
                 retry_after_seconds: Optional[float] = None):
        super().__init__(message)
        self.transient, self.status = transient, status
        self.retry_after_seconds = retry_after_seconds


class ModelDeadlineExceeded(TimeoutError):
    """The logical call's ``model_seconds`` deadline passed (retries included)."""


# HTTP statuses that signal a transient provider condition.
TRANSIENT_STATUSES = frozenset({408, 429, 500, 502, 503, 504})


def is_transient_status(status: int) -> bool:
    return status in TRANSIENT_STATUSES


class Deadline:
    """The remaining time of one logical call."""

    def __init__(self, seconds: float, clock: Callable[[], float] = time.monotonic):
        self.clock, self.end = clock, clock() + seconds

    def request(self, function, *args, **kwargs):
        """Measure only provider IO, excluding adapter parsing and throttling."""
        began = self.clock()
        try:
            return function(*args, **kwargs)
        finally:
            self.request_seconds = max(0.0, self.clock() - began)

    def remaining(self) -> float:
        return self.end - self.clock()


def parse_retry_after(value, now=None) -> Optional[float]:
    """Parse delta seconds or an HTTP date; ignore invalid/nonfinite values."""
    if value is None:
        return None
    try:
        seconds = float(value)
    except (ValueError, TypeError):
        try:
            seconds = parsedate_to_datetime(value).timestamp() - (time.time() if now is None else now)
        except (ValueError, TypeError, OverflowError):
            return None
    return max(0.0, seconds) if math.isfinite(seconds) else None


class ProviderCooldown:
    """Optional shared wall-clock cooldown. A stable lock survives atomic replacement."""

    def __init__(self, base_url, model, *, wall_clock=None):
        self.directory = os.environ.get("TEXT2SHACL_PROVIDER_STATE_DIR")
        self.key = hashlib.sha256(json.dumps([urlsplit(base_url).hostname or "", model]).encode()).hexdigest()
        self.wall_clock = wall_clock or time.time

    @staticmethod
    def _lock(handle, lock_timeout):
        """Take the exclusive lock; never wait past ``lock_timeout`` seconds (None: wait as long as needed).
        A stalled holder must not keep a call alive beyond its deadline."""
        if lock_timeout is None:
            fcntl.flock(handle, fcntl.LOCK_EX)
            return True
        give_up = time.monotonic() + max(0.0, lock_timeout)
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except BlockingIOError:
                left = give_up - time.monotonic()
                if left <= 0:
                    return False
                time.sleep(min(0.01, left))

    def _access(self, until=None, lock_timeout=None):
        if not self.directory:
            return 0.0
        temporary = None
        try:
            os.makedirs(self.directory, exist_ok=True)
            path = os.path.join(self.directory, self.key + ".json")
            with open(path + ".lock", "a") as lock:
                if not self._lock(lock, lock_timeout):
                    return 0.0  # coordination skipped: the caller's deadline comes first
                try:
                    with open(path) as source:
                        current = float(json.load(source)["cooldown_until"])
                    if not math.isfinite(current):
                        current = 0.0
                except (OSError, ValueError, TypeError, KeyError):
                    current = 0.0
                if until is not None:
                    current = max(current, until)
                    fd, temporary = tempfile.mkstemp(dir=self.directory, prefix=self.key + ".", suffix=".tmp")
                    with os.fdopen(fd, "w") as target:
                        json.dump({"cooldown_until": current}, target)
                    os.replace(temporary, path)
                return current
        except OSError:
            return 0.0
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)

    def remaining(self, lock_timeout=None):
        return max(0.0, self._access(lock_timeout=lock_timeout) - self.wall_clock())

    def publish(self, wait, lock_timeout=None):
        self._access(self.wall_clock() + wait, lock_timeout=lock_timeout)


def call_with_policy(attempt: Callable[[Deadline], T], retry: RetryPolicy, timeouts: TimeoutPolicy, *,
                     is_transient: Callable[[BaseException], bool],
                     sleep=None, clock=None, rng=None, cooldown=None, telemetry=None, before_attempt=None,
                     on_retry: Optional[Callable[[int, BaseException, float], None]] = None,
                     limiter=None, reservation=None, usage_of: Optional[Callable[[T], Optional[dict]]] = None) -> T:
    """Run one logical call, preserving the existing retry/deadline exception semantics.

    Optional telemetry is populated on success and attached to final exceptions.
    Cooldown waits precede every attempt and are separate from local retry waits.
    ``limiter`` (``rate_limit.SharedRateLimiter``, optional): every
    physical attempt is admitted against the shared allowances (``reservation``)
    after the cooldown and immediately before it is sent, and settled after it
    (``usage_of(result)``: the provider-reported usage of a successful attempt).
    Without a limiter the behaviour and telemetry are unchanged.
    """
    sleep, clock, rng = sleep or time.sleep, clock or time.monotonic, rng or random.random
    started = clock()
    deadline = Deadline(timeouts.model_seconds, clock)
    stats = telemetry if telemetry is not None else {}
    stats.update(attempts=0, retries=0, retry_statuses=[], retry_wait_seconds=0.0,
                 cooldown_wait_seconds=0.0, attempt_seconds=[], total_seconds=0.0)

    def pause(wait, field):
        began = clock()
        try:
            sleep(wait)
        finally:
            stats[field] += max(0.0, clock() - began)

    try:
        while True:
            if retry.coordinate_cooldown and cooldown is not None:
                while (wait := cooldown.remaining(lock_timeout=max(0.0, deadline.remaining()))) > 0:
                    if wait >= deadline.remaining():
                        pause(max(0.0, deadline.remaining()), "cooldown_wait_seconds")
                        raise ModelDeadlineExceeded(f"the model call exceeded its {timeouts.model_seconds:g}s deadline")
                    pause(wait, "cooldown_wait_seconds")
            if deadline.remaining() <= 0:
                raise ModelDeadlineExceeded(f"the model call exceeded its {timeouts.model_seconds:g}s deadline")
            if before_attempt is not None:
                before_attempt()
                if deadline.remaining() <= 0:
                    raise ModelDeadlineExceeded(f"the model call exceeded its {timeouts.model_seconds:g}s deadline")
            ticket = None
            if limiter is not None:  # admission: may wait locally; raises when it cannot happen in time
                ticket = limiter.acquire(reservation, remaining=deadline.remaining, telemetry=stats)
                if deadline.remaining() <= 0:  # admitted at the very end: never send after the deadline
                    _release(limiter, ticket, stats)
                    raise ModelDeadlineExceeded(f"the model call exceeded its {timeouts.model_seconds:g}s deadline")
            stats["attempts"] += 1
            stats["retries"] = stats["attempts"] - 1
            began = clock()
            deadline.request_seconds = None
            try:
                try:
                    result = attempt(deadline)
                finally:
                    stats["attempt_seconds"].append(deadline.request_seconds if deadline.request_seconds is not None
                                                     else max(0.0, clock() - began))
                if ticket is not None:
                    _settle(limiter, ticket, stats, succeeded=True, usage=_usage(usage_of, result))
                return result
            except BaseException as exc:
                status = getattr(exc, "status", None) or getattr(exc, "status_code", None)
                if ticket is not None and not ticket.settled:
                    _settle(limiter, ticket, stats, status=status)
                transient = is_transient(exc)
                wait = retry.delay(stats["retries"])
                after = getattr(exc, "retry_after_seconds", None)
                if after is None:
                    response = getattr(exc, "response", None)
                    after = parse_retry_after(response.headers.get("Retry-After")) if response is not None else None
                if retry.respect_retry_after and after is not None:
                    wait = max(wait, after)
                if retry.jitter_fraction:
                    wait *= 1 + rng() * retry.jitter_fraction
                wait = min(wait, retry.max_delay_seconds)
                if status == 429 and retry.coordinate_cooldown and cooldown is not None:
                    cooldown.publish(wait, lock_timeout=max(0.0, deadline.remaining()))
                if not transient or stats["retries"] >= retry.max_retries:
                    raise
                if wait >= deadline.remaining():
                    raise ModelDeadlineExceeded(
                        f"no time left for retry {stats['retries'] + 1} within the {timeouts.model_seconds:g}s deadline") from exc
                if on_retry is not None:
                    on_retry(stats["retries"] + 1, exc, wait)
                stats["retry_statuses"].append(status if status is not None else type(exc).__name__)
                pause(wait, "retry_wait_seconds")
    except BaseException as exc:
        try:
            exc.provider_telemetry = stats
        except Exception:
            pass
        # A provider may echo the credential it was sent in its error body: none of the call's text leaves here
        # with it. A withheld error keeps the call's telemetry.
        safe = scrub_exception(exc)
        if safe is not exc:
            safe.provider_telemetry = stats
            raise safe from None
        raise
    finally:
        stats["total_seconds"] = max(0.0, clock() - started)


def _usage(usage_of, result) -> Optional[dict]:
    """The reported usage of a successful attempt, or None (the full reservation then stays)."""
    try:
        usage = usage_of(result) if usage_of is not None else None
    except Exception:  # noqa: BLE001 - an unreadable usage is no usage
        return None
    return usage if isinstance(usage, dict) else None


def _release(limiter, ticket, stats) -> None:
    """Withdraw an admitted, unsent reservation; like ``_settle``, never raises (the entry then ends with its
    lease)."""
    try:
        # The deadline has passed: try the lock once, never wait for it; a release that cannot
        # take the lock leaves the reservation to expire with its lease (conservative).
        limiter.release(ticket, telemetry=stats, lock_timeout=0.0)
    except Exception as exc:  # noqa: BLE001
        ticket.settled = True
        limiter_stats = stats.setdefault("limiter", {})
        limiter_stats["settle_errors"] = limiter_stats.get("settle_errors", 0) + 1
        limiter_stats["last_settle_error"] = type(exc).__name__


def _settle(limiter, ticket, stats, **outcome) -> None:
    """Settle an admitted attempt; a settlement failure never replaces the attempt's own result or error (the
    entry then keeps its full reservation until its lease ends)."""
    try:
        limiter.settle(ticket, telemetry=stats, **outcome)
    except Exception as exc:  # noqa: BLE001 - recorded, never raised over the provider outcome
        ticket.settled = True
        limiter_stats = stats.setdefault("limiter", {})
        limiter_stats["settle_errors"] = limiter_stats.get("settle_errors", 0) + 1
        limiter_stats["last_settle_error"] = type(exc).__name__


def attempt_timeouts(timeouts: TimeoutPolicy, deadline: Deadline):
    """Per-attempt (connect, read) bounds, never beyond the call's deadline."""
    remaining = max(deadline.remaining(), 0.001)
    return min(timeouts.connect_seconds, remaining), min(timeouts.read_seconds, remaining)
