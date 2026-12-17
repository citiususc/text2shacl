"""Preventive, shared provider rate limiting.

The reactive policy (``policy.call_with_policy``: retries, Retry-After, backoff,
optional shared cooldown) answers a provider's HTTP 429 after it happened. This
module adds *admission*: before each physical attempt is sent, the request's
need is reserved in a ledger shared by every process and thread of the same
quota scope, and the attempt waits locally until it fits the configured
allowances. Off by default; behaviour is then exactly the reactive one.

Model (mirrors the provider's documented accounting, design
``PREVENTIVE_RATE_LIMITER_DESIGN.md``): a sliding window ledger. Each admitted
attempt holds an entry: its output reservation (``max_tokens``) and input
estimate while pending; after the attempt it is *settled* — success: the
reported usage (the unused reservation is credited back); HTTP 429 (rejected
before admission): zero tokens; any other failure: the full reservation stays.
Token entries expire one window after settlement; request counts one window
after admission. A pending entry expires only with its lease (a crashed
process cannot hold capacity forever).

Clocks: entries carry wall-clock seconds (shared, persistent); waits and
deadlines use the caller's monotonic clock (never persisted).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Callable, Dict, Optional
from urllib.parse import urlsplit

from text2shacl.inference.policy import ModelDeadlineExceeded

STATE_VERSION = 1
TOKEN_WINDOW_SECONDS = 60.0
POLL_SECONDS = 1.0               # re-check interval while only pending entries (or an older waiter) block
FUTURE_TOLERANCE_SECONDS = 1.0   # a timestamp further in the future is clamped (backward clock jump)
LEASE_MARGIN_SECONDS = 60.0
ON_STATE_ERROR = ("fail", "local")
LIMIT_NAMES = ("output_tokens_per_minute", "input_tokens_per_minute", "requests_per_minute", "requests_per_second")
# Input estimate (ITPM only): measured reported-input-tokens / characters p50 0.258, p99 0.323, max 0.390.
INPUT_TOKENS_PER_CHAR = 0.40
INPUT_TOKENS_PER_MESSAGE = 16


class RateLimitError(RuntimeError):
    """Base of the limiter's own failures (never a provider error)."""


class RateLimitImpossible(RateLimitError):
    """The request needs more than a whole allowance: it could never be admitted (a configuration problem)."""


class RateLimiterUnavailable(RateLimitError):
    """The shared state cannot be used and ``on_state_error`` is ``fail``."""


class RateLimitWaitExceeded(ModelDeadlineExceeded):
    """Admission could not happen within the call's deadline or ``max_wait_seconds``."""


@dataclass(frozen=True)
class RateLimitPolicy:
    """The limiter's configuration (validated by the run configuration; checked again here)."""

    enabled: bool = False
    scope: Optional[str] = None
    output_tokens_per_minute: Optional[int] = None
    input_tokens_per_minute: Optional[int] = None
    requests_per_minute: Optional[int] = None
    requests_per_second: Optional[int] = None
    safety_fraction: float = 0.9
    max_wait_seconds: float = 600.0
    lock_timeout_seconds: float = 5.0
    state_dir: Optional[str] = None
    on_state_error: str = "fail"

    def allowances(self) -> Dict[str, int]:
        """Each configured limit after the safety fraction (floor; at least 1)."""
        return {name: max(1, math.floor(getattr(self, name) * self.safety_fraction))
                for name in LIMIT_NAMES if getattr(self, name) is not None}

    def validate(self) -> None:
        if not self.enabled:
            return
        problems = []
        if not any(getattr(self, name) is not None for name in LIMIT_NAMES):
            problems.append("an enabled rate limit needs at least one limit")
        for name in LIMIT_NAMES:
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                problems.append(f"{name} must be a positive integer")
        if not (isinstance(self.safety_fraction, (int, float)) and 0 < self.safety_fraction <= 1):
            problems.append("safety_fraction must be in (0, 1]")
        for name in ("max_wait_seconds", "lock_timeout_seconds"):
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
                problems.append(f"{name} must be a positive number")
        if self.on_state_error not in ON_STATE_ERROR:
            problems.append(f"on_state_error must be one of {', '.join(ON_STATE_ERROR)}")
        if problems:
            raise ValueError("; ".join(problems))


RESERVATION_KINDS = ("chat", "embedding")


@dataclass(frozen=True)
class Reservation:
    """What one physical attempt needs: its output reservation (max_tokens) and an input estimate. ``kind`` names the
    attempt's unit family (``chat`` or ``embedding``): a limiter that counts units separately (a daily budget) reads it;
    the provider rate limiter ignores it."""

    output_tokens: int
    input_tokens: int = 0
    kind: str = "chat"

    def __post_init__(self):
        if self.kind not in RESERVATION_KINDS:
            raise ValueError(f"unknown reservation kind {self.kind!r}; expected one of {', '.join(RESERVATION_KINDS)}")


@dataclass
class Ticket:
    """An admitted attempt (one ledger entry). Settled at most once."""

    entry_id: str
    reservation: Reservation
    settled: bool = False


def estimate_input_tokens(messages) -> int:
    """A conservative input-token estimate from message contents (no tokenizer dependency)."""
    chars = 0
    for message in messages or []:
        content = message.get("content") if isinstance(message, dict) else getattr(message, "content", message)
        chars += len(content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, default=str))
    return math.ceil(INPUT_TOKENS_PER_CHAR * chars) + INPUT_TOKENS_PER_MESSAGE * len(messages or [])


def scope_key(policy: RateLimitPolicy, backend: str, base_url: Optional[str], model: str) -> str:
    """A stable, secret-free key of the quota scope: the configured scope, else backend + host + model."""
    if policy.scope:
        material = ["scope", policy.scope]
    else:
        material = [backend, (urlsplit(base_url or "").hostname or "").lower(), model]
    return hashlib.sha256(json.dumps(material).encode()).hexdigest()


def default_state_dir() -> str:
    return os.environ.get("TEXT2SHACL_PROVIDER_STATE_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "text2shacl",
                                                                       "provider_state")


def _empty_state() -> dict:
    return {"version": STATE_VERSION, "entries": [], "waiters": [], "blackout_until": 0.0}


def _count(value) -> bool:
    """A provider-reported token count: a non-negative int, never a boolean."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _finite(value) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # An int too large for a float is corruption, not a crash
        return False


def _amount(value) -> bool:
    return _finite(value) and value >= 0


def _well_formed(state) -> bool:
    """Every field the ledger rules read is present, finite and in its domain (amounts >= 0). Anything else is
    corrupt: quarantined and replaced by a blackout, never trusted."""
    if not isinstance(state, dict) or state.get("version") != STATE_VERSION:
        return False
    if not isinstance(state.get("entries"), list) or not isinstance(state.get("waiters"), list):
        return False
    for entry in state["entries"]:
        if not (isinstance(entry, dict) and isinstance(entry.get("id"), str) and _finite(entry.get("t"))
                and "s" in entry and (entry["s"] is None or _finite(entry["s"]))
                and _amount(entry.get("out")) and _amount(entry.get("in")) and _finite(entry.get("lease"))):
            return False
    for waiter in state["waiters"]:
        if not (isinstance(waiter, dict) and isinstance(waiter.get("id"), str)
                and _finite(waiter.get("since")) and _finite(waiter.get("lease"))):
            return False
    return _finite(state.get("blackout_until", 0.0))


class _FileStore:
    """The shared state: one JSON file per scope, replaced atomically under a stable lock file."""

    def __init__(self, directory: str, key: str):
        self.directory, self.path = directory, os.path.join(directory, key + ".json")
        self.key = key

    def transaction(self, change, lock_timeout: float) -> tuple:
        """Run ``change(state, recovered) -> (result, modified)`` under the exclusive lock (waited for at most
        ``lock_timeout`` real seconds). Returns (acquired, result, recovered). Raises OSError when the directory
        or files cannot be used."""
        os.makedirs(self.directory, exist_ok=True)
        with open(self.path + ".lock", "a") as lock:
            give_up = time.monotonic() + max(0.0, lock_timeout)
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= give_up:
                        return False, None, False
                    time.sleep(0.005)
            try:
                state, recovered = self._load()
                result, modified = change(state, recovered)
                if modified or recovered:
                    self._save(state)
                return True, result, recovered
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _load(self):
        try:
            with open(self.path) as source:
                state = json.load(source)
        except FileNotFoundError:
            return _empty_state(), False
        except (ValueError, UnicodeDecodeError, RecursionError):  # R7: nesting too deep is corruption too
            state = None
        if state is not None and _well_formed(state):
            return state, False
        # Corrupt or partial: keep it for inspection, never silently trust or drop it.
        os.replace(self.path, f"{self.path}.corrupt-{int(time.time() * 1000)}")
        return _empty_state(), True

    def _save(self, state) -> None:
        fd, temporary = tempfile.mkstemp(dir=self.directory, prefix=self.key + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as target:
                json.dump(state, target, separators=(",", ":"))
                target.flush()
                os.fsync(target.fileno())
            os.replace(temporary, self.path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


class _MemoryStore:
    """In-process fallback (``on_state_error: local``): same rules, no cross-process coordination."""

    def __init__(self):
        self.state, self.lock = _empty_state(), threading.Lock()

    def transaction(self, change, lock_timeout: float) -> tuple:
        if not self.lock.acquire(timeout=max(0.0, lock_timeout)):
            return False, None, False
        try:
            result, _ = change(self.state, False)
            return True, result, False
        finally:
            self.lock.release()


class SharedRateLimiter:
    """Admission and settlement of physical attempts against shared sliding-window allowances."""

    def __init__(self, policy: RateLimitPolicy, key: str, *, wall_clock=None, monotonic=None, sleep=None,
                 logger=None):
        policy.validate()
        if not policy.enabled:
            raise ValueError("a SharedRateLimiter needs an enabled policy")
        self.policy, self.key = policy, key
        self.allowance = policy.allowances()
        self.wall_clock, self.monotonic = wall_clock or time.time, monotonic or time.monotonic
        self.sleep, self.logger = sleep or time.sleep, logger
        self.store = _FileStore(policy.state_dir or default_state_dir(), key)
        self.local_fallback = False
        self._fallback_lock = threading.Lock()

    # -- the ledger rules (pure functions of a state and a time) ---------------------------------------------------

    @staticmethod
    def _prune(state: dict, now: float) -> None:
        for item in state["entries"] + state["waiters"]:
            # Backward clock jump: a timestamp in the future is clamped to now, and the lease moves back by the same
            # amount, so neither an entry nor a dead claim outlives its own lifetime.
            jump = max((item[key] - now for key in ("t", "s", "since")
                        if item.get(key) is not None and item[key] > now + FUTURE_TOLERANCE_SECONDS), default=0.0)
            if jump > 0:
                for key in ("t", "s", "since"):
                    if item.get(key) is not None and item[key] > now:
                        item[key] = now
                item["lease"] -= jump
        if state.get("blackout_until", 0.0) > now + TOKEN_WINDOW_SECONDS:
            state["blackout_until"] = now + TOKEN_WINDOW_SECONDS

        def alive(entry):
            if entry["s"] is None:
                return entry["lease"] > now
            return max(entry["s"] + TOKEN_WINDOW_SECONDS, entry["t"] + TOKEN_WINDOW_SECONDS) > now

        state["entries"] = [e for e in state["entries"] if alive(e)]
        state["waiters"] = [w for w in state["waiters"] if w["lease"] > now]

    def _usage(self, state: dict, now: float) -> Dict[str, float]:
        used = {}
        tokens = [e for e in state["entries"] if e["s"] is None or e["s"] + TOKEN_WINDOW_SECONDS > now]
        if "output_tokens_per_minute" in self.allowance:
            used["output_tokens_per_minute"] = sum(e["out"] for e in tokens)
        if "input_tokens_per_minute" in self.allowance:
            used["input_tokens_per_minute"] = sum(e["in"] for e in tokens)
        if "requests_per_minute" in self.allowance:
            used["requests_per_minute"] = sum(1 for e in state["entries"] if e["t"] + TOKEN_WINDOW_SECONDS > now)
        if "requests_per_second" in self.allowance:
            used["requests_per_second"] = sum(1 for e in state["entries"] if e["t"] + 1.0 > now)
        return used

    def _need(self, reservation: Reservation) -> Dict[str, float]:
        need = {"output_tokens_per_minute": reservation.output_tokens,
                "input_tokens_per_minute": reservation.input_tokens,
                "requests_per_minute": 1, "requests_per_second": 1}
        return {name: need[name] for name in self.allowance}

    def _wait_for(self, state: dict, now: float, name: str, deficit: float) -> float:
        """Seconds until ``deficit`` of limit ``name`` is freed by expiries alone (inf if pending entries must
        settle first)."""
        if name in ("requests_per_minute", "requests_per_second"):
            window = TOKEN_WINDOW_SECONDS if name == "requests_per_minute" else 1.0
            times = sorted(e["t"] + window for e in state["entries"] if e["t"] + window > now)
            index = int(math.ceil(deficit)) - 1
            return max(0.0, times[index] - now) if 0 <= index < len(times) else math.inf
        field_name = "out" if name == "output_tokens_per_minute" else "in"
        freed = 0.0
        for expiry, amount in sorted((e["s"] + TOKEN_WINDOW_SECONDS, e[field_name]) for e in state["entries"]
                                     if e["s"] is not None and e["s"] + TOKEN_WINDOW_SECONDS > now):
            freed += amount
            if freed >= deficit:
                return max(0.0, expiry - now)
        return math.inf

    # -- admission ------------------------------------------------------------------------------------------------

    def acquire(self, reservation: Reservation, *, remaining: Callable[[], float],
                telemetry: Optional[dict] = None) -> Ticket:
        """Wait until ``reservation`` fits, then record it. ``remaining()``: seconds left before the call's
        deadline. Raises RateLimitImpossible, RateLimitWaitExceeded or RateLimiterUnavailable."""
        stats = self._stats(telemetry)
        need = self._need(reservation)
        too_large = [name for name, amount in need.items() if amount > self.allowance[name]]
        if too_large:
            raise RateLimitImpossible(
                "the request can never fit the rate limit: " + ", ".join(
                    f"{name} needs {need[name]} > allowance {self.allowance[name]}" for name in too_large))
        entry_id, waiter_id = uuid.uuid4().hex, uuid.uuid4().hex
        started = self.monotonic()
        budget_end = started + self.policy.max_wait_seconds
        registered = False
        while True:
            planned = {}

            def change(state, recovered):
                now = self.wall_clock()
                if recovered:
                    planned["recovered"] = True
                self._prune(state, now)
                if state.get("blackout_until", 0.0) > now:
                    planned["wait"], planned["blocked"] = state["blackout_until"] - now, ["state_recovery"]
                else:
                    older = [w for w in state["waiters"] if w["id"] != waiter_id
                             and (w["since"], w["id"]) < (self._my_since(state, waiter_id, now), waiter_id)]
                    used = self._usage(state, now)
                    over = {name: used[name] + need[name] - self.allowance[name] for name in need
                            if used[name] + need[name] > self.allowance[name]}
                    if not over and not older and (remaining() <= 0 or self.monotonic() > budget_end):
                        # Woke up (or got the lock) too late: never admit after the deadline or max_wait
                        # Never admit after either time bound has expired.
                        planned["wait"], planned["blocked"] = 0.0, ["deadline"]
                        planned["late"] = True
                        return None, False
                    if not over and not older:
                        state["entries"].append({
                            "id": entry_id, "t": now, "s": None, "out": reservation.output_tokens,
                            "in": reservation.input_tokens, "pid": os.getpid(),
                            "lease": now + self._lease_seconds(remaining)})
                        state["waiters"] = [w for w in state["waiters"] if w["id"] != waiter_id]
                        planned["admitted"] = True
                        return None, True
                    waits = [self._wait_for(state, now, name, deficit) for name, deficit in over.items()]
                    wait = max(waits) if waits else POLL_SECONDS
                    if older or math.isinf(wait) or any(e["s"] is None for e in state["entries"]):
                        wait = min(wait, POLL_SECONDS)
                    planned["wait"], planned["blocked"] = wait, sorted(over) + (["fifo"] if older else [])
                # Register or refresh this waiter's claim, alive at least until it wakes up again.
                since = self._my_since(state, waiter_id, now)
                lease = now + planned["wait"] + POLL_SECONDS + self.policy.lock_timeout_seconds
                state["waiters"] = [w for w in state["waiters"] if w["id"] != waiter_id]
                state["waiters"].append({"id": waiter_id, "since": since, "lease": lease})
                return None, True

            lock_began = self.monotonic()
            acquired = self._transaction(change, self._lock_budget(remaining, budget_end))
            stats["lock_wait_seconds"] += max(0.0, self.monotonic() - lock_began)
            if planned.get("recovered"):
                stats["state_recovered"] += 1
            if acquired and planned.get("admitted"):
                stats["admissions"] += 1
                stats["admitted_at_unix"].append(round(self.wall_clock(), 3))
                stats["reserved_output_tokens"] += reservation.output_tokens
                stats["estimated_input_tokens"] += reservation.input_tokens
                return Ticket(entry_id, reservation)
            if not acquired:
                planned["wait"], planned["blocked"] = 0.0, ["lock"]
            elif not planned.get("late"):
                registered = True  # this attempt's FIFO claim is in the ledger
            for reason in planned["blocked"]:
                stats["blocked_by"][reason] = stats["blocked_by"].get(reason, 0) + 1
            wait = planned["wait"]
            if planned.get("late"):
                if registered:
                    self._withdraw(waiter_id, self._lock_budget(remaining, budget_end))
                raise RateLimitWaitExceeded("the request could only be admitted after the call's deadline or "
                                            f"max_wait_seconds {self.policy.max_wait_seconds:g}s: not sent")
            if self.monotonic() + wait > budget_end:
                if registered:
                    self._withdraw(waiter_id, self._lock_budget(remaining, budget_end))
                raise RateLimitWaitExceeded(
                    f"rate limit admission would exceed max_wait_seconds {self.policy.max_wait_seconds:g}s "
                    f"(blocked by {', '.join(planned['blocked'])})")
            if remaining() <= 0 or (wait > 0 and wait >= remaining()):
                if registered:
                    self._withdraw(waiter_id, self._lock_budget(remaining, budget_end))
                raise RateLimitWaitExceeded(
                    f"no time left within the call's deadline for rate limit admission "
                    f"(blocked by {', '.join(planned['blocked'])})")
            if wait > 0:
                began = self.monotonic()
                try:
                    self.sleep(wait)
                finally:
                    stats["wait_seconds"] += max(0.0, self.monotonic() - began)
                    stats["polls"] += 1

    @staticmethod
    def _my_since(state, waiter_id, now) -> float:
        for waiter in state["waiters"]:
            if waiter["id"] == waiter_id:
                return waiter["since"]
        return now

    def _lease_seconds(self, remaining) -> float:
        return max(0.0, remaining()) + LEASE_MARGIN_SECONDS

    def _lock_budget(self, remaining, budget_end) -> float:
        """The longest this attempt may wait for the lock: the lock timeout, max_wait and the call deadline.
        The minimum of these bounds applies. Zero still tries the lock once."""
        return max(0.0, min(self.policy.lock_timeout_seconds, remaining(), budget_end - self.monotonic()))

    def _withdraw(self, waiter_id: str, lock_timeout: float) -> None:
        def change(state, recovered):
            before = len(state["waiters"])
            state["waiters"] = [w for w in state["waiters"] if w["id"] != waiter_id]
            return None, len(state["waiters"]) != before
        try:
            self._transaction(change, lock_timeout)
        except RateLimiterUnavailable:
            pass  # the claim expires with its lease

    def release(self, ticket: Ticket, *, telemetry: Optional[dict] = None,
                lock_timeout: Optional[float] = None) -> None:
        """Withdraw an admitted reservation whose request was never sent (e.g. the deadline passed between
        admission and sending): nothing was consumed. Without the lock, the entry keeps its reservation until its
        lease ends (conservative)."""
        if ticket.settled:
            return
        ticket.settled = True

        def change(state, recovered):
            before = len(state["entries"])
            state["entries"] = [e for e in state["entries"] if e["id"] != ticket.entry_id]
            return None, len(state["entries"]) != before
        stats = self._stats(telemetry)
        wait = self.policy.lock_timeout_seconds if lock_timeout is None else max(0.0, lock_timeout)
        if not self._transaction(change, min(wait, self.policy.lock_timeout_seconds), stats):
            stats["settle_lock_timeouts"] += 1

    # -- settlement -----------------------------------------------------------------------------------------------

    def settle(self, ticket: Ticket, *, status: Optional[int] = None, usage: Optional[dict] = None,
               succeeded: bool = False, telemetry: Optional[dict] = None) -> None:
        """Record the attempt's outcome (once). ``succeeded`` with ``usage`` (provider-reported
        prompt/completion tokens) credits back the unused reservation; HTTP 429 releases the tokens (rejected
        before admission); anything else keeps the full reservation for one window."""
        if ticket.settled:
            return
        ticket.settled = True
        out, inp = ticket.reservation.output_tokens, ticket.reservation.input_tokens
        if succeeded and isinstance(usage, dict):
            completion, prompt = usage.get("completion_tokens"), usage.get("prompt_tokens")
            if _count(completion):
                out = completion
            if _count(prompt):
                inp = prompt
        elif not succeeded and status == 429:
            out, inp = 0, 0

        def change(state, recovered):
            now = self.wall_clock()
            for entry in state["entries"]:
                if entry["id"] == ticket.entry_id:
                    entry.update(s=now, out=out, **{"in": inp})
                    return None, True
            return None, False  # pruned by its lease or a recovery: nothing to settle

        stats = self._stats(telemetry)
        stats["settled_output_tokens"] += out
        stats["settled_input_tokens"] += inp
        acquired = self._transaction(change, self.policy.lock_timeout_seconds, stats)
        if not acquired:
            stats["settle_lock_timeouts"] += 1  # the entry keeps its full reservation until its lease ends

    # -- plumbing -------------------------------------------------------------------------------------------------

    def _transaction(self, change, lock_timeout, stats: Optional[dict] = None) -> bool:
        def guarded(state, recovered):
            if recovered:  # a corrupt state found by ANY transaction: one window of full occupancy (R1)
                state["blackout_until"] = max(state.get("blackout_until", 0.0),
                                              self.wall_clock() + TOKEN_WINDOW_SECONDS)
                if stats is not None:
                    stats["state_recovered"] += 1
                elif self.logger is not None:
                    self.logger("rate limiter state was corrupt: quarantined, one-window blackout installed")
            return change(state, recovered)
        if not self.local_fallback:
            try:
                acquired, _, _ = self.store.transaction(guarded, lock_timeout)
                return acquired
            except OSError as exc:
                if self.policy.on_state_error == "fail":
                    raise RateLimiterUnavailable(f"the rate limiter's shared state cannot be used: "
                                                 f"{type(exc).__name__}: {exc}") from exc
                with self._fallback_lock:
                    if not self.local_fallback:
                        self.store, self.local_fallback = _MemoryStore(), True
                        if self.logger is not None:
                            self.logger(f"rate limiter state unusable ({type(exc).__name__}); this process "
                                        f"continues with a local, uncoordinated ledger")
        acquired, _, _ = self.store.transaction(guarded, lock_timeout)
        return acquired

    def _stats(self, telemetry: Optional[dict]) -> dict:
        container = telemetry if telemetry is not None else {}
        stats = container.get("limiter")
        if stats is None:
            stats = container["limiter"] = {
                "scope_id": self.key[:12], "allowance": dict(self.allowance), "admissions": 0, "polls": 0,
                "wait_seconds": 0.0, "lock_wait_seconds": 0.0, "blocked_by": {}, "reserved_output_tokens": 0,
                "settled_output_tokens": 0, "estimated_input_tokens": 0, "settled_input_tokens": 0,
                "state_recovered": 0, "settle_lock_timeouts": 0, "local_fallback": False, "admitted_at_unix": []}
        stats["local_fallback"] = self.local_fallback
        return stats


_LIMITERS: Dict[tuple, SharedRateLimiter] = {}
_LIMITERS_LOCK = threading.Lock()


def limiter_for(policy: RateLimitPolicy, key: str, logger=None) -> SharedRateLimiter:
    """The process's limiter for (policy, scope key): every model wrapper of a scope shares it."""
    with _LIMITERS_LOCK:
        limiter = _LIMITERS.get((policy, key))
        if limiter is None:
            limiter = _LIMITERS[(policy, key)] = SharedRateLimiter(policy, key, logger=logger)
        return limiter


@dataclass
class ChainedTicket:
    """One physical attempt admitted by every limiter of a chain (in order); settled or released once for all."""

    tickets: tuple
    settled: bool = False


class ChainedLimiter:
    """Admission of one physical attempt through several limiters in order (an execution's attempt
    limiter — the service's daily budget — first, then the provider's own rate limiter). Same protocol as
    ``SharedRateLimiter``. When a later limiter refuses or fails, the earlier admissions are released (never sent: no
    consumption); settlement and release reach every limiter, a failure of one — an ``Exception`` or an interrupt
    (``BaseException``) — never skipping the others; after all were visited the first interrupt is re-raised, else
    the first ordinary failure."""

    def __init__(self, *limiters):
        self.limiters = tuple(limiters)

    def acquire(self, reservation, *, remaining, telemetry=None):
        tickets = []
        try:
            for limiter in self.limiters:
                tickets.append(limiter.acquire(reservation, remaining=remaining, telemetry=telemetry))
        except BaseException:
            for limiter, ticket in zip(self.limiters, tickets):
                try:
                    limiter.release(ticket, telemetry=telemetry, lock_timeout=0.0)
                except Exception:  # noqa: BLE001 - the original refusal is what the caller must see
                    pass
            raise
        return ChainedTicket(tuple(tickets))

    def _each(self, method, ticket, **kwargs):
        if ticket.settled:
            return
        ticket.settled = True
        failure = interrupt = None
        for limiter, inner in zip(self.limiters, ticket.tickets):
            try:
                getattr(limiter, method)(inner, **kwargs)
            except Exception as exc:  # noqa: BLE001 - every limiter is visited
                failure = failure or exc
            except BaseException as exc:  # an interrupt: every limiter is still visited, and it is never hidden
                interrupt = interrupt or exc
        # An interrupt wins over an ordinary failure (a caller may swallow an Exception, never an interrupt);
        # otherwise the first failure.
        if interrupt is not None:
            raise interrupt
        if failure is not None:
            raise failure

    def settle(self, ticket, **outcome):
        self._each("settle", ticket, **outcome)

    def release(self, ticket, **kwargs):
        self._each("release", ticket, **kwargs)


def chain_limiters(*limiters):
    """The admission of a physical attempt through ``limiters`` in order, skipping ``None``: ``None`` when there is
    none, the limiter itself when there is one (no wrapper: behaviour and telemetry unchanged), else a
    ``ChainedLimiter``."""
    present = tuple(limiter for limiter in limiters if limiter is not None)
    if not present:
        return None
    return present[0] if len(present) == 1 else ChainedLimiter(*present)
