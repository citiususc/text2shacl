"""RL-PREVENTIVE: the shared preventive rate limiter (``text2shacl.inference.rate_limit``) and its integration
with the reactive policy (``policy.call_with_policy``), the Databricks adapter and the run configuration.

Deterministic: simulated clocks, a simulated provider, real files under a temporary directory, real threads and
processes for atomicity. No model, embedding or network call.
"""
from tests.support.paths import ROOT as TEST_ROOT
import copy
import fcntl
import json
import math
import multiprocessing
import os
import sys
import tempfile
import threading
import time


from text2shacl.inference import rate_limit as RL
from text2shacl.inference.policy import (ModelDeadlineExceeded, ProviderCooldown, ProviderError, RetryPolicy,
                                    TimeoutPolicy, call_with_policy)
from text2shacl.inference.rate_limit import (RateLimitImpossible, RateLimitPolicy, RateLimitWaitExceeded,
                                        RateLimiterUnavailable, Reservation, SharedRateLimiter,
                                        estimate_input_tokens, scope_key)

CHECKS = []
TMP = tempfile.mkdtemp(prefix="text2shacl-rl-test-")
BASE_WALL = 1_800_000_000.0


def check(name, value):
    CHECKS.append(bool(value))
    print(("ok  " if value else "FAIL ") + name)


class Clock:
    """Wall and monotonic clocks advanced only by sleep(); scheduled actions run when their time is reached."""

    def __init__(self):
        self.t, self.events, self.sleeps = 0.0, [], []

    def wall(self):
        return BASE_WALL + self.t

    def mono(self):
        return self.t

    def at(self, t, fn):
        self.events.append((t, fn))
        self.events.sort(key=lambda e: e[0])

    def sleep(self, dt):
        self.sleeps.append(dt)
        target = self.t + dt
        while self.events and self.events[0][0] <= target:
            when, fn = self.events.pop(0)
            self.t = max(self.t, when)
            fn()
        self.t = target


_COUNTER = [0]


def new_dir():
    _COUNTER[0] += 1
    path = os.path.join(TMP, f"s{_COUNTER[0]}")
    os.makedirs(path)
    return path


def policy(**kw):
    kw.setdefault("enabled", True)
    kw.setdefault("state_dir", new_dir())
    kw.setdefault("safety_fraction", 1.0)
    return RateLimitPolicy(**kw)


def limiter(pol, clock=None, key="k" * 64):
    clock = clock or Clock()
    return SharedRateLimiter(pol, key, wall_clock=clock.wall, monotonic=clock.mono, sleep=clock.sleep), clock


def forever():
    return 1e9


def state_of(lim):
    with open(lim.store.path) as f:
        return json.load(f)


def r3000(inp=0):
    return Reservation(output_tokens=3000, input_tokens=inp)


def main():
    # ---- configuration --------------------------------------------------------------------------------------
    check("disabled policy validates; enabling needs a limit",
          RateLimitPolicy().validate() is None and _raises(lambda: RateLimitPolicy(enabled=True).validate(), ValueError))
    for bad in ({"output_tokens_per_minute": 0}, {"output_tokens_per_minute": -5}, {"output_tokens_per_minute": 1.5},
                {"output_tokens_per_minute": True}, {"requests_per_minute": 10, "safety_fraction": 0},
                {"requests_per_minute": 10, "safety_fraction": 1.2}, {"requests_per_minute": 10, "max_wait_seconds": 0},
                {"requests_per_minute": 10, "lock_timeout_seconds": math.nan},
                {"requests_per_minute": 10, "on_state_error": "ignore"}):
        check(f"invalid policy refused: {bad}", _raises(lambda: RateLimitPolicy(enabled=True, **bad).validate(),
                                                         ValueError))
    check("a disabled policy cannot build a limiter", _raises(lambda: SharedRateLimiter(RateLimitPolicy(), "k"),
                                                               ValueError))
    check("allowances apply the safety fraction (floor)",
          RateLimitPolicy(enabled=True, output_tokens_per_minute=15000, requests_per_second=3,
                          safety_fraction=0.9).allowances() == {"output_tokens_per_minute": 13500,
                                                                "requests_per_second": 2})

    # ---- OTPM only: reservation, settlement credit-back, expiry --------------------------------------------
    lim, clock = limiter(policy(output_tokens_per_minute=9000))
    stats = {}
    tickets = [lim.acquire(r3000(), remaining=forever, telemetry=stats) for _ in range(3)]
    check("OTPM: three 3000 reservations fit 9000 at once, no wait", clock.t == 0 and stats["limiter"]["admissions"] == 3)
    check("OTPM: each attempt has its own entry id", len({t.entry_id for t in tickets}) == 3)
    check("OTPM: a fourth cannot be admitted before max_wait", _raises(
        lambda: limiter_with_wait(lim, 0.5).acquire(r3000(), remaining=forever), RateLimitWaitExceeded))
    clock.at(5, lambda: lim.settle(tickets[0], succeeded=True, usage={"completion_tokens": 500, "prompt_tokens": 100}))
    clock.at(8, lambda: lim.settle(tickets[1], succeeded=True, usage={"completion_tokens": 500, "prompt_tokens": 100}))
    lim.acquire(r3000(), remaining=forever, telemetry=stats)
    check("OTPM: credit-back of two settled replies admits the fourth once enough is unused (t=8)",
          abs(clock.t - 8) <= 1.0 + 1e-9 and clock.t >= 8)
    st = state_of(lim)
    outs = sorted(e["out"] for e in st["entries"])
    check("OTPM: settled entries hold the reported completion tokens", outs == [500, 500, 3000, 3000])
    check("OTPM: the state file holds no prompt text or credential",
          set(st) == {"version", "entries", "waiters", "blackout_until"}
          and all(set(e) <= {"id", "t", "s", "out", "in", "pid", "lease"} for e in st["entries"]))
    # expiry: settle all at t; a full reservation must wait until the window passes
    lim2, c2 = limiter(policy(output_tokens_per_minute=3000))
    a = lim2.acquire(r3000(), remaining=forever)
    lim2.settle(a, status=500)  # an error after sending keeps the full reservation
    s2 = {}
    lim2.acquire(r3000(), remaining=forever, telemetry=s2)
    check("expiry: a reservation kept after a 500 frees exactly one window after settlement",
          abs(c2.t - 60.0) < 1e-6 and abs(s2["limiter"]["wait_seconds"] - 60.0) < 1e-6
          and s2["limiter"]["blocked_by"].get("output_tokens_per_minute", 0) >= 1)

    lim2b, c2b = limiter(policy(output_tokens_per_minute=3000))
    a = lim2b.acquire(r3000(), remaining=forever)
    c2b.at(20, lambda: lim2b.settle(a, status=500))
    lim2b.acquire(r3000(), remaining=forever)
    check("expiry is counted from settlement (admitted t=0, settled t=20 -> free at t=80, not 60)",
          abs(c2b.t - 80.0) < 1e-6)
    lim2c, c2c = limiter(policy(output_tokens_per_minute=3000))
    a = lim2c.acquire(r3000(), remaining=forever)
    c2c.t = 20.0
    lim2c.settle(a, status=500)
    c2c.t = 61.0
    check("expiry probe at t=61: a reservation settled at t=20 still occupies the window",
          _raises(lambda: limiter_with_wait(lim2c, 0.5).acquire(r3000(), remaining=forever), RateLimitWaitExceeded))

    # ---- settlement table --------------------------------------------------------------------------------------
    lim3, c3 = limiter(policy(output_tokens_per_minute=100000, input_tokens_per_minute=100000))
    cases = {"success_usage": dict(succeeded=True, usage={"completion_tokens": 42, "prompt_tokens": 7}),
             "success_no_usage": dict(succeeded=True, usage=None),
             "http_429": dict(status=429), "http_500": dict(status=500), "timeout": dict(status=None)}
    ids = {}
    for name, outcome in cases.items():
        ticket = lim3.acquire(Reservation(3000, 900), remaining=forever)
        lim3.settle(ticket, **outcome)
        ids[name] = ticket.entry_id
    entries = {e["id"]: e for e in state_of(lim3)["entries"]}
    got = {name: (entries[i]["out"], entries[i]["in"]) for name, i in ids.items()}
    check("settlement: success with usage -> reported tokens", got["success_usage"] == (42, 7))
    check("settlement: success without usage -> full reservation kept", got["success_no_usage"] == (3000, 900))
    check("settlement: HTTP 429 (rejected before admission) -> zero tokens", got["http_429"] == (0, 0))
    check("settlement: 5xx / timeout after sending -> full reservation kept",
          got["http_500"] == (3000, 900) and got["timeout"] == (3000, 900))
    check("settlement: every outcome is settled (no pending entry left)",
          all(entries[i]["s"] is not None for i in ids.values()))
    t = lim3.acquire(Reservation(3000, 0), remaining=forever)
    lim3.settle(t, succeeded=True, usage={"completion_tokens": 1})
    lim3.settle(t, status=500)
    check("settlement: a second settlement of the same attempt is a no-op",
          {e["id"]: e for e in state_of(lim3)["entries"]}[t.entry_id]["out"] == 1)

    # ---- RPM / RPS / both ----------------------------------------------------------------------------------------
    lim4, c4 = limiter(policy(requests_per_minute=3))
    for _ in range(3):
        lim4.settle(lim4.acquire(r3000(), remaining=forever), status=429)
    lim4.acquire(r3000(), remaining=forever)
    check("RPM: a 429 still counts as a request; the fourth waits until the first leaves the window",
          abs(c4.t - 60.0) < 1e-6)
    lim5, c5 = limiter(policy(requests_per_second=2))
    for _ in range(5):
        lim5.acquire(Reservation(1), remaining=forever)
    check("RPS: two per second (5 requests need 2 s)", abs(c5.t - 2.0) < 1e-6)
    lim6, c6 = limiter(policy(requests_per_minute=10, output_tokens_per_minute=6000))
    a, _ = lim6.acquire(r3000(), remaining=forever), lim6.acquire(r3000(), remaining=forever)
    c6.at(10, lambda: lim6.settle(a, succeeded=True, usage={"completion_tokens": 0}))
    lim6.acquire(r3000(), remaining=forever)
    check("both limits: tokens block while requests fit; admitted once tokens are credited back (t=10)",
          10 <= c6.t <= 11)

    # ---- impossible requests, deadlines, max wait ----------------------------------------------------------------
    lim7, c7 = limiter(policy(output_tokens_per_minute=4500))
    check("impossible: need 5000 > allowance 4500 raises at once, without waiting",
          _raises(lambda: lim7.acquire(Reservation(5000), remaining=forever), RateLimitImpossible) and c7.t == 0
          and not c7.sleeps)
    check("RateLimitWaitExceeded is a ModelDeadlineExceeded", issubclass(RateLimitWaitExceeded, ModelDeadlineExceeded))
    lim8, c8 = limiter(policy(output_tokens_per_minute=3000))
    lim8.settle(lim8.acquire(r3000(), remaining=forever), status=500)
    s8 = {}
    check("deadline: a wait longer than the remaining deadline raises instead of sleeping past it",
          _raises(lambda: lim8.acquire(r3000(), remaining=lambda: 30.0, telemetry=s8), RateLimitWaitExceeded)
          and c8.t == 0)
    check("deadline: the refused attempt left no entry and no waiter claim",
          len(state_of(lim8)["entries"]) == 1 and state_of(lim8)["waiters"] == [])
    lim9, c9 = limiter(policy(output_tokens_per_minute=3000, max_wait_seconds=20))
    lim9.settle(lim9.acquire(r3000(), remaining=forever), status=500)
    check("max_wait_seconds: admission that needs 60 s with a 20 s cap raises",
          _raises(lambda: lim9.acquire(r3000(), remaining=forever), RateLimitWaitExceeded) and c9.t == 0)

    # ---- pending entries: lease, restart ------------------------------------------------------------------------
    pol = policy(output_tokens_per_minute=3000)
    lim10, c10 = limiter(pol)
    lim10.acquire(r3000(), remaining=lambda: 100.0)  # never settled: the process "crashed"
    restarted, _ = limiter(pol, clock=c10)  # a new process on the same state
    restarted.acquire(r3000(), remaining=forever)
    check("restart: a crashed attempt's pending reservation is released by its lease (deadline + 60 s), not before",
          abs(c10.t - 160.0) <= 1.0 + 1e-9 and c10.t >= 160.0)

    # ---- corrupt and partial state ---------------------------------------------------------------------------
    for label, content in (("garbage", "not json"), ("partial", '{"version": 1, "entries": [{"id": "x", "t"'),
                           ("wrong shape", '{"version": 1, "entries": {}, "waiters": []}'),
                           ("other version", '{"version": 99, "entries": [], "waiters": []}')):
        pol = policy(output_tokens_per_minute=9000)
        limc, cc = limiter(pol)
        os.makedirs(pol.state_dir, exist_ok=True)
        with open(limc.store.path, "w") as f:
            f.write(content)
        sc = {}
        limc.acquire(r3000(), remaining=forever, telemetry=sc)
        quarantined = [n for n in os.listdir(pol.state_dir) if ".corrupt-" in n]
        check(f"corrupt state ({label}): quarantined, one-window blackout (~60 s), then admitted, recorded",
              len(quarantined) == 1 and 59.0 <= cc.t <= 61.0 and sc["limiter"]["state_recovered"] == 1
              and sc["limiter"]["blocked_by"].get("state_recovery", 0) >= 1)

    # ---- clock jumps --------------------------------------------------------------------------------------------
    lim11, c11 = limiter(policy(output_tokens_per_minute=3000))
    lim11.settle(lim11.acquire(r3000(), remaining=forever), status=500)
    c11.t -= 3600  # wall clock goes back one hour
    lim11.acquire(r3000(), remaining=forever)
    check("backward clock jump: a future entry is clamped and expires within one window of the new now",
          c11.t - (-3600) <= 61.0)
    lim12, c12 = limiter(policy(output_tokens_per_minute=3000))
    lim12.settle(lim12.acquire(r3000(), remaining=forever), status=500)
    c12.t += 3600
    before = c12.t
    lim12.acquire(r3000(), remaining=forever)
    check("forward clock jump: old entries have expired (documented: the provider window is wall-clock too)",
          c12.t == before)

    # ---- lock and directory failures ---------------------------------------------------------------------------
    pol = policy(output_tokens_per_minute=9000, lock_timeout_seconds=0.05, max_wait_seconds=0.3)
    lim13 = SharedRateLimiter(pol, "l" * 64)
    os.makedirs(pol.state_dir, exist_ok=True)
    holder = open(lim13.store.path + ".lock", "a")
    fcntl.flock(holder, fcntl.LOCK_EX)
    s13 = {}
    began = time.monotonic()
    refused = _raises(lambda: lim13.acquire(r3000(), remaining=forever, telemetry=s13), RateLimitWaitExceeded)
    elapsed = time.monotonic() - began
    fcntl.flock(holder, fcntl.LOCK_UN)
    holder.close()
    check("lock held elsewhere: bounded (max_wait), never a bypass, recorded as lock waits",
          refused and elapsed < 2.0 and s13["limiter"]["blocked_by"].get("lock", 0) >= 1
          and s13["limiter"]["admissions"] == 0 and s13["limiter"]["lock_wait_seconds"] > 0)
    check("lock released: admission proceeds", lim13.acquire(r3000(), remaining=forever) is not None)
    blocker = os.path.join(new_dir(), "a-file")
    open(blocker, "w").close()
    bad = policy(output_tokens_per_minute=9000, state_dir=os.path.join(blocker, "sub"))
    check("unusable state directory + on_state_error fail: RateLimiterUnavailable (explicit, no bypass)",
          _raises(lambda: limiter(bad)[0].acquire(r3000(), remaining=forever), RateLimiterUnavailable))
    local_pol = policy(output_tokens_per_minute=6000, state_dir=os.path.join(blocker, "sub"), on_state_error="local")
    lim14, c14 = limiter(local_pol)
    s14 = {}
    lim14.acquire(r3000(), remaining=forever, telemetry=s14)
    lim14.acquire(r3000(), remaining=forever, telemetry=s14)
    check("on_state_error local: same limits in a local ledger (third 3000 refused within 1 s), recorded",
          s14["limiter"]["local_fallback"] is True
          and _raises(lambda: limiter_with_wait(lim14, 0.5).acquire(r3000(), remaining=forever),
                      RateLimitWaitExceeded))

    # ---- scopes and secrets -----------------------------------------------------------------------------------
    p = RateLimitPolicy(enabled=True, output_tokens_per_minute=9000)
    k1 = scope_key(p, "databricks", "https://adb-123.azuredatabricks.net/serving-endpoints?token=SECRET", "gpt-oss")
    k2 = scope_key(p, "databricks", "https://ADB-123.azuredatabricks.net/other/path", "gpt-oss")
    k3 = scope_key(p, "databricks", "https://adb-123.azuredatabricks.net/serving-endpoints", "qwen3-embedding")
    k4 = scope_key(p, "databricks", "https://adb-999.azuredatabricks.net/serving-endpoints", "gpt-oss")
    shared = RateLimitPolicy(enabled=True, output_tokens_per_minute=9000, scope="workspace-A")
    check("scope: same host and model share one key (path, query, case ignored)", k1 == k2)
    check("scope: another model or another host is independent", len({k1, k3, k4}) == 3)
    check("scope: an explicit scope groups different endpoints",
          scope_key(shared, "databricks", "https://a", "m1") == scope_key(shared, "databricks", "https://b", "m2"))
    check("scope: keys are hex digests (no URL, token or model text in file names)",
          all(len(k) == 64 and set(k) <= set("0123456789abcdef") for k in (k1, k3, k4)) and "SECRET" not in k1)
    d = new_dir()
    la, ca = limiter(policy(output_tokens_per_minute=3000, state_dir=d), key="a" * 64)
    lb, _ = limiter(policy(output_tokens_per_minute=3000, state_dir=d), clock=ca, key="b" * 64)
    la.acquire(r3000(), remaining=forever)
    lb.acquire(r3000(), remaining=forever)
    check("independent scopes in one directory do not consume each other's allowance", ca.t == 0)

    # ---- FIFO among waiters -------------------------------------------------------------------------------------
    lim15, c15 = limiter(policy(output_tokens_per_minute=9000))
    a = lim15.acquire(r3000(), remaining=forever)
    lim15.settle(a, succeeded=True, usage={"completion_tokens": 3000})  # 3000 used for 60 s
    # an older waiter (in another process) needs 7000: it does not fit until t=60
    with open(lim15.store.path) as f:
        st = json.load(f)
    st["waiters"].append({"id": "older", "since": BASE_WALL - 5, "lease": BASE_WALL + 30})
    with open(lim15.store.path, "w") as f:
        json.dump(st, f)
    s15 = {}
    lim15.acquire(r3000(), remaining=forever, telemetry=s15)  # fits by tokens (6000 <= 9000) but must queue
    check("FIFO: a request that fits waits behind an older live waiter (blocked_by fifo)",
          s15["limiter"]["blocked_by"].get("fifo", 0) >= 1 and c15.t > 0)
    check("FIFO: a dead waiter (lease expired) no longer blocks: admitted right after its lease",
          30.0 <= c15.t <= 31.0 + 1e-9)

    # ---- threads and processes: no over-admission ----------------------------------------------------------------
    pol = policy(requests_per_minute=20, max_wait_seconds=1.0, lock_timeout_seconds=1.0)
    admitted, errors = [], []

    def worker():
        lim = SharedRateLimiter(pol, "t" * 64)
        for _ in range(6):
            try:
                lim.acquire(Reservation(1), remaining=forever)
                admitted.append(1)
            except RateLimitWaitExceeded:
                pass
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    check(f"threads: 8 x 6 attempts against RPM 20 admit exactly 20 (got {len(admitted)}), no errors",
          len(admitted) == 20 and not errors)
    pol = policy(output_tokens_per_minute=30000, max_wait_seconds=1.0, lock_timeout_seconds=2.0)
    ctx = multiprocessing.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=_process_worker, args=(pol, queue)) for _ in range(6)]
    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join(30)
    results = [queue.get(timeout=5) for _ in procs]
    total = sum(r[0] for r in results)
    check(f"processes: 6 x 5 reservations of 3000 against OTPM 30000 admit exactly 10 (got {total}), no errors",
          total == 10 and not any(r[1] for r in results))
    final = json.load(open(os.path.join(pol.state_dir, "p" * 64 + ".json")))
    check("processes: the shared state is well formed and holds exactly the admitted entries",
          RL._well_formed(final) and len(final["entries"]) == 10
          and not [n for n in os.listdir(pol.state_dir) if n.endswith(".tmp")])

    # ---- integration with call_with_policy ------------------------------------------------------------------
    clock = Clock()
    lim16, _ = limiter(policy(output_tokens_per_minute=9000), clock=clock)
    calls = []

    def attempt(deadline):
        calls.append(clock.t)
        if len(calls) == 1:
            raise ProviderError("429", transient=True, status=429)
        return ("text", {"usage": {"completion_tokens": 77, "prompt_tokens": 10}})

    telemetry = {}
    result = call_with_policy(attempt, RetryPolicy(max_retries=3, initial_delay_seconds=10), TimeoutPolicy(),
                              is_transient=lambda e: getattr(e, "transient", False), sleep=clock.sleep,
                              clock=clock.mono, telemetry=telemetry, limiter=lim16, reservation=r3000(),
                              usage_of=lambda r: r[1]["usage"])
    outs = sorted(e["out"] for e in state_of(lim16)["entries"])
    check("call_with_policy: each physical attempt is admitted (2 admissions for 1 retry)",
          result[0] == "text" and telemetry["limiter"]["admissions"] == 2 and telemetry["attempts"] == 2)
    check("call_with_policy: the 429 attempt is settled to 0, the success to the reported usage", outs == [0, 77])
    check("call_with_policy: backoff and preventive waits are recorded separately",
          telemetry["retry_wait_seconds"] == 10 and telemetry["limiter"]["wait_seconds"] == 0)
    base_keys = {"attempts", "retries", "retry_statuses", "retry_wait_seconds", "cooldown_wait_seconds",
                 "attempt_seconds", "total_seconds"}
    plain = {}
    call_with_policy(lambda d: "x", RetryPolicy(), TimeoutPolicy(), is_transient=lambda e: False, telemetry=plain)
    check("disabled: telemetry keys are exactly the base keys (no limiter key)", set(plain) == base_keys)

    # cooldown then limiter: the limiter waits only for what is still missing
    clock = Clock()
    pol = policy(output_tokens_per_minute=3000)
    lim17, _ = limiter(pol, clock=clock)
    lim17.settle(lim17.acquire(r3000(), remaining=forever), succeeded=True, usage={"completion_tokens": 3000})
    clock.t = 30.0  # the window frees at t=60
    cooldown_dir = new_dir()
    os.environ["TEXT2SHACL_PROVIDER_STATE_DIR"] = cooldown_dir
    try:
        cooldown = ProviderCooldown("https://h", "m", wall_clock=clock.wall)
        cooldown.publish(10.0)  # cooldown until t=40
        telemetry = {}
        call_with_policy(lambda d: ("y", {}), RetryPolicy(coordinate_cooldown=True), TimeoutPolicy(),
                         is_transient=lambda e: False, sleep=clock.sleep, clock=clock.mono, cooldown=cooldown,
                         telemetry=telemetry, limiter=lim17, reservation=r3000(), usage_of=lambda r: None)
    finally:
        del os.environ["TEXT2SHACL_PROVIDER_STATE_DIR"]
    check("cooldown + limiter: cooldown 10 s, then the limiter waits the remaining 20 s (total 30, not 40)",
          abs(telemetry["cooldown_wait_seconds"] - 10) < 1e-6 and abs(telemetry["limiter"]["wait_seconds"] - 20) < 1e-6
          and abs(clock.t - 60) < 1e-6)

    # deadline during admission: the logical call fails as a deadline, without any attempt
    clock = Clock()
    lim18, _ = limiter(policy(output_tokens_per_minute=3000), clock=clock)
    lim18.settle(lim18.acquire(r3000(), remaining=forever), status=500)
    sent = []
    telemetry = {}
    ok = _raises(lambda: call_with_policy(lambda d: sent.append(1), RetryPolicy(),
                                          TimeoutPolicy(model_seconds=20), is_transient=lambda e: False,
                                          sleep=clock.sleep, clock=clock.mono, telemetry=telemetry, limiter=lim18,
                                          reservation=r3000()), ModelDeadlineExceeded)
    check("deadline: admission impossible within model_seconds -> ModelDeadlineExceeded, nothing sent",
          ok and not sent and telemetry["attempts"] == 0)

    # a failing settlement never replaces the provider's result
    class Broken:
        def acquire(self, reservation, remaining, telemetry):
            return RL.Ticket("x", reservation)

        def settle(self, *a, **k):
            raise OSError("disk full")

    telemetry = {}
    value = call_with_policy(lambda d: ("z", {}), RetryPolicy(), TimeoutPolicy(), is_transient=lambda e: False,
                             telemetry=telemetry, limiter=Broken(), reservation=r3000(), usage_of=lambda r: None)
    check("a settlement error is recorded, never raised over the result", value[0] == "z"
          and telemetry["limiter"]["settle_errors"] == 1)
    telemetry = {}
    value = call_with_policy(lambda d: ("z", {}), RetryPolicy(), TimeoutPolicy(), is_transient=lambda e: False,
                             telemetry=telemetry, limiter=lim16, reservation=Reservation(1),
                             usage_of=lambda r: 1 / 0)
    check("an unreadable usage keeps the reservation and is not retried as a failure",
          value[0] == "z" and telemetry["attempts"] == 1)

    # ---- Databricks adapter and model factory ---------------------------------------------------------------
    import text2shacl.inference.providers.databricks as DB
    from text2shacl.inference.models import build_chat_model

    class Response:
        status_code = 200
        headers = {}

        def json(self):
            return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16}}

    original_post, original_credentials = DB.httpx.post, DB._get_credentials
    DB.httpx.post = lambda *a, **k: Response()
    DB._get_credentials = lambda: ("TOKEN-SECRET", "https://adb-1.example.net/serving-endpoints")
    try:
        enabled_policy = policy(output_tokens_per_minute=9000)
        on = DB._DatabricksChatRunnable("m-test", max_tokens=3000, rate_limit=enabled_policy)
        message = on.invoke([{"role": "user", "content": "hello"}])
        lim_stats = message.response_metadata["provider"].get("limiter") or {}
        off = DB._DatabricksChatRunnable("m-test", max_tokens=3000, rate_limit=RateLimitPolicy())
        plain_message = off.invoke([{"role": "user", "content": "hello"}])
        files = os.listdir(enabled_policy.state_dir)
        content = "".join(open(os.path.join(enabled_policy.state_dir, n)).read() for n in files
                          if n.endswith(".json"))
    finally:
        DB.httpx.post, DB._get_credentials = original_post, original_credentials
    check("databricks: an enabled policy admits the call and records limiter telemetry",
          lim_stats.get("admissions") == 1 and lim_stats.get("settled_output_tokens") == 5
          and lim_stats.get("reserved_output_tokens") == 3000)
    check("databricks: a disabled policy leaves the telemetry unchanged",
          "limiter" not in plain_message.response_metadata["provider"] and off.rate_limit is None)
    check("databricks: the state holds no token, URL or prompt", "TOKEN-SECRET" not in content
          and "example.net" not in content and "hello" not in content and all(".json" in n or ".lock" in n
                                                                             for n in files))
    check("model factory: hugging_face with an enabled limit is refused",
          _raises(lambda: build_chat_model(backend="hugging_face", model="x", temperature=0, max_new_tokens=10,
                                           retry=RetryPolicy(), timeouts=TimeoutPolicy(),
                                           rate_limit=enabled_policy), ValueError))
    check("input estimate is conservative w.r.t. the measured max ratio (0.390 tokens/char)",
          estimate_input_tokens([{"content": "a" * 1000}]) >= 390 and estimate_input_tokens([]) == 0)

    # ---- run configuration --------------------------------------------------------------------------------
    import yaml
    from text2shacl.config.loader import parse_run_config
    from text2shacl.config.schema import RunConfigError
    repo = TEST_ROOT
    doc = yaml.safe_load((repo / "evaluation/nl2shacl/nl2shacl.yaml").read_text())["text2shacl"]  # the canonical profile
    doc["input"] = {"constraint": "x", "ontology": "@prefix ex: <urn:x:> . ex:A a <http://www.w3.org/2002/07/owl#Class> ."}
    base = parse_run_config(copy.deepcopy(doc), base_dir=str(repo))
    check("config: absent block -> disabled, every role inherits it",
          not base.inference.rate_limit.enabled and all(not m.rate_limit.enabled for m in base.agent_models.values()))
    on_doc = copy.deepcopy(doc)
    on_doc["inference"]["rate_limit"] = {"enabled": True, "output_tokens_per_minute": 15000, "requests_per_second": 3}
    cfg = parse_run_config(on_doc, base_dir=str(repo))
    check("config: an enabled block reaches every role unchanged",
          {m.rate_limit for m in cfg.agent_models.values()} == {cfg.inference.rate_limit}
          and cfg.inference.rate_limit.output_tokens_per_minute == 15000)
    for bad, why in (({"enabled": True}, "no limit"), ({"enabled": True, "output_tokens_per_minute": 5000}, "critic"),
                     ({"enabled": True, "output_tokens_per_minute": 0}, "zero"),
                     ({"enabled": True, "requests_per_second": 1, "safety_fraction": 0.5}, "rps"),
                     ({"enabled": True, "requests_per_minute": 10, "on_state_error": "ignore"}, "policy"),
                     ({"enabled": False, "unknown": 1}, "key"), ({"safety_fraction": 2}, "fraction"),
                     ({"enabled": "yes"}, "bool"), ({"max_wait_seconds": -1}, "wait")):
        d2 = copy.deepcopy(doc)
        d2["inference"]["rate_limit"] = bad
        check(f"config refused ({why}): {bad}", _raises(lambda: parse_run_config(d2, base_dir=str(repo)),
                                                        RunConfigError))
    hf = copy.deepcopy(on_doc)
    hf["inference"]["agents"]["grounder"] = {"backend": "hugging_face", "model": "local"}
    check("config: an enabled limit with a non-databricks role is refused",
          _raises(lambda: parse_run_config(hf, base_dir=str(repo)), RunConfigError))

    adversarial_regressions()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


def adversarial_regressions():
    """review of RC1: five confirmed defects, one regression each (R1-R5)."""
    # R1: corruption found while SETTLING (or withdrawing) must install the same one-window blackout as admission.
    lim, clock = limiter(policy(output_tokens_per_minute=3000))
    ticket = lim.acquire(r3000(), remaining=forever)
    with open(lim.store.path, "w") as f:
        f.write("{partial")
    stats = {}
    lim.settle(ticket, succeeded=True, usage={"completion_tokens": 3000, "prompt_tokens": 1}, telemetry=stats)
    check("R1 corruption discovered at settlement: quarantined and a blackout installed (no immediate admission)",
          _raises(lambda: limiter_with_wait(lim, 0.1).acquire(r3000(), remaining=forever), RateLimitWaitExceeded)
          and state_of(lim)["blackout_until"] >= BASE_WALL + clock.t + 59
          and any(".corrupt-" in n for n in os.listdir(lim.policy.state_dir))
          and stats["limiter"]["state_recovered"] == 1)
    s1 = {}
    lim.acquire(r3000(), remaining=forever, telemetry=s1)
    check("R1 ... and admission resumes after the window (bounded, never a bypass)",
          59 <= clock.t <= 61 and s1["limiter"]["blocked_by"].get("state_recovery", 0) >= 1)

    # R2: an oversleep past the deadline (or max_wait) must never admit / send.
    lim, clock = limiter(policy(output_tokens_per_minute=3000, max_wait_seconds=100))
    lim.settle(lim.acquire(r3000(), remaining=forever), status=500)  # full reservation until t=60
    lim.sleep = lambda seconds: setattr(clock, "t", clock.t + seconds + 10)  # wakes 10 s late
    sends = []
    raised = None
    try:
        call_with_policy(lambda d: sends.append(d.remaining()), RetryPolicy(), TimeoutPolicy(model_seconds=65),
                         is_transient=lambda e: False, clock=clock.mono, sleep=clock.sleep, limiter=lim,
                         reservation=r3000())
    except ModelDeadlineExceeded as exc:
        raised = exc
    check("R2 a wake-up after the deadline neither admits nor sends (deadline error, no physical attempt)",
          sends == [] and raised is not None
          and not [e for e in state_of(lim)["entries"] if e["s"] is None])
    lim, clock = limiter(policy(output_tokens_per_minute=3000, max_wait_seconds=30))
    lim.settle(lim.acquire(r3000(), remaining=forever), status=500)
    lim.sleep = lambda seconds: setattr(clock, "t", clock.t + 61)  # one long oversleep past max_wait
    check("R2 ... nor after max_wait_seconds", _raises(lambda: lim.acquire(r3000(), remaining=forever),
                                                       RateLimitWaitExceeded)
          and not [e for e in state_of(lim)["entries"] if e["s"] is None])
    # Each safeguard alone (the in-admission recheck, and the post-admission recheck of call_with_policy).
    lim, clock = limiter(policy(output_tokens_per_minute=3000, max_wait_seconds=100))
    lim.settle(lim.acquire(r3000(), remaining=forever), status=500)
    lim.sleep = lambda seconds: setattr(clock, "t", clock.t + seconds + 10)
    check("R2 admission itself refuses a fitting request found after the deadline (no pending entry)",
          _raises(lambda: lim.acquire(r3000(), remaining=lambda: 65 - clock.t), RateLimitWaitExceeded)
          and not [e for e in state_of(lim)["entries"] if e["s"] is None])
    lim, clock = limiter(policy(output_tokens_per_minute=3000, max_wait_seconds=70))
    lim.settle(lim.acquire(r3000(), remaining=forever), status=500)
    lim.sleep = lambda seconds: setattr(clock, "t", clock.t + seconds + 15)  # 60 s asked, woke at t=75 > 70
    check("R2 admission itself refuses a fitting request found after max_wait (no pending entry)",
          _raises(lambda: lim.acquire(r3000(), remaining=forever), RateLimitWaitExceeded)
          and not [e for e in state_of(lim)["entries"] if e["s"] is None])

    class SlowAfterAdmission(SharedRateLimiter):
        def acquire(self, *args, **kwargs):
            ticket = super().acquire(*args, **kwargs)
            clock.t += 100  # the process stalls between admission and sending
            return ticket
    clock = Clock()
    slow = SlowAfterAdmission(policy(output_tokens_per_minute=3000), "s" * 64, wall_clock=clock.wall,
                              monotonic=clock.mono, sleep=clock.sleep)
    sends, raised = [], None
    try:
        call_with_policy(lambda d: sends.append(d.remaining()), RetryPolicy(), TimeoutPolicy(model_seconds=65),
                         is_transient=lambda e: False, clock=clock.mono, sleep=clock.sleep, limiter=slow,
                         reservation=r3000())
    except ModelDeadlineExceeded as exc:
        raised = exc
    check("R2 call_with_policy rechecks the deadline after admission: not sent, reservation released",
          sends == [] and raised is not None and state_of(slow)["entries"] == [])

    lim, clock = limiter(policy(output_tokens_per_minute=3000))
    left = [5.0]
    ticket = lim.acquire(r3000(), remaining=lambda: left[0])
    left[0] = 0.0
    lim.release(ticket)
    check("R2 release() withdraws an admitted but unsent reservation (nothing consumed)",
          ticket.settled and state_of(lim)["entries"] == [])

    # R3: a ledger with invalid values or missing fields is corrupt: quarantine + blackout, never trusted.
    def tampered(edit):
        lim, clock = limiter(policy(output_tokens_per_minute=3000))
        lim.acquire(r3000(), remaining=forever)
        st = state_of(lim)
        edit(st["entries"][0])
        with open(lim.store.path, "w") as f:
            f.write(json.dumps(st))
        return lim
    for name, edit in (("negative occupancy", lambda e: e.update(out=-3000)),
                       ("NaN occupancy", lambda e: e.update(out=math.nan)),
                       ("infinite timestamp", lambda e: e.update(t=math.inf)),
                       ("missing settlement field", lambda e: e.pop("s")),
                       ("missing lease", lambda e: e.pop("lease")),
                       ("boolean amount", lambda e: e.update(out=True))):
        lim = tampered(edit)
        check(f"R3 {name}: quarantined with a blackout, never admitted at once and never a KeyError",
              _raises(lambda: limiter_with_wait(lim, 0.1).acquire(r3000(), remaining=forever),
                      RateLimitWaitExceeded)
              and any(".corrupt-" in n for n in os.listdir(lim.policy.state_dir)))

    # R4: lock waits and the clean-up are bounded by max_wait and the call deadline.
    lim, clock = limiter(policy(output_tokens_per_minute=3000, max_wait_seconds=0.03, lock_timeout_seconds=0.3))
    with open(lim.store.path + ".lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        lim.monotonic = time.monotonic  # real time for a real lock
        began = time.monotonic()
        refused = _raises(lambda: lim.acquire(r3000(), remaining=lambda: 10.0), RateLimitWaitExceeded)
        elapsed = time.monotonic() - began
        fcntl.flock(held, fcntl.LOCK_UN)
    check(f"R4 a held lock: the wait is bounded by max_wait (0.03 s), clean-up included ({elapsed:.3f} s)",
          refused and elapsed < 0.15)
    lim, clock = limiter(policy(output_tokens_per_minute=3000, lock_timeout_seconds=0.3))
    with open(lim.store.path + ".lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        lim.monotonic = time.monotonic
        deadline_end = time.monotonic() + 0.05
        began = time.monotonic()
        refused = _raises(lambda: lim.acquire(r3000(), remaining=lambda: deadline_end - time.monotonic()),
                          RateLimitWaitExceeded)
        elapsed = time.monotonic() - began
        fcntl.flock(held, fcntl.LOCK_UN)
    check(f"R4 ... and by the call deadline (0.05 s), clean-up included ({elapsed:.3f} s)", refused and elapsed < 0.2)

    # R5: a backward wall-clock jump does not extend the lease of dead pending entries or dead waiters.
    lim, clock = limiter(policy(output_tokens_per_minute=3000))
    st = {"version": 1, "entries": [], "waiters": [{"id": "dead", "since": clock.wall(), "lease": clock.wall() + 7}],
          "blackout_until": 0.0}
    back = lambda: clock.wall() - 3600  # noqa: E731
    lim._prune(st, back())
    clock.t += 71
    lim._prune(st, back())
    check("R5 a dead waiter's lease is shifted with its clamped timestamp (gone after its 7 s lease)",
          st["waiters"] == [])
    lim, clock = limiter(policy(output_tokens_per_minute=3000))
    lim.acquire(r3000(), remaining=lambda: 10.0)  # lease = t + 10 + 60
    st = state_of(lim)
    lim._prune(st, clock.wall() - 3600)
    survived_at_once = len(st["entries"]) == 1
    clock.t += 71
    lim._prune(st, clock.wall() - 3600)
    check("R5 a dead pending entry keeps its own lifetime after a backward jump (alive at once, gone after 70 s)",
          survived_at_once and st["entries"] == [])
    lim, clock = limiter(policy(output_tokens_per_minute=3000))
    st = {"version": 1, "entries": [{"id": "x", "t": clock.wall(), "s": None, "out": 3000, "in": 0, "pid": 1,
                                     "lease": clock.wall() + 70}], "waiters": [], "blackout_until": 0.0}
    lim._prune(st, clock.wall() + 30)
    check("R5 without a clock jump leases are untouched", st["entries"][0]["lease"] == clock.wall() + 70)

    # review (verification round of the fixes): three MEDIUM defects, one regression each (R6-R8).
    # R6: a boolean "usage" is not a token count: the reservation is kept, the ledger stays valid (no self-poisoning).
    for name in ("completion_tokens", "prompt_tokens"):
        lim, clock = limiter(policy(output_tokens_per_minute=6000))
        ticket = lim.acquire(Reservation(output_tokens=3000, input_tokens=50), remaining=forever)
        lim.settle(ticket, succeeded=True, usage={name: True})
        st = state_of(lim)
        stats = {}
        lim.acquire(r3000(), remaining=forever, telemetry=stats)
        check(f"R6 usage {name}=True keeps the reservation and the limiter's own ledger stays valid",
              RL._well_formed(st) and st["entries"][0]["out"] == 3000 and st["entries"][0]["in"] == 50
              and stats["limiter"]["state_recovered"] == 0
              and not any(".corrupt-" in n for n in os.listdir(lim.policy.state_dir)))
    # R7: a number too large for a float (or a too deeply nested document) is corruption, not a crash.
    for name, text in (("huge integer", '{"version":1,"entries":[],"waiters":[],"blackout_until":1' + "0" * 400 + "}"),
                       ("deep nesting", "[" * 100000 + "]" * 100000)):
        lim, clock = limiter(policy(output_tokens_per_minute=3000))
        with open(lim.store.path, "w") as f:
            f.write(text)
        check(f"R7 {name}: quarantined with a blackout (RateLimitWaitExceeded), never another exception",
              _raises(lambda: limiter_with_wait(lim, 0.1).acquire(r3000(), remaining=forever),
                      RateLimitWaitExceeded)
              and any(".corrupt-" in n for n in os.listdir(lim.policy.state_dir)))
    # R8: releasing an unsent reservation after the deadline does not wait the full lock timeout.
    clock = Clock()

    class LateAdmission(SharedRateLimiter):
        def acquire(self, *args, **kwargs):
            ticket = super().acquire(*args, **kwargs)
            clock.t += 100  # stalls past the deadline between admission and sending
            return ticket
    late = LateAdmission(policy(output_tokens_per_minute=3000, lock_timeout_seconds=0.3), "r" * 64,
                         wall_clock=clock.wall, monotonic=clock.mono, sleep=clock.sleep)
    holder = {}

    def held_release(*args, **kwargs):
        lock = open(late.store.path + ".lock", "a")
        fcntl.flock(lock, fcntl.LOCK_EX)
        holder["lock"] = lock
        return original(*args, **kwargs)
    original = late.release
    late.release = held_release
    began = time.monotonic()
    raised = _raises(lambda: call_with_policy(lambda d: None, RetryPolicy(), TimeoutPolicy(model_seconds=65),
                                              is_transient=lambda e: False, clock=clock.mono, sleep=clock.sleep,
                                              limiter=late, reservation=r3000()), ModelDeadlineExceeded)
    elapsed = time.monotonic() - began
    if "lock" in holder:
        fcntl.flock(holder["lock"], fcntl.LOCK_UN)
        holder["lock"].close()
    check(f"R8 release after the deadline tries the lock once, never the full lock timeout ({elapsed:.3f} s)",
          raised and elapsed < 0.15)


def limiter_with_wait(lim, max_wait):
    """The same shared state and clocks, with a short max_wait (to probe admission without waiting long)."""
    pol = RateLimitPolicy(**{**lim.policy.__dict__, "max_wait_seconds": max_wait})
    probe = SharedRateLimiter(pol, lim.key, wall_clock=lim.wall_clock, monotonic=lim.monotonic, sleep=lim.sleep)
    if lim.local_fallback:
        probe.store, probe.local_fallback = lim.store, True
    return probe


def _process_worker(pol, queue):
    lim = SharedRateLimiter(pol, "p" * 64)
    admitted, errors = 0, []
    for _ in range(5):
        try:
            lim.acquire(r3000(), remaining=forever)
            admitted += 1
        except RateLimitWaitExceeded:
            pass
        except Exception as exc:  # noqa: BLE001
            errors.append(repr(exc))
    queue.put((admitted, errors))


def _raises(fn, kind):
    try:
        fn()
    except kind:
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"     (raised {type(exc).__name__}: {exc})")
        return False
    return False


if __name__ == "__main__":
    try:
        sys.exit(main())
    finally:
        import shutil
        shutil.rmtree(TMP, ignore_errors=True)
