"""Execution budgets: how much of a resource one run, and each of its constraints, may consume. The contract, the policy
and what a run charges with (``BudgetMeter``, ``BudgetedModel``).

    limits = BudgetLimits(run=ResourceLimits(model_calls=200), constraint=ResourceLimits(context_calls=5))
    ledger = BudgetLedger(limits)
    ledger.charge("model_invocation", component="semantic_grounder", constraint_id="C1", execution_id="run-1")
    ledger.remaining("model_calls", "run")      # 199
    ledger.charge("context_request_rejected", ...)   # charges nothing: the service never ran

A budget says how much may be consumed, never what is allowed. It authorizes no term, changes no focus or owner, and
enables nothing: a feature switched off stays off with budget left, and the operation registry decides who may ask
what. It only ever denies.

* Not an operation limit. ``max_results``, ``max_depth``, ``max_hops``, ``max_paths`` and ``MAX_SEARCH_STATES`` bound the
  work inside one operation, and stay there: a triple read or a path explored is no resource of this module.
* Nor a local protocol limit. One context request per decision, one format retry, the context rounds and the recovery
  retries keep their own rules and their own counters. A budget adds to them, and the most restrictive wins
  (``most_restrictive``): a decision with its one request free and no run budget left makes no request.
* Scopes. ``constraint``: everything done for one constraint. ``run``: the whole execution; a call for no constraint
  (the Decomposer's) charges the run alone. A decision is no account: it is what the local limits bound, and it has no
  identity shared by the agents. A batch is no scope either: each of its items is a run.
* Resources. ``model_calls``: each ``model.invoke`` a model actually receives, a format retry included: an attempt and
  its retry are two. ``context_calls``: each execution of the Ontology Context service. A request rejected before the
  service (malformed, forbidden, a raw URI, a forged requester) charges nothing. ``CHARGES`` says it event by event.
* Hard limits, checked before acting. ``charge`` is atomic: it checks every scope concerned and either charges them all
  or none, raising ``BudgetExhausted`` before the action. There is no overage and nothing that grants more.
* ``None`` means unlimited, and only that, for a limit and for what ``remaining`` returns. ``0`` means none at all. A
  used amount is never None.
* Tokens are observed, never limited. They are known only after a call, so no check can precede it, and only some
  backends report them. ``record_tokens`` keeps what is reported and counts the calls that reported nothing, so that an
  incomplete total says so. Nothing is estimated, and there is no price here.

What exhausting each resource means. ``model_calls``: the decision cannot be obtained, an operational stop of the
constraint (or of the run, in its scope) under its own cause, ``budget_exhausted``: never a backend failure, a malformed
reply or a semantic outcome, never retried, and no other route needing a model is tried. ``context_calls``: only less
evidence. On-demand Context is not offered once it is known to be impossible, and a request refused gets a final
decision without it; the constraint goes on. Neither ever authorizes anything.

In a run. One ``BudgetMeter`` per execution holds its one ledger; the state keeps its ``snapshot`` so that a resumed run
goes on from it. Every model of the run is a ``BudgetedModel``: each ``invoke`` is charged first, and a call that then
fails has spent its unit. A context request is charged by whoever executes it, when it is ready to run. The meter's
``on_event`` (the run's trace) only observes: enforcement never depends on it, and no ledger is rebuilt from it.

Nothing here imports the agents, the service, LangGraph or a model. Used by one thread at a time, as a run is today:
order matters only for which constraint meets an exhausted run budget (they run in ``state.constraints`` order), and a
parallel runtime has ``charge`` as the one operation to guard.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Dict, Iterator, List, Literal, Mapping, Optional, Tuple, TypedDict, get_args

from text2shacl.inference.calls.provenance import attach as attach_call, call_record, occurrences as call_occurrences, provider_outcome, refusal_record
from text2shacl.runtime.log import scrub_exception

BudgetResource = Literal["model_calls", "context_calls"]
BUDGET_RESOURCES = get_args(BudgetResource)
BudgetScope = Literal["constraint", "run"]
BUDGET_SCOPES = get_args(BudgetScope)  # the narrower first: the order in which an exhaustion is reported
BUDGET_EXHAUSTED = "budget_exhausted"
UNLIMITED = None

# What each event of a run consumes (None: nothing). The one definition of what counts.
CHARGES = MappingProxyType({
    "model_invocation": "model_calls",
    # Another real call to the model, whatever a decision counts it as.
    "model_format_retry": "model_calls",
    "context_service_execution": "context_calls",
    # The service did not run: malformed, forbidden, a raw URI, a forged requester, over the local limit.
    "context_request_rejected": None,
    # Inside the adapter (``inference.policy``), under one model.invoke, which is all a ledger can see. It has its own
    # bound, ``inference.retries``, and may or may not have cost anything: a limitation of this version.
    "provider_transport_retry": None,
    # An operation's own work, bound by its operation limits.
    "operation_internal_step": None,
    # Deterministic and owned by the pipeline, bound by its profiles and context rounds. No agent asked it, so it is no
    # context call; the model call a re-run makes after an expansion is a model_invocation of its own.
    "initial_context_retrieval": None,
    "context_expansion": None,
})


def _limit(value: Any, where: str) -> Optional[int]:
    if value is UNLIMITED:
        return UNLIMITED
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{where} must be a non-negative integer, or null for no limit: not {value!r}")
    return value


def _resource(value: Any) -> str:
    if value not in BUDGET_RESOURCES:
        raise ValueError(f"{value!r} is not a budget resource ({', '.join(BUDGET_RESOURCES)})")
    return value


def _scope(value: Any) -> str:
    if value not in BUDGET_SCOPES:
        raise ValueError(f"{value!r} is not a budget scope ({', '.join(BUDGET_SCOPES)})")
    return value


@dataclass(frozen=True)
class ResourceLimits:
    """One scope's limit of each resource. None: no limit."""

    model_calls: Optional[int] = UNLIMITED
    context_calls: Optional[int] = UNLIMITED

    def __post_init__(self):
        for resource in BUDGET_RESOURCES:
            _limit(getattr(self, resource), resource)

    def limit(self, resource: str) -> Optional[int]:
        return getattr(self, _resource(resource))


@dataclass(frozen=True)
class BudgetLimits:
    """The limits of a run: ``constraint`` applies to each constraint, ``run`` to all it does. The default limits nothing."""

    run: ResourceLimits = field(default_factory=ResourceLimits)
    constraint: ResourceLimits = field(default_factory=ResourceLimits)

    def limit(self, resource: str, scope: str) -> Optional[int]:
        return getattr(self, _scope(scope)).limit(resource)

    @property
    def unlimited(self) -> bool:
        return all(self.limit(resource, scope) is UNLIMITED for resource in BUDGET_RESOURCES for scope in BUDGET_SCOPES)


class BudgetConsumption(TypedDict):
    """What a trace keeps of one charge to one scope. No content of a prompt or of a request."""

    execution_id: Optional[str]
    component: str
    constraint_id: Optional[str]
    scope: BudgetScope
    resource: BudgetResource
    amount: int
    before: int
    after: int
    limit: Optional[int]


class BudgetExhaustion(TypedDict):
    """The one signal of a budget spent. Which reaction it causes is the consumer's: it means neither FAILED nor
    REVIEW_REQUIRED by itself. Apart from a local limit (``context_limit_exceeded``), which it never replaces."""

    code: Literal["budget_exhausted"]
    execution_id: Optional[str]
    component: str
    constraint_id: Optional[str]
    scope: BudgetScope
    resource: BudgetResource
    limit: int
    used: int
    requested: int


class BudgetCause(TypedDict):
    """What a failure record keeps of a ``BudgetExhaustion``: enough to act on, in the state, with no trace."""

    code: Literal["budget_exhausted"]
    resource: BudgetResource
    scope: BudgetScope


def budget_cause(signal: BudgetExhaustion) -> BudgetCause:
    return {"code": signal["code"], "resource": signal["resource"], "scope": signal["scope"]}


class BudgetExhausted(RuntimeError):
    """Raised before the action a charge would have paid for. ``signal``: its ``BudgetExhaustion``."""

    def __init__(self, signal: BudgetExhaustion):
        super().__init__(f"{signal['scope']} budget of {signal['resource']} exhausted: {signal['used']} of "
                         f"{signal['limit']} used, {signal['requested']} more requested")
        self.signal = signal


def most_restrictive(*remaining: Optional[int]) -> Optional[int]:
    """What may be done under several bounds at once (each a count, or None for no limit): the smallest; None only when
    none of them limits. For a local limit beside a budget: ``most_restrictive(1, 0)`` is 0."""
    finite = [value for value in remaining if value is not UNLIMITED]
    return min(finite) if finite else UNLIMITED


def _empty_usage() -> Dict[str, int]:
    return {resource: 0 for resource in BUDGET_RESOURCES}


def _empty_tokens() -> Dict[str, int]:
    return {"input_tokens": 0, "output_tokens": 0, "calls_reporting": 0, "calls_not_reporting": 0}


class BudgetLedger:
    """A run's limits and what has been consumed. ``snapshot`` is plain JSON, for a run's state and its artifacts: a
    node run again spends more, and what was spent is not given back when its records are dropped."""

    def __init__(self, limits: Optional[BudgetLimits] = None, usage: Optional[Mapping[str, Any]] = None):
        self.limits = limits if limits is not None else BudgetLimits()
        self._run, self._constraints = _empty_usage(), {}
        self._tokens: Dict[str, Any] = {"run": _empty_tokens(), "constraints": {}}
        if usage is not None:
            self._restore(usage)

    # --- reading ---------------------------------------------------------------------------------------------------

    def used(self, resource: str, scope: str, constraint_id: Optional[str] = None) -> int:
        _resource(resource)
        if _scope(scope) == "run":
            return self._run[resource]
        if constraint_id is None:
            raise ValueError("the constraint scope needs a constraint_id")
        return self._constraints.get(constraint_id, {}).get(resource, 0)

    def remaining(self, resource: str, scope: str, constraint_id: Optional[str] = None) -> Optional[int]:
        """What is left: a count, or None when the scope has no limit of it."""
        limit = self.limits.limit(resource, scope)
        return UNLIMITED if limit is UNLIMITED else limit - self.used(resource, scope, constraint_id)

    def _scopes(self, constraint_id: Optional[str]) -> Tuple[str, ...]:
        return BUDGET_SCOPES if constraint_id is not None else ("run",)

    def exhaustion(self, resource: str, *, component: str, constraint_id: Optional[str] = None, amount: int = 1,
                   execution_id: Optional[str] = None) -> Optional[BudgetExhaustion]:
        """What would stop consuming ``amount``, the narrowest scope first, or None. Changes nothing."""
        _resource(resource)
        if not isinstance(amount, int) or isinstance(amount, bool) or amount < 1:
            raise ValueError(f"an amount is a positive integer, not {amount!r}")
        for scope in self._scopes(constraint_id):
            left = self.remaining(resource, scope, constraint_id)
            if left is not UNLIMITED and left < amount:
                return {"code": BUDGET_EXHAUSTED, "execution_id": execution_id, "component": component,
                        "constraint_id": constraint_id, "scope": scope, "resource": resource,
                        "limit": self.limits.limit(resource, scope), "used": self.used(resource, scope, constraint_id),
                        "requested": amount}
        return None

    def can_consume(self, resource: str, *, constraint_id: Optional[str] = None, amount: int = 1) -> bool:
        return self.exhaustion(resource, component="", constraint_id=constraint_id, amount=amount) is None

    # --- consuming -------------------------------------------------------------------------------------------------

    def consume(self, resource: str, *, component: str, constraint_id: Optional[str] = None, amount: int = 1,
                execution_id: Optional[str] = None) -> List[BudgetConsumption]:
        """Charges every scope concerned or none: to be called before the action, which does not happen if it raises
        ``BudgetExhausted``. Returns one record per scope charged."""
        signal = self.exhaustion(resource, component=component, constraint_id=constraint_id, amount=amount,
                                 execution_id=execution_id)
        if signal is not None:
            raise BudgetExhausted(signal)
        records: List[BudgetConsumption] = []
        for scope in self._scopes(constraint_id):
            before = self.used(resource, scope, constraint_id)
            if scope == "run":
                self._run[resource] = before + amount
            else:
                self._constraints.setdefault(constraint_id, _empty_usage())[resource] = before + amount
            records.append({"execution_id": execution_id, "component": component, "constraint_id": constraint_id,
                            "scope": scope, "resource": resource, "amount": amount, "before": before,
                            "after": before + amount, "limit": self.limits.limit(resource, scope)})
        return records

    def charge(self, event: str, *, component: str, constraint_id: Optional[str] = None,
               execution_id: Optional[str] = None) -> List[BudgetConsumption]:
        """Consumes what ``event`` costs (``CHARGES``): nothing, for an event that costs nothing."""
        if event not in CHARGES:
            raise ValueError(f"{event!r} is no budget event ({', '.join(CHARGES)})")
        resource = CHARGES[event]
        if resource is None:
            return []
        return self.consume(resource, component=component, constraint_id=constraint_id, execution_id=execution_id)

    # --- tokens --------------------------------------------------------------------------------------------------

    def record_tokens(self, usage: Optional[Mapping[str, Any]], *, constraint_id: Optional[str] = None) -> None:
        """What one finished call reports (``usage_metadata``: input_tokens and output_tokens as integers). Anything less
        counts as not reported: nothing is estimated, and no total pretends to be complete."""
        input_tokens = None if usage is None else usage.get("input_tokens")
        output_tokens = None if usage is None else usage.get("output_tokens")
        reported = all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in (input_tokens, output_tokens))
        accounts = [self._tokens["run"]]
        if constraint_id is not None:
            accounts.append(self._tokens["constraints"].setdefault(constraint_id, _empty_tokens()))
        for account in accounts:
            if reported:
                account["input_tokens"] += input_tokens
                account["output_tokens"] += output_tokens
                account["calls_reporting"] += 1
            else:
                account["calls_not_reporting"] += 1

    def tokens(self, constraint_id: Optional[str] = None) -> Dict[str, Any]:
        """The tokens observed, in the run or a constraint. ``total_tokens``: their sum, of the calls that reported.
        ``complete``: every call reported; a run with none has None, nothing being known."""
        account = dict(self._tokens["run"] if constraint_id is None
                       else self._tokens["constraints"].get(constraint_id, _empty_tokens()))
        calls = account["calls_reporting"] + account["calls_not_reporting"]
        return {**account, "total_tokens": account["input_tokens"] + account["output_tokens"],
                "complete": None if not calls else account["calls_not_reporting"] == 0}

    # --- serialization -------------------------------------------------------------------------------------------

    def snapshot(self) -> Dict[str, Any]:
        """The usage, as plain JSON. The limits are the run configuration's, and are not carried."""
        return {"run": dict(self._run), "constraints": {cid: dict(usage) for cid, usage in self._constraints.items()},
                "tokens": {"run": dict(self._tokens["run"]),
                           "constraints": {cid: dict(t) for cid, t in self._tokens["constraints"].items()}}}

    def _restore(self, usage: Mapping[str, Any]) -> None:
        def counts(value: Any, keys, where: str) -> Dict[str, int]:
            if not isinstance(value, Mapping) or set(value) != set(keys):
                raise ValueError(f"{where} has exactly {', '.join(keys)}")
            for key in keys:
                if _limit(value[key], f"{where}.{key}") is None:
                    raise ValueError(f"{where}.{key} is a count: never null")
            return dict(value)

        if not isinstance(usage, Mapping) or set(usage) != {"run", "constraints", "tokens"}:
            raise ValueError("a budget usage has exactly run, constraints and tokens")
        self._run = counts(usage["run"], BUDGET_RESOURCES, "usage.run")
        self._constraints = {cid: counts(item, BUDGET_RESOURCES, f"usage.constraints.{cid}")
                             for cid, item in usage["constraints"].items()}
        tokens = usage["tokens"]
        if not isinstance(tokens, Mapping) or set(tokens) != {"run", "constraints"}:
            raise ValueError("usage.tokens has exactly run and constraints")
        names = tuple(_empty_tokens())
        self._tokens = {"run": counts(tokens["run"], names, "usage.tokens.run"),
                        "constraints": {cid: counts(item, names, f"usage.tokens.constraints.{cid}")
                                        for cid, item in tokens["constraints"].items()}}


class BudgetMeter:
    """One execution's budget: its one ledger, its id, the constraint being worked on (the system's, around each agent
    call) and who observes. Charges or raises; a refused charge is observed as such and consumes nothing."""

    def __init__(self, ledger: Optional[BudgetLedger] = None, *, execution_id: Optional[str] = None,
                 on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
                 calls: Optional[List[Mapping[str, Any]]] = None,
                 refusals: Optional[List[Mapping[str, Any]]] = None):
        self.ledger = ledger if ledger is not None else BudgetLedger()
        self.execution_id, self.on_event = execution_id, on_event
        self.constraint_id: Optional[str] = None
        # Every call the run's models received, in order (``text2shacl.inference.calls.provenance``): observational, the
        # run's call log. A resumed run goes on from its state's log. Nothing is charged or refused from it.
        self.calls: List[Dict[str, Any]] = [dict(record) for record in calls or ()]
        # Every model attempt the budget refused (no call was made), in order: observational, never a call.
        self.refusals: List[Dict[str, Any]] = [dict(record) for record in refusals or ()]
        # How many operations of each provenance key the run already holds (operation ids are never reused).
        self.operations: Dict[str, int] = call_occurrences([*self.calls, *self.refusals])
        # The last exhaustion met, attempted or known beforehand: what stopped the work a failure record reports.
        self.last_exhaustion: Optional[BudgetExhaustion] = None

    @contextmanager
    def constraint(self, constraint_id: Optional[str]) -> Iterator[None]:
        """Calls made inside charge ``constraint_id``."""
        previous, self.constraint_id = self.constraint_id, constraint_id
        try:
            yield
        finally:
            self.constraint_id = previous

    def _observe(self, event: Dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event(event)

    def charge(self, event: str, *, component: str, constraint_id: Optional[str]) -> List[BudgetConsumption]:
        try:
            records = self.ledger.charge(event, component=component, constraint_id=constraint_id,
                                         execution_id=self.execution_id)
        except BudgetExhausted as exhausted:
            self.last_exhaustion = exhausted.signal
            self._observe({"event": BUDGET_EXHAUSTED, **exhausted.signal})
            raise
        for record in records:
            self._observe({"event": "consumed", **record})
        return records

    def model_call_refused(self, component: str, constraint_id: Optional[str]) -> Optional[BudgetExhaustion]:
        """What would refuse a model call now, kept as the last exhaustion; None if it could be made. No attempt is made
        or observed: a caller that stops here has spared one."""
        signal = self.ledger.exhaustion("model_calls", component=component, constraint_id=constraint_id,
                                        execution_id=self.execution_id)
        if signal is not None:
            self.last_exhaustion = signal
        return signal

    def snapshot(self) -> Dict[str, Any]:
        return self.ledger.snapshot()

    def record_call(self, component: str, constraint_id: Optional[str], role: Optional[str] = None) -> Dict[str, Any]:
        """One call charged and about to be made: its provenance record, from the frame in force (returned: the attempt
        record its outcome is written to)."""
        record = dict(call_record(len(self.calls) + 1, component, constraint_id, role, self.operations))
        self.calls.append(record)
        attach_call(record)
        return record

    def record_refusal(self, component: str, constraint_id: Optional[str], role: Optional[str],
                       signal: Optional[Mapping[str, Any]]) -> None:
        """One model attempt asked and refused: a refusal record, never a call record."""
        self.refusals.append(refusal_record(len(self.refusals) + 1, len(self.calls), component, constraint_id, role,
                                            signal, self.operations))

    def call_log(self) -> List[Dict[str, Any]]:
        return [dict(record) for record in self.calls]

    def refusal_log(self) -> List[Dict[str, Any]]:
        return [dict(record) for record in self.refusals]


def context_budget_of(model) -> Optional["BudgetedModel"]:
    """The run's budget, as a model of the run carries it; None for one outside a run."""
    return model if isinstance(model, BudgetedModel) else None


class BudgetedModel:
    """A model as the agents get it, charging ``meter`` for each call it actually makes, first: a call refused never
    reaches the model, and a call that fails has spent its unit. What the provider retries inside one call is not seen.
    It returns what the model returns and raises what it raises, and adds no call."""

    def __init__(self, model, meter: BudgetMeter, component: str, role: Optional[str] = None):
        # ``role``: the model role the call log records, the component's when not given.
        self._model, self._meter, self._component, self._role = model, meter, component, role

    @property
    def model_name(self) -> str:
        for attribute in ("model_name", "model"):
            value = getattr(self._model, attribute, None)
            if isinstance(value, str) and value:
                return value
        return type(self._model).__name__

    def invoke(self, messages, *args, **kwargs):
        constraint_id = self._meter.constraint_id
        try:
            self._meter.charge("model_invocation", component=self._component, constraint_id=constraint_id)
        except BudgetExhausted as exhausted:  # An attempt asked and refused — a refusal, never a call
            self._meter.record_refusal(self._component, constraint_id, self._role, exhausted.signal)
            raise
        # charged: it is a call, whatever comes of it
        record = self._meter.record_call(self._component, constraint_id, self._role)
        try:
            reply = self._model.invoke(messages, *args, **kwargs)
        except Exception as exc:
            safe = scrub_exception(exc)  # the run records it (call log, results) without any credential
            self._meter.ledger.record_tokens(None, constraint_id=constraint_id)  # unknown: never a measured zero
            provider_outcome(record, error=safe)
            if safe is not exc:
                raise safe from None
            raise
        self._meter.ledger.record_tokens(getattr(reply, "usage_metadata", None), constraint_id=constraint_id)
        provider_outcome(record, reply)
        return reply

    def model_call_available(self) -> bool:
        """Whether one more call could be made now, in the constraint being worked on. Changes nothing."""
        return self._meter.ledger.can_consume("model_calls", constraint_id=self._meter.constraint_id)

    def charge_context_call(self, component: str, constraint_id: Optional[str]) -> None:
        """One execution of the Ontology Context service, about to happen."""
        self._meter.charge("context_service_execution", component=component, constraint_id=constraint_id)

    def context_remaining(self, constraint_id: Optional[str]) -> Optional[int]:
        """How many executions of the service the budget still allows (None: no limit), its narrowest bound."""
        ledger = self._meter.ledger
        return most_restrictive(ledger.remaining("context_calls", "run"),
                                ledger.remaining("context_calls", "constraint", constraint_id)
                                if constraint_id is not None else UNLIMITED)

    def context_withheld(self, component: str, constraint_id: Optional[str]) -> None:
        """A decision was not offered Context, the budget having none: no attempt, so no exhaustion and no charge."""
        signal = self._meter.ledger.exhaustion("context_calls", component=component, constraint_id=constraint_id,
                                               execution_id=self._meter.execution_id)
        if signal is not None:
            self._meter._observe({"event": "context_offer_withheld", "execution_id": signal["execution_id"],
                                  "component": component, "constraint_id": constraint_id, "scope": signal["scope"],
                                  "resource": signal["resource"], "limit": signal["limit"], "used": signal["used"]})

    def __getattr__(self, name):
        return getattr(self._model, name)
