"""Independent and combined batch orchestration with ownership-based document recovery."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Tuple

from rdflib import Graph, URIRef
from rdflib.compare import isomorphic

from text2shacl.composition.combined_ownership import TEXT2SHACL_MATERIAL, classify_combined
from text2shacl.shacl.scoped import property_groups, render_path, render_selectors, target_selectors

from text2shacl.runtime.human_interaction import AUTOMATIC, SUSPENDED, InteractionRefused, RunSuspended
from text2shacl.runtime.run_control import RunInterrupted
from text2shacl.runtime.run_state import (_decode, _encode, checkpoint_sequence, finished_state_record, record_finished,
                                          record_interruption, restore_suspended_state, suspended_state_record)
from text2shacl.runtime.tracing.serialization import iso_timestamp, json_safe, write_json_atomic
from text2shacl.workflows import (
    CombinedBatchCapable,
    GenerationResult,
    InvalidRequest,
    UnknownSystemError,
    create_system,
    resolve_system_name,
    supports_capability,
)
from text2shacl.runtime.tracing.serialization import utc_now
from text2shacl.ontology import shared_ontology_graph
from text2shacl.shacl.public_names import DEFAULT_SHAPE_NAMESPACE
from text2shacl.runtime.persistence import records as persistence
from text2shacl.runtime.persistence.state_store import create_run, continuity_directory
from text2shacl.runtime.persistence.publication import external_run, publish, withdraw_question
from text2shacl.config import RunConfig, RunConfigError, build_item_request, resolved_config
from text2shacl.runtime.runs import (
    EXIT_INTERRUPTED,
    EXIT_INVALID,
    EXIT_SUSPENDED,
    EXIT_VALID,
    INTERACTION_REQUEST_FILE,
    _archive_checkpoint,
    _request_record,
    _resources,
    _trace_config,
    claim_run_directory,
    preflight_models,
    write_generation_files,
    write_json,
    write_manifest,
)
from text2shacl.shacl.annotation import (annotated_turtle, composed_header, document_header, parse_turtle, status_block,
                                    with_header)
from text2shacl.shacl.composition import Contribution
from text2shacl.shacl.document_blocks import COMPOSED, FALLBACK, NOT_APPLIED, composed_blocks, composition_record, partition
from text2shacl.shacl.profiles import effective_profiles, meta_results, public, run_profiles

# An item's status is its generation's (READY, REVIEW_REQUIRED, FAILED); one that could not start is FAILED, with
# its error (preflight_failed). VALID / INVALID name the combined document checks' verdicts only.
READY, REVIEW_REQUIRED, FAILED = "READY", "REVIEW_REQUIRED", "FAILED"
PREFLIGHT_FAILED, VALID, INVALID = "PREFLIGHT_FAILED", "VALID", "INVALID"
# A violation of the integrated (pre-merge) document no single item's constraint owns.
DOCUMENT_INTERACTION = "DOCUMENT_INTERACTION"
# Only a controlled or budgeted batch has them: the item a pause or budget stop interrupted (its
# checkpoint in its directory), the items not started yet, and, after a cancel, the item being run and those pending.
INTERRUPTED, PENDING, CANCELLED = "INTERRUPTED", "PENDING", "CANCELLED"
# A combined batch's finished item, persisted when the batch may be interrupted (restored, never run again).
FINISHED_STATE_FILE = "finished_state.json"


@dataclass
class BatchItemResult:
    """One item of a batch: its identity, status (READY, REVIEW_REQUIRED or
    FAILED — FAILED with an error when it could not start), the generation's
    result when it ran. SUSPENDED, a phase and no verdict: it has no result, it
    waits for a person (``interaction``) and keeps its own ``state``, with its
    own budget, in this process."""

    id: str
    line: int
    safe_id: str
    status: str
    directory: str
    result: Optional[GenerationResult] = None
    error: Optional[Dict[str, str]] = None
    interaction: Optional[Dict[str, Any]] = None
    state: Any = None
    # An item a resumed batch did not run (finished or waiting before the interruption): its parent summary as
    # recorded, which ``summary`` returns unchanged (its records are on disk; ``result`` is None).
    recorded: Optional[Dict[str, Any]] = None

    @property
    def valid(self) -> bool:
        return self.status == READY

    @property
    def preflight_failed(self) -> bool:
        if self.recorded is not None:
            return bool(self.recorded.get("preflight_failed"))
        return self.result is None and self.error is not None

    def summary(self) -> Dict[str, Any]:
        if self.recorded is not None:
            return dict(self.recorded)
        result = self.result
        return {"id": self.id, "line": self.line, "safe_id": self.safe_id, "status": self.status,
                "valid": self.valid, "review_required": self.status == REVIEW_REQUIRED,
                "preflight_failed": self.preflight_failed,
                "document_complete": bool(result.document_complete) if result is not None else False,
                "artifact_valid": result.artifact_valid if result is not None else None,
                "directory": os.path.join("items", self.safe_id), "error": self.error,
                **({"interaction_id": self.interaction["interaction_id"]} if self.interaction else {})}


@dataclass
class BatchOutcome:
    """A batch run: its directory, its items and, for a combined batch, the
    combined document's verdict. ``valid``: every item valid (independent), the
    combined document valid (combined)."""

    run_id: str
    run_directory: str
    mode: str
    valid: bool
    items: List[BatchItemResult]
    combined: Optional[Dict[str, Any]] = None
    shape: str = ""
    status: str = FAILED
    document_complete: bool = False
    # {reason, item_id} when a pause, budget stop or cancel stopped the batch (item_id None: at
    # the boundary before an item; also ``phase`` for a budget stop in a combined batch's document phase).
    interruption: Optional[Dict[str, Any]] = None

    @property
    def interrupted(self) -> bool:
        return self.interruption is not None

    @property
    def system_error(self) -> Optional[Dict[str, Any]]:
        return None

    @property
    def constraints(self) -> List[Dict[str, Any]]:
        """Each item as a contribution (what the CLI lists for review)."""
        return [{"constraint_id": i.id, "label": f"item {i.id}", "status": i.status,
                 "review_reasons": _item_reasons(i)} for i in self.items]

    @property
    def exit_code(self) -> int:
        """0 when every item (and a combined document) is READY, 3 while an item is suspended, 1 otherwise; a batch that
        cannot start never gets here (RunConfigError: exit 2)."""
        if self.interruption is not None:
            return EXIT_INTERRUPTED
        if self.status == SUSPENDED:
            return EXIT_SUSPENDED
        return EXIT_VALID if self.valid else EXIT_INVALID


# -- the batch --------------------------------------------------------------------------------------------------

def _shared_preflight(config: RunConfig) -> None:
    """What makes the whole batch impossible: a combined batch needs a system
    with the combined capability (``CombinedBatchCapable``, from its class,
    never its name) and a shared ontology that parses. Any batch naming an
    unknown system (e.g. a retired workflow) is refused at
    ``system.name`` first, before any model preflight."""
    inputs = config.input
    try:
        resolve_system_name(config.system.name)
    except (UnknownSystemError, LookupError) as exc:
        raise RunConfigError("system.name", str(exc))
    if inputs.batch_mode == "combined":
        if config.system.interaction_mode != AUTOMATIC:
            raise RunConfigError("system.interaction_mode", "a combined batch builds one document from every item, and "
                                                            "cannot wait for a person: hitl runs independent batches only")
        try:
            capable = supports_capability(config.system.name, CombinedBatchCapable)
        except (UnknownSystemError, LookupError) as exc:
            raise RunConfigError("system.name", str(exc))
        if not capable:
            raise RunConfigError("input.batch_mode", f"the system {config.system.name!r} cannot run a combined "
                                                     f"batch (it runs independent batches only)")
        try:
            shared_ontology_graph(inputs.ontology.content, inputs.ontology_filename,
                                  format_hint=inputs.ontology_format)
        except ValueError as exc:
            raise RunConfigError("input.ontology", f"the shared ontology cannot be parsed: {exc}")


def _shared_models(config: RunConfig, resources=None) -> Dict[str, Any]:
    """Each role's chat model, built once for the whole batch from its effective
    inference settings (a client holds no run state; the trace wraps it per item). ``resources``: the execution's
    attempt limiter admits each of their attempts."""
    limiter = getattr(resources, "attempt_limiter", None)
    extra = {"attempt_limiter": limiter} if limiter is not None else {}
    from text2shacl.inference.models import build_chat_model
    from text2shacl.inference.policy import RetryPolicy, TimeoutPolicy
    from text2shacl.inference.rate_limit import RateLimitPolicy

    models = {}
    for role, settings in config.agent_models.items():
        try:
            models[role] = build_chat_model(backend=settings.backend, model=settings.model,
                                            temperature=settings.temperature, max_new_tokens=settings.max_new_tokens,
                                            retry=RetryPolicy(**asdict(settings.retries)),
                                            timeouts=TimeoutPolicy(**asdict(settings.timeouts)), role=role,
                                            rate_limit=RateLimitPolicy(**asdict(settings.rate_limit)),
                                            chat_template_profile=settings.chat_template_profile, **extra)
        except Exception as exc:
            raise RunConfigError(f"inference.agents.{role}", f"no model for the role: {type(exc).__name__}: {exc}")
    return models


def _document_ref(document) -> Optional[Dict[str, Any]]:
    if document is None:
        return None
    return {"source": document.source, "path": document.path,
            "sha256": document.sha256 or hashlib.sha256(document.content.encode("utf-8")).hexdigest()}


def _batch_request(config: RunConfig) -> Dict[str, Any]:
    """Every item and its effective inputs, by reference and hash (never ontology contents)."""
    inputs = config.input
    items = []
    for item in inputs.items:
        items.append({
            "id": item.id, "line": item.line, "safe_id": item.safe_id, "constraint": item.constraint,
            "origins": dict(item.origins), "ontology": _document_ref(item.ontology),
            "domain_context": _document_ref(item.domain_context),
            "shacl_generation_guidance": _document_ref(item.shacl_generation_guidance),
            "supplementary_values": [asdict(v) for v in item.supplementary_values],
            "semantic_clarifications": [asdict(v) for v in item.semantic_clarifications],
            "target": asdict(item.target),
            "error": {"field": item.error[0], "message": item.error[1]} if item.error else None})
    return {"batch": True, "mode": inputs.batch_mode, "constraints_file": _document_ref(inputs.constraints_file),
            "items": items}


@dataclass
class _Batch:
    """One execution of a batch's items (its first, or a ``resume_batch``): what each item's run needs."""

    config: RunConfig
    directory: str
    run_id: str
    models: Optional[Mapping[str, Any]]
    control: Any = None
    resources: Any = None
    runs: Dict[str, "_ItemRun"] = field(default_factory=dict)  # combined only: what a document recovery resumes

    @property
    def combined(self) -> bool:
        return self.config.input.batch_mode == "combined"

    @property
    def interruptible(self) -> bool:
        """Whether this execution can be stopped at a safe point (a control, or an attempt limiter that may refuse)."""
        return self.control is not None or getattr(self.resources, "attempt_limiter", None) is not None

    def control_kwargs(self) -> Dict[str, Any]:
        return {"control": self.control} if self.control is not None else {}

    def system(self, item, trace):
        return create_system(
            self.config.system.name, self.config, models=self.models,
            run_id_factory=lambda safe=item.safe_id: f"{self.run_id}.{safe}", trace_config=trace,
            **({"defer_composition": True} if self.combined else {}), **_resources(self.resources))

    def finished(self, item_dir: str, system, state) -> None:
        """A combined item's end state, persisted when the batch may be interrupted."""
        if self.combined and self.interruptible:
            write_json_atomic(os.path.join(item_dir, FINISHED_STATE_FILE), finished_state_record(state, system=system))


def _run_new_item(batch: _Batch, item, outcome: BatchItemResult) -> None:
    """Run one item from its start (the loop ``execute_batch`` always ran)."""
    config, run_id, item_dir = batch.config, batch.run_id, outcome.directory
    os.makedirs(item_dir, exist_ok=True)
    if item.error:
        outcome.status = FAILED
        outcome.error = {"field": item.error[0], "message": item.error[1]}
        _write_failed_item(item_dir, config, run_id, outcome)
        return
    request = build_item_request(config, item)
    trace = _trace_config(config, item_dir)
    try:
        system = batch.system(item, trace)
        system.preflight(request)
    except (InvalidRequest, RunConfigError, UnknownSystemError) as exc:
        field_name = getattr(exc, "field", None) or getattr(exc, "path", None) or "system.name"
        outcome.status, outcome.error = FAILED, {"field": field_name, "message": str(exc)}
        _write_failed_item(item_dir, config, run_id, outcome)
        return
    except Exception as exc:
        if batch.combined:
            raise
        outcome.status = FAILED
        outcome.error = {"field": "preflight", "type": type(exc).__name__, "message": str(exc)}
        _write_failed_item(item_dir, config, run_id, outcome)
        return
    write_json(os.path.join(item_dir, "request.json"),
               {"id": item.id, "line": item.line, **_request_record(config, request, item.ontology)})
    try:
        if batch.combined:  # the capability was checked before the batch started
            result, state = system.generate_with_state(request, **batch.control_kwargs())
        else:
            try:
                result = system.generate(request, **batch.control_kwargs())
            except RunSuspended as suspended:  # this item waits; the others are runs of their own
                outcome.status, outcome.interaction, outcome.state = SUSPENDED, suspended.request, suspended.state
                _write_item_checkpoint(item_dir, suspended, system)
                return
            except Exception as exc:
                outcome.status = FAILED
                outcome.error = {"field": "generation", "type": type(exc).__name__, "message": str(exc)}
                _write_failed_item(item_dir, config, run_id, outcome)
                return
    except RunInterrupted as interrupted:
        _item_interrupted(outcome, interrupted, system)
        raise
    if batch.combined:
        batch.runs[item.id] = _ItemRun(system, state, trace)
        batch.finished(item_dir, system, state)
    outcome.result, outcome.status = result, result.status
    _write_item(item_dir, config, run_id, outcome)


def _item_interrupted(outcome: BatchItemResult, interrupted: RunInterrupted, system) -> None:
    """The item being run when a pause, budget stop or cancel took effect inside it: a pause or budget stop leaves
    its single-run checkpoint in its directory (``suspended_state.json`` with its ``interruption``, and
    ``interruption.json``), INTERRUPTED; a cancel leaves none, CANCELLED. Never a result record: no verdict."""
    checkpoint = interrupted.checkpoint or {}
    cancelled = interrupted.reason == "cancel"
    interruption = {"reason": interrupted.reason, "entry_node": None if cancelled else checkpoint.get("entry_node")}
    if not cancelled:
        if checkpoint.get("state") is None or not interruption["entry_node"]:
            raise RuntimeError("an interruption inside an item carries no checkpoint to resume from") from interrupted
        write_json_atomic(os.path.join(outcome.directory, "suspended_state.json"), suspended_state_record(
            checkpoint["state"], system=system, interruption=interruption,
            sequence=checkpoint_sequence(outcome.directory)))
    write_json(os.path.join(outcome.directory, "interruption.json"), {
        **interruption, "detail": interrupted.detail, "at": iso_timestamp(utc_now()),
        "budget_usage": json_safe(getattr(interrupted, "budget_usage", None))})
    outcome.status = CANCELLED if cancelled else INTERRUPTED


def _read_json(directory: str, name: str):
    with open(os.path.join(directory, name), encoding="utf-8") as handle:
        return json.load(handle)


def _verified_token(record) -> str:
    token = record.get("sha256") if isinstance(record, dict) else None
    if not isinstance(token, str) or len(token) != 64 or any(c not in "0123456789abcdef" for c in token):
        raise InteractionRefused("state_integrity", "state", "invalid state digest")
    return token


def _prepare_interrupted(batch: _Batch, item, item_dir: str):
    """An INTERRUPTED item's checkpoint, verified and restored before anything is consumed."""
    if not os.path.exists(os.path.join(item_dir, "suspended_state.json")):
        raise InteractionRefused("incompatible_state", "item", f"the interrupted item {item.id!r} has no checkpoint")
    record = _read_json(item_dir, "suspended_state.json")
    token = _verified_token(record)
    if os.path.exists(os.path.join(item_dir, f"consumed-{token}.json")):
        raise InteractionRefused("interaction_consumed", "state", f"item {item.id!r}: this checkpoint has already "
                                                                  f"been consumed")
    trace = _trace_config(batch.config, item_dir)
    system = batch.system(item, trace)
    state = restore_suspended_state(record, system=system)
    interruption = record_interruption(record)
    if interruption is None:
        raise InteractionRefused("incompatible_state", "state", f"item {item.id!r}: its checkpoint is not an "
                                                                f"interruption")
    return system, state, token, trace, interruption


def _resume_item(batch: _Batch, item, outcome: BatchItemResult, prepared) -> None:
    """Resume an INTERRUPTED item from its checkpoint (no answer), consumed once by its own exclusive marker."""
    config, run_id, item_dir = batch.config, batch.run_id, outcome.directory
    system, state, token, trace, interruption = prepared
    try:
        with open(os.path.join(item_dir, f"consumed-{token}.json"), "x", encoding="utf-8") as handle:
            json.dump({"state_sha256": token, "interruption": interruption}, handle)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise InteractionRefused("interaction_consumed", "state", "this persisted state has already been consumed") \
            from exc

    def read(name):
        return _read_json(item_dir, name)

    try:
        result, final = system.resume_interrupted({"entry_node": interruption["entry_node"], "state": state},
                                                  **batch.control_kwargs())
    except RunInterrupted as interrupted:
        _archive_checkpoint(item_dir, read)
        _item_interrupted(outcome, interrupted, system)
        raise
    except Exception as exc:
        _archive_checkpoint(item_dir, read)
        if batch.combined:
            raise
        outcome.status = FAILED
        outcome.error = {"field": "generation", "type": type(exc).__name__, "message": str(exc)}
        _write_failed_item(item_dir, config, run_id, outcome)
        return
    _archive_checkpoint(item_dir, read)
    if result is None:  # the resumed item suspended on a person (an independent batch only)
        suspended = RunSuspended(final)
        outcome.status, outcome.interaction, outcome.state = SUSPENDED, suspended.request, final
        _write_item_checkpoint(item_dir, suspended, system)
        return
    if batch.combined:
        batch.runs[item.id] = _ItemRun(system, final, trace)
        batch.finished(item_dir, system, final)
    outcome.result, outcome.status = result, result.status
    _write_item(item_dir, config, run_id, outcome)


def _run_items(batch: _Batch, entries, on_item=None):
    """Run ``entries`` ([(item, outcome, prepared checkpoint or None)]) in order. The control is asked at the boundary
    before each item (``before_node("batch_item")``) and inside each item's run. Returns None, or (interruption
    {reason, item_id}, the RunInterrupted): item_id is None when the stop took effect at a boundary (that item keeps
    its status). After a cancel every item not finished becomes CANCELLED (an unconsumed checkpoint archived)."""
    for position, (item, outcome, prepared) in enumerate(entries):
        inside = False
        try:
            if batch.control is not None:
                batch.control.before_node("batch_item")
            inside = True
            if prepared is None:
                _run_new_item(batch, item, outcome)
            else:
                _resume_item(batch, item, outcome, prepared)
        except RunInterrupted as interrupted:
            if interrupted.reason == "cancel":
                for _, rest, _ in entries[position:]:
                    if rest.status == INTERRUPTED and os.path.isdir(rest.directory):  # its checkpoint, never resumed
                        _archive_checkpoint(rest.directory, lambda name, d=rest.directory: _read_json(d, name))
                    if rest.status in (PENDING, INTERRUPTED):
                        rest.status = CANCELLED
            # The caller records the parent of every item of ``entries`` (an interruption changes several).
            return {"reason": interrupted.reason, "item_id": item.id if inside else None}, interrupted
        if on_item is not None:
            on_item(outcome)
    return None


@external_run
def execute_batch(config: RunConfig, *, models: Optional[Mapping[str, Any]] = None,
                  cwd: Optional[str] = None, control=None, resources=None) -> BatchOutcome:
    """Run a batch configuration and write its run directory. Raises
    RunConfigError (exit 2, nothing written) when the batch cannot start.
    ``control`` (``RunControl``): honoured at the boundary before each item and inside each item's run; a pause or
    budget stop leaves the batch INTERRUPTED (``resume_batch``), a cancel CANCELLED.
    ``resources`` (``ExecutionResources``). Neither: the batch runs exactly as before."""
    run_id, directory = claim_run_directory(config, cwd)
    _shared_preflight(config)
    if models is None:
        preflight_models(config)
        models = _shared_models(config, resources)
    directory = str(create_run(directory, run_id, config.input.batch_mode).state_dir)
    os.makedirs(directory, exist_ok=True)
    started_at = utc_now()
    write_json(os.path.join(directory, "resolved_config.json"),
               {**resolved_config(config), "run_id": run_id, "run_directory": directory})
    write_json(os.path.join(directory, "batch_request.json"), _batch_request(config))
    # The configuration a later process resumes a suspended item with: the batch's, exactly.
    write_json(os.path.join(directory, "run_config.json"), _encode(config))

    batch = _Batch(config, directory, run_id, models, control, resources)
    items: List[BatchItemResult] = []
    entries = []
    for item in config.input.items:
        outcome = BatchItemResult(item.id, item.line, item.safe_id, PENDING,
                                  os.path.join(directory, "items", item.safe_id))
        items.append(outcome)
        entries.append((item, outcome, None))
    def snapshot(_=None):
        with _batch_lock(directory):  # every parent publication is serialized by the batch's lock
            publish(directory, config, parent={"run_id": run_id, "mode": config.input.batch_mode,
                "status": "PENDING", "items": [i.summary() for i in items]})
    snapshot()
    stopped = _run_items(batch, entries, on_item=snapshot)
    if stopped is not None:
        interruption, interrupted = stopped
        return _first_interruption(batch, items, started_at, interruption, interrupted)
    return _finish(batch, items, started_at)


def _finish(batch: _Batch, items: List[BatchItemResult], started_at) -> BatchOutcome:
    """Every item ran: the combined document (combined), then the parent records."""
    config, directory, run_id = batch.config, batch.directory, batch.run_id
    combined = batch.combined
    final, shape = None, ""
    if combined:
        try:
            final, shape = CombinedRun(config, directory, run_id, items, batch.runs).run()
        except RunInterrupted as interrupted:
            # A budget stop inside the document phase (a recovery round's model call). Its resumption would need the
            # document phase's own checkpoint (a workflow change, escalated): recorded, never resumable.
            return _first_interruption(batch, items, started_at, {"reason": interrupted.reason, "item_id": None,
                                                                  "phase": "combined_document"}, interrupted)
        valid, status, complete = bool(final["final_valid"]), final["result_status"], final["document_complete"]
    else:
        valid = all(i.valid for i in items)
        # With an item waiting the batch has no verdict yet: its status holds the phase.
        status = SUSPENDED if any(i.status == SUSPENDED for i in items) else READY if valid \
            else FAILED if all(i.status == FAILED for i in items) else REVIEW_REQUIRED
        complete = all(i.status != FAILED and i.result is not None and i.result.document_complete for i in items)
    finished_at = utc_now()
    summary = _summary(config, run_id, items, final)
    write_json(os.path.join(directory, "summary.json"), summary)
    write_json(os.path.join(directory, "result.json"), {
        "run_id": run_id, "system": config.system.name, "batch": True, "mode": config.input.batch_mode,
        "combined": combined, "status": status, "valid": valid, "review_required": status == REVIEW_REQUIRED,
        "document_complete": complete,
        "items": [i.summary() for i in items],
        "excluded_items": [i.id for i in items if i.status == FAILED],
        "missing_items": [i.id for i in items if i.result is None or not i.result.shape],
        **({"combined_result": final} if combined else {})})
    write_manifest(directory, run_id, config, valid, started_at, finished_at,
                   {"batch": True, "mode": config.input.batch_mode, "result_status": status,
                    **({"execution_phase": SUSPENDED} if status == SUSPENDED else {})})
    return BatchOutcome(run_id, directory, config.input.batch_mode, valid, items, final, shape, status, complete)


def _write_parent_interruption(directory: str, interruption: Dict[str, Any], interrupted) -> None:
    """The parent's pending interruption: what ``resume_batch`` consumes once (a cancel's says so: terminal)."""
    write_json(os.path.join(directory, "interruption.json"), {
        **interruption, "detail": getattr(interrupted, "detail", None), "at": iso_timestamp(utc_now()),
        "budget_usage": json_safe(getattr(interrupted, "budget_usage", None))})


def _first_interruption(batch: _Batch, items: List[BatchItemResult], started_at, interruption, interrupted
                        ) -> BatchOutcome:
    """The parent records of a batch stopped in its first execution (its directory is its own: no lock needed)."""
    config, directory, run_id = batch.config, batch.directory, batch.run_id
    status = CANCELLED if interruption["reason"] == "cancel" else INTERRUPTED
    _write_parent_interruption(directory, interruption, interrupted)
    write_json(os.path.join(directory, "summary.json"), _summary(config, run_id, items, None))
    write_json(os.path.join(directory, "result.json"), {
        "run_id": run_id, "system": config.system.name, "batch": True, "mode": config.input.batch_mode,
        "combined": batch.combined, "status": status, "valid": False, "review_required": False,
        "document_complete": False,
        "items": [i.summary() for i in items],
        "excluded_items": [i.id for i in items if i.status == FAILED],
        "missing_items": [i.id for i in items if i.result is None or not i.result.shape],
        "execution_phase": status, "interruption": interruption})
    write_manifest(directory, run_id, config, False, started_at, utc_now(),
                   {"batch": True, "mode": config.input.batch_mode, "result_status": status,
                    "execution_phase": status})
    return BatchOutcome(run_id, directory, config.input.batch_mode, False, items, None, "", status, False,
                        interruption)


def _restore_finished(batch: _Batch, item, item_dir: str, recorded: Dict[str, Any]) -> BatchItemResult:
    """A combined item that finished before the interruption: restored from its persisted end state, never run
    again (an item that failed before generating is what its record says)."""
    if recorded.get("preflight_failed"):
        return BatchItemResult(item.id, item.line, item.safe_id, FAILED, item_dir, error=recorded.get("error"))
    if not os.path.exists(os.path.join(item_dir, FINISHED_STATE_FILE)):
        raise InteractionRefused("incompatible_state", "item", f"the finished item {item.id!r} has no persisted end "
                                                               f"state: it cannot be restored (it is never re-run)")
    record = _read_json(item_dir, FINISHED_STATE_FILE)
    _verified_token(record)
    trace = _trace_config(batch.config, item_dir)
    system = batch.system(item, trace)
    state = restore_suspended_state(record, system=system)
    if not record_finished(record):
        raise InteractionRefused("incompatible_state", "state", f"item {item.id!r}: not a finished state")
    result = state["generation_result"]
    batch.runs[item.id] = _ItemRun(system, state, trace)
    return BatchItemResult(item.id, item.line, item.safe_id, result.status, item_dir, result=result)


@external_run(resume=True)
def resume_batch(run_directory, *, models: Optional[Mapping[str, Any]] = None, control=None,
                 resources=None) -> BatchOutcome:
    """Continue a batch a pause or budget stop interrupted, in any later process. Everything is
    verified (the parent's interruption, each interrupted item's checkpoint, each finished combined item's end
    state) before the parent's interruption is consumed by an exclusive marker — once. Then each INTERRUPTED item
    resumes from its checkpoint and each PENDING item runs, in order; a finished or suspended item is never run
    again. It may be interrupted again. Refused: a cancelled batch, one without a pending interruption, one already
    consumed, and a combined batch stopped in its document phase."""
    directory = os.path.abspath(os.fspath(run_directory))
    parent = _read_json(directory, "result.json")
    if not parent.get("batch"):
        raise InteractionRefused("not_a_batch", "run_directory", "only a batch is resumed this way")
    _refuse_cancelled(directory, parent)
    record, token, marker = _pending_record(directory)
    config, started_at = _resume_inputs(directory)
    run_id = parent["run_id"]
    if models is None:
        preflight_models(config)
        models = _shared_models(config, resources)
    batch = _Batch(config, directory, run_id, models, control, resources)
    with _batch_lock(directory):
        # Everything is decided on the parent as it is now, under the lock: an item a concurrent HITL resume
        # interrupted meanwhile is taken too, and a cancel or another consumption since the first read refuses.
        parent = _read_json(directory, "result.json")
        _refuse_cancelled(directory, parent)
        if _pending_record(directory)[1] != token:
            raise InteractionRefused("interaction_consumed", "state", "this interruption has already been consumed")
        items, entries = _resume_entries(batch, parent)
        try:
            with open(marker, "x", encoding="utf-8") as handle:
                json.dump({"interruption_sha256": token, "interruption": record}, handle)
                handle.flush()
                os.fsync(handle.fileno())
        except FileExistsError as exc:
            raise InteractionRefused("interaction_consumed", "state", "this interruption has already been "
                                                                      "consumed") from exc
        _archive_checkpoint(directory, lambda name: _read_json(directory, name))

    def recorded_item(outcome):  # an independent batch's parent follows each item (HITL resumes may run alongside)
        _rewrite_parent(directory, config, run_id, [outcome])

    stopped = _run_items(batch, entries, on_item=None if batch.combined else recorded_item)
    if stopped is not None:
        interruption, interrupted = stopped
        with _batch_lock(directory):
            _record_interruption(directory, interruption, interrupted)
            parent = _rewrite_parent_locked(directory, config, run_id, [outcome for _, outcome, _ in entries],
                                            cancel_unfinished=interruption["reason"] == "cancel")
        return BatchOutcome(run_id, directory, config.input.batch_mode, False, items, None, "", parent["status"],
                            False, parent.get("interruption"))
    if batch.combined:
        return _finish(batch, items, started_at)
    # The parent says what is pending now: an interruption a concurrent HITL resume recorded meanwhile is kept, and
    # returned (the batch is interrupted again); otherwise none is left.
    parent = _rewrite_parent(directory, config, run_id, [])
    return BatchOutcome(run_id, directory, config.input.batch_mode, bool(parent["valid"]), items, None, "",
                        parent["status"], bool(parent["document_complete"]), parent.get("interruption"))


def _resume_inputs(directory: str):
    """What ``resume_batch`` reads besides the parent and its pending interruption: the batch's configuration and when
    it started. Read before the interruption is consumed, so that a stop whose publication did not complete is
    refused with it intact."""
    config = _decode(_read_json(directory, "run_config.json"))
    started_at = datetime.fromisoformat(_read_json(directory, "manifest.json")["started_at"].replace("Z", "+00:00"))
    return config, started_at


def resume_inputs_published(directory) -> bool:
    """Whether the inputs every later continuation of the batch reads (``_resume_inputs``: its configuration and its
    start) were published: a resume after an interruption, or an answer to a suspended item (whose parent records
    are rewritten with them)."""
    try:
        _resume_inputs(os.fspath(directory))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
    return True


def pending_interruption_resumable(directory) -> bool:
    """Whether ``resume_batch`` would accept the batch's pending interruption: a parent record that is a batch and not
    cancelled, a pending interruption that is not a cancellation, not a combined document-phase stop and not already
    consumed, and every input a resume reads published (``_resume_inputs``). The same verification ``resume_batch``
    makes, so that a service recovering after a crash never advertises a stop the runtime refuses."""
    directory = os.fspath(directory)
    try:
        parent = _read_json(directory, "result.json")
        if not parent.get("batch"):
            return False
        _refuse_cancelled(directory, parent)
        _pending_record(directory)
        _resume_inputs(directory)
    except (InteractionRefused, OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
    return True


def checkpoints_agree(directory) -> bool:
    """Whether the parent's record of every item agrees with the item's own checkpoint: an item recorded INTERRUPTED
    keeps an interruption checkpoint, one recorded SUSPENDED a checkpoint asking a person, and no other item keeps a
    checkpoint. ``resume_batch`` and ``resume_batch_item`` select items by the parent's record, so after a crash
    (nothing else running) a disagreement is a stop whose publication did not complete: e.g. an answered item
    interrupted again before the parent said so, which a resume would skip. For a recovering
    service only: while a ``resume_batch_item`` runs, its item's checkpoint legitimately precedes the parent."""
    directory = os.fspath(directory)
    try:
        parent = _read_json(directory, "result.json")
        for entry in parent["items"]:
            item_dir = os.path.join(directory, "items", entry["safe_id"])
            if not os.path.exists(os.path.join(item_dir, "suspended_state.json")):
                if entry["status"] in (INTERRUPTED, SUSPENDED):
                    return False
                continue
            interrupted = _read_json(item_dir, "suspended_state.json")["body"].get("interruption") is not None
            if entry["status"] != (INTERRUPTED if interrupted else SUSPENDED):
                return False
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
    return True


def _pending_record(directory: str):
    """The parent's pending interruption (record, its digest, its consumption marker), verified resumable."""
    if not os.path.exists(os.path.join(directory, "interruption.json")):
        raise InteractionRefused("no_pending_interruption", "state", "the batch has no pending interruption (it was "
                                                                     "never interrupted, or it was already resumed)")
    record = _read_json(directory, "interruption.json")
    if record.get("reason") == "cancel":
        raise InteractionRefused("run_cancelled", "state", "a cancelled batch is terminal: it has nothing to resume")
    if record.get("phase") == "combined_document":
        raise InteractionRefused("document_phase_not_resumable", "state",
                                 "the combined document phase was stopped by the budget; it keeps no checkpoint of "
                                 "its own and is not resumed (the items' records are kept)")
    token = hashlib.sha256(json.dumps(record, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    marker = os.path.join(directory, f"consumed-batch-{token}.json")
    if os.path.exists(marker):
        raise InteractionRefused("interaction_consumed", "state", "this interruption has already been consumed")
    return record, token, marker


def _resume_entries(batch: _Batch, parent: Dict[str, Any]):
    """(every item's outcome, the entries to run): each INTERRUPTED item with its verified checkpoint, each PENDING
    one; finished and suspended items as recorded (a combined batch's finished ones restored)."""
    directory = batch.directory
    recorded = {entry["id"]: entry for entry in parent["items"]}
    items: List[BatchItemResult] = []
    entries = []
    for item in batch.config.input.items:
        entry = recorded[item.id]
        item_dir = os.path.join(directory, "items", item.safe_id)
        status = entry["status"]
        if status == PENDING:
            outcome = BatchItemResult(item.id, item.line, item.safe_id, PENDING, item_dir)
            entries.append((item, outcome, None))
        elif status == INTERRUPTED:
            outcome = BatchItemResult(item.id, item.line, item.safe_id, INTERRUPTED, item_dir)
            entries.append((item, outcome, _prepare_interrupted(batch, item, item_dir)))
        elif batch.combined:
            outcome = _restore_finished(batch, item, item_dir, entry)
        else:
            outcome = BatchItemResult(item.id, item.line, item.safe_id, status, item_dir, recorded=dict(entry))
        items.append(outcome)
    return items, entries


def _write_item_checkpoint(item_dir: str, suspended: RunSuspended, system) -> None:
    """A suspended independent item's durable checkpoint, as a single run's (whatever the persistence level):
    its state (``suspended_state.json``, written atomically, digest-bound) and what it asks a person. The parent
    (``result.json``: the item SUSPENDED, its interaction id) and the batch's ``run_config.json`` complete it."""
    write_json_atomic(os.path.join(item_dir, "suspended_state.json"),
                      suspended_state_record(suspended.state, system=system))
    write_json(os.path.join(item_dir, INTERACTION_REQUEST_FILE), suspended.request)


def _parent_status(summaries: List[Dict[str, Any]]) -> Tuple[str, bool, bool]:
    """An independent batch's (status, valid, document_complete) from its items' summaries — the rule
    ``execute_batch`` applies to its live items."""
    statuses = [s["status"] for s in summaries]
    valid = all(status == READY for status in statuses)
    # A cancelled batch is CANCELLED; one with an item interrupted or not started is INTERRUPTED (its phase).
    status = CANCELLED if CANCELLED in statuses else INTERRUPTED if {INTERRUPTED, PENDING} & set(statuses) \
        else SUSPENDED if SUSPENDED in statuses else READY if valid \
        else FAILED if all(status == FAILED for status in statuses) else REVIEW_REQUIRED
    complete = all(s["status"] != FAILED and s["document_complete"] for s in summaries)
    return status, valid, complete


def batch_items(run_directory) -> List[Dict[str, Any]]:
    """The items of a persisted batch as its parent records them (status, interaction id when one waits): what a
    restarted process reads to know which items are done and which wait for a person."""
    with open(os.path.join(continuity_directory(run_directory), "result.json"), encoding="utf-8") as handle:
        return list(json.load(handle)["items"])


@external_run(resume=True)
def resume_batch_item(run_directory, item_id: str, response, *, models: Optional[Mapping[str, Any]] = None,
                      control=None, resources=None) -> BatchItemResult:
    """Answer one suspended item of a persisted INDEPENDENT batch and continue that item only, in any later
    process. The answer is checked before anything is consumed; an exclusive marker then consumes the item's state
    exactly once (a repeated or concurrent resume is refused). The item's records and the parent's (result.json,
    summary.json, manifest) are rewritten under the batch lock; the other items are untouched. A combined batch keeps
    no person in its loop (HITL is not extended to it): refused. ``control`` and ``resources`` as for
    ``execute_batch``: a pause or budget stop inside the answered item leaves it INTERRUPTED with
    its checkpoint (and the batch a pending interruption for ``resume_batch``); a cancelled batch is refused."""
    directory = os.path.abspath(os.fspath(run_directory))

    def read(path):
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)

    parent = read(os.path.join(directory, "result.json"))
    if not parent.get("batch") or parent.get("combined"):
        raise InteractionRefused("not_an_independent_batch", "run_directory",
                                 "only an independent batch's suspended item is resumed this way")
    _refuse_cancelled(directory, parent)
    entry = next((i for i in parent["items"] if i["id"] == item_id), None)
    if entry is None:
        raise InteractionRefused("unknown_item", "item", f"the batch has no item {item_id!r}")
    item_dir = os.path.join(directory, "items", entry["safe_id"])
    state_file = os.path.join(item_dir, "suspended_state.json")

    def read_item(name):
        return _read_json(item_dir, name)
    if entry["status"] != SUSPENDED or not os.path.exists(state_file):
        raise InteractionRefused("no_pending_interaction", "item", f"item {item_id!r} waits for no answer "
                                                                  f"(status {entry['status']})")
    record = read(state_file)
    token = record.get("sha256")
    if not isinstance(token, str) or len(token) != 64 or any(c not in "0123456789abcdef" for c in token):
        raise InteractionRefused("state_integrity", "state", "invalid state digest")
    marker = os.path.join(item_dir, f"consumed-{token}.json")
    if os.path.exists(marker):
        raise InteractionRefused("interaction_consumed", "state", "this persisted state has already been consumed")
    config = _decode(read(os.path.join(directory, "run_config.json")))
    run_id = parent["run_id"]
    system = create_system(config.system.name, config, models=models,
                           run_id_factory=lambda: f"{run_id}.{entry['safe_id']}",
                           trace_config=_trace_config(config, item_dir), **_resources(resources))
    state = restore_suspended_state(record, system=system)
    if response is None:
        raise InteractionRefused("no_pending_interaction", "response", "a suspended item is resumed with an answer")
    system._accepted(state, response)  # read-only: a refused answer consumes nothing
    if models is None:
        preflight_models(config)
    with _batch_lock(directory):  # a cancel recorded since the first read is terminal for this answer too
        _refuse_cancelled(directory, read(os.path.join(directory, "result.json")))
        try:
            with open(marker, "x", encoding="utf-8") as handle:
                json.dump({"state_sha256": token, "item": item_id,
                           "interaction_id": state["pending_interaction"]["request"]["interaction_id"]}, handle)
                handle.flush()
                os.fsync(handle.fileno())
        except FileExistsError as exc:
            raise InteractionRefused("interaction_consumed", "state", "this persisted state has already been "
                                                                      "consumed") from exc
        withdraw_question(item_dir)  # consumed: its question is no longer public, even if this process stops here
    outcome = BatchItemResult(item_id, entry["line"], entry["safe_id"], FAILED, item_dir)
    try:
        result, final = system.resume_with_interaction(state, response,
                                                       **({"control": control} if control is not None else {}))
    except RunInterrupted as interrupted:  # The answered item stopped at a safe point
        _archive_checkpoint(item_dir, read_item)
        _item_interrupted(outcome, interrupted, system)
        interruption = {"reason": interrupted.reason, "item_id": item_id}
        with _batch_lock(directory):
            _record_interruption(directory, interruption, interrupted)
            _rewrite_parent_locked(directory, config, run_id, [outcome],
                                   cancel_unfinished=interrupted.reason == "cancel")
        return outcome
    except Exception as exc:  # the item's state is consumed; the failure is the item's, recorded like a generation's
        outcome.error = {"field": "generation", "type": type(exc).__name__, "message": str(exc)}
        _write_failed_item(item_dir, config, run_id, outcome)
        result = final = None
    index = len((final or state).get("interaction_history") or [])
    for name in (INTERACTION_REQUEST_FILE, "suspended_state.json"):  # the consumed checkpoint, archived (never lost)
        source = os.path.join(item_dir, name)
        if os.path.exists(source):
            with open(os.path.join(item_dir, f"{name}.{index}"), "x", encoding="utf-8") as handle:
                json.dump(read(source), handle, ensure_ascii=False, indent=2)
            os.remove(source)
    if outcome.error is None and result is None:  # it asks a person again: a new checkpoint
        suspended = RunSuspended(final)
        outcome.status, outcome.interaction, outcome.state = SUSPENDED, suspended.request, final
        _write_item_checkpoint(item_dir, suspended, system)
    elif outcome.error is None:
        outcome.result, outcome.status = result, result.status
        _write_item(item_dir, config, run_id, outcome)
    _update_parent(directory, config, run_id, outcome)
    return outcome


@contextmanager
def _batch_lock(directory: str):
    """The batch's exclusive lock (``batch.lock``): every read-modify-write of the parent's records and of its pending
    interruption holds it. Not reentrant: code holding it calls the ``*_locked`` helpers only."""
    import fcntl

    with open(os.path.join(directory, "batch.lock"), "a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _pending_interruption(directory: str) -> Optional[Dict[str, Any]]:
    """The parent's pending interruption as the parent records it ({reason, item_id[, phase]}), or None."""
    if not os.path.exists(os.path.join(directory, "interruption.json")):
        return None
    record = _read_json(directory, "interruption.json")
    return {key: record[key] for key in ("reason", "item_id", "phase") if key in record}


def _refuse_cancelled(directory: str, parent: Dict[str, Any]) -> None:
    """A cancelled batch is terminal — its parent's status, its recorded interruption or its pending file say
    so (any of them): nothing of it is resumed or answered."""
    pending = _pending_interruption(directory) or {}
    if parent.get("status") == CANCELLED or (parent.get("interruption") or {}).get("reason") == "cancel" \
            or pending.get("reason") == "cancel":
        raise InteractionRefused("run_cancelled", "state", "a cancelled batch is terminal: nothing of it is resumed")


def _record_interruption(directory: str, interruption: Dict[str, Any], interrupted) -> None:
    """Record a stop as the parent's pending interruption (the batch lock held). One is pending at a time: an earlier
    one is kept (``resume_batch`` takes every INTERRUPTED item, this one's too), except that a cancel supersedes a
    pause or budget stop (the superseded record archived, never lost) — a cancel is terminal."""
    pending = _pending_interruption(directory)
    if pending is not None and (interruption["reason"] != "cancel" or pending.get("reason") == "cancel"):
        return
    if pending is not None:
        _archive_checkpoint(directory, lambda name: _read_json(directory, name))
    write_json_atomic(os.path.join(directory, "interruption.json"), {
        **interruption, "detail": getattr(interrupted, "detail", None), "at": iso_timestamp(utc_now()),
        "budget_usage": json_safe(getattr(interrupted, "budget_usage", None))})


def _stopped_counts(summary: Dict[str, Any], statuses: List[str]) -> None:
    """Control counts, present only when nonzero (a batch nobody stopped keeps its summary exactly as before)."""
    for status in (INTERRUPTED, PENDING, CANCELLED):
        key = status.lower()
        summary.pop(key, None)
        count = sum(s == status for s in statuses)
        if count:
            summary[key] = count


def _update_parent(directory: str, config: RunConfig, run_id: str, outcome: BatchItemResult) -> None:
    """Rewrite the parent's records for one resumed item, under an exclusive lock (two items resumed at once never
    lose each other's update)."""
    _rewrite_parent(directory, config, run_id, [outcome])


def _rewrite_parent(directory: str, config: RunConfig, run_id: str, outcomes: List[BatchItemResult],
                    *, cancel_unfinished: bool = False) -> Dict[str, Any]:
    """``_rewrite_parent_locked`` under the batch's exclusive lock (concurrent rewrites never lose each other's
    update)."""
    with _batch_lock(directory):
        return _rewrite_parent_locked(directory, config, run_id, outcomes, cancel_unfinished=cancel_unfinished)


def _rewrite_parent_locked(directory: str, config: RunConfig, run_id: str, outcomes: List[BatchItemResult],
                           *, cancel_unfinished: bool = False) -> Dict[str, Any]:
    """Rewrite the parent's records for ``outcomes`` (the batch lock held); the other items' summaries are kept as
    recorded. The parent's interruption is the pending one on disk, read now (never a caller's stale view): kept while
    pending, cleared once consumed. ``cancel_unfinished``: a cancel took effect — every item still INTERRUPTED or
    PENDING becomes CANCELLED (an unconsumed checkpoint archived). Returns the parent's result record."""
    with open(os.path.join(directory, "result.json"), encoding="utf-8") as handle:
        parent = json.load(handle)
    fresh = {outcome.id: outcome for outcome in outcomes if outcome.recorded is None}
    summaries = [fresh[s["id"]].summary() if s["id"] in fresh else s for s in parent["items"]]
    if cancel_unfinished:
        summaries = [_cancelled_summary(directory, s) for s in summaries]
    status, valid, complete = _parent_status(summaries)
    missing = [i for i in parent.get("missing_items") or [] if i not in fresh]
    missing += [i for i, outcome in fresh.items() if outcome.result is None or not outcome.result.shape]
    order = [s["id"] for s in parent["items"]]
    parent.update(status=status, valid=valid, review_required=status == REVIEW_REQUIRED,
                  document_complete=complete, items=summaries,
                  excluded_items=[s["id"] for s in summaries if s["status"] == FAILED],
                  missing_items=sorted(set(missing), key=order.index))
    pending = _pending_interruption(directory)
    parent.pop("execution_phase", None)
    parent.pop("interruption", None)
    if pending is not None:
        parent.update(execution_phase=status, interruption=pending)
    write_json_atomic(os.path.join(directory, "result.json"), parent)
    with open(os.path.join(directory, "summary.json"), encoding="utf-8") as handle:
        summary = json.load(handle)
    counts = {s: sum(i["status"] == s for i in summaries) for s in (READY, REVIEW_REQUIRED, FAILED)}
    summary.update(ready=counts[READY], review_required=counts[REVIEW_REQUIRED], failed=counts[FAILED],
                   valid=counts[READY], invalid=counts[REVIEW_REQUIRED] + counts[FAILED], items=summaries,
                   preflight_failed=sum(bool(i["preflight_failed"]) for i in summaries))
    waiting = sum(i["status"] == SUSPENDED for i in summaries)
    summary.pop("suspended", None)
    if waiting:
        summary["suspended"] = waiting
    _stopped_counts(summary, [i["status"] for i in summaries])
    write_json_atomic(os.path.join(directory, "summary.json"), summary)
    with open(os.path.join(directory, "manifest.json"), encoding="utf-8") as handle:
        started = json.load(handle)["started_at"]
    from datetime import datetime
    write_manifest(directory, run_id, config, valid, datetime.fromisoformat(started.replace("Z", "+00:00")),
                   utc_now(), {"batch": True, "mode": config.input.batch_mode, "result_status": status,
                               **({"execution_phase": status}
                                  if status in (SUSPENDED, INTERRUPTED, CANCELLED) else {})})
    publish(directory, config)
    return parent


def _cancelled_summary(directory: str, summary: Dict[str, Any]) -> Dict[str, Any]:
    """An item's summary once a cancel took effect: INTERRUPTED or PENDING becomes CANCELLED (its checkpoint archived:
    it is never resumed); any other status is kept."""
    if summary["status"] not in (INTERRUPTED, PENDING):
        return summary
    item_dir = os.path.join(directory, summary["directory"])
    if summary["status"] == INTERRUPTED and os.path.isdir(item_dir):
        _archive_checkpoint(item_dir, lambda name: _read_json(item_dir, name))
    return {**summary, "status": CANCELLED, "valid": False}


def _bind_once(prefixes: Dict[str, str], graph: Graph) -> None:
    """Add ``graph``'s declared prefixes, keeping the map a bijection (the first binding wins)."""
    for prefix, namespace in sorted(graph.namespaces()):
        if str(prefix) not in prefixes and str(namespace) not in prefixes.values():
            prefixes[str(prefix)] = str(namespace)


def _isomorphic_text(first: str, second: str) -> bool:
    from rdflib.compare import isomorphic

    return isomorphic(Graph().parse(data=first, format="turtle"), Graph().parse(data=second, format="turtle"))


def _item_reasons(item: BatchItemResult) -> List[Dict[str, Any]]:
    """Why an item needs review: its error, or its generation's document and constraint reasons (compact)."""
    if item.error:
        return [{"stage": "PREFLIGHT", "code": "preflight_failed", "detail": item.error.get("message")}]
    if item.result is None:
        return []
    reasons = list(item.result.review_reasons)
    for contribution in (item.result.details or {}).get("contributions") or []:
        reasons += [{**r, "constraint_id": contribution["constraint_id"]} for r in contribution.get("review_reasons")
                    or [] if contribution.get("status") != READY]
    return reasons


def _summary(config: RunConfig, run_id: str, items: List[BatchItemResult], final) -> Dict[str, Any]:
    counts = {status: sum(i.status == status for i in items) for status in (READY, REVIEW_REQUIRED, FAILED)}
    summary = {"run_id": run_id, "mode": config.input.batch_mode, "total": len(items), "ready": counts[READY],
               "review_required": counts[REVIEW_REQUIRED], "failed": counts[FAILED],
               # Compatibility: valid = READY; invalid = the others; preflight_failed = those that never started.
               "valid": counts[READY], "invalid": counts[REVIEW_REQUIRED] + counts[FAILED],
               "preflight_failed": sum(i.preflight_failed for i in items),
               "items": [i.summary() for i in items]}
    waiting = sum(i.status == SUSPENDED for i in items)
    if waiting:  # no verdict yet: neither valid nor invalid
        summary["suspended"] = waiting
    _stopped_counts(summary, [i.status for i in items])
    if final is not None:
        summary["combined"] = {key: final[key] for key in ("status", "result_status", "generated_valid",
                                                          "final_valid", "document_complete", "document_rounds")}
    return summary


def _write_failed_item(item_dir: str, config: RunConfig, run_id: str, outcome: BatchItemResult) -> None:
    """An item that failed before any generation: its result record only (no document)."""
    persistence.write_case_records(item_dir, level=persistence.level_for(config.tracing), request=None, shape=None,
                                   details={}, result={
        "run_id": f"{run_id}.{outcome.safe_id}", "id": outcome.id, "line": outcome.line, "safe_id": outcome.safe_id,
        "status": outcome.status, "system": config.system.name, "valid": False, "error": outcome.error})


def _write_item(item_dir: str, config: RunConfig, run_id: str, outcome: BatchItemResult) -> None:
    write_generation_files(item_dir, config, outcome.result,
                           {"run_id": f"{run_id}.{outcome.safe_id}", "id": outcome.id, "line": outcome.line, "safe_id": outcome.safe_id,
                            "status": outcome.status})


# -- the combined document --------------------------------------------------------------------------------------

@dataclass
class _ItemRun:
    """A combined item's generation: its system (``CombinedBatchCapable``), its
    opaque final state and its trace configuration."""

    system: CombinedBatchCapable
    state: Any
    trace: Any


@dataclass
class CombinedRun:
    """Integrate item documents, validate by owner and recover within each owning item budget."""

    config: RunConfig
    directory: str
    run_id: str
    items: List[BatchItemResult]
    runs: Dict[str, _ItemRun]
    events: List[Dict[str, Any]] = field(default_factory=list)
    # how the one shapes.ttl was organized (the items leave it to the batch).
    composition: Optional[Dict[str, Any]] = None

    def run(self) -> Tuple[Dict[str, Any], str]:
        validation = self.config.validation
        self.profiles = effective_profiles(validation.generic_shacl_for_shacl,
                                           [(p.path, p.content, p.sha256) for p in validation.custom_shacl_for_shacl])
        self._event("run", mode="combined", items=[i.id for i in self.items])
        result = {"status": "INCOMPLETE", "generated_valid": False, "final_valid": False, "document_rounds": 0,
                  "items": {i.id: i.status for i in self.items}, "integration": None, "generated_validation": None,
                  "terminal": None,
                  "recoveries": [], "result_status": FAILED, "document_complete": False, "artifact_valid": None,
                  "review_reasons": [], "included_items": [], "excluded_items": []}
        generated_text = final_text = ""
        failed = sorted(i.id for i in self.items if not i.valid)
        if failed:  # the combined checks and the merge run on a document of READY items only
            result["terminal"] = {"reason": "item_not_ready", "items": failed}
        else:
            rounds, budget = 0, self.config.system.recovery_max_retries
            while True:
                result["generated_valid"] = False
                generated, owners, integration = self._integrate()
                result["integration"] = integration
                verdict, findings = self._validate(generated, owners, "COMBINED")
                result["generated_validation"] = verdict
                if verdict["status"] == "VALID":
                    result["generated_valid"] = True
                    result.update(status="COMPLETE", final_valid=True)
                    generated_text = final_text = generated.serialize(format="turtle")
                    break
                terminal = self._terminal(findings, rounds, budget)
                if terminal:
                    result["terminal"] = terminal
                    break
                rounds += 1
                result["document_rounds"] = rounds
                recovered = self._recover(findings, rounds, result["recoveries"])
                result["items"] = {i.id: i.status for i in self.items}
                if recovered is not None:
                    result["terminal"] = recovered
                    break
        if result["final_valid"]:
            shape = self._ready_document(final_text)
            result.update(result_status=READY, document_complete=True, artifact_valid=True, review_reasons=[],
                          included_items=sorted(i.id for i in self.items))
        else:
            shape = self._review_document(result)
        result["document_composition"] = self.composition
        with open(os.path.join(self.directory, "generated_shapes.ttl"), "w", encoding="utf-8") as handle:
            handle.write(generated_text if result["final_valid"] else "")
        with open(os.path.join(self.directory, "shapes.ttl"), "w", encoding="utf-8") as handle:
            handle.write(shape)
        self._event("end", valid=result["final_valid"], status=result["status"], result_status=result["result_status"])
        self._persist_trace()
        return result, shape

    # -- the one shapes.ttl ----------------------------------------------------------------------------------

    def _item_block(self, item: BatchItemResult) -> List[str]:
        contributions = (item.result.details or {}).get("contributions") or [] if item.result else []
        return status_block(f"Item {item.id}", item.status, _item_reasons(item),
                            [f"Constraint {c['constraint_id']}: {c['status']}" for c in contributions])

    def _ready_document(self, final_text: str) -> str:
        """Annotate the accepted combined document without changing its RDF."""
        listing = [f"Item {i.id}: READY" for i in sorted(self.items, key=lambda i: i.id)]
        composed = self._composed(sorted(self.items, key=lambda i: i.id), composed_header(READY), final_text)
        if composed is not None:
            return composed
        try:
            blocks, prefixes = [], {}
            for item in sorted(self.items, key=lambda i: i.id):
                graph = parse_turtle(item.result.shape)
                _bind_once(prefixes, graph)
                blocks.append((self._item_block(item), graph))
            text = annotated_turtle(blocks, document_header(READY), prefixes)
            if not _isomorphic_text(text, final_text):
                raise ValueError("not the accepted graph")
            return text
        except Exception:
            return with_header(document_header(READY, listing=listing), final_text)

    def _review_document(self, result: Dict[str, Any]) -> str:
        """Deliver the structurally usable item contributions for review."""
        included, excluded, subjects, prefixes = [], [], set(), {}
        for status in (READY, REVIEW_REQUIRED):
            for item in sorted(self.items, key=lambda i: i.id):
                if item.status != status or item.result is None or not item.result.shape:
                    continue
                graph = parse_turtle(item.result.shape)
                if graph is None:
                    excluded.append(item.id)
                    continue
                mine = {s for s in graph.subjects() if isinstance(s, URIRef)}
                if mine & subjects:
                    excluded.append(item.id)
                    continue
                subjects |= mine
                _bind_once(prefixes, graph)
                included.append((item, graph))
        included.sort(key=lambda pair: pair[0].id)
        reasons = []
        if result.get("terminal") and result["terminal"].get("reason") != "item_not_ready":
            reasons.append({"stage": "COMBINED_DOCUMENT", "code": result["terminal"]["reason"],
                            "detail": result["terminal"].get("detail")})
        ids = {item.id for item, _ in included}
        excluded = [i.id for i in self.items if i.id not in ids]
        missing = [f"item {i.id}" for i in sorted(self.items, key=lambda i: i.id) if i.id not in ids]
        complete = not missing and all(item.result.document_complete for item, _ in included)
        if not included:
            result.update(result_status=FAILED, document_complete=False, artifact_valid=None, review_reasons=reasons,
                          included_items=[], excluded_items=sorted(excluded))
            return ""
        union = Graph()
        for _, graph in included:
            union += graph
        head = document_header(REVIEW_REQUIRED, missing, any(i.status != READY for i in self.items), reasons,
                               label="items")
        text = self._composed([item for item, _ in included], composed_header(REVIEW_REQUIRED, missing, "items"),
                              union.serialize(format="turtle"))
        if text is None:
            text = annotated_turtle([(self._item_block(item), graph) for item, graph in included], head, prefixes)
        result.update(result_status=REVIEW_REQUIRED, document_complete=complete, artifact_valid=not meta_results(union),
                      review_reasons=reasons, included_items=sorted(ids), excluded_items=sorted(excluded))
        return text

    # -- the composition of the one shapes.ttl ----------------------------------------

    def _composed(self, items: List[BatchItemResult], head: List[str], reference: str) -> Optional[str]:
        """The document of ``items`` as the Document Composer organized it, or None, in
        which case it is delivered as before and ``self.composition`` says why. ``reference`` is the graph the
        contributions must be: the accepted combined document, or the review union. The composition is accepted only
        under its deterministic checks, so it is never other triples than the reference, reorganized.

        The batch composes with the composition guidance its items share (its text and the user's original COMPOSITION
        instructions). Items whose guidance organizes the document differently have no single rule, so the document is
        not composed. Each item resolved its own guidance: nothing
        is shared between requests."""
        members, contributions, texts = [], [], []
        for item in items:
            run = self.runs.get(item.id)
            offered = run.system.document_contributions(run.state) if run is not None else None
            if offered is None or offered[0] is None:
                self.composition = composition_record(NOT_APPLIED, reason="no_composition_guidance")
                return None
            text, parts = offered
            texts.append(text)
            for part in parts:
                member = {**part, "constraint_id": f"{item.id}/{part['constraint_id']}"}
                members.append(member)
                contributions.append(Contribution(key=member["constraint_id"], graph=part["graph"], root=part["root"],
                                                  owned=part["owned"], partition=partition(member)))
        if not contributions:
            self.composition = composition_record(NOT_APPLIED, reason="no_contribution")
            return None
        if len(set(texts)) != 1:  # items whose guidance organizes the document differently: not one rule
            self.composition = composition_record(NOT_APPLIED, reason="items_composition_guidance_differ")
            return None
        first = self.runs[items[0].id]
        try:
            union = Graph()
            for contribution in contributions:
                union += contribution.graph
            if not isomorphic(union, Graph().parse(data=reference, format="turtle")):
                raise ValueError("the items' contributions are not the document")
            prefixes: Dict[str, str] = {}
            for item in items:
                graph = parse_turtle(item.result.shape) if item.result is not None else None
                if graph is not None:
                    _bind_once(prefixes, graph)
            composition, composer = first.system.compose_combined(
                contributions, texts[0], self._namespace(), annotated_turtle([([], union)], [], prefixes),
                first.state["request"], f"{self.run_id}-composition", profiles=self.profiles)
        except Exception as exc:
            self.composition = composition_record(FALLBACK,
                                                  reason=f"{getattr(exc, 'code', None) or type(exc).__name__}: {exc}")
            return None
        if composition is None:
            error = composer.get("error") or {}
            self.composition = {**composition_record(FALLBACK, reason=f"{error.get('type')}: {error.get('message')}"),
                                "composer": composer}
            return None
        try:
            text = annotated_turtle(composed_blocks(composition, members), head, prefixes)
            if not isomorphic(Graph().parse(data=text, format="turtle"), composition.graph):
                raise ValueError("the composed document is not the composed graph")
        except Exception as exc:
            self.composition = {**composition_record(FALLBACK, reason=f"{type(exc).__name__}: {exc}"),
                                "composer": composer}
            return None
        self.composition = {**composition_record(COMPOSED, composition), "composer": composer}
        return text

    # -- integration: an RDF union of the items' documents, grouped by exact target ------------------------------

    def _integrate(self):
        generated = Graph(bind_namespaces="none")
        owners: Dict[str, Tuple[str, str]] = {}
        for item in sorted(self.items, key=lambda i: i.id):  # the order of the JSONL never matters
            run = self.runs[item.id]
            graph = Graph(bind_namespaces="none").parse(data=item.result.shape, format="turtle")
            for prefix, namespace in graph.namespaces():
                if prefix not in {p for p, _ in generated.namespaces()}:
                    generated.bind(prefix, namespace)
            for cid, root in sorted(run.system.document_roots(run.state).items()):
                if root in owners:
                    raise RuntimeError(f"two items generated the root {root}: {owners[root]} and {(item.id, cid)}")
                owners[root] = (item.id, cid)
            generated += graph
        groups: Dict[Any, List[str]] = {}
        for root in sorted(owners):
            groups.setdefault(target_selectors(generated, URIRef(root)), []).append(root)
        integration = {"targets": [{
            "target": render_selectors(selectors),
            "roots": [{"root": r, "item": owners[r][0], "constraint": owners[r][1],
                       "paths": sorted(render_path(p) for p in property_groups(generated, URIRef(r)))} for r in roots]}
            for selectors, roots in sorted(groups.items(), key=lambda kv: render_selectors(kv[0]))]}
        self._event("integration", **integration)
        return generated, owners, integration

    # -- validation and ownership ------------------------------------------------------------------------------

    def _validate(self, graph: Graph, owners, scope: str):
        """Validate the combined graph with internal invariants and profiles; attribute each violation to its owner."""
        def validation(data: Graph) -> List[dict]:
            return meta_results(data) + run_profiles(data, self.profiles)

        results = validation(graph)
        keyed = {(item, cid): root for root, (item, cid) in owners.items()}
        owned, found = classify_combined(graph, keyed, results)
        findings = {"owned": {}, "terminal": sorted({kind for _, kind, _ in found if kind != TEXT2SHACL_MATERIAL}),
                    "graph": graph, "scope": scope}
        for (item, cid), violations in owned.items():
            findings["owned"].setdefault(item, {})[cid] = violations
        violations = sorted(({**public(r), "classification": kind,
                              "owner": {"item": key[0], "constraint": key[1]} if key else None}
                             for r, kind, key in found),
                            key=lambda v: (v["classification"], json.dumps(v["owner"], sort_keys=True),
                                           v["focus_node"] or "", v["component"] or ""))
        verdict = {"scope": scope, "status": "INVALID" if violations else "VALID", "violations": violations}
        self._event("validation", **verdict)
        return verdict, findings

    def _terminal(self, findings, rounds: int, budget: int) -> Optional[Dict[str, Any]]:
        if findings["terminal"]:
            return {"reason": findings["terminal"][0].lower(), "classifications": findings["terminal"],
                    "detail": "a violation no single item's constraint owns, or that its shapes alone do not explain"}
        if rounds >= budget:
            return {"reason": "document_rounds_exhausted", "detail": f"{rounds} document recovery round(s)"}
        if not findings["owned"]:
            return {"reason": "invalid", "detail": "the document is invalid and no constraint owns why"}
        return None

    def _recover(self, findings, round_: int, log: List[dict]) -> Optional[Dict[str, Any]]:
        """Each owning item's constraints recovered from their own remaining budget,
        that item's generation resumed (no other item is touched); None when every
        one recovered a valid document, else why the combined run ends."""
        for item_id in sorted(findings["owned"]):
            outcome = next(i for i in self.items if i.id == item_id)
            run = self.runs[item_id]
            by_cid = findings["owned"][item_id]
            trace = run.trace
            if getattr(trace, "enabled", False):
                trace = replace(trace, run_directory=os.path.join(outcome.directory, "trace", f"recovery-{round_}"))
            # The round's own segment: its trace directory label, so (run_id, segment, sequence) never
            # repeats across rounds of the same item run.
            resumed = run.system.recover_document(run.state, by_cid, findings["graph"], findings["scope"],
                                                  trace_config=trace, segment=f"recovery-{round_}")
            entry = {"round": round_, "item": item_id, "constraints": sorted(by_cid), "scope": findings["scope"],
                     "outcome": "NOT_RECOVERABLE" if resumed is None else ("VALID" if resumed[0].valid else "INVALID")}
            log.append(entry)
            self._event("recovery", **entry)
            if resumed is None:  # no remaining budget, or nothing repairable: never another item's budget instead
                return {"reason": "not_recoverable", "items": [item_id], "constraints": sorted(by_cid),
                        "detail": "the owning constraint(s) cannot be recovered again (no recovery budget left, or "
                                  "nothing repairable); no other constraint is recovered in their place"}
            outcome.result, state = resumed
            self.runs[item_id] = _ItemRun(run.system, state, run.trace)
            outcome.status = outcome.result.status
            _write_item(outcome.directory, self.config, self.run_id, outcome)
            if not outcome.valid:
                return {"reason": "item_failed", "items": [item_id]}
        return None

    # -- the one merge ---------------------------------------------------------------------------------------


    def _namespace(self) -> str:
        for item in sorted(self.items, key=lambda i: i.id):
            run = self.runs[item.id]
            namespace = run.system.shape_namespace(run.state)
            if namespace:
                return namespace
        return self.config.generation.shape_namespace or DEFAULT_SHAPE_NAMESPACE

    # -- the combined trace ------------------------------------------------------------------------------------

    def _event(self, record: str, **fields) -> None:
        self.events.append({"record": record, "seq": len(self.events) + 1, "run_id": self.run_id, **fields})

    def _persist_trace(self) -> None:
        if self.config.tracing.mode == "OFF":
            return
        trace_dir = os.path.join(self.directory, "trace")
        os.makedirs(trace_dir, exist_ok=True)
        with open(os.path.join(trace_dir, "events.jsonl"), "w", encoding="utf-8") as handle:
            for event in self.events:
                handle.write(json.dumps(event, ensure_ascii=False, sort_keys=False, default=str) + "\n")
