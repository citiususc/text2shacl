"""Reproducible run execution and persistence."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Dict, Mapping, Optional

from text2shacl import __version__
from text2shacl.runtime.human_interaction import SUSPENDED, InteractionRefused, RunSuspended
from text2shacl.workflows import GenerationResult, InvalidRequest, UnknownSystemError, create_system
from text2shacl.runtime.tracing import TraceConfig
from text2shacl.runtime.persistence import records as persistence
from text2shacl.runtime.persistence.state_store import create_run, continuity_directory, paths_for_state
from text2shacl.runtime.persistence.publication import external_run, withdraw_question
from text2shacl.runtime.tracing.serialization import iso_timestamp, json_safe, utc_now, write_json_atomic
from text2shacl.runtime.run_control import RunInterrupted
from text2shacl.runtime.run_state import (_decode, _digest, _encode, checkpoint_sequence, record_interruption,
                                          restore_suspended_state, suspended_state_record)
from text2shacl.config import RunConfig, RunConfigError, build_generation_request, input_files, resolved_config

EXIT_VALID, EXIT_INVALID, EXIT_CONFIGURATION, EXIT_SUSPENDED, EXIT_INTERRUPTED = 0, 1, 2, 3, 4
INTERACTION_REQUEST_FILE = "interaction_request.json"


@dataclass(frozen=True)
class RunOutcome:
    """A run that ended (``result``); that suspended — no result, ``interaction`` says what it asks a person and
    ``state`` is its state, in this process only; or that was interrupted at a safe point — no result,
    ``interruption`` ({reason, entry_node}; reason ``cancel`` is terminal and has no entry node to resume)."""

    run_id: str
    run_directory: str
    valid: bool
    result: Optional[GenerationResult]
    interaction: Optional[Dict[str, Any]] = None
    state: Any = None
    interruption: Optional[Dict[str, Any]] = None

    @property
    def suspended(self) -> bool:
        """Waiting for a person (an interaction to answer)."""
        return self.result is None and self.interruption is None

    @property
    def interrupted(self) -> bool:
        """Paused, stopped by the budget or cancelled at a safe point."""
        return self.interruption is not None

    @property
    def system_error(self) -> Optional[Dict[str, Any]]:
        """Why the run stopped as a whole, if it did (the run directory says more)."""
        return (self.result.details or {}).get("system_error") if self.result is not None else None

    @property
    def status(self) -> Optional[str]:
        """READY, REVIEW_REQUIRED or FAILED (``GenerationResult.status``); None while suspended: no verdict yet."""
        return self.result.status if self.result is not None else None

    @property
    def document_complete(self) -> bool:
        return bool(self.result.document_complete) if self.result is not None else False

    @property
    def constraints(self) -> list:
        """Each top-level constraint's contribution (status, included, review reasons)."""
        return list((self.result.details or {}).get("contributions") or []) if self.result is not None else []

    @property
    def exit_code(self) -> int:
        """0 READY (valid), 1 executed but REVIEW_REQUIRED or FAILED, 3 suspended, 4 interrupted (paused, budget,
        cancelled). A configuration or preflight failure never gets here: ``execute_run``
        raises RunConfigError (exit 2) before the run directory exists."""
        if self.interrupted:
            return EXIT_INTERRUPTED
        if self.suspended:
            return EXIT_SUSPENDED
        return EXIT_VALID if self.valid else EXIT_INVALID


def new_run_id() -> str:
    """A sortable, unique run id: UTC time and 8 random hex digits."""
    return f"{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{uuid.uuid4().hex[:8]}"


def run_directory(config: RunConfig, run_id: str, cwd: Optional[str] = None) -> str:
    return config.output.output_dir or os.path.join(cwd or os.getcwd(), "runs", run_id)


def preflight_models(config: RunConfig) -> None:
    """Every configured model usable here, before the run: credentials present,
    a local model downloaded (never downloaded now). Raises RunConfigError."""
    from text2shacl.inference.models import ModelUnavailable, check_model_available

    checked = set()
    for role, settings in config.agent_models.items():
        key = (settings.backend, settings.model)
        if key in checked:
            continue
        checked.add(key)
        try:
            check_model_available(settings.backend, settings.model)
        except ModelUnavailable as exc:
            raise RunConfigError(f"inference.agents.{role}", str(exc))


def _trace_config(config: RunConfig, directory: str) -> TraceConfig:
    if config.tracing.mode == "OFF":
        return TraceConfig()
    return TraceConfig(level=config.tracing.mode, output_dir=directory, run_directory=os.path.join(directory, "trace"),
                       capture_model_io=config.tracing.capture_model_io, layout="run")


def write_json(path: str, value: Any) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(json_safe(value), handle, ensure_ascii=False, indent=2, sort_keys=False)
        handle.write("\n")


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _request_record(config: RunConfig, request, ontology=None) -> Dict[str, Any]:
    """The semantic request; the ontology by reference (filename, format, hash), never its content.
    ``ontology``: the effective ontology document (a batch item's), else the configuration's."""
    ontology = ontology or config.input.ontology
    return {
        "constraint": request.constraint,
        "ontology": {"source": ontology.source, "path": ontology.path, "filename": request.ontology_filename,
                     "format": request.ontology_format,
                     "sha256": hashlib.sha256(request.ontology.encode("utf-8")).hexdigest()},
        "domain_context": request.domain_context,
        "shacl_generation_guidance": request.shacl_generation_guidance,
        "supplementary_values": [asdict(v) for v in request.supplementary_values],
        "shape_namespace": request.shape_namespace, "shape_prefix": request.shape_prefix,
        "prefixes": dict(request.prefixes),
        "target": asdict(request.target) if request.target else None,
    }


def claim_run_directory(config: RunConfig, cwd: Optional[str] = None):
    """(run_id, directory): the run's directory, which must not exist yet or be
    empty. Raises RunConfigError (nothing written)."""
    run_id = config.output.run_id or new_run_id()
    directory = run_directory(config, run_id, cwd)
    if os.path.exists(directory) and (not os.path.isdir(directory) or os.listdir(directory)):
        raise RunConfigError("output.output_dir" if config.output.output_dir else "output.run_id",
                             f"the run directory {directory} already exists and is not empty")
    return run_id, directory


def write_generation_files(directory: str, config: RunConfig, result: GenerationResult,
                           extra: Optional[Dict[str, Any]] = None,
                           request: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Write the run's records (``runtime.persistence.records``: request, shapes.ttl, the phase records at
    standard/full, result.json last) at the level the configuration's tracing selects; return the details.
    ``request``: the request record, None when the caller already wrote request.json."""
    valid = bool(result.valid)
    shape = result.shape or ""
    details = dict(result.details or {})
    private = paths_for_state(directory) is not None
    if private:
        write_json(os.path.join(directory, 'canonical_details.json'), details)
    persistence.write_case_records(directory, level='full' if private else persistence.level_for(config.tracing), request=request,
                                   shape=shape if shape or result.status != "FAILED" else None, details=details,
                                   result={
        **(extra or {}),
        "run_id": (extra or {}).get("run_id"), "system": config.system.name,
        # The human-in-the-loop verdict: READY (all automatic checks applicable passed, no unresolved issue
        # detected — not a guarantee of correctness), REVIEW_REQUIRED (usable SHACL, issues to review) or FAILED.
        "status": result.status, "valid": valid, "review_required": bool(result.review_required),
        "artifact_valid": result.artifact_valid, "document_complete": bool(result.document_complete),
        "review_reasons": list(result.review_reasons),
        "constraints": list(details.get("contributions") or []),
        "shape_sha256": hashlib.sha256(shape.encode("utf-8")).hexdigest(),
        # What the final document is made of, and each part's verdict.
        "validation_profiles": details.get("validation_profiles") or [],
        "generated_valid": valid,
        "final_valid": valid})
    return details


def write_manifest(directory: str, run_id: str, config: RunConfig, valid: bool, started_at, finished_at,
                   extra: Optional[Dict[str, Any]] = None) -> None:
    """manifest.json: the SHA-256 and size of every file under ``directory`` and of every input."""
    outputs = []
    for root, _, files in os.walk(directory):
        for name in sorted(files):
            path = os.path.join(root, name)
            relative = os.path.relpath(path, directory)
            if relative != "manifest.json":
                outputs.append({"path": relative, "sha256": _sha256_file(path), "bytes": os.path.getsize(path)})
    config_file = ([{"role": "run_config", "path": config.config_path, "sha256": _sha256_file(config.config_path)}]
                   if config.config_path and os.path.isfile(config.config_path) else [])
    write_json(os.path.join(directory, "manifest.json"), {
        "manifest_version": 1, "run_id": run_id, "text2shacl_version": __version__, "config_version": 1,
        "system": config.system.name, **(extra or {}),
        "status": (extra or {}).get("execution_phase", "").lower() if (extra or {}).get("execution_phase") in (
            SUSPENDED, "INTERRUPTED", "CANCELLED") else "valid" if valid else "invalid",
        "started_at": iso_timestamp(started_at), "finished_at": iso_timestamp(finished_at),
        "python": platform.python_version(),
        "inputs": config_file + input_files(config),
        "outputs": sorted(outputs, key=lambda item: item["path"])})


def _suspended_outcome(config: RunConfig, request, run_id: str, directory: str, suspended: RunSuspended,
                       started_at, *, system) -> RunOutcome:
    """A suspended run's directory: what it asks a person, its configuration and request, a manifest. No result.json and
    no shapes.ttl, since no verdict and no document exist. State is also persisted for restart."""
    write_json_atomic(os.path.join(directory, "suspended_state.json"), suspended_state_record(suspended.state, system=system))
    write_json(os.path.join(directory, "run_config.json"), _encode(config))
    write_json(os.path.join(directory, INTERACTION_REQUEST_FILE), suspended.request)
    write_json(os.path.join(directory, "resolved_config.json"),
               {**resolved_config(config), "run_id": run_id, "run_directory": directory})
    write_json(os.path.join(directory, "request.json"), _request_record(config, request))
    write_manifest(directory, run_id, config, False, started_at, utc_now(), {"execution_phase": SUSPENDED})
    return RunOutcome(run_id=run_id, run_directory=directory, valid=False, result=None,
                      interaction=suspended.request, state=suspended.state)


def _interrupted_outcome(config: RunConfig, request, run_id: str, directory: str, interrupted: RunInterrupted,
                         started_at, *, system) -> RunOutcome:
    """A run stopped at a safe point. Pause or budget: its checkpoint (``suspended_state.json`` with its
    ``interruption``), configuration, request and a manifest — resumable with ``resume_run`` (no answer). Cancel:
    terminal, no checkpoint (``interruption.json`` says so). Never result.json or shapes.ttl: no verdict, no document."""
    checkpoint = interrupted.checkpoint or {}
    cancelled = interrupted.reason == "cancel"
    interruption = {"reason": interrupted.reason, "entry_node": None if cancelled else checkpoint.get("entry_node")}
    if not cancelled:
        write_json_atomic(os.path.join(directory, "suspended_state.json"), suspended_state_record(
            checkpoint["state"], system=system, interruption=interruption, sequence=checkpoint_sequence(directory)))
    write_json(os.path.join(directory, "interruption.json"), {
        **interruption, "detail": interrupted.detail, "at": iso_timestamp(utc_now()),
        "budget_usage": json_safe(getattr(interrupted, "budget_usage", None))})
    write_json(os.path.join(directory, "run_config.json"), _encode(config))
    write_json(os.path.join(directory, "resolved_config.json"),
               {**resolved_config(config), "run_id": run_id, "run_directory": directory})
    write_json(os.path.join(directory, "request.json"), _request_record(config, request))
    write_manifest(directory, run_id, config, False, started_at, utc_now(),
                   {"execution_phase": "CANCELLED" if cancelled else "INTERRUPTED"})
    return RunOutcome(run_id=run_id, run_directory=directory, valid=False, result=None, interruption=interruption,
                      state=None if cancelled else checkpoint.get("state"))


def _resources(resources) -> dict:
    """The keyword that hands an execution's resources to the system builder; empty without them (the builder is then
    called exactly as before)."""
    if resources is None:
        return {}
    from text2shacl.runtime.execution import ExecutionResources
    if not isinstance(resources, ExecutionResources):
        raise TypeError("resources must be a text2shacl.runtime.execution.ExecutionResources")
    return {"resources": resources}


@external_run
def execute_run(config: RunConfig, *, models: Optional[Mapping[str, Any]] = None,
                cwd: Optional[str] = None, control=None, resources=None) -> RunOutcome:
    """Run ``config`` and write its run directory. Raises RunConfigError
    (nothing written, no model called) for an unusable configuration.
    ``models`` injects chat models (tests): the model preflight is then skipped.
    A batch configuration (``input.batch``) runs as a batch (``text2shacl.runtime.batch_runs``). ``control``
    (``text2shacl.runtime.run_control.RunControl``) pauses or cancels the run at its safe points (a batch: inside each
    item and before each item). ``resources``
    (``text2shacl.runtime.execution.ExecutionResources``): the execution's limiter, Linker embedder and
    ontology store; None resolves them as before."""
    if config.input.batch:
        from text2shacl.runtime.batch_runs import execute_batch

        return execute_batch(config, models=models, cwd=cwd, control=control, resources=resources)
    run_id, directory = claim_run_directory(config, cwd)
    try:
        system = create_system(config.system.name, config, models=models, run_id_factory=lambda: run_id,
                               trace_config=_trace_config(config, directory), **_resources(resources))
    except UnknownSystemError as exc:
        raise RunConfigError("system.name", str(exc))
    request = build_generation_request(config)
    try:  # the inputs against each other (ontology, target, property, naming): still before any output
        system.preflight(request)
    except InvalidRequest as exc:
        raise RunConfigError(exc.field, exc.detail)
    if models is None:  # then every configured model can run here (credentials, a local snapshot)
        preflight_models(config)

    paths = create_run(directory, run_id)
    directory = str(paths.state_dir)
    system.trace_config = _trace_config(config, directory)
    os.makedirs(directory, exist_ok=True)
    write_json(os.path.join(directory, "run_config.json"), _encode(config))
    started_at = utc_now()
    try:
        result = system.generate(request, **({"control": control} if control is not None else {}))
    except RunSuspended as suspended:
        return _suspended_outcome(config, request, run_id, directory, suspended, started_at, system=system)
    except RunInterrupted as interrupted:
        return _interrupted_outcome(config, request, run_id, directory, interrupted, started_at, system=system)
    valid = bool(result.valid)
    finished_at = utc_now()

    details = write_generation_files(directory, config, result, {"run_id": run_id},
                                     request=_request_record(config, request))
    write_json(os.path.join(directory, "resolved_config.json"),
               {**resolved_config(config, derived=details.get("derived")), "run_id": run_id,
                "run_directory": directory, "warnings": list(details.get("configuration_warnings") or [])})
    write_manifest(directory, run_id, config, valid, started_at, finished_at, {"result_status": result.status})
    return RunOutcome(run_id=run_id, run_directory=directory, valid=valid, result=result)


def _archive_checkpoint(directory, read) -> None:
    """Move a consumed state (an interruption's checkpoint, or the suspension an interrupted resume consumed) to the
    next ``<name>.interrupted-<n>``: exclusive creation never overwrites an earlier one."""
    n = 1
    while any(os.path.exists(os.path.join(directory, f"{name}.interrupted-{n}"))
              for name in ("interruption.json", "suspended_state.json", INTERACTION_REQUEST_FILE)):
        n += 1
    for name in ("interruption.json", "suspended_state.json", INTERACTION_REQUEST_FILE):
        if os.path.exists(os.path.join(directory, name)):
            with open(os.path.join(directory, f"{name}.interrupted-{n}"), "x", encoding="utf-8") as handle:
                json.dump(read(name), handle, ensure_ascii=False, indent=2)
            os.remove(os.path.join(directory, name))


def _resume_inputs(read):
    """What a resume reads besides the state: the run's configuration, its id and when it started. Read before the
    state is consumed, so that a stop whose publication did not complete (the process died while writing it) is
    refused with its state intact."""
    config = _decode(read("run_config.json"))
    run_id = read("resolved_config.json")["run_id"]
    started_at = datetime.fromisoformat(read("manifest.json")["started_at"].replace("Z", "+00:00"))
    return config, run_id, started_at


def checkpoint_resumable(run_directory) -> bool:
    """Whether ``resume_run`` would accept the single run's persisted state: present, with a valid digest, not
    consumed, and every input a resume reads (``_resume_inputs``) published. A service recovering after a crash
    advertises a stop only then — never one the runtime refuses."""
    try:
        directory = continuity_directory(run_directory)
    except (OSError, ValueError):
        return False

    def read(name):
        with open(os.path.join(directory, name), encoding="utf-8") as handle:
            return json.load(handle)
    try:
        record = read("suspended_state.json")
        token = record.get("sha256")
        if not isinstance(token, str) or _digest(record["body"]) != token \
                or os.path.exists(os.path.join(directory, f"consumed-{token}.json")):
            return False
        _resume_inputs(read)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
    return True


@external_run(resume=True)
def resume_run(run_directory, response=None, *, models=None, control=None, resources=None) -> RunOutcome:
    """Resume a persisted single run: a suspension with a person's ``response``, or an interruption (pause, budget)
    with none — never an answer to an interruption, nor an interruption resumed without its checkpoint. An exclusive
    marker consumes each state before work starts, including when work fails or the process stops."""
    directory = os.path.abspath(os.fspath(run_directory))

    def read(name):
        with open(os.path.join(directory, name), encoding="utf-8") as handle:
            return json.load(handle)

    if not os.path.exists(os.path.join(directory, "suspended_state.json")) \
            and os.path.exists(os.path.join(directory, "interruption.json")) \
            and read("interruption.json").get("reason") == "cancel":
        raise InteractionRefused("run_cancelled", "state", "a cancelled run is terminal: it has no state to resume")
    if not os.path.exists(os.path.join(directory, "suspended_state.json")):
        raise InteractionRefused("no_pending_interaction", "state", "the run has no state to resume (ended, or "
                                                                    "its state already consumed)")
    record = read("suspended_state.json")
    # The marker belongs to the state, rather than the response or the process.
    token = record.get("sha256")
    if not isinstance(token, str) or len(token) != 64 or any(c not in "0123456789abcdef" for c in token):
        raise InteractionRefused("state_integrity", "state", "invalid state digest")
    marker = os.path.join(directory, f"consumed-{token}.json")
    if os.path.exists(marker):
        raise InteractionRefused("interaction_consumed", "state", "this persisted state has already been consumed")
    config, run_id, started_at = _resume_inputs(read)
    system = create_system(config.system.name, config, models=models, run_id_factory=lambda: run_id,
                           trace_config=_trace_config(config, directory), **_resources(resources))
    state = restore_suspended_state(record, system=system)
    interruption = record_interruption(record)
    if interruption is not None:
        if response is not None:
            raise InteractionRefused("no_pending_interaction", "response", "an interrupted run is resumed without an answer")
    elif response is None:
        raise InteractionRefused("no_pending_interaction", "response", "a suspended run is resumed with a person's answer")
    else:
        # Validate the answer before consuming the disk state. This is the same
        # read-only admission check resume_with_interaction itself uses.
        system._accepted(state, response)
    if models is None:
        preflight_models(config)
    try:
        with open(marker, "x", encoding="utf-8") as handle:
            json.dump({"state_sha256": token, **({"interruption": interruption} if interruption is not None else {
                "interaction_id": state["pending_interaction"]["request"]["interaction_id"]})}, handle)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise InteractionRefused("interaction_consumed", "state", "this persisted state has already been consumed") from exc
    withdraw_question(directory)  # consumed: its question is no longer public, even if this process stops here
    extra_control = {"control": control} if control is not None else {}
    try:
        if interruption is not None:
            result, final = system.resume_interrupted({"entry_node": interruption["entry_node"], "state": state},
                                                      **extra_control)
        else:
            result, final = system.resume_with_interaction(state, response, **extra_control)
    except RunInterrupted as interrupted:
        _archive_checkpoint(directory, read)
        return _interrupted_outcome(config, state["request"], run_id, directory, interrupted, started_at,
                                    system=system)
    if interruption is not None:
        _archive_checkpoint(directory, read)
        if result is None:  # the resumed run suspended on a person: its first interaction of this resume
            return _suspended_outcome(config, final["request"], run_id, directory, RunSuspended(final),
                                      started_at, system=system)
    if result is None:
        index = len(final.get("interaction_history") or [])
        for name in (INTERACTION_REQUEST_FILE, "suspended_state.json"):
            # Exclusive archive creation never overwrites an earlier checkpoint.
            with open(os.path.join(directory, f"{name}.{index}"), "x", encoding="utf-8") as handle:
                json.dump(read(name), handle, ensure_ascii=False, indent=2)
        return _suspended_outcome(config, final["request"], run_id, directory, RunSuspended(final),
                                  started_at, system=system)
    details = write_generation_files(directory, config, result, {"run_id": run_id})
    write_json(os.path.join(directory, "resolved_config.json"),
               {**resolved_config(config, derived=details.get("derived")), "run_id": run_id,
                "run_directory": directory, "warnings": list(details.get("configuration_warnings") or [])})
    write_manifest(directory, run_id, config, bool(result.valid), started_at, utc_now(),
                   {"result_status": result.status})
    return RunOutcome(run_id=run_id, run_directory=directory, valid=bool(result.valid), result=result)
