"""Building a run's trace in memory, and writing it when the run ends.

A ``TraceRecorder`` belongs to one run. The system tells it each step as it
happens (``add_step``); SUMMARY keeps what ran, where, on which constraints,
how it ended and how long it took; FULL also asks the step's ``capture``
callable for its logical input, output and decision. Model calls made by the
agents reach it through ``RecordingModel``, a pass-through proxy: they are the
step's attempts (an agent's internal retry is an attempt, never a step).

Nothing is written before the run ends (``persist``); a failure to write is
logged and reported, never raised into the run.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from text2shacl.inference import chat_template
from text2shacl.inference.calls import provenance as call_provenance
from text2shacl.runtime.log import logger, scrub_exception
from text2shacl.runtime.tracing.graph import graph_sha256
from text2shacl.runtime.tracing.schema import (
    GRAPH_SCHEMA_VERSION,
    TRACE_SCHEMA_VERSION,
    ExecutionKind,
    GraphDescription,
    NodeSpec,
    TraceConfig,
)
from text2shacl.runtime.tracing.serialization import (
    filename_timestamp,
    iso_timestamp,
    json_safe,
    sha256_text,
    slug,
    utc_now,
    write_bytes_atomic,
    write_json_atomic,
)

_NO_MODEL_KINDS = (ExecutionKind.CONTEXT_EXPANSION, ExecutionKind.DETERMINISTIC_REEVALUATION, ExecutionKind.SYSTEM)


class RecordingModel:
    """A chat model as the agents see it, with every ``invoke`` reported to the
    recorder. It returns exactly what the model returns and raises exactly what
    it raises; it adds no call. ``model_name`` is the wrapped model's
    identity, so an agent recording its model sees the same name as before."""

    def __init__(self, model, recorder: "TraceRecorder", role: str):
        self._model, self._recorder, self._role = model, recorder, role

    @property
    def model_name(self) -> str:
        for attribute in ("model_name", "model"):
            value = getattr(self._model, attribute, None)
            if isinstance(value, str) and value:
                return value
        return type(self._model).__name__

    def invoke(self, messages, *args, **kwargs):
        started = time.perf_counter()
        # The run's own record of this attempt (the budgeted model, outside, made it), read when the step is
        # recorded — by then its reader has settled it. None for a model outside a run.
        record = call_provenance.current_record()
        # Passed only when there is one: a recorder without attempt-lifecycle support keeps working.
        extra = {"record": record} if record is not None else {}
        try:
            reply = self._model.invoke(messages, *args, **kwargs)
        except Exception as exc:
            safe = scrub_exception(exc)  # recorded without any credential, whatever model raised it
            if safe is not exc and getattr(exc, "chat_template_profile", None) is not None:
                chat_template.attach_record(safe, exc.chat_template_profile)
            self._recorder.model_call(self._role, self.model_name, messages, None, safe,
                                      (time.perf_counter() - started) * 1000, **extra)
            if safe is not exc:
                raise safe from None
            raise
        self._recorder.model_call(self._role, self.model_name, messages, reply, None,
                                  (time.perf_counter() - started) * 1000, **extra)
        return reply

    def record_context_call(self, record: Mapping[str, Any]) -> None:
        """An Ontology Context call this model's agent made: it reaches the trace with the step it belongs to."""
        self._recorder.context_call(record)

    def __getattr__(self, name):
        return getattr(self._model, name)


def _message(message) -> dict:
    if isinstance(message, Mapping) and "role" in message:  # a role/content message (the Ontology Linker's models)
        return {"type": str(message["role"]), "content": json_safe(message.get("content"))}
    return {"type": getattr(message, "type", type(message).__name__), "content": json_safe(getattr(message, "content",
                                                                                                      str(message)))}


class TraceRecorder:
    """One run's trace. ``node_specs`` maps technical nodes to agent and action;
    ``graph`` is the system's GraphDescription (its agents carry their types)."""

    def __init__(self, config: TraceConfig, *, system_id: str, graph: GraphDescription,
                 node_specs: Mapping[str, NodeSpec], run_id: str, configuration: Mapping[str, Any],
                 run_input: Mapping[str, Any], counting_models: bool = False, started_at=None,
                 input_files: Optional[Mapping[str, bytes]] = None, observer: Optional[Callable[[dict], None]] = None,
                 segment: str = "initial"):
        self.config, self.system_id, self.graph, self.node_specs = config, system_id, graph, node_specs
        self.graph_sha256 = graph_sha256(graph)
        self.run_id, self.configuration = run_id, json_safe(dict(configuration))
        self.run_input = json_safe(dict(run_input))
        self.counting_models = counting_models
        self.started_at = started_at or utc_now()
        self.finished_at = None
        self.status, self.system_error = "running", None
        self.steps: List[dict] = []
        self._agent_types = {agent["agent_id"]: agent["agent_type"] for agent in graph["agents"]}
        self._calls: List[dict] = []
        self._observations: List[dict] = []
        self._context_calls: List[dict] = []
        # The run's budget history, each event with the step it happened in (None: no step followed it).
        self._budget_events: List[dict] = []
        # What the run asked a person, each event with the step it followed. Only observed: never read back.
        self._interaction_events: List[dict] = []
        self._files: Dict[str, bytes] = dict(input_files or {})
        self._artifact_index: List[dict] = []
        self._model_io_index: List[dict] = []
        # The run layout's model_io.jsonl, one record per model call.
        self._model_io_lines: List[dict] = []
        self._last_by_constraint: Dict[str, str] = {}
        self._last_global: Optional[str] = None
        self.path: Optional[str] = None
        self.persistence_error: Optional[str] = None
        # An execution-owned observer of the canonical records as they are made (live progress).
        # It only observes: never persisted, never read back; its failure detaches it and never touches the run.
        self._observer, self.segment, self._published = observer, segment, 0
        self.observer_error: Optional[str] = None

    # -- recording --------------------------------------------------------------------------------------

    def wrap_model(self, model, role: str):
        return RecordingModel(model, self, role) if model is not None else None

    def model_call(self, role, model_name, messages, reply, error, duration_ms, record=None):
        call = {"role": role, "model": model_name, "status": "error" if error else "reply",
                "duration_ms": round(duration_ms, 3)}
        if record is not None:
            call["_record"] = record
        if error is not None:
            call["error"] = {"type": type(error).__name__, "message": str(error)}
        usage = getattr(reply, "usage_metadata", None) if reply is not None else None
        if usage:
            call["usage"] = json_safe(dict(usage))
        # The request's chat template profile (text2shacl.inference.chat_template), from the reply or the error: its
        # summary with the call; the submitted messages, only when they differ from ``messages`` and model I/O is kept.
        metadata = dict(getattr(reply, "response_metadata", None) or {}) if reply is not None else {}
        profile = metadata.pop("chat_template_profile", None) if reply is not None else \
            getattr(error, "chat_template_profile", None)
        if isinstance(profile, Mapping):
            call["chat_template_profile"] = json_safe(chat_template.summary(profile))
        if getattr(self.config, "layout", None) == "run":
            from text2shacl.runtime.persistence.projection import safe_call_metadata
            observation = safe_call_metadata({**call, "call_seq": (record or {}).get("seq")},
                {"usage_metadata": usage, "response_metadata": metadata})
            if error is not None:
                observation["error"] = {"type": type(error).__name__}
            observation.update(run_id=self.run_id, segment=self.segment)
            self._observations.append(observation)
            call.update({k: v for k, v in observation.items() if k in ('provider', 'usage', 'chat_template_profile')})
        if self.config.model_io:
            call["_io"] = {"messages": [_message(m) for m in messages],
                           "response": None if reply is None else {
                               "content": json_safe(getattr(reply, "content", str(reply))),
                               "response_metadata": json_safe(metadata),
                               "usage_metadata": json_safe(usage or None)}}
            if isinstance(profile, Mapping) and profile.get("submitted_messages") is not None:
                call["_io"]["submitted_messages"] = json_safe(profile["submitted_messages"])
        self._calls.append(call)

    def context_call(self, record: Mapping[str, Any]) -> None:
        self._context_calls.append(json_safe(dict(record)))

    def budget_event(self, event: Mapping[str, Any]) -> None:
        """A charge to the run's budget, or one it refused. History only: the budget's state is not read from here."""
        self._budget_events.append({"step_id": None, **json_safe(dict(event))})

    def interaction_event(self, event: Mapping[str, Any]) -> None:
        """An event of a human interaction (``text2shacl.runtime.human_interaction.interaction_trace_event``)."""
        self._interaction_events.append({"step_id": self.steps[-1]["step_id"] if self.steps else None,
                                         **json_safe(dict(event))})
        self._publish("interaction", self._interaction_events[-1])

    def _publish(self, kind: str, record: Mapping[str, Any]) -> None:
        """Hand the observer (if any) a detached JSON copy of a canonical record just made: {run_id, segment (this
        trace's part of the run: ``initial``, or the resumption's trace directory name), sequence (1, 2, ... within
        the segment, steps and interactions together), kind (``step`` | ``interaction``), record}. An ``Exception``
        from the observer detaches it for the rest of the run (logged once, kept in ``observer_error``)."""
        if self._observer is None:
            return
        self._published += 1
        payload = {"run_id": self.run_id, "segment": self.segment, "sequence": self._published, "kind": kind,
                   "record": json.loads(json.dumps(record, ensure_ascii=False, default=str))}
        try:
            self._observer(payload)
        except Exception as exc:  # noqa: BLE001 - an observer never breaks, stops or changes a run
            self.observer_error = f"{type(exc).__name__}: {exc}"
            self._observer = None
            logger.warn(f"[trace] run {self.run_id}: the execution's trace observer failed and is detached: "
                        f"{self.observer_error}")

    def add_step(self, technical_node: str, *, outcome: str, constraint_ids: Iterable[str] = (),
                 round_: Optional[int] = None, stage: Optional[str] = None, error_type: Optional[str] = None,
                 error_message: Optional[str] = None, error_scope: Optional[str] = None,
                 duration_ms: Optional[float] = None, capture: Optional[Callable[[], dict]] = None,
                 local: Optional[bool] = None, variant: Optional[str] = None,
                 recovery: Optional[dict] = None, provenance: Optional[dict] = None) -> str:
        """Record one step; FULL calls ``capture`` for input, output, decision,
        references and artifacts. ``variant``: the action, among the node's
        declared variants, this step performed instead of the node's default.
        ``recovery``: the recovery attempt the step is, if any. ``provenance``: the decision provenance of the
        workflow event this step records (``execution_trace``), kept on the step at every level. Returns its
        step_id."""
        spec = self.node_specs.get(technical_node) or NodeSpec(None, technical_node.upper(), ExecutionKind.SYSTEM,
                                                              visual=False)
        if variant is not None:
            kinds = dict(spec.variants)
            if variant not in kinds:
                raise ValueError(f"{technical_node} declares no variant {variant!r}")
            spec = NodeSpec(spec.agent_id, variant, kinds[variant], spec.visual)
        seq = len(self.steps) + 1
        step_id = f"S{seq:06d}"
        constraint_ids = list(constraint_ids)
        local = (spec.execution_kind in (ExecutionKind.AGENT_CALL, ExecutionKind.CONTEXT_EXPANSION,
                                         ExecutionKind.DETERMINISTIC_REEVALUATION)) if local is None else local
        calls, self._calls = self._calls, []
        if self.counting_models:
            llm_calls, llm_used = len(calls), bool(calls)
            if calls and spec.execution_kind in _NO_MODEL_KINDS:  # never hidden under a no-model kind
                logger.warn(f"[trace] {technical_node}: {len(calls)} model call(s) under "
                            f"{spec.execution_kind.value}")
        else:
            llm_calls = None
            llm_used = False if (spec.execution_kind in _NO_MODEL_KINDS
                                 or self._agent_types.get(spec.agent_id) == "DETERMINISTIC") else None
        if local and len(constraint_ids) == 1:
            parents = [self._last_by_constraint.get(constraint_ids[0]) or self._last_global]
        else:
            parents = [self._last_global, *self._last_by_constraint.values()]
        step = {
            "step_id": step_id, "seq": seq, "run_id": self.run_id, "technical_node": technical_node,
            "agent_id": spec.agent_id, "action": spec.action, "execution_kind": spec.execution_kind.value,
            "llm_used": llm_used, "llm_calls": llm_calls, "stage": stage,
            "constraint_id": constraint_ids[0] if local and len(constraint_ids) == 1 else None,
            "constraint_ids": constraint_ids, "round": round_,
            "parent_step_ids": sorted({p for p in parents if p}),
            "outcome": outcome,
            "error": None if error_type is None and error_message is None else
            {"type": error_type, "message": error_message, "scope": error_scope or ("CONSTRAINT" if local else "RUN")},
            "duration_ms": round(duration_ms, 3) if duration_ms is not None else None,
            "recovery": dict(recovery) if recovery else None,
        }
        if provenance is not None:
            step["decision_provenance"] = provenance
        if self._context_calls:  # at every level, and only where a step made one
            step["context_calls"], self._context_calls = self._context_calls, []
        for event in self._budget_events:
            event["step_id"] = event["step_id"] or step_id
        if self.config.full:
            step.update(self._full(step_id, calls, capture))
        elif getattr(self.config, "layout", None) == "run" and calls:
            step['attempts'] = self._full(step_id, calls, None)['attempts']
        self.steps.append(step)
        self._publish("step", step)
        if local and len(constraint_ids) == 1:
            self._last_by_constraint[constraint_ids[0]] = step_id
        else:
            self._last_global = step_id
        return step_id

    def _full(self, step_id: str, calls: List[dict], capture) -> dict:
        captured = {}
        if capture is not None:
            try:
                captured = capture() or {}
            except Exception as exc:  # tracing never breaks a run
                logger.warn(f"[trace] {step_id}: capture failed: {type(exc).__name__}: {exc}")
                captured = {"capture_error": f"{type(exc).__name__}: {exc}"}
        attempts = []
        per_role: Dict[str, int] = {}
        for n, call in enumerate(calls, 1):
            per_role[call["role"]] = per_role.get(call["role"], 0) + 1
            attempt = {"attempt": n, "role_attempt": per_role[call["role"]],
                       **{k: v for k, v in call.items() if k not in ("_io", "_record")}}
            # ``accepted`` is the attempt's own disposition in the run's call log — true
            # when its reader accepted the reply as that attempt's result (which may be no_link, SEMANTIC_GAP or a
            # Critic's REJECTED), false when the reader or the backend rejected it, None when the call is in no run's
            # log. Never inferred from the calls around it, never a statement about correctness.
            record = call.get("_record")
            disposition = record.get("disposition") if record is not None else None
            attempt["accepted"] = None if disposition is None else disposition == call_provenance.ACCEPTED
            if record is not None:
                attempt.update(call_seq=record.get("seq"), operation_id=record.get("operation_id"),
                               operation_attempt=record.get("operation_attempt"), disposition=disposition,
                               retry_disposition=record.get("retry_disposition"))
            if "_io" in call:
                record = {"step_id": step_id, "attempt": n, "role": call["role"], "model": call["model"],
                          "call_seq": (call.get("_record") or {}).get("seq"), **call["_io"]}
                if self.config.layout == "run":
                    path = f"model_io.jsonl#{len(self._model_io_lines) + 1}"
                    self._model_io_lines.append(record)
                else:
                    path = f"model_io/{step_id}-attempt{n}.json"
                    self._files[path] = _json_bytes(record)
                attempt["model_io_ref"] = path
                self._model_io_index.append({"step_id": step_id, "attempt": n, "path": path})
            attempts.append(attempt)
        artifacts = [self._artifact(step_id, item) for item in captured.get("artifacts") or []]
        return {
            "input": json_safe(captured.get("input")),
            "output": json_safe(captured.get("output")),
            "decision": json_safe(captured.get("decision")),
            "attempts": attempts,
            "model": {"role": calls[0]["role"], "model": calls[0]["model"]} if calls else None,
            "references": json_safe(captured.get("references") or {}),
            "artifacts": artifacts,
            **({"capture_error": captured["capture_error"]} if "capture_error" in captured else {}),
        }

    def _artifact(self, step_id: str, item: Mapping[str, Any]) -> dict:
        """An authoritative body shared by digest in run layout; each step keeps its own lineage."""
        content = item["content"]
        data = content.encode("utf-8") if isinstance(content, str) else bytes(content)
        digest = hashlib.sha256(data).hexdigest()
        if self.config.layout == "run":
            prefix = f"artifacts/{digest}"
            path = next((p for p in self._files if p.startswith(prefix + ".")),
                        prefix + _safe_extension(item["name"]))
        else:
            path = f"artifacts/{step_id}-{item['name']}"
        self._files[path] = data
        ref = {"name": item["name"], "path": path, "media_type": item.get("media_type"),
               "sha256": digest, "bytes": len(data),
               **({"kind": item["kind"]} if item.get("kind") else {})}
        self._artifact_index.append({"step_id": step_id, **ref})
        return ref

    def finish(self, status: str, system_error: Optional[Mapping[str, Any]] = None):
        self.status = status
        self.system_error = json_safe(system_error) if system_error else None
        self.finished_at = utc_now()

    # -- output -------------------------------------------------------------------------------------------

    def trace(self) -> dict:
        return {
            "trace_schema_version": TRACE_SCHEMA_VERSION,
            "graph_schema_version": GRAPH_SCHEMA_VERSION,
            "run": {
                "run_id": self.run_id, "system_id": self.system_id,
                "started_at": iso_timestamp(self.started_at),
                "finished_at": iso_timestamp(self.finished_at) if self.finished_at else None,
                "status": self.status, "system_error": self.system_error,
                "trace_level": self.config.level.value, "capture_model_io": self.config.capture_model_io,
                "configuration": self.configuration, "input": self.run_input,
                "graph_sha256": self.graph_sha256, "graph_ref": self.config.graph_ref or "graph.json",
                "batch_id": self.config.batch_id, "rule_id": self.config.rule_id,
            },
            "steps": self.steps,
            "artifacts": self._artifact_index,
            "model_io": self._model_io_index,
            "budget_events": self._budget_events,
            **({"interaction_events": self._interaction_events} if self._interaction_events else {}),
        }

    def metadata(self) -> dict:
        """What a GenerationResult may say about its trace."""
        return {"level": self.config.level.value, "run_id": self.run_id,
                "started_at": iso_timestamp(self.started_at), "path": self.path,
                "graph_sha256": self.graph_sha256, "persistence_error": self.persistence_error}

    def run_directory(self) -> str:
        if self.config.run_directory:
            return self.config.run_directory
        return os.path.join(self.config.output_dir, f"{filename_timestamp(self.started_at)}__{slug(self.system_id)}__"
                                                    f"{self.run_id.replace('-', '')[:8]}")

    def trace_filename(self) -> str:
        if self.config.layout == "run":
            return "events.jsonl"
        stamp = filename_timestamp(self.started_at)
        return f"{stamp}__{self.config.rule_id}__trace.json" if self.config.rule_id else f"{stamp}__trace.json"

    def persist(self) -> Optional[str]:
        """Write the run directory (atomically, file by file). Returns the trace
        path, or None when the write failed (logged and kept in ``persistence_error``)."""
        if not self.config.enabled:
            return None
        try:
            directory = self.run_directory()
            for path, data in self._files.items():
                write_bytes_atomic(os.path.join(directory, path), data)
            if not self.config.graph_ref:
                write_json_atomic(os.path.join(directory, "graph.json"), self.graph)
            path = os.path.join(directory, self.trace_filename())
            if self.config.layout == "run":
                trace = self.trace()
                records = [{"record": "run", "trace_schema_version": trace["trace_schema_version"],
                            "graph_schema_version": trace["graph_schema_version"], **trace["run"]}]
                records += [{"record": "step", **step} for step in trace["steps"]]
                records += [{"record": "artifact", **artifact} for artifact in trace["artifacts"]]
                records += [{"record": "interaction", **event} for event in self._interaction_events]
                records += [{"record": "budget", **event} for event in self._budget_events]
                records.append({"record": "end", "status": self.status, "system_error": self.system_error,
                                "steps": len(trace["steps"]), "model_io_records": len(self._model_io_lines)})
                write_bytes_atomic(path, _jsonl_bytes(records))
                write_bytes_atomic(os.path.join(directory, "observations.jsonl"), _jsonl_bytes(self._observations))
                if self._model_io_lines:
                    write_bytes_atomic(os.path.join(directory, "model_io.jsonl"), _jsonl_bytes(self._model_io_lines))
            else:
                write_json_atomic(path, self.trace())
            self.path = path
            return path
        except Exception as exc:
            self.persistence_error = f"{type(exc).__name__}: {exc}"
            logger.warn(f"[trace] run {self.run_id}: the trace could not be written: {self.persistence_error}")
            return None


def _json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=1) + "\n").encode("utf-8")


def _jsonl_bytes(records) -> bytes:
    return "".join(json.dumps(json_safe(record), ensure_ascii=False, sort_keys=False) + "\n"
                   for record in records).encode("utf-8")


class BatchTraceSession:
    """One batch of rules: one directory, one manifest, one graph snapshot, one
    trace per rule (``rules/R001/...``). AtomicConstraints live inside their rule's trace."""

    def __init__(self, config: TraceConfig, *, system_id: str, graph: GraphDescription,
                 configuration: Mapping[str, Any], batch_input: Mapping[str, Any],
                 inputs: Optional[Mapping[str, Any]] = None):
        self.config, self.system_id, self.graph = config, system_id, graph
        self.graph_sha256 = graph_sha256(graph)
        self.batch_id = str(uuid.uuid4())
        self.started_at, self.finished_at = utc_now(), None
        self.configuration, self.batch_input = json_safe(dict(configuration)), json_safe(dict(batch_input))
        self.rules: List[dict] = []
        self.directory = os.path.join(config.output_dir, f"{filename_timestamp(self.started_at)}__batch__"
                                                         f"{self.batch_id.replace('-', '')[:8]}")
        self.path: Optional[str] = None
        self.persistence_error: Optional[str] = None
        self._input_refs: Dict[str, str] = {}
        try:
            write_json_atomic(os.path.join(self.directory, "graph.json"), graph)
            if config.full:  # the batch's inputs, kept once for every rule
                for key, (filename, content) in (inputs or {}).items():
                    relative = f"inputs/{key}{_safe_extension(filename)}"
                    write_bytes_atomic(os.path.join(self.directory, relative), (content or "").encode("utf-8"))
                    self._input_refs[key] = f"../../{relative}"
        except Exception as exc:
            self.persistence_error = f"{type(exc).__name__}: {exc}"
            logger.warn(f"[trace] batch {self.batch_id}: {self.persistence_error}")

    @staticmethod
    def rule_id(index: int) -> str:
        return f"R{index:03d}"

    def rule_config(self, index: int) -> TraceConfig:
        rule_id = self.rule_id(index)
        return TraceConfig(level=self.config.level, output_dir=self.config.output_dir,
                           capture_model_io=self.config.capture_model_io,
                           run_directory=os.path.join(self.directory, "rules", rule_id),
                           graph_ref="../../graph.json", input_refs=dict(self._input_refs),
                           batch_id=self.batch_id, rule_id=rule_id)

    def record_rule(self, index: int, *, number: str, title: str, text: str, trace: Optional[Mapping[str, Any]],
                    status: str):
        trace = trace or {}
        path = trace.get("path")
        self.rules.append({
            "rule_id": self.rule_id(index), "index": index, "number": number, "title": title, "text": text,
            "run_id": trace.get("run_id"), "started_at": trace.get("started_at"), "status": status,
            "trace_ref": os.path.relpath(path, self.directory) if path else None,
            "trace_persistence_error": trace.get("persistence_error")})

    def finish(self, summary: Optional[Mapping[str, Any]] = None, status: str = "completed",
               error: Optional[str] = None) -> Optional[str]:
        self.finished_at = utc_now()
        manifest = {
            "trace_schema_version": TRACE_SCHEMA_VERSION, "graph_schema_version": GRAPH_SCHEMA_VERSION,
            "batch": {"batch_id": self.batch_id, "system_id": self.system_id,
                      "started_at": iso_timestamp(self.started_at), "finished_at": iso_timestamp(self.finished_at),
                      "status": status, "error": error, "trace_level": self.config.level.value,
                      "capture_model_io": self.config.capture_model_io, "configuration": self.configuration,
                      "input": {**self.batch_input, "refs": {k: v.replace("../../", "") for k, v in
                                                             self._input_refs.items()}},
                      "graph_sha256": self.graph_sha256, "graph_ref": "graph.json"},
            "rules": self.rules,
            "summary": json_safe(dict(summary or {})),
        }
        try:
            path = os.path.join(self.directory, f"{filename_timestamp(self.started_at)}__batch.json")
            write_json_atomic(path, manifest)
            self.path = path
            return path
        except Exception as exc:
            self.persistence_error = f"{type(exc).__name__}: {exc}"
            logger.warn(f"[trace] batch {self.batch_id}: the manifest could not be written: {self.persistence_error}")
            return None


def _safe_extension(filename: str) -> str:
    extension = os.path.splitext(filename or "")[1]
    return extension if re.fullmatch(r"\.[A-Za-z0-9]{1,8}", extension or "") else ".txt"


def ontology_input(content: str, filename: str, config: TraceConfig):
    """A run's ontology as its steps name it — a hash, never the content — and
    the file FULL keeps once per run (``inputs/ontology.<ext>``), unless a batch
    already keeps it once for all its rules. Returns (info, files)."""
    info = {"filename": filename, "sha256": sha256_text(content or ""), "bytes": len((content or "").encode("utf-8"))}
    if "ontology" in config.input_refs:
        return {**info, "ref": config.input_refs["ontology"]}, {}
    if config.full:
        path = f"inputs/ontology{_safe_extension(filename)}"
        return {**info, "ref": path}, {path: (content or "").encode("utf-8")}
    return info, {}
