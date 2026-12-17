"""Persisted run records: one mechanism, three observability levels, one canonical owner per datum.

A generation's in-memory ``details`` (``GenerationResult.details``) stays the workflow's contract. What is persisted
is a projection of it into files with one responsibility each::

    request.json          the request (requirement, inputs by reference and hash, effective configuration ref)
    result.json           the functional result: status, verdicts, reasons, contributions, Reviews/Assumptions, totals
    shapes.ttl            the delivered SHACL document (absent when there is none)
    understanding.json    Decomposer, linking, targets, context, grounding, IR, gaps, assumptions   (standard, full)
    generation.json       plans, routes, artifacts (by digest), validation, Critic, Corrector       (standard, full)
    composition.json      integration, serialization, final validation, composition, Reviews detail   (standard, full)
    trace/model_calls.jsonl  one metadata record per logical model call and per refusal               (standard, full)
    trace/execution_trace.jsonl  the workflow's step events (run id, then one event per step)        (standard, full)
    trace/events.jsonl, trace/graph.json         the trace recorder's step events (SUMMARY at standard, FULL at full)
    trace/model_io.jsonl, trace/artifacts/       the recorder's captured exchanges and artifact bodies (full only)

The trace recorder (``runtime.tracing``) owns ``trace/`` apart from ``model_calls.jsonl``; phase records never copy
an intermediate SHACL/SPARQL body: they carry its SHA-256 and size, and at ``full`` the body is the recorder's
artifact with that content.

``result.json`` is written last: a case is complete exactly when it exists. Every file is written atomically (a
temporary file in the same directory, then ``os.replace``). Recovery state (suspended checkpoints) is not an
observability record and is written at every level (``runtime.run_state``).

Levels: ``minimal`` keeps input, effective configuration, result, document, Reviews/Assumptions and totals;
``standard`` adds the phase records, the events and per-call metadata (no prompts, no raw replies, no intermediate
SHACL bodies); ``full`` adds messages, raw replies and artifact bodies (replay evidence). A field absent at a level is
absent from the file (never an invented empty value); ``result.json`` records the level.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

from text2shacl.runtime.tracing.serialization import json_safe, write_bytes_atomic, write_json_atomic

SHAPE_FILE = "shapes.ttl"  # the delivered document, the same name for single runs, batch items and benchmark cases
PERSISTENCE_FORMAT = "text2shacl-run-record/1"
LEVELS = ("minimal", "standard", "full")
# The trace level each persistence level needs (``runtime.tracing.TraceLevel`` values).
TRACE_LEVEL = {"minimal": "OFF", "standard": "SUMMARY", "full": "FULL"}
LEVEL_BY_TRACE_MODE = {mode: level for level, mode in TRACE_LEVEL.items()}


def level_for(tracing) -> str:
    """The persistence level a run configuration's ``tracing`` section selects (OFF/SUMMARY/FULL)."""
    return LEVEL_BY_TRACE_MODE[tracing.mode]

# details key -> owning file. A key not listed here stays with the result (``split_details``: never dropped); every key
# of the full workflow has an explicit owner (tests/integration/persistence/test_run_records.py).
_RESULT_KEYS = ("system", "status", "review_required", "artifact_valid", "document_complete", "review_reasons",
                "contributions", "document_sha256", "system_error", "operational_failures", "configuration_warnings",
                "failures", "interaction_history", "target_selection_history", "provisional_decisions", "derived",
                "configuration", "trace",
                # Reviews and Assumptions are functional output (every level keeps them).
                "reviews", "review_presentations", "uncertainty_policy",
                # Demonstrated contradictions among the document's constraints, for the person (every level).
                "document_diagnostics")
_UNDERSTANDING_KEYS = ("completion",)
_GENERATION_KEYS = ("recovery", "implementation_fallbacks", "route_preferences", "draft_decisions", "hitl_drafts",
                    "constraint_outcomes", "generation_guidance")
_COMPOSITION_KEYS = ("integration_status", "integration_report", "coverage", "serialization", "final_validation",
                     "provenance", "validation_profiles", "document_profile_validation", "document_composition",
                     "review_audit", "review_feedback")
# Records that have their own trace files: the call log and refusals are trace/model_calls.jsonl; the workflow's light
# event list (``execution_trace``: run id + one event per workflow step, with its decision provenance) is
# trace/execution_trace.jsonl, written from ``details`` itself (exact at every resume, whatever the trace recorder
# did). ``phase_records`` is the projection of the final state (``phases.phase_records``), spread into the phase files.
_TRACE_KEYS = ("execution_trace", "model_call_log", "model_call_refusals", "phase_records")
OWNERS: Dict[str, str] = {**{k: "result" for k in _RESULT_KEYS}, **{k: "understanding" for k in _UNDERSTANDING_KEYS},
                          **{k: "generation" for k in _GENERATION_KEYS},
                          **{k: "composition" for k in _COMPOSITION_KEYS}, **{k: "trace" for k in _TRACE_KEYS}}

# Fields whose multi-line string value is an intermediate RDF/SPARQL body. Phase records keep its digest and size;
# at ``full`` the body itself is the content-addressed file ``trace/artifacts/<sha256>.<ext>`` (one file per content,
# shared with the trace recorder's artifacts). ``details`` itself is never rewritten: it is reconstructed exactly.
ARTIFACT_BODY_FIELDS = {"turtle": "ttl", "shape": "ttl", "shape_turtle": "ttl", "graph_turtle": "ttl",
                        "query": "rq", "sparql": "rq", "select_query": "rq"}


class PersistenceError(ValueError):
    """A record cannot be persisted without losing or duplicating data."""


def check_level(level: str) -> str:
    if level not in LEVELS:
        raise PersistenceError(f"persistence level must be one of {', '.join(LEVELS)}, not {level!r}")
    return level


def split_details(details: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """``details`` -> {owner: {key: value}} for owners result, understanding, generation, composition, trace.
    A key without an explicit owner (another registered workflow's, say) stays with the result (``result.json``):
    never dropped, rebuilt exactly. The full workflow's keys all have an explicit owner (tests/integration/persistence/test_run_records.py)."""
    out: Dict[str, Dict[str, Any]] = {"result": {}, "understanding": {}, "generation": {}, "composition": {}, "trace": {}}
    for key, value in details.items():
        out[OWNERS.get(key, "result")][key] = value
    phases = details.get("phase_records") or {}
    for phase in ("understanding", "generation", "composition"):
        for key, value in (phases.get(phase) or {}).items():
            if key in out[phase]:
                raise PersistenceError(f"{phase}.{key} has two sources (details and phase_records)")
            out[phase][key] = value
    return out


def _is_body(key: str, item: Any) -> bool:
    # A body is multi-line; an IRI or a short literal never is (``shape`` may name a shape IRI).
    return key in ARTIFACT_BODY_FIELDS and isinstance(item, str) and "\n" in item.strip()


def externalize_bodies(value: Any, bodies: Optional[Dict[str, Tuple[str, str]]] = None) -> Any:
    """``value`` with every intermediate body replaced by ``{"sha256", "bytes"}``; ``bodies`` (when given) collects
    sha256 -> (extension, text) for the bodies to keep."""
    if isinstance(value, Mapping):
        out = {}
        for key, item in value.items():
            if _is_body(key, item):
                data = item.encode("utf-8")
                digest = hashlib.sha256(data).hexdigest()
                if bodies is not None:
                    bodies.setdefault(digest, (ARTIFACT_BODY_FIELDS[key], item))
                out[key] = {"sha256": digest, "bytes": len(data)}
            else:
                out[key] = externalize_bodies(item, bodies)
        return out
    if isinstance(value, (list, tuple)):
        return [externalize_bodies(item, bodies) for item in value]
    return value


def artifact_path(trace_dir: str, digest: str) -> Optional[str]:
    """The content-addressed artifact file of ``digest`` in ``trace_dir/artifacts`` (any extension), if any."""
    directory = os.path.join(trace_dir, "artifacts")
    if not os.path.isdir(directory):
        return None
    for name in sorted(os.listdir(directory)):
        if name == digest or name.startswith(digest + "."):
            return os.path.join(directory, name)
    return None


def write_jsonl_atomic(path: str, records: Iterable[Mapping[str, Any]]) -> int:
    """Write ``records`` as UTF-8 JSON Lines atomically; returns the number of records."""
    lines = [json.dumps(json_safe(r), ensure_ascii=False, sort_keys=False) for r in records]
    write_bytes_atomic(path, ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8"))
    return len(lines)


def read_jsonl(path: str) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Records of a JSON Lines file and, if its last line is a partial write (no newline and not valid JSON), that
    fragment: an interrupted append loses at most its last record, never an earlier one. A malformed line elsewhere
    is corruption and raises."""
    with open(path, "rb") as handle:
        data = handle.read()
    lines = data.split(b"\n")
    tail = lines.pop() if lines else b""
    records = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line.decode("utf-8")))
        except ValueError as exc:
            raise PersistenceError(f"{path}: line {number} is not JSON ({exc})") from exc
    partial = None
    if tail.strip():
        try:
            records.append(json.loads(tail.decode("utf-8")))
        except ValueError:
            partial = tail.decode("utf-8", errors="replace")
    return records, partial


def append_jsonl(path: str, record: Mapping[str, Any]) -> None:
    """Append one record (one ``write`` of one complete line, flushed and fsynced)."""
    line = (json.dumps(json_safe(record), ensure_ascii=False) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, line)
        os.fsync(fd)
    finally:
        os.close(fd)


def write_case_records(directory: str, *, level: str, request: Optional[Mapping[str, Any]], result: Mapping[str, Any],
                       shape: Optional[str], details: Mapping[str, Any]) -> Dict[str, Any]:
    """Write one generation's records into ``directory`` at ``level``; ``result.json`` last. ``result``: the functional
    fields the caller owns (ids, timings, usage totals, error); the result-owned ``details`` keys are added under
    ``details``. ``shape`` None: no document (``shapes.ttl`` is not written). The trace recorder, when it ran, has
    already written ``trace/`` (events, graph, raw exchanges, artifacts). Returns the written result record."""
    check_level(level)
    os.makedirs(directory, exist_ok=True)
    parts = split_details(details)
    if request is not None:  # None: the caller wrote request.json before the generation (a batch item)
        write_json_atomic(os.path.join(directory, "request.json"), request)
    written: Dict[str, str] = {}
    if level != "minimal":
        trace_dir = os.path.join(directory, "trace")
        os.makedirs(trace_dir, exist_ok=True)
        bodies: Dict[str, Tuple[str, str]] = {}
        for phase in ("understanding", "generation", "composition"):
            record = {"format": PERSISTENCE_FORMAT, "phase": phase, "level": level,
                      **externalize_bodies(json_safe(parts[phase]), bodies)}
            write_json_atomic(os.path.join(directory, f"{phase}.json"), record)
            written[phase] = f"{phase}.json"
        if "model_call_log" in parts["trace"] or "model_call_refusals" in parts["trace"]:
            calls = [dict(c, record_type="call") for c in parts["trace"].get("model_call_log") or []]
            calls += [dict(r, record_type="refusal") for r in parts["trace"].get("model_call_refusals") or []]
            write_jsonl_atomic(os.path.join(trace_dir, "model_calls.jsonl"), calls)
            written["model_calls"] = "trace/model_calls.jsonl"
        if "execution_trace" in parts["trace"]:
            trace = parts["trace"]["execution_trace"] or {}
            rows = [{"record_type": "run", "run_id": trace.get("run_id")}]
            rows += [dict(e, record_type="event") for e in trace.get("events") or []]
            write_jsonl_atomic(os.path.join(trace_dir, "execution_trace.jsonl"), json_safe(rows))
            written["execution_trace"] = "trace/execution_trace.jsonl"
        if level == "full":
            for digest, (ext, text) in sorted(bodies.items()):
                if artifact_path(trace_dir, digest) is None:
                    write_bytes_atomic(os.path.join(trace_dir, "artifacts", f"{digest}.{ext}"), text.encode("utf-8"))
        if os.path.isfile(os.path.join(trace_dir, "events.jsonl")):
            written["events"] = "trace/events.jsonl"
    shape_record = None
    if shape is not None:
        data = shape.encode("utf-8")
        write_bytes_atomic(os.path.join(directory, SHAPE_FILE), data)
        shape_record = {"path": SHAPE_FILE, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    # Which trace-owned details keys the generation had (so a reader rebuilds exactly those, never an empty one).
    in_trace = sorted(k for k in ("model_call_log", "model_call_refusals", "execution_trace")
                      if k in parts["trace"] and level != "minimal")
    record = {"format": PERSISTENCE_FORMAT, "level": level, **dict(result), "shape": shape_record,
              "records": written, "details_in_trace": in_trace, "details": json_safe(parts["result"])}
    write_json_atomic(os.path.join(directory, "result.json"), record)
    return record


def _read_json(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def load_case_details(directory: str) -> Dict[str, Any]:
    """The ``details`` a persisted case was written from (``write_case_records``), rebuilt from its files: the
    result-owned keys, the phase files' ``details`` keys, the call log and refusals, and the execution trace. A key the level did not persist is absent (never an empty stand-in). The phase files'
    state projection is not part of ``details``: read it with ``load_phase_records``."""
    from .readers import public_details, read_result
    result, kind = read_result(directory)
    if kind == "public":
        return public_details(directory, result)
    details = dict(result.get("details") or {})
    records = result.get("records") or {}
    for phase in ("understanding", "generation", "composition"):
        if phase in records:
            data = _read_json(os.path.join(directory, records[phase]))
            for key, value in data.items():
                if OWNERS.get(key) == phase:
                    details[key] = value
    in_trace = set(result.get("details_in_trace") or ())
    if "model_calls" in records:
        calls, _ = read_jsonl(os.path.join(directory, records["model_calls"]))
        for key, kind in (("model_call_log", "call"), ("model_call_refusals", "refusal")):
            if key in in_trace:
                details[key] = [{k: v for k, v in c.items() if k != "record_type"} for c in calls
                                if c.get("record_type") == kind]
    if "execution_trace" in records and "execution_trace" in in_trace:
        rows, _ = read_jsonl(os.path.join(directory, records["execution_trace"]))
        run = next((r for r in rows if r.get("record_type") == "run"), {})
        details["execution_trace"] = {"run_id": run.get("run_id"),
                                      "events": [{k: v for k, v in r.items() if k != "record_type"} for r in rows
                                                 if r.get("record_type") == "event"]}
    return details


def load_phase_records(directory: str) -> Dict[str, Dict[str, Any]]:
    """{phase: the state records persisted for it} (empty at the minimal level)."""
    from .readers import public_phases, read_result
    result, kind = read_result(directory)
    if kind == "public":
        return public_phases(directory)
    out = {}
    for phase in ("understanding", "generation", "composition"):
        path = (result.get("records") or {}).get(phase)
        if path:
            data = _read_json(os.path.join(directory, path))
            out[phase] = {k: v for k, v in data.items() if k not in ("format", "phase", "level") and k not in OWNERS}
    return out


def load_case_result(directory: str) -> Dict[str, Any]:
    """Scientific/consumer vocabulary for old and public results.

    Timing and telemetry belong to the public manifest, never the concise
    result file. This view reconstructs their recorded names without defaults.
    """
    from .readers import read_object, read_result, safe_path
    result, kind = read_result(directory)
    if kind == "public":
        path = safe_path(directory, "details/manifest.json")
        if path.is_file():
            manifest = read_object(path)
            result = dict(result)
            result.update(manifest.get("case_record") or {})
            for key in ("system", "duration_seconds", "telemetry"):
                if key in manifest:
                    result[key] = manifest[key]
        shape = result.get("shape") or {}
        result.setdefault("output_shacl_sha256", shape.get("sha256"))
        result.setdefault("output_shacl_bytes", shape.get("bytes"))
    return result


def iter_case_files(directory: str) -> Iterator[str]:
    """Relative paths of every file of a case directory, sorted (for manifests)."""
    for root, _, files in os.walk(directory):
        for name in sorted(files):
            yield os.path.relpath(os.path.join(root, name), directory)


__all__ = ["PERSISTENCE_FORMAT", "SHAPE_FILE", "LEVELS", "TRACE_LEVEL", "LEVEL_BY_TRACE_MODE", "level_for", "OWNERS", "ARTIFACT_BODY_FIELDS", "PersistenceError",
           "check_level", "split_details", "externalize_bodies", "artifact_path", "write_jsonl_atomic", "read_jsonl",
           "append_jsonl", "write_case_records", "load_case_details", "load_phase_records", "load_case_result", "iter_case_files"]
