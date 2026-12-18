"""Run NL2SHACL-Bench cases through Text2SHACL under the frozen benchmark configuration (generation only).

    dataset -> adapter -> case RunConfig -> create_system(name, run_config) -> build_generation_request -> generate

The runner executes and records; ``evaluate`` evaluates. Everything that
decides how Text2SHACL runs is in one frozen file, ``evaluation/nl2shacl/nl2shacl.yaml``
(``config.load_benchmark_config``): each case's Text2SHACL ``RunConfig`` is that
file's ``text2shacl`` section plus the case's input (``config.case_run_config``),
validated by Text2SHACL's own parser; the system is built by the canonical
``create_system(name, run_config)`` and the request by
``build_generation_request`` — never from implicit defaults.

Protocols. ``--protocol paper`` (the default, the configuration's) evaluates the
234 ids of the paper: the 240 records minus each subset's one-shot hold-out (the
last record of its description file, ``dataset.one_shot_ids``). Text2SHACL runs
ZERO-SHOT: the hold-outs are never translated and the one-shot example is never
shown (``one_shot_exposed_to_translator`` false), neither as an example nor
through ``domain_context`` or guidance. ``--input-protocol paper`` gives Text2SHACL
what the paper's prompts give a model — the snippet's type, label and
description, with DBpedia's ``domain``/``range`` withheld, and the record's
published prefix block for rendering only; ``text2shacl-native`` keeps every
snippet field.

Ontology source (``benchmark.ontology_source``). ``full`` (the canonical
configuration, ``evaluation/nl2shacl/nl2shacl.yaml``): each request
carries its dataset's whole ontology, loaded from the files pinned in
``evaluation/nl2shacl/ontologies/manifest.json`` and prepared once into the
persistent ontology store (``--ontology-store``) BEFORE the generation phase;
no snippet, snippet value or snippet-filtered prefix reaches Text2SHACL, and a
blocked dataset refuses the run (``full_ontology``). ``snippet`` (configured
explicitly; the tests' offline fixture): the historical snippet inputs, unchanged.

The gold barrier (``barrier.generation_phase``) is active from the first
adaptation to the last ``generate``: no code in the process can open a
reference shape, the one-shot example, an ontology file of the dataset
(full-ontology mode reads them before the phase) or the published
experiment's outputs — nor, in full-ontology mode, a snippet file.

One run is one directory, ``<output_dir>/<run_id>/``::

    manifest.json            identity (config hashes, protocols, ids), environment, provenance, status
    predictions.jsonl        {"id", "output_shacl"} per selected case, selection order — the shape for READY and
                             REVIEW_REQUIRED, null for FAILED (never "")
    results.jsonl            Text2SHACL's own fields per case (status, valid, review, telemetry, error, timings)
    ontologies/              each ontology document the cases read, once per run (full-ontology mode:
                             ``<subset>.ttl``; snippet mode: ``sha256-<digest>.ttl``); a case references it
    cases/<id>/              the case's public output (docs/content/output.md) at the run's level (minimal | standard |
                             full, from ``tracing.mode`` OFF | SUMMARY | FULL): shapes.ttl (the output, when there
                             is one), details/ (request with its ontology by reference and hash and the adaptation
                             audit, configuration, phase records), trace/ (FULL) and, written LAST, result.json — a
                             case is complete exactly when it exists; its continuation records stay private
    dry_run.json             --dry-run only: the deterministic plan (no timestamps, no run id)

Resume (``--resume``): the run directory's manifest must carry the same
configuration (file and normalized SHA-256), protocols, dataset and framework
commits, system, selected ids and every role's effective chat template profile — otherwise nothing runs (a
manifest from before chat template profiles matches only when every role is ``multi_system``, the messages as built).
The framework commit is the NL2SHACL-Framework's; Text2SHACL's own source state is recorded in
``environment.text2shacl``, not compared. Complete cases are
kept; an incomplete case's directory is moved aside to ``abandoned/`` and the
case runs again. ``predictions.jsonl`` and ``results.jsonl`` are rebuilt
from ``cases/`` (each id once, selection order) and written atomically when
every case is complete.

    python -m evaluation.nl2shacl.runner --run-id nl2shacl-dry --dry-run
    python -m evaluation.nl2shacl.runner --run-id pilot6 --pilot pilot-6
    python -m evaluation.nl2shacl.runner --run-id full
    python -m evaluation.nl2shacl.runner --run-id full --resume
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import threading
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:  # run from a source tree (not installed)
    sys.path.insert(0, str(REPO_ROOT / "src"))

from evaluation.nl2shacl import barrier, environment as env, telemetry  # noqa: E402
from evaluation.nl2shacl.adapter import AdaptedCase, adapt_case, audit_record  # noqa: E402
from evaluation.nl2shacl.config import (  # noqa: E402
    DEFAULT_CONFIG,
    BenchmarkConfig,
    case_run_config,
    load_benchmark_config,
)
from evaluation.nl2shacl.dataset import (  # noqa: E402
    DATASET_COMMIT,
    DEFAULT_DATASET_ROOT,
    PROTOCOLS,
    BenchmarkDataset,
    load_dataset,
)
from evaluation.nl2shacl import full_ontology  # noqa: E402
from evaluation.nl2shacl.ontology_adapter import INPUT_PROTOCOLS  # noqa: E402
from evaluation.nl2shacl.prefixes import paper_prefixes  # noqa: E402
from evaluation.nl2shacl.provenance import METRICS  # noqa: E402
from text2shacl.workflows import (  # noqa: E402
    GenerationRequest,
    GenerationResult,
    InvalidRequest,
    create_system,
)
from text2shacl.runtime.persistence import records as persistence  # noqa: E402
from text2shacl.runtime.persistence import projection  # noqa: E402
from text2shacl.runtime.persistence.state_store import create_run, resolve_run  # noqa: E402
from text2shacl.runtime.tracing import TraceConfig  # noqa: E402
from text2shacl.runtime.tracing.serialization import json_safe, write_bytes_atomic, write_json_atomic  # noqa: E402
from text2shacl.config import RunConfig as Text2SHACLRunConfig, build_generation_request, resolved_config  # noqa: E402
from text2shacl.inference.chat_template import MULTI_SYSTEM  # noqa: E402

BENCHMARK = "nl2shacl"
MANIFEST_VERSION = "2.0"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "experiments" / "nl2shacl"
# Full-ontology mode: the persistent ontology store, shared by the runs under one output directory (one entry per
# ontology identity; a per-case subprocess reuses it instead of parsing and cataloguing again).
ONTOLOGY_STORE_DIRNAME = "_ontology_store"
TRACE_MODES = ("OFF", "SUMMARY", "FULL")
# The pilots: one record per subset, then three (fixed before any run; none is a one-shot hold-out).
PILOTS = {
    "pilot-6": ("chemrof-15", "dbpedia-8", "dcat-11", "epo-44", "invoice-8", "snik-7"),
    "pilot-18": ("chemrof-15", "chemrof-55", "chemrof-20", "dbpedia-8", "dbpedia-6", "dbpedia-4",
                 "dcat-11", "dcat-13", "dcat-14", "epo-44", "epo-19", "epo-35",
                 "invoice-8", "invoice-16", "invoice-11", "snik-7", "snik-1", "snik-2"),
}
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class RunError(Exception):
    """The run cannot start: nothing has been written and no model has been called."""


class SelectionError(RunError):
    """A subset or id the protocol does not evaluate, or an empty or contradictory selection."""


class ExternalRepositoryError(RunError):
    """A pinned repository missing, at another commit, or modified."""


class RunDirectoryError(RunError):
    """A new run's directory is not empty, or a resumed run's identity differs."""


@dataclass(frozen=True)
class RunOptions:
    """One invocation. ``protocol``/``input_protocol``/``trace`` None take the configuration's values."""

    run_id: str
    config_path: Path = DEFAULT_CONFIG
    protocol: Optional[str] = None
    input_protocol: Optional[str] = None
    subsets: Tuple[str, ...] = ()
    case_ids: Tuple[str, ...] = ()
    pilot: Optional[str] = None
    limit: Optional[int] = None
    resume: bool = False
    trace: Optional[str] = None
    dry_run: bool = False
    output_dir: Path = DEFAULT_OUTPUT_DIR
    dataset_root: Path = DEFAULT_DATASET_ROOT
    models: Optional[Mapping[str, Any]] = field(default=None, compare=False)  # tests inject chat models
    # A harness guard, not a Text2SHACL budget: a case still generating after this many wall-clock seconds is stopped and
    # recorded FAILED with error CaseTimeout. None: no guard. Not part of the identity (a resume may change it).
    case_timeout_seconds: Optional[float] = None
    # Full-ontology mode only: the persistent ontology store (default <output_dir>/_ontology_store). Not part of the
    # identity: an entry is named by its ontology identity, whatever directory holds it.
    ontology_store: Optional[Path] = None
    # The workflow to run instead of the configuration's ``system.name`` (a registered system: full, an ablation,
    # few_shot), and, for few_shot, its demonstrations file (each case takes its subset's set). Both are part of the
    # identity (``system``, ``demonstrations``); the configuration's hashes stay the file's.
    system: Optional[str] = None
    demonstrations: Optional[Path] = None

    def __post_init__(self):
        if not isinstance(self.run_id, str) or not _SAFE_NAME.match(self.run_id):
            raise ValueError(f"run_id {self.run_id!r} must be a plain name (letters, digits, '.', '_', '-')")
        for name in ("subsets", "case_ids"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for name in ("config_path", "output_dir", "dataset_root"):
            object.__setattr__(self, name, Path(getattr(self, name)))
        if self.ontology_store is not None:
            object.__setattr__(self, "ontology_store", Path(self.ontology_store))
        if self.protocol is not None and self.protocol not in PROTOCOLS:
            raise ValueError(f"protocol must be one of {PROTOCOLS}")
        if self.input_protocol is not None and self.input_protocol not in INPUT_PROTOCOLS:
            raise ValueError(f"input_protocol must be one of {INPUT_PROTOCOLS}")
        if self.trace is not None and self.trace not in TRACE_MODES:
            raise ValueError(f"trace must be one of {TRACE_MODES}")
        if self.pilot is not None and self.pilot not in PILOTS:
            raise ValueError(f"pilot must be one of {sorted(PILOTS)}")
        if self.limit is not None and self.limit < 1:
            raise ValueError("limit must be a positive number of cases")
        if self.case_timeout_seconds is not None and (isinstance(self.case_timeout_seconds, bool)
                                                      or not self.case_timeout_seconds > 0):
            raise ValueError("case_timeout_seconds must be a positive number of seconds")
        if self.resume and self.dry_run:
            raise ValueError("a dry run is never resumed")
        if self.system is not None:
            from text2shacl.workflows.registry import available_systems
            if self.system not in available_systems():
                raise ValueError(f"system must be one of {', '.join(available_systems())}")
        if self.demonstrations is not None:
            object.__setattr__(self, "demonstrations", Path(self.demonstrations))

    @property
    def run_directory(self) -> Path:
        return self.output_dir / self.run_id

    @property
    def ontology_store_directory(self) -> Path:
        return self.ontology_store if self.ontology_store is not None else self.output_dir / ONTOLOGY_STORE_DIRNAME


@dataclass(frozen=True)
class PlannedCase:
    """One case ready to run: its adaptation, its Text2SHACL RunConfig and request, the preflight's verdict."""

    adapted: AdaptedCase
    run_config: Text2SHACLRunConfig
    request: GenerationRequest
    preflight_error: Optional[Dict[str, str]]

    @property
    def case_id(self) -> str:
        return self.adapted.case_id


@dataclass(frozen=True)
class PreparedRun:
    options: RunOptions
    config: BenchmarkConfig
    protocol: str
    input_protocol: str
    trace_mode: str
    dataset: BenchmarkDataset
    selected: Tuple[str, ...]
    cases: Tuple[PlannedCase, ...]
    repositories: Mapping[str, Mapping[str, Any]]
    completed: Tuple[str, ...]  # resumed: the cases already complete
    # Full-ontology mode: the prepared ontology of each selected dataset (empty in snippet mode).
    ontologies: Mapping[str, Any] = field(default_factory=dict)
    ontology_manifest: Optional[Mapping[str, str]] = None

    @property
    def full_ontology(self) -> bool:
        return self.config.ontology_source == "full"

    def barrier_roots(self) -> List[Path]:
        """What generation may never open besides the dataset's reference material: the published experiment's
        outputs and, in full-ontology mode, the snippet files."""
        roots = [env.REPOSITORY["llm-eval"].path]
        if self.full_ontology:
            roots += list(full_ontology.snippet_paths(self.options.dataset_root, self.ontologies))
        return roots

    def identity(self) -> Dict[str, Any]:
        """What a resumed run must share with the run it resumes."""
        return {"config": {k: v for k, v in self.config.identity().items() if k != "path"},
                "protocol": self.protocol, "input_protocol": self.input_protocol,
                "dataset_commit": self.dataset.audit.commit,
                "framework_commit": self.repositories["framework"]["commit"],
                "system": self.config.system_name, "system_label": self.config.system_label,
                **({"demonstrations": demonstrations_identity(self.config)}
                   if demonstrations_identity(self.config) else {}),
                "selected_ids": list(self.selected),
                # What each role's requests are submitted as (text2shacl.inference.chat_template): with ``auto`` it
                # depends on the framework's registry, not only on the configuration file.
                "chat_template_profiles": chat_template_profiles(self.cases[0].run_config) if self.cases else {},
                **({"ontology_source": "full", "ontology_manifest_sha256": self.ontology_manifest["sha256"],
                    "ontologies": {s: o.identity for s, o in sorted(self.ontologies.items())}}
                   if self.full_ontology else {})}


@dataclass(frozen=True)
class RunSummary:
    run_directory: Path
    status: str
    selected: int
    statuses: Mapping[str, int]
    resumed_complete: int = 0


# -- selection ------------------------------------------------------------------------------------------

def select_ids(dataset: BenchmarkDataset, protocol: str, *, subsets: Sequence[str] = (),
               case_ids: Sequence[str] = (), pilot: Optional[str] = None,
               limit: Optional[int] = None) -> Tuple[str, ...]:
    """The ids to run, in the protocol's order: the protocol's evaluation ids, narrowed to ``subsets``, then to
    ``case_ids`` and/or the ``pilot``'s ids, then the first ``limit``. An unknown subset or id, an id the
    protocol does not evaluate (a one-shot hold-out under ``paper``), an id outside the subsets or an empty
    selection is an error."""
    evaluated = dataset.evaluation_ids(protocol)
    known_subsets = sorted({dataset.subset_of(i) for i in dataset.raw_ids()})
    unknown = [s for s in subsets if s not in known_subsets]
    if unknown:
        raise SelectionError(f"unknown subset(s) {unknown}; the dataset has {known_subsets}")
    wanted = list(case_ids) + list(PILOTS[pilot] if pilot else ())
    raw = set(dataset.raw_ids())
    unknown = [i for i in wanted if i not in raw]
    if unknown:
        raise SelectionError(f"unknown case id(s) {unknown}")
    holdouts = [i for i in wanted if i not in evaluated]
    if holdouts:
        raise SelectionError(f"case id(s) {holdouts} are not evaluated under protocol {protocol!r} "
                             f"(one-shot hold-outs: {list(dataset.one_shot_ids(protocol))})")
    outside = [i for i in wanted if subsets and dataset.subset_of(i) not in subsets]
    if outside:
        raise SelectionError(f"case id(s) {outside} are not in the requested subset(s) {list(subsets)}")
    selected = [i for i in evaluated if (not subsets or dataset.subset_of(i) in subsets)
                and (not wanted or i in wanted)]
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        raise SelectionError("the selection is empty")
    return tuple(selected)


# -- preparation ----------------------------------------------------------------------------------------

def check_repositories() -> Dict[str, Dict[str, Any]]:
    """Every pinned repository's state; the dataset and the framework (generation's inputs) must be present,
    at their commits, clean."""
    states = {r.name: env.repository_state(r) for r in env.REPOSITORIES}
    for name in ("dataset", "framework"):
        state = states[name]
        if not (state["present"] and state["commit_ok"] and state["clean"]):
            raise ExternalRepositoryError(f"{name} ({state['path']}): at {state['commit']}, expected "
                                          f"{state['expected_commit']}, clean {state['clean']}")
    return states


def _trace_config(mode: str, case_directory: Path, capture_model_io: bool,
                  ontology_ref: Optional[str] = None) -> TraceConfig:
    """The case's trace (``cases/<id>/trace``); ``ontology_ref``: the run's ontology copy, relative to the trace
    directory, so the trace references it instead of keeping its own copy."""
    if mode == "OFF":
        return TraceConfig()
    return TraceConfig(level=mode, output_dir=str(case_directory), run_directory=str(case_directory / "trace"),
                       capture_model_io=capture_model_io, layout="run",
                       input_refs={"ontology": ontology_ref} if ontology_ref else {})


def _with_trace_mode(config: BenchmarkConfig, mode: Optional[str]) -> BenchmarkConfig:
    """The configuration with ``tracing.mode`` overridden (recorded in the manifest; the hashes stay the
    file's: tracing never changes what is generated)."""
    if mode is None or mode == config.tracing_mode:
        return config
    text2shacl = dict(config.text2shacl)
    text2shacl["tracing"] = {**dict(text2shacl.get("tracing") or {}), "mode": mode}
    return dataclasses.replace(config, text2shacl=text2shacl)


def _with_system(config: BenchmarkConfig, system: Optional[str], demonstrations: Optional[Path]) -> BenchmarkConfig:
    """The configuration with ``system.name`` (and ``system.demonstrations.file``) overridden, as ``--system`` and
    ``--demonstrations`` ask; recorded in the identity, the hashes staying the file's. Demonstrations belong to
    few_shot alone, which needs them. The result is labelled by its workflow (``_system_labelled``)."""
    if system is not None or demonstrations is not None:
        text2shacl = copy.deepcopy(dict(config.text2shacl))
        section = dict(text2shacl.get("system") or {})
        if system is not None:
            section["name"] = system
        if demonstrations is not None:
            # recorded relative to the repository when inside it (as configured files)
            resolved = demonstrations.resolve()
            section["demonstrations"] = {"file": resolved.relative_to(REPO_ROOT).as_posix()
                                         if resolved.is_relative_to(REPO_ROOT) else str(resolved)}
        text2shacl["system"] = section
        config = dataclasses.replace(config, text2shacl=text2shacl)
        if (config.system_name == "few_shot") != ("demonstrations" in section):
            raise RunError("the few_shot workflow needs demonstrations (--demonstrations or system.demonstrations), "
                           "and only it takes them")
    return _system_labelled(config)


def _system_labelled(config: BenchmarkConfig) -> BenchmarkConfig:
    """The label is the system's name in every output (manifest, resume identity, the official evaluation files): a
    workflow other than full — chosen by ``--system`` or by the configuration's own ``system.name`` — never carries
    full's label. Its label is the configured one followed by ``-<workflow>``, unless the configured one already ends
    so. The configuration file is unchanged."""
    name, label = config.system_name, config.benchmark["system_label"]
    if name == "full" or label.endswith(f"-{name}"):
        return config
    return dataclasses.replace(config, benchmark={**config.benchmark, "system_label": f"{label}-{name}"})


def demonstrations_identity(config: BenchmarkConfig) -> Optional[Dict[str, Any]]:
    """The demonstrations file a few_shot run uses (its path as configured and the SHA-256 of its bytes), else None."""
    demonstrations = ((config.text2shacl.get("system") or {}).get("demonstrations") or {})
    if not demonstrations.get("file"):
        return None
    path = Path(demonstrations["file"])
    path = path if path.is_absolute() else REPO_ROOT / path
    return {"file": demonstrations["file"], "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "set": demonstrations.get("set") or "per subset"}


def plan_case(adapted: AdaptedCase, config: BenchmarkConfig, models=None) -> PlannedCase:
    """The case's Text2SHACL RunConfig and request, checked against the adapted request, and the system's
    preflight (no model call)."""
    request = adapted.request
    run_config = case_run_config(config, constraint=request.constraint, ontology=request.ontology,
                                 supplementary_values=request.supplementary_values, prefixes=request.prefixes,
                                 subset=adapted.subset)
    built = build_generation_request(run_config)
    for name in ("constraint", "ontology", "supplementary_values", "prefixes"):
        if getattr(built, name) != getattr(request, name):
            raise RunError(f"{adapted.case_id}: the run configuration's request differs from the adapted one "
                           f"in {name!r}")
    system = create_system(config.system_name, run_config, models=models)
    try:
        system.preflight(built)
        error = None
    except InvalidRequest as exc:
        error = {"type": "InvalidRequest", "field": exc.field, "message": exc.detail}
    return PlannedCase(adapted=adapted, run_config=run_config, request=built, preflight_error=error)


def prepare_run(options: RunOptions) -> PreparedRun:
    """Every check, in order, before the first write and without any model call: the configuration, the
    repositories, the dataset, the selection, the run directory (new, or a matching resume), every case
    adapted and planned (under the gold barrier)."""
    config = load_benchmark_config(options.config_path)
    protocol = options.protocol or config.protocol
    input_protocol = options.input_protocol or config.input_protocol
    config = _with_trace_mode(config, options.trace)
    config = _with_system(config, options.system, options.demonstrations)
    full = config.ontology_source == "full"
    if full and input_protocol != "text2shacl-native":
        raise RunError(f"full-ontology mode takes input protocol text2shacl-native, not {input_protocol!r} (the paper "
                       f"protocol describes snippet inputs)")
    repositories = check_repositories()
    dataset = load_dataset(options.dataset_root, expected_commit=DATASET_COMMIT)
    selected = select_ids(dataset, protocol, subsets=options.subsets, case_ids=options.case_ids,
                          pilot=options.pilot, limit=options.limit)
    by_id = {case.case_id: case for case in dataset.cases}
    framework = env.REPOSITORY["framework"].path
    ontologies, ontology_manifest = {}, None
    if full:  # loaded (or reused from the store) BEFORE the generation phase: the ontology files stay forbidden in it
        manifest = full_ontology.load_ontology_manifest(config.ontology_manifest, REPO_ROOT)
        ontologies = full_ontology.prepare_full_ontologies(
            manifest, {by_id[i].subset for i in selected}, repo_root=REPO_ROOT,
            store_root=options.ontology_store_directory)
        ontology_manifest = {"path": manifest.path, "sha256": manifest.sha256}
    roots = [env.REPOSITORY["llm-eval"].path]
    if full:
        roots += list(full_ontology.snippet_paths(options.dataset_root, ontologies))
    planned = []
    with barrier.generation_phase(options.dataset_root, extra_roots=roots):
        for case_id in selected:
            case = by_id[case_id]
            if full:
                planned.append(plan_case(full_ontology.adapt_case_full(case, ontologies[case.subset]), config,
                                         options.models))
                continue
            prefixes = None
            if input_protocol == "paper":
                prefixes = paper_prefixes(options.dataset_root, framework, case.subset, case.snippet)
            planned.append(plan_case(adapt_case(case, input_protocol, prefixes), config, options.models))
    if options.models is None and not options.dry_run:
        from text2shacl.runtime.runs import preflight_models

        preflight_models(planned[0].run_config)  # credentials present, local models downloaded (no call)
    prepared = PreparedRun(options=options, config=config, protocol=protocol, input_protocol=input_protocol,
                           trace_mode=config.tracing_mode, dataset=dataset, selected=selected, cases=tuple(planned),
                           repositories=repositories, completed=(), ontologies=ontologies,
                           ontology_manifest=ontology_manifest)
    return dataclasses.replace(prepared, completed=_check_directory(prepared))


def _check_directory(prepared: PreparedRun) -> Tuple[str, ...]:
    directory = prepared.options.run_directory
    if not prepared.options.resume:
        if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
            raise RunDirectoryError(f"{directory} exists and is not empty: choose another run id, or --resume")
        return ()
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise RunDirectoryError(f"--resume: {manifest_path} does not exist")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dry_run"):
        raise RunDirectoryError(f"--resume: {directory} is a dry run")
    previous, current = manifest.get("identity") or {}, prepared.identity()
    differing = identity_differences(previous, current)
    if differing:
        raise RunDirectoryError(f"--resume: the run in {directory} differs in {differing}; nothing was run")
    return tuple(i for i in prepared.selected if case_complete(directory / "cases" / i))


# -- writing --------------------------------------------------------------------------------------------

def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=1) + "\n").encode("utf-8")


def request_record(request: GenerationRequest) -> Dict[str, Any]:
    """The public fields of a GenerationRequest as JSON, every one of them, exactly."""
    record = {}
    for item in dataclasses.fields(GenerationRequest):
        value = getattr(request, item.name)
        if item.name == "supplementary_values":
            value = [{"value": v.value, "rdf_term_kind": v.rdf_term_kind, "datatype": v.datatype} for v in value]
        elif item.name in ("options", "prefixes"):
            value = json_safe(dict(value))
        elif item.name == "target":
            value = json_safe(dataclasses.asdict(value)) if value is not None else None
        record[item.name] = value
    return record


def _models(run_config: Text2SHACLRunConfig) -> Dict[str, Any]:
    """Each agent's resolved model settings (names and parameters; never a credential). The profile each role's
    requests are submitted with is in the identity (``chat_template_profiles``)."""
    return {role: json_safe(dataclasses.asdict(settings)) for role, settings in sorted(run_config.agent_models.items())}


def chat_template_profiles(run_config: Text2SHACLRunConfig) -> Dict[str, str]:
    """Each role's effective chat template profile, the on-demand roles included (part of the run identity)."""
    models = {**run_config.agent_models, **run_config.on_demand_models}
    return {role: settings.effective_chat_template_profile for role, settings in sorted(models.items())}


def identity_differences(previous: Mapping[str, Any], current: Mapping[str, Any]) -> List[str]:
    """The identity keys a resume differs in. One explicit compatibility: a manifest written before chat template
    profiles existed has no ``chat_template_profiles``; its requests were the messages as built — ``multi_system`` for
    every role — so it matches only a run whose every role is ``multi_system``. Every other key (configuration hashes,
    framework and dataset commits, protocols, selected ids, ontologies) is compared exactly as before."""
    differing = sorted(k for k in set(previous) | set(current) if previous.get(k) != current.get(k))
    profiles = current.get("chat_template_profiles")
    if ("chat_template_profiles" in differing and "chat_template_profiles" not in previous
            and isinstance(profiles, Mapping) and all(value == MULTI_SYSTEM for value in profiles.values())):
        differing.remove("chat_template_profiles")
    return differing


LEVEL_BY_TRACE_MODE = persistence.LEVEL_BY_TRACE_MODE


def _ontology_file(prepared: "PreparedRun", planned: PlannedCase) -> Path:
    """The run's single copy of the case's ontology document: ``ontologies/<subset>.ttl`` in full-ontology
    mode, ``ontologies/sha256-<digest>.ttl`` for a snippet; written once, rewritten only if its bytes differ."""
    if prepared.full_ontology:
        return _shared_ontology_files(prepared)[planned.adapted.subset]
    data = planned.request.ontology.encode("utf-8")
    path = prepared.options.run_directory / "ontologies" / f"sha256-{hashlib.sha256(data).hexdigest()}.ttl"
    if not (path.is_file() and path.read_bytes() == data):
        path.parent.mkdir(parents=True, exist_ok=True)
        write_bytes_atomic(str(path), data)
    return path


def case_request_record(planned: PlannedCase, ontology_ref: str) -> Dict[str, Any]:
    """The persisted request of a case: every public request field, the ontology by reference (``ontology_ref``,
    relative to the run directory), SHA-256 and size instead of its text, and the adaptation audit."""
    record = request_record(planned.request)
    data = planned.request.ontology.encode("utf-8")
    record["ontology"] = {"ref": ontology_ref, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    return {"id": planned.case_id, "subset": planned.adapted.subset,
            "request_sha256": hashlib.sha256(_canonical(request_record(planned.request))).hexdigest(),
            "request": record, "adaptation_audit": audit_record(planned.adapted)}


def _shared_ontology_files(prepared: PreparedRun) -> Dict[str, Path]:
    """Full-ontology mode: ``ontologies/<subset>.ttl`` in the run directory, the document each case carries
    (written once per run; rewritten only if its bytes differ)."""
    files = {}
    for subset, ontology in sorted(prepared.ontologies.items()):
        path = prepared.options.run_directory / "ontologies" / f"{subset}.ttl"
        data = ontology.document_text.encode("utf-8")
        if not (path.is_file() and path.read_bytes() == data):
            path.parent.mkdir(parents=True, exist_ok=True)
            write_bytes_atomic(str(path), data)
        files[subset] = path
    return files


def _plan_record(planned: PlannedCase) -> Dict[str, Any]:
    audit = audit_record(planned.adapted)
    return {"id": planned.case_id, "subset": planned.adapted.subset,
            "request_sha256": hashlib.sha256(_canonical(request_record(planned.request))).hexdigest(),
            "constraint_sha256": audit["constraint_sha256"], "ontology_sha256": audit["ontology_sha256"],
            "supplementary_values": len(planned.request.supplementary_values),
            "prefixes": dict(planned.request.prefixes),
            "withheld_fields": len(audit["withheld_fields"]), "preflight_error": planned.preflight_error}


def dry_run_plan(prepared: PreparedRun) -> Dict[str, Any]:
    """The run's deterministic plan: no timestamp, no run id, no machine path — two dry runs on the same
    checkout produce the same bytes."""
    first = prepared.cases[0].run_config
    return {"benchmark": BENCHMARK, "identity": prepared.identity(),
            "config_file_sha256": prepared.config.file_sha256, "trace_mode": prepared.trace_mode,
            "ids": _ids(prepared), "models": _models(first),
            "one_shot": _one_shot(prepared), "cases": [_plan_record(p) for p in prepared.cases]}


def _ids(prepared: PreparedRun) -> Dict[str, Any]:
    dataset, protocol = prepared.dataset, prepared.protocol
    return {"raw": list(dataset.raw_ids()), "one_shot_holdouts": list(dataset.one_shot_ids(protocol)),
            "evaluation": list(dataset.evaluation_ids(protocol)), "selected": list(prepared.selected),
            "counts": {"raw": len(dataset.raw_ids()), "one_shot_holdouts": len(dataset.one_shot_ids(protocol)),
                       "evaluation": len(dataset.evaluation_ids(protocol)), "selected": len(prepared.selected)}}


def _one_shot(prepared: PreparedRun) -> Dict[str, Any]:
    return {"mode": "zero-shot", "one_shot_holdout": prepared.protocol == "paper",
            "one_shot_exposed_to_translator": False,
            "hidden_channels": {"domain_context": None, "shacl_generation_guidance": None}}


class _Manifest:
    def __init__(self, prepared: PreparedRun, path: Path, started_at: str):
        self.path, options = path, prepared.options
        self.data: Dict[str, Any] = {
            "manifest_version": MANIFEST_VERSION, "benchmark": BENCHMARK, "run_id": options.run_id,
            "dry_run": options.dry_run, "status": "running", "started_at": started_at, "finished_at": None,
            "resumed": [] if not options.resume else None,
            "identity": prepared.identity(),
            "config": {**prepared.config.identity(), "normalized": prepared.config.normalized(),
                       "overrides": {"trace": options.trace} if options.trace else {}},
            "system": {"name": prepared.config.system_name, "label": prepared.config.system_label,
                       "trace_mode": prepared.trace_mode, "models": _models(prepared.cases[0].run_config)},
            "protocol": prepared.protocol, "input_protocol": prepared.input_protocol,
            "one_shot": _one_shot(prepared),
            "ids": _ids(prepared),
            "selection": {"subsets": list(options.subsets) or None, "case_ids": list(options.case_ids) or None,
                          "pilot": options.pilot, "limit": options.limit},
            "seeds": {"generation_temperature": "per model settings (frozen config)",
                      "aser": dict(prepared.config.benchmark["aser"])},
            "dataset": {"commit": prepared.dataset.audit.commit,
                        "files_read": [{"path": f.path, "sha256": f.sha256, "records": f.records}
                                       for f in prepared.dataset.audit.files_read]},
            "environment": {"repositories": dict(prepared.repositories), "text2shacl": env.text2shacl_state(),
                            "python": platform.python_version(), "probe": env.probe()},
            "gold_barrier": {"forbidden_prefixes": [env.display_path(Path(p)) for p in barrier.forbidden_prefixes(
                prepared.options.dataset_root, prepared.barrier_roots())], "refused_opens": []},
            "metric_provenance": METRICS,
            "harness": {"case_timeout_seconds": options.case_timeout_seconds},
            "counts": {}, "interruption": None,
            "artifacts": {"predictions": "predictions.jsonl", "results": "results.jsonl", "cases": "cases/<id>/"},
        }
        if prepared.full_ontology:
            self.data["ontology"] = {"source": "full", "manifest": dict(prepared.ontology_manifest),
                                     "datasets": [o.record() for _, o in sorted(prepared.ontologies.items())]}
        self.data["artifacts"]["ontologies"] = ("ontologies/<subset>.ttl" if prepared.full_ontology
                                                else "ontologies/sha256-<digest>.ttl")
        # The cases are the public projection (``cases/<id>/``); the private record format is not theirs.
        self.data["persistence"] = {"level": LEVEL_BY_TRACE_MODE[prepared.trace_mode]}
        if options.resume:
            previous = json.loads(path.read_text(encoding="utf-8"))
            self.data["started_at"] = previous.get("started_at")
            self.data["resumed"] = list(previous.get("resumed") or []) + [{
                "at": started_at, "already_complete": len(prepared.completed),
                "previous_status": previous.get("status")}]
        self.write()

    def update(self, **values):
        self.data.update(values)
        self.write()

    def write(self):
        self.data["gold_barrier"]["refused_opens"] = list(barrier.refused_opens())
        write_json_atomic(str(self.path), self.data)


# -- execution ------------------------------------------------------------------------------------------

def _generate(planned: PlannedCase, config: BenchmarkConfig, directory: Path, run_id: str,
              models=None, ontology_ref: Optional[str] = None) -> GenerationResult:
    system = create_system(config.system_name, planned.run_config, models=models,
                           run_id_factory=lambda: f"{run_id}--{planned.case_id}",
                           trace_config=_trace_config(planned.run_config.tracing.mode, directory,
                                                      planned.run_config.tracing.capture_model_io, ontology_ref))
    result = system.generate(planned.request)
    if not isinstance(result, GenerationResult):
        raise TypeError(f"generate returned a {type(result).__name__}, not a GenerationResult")
    return result


class CaseTimeout(BaseException):
    """The harness's wall-clock guard fired. A BaseException, so no ``except Exception`` inside Text2SHACL or a provider client
    can swallow it and retry; ``run_case`` alone catches it and records the case FAILED."""


class _CaseDeadline:
    """SIGALRM after ``seconds`` raises CaseTimeout in the main thread; elsewhere (or None) no guard."""

    def __init__(self, seconds: Optional[float]):
        self.seconds = seconds if seconds and threading.current_thread() is threading.main_thread() else None

    def _fire(self, signum, frame):
        raise CaseTimeout(f"case exceeded the harness wall-clock guard of {self.seconds} s")

    def __enter__(self):
        if self.seconds:
            self._previous = signal.signal(signal.SIGALRM, self._fire)
            signal.setitimer(signal.ITIMER_REAL, float(self.seconds))
        return self

    def __exit__(self, *exc):
        if self.seconds:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, self._previous)
        return False


def _private_campaign(directory):
    try:
        return resolve_run(directory).state_dir
    except persistence.PersistenceError:
        return create_run(directory, directory.name, 'benchmark', adopt=True).state_dir


def case_complete(directory):
    if not (directory / 'result.json').is_file():
        return False
    try:
        result = persistence.load_case_result(str(directory))
    except (persistence.PersistenceError, OSError, ValueError) as exc:
        raise RunError(f"{directory.name}: inconsistent case: {exc}") from exc
    return result.get('status') in ('READY', 'REVIEW_REQUIRED', 'FAILED') and result.get('terminal', True) is True


def run_case(prepared: PreparedRun, planned: PlannedCase) -> Dict[str, Any]:
    """One case, its run record written (result.json last); its results record."""
    options = prepared.options
    directory = _private_campaign(options.run_directory) / "cases" / planned.case_id
    directory.mkdir(parents=True, exist_ok=True)
    ontology = _ontology_file(prepared, planned)
    ontology_ref = ontology.relative_to(options.run_directory).as_posix()
    started_at, start = _timestamp(), time.monotonic()
    result, error = None, planned.preflight_error
    if error is None:
        try:
            with barrier.generation_phase(options.dataset_root, extra_roots=prepared.barrier_roots()):
                with _CaseDeadline(options.case_timeout_seconds):
                    result = _generate(planned, prepared.config, directory, options.run_id, options.models,
                                       ontology_ref=os.path.relpath(ontology, directory / "trace"))
        except (Exception, CaseTimeout) as exc:  # KeyboardInterrupt and SystemExit are not Exceptions: they stop the run
            error = {"type": type(exc).__name__, "message": str(exc)[:2000]}
    finished_at, duration = _timestamp(), round(time.monotonic() - start, 3)
    shape = result.shape if result is not None and result.status != "FAILED" and result.shape.strip() else None
    details = dict(result.details) if result is not None else {}
    contributions = list(details.get("contributions") or [])
    record = {
        "id": planned.case_id, "subset": planned.adapted.subset,
        "status": result.status if result is not None else "FAILED",
        "valid": bool(result.valid) if result is not None else False,
        "review_required": bool(result.review_required) if result is not None else False,
        "artifact_valid": result.artifact_valid if result is not None else None,
        "document_complete": bool(result.document_complete) if result is not None else False,
        "review_reasons": json_safe(list(result.review_reasons)) if result is not None else [],
        "contributions": [{k: c.get(k) for k in ("constraint_id", "status", "included")} for c in contributions
                          if isinstance(c, Mapping)],
        "system_error": json_safe(details.get("system_error")),
        "error": error,
        "output_shacl_sha256": _sha256(shape) if shape is not None else None,
        "output_shacl_bytes": len(shape.encode("utf-8")) if shape is not None else None,
        "system": prepared.config.system_name, "system_label": prepared.config.system_label,
        "input_protocol": prepared.input_protocol,
        "request_sha256": hashlib.sha256(_canonical(request_record(planned.request))).hexdigest(),
        "ontology_ref": ontology_ref,
        "started_at": started_at, "finished_at": finished_at, "duration_seconds": duration,
        "telemetry": telemetry.summarize(directory / "trace" / "events.jsonl"),
    }
    persistence.write_case_records(str(directory), level="full", request=case_request_record(planned, ontology_ref),
                                   result=record, shape=shape, details=details)
    canonical = projection.read_case(directory)
    canonical.config = resolved_config(planned.run_config)
    projection.write_export(options.run_directory / 'cases' / planned.case_id,
        projection.export_case(canonical, level=planned.run_config.tracing.mode,
            capture_model_io=planned.run_config.tracing.capture_model_io,
            identity_map={os.path.relpath(ontology, directory / 'trace'):
                          os.path.relpath(ontology, options.run_directory / 'cases' / planned.case_id / 'trace')}), replace=True)
    return record


def _abandon_incomplete(prepared: PreparedRun) -> List[str]:
    """Move every selected case directory without result.json to ``abandoned/<id>-<n>`` (kept, never
    deleted); the case then runs again from scratch."""
    moved = []
    for case_id in prepared.selected:
        directory = prepared.options.run_directory / "cases" / case_id
        private_root = _private_campaign(prepared.options.run_directory)
        private_case = private_root / 'cases' / case_id
        if (directory.is_dir() or private_case.is_dir()) and not case_complete(directory):
            target_root = private_root / "abandoned"
            target_root.mkdir(exist_ok=True)
            n = 1
            while (target_root / f"{case_id}-{n}").exists():
                n += 1
            target = target_root / f"{case_id}-{n}"
            if private_case.is_dir():
                shutil.move(str(private_case), str(target))
                if directory.is_dir():
                    shutil.move(str(directory), str(target / 'public_snapshot'))
            else:
                shutil.move(str(directory), str(target))
            moved.append(case_id)
    return moved


def compact(run_directory: Path, selected: Sequence[str]) -> Tuple[List[Dict], List[Dict]]:
    """predictions.jsonl (the official evaluators' input: {"id", "output_shacl"}) and results.jsonl (each case's
    functional record, without its ``details``) rebuilt from ``cases/`` (each selected id exactly once, selection
    order), written atomically. Raises RunError when a case is incomplete or inconsistent."""
    predictions, results = [], []
    for case_id in selected:
        directory = run_directory / "cases" / case_id
        if not (directory / "result.json").is_file():
            raise RunError(f"{case_id}: not complete (no result.json)")
        if not case_complete(directory):
            raise RunError(f"{case_id}: not complete (nonterminal canonical state)")
        result = persistence.load_case_result(str(directory))
        if result.get("id") != case_id:
            raise RunError(f"{case_id}: its result names another id")
        shape_file = directory / "shapes.ttl"
        shape = shape_file.read_text(encoding="utf-8") if shape_file.is_file() else None
        if shape == "" or (shape is None) != (result["output_shacl_sha256"] is None) or \
                (shape is not None and _sha256(shape) != result["output_shacl_sha256"]):
            raise RunError(f"{case_id}: shapes.ttl and result disagree on the output")
        predictions.append({"id": case_id, "output_shacl": shape})
        results.append({k: v for k, v in result.items() if k != "details"})
    for name, rows in (("predictions", predictions), ("results", results)):
        write_bytes_atomic(str(run_directory / f"{name}.jsonl"),
                           "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8"))
    return predictions, results


def execute_run(prepared: PreparedRun) -> RunSummary:
    """Run every selected case not yet complete, in order; then compact. On KeyboardInterrupt or SystemExit
    the manifest says ``interrupted`` (with the case) and the interruption is raised again."""
    options = prepared.options
    directory = options.run_directory
    directory.mkdir(parents=True, exist_ok=True)
    started_at = _timestamp()
    _private_campaign(directory)
    manifest = _Manifest(prepared, directory / "manifest.json", started_at)
    if options.dry_run:
        for planned in prepared.cases:
            case_directory = directory / "cases" / planned.case_id
            case_directory.mkdir(parents=True, exist_ok=True)
            ontology_ref = _ontology_file(prepared, planned).relative_to(directory).as_posix()
            write_json_atomic(str(case_directory / "request.json"), case_request_record(planned, ontology_ref))
        write_bytes_atomic(str(directory / "dry_run.json"), _json_bytes(dry_run_plan(prepared)))
        manifest.update(status="dry_run", finished_at=_timestamp(),
                        counts={"planned": len(prepared.cases),
                                "preflight_errors": sum(1 for p in prepared.cases if p.preflight_error)})
        return RunSummary(run_directory=directory, status="dry_run", selected=len(prepared.cases), statuses={})
    abandoned = _abandon_incomplete(prepared) if options.resume else []
    if abandoned:
        private = _private_campaign(directory)
        write_json_atomic(str(private / 'abandoned_references.json'), {'abandoned': abandoned})
    done = set(prepared.completed)
    current = None
    try:
        for planned in prepared.cases:
            if planned.case_id in done:
                continue
            current = planned.case_id
            record = run_case(prepared, planned)
            done.add(planned.case_id)
            counts = manifest.data.setdefault("counts", {})
            counts[record["status"]] = counts.get(record["status"], 0) + 1
            manifest.update(counts={**counts, "complete": len(done), "pending": len(prepared.selected) - len(done)})
        current = None
        _, results = compact(directory, prepared.selected)
    except BaseException as exc:
        manifest.update(status="interrupted", finished_at=_timestamp(),
                        interruption={"type": type(exc).__name__, "message": str(exc)[:2000], "case_id": current})
        raise
    statuses = {s: sum(1 for r in results if r["status"] == s) for s in ("READY", "REVIEW_REQUIRED", "FAILED")}
    manifest.update(status="completed", finished_at=_timestamp(),
                    counts={**statuses, "complete": len(results), "pending": 0})
    return RunSummary(run_directory=directory, status="completed", selected=len(prepared.selected),
                      statuses=statuses, resumed_complete=len(prepared.completed))


def run(options: RunOptions) -> RunSummary:
    return execute_run(prepare_run(options))


# -- command line ---------------------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m evaluation.nl2shacl.runner",
                                     description="Run NL2SHACL-Bench cases through Text2SHACL under the frozen "
                                                 "benchmark configuration (generation only).")
    parser.add_argument("--run-id", required=True, help="the run's name (its directory under --output-dir)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="the frozen benchmark configuration")
    parser.add_argument("--protocol", choices=PROTOCOLS, default=None, help="default: the configuration's")
    parser.add_argument("--input-protocol", choices=INPUT_PROTOCOLS, default=None,
                        help="default: the configuration's")
    parser.add_argument("--subset", dest="subsets", action="extend", nargs="+", default=[], metavar="SUBSET")
    parser.add_argument("--case-id", dest="case_ids", action="extend", nargs="+", default=[], metavar="ID")
    parser.add_argument("--pilot", choices=sorted(PILOTS), default=None, help="a fixed pilot selection")
    parser.add_argument("--limit", type=int, default=None, help="only the first N selected cases")
    parser.add_argument("--resume", action="store_true", help="continue the run in --run-id (same identity)")
    parser.add_argument("--trace", choices=TRACE_MODES, default=None, help="override tracing.mode")
    parser.add_argument("--dry-run", action="store_true", help="plan and write the inputs; no model call")
    parser.add_argument("--case-timeout-seconds", type=float, default=None,
                        help="harness wall-clock guard per case (FAILED, error CaseTimeout); default none")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--ontology-store", type=Path, default=None,
                        help="full-ontology mode: the persistent ontology store (default <output-dir>/"
                             f"{ONTOLOGY_STORE_DIRNAME})")
    parser.add_argument("--system", default=None,
                        help="the workflow to run instead of the configuration's system.name (full, an ablation, "
                             "few_shot)")
    parser.add_argument("--demonstrations", type=Path, default=None,
                        help="few_shot only: the demonstrations file (each case uses its ontology's set)")
    parser.add_argument("--env-file", type=Path, default=REPO_ROOT / ".env",
                        help="environment file for credentials, never overriding the process environment")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.env_file.is_file() and not args.dry_run:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=args.env_file, override=False)
    try:
        options = RunOptions(run_id=args.run_id, config_path=args.config, protocol=args.protocol,
                             input_protocol=args.input_protocol, subsets=tuple(args.subsets),
                             case_ids=tuple(args.case_ids), pilot=args.pilot, limit=args.limit, resume=args.resume,
                             trace=args.trace, dry_run=args.dry_run, output_dir=args.output_dir,
                             case_timeout_seconds=args.case_timeout_seconds, ontology_store=args.ontology_store,
                             system=args.system, demonstrations=args.demonstrations)
        prepared = prepare_run(options)
    except Exception as exc:  # a preflight check: nothing written, no model called
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"{BENCHMARK}: {len(prepared.selected)} case(s), protocol {prepared.protocol}, input "
          f"{prepared.input_protocol}, {prepared.config.system_label} ({prepared.config.system_name}), trace "
          f"{prepared.trace_mode}{', dry run' if options.dry_run else ''}"
          f"{f', resuming ({len(prepared.completed)} complete)' if options.resume else ''} -> "
          f"{options.run_directory}")
    try:
        summary = execute_run(prepared)
    except KeyboardInterrupt:
        print(f"interrupted; resume with --resume --run-id {options.run_id}", file=sys.stderr)
        return 130
    except RunError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"{summary.status}: {dict(summary.statuses) or summary.selected} -> {summary.run_directory}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
