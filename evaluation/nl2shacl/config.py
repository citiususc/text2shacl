"""The frozen benchmark configuration (``evaluation/nl2shacl/nl2shacl.yaml``).

One YAML file, two sections, hashed together:

* ``text2shacl``: a Text2SHACL run configuration without ``input`` — validated by Text2SHACL's
  own parser (``text2shacl.config.parse_run_config``) for every case, with that
  case's input added (``case_run_config``): the system is then built by the
  canonical ``create_system(name, run_config)`` and the request by
  ``build_generation_request``, never from implicit defaults;
* ``benchmark``: the evaluation protocol, the input protocol, the system label
  and the metric settings (structural list normalization, ASER, LER).

``file_sha256`` is the SHA-256 of the file's bytes; ``normalized_sha256`` the
SHA-256 of its canonical JSON (comments and layout do not matter). A run
records both and never resumes under another configuration.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import yaml

from evaluation.nl2shacl.dataset import PROTOCOLS
from evaluation.nl2shacl.ontology_adapter import INPUT_PROTOCOLS
from text2shacl.config import RunConfig, RunConfigError, parse_run_config
from text2shacl.config.schema import SUPPLEMENTARY_DATATYPES

REPO_ROOT = Path(__file__).resolve().parents[2]
# The one canonical profile: full ontologies. Snippet inputs remain a mode of the runner (``ontology_source:
# snippet``), configured explicitly; no second profile is kept for it.
DEFAULT_CONFIG = REPO_ROOT / "evaluation" / "nl2shacl" / "nl2shacl.yaml"
_BENCHMARK_KEYS = {"name", "protocol", "input_protocol", "system_label", "structural", "aser", "ler"}
# Optional: absent means the historical snippet inputs (every configuration written before 2026-12-03).
_OPTIONAL_BENCHMARK_KEYS = {"ontology_source", "ontology_manifest"}
ONTOLOGY_SOURCES = ("snippet", "full")
_STRUCTURAL_KEYS = {"normalize_rdf_lists"}
_ASER_KEYS = {"scale", "batch_size", "seed"}
_LER_KEYS = {"prover_time_limit_seconds", "process_timeout_seconds"}
# A supplementary value's datatype name -> the IRI the run configuration takes.
_DATATYPE_IRIS = {name: iri for iri, name in SUPPLEMENTARY_DATATYPES.items()}


class BenchmarkConfigError(ValueError):
    """The benchmark configuration is missing, malformed or incomplete."""


@dataclass(frozen=True)
class BenchmarkConfig:
    path: str
    file_bytes: int
    file_sha256: str
    normalized_sha256: str
    text2shacl: Mapping[str, Any]
    benchmark: Mapping[str, Any]

    @property
    def protocol(self) -> str:
        return self.benchmark["protocol"]

    @property
    def input_protocol(self) -> str:
        return self.benchmark["input_protocol"]

    @property
    def system_label(self) -> str:
        return self.benchmark["system_label"]

    @property
    def ontology_source(self) -> str:
        """``snippet`` (historical; the default of a configuration without the key) or ``full``."""
        return self.benchmark.get("ontology_source", "snippet")

    @property
    def ontology_manifest(self) -> Optional[Path]:
        value = self.benchmark.get("ontology_manifest")
        return REPO_ROOT / value if value else None

    @property
    def system_name(self) -> str:
        return self.text2shacl["system"]["name"]

    @property
    def tracing_mode(self) -> str:
        return (self.text2shacl.get("tracing") or {}).get("mode", "SUMMARY")

    def identity(self) -> Dict[str, Any]:
        return {"path": self.path, "file_bytes": self.file_bytes, "file_sha256": self.file_sha256,
                "normalized_sha256": self.normalized_sha256}

    def normalized(self) -> Dict[str, Any]:
        return {"text2shacl": copy.deepcopy(dict(self.text2shacl)), "benchmark": copy.deepcopy(dict(self.benchmark))}


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def load_benchmark_config(path: Path = DEFAULT_CONFIG) -> BenchmarkConfig:
    """The configuration at ``path``, checked: both sections present, the benchmark section complete, and the
    ``text2shacl`` section a valid Text2SHACL run configuration for a probe input."""
    path = Path(path)
    if not path.is_file():
        raise BenchmarkConfigError(f"benchmark configuration not found: {path}")
    data = path.read_bytes()
    document = yaml.safe_load(data.decode("utf-8"))
    if not isinstance(document, dict) or set(document) != {"text2shacl", "benchmark"}:
        raise BenchmarkConfigError(f"{path}: exactly the sections 'text2shacl' and 'benchmark' are expected")
    text2shacl, benchmark = document["text2shacl"], document["benchmark"]
    if not isinstance(text2shacl, dict) or "input" in text2shacl:
        raise BenchmarkConfigError(f"{path}: 'text2shacl' is a Text2SHACL run configuration without 'input' (each case "
                                   f"supplies its own)")
    if not isinstance(benchmark, dict) or not _BENCHMARK_KEYS <= set(benchmark) <= \
            _BENCHMARK_KEYS | _OPTIONAL_BENCHMARK_KEYS:
        raise BenchmarkConfigError(f"{path}: 'benchmark' needs exactly {sorted(_BENCHMARK_KEYS)} (optionally "
                                   f"{sorted(_OPTIONAL_BENCHMARK_KEYS)})")
    source = benchmark.get("ontology_source", "snippet")
    if source not in ONTOLOGY_SOURCES:
        raise BenchmarkConfigError(f"{path}: benchmark.ontology_source must be one of {ONTOLOGY_SOURCES}")
    manifest = benchmark.get("ontology_manifest")
    if source == "full":
        if not isinstance(manifest, str) or not manifest or Path(manifest).is_absolute():
            raise BenchmarkConfigError(f"{path}: ontology_source full needs ontology_manifest, a path relative to "
                                       f"the repository root")
        if not (REPO_ROOT / manifest).is_file():
            raise BenchmarkConfigError(f"{path}: ontology manifest not found: {manifest}")
        if benchmark["input_protocol"] != "text2shacl-native":
            raise BenchmarkConfigError(f"{path}: ontology_source full takes input_protocol text2shacl-native (the paper "
                                       f"protocol describes snippet inputs)")
    elif manifest is not None:
        raise BenchmarkConfigError(f"{path}: ontology_manifest is only meaningful with ontology_source full")
    if benchmark["protocol"] not in PROTOCOLS:
        raise BenchmarkConfigError(f"{path}: benchmark.protocol must be one of {PROTOCOLS}")
    if benchmark["input_protocol"] not in INPUT_PROTOCOLS:
        raise BenchmarkConfigError(f"{path}: benchmark.input_protocol must be one of {INPUT_PROTOCOLS}")
    if set(benchmark["structural"]) != _STRUCTURAL_KEYS or \
            not isinstance(benchmark["structural"]["normalize_rdf_lists"], bool):
        raise BenchmarkConfigError(f"{path}: benchmark.structural needs a boolean normalize_rdf_lists")
    if set(benchmark["aser"]) != _ASER_KEYS or set(benchmark["ler"]) != _LER_KEYS:
        raise BenchmarkConfigError(f"{path}: benchmark.aser needs {sorted(_ASER_KEYS)} and benchmark.ler "
                                   f"{sorted(_LER_KEYS)}")
    for section in ("system", "inference", "validation", "tracing", "generation"):
        if section not in text2shacl:
            raise BenchmarkConfigError(f"{path}: text2shacl.{section} must be written out (no implicit default)")
    config = BenchmarkConfig(path=_display(path), file_bytes=len(data), file_sha256=hashlib.sha256(data).hexdigest(),
                             normalized_sha256=hashlib.sha256(_canonical(document)).hexdigest(), text2shacl=text2shacl,
                             benchmark=benchmark)
    try:  # the text2shacl section is a valid Text2SHACL run configuration
        case_run_config(config, constraint="probe", ontology="<urn:probe> <urn:probe> <urn:probe> .")
    except RunConfigError as exc:
        raise BenchmarkConfigError(f"{path}: text2shacl: {exc}") from exc
    return config


def case_run_config(config: BenchmarkConfig, *, constraint: str, ontology: str, supplementary_values=(),
                    prefixes: Optional[Mapping[str, str]] = None, subset: Optional[str] = None) -> RunConfig:
    """The Text2SHACL RunConfig of one case: the frozen ``text2shacl`` section plus the case's input (and, under the
    paper input protocol, its prefixes). A configuration with ``system.demonstrations`` (the few_shot workflow) and no
    ``set`` takes the case's ``subset`` as its set: the evaluated ontology's demonstrations, never another's."""
    document = copy.deepcopy(dict(config.text2shacl))
    demonstrations = (document.get("system") or {}).get("demonstrations")
    if isinstance(demonstrations, dict) and demonstrations.get("set") is None and subset is not None:
        document["system"] = {**document["system"], "demonstrations": {**demonstrations, "set": subset}}
    document["input"] = {"constraint": constraint, "ontology": ontology,
                         "supplementary_values": [_value(v) for v in supplementary_values]}
    generation = dict(document.get("generation") or {})
    generation["prefixes"] = {**dict(generation.get("prefixes") or {}), **dict(prefixes or {})}
    document["generation"] = generation
    return parse_run_config(document, base_dir=str(REPO_ROOT), config_path=None)


def _value(value) -> Dict[str, Any]:
    item = {"value": value.value, "rdf_term_kind": value.rdf_term_kind}
    if value.datatype is not None:
        item["datatype"] = _DATATYPE_IRIS[value.datatype]
    return item


def _display(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())
