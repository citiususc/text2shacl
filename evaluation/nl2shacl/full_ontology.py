"""Full-ontology inputs for NL2SHACL-Bench: each case's request carries its dataset's whole ontology.

The intended mode for new campaigns (``benchmark.ontology_source: full``). The historical mode, the case's
ontology snippet adapted to Turtle (``ontology_adapter``), stays available, explicitly, with
``ontology_source: snippet`` (a configuration without the key means snippet, the historical default).

Per dataset, the configuration's ontology manifest (``benchmark.ontology_manifest``; in the canonical configuration,
``evaluation/nl2shacl/ontologies/manifest.json``) pins the files (paths relative to the repository root, SHA-256 and
format each), the import policy and local import map, a status and the known limitations:

* ``verified`` / ``usable_with_limitations``: loaded (``text2shacl.ontology.loader``), prepared once into the persistent
  ontology store (``text2shacl.ontology.store``: the canonical Turtle document, its parse and its catalog);
* ``blocked``: never loaded; a run selecting one of its cases is refused (``BlockedDatasetError``).

Nothing is ever replaced silently: a pinned file whose bytes changed, a missing file or a load error stops the run.
There is no fallback to snippets. Loading happens before the gold barrier's generation phase; during it the
ontology directories stay forbidden and, in this mode, so do the snippet files.

What a case's request carries in this mode: the description and the canonical document of its dataset's ontology,
nothing else — no snippet field, no snippet value (``supplementary_values`` empty) and no snippet-filtered prefix
block (``prefixes`` empty: Text2SHACL derives its prefixes from the ontology). ``adapt_case_full`` never reads
``case.snippet``; the anti-contamination tests replace the snippets and compare the requests.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from evaluation.nl2shacl.adapter import AdaptedCase, CaseAudit, FullOntologyAudit
from evaluation.nl2shacl.dataset import BenchmarkCase
from text2shacl.workflows import GenerationRequest
# The manifest itself is the installable package's (text2shacl.ontology.manifest): re-exported here
# unchanged for the benchmark runner and the retrieval evaluations.
from text2shacl.ontology.manifest import (
    ACCEPTED_MANIFEST_VERSIONS, MANIFEST_VERSION, STATUSES, USABLE, DatasetOntology, OntologyManifest,
    OntologyManifestError, _canonical, _display, _sha256_file, load_ontology_manifest, verify_files)

ONTOLOGY_SOURCES = ("snippet", "full")
__all__ = ["ACCEPTED_MANIFEST_VERSIONS", "MANIFEST_VERSION", "ONTOLOGY_SOURCES", "STATUSES", "USABLE",
           "INLINE_FILENAME", "INLINE_FORMAT", "BlockedDatasetError", "DatasetOntology", "FullOntology",
           "OntologyManifest", "OntologyManifestError", "_canonical", "_display", "_sha256_file", "adapt_case_full",
           "check_selection", "load_ontology_manifest", "prepare_full_ontologies", "snippet_paths", "verify_files"]

# How the runner gives the document to Text2SHACL: inline run-configuration content, which Text2SHACL parses as Turtle
# under this file name (text2shacl.config.loader._ontology_syntax). The shared parse is keyed by both.
INLINE_FILENAME, INLINE_FORMAT = "ontology.ttl", "turtle"


class BlockedDatasetError(RuntimeError):
    """A selected case belongs to a dataset whose ontology is blocked."""


@dataclass(frozen=True)
class FullOntology:
    """A dataset's ontology, prepared for the run: the canonical document every case of the dataset carries."""

    dataset: str
    entry: DatasetOntology
    identity: str
    document_text: str
    document_sha256: str
    store_directory: str
    reused: bool
    rebuilt_reason: Optional[str]
    loader_manifest: Mapping[str, Any] = field(compare=False)

    def record(self) -> Dict[str, Any]:
        """JSON for the run manifest (no document body)."""
        imports = list(self.loader_manifest.get("imports") or [])
        return {"dataset": self.dataset, "status": self.entry.status, "identity": self.identity,
                "document_sha256": self.document_sha256, "document_bytes": len(self.document_text.encode("utf-8")),
                "manifest_entry_sha256": self.entry.entry_sha256, "version": self.entry.version,
                "provenance": self.entry.provenance, "limitations": list(self.entry.limitations),
                "files": [{"path": d["path"], "sha256": d["sha256"], "format": d["format"]}
                          for d in self.entry.documents],
                "imports": imports,
                "complete": self.loader_manifest.get("complete"),
                "store": {"directory": self.store_directory, "reused": self.reused,
                          "rebuilt_reason": self.rebuilt_reason}}


def check_selection(manifest: OntologyManifest, subsets: Iterable[str]) -> None:
    """Refuse a selection touching a blocked (or unknown) dataset, before anything is loaded."""
    blocked = sorted({s for s in subsets if manifest.entry(s).status == "blocked"})
    if blocked:
        reasons = "; ".join(f"{s}: {manifest.entry(s).limitations[0]}" for s in blocked)
        raise BlockedDatasetError(f"full-ontology mode: dataset(s) {blocked} are blocked in {manifest.path} "
                                  f"({reasons}). Select other subsets, or run the historical snippet mode "
                                  f"explicitly.")


def prepare_full_ontologies(manifest: OntologyManifest, subsets: Iterable[str], *, repo_root: Path,
                            store_root: Path) -> Dict[str, FullOntology]:
    """Load (or reuse from the store) the ontology of every selected dataset and register its parse as the
    process's shared parse of the inline document. Call before the generation phase."""
    from text2shacl.ontology.store import OntologyStore

    subsets = sorted(set(subsets))
    check_selection(manifest, subsets)
    store = OntologyStore(store_root)
    prepared = {}
    for subset in subsets:
        entry = manifest.entry(subset)
        verify_files(entry, repo_root)
        ready = store.prepare(entry.spec(repo_root))
        ready.register_shared(INLINE_FILENAME, INLINE_FORMAT)
        prepared[subset] = FullOntology(
            dataset=subset, entry=entry, identity=ready.identity, document_text=ready.document_text,
            document_sha256=hashlib.sha256(ready.document_text.encode("utf-8")).hexdigest(),
            store_directory=_display(Path(ready.directory), repo_root), reused=ready.reused,
            rebuilt_reason=ready.rebuilt_reason, loader_manifest=dict(ready.manifest.get("loader") or {}))
    return prepared


def adapt_case_full(case: BenchmarkCase, ontology: FullOntology) -> AdaptedCase:
    """``case`` as a GenerationRequest: its description and its dataset's whole ontology. The snippet is not read."""
    if ontology.dataset != case.subset:
        raise ValueError(f"{case.case_id}: ontology of {ontology.dataset!r} given for a {case.subset!r} case")
    request = GenerationRequest(constraint=case.description, ontology=ontology.document_text)
    audit = FullOntologyAudit(dataset=ontology.dataset, identity=ontology.identity, status=ontology.entry.status,
                              document_sha256=ontology.document_sha256, limitations=ontology.entry.limitations)
    return AdaptedCase(case_id=case.case_id, subset=case.subset, request=request,
                       audit=CaseAudit(source_case=case, ontology=audit, prefixes=None))


def snippet_paths(dataset_root: Path, subsets: Iterable[str]) -> Tuple[Path, ...]:
    """The snippet files of ``subsets``: forbidden during generation in full-ontology mode."""
    return tuple(Path(dataset_root) / f"{s}-dataset" / f"{s}-ontology_snippets.jsonl" for s in sorted(set(subsets)))
