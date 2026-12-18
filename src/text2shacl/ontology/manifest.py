"""The canonical ontology manifest (moved from the evaluation package): per named
ontology, the pinned files (paths relative to a base directory, SHA-256 and format each),
the import policy and local import map, a status and the known limitations.

It belongs to the installable package because the HTTP service reads its administrator-declared preinstalled
ontologies with it; the evaluation package re-exports it unchanged. Nothing is ever
replaced silently: a pinned file whose bytes changed, or a missing file, is an error.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Tuple

MANIFEST_VERSION = "nl2shacl-ontologies/2"
ACCEPTED_MANIFEST_VERSIONS = ("nl2shacl-ontologies/1", MANIFEST_VERSION)  # v1: archived 2026-12-03 manifest
STATUSES = ("verified", "usable_with_limitations", "blocked")
USABLE = ("verified", "usable_with_limitations")


class OntologyManifestError(ValueError):
    """The ontology manifest is missing, malformed, or does not match the files on disk."""


@dataclass(frozen=True)
class DatasetOntology:
    """One dataset's entry of the manifest, checked."""

    dataset: str
    status: str
    documents: Tuple[Mapping[str, Any], ...]
    imports: str
    import_map: Mapping[str, str]
    unresolved_imports: str
    version: str
    provenance: str
    limitations: Tuple[str, ...]
    entry_sha256: str
    import_files: Tuple[Mapping[str, Any], ...] = ()  # pinned import-map targets that are not documents

    def spec(self, repo_root: Path):
        from text2shacl.ontology.loader import OntologyDocument, OntologySpec

        return OntologySpec(name=self.dataset, base_dir=str(repo_root),
                            documents=tuple(OntologyDocument(path=d["path"], format=d["format"])
                                            for d in self.documents),
                            imports=self.imports, import_map=dict(self.import_map),
                            unresolved_imports=self.unresolved_imports)


@dataclass(frozen=True)
class OntologyManifest:
    path: str
    sha256: str
    datasets: Mapping[str, DatasetOntology]

    def entry(self, dataset: str) -> DatasetOntology:
        if dataset not in self.datasets:
            raise OntologyManifestError(f"{self.path}: no ontology entry for dataset {dataset!r}")
        return self.datasets[dataset]


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_ontology_manifest(path: Path, repo_root: Path) -> OntologyManifest:
    """The manifest at ``path``, checked for shape (not yet against the files: ``verify_files``)."""
    path = Path(path)
    if not path.is_file():
        raise OntologyManifestError(f"ontology manifest not found: {path}")
    data = path.read_bytes()
    try:
        document = json.loads(data.decode("utf-8"))
    except ValueError as exc:
        raise OntologyManifestError(f"{path}: not JSON: {exc}") from exc
    if not isinstance(document, dict) or document.get("manifest_version") not in ACCEPTED_MANIFEST_VERSIONS:
        raise OntologyManifestError(f"{path}: manifest_version must be one of {ACCEPTED_MANIFEST_VERSIONS}")
    datasets = document.get("datasets")
    if not isinstance(datasets, dict) or not datasets:
        raise OntologyManifestError(f"{path}: 'datasets' must be a non-empty mapping")
    entries = {}
    for name, raw in sorted(datasets.items()):
        where = f"{path}: datasets.{name}"
        if not isinstance(raw, dict):
            raise OntologyManifestError(f"{where} must be a mapping")
        if raw.get("status") not in STATUSES:
            raise OntologyManifestError(f"{where}.status must be one of {STATUSES}")
        documents = raw.get("documents")
        if not isinstance(documents, list) or not documents:
            raise OntologyManifestError(f"{where}.documents must list at least one file")
        for n, item in enumerate(documents):
            if not isinstance(item, dict) or not all(isinstance(item.get(k), str) and item.get(k)
                                                     for k in ("path", "format", "sha256")):
                raise OntologyManifestError(f"{where}.documents[{n}] needs path, format and sha256")
            if Path(item["path"]).is_absolute() or ".." in Path(item["path"]).parts:
                raise OntologyManifestError(f"{where}.documents[{n}].path must be relative to the base directory")
        import_map = raw.get("import_map", {})
        if not isinstance(import_map, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                                       for k, v in import_map.items()):
            raise OntologyManifestError(f"{where}.import_map must map IRIs to relative paths")
        import_files = raw.get("import_files", [])
        if not isinstance(import_files, list) or not all(
                isinstance(f, dict) and all(isinstance(f.get(k), str) and f.get(k) for k in ("path", "sha256"))
                for f in import_files):
            raise OntologyManifestError(f"{where}.import_files must list files with path and sha256")
        pinned_paths = {d["path"] for d in documents} | {f["path"] for f in import_files}
        unpinned = sorted(set(import_map.values()) - pinned_paths)
        if unpinned:
            raise OntologyManifestError(f"{where}: import_map targets without a pinned sha256 (list them in "
                                        f"documents or import_files): {unpinned}")
        if raw.get("imports") not in ("none", "local") or raw.get("unresolved_imports") not in ("record", "error"):
            raise OntologyManifestError(f"{where}: imports must be none|local and unresolved_imports record|error")
        limitations = raw.get("limitations", [])
        if not isinstance(limitations, list) or not all(isinstance(x, str) for x in limitations):
            raise OntologyManifestError(f"{where}.limitations must be a list of strings")
        if raw["status"] != "verified" and not limitations:
            raise OntologyManifestError(f"{where}: a {raw['status']} dataset must state its limitations")
        entries[name] = DatasetOntology(
            dataset=name, status=raw["status"], documents=tuple(dict(d) for d in documents),
            imports=raw["imports"], import_map=dict(import_map), unresolved_imports=raw["unresolved_imports"],
            version=str(raw.get("version", "")), provenance=str(raw.get("provenance", "")),
            limitations=tuple(limitations), entry_sha256=hashlib.sha256(_canonical(raw)).hexdigest(),
            import_files=tuple(dict(f) for f in import_files))
    return OntologyManifest(path=_display(path, repo_root), sha256=hashlib.sha256(data).hexdigest(),
                            datasets=entries)


def verify_files(entry: DatasetOntology, repo_root: Path) -> None:
    """Every pinned file (documents and import-map targets) exists with exactly its recorded bytes."""
    pinned = {d["path"]: d["sha256"] for d in entry.documents}
    for f in entry.import_files:
        pinned.setdefault(f["path"], f["sha256"])
    unpinned = sorted(set(entry.import_map.values()) - set(pinned))
    if unpinned:  # load_ontology_manifest already refuses this; a hand-built entry must not bypass it
        raise OntologyManifestError(f"{entry.dataset}: import_map targets without a pinned sha256: {unpinned}")
    for relative in pinned:
        target = repo_root / relative
        if not target.is_file():
            raise OntologyManifestError(f"{entry.dataset}: ontology file missing: {relative}")
        actual = _sha256_file(target)
        if actual != pinned[relative]:
            raise OntologyManifestError(f"{entry.dataset}: {relative} changed (sha256 {actual}, manifest "
                                        f"{pinned[relative]}): ontologies are never replaced silently")


def _display(path: Path, repo_root: Path) -> str:
    try:
        return Path(path).resolve().relative_to(Path(repo_root).resolve()).as_posix()
    except ValueError:
        return str(path)
