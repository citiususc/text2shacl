"""Persistent vector index of an ontology: up to three embeddings per eligible term, stored with the ontology entry.

    index = ensure_vector_index(prepared, embedder)          # built once, then reused (any process)
    index.search(query_vector, "descriptive", k=20, kinds={"class"})   # exact cosine, NumPy

Location: ``<store>/<ontology identity>/vectors/<index key>/`` — inside the Ontology Store entry of the ontology it
indexes (no parallel infrastructure). The index key hashes everything the vectors depend on (``index_contract``):
the ontology identity and its canonical document hash, the document embedding space (provider, endpoint,
dimensions), the representation templates, language policy and inclusion criteria (``text2shacl.ontology
.representations``) and the storage format. Change any of them and another key is used: the old index is never
read for the new contract (controlled invalidation); it stays until removed.

Files: ``manifest.json`` (contract, counts, model version observed, per-file sha256), ``rows.json`` (row ->
uri, kind, representation, text sha256; one list per representation), ``texts.jsonl`` (the exact text of each row
and its provenance: what was embedded) and ``<representation>.npy`` (float32, unit rows, row-aligned with rows.json).
Publication is atomic (temporary directory, fsync, rename) under an exclusive lock per index; a reader validates
every hash, shape and count before use, and a damaged index is quarantined and rebuilt. Vectors come from the
persistent ``EmbeddingCache``: a rebuild after an interruption re-requests nothing already embedded.

A distributed index (the six files of one index directory) is installed with ``import_vector_index``: explicit,
offline and fail-closed. It is validated against the prepared ontology and the embedding space before an atomic
publication, and an incompatible or damaged index is refused with ``VectorIndexError``; it is never rebuilt by
embedding the ontology again.

The model version the provider served is recorded; the provider exposes no immutable model hash (Databricks returns
a version string such as ``qwen3-embedding-0-6b-112025``): that limitation is written in the manifest.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

from text2shacl.ontology.embeddings.embeddings import Embedder, EmbeddingModelChanged
from text2shacl.ontology.embeddings.representations import REPRESENTATIONS, TermRepresentations, build_term_representations

INDEX_FORMAT = "ontology-vector-index/1"
VECTORS_DIRNAME = "vectors"


class VectorIndexError(RuntimeError):
    """An index could not be validated or built."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def index_contract(identity: str, document_sha256: str, embedder: Embedder,
                   representations: TermRepresentations) -> Dict:
    return {"format": INDEX_FORMAT, "ontology_identity": identity, "document_sha256": document_sha256,
            "embedding_space": {k: v for k, v in embedder.spec.record().items() if k != "query_instruction"},
            **representations.contract()}


def index_key(contract: Mapping) -> str:
    return "vix-" + _sha(json.dumps(contract, sort_keys=True).encode("utf-8"))[:32]


@dataclass(frozen=True)
class VectorIndex:
    key: str
    directory: Path
    manifest: Mapping
    rows: Mapping[str, Tuple[Tuple[str, str], ...]]        # representation -> ((uri, kind), ...)
    matrices: Mapping[str, np.ndarray]                       # representation -> (n, d) float32 unit rows
    reused: bool

    @property
    def model_version(self) -> Optional[str]:
        return self.manifest.get("model_version")

    def uris(self, representation: str) -> Tuple[str, ...]:
        return tuple(uri for uri, _ in self.rows[representation])

    def search(self, query: np.ndarray, representation: str, k: Optional[int] = None,
               kinds: Optional[Iterable[str]] = None) -> List[Tuple[str, float]]:
        """(uri, cosine) of the ``k`` best rows of ``representation`` (all with k None), restricted to ``kinds``
        (class / property / individual); ties by uri. Exact search: one matrix-vector product."""
        matrix, rows = self.matrices[representation], self.rows[representation]
        if not len(rows):
            return []
        scores = matrix @ np.asarray(query, dtype=np.float32)
        allowed = None if kinds is None else set(kinds)
        order = np.lexsort((np.arange(len(rows)), -scores))  # score desc; rows are sorted by uri → uri tie-break
        out = []
        for i in order:
            uri, kind = rows[i]
            if allowed is not None and kind not in allowed:
                continue
            out.append((uri, float(scores[i])))
            if k is not None and len(out) >= k:
                break
        return out

    def stats(self) -> Dict:
        return {"key": self.key, "rows": {r: len(self.rows[r]) for r in REPRESENTATIONS},
                "bytes": sum(int(m.nbytes) for m in self.matrices.values()), "reused": self.reused,
                "model_version": self.model_version}


def _vectors_root(directory: Path) -> Path:
    return Path(directory) / VECTORS_DIRNAME


def _load(directory: Path, key: str, contract: Mapping, reused: bool) -> VectorIndex:
    try:
        manifest = json.loads((directory / "manifest.json").read_bytes())
        if manifest.get("key") != key or manifest.get("contract") != contract:
            raise ValueError("contract mismatch")
        revision = contract["embedding_space"].get("revision")
        if revision is not None and manifest.get("model_version") != revision:
            raise EmbeddingModelChanged("manifest model_version does not match the pinned revision")
        files = manifest["files"]
        rows_bytes = (directory / "rows.json").read_bytes()
        if _sha(rows_bytes) != files["rows.json"]:
            raise ValueError("rows.json sha256 mismatch")
        if _sha((directory / "texts.jsonl").read_bytes()) != files["texts.jsonl"]:
            raise ValueError("texts.jsonl sha256 mismatch")
        raw_rows = json.loads(rows_bytes)
        rows, matrices = {}, {}
        for representation in REPRESENTATIONS:
            name = f"{representation}.npy"
            data = (directory / name).read_bytes()
            if _sha(data) != files[name]:
                raise ValueError(f"{name} sha256 mismatch")
            matrix = np.load(directory / name, allow_pickle=False)
            entries = tuple((r[0], r[1]) for r in raw_rows[representation])
            if matrix.dtype != np.float32 or matrix.ndim != 2 or matrix.shape[0] != len(entries) \
                    or matrix.shape[1] != contract["embedding_space"]["dimensions"]:
                raise ValueError(f"{name}: shape/dtype mismatch {matrix.shape} {matrix.dtype}")
            if len(entries) and (not np.isfinite(matrix).all()
                                 or not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-3)):
                raise ValueError(f"{name}: non-finite or non-unit rows")
            matrix.setflags(write=False)
            rows[representation], matrices[representation] = entries, matrix
            if manifest["counts"][representation] != len(entries):
                raise ValueError(f"{representation}: count mismatch")
        return VectorIndex(key, directory, manifest, rows, matrices, reused)
    except EmbeddingModelChanged:
        raise
    except Exception as exc:
        raise VectorIndexError(f"{directory}: invalid vector index: {exc}") from exc


def open_vector_index(prepared, embedder: Embedder, graph=None, catalog=None,
                      representations: Optional[TermRepresentations] = None) -> Optional[VectorIndex]:
    """The valid index for (prepared ontology, embedder space), or None when none was built. Never calls the
    provider."""
    representations = representations or _representations(prepared, graph, catalog)
    contract = index_contract(prepared.identity, prepared.manifest["document"]["sha256"], embedder, representations)
    key = index_key(contract)
    directory = _vectors_root(prepared.directory) / key
    if not directory.exists():
        return None
    index = _load(directory, key, contract, reused=True)
    embedder._check_version(index.model_version)
    return index


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _representations(prepared, graph, catalog) -> TermRepresentations:
    return build_term_representations(catalog if catalog is not None else prepared.catalog(),
                                       graph if graph is not None else prepared.graph())


def ensure_vector_index(prepared, embedder: Embedder, *, graph=None, catalog=None,
                        representations: Optional[TermRepresentations] = None) -> VectorIndex:
    """The index of ``prepared`` (a ``text2shacl.ontology.store.PreparedOntology``) in ``embedder``'s space: reused when
    a valid one exists, else built (texts the cache lacks are embedded, in batches) and published atomically."""
    representations = representations or _representations(prepared, graph, catalog)
    contract = index_contract(prepared.identity, prepared.manifest["document"]["sha256"], embedder, representations)
    key = index_key(contract)
    root = _vectors_root(prepared.directory)
    root.mkdir(parents=True, exist_ok=True)
    directory = root / key
    with (root / f".lock-{key}").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if directory.exists():
            try:
                index = _load(directory, key, contract, reused=True)
                embedder._check_version(index.model_version)
                return index
            except VectorIndexError:
                os.rename(directory, root / f".invalid-{key}-{time.time_ns()}-{uuid.uuid4().hex}")
        started = time.perf_counter()
        before = embedder.stats.record()
        records = representations.records
        texts = [r.text for r in records]
        vectors = embedder.embed_documents(texts) if texts else np.zeros((0, embedder.spec.dimensions), np.float32)
        rows: Dict[str, List] = {r: [] for r in REPRESENTATIONS}
        blocks: Dict[str, List[int]] = {r: [] for r in REPRESENTATIONS}
        lines = []
        for n, record in enumerate(records):
            digest = _sha(record.text.encode("utf-8"))
            rows[record.representation].append([record.uri, record.kind, digest])
            blocks[record.representation].append(n)
            lines.append(json.dumps({"uri": record.uri, "kind": record.kind, "representation": record.representation,
                                     "text": record.text, "provenance": record.provenance}, ensure_ascii=False))
        temporary = Path(tempfile.mkdtemp(prefix=f".tmp-{key}-{os.getpid()}-", dir=root))
        try:
            files = {}
            for representation in REPRESENTATIONS:
                matrix = vectors[blocks[representation]] if blocks[representation] else \
                    np.zeros((0, embedder.spec.dimensions), np.float32)
                path = temporary / f"{representation}.npy"
                with path.open("wb") as handle:
                    np.save(handle, np.ascontiguousarray(matrix, dtype=np.float32), allow_pickle=False)
                    handle.flush()
                    os.fsync(handle.fileno())
                files[path.name] = _sha(path.read_bytes())
            payloads = {"rows.json": json.dumps(rows, ensure_ascii=False).encode("utf-8"),
                        "texts.jsonl": ("\n".join(lines) + "\n").encode("utf-8")}
            for name, data in payloads.items():
                with (temporary / name).open("wb") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
                files[name] = _sha(data)
            after = embedder.stats.record()
            eligibility = {}
            for decision in representations.eligibility.values():
                eligibility[decision.reason] = eligibility.get(decision.reason, 0) + 1
            manifest = {"key": key, "contract": contract, "files": files,
                        "counts": {r: len(rows[r]) for r in REPRESENTATIONS},
                        "terms": len({r.uri for r in records}), "catalog_entities": len(representations.eligibility),
                        "eligibility": dict(sorted(eligibility.items())),
                        "model_version": embedder.model_version,
                        "model_version_note": "version string reported by the provider; no immutable model hash "
                                              "is exposed by the endpoint",
                        "build": {"seconds": round(time.perf_counter() - started, 3),
                                  "provider_calls": after["provider_calls"] - before["provider_calls"],
                                  "texts_sent": after["texts_sent"] - before["texts_sent"],
                                  "tokens": after["tokens"] - before["tokens"],
                                  "cache_hits": after["cache_hits"] - before["cache_hits"],
                                  "texts": len(texts), "characters": sum(len(t) for t in texts)}}
            with (temporary / "manifest.json").open("wb") as handle:
                handle.write((json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode("utf-8"))
                handle.flush()
                os.fsync(handle.fileno())
            _fsync_directory(temporary)
            os.rename(temporary, directory)
            temporary = None
            _fsync_directory(root)  # The directory sync makes the rename itself durable.
        finally:
            if temporary is not None and temporary.exists():
                shutil.rmtree(temporary)
        return _load(directory, key, contract, reused=False)


INDEX_FILES = ("manifest.json", "rows.json", "texts.jsonl", *(f"{r}.npy" for r in REPRESENTATIONS))


def import_vector_index(prepared, source, embedder: Embedder, *, graph=None, catalog=None,
                        representations: Optional[TermRepresentations] = None) -> VectorIndex:
    """Install the index in directory ``source`` (the files of one ``vectors/<key>/`` directory) into ``prepared``'s
    store entry, for ``embedder``'s embedding space. Never calls the provider.

    ``source`` must hold exactly ``INDEX_FILES`` and be the index of this prepared ontology (identity and canonical
    document hash), of this embedding space and of the current term representations; every file is validated
    (hashes, shapes, dtype, unit rows, counts, model version) before anything is written. A mismatch, a missing,
    unexpected or damaged file raises ``VectorIndexError`` (``EmbeddingModelChanged`` for another model version)
    instead of embedding the ontology again. A valid installed index is reused; a damaged one is quarantined and
    replaced by the validated copy, published atomically (temporary directory, fsync, rename) under the index lock."""
    source = Path(source)
    representations = representations or _representations(prepared, graph, catalog)
    contract = index_contract(prepared.identity, prepared.manifest["document"]["sha256"], embedder, representations)
    key = index_key(contract)
    try:
        present = sorted(path.name for path in source.iterdir())
        manifest = json.loads((source / "manifest.json").read_bytes())
    except (OSError, ValueError) as exc:
        raise VectorIndexError(f"{source}: not a readable vector index ({exc})") from exc
    missing = sorted(set(INDEX_FILES) - set(present))
    unexpected = sorted(set(present) - set(INDEX_FILES))
    if missing or unexpected:
        raise VectorIndexError(f"{source}: a vector index holds exactly {', '.join(INDEX_FILES)} "
                               f"(missing: {', '.join(missing) or 'none'}; unexpected: {', '.join(unexpected) or 'none'})")
    supplied = manifest.get("contract") if isinstance(manifest, dict) and isinstance(manifest.get("contract"), dict) \
        else {}
    differing = sorted(name for name in set(contract) | set(supplied) if contract.get(name) != supplied.get(name))
    if differing or manifest.get("key") != key:
        raise VectorIndexError(f"{source}: the index was built for another ontology document, embedding space or "
                               f"representation contract (differs in: {', '.join(differing) or 'key'}); not imported")
    supplied_index = _load(source, key, contract, reused=False)  # every file validated before anything is written
    embedder._check_version(supplied_index.model_version)
    root = _vectors_root(prepared.directory)
    root.mkdir(parents=True, exist_ok=True)
    directory = root / key
    with (root / f".lock-{key}").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if directory.exists():
            try:
                index = _load(directory, key, contract, reused=True)
                embedder._check_version(index.model_version)
                return index
            except VectorIndexError:
                os.rename(directory, root / f".invalid-{key}-{time.time_ns()}-{uuid.uuid4().hex}")
        temporary = Path(tempfile.mkdtemp(prefix=f".tmp-{key}-{os.getpid()}-", dir=root))
        try:
            for name in INDEX_FILES:
                shutil.copyfile(source / name, temporary / name)
                with (temporary / name).open("rb") as handle:
                    os.fsync(handle.fileno())
            _fsync_directory(temporary)
            os.rename(temporary, directory)
            temporary = None
            _fsync_directory(root)
        finally:
            if temporary is not None and temporary.exists():
                shutil.rmtree(temporary)
    return _load(directory, key, contract, reused=False)
