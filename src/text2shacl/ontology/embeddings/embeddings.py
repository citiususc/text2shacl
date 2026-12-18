"""Text embeddings for ontology retrieval: one provider contract, a persistent text-embedding cache, validation.

    provider = DatabricksEmbeddingProvider()                 # databricks-qwen3-embedding-0-6b, 1024-d
    embedder = Embedder(provider, EmbeddingCache.default(provider.spec))
    documents = embedder.embed_documents(texts)              # (n, d) float32, unit rows
    queries = embedder.embed_queries(["dataset title"])     # the model's query format, cached as well

What is fixed here, and why:

* ``EmbeddingModelSpec`` is the representation contract of a vector space: provider, endpoint, dimensions, and the
  QUERY format (Qwen3-Embedding is instruction-aware: queries are ``Instruct: <task>\\nQuery:<text>``, documents carry
  no instruction — the model card's usage). Two different specs never share a cache entry or an index.
* Every response is validated before it is used: one vector per text, the spec's dimensions, finite values, non-zero
  norm. An invalid response raises ``EmbeddingError``; it is never repaired, padded or dropped. A provider failure
  (network, rate limit beyond the retries, a refused request) raises too: it is never read as "no candidates", and
  nothing here falls back silently to another model or to lexical retrieval (the caller decides, visibly).
* The provider reports the model version the endpoint served (for example, ``qwen3-embedding-0-6b-112025``); the
  endpoint name alone is not immutable. Vectors are stored with the version that produced them, and an Embedder
  refuses to mix two versions in one session (``EmbeddingModelChanged``).
* ``EmbeddingCache``: a persistent, content-addressed SQLite store (WAL; safe across processes) of unit float32
  vectors, keyed by the v2 space and sha256(role, query instruction, text). Writes are committed batch by batch, so an interrupted
  build resumes from where it stopped and no valid vector is ever requested twice. Default location
  ``$TEXT2SHACL_EMBEDDING_CACHE`` or ``~/.cache/text2shacl/embedding_cache``.

Throughput (Databricks pay-per-token endpoint): a request of more than 150 inputs is refused
(400); requests of 32 or more inputs are rate-limited (429) even after 10-20 s idle, while 16-24 inputs per request
at 1 request/s are sustained (24 rounds in a row, no 429). Requests therefore carry at most ``batch_size`` (24) texts,
at least ``min_interval`` (1.0 s) apart; a 429 or a transient error is retried with exponential backoff
(``max_attempts``).
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

import numpy as np

EMBEDDING_CACHE_VERSION = "embedding_cache/2"
QWEN3_ENDPOINT = "databricks-qwen3-embedding-0-6b"
QWEN3_DIMENSIONS = 1024
# The retrieval task, in the model card's "Instruct: {task}\nQuery:{query}" form (English instructions recommended).
RETRIEVAL_TASK = ("Given a phrase from a data validation requirement, retrieve the ontology terms (classes, "
                  "properties or individuals) that it refers to")


class EmbeddingError(RuntimeError):
    """The provider failed or answered something unusable. Never 'no candidates'."""


class EmbeddingModelChanged(EmbeddingError):
    """The endpoint served another model version than the one already used in this session or index."""


class EmbeddingVersionUnverifiable(EmbeddingError):
    """A pinned endpoint did not report the served revision."""


@dataclass(frozen=True)
class EmbeddingModelSpec:
    """A Text2SHACL-managed pin of the provider's reported version string.

    A remote model change retaining that string cannot be detected. ``revision=None``
    is the weaker, session-only verification mode and uses its own unpinned cache space.
    """
    provider: str
    endpoint: str
    dimensions: int
    query_instruction: Optional[str] = RETRIEVAL_TASK
    revision: Optional[str] = None
    normalization: str = "l2-unit/1"

    def document_key(self) -> str:
        """The unchanged legacy (v1) identity. No v1 artifact is read any more, but the value is
        still part of ``record()`` and therefore of every v2 vector-index contract and key: changing or removing it
        would invalidate the persisted indexes."""
        payload = {"provider": self.provider, "endpoint": self.endpoint, "dimensions": self.dimensions}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]

    def space_key(self) -> str:
        """Document-space identity; query instructions affect only individual query keys."""
        payload = {"provider": self.provider, "endpoint": self.endpoint, "dimensions": self.dimensions,
                   "revision": self.revision if self.revision is not None else "unpinned",
                   "normalization": self.normalization}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def format_query(self, text: str) -> str:
        return text if not self.query_instruction else f"Instruct: {self.query_instruction}\nQuery:{text}"

    def record(self) -> Dict:
        return {"provider": self.provider, "endpoint": self.endpoint, "dimensions": self.dimensions,
                "query_instruction": self.query_instruction, "document_space": self.document_key(),
                "revision": self.revision, "normalization": self.normalization, "space": self.space_key()}


QWEN3_SPEC = EmbeddingModelSpec("databricks", QWEN3_ENDPOINT, QWEN3_DIMENSIONS,
                                 revision="qwen3-embedding-0-6b-112025")


@dataclass(frozen=True)
class ProviderBatch:
    vectors: np.ndarray            # (n, d) float32, unit rows (validated)
    model_version: Optional[str]
    tokens: Optional[int]


class EmbeddingProvider(Protocol):
    spec: EmbeddingModelSpec

    def embed(self, texts: Sequence[str]) -> ProviderBatch: ...


def validate_vectors(raw, count: int, dimensions: int) -> np.ndarray:
    """``raw`` as an (count, dimensions) float32 matrix of unit rows, or EmbeddingError."""
    try:
        matrix = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise EmbeddingError(f"the provider returned non-numeric embeddings: {exc}") from exc
    if matrix.ndim != 2 or matrix.shape[0] != count:
        raise EmbeddingError(f"the provider returned shape {matrix.shape} for {count} texts")
    if matrix.shape[1] != dimensions:
        raise EmbeddingError(f"the provider returned dimension {matrix.shape[1]}, the spec says {dimensions}")
    if not np.isfinite(matrix).all():
        raise EmbeddingError("the provider returned a non-finite value")
    norms = np.linalg.norm(matrix, axis=1)
    if (norms == 0).any():
        raise EmbeddingError("the provider returned a zero vector")
    return (matrix / norms[:, None]).astype(np.float32)


class DatabricksEmbeddingProvider:
    """Databricks Foundation Model API (OpenAI-compatible ``embeddings.create``); credentials from
    DATABRICKS_TOKEN / DATABRICKS_BASE_URL (``text2shacl.inference.providers.databricks``), never logged."""

    def __init__(self, spec: EmbeddingModelSpec = QWEN3_SPEC, *, batch_size: int = 24, min_interval: float = 1.0,
                 max_attempts: int = 8, timeout: float = 120.0, client=None, attempt_limiter=None):
        if spec.provider != "databricks":
            raise ValueError(f"not a Databricks spec: {spec.provider}")
        if not 1 <= batch_size <= 150:
            raise ValueError("Databricks accepts 1..150 inputs per request")
        self.spec, self.batch_size, self.min_interval = spec, batch_size, min_interval
        self.max_attempts, self.timeout, self._client = max_attempts, timeout, client
        # An execution's admission of every physical request (retries included), an "embedding"
        # reservation settled with the reported usage; None leaves this loop exactly as without it.
        self.attempt_limiter = attempt_limiter
        self._last = 0.0
        self._lock = threading.Lock()
        self.calls = 0
        self.retries = 0

    def _admit(self, texts):
        from text2shacl.inference.rate_limit import Reservation, estimate_input_tokens
        reservation = Reservation(output_tokens=0, input_tokens=estimate_input_tokens([{"content": text}
                                                                                       for text in texts]),
                                  kind="embedding")
        return self.attempt_limiter.acquire(reservation, remaining=lambda: self.timeout, telemetry=None)

    def _settle(self, ticket, **outcome):
        try:
            self.attempt_limiter.settle(ticket, **outcome)
        except Exception:  # noqa: BLE001 - a settlement failure never replaces the request's own outcome
            ticket.settled = True

    def _endpoint(self) -> str:
        from text2shacl.inference.providers.databricks import normalize_model_id
        return normalize_model_id(self.spec.endpoint)

    def _create(self, texts: List[str]):
        if self._client is None:
            from text2shacl.inference.providers.databricks import _oai_client
            self._client = _oai_client()
        return self._client.embeddings.create(model=self._endpoint(), input=texts, timeout=self.timeout)

    def embed(self, texts: Sequence[str]) -> ProviderBatch:
        from text2shacl.runtime.log import credentials_scrubbed
        with credentials_scrubbed():  # a provider boundary: its errors keep the transport's as their cause
            return self._embed(texts)

    def _embed(self, texts: Sequence[str]) -> ProviderBatch:
        texts = list(texts)
        if not texts:
            return ProviderBatch(np.zeros((0, self.spec.dimensions), np.float32), None, 0)
        if len(texts) > self.batch_size:
            raise ValueError(f"{len(texts)} texts > batch_size {self.batch_size}: the Embedder batches")
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("an empty text is never embedded")
        delay = 2.0
        for attempt in range(1, self.max_attempts + 1):
            with self._lock:
                wait = self.min_interval - (time.monotonic() - self._last)
                if wait > 0:
                    time.sleep(wait)
                self._last = time.monotonic()
            # A refusal (RunInterrupted, a BaseException) propagates before anything is sent.
            ticket = self._admit(texts) if self.attempt_limiter is not None else None
            try:
                self.calls += 1
                response = self._create(texts)
                data = sorted(response.data, key=lambda item: item.index)
                vectors = validate_vectors([item.embedding for item in data], len(texts), self.spec.dimensions)
                usage = getattr(response, "usage", None)
                total = getattr(usage, "total_tokens", None) if usage is not None else None
                if ticket is not None:
                    self._settle(ticket, succeeded=True,
                                 usage={"embedding_tokens": total} if isinstance(total, int) else None)
                return ProviderBatch(vectors, getattr(response, "model", None), total)
            except EmbeddingError:
                if ticket is not None:
                    self._settle(ticket)  # sent and answered: the reservation stays consumed
                raise
            except Exception as exc:  # classify: rate limit / transient → retry; anything else → fail
                status = getattr(exc, "status_code", None)
                if ticket is not None:
                    self._settle(ticket, status=status)
                transient = status in (408, 409, 429, 500, 502, 503, 504) or status is None and any(
                    name in type(exc).__name__ for name in ("Timeout", "Connection", "APIError"))
                if not transient or attempt == self.max_attempts:
                    raise EmbeddingError(f"embedding request failed after {attempt} attempt(s): "
                                         f"{type(exc).__name__} (status {status})") from exc
                self.retries += 1
                time.sleep(min(delay, 60.0))
                delay *= 2
        raise EmbeddingError("unreachable")


def default_cache_dir() -> Path:
    return Path(os.environ.get("TEXT2SHACL_EMBEDDING_CACHE") or Path.home() / ".cache" / "text2shacl" / "embedding_cache")


class EmbeddingCache:
    """Persistent content-addressed vectors of one document space (one SQLite file per spec)."""

    def __init__(self, path: Path, spec: EmbeddingModelSpec):
        self.path, self.spec = Path(path), spec
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        record = json.dumps({"version": EMBEDDING_CACHE_VERSION, **spec.record()}, sort_keys=True)
        identity = json.dumps({k: v for k, v in spec.record().items()
                               if k != "query_instruction"}, sort_keys=True)
        # Reject legacy/foreign files before enabling WAL (which changes the SQLite
        # header even when the subsequent metadata transaction is rolled back).
        if self.path.exists() and self.path.stat().st_size:
            probe = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=120)
            try:
                has_meta = probe.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'").fetchone()
                if has_meta:
                    stored = dict(probe.execute("SELECT key, value FROM meta"))
                    if stored.get("spec") not in (None, record) and stored.get("space") != identity:
                        raise EmbeddingError(f"{self.path}: refusing to write a legacy or foreign cache")
            finally:
                probe.close()
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, role TEXT NOT NULL, "
                       "model_version TEXT, vector BLOB NOT NULL)")
            row = db.execute("SELECT value FROM meta WHERE key='spec'").fetchone()
            if row is None:
                db.execute("INSERT OR IGNORE INTO meta VALUES ('spec', ?)", (record,))
            elif row[0] != record:
                # Full records retain the creation-time query instruction. Instructions
                # differ within a document space, so compare canonical document metadata.
                stored = db.execute("SELECT value FROM meta WHERE key='space'").fetchone()
                if stored is None or stored[0] != identity:
                    raise EmbeddingError(f"{self.path}: cache of another embedding space ({row[0]})")
            db.execute("INSERT OR IGNORE INTO meta VALUES ('space', ?)", (identity,))

    @classmethod
    def default(cls, spec: EmbeddingModelSpec) -> "EmbeddingCache":
        return cls(default_cache_dir() / f"{spec.provider}-{spec.endpoint}-{spec.dimensions}-{spec.space_key()}"
                                         f".v2.sqlite", spec)

    def _connect(self) -> sqlite3.Connection:
        db = getattr(self._local, "db", None)
        if db is None:
            db = sqlite3.connect(self.path, timeout=120, isolation_level=None)
            _enable_wal(db)
            db.execute("PRAGMA synchronous=NORMAL")
            self._local.db = db
        return _Transaction(db)

    def get_many(self, keys: Sequence[str]) -> Dict[str, Tuple[np.ndarray, Optional[str]]]:
        found: Dict[str, Tuple[np.ndarray, Optional[str]]] = {}
        unique = list(dict.fromkeys(keys))
        with self._connect() as db:
            for start in range(0, len(unique), 500):
                chunk = unique[start:start + 500]
                rows = db.execute(f"SELECT key, model_version, vector FROM vectors WHERE key IN "
                                  f"({','.join('?' * len(chunk))})", chunk).fetchall()
                for key, version, blob in rows:
                    if self.spec.revision is not None and version != self.spec.revision:
                        raise EmbeddingModelChanged(f"{self.path}: cached revision {version!r} != {self.spec.revision!r}")
                    if len(blob) != self.spec.dimensions * 4:
                        continue
                    vector = np.frombuffer(blob, dtype=np.float32)
                    if vector.shape != (self.spec.dimensions,) or not np.isfinite(vector).all() \
                            or not np.isclose(np.linalg.norm(vector), 1.0, atol=1e-3):
                        continue  # a damaged row is recomputed, never used
                    found[key] = (vector, version)
        return found

    def put_many(self, items: Iterable[Tuple[str, str, Optional[str], np.ndarray]]) -> None:
        rows = [(key, role, version, np.ascontiguousarray(vector, dtype=np.float32).tobytes())
                for key, role, version, vector in items]
        if self.spec.revision is not None and any(row[2] != self.spec.revision for row in rows):
            raise EmbeddingModelChanged("refusing to cache a different or missing pinned revision")
        with self._connect() as db:
            db.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?, ?, ?)", rows)
            # A normal writer takes ownership from a migration, even if it writes
            # identical bytes. Revert must preserve rows subsequently written by users.
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='migration_rows'").fetchone():
                db.executemany("DELETE FROM migration_rows WHERE key=?", ((row[0],) for row in rows))

    def __len__(self) -> int:
        with self._connect() as db:
            return db.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]


def _enable_wal(db: sqlite3.Connection, patience: float = 120.0) -> None:
    """Switch a connection to WAL. Two connections opening a NEW file at once can get SQLITE_BUSY from this pragma
    without SQLite's busy handler being consulted (so ``timeout`` does not apply): retry with a bounded backoff."""
    deadline, delay = time.monotonic() + patience, 0.005
    while True:
        try:
            db.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError as error:
            if "locked" not in str(error) or time.monotonic() >= deadline:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 0.25)


class _Transaction:
    def __init__(self, db):
        self.db = db

    def __enter__(self):
        self.db.execute("BEGIN IMMEDIATE")
        return self.db

    def __exit__(self, kind, value, traceback):
        self.db.execute("COMMIT" if kind is None else "ROLLBACK")
        return False


def text_key(role: str, text: str, instruction: Optional[str] = None) -> str:
    return hashlib.sha256(f"{role}\0{instruction or ''}\0{text}".encode("utf-8")).hexdigest()


def cache_key(spec: EmbeddingModelSpec, legacy_text_key: str) -> str:
    """Versioned key derived from the v1 digest, allowing migration without plaintext."""
    return hashlib.sha256(f"{EMBEDDING_CACHE_VERSION}\0{spec.space_key()}\0{legacy_text_key}".encode()).hexdigest()


@dataclass
class EmbedderStats:
    provider_calls: int = 0
    texts_sent: int = 0
    tokens: int = 0
    cache_hits: int = 0
    seconds: float = 0.0
    model_versions: set = field(default_factory=set)

    def record(self) -> Dict:
        return {"provider_calls": self.provider_calls, "texts_sent": self.texts_sent, "tokens": self.tokens,
                "cache_hits": self.cache_hits, "provider_seconds": round(self.seconds, 3),
                "model_versions": sorted(v for v in self.model_versions if v)}


class Embedder:
    """Provider + persistent cache: every text is embedded at most once per space, ever."""

    def __init__(self, provider: EmbeddingProvider, cache: Optional[EmbeddingCache] = None, *,
                 expected_model_version: Optional[str] = None, progress=None):
        self.provider, self.spec = provider, provider.spec
        self.cache = cache
        self.stats = EmbedderStats()
        if cache is not None and cache.spec.space_key() != self.spec.space_key():
            raise EmbeddingError("embedder and cache use different embedding spaces")
        if self.spec.revision is not None and expected_model_version not in (None, self.spec.revision):
            raise EmbeddingModelChanged("expected version conflicts with the configured pin")
        self.model_version = self.spec.revision if self.spec.revision is not None else expected_model_version
        self.progress = progress

    def _check_version(self, version: Optional[str]) -> None:
        if self.spec.revision is not None:
            if version is None:
                raise EmbeddingVersionUnverifiable("the pinned provider/index did not report a model version")
            if version != self.spec.revision:
                raise EmbeddingModelChanged(f"served revision {version!r} != pin {self.spec.revision!r}")
        if not version:
            return
        if self.model_version is None:
            self.model_version = version
        elif version != self.model_version:
            raise EmbeddingModelChanged(f"the endpoint served {version!r}, this session/index uses "
                                        f"{self.model_version!r}: rebuild the index with the new version")

    def _embed(self, texts: Sequence[str], role: str, sent: Sequence[str], instruction: Optional[str]) -> np.ndarray:
        keys = [cache_key(self.spec, text_key(role, t, instruction)) for t in texts]
        cached = self.cache.get_many(keys) if self.cache is not None else {}
        out = np.zeros((len(texts), self.spec.dimensions), np.float32)
        missing: Dict[str, List[int]] = {}
        for n, key in enumerate(keys):
            if key in cached:
                vector, version = cached[key]
                self._check_version(version)
                out[n] = vector
                self.stats.cache_hits += 1
            else:
                missing.setdefault(key, []).append(n)
        order = list(missing)
        batch = getattr(self.provider, "batch_size", 64)
        for start in range(0, len(order), batch):
            chunk = order[start:start + batch]
            began = time.perf_counter()
            result = self.provider.embed([sent[missing[k][0]] for k in chunk])
            self.stats.seconds += time.perf_counter() - began
            self.stats.provider_calls += 1
            self.stats.texts_sent += len(chunk)
            self.stats.tokens += result.tokens or 0
            self._check_version(result.model_version)
            self.stats.model_versions.add(result.model_version)
            if self.cache is not None:
                self.cache.put_many((k, role, result.model_version, result.vectors[i]) for i, k in enumerate(chunk))
            for i, key in enumerate(chunk):
                for n in missing[key]:
                    out[n] = result.vectors[i]
            if self.progress is not None:
                self.progress(min(start + batch, len(order)), len(order))
        return out

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        return self._embed(texts, "document", texts, None)

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        return self._embed(texts, "query", [self.spec.format_query(t) for t in texts], self.spec.query_instruction)
