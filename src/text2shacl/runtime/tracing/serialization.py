"""JSON-safe values, canonical JSON, timestamps and atomic files for traces.

Every value a trace holds goes through ``json_safe``: RDF terms keep their kind
(IRI, blank node, plain / typed / language literal) as explicit objects,
graphs become a summary (never their triples), dataclasses and enums are
converted field by field, and anything else unknown is named, never pickled.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from rdflib import BNode, Graph, Literal, URIRef


def rdf_term(term) -> dict:
    """An RDF term as JSON, keeping what distinguishes it."""
    if isinstance(term, URIRef):
        return {"$rdf": "iri", "value": str(term)}
    if isinstance(term, BNode):
        return {"$rdf": "bnode", "id": str(term)}
    if isinstance(term, Literal):
        return {"$rdf": "literal", "lexical": str(term),
                "datatype": str(term.datatype) if term.datatype is not None else None,
                "language": term.language}
    return {"$rdf": "term", "value": str(term)}


def json_safe(value: Any, _depth: int = 0) -> Any:
    """``value`` as plain JSON data (dict / list / str / int / float / bool / None)."""
    if _depth > 64:
        return {"$truncated": "depth"}
    if isinstance(value, (URIRef, BNode, Literal)):  # before str: rdflib terms are str subclasses
        return rdf_term(value)
    if isinstance(value, Enum):  # before str: a str Enum is a str too
        return json_safe(value.value, _depth + 1)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Graph):
        return {"$rdf": "graph", "triple_count": len(value)}
    if isinstance(value, bytes):
        return {"$bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
    if isinstance(value, dict):
        return {str(key): json_safe(item, _depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item, _depth + 1) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((json_safe(item, _depth + 1) for item in value), key=canonical_json)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        # Field by field: never dataclasses.asdict, which deep-copies whatever a field holds.
        return {"$dataclass": type(value).__name__,
                **{f.name: json_safe(getattr(value, f.name), _depth + 1) for f in dataclasses.fields(value)}}
    return {"$object": type(value).__name__}


def canonical_json(value: Any) -> str:
    """The canonical text hashes are taken over: sorted keys, fixed separators."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso_timestamp(moment: datetime) -> str:
    """ISO 8601, UTC, millisecond precision: 2026-10-09T11:43:48.123Z."""
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


def filename_timestamp(moment: datetime) -> str:
    """A filesystem-safe timestamp, no colon: 2026-10-09_11-43-48-123Z."""
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S-") + f"{moment.microsecond // 1000:03d}Z"


def slug(system_id: str) -> str:
    """A controlled identifier for a directory name (never free text)."""
    cleaned = "".join(ch if ch.isalnum() else "-" for ch in system_id.lower()).strip("-")
    return "-".join(part for part in cleaned.split("-") if part) or "system"


def write_bytes_atomic(path: str, data: bytes):
    """Write ``data`` to ``path`` through a temporary file in the same directory
    and an atomic rename: a reader never sees a partial file."""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".tmp-", dir=directory)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def write_json_atomic(path: str, value: Any):
    """Human-readable UTF-8 JSON (indented, non-ASCII kept), written atomically."""
    write_bytes_atomic(path, (json.dumps(value, ensure_ascii=False, indent=1, sort_keys=False) + "\n")
                       .encode("utf-8"))
