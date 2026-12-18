"""Download the pinned public sources of the six benchmark ontologies into a sources directory.

    python -m evaluation.nl2shacl.ontologies.fetch [--only NAME ...] [--sources-dir DIR]

Every source of ``evaluation/nl2shacl/ontologies/sources.json`` (URL, bytes, SHA-256) is fetched from its publisher
and stored as received under ``--sources-dir`` (default ``external/ontology_sources/``, not distributed). A file
already present with the pinned SHA-256 is reused without any network access. A download whose bytes differ from
the pin is refused: nothing is written for it and the command fails (a mutable URL that now serves other bytes is
reported, never used). EU authority tables: the official SKOS Core distribution of the pinned release is kept
untouched (``op/authority/official/``) and the build reads its deterministic derivative ``eu-skos-core-en/1`` (SKOS
core properties of the scheme and its concepts, literals in English or untagged), pinned as well.

Nothing here reads snippets, gold shapes or benchmark cases. The NL2SHACL-Dataset files the recipes also read come
from the dataset checkout of ``python -m evaluation.nl2shacl.setup --install``.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional

REPO = Path(__file__).resolve().parents[3]
SOURCES_MANIFEST = Path(__file__).resolve().parent / "sources.json"
DEFAULT_SOURCES_DIR = REPO / "external" / "ontology_sources"
RECORD = "fetch_record.json"
USER_AGENT = "text2shacl-ontology-fetch/2"
SKOS = "http://www.w3.org/2004/02/skos/core#"
OWL = "http://www.w3.org/2002/07/owl#"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
EU_FILTER_VERSION = "eu-skos-core-en/1"
KEPT_PREDICATES = frozenset([RDF_TYPE] + [SKOS + p for p in (
    "inScheme", "prefLabel", "altLabel", "hiddenLabel", "definition", "scopeNote", "notation", "broader",
    "narrower", "topConceptOf", "hasTopConcept", "exactMatch", "closeMatch")])
SCHEME_PREDICATES = frozenset({OWL + "versionInfo", OWL + "versionIRI"})

Opener = Callable[[str, str], tuple]


class SourceError(RuntimeError):
    """A source that cannot be obtained with its pinned bytes."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_sources(path: Optional[Path] = None) -> Dict[str, dict]:
    """name -> record of the pinned sources manifest (default: ``sources.json`` next to this module)."""
    manifest = json.loads(Path(path or SOURCES_MANIFEST).read_text(encoding="utf-8"))
    return manifest["sources"]


def derive_eu_table(data: bytes, scheme: str) -> tuple:
    """(N-Triples bytes, statistics) of the ``eu-skos-core-en/1`` derivative of one official SKOS Core table."""
    from rdflib import Graph, Literal, URIRef
    graph = Graph(bind_namespaces="none")
    graph.parse(data=data, format="xml")
    scheme_ref = URIRef(scheme)
    members = set(graph.subjects(URIRef(SKOS + "inScheme"), scheme_ref)) | {scheme_ref}
    kept = Graph(bind_namespaces="none")
    for s, p, o in graph:
        if s not in members or not isinstance(s, URIRef):
            continue
        if str(p) not in KEPT_PREDICATES and not (s == scheme_ref and str(p) in SCHEME_PREDICATES):
            continue
        if isinstance(o, Literal) and o.language and not o.language.lower().startswith("en"):
            continue
        if not isinstance(o, (Literal, URIRef)):
            continue
        kept.add((s, p, o))
    text = "".join(sorted(line + "\n" for line in kept.serialize(format="nt").splitlines() if line.strip()))
    version = [str(v) for v in graph.objects(scheme_ref, URIRef(OWL + "versionInfo"))]
    return text.encode("utf-8"), {"official_triples": len(graph), "derived_triples": len(kept),
                                  "concepts": len(members) - 1, "scheme_version": version}


def http_get(url: str, accept: str, timeout: int = 180) -> tuple:
    """(status, final URL, bytes) of a GET, with bounded retries for transient publisher errors."""
    request = urllib.request.Request(url, headers={"Accept": accept, "User-Agent": USER_AGENT})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return getattr(response, "status", None), response.geturl(), response.read()
        except Exception as exc:
            if attempt == 3:
                raise SourceError(f"{url}: download failed ({type(exc).__name__}: {exc})") from exc
            print(f"  retry {attempt + 1} after {type(exc).__name__}", file=sys.stderr)
            time.sleep(5 * (attempt + 1))


def _present(directory: Path, relative: str, expected: str) -> bool:
    path = directory / relative
    return path.is_file() and sha256(path.read_bytes()) == expected


def write_atomically(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` through a new, uniquely named temporary file of the same directory (created
    exclusively, so an existing file or link is never followed), then replace ``path`` in one step. Nothing is left
    behind on failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise



def verify_source(name: str, record: dict, directory: Path) -> Optional[str]:
    """None when the source (and, for an EU table, its official copy) is present with its pinned bytes."""
    paths = [(record["path"], record["sha256"])]
    if record.get("official_copy"):
        paths.append((record["official_copy"]["path"], record["official_copy"]["sha256"]))
    for relative, expected in paths:
        path = directory / relative
        if not path.is_file():
            return f"{name}: {relative} is missing"
        if sha256(path.read_bytes()) != expected:
            return f"{name}: {relative} differs from its pinned SHA-256"
    return None


def fetch_source(name: str, record: dict, directory: Path, opener: Opener = http_get) -> dict:
    """Obtain one source in ``directory``; returns what was done. Raises ``SourceError`` on any pin mismatch."""
    if verify_source(name, record, directory) is None:
        return {"state": "present"}
    status, final_url, data = opener(record["url"], record.get("accept", "*/*"))
    official = record.get("official_copy")
    received = official or record
    if len(data) != received["bytes"] or sha256(data) != received["sha256"]:
        raise SourceError(f"{name}: {record['url']} served {len(data)} bytes, SHA-256 {sha256(data)}; the pin is "
                          f"{received['bytes']} bytes, SHA-256 {received['sha256']}. Not used.")
    if official:
        derived, stats = derive_eu_table(data, record["scheme"])
        if sha256(derived) != record["sha256"]:
            raise SourceError(f"{name}: the {EU_FILTER_VERSION} derivative of the pinned table has SHA-256 "
                              f"{sha256(derived)}, not {record['sha256']}. Not used.")
        write_atomically(directory / official["path"], data)
        write_atomically(directory / record["path"], derived)
    else:
        write_atomically(directory / record["path"], data)
    return {"state": "downloaded", "status": status, "final_url": final_url,
            "retrieved_at": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()}


def fetch(directory: Path = DEFAULT_SOURCES_DIR, only: Optional[Iterable[str]] = None, *,
          sources: Optional[Dict[str, dict]] = None, opener: Opener = http_get) -> Dict[str, dict]:
    """Fetch the selected sources (default: all); one record per source. Every failure is collected and raised
    together as ``SourceError`` after the others were attempted."""
    sources = load_sources() if sources is None else sources
    selected = sorted(sources) if only is None else sorted(set(only))
    unknown = sorted(set(selected) - set(sources))
    if unknown:
        raise ValueError("unknown sources: " + ", ".join(unknown))
    directory = Path(directory)
    records, failures = {}, []
    for name in selected:
        try:
            records[name] = fetch_source(name, sources[name], directory, opener)
        except SourceError as exc:
            failures.append(str(exc))
            records[name] = {"state": "failed"}
    downloaded = {k: v for k, v in records.items() if v["state"] == "downloaded"}
    if downloaded:
        record_path = directory / RECORD
        previous = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else {}
        previous.update(downloaded)
        write_atomically(record_path, (json.dumps(previous, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    if failures:
        raise SourceError("\n".join(failures))
    return records


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation.nl2shacl.ontologies.fetch",
                                     description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", nargs="+", help="source names of sources.json (default: all)")
    parser.add_argument("--sources-dir", type=Path, default=DEFAULT_SOURCES_DIR)
    args = parser.parse_args(argv)
    try:
        records = fetch(args.sources_dir, args.only)
    except (SourceError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for name, record in records.items():
        print(f"{name}: {record['state']}")
    print(f"{len(records)} sources verified in {args.sources_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
