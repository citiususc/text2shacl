"""Build the six definitive benchmark ontology files from ``evaluation/nl2shacl/ontologies/bundles.json``.

    python -m evaluation.nl2shacl.ontologies.build [--only DATASET ...] [--sources-dir DIR] [--output-dir DIR] [--check]

For each dataset, ``<output-dir>/<dataset>/ontology.ttl`` (default ``external/ontologies/``, not distributed) is:

* ``copy``: one source document, byte for byte (its SHA-256 is verified);
* ``convert``: one source document parsed in its format and serialized as Turtle by rdflib's Turtle serializer
  with its default namespace bindings (no triple added, removed or rewritten);
* ``union``: the RDF union of the recipe's documents and of the imports they declare that the recipe's import map
  resolves. Loaded with ``text2shacl.ontology.loader`` (every document parsed on its own, its blank nodes kept
  apart) and serialized as Text2SHACL's canonical Turtle (sorted statements, canonical blank-node labels).

The sources are the files of ``--sources-dir`` fetched by ``evaluation.nl2shacl.ontologies.fetch`` (verified again
against ``sources.json``) and the NL2SHACL-Dataset checkout (``external/nl2shacl/dataset``). Every output is compared
with the bytes and SHA-256 pinned for it in ``evaluation/nl2shacl/ontologies/manifest.json``, the files the
benchmark runs read: an output that differs is never installed and the command fails. ``<output-dir>/PROVENANCE.json``
records, per dataset, the loader manifest, triple counts and output hash. ``--check`` builds in memory and compares
with the files already on disk (nothing written).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, Optional

REPO = Path(__file__).resolve().parents[3]
if str(REPO / "src") not in sys.path:  # run from a source tree (not installed)
    sys.path.insert(0, str(REPO / "src"))

from evaluation.nl2shacl.ontologies.fetch import (  # noqa: E402
    DEFAULT_SOURCES_DIR, load_sources, verify_source, write_atomically)

RECIPE = Path(__file__).resolve().parent / "bundles.json"
BENCHMARK_MANIFEST = REPO / "evaluation" / "nl2shacl" / "ontologies" / "manifest.json"
DEFAULT_OUTPUT_DIR = REPO / "external" / "ontologies"
BUILDER_VERSION = "ontology_bundles_builder/2"
SOURCES_PREFIX = "external/ontology_sources/"


class BuildError(RuntimeError):
    """A dataset that cannot be built with its pinned bytes."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_path(path: str, sources_dir: Path) -> Path:
    """A recipe path: ``external/ontology_sources/<p>`` is ``<sources_dir>/<p>``; anything else is repository-relative."""
    if path.startswith(SOURCES_PREFIX):
        root = Path(sources_dir).resolve()
        target = (root / path[len(SOURCES_PREFIX):]).resolve()
        if not target.is_relative_to(root):
            raise BuildError(f"unsafe source path: {path}")
        return target
    return REPO / path


def recipe_paths(entry: dict) -> list:
    if entry["mode"] in ("copy", "convert"):
        return [entry["source"]]
    return [d["path"] for d in entry["documents"]] + list(entry.get("import_map", {}).values())


def verify_inputs(dataset: str, entry: dict, sources_dir: Path, sources: Dict[str, dict]) -> None:
    """Every file the recipe reads exists; a file of the sources directory also has its pinned SHA-256."""
    by_path = {record["path"]: name for name, record in sources.items()}
    for path in recipe_paths(entry):
        target = source_path(path, sources_dir)
        if path.startswith(SOURCES_PREFIX):
            name = by_path.get(path[len(SOURCES_PREFIX):])
            problem = (f"{path} is not a source of sources.json" if name is None
                       else verify_source(name, sources[name], Path(sources_dir)))
            if problem:
                raise BuildError(f"{dataset}: {problem}. Obtain the pinned sources with "
                                 f"python -m evaluation.nl2shacl.ontologies.fetch --sources-dir {sources_dir}")
        elif not target.is_file():
            raise BuildError(f"{dataset}: {path} is missing (the NL2SHACL-Dataset checkout is installed by "
                             "python -m evaluation.nl2shacl.setup --install)")


def build_union(dataset: str, entry: dict, sources_dir: Path):
    from rdflib import Graph

    from text2shacl.ontology.loader import OntologyDocument, OntologySpec, load_ontology
    from text2shacl.ontology.store import _canonical_document
    spec = OntologySpec(name=dataset, base_dir=str(REPO),
                        documents=tuple(OntologyDocument(path=str(source_path(d["path"], sources_dir)),
                                                         format=d.get("format")) for d in entry["documents"]),
                        imports=entry.get("imports", "local"),
                        import_map={k: str(source_path(v, sources_dir)) for k, v in entry.get("import_map", {}).items()},
                        unresolved_imports="record")
    started = time.perf_counter()
    loaded = load_ontology(spec)
    text, labelling = _canonical_document(loaded.graph)
    # Round trip: the canonical document of the re-parsed output must be the output itself.
    reparsed = Graph(bind_namespaces="none").parse(data=text, format="turtle")
    again, _ = _canonical_document(reparsed)
    manifest = loaded.manifest()
    record = {"mode": "union", "version": entry.get("version"), "notes": entry.get("notes", []),
              "excluded": entry.get("excluded", []),
              "roles": {d["path"]: d.get("role") for d in entry["documents"]},
              "loader": _portable(manifest, sources_dir),
              "unresolved_imports": [i["iri"] for i in manifest["imports"] if i["status"] == "unresolved"],
              "union_triples": len(loaded.graph), "output_triples": len(reparsed),
              "bnode_labelling": labelling, "round_trip_identical": again == text,
              "build_seconds": round(time.perf_counter() - started, 2)}
    if not record["round_trip_identical"] or len(reparsed) != len(loaded.graph):
        raise BuildError(f"{dataset}: the canonical serialization does not round-trip")
    return text.encode("utf-8"), record


def build_copy(dataset: str, entry: dict, sources_dir: Path):
    from rdflib import Graph
    data = source_path(entry["source"], sources_dir).read_bytes()
    expected = entry.get("sha256")
    if expected and _sha(data) != expected:
        raise BuildError(f"{dataset}: {entry['source']} SHA-256 {_sha(data)} differs from the recipe's {expected}")
    graph = Graph(bind_namespaces="none").parse(data=data, format="turtle")
    return data, {"mode": "copy", "version": entry.get("version"), "source": entry["source"],
                  "source_sha256": _sha(data), "provenance": entry.get("provenance"),
                  "official_url": entry.get("official_url"), "output_triples": len(graph)}


def build_convert(dataset: str, entry: dict, sources_dir: Path):
    import rdflib
    from rdflib.compare import isomorphic
    source = source_path(entry["source"], sources_dir)
    graph = rdflib.Graph().parse(str(source), format=entry["format"])
    data = graph.serialize(format="turtle").encode("utf-8")
    reparsed = rdflib.Graph().parse(data=data, format="turtle")
    if not isomorphic(graph, reparsed):
        raise BuildError(f"{dataset}: the Turtle serialization is not isomorphic to {entry['source']}")
    return data, {"mode": "convert", "version": entry.get("version"), "source": entry["source"],
                  "source_format": entry["format"], "source_sha256": _sha(source.read_bytes()),
                  "provenance": entry.get("provenance"), "serializer": f"rdflib {rdflib.__version__} turtle",
                  "output_triples": len(reparsed), "isomorphic_to_source": True}


BUILDERS = {"copy": build_copy, "convert": build_convert, "union": build_union}


def _portable(value, sources_dir: Path):
    """The loader manifest with machine paths written relative to the repository or the sources directory."""
    roots = [(str(Path(sources_dir).resolve()) + "/", SOURCES_PREFIX), (str(REPO) + "/", "")]
    if isinstance(value, dict):
        return {k: _portable(v, sources_dir) for k, v in value.items()}
    if isinstance(value, list):
        return [_portable(v, sources_dir) for v in value]
    if isinstance(value, str):
        for root, prefix in roots:
            if value.startswith(root):
                return prefix + value[len(root):]
    return value


def pinned_outputs(path: Optional[Path] = None) -> Dict[str, dict]:
    """dataset -> {path, bytes, sha256} of the definitive file the benchmark runs read."""
    manifest = json.loads(Path(path or BENCHMARK_MANIFEST).read_text(encoding="utf-8"))
    return {name: entry["documents"][0] for name, entry in manifest["datasets"].items()}


def build(sources_dir: Path = DEFAULT_SOURCES_DIR, output_dir: Optional[Path] = None,
          only: Optional[Iterable[str]] = None, *, check: bool = False,
          recipe_path: Optional[Path] = None, sources: Optional[Dict[str, dict]] = None,
          pins: Optional[Dict[str, dict]] = None) -> Dict[str, dict]:
    """Build the selected datasets (default: all) into ``output_dir`` (default ``external/ontologies``); one record
    per dataset. Every failure is collected and raised together as ``BuildError`` after the others were built."""
    output_dir = DEFAULT_OUTPUT_DIR if output_dir is None else output_dir
    recipe_bytes = Path(recipe_path or RECIPE).read_bytes()
    recipe = json.loads(recipe_bytes)
    sources = load_sources() if sources is None else sources
    pins = pinned_outputs() if pins is None else pins
    selected = list(recipe["datasets"]) if only is None else sorted(set(only))
    unknown = sorted(set(selected) - set(recipe["datasets"]))
    if unknown:
        raise ValueError("unknown datasets: " + ", ".join(unknown))
    output_dir = Path(output_dir)
    records, failures = {}, []
    for dataset in selected:
        entry = recipe["datasets"][dataset]
        target = output_dir / dataset / "ontology.ttl"
        try:
            verify_inputs(dataset, entry, sources_dir, sources)
            data, record = BUILDERS[entry["mode"]](dataset, entry, sources_dir)
        except (BuildError, OSError, ValueError) as exc:
            failures.append(f"{dataset}: {exc}" if not str(exc).startswith(dataset) else str(exc))
            records[dataset] = {"state": "failed"}
            continue
        pin = pins.get(dataset, {})
        record.update(output_sha256=_sha(data), output_bytes=len(data),
                      pinned_sha256=pin.get("sha256"), matches_pin=_sha(data) == pin.get("sha256"))
        if not record["matches_pin"]:
            failures.append(f"{dataset}: built {len(data)} bytes, SHA-256 {_sha(data)}; the benchmark pins "
                            f"{pin.get('bytes')} bytes, SHA-256 {pin.get('sha256')}. Not installed.")
            records[dataset] = {**record, "state": "differs"}
            continue
        if check:
            same = target.is_file() and target.read_bytes() == data
            records[dataset] = {**record, "state": "identical" if same else "absent or different on disk"}
            if not same:
                failures.append(f"{dataset}: {target} is absent or differs from the pinned build")
            continue
        state = "present"
        if not (target.is_file() and target.read_bytes() == data):
            write_atomically(target, data)
            state = "built"
        records[dataset] = {**record, "state": state}
    if not check and any(r.get("state") in ("built", "present") for r in records.values()):
        provenance_path = output_dir / "PROVENANCE.json"
        provenance = (json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.is_file()
                      else {"datasets": {}})
        provenance.update(builder_version=BUILDER_VERSION, recipe="evaluation/nl2shacl/ontologies/bundles.json",
                          recipe_sha256=_sha(recipe_bytes))
        provenance.setdefault("datasets", {}).update(
            {d: {k: v for k, v in r.items() if k != "state"} for d, r in records.items()
             if r.get("state") in ("built", "present")})
        output_dir.mkdir(parents=True, exist_ok=True)
        provenance_path.write_text(json.dumps(provenance, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    if failures:
        raise BuildError("\n".join(failures))
    return records


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation.nl2shacl.ontologies.build",
                                     description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", nargs="+", help="datasets to build (default: all)")
    parser.add_argument("--sources-dir", type=Path, default=DEFAULT_SOURCES_DIR)
    parser.add_argument("--output-dir", type=Path, default=None, help="default: external/ontologies")
    parser.add_argument("--check", action="store_true", help="compare with the files on disk; write nothing")
    args = parser.parse_args(argv)
    try:
        records = build(args.sources_dir, args.output_dir, args.only, check=args.check)
    except (BuildError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for dataset, record in records.items():
        print(f"{dataset}: {record['state']} ({record['output_triples']} triples, {record['output_bytes']} bytes, "
              f"sha256 {record['output_sha256'][:16]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
