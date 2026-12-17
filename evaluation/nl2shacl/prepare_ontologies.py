"""Prepare the benchmark ontologies in an Ontology Store and install their distributed vector indexes.

    python -m evaluation.nl2shacl.prepare_ontologies [--store DIR] [--only DATASET ...] [--manifest OUT.json]

For each dataset of the benchmark's ontology manifest (``evaluation/nl2shacl/nl2shacl-ontologies.json``, whose
paths are relative to the repository root): the pinned files are verified, the ontology is prepared with the
generic store (canonical document, graph, catalog), and the index distributed in
``external/ontologies/<dataset>/index/`` is installed with ``import_vector_index``. Nothing is embedded: an
incompatible or damaged index is an error, never rebuilt. A dataset without a distributed index is prepared
without one (its first run, or ``scripts/prepare_ontology.py --embeddings on``, builds it with the provider).
Querying an index still embeds each query in the same embedding space at run time.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:  # run from a source tree (not installed)
    sys.path.insert(0, str(REPO_ROOT / "src"))

from evaluation.nl2shacl.config import DEFAULT_CONFIG, load_benchmark_config  # noqa: E402
from evaluation.nl2shacl.full_ontology import load_ontology_manifest, verify_files  # noqa: E402
from text2shacl.ontology.embeddings.embeddings import Embedder, EmbeddingModelChanged  # noqa: E402
from text2shacl.ontology.embeddings.vector_index import VectorIndexError, import_vector_index  # noqa: E402
from text2shacl.ontology.embeddings.vector_resources import default_embedder  # noqa: E402
from text2shacl.ontology.store import OntologyStore, default_store_root  # noqa: E402

INDEX_ROOT = REPO_ROOT / "external" / "ontologies"


def distributed_index(dataset: str, root: Path = INDEX_ROOT) -> Optional[Path]:
    """The directory of ``dataset``'s distributed vector index, or None when none is distributed."""
    directory = root / dataset / "index"
    return directory if directory.is_dir() else None


def prepare_datasets(store: Path, *, manifest_path: Optional[Path] = None, only: Optional[Iterable[str]] = None,
                     embedder_factory: Callable[[], Embedder] = default_embedder,
                     index_root: Path = INDEX_ROOT) -> Dict[str, dict]:
    """Prepare the selected datasets in ``store`` and install their distributed indexes; one record per dataset."""
    manifest_path = manifest_path or load_benchmark_config(DEFAULT_CONFIG).ontology_manifest
    manifest = load_ontology_manifest(manifest_path, REPO_ROOT)
    selected = sorted(manifest.datasets) if only is None else sorted(set(only))
    unknown = sorted(set(selected) - set(manifest.datasets))
    if unknown:
        raise ValueError("unknown datasets: " + ", ".join(unknown))
    embedder = None
    records = {}
    for dataset in selected:
        entry = manifest.datasets[dataset]
        verify_files(entry, REPO_ROOT)
        ready = OntologyStore(store).prepare(entry.spec(REPO_ROOT))
        record = {"identity": ready.identity, "state": "reused" if ready.reused else "built",
                  "document": ready.manifest["document"], "path": str(ready.directory)}
        source = distributed_index(dataset, index_root)
        if source is None:
            record["vectors"] = {"state": "not distributed"}
        else:
            embedder = embedder or embedder_factory()
            index = import_vector_index(ready, source, embedder)
            record["vectors"] = {**index.stats(), "state": "imported", "path": str(index.directory),
                                 "contract": index.manifest["contract"]}
        records[dataset] = record
    return records


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation.nl2shacl.prepare_ontologies",
                                     description=__doc__.split("\n")[0])
    parser.add_argument("--store", type=Path, default=None, help="Ontology Store root (default: the user's store)")
    parser.add_argument("--only", nargs="+", help="datasets to prepare (default: all)")
    parser.add_argument("--manifest", type=Path, help="write the preparation records to this JSON file")
    args = parser.parse_args(argv)
    try:
        records = prepare_datasets(args.store or default_store_root(), only=args.only)
    except Exception as exc:
        # Provider exception text can carry a request/secret: only local validation errors are displayed.
        local = (OSError, ValueError, VectorIndexError, EmbeddingModelChanged)
        print(f"error: {exc if isinstance(exc, local) else type(exc).__name__}", file=sys.stderr)
        return 2
    for dataset, record in records.items():
        print(json.dumps({dataset: record}, sort_keys=True))
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
