"""Obtain, build and prepare the six benchmark ontologies (the benchmark's single preparation entry point).

    python -m evaluation.nl2shacl.prepare_ontologies [--only DATASET ...] [--store DIR] [--sources-dir DIR]
        [--embeddings auto|on|off] [--import-index DIR] [--manifest OUT.json]

Neither the ontologies nor vector indexes are distributed. For each selected dataset of the benchmark's ontology
manifest (``evaluation/nl2shacl/ontologies/manifest.json``, which pins the bytes and SHA-256 of every definitive
file):

1. if ``external/ontologies/<dataset>/ontology.ttl`` is absent or differs from its pin, its public sources are
   downloaded and verified (``evaluation.nl2shacl.ontologies.fetch``, pins in ``ontologies/sources.json``) and the
   file is built (``evaluation.nl2shacl.ontologies.build``, recipes in ``ontologies/bundles.json``). A file that
   cannot be obtained with its pinned bytes is not installed and the dataset fails (fail closed);
2. the file is prepared in the Ontology Store with the generic preparation of ``scripts/prepare_ontology.py``
   (canonical document, graph, catalog) and its vector index follows the same policy: ``--embeddings auto`` (default:
   on unless ``TEXT2SHACL_ONTOLOGY_EMBEDDINGS=off``) builds it with the configured embedding provider, ``off`` prepares
   no vectors (a run builds them when it needs them), and ``--import-index DIR`` installs an existing index from
   ``DIR/<dataset>/index/`` instead (validated against the prepared document and the embedding space, never
   re-embedded; an incompatible or damaged index is an error). Regenerated embeddings need not be numerically
   identical to the ones of the published campaigns.

The NL2SHACL-Dataset checkout the recipes read is installed by ``python -m evaluation.nl2shacl.setup --install``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (REPO_ROOT / "src", REPO_ROOT):  # run from a source tree (not installed)
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from evaluation.nl2shacl.config import DEFAULT_CONFIG, load_benchmark_config  # noqa: E402
from evaluation.nl2shacl.full_ontology import load_ontology_manifest, verify_files  # noqa: E402
from evaluation.nl2shacl.ontologies import build as bundles  # noqa: E402
from evaluation.nl2shacl.ontologies import fetch as sources  # noqa: E402
from scripts.prepare_ontology import prepare as prepare_ontology  # noqa: E402
from text2shacl.ontology.embeddings.embeddings import Embedder, EmbeddingModelChanged  # noqa: E402
from text2shacl.ontology.embeddings.vector_index import VectorIndexError  # noqa: E402
from text2shacl.ontology.embeddings.vector_resources import default_embedder  # noqa: E402
from text2shacl.ontology.store import default_store_root  # noqa: E402

LOCAL_ERRORS = (OSError, ValueError, VectorIndexError, EmbeddingModelChanged, sources.SourceError,
                bundles.BuildError)


def sources_for(dataset: str, recipe: dict, pinned: Dict[str, dict]) -> List[str]:
    """The names of ``sources.json`` that ``dataset``'s recipe reads."""
    by_path = {record["path"]: name for name, record in pinned.items()}
    prefix = bundles.SOURCES_PREFIX
    return sorted(by_path[p[len(prefix):]] for p in bundles.recipe_paths(recipe["datasets"][dataset])
                  if p.startswith(prefix))


def obtain(dataset: str, entry, *, sources_dir: Path, opener=sources.http_get) -> str:
    """Make ``dataset``'s definitive file present with its pinned bytes: ``present`` (nothing fetched or built) or
    ``built``. Raises ``SourceError`` / ``BuildError`` when it cannot (nothing is installed then)."""
    try:
        verify_files(entry, REPO_ROOT)
        return "present"
    except (OSError, ValueError):
        pass
    recipe = json.loads(bundles.RECIPE.read_text(encoding="utf-8"))
    pinned = sources.load_sources()
    needed = sources_for(dataset, recipe, pinned)
    if needed:
        sources.fetch(sources_dir, needed, sources=pinned, opener=opener)
    bundles.build(sources_dir, None, [dataset], sources=pinned)
    verify_files(entry, REPO_ROOT)
    return "built"


def prepare_datasets(store: Path, *, only: Optional[Iterable[str]] = None, manifest_path: Optional[Path] = None,
                     sources_dir: Path = sources.DEFAULT_SOURCES_DIR, embeddings: str = "auto",
                     import_index: Optional[Path] = None,
                     embedder_factory: Callable[[], Embedder] = default_embedder,
                     opener=sources.http_get) -> Tuple[Dict[str, dict], List[str]]:
    """Obtain and prepare the selected datasets (default: all) in ``store``: (one record per dataset, failures).
    A failed dataset does not stop the others."""
    if import_index is not None and embeddings == "off":
        raise ValueError("--import-index installs vector indexes: it cannot be combined with --embeddings off")
    manifest_path = manifest_path or load_benchmark_config(DEFAULT_CONFIG).ontology_manifest
    manifest = load_ontology_manifest(manifest_path, REPO_ROOT)
    selected = sorted(manifest.datasets) if only is None else sorted(set(only))
    unknown = sorted(set(selected) - set(manifest.datasets))
    if unknown:
        raise ValueError("unknown datasets: " + ", ".join(unknown))
    records, failures = {}, []
    for dataset in selected:
        entry = manifest.datasets[dataset]
        try:
            state = obtain(dataset, entry, sources_dir=sources_dir, opener=opener)
            index = None
            if import_index is not None:
                candidate = Path(import_index) / dataset / "index"
                index = candidate if candidate.is_dir() else None
            policy = embeddings if import_index is None else ("on" if index is not None else "off")
            ready, record = prepare_ontology(entry.spec(REPO_ROOT), store, embeddings=policy,
                                             embedder_factory=embedder_factory, import_index=index)
            vectors = record["vectors"]
            if import_index is not None and index is None:
                vectors = {"state": f"no index in {Path(import_index) / dataset / 'index'}"}
            records[dataset] = {"ontology": state, "identity": ready.identity,
                                "state": record["state"], "document": record["document"],
                                "path": record["path"], "vectors": vectors}
        except LOCAL_ERRORS as exc:
            failures.append(f"{dataset}: {exc}")
            records[dataset] = {"state": "failed"}
    return records, failures


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation.nl2shacl.prepare_ontologies",
                                     description=__doc__.split("\n")[0])
    parser.add_argument("--only", nargs="+", help="datasets to prepare (default: all)")
    parser.add_argument("--store", type=Path, default=None, help="Ontology Store root (default: the user's store)")
    parser.add_argument("--sources-dir", type=Path, default=sources.DEFAULT_SOURCES_DIR,
                        help="where the public sources are downloaded (default: external/ontology_sources)")
    parser.add_argument("--embeddings", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--import-index", type=Path,
                        help="install existing indexes from DIR/<dataset>/index/ instead of building them")
    parser.add_argument("--manifest", type=Path, help="write the preparation records to this JSON file")
    args = parser.parse_args(argv)
    try:
        records, failures = prepare_datasets(args.store or default_store_root(), only=args.only,
                                             sources_dir=args.sources_dir, embeddings=args.embeddings,
                                             import_index=args.import_index)
    except Exception as exc:
        # Provider exception text can carry a request/secret: only local validation errors are displayed.
        print(f"error: {exc if isinstance(exc, LOCAL_ERRORS) else type(exc).__name__}", file=sys.stderr)
        return 2
    for dataset, record in records.items():
        print(json.dumps({dataset: record}, sort_keys=True))
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for failure in failures:
        print(f"error: {failure}", file=sys.stderr)
    return 2 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
