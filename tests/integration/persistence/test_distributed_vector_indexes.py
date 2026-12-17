"""The distributed vector indexes of the benchmark ontologies: installed in a clean store, never re-embedded.

    python tests/integration/persistence/test_distributed_vector_indexes.py

Every benchmark ontology is prepared in a fresh store (canonical document, graph, catalog) and its index in
``external/ontologies/<dataset>/index/`` is installed with ``import_vector_index``. The embedding provider is a spy
that fails on any call: entity texts are never embedded. Each installed index is the index of exactly the prepared
document in the pinned Qwen3 Embedding 0.6B space, is found again by the ordinary store lookup, and answers stub
query vectors exactly as a brute-force cosine over the distributed matrices. ChemROF ships no index (its canonical
document differs from the one its historical index was built for), so it is prepared without one.
"""
from tests.support.paths import ROOT as TEST_ROOT

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = TEST_ROOT
from evaluation.nl2shacl import prepare_ontologies  # noqa: E402
from text2shacl.ontology.embeddings.embeddings import QWEN3_SPEC, Embedder  # noqa: E402
from text2shacl.ontology.embeddings.representations import REPRESENTATIONS  # noqa: E402
from text2shacl.ontology.embeddings.vector_index import (INDEX_FILES, ensure_vector_index,  # noqa: E402
                                                         open_vector_index)
from text2shacl.ontology.store import OntologyStore  # noqa: E402

CHECKS = []
INDEXED = ("dbpedia", "dcat", "epo", "invoice", "snik")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(("ok   " if condition else "FAIL ") + name)


class Spy:
    """The pinned embedding space, with a provider that must never be called."""
    spec = QWEN3_SPEC

    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        raise AssertionError("an entity text was sent to the embedding provider")


def brute_force(directory: Path, representation: str, query: np.ndarray, k: int):
    """Independent cosine ranking over the distributed files: (uri, score) of the k best rows, ties by uri."""
    rows = json.loads((directory / "rows.json").read_text(encoding="utf-8"))[representation]  # [uri, kind, ...]
    matrix = np.load(directory / f"{representation}.npy", allow_pickle=False)
    scores = matrix @ query
    order = sorted(range(len(rows)), key=lambda n: (-float(scores[n]), rows[n][0]))[:k]
    return [(rows[n][0], float(scores[n])) for n in order]


def main():
    spy = Spy()
    with tempfile.TemporaryDirectory(prefix="t2s-distributed-index-") as tmp:
        store = Path(tmp) / "store"
        records = prepare_ontologies.prepare_datasets(store, embedder_factory=lambda: Embedder(spy))
        check(f"the six benchmark ontologies are prepared in a clean store ({sorted(records)})",
              sorted(records) == ["chemrof", *INDEXED])
        check("five distributed indexes are installed, ChemROF has none, and no entity text is embedded",
              all(records[d]["vectors"]["state"] == "imported" for d in INDEXED)
              and records["chemrof"]["vectors"] == {"state": "not distributed"}
              and prepare_ontologies.distributed_index("chemrof") is None and spy.calls == 0)
        manifest = prepare_ontologies.load_ontology_manifest(
            prepare_ontologies.load_benchmark_config(prepare_ontologies.DEFAULT_CONFIG).ontology_manifest, REPO)
        rng = np.random.default_rng(20261217)
        for dataset in INDEXED:
            source = REPO / "external" / "ontologies" / dataset / "index"
            shipped = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
            ready = OntologyStore(store).prepare(manifest.datasets[dataset].spec(REPO))
            embedder = Embedder(spy)
            index = open_vector_index(ready, embedder)
            contract = shipped["contract"]
            check(f"{dataset}: the distributed index is the one of the prepared document in the pinned space "
                  f"({shipped['key']})",
                  index is not None and index.directory.name == shipped["key"]
                  and contract["ontology_identity"] == ready.identity
                  and contract["document_sha256"] == ready.manifest["document"]["sha256"]
                  and contract["embedding_space"]["revision"] == QWEN3_SPEC.revision
                  and contract["embedding_space"]["dimensions"] == 1024
                  and sorted(p.name for p in source.iterdir()) == sorted(INDEX_FILES))
            matrices = [index.matrices[r] for r in REPRESENTATIONS]
            check(f"{dataset}: float32 little-endian matrices of 1024 columns with unit rows, as distributed",
                  all(m.dtype == np.dtype("<f4") and m.shape[1] == 1024
                      and np.allclose(np.linalg.norm(m, axis=1), 1.0, atol=1e-3) for m in matrices if len(m))
                  and all(np.array_equal(index.matrices[r], np.load(source / f"{r}.npy", allow_pickle=False))
                          for r in REPRESENTATIONS))
            reused = ensure_vector_index(ready, embedder)
            check(f"{dataset}: the ordinary lookup reuses the installed index, without any provider call",
                  reused.directory == index.directory and spy.calls == 0)
            queries = rng.standard_normal((3, 1024)).astype(np.float32)
            queries /= np.linalg.norm(queries, axis=1, keepdims=True)
            same = True
            for query in queries:
                for representation in REPRESENTATIONS:
                    got = index.search(query, representation, k=20)
                    expected = brute_force(source, representation, query, 20)
                    same = same and [u for u, _ in got] == [u for u, _ in expected] and np.allclose(
                        [s for _, s in got], [s for _, s in expected], atol=1e-6)
            check(f"{dataset}: stub query vectors retrieve the same candidates, order and scores as a brute-force "
                  "cosine over the distributed files", same)
    check("no embedding provider call in the whole suite", spy.calls == 0)
    ok = all(CHECKS)
    print(f"{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
