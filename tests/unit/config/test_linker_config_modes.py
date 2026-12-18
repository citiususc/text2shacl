"""The Ontology Linker's configuration in one block per retrieval mode — offline (fake embedders, no network).

    python tests/unit/config/test_linker_config_modes.py

``ontology_linker.non_hybrid_lexical`` (the lexical retention whenever the hybrid policy does not run),
``ontology_linker.semantic`` (``enabled``, ``source``, and ``in_run`` for the in-run index only) and
``ontology_linker.hybrid`` (the vector-index RRF policy). Checked on the policy the workflow ACTUALLY wires
(``_linker_factory``): the resolved values are the former defaults (lexical 5 / 0.0; hybrid 10 / 50 / k 0 / flat),
a value of one mode never changes another mode's effective policy, a key given for the wrong mode is refused, and
the former flat keys (``lexical``, ``semantic.limit``, ``semantic.candidate_limit``, ...) are refused, never aliased.
"""
from tests.support.paths import ROOT as TEST_ROOT
import inspect
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent

import yaml  # noqa: E402

from text2shacl.config import RunConfigError, load_run_config  # noqa: E402
from text2shacl.ontology.embeddings.embeddings import Embedder  # noqa: E402
from text2shacl.ontology.retrieval.hybrid import LinkerHybridPolicy  # noqa: E402
from text2shacl.workflows.full.workflow import _linker_factory  # noqa: E402

CHECKS = []
DATA = (TEST_ROOT / "examples" / "data").resolve()
IN_RUN = {"backend": "databricks", "model": "fake-embedding", "limit": 7, "min_score": 0.25}


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def load(linker):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "run.yaml"
        data = {"input": {"constraint_file": str(DATA / "requirement.txt"), "ontology_file": str(DATA / "library.ttl")},
                "inference": {"backend": "databricks", "model": "m"}}
        if linker is not None:
            data["ontology_linker"] = linker
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        return load_run_config(str(path))


def refused(linker, where):
    try:
        load(linker)
    except RunConfigError as exc:
        return where in str(exc)
    return False


class _InRunEmbeddings:
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


def effective(linker, embeddings):
    """(retrieval policy, hybrid policy, channel) the workflow wires for this ``ontology_linker`` section."""
    settings = load(linker).ontology_linker
    with patch.dict(os.environ, {"TEXT2SHACL_ONTOLOGY_EMBEDDINGS": "on"}):
        factory = _linker_factory(settings, embeddings)
    cells = inspect.getclosurevars(factory).nonlocals
    return cells["retrieval"], cells["hybrid"], factory.semantic_channel


def main():
    vector = Embedder.__new__(Embedder)  # an Embedder by type; never called here (nothing is linked)
    in_run = _InRunEmbeddings()

    default = load(None).ontology_linker
    check("defaults: lexical 5 / 0.0, semantic on from the vector index, hybrid 10 / 50 / k 0 / flat, no in_run block",
          (default.non_hybrid_lexical.limit, default.non_hybrid_lexical.min_score) == (5, 0.0)
          and default.semantic.enabled and default.semantic.source == "vector_index" and default.semantic.in_run is None
          and (default.hybrid.candidate_limit, default.hybrid.depth, default.hybrid.rrf_k,
               default.hybrid.vector_fusion) == (10, 50, 0, "flat"))
    retrieval, hybrid, channel = effective(None, vector)
    check("the wired default: vector channel with LinkerHybridPolicy() (the production hybrid policy, unchanged)",
          channel == "vector_index" and hybrid == LinkerHybridPolicy())
    check("... and the non-hybrid lexical retention resolved to its defaults (used only without the hybrid policy)",
          (retrieval.lexical_limit, retrieval.lexical_min_score) == (5, 0.0) and retrieval.semantic_limit is None)

    _, hybrid_changed, _ = effective({"non_hybrid_lexical": {"limit": 2, "min_score": 0.9}}, vector)
    check("a non_hybrid_lexical value never changes the hybrid policy", hybrid_changed == LinkerHybridPolicy())
    retrieval_h, hybrid_h, _ = effective({"hybrid": {"candidate_limit": 4, "depth": 20, "rrf_k": 60,
                                                     "vector_fusion": "grouped"}}, vector)
    check("a hybrid value changes the hybrid policy, never the non-hybrid lexical retention",
          (hybrid_h.candidate_limit, hybrid_h.depth, hybrid_h.rrf_k, hybrid_h.vector_fusion) == (4, 20, 60, "grouped")
          and (retrieval_h.lexical_limit, retrieval_h.lexical_min_score) == (5, 0.0))

    linker = {"semantic": {"in_run": IN_RUN}, "non_hybrid_lexical": {"limit": 3, "min_score": 0.1}}
    settings = load(linker).ontology_linker
    check("in_run: an in_run block selects the in-run index (source inferred), no hybrid policy resolved",
          settings.semantic.source == "in_run" and settings.semantic.in_run.limit == 7 and settings.hybrid is None)
    retrieval, hybrid, channel = effective(linker, in_run)
    check("in_run wired: its own semantic retention, the non-hybrid lexical one, no RRF",
          channel == "in_run" and hybrid is None and (retrieval.semantic_limit, retrieval.semantic_min_score) == (7, 0.25)
          and (retrieval.lexical_limit, retrieval.lexical_min_score) == (3, 0.1))

    linker = {"semantic": {"enabled": False}}
    settings = load(linker).ontology_linker
    retrieval, hybrid, channel = effective(linker, None)
    check("semantic disabled: exact + lexical only, the non-hybrid lexical retention, no hybrid policy",
          settings.hybrid is None and channel == "disabled_by_configuration" and hybrid is None
          and (retrieval.lexical_limit, retrieval.lexical_min_score) == (5, 0.0))
    with patch.dict(os.environ, {"TEXT2SHACL_ONTOLOGY_EMBEDDINGS": "off"}):
        factory = _linker_factory(load(None).ontology_linker, None)
    cells = inspect.getclosurevars(factory).nonlocals
    check("vector channel off by environment: the non-hybrid lexical retention applies, no hybrid policy",
          factory.semantic_channel.startswith("disabled_by_environment") and cells["hybrid"] is None
          and cells["retrieval"].lexical_limit == 5)

    for name, linker, where in (
            ("hybrid key with the in-run index", {"semantic": {"in_run": IN_RUN}, "hybrid": {"depth": 20}},
             "ontology_linker.hybrid.depth"),
            ("hybrid key with the semantic channel disabled", {"semantic": {"enabled": False}, "hybrid": {"rrf_k": 1}},
             "ontology_linker.hybrid.rrf_k"),
            ("in_run block with source vector_index", {"semantic": {"source": "vector_index", "in_run": IN_RUN}},
             "ontology_linker.semantic.in_run"),
            ("source in_run without its block", {"semantic": {"source": "in_run"}}, "ontology_linker.semantic.in_run"),
            ("an incomplete in_run block", {"semantic": {"in_run": {k: v for k, v in IN_RUN.items() if k != "limit"}}},
             "ontology_linker.semantic.in_run.limit"),
            ("candidate_limit above depth", {"hybrid": {"candidate_limit": 60}}, "ontology_linker.hybrid.candidate_limit"),
            ("retired flat key lexical", {"lexical": {"limit": 5}}, "ontology_linker"),
            ("retired flat key semantic.candidate_limit", {"semantic": {"candidate_limit": 10}}, "ontology_linker.semantic"),
            ("retired flat key semantic.limit", {"semantic": {"limit": 5}}, "ontology_linker.semantic"),
            ("retired flat key semantic.backend", {"semantic": {"backend": "databricks"}}, "ontology_linker.semantic")):
        check(f"refused: {name}", refused(linker, where))
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
