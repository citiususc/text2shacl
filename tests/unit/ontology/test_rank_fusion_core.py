"""the ONE Reciprocal Rank Fusion core (``text2shacl.ontology.retrieval.rank_fusion``) — formula, vector fusions, tie-break,
exact protection and limits — its use by both retrieval facades, the single source of the production hybrid defaults,
and the ``retrieval_order`` invariant of a hybrid linking run (every ranked mention records its real order).

Offline: deterministic fake embeddings, temporary store and cache, no model or network call. Run with ``-B``.
"""
from __future__ import annotations
from tests.support.paths import ROOT as TEST_ROOT
from tests.support.architecture_contracts import semantic_core_file

import ast
import dataclasses
import hashlib
import os
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = TEST_ROOT
sys.dont_write_bytecode = True
_SANDBOX = tempfile.TemporaryDirectory(prefix="text2shacl-fusion-core-")
BASE = Path(_SANDBOX.name)
os.environ["TEXT2SHACL_ONTOLOGY_STORE"] = str(BASE / "store")
os.environ["TEXT2SHACL_EMBEDDING_CACHE"] = str(BASE / "cache")
os.environ["TEXT2SHACL_ONTOLOGY_EMBEDDINGS"] = "off"

import numpy as np  # noqa: E402

from text2shacl.ontology.retrieval import rank_fusion as F# noqa: E402
from text2shacl.ontology.retrieval import hybrid as H# noqa: E402
from text2shacl.understanding.linking import runner as runner_module# noqa: E402
from text2shacl.ontology.parsing import shared_ontology_graph  # noqa: E402
from text2shacl.ontology.embeddings.embeddings import (Embedder, EmbeddingCache, EmbeddingModelSpec,  # noqa: E402
                                                  ProviderBatch)
from text2shacl.understanding.linking.result import _validate_retrieval_order, retrieval_order_record  # noqa: E402
from text2shacl.understanding.linking.runner import RetrievalPolicy, build_constraint_linking_runner  # noqa: E402
from text2shacl.config.schema import HybridRetrievalSettings  # noqa: E402

CHECKS = []


def check(name, condition):
    good = bool(condition)
    CHECKS.append(good)
    print(("ok   " if good else "FAIL ") + name, flush=True)
    return good


def raises(error, operation):
    try:
        operation()
    except error:
        return True
    return False


# -- the formula, the vector fusions, the order, the selection --------------------------------------------------------

def formula_checks():
    scores = F.rrf({"a": ["x", "y"], "b": ["y"]}, 0, {})
    check("rrf: Σ w/(k+rank), ranks from 1, unweighted = 1", scores == {"x": 1.0, "y": 0.5 + 1.0})
    check("rrf: k shifts every rank", F.rrf({"a": ["x", "y"]}, 60, {}) == {"x": 1 / 61, "y": 1 / 62})
    check("rrf: per-channel weights (missing channel weight = 1)",
          F.rrf({"a": ["x"], "b": ["x"]}, 0, {"a": 2.0}) == {"x": 3.0})
    check("rrf: summation follows list order (float-exact against a manual left fold)",
          F.rrf({"a": ["x"], "b": ["x"], "c": ["x"]}, 3, {})["x"] == ((0.0 + 1 / 4) + 1 / 4) + 1 / 4)
    fused = F.fuse({"lexical": ["y", "x"]}, ["x"], 0, {})
    check("fuse: an exact match adds the rank-1 contribution after the ranked lists",
          fused == {"y": 1.0, "x": 0.5 + 1.0})
    check("fuse: the exact weight applies to the exact contribution",
          F.fuse({}, ["x"], 1, {"exact": 4.0}) == {"x": 2.0})
    check("fuse: an exact match not in any list still gets its contribution", F.fuse({"l": ["y"]}, ["x"], 0, {})["x"] == 1.0)

    lists = {"vec_lexical": ["a", "b", "c"], "vec_descriptive": ["c", "a"], "vec_structural": ["b"]}
    check("vector fusion flat: each representation its own list, same names and order",
          F.vector_fusion_lists(lists, "flat", 0, 50) == lists)
    grouped = F.vector_fusion_lists(lists, "grouped", 0, 50)
    expected = F.rrf(lists, 0, {})
    check("vector fusion grouped: one semantic list by unweighted RRF, (-score, uri)",
          grouped == {"semantic": sorted(expected, key=lambda u: (-expected[u], u))})
    check("vector fusion grouped: read to depth", F.vector_fusion_lists(lists, "grouped", 0, 2)["semantic"] == grouped[
        "semantic"][:2])
    check("vector fusion max: one semantic list by each term's best representation rank, then uri",
          F.vector_fusion_lists(lists, "max", 0, 50) == {"semantic": ["a", "b", "c"]})
    check("vector fusion: an unknown fusion is refused", raises(ValueError, lambda: F.vector_fusion_lists(lists, "sum", 0, 5)))

    best = F.best_channel_ranks(["e"], [["x", "e", "y"], ["y"]])
    check("best channel rank: an exact match ranks 1; otherwise the minimum over channels",
          best == {"e": 1, "x": 1, "y": 1} and F.best_channel_ranks([], [["a", "b"], ["c", "b"]])["b"] == 2)
    order = F.fused_order({"b": 1.0, "a": 1.0, "c": 1.0, "d": 2.0}, {"b": 1, "a": 2, "c": 1}, 99)
    check("fused order: score desc, then best single-channel rank, then URI (a URI no channel ranked: missing rank)",
          order == ["d", "b", "c", "a"])

    full, kept = F.select(["o1", "e1", "o2", "e2", "o3"], ["e1", "e2"], limit=1)
    check("select pin_exact: exact first (fused order kept among them), never cut; limit bounds the others",
          full == ["e1", "e2", "o1", "o2", "o3"] and kept == ["e1", "e2", "o1"])
    check("select limit None keeps everything (exact first)",
          F.select(["o1", "e1"], ["e1"], limit=None) == (["e1", "o1"], ["e1", "o1"]))
    check("select without pin: the fused order cut at the limit (exact matches may be cut)",
          F.select(["o1", "e1", "o2"], ["e1"], limit=1, pin_exact=False) == (["o1", "e1", "o2"], ["o1"]))
    check("select limit 0 with pin: only the exact matches", F.select(["o1", "e1"], ["e1"], limit=0)[1] == ["e1"])


# -- one core, one source of defaults ---------------------------------------------------------------------------------

FUSION_FUNCTIONS = {"rrf", "fuse", "vector_fusion_lists", "best_channel_ranks", "fused_order", "select",
                    "_semantic_group"}


def single_source_checks():
    policy = H.LinkerHybridPolicy()
    check("LinkerHybridPolicy defaults are LINKER_DEFAULTS (limit 10, depth 50, k 0, flat, three representations)",
          all(getattr(policy, k) == v for k, v in F.LINKER_DEFAULTS.items())
          and F.LINKER_DEFAULTS == {"candidate_limit": 10, "depth": 50, "rrf_k": 0, "vector_fusion": "flat",
                                    "representations": ("lexical", "descriptive", "structural")})
    settings = {f.name: f.default for f in dataclasses.fields(HybridRetrievalSettings)}  # Ontology_linker.hybrid
    check("run_config HybridRetrievalSettings defaults are LINKER_DEFAULTS (candidate_limit, depth, rrf_k, fusion)",
          all(settings[k] == F.LINKER_DEFAULTS[k] for k in ("candidate_limit", "depth", "rrf_k", "vector_fusion")))
    check("the facades re-export the core constants (same objects)",
          H.VECTOR_FUSIONS is F.VECTOR_FUSIONS and H.VECTOR_REPRESENTATIONS is F.VECTOR_REPRESENTATIONS)
    for name in ("rrf", "fuse", "vector_fusion_lists", "best_channel_ranks", "fused_order", "select"):
        check(f"ontology_hybrid_retrieval.{name} is the core's function", getattr(H, name) is getattr(F, name))

    core = ast.parse((ROOT / "src/text2shacl" / "ontology/retrieval/rank_fusion.py").read_text())
    check("the fusion core imports nothing but typing / __future__ (run_config reads it without retrieval code)",
          {n.module for n in ast.walk(core) if isinstance(n, ast.ImportFrom)} | {
              a.name for n in ast.walk(core) if isinstance(n, ast.Import) for a in n.names} <= {"__future__", "typing"})
    duplicates = []
    for path in sorted((ROOT / "src" / "text2shacl").rglob("*.py")):
        name = path.relative_to(ROOT / "src" / "text2shacl").as_posix()
        if name == "ontology/retrieval/rank_fusion.py" or "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in FUSION_FUNCTIONS \
                    and semantic_core_file(str(path), str(ROOT / "src" / "text2shacl")):
                duplicates.append(f"{path.relative_to(ROOT)}:{node.name}")
    check(f"no ontology_* module defines its own fusion function ({duplicates or 'none'})", not duplicates)
    hybrid = ast.parse((ROOT / "src/text2shacl" / "ontology/retrieval/hybrid.py").read_text())
    rrf_like = [n.lineno for n in ast.walk(hybrid) if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div)
                and isinstance(n.right, ast.BinOp) and isinstance(n.right.op, ast.Add)
                and any(isinstance(s, ast.Name) and s.id in ("rank", "rrf_k", "k") for s in (n.right.left, n.right.right))
                or isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div) and isinstance(n.right, ast.BinOp)
                and isinstance(n.right.op, ast.Add) and any(isinstance(s, ast.Attribute) and s.attr == "rrf_k"
                                                            for s in (n.right.left, n.right.right))]
    check(f"the hybrid retrieval module computes no RRF term itself (w / (k + rank) at lines {rrf_like or 'none'})",
          not rrf_like)


# -- both facades on a small ontology: same fused order, recorded order valid ----------------------------------------

TTL = """@prefix ex: <https://fusion-core.invalid/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:TwinA a owl:Class; rdfs:label "Twin" .
ex:TwinB a owl:Class; rdfs:label "Twin" .
ex:Book a owl:Class; rdfs:label "Book"; rdfs:comment "a written work" .
ex:Booklet a owl:Class; rdfs:label "Booklet" .
ex:Person a owl:Class; rdfs:label "Person" .
ex:author a owl:ObjectProperty; rdfs:label "author"; rdfs:domain ex:Book; rdfs:range ex:Person .
ex:age a owl:DatatypeProperty; rdfs:label "age" .
"""


class FakeProvider:
    """SHA256 bag-of-words unit vectors; no model client exists."""

    def __init__(self):
        self.spec = EmbeddingModelSpec("fake", "fusion-core-hashed-bow", 1024, "")
        self.batch_size = 8
        self.calls = 0

    def vector(self, text):
        row = np.zeros(self.spec.dimensions, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()) or [text]:
            row[int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big") % len(row)] += 1
        return row / np.linalg.norm(row)

    def embed(self, texts):
        self.calls += 1
        return ProviderBatch(np.array([self.vector(t) for t in texts]), "fusion-core-v1", len(texts))


class NoModel:
    def invoke(self, *args, **kwargs):
        raise AssertionError("model call forbidden")


def make_runner(graph, embedder):
    return build_constraint_linking_runner(
        graph, execution_id="fusion-core",
        ontology_ref={"snapshot_id": "fusion-core", "filename": "x.ttl", "format": "turtle"},
        mention_model=NoModel(), linker_model=NoModel(),
        retrieval=RetrievalPolicy(lexical_limit=50, lexical_min_score=0.8, semantic_limit=None,
                                  semantic_min_score=None),
        vector_embedder=embedder, hybrid=H.LinkerHybridPolicy() if embedder is not None else None)


def mention(text, mid="C1.M1", start=0):
    return {"mention_id": mid, "text": text, "expected_kind": "CLASS", "span": {"start": start, "end": start + len(text)},
            "text_scope": "constraint", "scope_ref": "C1"}


def facade_and_order_checks():
    graph = shared_ontology_graph(TTL, "x.ttl", format_hint="turtle", read_only=True)
    provider = FakeProvider()
    embedder = Embedder(provider, EmbeddingCache(BASE / "fake.sqlite", provider.spec))
    run = make_runner(graph, embedder)
    check("a runner with an embedder has a vector index (hybrid retrieval)", run.resources.vector_index is not None)
    for text in ("Twin", "Book", "a written work", "person age"):
        combined, fusion = run.retrieve_with_order(mention(text))
        check(f"hybrid retrieval returns a fusion record for every mention ({text!r})", fusion is not None)
        record = retrieval_order_record("C1.M1", fusion)
        ok = True
        try:
            _validate_retrieval_order([record], {"C1.M1"}) if _validate_retrieval_order.__code__.co_argcount >= 2 \
                else _validate_retrieval_order([record])
        except Exception as exc:  # noqa: BLE001
            ok = False
            print("   validation:", exc)
        check(f"its retrieval-order record validates ({text!r})", ok)
        kept = [e["uri"] for e in fusion["kept"]]
        exact = [e["uri"] for e in fusion["kept"] if e["exact"]]
        check(f"recorded order: exact matches first, fused ranks 1..n ({text!r})",
              kept[:len(exact)] == exact and [e["fused_rank"] for e in fusion["kept"]] == list(range(1, len(kept) + 1)))
        uris = set(combined.candidate_set["candidates"][i]["uri"] for i in range(len(combined.candidate_set["candidates"]))) \
            if isinstance(combined.candidate_set.get("candidates"), list) else None
        if uris is not None:
            check(f"the CandidateSet holds exactly the kept URIs ({text!r})", uris == set(kept))

    # The runner refuses a hybrid run in which a ranked mention has no recorded order (no silent approximation).
    extraction = NS(mentions=[mention("Twin", "C1.M1", 0), mention("Book", "C1.M2", 9)])
    real = run.retrieve_with_order
    answers = iter([real(extraction.mentions[0]), (real(extraction.mentions[1])[0], None)])
    with patch.object(runner_module, "extract_mentions", lambda *a, **k: extraction), \
            patch.object(runner_module, "execute_link_mention",
                         lambda *a, **k: NS(selection=None, additional_evidence=[])), \
            patch.object(run, "retrieve_with_order", lambda m: next(answers)):
        try:
            run(NS(scope_text="Twin and Book", constraint_id="C1"))
            refused = False
        except RuntimeError as exc:
            refused = "retrieval orders" in str(exc)
    check("a hybrid run with a mention lacking its recorded order is refused (RuntimeError)", refused)

    plain = make_runner(graph, None)
    check("without an embedder there is no vector index and no fused order (the approximation is legitimate)",
          plain.resources.vector_index is None and plain.retrieve_with_order(mention("Twin"))[1] is None)


def main():
    for group in (formula_checks, single_source_checks, facade_and_order_checks):
        try:
            group()
        except Exception:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            check(f"{group.__name__} completes without unexpected exception", False)
    print(f"{len(CHECKS)} checks, " + ("all passed" if all(CHECKS) else "FAILED"), flush=True)
    _SANDBOX.cleanup()
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
