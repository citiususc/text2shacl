"""Regression checks for retrieval and evidence handling.

Each check reproduces a failing retrieval or evidence scenario.
Offline: deterministic fake embeddings, temporary store and cache, no model or network call.
"""
from __future__ import annotations
from tests.support.paths import ROOT as TEST_ROOT

import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = TEST_ROOT
sys.dont_write_bytecode = True
_SANDBOX = tempfile.TemporaryDirectory(prefix='text2shacl-retrieval-regressions-')
BASE = Path(_SANDBOX.name)
os.environ["TEXT2SHACL_ONTOLOGY_STORE"] = str(BASE / "store")
os.environ["TEXT2SHACL_EMBEDDING_CACHE"] = str(BASE / "cache")
os.environ["TEXT2SHACL_ONTOLOGY_EMBEDDINGS"] = "off"

import numpy as np  # noqa: E402
from rdflib import Literal, URIRef  # noqa: E402
from rdflib.namespace import RDFS  # noqa: E402

from text2shacl.ontology.graph_cache import FrozenGraphError  # noqa: E402
from text2shacl.ontology import resources# noqa: E402
from text2shacl.ontology.embeddings.embeddings import (Embedder, EmbeddingCache, EmbeddingModelChanged, EmbeddingModelSpec,  # noqa: E402
                                       ProviderBatch)
from text2shacl.ontology.parsing import shared_ontology_graph  # noqa: E402
from text2shacl.ontology.resources import ontology_catalog  # noqa: E402
from text2shacl.ontology.embeddings.vector_resources import prepared_ontology, shared_vector_index  # noqa: E402
from text2shacl.understanding.linking.runner import RetrievalPolicy, build_constraint_linking_runner  # noqa: E402
from text2shacl.ontology.retrieval.hybrid import LinkerHybridPolicy  # noqa: E402
from text2shacl.understanding.target_selection import selector as ts# noqa: E402
from text2shacl.config import RunConfigError  # noqa: E402
from text2shacl.understanding.context import initial_retrieval as cr# noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}", flush=True)


def raises(error, operation):
    try:
        operation()
    except error:
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"     unexpected {type(exc).__name__}: {exc}")
    return False


def ttl(tag):
    return f"""@prefix ex: <https://cx-rev.invalid/{tag}/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:Alpha a owl:Class ; rdfs:label "Alpha" .
ex:Beta a owl:Class ; rdfs:label "Beta" ; rdfs:comment "quasar nebula" .
ex:Dataset a owl:Class ; rdfs:label "Dataset" .
ex:title a owl:DatatypeProperty ; rdfs:label "title" ; rdfs:domain ex:Dataset .
"""


class FakeProvider:
    def __init__(self, version):
        self.spec = EmbeddingModelSpec("fake", "cx-rev-bow", 64, "")
        self.batch_size = 16
        self.version = version
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        rows = []
        for text in texts:
            row = np.zeros(64, dtype=np.float32)
            for word in re.findall(r"\w+", text.lower()) or [text]:
                row[int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big") % 64] += 1
            rows.append(row / np.linalg.norm(row))
        return ProviderBatch(np.array(rows), self.version, len(texts))


def embedder(version, name):
    provider = FakeProvider(version)
    return provider, Embedder(provider, EmbeddingCache(BASE / name / "cache.sqlite", provider.spec))


def label_of(catalog, uri):
    return json.dumps(catalog[uri], default=str)


def f2_mutable_copy_never_poisons():
    content = ttl("f2")
    view = shared_ontology_graph(content, "f2.ttl", format_hint="turtle", read_only=True)
    copy = shared_ontology_graph(content, "f2.ttl", format_hint="turtle")
    alpha = URIRef("https://cx-rev.invalid/f2/Alpha")
    copy.remove((alpha, RDFS.label, Literal("Alpha")))
    copy.add((alpha, RDFS.label, Literal("Chnge")))   # same size: the old tag would still match
    poisoned = ontology_catalog(copy)
    pristine = ontology_catalog(view)
    check("F2 a mutated private copy builds its own catalog", "Chnge" in label_of(poisoned, str(alpha)))
    check("F2 the shared read-only view's catalog is never the mutated copy's",
          "Alpha" in label_of(pristine, str(alpha)) and "Chnge" not in label_of(pristine, str(alpha)))
    check("F2 a mutable copy is untagged", resources.graph_key(copy) is None and resources.graph_key(view) is not None)


def f6_source_survives_eviction():
    content = ttl("f6")
    view = shared_ontology_graph(content, "f6.ttl", format_hint="turtle", read_only=True)
    for n in range(resources.MAX_ONTOLOGIES + 2):   # evict every resource slot of f6
        ontology_catalog(shared_ontology_graph(ttl(f"other{n}"), f"o{n}.ttl", format_hint="turtle", read_only=True))
    key = resources.graph_key(view)
    check("F6 the resource slot was evicted", resources.lookup(key, "source") is None)
    try:
        prepared = prepared_ontology(view, BASE / "store-f6")
        ok = prepared.identity.startswith("ont-")
    except Exception as exc:  # noqa: BLE001
        print(f"     {type(exc).__name__}: {exc}")
        ok = False
    check("F6 a live graph can still be prepared after LRU eviction (its source travels with it)", ok)


def f3_f4_version_and_ambient_index():
    content = ttl("f3")
    graph = shared_ontology_graph(content, "f3.ttl", format_hint="turtle", read_only=True)
    store = BASE / "store-f3"
    _, first = embedder("fake-v1", "v1")
    index = shared_vector_index(graph, first, store)
    check("F3 the index records the version that built it", index.model_version == "fake-v1")
    _, second = embedder("fake-v2", "v2")
    cached = shared_vector_index(graph, second, store)
    check("F3 a process-cache hit still returns the same index", cached is index)
    check("F3 ...but checks it against the new embedder: a v2 query on a v1 index is refused",
          raises(EmbeddingModelChanged, lambda: second.embed_queries(["alpha"])))
    # F4 (D9 revised): T4 never discovers that ambient index nor builds a default (Databricks) embedder
    import text2shacl.ontology.embeddings.vector_resources as vr
    from types import SimpleNamespace
    called = []
    catalog = ontology_catalog(graph)
    with patch.object(vr, "default_embedder", lambda: called.append(1)), \
            patch.object(resources, "find", lambda *a, **k: called.append(2)):
        chosen = ts.t4_target([SimpleNamespace(uri="https://cx-rev.invalid/f3/Beta")], "quasar Beta", graph, catalog,
                              {"constraint_id": "C1", "mentions": []})
    check("F4 T4 reads without the ambient vector index or a default embedder",
          called == [] and chosen is not None and chosen.uri == "https://cx-rev.invalid/f3/Beta")
    return graph, first


class NoModel:
    def invoke(self, *args, **kwargs):
        raise AssertionError("no model call")


def f5_f8_evidence_and_alternatives(graph, embed):
    run = build_constraint_linking_runner(
        graph, execution_id="cx-rev", ontology_ref={"snapshot_id": "cx-rev", "filename": "f3.ttl", "format": "turtle"},
        mention_model=NoModel(), linker_model=NoModel(),
        retrieval=RetrievalPolicy(lexical_limit=5, lexical_min_score=0.0, semantic_limit=None,
                                  semantic_min_score=None),
        vector_embedder=embed, hybrid=LinkerHybridPolicy(candidate_limit=3))
    combined = run.retrieve({"mention_id": "C1.M1", "text": "quasar nebula", "expected_kind": "CLASS"})
    records = {r["evidence_id"]: r for r in combined.evidence}
    signals = [s for c in combined.candidate_set["candidates"] for s in c["retrieval_evidence"]
               if s["method"] == "semantic"]
    check("F5 there are semantic signals", bool(signals))
    check("F5 each representation signal cites its own durable record (distinct ids)",
          len({s["evidence_id"] for s in signals}) == len(signals))
    check("F5 each record keeps its representation and its own cosine",
          all(records[s["evidence_id"]]["method_version"] == s["method_version"]
              and np.isclose(records[s["evidence_id"]]["score"], s["score"]) for s in signals))
    # F8: exact alternatives come before every scored alternative, whatever the budget
    linking = {"links": [], "evidence": [
        {"kind": "lexical_match", "mention_id": "M1", "uri": "u:Z", "method": "exact"},
        {"kind": "lexical_match", "mention_id": "M1", "uri": "u:A", "method": "exact"},
        {"kind": "retrieval_signal", "mention_id": "M1", "uri": "u:B", "method": "lexical", "score": 0.99},
        {"kind": "retrieval_signal", "mention_id": "M1", "uri": "u:A", "method": "lexical", "score": 0.5}]}
    order = cr.retrieval_alternatives(linking)
    check("F8 exact matches first (tied, ordered), then scored alternatives", order[:2] == ["u:A", "u:Z"]
          and order[2:] == ["u:B"])
    # F5 downstream: grouped representations (two representations of P outrank one strong of Q only by fusion)
    linking = {"links": [], "evidence": [
        {"kind": "retrieval_signal", "mention_id": "M1", "uri": "u:Q", "method": "semantic", "score": 0.9,
         "method_version": "m+repr:lexical+t+cosine/1"},
        {"kind": "retrieval_signal", "mention_id": "M1", "uri": "u:P", "method": "semantic", "score": 0.8,
         "method_version": "m+repr:lexical+t+cosine/1"},
        {"kind": "retrieval_signal", "mention_id": "M1", "uri": "u:P", "method": "semantic", "score": 0.7,
         "method_version": "m+repr:descriptive+t+cosine/1"}]}
    check("F5 adaptive context fuses the representations (the Linker's policy), not their maximum cosine",
          cr.retrieval_alternatives(linking) == ["u:P", "u:Q"])


def f7_explicit_source():
    from text2shacl.config import parse_run_config
    (BASE / "o.ttl").write_text(ttl("f7"))

    def load(semantic):
        return parse_run_config({"input": {"constraint": "Every Dataset has a title.", "ontology": "o.ttl"},
                                 "inference": {"backend": "databricks", "model": "m"},
                                 "ontology_linker": {"semantic": semantic}}, base_dir=str(BASE))
    in_run_keys = {"backend": "databricks", "model": "e", "limit": 3, "min_score": 0.5}
    check("F7 source: vector_index is accepted", load({"source": "vector_index"}).ontology_linker.semantic.source
          == "vector_index")
    # The in-run index's keys are the semantic.in_run block.
    check("F7 source: in_run with its keys is accepted",
          load({"source": "in_run", "in_run": in_run_keys}).ontology_linker.semantic.source == "in_run")
    check("F7 source: in_run without its keys is refused", raises(RunConfigError, lambda: load({"source": "in_run"})))
    check("F7 source: vector_index with in-run keys is refused",
          raises(RunConfigError, lambda: load({"source": "vector_index", "in_run": in_run_keys})))
    check("F7 an unknown source is refused", raises(RunConfigError, lambda: load({"source": "faiss"})))
    check("F7 source while disabled is refused",
          raises(RunConfigError, lambda: load({"enabled": False, "source": "vector_index"})))


def f9_frozen_bindings():
    view = shared_ontology_graph(ttl("f9"), "f9.ttl", format_hint="turtle", read_only=True)
    before = dict(view.namespaces())
    check("F9 bind on a shared read-only view is refused",
          raises(FrozenGraphError, lambda: view.bind("ex", "https://elsewhere.invalid/", replace=True)))
    check("F9 the shared bindings are unchanged", dict(view.namespaces()) == before)
    check("F9 serialization still works", bool(view.serialize(format="turtle")) and bool(view.serialize(format="xml")))


def policy_and_vocabulary_cut(graph, embed):
    """. F2: the context fuses with the policy the Linker's signals declare, not a default.
    F1: a vocabulary cut reaches the model readers (counted in omitted_entities, truncated, evidence.incomplete)."""
    run = build_constraint_linking_runner(
        graph, execution_id="cx-rev2", ontology_ref={"snapshot_id": "cx-rev2", "filename": "f3.ttl", "format": "turtle"},
        mention_model=NoModel(), linker_model=NoModel(),
        retrieval=RetrievalPolicy(lexical_limit=5, lexical_min_score=0.0, semantic_limit=None,
                                  semantic_min_score=None),
        vector_embedder=embed, hybrid=LinkerHybridPolicy(candidate_limit=3, rrf_k=7, vector_fusion="max"))
    combined = run.retrieve({"mention_id": "C1.M1", "text": "quasar nebula", "expected_kind": "CLASS"})
    versions = {s["method_version"] for c in combined.candidate_set["candidates"] for s in c["retrieval_evidence"]
                if s["method"] == "semantic"}
    check(f"F2 every semantic signal names the run's fusion policy ({sorted(versions)[:1]})",
          bool(versions) and all(v.endswith("+fusion:max/k7") for v in versions))

    def evidence(policy):
        return {"links": [], "evidence": [
            {"kind": "retrieval_signal", "mention_id": "M1", "uri": "u:A", "method": "semantic", "score": 0.9,
             "method_version": f"m+repr:lexical+t+cosine/1{policy}"},
            {"kind": "retrieval_signal", "mention_id": "M1", "uri": "u:Z", "method": "semantic", "score": 0.8,
             "method_version": f"m+repr:lexical+t+cosine/1{policy}"},
            {"kind": "retrieval_signal", "mention_id": "M1", "uri": "u:Z", "method": "semantic", "score": 0.7,
             "method_version": f"m+repr:descriptive+t+cosine/1{policy}"}]}
    check("F2 declared max fusion: best representation rank (A and Z tie at rank 1, by URI)",
          cr.retrieval_alternatives(evidence("+fusion:max/k0")) == ["u:A", "u:Z"])
    check("F2 declared flat fusion: Z's two representations outrank A",
          cr.retrieval_alternatives(evidence("+fusion:flat/k0")) == ["u:Z", "u:A"])
    check("F2 evidence naming no policy: LinkerHybridPolicy defaults (flat, k 0)",
          cr.retrieval_alternatives(evidence("")) == ["u:Z", "u:A"])
    # F1: four alternatives, budget two -> two left out, and the readers are told
    from rdflib.namespace import RDF
    found = sorted({str(s) for s in graph.subjects(RDF.type, None) if isinstance(s, URIRef)})[:4]
    linking = {"constraint_id": "C1", "links": [], "evidence": [
        {"kind": "retrieval_signal", "mention_id": "C1.M1", "uri": u, "method": "semantic", "score": 1 - n / 10}
        for n, u in enumerate(found)]}
    terms = [{"full_iri": u} for u in found] + [{"full_iri": f"urn:filler:{n}"} for n in range(5)]
    seed = {"constraint_id": "C1", "anchors": [], "unlinked_mentions": []}
    ctx = cr.retrieve_constraint_context(context_seed=seed, graph=graph, terms=terms, linking_result=linking,
                                         vocabulary_budget=2).context
    left = len(found) - 2
    from text2shacl.understanding.context.retrieval import evidence_incompleteness
    check(f'F1 the cut is recorded ({left} alternatives) and counted as omitted entities',
          left > 0 and ctx["truncation"].get("omitted_vocabulary_alternatives") == left
          and ctx["truncation"]["omitted_entities"] >= left)
    check("F1 the context is marked truncated, so evidence.incomplete reaches the model readers",
          ctx["truncated"] is True and (evidence_incompleteness(ctx) or {}).get("omitted_entities", 0) >= left)
    uncut = cr.retrieve_constraint_context(context_seed=seed, graph=graph, terms=terms, linking_result=linking,
                                           vocabulary_budget=len(found)).context
    check("F1 an uncut context is unchanged: no vocabulary key, not truncated by the vocabulary",
          "omitted_vocabulary_alternatives" not in uncut["truncation"] and uncut["truncated"] is False)


def main():
    f2_mutable_copy_never_poisons()
    f6_source_survives_eviction()
    graph, embed = f3_f4_version_and_ambient_index()
    f5_f8_evidence_and_alternatives(graph, embed)
    policy_and_vocabulary_cut(graph, embed)
    f7_explicit_source()
    f9_frozen_bindings()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
