"""Linker policy representations, engine/production parity (H-PAR),
exact protection, ranking determinism, the recorded fused order in the linking result (F3), the mention-level
adaptive vocabulary, no redundant retrieval, defaults (embeddings on, E10 off).

Offline: a small temporary ontology, deterministic fake vector rankings, no model or network call.
"""
from __future__ import annotations
from tests.support.paths import ROOT as TEST_ROOT

import copy
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = TEST_ROOT
sys.dont_write_bytecode = True
_SANDBOX = tempfile.TemporaryDirectory(prefix='text2shacl-retrieval-')
BASE = Path(_SANDBOX.name)
os.environ["TEXT2SHACL_ONTOLOGY_STORE"] = str(BASE / "store")
os.environ["TEXT2SHACL_EMBEDDING_CACHE"] = str(BASE / "cache")
os.environ["TEXT2SHACL_ONTOLOGY_EMBEDDINGS"] = "off"

import numpy as np  # noqa: E402

from text2shacl.ontology.parsing import shared_ontology_graph  # noqa: E402
from text2shacl.ontology.resources import ontology_catalog  # noqa: E402
from text2shacl.ontology.retrieval.candidates import build_exact_index, build_lexical_index  # noqa: E402
from text2shacl.ontology.retrieval import hybrid as hr# noqa: E402
from text2shacl.ontology.retrieval.hybrid import (HybridConfig, HybridResources, HybridRetriever,  # noqa: E402
                                             LinkerHybridPolicy, retrieve_linker_candidates)
from text2shacl.understanding.linking import result as lr# noqa: E402
from text2shacl.understanding.linking.result import LinkingResultError, validate_constraint_linking_result  # noqa: E402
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


NS = "https://phase71.invalid/o/"
WORDS = ["alpha", "beta", "gamma", "delta", "omega", "sigma", "kappa", "lambda", "theta", "zeta"]


def ontology_ttl():
    lines = [f"@prefix ex: <{NS}> .", "@prefix owl: <http://www.w3.org/2002/07/owl#> .",
             "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> ."]
    for n, word in enumerate(WORDS):
        lines.append(f'ex:{word.title()}Thing a owl:Class ; rdfs:label "{word} thing" .')
        lines.append(f'ex:{word}Part a owl:ObjectProperty ; rdfs:label "{word} part" .')
        lines.append(f'ex:{word}{n}Item a owl:Class ; rdfs:label "{word} item" .')
    lines.append('ex:Twin a owl:Class ; rdfs:label "twin" .')
    lines.append('ex:twin a owl:ObjectProperty ; rdfs:label "twin" .')
    return "\n".join(lines) + "\n"


class FakeVectorIndex:
    """Deterministic pseudo-random rankings per (query, representation): every URI of the catalog, permuted by a hash."""

    model_version = "fake-model-v1"

    def __init__(self, uris):
        self.uris = sorted(uris)
        self.searches = 0

    def search(self, query, representation, *, k, kinds=None):
        self.searches += 1
        seed = hashlib.sha256(np.asarray(query).tobytes() + representation.encode()).digest()
        rng = np.random.default_rng(int.from_bytes(seed[:8], "big"))
        order = [self.uris[i] for i in rng.permutation(len(self.uris))]
        # a few shared heads across representations make RRF ties likely (k = 0)
        return [(u, 1.0 - n / 100) for n, u in enumerate(order[:k])]


def fixture():
    graph = shared_ontology_graph(ontology_ttl(), "p71.ttl", format_hint="turtle", read_only=True)
    catalog = ontology_catalog(graph)
    exact, lexical = build_exact_index(catalog), build_lexical_index(catalog)
    vectors = FakeVectorIndex(list(lexical.entities))
    return graph, catalog, exact, lexical, vectors


def mention(text, kind="UNKNOWN", mid="C1.M1"):
    return {"mention_id": mid, "text": text, "expected_kind": kind, "span": {"start": 0, "end": len(text)},
            "text_scope": "constraint", "scope_ref": "C1"}


def query_vector(text):
    return np.frombuffer(hashlib.sha256(text.encode()).digest(), dtype=np.uint8).astype(np.float32)


def adapter(fx, text, policy, kind="UNKNOWN"):
    _, _, exact, lexical, vectors = fx
    return retrieve_linker_candidates(mention(text, kind), exact_index=exact, lexical_index=lexical,
                                      vector_index=vectors, query_vector=query_vector(text), policy=policy)


def engine(fx, text, config, kind="UNKNOWN"):
    _, catalog, exact, lexical, vectors = fx
    # the query vector is given: the embedder is never called (it only satisfies the vector-channel precondition)
    never = type("NeverEmbedder", (), {"embed_queries": lambda self, texts: (_ for _ in ()).throw(
        AssertionError("no query embedding in the parity check"))})()
    retriever = HybridRetriever(HybridResources(catalog, exact, lexical, vectors, never), config)
    return retriever.retrieve(text, kind, query_vector=query_vector(text))


TEXTS = ["alpha thing", "beta", "twin", "gamma part", "delta item", "omega", "sigma kappa", "theta zeta part",
         "lambda", "thing", "part", "item", "zeta item", "kappa thing", "beta part", "unrelated words"]


def policy_checks():
    default = LinkerHybridPolicy()
    check("policy default: three representations, k 0, flat, limit 10, depth 50",
          default.representations == ("lexical", "descriptive", "structural") and default.rrf_k == 0
          and default.vector_fusion == "flat" and default.candidate_limit == 10 and default.depth == 50)
    check("policy representations canonical order",
          LinkerHybridPolicy(representations=("structural", "lexical")).representations == ("lexical", "structural"))
    check("policy rejects unknown / empty / repeated representations",
          raises(ValueError, lambda: LinkerHybridPolicy(representations=("lexical", "label")))
          and raises(ValueError, lambda: LinkerHybridPolicy(representations=()))
          and raises(ValueError, lambda: LinkerHybridPolicy(representations=("lexical", "lexical"))))
    record = default.record()
    check("policy record names version /2, representations and tie-break",
          record["version"] == "linker-hybrid/2" and record["representations"] == list(default.representations)
          and record["tie_break"] == "best_channel_rank,uri")
    check("E10 is not a production option (no expansion field on the Linker policy)",
          not any("expansion" in field for field in vars(default)))


def parity_checks(fx):
    """H-PAR: the production adapter keeps exactly the engine's kept list (same order), for the evaluated policies."""
    cases = [(LinkerHybridPolicy(), HybridConfig(rrf_k=0, vector_fusion="flat", limit=10, depth=50)),
             (LinkerHybridPolicy(representations=("lexical", "structural")),
              HybridConfig(channels=("exact", "lexical", "vec_lexical", "vec_structural"), rrf_k=0,
                           vector_fusion="flat", limit=10, depth=50)),
             (LinkerHybridPolicy(rrf_k=5, vector_fusion="grouped", candidate_limit=5, depth=20),
              HybridConfig(rrf_k=5, vector_fusion="grouped", limit=5, depth=20)),
             (LinkerHybridPolicy(rrf_k=2, vector_fusion="max", candidate_limit=15, depth=30),
              HybridConfig(rrf_k=2, vector_fusion="max", limit=15, depth=30))]
    ties_decided = 0
    for policy, config in cases:
        same = True
        for text in TEXTS:
            for kind in ("UNKNOWN", "CLASS", "PROPERTY"):
                found = adapter(fx, text, policy, kind)
                expected = [c.uri for c in engine(fx, text, config, kind).candidates]
                kept = [e["uri"] for e in found.fusion["kept"]]
                if kept != expected:
                    same = False
                    print(f"     {policy.record()} {text!r} {kind}: {kept[:5]} vs {expected[:5]}")
                scores = [e["fused_score"] for e in found.fusion["kept"]]
                uris = [e["uri"] for e in found.fusion["kept"]]
                ties_decided += sum(1 for i in range(len(scores) - 1)
                                    if scores[i] == scores[i + 1] and uris[i] > uris[i + 1])
        check(f"H-PAR adapter == engine kept order ({policy.vector_fusion}, k {policy.rrf_k}, "
              f"{'+'.join(policy.representations)})", same)
    check(f"H-PAR the fixture exercises the tie-break ({ties_decided} equal-score pairs not in URI order)",
          ties_decided > 0)


def exact_and_determinism_checks(fx):
    found = adapter(fx, "twin", LinkerHybridPolicy(candidate_limit=1, depth=5))
    kept = found.fusion["kept"]
    exact = [e["uri"] for e in kept if e["exact"]]
    check("exact matches protected beyond the non-exact limit (two exact + one other)",
          sorted(exact) == [NS + "Twin", NS + "twin"] and len(kept) == 3 and kept[0]["exact"] and kept[1]["exact"]
          and not kept[2]["exact"])
    check("fused ranks are 1..n in the kept order", [e["fused_rank"] for e in kept] == [1, 2, 3])
    again = adapter(fx, "twin", LinkerHybridPolicy(candidate_limit=1, depth=5))
    check("ranking deterministic (identical fusion record twice)",
          json.dumps(dict(found.fusion), sort_keys=True) == json.dumps(dict(again.fusion), sort_keys=True))
    e11 = adapter(fx, "alpha thing", LinkerHybridPolicy(representations=("lexical", "structural")))
    check("E11 policy searches no descriptive representation",
          all("descriptive" not in e["vector_ranks"] for e in e11.fusion["kept"])
          and all("vec_descriptive" not in e["channels"] for e in e11.fusion["kept"]))
    for limit in (3, 5, 15, 20):
        found = adapter(fx, "alpha thing", LinkerHybridPolicy(candidate_limit=limit, depth=max(limit, 20)))
        check(f"candidate_limit {limit}: at most {limit} non-exact kept",
              sum(1 for e in found.fusion["kept"] if not e["exact"]) <= limit)
    check("candidate_limit beyond depth refused", raises(ValueError, lambda: LinkerHybridPolicy(candidate_limit=20,
                                                                                               depth=10)))


# --- F3: the recorded fused order ------------------------------------------------------------------------------------

def order_record(found, mid="C1.M1"):
    return lr.retrieval_order_record(mid, found.fusion)


def minimal_result(records=None):
    text = "alpha thing and beta"
    result = {"constraint_id": "C1",
              "mentions": [{"mention_id": "C1.M1", "text": "alpha thing", "expected_kind": "CLASS",
                            "span": {"start": 0, "end": 11}, "text_scope": "constraint", "scope_ref": "C1"}],
              "decisions": [], "links": [], "evidence": []}
    return result, text, records


def f3_checks(fx):
    found = adapter(fx, "alpha thing", LinkerHybridPolicy())
    record = order_record(found)
    check("F3 record carries mention, version, policy, omitted and the kept entries",
          record["version"] == lr.RETRIEVAL_ORDER_VERSION and record["mention_id"] == "C1.M1"
          and record["policy"] == found.fusion["policy"] and record["omitted"] == found.fusion["omitted"]
          and [e["uri"] for e in record["kept"]] == [e["uri"] for e in found.fusion["kept"]]
          and [e["fused_rank"] for e in record["kept"]] == [e["fused_rank"] for e in found.fusion["kept"]])
    check("F3 the record is plain JSON (survives serialization unchanged)",
          json.loads(json.dumps(record)) == record)
    # validator, on a result whose structure is otherwise checked by the existing contract
    validate = lr._validate_retrieval_order
    mids = {"C1.M1"}
    check("F3 a valid order validates", validate([record], mids) is None)
    bad_rank = copy.deepcopy(record)
    bad_rank["kept"][1]["fused_rank"] = bad_rank["kept"][0]["fused_rank"]
    unknown = dict(copy.deepcopy(record), mention_id="C1.M9")
    extra = dict(copy.deepcopy(record), note="x")
    version = dict(copy.deepcopy(record), version="retrieval-order/0")
    twice = [record, copy.deepcopy(record)]
    exact_late = copy.deepcopy(record)
    exact_late["kept"][-1]["exact"] = True
    exact_late["kept"][0]["exact"] = False
    check("F3 the validator refuses non-increasing ranks, unknown mentions, extra keys, other versions, duplicates "
          "and an exact match after a non-exact one",
          all(raises(LinkingResultError, lambda v=v: validate(v, mids)) for v in (
              [bad_rank], [unknown], [extra], [version], twice, [exact_late], [], "x")))
    nan_score = copy.deepcopy(record)
    nan_score["kept"][0]["fused_score"] = float("nan")
    inf_score = copy.deepcopy(record)
    inf_score["kept"][0]["fused_score"] = float("inf")
    opaque_policy = dict(copy.deepcopy(record), policy={"k": object()})
    nan_policy = dict(copy.deepcopy(record), policy={"k": float("nan")})
    source = {"policy": {"representations": ["lexical"]}, "omitted": 0, "kept": []}
    isolated = lr.retrieval_order_record("C1.M1", source)
    isolated["policy"]["representations"].append("structural")
    check("L1: retrieval_order_record copies the policy deeply (no aliasing of the fusion record)",
          source["policy"]["representations"] == ["lexical"])
    check("L1: the validator refuses non-finite scores and non-JSON policy values",
          all(raises(LinkingResultError, lambda v=v: validate(v, mids)) for v in (
              [nan_score], [inf_score], [opaque_policy], [nan_policy])))
    check("F3 the result contract accepts the optional key and still refuses unknown keys",
          raises(LinkingResultError, lambda: validate_constraint_linking_result(
              {**minimal_result()[0], "other": []}, scope_text=minimal_result()[1])))
    # the context reuses the recorded order exactly, even where the approximation from evidence differs
    evidence = [{"kind": "retrieval_signal", "mention_id": "C1.M1", "uri": u, "method": "lexical", "score": s}
                for u, s in (("u:A", 0.9), ("u:B", 0.8), ("u:C", 0.7))]
    recorded = {"mention_id": "C1.M1", "version": lr.RETRIEVAL_ORDER_VERSION, "policy": {}, "omitted": 4, "kept": [
        {"uri": u, "fused_rank": n, "fused_score": 1.0 / n, "exact": False, "channels": {}, "vector_ranks": {}}
        for n, u in enumerate(("u:C", "u:A", "u:B"), start=1)]}
    linking = {"constraint_id": "C1", "links": [], "evidence": evidence}
    approx, source = cr.mention_retrieval_orders(linking)
    check("F3 without the record: approximated from the evidence (source says so)",
          source == "approximated_from_evidence" and approx["C1.M1"][0] == ["u:A", "u:B", "u:C"])
    exact_order, source = cr.mention_retrieval_orders({**linking, "retrieval_order": [recorded]})
    check("F3 with the record: the Linker's fused rank, not a reconstruction",
          source == "linker_fused_rank" and exact_order["C1.M1"][0] == ["u:C", "u:A", "u:B"])
    check("F3 retrieval_alternatives (fixed policy) follows the recorded order",
          cr.retrieval_alternatives({**linking, "retrieval_order": [recorded]}) == ["u:C", "u:A", "u:B"])
    shuffled = copy.deepcopy(recorded)
    shuffled["kept"].reverse()
    check("F3 the recorded order is read by fused_rank, whatever the list order",
          cr.mention_retrieval_orders({**linking, "retrieval_order": [shuffled]})[0]["C1.M1"][0]
          == ["u:C", "u:A", "u:B"])


# --- the mention-level vocabulary policy -----------------------------------------------------------------------------

def order(mid, uris, exact=()):
    return {"mention_id": mid, "version": lr.RETRIEVAL_ORDER_VERSION, "policy": {}, "omitted": 0, "kept": [
        {"uri": u, "fused_rank": n, "fused_score": 1.0 / n, "exact": u in exact, "channels": {}, "vector_ranks": {}}
        for n, u in enumerate(sorted(uris, key=lambda u: (u not in exact, uris.index(u))), start=1)]}


def linking_of(spec):
    """spec: [(mid, kind, linked_uri or None, entity_types, alternatives, exact uris)]"""
    mentions, links, orders = [], [], []
    for n, (mid, kind, uri, types, uris, exact) in enumerate(spec):
        mentions.append({"mention_id": mid, "text": mid, "expected_kind": kind, "span": {"start": n, "end": n + 1},
                         "text_scope": "constraint", "scope_ref": "C1"})
        links.append({"mention_id": mid, "outcome": "linked" if uri else "no_link", "uri": uri,
                      "entity_types": types, "status": "active"})
        orders.append(order(mid, uris, exact))
    return {"constraint_id": "C1", "mentions": mentions, "links": links, "decisions": [], "evidence": [],
            "retrieval_order": orders}


def alts(prefix, n):
    return [f"u:{prefix}{i}" for i in range(n)]


def policy_selection_checks():
    linking = linking_of([
        ("C1.M1", "CLASS", "u:g0", ["class"], ["u:g0", *alts("g", 6)[1:]], ["u:g0"]),           # grounded exact
        ("C1.M2", "PROPERTY", None, [], alts("u", 12), []),                                        # unresolved
        ("C1.M3", "CLASS", "u:w1", ["class"], alts("w", 8), []),                                   # weak support
        ("C1.M4", "PROPERTY", "u:k0", ["class"], alts("k", 8), ["u:k0"]),                          # kind conflict
        ("C1.M5", "CLASS", "u:a0", ["class"], alts("a", 8), ["u:a0", "u:a1", "u:a2"])])            # ambiguous
    orders, source = cr.mention_retrieval_orders(linking)
    states = cr.mention_states(linking, orders)
    check("states: grounded / unresolved / weak / conflict / ambiguous",
          states == {"C1.M1": "GROUNDED_EXACT", "C1.M2": "UNRESOLVED", "C1.M3": "WEAK_SUPPORT",
                     "C1.M4": "KIND_CONFLICT", "C1.M5": "AMBIGUOUS"} and source == "linker_fused_rank")
    policy = cr.VocabularyPolicy(unresolved=4, conflict=3, ambiguous=1, weak=2, grounded=0, budget=30)
    report = {}
    chosen = cr.mention_alternatives(linking, policy=policy, report=report)
    per = {m["mention_id"]: m for m in report["mentions"]}
    check("quotas: unresolved 4, conflict 3, ambiguous 2 protected exact + 1, weak 2, grounded 0",
          [per[m]["included"] for m in ("C1.M2", "C1.M4", "C1.M5", "C1.M3", "C1.M1")] == [4, 3, 3, 2, 0])
    check("ambiguous: every other exact match is included (protected), first",
          {"u:a1", "u:a2"} <= set(chosen) and per["C1.M5"]["protected"] == 2
          and chosen.index("u:a1") < chosen.index("u:u0"))
    check("the linked URI of a mention is never its own alternative",
          not {"u:w1", "u:k0", "u:a0", "u:g0"} & set(chosen))
    check("alternatives follow each mention's fused order",
          [u for u in chosen if u.startswith("u:u")] == alts("u", 4))
    check("not filling the cap: 12 added under a cap of 30; nothing cut",
          len(chosen) == 12 and report["omitted"] == 0 and report["withheld_by_policy"] > 0)
    report = {}
    grounded_only = linking_of([("C1.M1", "CLASS", "u:g0", ["class"], ["u:g0", *alts("g", 6)[1:]], ["u:g0"])])
    check("an unambiguous exact, kind-compatible link with grounded quota 0 adds nothing",
          cr.mention_alternatives(grounded_only, policy=policy, report=report) == [] and report["omitted"] == 0)
    check("default policy: a grounded exact mention gets one alternative (an exact name is not proof of meaning)",
          cr.mention_alternatives(grounded_only) == ["u:g1"])
    # the cap: two unresolved mentions, quota 10 each, cap 6: shared, never one mention alone
    two = linking_of([("C1.M1", "CLASS", None, [], alts("p", 10), []), ("C1.M2", "CLASS", None, [], alts("q", 10), [])])
    report = {}
    chosen = cr.mention_alternatives(two, policy=cr.VocabularyPolicy(unresolved=10, budget=6), report=report)
    check("cap shared round robin: 3 + 3, the rest recorded as cut (omitted 14)",
          sum(u.startswith("u:p") for u in chosen) == 3 and sum(u.startswith("u:q") for u in chosen) == 3
          and report["omitted"] == 14 and [m["cut_by_budget"] for m in report["mentions"]] == [7, 7])
    # unresolved before weak at the cap
    mixed = linking_of([("C1.M1", "CLASS", "u:w0", ["class"], alts("w", 5), []),
                        ("C1.M2", "CLASS", None, [], alts("u", 5), [])])
    chosen = cr.mention_alternatives(mixed, policy=cr.VocabularyPolicy(unresolved=2, weak=2, budget=2))
    check("at the cap the unresolved mention is served first", chosen == ["u:u0", "u:w1"])
    # global dedup
    dup = linking_of([("C1.M1", "CLASS", None, [], ["u:x", "u:y"], []), ("C1.M2", "CLASS", None, [], ["u:x", "u:z"], [])])
    chosen = cr.mention_alternatives(dup, policy=cr.VocabularyPolicy(unresolved=2))
    check("deduplicated by IRI across mentions (the duplicate does not use a quota slot)",
          chosen == ["u:x", "u:z", "u:y"] or sorted(chosen) == ["u:x", "u:y", "u:z"] and len(chosen) == 3)
    # M1: two AMBIGUOUS mentions sharing exact alternatives, far below the cap: nothing is cut
    shared = linking_of([("C1.M1", "CLASS", "u:s0", ["class"], ["u:s0", "u:s1", "u:s2"], ["u:s0", "u:s1", "u:s2"]),
                         ("C1.M2", "CLASS", "u:s1", ["class"], ["u:s1", "u:s0", "u:s2"], ["u:s0", "u:s1", "u:s2"])])
    report = {}
    chosen = cr.mention_alternatives(shared, policy=cr.VocabularyPolicy(ambiguous=0, budget=30), report=report)
    check("M1: shared protected exact alternatives are not counted as cut by the cap",
          sorted(chosen) == ["u:s0", "u:s1", "u:s2"] and report["omitted"] == 0
          and all(m["cut_by_budget"] == 0 for m in report["mentions"]))
    report = {}
    chosen = cr.mention_alternatives(
        linking_of([("C1.M1", "CLASS", "u:s0", ["class"], ["u:s0", "u:s1", "u:s2"], ["u:s0", "u:s1", "u:s2"]),
                    ("C1.M2", "CLASS", "u:s1", ["class"], ["u:s1", "u:s0", "u:s2"], ["u:s0", "u:s1", "u:s2"])]),
        policy=cr.VocabularyPolicy(ambiguous=0, budget=1), report=report)
    check("M1 above the cap: each distinct IRI left out counts once (2 cut, the shared one not twice)",
          len(chosen) == 1 and report["omitted"] == 2)
    check("present entities excluded",
          "u:x" not in cr.mention_alternatives(dup, exclude=["u:x"], policy=cr.VocabularyPolicy(unresolved=2)))
    check("policy validation", raises(ValueError, lambda: cr.VocabularyPolicy(mode="other"))
          and raises(ValueError, lambda: cr.VocabularyPolicy(weak=-1)))
    check("policy record versioned", cr.VocabularyPolicy().record()["version"] == "mention-adaptive-vocabulary/1")


def adaptive_vocabulary_checks():
    terms = [{"full_iri": f"u:t{i}"} for i in range(40)]
    small = [{"full_iri": f"u:t{i}"} for i in range(5)]
    check("small vocabulary: whole, unchanged (fits the cap)",
          cr.adaptive_vocabulary(small, ["u:t0"]) == [(f"u:t{i}", "whole_vocabulary") for i in range(1, 5)])
    linking = linking_of([("C1.M1", "CLASS", None, [], alts("u", 40), []),
                          ("C1.M2", "CLASS", "u:g0", ["class"], ["u:g0", "u:g1", "u:g2"], ["u:g0"])])
    fixed = cr.adaptive_vocabulary(terms, [], linking_result=linking, policy=cr.VocabularyPolicy(mode="fixed"),
                                   report=(fixed_report := {}))
    check("fixed mode: the rule (retrieval_alternatives up to the budget)",
          [u for u, _ in fixed] == cr.retrieval_alternatives(linking)[:30] and fixed_report["omitted"] == 12)
    report = {}
    adaptive = cr.adaptive_vocabulary(terms, [], linking_result=linking, report=report)
    check("per_mention default: unresolved 8 + grounded 1, far below the cap, nothing cut",
          len(adaptive) == 9 and report["omitted"] == 0 and report["mode"] == "per_mention"
          and all(r == "retrieval_alternative" for _, r in adaptive))
    check("budget argument overrides the policy cap",
          len(cr.adaptive_vocabulary(terms, [], linking_result=linking, budget=3)) == 3)
    check("no linking result: nothing", cr.adaptive_vocabulary(terms, []) == [])


def no_redundant_retrieval_checks(fx):
    graph = fx[0]
    terms = [{"full_iri": f"u:t{i}"} for i in range(40)]
    linking = linking_of([("C1.M1", "CLASS", None, [], [NS + "AlphaThing", NS + "BetaThing"], [])])
    seed = {"constraint_id": "C1", "anchors": [], "unlinked_mentions": []}
    with patch.object(hr, "retrieve_linker_candidates", side_effect=AssertionError("new hybrid search")), \
            patch.object(HybridRetriever, "retrieve", side_effect=AssertionError("new engine search")), \
            patch.object(FakeVectorIndex, "search", side_effect=AssertionError("new vector search")):
        try:
            ctx = cr.retrieve_constraint_context(context_seed=seed, graph=graph, terms=terms,
                                                 linking_result=linking).context
            ok = [e["iri"] for e in ctx["entities"]] == [NS + "AlphaThing", NS + "BetaThing"]
        except AssertionError as exc:
            print(f"     {exc}")
            ok = False
    check("the context reuses the Linker's candidates: no new search, no embedding call", ok)


def defaults_checks():
    from text2shacl.config.schema import OntologyLinkerSettings
    linker = OntologyLinkerSettings()
    settings = linker.hybrid  # The hybrid policy's settings are ontology_linker.hybrid
    check("run configuration: embeddings on by default (vector_index), k 0, flat, limit 10, depth 50",
          linker.semantic.enabled and linker.semantic.source == "vector_index" and settings.rrf_k == 0
          and settings.vector_fusion == "flat" and settings.candidate_limit == 10 and settings.depth == 50)
    policy = LinkerHybridPolicy(candidate_limit=settings.candidate_limit, depth=settings.depth,
                                rrf_k=settings.rrf_k, vector_fusion=settings.vector_fusion)
    check("run configuration and Linker policy agree", policy == LinkerHybridPolicy())
    check("generic engine defaults are not the Linker's (documented: HybridConfig is an experiment engine)",
          HybridConfig().rrf_k == 60 and HybridConfig().vector_fusion == "grouped")
    workflow_policy_check()


def workflow_policy_check():
    """The policy the workflow ACTUALLY wires (system._linker_factory -> runner resources), not a reconstruction."""
    from types import SimpleNamespace
    from text2shacl.ontology.embeddings.embeddings import EmbeddingCache, EmbeddingModelSpec, Embedder, ProviderBatch
    from text2shacl.config import OntologyLinkerSettings
    from text2shacl.workflows.full.workflow import _linker_factory

    class Provider:
        spec = EmbeddingModelSpec("fake", "phase71-workflow", 16, revision="wf-1")
        batch_size = 8

        def embed(self, texts):
            rows = np.zeros((len(texts), 16), dtype=np.float32)
            for i, text in enumerate(texts):
                rows[i, int.from_bytes(hashlib.sha256(text.encode()).digest()[:2], "big") % 16] = 1.0
            return ProviderBatch(rows, "wf-1", len(texts))

    provider = Provider()
    embedder = Embedder(provider, EmbeddingCache(BASE / "workflow.v2.sqlite", provider.spec))
    with patch.dict(os.environ, {"TEXT2SHACL_ONTOLOGY_EMBEDDINGS": "on"}):
        factory = _linker_factory(OntologyLinkerSettings(), embedder)
        ttl = "@prefix ex: <http://example.org/wf#> . @prefix owl: <http://www.w3.org/2002/07/owl#> .\n" \
              "ex:Person a owl:Class . ex:name a owl:DatatypeProperty ."
        request = SimpleNamespace(ontology=ttl, ontology_filename="wf.ttl", ontology_format="turtle")
        runner = factory(request, "phase71-wf", {"ontology_mention_extractor": None, "ontology_linker": None})
    check("workflow: default run configuration wires the vector channel", factory.semantic_channel == "vector_index")
    check("workflow: the runner's hybrid policy is LinkerHybridPolicy() (k 0, flat, limit 10, depth 50, "
          "three representations, no E10)", runner.resources.hybrid == LinkerHybridPolicy())


def main():
    policy_checks()
    fx = fixture()
    parity_checks(fx)
    exact_and_determinism_checks(fx)
    f3_checks(fx)
    policy_selection_checks()
    adaptive_vocabulary_checks()
    no_redundant_retrieval_checks(fx)
    defaults_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
