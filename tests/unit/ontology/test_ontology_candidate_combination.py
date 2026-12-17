"""Candidate combination (``text2shacl.ontology.retrieval.combination``, 3D): union of URIs, signals kept from every
channel, no combined score, neutral orders, methods_run per channel, subsets, refusals (no channel, a channel
twice, another mention, inconsistent entities, colliding or dangling evidence), input-order independence,
contracts, immutability — on hand-built results and on the three real channels.

No model, no network: the semantic channel uses a table embedder.

    python tests/unit/ontology/test_ontology_candidate_combination.py
"""
from tests.support.paths import ROOT as TEST_ROOT

from tests.support.architecture_contracts import references_module, semantic_core_file
import itertools
import json
import os
import subprocess
import sys
from dataclasses import fields
from types import MappingProxyType

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from rdflib import Graph  # noqa: E402

import text2shacl.ontology.retrieval.combination as combination  # noqa: E402
from text2shacl.ontology.retrieval.combination import (  # noqa: E402
    METHOD_ORDER,
    CombinationError,
    CombinedRetrieval,
    combine_candidate_retrievals,
)
from text2shacl.ontology.retrieval.candidates import (  # noqa: E402
    EXACT_NORMALIZATION_VERSION,
    LEXICAL_METHOD_VERSION,
    ExactRetrieval,
    LexicalRetrieval,
    SemanticRetrieval,
    SymmetricSemanticEmbedder,
    build_exact_index,
    build_lexical_index,
    build_semantic_index,
    retrieve_exact_candidates,
    retrieve_lexical_candidates,
    retrieve_semantic_candidates,
    semantic_method_version,
)
from text2shacl.ontology.catalog import build_ontology_catalog  # noqa: E402
from text2shacl.understanding.linking.contracts import validate_candidate_set, validate_link_candidate  # noqa: E402
from text2shacl.understanding.ontology_contracts import ContractViolation, evidence_id  # noqa: E402

CHECKS = []
EX = "http://example.org/"
M1 = "C1.M1"
VERSIONS = {"exact": EXACT_NORMALIZATION_VERSION, "lexical": LEXICAL_METHOD_VERSION,
            "semantic": semantic_method_version("model-A")}
RESULT = {"exact": ExactRetrieval, "lexical": LexicalRetrieval, "semantic": SemanticRetrieval}


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


# --- hand-built channel results ---------------------------------------------------------------------------

def sig(method, score, text, source="annotation", evidence=None):
    return {"method": method, "score": score, "matched_text": text, "matched_source": source,
            "evidence_id": evidence, "method_version": VERSIONS[method]}


def cand(name, *signals, types=("class",), label="same", qname="same", mention_id=M1):
    return {"mention_id": mention_id, "uri": EX + name, "entity_types": list(types),
            "display": {"qname": f"ex:{name}" if qname == "same" else qname, "label": name if label == "same" else label},
            "retrieval_evidence": list(signals)}


def record(eid, method, name, score, mention_id=M1):
    return {"evidence_id": eid, "kind": "retrieval_signal", "dedupe_key": f"sig:{mention_id}:{EX + name}:{method}",
            "fact_key": None, "ontology_ref": None, "produced_by": {"component": "test", "request_id": None},
            "mention_id": mention_id, "uri": EX + name, "method": method, "score": score,
            "method_version": VERSIONS[method]}


def result(method, *candidates, mention_id=M1, truncated=False, omitted=None, evidence=(), matches=()):
    run = {"method": method, "truncated": truncated}
    if omitted is not None:
        run["omitted"] = omitted
    candidate_set = {"mention_id": mention_id, "methods_run": [run], "candidates": list(candidates)}
    if method == "exact":
        return ExactRetrieval(candidate_set, tuple(matches), tuple(evidence))
    best = {c["uri"]: max(s["score"] for s in c["retrieval_evidence"]) for c in candidates}
    return RESULT[method](candidate_set, tuple(matches), MappingProxyType(best), tuple(evidence))


def uris(combined):
    return [c["uri"][len(EX):] for c in combined.candidate_set["candidates"]]


def signals_of(combined, name):
    candidate = next(c for c in combined.candidate_set["candidates"] if c["uri"] == EX + name)
    return [(s["method"], s["score"], s["matched_text"]) for s in candidate["retrieval_evidence"]]


# A, D in exact; B, D, E in lexical; C, D, E in semantic.
EXACT = result("exact", cand("A", sig("exact", 1.0, "a")), cand("D", sig("exact", 1.0, "d")))
LEXICAL = result("lexical", cand("B", sig("lexical", 0.9, "b")), cand("D", sig("lexical", 1.0, "d")),
                 cand("E", sig("lexical", 0.7, "e")), truncated=True, omitted=5)
SEMANTIC = result("semantic", cand("C", sig("semantic", 0.8, "c")), cand("D", sig("semantic", -0.2, "a dee")),
                  cand("E", sig("semantic", 0.6, "e")), truncated=True, omitted=20)
FULL = combine_candidate_retrievals([EXACT, LEXICAL, SEMANTIC])


def main():
    union_checks()
    order_checks()
    signal_checks()
    methods_run_checks()
    subset_checks()
    refusal_checks()
    entity_checks()
    evidence_checks()
    determinism_checks()
    immutability_checks()
    real_channel_checks()
    isolation_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


def union_checks():
    check("union of URIs: A (exact only), B (lexical only), C (semantic only), D (all three), E (two)",
          uris(FULL) == ["A", "B", "C", "D", "E"])
    check("a URI only in exact stays, with its exact signal", signals_of(FULL, "A") == [("exact", 1.0, "a")])
    check("a URI only in lexical stays", signals_of(FULL, "B") == [("lexical", 0.9, "b")])
    check("a URI only in semantic stays", signals_of(FULL, "C") == [("semantic", 0.8, "c")])
    check("a URI in all three: one LinkCandidate, signals of the three methods",
          [c["uri"] for c in FULL.candidate_set["candidates"]].count(EX + "D") == 1
          and signals_of(FULL, "D") == [("exact", 1.0, "d"), ("lexical", 1.0, "d"), ("semantic", -0.2, "a dee")])
    check("a URI in two channels: their signals together", signals_of(FULL, "E") == [("lexical", 0.7, "e"),
                                                                                      ("semantic", 0.6, "e")])


def order_checks():
    check("candidates in URI order, not by number of signals (A, B, C before D, E)",
          uris(FULL) == sorted(uris(FULL)))
    z = combine_candidate_retrievals([
        result("exact", cand("Z", sig("exact", 1.0, "z"))),
        result("lexical", cand("Z", sig("lexical", 1.0, "z"))),
        result("semantic", cand("A", sig("semantic", 0.1, "a")), cand("Z", sig("semantic", 0.99, "z")))])
    check("no ranking by channel count: Z (three methods) after A (semantic only, low score)", uris(z) == ["A", "Z"])
    by_score = combine_candidate_retrievals([result("semantic", cand("B", sig("semantic", 0.9, "b")),
                                                    cand("A", sig("semantic", 0.1, "a")))])
    check("no ranking by score: a semantic-only combination is in URI order, not the channel's score order",
          uris(by_score) == ["A", "B"])


def signal_checks():
    d = next(c for c in FULL.candidate_set["candidates"] if c["uri"] == EX + "D")
    check("heterogeneous scores kept as given: exact 1.0, lexical 1.0, semantic -0.2 (negative not refused)",
          [s["score"] for s in d["retrieval_evidence"]] == [1.0, 1.0, -0.2])
    check("signals of different methods are not duplicates (exact 1.0 'd' and lexical 1.0 'd' both stay)",
          len([s for s in d["retrieval_evidence"] if s["matched_text"] == "d" and s["score"] == 1.0]) == 2)
    check("no combined score anywhere: candidate keys are the contract's, result fields are three",
          all(set(c) == {"mention_id", "uri", "entity_types", "display", "retrieval_evidence"}
              for c in FULL.candidate_set["candidates"])
          and set(FULL.candidate_set) == {"mention_id", "methods_run", "candidates"}
          and [f.name for f in fields(CombinedRetrieval)] == ["candidate_set", "matches_by_method", "evidence"])
    unsorted = combine_candidate_retrievals([
        result("semantic", cand("X", sig("semantic", 0.5, "zeta", "derived_name"), sig("semantic", 0.5, "beta"),
                                sig("semantic", 0.5, "alpha"))),
        result("exact", cand("X", sig("exact", 1.0, "omega", "derived_name"), sig("exact", 1.0, "alpha")))])
    check("signal order: method (exact, lexical, semantic), then source, text, score, evidence id — presentation",
          signals_of(unsorted, "X") == [("exact", 1.0, "alpha"), ("exact", 1.0, "omega"), ("semantic", 0.5, "alpha"),
                                        ("semantic", 0.5, "beta"), ("semantic", 0.5, "zeta")])
    check("every channel signal is kept, none added (3 + 2 = 5)",
          sum(len(c["retrieval_evidence"]) for c in unsorted.candidate_set["candidates"]) == 5)
    check("within one method a duplicated signal is refused by the channel's own contract (nothing silently "
          "deduplicated)",
          isinstance(_raises(lambda: combine_candidate_retrievals([
              result("lexical", cand("X", sig("lexical", 0.5, "x"), sig("lexical", 0.5, "x")))])), ContractViolation))


def methods_run_checks():
    check("methods_run: one entry per channel, each with its own truncated / omitted (5 and 20, never 25)",
          FULL.candidate_set["methods_run"] == [{"method": "exact", "truncated": False},
                                                {"method": "lexical", "truncated": True, "omitted": 5},
                                                {"method": "semantic", "truncated": True, "omitted": 20}])
    check("no combined truncation field", not {"truncated", "omitted", "combined_truncated", "combined_omitted"}
          & set(FULL.candidate_set))
    two = combine_candidate_retrievals([SEMANTIC, LEXICAL])
    check("methods_run lists only the channels that ran, in method order (lexical, semantic)",
          [run["method"] for run in two.candidate_set["methods_run"]] == ["lexical", "semantic"])
    check("the method order is fixed: exact, lexical, semantic", METHOD_ORDER == ("exact", "lexical", "semantic"))


def subset_checks():
    pair = combine_candidate_retrievals([EXACT, LEXICAL])
    check("subset exact + lexical: valid, A B D E", uris(pair) == ["A", "B", "D", "E"]
          and validate_candidate_set(pair.candidate_set) and set(pair.matches_by_method) == {"exact", "lexical"})
    alone = combine_candidate_retrievals([SEMANTIC])
    check("a single channel (semantic): same candidates in URI order, its methods_run",
          uris(alone) == ["C", "D", "E"] and alone.candidate_set["methods_run"] == SEMANTIC.candidate_set["methods_run"])
    empty = combine_candidate_retrievals([result("exact"), result("lexical")])
    check("channels without candidates: an empty CandidateSet that still lists both methods",
          empty.candidate_set == {"mention_id": M1, "methods_run": [{"method": "exact", "truncated": False},
                                                                    {"method": "lexical", "truncated": False}],
                                  "candidates": []})
    check("zero channels are refused (CombinationError)", isinstance(_raises(lambda: combine_candidate_retrievals([])),
                                                                     CombinationError))
    check("a single result not in a sequence, or an unknown result type, is refused (TypeError)",
          isinstance(_raises(lambda: combine_candidate_retrievals(EXACT)), TypeError)
          and isinstance(_raises(lambda: combine_candidate_retrievals([EXACT, {"candidate_set": {}}])), TypeError))


def refusal_checks():
    check("the same method twice is refused, even for one mention",
          isinstance(_raises(lambda: combine_candidate_retrievals([EXACT, result("exact", cand("Q", sig("exact", 1.0,
                                                                                                         "q")))])),
                     CombinationError)
          and isinstance(_raises(lambda: combine_candidate_retrievals([SEMANTIC, SEMANTIC])), CombinationError))
    other = result("lexical", cand("B", sig("lexical", 0.9, "b"), mention_id="C1.M2"), mention_id="C1.M2")
    check("different mentions (C1.M1, C1.M2) are refused",
          isinstance(_raises(lambda: combine_candidate_retrievals([EXACT, other])), CombinationError))
    mislabelled = ExactRetrieval(LEXICAL.candidate_set, (), ())
    check("a result whose methods_run is not its own channel is refused",
          isinstance(_raises(lambda: combine_candidate_retrievals([mislabelled])), CombinationError))


def entity_checks():
    def x(method, score, **described):
        return result(method, cand("X", sig(method, score, "x"), **described))

    for label, exact, semantic in (
            ("entity_types", x("exact", 1.0), x("semantic", 0.9, types=("object_property",))),
            ("entity_types order", x("exact", 1.0, types=("class", "object_property")),
             x("semantic", 0.9, types=("object_property", "class"))),
            ("display.label", x("exact", 1.0), x("semantic", 0.9, label="Another")),
            ("display.label None against a value", x("exact", 1.0), x("semantic", 0.9, label=None)),
            ("display.qname", x("exact", 1.0), x("semantic", 0.9, qname="ex:Y"))):
        check(f"one URI, different {label} across channels: refused, never unioned or picked",
              isinstance(_raises(lambda exact=exact, semantic=semantic: combine_candidate_retrievals([exact, semantic])),
                         CombinationError))
    same = combine_candidate_retrievals([x("exact", 1.0), x("semantic", 0.9)])
    check("one URI, equal entity_types and display: merged, kept as given",
          same.candidate_set["candidates"][0]["entity_types"] == ["class"]
          and same.candidate_set["candidates"][0]["display"] == {"qname": "ex:X", "label": "X"})


def evidence_checks():
    shared = record("ev:r:1", "exact", "X", 1.0)
    exact = result("exact", cand("X", sig("exact", 1.0, "x", evidence="ev:r:1")), evidence=[shared])
    lexical = result("lexical", cand("X", sig("lexical", 0.5, "x", evidence="ev:r:1")), evidence=[dict(shared)])
    deduped = combine_candidate_retrievals([exact, lexical])
    check("evidence: the same id with the same record is kept once", deduped.evidence == (shared,))
    collision = result("lexical", cand("X", sig("lexical", 0.5, "x", evidence="ev:r:1")),
                       evidence=[record("ev:r:1", "lexical", "X", 0.5)])
    check("evidence: one id for two different records is refused",
          isinstance(_raises(lambda: combine_candidate_retrievals([exact, collision])), CombinationError))
    dangling = result("semantic", cand("X", sig("semantic", 0.5, "x", evidence="ev:r:9")))
    check("evidence: a signal citing evidence absent from its channel is refused (none is invented)",
          isinstance(_raises(lambda: combine_candidate_retrievals([dangling])), CombinationError))
    elsewhere = result("semantic", cand("X", sig("semantic", 0.5, "x", evidence="ev:r:1")))
    check("evidence: a signal citing another channel's evidence is refused too",
          isinstance(_raises(lambda: combine_candidate_retrievals([exact, elsewhere])), CombinationError))
    invalid = result("exact", cand("X", sig("exact", 1.0, "x")), evidence=[{**shared, "kind": "guess"}])
    check("evidence: an invalid record is refused (contract validator)",
          isinstance(_raises(lambda: combine_candidate_retrievals([invalid])), ContractViolation))
    ids = ["ev:r:10", "ev:r:2", "ev:a:7"]
    many = result("semantic", *[cand(f"X{n}", sig("semantic", 0.5, "x", evidence=eid)) for n, eid in enumerate(ids)],
                  evidence=[record(eid, "semantic", f"X{n}", 0.5) for n, eid in enumerate(ids)])
    combined = combine_candidate_retrievals([many])
    check("evidence ordered by id: execution, then sequence number (ev:a:7, ev:r:2, ev:r:10)",
          [e["evidence_id"] for e in combined.evidence] == ["ev:a:7", "ev:r:2", "ev:r:10"])
    check("no evidence (channels run without an allocator): an empty tuple", FULL.evidence == ())
    check("every cited evidence id is in the combined evidence",
          all(s["evidence_id"] in {e["evidence_id"] for e in combined.evidence}
              for c in combined.candidate_set["candidates"] for s in c["retrieval_evidence"]))


def _observable(combined):
    return json.dumps({"candidate_set": combined.candidate_set,
                       "matches": {m: [repr(x) for x in v] for m, v in combined.matches_by_method.items()},
                       "evidence": combined.evidence}, sort_keys=False)


def determinism_checks():
    real = _real()
    for label, inputs in (("hand-built", [EXACT, LEXICAL, SEMANTIC]), ("real channels", list(real))):
        outputs = {_observable(combine_candidate_retrievals(list(order))) for order in itertools.permutations(inputs)}
        check(f"input order does not matter ({label}: all 6 orders give one observable result)", len(outputs) == 1)


def immutability_checks():
    before = json.dumps([EXACT.candidate_set, LEXICAL.candidate_set, SEMANTIC.candidate_set])
    combined = combine_candidate_retrievals([EXACT, LEXICAL, SEMANTIC])
    combined.candidate_set["candidates"][0]["retrieval_evidence"].clear()
    check("inputs are never modified, and the result does not alias them",
          json.dumps([EXACT.candidate_set, LEXICAL.candidate_set, SEMANTIC.candidate_set]) == before)
    check("CombinedRetrieval is read-only (frozen; matches_by_method a read-only mapping; evidence a tuple)",
          _raises(lambda: setattr(FULL, "evidence", ())) and _raises(lambda: FULL.matches_by_method.__setitem__("x", ()))
          and isinstance(FULL.evidence, tuple) and all(isinstance(v, tuple) for v in FULL.matches_by_method.values()))


# --- the three real channels ------------------------------------------------------------------------------

ONTOLOGY = """@prefix ex: <http://example.org/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
ex:author a owl:ObjectProperty ; rdfs:label "author" ; skos:definition "A person who writes a work" .
ex:Authors a owl:Class ; rdfs:label "authors" .
ex:Writer a owl:Class ; rdfs:label "writer" .
ex:Book a owl:Class ; rdfs:label "book" .
"""
# Axes: (writing, book, other).
TABLE = {"author": (1, 0, 0), "A person who writes a work": (0.9, 0, 0.1), "authors": (0.9, 0, 0.3),
         "writer": (0.8, 0, 0.2), "book": (0.1, 1, 0)}
EMBEDDER = SymmetricSemanticEmbedder("model-A", lambda texts: [TABLE.get(text, (0, 0, 1)) for text in texts])
CATALOG = build_ontology_catalog(Graph().parse(data=ONTOLOGY, format="turtle"))


def _real():
    counter = itertools.count(1)
    options = {"new_evidence_id": lambda: evidence_id("run-1", next(counter)),
               "produced_by": {"component": "retrieval", "request_id": None}}
    mention = {"mention_id": M1, "text": "author", "expected_kind": "UNKNOWN", "text_scope": "constraint",
               "scope_ref": "C1", "span": {"start": 0, "end": 6}}
    return (retrieve_exact_candidates(mention, build_exact_index(CATALOG), **options),
            retrieve_lexical_candidates(mention, build_lexical_index(CATALOG), limit=2, **options),
            retrieve_semantic_candidates(mention, build_semantic_index(CATALOG, EMBEDDER), EMBEDDER, limit=3,
                                         **options))


def real_channel_checks():
    exact, lexical, semantic = _real()
    combined = combine_candidate_retrievals([semantic, exact, lexical])
    expected = sorted({c["uri"] for r in (exact, lexical, semantic) for c in r.candidate_set["candidates"]})
    check("real channels: the union of their URIs, in URI order", [c["uri"] for c in combined.candidate_set["candidates"]]
          == expected)
    check("real channels: each candidate carries exactly the signals of every channel that found it",
          all(sorted(json.dumps(s, sort_keys=True) for s in c["retrieval_evidence"])
              == sorted(json.dumps(s, sort_keys=True) for r in (exact, lexical, semantic)
                        for x in r.candidate_set["candidates"] if x["uri"] == c["uri"] for s in x["retrieval_evidence"])
              for c in combined.candidate_set["candidates"]))
    author = next(c for c in combined.candidate_set["candidates"] if c["uri"] == EX + "author")
    check("real channels: ex:author keeps its exact, lexical and semantic signals (semantic via the definition)",
          [s["method"] for s in author["retrieval_evidence"]][:1] == ["exact"]
          and {s["method"] for s in author["retrieval_evidence"]} == {"exact", "lexical", "semantic"})
    check("real channels: methods_run as each channel reported it (lexical and semantic truncated separately)",
          combined.candidate_set["methods_run"] == [exact.candidate_set["methods_run"][0],
                                                    lexical.candidate_set["methods_run"][0],
                                                    semantic.candidate_set["methods_run"][0]]
          and combined.candidate_set["methods_run"][1]["truncated"] and combined.candidate_set["methods_run"][2]["truncated"])
    check("real channels: matches kept per method, unmerged and unchanged",
          list(combined.matches_by_method) == ["exact", "lexical", "semantic"]
          and combined.matches_by_method["exact"] == exact.matches
          and combined.matches_by_method["lexical"] == lexical.matches
          and combined.matches_by_method["semantic"] == semantic.matches)
    check("real channels: the evidence of all three, once each, every citation resolved",
          sorted(e["evidence_id"] for e in combined.evidence)
          == sorted(e["evidence_id"] for r in (exact, lexical, semantic) for e in r.evidence)
          and {e["kind"] for e in combined.evidence} == {"lexical_match", "retrieval_signal"}
          and all(s["evidence_id"] in {e["evidence_id"] for e in combined.evidence}
                  for c in combined.candidate_set["candidates"] for s in c["retrieval_evidence"]))
    check("real channels: the combined CandidateSet and every LinkCandidate satisfy the contract",
          validate_candidate_set(combined.candidate_set)
          and all(validate_link_candidate(c) for c in combined.candidate_set["candidates"]))


def isolation_checks():
    check("the combination runs no retrieval and builds no index (no retrieve_* / build_* in it)",
          not [name for name in vars(combination) if name.startswith(("retrieve_", "build_"))])
    code = ("import sys, text2shacl.ontology.retrieval.combination; print(sorted(m for m in sys.modules "
            "if m.split('.')[0] in ('langgraph', 'langchain_core', 'openai', 'torch', 'numpy') "
            "or m.startswith(('text2shacl.workflows', 'text2shacl.inference.providers', 'text2shacl.inference.context', 'text2shacl.inference.models', 'text2shacl.inference.policy', 'text2shacl.inference.rate_limit'))))")

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.path.join(REPO, "src"), "PYTHONDONTWRITEBYTECODE": "1"})
    check("imports no LangGraph, LangChain, LLM client, inference layer or multi-agent module",
          done.returncode == 0 and done.stdout.strip() == "[]")

    text2shacl_root = os.path.join(REPO, "src", "text2shacl")
    users = []
    for root, _, files in os.walk(os.path.join(REPO, "src", "text2shacl")):
        for name in files:
            if name.endswith((".py", ".json")) and not semantic_core_file(os.path.join(root, name), text2shacl_root):
                with open(os.path.join(root, name), encoding="utf-8") as handle:
                    if "ontology_candidate_combination" in (text := handle.read()) \
                        or references_module(text, "text2shacl.ontology.retrieval.combination"):
                        users.append(name)
    check(f"no module outside the semantic core uses the combination directly ({users or 'none'})", not users)


def _raises(function):
    try:
        function()
    except Exception as exc:  # the caller checks which
        return exc
    return None


if __name__ == "__main__":
    sys.exit(main())
