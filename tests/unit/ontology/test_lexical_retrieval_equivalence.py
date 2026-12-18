"""Exact lexical characterization against the pre-optimization implementation.

The pre-optimization Levenshtein and ``retrieve_lexical_candidates`` are kept here as the reference oracle. Real names
come from the pinned SNIK and Invoice ontology files (``evaluation/nl2shacl/ontologies/manifest.json``, sha256 checked),
parsed into a catalog in memory; no OntologyStore, no cache, no network, no benchmark text. (review's workspace version
read staged catalog pickles and the frozen retrieval queries; review adapted only the data loading at integration.)
"""
from __future__ import annotations
from tests.support.paths import ROOT as TEST_ROOT

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
import hashlib
import itertools
import json
import random
import sys

ROOT = TEST_ROOT
import text2shacl.ontology.retrieval.candidates as R  # noqa: E402

def reference_distance(a: str, b: str) -> int:
    """The Levenshtein (edit) distance between ``a`` and ``b``: the fewest single-character insertions,
    deletions and substitutions, over Unicode code points. Two-row dynamic programming, O(len(a)·len(b))."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b)))
        previous = current
    return previous[-1]


REFERENCE_RETRIEVAL_SOURCE = r'''def retrieve_lexical_candidates(mention, index: LexicalIndex, *, limit: Optional[int] = None,
                                min_score: Optional[float] = None,
                                new_evidence_id: Optional[Callable[[], str]] = None,
                                produced_by: Optional[EvidenceProducer] = None,
                                ontology_ref: Optional[str] = None, head_rescue: int = 0) -> LexicalRetrieval:
    """Every entity with a name lexically similar to the mention, by ``normalized-levenshtein/1`` over
    ``lexical-normalization/1``:

    1. score every indexed name against the normalized mention text (all of them, before any retention);
       a score of 0 (no measurable similarity) is not a match — the metric's own notion, not a quality
       threshold;
    2. keep the names whose entity the mention's ``expected_kind`` allows (``KIND_COMPATIBILITY``, shared
       with exact retrieval);
    3. aggregate by URI: its best score, and the names that reach it exactly;
    4. sort by best score descending, then URI (a deterministic tie-break, never a selection);
    5. ``min_score`` (the caller's retention policy; None = none asked): drop candidates whose best score is
       below it;
    6. ``limit`` (None = no truncation): keep the first ``limit``; ``methods_run`` says truncated, and how
       many were omitted.
    7. ``head_rescue`` (Sprint Fix 3; 0 = none): with a bound, also keep up to that many of the cut URIs whose name
       the mention's head noun names (``head_noun_rescue``); ``methods_run`` counts them (``rescued``).

    Nothing is selected: several URIs may share the best score and all stay. No match is an empty
    candidate list, not an error. Evidence: with ``new_evidence_id`` and ``produced_by``, one
    ``retrieval_signal`` Evidence per returned candidate (mention, URI, method, best score, method version),
    cited by its signals — a similarity is not a lexical_match assertion, and it authorizes nothing."""
    mention_id, text, kind = _mention_fields(mention)
    _retention(limit, min_score, 0.0, 1.0)
    if (new_evidence_id is None) != (produced_by is None):
        raise ValueError("new_evidence_id and produced_by go together")
    query = normalize_lexical(text)
    by_uri: Dict[str, List[LexicalMatch]] = defaultdict(list)
    if query:
        for name, targets in index.entries.items():
            score = lexical_similarity(query, name)
            if score <= 0.0:
                continue
            for target in targets:
                if kind_allows(kind, index.entities[target.uri].entity_types):
                    by_uri[target.uri].append(LexicalMatch(target, name, score))
    names = {uri: [m.normalized_name for m in found] for uri, found in by_uri.items()}
    return LexicalRetrieval(*_ranked_retrieval(
        mention_id, index.entities, by_uri, method=LEXICAL_METHOD, method_version=LEXICAL_METHOD_VERSION,
        limit=limit, min_score=min_score, new_evidence_id=new_evidence_id, produced_by=produced_by,
        ontology_ref=ontology_ref,
        rescue=(lambda beyond, kept: head_noun_rescue(query, names, beyond, head_rescue, kept)) if head_rescue
        else None))
'''


def reference_similarity(a, b):
    longest = max(len(a), len(b))
    return 1.0 if longest == 0 else 1.0 - reference_distance(a, b) / longest


# Frozen original retrieval body, evaluated in a separate namespace so changing
# production scoring cannot accidentally change the oracle's scoring.
_REFERENCE_NAMESPACE = dict(vars(R), lexical_similarity=reference_similarity)
exec(compile(REFERENCE_RETRIEVAL_SOURCE, "<original lexical retrieval>", "exec"), _REFERENCE_NAMESPACE)
reference_retrieve = _REFERENCE_NAMESPACE["retrieve_lexical_candidates"]


def canonical(value):
    def plain(v):
        if is_dataclass(v):
            return {f.name: plain(getattr(v, f.name)) for f in fields(v)}
        if isinstance(v, Mapping):
            return {k: plain(x) for k, x in v.items()}
        if isinstance(v, (tuple, list)):
            return [plain(x) for x in v]
        return v
    return json.dumps(plain(value), sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def load_index(dataset):
    from rdflib import Graph

    from text2shacl.ontology.catalog import build_ontology_catalog
    manifest = json.loads((ROOT / "evaluation" / "nl2shacl" / "ontologies" / "manifest.json").read_text())
    document = manifest["datasets"][dataset]["documents"][0]
    data = (ROOT / document["path"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == document["sha256"], dataset
    graph = Graph()
    graph.parse(data=data, format=document["format"])
    return R.build_lexical_index(build_ontology_catalog(graph))


def mention(text, kind="UNKNOWN"):
    return {"mention_id": "C1.M1", "text": text, "expected_kind": kind}


def check_pair(a, b):
    expected = reference_distance(a, b)
    assert R.levenshtein_distance(a, b) == expected, (a, b, expected)
    assert R.lexical_similarity(a, b) == reference_similarity(a, b), (a, b)


def main():
    rng = random.Random(20261204)
    alphabet = "abc XYZéß中\u0301😀\x00𐐀"
    for _ in range(200000):
        a = "".join(rng.choices(alphabet, k=rng.randrange(25)))
        b = "".join(rng.choices(alphabet, k=rng.randrange(25)))
        check_pair(a, b)
    print("ok  200000 seeded random pairs: integer distances and exact floats", flush=True)
    adversarial = ["", "a", "é", "e\u0301", "😀", "😀👩\u200d💻", "\ud800", "a" * 1025,
                   "a" * 512 + "b" * 513, "中" * 65, "ab" * 64, "ba" * 64]
    for a, b in itertools.product(adversarial, repeat=2):
        check_pair(a, b)
    for length in (30, 31, 32, 63, 64, 65, 127, 128, 129, 511):
        a = "".join(rng.choices(alphabet, k=length))
        for b in (a, a[1:], a + "😀", a[::-1]):
            check_pair(a, b)
    print("ok  adversarial Unicode, empty, long and integer-boundary pairs", flush=True)
    for ds in ("snik", "invoice"):
        index = load_index(ds)
        names = sorted(index.entries)
        step = max(1, len(names) // 50)
        selected = names[::step][:50]  # 50 real names as queries, spread over the sorted index
        assert len(selected) == 50
        count = 0
        for query in selected:
            for name in index.entries:
                check_pair(query, name)
                count += 1
        print(f"ok  {ds}: {len(selected)} real names as queries x {len(index.entries)} names = {count} pairs", flush=True)
    # Exercise complete results, thresholds, all kinds, ties, allocator ordering,
    # rescue and manual indexes (including empty names) independently of a builder.
    entities = {"u:a": R.EntitySummary(("class",), None, "A"),
                "u:b": R.EntitySummary(("object_property",), None, "B"),
                "u:c": R.EntitySummary(("individual", "class"), None, "C")}
    entries = {name: tuple(R.NameTarget(uri, "derived_name", name, derivation="local_name",
                                       derivation_version="local-name/1") for uri in entities)
               for name in ("", "author", "authors", "id", "identifier", "😀", "e\u0301", "other")}
    index = R.LexicalIndex(entries, entities)
    count = 0
    for text, kind, limit, threshold, rescue, evidence in itertools.product(
            ("", "authors", "string based identifier", "😀"), R.KIND_COMPATIBILITY,
            (None, 1, 3), (None, 0.0, 0.5, 1.0), (0, 3), (False, True)):
        def run(fn):
            counter = itertools.count(1)
            extra = dict(new_evidence_id=lambda: f"ev:run-1:{next(counter)}",
                         produced_by={"component": "lexical_retriever", "request_id": "r1"},
                         ontology_ref="onto:test") if evidence else {}
            return fn(mention(text, kind), index, limit=limit, min_score=threshold, head_rescue=rescue, **extra)
        assert canonical(run(R.retrieve_lexical_candidates)) == canonical(run(reference_retrieve))
        count += 1
    print(f"ok  {count} full-output retention/kind/rescue/evidence combinations", flush=True)
    print("5 checks, all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
