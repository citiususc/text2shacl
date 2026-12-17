"""Hybrid candidate retrieval: exact, lexical and three embedding channels fused by Reciprocal Rank Fusion (RRF).

    engine = HybridRetriever(resources, HybridConfig())          # resources: catalog, indexes, vector index, ...
    result = engine.retrieve("publisher", "PROPERTY")           # HybridResult: ordered candidates + evidence

Channels (each its own ranking; nothing here interprets a requirement):

* ``exact``            every entity whose name equals the text (``normalize_exact``): no ranking, all tied first;
* ``lexical``          names ranked by normalized Levenshtein (``retrieve_lexical_candidates``), head-noun rescue;
* ``vec_lexical``      cosine of the query embedding with each term's LEXICAL embedding (names, labels, aliases);
* ``vec_descriptive``  … with each term's DESCRIPTIVE embedding (definitions, comments);
* ``vec_structural``   … with each term's STRUCTURAL embedding (type, super-terms, domains, ranges, restrictions);
* ``expansion``        (optional) GRAPH neighbours of the best fused candidates — domains / ranges, super- and
                       sub-terms, properties restricted on a class — read from the ontology, not from vectors. This is
                       not the structural embedding: the embedding compares a description of each term with the query;
                       the expansion follows the graph from candidates already found.

Fusion. Scores of different channels are not comparable (an exact 1.0, a Levenshtein 0.8, a cosine 0.6), so only
ranks are fused: RRF(uri) = Σ_c w_c / (k + rank_c(uri)) over the channels that ranked the uri (each read to
``depth``). The three vector channels enter in one of three ways (``vector_fusion``), so a term with three
representations is not favoured merely for having more vectors:

* ``flat``     each vector channel is its own RRF list (a 3-representation term may collect 3 contributions);
* ``grouped``  the vector channels are fused first (RRF among themselves) into ONE semantic list, which then counts
               as one channel;
* ``max``      one semantic list ordered by each term's best rank across its representations.

Exact matches are protected: with ``pin_exact`` every exact candidate is placed first (in fused order among
themselves) and is never cut by ``limit``; the result says whether the exact match is unambiguous (one URI) or
ambiguous (several). An exact match is a strong lexical fact, not semantic correctness: the agent decides.

Output: candidates deduplicated by URI, deterministically ordered (fused score desc, best single-channel rank, URI),
each with its channels (rank, original score, matched text/representation), its fused score and rank, and why it was
included (``reasons``); the per-channel rankings and timings of the call. ``limit`` bounds the fused list (pinned exact
matches excepted); ``None`` keeps every candidate the channels returned.

Degradation is never silent: a configuration that asks for vector channels without a vector index, or whose query
embedding fails, raises ``HybridRetrievalError`` (the caller may catch it and run an explicitly degraded
configuration, recorded as such).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from text2shacl.ontology.retrieval.candidates import (
    KIND_COMPATIBILITY,
    kind_allows,
    normalize_exact,
    retrieve_lexical_candidates,
)
# The one fusion core: RRF, vector fusion, tie-break, exact protection and limits for BOTH facades below.
from text2shacl.ontology.retrieval.rank_fusion import (
    LINKER_DEFAULTS,
    VECTOR_FUSIONS,
    VECTOR_REPRESENTATIONS,
    best_channel_ranks,
    fuse,
    fused_order,
    rrf,
    select,
    vector_fusion_lists,
)

HYBRID_VERSION = "hybrid-rrf/1"
VECTOR_CHANNELS = ("vec_lexical", "vec_descriptive", "vec_structural")
BASE_CHANNELS = ("exact", "lexical")
ALL_CHANNELS = (*BASE_CHANNELS, *VECTOR_CHANNELS)
_REPRESENTATION = {"vec_lexical": "lexical", "vec_descriptive": "descriptive", "vec_structural": "structural"}
# expected mention kind -> vector-index kind filter
_VECTOR_KIND = {"CLASS": ("class",), "PROPERTY": ("property",), "INDIVIDUAL": ("individual",), "UNKNOWN": None}


class HybridRetrievalError(RuntimeError):
    """A configured channel cannot run (no vector index, a failed query embedding): never a silent fallback."""


@dataclass(frozen=True)
class HybridConfig:
    channels: Tuple[str, ...] = ALL_CHANNELS
    rrf_k: int = 60
    depth: int = 50                         # how far each ranked channel is read
    vector_fusion: str = "grouped"
    weights: Tuple[Tuple[str, float], ...] = ()   # channel -> weight (default 1.0); "semantic" names the group
    limit: Optional[int] = 10
    pin_exact: bool = True
    across_kinds: bool = True                # the exact channel offers exact names of any kind (as the runner)
    lexical_head_rescue: int = 0
    expansion: bool = False
    expansion_seeds: int = 5
    expansion_weight: float = 1.0
    expansion_per_seed: int = 10

    def __post_init__(self):
        unknown = set(self.channels) - set(ALL_CHANNELS)
        if unknown or not self.channels:
            raise ValueError(f"unknown or no channels: {sorted(unknown)}")
        if self.vector_fusion not in VECTOR_FUSIONS:
            raise ValueError(f"vector_fusion must be one of {VECTOR_FUSIONS}")
        if self.rrf_k < 0 or self.depth < 1 or (self.limit is not None and self.limit < 1):
            raise ValueError("rrf_k >= 0, depth >= 1, limit None or >= 1")

    def weight(self, channel: str) -> float:
        return dict(self.weights).get(channel, 1.0)

    def uses_vectors(self) -> bool:
        return any(c in VECTOR_CHANNELS for c in self.channels)

    def record(self) -> Dict:
        return {"version": HYBRID_VERSION, "channels": list(self.channels), "rrf_k": self.rrf_k, "depth": self.depth,
                "vector_fusion": self.vector_fusion, "weights": dict(self.weights), "limit": self.limit,
                "pin_exact": self.pin_exact, "across_kinds": self.across_kinds,
                "lexical_head_rescue": self.lexical_head_rescue, "expansion": self.expansion,
                "expansion_seeds": self.expansion_seeds, "expansion_weight": self.expansion_weight,
                "expansion_per_seed": self.expansion_per_seed}


@dataclass(frozen=True)
class ChannelHit:
    rank: int
    score: Optional[float]
    matched: Optional[str] = None           # matched text (exact / lexical) or the seed and relation (expansion)


@dataclass(frozen=True)
class HybridCandidate:
    uri: str
    entity_types: Tuple[str, ...]
    fused_score: float
    fused_rank: int
    channels: Mapping[str, ChannelHit]
    exact: bool
    reasons: Tuple[str, ...]


@dataclass(frozen=True)
class HybridResult:
    text: str
    expected_kind: str
    candidates: Tuple[HybridCandidate, ...]
    exact_status: str                       # none | unambiguous | ambiguous
    channel_rankings: Mapping[str, Tuple[Tuple[str, float], ...]]
    omitted: int                            # fused candidates beyond ``limit`` (not returned)
    timings: Mapping[str, float]
    config: HybridConfig

    def uris(self) -> List[str]:
        return [c.uri for c in self.candidates]


@dataclass(frozen=True)
class HybridResources:
    """What the engine reads, all read-only and shared per ontology: catalog, exact / lexical indexes, the vector
    index (None: no vector channel can run), the query embedder, and the schema neighbourhood (for expansion)."""

    catalog: object
    exact_index: object
    lexical_index: object
    vector_index: Optional[object] = None
    embedder: Optional[object] = None
    neighbours: Optional[Mapping[str, Tuple[Tuple[str, str], ...]]] = None
    # Evaluation only: a dict shared by engines over the same resources, memoizing each channel's ranking per
    # (channel, text, kind, depth, rescue) with the seconds of its first computation (configurations differing only in
    # fusion then re-rank the same lists; reported latencies stay those of the first computation). None in production.
    channel_cache: Optional[dict] = None


def _probe_mention(text: str, kind: str) -> dict:
    return {"mention_id": "R.M1", "text": text, "expected_kind": kind, "span": {"start": 0, "end": len(text)},
            "text_scope": "requirement", "scope_ref": "R"}


class HybridRetriever:
    def __init__(self, resources: HybridResources, config: HybridConfig = HybridConfig()):
        self.resources, self.config = resources, config
        if config.uses_vectors() and (resources.vector_index is None or resources.embedder is None):
            raise HybridRetrievalError("the configuration asks for embedding channels but no vector index / query "
                                       "embedder was given (no silent fallback to lexical retrieval)")
        if config.expansion and resources.neighbours is None:
            raise HybridRetrievalError("structural expansion needs the ontology neighbourhood")

    def with_config(self, config: HybridConfig) -> "HybridRetriever":
        return HybridRetriever(self.resources, config)

    # --- channels -------------------------------------------------------------------------------------
    def _exact(self, text: str, kind: str) -> List[Tuple[str, str]]:
        index, out = self.resources.exact_index, {}
        for target in index.lookup(text):
            if self.config.across_kinds or kind_allows(kind, index.entities[target.uri].entity_types):
                out.setdefault(target.uri, target.text)
        return sorted(out.items())

    def _memo(self, key, compute):
        cache = self.resources.channel_cache
        if cache is None:
            began = time.perf_counter()
            value = compute()
            return value, time.perf_counter() - began
        if key not in cache:
            began = time.perf_counter()
            value = compute()
            cache[key] = (value, time.perf_counter() - began)
        return cache[key]

    def _lexical(self, text: str, kind: str) -> List[Tuple[str, float, str]]:
        result = retrieve_lexical_candidates(_probe_mention(text, kind), self.resources.lexical_index,
                                            limit=self.config.depth, head_rescue=self.config.lexical_head_rescue)
        out = []
        for candidate in result.candidate_set["candidates"]:
            signal = candidate["retrieval_evidence"][0]
            out.append((candidate["uri"], float(signal["score"]), signal["matched_text"]))
        return out

    def _expansion(self, seeds: Sequence[str], kind: str, present: set) -> List[Tuple[str, str]]:
        neighbours, catalog, out = self.resources.neighbours, self.resources.catalog, {}
        for seed in seeds:
            taken = 0
            for neighbour, relation in neighbours.get(seed, ()):
                if neighbour in out or neighbour == seed or neighbour not in catalog:
                    continue
                if not kind_allows(kind, self.resources.exact_index.entities[neighbour].entity_types):
                    continue
                out[neighbour] = f"{relation} of {seed}"
                taken += 1
                if taken >= self.config.expansion_per_seed:
                    break
        return list(out.items())

    # --- retrieval -------------------------------------------------------------------------------------
    def retrieve(self, text: str, expected_kind: str = "UNKNOWN", *,
                 query_vector: Optional[np.ndarray] = None) -> HybridResult:
        if expected_kind not in KIND_COMPATIBILITY:
            raise ValueError(f"unknown expected kind {expected_kind!r}")
        config, timings = self.config, {}
        rankings: Dict[str, List[Tuple[str, float]]] = {}
        hits: Dict[str, Dict[str, ChannelHit]] = {}

        def note(channel, uri, rank, score, matched=None):
            hits.setdefault(uri, {})[channel] = ChannelHit(rank, score, matched)

        started = time.perf_counter()
        exact = self._exact(text, expected_kind) if "exact" in config.channels and normalize_exact(text) else []
        for uri, matched in exact:
            note("exact", uri, 1, 1.0, matched)
        rankings["exact"] = tuple((u, 1.0) for u, _ in exact)
        timings["exact_seconds"] = time.perf_counter() - started
        if "lexical" in config.channels:
            lexical, lexical_seconds = self._memo(("lexical", text, expected_kind, config.depth,
                                                   config.lexical_head_rescue),
                                                  lambda: self._lexical(text, expected_kind))
            for rank, (uri, score, matched) in enumerate(lexical, start=1):
                note("lexical", uri, rank, score, matched)
            rankings["lexical"] = tuple((u, s) for u, s, _ in lexical)
            timings["lexical_seconds"] = lexical_seconds
        fused_lists: Dict[str, List[str]] = {}
        if exact:
            fused_lists["exact"] = [u for u, _ in exact]
        if "lexical" in rankings:
            fused_lists["lexical"] = [u for u, _ in rankings["lexical"]]
        if config.uses_vectors():
            began = time.perf_counter()
            if query_vector is None:
                try:
                    query_vector = self.resources.embedder.embed_queries([text])[0]
                except Exception as exc:
                    raise HybridRetrievalError(f"query embedding failed: {type(exc).__name__}: {exc}") from exc
            timings["query_embedding_seconds"] = time.perf_counter() - began
            vector = np.asarray(query_vector, dtype=np.float32)
            found, vector_seconds = self._memo(
                ("vectors", vector.tobytes(), expected_kind, config.depth),
                lambda: {c: self.resources.vector_index.search(vector, _REPRESENTATION[c], k=config.depth,
                                                               kinds=_VECTOR_KIND[expected_kind])
                         for c in VECTOR_CHANNELS})
            vector_lists = {c: found[c] for c in VECTOR_CHANNELS if c in config.channels}
            timings["vector_search_seconds"] = vector_seconds
            for channel, found in vector_lists.items():
                rankings[channel] = tuple(found)
                for rank, (uri, score) in enumerate(found, start=1):
                    note(channel, uri, rank, score, _REPRESENTATION[channel])
            fused_lists.update(vector_fusion_lists({c: [u for u, _ in found] for c, found in vector_lists.items()},
                                                   config.vector_fusion, config.rrf_k, config.depth))
        began = time.perf_counter()
        # exact candidates all share rank 1 (no order among them): each gets the rank-1 contribution (fusion core)
        scores = fuse({c: u for c, u in fused_lists.items() if c != "exact"}, [u for u, _ in exact], config.rrf_k,
                      dict(config.weights))
        timings["fusion_seconds"] = time.perf_counter() - began
        if config.expansion and scores:
            began = time.perf_counter()
            seeds = sorted(scores, key=lambda u: (-scores[u], u))[:config.expansion_seeds]
            expanded = self._expansion(seeds, expected_kind, set(scores))
            for rank, (uri, why) in enumerate(expanded, start=1):
                note("expansion", uri, rank, None, why)
            # the expansion is one more ranked list, fused after the others by the core's RRF (its own weight)
            for uri, term in rrf({"expansion": [u for u, _ in expanded]}, config.rrf_k,
                                 {"expansion": config.expansion_weight}).items():
                scores[uri] = scores.get(uri, 0.0) + term
            rankings["expansion"] = tuple((u, 0.0) for u, _ in expanded)
            timings["expansion_seconds"] = time.perf_counter() - began
        exact_uris = {u for u, _ in exact}
        # the channels' own rankings (each representation's, the expansion's) give the best single-channel rank
        best_rank = best_channel_ranks(exact_uris, [[u for u, _ in ranking] for c, ranking in rankings.items()
                                                    if c != "exact"])
        order, kept = select(fused_order(scores, best_rank, config.depth + 1), exact_uris, limit=config.limit,
                             pin_exact=config.pin_exact)
        candidates = []
        for n, uri in enumerate(kept, start=1):
            reasons = []
            if uri in exact_uris:
                reasons.append("exact_match_pinned" if config.pin_exact else "exact_match")
            reasons += [f"{c}_rank_{h.rank}" for c, h in sorted(hits[uri].items()) if c != "exact"]
            summary = self.resources.exact_index.entities.get(uri)
            types = tuple(summary.entity_types) if summary is not None else ()
            candidates.append(HybridCandidate(uri, types, round(scores[uri], 10), n,
                                              dict(sorted(hits[uri].items())), uri in exact_uris, tuple(reasons)))
        status = "none" if not exact else ("unambiguous" if len(exact) == 1 else "ambiguous")
        timings["total_seconds"] = time.perf_counter() - started
        return HybridResult(text, expected_kind, tuple(candidates), status,
                            {c: tuple(v) for c, v in rankings.items()}, len(order) - len(kept), timings, config)


def schema_neighbours(graph, catalog) -> Mapping[str, Tuple[Tuple[str, str], ...]]:
    """uri -> ((neighbour, relation), ...): the named schema neighbourhood used by the expansion channel, in a fixed
    relation order then neighbour IRI. Relations: domain / range (property -> class), has_domain_property /
    has_range_property (class -> property), superclass / subclass, superproperty / subproperty, restricted_property
    (class -> property of a restriction it is a subclass of), inverse. Only catalog entities."""
    from rdflib import BNode, URIRef
    from rdflib.namespace import OWL, RDFS
    edges: Dict[str, set] = {}

    def add(a, b, relation):
        if isinstance(a, URIRef) and isinstance(b, URIRef) and str(a) in catalog and str(b) in catalog and a != b:
            edges.setdefault(str(a), set()).add((relation, str(b)))

    def members(node):
        if isinstance(node, URIRef):
            return [node]
        if isinstance(node, BNode):
            head = graph.value(node, OWL.unionOf)
            if head is not None:
                from rdflib.collection import Collection
                return [m for m in Collection(graph, head) if isinstance(m, URIRef)]
        return []
    for prop, value in graph.subject_objects(RDFS.domain):
        for cls in members(value):
            add(prop, cls, "1_domain")
            add(cls, prop, "1_has_domain_property")
    for prop, value in graph.subject_objects(RDFS.range):
        for cls in members(value):
            add(prop, cls, "2_range")
            add(cls, prop, "2_has_range_property")
    for sub, sup in graph.subject_objects(RDFS.subClassOf):
        add(sub, sup, "3_superclass")
        add(sup, sub, "4_subclass")
        if isinstance(sup, BNode):
            prop = graph.value(sup, OWL.onProperty)
            add(sub, prop, "5_restricted_property")
    for sub, sup in graph.subject_objects(RDFS.subPropertyOf):
        add(sub, sup, "3_superproperty")
        add(sup, sub, "4_subproperty")
    for a, b in graph.subject_objects(OWL.inverseOf):
        add(a, b, "6_inverse")
        add(b, a, "6_inverse")
    return {uri: tuple((n, r.split("_", 1)[1]) for r, n in sorted(found)) for uri, found in sorted(edges.items())}


__all__ = ["HybridConfig", "HybridRetriever", "HybridResources", "HybridResult", "HybridCandidate", "ChannelHit",
           "HybridRetrievalError", "schema_neighbours", "rrf", "HYBRID_VERSION", "ALL_CHANNELS", "VECTOR_CHANNELS",
           "VECTOR_FUSIONS"]


# --- production adapter: the Linker's channels from one hybrid retrieval ------------------------------------------
#
# The Linker's CandidateSet contract is unchanged: candidates in URI order (no preference), every signal kept as its
# channel produced it, no combined score in a signal. What the hybrid retrieval changes is WHICH candidates the
# channels hand over: exact matches (all, pinned), then the best ``candidate_limit`` other URIs by RRF over the
# lexical ranking and the grouped semantic ranking. The semantic channel is the persistent vector index (three
# representations); each semantic candidate carries one signal per representation that ranked it (its cosine, the
# representation in ``method_version``). The fused ranks and scores are returned beside the CandidateSet
# (``HybridLinkRetrieval.fusion``) for the trace and the Ontology Context — evidence, never a decision.

# /2: ``representations`` (which vector representations are searched) and the evaluated tie-break
# (equal fused scores: the better best single-channel rank first, then the URI — as ``HybridRetriever``).
LINKER_HYBRID_VERSION = "linker-hybrid/2"


@dataclass(frozen=True)
class LinkerHybridPolicy:
    """The Linker's hybrid retention: how many non-exact candidates (``candidate_limit``), how deep each ranked
    channel is read (``depth``), RRF ``rrf_k`` and the vector fusion. Frozen from the development evaluation
    (71 dev cases only; Text2SHACL_Retrieval_20261204/eval/configs/selection_stage3_E9.json): rrf_k 0 and flat
    fusion (each representation its own RRF channel) had the best micro MRR on recoverable references."""

    candidate_limit: int = LINKER_DEFAULTS["candidate_limit"]
    depth: int = LINKER_DEFAULTS["depth"]
    rrf_k: int = LINKER_DEFAULTS["rrf_k"]
    vector_fusion: str = LINKER_DEFAULTS["vector_fusion"]
    # The vector representations searched (each its own RRF channel under flat fusion). All three by
    # default; a subset reproduces an ablation (no descriptive) without touching the index.
    representations: Tuple[str, ...] = LINKER_DEFAULTS["representations"]

    def __post_init__(self):
        if self.candidate_limit < 1 or self.depth < self.candidate_limit or self.rrf_k < 0 \
                or self.vector_fusion not in VECTOR_FUSIONS:
            raise ValueError("candidate_limit >= 1, depth >= candidate_limit, rrf_k >= 0, known vector_fusion")
        representations = tuple(self.representations)
        if not representations or len(set(representations)) != len(representations) \
                or set(representations) - set(VECTOR_REPRESENTATIONS):
            raise ValueError(f"representations: a non-empty subset of {VECTOR_REPRESENTATIONS}, each once")
        # canonical order, so two spellings of one policy are one policy
        object.__setattr__(self, "representations",
                           tuple(r for r in VECTOR_REPRESENTATIONS if r in representations))

    def record(self) -> Dict:
        return {"version": LINKER_HYBRID_VERSION, "candidate_limit": self.candidate_limit, "depth": self.depth,
                "rrf_k": self.rrf_k, "vector_fusion": self.vector_fusion,
                "representations": list(self.representations), "tie_break": "best_channel_rank,uri"}


@dataclass(frozen=True)
class VectorMatch:
    uri: str
    representation: str
    rank: int
    score: float


@dataclass(frozen=True)
class HybridLinkRetrieval:
    exact: object                # ExactRetrieval
    lexical: object              # LexicalRetrieval, restricted to the kept URIs
    semantic: object             # SemanticRetrieval, restricted to the kept URIs
    fusion: Mapping              # {policy, kept: [{uri, fused_rank, fused_score, exact, channels}], omitted}


def retrieve_linker_candidates(mention, *, exact_index, lexical_index, vector_index, query_vector,
                               policy: LinkerHybridPolicy, lexical_head_rescue: int = 0, across_kinds: bool = True,
                               new_evidence_id=None, produced_by=None, ontology_ref=None) -> HybridLinkRetrieval:
    """One mention's exact, lexical and semantic retrievals, their membership decided by RRF (module comment)."""
    from types import MappingProxyType
    from text2shacl.ontology.retrieval.candidates import (
        LEXICAL_METHOD, LEXICAL_METHOD_VERSION, SEMANTIC_METHOD, LexicalRetrieval, SemanticRetrieval,
        _mention_fields, _ranked_retrieval, retrieve_exact_candidates)
    from text2shacl.understanding.linking.contracts import validate_candidate_set
    from text2shacl.understanding.ontology_contracts import validate_evidence
    from text2shacl.ontology.embeddings.representations import TEMPLATE_VERSION

    mention_id, text, kind = _mention_fields(mention)
    common = dict(new_evidence_id=new_evidence_id, produced_by=produced_by, ontology_ref=ontology_ref)
    exact = retrieve_exact_candidates(mention, exact_index, across_kinds=across_kinds, **common)
    exact_uris = [c["uri"] for c in exact.candidate_set["candidates"]]
    # rankings to depth (no evidence yet: only the kept URIs get evidence)
    lexical_full = retrieve_lexical_candidates(mention, lexical_index, limit=policy.depth,
                                               head_rescue=lexical_head_rescue)
    lexical_ranked = [c["uri"] for c in lexical_full.candidate_set["candidates"]]
    kinds = _VECTOR_KIND[kind]
    vector_lists, vector_hits = {}, {}
    if text.strip():
        query = np.asarray(query_vector, dtype=np.float32)
        for representation in policy.representations:
            found = vector_index.search(query, representation, k=policy.depth, kinds=kinds)
            vector_lists[representation] = found
            for rank, (uri, score) in enumerate(found, start=1):
                vector_hits.setdefault(uri, []).append(VectorMatch(uri, representation, rank, score))
    # fusion, order, tie-break and exact protection: the one fusion core (text2shacl.ontology.retrieval.rank_fusion), as the engine
    vector_ranked = {f"vec_{r}": [u for u, _ in hits] for r, hits in vector_lists.items()}
    lists = {"lexical": lexical_ranked,
             **vector_fusion_lists(vector_ranked, policy.vector_fusion, policy.rrf_k, policy.depth)}
    scores = fuse(lists, exact_uris, policy.rrf_k, {})
    best_channel = best_channel_ranks(exact_uris, [lexical_ranked, *vector_ranked.values()])
    order, kept_order = select(fused_order(scores, best_channel, policy.depth + 1), exact_uris,
                               limit=policy.candidate_limit, pin_exact=True)
    pinned = [u for u in kept_order if u in set(exact_uris)]
    kept_others = [u for u in kept_order if u not in set(exact_uris)]
    others_total = len(order) - len(pinned)
    kept = set(kept_order)

    # lexical channel: the kept lexical URIs, with evidence; truncation = lexical URIs the fusion left out
    lexical_by_uri: Dict[str, List] = {}
    for match in lexical_full.matches:
        if match.target.uri in kept:
            lexical_by_uri.setdefault(match.target.uri, []).append(match)
    lex = list(_ranked_retrieval(mention_id, lexical_index.entities, lexical_by_uri, method=LEXICAL_METHOD,
                                 method_version=LEXICAL_METHOD_VERSION, limit=None, min_score=None, **common))
    lexical_omitted = len([u for u in lexical_ranked if u not in kept])
    run = {"method": LEXICAL_METHOD, "truncated": lexical_omitted > 0, "limit": policy.candidate_limit}
    if lexical_omitted:
        run["omitted"] = lexical_omitted
    lex[0] = validate_candidate_set({**lex[0], "methods_run": [run]})
    lexical = LexicalRetrieval(*lex)

    # semantic channel: the kept URIs any representation ranked, one signal per representation, each citing its own
    # durable evidence record (its representation and cosine; one aggregate record lost them)
    model = vector_index.model_version or "unknown-model-version"
    candidates, evidence, matches, best_scores = [], [], [], {}
    semantic_kept = sorted(u for u in vector_hits if u in kept)
    for uri in semantic_kept:
        hits = sorted(vector_hits[uri], key=lambda m: m.representation)
        best_scores[uri] = max(m.score for m in hits)
        signals = []
        for m in hits:
            # The signal's method version names how it was produced AND fused (the context reproduces the
            # run's own policy from the persisted evidence, not a default)
            version = (f"{model}+repr:{m.representation}+{TEMPLATE_VERSION}+cosine/1"
                       f"+fusion:{policy.vector_fusion}/k{policy.rrf_k}")
            evidence_id = None
            if new_evidence_id is not None:
                record = validate_evidence({
                    "evidence_id": new_evidence_id(), "kind": "retrieval_signal",
                    "dedupe_key": f"sig:{mention_id}:{uri}:{version}", "fact_key": None,
                    "ontology_ref": ontology_ref, "produced_by": dict(produced_by), "mention_id": mention_id,
                    "uri": uri, "method": SEMANTIC_METHOD, "score": m.score, "method_version": version})
                evidence.append(record)
                evidence_id = record["evidence_id"]
            signals.append({"method": SEMANTIC_METHOD, "score": m.score, "matched_text": None, "matched_source": None,
                            "evidence_id": evidence_id, "method_version": version})
        summary = lexical_index.entities[uri]
        candidates.append({"mention_id": mention_id, "uri": uri, "entity_types": list(summary.entity_types),
                           "display": {"qname": summary.qname, "label": summary.label},
                           "retrieval_evidence": signals})
        matches.extend(hits)
    semantic_omitted = len([u for u in vector_hits if u not in kept])
    sem_run = {"method": SEMANTIC_METHOD, "truncated": semantic_omitted > 0, "limit": policy.candidate_limit}
    if semantic_omitted:
        sem_run["omitted"] = semantic_omitted
    semantic = SemanticRetrieval(
        validate_candidate_set({"mention_id": mention_id, "methods_run": [sem_run], "candidates": candidates}),
        tuple(matches), MappingProxyType(best_scores), tuple(evidence))
    ranks = {name: {u: n for n, u in enumerate(uris, start=1)} for name, uris in lists.items()}
    fusion = {"policy": policy.record(), "omitted": others_total - len(kept_others),
              "kept": [{"uri": u, "fused_rank": n, "fused_score": round(scores[u], 10), "exact": u in set(exact_uris),
                        "channels": {name: r[u] for name, r in ranks.items() if u in r},
                        "vector_ranks": {m.representation: m.rank for m in vector_hits.get(u, ())}}
                       for n, u in enumerate(pinned + kept_others, start=1)]}
    return HybridLinkRetrieval(exact, lexical, semantic, MappingProxyType(fusion))


__all__ += ["LinkerHybridPolicy", "HybridLinkRetrieval", "retrieve_linker_candidates", "LINKER_HYBRID_VERSION"]
