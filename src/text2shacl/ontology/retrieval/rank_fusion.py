"""The one Reciprocal Rank Fusion core of Text2SHACL's hybrid candidate retrieval.

Both retrieval facades build on these functions and on nothing else for fusion, ranking, tie-breaking, exact-match
protection and limits:

* ``text2shacl.ontology.retrieval.hybrid.HybridRetriever`` (``HybridConfig``): the general engine the retrieval evaluation
  uses, with every experimental channel and fusion (weights, ``grouped`` / ``max`` vector fusion, E10 expansion);
* ``text2shacl.ontology.retrieval.hybrid.retrieve_linker_candidates`` (``LinkerHybridPolicy``): the Ontology Linker's
  production adapter, which turns the kept URIs into the Linker's unordered CandidateSets and records the fused order.

Separate fusion and ordering implementations in each facade can diverge in tie-breaking.
One implementation keeps them consistent; the facades differ only in what they
retrieve and what they return.

Pure Python, no imports: ``text2shacl.config`` reads the production defaults (``LINKER_DEFAULTS``) from here without
loading any retrieval code.

Definitions (unchanged from ``hybrid-rrf/1`` and ``linker-hybrid/2``):

* ``RRF(uri) = Σ_c w_c / (k + rank_c(uri))`` over the ranked lists (ranks from 1, list order = summation order);
  exact matches have no order among themselves: each adds the rank-1 contribution ``w_exact / (k + 1)`` to whatever
  the ranked lists already gave it (contributions accumulate across channels);
* vector fusion: ``flat`` (each representation its own list), ``grouped`` (the representations fused among
  themselves by RRF, unweighted, into one ``semantic`` list read to ``depth``), ``max`` (one ``semantic`` list by
  each term's best representation rank, read to ``depth``);
* order: fused score descending, then the best single-channel rank (exact = 1), then the URI;
* exact protection: with ``pin_exact`` every exact match comes first (in fused order) and is never cut by ``limit``;
  ``limit`` bounds the others (``None``: no bound).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

VECTOR_FUSIONS = ("flat", "grouped", "max")
VECTOR_REPRESENTATIONS = ("lexical", "descriptive", "structural")

# The production hybrid policy of the Ontology Linker (Text2SHACL), the single source of its defaults: frozen from the
# development evaluation (rrf_k 0, flat fusion, depth 50) and the approved candidate limit (10
# non-exact candidates per mention; exact matches protected and additional). ``LinkerHybridPolicy`` and
# ``run_config.SemanticRetrievalSettings`` both take their defaults from here.
LINKER_DEFAULTS = {"candidate_limit": 10, "depth": 50, "rrf_k": 0, "vector_fusion": "flat",
                   "representations": VECTOR_REPRESENTATIONS}


def rrf(rankings: Mapping[str, Sequence[str]], k: int, weights: Mapping[str, float]) -> Dict[str, float]:
    """Σ_c w_c / (k + rank) with ranks from 1; ties inside a list are not given here (callers pass ranks)."""
    scores: Dict[str, float] = {}
    for channel, uris in rankings.items():
        w = weights.get(channel, 1.0)
        for rank, uri in enumerate(uris, start=1):
            scores[uri] = scores.get(uri, 0.0) + w / (k + rank)
    return scores


def vector_fusion_lists(vector_lists: Mapping[str, Sequence[str]], vector_fusion: str, rrf_k: int,
                        depth: int) -> Dict[str, List[str]]:
    """The ranked lists the vector channels contribute to the fusion: ``flat`` keeps each channel's list under its
    own name; ``grouped`` and ``max`` return one ``semantic`` list (``depth`` long at most). ``vector_lists`` is
    channel name -> ranked URIs, in the channels' canonical order (the summation order of ``grouped``)."""
    if vector_fusion not in VECTOR_FUSIONS:
        raise ValueError(f"vector_fusion must be one of {VECTOR_FUSIONS}")
    if vector_fusion == "flat":
        return {channel: list(uris) for channel, uris in vector_lists.items()}
    if vector_fusion == "grouped":
        scores = rrf(vector_lists, rrf_k, {})
        return {"semantic": sorted(scores, key=lambda u: (-scores[u], u))[:depth]}
    best: Dict[str, int] = {}
    for uris in vector_lists.values():
        for rank, uri in enumerate(uris, start=1):
            best[uri] = min(best.get(uri, rank), rank)
    return {"semantic": sorted(best, key=lambda u: (best[u], u))[:depth]}


def fuse(ranked_lists: Mapping[str, Sequence[str]], exact: Iterable[str], rrf_k: int,
         weights: Mapping[str, float]) -> Dict[str, float]:
    """Fused scores: ``rrf`` over the ranked channel lists, then, for each exact match, one more rank-1 contribution
    ``weights["exact"] / (rrf_k + 1)`` (weight 1.0 when not given). The exact channel is not one of ``ranked_lists``,
    but an exact URI that a ranked channel also lists keeps that channel's contribution too: its score is the sum of
    every channel that ranks it plus the exact contribution. Scores do not fix the final order of exact matches: with
    ``pin_exact``, ``select`` puts every exact match first whatever its score (documentation only)."""
    scores = rrf(ranked_lists, rrf_k, weights)
    for uri in exact:
        scores[uri] = scores.get(uri, 0.0) + weights.get("exact", 1.0) / (rrf_k + 1)
    return scores


def best_channel_ranks(exact: Iterable[str], ranked_lists: Iterable[Sequence[str]]) -> Dict[str, int]:
    """uri -> its best rank in any single channel (an exact match ranks 1), the first tie-break of the fused order.
    ``ranked_lists`` are the channels' OWN rankings (each representation's, not a fused semantic list)."""
    best = {uri: 1 for uri in exact}
    for uris in ranked_lists:
        for rank, uri in enumerate(uris, start=1):
            best[uri] = min(best.get(uri, rank), rank)
    return best


def fused_order(scores: Mapping[str, float], best_rank: Mapping[str, int], missing_rank: int) -> List[str]:
    """The fused order: (-score, best single-channel rank, URI); ``missing_rank`` for a URI no channel ranked."""
    return sorted(scores, key=lambda u: (-scores[u], best_rank.get(u, missing_rank), u))


def select(order: Sequence[str], exact: Iterable[str], *, limit: Optional[int],
           pin_exact: bool = True) -> Tuple[List[str], List[str]]:
    """``(order, kept)``: with ``pin_exact`` the exact matches first (in fused order) and never cut; ``limit`` the
    number of other URIs kept (``None``: all). ``len(order) - len(kept)`` fused candidates are left out."""
    exact = set(exact)
    order = list(order)
    if pin_exact:
        order = [u for u in order if u in exact] + [u for u in order if u not in exact]
    if limit is None:
        return order, list(order)
    pinned = [u for u in order if u in exact] if pin_exact else []
    others = [u for u in order if u not in exact] if pin_exact else list(order)
    return order, pinned + others[:limit]


__all__ = ["VECTOR_FUSIONS", "VECTOR_REPRESENTATIONS", "LINKER_DEFAULTS", "rrf", "vector_fusion_lists", "fuse",
           "best_channel_ranks", "fused_order", "select"]
