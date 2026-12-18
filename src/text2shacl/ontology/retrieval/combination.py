"""Candidate combination: the exact, lexical and semantic retrievals of one mention -> one CandidateSet.

    exact = retrieve_exact_candidates(mention, exact_index, ...)
    lexical = retrieve_lexical_candidates(mention, lexical_index, ...)
    combined = combine_candidate_retrievals([exact, lexical])     # any non-empty subset, any order
    combined.candidate_set        # one LinkCandidate per URI, every signal of every channel

Aggregation, never selection: it answers "which candidates did the channels retrieve, and with which
signals?", never "which candidate is best?" (the future Ontology Linker's question). It runs no retrieval,
creates no EntityLink or LinkDecision, and applies no threshold, top-k, reranking or context.

No combined score. Exact, lexical and semantic scores are not on one scale (an exact 1.0, a lexical 0.83
and a semantic 0.91 are not ordered), so no sum, average, weighting or maximum is computed: each signal
stays as its channel produced it, for the Linker to read one by one.

Orders are presentation, never preference: candidates by URI; within a candidate, signals by method
(exact, lexical, semantic), then their own fields; ``methods_run`` in the same method order, one entry
per channel, each with its own ``truncated`` / ``omitted`` (never summed: two channels' omitted URIs may
overlap). Evidence by id. Nothing depends on the order of the inputs.

Pure: the result is built from copies of the inputs, which are left untouched; no evidence id is created,
reassigned or invented. Nothing here imports the multi-agent runtime, and no agent uses this module yet.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from types import MappingProxyType
from typing import Dict, List, Mapping, Sequence, Tuple, Union

from text2shacl.ontology.retrieval.candidates import (
    EXACT_METHOD,
    LEXICAL_METHOD,
    SEMANTIC_METHOD,
    ExactRetrieval,
    LexicalRetrieval,
    SemanticRetrieval,
)
from text2shacl.understanding.linking.contracts import CandidateSet, LinkCandidate, RetrievalSignal, validate_candidate_set
from text2shacl.understanding.ontology_contracts import validate_evidence

CONTEXT_OPERATION_METHOD = "context_operation"


@dataclass(frozen=True)
class ContextOperationRetrieval:
    """Catalog-checked revision candidates, each with its own signal evidence; never a selection."""

    candidate_set: CandidateSet
    matches: Tuple[str, ...]
    evidence: Tuple[Dict, ...]


# The presentation order of methods (methods_run; signals within a candidate). Not a preference.
METHOD_ORDER = (EXACT_METHOD, LEXICAL_METHOD, SEMANTIC_METHOD)
# A revision's checked candidates come last, and only there: every other combination keeps METHOD_ORDER.
_ALL_METHODS = (*METHOD_ORDER, CONTEXT_OPERATION_METHOD)
_RESULT_METHODS = {ExactRetrieval: EXACT_METHOD, LexicalRetrieval: LEXICAL_METHOD, SemanticRetrieval: SEMANTIC_METHOD,
                   ContextOperationRetrieval: CONTEXT_OPERATION_METHOD}

Retrieval = Union[ExactRetrieval, LexicalRetrieval, SemanticRetrieval, ContextOperationRetrieval]


class CombinationError(ValueError):
    """Retrievals that cannot be combined as given — no channel, a channel twice, another mention, one URI
    described differently, colliding or missing evidence. Refused, never repaired."""


@dataclass(frozen=True)
class CombinedRetrieval:
    """``candidate_set``: contract-valid; one LinkCandidate per URI (URI order), with every signal of every
    channel; ``methods_run`` one entry per channel. ``matches_by_method``: each channel's own matches,
    unmerged (method -> its tuple: exact targets, lexical matches, semantic matches), in method order.
    ``evidence``: every channel's evidence, once per id, by id. No combined score, winner or confidence."""

    candidate_set: CandidateSet
    matches_by_method: Mapping[str, Tuple]
    evidence: Tuple[Dict, ...]


def _absent_last(value) -> Tuple:
    # None-safe sort key part: values first, None after.
    return (value is None, "" if value is None else value)


def _signal_key(signal: RetrievalSignal) -> Tuple:
    return (_ALL_METHODS.index(signal["method"]), _absent_last(signal["matched_source"]),
            _absent_last(signal["matched_text"]), _absent_last(signal["score"]), _absent_last(signal["evidence_id"]),
            signal["method_version"])


def _evidence_key(evidence_id: str) -> Tuple[str, int]:
    # ev:<execution_id>:<seq> by execution, then by sequence number (ev:r:2 before ev:r:10).
    execution, seq = evidence_id[len("ev:"):].rsplit(":", 1)
    return execution, int(seq)


def _by_method(retrievals) -> Dict[str, Retrieval]:
    if isinstance(retrievals, (str, bytes)) or not isinstance(retrievals, Sequence):
        raise TypeError("combine_candidate_retrievals takes a sequence of retrieval results")
    if not retrievals:
        raise CombinationError("nothing to combine: give at least one retrieval result")
    by_method: Dict[str, Retrieval] = {}
    for retrieval in retrievals:
        method = _RESULT_METHODS.get(type(retrieval))
        if method is None:
            raise TypeError(f"{type(retrieval).__name__} is not an exact, lexical, semantic or context operation retrieval result")
        if method in by_method:
            raise CombinationError(f"the {method} channel is given twice")
        candidate_set = validate_candidate_set(retrieval.candidate_set, f"{method}.candidate_set")
        ran = [run["method"] for run in candidate_set["methods_run"]]
        if ran != [method]:
            raise CombinationError(f"a {type(retrieval).__name__} lists methods_run {ran}, not [{method!r}]")
        by_method[method] = retrieval
    return by_method


def combine_candidate_retrievals(retrievals: Sequence[Retrieval]) -> CombinedRetrieval:
    """One CandidateSet from the already executed retrievals of one mention — any non-empty subset of the
    exact, lexical, semantic and catalog-checked context-operation channels, each at most once, in any order:

    - the same ``mention_id`` everywhere (else ``CombinationError``: mentions are never mixed);
    - candidates: the union of URIs, one LinkCandidate each, in URI order (not by score, by channel, or by
      how many channels found it: the order is no ranking). A URI found by several channels must carry the
      same ``entity_types`` and ``display`` in each (one catalog summary feeds every index): a difference is
      an inconsistency, refused — never unioned or picked;
    - signals: all of them, in method then field order. Signals of different methods are distinct evidence
      even when equal in text and score (an exact 1.0 and a lexical 1.0 both stay). Within one method, the
      channel's CandidateSet already lists each signal once (its contract refuses duplicates), so nothing
      is deduplicated here and nothing can be lost;
    - ``methods_run``: each channel's own entry, as given, in method order — no combined truncation;
    - evidence: every record, validated; one id twice with the same record is kept once, one id for two
      different records is refused; every signal's ``evidence_id`` must be in its own channel's evidence."""
    by_method = _by_method(retrievals)
    methods = [method for method in _ALL_METHODS if method in by_method]
    mention_ids = sorted({by_method[method].candidate_set["mention_id"] for method in methods})
    if len(mention_ids) != 1:
        raise CombinationError(f"the retrievals are for different mentions: {', '.join(mention_ids)}")
    mention_id = mention_ids[0]

    evidence: Dict[str, Dict] = {}
    for method in methods:
        retrieval = by_method[method]
        own = set()
        for n, record in enumerate(retrieval.evidence):
            validate_evidence(record, f"{method}.evidence[{n}]")
            evidence_id = record["evidence_id"]
            if evidence_id in evidence and evidence[evidence_id] != record:
                raise CombinationError(f"{evidence_id} names two different evidence records")
            evidence[evidence_id] = record
            own.add(evidence_id)
        for candidate in retrieval.candidate_set["candidates"]:
            for signal in candidate["retrieval_evidence"]:
                if signal["evidence_id"] is not None and signal["evidence_id"] not in own:
                    raise CombinationError(f"a {method} signal of {candidate['uri']} cites {signal['evidence_id']}, "
                                           f"which is not in the {method} evidence")

    merged: Dict[str, LinkCandidate] = {}
    origin: Dict[str, str] = {}
    for method in methods:
        for candidate in by_method[method].candidate_set["candidates"]:
            uri = candidate["uri"]
            if uri not in merged:
                merged[uri] = {"mention_id": mention_id, "uri": uri, "entity_types": list(candidate["entity_types"]),
                               "display": dict(candidate["display"]), "retrieval_evidence": []}
                origin[uri] = method
            for field in ("entity_types", "display"):
                if candidate[field] != merged[uri][field]:
                    raise CombinationError(f"{uri}: {field} {merged[uri][field]!r} ({origin[uri]}) differs from "
                                           f"{candidate[field]!r} ({method})")
            merged[uri]["retrieval_evidence"].extend(copy.deepcopy(candidate["retrieval_evidence"]))
    candidates: List[LinkCandidate] = []
    for uri in sorted(merged):
        candidate = merged[uri]
        candidate["retrieval_evidence"].sort(key=_signal_key)
        candidates.append(candidate)

    methods_run = [copy.deepcopy(by_method[method].candidate_set["methods_run"][0]) for method in methods]
    candidate_set: CandidateSet = {"mention_id": mention_id, "methods_run": methods_run, "candidates": candidates}
    return CombinedRetrieval(
        validate_candidate_set(candidate_set, "combined.candidate_set"),
        MappingProxyType({method: tuple(by_method[method].matches) for method in methods}),
        tuple(copy.deepcopy(evidence[evidence_id]) for evidence_id in sorted(evidence, key=_evidence_key)))
