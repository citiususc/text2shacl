"""Deterministic ontology retrieval for a whole requirement: the one evidence step of the ``without_understanding``
ablation workflow (never ``full``), which has no mention extraction, no linking, no target selection and no
grounding.

    mention = requirement_mention("C1", requirement)          # the whole requirement as ONE query (no extraction)
    limits = requirement_runner(runner)                       # each scored channel keeps up to 100 candidates
    retrieval, order = runner.retrieve_with_order(mention)    # the Linker's own exact / lexical / semantic (hybrid)
                                                              # retrieval: no model is called
    found = requirement_context("C1", retrieval, order, graph)

``requirement_context`` keeps the ``max_terms`` best-ranked distinct terms (the hybrid fusion's order when the run
has one; else exact matches first, then the best lexical, then the best semantic score, then the IRI), and retrieves
the evidence around them with the Initial Context's own walk (``retrieve_context``) under the requirement's own limits.
The limits (ABR05) are sized for a whole requirement, not one constraint: 100 kept terms, 100 candidates per scored
channel (``requirement_runner``: the internal retrieval bound, distinct from the 100 kept terms of the output), 2 hops,
100 entities, 200 facts. full's per-constraint Initial Context limits (``CONTEXT_MAX_*``) are not
changed.
The kept terms are the requirement's retrieved terms: the IR-free authority (``text2shacl.generation.ir_free``) may
authorize them, and their classes are the target candidates. Nothing of the context beyond them is authorized. The
limits are explicit and recorded with the result (``retrieval``); the ontology is never sent whole.

Pure apart from the runner it is given; no gold, no benchmark data and no model.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Mapping, NamedTuple, Optional

from text2shacl.understanding.context.initial_retrieval import retrieve_context, source_key

REQUIREMENT_RETRIEVAL_VERSION = "requirement-retrieval/3"
# The whole-requirement retrieval's limits (without_understanding only; decision ABR05): the retrieved terms the
# requirement keeps (its authorized terms and the anchors of its context), the candidates each scored retrieval channel
# keeps for it, and the walk's hops, entities and facts around the kept terms.
REQUIREMENT_MAX_TERMS = 100
REQUIREMENT_CHANNEL_LIMIT = 100
REQUIREMENT_MAX_HOPS = 2
REQUIREMENT_MAX_ENTITIES = 100
REQUIREMENT_MAX_FACTS = 200
# The retrieval source of an anchor that is a retrieved term (not a link, not a configured term).
REQUIREMENT_SOURCE = "requirement_retrieval"
_CLASS_TYPES = ("owl:Class", "rdfs:Class", "Class")


class RequirementRetrieval(NamedTuple):
    """``context``: an OntologyContext for the constraint; ``terms``: the kept terms, best first; ``classes``: those
    that are classes (the target candidates); ``record``: how they were retrieved (query, limits, ranks, methods)."""

    context: dict
    terms: List[str]
    classes: List[str]
    record: dict


def requirement_mention(constraint_id: str, text: str) -> dict:
    """The whole requirement as one retrieval query, in the OntologyMention shape the retrieval reads: its whole span,
    no expected kind (UNKNOWN). Not a mention any model extracted."""
    return {"mention_id": f"{constraint_id}.M1", "text": text, "expected_kind": "UNKNOWN", "text_scope": "constraint",
            "scope_ref": constraint_id, "span": {"start": 0, "end": len(text)}}


def _best(candidate, method) -> Optional[float]:
    scores = [s["score"] for s in candidate["retrieval_evidence"] if s["method"] == method and s["score"] is not None]
    return max(scores) if scores else None


def ranked_terms(retrieval, order: Optional[Mapping[str, Any]]) -> List[dict]:
    """Every retrieved candidate, best first, as {uri, rank, methods, entity_types, label}."""
    candidates = list(retrieval.candidate_set["candidates"])
    fused = {kept["uri"]: kept["fused_rank"] for kept in (order or {}).get("kept") or ()}

    def methods(candidate):
        return sorted({s["method"] for s in candidate["retrieval_evidence"]})

    if fused:
        key = (lambda c: (fused.get(c["uri"], len(fused) + 1), c["uri"]))
    else:
        def key(c):
            lexical, semantic = _best(c, "lexical"), _best(c, "semantic")
            return ("exact" not in methods(c), -(lexical or 0.0), -(semantic or 0.0), c["uri"])
    return [{"uri": c["uri"], "rank": n, "methods": methods(c), "entity_types": list(c.get("entity_types") or ()),
             "label": (c.get("display") or {}).get("label")}
            for n, c in enumerate(sorted(candidates, key=key), start=1)]


def requirement_runner(runner, channel_limit: int = REQUIREMENT_CHANNEL_LIMIT) -> Dict[str, Any]:
    """Set the Linker runner ``runner`` — the run's own, built for this retrieval alone — to retrieve for a whole
    requirement: each scored channel the run has keeps up to ``channel_limit`` candidates instead of the Linker's
    per-mention limits, which are sized for one mention. Returns the limits in effect (recorded with the retrieval):

    * ``hybrid`` (the run has a vector index: the benchmark's retrieval): every ranked channel (lexical and each vector
      representation) is read to the fusion's ``depth``, never below ``channel_limit`` (a lower depth is raised to it,
      so no lower bound hides behind the limit), and the fusion keeps ``channel_limit`` non-exact candidates
      (``hybrid_candidate_limit``); the non-hybrid channel limits are not used (None);
    * ``exact_lexical`` / ``exact_lexical_semantic`` (no vector index): the lexical channel, and the in-run semantic
      channel when the run has one, keep ``channel_limit`` each, whatever their configured limit — None (no limit)
      included.

    Exact matches are always kept (as the Linker keeps them); thresholds and fusion are unchanged. The output limit
    (``max_terms``, ``requirement_context``) is a separate, later bound on the terms kept."""
    retrieval, resources = runner.retrieval, runner.resources
    hybrid = getattr(resources, "hybrid", None) if getattr(resources, "vector_index", None) is not None else None
    if hybrid is not None:
        depth = max(hybrid.depth, channel_limit)
        runner.resources = dataclasses.replace(
            resources, hybrid=dataclasses.replace(hybrid, candidate_limit=channel_limit, depth=depth))
        return {"mode": "hybrid", "lexical_limit": None, "semantic_limit": None,
                "hybrid_candidate_limit": channel_limit, "hybrid_depth": depth}
    semantic = getattr(resources, "semantic_index", None) is not None
    runner.retrieval = dataclasses.replace(retrieval, lexical_limit=channel_limit,
                                           semantic_limit=channel_limit if semantic else retrieval.semantic_limit)
    return {"mode": "exact_lexical_semantic" if semantic else "exact_lexical", "lexical_limit": channel_limit,
            "semantic_limit": channel_limit if semantic else None, "hybrid_candidate_limit": None,
            "hybrid_depth": None}


def requirement_context(constraint_id: str, retrieval, order, graph, *, max_terms: int = REQUIREMENT_MAX_TERMS,
                        max_hops: int = REQUIREMENT_MAX_HOPS, max_entities: int = REQUIREMENT_MAX_ENTITIES,
                        max_facts: int = REQUIREMENT_MAX_FACTS, query: Optional[str] = None,
                        channel_limits: Optional[Mapping[str, Optional[int]]] = None) -> RequirementRetrieval:
    """The requirement's kept terms and their evidence (see the module docstring)."""
    if max_terms < 1:
        raise ValueError("max_terms must be at least 1")
    ranked = ranked_terms(retrieval, order)
    described = {str(s) for s in graph.subjects()}  # a retrieved term the run's graph does not describe is not kept
    available = [term for term in ranked if term["uri"] in described]
    kept = available[:max_terms]
    anchors = [{"uri": term["uri"], "sources": [{"source": REQUIREMENT_SOURCE, "rank": term["rank"]}]}
               for term in kept]
    sources = {anchor["uri"]: [source_key(source) for source in anchor["sources"]] for anchor in anchors}
    entities, facts, truncation = retrieve_context(graph, sources, max_hops=max_hops, max_entities=max_entities,
                                                   max_facts=max_facts)
    kinds = {entity["iri"]: entity["kind"] for entity in entities}
    classes = [term["uri"] for term in kept
               if kinds.get(term["uri"]) == "Class" or any(t in _CLASS_TYPES for t in term["entity_types"])]
    context = {"constraint_id": constraint_id, "status": "READY" if anchors else "NO_ANCHORS",
               "reason": None if anchors else "no_retrieved_terms",
               "retrieval_anchors": anchors, "anchor_mentions": [], "unresolved_mentions": [], "entities": entities,
               "facts": [{"fact_id": f"{constraint_id}.F{n}", **fact} for n, fact in enumerate(facts, start=1)],
               "truncated": bool(truncation["omitted_entities"] or truncation["omitted_facts"]),
               "truncation": truncation}
    record = {"version": REQUIREMENT_RETRIEVAL_VERSION, "query": query, "fused": bool((order or {}).get("kept")),
              "methods_run": [run["method"] for run in retrieval.candidate_set["methods_run"]],
              "limits": {"max_terms": max_terms, "max_hops": max_hops, "max_entities": max_entities,
                         "max_facts": max_facts, **({"channels": dict(channel_limits)} if channel_limits else {})},
              "retrieved": len(ranked), "kept": [{key: term[key] for key in ("uri", "rank", "methods")}
                                                 for term in kept],
              "omitted_terms": len(available) - len(kept)}
    return RequirementRetrieval(context, [term["uri"] for term in kept], classes, record)


__all__ = ["REQUIREMENT_RETRIEVAL_VERSION", "REQUIREMENT_MAX_TERMS", "REQUIREMENT_CHANNEL_LIMIT",
           "REQUIREMENT_MAX_HOPS", "REQUIREMENT_MAX_ENTITIES", "REQUIREMENT_MAX_FACTS", "REQUIREMENT_SOURCE",
           "RequirementRetrieval",
           "requirement_mention", "ranked_terms", "requirement_context"]
