"""The durable result of the Ontology Linker for one constraint, and its pure projections.

    linking_input = constraint_linking_input(constraint)          # an AtomicConstraint of the Decomposer
    extraction = extract_mentions(linking_input.scope_text, constraint_id=linking_input.constraint_id, ...)
    links = [link_mention(mention, combined_for(mention), ...) for mention in extraction.mentions]
    result = build_constraint_linking_result(linking_input, extraction, links, evidence)
    linked_entity_links(result)                                   # the active, linked EntityLinks

A ``ConstraintLinkingResult`` keeps what the linking of one constraint decided: its mentions, one
LinkDecision and one active EntityLink per mention (``linked`` or ``no_link``) and the evidence generated
or cited on the way. Not kept: retrieval indexes, embeddings, models, messages, replies, context requests
or responses, CandidateSets (``LinkDecision.candidate_uris`` keeps which candidates reached the decision,
the evidence the signals cited), model call refs (tracing), the catalog — execution artifacts and shared
resources, not the result. Nor the scope text: the mentions' spans are over the constraint's canonical
text, ``AtomicConstraint["text"]``, which the state already holds — validation takes it as an argument.

A result is the current, active snapshot of a constraint's linking — not a revision history (no decision
ledger yet). It is a plain JSON record keyed by ``constraint_id``, like every per-constraint record of the
graph state,
so the orchestrator's per-constraint machinery (views, replace-by-constraint merge) applies unchanged.
Read-only by convention: the builder returns a validated fresh record, projections return copies, nothing
here edits a record in place. The graph's ``ontology_linker`` node writes it; the Target Selector, Initial
Context and the ground phase read it. Nothing here imports LangGraph, a model or the inference layer: the
integration layer depends on
this module, never the reverse.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, NotRequired, Sequence, Tuple, TypedDict

from text2shacl.understanding.linking.contracts import (
    EntityLink,
    LinkDecision,
    OntologyMention,
    validate_entity_link,
    validate_link_decision,
    validate_mention,
)
from text2shacl.understanding.ontology_contracts import ContractViolation, Evidence, _iri, validate_evidence, validate_span

if TYPE_CHECKING:  # the builder's inputs, duck-typed at run time (no import of the Linker or the extractor)
    from text2shacl.understanding.linking.decision import LinkSelectionResult
    from text2shacl.understanding.linking.mention_extractor import MentionExtractionResult

_CONSTRAINT_ID = re.compile(r"C[1-9]\d*")
_RESULT_KEYS = ("constraint_id", "mentions", "decisions", "links", "evidence")
_OPTIONAL_KEYS = ("extraction_repairs", "retrieval_order")


class LinkingResultError(ValueError):
    """A constraint linking result that breaks its invariants. ``field`` locates the problem."""

    def __init__(self, field: str, message: str):
        super().__init__(f"{field}: {message}")
        self.field = field


class UnknownMentionError(KeyError):
    """A mention id that is not a mention of the result."""


class ConstraintLinkingResult(TypedDict):
    """One constraint's linking: ``mentions`` in span order (start, end); ``decisions`` and ``links`` one per
    mention, in the mentions' order; ``evidence`` every record generated or cited (retrieval, Ontology
    Context, later sources), once per id, by (execution, sequence). Empty lists: no mention was found.
    Optional ``extraction_repairs`` preserves original reply offsets/text and repaired exact spans, including
    repairs to subsequently excluded items. Absent when no repair occurred; also kept in the FULL trace output."""

    constraint_id: str
    mentions: List[OntologyMention]
    decisions: List[LinkDecision]
    links: List[EntityLink]
    evidence: List[Evidence]
    # Optional extraction diagnostics, persisted with the snapshot; absent for unrepaired replies.
    extraction_repairs: NotRequired[List[Dict[str, Any]]]
    # Optional (``retrieval-order/1``): per mention, the hybrid retrieval's kept candidates in their fused
    # order, as the run produced them; absent when no hybrid retrieval ran (lexical-only / in-run semantic runs).
    retrieval_order: NotRequired[List[Dict[str, Any]]]


@dataclass(frozen=True)
class ConstraintLinkingInput:
    """What mention extraction and linking read of a decomposed constraint: its id and its canonical text."""

    constraint_id: str
    scope_text: str


# The whole linking of one constraint (mention extraction, retrieval, Linker, context): its input in, its
# result out. The graph node only calls it; how it links is the runner's.
ConstraintLinkingRunner = Callable[[ConstraintLinkingInput], ConstraintLinkingResult]


def constraint_linking_input(constraint: Mapping[str, Any]) -> ConstraintLinkingInput:
    """The linking input of a Decomposer constraint (``AtomicConstraint``): ``constraint_id`` (``C<n>``) and
    ``text`` exactly as stored — the text the spans are computed over and validated against, never
    normalized, stripped or rewritten here. (``source_requirement`` is the scope of requirement-level
    mentions, ``R.M<k>``, not of constraint mentions.)"""
    constraint_id, text = constraint.get("constraint_id"), constraint.get("text")
    if not isinstance(constraint_id, str) or not _CONSTRAINT_ID.fullmatch(constraint_id):
        raise LinkingResultError("constraint.constraint_id", f"{constraint_id!r} is not a constraint id (C<n>)")
    if not isinstance(text, str) or not text:
        raise LinkingResultError("constraint.text", "must be a non-empty string")
    return ConstraintLinkingInput(constraint_id, text)


def _evidence_order(evidence_id: str) -> Tuple[str, int]:
    # ev:<execution_id>:<seq>: by execution, then sequence number.
    execution, seq = evidence_id[len("ev:"):].rsplit(":", 1)
    return execution, int(seq)


def _span_order(mention: Mapping[str, Any]) -> Tuple[int, int]:
    return mention["span"]["start"], mention["span"]["end"]


def _contract(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except ContractViolation as exc:
        raise LinkingResultError(exc.where, str(exc)) from exc


def validate_constraint_linking_result(result: Any, *, scope_text: str) -> ConstraintLinkingResult:
    """Every invariant of ``result`` against the constraint's canonical ``scope_text``:

    - exactly the record's keys, plus optional validated ``extraction_repairs`` and ``retrieval_order``; a ``C<n>``
      constraint id;
    - mentions: each valid against ``scope_text`` (``validate_mention``), constraint-scoped and owned by this
      constraint, ids unique, in span order;
    - one decision and one link per mention, in the mentions' order (``validate_link_decision``,
      ``validate_entity_link``): the same mention id in all three; the link cites its decision; same outcome
      and URI; the link active (any revision the contract allows); decision ids unique;
    - evidence: each record valid, ids unique, in (execution, sequence) order; every evidence id a decision
      cites is there — uncited records may stay (the audit trail of the run).

    Returns ``result``; raises ``LinkingResultError``."""
    if not isinstance(result, Mapping) or not set(_RESULT_KEYS) <= set(result) \
            or set(result) - set(_RESULT_KEYS) - set(_OPTIONAL_KEYS):
        keys = sorted(result) if isinstance(result, Mapping) else type(result).__name__
        raise LinkingResultError("result", f"has {keys}, not exactly {list(_RESULT_KEYS)}")
    constraint_id = result["constraint_id"]
    if not isinstance(constraint_id, str) or not _CONSTRAINT_ID.fullmatch(constraint_id):
        raise LinkingResultError("constraint_id", f"{constraint_id!r} is not a constraint id (C<n>)")
    for field in ("mentions", "decisions", "links", "evidence"):
        if not isinstance(result[field], list):
            raise LinkingResultError(field, "must be a list")
    if "extraction_repairs" in result:
        _validate_extraction_repairs(result["extraction_repairs"], scope_text)
    if "retrieval_order" in result:
        _validate_retrieval_order(result["retrieval_order"],
                                  {m.get("mention_id") for m in result["mentions"] if isinstance(m, Mapping)})
    mentions, decisions, links = result["mentions"], result["decisions"], result["links"]
    seen = set()
    for n, mention in enumerate(mentions):
        where = f"mentions[{n}]"
        _contract(validate_mention, mention, scope_text, where)
        if mention["text_scope"] != "constraint" or mention["scope_ref"] != constraint_id:
            raise LinkingResultError(where, f"{mention['mention_id']} is not a mention of {constraint_id}")
        if mention["mention_id"] in seen:
            raise LinkingResultError(where, f"{mention['mention_id']} is listed twice")
        seen.add(mention["mention_id"])
    if [_span_order(m) for m in mentions] != sorted(_span_order(m) for m in mentions):
        raise LinkingResultError("mentions", "are not in span order (start, end)")
    if len(decisions) != len(mentions) or len(links) != len(mentions):
        raise LinkingResultError("result", f"{len(mentions)} mentions need as many decisions and links, not "
                                           f"{len(decisions)} and {len(links)}")
    decision_ids = set()
    for n, (mention, decision, link) in enumerate(zip(mentions, decisions, links)):
        _contract(validate_link_decision, decision, f"decisions[{n}]")
        _contract(validate_entity_link, link, f"links[{n}]")
        mention_id = mention["mention_id"]
        if decision["mention_id"] != mention_id or link["mention_id"] != mention_id:
            raise LinkingResultError(f"decisions[{n}]", f"decision {decision['mention_id']} and link "
                                                        f"{link['mention_id']} are not for {mention_id}")
        if decision["decision_id"] in decision_ids:
            raise LinkingResultError(f"decisions[{n}]", f"{decision['decision_id']} is listed twice")
        decision_ids.add(decision["decision_id"])
        if link["decision_id"] != decision["decision_id"]:
            raise LinkingResultError(f"links[{n}].decision_id", f"{link['decision_id']} is not the decision "
                                                                f"{decision['decision_id']} of {mention_id}")
        if link["outcome"] != decision["outcome"] or link["uri"] != decision["uri"]:
            raise LinkingResultError(f"links[{n}]", f"{link['outcome']} {link['uri']} does not carry the decision's "
                                                    f"{decision['outcome']} {decision['uri']}")
        if link["status"] != "active":
            raise LinkingResultError(f"links[{n}].status", "a mention's one link is its active link")
    ids = []
    for n, record in enumerate(result["evidence"]):
        _contract(validate_evidence, record, f"evidence[{n}]")
        ids.append(record["evidence_id"])
    if len(set(ids)) != len(ids):
        raise LinkingResultError("evidence", "lists an evidence id twice")
    if ids != sorted(ids, key=_evidence_order):
        raise LinkingResultError("evidence", "is not in (execution, sequence) order")
    for n, decision in enumerate(decisions):
        missing = [evidence_id for evidence_id in decision["evidence_ids"] if evidence_id not in set(ids)]
        if missing:
            raise LinkingResultError(f"decisions[{n}].evidence_ids", f"{', '.join(missing)} not in the result's "
                                                                     f"evidence")
    return result


def _validate_extraction_repairs(repairs: Any, scope_text: str) -> None:
    """Optional diagnostics retain the model's text and offsets, plus an exact repaired span."""
    if not isinstance(repairs, list) or not repairs:
        raise LinkingResultError("extraction_repairs", "must be a non-empty list")
    for n, record in enumerate(repairs):
        where = f"extraction_repairs[{n}]"
        if not isinstance(record, Mapping) or set(record) != {"original", "repaired", "reason"}:
            raise LinkingResultError(where, "must have original, repaired, reason")
        original = record["original"]
        if not isinstance(original, Mapping) or set(original) != {"text", "start", "end"}:
            raise LinkingResultError(where, "original must have text, start, end")
        text = original["text"]
        if not isinstance(text, str) or not text.strip():
            raise LinkingResultError(where, "original text must be non-empty")
        start, end = original["start"], original["end"]
        if any(isinstance(offset, bool) or not isinstance(offset, int) for offset in (start, end)) \
                or not 0 <= start < end <= len(scope_text):
            raise LinkingResultError(where, "invalid original offsets")
        _contract(validate_span, record["repaired"], scope_text, text.strip(), where + ".repaired")
        if record["reason"] not in ("WHITESPACE", "RELOCATED"):
            raise LinkingResultError(where, "unknown repair reason")


def build_constraint_linking_result(linking_input: ConstraintLinkingInput, extraction: "MentionExtractionResult",
                                    link_results: Sequence["LinkSelectionResult"],
                                    evidence: Sequence[Mapping[str, Any]] = (),
                                    retrieval_order: Sequence[Mapping[str, Any]] = ()) -> ConstraintLinkingResult:
    """The validated result of one constraint from the components' own outputs: the mention extraction, exactly
    one LinkSelectionResult per extracted mention (in any order; none missing, none twice, none for another
    mention — an empty extraction takes none) and the evidence of the run (retrieval, context, ...; in any
    order, one record per id — the same record twice is kept once, two records under one id are refused).
    Ordered deterministically, copied (the inputs are not shared), validated against ``scope_text``."""
    mentions = sorted((copy.deepcopy(m) for m in extraction.mentions), key=_span_order)
    known = {m["mention_id"] for m in mentions}
    by_mention: Dict[str, Any] = {}
    for n, link_result in enumerate(link_results):
        mention_id = link_result.decision["mention_id"]
        if mention_id not in known:
            raise LinkingResultError(f"link_results[{n}]", f"{mention_id} is not an extracted mention of "
                                                           f"{linking_input.constraint_id}")
        if mention_id in by_mention:
            raise LinkingResultError(f"link_results[{n}]", f"{mention_id} has two link results")
        by_mention[mention_id] = link_result
    missing = [m["mention_id"] for m in mentions if m["mention_id"] not in by_mention]
    if missing:
        raise LinkingResultError("link_results", f"no link result for {', '.join(missing)}")
    records: Dict[str, Mapping[str, Any]] = {}
    for n, record in enumerate(evidence):
        evidence_id = record.get("evidence_id") if isinstance(record, Mapping) else None
        if evidence_id in records and records[evidence_id] != record:
            raise LinkingResultError(f"evidence[{n}]", f"{evidence_id} names two different records")
        records[evidence_id] = record
    for n, record in enumerate(records.values()):
        _contract(validate_evidence, record, f"evidence[{n}]")
    result: ConstraintLinkingResult = {
        "constraint_id": linking_input.constraint_id,
        "mentions": mentions,
        "decisions": [copy.deepcopy(by_mention[m["mention_id"]].decision) for m in mentions],
        "links": [copy.deepcopy(by_mention[m["mention_id"]].link) for m in mentions],
        "evidence": [copy.deepcopy(records[i]) for i in sorted(records, key=_evidence_order)]}
    if getattr(extraction, "repairs", ()):
        result["extraction_repairs"] = copy.deepcopy(list(extraction.repairs))
    if retrieval_order:
        position = {m["mention_id"]: n for n, m in enumerate(mentions)}
        result["retrieval_order"] = sorted((copy.deepcopy(dict(r)) for r in retrieval_order),
                                           key=lambda r: position.get(r.get("mention_id"), len(position)))
    return validate_constraint_linking_result(result, scope_text=linking_input.scope_text)


RETRIEVAL_ORDER_VERSION = "retrieval-order/1"
_ORDER_KEYS = ("mention_id", "version", "policy", "omitted", "kept")
_ORDER_ENTRY_KEYS = ("uri", "fused_rank", "fused_score", "exact", "channels", "vector_ranks")


def _validate_retrieval_order(order: Any, mention_ids) -> None:
    """Optional ``retrieval_order``: per mention, the Linker's hybrid retrieval as it ran —
    the kept candidates with their fused rank (exact matches first, then the RRF order), fused score, exact flag and
    per-channel ranks, the fusion policy and how many fused candidates the limit left out. Trace evidence of the
    retrieval ORDER, read by the Initial Context to reuse it exactly; never a decision, never shown to the Linker
    (its CandidateSet stays unordered)."""
    if not isinstance(order, list) or not order:
        raise LinkingResultError("retrieval_order", "must be a non-empty list")
    seen = set()
    for n, record in enumerate(order):
        where = f"retrieval_order[{n}]"
        if not isinstance(record, Mapping) or set(record) != set(_ORDER_KEYS):
            raise LinkingResultError(where, f"must have exactly {list(_ORDER_KEYS)}")
        if record["version"] != RETRIEVAL_ORDER_VERSION:
            raise LinkingResultError(where + ".version", f"{record['version']!r} is not {RETRIEVAL_ORDER_VERSION}")
        mention_id = record["mention_id"]
        if mention_id not in mention_ids:
            raise LinkingResultError(where + ".mention_id", f"{mention_id!r} is not a mention of the result")
        if mention_id in seen:
            raise LinkingResultError(where + ".mention_id", f"{mention_id} has two retrieval orders")
        seen.add(mention_id)
        if not isinstance(record["policy"], Mapping):
            raise LinkingResultError(where + ".policy", "must be a mapping")
        try:                                    # plain, finite JSON: the record must survive serialization
            json.dumps(record["policy"], allow_nan=False, sort_keys=True)
        except (TypeError, ValueError) as error:
            raise LinkingResultError(where + ".policy", f"must be plain finite JSON ({error})")
        omitted = record["omitted"]
        if isinstance(omitted, bool) or not isinstance(omitted, int) or omitted < 0:
            raise LinkingResultError(where + ".omitted", "must be an integer >= 0")
        if not isinstance(record["kept"], list):
            raise LinkingResultError(where + ".kept", "must be a list")
        uris, last_rank, exact_done = set(), 0, False
        for k, entry in enumerate(record["kept"]):
            at = f"{where}.kept[{k}]"
            if not isinstance(entry, Mapping) or set(entry) != set(_ORDER_ENTRY_KEYS):
                raise LinkingResultError(at, f"must have exactly {list(_ORDER_ENTRY_KEYS)}")
            _contract(_iri, entry["uri"], at + ".uri")
            if entry["uri"] in uris:
                raise LinkingResultError(at + ".uri", f"{entry['uri']} is listed twice")
            uris.add(entry["uri"])
            rank = entry["fused_rank"]
            if isinstance(rank, bool) or not isinstance(rank, int) or rank <= last_rank:
                raise LinkingResultError(at + ".fused_rank", "must be an integer, strictly increasing from 1")
            last_rank = rank
            score = entry["fused_score"]
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
                raise LinkingResultError(at + ".fused_score", "must be a finite number")
            if not isinstance(entry["exact"], bool):
                raise LinkingResultError(at + ".exact", "must be a boolean")
            if entry["exact"] and exact_done:
                raise LinkingResultError(at + ".exact", "exact matches come first (they are pinned)")
            exact_done = exact_done or not entry["exact"]
            for field in ("channels", "vector_ranks"):
                ranks = entry[field]
                if not isinstance(ranks, Mapping) or any(
                        not isinstance(c, str) or isinstance(r, bool) or not isinstance(r, int) or r < 1
                        for c, r in ranks.items()):
                    raise LinkingResultError(f"{at}.{field}", "must map channel names to ranks >= 1")


def retrieval_order_record(mention_id: str, fusion: Mapping[str, Any]) -> Dict[str, Any]:
    """The ``retrieval_order`` record of one mention from the hybrid retrieval's fusion record
    (``ontology_hybrid_retrieval.HybridLinkRetrieval.fusion``): plain, copied data."""
    return {"mention_id": mention_id, "version": RETRIEVAL_ORDER_VERSION,
            "policy": copy.deepcopy(dict(fusion["policy"])), "omitted": int(fusion["omitted"]),
            "kept": [{"uri": e["uri"], "fused_rank": e["fused_rank"], "fused_score": e["fused_score"],
                      "exact": e["exact"], "channels": dict(e["channels"]), "vector_ranks": dict(e["vector_ranks"])}
                     for e in fusion["kept"]]}


# --- projections (pure; copies, never the record's own objects) -----------------------------------------------

def active_entity_links(result: ConstraintLinkingResult) -> Tuple[EntityLink, ...]:
    """The active EntityLinks, ``linked`` and ``no_link`` alike, in mention order."""
    return tuple(copy.deepcopy(link) for link in result["links"] if link["status"] == "active")


def linked_entity_links(result: ConstraintLinkingResult) -> Tuple[EntityLink, ...]:
    """The active ``linked`` EntityLinks, in mention order: the terms later stages may use (not wired yet)."""
    return tuple(link for link in active_entity_links(result) if link["outcome"] == "linked")


def mention_index(result: ConstraintLinkingResult) -> Mapping[str, OntologyMention]:
    """mention id -> OntologyMention, read-only, derived on demand (never stored next to the mentions)."""
    return MappingProxyType({m["mention_id"]: copy.deepcopy(m) for m in result["mentions"]})


def link_for_mention(result: ConstraintLinkingResult, mention_id: str) -> EntityLink:
    """The active EntityLink of a mention of the result — its ``outcome`` says ``linked`` (with its URI) or
    ``no_link``; a mention that is not in the result raises ``UnknownMentionError``."""
    for link in result["links"]:
        if link["mention_id"] == mention_id and link["status"] == "active":
            return copy.deepcopy(link)
    raise UnknownMentionError(f"{mention_id!r} is not a mention of {result['constraint_id']}")


# --- requirement-level linking: R.M<k>, owned by the requirement ----------------------------------------------------
#
# A constraint that inherits its requirement's opening frame carries the requirement-level mention R.M1
# (``ontology_mention_extractor.inherited_scope_mentions``). It belongs to the requirement, not to any constraint: the
# Linker links it once per requirement, into a RequirementLinkingResult keyed by ``requirement_ref``, and the
# constraints that inherit the scope read that one active decision (``ontology_scope_links.scope_links``) — never a copy in their own
# ConstraintLinkingResult. The public ids stay ``R.M<k>`` / ``L:R.M<k>#<n>``; what disambiguates two requirements is the
# owner, ``requirement_ref``, so a run-wide index of active links is keyed by (owner, link id) (``active_links``).


_REQUIREMENT_REF = re.compile(r"R:[0-9a-f]{16}")
_REQUIREMENT_RESULT_KEYS = ("requirement_ref", "mentions", "decisions", "links", "evidence")


def requirement_ref(source_requirement: str) -> str:
    """The requirement's identity as an owner of linking decisions: ``R:`` and the first 16 hex digits of the SHA-256 of
    its exact text (``AtomicConstraint.source_requirement``, never normalized). Deterministic, the same in every run and
    on resume; never shown as a mention id."""
    if not isinstance(source_requirement, str) or not source_requirement:
        raise LinkingResultError("source_requirement", "must be a non-empty string")
    return "R:" + hashlib.sha256(source_requirement.encode("utf-8")).hexdigest()[:16]


class RequirementLinkingResult(TypedDict):
    """One requirement's linking: its requirement-level mentions (``R.M<k>``, spans over the requirement) in span order,
    one LinkDecision and one active EntityLink per mention, and the evidence they cite — the current snapshot, as a
    ConstraintLinkingResult is for a constraint. Keyed by ``requirement_ref``; the requirement text is the constraints'
    ``source_requirement`` (validation takes it as an argument)."""

    requirement_ref: str
    mentions: List[OntologyMention]
    decisions: List[LinkDecision]
    links: List[EntityLink]
    evidence: List[Evidence]


@dataclass(frozen=True)
class RequirementLinkingInput:
    """What the Linker links of one requirement: its owner id, its exact text (the scope every span is over) and its
    requirement-level mentions, each once, in span order (``ontology_scope_links.requirement_linking_inputs``)."""

    requirement_ref: str
    scope_text: str
    mentions: Tuple[OntologyMention, ...]


def _validate_records(mentions, decisions, links, where_mention) -> None:
    """One decision and one active link per mention, in the mentions' order, agreeing with each other (the per-mention
    invariants a constraint result and a requirement result share)."""
    if len(decisions) != len(mentions) or len(links) != len(mentions):
        raise LinkingResultError("result", f"{len(mentions)} mentions need as many decisions and links, not "
                                           f"{len(decisions)} and {len(links)}")
    decision_ids = set()
    for n, (mention, decision, link) in enumerate(zip(mentions, decisions, links)):
        _contract(validate_link_decision, decision, f"decisions[{n}]")
        _contract(validate_entity_link, link, f"links[{n}]")
        mention_id = mention["mention_id"]
        if decision["mention_id"] != mention_id or link["mention_id"] != mention_id:
            raise LinkingResultError(f"decisions[{n}]", f"decision {decision['mention_id']} and link "
                                                        f"{link['mention_id']} are not for {mention_id}")
        if decision["decision_id"] in decision_ids:
            raise LinkingResultError(f"decisions[{n}]", f"{decision['decision_id']} is listed twice")
        decision_ids.add(decision["decision_id"])
        if link["decision_id"] != decision["decision_id"]:
            raise LinkingResultError(f"links[{n}].decision_id", f"{link['decision_id']} is not the decision "
                                                                f"{decision['decision_id']} of {mention_id}")
        if link["outcome"] != decision["outcome"] or link["uri"] != decision["uri"]:
            raise LinkingResultError(f"links[{n}]", f"{link['outcome']} {link['uri']} does not carry the decision's "
                                                    f"{decision['outcome']} {decision['uri']}")
        if link["status"] != "active":
            raise LinkingResultError(f"links[{n}].status", "a mention's one link is its active link")


def _validate_evidence(evidence, decisions) -> None:
    ids = []
    for n, record in enumerate(evidence):
        _contract(validate_evidence, record, f"evidence[{n}]")
        ids.append(record["evidence_id"])
    if len(set(ids)) != len(ids):
        raise LinkingResultError("evidence", "lists an evidence id twice")
    if ids != sorted(ids, key=_evidence_order):
        raise LinkingResultError("evidence", "is not in (execution, sequence) order")
    held = set(ids)
    for n, decision in enumerate(decisions):
        missing = [evidence_id for evidence_id in decision["evidence_ids"] if evidence_id not in held]
        if missing:
            raise LinkingResultError(f"decisions[{n}].evidence_ids", f"{', '.join(missing)} not in the result's "
                                                                     f"evidence")


def validate_requirement_linking_result(result: Any, *, scope_text: str) -> RequirementLinkingResult:
    """Every invariant of ``result`` against the requirement's exact text ``scope_text``: exactly its keys; its
    ``requirement_ref`` that of ``scope_text`` (a record is never read against another requirement); mentions valid
    against the requirement, requirement-scoped (``R.M<k>``, scope_ref R), ids unique, in span order; one decision and
    one active link per mention, agreeing; evidence valid, unique, ordered, holding every id a decision cites. Returns
    ``result``; raises ``LinkingResultError``."""
    if not isinstance(result, Mapping) or set(result) != set(_REQUIREMENT_RESULT_KEYS):
        keys = sorted(result) if isinstance(result, Mapping) else type(result).__name__
        raise LinkingResultError("result", f"has {keys}, not exactly {list(_REQUIREMENT_RESULT_KEYS)}")
    ref = result["requirement_ref"]
    if not isinstance(ref, str) or not _REQUIREMENT_REF.fullmatch(ref):
        raise LinkingResultError("requirement_ref", f"{ref!r} is not a requirement ref (R:<16 hex>)")
    if ref != requirement_ref(scope_text):
        raise LinkingResultError("requirement_ref", f"{ref} is not the requirement this text is")
    for field in ("mentions", "decisions", "links", "evidence"):
        if not isinstance(result[field], list):
            raise LinkingResultError(field, "must be a list")
    mentions = result["mentions"]
    seen = set()
    for n, mention in enumerate(mentions):
        where = f"mentions[{n}]"
        _contract(validate_mention, mention, scope_text, where)
        if mention["text_scope"] != "requirement":
            raise LinkingResultError(where, f"{mention['mention_id']} is not a requirement-level mention")
        if mention["mention_id"] in seen:
            raise LinkingResultError(where, f"{mention['mention_id']} is listed twice")
        seen.add(mention["mention_id"])
    if [_span_order(m) for m in mentions] != sorted(_span_order(m) for m in mentions):
        raise LinkingResultError("mentions", "are not in span order (start, end)")
    _validate_records(mentions, result["decisions"], result["links"], "mentions")
    _validate_evidence(result["evidence"], result["decisions"])
    return result


def build_requirement_linking_result(linking_input: RequirementLinkingInput,
                                     link_results: Sequence["LinkSelectionResult"],
                                     evidence: Sequence[Mapping[str, Any]] = ()) -> RequirementLinkingResult:
    """The validated record of one requirement: exactly one LinkSelectionResult per input mention (none missing, none
    twice, none for another mention) and the evidence of the run (one record per id). Copied, ordered, validated."""
    known = {m["mention_id"] for m in linking_input.mentions}
    by_mention: Dict[str, Any] = {}
    for n, link_result in enumerate(link_results):
        mention_id = link_result.decision["mention_id"]
        if mention_id not in known:
            raise LinkingResultError(f"link_results[{n}]", f"{mention_id} is not a mention of the requirement")
        if mention_id in by_mention:
            raise LinkingResultError(f"link_results[{n}]", f"{mention_id} has two link results")
        by_mention[mention_id] = link_result
    missing = sorted(known - set(by_mention))
    if missing:
        raise LinkingResultError("link_results", f"no link result for {', '.join(missing)}")
    records: Dict[str, Mapping[str, Any]] = {}
    for n, record in enumerate(evidence):
        evidence_id = record.get("evidence_id") if isinstance(record, Mapping) else None
        if evidence_id in records and records[evidence_id] != record:
            raise LinkingResultError(f"evidence[{n}]", f"{evidence_id} names two different records")
        records[evidence_id] = record
    for n, record in enumerate(records.values()):
        _contract(validate_evidence, record, f"evidence[{n}]")
    mentions = sorted((copy.deepcopy(m) for m in linking_input.mentions), key=_span_order)
    result: RequirementLinkingResult = {
        "requirement_ref": linking_input.requirement_ref, "mentions": mentions,
        "decisions": [copy.deepcopy(by_mention[m["mention_id"]].decision) for m in mentions],
        "links": [copy.deepcopy(by_mention[m["mention_id"]].link) for m in mentions],
        "evidence": [copy.deepcopy(records[i]) for i in sorted(records, key=_evidence_order)]}
    return validate_requirement_linking_result(result, scope_text=linking_input.scope_text)


def supersede_requirement_link(result: RequirementLinkingResult, selection: "LinkSelectionResult", *, scope_text: str,
                               evidence: Sequence[Mapping[str, Any]] = ()) -> RequirementLinkingResult:
    """The requirement's record with one mention's active link replaced by ``selection`` — the Linker's next revision of
    it: the same mention, revision = active revision + 1, superseding the active link. The one place a requirement-level
    decision changes; the record stays one record (no copy for any constraint), so every constraint that inherits the
    scope reads the new decision. A revision of another base (stale) or of an unknown mention is refused. Pure."""
    validate_requirement_linking_result(result, scope_text=scope_text)
    decision, link = selection.decision, selection.link
    mention_id = link["mention_id"]
    index = next((n for n, m in enumerate(result["mentions"]) if m["mention_id"] == mention_id), None)
    if index is None:
        raise LinkingResultError("selection", f"{mention_id} is not a mention of the requirement")
    active = result["links"][index]
    if link["revision"] != active["revision"] + 1 or link["supersedes"] != active["link_id"]:
        raise LinkingResultError("selection", f"{link['link_id']} does not supersede the active {active['link_id']}")
    revised = copy.deepcopy(result)
    revised["links"][index], revised["decisions"][index] = copy.deepcopy(link), copy.deepcopy(decision)
    held = {e["evidence_id"]: e for e in revised["evidence"]}
    for n, record in enumerate(evidence):
        if held.get(record["evidence_id"], record) != record:
            raise LinkingResultError(f"evidence[{n}]", f"{record['evidence_id']} names two different records")
        held[record["evidence_id"]] = copy.deepcopy(record)
    revised["evidence"] = [held[i] for i in sorted(held, key=_evidence_order)]
    return validate_requirement_linking_result(revised, scope_text=scope_text)


def active_links(constraint_results: Sequence[ConstraintLinkingResult],
                 requirement_results: Sequence[RequirementLinkingResult] = ()) -> Mapping[Tuple[str, str], EntityLink]:
    """Every active link of the run (each record is its owner's active snapshot), keyed by (owner, link id): the owner is the constraint id of a constraint record and
    the ``requirement_ref`` of a requirement record — so ``L:R.M1#1`` of two requirements are two entries. Two records of
    one owner, or one key twice, is a ``LinkingResultError``: never one silently kept over the other. Read-only copies."""
    index: Dict[Tuple[str, str], EntityLink] = {}
    owners = set()
    for field, records in (("constraint_id", constraint_results or ()), ("requirement_ref", requirement_results or ())):
        for record in records:
            owner = record[field]
            if owner in owners:
                raise LinkingResultError(field, f"{owner} has two linking records")
            owners.add(owner)
            for link in record["links"]:
                key = (owner, link["link_id"])
                if key in index:
                    raise LinkingResultError("links", f"{key} is listed twice")
                index[key] = copy.deepcopy(link)  # a record is its owner's active snapshot
    return MappingProxyType(index)
