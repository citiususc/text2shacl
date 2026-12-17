"""Entity-linking contracts: mentions, links, targets.

Decomposer -> Ontology Linker -> Ontology Target Selector -> Grounder -> ...:
the Ontology Linker (``ontology_linker``) is the only component that selects
URIs; the Target Selector chooses the target among linked or configured terms;
the Grounder interprets the constraint's logic over them. A domain URI becomes
usable in the IR only once the Linker accepted it (or the run configured it).

This module imports neither the multi-agent package nor LangGraph (importing
``text2shacl.workflows`` would build the whole system).

* ``OntologyMention``: a real occurrence of text, always with a valid span, in
  the constraint (``C<n>.M<k>``) or the whole requirement (``R.M<k>``). A
  configured target or property is not a mention: it is a ``ConfiguredTerm``.
* ``RetrievalSignal`` / ``LinkCandidate`` / ``CandidateSet``: how candidates
  were found. A signal (semantic similarity included) may support a Linker
  decision; it is never ontological truth and never makes a URI usable.
* ``LinkDecision`` / ``TargetDecision``: decisions, which cite evidence by id
  (``ontology_model.Evidence``) — evidence is a fact, a decision an act.
* ``EntityLink``: mention -> URI, created and revised only by the Linker.
* ``TargetSelection``: the target, always one of the linked or configured terms;
  ontology evidence may support the choice among them, never introduce a URI.
* ``LinkRevisionRequest``: what the Grounder may ask the Linker to decide again.
"""

from __future__ import annotations

import re
from typing import Any, List, Literal, Mapping, NotRequired, Optional, TypedDict, Union, get_args

from text2shacl.understanding.ontology_contracts import (
    ContractViolation,
    EntityType,
    Span,
    _choice,
    _count,
    _iri,
    _keys,
    _optional_text,
    _text,
    _unique_list,
    validate_entity_types,
    validate_evidence_id,
    validate_span,
)

_CONSTRAINT_ID = re.compile(r"C[1-9]\d*")
_CONSTRAINT_MENTION = re.compile(r"(C[1-9]\d*)\.M[1-9]\d*")
_REQUIREMENT_MENTION = re.compile(r"R\.M[1-9]\d*")
REQUIREMENT_SCOPE_REF = "R"


def is_mention_id(value: Any) -> bool:
    return isinstance(value, str) and (_CONSTRAINT_MENTION.fullmatch(value) is not None
                                       or _REQUIREMENT_MENTION.fullmatch(value) is not None)


def _constraint_id(value: Any, where: str) -> str:
    if not isinstance(value, str) or not _CONSTRAINT_ID.fullmatch(value):
        raise ContractViolation(where, f"{value!r} is not a constraint id (C<n>)")
    return value


def _mention_id(value: Any, where: str) -> str:
    if not is_mention_id(value):
        raise ContractViolation(where, f"{value!r} is not a mention id (C<n>.M<k> or R.M<k>)")
    return value


def _evidence_ids(value: Any, where: str) -> List[str]:
    for n, item in enumerate(_unique_list(value, where)):
        validate_evidence_id(item, f"{where}[{n}]")
    return value


# --- OntologyMention -----------------------------------------------------------------------------------

MentionKind = Literal["CLASS", "PROPERTY", "INDIVIDUAL", "UNKNOWN"]
MENTION_KINDS = get_args(MentionKind)
TextScope = Literal["constraint", "requirement"]
TEXT_SCOPES = get_args(TextScope)


class OntologyMention(TypedDict):
    """A real occurrence of text that may name an ontology term.

    ``text_scope`` constraint: ``mention_id`` ``C<n>.M<k>``, ``scope_ref`` ``C<n>``, the span over the
    constraint's text. ``text_scope`` requirement: ``R.M<k>``, ``scope_ref`` ``R``, the span over the whole
    requirement (``AtomicConstraint.source_requirement``) — how a global focus survives decomposition. Its one
    producer is ``ontology_mention_extractor.inherited_scope_mentions`` (``R.M1``, the noun phrase of the requirement's
    opening frame, for the constraints that inherit it). It is linked once per requirement, into the requirement's own
    record (``ontology_linking_result.RequirementLinkingResult``, keyed by ``requirement_ref``; read through
    ``ontology_scope_links.scope_links``); the per-constraint records (linking result, context seed, grounding input)
    hold constraint mentions only.
    The span always exists and ``scope_text[start:end] == text`` exactly."""

    mention_id: str
    text: str
    expected_kind: MentionKind
    text_scope: TextScope
    scope_ref: str
    span: Span


def validate_mention(value: Any, scope_text: str, where: str = "mention") -> OntologyMention:
    """``value`` against its scope's text (the constraint's text, or the requirement for ``R.M<k>``)."""
    _keys(value, where, ("mention_id", "text", "expected_kind", "text_scope", "scope_ref", "span"))
    _choice(value["expected_kind"], MENTION_KINDS, f"{where}.expected_kind")
    scope = _choice(value["text_scope"], TEXT_SCOPES, f"{where}.text_scope")
    mention_id = value["mention_id"]
    if scope == "constraint":
        match = _CONSTRAINT_MENTION.fullmatch(mention_id) if isinstance(mention_id, str) else None
        if match is None:
            raise ContractViolation(f"{where}.mention_id", f"{mention_id!r} is not a constraint mention id "
                                                           f"(C<n>.M<k>)")
        if value["scope_ref"] != match.group(1):
            raise ContractViolation(f"{where}.scope_ref", f"{value['scope_ref']!r} is not {match.group(1)}, "
                                                          f"the constraint of {mention_id}")
    else:
        if not isinstance(mention_id, str) or not _REQUIREMENT_MENTION.fullmatch(mention_id):
            raise ContractViolation(f"{where}.mention_id", f"{mention_id!r} is not a requirement mention id "
                                                           f"(R.M<k>)")
        if value["scope_ref"] != REQUIREMENT_SCOPE_REF:
            raise ContractViolation(f"{where}.scope_ref", "a requirement mention's scope_ref is 'R'")
    if not isinstance(value["text"], str) or not value["text"]:
        raise ContractViolation(f"{where}.text", "must be a non-empty string")
    validate_span(value["span"], scope_text, value["text"], f"{where}.span")
    return value


# --- ConfiguredTerm ------------------------------------------------------------------------------------

ConfiguredRole = Literal["target", "property"]
CONFIGURED_ROLES = get_args(ConfiguredRole)


class TermScope(TypedDict, total=False):
    """``{"type": "requirement"}`` or ``{"type": "constraint", "constraint_id": "C<n>"}``."""

    type: Literal["requirement", "constraint"]
    constraint_id: str


class ConfiguredTerm(TypedDict):
    """A term the run configuration fixes (its target, its property): not a mention — it need not appear
    in the text — and accepted without linking. ``evidence_id``: its ``configuration`` evidence."""

    role: ConfiguredRole
    uri: str
    scope: TermScope
    config_path: str
    evidence_id: str


def validate_configured_term(value: Any, where: str = "configured_term") -> ConfiguredTerm:
    _keys(value, where, ("role", "uri", "scope", "config_path", "evidence_id"))
    _choice(value["role"], CONFIGURED_ROLES, f"{where}.role")
    _iri(value["uri"], f"{where}.uri")
    scope = value["scope"]
    if not isinstance(scope, Mapping):
        raise ContractViolation(f"{where}.scope", "must be a mapping")
    kind = _choice(scope.get("type"), ("requirement", "constraint"), f"{where}.scope.type")
    if kind == "constraint":
        _keys(scope, f"{where}.scope", ("type", "constraint_id"))
        _constraint_id(scope["constraint_id"], f"{where}.scope.constraint_id")
    else:
        _keys(scope, f"{where}.scope", ("type",))
    _text(value["config_path"], f"{where}.config_path")
    validate_evidence_id(value["evidence_id"], f"{where}.evidence_id")
    return value


# --- candidates ----------------------------------------------------------------------------------------

RetrievalMethod = Literal["exact", "lexical", "semantic", "structural", "configured", "context_operation"]
RETRIEVAL_METHODS = get_args(RetrievalMethod)


class RetrievalSignal(TypedDict):
    """One method found the candidate. ``score`` is comparable only within its method (None: the method
    gives none). A signal may support a LinkDecision — semantic similarity included — but it is not
    ontological truth and never makes a URI usable by itself: only an EntityLink does."""

    method: RetrievalMethod
    score: Optional[float]
    matched_text: Optional[str]
    matched_source: Optional[Literal["annotation", "derived_name"]]
    evidence_id: Optional[str]
    method_version: str


class CandidateDisplay(TypedDict):
    qname: Optional[str]
    # An asserted label, or None (never invented).
    label: Optional[str]


class LinkCandidate(TypedDict):
    """A URI one or more methods retrieved for a mention: not a link. Identity: (mention_id, uri)."""

    mention_id: str
    uri: str
    entity_types: List[EntityType]
    display: CandidateDisplay
    retrieval_evidence: List[RetrievalSignal]


class MethodRun(TypedDict, total=False):
    """A retrieval method that ran for the mention; a method absent from ``methods_run`` did not run."""

    method: RetrievalMethod
    truncated: bool
    # How many results the truncation left out, when known.
    omitted: Optional[int]


class CandidateSet(TypedDict):
    """Every candidate of one mention, and which methods ran: a method that ran and found nothing is in
    ``methods_run`` with no candidate signal; a method that did not run is not listed. The order of
    ``candidates`` carries no preference."""

    mention_id: str
    methods_run: List[MethodRun]
    candidates: List[LinkCandidate]


def validate_retrieval_signal(value: Any, where: str = "retrieval_signal") -> RetrievalSignal:
    _keys(value, where, ("method", "score", "matched_text", "matched_source", "evidence_id", "method_version"))
    _choice(value["method"], RETRIEVAL_METHODS, f"{where}.method")
    score = value["score"]
    if score is not None and (isinstance(score, bool) or not isinstance(score, (int, float))):
        raise ContractViolation(f"{where}.score", "must be a number or null")
    _optional_text(value["matched_text"], f"{where}.matched_text")
    if value["matched_source"] is not None:
        _choice(value["matched_source"], ("annotation", "derived_name"), f"{where}.matched_source")
    if value["evidence_id"] is not None:
        validate_evidence_id(value["evidence_id"], f"{where}.evidence_id")
    _text(value["method_version"], f"{where}.method_version")
    return value


def validate_link_candidate(value: Any, where: str = "candidate") -> LinkCandidate:
    _keys(value, where, ("mention_id", "uri", "entity_types", "display", "retrieval_evidence"))
    _mention_id(value["mention_id"], f"{where}.mention_id")
    _iri(value["uri"], f"{where}.uri")
    validate_entity_types(value["entity_types"], f"{where}.entity_types")
    display = _keys(value["display"], f"{where}.display", ("qname", "label"))
    _optional_text(display["qname"], f"{where}.display.qname")
    _optional_text(display["label"], f"{where}.display.label")
    signals = _unique_list(value["retrieval_evidence"], f"{where}.retrieval_evidence")
    if not signals:
        raise ContractViolation(f"{where}.retrieval_evidence", "a candidate was found by at least one method")
    for n, signal in enumerate(signals):
        validate_retrieval_signal(signal, f"{where}.retrieval_evidence[{n}]")
    return value


def validate_candidate_set(value: Any, where: str = "candidate_set") -> CandidateSet:
    _keys(value, where, ("mention_id", "methods_run", "candidates"))
    mention_id = _mention_id(value["mention_id"], f"{where}.mention_id")
    ran = []
    for n, run in enumerate(_unique_list(value["methods_run"], f"{where}.methods_run")):
        _keys(run, f"{where}.methods_run[{n}]", ("method", "truncated"), ("omitted", "limit", "rescued"))
        ran.append(_choice(run["method"], RETRIEVAL_METHODS, f"{where}.methods_run[{n}].method"))
        if not isinstance(run["truncated"], bool):
            raise ContractViolation(f"{where}.methods_run[{n}].truncated", "must be true or false")
        if run.get("omitted") is not None:
            _count(run["omitted"], f"{where}.methods_run[{n}].omitted")
        if run.get("limit") is not None:
            _count(run["limit"], f"{where}.methods_run[{n}].limit")
        if run.get("rescued") is not None:  # kept beyond the limit by the head-noun rescue
            _count(run["rescued"], f"{where}.methods_run[{n}].rescued")
    if len(set(ran)) != len(ran):
        raise ContractViolation(f"{where}.methods_run", "lists a method twice")
    uris = set()
    for n, candidate in enumerate(_unique_list(value["candidates"], f"{where}.candidates")):
        validate_link_candidate(candidate, f"{where}.candidates[{n}]")
        if candidate["mention_id"] != mention_id:
            raise ContractViolation(f"{where}.candidates[{n}]", f"is for {candidate['mention_id']}, not {mention_id}")
        if candidate["uri"] in uris:
            raise ContractViolation(f"{where}.candidates[{n}]", f"{candidate['uri']} is listed twice")
        uris.add(candidate["uri"])
        unrun = sorted({s["method"] for s in candidate["retrieval_evidence"]} - set(ran))
        if unrun:
            raise ContractViolation(f"{where}.candidates[{n}]", f"found by method(s) that did not run: "
                                                                 f"{', '.join(unrun)}")
    return value


# --- decisions -----------------------------------------------------------------------------------------

# deterministic_no_candidates: decided without a model because there is nothing to choose from — the Linker's
# no_link for a mention without candidates, the Target Selector's no target for a constraint without a linked
# class term. configuration: the run configuration fixes it (a configured term), no model. human_selection: a person
# chose among the Target Selector's own candidates. automatic_best_effort: the Linker or the Selector settled for a real
# term without enough certainty, always with a SemanticAssumption. human_clarification: a person or the request named the
# term, and the Linker admitted it: a person informs, the Linker links. deterministic_inherited_scope: the Target
# Selector's code chose the one linked class of the scope the constraint inherits (its R.M1, the Linker's link), the
# text naming no other focus — a target decision only, never a link's.
HUMAN_SELECTION = "human_selection"
INHERITED_SCOPE_DECISION = "deterministic_inherited_scope"
DecisionMethod = Literal["deterministic_no_candidates", "model_selection", "configuration",
                         "linker_revision", "human_selection", "automatic_best_effort", "human_clarification",
                         "deterministic_inherited_scope"]
DECISION_METHODS = get_args(DecisionMethod)
DecisionStatus = Literal["accepted", "rejected"]
DECISION_STATUSES = get_args(DecisionStatus)


class DecidedBy(TypedDict):
    # The runtime component (Agent.name); set by the system, never by a model.
    component: str
    method: DecisionMethod
    model_call_ref: Optional[str]


class PolicyCheck(TypedDict):
    rule_id: str
    passed: bool


class _DecisionBase(TypedDict):
    """A decision is an act: who decided, on which evidence (by id), which rules code checked. Its
    ``rationale`` is a model's text and never authoritative."""

    decision_id: str
    decided_by: DecidedBy
    evidence_ids: List[str]
    policy_checks: List[PolicyCheck]
    rationale: Optional[str]
    status: DecisionStatus


NoLinkReason = Literal["not_an_ontology_term", "no_suitable_candidate"]
NO_LINK_REASONS = get_args(NoLinkReason)
LinkOutcome = Literal["linked", "no_link"]
LINK_OUTCOMES = get_args(LinkOutcome)


class LinkDecision(_DecisionBase):
    """The Linker's decision for one mention: a URI among its candidates, or no link (a decision, not a
    pending ambiguity)."""

    decision_type: Literal["link"]
    mention_id: str
    outcome: LinkOutcome
    uri: Optional[str]
    candidate_uris: List[str]
    no_link_reason: Optional[NoLinkReason]
    # How the candidates the decision chose among were retrieved — per method, whether its list was complete,
    # how many it supplied and its bound (provenance of the evidence, never the discarded candidates; no authority).
    candidate_search: NotRequired[List["CandidateSearch"]]


class CandidateSearch(TypedDict):
    method: str
    complete: bool
    returned: int
    limit: Optional[int]


# TargetKind as ``state.TARGET_KINDS`` (kept equal by a test; this module cannot import state.py).
TargetKind = Literal["CLASS", "NODE", "SUBJECTS_OF", "OBJECTS_OF"]
TARGET_KINDS = get_args(TargetKind)


class TargetDecision(_DecisionBase):
    """The Target Selector's decision: one of the accepted terms (from links or the configuration), or none."""

    decision_type: Literal["target"]
    constraint_id: str
    target_uri: Optional[str]
    target_kind: Optional[TargetKind]
    from_link_ids: List[str]
    from_configured: bool


Decision = Union[LinkDecision, TargetDecision]
_DECISION_COMMON = ("decision_id", "decided_by", "evidence_ids", "policy_checks", "rationale", "status",
                    "decision_type")


def validate_candidate_search(value: Any, where: str = "candidate_search") -> List[CandidateSearch]:
    """One entry per retrieval method run, ``{method, complete, returned, limit}``; an incomplete list names
    its bound, and a method appears once."""
    seen = []
    for n, entry in enumerate(_unique_list(value, where)):
        _keys(entry, f"{where}[{n}]", ("method", "complete", "returned", "limit"))
        seen.append(_choice(entry["method"], RETRIEVAL_METHODS, f"{where}[{n}].method"))
        if not isinstance(entry["complete"], bool):
            raise ContractViolation(f"{where}[{n}].complete", "must be true or false")
        _count(entry["returned"], f"{where}[{n}].returned")
        if entry["limit"] is not None:
            _count(entry["limit"], f"{where}[{n}].limit")
        if not entry["complete"] and entry["limit"] is None:
            raise ContractViolation(f"{where}[{n}].limit", "an incomplete search names its bound")
    if len(set(seen)) != len(seen):
        raise ContractViolation(where, "lists a method twice")
    return value


def _validate_decision_base(value: Any, where: str, decision_type: str, payload, optional=()) -> None:
    _keys(value, where, (*_DECISION_COMMON, *payload), optional)
    if value["decision_type"] != decision_type:
        raise ContractViolation(f"{where}.decision_type", f"must be {decision_type!r}")
    _text(value["decision_id"], f"{where}.decision_id")
    decided = _keys(value["decided_by"], f"{where}.decided_by", ("component", "method", "model_call_ref"))
    _text(decided["component"], f"{where}.decided_by.component")
    _choice(decided["method"], DECISION_METHODS, f"{where}.decided_by.method")
    _optional_text(decided["model_call_ref"], f"{where}.decided_by.model_call_ref")
    _evidence_ids(value["evidence_ids"], f"{where}.evidence_ids")
    for n, check in enumerate(_unique_list(value["policy_checks"], f"{where}.policy_checks")):
        _keys(check, f"{where}.policy_checks[{n}]", ("rule_id", "passed"))
        _text(check["rule_id"], f"{where}.policy_checks[{n}].rule_id")
        if not isinstance(check["passed"], bool):
            raise ContractViolation(f"{where}.policy_checks[{n}].passed", "must be true or false")
    _optional_text(value["rationale"], f"{where}.rationale")
    _choice(value["status"], DECISION_STATUSES, f"{where}.status")


def validate_link_decision(value: Any, where: str = "link_decision") -> LinkDecision:
    _validate_decision_base(value, where, "link",
                            ("mention_id", "outcome", "uri", "candidate_uris", "no_link_reason"), ("candidate_search",))
    if "candidate_search" in value:
        validate_candidate_search(value["candidate_search"], f"{where}.candidate_search")
    if value["decided_by"]["method"] in (HUMAN_SELECTION, INHERITED_SCOPE_DECISION):
        raise ContractViolation(f"{where}.decided_by.method", "a link is the Linker's: a person selects no link, and "
                                                              "the inherited-scope rule decides targets only")
    _mention_id(value["mention_id"], f"{where}.mention_id")
    for n, uri in enumerate(_unique_list(value["candidate_uris"], f"{where}.candidate_uris")):
        _iri(uri, f"{where}.candidate_uris[{n}]")
    outcome = _choice(value["outcome"], LINK_OUTCOMES, f"{where}.outcome")
    if outcome == "linked":
        _iri(value["uri"], f"{where}.uri")
        if value["uri"] not in value["candidate_uris"]:
            raise ContractViolation(f"{where}.uri", "a linked URI is one of the candidates considered")
        if value["no_link_reason"] is not None:
            raise ContractViolation(f"{where}.no_link_reason", "a linked decision has no no_link_reason")
    else:
        if value["uri"] is not None:
            raise ContractViolation(f"{where}.uri", "a no_link decision has no URI")
        _choice(value["no_link_reason"], NO_LINK_REASONS, f"{where}.no_link_reason")
    return value


def validate_target_decision(value: Any, where: str = "target_decision") -> TargetDecision:
    _validate_decision_base(value, where, "target", ("constraint_id", "target_uri", "target_kind",
                                                      "from_link_ids", "from_configured"))
    _constraint_id(value["constraint_id"], f"{where}.constraint_id")
    links = _unique_list(value["from_link_ids"], f"{where}.from_link_ids")
    for n, link_id in enumerate(links):
        parse_link_id(link_id, f"{where}.from_link_ids[{n}]")
    if not isinstance(value["from_configured"], bool):
        raise ContractViolation(f"{where}.from_configured", "must be true or false")
    if value["decided_by"]["method"] == HUMAN_SELECTION and (value["target_uri"] is None or not links
                                                             or value["decided_by"]["model_call_ref"] is not None):
        raise ContractViolation(f"{where}.decided_by.method", "a person selects an accepted link, with no model call")
    if value["target_uri"] is None:
        if value["target_kind"] is not None or links or value["from_configured"]:
            raise ContractViolation(where, "a decision without a target has no kind and no source")
        return value
    _iri(value["target_uri"], f"{where}.target_uri")
    _choice(value["target_kind"], TARGET_KINDS, f"{where}.target_kind")
    if bool(links) == value["from_configured"] and value["decided_by"]["method"] not in ("automatic_best_effort", "human_clarification"):
        raise ContractViolation(where, "a target comes from linked terms or from the configuration, exactly one")
    return value


# --- EntityLink ----------------------------------------------------------------------------------------

_LINK_ID = re.compile(r"L:(.+)#([1-9]\d*)")
LinkStatus = Literal["active", "superseded"]
LINK_STATUSES = get_args(LinkStatus)


def link_id(mention_id: str, revision: int) -> str:
    """``L:<mention_id>#<revision>``."""
    _mention_id(mention_id, "mention_id")
    _count(revision, "revision", 1)
    return f"L:{mention_id}#{revision}"


def parse_link_id(value: Any, where: str = "link_id"):
    """(mention_id, revision) of a link id, or ContractViolation."""
    match = _LINK_ID.fullmatch(value) if isinstance(value, str) else None
    if match is None or not is_mention_id(match.group(1)):
        raise ContractViolation(where, f"{value!r} is not a link id (L:<mention_id>#<revision>)")
    return match.group(1), int(match.group(2))


class EntityLink(TypedDict):
    """Mention -> ontology entity, the one contract that makes a domain URI usable. Created and revised
    only by the Ontology Linker (a new revision supersedes the previous one; at most one active revision
    per mention is a policy of the future link store). ``no_link`` is a decision, not a pending state."""

    link_id: str
    mention_id: str
    revision: int
    outcome: LinkOutcome
    uri: Optional[str]
    entity_types: List[EntityType]
    decision_id: str
    status: LinkStatus
    supersedes: Optional[str]


def validate_entity_link(value: Any, where: str = "entity_link") -> EntityLink:
    _keys(value, where, ("link_id", "mention_id", "revision", "outcome", "uri", "entity_types", "decision_id",
                         "status", "supersedes"))
    mention_id = _mention_id(value["mention_id"], f"{where}.mention_id")
    revision = _count(value["revision"], f"{where}.revision", 1)
    if value["link_id"] != f"L:{mention_id}#{revision}":
        raise ContractViolation(f"{where}.link_id", f"must be L:{mention_id}#{revision}")
    outcome = _choice(value["outcome"], LINK_OUTCOMES, f"{where}.outcome")
    if outcome == "linked":
        _iri(value["uri"], f"{where}.uri")
        validate_entity_types(value["entity_types"], f"{where}.entity_types")
    else:
        if value["uri"] is not None:
            raise ContractViolation(f"{where}.uri", "a no_link has no URI")
        if value["entity_types"] != []:
            raise ContractViolation(f"{where}.entity_types", "a no_link has no entity types")
    _text(value["decision_id"], f"{where}.decision_id")
    _choice(value["status"], LINK_STATUSES, f"{where}.status")
    if value["supersedes"] is not None:
        previous_mention, previous_revision = parse_link_id(value["supersedes"], f"{where}.supersedes")
        if previous_mention != mention_id or previous_revision >= revision:
            raise ContractViolation(f"{where}.supersedes", "supersedes an earlier revision of the same mention")
    return value


# --- TargetSelection -----------------------------------------------------------------------------------

class SelectedTarget(TypedDict):
    kind: TargetKind
    uri: str


class TargetSelection(TypedDict):
    """The constraint's target: one of its accepted terms — an active link's URI (``source`` link, the
    link ids cited) or a configured term (``source`` configured, its evidence id) — or none, with a
    reason. There is no ``ontology_evidence`` source: evidence may support the choice among accepted
    terms (in the TargetDecision), never introduce a URI."""

    constraint_id: str
    target: Optional[SelectedTarget]
    source: Optional[Literal["link", "configured"]]
    link_ids: List[str]
    configured_term: Optional[str]
    decision_id: str
    none_reason: Optional[str]


def validate_target_selection(value: Any, links: Optional[Mapping[str, EntityLink]] = None,
                              configured: Optional[Mapping[str, ConfiguredTerm]] = None,
                              where: str = "target_selection") -> TargetSelection:
    """Local invariants; with ``links`` (link id -> EntityLink) and ``configured`` (evidence id ->
    ConfiguredTerm), also that the target is the URI of what it cites."""
    _keys(value, where, ("constraint_id", "target", "source", "link_ids", "configured_term", "decision_id",
                         "none_reason"))
    _constraint_id(value["constraint_id"], f"{where}.constraint_id")
    _text(value["decision_id"], f"{where}.decision_id")
    link_ids = _unique_list(value["link_ids"], f"{where}.link_ids")
    for n, item in enumerate(link_ids):
        parse_link_id(item, f"{where}.link_ids[{n}]")
    target = value["target"]
    if target is None:
        if value["source"] is not None or link_ids or value["configured_term"] is not None:
            raise ContractViolation(where, "no target: no source, no link ids, no configured term")
        _text(value["none_reason"], f"{where}.none_reason")
        return value
    _keys(target, f"{where}.target", ("kind", "uri"))
    _choice(target["kind"], TARGET_KINDS, f"{where}.target.kind")
    _iri(target["uri"], f"{where}.target.uri")
    if value["none_reason"] is not None:
        raise ContractViolation(f"{where}.none_reason", "a selected target has no none_reason")
    source = _choice(value["source"], ("link", "configured", "automatic_best_effort", "explicit"), f"{where}.source")
    if source == "link":
        if not link_ids or value["configured_term"] is not None:
            raise ContractViolation(where, "source link cites its link ids and no configured term")
        if links is not None:
            for n, item in enumerate(link_ids):
                link = links.get(item)
                if link is None or link["status"] != "active" or link["outcome"] != "linked" \
                        or link["uri"] != target["uri"]:
                    raise ContractViolation(f"{where}.link_ids[{n}]", f"{item} is not an active link to "
                                                                      f"{target['uri']}")
    elif source in ("automatic_best_effort", "explicit"):
        if link_ids or value["configured_term"] is not None:
            raise ContractViolation(where, "an owner-completed target cites its decision, no link or configuration")
    else:
        if link_ids:
            raise ContractViolation(f"{where}.link_ids", "source configured cites no link")
        validate_evidence_id(value["configured_term"], f"{where}.configured_term")
        if configured is not None:
            term = configured.get(value["configured_term"])
            if term is None or term["role"] != "target" or term["uri"] != target["uri"]:
                raise ContractViolation(f"{where}.configured_term", f"is not the configured target "
                                                                    f"{target['uri']}")
    return value


# --- LinkRevisionRequest -------------------------------------------------------------------------------

RevisionKind = Literal["incorrect_link", "missing_entity"]
REVISION_KINDS = get_args(RevisionKind)
NeededRole = Literal["class", "property", "individual", "value"]
NEEDED_ROLES = get_args(NeededRole)


class _LinkRevisionAdditions(TypedDict, total=False):
    phrase: Optional[str]
    nominated: List[str]
    base_revision: Optional[int]


class LinkRevisionRequest(_LinkRevisionAdditions):
    """What only the Grounder may ask the Linker in this version: a link it finds wrong, or an entity it needs.

    Without ``mention_id``, a written ``phrase`` identifies a real occurrence in the constraint. Auxiliary
    terms absent from the text have no revision execution in this version. ``requested_by`` and
    ``constraint_id`` are set by the runtime; ``detail`` and ``nominated`` are data, never authority.
    The optional additions preserve the original request shape for existing callers."""

    revision_request_id: str
    requested_by: str
    constraint_id: str
    kind: RevisionKind
    link_id: Optional[str]
    mention_id: Optional[str]
    needed_role: Optional[NeededRole]
    evidence_ids: List[str]
    detail: Optional[str]


def revision_request_id(constraint_id: str, start: int, end: int) -> str:
    """The occurrence's stable request identity, including after a resume."""
    return f"RR:{constraint_id}:{start}-{end}"


def validate_link_revision_request(value: Any, where: str = "link_revision_request") -> LinkRevisionRequest:
    _keys(value, where, ("revision_request_id", "requested_by", "constraint_id", "kind", "link_id",
                         "mention_id", "needed_role", "evidence_ids", "detail"),
          ("phrase", "nominated", "base_revision"))
    if not isinstance(value["revision_request_id"], str) or not value["revision_request_id"].startswith("RR:"):
        raise ContractViolation(f"{where}.revision_request_id", "must start with 'RR:'")
    _text(value["requested_by"], f"{where}.requested_by")
    _constraint_id(value["constraint_id"], f"{where}.constraint_id")
    kind = _choice(value["kind"], REVISION_KINDS, f"{where}.kind")
    if kind == "incorrect_link":
        parse_link_id(value["link_id"], f"{where}.link_id")
    elif value["link_id"] is not None:
        raise ContractViolation(f"{where}.link_id", "a missing_entity request questions no link")
    if value["mention_id"] is not None:
        _mention_id(value["mention_id"], f"{where}.mention_id")
    if value["needed_role"] is not None:
        _choice(value["needed_role"], NEEDED_ROLES, f"{where}.needed_role")
    _evidence_ids(value["evidence_ids"], f"{where}.evidence_ids")
    _optional_text(value["detail"], f"{where}.detail")
    if "phrase" in value:
        _optional_text(value["phrase"], f"{where}.phrase")
    if "nominated" in value:
        for n, iri in enumerate(_unique_list(value["nominated"], f"{where}.nominated")):
            _iri(iri, f"{where}.nominated[{n}]")
    if value.get("base_revision") is not None:
        _count(value["base_revision"], f"{where}.base_revision", minimum=1)
    return value
