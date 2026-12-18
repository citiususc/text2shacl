"""One constraint's Target Selector result as a keyed record, and the boundary of the runner that produces it.

    record = constraint_target_selection("C1", select_target(...))
    # {constraint_id, decision, selection, configured_terms}
    validate_constraint_target_selection(record, linking_result=result)

``TargetSelectionResult`` (``text2shacl.understanding.target_selection.selector``) holds a TargetDecision, a TargetSelection and,
for a configured selection, the ConfiguredTerm it rests on; this record adds what per-constraint state needs —
its ``constraint_id`` at the top, so the orchestrator's keyed views and replace-by-constraint merge apply —
and keeps the provenance durable: every reference the decision and the selection persist resolves.

- ``source`` link: each ``link_ids`` entry is an active link of the constraint's ConstraintLinkingResult (the
  ``ontology_linking_results`` entry the selection was made from), to the target's URI. Not copied here.
- ``source`` configured: ``configured_term`` (an evidence id) and the decision's ``evidence_ids`` resolve to the
  one ConfiguredTerm in ``configured_terms`` — kept here because nothing else in a run stores configured terms
  (the request holds a RequestedTarget, which has no evidence id, scope or path). Only the cited term: a
  textual selection, or none, keeps none. A ConfiguredTerm is not Evidence and is never made one.
- The configured target's kind is the selection's ``target.kind`` (the ConfiguredTerm has none).
- ``source`` link citing a requirement-level link (``L:R.M<k>#n``, the constraint's inherited scope): the record
  holds that ``ScopeLink`` (``scope_links``: exactly the ones it cites, a copy — requirement_ref, mention, link) because
  a constraint's linking result never holds it; given the run's current ``scope_links`` of the constraint, each held one
  must still be one of them (a superseded one is stale).
- ``candidates`` (optional): the Selector's candidate ledger — every candidate offered to the decision (``T<n>``) or
  excluded with its reason, its origin (``constraint_text`` / ``inherited_scope``), mention, link and URI: why the
  target is this one and not another. A selection made by the Selector's own rule, a model or a person cites an offered
  candidate.

Their own invariants stay ``validate_target_decision`` / ``validate_target_selection``'s and
``validate_configured_term``'s (``text2shacl.understanding.linking.contracts``), called, never re-implemented; the global contracts
are unchanged.

``ConstraintTargetSelectionRunner``: the whole selection of one constraint (``ConstraintTargetSelectionInput``:
its id, its canonical text, its ConstraintLinkingResult) -> a ``TargetSelectionResult``. What else it needs —
configured terms and their kind, a model — it closes over; the graph node never sees them.

A plain JSON record; nothing here imports LangGraph, the multi-agent system, a model or the inference layer.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple, TypedDict

from text2shacl.understanding.linking.contracts import (
    ConfiguredTerm,
    TargetDecision,
    TargetSelection,
    validate_configured_term,
    validate_entity_link,
    validate_target_decision,
    validate_target_selection,
)
from text2shacl.understanding.linking.result import ConstraintLinkingResult, RequirementLinkingResult
from text2shacl.understanding.linking.mention_extractor import inherited_scope_mentions
from text2shacl.understanding.ontology_contracts import ContractViolation
from text2shacl.understanding.linking.scope_links import scope_links

_CONSTRAINT_ID = re.compile(r"C[1-9]\d*")
_RECORD_KEYS = ("constraint_id", "decision", "selection", "configured_terms")
_OPTIONAL_KEYS = ("candidates", "scope_links", "derivation")
_DERIVATION_KEYS = ("kind", "property_link_id", "property_uri", "domain_uri")
_LEDGER_KEYS = ("target_ref", "origin", "mention_id", "text", "link_id", "uri", "status", "reason")


class TargetSelectionRecordError(ValueError):
    """A constraint target selection record that breaks its invariants. ``field`` locates the problem."""

    def __init__(self, field: str, message: str):
        super().__init__(f"{field}: {message}")
        self.field = field


class ConstraintTargetSelection(TypedDict):
    """The Target Selector's latest selection for one constraint — a snapshot, not a revision history: its
    decision, its selection (the target, where it comes from, or why there is none) and ``configured_terms``,
    the ConfiguredTerms they cite: exactly the one a configured selection rests on, else none."""

    constraint_id: str
    decision: TargetDecision
    selection: TargetSelection
    configured_terms: List[ConfiguredTerm]


@dataclass(frozen=True)
class ConstraintTargetSelectionInput:
    """What a Target Selector runner reads of one constraint: its id, its canonical text (the Decomposer's
    ``text``, the scope the linking result's spans are over), its Ontology Linker result and, apart from the text,
    its ``inherited_scope`` (``ontology_grounding_input.InheritedScope``: the requirement's opening frame the text
    does not restate; None without one) and ``scope_mentions``, that scope's requirement-level mentions
    (``ontology_mention_extractor.inherited_scope_mentions``: ``R.M1``, a span over the requirement). Both are evidence
    of what the text is about. ``scope_links``: those mentions' active links, as the requirement decided them once
    (``ontology_scope_links.scope_links``: requirement_ref, mention, link — a copy of the requirement's record, never
    a link of this constraint), only when the constraint inherits the scope. ``select_target`` reads the inherited
    scope and its links: a linked scope class is a target candidate (``target_candidate_ledger``), never a
    condition term."""

    constraint_id: str
    scope_text: str
    linking_result: ConstraintLinkingResult
    inherited_scope: Optional[Mapping[str, Any]] = None
    scope_mentions: Tuple[Mapping[str, Any], ...] = ()
    scope_links: Tuple[Mapping[str, Any], ...] = ()


def constraint_target_selection_input(constraint: Mapping[str, Any], linking_result: ConstraintLinkingResult,
                                      requirement_linking_results: Sequence[RequirementLinkingResult] = ()
                                      ) -> ConstraintTargetSelectionInput:
    """The Target Selector input of a Decomposer constraint, its linking result and the run's requirement linking
    records: its id, its text, the result, its ``inherited_scope``, that scope's mentions and their links. An invalid
    inherited scope, or a requirement record that disagrees with it, is a ``ValueError``."""
    return ConstraintTargetSelectionInput(constraint.get("constraint_id"), constraint.get("text"), linking_result,
                                          constraint.get("inherited_scope"), inherited_scope_mentions(constraint),
                                          scope_links(constraint, requirement_linking_results))


# The whole target selection of one constraint: its input in, a TargetSelectionResult (``decision``,
# ``selection``, ``supporting_configured_term``) out. The graph node only calls it.
ConstraintTargetSelectionRunner = Callable[[ConstraintTargetSelectionInput], Any]


def constraint_target_selection(constraint_id: str, result: Any) -> ConstraintTargetSelection:
    """The keyed record of a TargetSelectionResult (anything with ``decision`` and ``selection``, and the
    ``supporting_configured_term`` a configured selection rests on), copied and validated against ``constraint_id`` —
    the runner's declared term is checked, never trusted. Raises ``TargetSelectionRecordError``."""
    decision, selection = getattr(result, "decision", None), getattr(result, "selection", None)
    if decision is None or selection is None:
        raise TargetSelectionRecordError("result", f"{type(result).__name__} is not a TargetSelectionResult "
                                                   f"(decision, selection)")
    term = getattr(result, "supporting_configured_term", None)
    record: ConstraintTargetSelection = {"constraint_id": constraint_id, "decision": copy.deepcopy(decision),
                                         "selection": copy.deepcopy(selection),
                                         "configured_terms": [copy.deepcopy(term)] if term is not None else []}
    ledger = getattr(result, "candidates", None)
    if ledger is not None:
        record["candidates"] = [copy.deepcopy(dict(entry)) for entry in ledger]
    held = getattr(result, "scope_links", None) or ()
    if held:
        record["scope_links"] = [copy.deepcopy(dict(scope)) for scope in held]
    derivation = getattr(result, "derivation", None)
    if derivation:
        record["derivation"] = copy.deepcopy(dict(derivation))
    return validate_constraint_target_selection(record)


def _applies(term: Mapping[str, Any], constraint_id: str) -> bool:
    # ConfiguredTerm.scope: the whole requirement, or one constraint.
    scope = term["scope"]
    return scope["type"] == "requirement" or scope.get("constraint_id") == constraint_id


def validate_constraint_target_selection(record: Any, *, linking_result: Optional[ConstraintLinkingResult] = None,
                                         configured_terms: Optional[Sequence[ConfiguredTerm]] = None,
                                         scope_links: Optional[Sequence[Mapping[str, Any]]] = None
                                         ) -> ConstraintTargetSelection:
    """Every invariant of ``record``, ownership and provenance first:

    - exactly its keys and a ``C<n>`` id; ``configured_terms`` a list of valid ConfiguredTerms
      (``validate_configured_term``), one per evidence id;
    - configured provenance: a configured selection cites exactly the one term of ``configured_terms``,
      applying to this constraint (its scope the requirement or this constraint); the decision's
      ``evidence_ids`` are exactly that term's id; any other selection keeps no term and its decision cites no
      evidence (nothing here would resolve it);
    - link provenance, with ``linking_result`` (this constraint's): each cited link an active link of it to the
      target; with ``configured_terms`` (the run's terms), the record's term one of them, unchanged;
    - scope provenance: ``scope_links`` (when present) holds exactly the requirement-level links the selection cites,
      each an active linked ScopeLink of an ``R.M<k>``; with ``scope_links`` (the constraint's current ones), each held
      link is still one of them;
    - the ledger (when present): exactly its keys, a known origin, status and reason; a selection by a model, a person
      or the inherited-scope rule cites an offered candidate;
    - then the decision and the selection by their own validators — with the held terms, the cited one a
      ``target`` term whose URI is the target's; the cited links among the constraint's and the held scope links —
      and the two agreeing: the selection cites the decision, the same target URI and kind, the same links, the same
      source.

    Returns ``record``; raises ``TargetSelectionRecordError``."""
    if not isinstance(record, Mapping) or not set(_RECORD_KEYS) <= set(record) <= set(_RECORD_KEYS) | set(_OPTIONAL_KEYS):
        keys = sorted(record) if isinstance(record, Mapping) else type(record).__name__
        raise TargetSelectionRecordError("record", f"has {keys}, not exactly {list(_RECORD_KEYS)}")
    constraint_id = record["constraint_id"]
    if not isinstance(constraint_id, str) or not _CONSTRAINT_ID.fullmatch(constraint_id):
        raise TargetSelectionRecordError("constraint_id", f"{constraint_id!r} is not a constraint id (C<n>)")
    decision, selection, terms = record["decision"], record["selection"], record["configured_terms"]
    if not isinstance(decision, Mapping) or not isinstance(selection, Mapping):
        raise TargetSelectionRecordError("record", "decision and selection must be records")
    if not isinstance(terms, list):
        raise TargetSelectionRecordError("configured_terms", "must be a list")
    held = {}
    for n, term in enumerate(terms):
        try:
            validate_configured_term(term, f"configured_terms[{n}]")
        except ContractViolation as exc:
            raise TargetSelectionRecordError(exc.where, str(exc)) from exc
        if term["evidence_id"] in held:
            raise TargetSelectionRecordError(f"configured_terms[{n}].evidence_id", f"{term['evidence_id']} names "
                                                                                   f"two configured terms")
        held[term["evidence_id"]] = term
    _provenance(constraint_id, decision, selection, held)
    if configured_terms is not None:
        offered: dict = {}
        for term in configured_terms:
            if term.get("evidence_id") in offered and offered[term["evidence_id"]] != term:
                raise TargetSelectionRecordError("configured_terms", f"{term['evidence_id']} names two different "
                                                                     f"configured terms")
            offered[term.get("evidence_id")] = term
        for evidence_id, term in held.items():
            if offered.get(evidence_id) != term:
                raise TargetSelectionRecordError("configured_terms", f"{evidence_id} is not one of the run's "
                                                                     f"configured terms, as it was given")
    scopes = _held_scope_links(record, selection, scope_links)
    links = None
    if linking_result is not None:
        if linking_result.get("constraint_id") != constraint_id:
            raise TargetSelectionRecordError("linking_result", f"is {linking_result.get('constraint_id')}'s, not "
                                                               f"{constraint_id}'s")
        links = {link["link_id"]: link for link in linking_result["links"]}
        links.update(scopes)
    try:
        validate_target_decision(decision, "decision")
        validate_target_selection(selection, links=links, configured=held, where="selection")
    except ContractViolation as exc:
        raise TargetSelectionRecordError(exc.where, str(exc)) from exc
    _ledger(record, decision, selection)
    _derivation(record, decision, selection, links)
    target = selection["target"] or {"kind": None, "uri": None}
    for field, found, expected in (
            ("decision.constraint_id", decision["constraint_id"], constraint_id),
            ("selection.constraint_id", selection["constraint_id"], constraint_id),
            ("selection.decision_id", selection["decision_id"], decision["decision_id"]),
            ("decision.target_uri", decision["target_uri"], target["uri"]),
            ("decision.target_kind", decision["target_kind"], target["kind"]),
            ("decision.from_link_ids", decision["from_link_ids"], selection["link_ids"]),
            ("decision.from_configured", decision["from_configured"], selection["source"] == "configured")):
        if found != expected:
            raise TargetSelectionRecordError(field, f"{found!r} does not agree with {expected!r}")
    return record


def validate_best_effort_authority(record: Any, *, strategy: str, linking_result: ConstraintLinkingResult,
                                   scope_links: Sequence[Mapping[str, Any]] = (), graph: Any = None
                                   ) -> ConstraintTargetSelection:
    """A best-effort selection proves where its URI comes from, before the orchestrator admits it, whatever produced it:

    - a strategy that reuses an authorized term (``LINK_REUSING_STRATEGIES``: T1, T1b, T3, T4) cites a link (source
      ``link``): an active link of this constraint to the target, or an applicable scope link in force (``scope_links``,
      the constraint's current ones), held;
    - a deriving strategy (``DERIVING_STRATEGIES``: T2) states its ``derivation``: an active linked property link of
      this constraint and, in ``graph`` (the run's ontology), that property's explicit rdfs:domain — its only named
      one — which is the target.

    Raises ``TargetSelectionRecordError``."""
    from text2shacl.understanding.target_selection.selector import DERIVING_STRATEGIES, LINK_REUSING_STRATEGIES
    selection = (record or {}).get("selection") or {}
    if strategy in LINK_REUSING_STRATEGIES:
        if selection.get("target") is None or selection.get("source") != "link" or not selection.get("link_ids"):
            raise TargetSelectionRecordError("selection.source", f"a {strategy} target reuses an authorized link and "
                                                                 f"cites it; this one cites none")
    if strategy in DERIVING_STRATEGIES:
        derivation = (record or {}).get("derivation")
        if not derivation:
            raise TargetSelectionRecordError("derivation", f"a {strategy} target states the property link and the "
                                                           f"rdfs:domain it is derived from; this one states none")
    validated = validate_constraint_target_selection(record, linking_result=linking_result, scope_links=scope_links)
    if strategy in DERIVING_STRATEGIES:
        if graph is None:
            raise TargetSelectionRecordError("derivation", "a derived target is checked against the ontology graph")
        from rdflib import RDFS, URIRef
        derivation = record["derivation"]
        domains = {str(d) for d in graph.objects(URIRef(derivation["property_uri"]), RDFS.domain)
                   if isinstance(d, URIRef)}
        if domains != {derivation["domain_uri"]}:
            raise TargetSelectionRecordError("derivation.domain_uri", f"{derivation['property_uri']} does not declare "
                                                                      f"{derivation['domain_uri']} as its only named "
                                                                      f"rdfs:domain")
    return validated


def _derivation(record: Mapping[str, Any], decision: Mapping[str, Any], selection: Mapping[str, Any],
                links: Optional[Mapping[str, Any]]) -> None:
    """A stated derivation (T2): exactly its keys, a known kind, on a best-effort CLASS target whose URI is its domain;
    with the constraint's links, its property link an active linked link to its property, of a property type. (The
    axiom itself is checked against the graph by ``validate_best_effort_authority``.)"""
    if "derivation" not in record:
        return
    from text2shacl.understanding.ontology_contracts import PROPERTY_ENTITY_TYPES
    from text2shacl.understanding.target_selection.selector import DERIVATION_KINDS
    derivation = record["derivation"]
    if not isinstance(derivation, Mapping) or set(derivation) != set(_DERIVATION_KEYS) \
            or derivation["kind"] not in DERIVATION_KINDS:
        raise TargetSelectionRecordError("derivation", f"has exactly {list(_DERIVATION_KEYS)}, a known kind")
    target = selection.get("target") or {}
    if decision.get("decided_by", {}).get("method") != "automatic_best_effort" \
            or selection.get("source") != "automatic_best_effort" or target.get("kind") != "CLASS" \
            or target.get("uri") != derivation["domain_uri"]:
        raise TargetSelectionRecordError("derivation", "a derivation is a best-effort CLASS target's, whose URI is its "
                                                       "domain")
    if links is not None:
        link = links.get(derivation["property_link_id"])
        if link is None or link["status"] != "active" or link["outcome"] != "linked" \
                or link["uri"] != derivation["property_uri"] or not set(link["entity_types"]) & set(PROPERTY_ENTITY_TYPES):
            raise TargetSelectionRecordError("derivation.property_link_id", f"{derivation['property_link_id']} is not an "
                                                                            f"active link of this constraint to the "
                                                                            f"property {derivation['property_uri']}")


def _held_scope_links(record: Mapping[str, Any], selection: Mapping[str, Any],
                      current: Optional[Sequence[Mapping[str, Any]]]) -> dict:
    """The record's held scope links by link id, checked: exactly the requirement-level links its selection cites, each
    an active linked ScopeLink of an R.M<k>; with ``current``, each still in force."""
    held = record.get("scope_links", [])
    if not isinstance(held, list) or ("scope_links" in record and not held):
        raise TargetSelectionRecordError("scope_links", "is a non-empty list when present")
    found = {}
    for n, scope in enumerate(held):
        where = f"scope_links[{n}]"
        if not isinstance(scope, Mapping) or set(scope) != {"requirement_ref", "mention", "link"}:
            raise TargetSelectionRecordError(where, "is {requirement_ref, mention, link}")
        try:
            link = validate_entity_link(scope["link"], f"{where}.link")
        except ContractViolation as exc:
            raise TargetSelectionRecordError(exc.where, str(exc)) from exc
        mention = scope["mention"]
        if not isinstance(mention, Mapping) or mention.get("mention_id") != link["mention_id"] \
                or not link["mention_id"].startswith("R.M") or mention.get("text_scope") != "requirement" \
                or not isinstance(scope["requirement_ref"], str):
            raise TargetSelectionRecordError(where, "is a requirement-level mention's (R.M<k>) link")
        if link["status"] != "active" or link["outcome"] != "linked":
            raise TargetSelectionRecordError(f"{where}.link", f"{link['link_id']} is not an active linked link")
        found[link["link_id"]] = link
    cited = {item for item in selection.get("link_ids") or [] if isinstance(item, str) and item.startswith("L:R.")}
    if set(found) != cited:
        raise TargetSelectionRecordError("scope_links", f"holds {sorted(found)}, the selection cites {sorted(cited)}: "
                                                        f"a cited scope link is held, and only a cited one")
    if current is not None:
        # The held copy is the constraint's evidence in force only if it IS one of the current ScopeLinks: the same
        # requirement, the same mention and the same active link (a same id from another requirement is not).
        in_force = [dict(s) for s in current]
        for n, scope in enumerate(held):
            if dict(scope) not in in_force:
                raise TargetSelectionRecordError(f"scope_links[{n}]", f"{scope['link']['link_id']} of "
                                                                      f"{scope['requirement_ref']} is not the "
                                                                      f"constraint's scope link in force (stale)")
    return found


def _ledger(record: Mapping[str, Any], decision: Mapping[str, Any], selection: Mapping[str, Any]) -> None:
    """The candidate ledger's shape, and that a selection chosen among candidates cites an offered one."""
    if "candidates" not in record:
        return
    from text2shacl.understanding.target_selection.selector import CANDIDATE_METHODS, CANDIDATE_ORIGINS, CANDIDATE_STATUSES, EXCLUSION_REASONS
    entries = record["candidates"]
    if not isinstance(entries, list):
        raise TargetSelectionRecordError("candidates", "must be a list")
    refs = set()
    for n, entry in enumerate(entries):
        where = f"candidates[{n}]"
        if not isinstance(entry, Mapping) or set(entry) != set(_LEDGER_KEYS):
            raise TargetSelectionRecordError(where, f"has exactly {list(_LEDGER_KEYS)}")
        if entry["origin"] not in CANDIDATE_ORIGINS or entry["status"] not in CANDIDATE_STATUSES:
            raise TargetSelectionRecordError(where, "has an unknown origin or status")
        offered = entry["status"] == "offered"
        if offered != (entry["reason"] is None) or (not offered and entry["reason"] not in EXCLUSION_REASONS) \
                or offered != isinstance(entry["target_ref"], str) or (offered and not entry["uri"]):
            raise TargetSelectionRecordError(where, "an offered candidate has a ref and a URI and no reason; an excluded "
                                                    "one a known reason and no ref")
        if offered and entry["target_ref"] in refs:
            raise TargetSelectionRecordError(where, f"{entry['target_ref']} is listed twice")
        refs.add(entry["target_ref"])
    if decision.get("decided_by", {}).get("method") in CANDIDATE_METHODS and selection.get("target") is not None:
        offered_links = {e["link_id"] for e in entries if e["status"] == "offered"}
        if not set(selection.get("link_ids") or []) <= offered_links:
            raise TargetSelectionRecordError("selection.link_ids", "a chosen target cites an offered candidate")


def _provenance(constraint_id: str, decision: Mapping[str, Any], selection: Mapping[str, Any],
                held: Mapping[str, Mapping[str, Any]]) -> None:
    """The configured provenance of a record — what the contract's validators do not check: the cited term held
    here, the only one, owned by this constraint (its scope), the decision's one evidence id; for any other
    selection, no term and no cited evidence. That the term is a target term with the target's URI is
    ``validate_target_selection``'s, given the held terms."""
    cited = selection.get("configured_term")
    if selection.get("source") != "configured":
        if cited is not None or held:
            raise TargetSelectionRecordError("configured_terms", "only a configured selection cites a configured "
                                                                 "term")
        if decision.get("evidence_ids"):
            raise TargetSelectionRecordError("decision.evidence_ids", "a selection that is not configured cites no "
                                                                      "evidence the record could resolve")
        return
    term = held.get(cited)
    if term is None or len(held) != 1:
        raise TargetSelectionRecordError("selection.configured_term", f"{cited!r} does not resolve to the one "
                                                                      f"configured term the record keeps")
    if not _applies(term, constraint_id):
        raise TargetSelectionRecordError("selection.configured_term", f"{cited} is scoped to "
                                                                      f"{term['scope'].get('constraint_id')}, not "
                                                                      f"{constraint_id}")
    if decision.get("evidence_ids") != [cited]:
        raise TargetSelectionRecordError("decision.evidence_ids", f"{decision.get('evidence_ids')!r} is not the "
                                                                  f"configured term {cited}")
