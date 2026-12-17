"""Where one constraint's ontology evidence retrieval starts, from its text: its Ontology Linker result alone.

    seed = build_constraint_context_seed(constraint=constraint, linking_result=linking_result)
    validate_constraint_context_seed(seed, constraint=constraint, linking_result=linking_result)
    initial_context_mentions(seed)   # the anchor and unlinked records Initial Context writes

Initial Context needs, per constraint, which ontology entities the constraint's text names — the anchors retrieval
walks from (with the configured terms: ``ontology_context_retrieval``) — and which mentions name none. Both are
the Linker's decisions, read from its ConstraintLinkingResult:

- ``anchors``: each mention whose active EntityLink is ``linked`` — its id and text, the link's id (the
  provenance: every anchor URI comes from a linked EntityLink, from nothing else), the link's URI exactly and its
  entity types (all of them: a punned URI keeps every type);
- ``unlinked_mentions``: each mention whose active link is ``no_link`` — its id, its text and why (the
  ``no_link_reason`` of the LinkDecision the link cites by ``decision_id``). A ``no_link`` is a decision, not a
  pending choice: no candidate is kept for anyone to choose from.

Both in the mentions' span order. One state per mention: an anchor or an unlinked mention, never both, never
neither.

Not here, deliberately:

- candidates of any kind (candidate URIs, scores, retrieval signals): linking's internals — the Linker's alone;
- the target selection: retrieval does not depend on which term is the focus;
- the run's ontology resources (``ontology_graph``, ``ontology_terms``) and what retrieval does with them — the
  hops, budgets and profiles, and a small ontology's whole vocabulary exposed as extra entities: evidence,
  run-scoped, outside the seed;
- facts, entity cards, paths, any context result: the seed is retrieval's input, not its output;
- authorization. A seed anchor is where retrieval starts, and an entity retrieval reaches is evidence: neither
  authorizes a URI. Authorization is ``ConstraintGroundingInput``'s (linked EntityLinks and applicable
  ConfiguredTerms), never a context's.

Pure JSON. Imports neither LangGraph, the inference layer, the multi-agent system, its state nor the Grounder.
"""

from __future__ import annotations

import copy
import re
from typing import Any, List, Mapping, Optional, Tuple, TypedDict

from text2shacl.understanding.grounding.grounding_input import GroundingInputError, validate_atomic_constraint
from text2shacl.understanding.linking.contracts import NO_LINK_REASONS
from text2shacl.understanding.linking.result import (
    ConstraintLinkingResult,
    LinkingResultError,
    validate_constraint_linking_result,
)
from text2shacl.understanding.ontology_contracts import ContractViolation, validate_entity_types

_CONSTRAINT_ID = re.compile(r"C[1-9]\d*")
_SEED_KEYS = ("constraint_id", "anchors", "unlinked_mentions")
_ANCHOR_KEYS = ("mention_id", "text", "link_id", "uri", "entity_types")
_UNLINKED_KEYS = ("mention_id", "text", "no_link_reason")


class ContextSeedAnchor(TypedDict):
    """A mention the Linker linked: where retrieval walks from (``uri``), with its provenance (``link_id``)."""

    mention_id: str
    text: str
    link_id: str
    uri: str
    entity_types: List[str]


class ContextSeedUnlinkedMention(TypedDict):
    """A mention the Linker decided names no ontology term (``no_link_reason``): no URI, no candidate."""

    mention_id: str
    text: str
    no_link_reason: str


class ConstraintContextSeed(TypedDict):
    """One constraint's evidence-retrieval seed (see the module docstring)."""

    constraint_id: str
    anchors: List[ContextSeedAnchor]
    unlinked_mentions: List[ContextSeedUnlinkedMention]


class ContextSeedError(ValueError):
    """An input the builder cannot read, or a seed that breaks its invariants. ``field`` locates it."""

    def __init__(self, field: str, message: str):
        super().__init__(f"{field}: {message}")
        self.field = field


# --- the builder ---------------------------------------------------------------------------------------------

def build_constraint_context_seed(*, constraint: Mapping[str, Any],
                                  linking_result: ConstraintLinkingResult) -> ConstraintContextSeed:
    """The seed of one constraint: its AtomicConstraint and its ConstraintLinkingResult, valid against the
    constraint's ``text`` (mentions owned by the constraint, one active link per mention, each link carrying its
    decision). Nothing else is read — no graph, no context, no candidate. Copied; the inputs are not changed.
    Raises ``ContextSeedError``."""
    constraint_id = _checked(constraint, linking_result)
    return validate_constraint_context_seed(_derived(constraint_id, linking_result))


def _checked(constraint: Any, linking_result: Any) -> str:
    try:
        validate_atomic_constraint(constraint)
    except GroundingInputError as exc:
        raise ContextSeedError(exc.field, str(exc)) from exc
    try:
        validate_constraint_linking_result(linking_result, scope_text=constraint["text"])
    except LinkingResultError as exc:
        raise ContextSeedError(f"linking_result.{exc.field}", str(exc)) from exc
    if linking_result["constraint_id"] != constraint["constraint_id"]:
        raise ContextSeedError("linking_result.constraint_id", f"{linking_result['constraint_id']} is not "
                                                               f"{constraint['constraint_id']}")
    return constraint["constraint_id"]


def _derived(constraint_id: str, linking_result: Mapping[str, Any]) -> ConstraintContextSeed:
    decisions = {decision["decision_id"]: decision for decision in linking_result["decisions"]}
    links = {link["mention_id"]: link for link in linking_result["links"] if link["status"] == "active"}
    anchors: List[ContextSeedAnchor] = []
    unlinked: List[ContextSeedUnlinkedMention] = []
    for mention in linking_result["mentions"]:  # span order (the result's invariant)
        link = links[mention["mention_id"]]
        if link["outcome"] == "linked":
            anchors.append({"mention_id": mention["mention_id"], "text": mention["text"], "link_id": link["link_id"],
                            "uri": link["uri"], "entity_types": copy.deepcopy(list(link["entity_types"]))})
        else:  # the decision the link cites, by its id (never parsed out of one)
            unlinked.append({"mention_id": mention["mention_id"], "text": mention["text"],
                             "no_link_reason": decisions[link["decision_id"]]["no_link_reason"]})
    return {"constraint_id": constraint_id, "anchors": anchors, "unlinked_mentions": unlinked}


# --- validation ----------------------------------------------------------------------------------------------

def _keys(value: Any, where: str, keys: Tuple[str, ...]) -> Mapping[str, Any]:
    if not isinstance(value, dict) or set(value) != set(keys):
        found = sorted(value) if isinstance(value, dict) else type(value).__name__
        raise ContextSeedError(where, f"has {found}, not exactly {list(keys)}")
    return value


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise ContextSeedError(where, "must be a non-empty string")
    return value


def validate_constraint_context_seed(seed: Any, *, constraint: Optional[Mapping[str, Any]] = None,
                                     linking_result: Optional[ConstraintLinkingResult] = None
                                     ) -> ConstraintContextSeed:
    """Every invariant of a seed on its own — exactly its keys at every level (no candidate, score, signal, fact
    or authorization field), a ``C<n>`` id, anchors with a mention id of this constraint, its text, its link id
    (``L:<mention_id>#<revision>``), a URI and valid entity types, unlinked mentions with a mention id, text and a
    contract no-link reason, every mention once — then, with ``constraint`` and ``linking_result``, that it is
    exactly what they give (the result valid against the constraint's text, every anchor URI its linked active
    link's, nothing else). Returns ``seed``; raises ``ContextSeedError``."""
    _keys(seed, "seed", _SEED_KEYS)
    constraint_id = seed["constraint_id"]
    if not isinstance(constraint_id, str) or not _CONSTRAINT_ID.fullmatch(constraint_id):
        raise ContextSeedError("constraint_id", f"{constraint_id!r} is not a constraint id (C<n>)")
    mention_id = re.compile(rf"{constraint_id}\.M[1-9]\d*")
    for field in ("anchors", "unlinked_mentions"):
        if not isinstance(seed[field], list):
            raise ContextSeedError(field, "must be a list")
    seen = set()
    for kind, keys in (("anchors", _ANCHOR_KEYS), ("unlinked_mentions", _UNLINKED_KEYS)):
        for n, item in enumerate(seed[kind]):
            where = f"{kind}[{n}]"
            _keys(item, where, keys)
            if not isinstance(item["mention_id"], str) or not mention_id.fullmatch(item["mention_id"]):
                raise ContextSeedError(f"{where}.mention_id", f"{item['mention_id']!r} is not a mention of "
                                                              f"{constraint_id}")
            if item["mention_id"] in seen:
                raise ContextSeedError(f"{where}.mention_id", f"{item['mention_id']} has two states")
            seen.add(item["mention_id"])
            _text(item["text"], f"{where}.text")
            if kind == "anchors":
                if not isinstance(item["link_id"], str) \
                        or not re.fullmatch(rf"L:{re.escape(item['mention_id'])}#[1-9]\d*", item["link_id"]):
                    raise ContextSeedError(f"{where}.link_id", f"{item['link_id']!r} is not a link of "
                                                               f"{item['mention_id']}")
                _text(item["uri"], f"{where}.uri")
                try:
                    validate_entity_types(item["entity_types"], f"{where}.entity_types")
                except ContractViolation as exc:
                    raise ContextSeedError(exc.where, str(exc)) from exc
            elif item["no_link_reason"] not in NO_LINK_REASONS:
                raise ContextSeedError(f"{where}.no_link_reason", f"{item['no_link_reason']!r} is not one of "
                                                                  f"{', '.join(NO_LINK_REASONS)}")
    if (constraint is None) != (linking_result is None):
        raise ContextSeedError("seed", "a seed is checked against its constraint and its linking result together")
    if constraint is not None:
        if constraint.get("constraint_id") != constraint_id:
            raise ContextSeedError("constraint_id", f"{constraint_id} is not the constraint's "
                                                    f"{constraint.get('constraint_id')}")
        _checked(constraint, linking_result)
        expected = _derived(constraint_id, linking_result)
        for field in ("anchors", "unlinked_mentions"):
            if seed[field] != expected[field]:
                raise ContextSeedError(field, "are not exactly what the linking result gives (its linked and no_link "
                                              "active links, in span order)")
    return seed


# --- what Initial Context writes -----------------------------------------------------------------------------

def initial_context_mentions(seed: ConstraintContextSeed) -> Tuple[List[dict], List[dict]]:
    """The anchor and unlinked mentions as Initial Context writes them (``anchor_mentions``: mention id, text,
    IRI; ``unresolved_mentions``: mention id, text, reason — the no-link reason)."""
    validate_constraint_context_seed(seed)
    return ([{"mention_id": a["mention_id"], "text": a["text"], "iri": a["uri"]} for a in seed["anchors"]],
            [{"mention_id": u["mention_id"], "text": u["text"], "unresolved_reason": u["no_link_reason"]}
             for u in seed["unlinked_mentions"]])
