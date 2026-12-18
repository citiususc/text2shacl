"""Where one constraint's evidence retrieval starts: the Linker's anchors and the run's configured terms, each
with its own provenance — never a pseudo-mention.

    configured = configured_context_seeds(constraint_id="C1", target_selection=selection,
                                          configured_terms=terms)    # the run's ConfiguredTerms (projected)
    anchors = context_retrieval_anchors(context_seed=seed, configured_seeds=configured)
    # [{"uri": ..., "sources": [{"source": "link", "mention_id", "link_id"},
    #                           {"source": "configured", "configured_term_id", "role"}]}]

``ConstraintContextSeed`` (``text2shacl.understanding.context.seed``) holds what the constraint's text names: mentions the
Linker linked. A configured target or property is not a mention — it need not appear in the text — so it is never
put there. It seeds retrieval in its own right:

- the configured target, only when the target selection's source is ``configured``: the ConfiguredTerm the
  selection itself keeps (``ConstraintTargetSelection.configured_terms``, the one its ``configured_term`` cites) —
  the canonical copy, never rebuilt from the request; a textual target is already an anchor, through its link;
- the configured properties (role ``property``) that apply to the constraint, from the run's projected
  ConfiguredTerms — whatever the target, even with none.

A ``ConfiguredContextSeed`` is ``{configured_term_id, role, uri}``: what retrieval needs (the URI) and the
provenance (the term's id and role; the full term — scope, config path — stays resolvable by its id). No target
kind: retrieval walks from a URI, and an instance URI is recognised from the graph itself (its ``rdf:type``
classes), whatever kind the target was configured with.

``context_retrieval_anchors`` combines both, one entry per URI, every source kept: two mentions linked to one URI,
a mention and a configured term on one URI, or a configured target and property on one URI are one URI with all
their sources — retrieval walks it once and loses no provenance. Order: URIs as their first source comes — the
textual anchors in span order, then the configured target, then the properties by term id; within a URI, its
textual sources (span order), then its configured ones (target, then properties by id). No ranking.

Not here: ``no_link`` mentions (they name no URI; ``ConstraintContextSeed.unlinked_mentions`` keeps them), a
candidate of any kind, a small ontology's vocabulary or a context expansion (retrieval's own evidence strategies,
run-scoped), and authorization. These anchors say where to retrieve evidence, not what grounding may use: that
is ``ConstraintGroundingInput``'s, and a URI retrieval reaches is evidence, never authorized by it.

Pure JSON. Imports neither LangGraph, the inference layer, the multi-agent system, its state, the request nor
the Grounder.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, TypedDict, Union

from text2shacl.understanding.context.seed import ConstraintContextSeed, ContextSeedError, validate_constraint_context_seed
from text2shacl.understanding.linking.contracts import ConfiguredTerm, validate_configured_term
from text2shacl.understanding.ontology_contracts import ContractViolation, validate_evidence_id
from text2shacl.understanding.target_selection.result import (
    ConstraintTargetSelection,
    TargetSelectionRecordError,
    validate_constraint_target_selection,
)

# The configured roles that seed retrieval, in their order.
SEED_ROLES = ("target", "property")
_CONSTRAINT_ID = re.compile(r"C[1-9]\d*")
_SEED_KEYS = ("configured_term_id", "role", "uri")
_LINK_SOURCE_KEYS = ("source", "mention_id", "link_id")
_CONFIGURED_SOURCE_KEYS = ("source", "configured_term_id", "role")


class ConfiguredContextSeed(TypedDict):
    """A configured term that seeds retrieval: its id (provenance), its role and its URI."""

    configured_term_id: str
    role: Literal["target", "property"]
    uri: str


class LinkRetrievalSource(TypedDict):
    source: Literal["link"]
    mention_id: str
    link_id: str


class ConfiguredRetrievalSource(TypedDict):
    source: Literal["configured"]
    configured_term_id: str
    role: Literal["target", "property"]


class ContextRetrievalAnchor(TypedDict):
    """One URI retrieval walks from, and every source it comes from."""

    uri: str
    sources: List[Union[LinkRetrievalSource, ConfiguredRetrievalSource]]


class ContextRetrievalError(ValueError):
    """An input that cannot seed retrieval, or seeds that break their invariants. ``field`` locates it."""

    def __init__(self, field: str, message: str):
        super().__init__(f"{field}: {message}")
        self.field = field


# --- configured seeds ------------------------------------------------------------------------------------------

def _applies(term: Mapping[str, Any], constraint_id: str) -> bool:
    # ConfiguredTerm.scope: the whole requirement, or one constraint.
    scope = term["scope"]
    return scope["type"] == "requirement" or scope.get("constraint_id") == constraint_id


def _seed(term: Mapping[str, Any]) -> ConfiguredContextSeed:
    return {"configured_term_id": term["evidence_id"], "role": term["role"], "uri": term["uri"]}


def configured_context_seeds(*, constraint_id: str, target_selection: ConstraintTargetSelection,
                             configured_terms: Sequence[ConfiguredTerm] = ()) -> List[ConfiguredContextSeed]:
    """The configured seeds of one constraint: its configured target (the selection's own term, when its source is
    ``configured``), then the run's applicable property terms by id. ``configured_terms`` (the run's, projected) are
    each validated (roles target and property only, one content per id); a target term among them must be the
    selection's own, and an applicable one must be the one it cites; a term of another constraint seeds nothing.
    Raises ``ContextRetrievalError``."""
    if not isinstance(constraint_id, str) or not _CONSTRAINT_ID.fullmatch(constraint_id):
        raise ContextRetrievalError("constraint_id", f"{constraint_id!r} is not a constraint id (C<n>)")
    selection = _selection(target_selection, constraint_id)
    held = {term["evidence_id"]: term for term in selection["configured_terms"]}
    offered = _offered(configured_terms)
    for evidence_id, term in offered.items():
        if term["role"] == "target" and evidence_id in held and term != held[evidence_id]:
            raise ContextRetrievalError("configured_terms", f"{evidence_id} is not the target term the selection "
                                                            f"keeps")
        if term["role"] == "target" and _applies(term, constraint_id) \
                and selection["selection"]["configured_term"] != evidence_id:
            raise ContextRetrievalError("configured_terms", f"the configured target {evidence_id} applies to "
                                                            f"{constraint_id} and the selection does not cite it")
    seeds = [_seed(term) for term in held.values()]  # the configured target, only when it is the selection's
    seeds += [_seed(term) for evidence_id, term in sorted(offered.items())
              if term["role"] == "property" and _applies(term, constraint_id)]
    return validate_configured_context_seeds(seeds, constraint_id=constraint_id, target_selection=selection,
                                             configured_terms=configured_terms)


def _selection(target_selection: Any, constraint_id: str) -> ConstraintTargetSelection:
    try:
        validate_constraint_target_selection(target_selection)  # a configured source without its term: refused
    except TargetSelectionRecordError as exc:
        raise ContextRetrievalError(f"target_selection.{exc.field}", str(exc)) from exc
    if target_selection["constraint_id"] != constraint_id:
        raise ContextRetrievalError("target_selection.constraint_id", f"{target_selection['constraint_id']} is not "
                                                                      f"{constraint_id}")
    return target_selection


def _offered(configured_terms: Any) -> Dict[str, ConfiguredTerm]:
    offered: Dict[str, ConfiguredTerm] = {}
    for n, term in enumerate(configured_terms):
        where = f"configured_terms[{n}]"
        try:
            validate_configured_term(term, where)
        except ContractViolation as exc:
            raise ContextRetrievalError(exc.where, str(exc)) from exc
        if term["role"] not in SEED_ROLES:
            raise ContextRetrievalError(f"{where}.role", f"{term['role']!r} is not one of {', '.join(SEED_ROLES)}")
        if offered.get(term["evidence_id"], term) != term:
            raise ContextRetrievalError(where, f"{term['evidence_id']} names two different configured terms")
        offered[term["evidence_id"]] = term
    return offered


def validate_configured_context_seeds(seeds: Any, *, constraint_id: str,
                                      target_selection: Optional[ConstraintTargetSelection] = None,
                                      configured_terms: Optional[Sequence[ConfiguredTerm]] = None
                                      ) -> List[ConfiguredContextSeed]:
    """Every invariant of a constraint's configured seeds: exactly their keys, a configured-term id, a role among
    ``SEED_ROLES``, a URI; at most one target, first; properties by id, each id once. With ``target_selection``:
    the target seed is exactly its configured term (present iff the selection's source is ``configured``). With
    ``configured_terms``: each property seed is an applicable property term of the run, unchanged, and every one
    of them is there. Returns ``seeds``; raises ``ContextRetrievalError``."""
    if not isinstance(seeds, list):
        raise ContextRetrievalError("configured_seeds", "must be a list")
    for n, seed in enumerate(seeds):
        where = f"configured_seeds[{n}]"
        if not isinstance(seed, dict) or set(seed) != set(_SEED_KEYS):
            raise ContextRetrievalError(where, f"has {sorted(seed) if isinstance(seed, dict) else seed!r}, not "
                                               f"exactly {list(_SEED_KEYS)}")
        try:
            validate_evidence_id(seed["configured_term_id"], f"{where}.configured_term_id")
        except ContractViolation as exc:
            raise ContextRetrievalError(exc.where, str(exc)) from exc
        if seed["role"] not in SEED_ROLES:
            raise ContextRetrievalError(f"{where}.role", f"{seed['role']!r} is not one of {', '.join(SEED_ROLES)}")
        if not isinstance(seed["uri"], str) or not seed["uri"]:
            raise ContextRetrievalError(f"{where}.uri", "must be a URI")
    roles = [seed["role"] for seed in seeds]
    if roles.count("target") > 1 or ("target" in roles and roles[0] != "target"):
        raise ContextRetrievalError("configured_seeds", "at most one target seed, before the properties")
    properties = [seed["configured_term_id"] for seed in seeds if seed["role"] == "property"]
    if properties != sorted(set(properties)):
        raise ContextRetrievalError("configured_seeds", "property seeds are unique and in id order")
    if target_selection is not None:
        selection = _selection(target_selection, constraint_id)
        expected = [_seed(term) for term in selection["configured_terms"]]
        if [seed for seed in seeds if seed["role"] == "target"] != expected:
            raise ContextRetrievalError("configured_seeds", "the target seed is the selection's configured term "
                                                            "exactly, and only when its source is configured")
    if configured_terms is not None:
        offered = _offered(configured_terms)
        applicable = sorted(evidence_id for evidence_id, term in offered.items()
                            if term["role"] == "property" and _applies(term, constraint_id))
        if properties != applicable or any(_seed(offered[seed["configured_term_id"]]) != seed
                                           for seed in seeds if seed["role"] == "property"):
            raise ContextRetrievalError("configured_seeds", f"the property seeds are not exactly the run's property "
                                                            f"terms that apply to {constraint_id}")
    return seeds


# --- the unified retrieval anchors -----------------------------------------------------------------------------

def context_retrieval_anchors(*, context_seed: ConstraintContextSeed,
                              configured_seeds: Sequence[ConfiguredContextSeed] = (),
                              target_selection=None) -> List[ContextRetrievalAnchor]:
    """One entry per URI to retrieve evidence around, with every source of it (see the module docstring for the
    order). From a valid context seed and valid configured seeds of the same constraint. Raises
    ``ContextRetrievalError``."""
    try:
        validate_constraint_context_seed(context_seed)
    except ContextSeedError as exc:
        raise ContextRetrievalError(f"context_seed.{exc.field}", str(exc)) from exc
    configured = validate_configured_context_seeds(copy.deepcopy(list(configured_seeds)),
                                                   constraint_id=context_seed["constraint_id"])
    by_uri: Dict[str, List[dict]] = {}
    for anchor in context_seed["anchors"]:  # span order
        by_uri.setdefault(anchor["uri"], []).append({"source": "link", "mention_id": anchor["mention_id"],
                                                     "link_id": anchor["link_id"]})
    for seed in configured:  # the target, then the properties by id
        by_uri.setdefault(seed["uri"], []).append({"source": "configured",
                                                   "configured_term_id": seed["configured_term_id"],
                                                   "role": seed["role"]})
    if target_selection is not None:
        selected = target_selection["selection"]
        if selected["target"] and selected["source"] in ("automatic_best_effort", "explicit"):
            by_uri.setdefault(selected["target"]["uri"], []).append({
                "source": selected["source"], "decision_id": selected["decision_id"]})
        # A focus taken from the inherited scope's link (L:R.M<k>#n): evidence around the focus, never a local anchor
        # (the scope link is no term of the constraint).
        for link_id in selected["link_ids"] if selected["target"] and selected["source"] == "link" else ():
            if link_id.startswith("L:R."):
                by_uri.setdefault(selected["target"]["uri"], []).append({
                    "source": "inherited_scope", "decision_id": selected["decision_id"], "link_id": link_id})
    return validate_context_retrieval_anchors([{"uri": uri, "sources": sources} for uri, sources in by_uri.items()])


def validate_context_retrieval_anchors(anchors: Any, *, context_seed: Optional[ConstraintContextSeed] = None,
                                       configured_seeds: Optional[Sequence[ConfiguredContextSeed]] = None
                                       ) -> List[ContextRetrievalAnchor]:
    """Every invariant of the unified anchors: one entry per URI, each with at least one source, exactly a source's
    keys (link: mention id and link id; configured: term id and role), no source twice, textual sources before
    configured ones; with ``context_seed`` (and ``configured_seeds``), exactly what they give. Returns ``anchors``;
    raises ``ContextRetrievalError``."""
    if not isinstance(anchors, list):
        raise ContextRetrievalError("anchors", "must be a list")
    uris, seen = set(), set()
    for n, anchor in enumerate(anchors):
        where = f"anchors[{n}]"
        if not isinstance(anchor, dict) or set(anchor) != {"uri", "sources"}:
            raise ContextRetrievalError(where, "has exactly a uri and its sources")
        if not isinstance(anchor["uri"], str) or not anchor["uri"] or anchor["uri"] in uris:
            raise ContextRetrievalError(f"{where}.uri", f"{anchor['uri']!r} is not a URI listed once")
        uris.add(anchor["uri"])
        if not isinstance(anchor["sources"], list) or not anchor["sources"]:
            raise ContextRetrievalError(f"{where}.sources", "a retrieval URI has at least one source")
        kinds = []
        for m, source in enumerate(anchor["sources"]):
            at = f"{where}.sources[{m}]"
            kind = source.get("source") if isinstance(source, dict) else None
            keys = {"link": _LINK_SOURCE_KEYS, "configured": _CONFIGURED_SOURCE_KEYS,
                    "automatic_best_effort": ("source", "decision_id"), "explicit": ("source", "decision_id"),
                    "inherited_scope": ("source", "decision_id", "link_id")}.get(kind)
            if keys is None or set(source) != set(keys):
                raise ContextRetrievalError(at, "is a link source (mention_id, link_id) or a configured source "
                                                "(configured_term_id, role), exactly")
            if kind == "configured" and source["role"] not in SEED_ROLES:
                raise ContextRetrievalError(f"{at}.role", f"{source['role']!r} is not one of {', '.join(SEED_ROLES)}")
            identity = tuple(source[key] for key in keys)
            if identity in seen:
                raise ContextRetrievalError(at, "is listed twice")
            seen.add(identity)
            kinds.append(kind)
        if kinds != sorted(kinds, key=lambda kind: kind != "link"):
            raise ContextRetrievalError(f"{where}.sources", "textual sources come before configured ones")
    if context_seed is not None:
        expected = context_retrieval_anchors(context_seed=context_seed, configured_seeds=configured_seeds or ())
        if anchors != expected:
            raise ContextRetrievalError("anchors", "are not exactly what the context seed and configured seeds give")
    return anchors


def retrieval_uris(anchors: Sequence[ContextRetrievalAnchor]) -> List[str]:
    """The URIs to walk from, in the anchors' order."""
    return [anchor["uri"] for anchor in validate_context_retrieval_anchors(list(anchors))]


# -- telling a reader of the evidence that its retrieval was bounded ------------------------------------

EVIDENCE_INCOMPLETE_NOTE = ("Retrieval of this evidence was bounded: some ontology facts or entities around these "
                            "terms were left out. A fact missing here is not evidence that the ontology lacks it.")


def evidence_incompleteness(context: Optional[Mapping[str, Any]]) -> Optional[dict]:
    """What a model reading this context's evidence must be told when retrieval left something out — the
    initial retrieval's and every expansion's omitted counts and the note — or None for a complete retrieval. Never a
    fact, never authority: only that the evidence is incomplete."""
    parts = [context or {}] + list((context or {}).get("expansions") or ())
    cut = [part for part in parts if part.get("truncated")]
    if not cut:
        return None
    return {"omitted_entities": sum(int((p.get("truncation") or {}).get("omitted_entities") or 0) for p in cut),
            "omitted_facts": sum(int((p.get("truncation") or {}).get("omitted_facts") or 0) for p in cut),
            "note": EVIDENCE_INCOMPLETE_NOTE}
