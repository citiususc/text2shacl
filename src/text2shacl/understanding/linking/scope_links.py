"""Which requirement-level links apply to which constraint: the one view of a scope link a constraint has.

    inputs = requirement_linking_inputs(constraints)      # per requirement: its R.M<k> mentions, each once
    result = runner.link_requirement(inputs[0])           # a RequirementLinkingResult (ontology_linking_result)
    scope_links(constraint, [result])                     # what that constraint inherits: (requirement_ref, mention, link)

A requirement-level mention (``R.M<k>``, ``ontology_mention_extractor.inherited_scope_mentions``) belongs to its
requirement. It is linked once (``RequirementLinkingResult``, keyed by ``requirement_ref``), and a constraint sees it
only through ``scope_links``: from explicit state — the constraint's own ``inherited_scope`` (a constraint the Decomposer
gave none sees none) and the record of the constraint's own requirement (its ``source_requirement``'s
``requirement_ref``, never the mention id, which every requirement spells ``R.M1``). Nothing is copied into a
constraint's record, so a revision of the requirement's link is what every inheriting constraint reads next.

A scope link is focus evidence (the Target Selector's input), never a condition term: the grounding input, the context
seed and a constraint's authorized terms do not hold it. Pure: no model, no catalog, no state, no LangGraph.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Mapping, Sequence, Tuple, TypedDict

from text2shacl.understanding.linking.contracts import EntityLink, OntologyMention
from text2shacl.understanding.linking.result import (
    LinkingResultError,
    RequirementLinkingInput,
    RequirementLinkingResult,
    requirement_ref,
)
from text2shacl.understanding.linking.mention_extractor import inherited_scope_mentions


def _span_order(mention: Mapping[str, Any]) -> Tuple[int, int]:
    return mention["span"]["start"], mention["span"]["end"]


def _scope_mentions(constraint: Mapping[str, Any], where: str) -> Tuple[OntologyMention, ...]:
    try:
        return inherited_scope_mentions(constraint)
    except ValueError as exc:
        raise LinkingResultError(where, str(exc)) from exc


def requirement_linking_inputs(constraints: Sequence[Mapping[str, Any]]) -> Tuple[RequirementLinkingInput, ...]:
    """The requirement-linking inputs of the Decomposer's constraints: per requirement (by ``source_requirement``, in the
    order of the first constraint that names it), the requirement-level mentions its constraints carry, each once.
    Siblings that inherit one scope give one mention; a constraint without an inherited scope gives none; a requirement
    no constraint inherits a scope of gives no input. Two siblings that disagree on what one R.M<k> is (text or span)
    are a ``LinkingResultError``, never one of them chosen."""
    order: List[str] = []
    texts: Dict[str, str] = {}
    found: Dict[str, Dict[str, OntologyMention]] = {}
    for n, constraint in enumerate(constraints):
        mentions = _scope_mentions(constraint, f"constraints[{n}].inherited_scope")
        if not mentions:
            continue
        requirement = constraint["source_requirement"]
        ref = requirement_ref(requirement)
        if ref not in found:
            order.append(ref)
            texts[ref], found[ref] = requirement, {}
        for mention in mentions:
            known = found[ref].get(mention["mention_id"])
            if known is not None and known != mention:
                raise LinkingResultError(f"constraints[{n}].inherited_scope", f"{mention['mention_id']} is two "
                                                                              f"different mentions of one requirement")
            found[ref][mention["mention_id"]] = copy.deepcopy(mention)
    return tuple(RequirementLinkingInput(ref, texts[ref], tuple(sorted(found[ref].values(), key=_span_order)))
                 for ref in order)


class ScopeLink(TypedDict):
    """A requirement-level link as one constraint sees it: its owner, the mention (span over the requirement) and the
    active link — a copy of the requirement's record, never the constraint's own."""

    requirement_ref: str
    mention: OntologyMention
    link: EntityLink


def scope_links(constraint: Mapping[str, Any],
                requirement_results: Sequence[RequirementLinkingResult]) -> Tuple[ScopeLink, ...]:
    """The requirement-level links that apply to ``constraint``: those of the mentions its ``inherited_scope`` gives,
    from the record of ITS requirement (``requirement_ref`` of its own ``source_requirement``), in span order. A
    constraint without an inherited scope gets none, whatever records exist; a mention its requirement's record does not
    hold (not linked, or the linking failed) has none. Two records of one requirement, or a record that holds the
    mention with another text or span (stale), is a ``LinkingResultError``, never read. Copies."""
    mentions = _scope_mentions(constraint, "constraint.inherited_scope")
    if not mentions:
        return ()
    ref = requirement_ref(constraint["source_requirement"])
    owned = [r for r in requirement_results or () if r.get("requirement_ref") == ref]
    if len(owned) > 1:
        raise LinkingResultError("requirement_results", f"{ref} has {len(owned)} records")
    if not owned:
        return ()
    record = owned[0]
    found = []
    for mention in mentions:
        index = next((n for n, m in enumerate(record["mentions"]) if m["mention_id"] == mention["mention_id"]), None)
        if index is None:
            continue
        if record["mentions"][index] != mention:
            raise LinkingResultError("requirement_results", f"{ref}'s {mention['mention_id']} is not the constraint's "
                                                            f"inherited scope mention")
        found.append({"requirement_ref": ref, "mention": copy.deepcopy(record["mentions"][index]),
                      "link": copy.deepcopy(record["links"][index])})
    return tuple(found)


def scope_link_applies(constraint: Mapping[str, Any], requirement_results: Sequence[RequirementLinkingResult],
                       link_id: str) -> bool:
    """Whether ``link_id`` is an active requirement-level link that applies to ``constraint`` (``scope_links``)."""
    return any(s["link"]["link_id"] == link_id for s in scope_links(constraint, requirement_results))


def inheriting_constraints(constraints: Sequence[Mapping[str, Any]], ref: str) -> List[Mapping[str, Any]]:
    """The constraints that inherit a scope of the requirement ``ref``: the ones a change of its scope links concerns."""
    return [c for c in constraints if "inherited_scope" in c and requirement_ref(c["source_requirement"]) == ref]
