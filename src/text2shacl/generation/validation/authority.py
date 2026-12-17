"""What a constraint's implementation may rest on once it is grounded: its target, the terms it may name and how
each was authorized — one projection every post-grounding consumer reads (the Direct Synthesizer, the Constraint
Critic, the Constraint Validator's direct-origin check, the Corrector's direct routes, the HITL draft fallback),
never recomputed by each of them.

    authority = grounding_authority(grounding_input, context, grounding)
    authority.target          # {kind, iri, origin, mention_id, supporting_fact_ids[, configured_term]}, or None
    authority.terms           # the constraint's own terms: its target and the terms its links (or config) name
    authority.mentions        # each linked mention: mention_id, text, iri, kind
    authority.unresolved      # each mention linked to none: mention_id, text
    authority.split(placed)   # (ontology IRIs a query may name, IRIs it may name as values only)

The source is the constraint's persisted ``ConstraintGroundingInput`` (``constraint_grounding_inputs``, written by
the ground phase) and its grounding's SemanticConstraint. Authorization is positive and nothing else: the target —
the TargetSelection's, which the decided meaning's focus must be —, the input's ``authorized_terms`` (its active
``linked`` links, its configured target and properties) and the standard query vocabulary. Nothing of the Ontology
Context authorizes a term — no entity, fact, small vocabulary or expansion; a supplementary IRI the meaning uses is
a value (``value_iris``), never an ontology term.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, List, Optional, Tuple

from text2shacl.generation.direct_sparql.synthesis import STANDARD_QUERY_IRIS, InconsistentTarget
from text2shacl.understanding.grounding.grounding_input import (GroundingInputError, authorized_terms, authorized_uris, focus_provenance,
                                            validate_constraint_grounding_input)
from text2shacl.understanding.grounding.grounder import unauthorized_terms

# The keyed state list holding each constraint's authority record, and what one is called in messages.
AUTHORITY_FIELD, AUTHORITY_NOUN = "constraint_grounding_inputs", "grounding input"


@dataclass(frozen=True)
class ConstraintAuthority:
    """One constraint's authority (see the module docstring)."""

    target: Optional[dict]
    problem: Optional[str]
    mentions: List[dict]
    unresolved: List[dict]
    terms: FrozenSet[str]
    ontology_iris: FrozenSet[str]
    value_iris: FrozenSet[str] = frozenset()
    best_effort_iris: FrozenSet[str] = frozenset()
    explicit_iris: FrozenSet[str] = frozenset()

    def split(self, placed=()) -> Tuple[set, set]:
        """(the IRIs an artifact may name as ontology terms, those it may name as values only). ``placed``: the
        supplementary terms a direct synthesis placed in its query (its ``authorized_terms``' IRIs)."""
        return set(self.ontology_iris | self.explicit_iris), set(self.value_iris) | set(placed)


def constraint_terms(grounding_input) -> list:
    """The constraint's authorized terms with their types, for a writer's query role checks."""
    return authorized_terms(grounding_input)


def supplementary_iris(meaning) -> FrozenSet[str]:
    """The IRIs a decided meaning uses as supplementary values (its provenance's uses read as IRI)."""
    uses = ((meaning or {}).get("provenance") or {}).get("supplementary_values") or ()
    return frozenset(use.get("iri") or use["value"] for use in uses if use.get("interpreted_as") == "IRI")


def grounding_authority(grounding_input, context, grounding) -> ConstraintAuthority:
    """The authority of one constraint: from its ConstraintGroundingInput (the snapshot its grounding
    used) and, when there is one, its decided meaning, whose focus must be the selection's target and whose terms
    must all be authorized. ``context``: evidence only — it gives a linked term its kind for the payloads, never a
    term. Raises InconsistentTarget."""
    try:
        validate_constraint_grounding_input(grounding_input)
    except GroundingInputError as exc:
        raise InconsistentTarget(f"an invalid grounding input: {exc}") from exc
    selection = grounding_input["target_selection"]["selection"]
    meaning = (grounding or {}).get("semantic_constraint")
    if meaning and meaning.get("constraint_id", grounding_input["constraint_id"]) != grounding_input["constraint_id"]:
        raise InconsistentTarget(f"the decided meaning is {meaning['constraint_id']}'s, not "
                                 f"{grounding_input['constraint_id']}'s")
    target, problem = None, None
    if selection["target"] is None:
        if meaning:
            raise InconsistentTarget("a decided meaning where the target selection has no target")
        problem = selection["none_reason"] or "no target"
    else:
        configured = selection["source"] == "configured"
        # Its provenance (``focus_provenance``): the mention of its first cited link, the configured term it is, an
        # owner-completed target or the inherited scope's link (no mention).
        origin, mention_id = focus_provenance(grounding_input)
        target = {"kind": selection["target"]["kind"], "iri": selection["target"]["uri"], "origin": origin,
                  "mention_id": mention_id, "configured_term": selection["configured_term"] if configured else None,
                  "supporting_fact_ids": []}
    if meaning:
        focus = meaning["focus"]
        if (focus["entity_iri"], focus["target_kind"], focus.get("origin"), focus.get("mention_id")) \
                != (target["iri"], target["kind"], target["origin"], target["mention_id"]):
            raise InconsistentTarget(f"the decided focus {focus['entity_iri']} ({focus['target_kind']}, "
                                     f"{focus.get('origin')}) is not the target selection's {target['iri']} "
                                     f"({target['kind']}, {target['origin']})")
        foreign = unauthorized_terms(meaning, grounding_input)
        if foreign:
            raise InconsistentTarget(f"the decided meaning names terms its grounding input does not authorize: "
                                     f"{', '.join(foreign)}")
    texts = {mention["mention_id"]: mention["text"] for mention in grounding_input["mentions"]}
    kinds = {entity["iri"]: entity["kind"] for entity in (context or {}).get("entities") or ()}
    mentions = [{"mention_id": link["mention_id"], "text": texts[link["mention_id"]], "iri": link["uri"],
                 "kind": kinds.get(link["uri"], "Unknown")}
                for link in grounding_input["links"] if link["outcome"] == "linked"]
    unresolved = [{"mention_id": link["mention_id"], "text": texts[link["mention_id"]]}
                  for link in grounding_input["links"] if link["outcome"] != "linked"]
    terms = frozenset({*authorized_uris(grounding_input), *([target["iri"]] if target else [])})
    explicit = frozenset(t["iri"] for t in grounding_input.get("explicit_terms", []))
    # Grounding inputs retain authority, while the source linking snapshot supplies method provenance.
    best_effort = frozenset(grounding_input.get("best_effort_iris", []))
    return ConstraintAuthority(target, problem, mentions, unresolved, terms, (terms - explicit) | STANDARD_QUERY_IRIS,
                               supplementary_iris(meaning), best_effort, explicit)


def draft_evidence(grounding_input, context, grounding) -> tuple:
    """What the HITL draft fallback may rest on: the selection's target ({kind, iri} or None), the linked mentions
    and the positively authorized terms only (no context entity)."""
    authority = grounding_authority(grounding_input, context, grounding)
    target = {"kind": authority.target["kind"], "iri": authority.target["iri"]} if authority.target else None
    return target, authority.mentions, set(authority.ontology_iris | authority.explicit_iris)


def ir_free_authority(record, target: Optional[dict] = None) -> ConstraintAuthority:
    """The authority of one constraint implemented without a Semantic IR (ablation workflows): its ``IrFreeAuthority``
    record, decided by code before generation (``text2shacl.generation.ir_free``), as the projection every consumer
    reads. ``target``: the target in force, {kind, iri, origin, mention_id, ...} — the record's fixed target, or the
    authorized class the generator chose among its candidates (its result's); None: the record's. The terms are the
    record's and that target only: nothing of the context, the model or the demonstrations authorizes a term."""
    target = target if target is not None else record.get("target")
    if target is not None and record.get("target") is None and target["iri"] not in record.get("target_candidates", ()):
        raise InconsistentTarget(f"{target['iri']} is not one of the constraint's target candidates")
    if target is not None and record.get("target") is not None and \
            (target["kind"], target["iri"]) != (record["target"]["kind"], record["target"]["iri"]):
        raise InconsistentTarget(f"the target {target['iri']} is not the authority's {record['target']['iri']}")
    terms = frozenset({*record.get("terms", ()), *([target["iri"]] if target else [])})
    ontology = frozenset(record.get("ontology_iris", ())) | terms | STANDARD_QUERY_IRIS
    return ConstraintAuthority(target, None if target else "no target", list(record.get("mentions") or ()),
                               list(record.get("unresolved") or ()), terms, ontology)
