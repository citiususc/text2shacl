"""What the Semantic Grounder receives for one constraint — and what it may use.

    grounding_input = build_constraint_grounding_input(
        constraint=constraint,                 # the Decomposer's AtomicConstraint
        linking_result=linking_result,         # its ConstraintLinkingResult (Ontology Linker)
        target_selection=target_selection,     # its ConstraintTargetSelection (Target Selector)
        configured_terms=configured_terms)     # the run's ConfiguredTerms (target, property)
    validate_constraint_grounding_input(grounding_input)
    authorized_terms(grounding_input)          # the only URIs grounding may use, with their source

Decomposer -> Ontology Linker -> Target Selector -> Grounder: by the time a constraint reaches grounding, entity
linking and target selection are done. This record holds the result of both, and nothing the Grounder could link
or select with:

- ``constraint``: the AtomicConstraint (its id, its ``text`` — the scope every span is over —, the requirement
  it came from and its logical operator), as the Decomposer wrote it; with its ``inherited_scope`` when it has one
  (the requirement's opening frame, a span over the requirement: what the constraint is about when its text does not
  say it — evidence for reading the text, never a term and never part of the condition).
- ``mentions`` / ``links``: the constraint's OntologyMentions and each one's active EntityLink, exactly as the
  ConstraintLinkingResult holds them (span order). A ``no_link`` link stays a ``no_link``: a decision, never a
  pending choice. The LinkDecisions and the evidence are not copied — their candidate URIs and retrieval signals
  are linking's, and a candidate is never a term (the result keeps them, by the links' ``decision_id``).
- ``target_selection``: the ConstraintTargetSelection, the one source of the focus: its target (any kind —
  CLASS, NODE, SUBJECTS_OF, OBJECTS_OF), or none with its ``none_reason``; a configured target's ConfiguredTerm
  is the one the record keeps (never copied again here); a focus taken from the constraint's inherited scope cites
  that scope's link (``L:R.M<k>#n``), which the record holds (``scope_links``): the focus, never a mention, a link or
  an authorized term of the constraint. The Selector's candidate ledger is not copied.
- ``property_terms``: the ConfiguredTerms of role ``property`` that apply to the constraint (the run's
  property, scoped to the requirement or to this constraint), by evidence id — durable provenance, never a
  mention and never a target candidate.
- ``requirement_properties`` (only when given): the requirement-level property inventory — for each
  property another constraint of the same requirement, on the same focus, has an active linked property link to,
  its identity and provenance only (``property_iri``, ``constraint_id``, ``link_id``, ``mention_id``,
  ``requirement_ref``). Structural evidence for a CLOSED shape's declared properties, never a condition: no datatype,
  count, value, comparison or operator of a sibling constraint is ever in it.

Local semantic scope: the condition of an atomic constraint comes from its own local evidence
(``local_semantic_evidence``: its ``text`` and, when the Decomposer gave one, its ``source_text``, the exact span of
the requirement it was taken from). ``source_requirement`` is discourse context (anaphora, framing): it authorizes
no datatype, threshold, count, value, pattern or logical condition of another constraint.

Focus authority is not condition authority (``condition_authorized_uris``): the target selection's
configured target, and the link it cites for a CLASS / NODE focus, authorize the URI as the FOCUS; the same URI is
usable in the condition only with independent authority (another active local link, a property ConfiguredTerm, an
explicit term). The property link a SUBJECTS_OF / OBJECTS_OF selection cites names the property the constraint
constrains, and stays a condition term.

Authorization (``authorized_terms``): a URI is usable in grounding only when it comes from (1) an active
``linked`` EntityLink of this constraint, or (2) a ConfiguredTerm that applies to it — the target selection's
configured term, or a property term. Nothing else authorizes a URI: an Ontology Context fact or entity card, a
candidate set, a rationale, a model's suggestion, a path, a ``describe_entities`` answer.
Evidence describes an entity; it never makes it usable. The terms keep their real entity types (punning: one URI
may have several); a ConfiguredTerm has none, and none is invented.

Not here: Ontology Context. Facts, entity cards and expansions are evidence the Grounder may be given or ask for
during its execution (a separate, transient input); they never enter this record, so the record never depends
on a context phase. Neither the request's run-wide inputs (domain context, supplementary values) nor any
prompt-local alias (E1, E2... are a prompt's, never an identity): identities here are mention ids, link ids,
configured-term evidence ids and URIs.

Pure JSON. Imports neither LangGraph, the inference layer, the multi-agent system, its state nor the Grounder; it
holds no candidate and no pseudo-mention.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Literal, Mapping, NotRequired, Optional, Sequence, Tuple, TypedDict

from text2shacl.understanding.target_provenance import ORIGIN_OF_SOURCE
from text2shacl.understanding.linking.contracts import (
    ConfiguredTerm,
    EntityLink,
    OntologyMention,
    validate_configured_term,
    validate_entity_link,
    validate_mention,
)
from text2shacl.understanding.linking.result import (
    ConstraintLinkingResult,
    LinkingResultError,
    validate_constraint_linking_result,
)
from text2shacl.understanding.ontology_contracts import ContractViolation, Span, validate_span
from text2shacl.understanding.target_selection.result import (
    ConstraintTargetSelection,
    TargetSelectionRecordError,
    validate_constraint_target_selection,
)

# The Decomposer's AtomicConstraint, read as a mapping (``state.AtomicConstraint``; the operators are
# ``state.COMPOSITE_OPERATORS``, kept equal by a test).
CONSTRAINT_KEYS = ("constraint_id", "source_requirement", "text", "logical_operator")
# Kept beside them when the constraint has it (``AtomicConstraint.inherited_scope``).
INHERITED_SCOPE = "inherited_scope"
# Kept beside them when the Decomposer gave it: the exact span of the requirement the constraint was taken from.
SOURCE_TEXT = "source_text"
_OPTIONAL_CONSTRAINT_KEYS = (INHERITED_SCOPE, SOURCE_TEXT)
COMPOSITE_OPERATORS = ("OR", "XOR", "NOT", "IF_THEN")
_CONSTRAINT_ID = re.compile(r"C[1-9]\d*")
_INPUT_KEYS = ("constraint_id", "constraint", "mentions", "links", "target_selection", "property_terms")
_OPTIONAL_INPUT_KEYS = ("explicit_terms", "best_effort_iris", "requirement_properties")
# One entry of the requirement-level property inventory: identity and provenance, nothing else.
REQUIREMENT_PROPERTY_KEYS = ("property_iri", "constraint_id", "link_id", "mention_id", "requirement_ref")
_PROPERTY_TYPES = ("object_property", "datatype_property", "annotation_property", "rdf_property")


class InheritedScope(TypedDict):
    """The requirement's opening frame a constraint inherits: ``text``, the frame's phrase ("a Book"), exactly
    ``source_requirement[span.start:span.end]``. Written by the Decomposer's code; no URI, no target, no condition."""

    text: str
    span: Span


class AtomicConstraintView(TypedDict):
    constraint_id: str
    source_requirement: str
    text: str
    logical_operator: Optional[str]
    inherited_scope: NotRequired[InheritedScope]
    source_text: NotRequired[str]


class RequirementProperty(TypedDict):
    """A property another constraint of the same requirement (and the same focus) is linked to: its identity and
    where it comes from — never what that constraint says about it."""

    property_iri: str
    constraint_id: str
    link_id: str
    mention_id: str
    requirement_ref: str


class ConstraintGroundingInput(TypedDict):
    """One constraint's grounding input (see the module docstring): its AtomicConstraint, its mentions and their
    active links, its target selection and the configured property terms that apply to it."""

    constraint_id: str
    constraint: AtomicConstraintView
    mentions: List[OntologyMention]
    links: List[EntityLink]
    target_selection: ConstraintTargetSelection
    property_terms: List[ConfiguredTerm]
    requirement_properties: NotRequired[List[RequirementProperty]]


class AuthorizedTerm(TypedDict):
    """A URI grounding may use, and what authorizes it: ``source`` link (``ref`` the EntityLink's id,
    ``mention_id`` its mention, ``entity_types`` the link's) or configured (``ref`` the ConfiguredTerm's evidence
    id, ``role`` target or property; no mention, no entity types — a configured term carries none)."""

    uri: str
    source: Literal["link", "configured"]
    ref: str
    mention_id: Optional[str]
    entity_types: List[str]
    role: Optional[str]


class GroundingInputError(ValueError):
    """An input the builder cannot read, or a grounding input that breaks its invariants. ``field`` locates it."""

    def __init__(self, field: str, message: str):
        super().__init__(f"{field}: {message}")
        self.field = field


# --- the builder ---------------------------------------------------------------------------------------------

def build_constraint_grounding_input(*, constraint: Mapping[str, Any], linking_result: ConstraintLinkingResult,
                                     target_selection: ConstraintTargetSelection,
                                     configured_terms: Sequence[ConfiguredTerm] = (), explicit_terms: Sequence[dict] = (),
                                     requirement_properties: Optional[Sequence[RequirementProperty]] = None
                                     ) -> ConstraintGroundingInput:
    """The grounding input of one constraint, from its own records: its AtomicConstraint, its
    ConstraintLinkingResult (valid against the constraint's ``text``), its ConstraintTargetSelection and the
    run's ConfiguredTerms (those of role property that apply to the constraint are kept, by evidence id; the
    target's is the selection's own). ``requirement_properties``: the requirement-level property inventory
    (``requirement_property_evidence``), kept when given. Copied, never shared; validated against all of them. Raises
    ``GroundingInputError``."""
    validate_atomic_constraint(constraint)
    grounding_input: ConstraintGroundingInput = {
        "constraint_id": constraint["constraint_id"],
        "constraint": {key: copy.deepcopy(constraint[key])
                       for key in (*CONSTRAINT_KEYS, *_OPTIONAL_CONSTRAINT_KEYS) if key in constraint},
        "mentions": copy.deepcopy(list(linking_result.get("mentions") or [])),
        "links": copy.deepcopy(list(linking_result.get("links") or [])),
        "target_selection": _focus_of(target_selection),
        "property_terms": sorted((copy.deepcopy(term) for term in configured_terms
                                  if isinstance(term, Mapping) and term.get("role") == "property"
                                  and _applies(term, constraint["constraint_id"])),
                                 key=lambda term: term["evidence_id"]),
    }
    best_effort = [d["uri"] for d in linking_result["decisions"]
                   if d["decided_by"]["method"] == "automatic_best_effort" and d["uri"]]
    if best_effort:
        grounding_input["best_effort_iris"] = best_effort
    if explicit_terms:
        grounding_input["explicit_terms"] = copy.deepcopy(list(explicit_terms))
    if requirement_properties is not None:
        grounding_input["requirement_properties"] = copy.deepcopy(list(requirement_properties))
    return validate_constraint_grounding_input(grounding_input, linking_result=linking_result,
                                               configured_terms=configured_terms)


def _applies(term: Mapping[str, Any], constraint_id: str) -> bool:
    # ConfiguredTerm.scope: the whole requirement, or one constraint.
    scope = term.get("scope") or {}
    return scope.get("type") == "requirement" or scope.get("constraint_id") == constraint_id


def validate_atomic_constraint(constraint: Any) -> Mapping[str, Any]:
    """The Decomposer's AtomicConstraint, read as a mapping: its four fields (extra keys tolerated), a ``C<n>`` id,
    a non-empty text and requirement, a known logical operator or none, and, when it has one, an inherited scope
    whose span is exactly its text in the requirement. Raises ``GroundingInputError``."""
    if not isinstance(constraint, Mapping) or not set(CONSTRAINT_KEYS) <= set(constraint):
        raise GroundingInputError("constraint", f"is not an AtomicConstraint ({', '.join(CONSTRAINT_KEYS)})")
    if not isinstance(constraint["constraint_id"], str) or not _CONSTRAINT_ID.fullmatch(constraint["constraint_id"]):
        raise GroundingInputError("constraint.constraint_id", f"{constraint['constraint_id']!r} is not a constraint "
                                                              f"id (C<n>)")
    for key in ("text", "source_requirement"):
        if not isinstance(constraint[key], str) or not constraint[key].strip():
            raise GroundingInputError(f"constraint.{key}", "must be a non-empty string")
    if constraint["logical_operator"] not in (None, *COMPOSITE_OPERATORS):
        raise GroundingInputError("constraint.logical_operator", f"{constraint['logical_operator']!r} is not one of "
                                                                 f"{', '.join(COMPOSITE_OPERATORS)} or null")
    if INHERITED_SCOPE in constraint:
        validate_inherited_scope(constraint[INHERITED_SCOPE], constraint["source_requirement"])
    if SOURCE_TEXT in constraint and (not isinstance(constraint[SOURCE_TEXT], str) or not constraint[SOURCE_TEXT].strip()
                                      or constraint[SOURCE_TEXT] not in constraint["source_requirement"]):
        raise GroundingInputError(f"constraint.{SOURCE_TEXT}", "must be a non-empty span of the source requirement")
    return constraint


def local_semantic_evidence(constraint: Mapping[str, Any]) -> List[str]:
    """The local semantic evidence of an atomic constraint: its ``text`` and, when it has one, its
    ``source_text`` (the exact span of the requirement it was taken from) — whitespace collapsed, in that order. The
    one place the Grounder reads what its constraint states; ``source_requirement`` is context, never in it."""
    texts = [" ".join(constraint["text"].split())]
    if constraint.get(SOURCE_TEXT):
        span = " ".join(constraint[SOURCE_TEXT].split())
        if span not in texts:
            texts.append(span)
    return texts


def validate_inherited_scope(scope: Any, source_requirement: str) -> InheritedScope:
    """Exactly ``text`` and ``span``, the span locating ``text`` in ``source_requirement``. Raises
    ``GroundingInputError``."""
    where = f"constraint.{INHERITED_SCOPE}"
    if not isinstance(scope, Mapping) or set(scope) != {"text", "span"}:
        raise GroundingInputError(where, "must hold exactly text and span")
    if not isinstance(scope["text"], str) or not scope["text"].strip():
        raise GroundingInputError(f"{where}.text", "must be a non-empty string")
    try:
        validate_span(scope["span"], source_requirement, scope["text"], f"{where}.span")
    except ContractViolation as exc:
        raise GroundingInputError(exc.where, str(exc)) from exc
    return scope


# --- validation ----------------------------------------------------------------------------------------------

def validate_constraint_grounding_input(value: Any, *, linking_result: Optional[ConstraintLinkingResult] = None,
                                        configured_terms: Optional[Sequence[ConfiguredTerm]] = None
                                        ) -> ConstraintGroundingInput:
    """Every invariant of a grounding input, on its own, then against its sources when given:

    - exactly its keys; one constraint id everywhere; the AtomicConstraint's fields;
    - mentions: valid OntologyMentions over the constraint's ``text`` (``validate_mention``), constraint-scoped,
      owned by this constraint, ids unique, in span order; one active EntityLink per mention, in the same order
      (``validate_entity_link``) — no candidate, decision or evidence of linking;
    - the target selection: a valid record of this constraint (``validate_constraint_target_selection``) whose
      cited links are these active links to its target URI, or whose configured target is the term it keeps;
    - property terms: valid ConfiguredTerms (``validate_configured_term``) of role property, applying to this
      constraint, one per evidence id, in evidence-id order, no id shared with the selection's term;
    - with ``linking_result``: the mentions and links are exactly the result's (itself valid against the text);
    - with ``configured_terms`` (the run's): every term held is one of them, unchanged; every applicable property
      term is held; an applicable configured target is the one the selection cites.

    Returns ``value``; raises ``GroundingInputError``."""
    if not isinstance(value, Mapping) or not set(_INPUT_KEYS) <= set(value) <= set(_INPUT_KEYS) | set(_OPTIONAL_INPUT_KEYS):
        keys = sorted(value) if isinstance(value, Mapping) else type(value).__name__
        raise GroundingInputError("grounding_input", f"has {keys}, not exactly {list(_INPUT_KEYS)}")
    constraint_id = value["constraint_id"]
    constraint = value["constraint"]
    if not isinstance(constraint, Mapping) or set(constraint) - set(_OPTIONAL_CONSTRAINT_KEYS) != set(CONSTRAINT_KEYS):
        raise GroundingInputError("constraint", f"must hold exactly {list(CONSTRAINT_KEYS)} (and "
                                                f"{', '.join(_OPTIONAL_CONSTRAINT_KEYS)} when the constraint has them)")
    validate_atomic_constraint(constraint)
    if constraint["constraint_id"] != constraint_id:
        raise GroundingInputError("constraint_id", f"{constraint_id!r} is not the constraint's "
                                                   f"{constraint['constraint_id']}")
    scope_text = constraint["text"]
    mentions, links = _linking(value["mentions"], value["links"], constraint_id, scope_text)
    selection = value["target_selection"]
    if not isinstance(selection, Mapping) or selection.get("constraint_id") != constraint_id:
        found = selection.get("constraint_id") if isinstance(selection, Mapping) else None
        raise GroundingInputError("target_selection.constraint_id", f"{found!r} is not {constraint_id}")
    try:  # its cited links must be this constraint's active links (the validator reads only these two fields)
        validate_constraint_target_selection(selection, linking_result={"constraint_id": constraint_id,
                                                                        "links": links})
    except TargetSelectionRecordError as exc:
        raise GroundingInputError(f"target_selection.{exc.field}", str(exc)) from exc
    held = {term["evidence_id"]: term for term in selection["configured_terms"]}
    properties = value["property_terms"]
    if not isinstance(properties, list):
        raise GroundingInputError("property_terms", "must be a list")
    for n, term in enumerate(properties):
        where = f"property_terms[{n}]"
        try:
            validate_configured_term(term, where)
        except ContractViolation as exc:
            raise GroundingInputError(exc.where, str(exc)) from exc
        if term["role"] != "property":
            raise GroundingInputError(f"{where}.role", f"{term['role']!r}: a property term has role property (a "
                                                       f"target is the target selection's)")
        if not _applies(term, constraint_id):
            raise GroundingInputError(f"{where}.scope", f"{term['evidence_id']} is scoped to "
                                                        f"{term['scope'].get('constraint_id')}, not {constraint_id}")
        if term["evidence_id"] in held:
            raise GroundingInputError(f"{where}.evidence_id", f"{term['evidence_id']} names two configured terms")
        held[term["evidence_id"]] = term
    ids = [term["evidence_id"] for term in properties]
    if ids != sorted(ids):
        raise GroundingInputError("property_terms", "are not in evidence-id order")
    if linking_result is not None:
        _same_linking(linking_result, constraint_id, scope_text, mentions, links)
    if configured_terms is not None:
        _same_configuration(configured_terms, constraint_id, held, properties, selection)
    for term in value.get("explicit_terms", []):
        from text2shacl.understanding.grounding.semantic_completion import _reserved
        from text2shacl.understanding.ontology_contracts import _iri
        if not isinstance(term, dict) or not {"iri", "role"} <= set(term) <= {"iri", "role", "external"}:
            raise GroundingInputError("explicit_terms", "a term needs iri and role")
        _iri(term["iri"], "explicit_terms.iri")
        if term["role"] not in ("property", "class", "individual") or _reserved(term["iri"]):
            raise GroundingInputError("explicit_terms", "invalid explicit term")
    if "requirement_properties" in value:
        _requirement_properties(value["requirement_properties"], constraint)
    return value


def _requirement_properties(entries: Any, constraint: Mapping[str, Any]) -> None:
    """The inventory's invariants: a list of identities (exactly ``REQUIREMENT_PROPERTY_KEYS``), each an IRI from
    another constraint of THIS requirement (its ``requirement_ref``), cited by a link id and its mention."""
    from text2shacl.understanding.linking.result import requirement_ref
    from text2shacl.understanding.ontology_contracts import is_iri
    if not isinstance(entries, list):
        raise GroundingInputError("requirement_properties", "must be a list")
    own = requirement_ref(constraint["source_requirement"])
    for n, entry in enumerate(entries):
        where = f"requirement_properties[{n}]"
        if not isinstance(entry, Mapping) or set(entry) != set(REQUIREMENT_PROPERTY_KEYS):
            raise GroundingInputError(where, f"holds exactly {list(REQUIREMENT_PROPERTY_KEYS)}: a property's identity "
                                             f"and provenance, never a condition")
        if not is_iri(entry["property_iri"]):
            raise GroundingInputError(f"{where}.property_iri", f"{entry['property_iri']!r} is not an IRI")
        cid = entry["constraint_id"]
        if not isinstance(cid, str) or not _CONSTRAINT_ID.fullmatch(cid) or cid == constraint["constraint_id"]:
            raise GroundingInputError(f"{where}.constraint_id", f"{cid!r} is not another constraint's id")
        if not isinstance(entry["mention_id"], str) or not entry["mention_id"].startswith(cid + ".M") \
                or not isinstance(entry["link_id"], str) or not entry["link_id"].startswith(f"L:{entry['mention_id']}#"):
            raise GroundingInputError(where, "cites the link and mention of its own constraint")
        if entry["requirement_ref"] != own:
            raise GroundingInputError(f"{where}.requirement_ref", f"{entry['requirement_ref']!r} is another "
                                                                  f"requirement's, not {own}")


def requirement_property_evidence(constraint_id: str, *, constraints: Sequence[Mapping[str, Any]],
                                  linking_results: Sequence[Mapping[str, Any]],
                                  target_selections: Sequence[Mapping[str, Any]],
                                  target: Optional[Mapping[str, Any]]) -> List[RequirementProperty]:
    """The requirement-level property inventory of one constraint, deterministic, from records only: for
    every OTHER constraint of the same requirement (the same ``source_requirement``) whose target selection has the
    same target (``target``: kind and URI — the same shape scope), each of its active ``linked`` links whose entity
    types are a property's, in constraint then mention order. Identities and provenance only: no grounding, no
    condition, no count or datatype of a sibling is read. No target: an empty inventory."""
    from text2shacl.understanding.linking.result import requirement_ref
    by_id = {c["constraint_id"]: c for c in constraints}
    own = by_id.get(constraint_id)
    if own is None or not target:
        return []
    selections = {s["constraint_id"]: (s.get("selection") or {}).get("target") for s in target_selections}
    found: List[RequirementProperty] = []
    for result in linking_results:
        cid = result["constraint_id"]
        sibling = by_id.get(cid)
        if cid == constraint_id or sibling is None or sibling["source_requirement"] != own["source_requirement"]:
            continue
        if selections.get(cid) != {"kind": target["kind"], "uri": target["uri"]}:
            continue
        for link in result.get("links") or []:
            if link.get("status") == "active" and link.get("outcome") == "linked" \
                    and set(link.get("entity_types") or ()) & set(_PROPERTY_TYPES):
                found.append({"property_iri": link["uri"], "constraint_id": cid, "link_id": link["link_id"],
                              "mention_id": link["mention_id"],
                              "requirement_ref": requirement_ref(own["source_requirement"])})
    order = {c["constraint_id"]: n for n, c in enumerate(constraints)}
    return sorted(found, key=lambda e: (order.get(e["constraint_id"], len(order)), e["mention_id"]))


def requirement_inventory_gaps(constraint_id: str, *, constraints: Sequence[Mapping[str, Any]],
                               linking_results: Sequence[Mapping[str, Any]],
                               target_selections: Sequence[Mapping[str, Any]],
                               target: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Why the requirement-level inventory of one constraint (``requirement_property_evidence``) may MISS a
    property its requirement states for the focus, from the same records only — the inventory is a lower bound, never
    proven complete. One entry per finding, in constraint then mention order:

    - ``UNRESOLVED_SIBLING_MENTION``: a sibling on the same target has an active ``no_link`` link on a mention whose
      expected kind is PROPERTY or UNKNOWN (a property the requirement names that no term identifies);
    - ``SIBLING_WITHOUT_TARGET``: a sibling of the same requirement has no target (no selection, or none selected), so
      its properties may be the focus's;
    - ``SIBLING_WITHOUT_LINKING``: a sibling of the same requirement has no linking result.

    Not detectable here (the residual risk): a wrong link (the inventory holds the wrong IRI), a mention the extractor
    missed or typed CLASS, a term outside the case ontology. No target: nothing to report (no inventory either)."""
    by_id = {c["constraint_id"]: c for c in constraints}
    own = by_id.get(constraint_id)
    if own is None or not target:
        return []
    selections = {s["constraint_id"]: s for s in target_selections}
    linkings = {r["constraint_id"]: r for r in linking_results}
    wanted = {"kind": target["kind"], "uri": target["uri"]}
    found: List[Dict[str, Any]] = []
    for sibling in constraints:
        cid = sibling["constraint_id"]
        if cid == constraint_id or sibling["source_requirement"] != own["source_requirement"]:
            continue
        selected = ((selections.get(cid) or {}).get("selection") or {}).get("target")
        if selected and {"kind": selected.get("kind"), "uri": selected.get("uri")} != wanted:
            continue  # known to be about another focus
        if cid not in linkings:
            found.append({"reason": "SIBLING_WITHOUT_LINKING", "constraint_id": cid})
            continue
        if not selected:
            found.append({"reason": "SIBLING_WITHOUT_TARGET", "constraint_id": cid})
            continue
        result = linkings[cid]
        mentions = {m["mention_id"]: m for m in result.get("mentions") or []}
        for link in result.get("links") or []:
            mention = mentions.get(link.get("mention_id")) or {}
            if link.get("status") == "active" and link.get("outcome") == "no_link" \
                    and mention.get("expected_kind") in ("PROPERTY", "UNKNOWN"):
                found.append({"reason": "UNRESOLVED_SIBLING_MENTION", "constraint_id": cid,
                              "mention_id": mention["mention_id"], "text": mention["text"]})
    return found


def _linking(mentions: Any, links: Any, constraint_id: str, scope_text: str) -> Tuple[list, list]:
    if not isinstance(mentions, list) or not isinstance(links, list):
        raise GroundingInputError("mentions", "mentions and links must be lists")
    seen, order = set(), []
    for n, mention in enumerate(mentions):
        where = f"mentions[{n}]"
        try:
            validate_mention(mention, scope_text, where)
        except ContractViolation as exc:
            raise GroundingInputError(exc.where, str(exc)) from exc
        if mention["text_scope"] != "constraint" or mention["scope_ref"] != constraint_id:
            raise GroundingInputError(where, f"{mention['mention_id']} is not a mention of {constraint_id}")
        if mention["mention_id"] in seen:
            raise GroundingInputError(where, f"{mention['mention_id']} is listed twice")
        seen.add(mention["mention_id"])
        order.append((mention["span"]["start"], mention["span"]["end"]))
    if order != sorted(order):
        raise GroundingInputError("mentions", "are not in span order (start, end)")
    if len(links) != len(mentions):
        raise GroundingInputError("links", f"{len(mentions)} mentions need as many active links, not {len(links)}")
    for n, (mention, link) in enumerate(zip(mentions, links)):
        where = f"links[{n}]"
        try:
            validate_entity_link(link, where)
        except ContractViolation as exc:
            raise GroundingInputError(exc.where, str(exc)) from exc
        if link["mention_id"] != mention["mention_id"]:
            raise GroundingInputError(f"{where}.mention_id", f"{link['mention_id']} is not {mention['mention_id']}")
        if link["status"] != "active":
            raise GroundingInputError(f"{where}.status", "a mention's link here is its active link")
    return mentions, links


def _same_linking(linking_result: Any, constraint_id: str, scope_text: str, mentions: list, links: list) -> None:
    try:
        validate_constraint_linking_result(linking_result, scope_text=scope_text)
    except LinkingResultError as exc:
        raise GroundingInputError(f"linking_result.{exc.field}", str(exc)) from exc
    if linking_result["constraint_id"] != constraint_id:
        raise GroundingInputError("linking_result.constraint_id", f"{linking_result['constraint_id']} is not "
                                                                  f"{constraint_id}")
    if mentions != linking_result["mentions"] or links != linking_result["links"]:
        raise GroundingInputError("mentions", "the mentions and links are not exactly the linking result's")


def _same_configuration(configured_terms: Any, constraint_id: str, held: Mapping[str, Any], properties: list,
                        selection: Mapping[str, Any]) -> None:
    offered: dict = {}
    for n, term in enumerate(configured_terms):
        try:
            validate_configured_term(term, f"configured_terms[{n}]")
        except ContractViolation as exc:
            raise GroundingInputError(exc.where, str(exc)) from exc
        if offered.get(term["evidence_id"], term) != term:
            raise GroundingInputError("configured_terms", f"{term['evidence_id']} names two different configured "
                                                          f"terms")
        offered[term["evidence_id"]] = term
    for evidence_id, term in held.items():
        if offered.get(evidence_id) != term:
            raise GroundingInputError("configured_terms", f"{evidence_id} is not one of the run's configured terms, "
                                                          f"as it was given")
    applicable = [term for term in offered.values() if _applies(term, constraint_id)]
    if sorted(t["evidence_id"] for t in applicable if t["role"] == "property") \
            != [t["evidence_id"] for t in properties]:
        raise GroundingInputError("property_terms", "are not exactly the run's property terms that apply to "
                                                    f"{constraint_id}")
    targets = [t["evidence_id"] for t in applicable if t["role"] == "target"]
    if targets and selection["selection"]["configured_term"] not in targets:
        raise GroundingInputError("target_selection", f"a configured target applies to {constraint_id} "
                                                      f"({', '.join(targets)}) and the selection does not cite it")


def _focus_of(target_selection: ConstraintTargetSelection) -> ConstraintTargetSelection:
    """The target selection as grounding reads it: a copy without the Selector's candidate ledger (``candidates``: the
    URIs it offered or excluded are no grounding term and no focus) — its decision, selection, configured term and held
    scope link stay, so the focus and where it comes from are checked here as they were at selection."""
    return copy.deepcopy({key: value for key, value in target_selection.items() if key != "candidates"})


def focus_provenance(grounding_input: Mapping[str, Any]) -> Tuple[str, Optional[str]]:
    """Where the focus of a (valid) grounding input comes from, as a SemanticFocus says it: (origin, mention id).
    CONFIGURED (no mention), AUTOMATIC_BEST_EFFORT / EXPLICIT (owner-completed, no mention), INHERITED_SCOPE (the
    selection cites the inherited scope's link, which it holds: no mention of the constraint), else EXPLICIT_MENTION
    with the mention of its first cited link. The one place both the Grounder and the post-grounding authority read it."""
    selection = grounding_input["target_selection"]["selection"]
    source = selection["source"]
    if source in ORIGIN_OF_SOURCE:
        return ORIGIN_OF_SOURCE[source], None
    cited = selection["link_ids"][0] if source == "link" and selection["link_ids"] else None
    scoped = {scope["link"]["link_id"] for scope in grounding_input["target_selection"].get("scope_links") or ()}
    if cited in scoped:
        return "INHERITED_SCOPE", None
    links = {link["link_id"]: link for link in grounding_input["links"]}
    return "EXPLICIT_MENTION", links[cited]["mention_id"] if cited in links else None


# --- authorization -------------------------------------------------------------------------------------------

def authorized_terms(grounding_input: ConstraintGroundingInput) -> List[AuthorizedTerm]:
    """The URIs grounding may use, each with what authorizes it, from a valid input only: the active ``linked``
    links (mention order), then the configured terms — the target selection's configured target, then the
    property terms (evidence-id order). A ``no_link`` mention, a candidate, a context fact authorize nothing; a
    URI two sources authorize is listed once per source (both are its provenance)."""
    validate_constraint_grounding_input(grounding_input)
    found: List[AuthorizedTerm] = [
        {"uri": link["uri"], "source": "link", "ref": link["link_id"], "mention_id": link["mention_id"],
         "entity_types": list(link["entity_types"]), "role": None}
        for link in grounding_input["links"] if link["outcome"] == "linked" and link["status"] == "active"]
    terms = [*grounding_input["target_selection"]["configured_terms"], *grounding_input["property_terms"]]
    found += [{"uri": term["uri"], "source": "configured", "ref": term["evidence_id"], "mention_id": None,
               "entity_types": [], "role": term["role"]} for term in terms]
    found += [{"uri": t["iri"], "source": "explicit", "ref": f"explicit:{n}", "mention_id": None,
               "entity_types": [{"property": "rdf_property", "class": "class", "individual": "individual"}[t["role"]]],
               "role": t["role"]} for n, t in enumerate(grounding_input.get("explicit_terms", []), 1)]
    return found


def condition_authorized_uris(grounding_input: ConstraintGroundingInput) -> set:
    """The URIs the CONDITION of a grounding may use: the authorized terms but those whose only authority
    is the focus — the selection's configured target, and the link a CLASS / NODE selection cites. The link a
    SUBJECTS_OF / OBJECTS_OF selection cites is the mention of the property the constraint constrains: it stays a
    condition term. The same URI from another source (another local link, a property ConfiguredTerm, an explicit
    term) is condition authority of its own."""
    selection = grounding_input["target_selection"]["selection"]
    cited = set(selection.get("link_ids") or ())
    kind = (selection.get("target") or {}).get("kind")
    found = set()
    for term in authorized_terms(grounding_input):
        if term["source"] == "configured" and term["role"] == "target":
            continue
        if term["source"] == "link" and term["ref"] in cited and not (
                kind in ("SUBJECTS_OF", "OBJECTS_OF") and set(term["entity_types"]) & set(_PROPERTY_TYPES)):
            continue
        found.add(term["uri"])
    return found


def authorized_uris(grounding_input: ConstraintGroundingInput) -> List[str]:
    """The authorized URIs alone, each once, in URI order."""
    return sorted({term["uri"] for term in authorized_terms(grounding_input)})


def is_authorized(grounding_input: ConstraintGroundingInput, uri: str) -> bool:
    """Whether ``uri`` is one grounding may use (exact IRI)."""
    return uri in authorized_uris(grounding_input)
