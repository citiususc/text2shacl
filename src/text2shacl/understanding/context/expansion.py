"""Profile-driven, incremental expansion of one constraint's ontology context.

The initial retrieval (``context_retrieval.retrieve_context``) walks a fixed set
of schema relations. When the grounder asks for more evidence, its request
names context profiles (derived from its context needs by the registry). Here
those profiles are compiled into a retrieval plan, and only the parts this
module can execute are run, starting from the requested anchors. New facts and
entities are appended: existing ones keep their ids, positions and content.
Anything the plan could not execute is reported as unsupported, never dropped
silently. Deterministic, no model; the caller (the orchestrator) decides about
rounds and repeated requests.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

from rdflib import OWL, BNode, Literal, URIRef

from text2shacl.shacl.constraint_registry import ConstraintRegistry
from text2shacl.inference.agent_io import fact_iris
from text2shacl.understanding.context.initial_retrieval import (
    CONTEXT_MAX_ENTITIES,
    CONTEXT_MAX_FACTS,
    class_expression,
    context_entity,
    context_value,
    entity_provenance,
    expressions_listing,
    one_of_expression,
)
from text2shacl.workflows.state import (
    ContextExpansion,
    ContextRetrievalRequest,
    OntologyContext,
    UnsupportedContextFeature,
)
from text2shacl.ontology import DOMAIN_PREDICATES, RANGE_PREDICATES, hierarchy_closure

# One expansion's budget, separate from the initial retrieval's.
EXPANSION_MAX_NEW_ENTITIES = 20
EXPANSION_MAX_NEW_FACTS = 30
# The ceiling for a context however many expansions it receives: a full
# initial context plus two full expansions.
CONTEXT_MAX_TOTAL_ENTITIES = CONTEXT_MAX_ENTITIES + 2 * EXPANSION_MAX_NEW_ENTITIES
CONTEXT_MAX_TOTAL_FACTS = CONTEXT_MAX_FACTS + 2 * EXPANSION_MAX_NEW_FACTS

# Profile edge priorities, most important first.
EDGE_PRIORITY_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3}

# The profile edge predicates this module walks, and the fact each triple becomes.
EDGE_FACT_KINDS = {
    "rdfs:domain": "DOMAIN", "rdfs:range": "RANGE",
    "rdfs:subClassOf": "SUBCLASS_OF", "rdfs:subPropertyOf": "SUBPROPERTY_OF",
    "owl:equivalentClass": "EQUIVALENT_CLASS", "owl:equivalentProperty": "EQUIVALENT_PROPERTY",
    "owl:inverseOf": "INVERSE_OF", "owl:disjointWith": "DISJOINT_WITH",
    "owl:oneOf": "ONE_OF", "rdf:type": "TYPE", "owl:deprecated": "DEPRECATED",
}
# Kinds whose named object is an entity of the context, and the walk may go on
# through it. TYPE and DEPRECATED hold a plain value; ONE_OF a list of values.
_ENTITY_OBJECT_KINDS = {"DOMAIN", "RANGE", "SUBCLASS_OF", "SUBPROPERTY_OF", "EQUIVALENT_CLASS",
                        "EQUIVALENT_PROPERTY", "INVERSE_OF", "DISJOINT_WITH"}

# Special handlers this module supports, and the expression constructs each
# lets the decoder read. Any other handler is reported unsupported.
SPECIAL_HANDLER_FEATURES = {
    "RDF_LIST": frozenset(),  # lists are read inside the constructs below
    "OWL_UNION": frozenset({"UNION"}),
    "OWL_INTERSECTION": frozenset({"INTERSECTION"}),
    "OWL_RESTRICTION": frozenset({"RESTRICTION", "HAS_VALUE"}),
    "OWL_ONE_OF": frozenset({"ONE_OF"}),
    "OWL_DATATYPE_RESTRICTION": frozenset({"DATATYPE_RESTRICTION"}),
}

# start_from roles resolved from the request. A request only says which
# entities to start from, not which is the target: targetProperty and
# mentionedProperties both mean "the property-like anchors", targetClass and
# mentionedClasses "the class-like anchors". rangeClasses / rangeDatatypes come
# only from the context's RANGE facts: the range of an anchor property, or an
# anchor that some RANGE fact names as a range.
_ANCHOR_ROLES = {"mentionedEntities": None, "targetProperty": "property", "mentionedProperties": "property",
                 "targetClass": "class", "mentionedClasses": "class"}
_RANGE_ROLES = {"rangeClasses": "class", "rangeDatatypes": "datatype"}
_PROPERTY_KINDS = ("ObjectProperty", "DatatypeProperty", "AnnotationProperty", "Property")


def _is(kind: str, entity_kind: str) -> bool:
    return (entity_kind in _PROPERTY_KINDS if kind == "property"
            else entity_kind == "Class" if kind == "class" else entity_kind == "Datatype")


@dataclass(frozen=True)
class PlannedEdge:
    curie: str
    kind: str
    direction: str
    # min(the deepest max_depth any profile asks for, requested_max_hops).
    depth: int
    # The highest priority any profile gives it.
    priority: str
    profiles: Tuple[str, ...]


@dataclass(frozen=True)
class RetrievalPlan:
    """The executable part of some context profiles, and what is not executable."""

    edges: Tuple[PlannedEdge, ...]
    # (strategy, profile) pairs that read something.
    strategies: Tuple[Tuple[str, str], ...]
    start_roles: Dict[str, Tuple[str, ...]]
    features: frozenset
    include_annotations: bool
    unsupported: Tuple[UnsupportedContextFeature, ...]


# -- strategies: explicit functions, dispatched by exact name -----------------

def _domain_and_range(graph, starts):
    """Every rdfs:domain / rdfs:range (and schema.org *Includes) of the property starts."""
    for iri, kind in starts:
        if _is("property", kind):
            for fact_kind, predicates in (("DOMAIN", DOMAIN_PREDICATES), ("RANGE", RANGE_PREDICATES)):
                for predicate in predicates:
                    for obj in graph.objects(URIRef(iri), predicate):
                        yield fact_kind, URIRef(iri), predicate, obj, iri


def _properties_with_compatible_domain(graph, starts):
    """Properties whose declared domain is a class start, one of its superclasses,
    or a union/intersection listing one of them."""
    for iri, kind in starts:
        if _is("class", kind):
            for cls in sorted(hierarchy_closure(graph, URIRef(iri)), key=str):
                for target in (cls, *expressions_listing(graph, cls)):
                    for predicate in DOMAIN_PREDICATES:
                        for subject in graph.subjects(predicate, target):
                            yield "DOMAIN", subject, predicate, target, iri


def _enumerated_value_sets(graph, starts):
    """Enumerations around the starts: a class's own owl:oneOf or an equivalent
    one, a property's enumerated range (the decoder keeps only ONE_OF ones)."""
    for iri, kind in starts:
        node = URIRef(iri)
        if _is("class", kind):
            for head in graph.objects(node, OWL.oneOf):
                yield "ONE_OF", node, OWL.oneOf, head, iri
            for obj in graph.objects(node, OWL.equivalentClass):
                if isinstance(obj, BNode) and graph.value(obj, OWL.oneOf) is not None:
                    yield "EQUIVALENT_CLASS", node, OWL.equivalentClass, obj, iri
        elif _is("property", kind):
            for predicate in RANGE_PREDICATES:
                for obj in graph.objects(node, predicate):
                    if isinstance(obj, BNode) and graph.value(obj, OWL.oneOf) is not None:
                        yield "RANGE", node, predicate, obj, iri


# Strategy -> (function, priority of what it finds, the expression constructs
# its own meaning needs decoded, on top of the profiles' handlers). None:
# covered by another part of the plan, nothing extra to read. Anything not
# listed is unsupported.
STRATEGIES = {
    "RESOLVE_DOMAIN_RANGE_EXPRESSIONS": (_domain_and_range, "high",
                                         frozenset({"UNION", "INTERSECTION", "RESTRICTION"})),
    "EXPAND_PATH_SCHEMA_CONTEXT": (_domain_and_range, "medium", frozenset()),
    "PROPERTIES_WITH_COMPATIBLE_DOMAIN": (_properties_with_compatible_domain, "medium",
                                          frozenset({"UNION", "INTERSECTION"})),
    "RESOLVE_ENUMERATED_VALUE_SETS": (_enumerated_value_sets, "high", frozenset({"ONE_OF"})),
    "RESOLVE_MENTIONED_RELATED_PROPERTIES": None,   # the mentioned properties are the start nodes
    "RESOLVE_CLASS_EXPRESSIONS": None,              # the special handlers decode them
    "RESOLVE_DATATYPE_EXPRESSIONS": None,           # the special handlers decode them
    "FOLLOW_ONLY_CONSTRAINT_RELEVANT_ENTITIES": None,  # every walk starts at a requested anchor
}


def compile_retrieval_plan(registry: ConstraintRegistry, profile_ids: Iterable[str],
                           requested_max_hops: int) -> RetrievalPlan:
    """Merge the profiles' edges (same predicate and direction: one edge, every
    profile kept, highest priority, deepest depth capped by the request) and
    sort out what this module can and cannot execute."""
    merged: Dict[Tuple[str, str], dict] = {}
    strategies, start_roles, features, unsupported = [], {}, set(), []
    include_annotations = False

    def report(kind, identifier, profile, detail=None):
        feature = {"kind": kind, "identifier": identifier, "profile": profile, "detail": detail}
        if feature not in unsupported:
            unsupported.append(feature)

    for profile_id in profile_ids:
        profile = registry.context_profile(profile_id)
        roles = []
        for role in profile["start_from"]:
            if role in _ANCHOR_ROLES or role in _RANGE_ROLES:
                roles.append(role)
            else:
                report("START_FROM_ROLE", role, profile_id, "no start nodes can be derived for this role yet")
        start_roles[profile_id] = tuple(roles)
        for edge in profile["edges"]:
            if edge["predicate"] not in EDGE_FACT_KINDS:
                report("EDGE", edge["predicate"], profile_id, f"direction {edge['direction']}")
                continue
            entry = merged.setdefault((edge["predicate"], edge["direction"]),
                                      {"depth": 0, "priority": "low", "profiles": []})
            entry["depth"] = max(entry["depth"], edge["max_depth"])
            entry["priority"] = min(entry["priority"], edge["priority"], key=EDGE_PRIORITY_RANK.__getitem__)
            entry["profiles"].append(profile_id)
        for handler in profile.get("special_handlers") or ():
            if handler in SPECIAL_HANDLER_FEATURES:
                features |= SPECIAL_HANDLER_FEATURES[handler]
            else:
                report("SPECIAL_HANDLER", handler, profile_id)
        for strategy in profile.get("strategies") or ():
            if strategy not in STRATEGIES:
                report("STRATEGY", strategy, profile_id)
            elif STRATEGIES[strategy] is not None and (strategy, profile_id) not in strategies:
                strategies.append((strategy, profile_id))
        include_annotations = include_annotations or bool(profile.get("include_annotations"))

    edges = tuple(sorted(
        (PlannedEdge(curie, EDGE_FACT_KINDS[curie], direction, min(entry["depth"], requested_max_hops),
                     entry["priority"], tuple(entry["profiles"]))
         for (curie, direction), entry in merged.items()),
        key=lambda edge: (EDGE_PRIORITY_RANK[edge.priority], edge.curie, edge.direction)))
    return RetrievalPlan(edges, tuple(strategies), start_roles, frozenset(features),
                         include_annotations, tuple(unsupported))


def retrieval_request_fingerprint(request: ContextRetrievalRequest) -> tuple:
    """What makes two requests the same retrieval, for a caller that wants to
    notice a repeated one: anchors, needs, profiles and hops."""
    return (tuple(sorted(request["additional_anchor_iris"])), tuple(sorted(request["context_needs"])),
            tuple(sorted(request["context_profiles"])), request["requested_max_hops"])


def _cited_fact_ids(value, out: list) -> list:
    """Every fact id an outcome cites (``fact_ids`` / ``supporting_fact_ids`` at any depth), in first-cited order."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ("fact_ids", "supporting_fact_ids") and isinstance(item, list):
                out.extend(f for f in item if isinstance(f, str) and f not in out)
            else:
                _cited_fact_ids(item, out)
    elif isinstance(value, list):
        for item in value:
            _cited_fact_ids(item, out)
    return out


def context_use(outcome, context) -> Optional[dict]:
    """Context-use provenance: what a grounding decision (``outcome``: a SemanticGrounding or the grounder's outcome) used
    of the expansions its context received — None when the context had none. Per expansion: its round, its question
    (the Grounder's, when it asked one), anchors, the facts it brought and those of them the decision cites. Only cited
    facts are material: ``material`` says whether any fact an expansion brought is cited, i.e. whether the additional
    context mattered to the decision. Facts the context holds but the decision does not cite are not listed."""
    expansions = (context or {}).get("expansions") or []
    if not expansions:
        return None
    known = {fact["fact_id"] for fact in context.get("facts") or []}
    cited = [f for f in _cited_fact_ids({key: (outcome or {}).get(key) for key in ("semantic_constraint", "gaps")}, [])
             if f in known]
    rounds = []
    for expansion in expansions:
        request = expansion.get("request") or {}
        new = list(expansion.get("new_fact_ids") or [])
        rounds.append({"round": expansion.get("round"), "question": request.get("question"),
                       "anchor_iris": list(request.get("additional_anchor_iris") or []), "new_fact_ids": new,
                       "no_new_evidence": bool(expansion.get("no_new_evidence")),
                       "cited_fact_ids": [f for f in cited if f in set(new)]})
    return {"expansions": rounds, "cited_fact_ids": cited,
            "material": any(entry["cited_fact_ids"] for entry in rounds)}


def _canonical(fact) -> tuple:
    """The identity of a fact: the same as the initial retrieval uses."""
    other = fact["object"] or json.dumps(fact["expression"] or fact.get("value"), sort_keys=True)
    return fact["subject"], fact["predicate"], other


def expand_context(
    graph,
    context: OntologyContext,
    request: ContextRetrievalRequest,
    registry: ConstraintRegistry,
    *,
    round: Optional[int] = None,
    max_new_entities: int = EXPANSION_MAX_NEW_ENTITIES,
    max_new_facts: int = EXPANSION_MAX_NEW_FACTS,
) -> Tuple[OntologyContext, ContextExpansion]:
    """``context`` grown by the request's profiles, and a record of the growth.

    ``context`` is not modified. Raises ValueError when the request does not fit
    the context or the registry — inconsistent input from the caller, not a
    lack of evidence.

    A new entity is reached by what reaches the entity it was found from: its
    typed retrieval sources (``anchor_sources``: a link's mention, or a
    configured term, which has none). The requested anchors are evidence
    entities already in the context: an expansion adds evidence — facts,
    entities — and never a link, a configured term or an authorized term.
    """
    if request["constraint_id"] != context["constraint_id"]:
        raise ValueError(f"the request is for {request['constraint_id']}, the context for {context['constraint_id']}")
    if tuple(request["context_profiles"]) != registry.context_profiles_for_needs(request["context_needs"]):
        raise ValueError("the request's context profiles are not the ones the registry gives its context needs")
    entities = {entity["iri"]: entity for entity in context["entities"]}
    strangers = [iri for iri in request["additional_anchor_iris"] if iri not in entities]
    if strangers:
        raise ValueError(f"anchors outside the context: {', '.join(strangers)}")

    plan = compile_retrieval_plan(registry, request["context_profiles"], request["requested_max_hops"])
    anchors = list(request["additional_anchor_iris"])
    unsupported = list(plan.unsupported)

    def role_nodes(role):
        if role in _ANCHOR_ROLES:
            wanted = _ANCHOR_ROLES[role]
            return [iri for iri in anchors if wanted is None or _is(wanted, entities[iri]["kind"])]
        ranges = [fact for fact in context["facts"] if fact["kind"] == "RANGE" and fact["object"] in entities]
        named = {fact["object"] for fact in ranges if fact["subject"] in anchors} | \
                {iri for iri in anchors if any(fact["object"] == iri for fact in ranges)}
        return [iri for iri in named if _is(_RANGE_ROLES[role], entities[iri]["kind"])]

    starts_by_profile = {profile: sorted({iri for role in roles for iri in role_nodes(role)})
                         for profile, roles in plan.start_roles.items()}
    existing = {_canonical(fact): fact["fact_id"] for fact in context["facts"]}
    reach: Dict[str, list] = {}
    candidates: Dict[tuple, dict] = {}
    matched = set()

    def distance_of(iri):
        return entities[iri]["distance"] if iri in entities else reach[iri][0]

    def offer(kind, subject, predicate, obj, from_iri, priority, source, features=frozenset()):
        if not isinstance(subject, URIRef):
            return
        fact = {"kind": kind, "subject": str(subject), "predicate": str(predicate),
                "object": None, "expression": None}
        if kind == "ONE_OF":
            fact["expression"] = one_of_expression(graph, obj)
        elif kind in ("TYPE", "DEPRECATED"):
            value = context_value(graph, obj) if isinstance(obj, (URIRef, Literal)) else None
            if value is None:
                return
            fact["value"] = value
        elif isinstance(obj, URIRef):
            fact["object"] = str(obj)
        elif isinstance(obj, BNode):
            problems = []
            decoded = class_expression(graph, obj, features=plan.features | features, problems=problems)
            for handler, detail in problems:
                feature = {"kind": "SPECIAL_HANDLER", "identifier": handler, "profile": source[0], "detail": detail}
                if feature not in unsupported:
                    unsupported.append(feature)
            fact["expression"] = decoded if isinstance(decoded, dict) else None
        if fact["object"] is None and fact["expression"] is None and "value" not in fact:
            return
        key = _canonical(fact)
        if key in existing:
            matched.add(existing[key])
            return
        distance = distance_of(from_iri)
        rank = EDGE_PRIORITY_RANK[priority]
        known = candidates.get(key)
        if known is None or (rank, distance) < (known["rank"], known["fact"]["distance"]):
            candidates[key] = {"fact": {**fact, "distance": distance, "priority": priority}, "rank": rank,
                               "sources": known["sources"] if known else set()}
        candidates[key]["sources"].add(source)
        sources = entity_provenance(entities[from_iri]) if from_iri in entities else reach[from_iri][1]
        for named in fact_iris(candidates[key]["fact"]) - {from_iri} - set(entities):
            entry = reach.setdefault(named, [distance + 1, set()])
            entry[0] = min(entry[0], distance + 1)
            entry[1] |= sources

    for edge in plan.edges:
        predicate = URIRef(registry.expand(edge.curie))
        starts = sorted({iri for profile in edge.profiles for iri in starts_by_profile[profile]})
        for start in starts:
            frontier, seen = [start], {start}
            for _ in range(edge.depth):
                following = []
                for iri in frontier:
                    node = URIRef(iri)
                    triples = []
                    if edge.direction in ("out", "both"):
                        triples += [(node, obj, obj) for obj in graph.objects(node, predicate)]
                    if edge.direction in ("in", "both"):
                        triples += [(subject, node, subject) for subject in graph.subjects(predicate, node)]
                    for subject, obj, other in sorted(triples, key=lambda t: (str(t[0]), str(t[1]))):
                        for profile in edge.profiles:
                            offer(edge.kind, subject, predicate, obj, iri, edge.priority,
                                  (profile, "EDGE", edge.curie, edge.direction))
                        if edge.kind in _ENTITY_OBJECT_KINDS and isinstance(other, URIRef) \
                                and str(other) not in seen and isinstance(subject, URIRef):
                            seen.add(str(other))
                            following.append(str(other))
                frontier = following

    for strategy, profile in plan.strategies:
        function, priority, features = STRATEGIES[strategy]
        starts = [(iri, entities[iri]["kind"]) for iri in starts_by_profile[profile]]
        for kind, subject, predicate, obj, from_iri in function(graph, starts):
            offer(kind, subject, predicate, obj, from_iri, priority, (profile, "STRATEGY", strategy, None), features)

    room_entities = max(0, min(max_new_entities, CONTEXT_MAX_TOTAL_ENTITIES - len(context["entities"])))
    room_facts = max(0, min(max_new_facts, CONTEXT_MAX_TOTAL_FACTS - len(context["facts"])))
    ordered = sorted(candidates.items(), key=lambda item: (item[1]["rank"], item[1]["fact"]["distance"], item[0]))
    admitted, kept, omitted = set(), [], []
    for key, candidate in ordered:
        new = fact_iris(candidate["fact"]) - set(entities) - admitted
        if len(kept) < room_facts and len(admitted) + len(new) <= room_entities:
            kept.append(candidate)
            admitted |= new
        else:
            omitted.append(candidate)

    numbers = [int(fact["fact_id"].rsplit(".F", 1)[1]) for fact in context["facts"]]
    next_number = max(numbers, default=0) + 1
    new_facts, fact_sources = [], []
    for n, candidate in enumerate(kept, start=next_number):
        fact_id = f"{context['constraint_id']}.F{n}"
        fact = candidate["fact"]
        new_facts.append({"fact_id": fact_id, "kind": fact["kind"], "subject": fact["subject"],
                          "predicate": fact["predicate"], "object": fact["object"],
                          "expression": fact["expression"], "distance": fact["distance"],
                          "priority": fact["priority"], **({"value": fact["value"]} if "value" in fact else {})})
        fact_sources += [{"fact_id": fact_id, "profile": profile, "via": via, "identifier": identifier,
                          "direction": direction}
                         for profile, via, identifier, direction in sorted(candidate["sources"], key=str)]
    new_entities = [context_entity(graph, iri, reach[iri][0], reach[iri][1], plan.include_annotations)
                    for iri in sorted(admitted, key=lambda iri: (reach[iri][0], iri))]
    omitted_named = set().union(*(fact_iris(c["fact"]) for c in omitted)) - set(entities) - admitted
    expansion: ContextExpansion = {
        "round": round,
        "request": copy.deepcopy(request),
        "new_fact_ids": [fact["fact_id"] for fact in new_facts],
        "new_entity_iris": [entity["iri"] for entity in new_entities],
        "fact_sources": fact_sources,
        "matched_existing_fact_ids": [fact["fact_id"] for fact in context["facts"] if fact["fact_id"] in matched],
        "unsupported_features": unsupported,
        "truncated": bool(omitted),
        "truncation": {
            "omitted_entities": len(omitted_named),
            "omitted_facts": len(omitted),
            "omitted_priorities": [p for p in EDGE_PRIORITY_RANK if any(c["fact"]["priority"] == p for c in omitted)],
        },
        "no_new_evidence": not new_facts and not new_entities,
    }
    expanded = copy.deepcopy(context)
    expanded["facts"] = expanded["facts"] + new_facts
    expanded["entities"] = expanded["entities"] + new_entities
    expanded["expansions"] = list(expanded.get("expansions", [])) + [copy.deepcopy(expansion)]
    return expanded, expansion
