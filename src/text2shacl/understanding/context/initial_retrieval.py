"""The evidence around one constraint's retrieval anchors: deterministic schema retrieval over the run's ontology
graph — no model, no embeddings — with typed provenance.

    retrieved = retrieve_constraint_context(context_seed=seed, configured_seeds=configured, graph=graph, terms=terms)
    retrieved.anchors, retrieved.context    # the canonical anchors; the OntologyContext record

The anchors (``text2shacl.understanding.context.retrieval.context_retrieval_anchors``) are the URIs the Ontology Linker
linked and the configured terms that seed retrieval, each with its typed sources. Retrieval walks the schema
relations around them (``retrieve_context``) and every entity records which sources reach it (``anchor_sources``:
a link's mention and link id, or a configured term's id and role — a configured term has no mention, and none is
invented). A small ontology's vocabulary is appended whole as evidence, reached by no source. A context expansion
(``context_expansion``) continues from the same record.

Evidence only: nothing retrieved here authorizes a term, links a mention or selects a target.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from rdflib import OWL, RDF, RDFS, XSD, BNode, Literal, URIRef

from text2shacl.inference.agent_io import expression_parts, fact_iris
from text2shacl.workflows.state import ClassExpression, ContextEntity
from text2shacl.ontology import (
    DOMAIN_PREDICATES,
    RANGE_PREDICATES,
    SKOS,
    hierarchy_closure,
    qname,
    rdf_list_members,
)
from text2shacl.understanding.context.retrieval import (
    ConfiguredContextSeed,
    ContextRetrievalAnchor,
    context_retrieval_anchors,
)
from text2shacl.understanding.context.seed import ConstraintContextSeed, initial_context_mentions

# Retrieval budget per constraint, not confidence: how far from the anchors to
# walk, and how many entities and facts to keep.
CONTEXT_MAX_HOPS = 2
CONTEXT_MAX_ENTITIES = 30
CONTEXT_MAX_FACTS = 60
# How deep an anonymous class expression is read (a fact whose expression is deeper is left out AND counted in
# the context's truncation, never dropped silently).
CONTEXT_MAX_EXPRESSION_DEPTH = 8

# The order facts are kept in when the budget runs short; within a priority,
# by distance, subject, predicate and object. An anchor is a URI retrieval starts
# from: a linked mention's, or a configured term's.
CONTEXT_PRIORITIES = (
    "anchor_link",          # links two anchors (author rdfs:domain Book)
    "anchor_domain_range",  # a domain or range of an anchor property
    "anchor_restriction",   # a restriction on an anchor property
    "anchor_hierarchy",     # an anchor's direct rdfs:subClassOf / rdfs:subPropertyOf
    "anchor_equivalence",   # owl:equivalentClass / equivalentProperty with an anchor
    "anchor_expression",    # an anchor's other union, intersection or restriction
    "anchor_incoming",      # a property whose domain or range includes an anchor
    "ancestor",             # about a superclass or superproperty of an anchor
    "descendant",           # a direct subclass of an anchor
    "second_hop",           # anything else within the hop budget
)

_OUTGOING_RELATIONS = (
    ("DOMAIN", DOMAIN_PREDICATES),
    ("RANGE", RANGE_PREDICATES),
    ("SUBCLASS_OF", (RDFS.subClassOf,)),
    ("SUBPROPERTY_OF", (RDFS.subPropertyOf,)),
    ("EQUIVALENT_CLASS", (OWL.equivalentClass,)),
    ("EQUIVALENT_PROPERTY", (OWL.equivalentProperty,)),
)
_VALUE_RESTRICTIONS = ((OWL.someValuesFrom, "SOME_VALUES_FROM"), (OWL.allValuesFrom, "ALL_VALUES_FROM"))
_CARDINALITY_RESTRICTIONS = (
    (OWL.minCardinality, "MIN_CARDINALITY"),
    (OWL.maxCardinality, "MAX_CARDINALITY"),
    (OWL.cardinality, "CARDINALITY"),
    (OWL.minQualifiedCardinality, "MIN_QUALIFIED_CARDINALITY"),
    (OWL.maxQualifiedCardinality, "MAX_QUALIFIED_CARDINALITY"),
    (OWL.qualifiedCardinality, "QUALIFIED_CARDINALITY"),
)
_ENTITY_KINDS = (
    (OWL.Class, "Class"), (RDFS.Class, "Class"),
    (OWL.ObjectProperty, "ObjectProperty"), (OWL.DatatypeProperty, "DatatypeProperty"),
    (OWL.AnnotationProperty, "AnnotationProperty"), (RDF.Property, "Property"),
    (RDFS.Datatype, "Datatype"),
)
_ANNOTATIONS = (
    ("labels", (RDFS.label, SKOS.prefLabel)),
    ("comments", (RDFS.comment,)),
    ("definitions", (SKOS.definition,)),
)


# What a class expression decoder may read. The initial retrieval reads these
# three, exactly as it always has (a restriction without owl:hasValue); a context
# expansion adds what its profiles' special handlers ask for.
INITIAL_EXPRESSION_FEATURES = frozenset({"UNION", "INTERSECTION", "RESTRICTION"})


def context_value(graph, node):
    """An IRI or a literal as a ``ContextValue`` (lexical form, datatype and
    language as the graph holds them); None for a blank node."""
    if isinstance(node, URIRef):
        return {"iri": str(node), "qname": qname(graph, node)}
    if isinstance(node, Literal):
        return {"lexical_form": str(node), "datatype_iri": str(node.datatype) if node.datatype else None,
                "language": node.language or None}
    return None


def one_of_expression(graph, head):
    """The RDF list at ``head`` as a ONE_OF of values; None if a member is not an IRI or literal."""
    members = [context_value(graph, member) for member in rdf_list_members(graph, head)]
    return {"operator": "ONE_OF", "members": members} if members and None not in members else None


def class_expression(graph, node, _depth: int = 0, *, features=INITIAL_EXPRESSION_FEATURES,
                     problems: Optional[list] = None) -> Optional[Union[str, ClassExpression]]:
    """A class expression as its IRI or, for a blank node, as a ``ClassExpression``.

    None for anything this IR does not represent (a complement, a malformed
    restriction, a construct outside ``features``): such a triple is left out
    of the context. ``problems`` collects ``(handler, detail)`` for constructs
    recognised but not readable (a datatype facet that is not a single XSD
    facet with a literal).
    """
    if isinstance(node, URIRef):
        return str(node)
    if not isinstance(node, BNode):
        return None
    if _depth > CONTEXT_MAX_EXPRESSION_DEPTH:  # A bound, never a silent omission — the caller is told
        if problems is not None:
            problems.append(("EXPRESSION_DEPTH", f"a class expression nested more than {CONTEXT_MAX_EXPRESSION_DEPTH} "
                                                 f"levels deep is not read"))
        return None
    for operator, predicate in (("UNION", OWL.unionOf), ("INTERSECTION", OWL.intersectionOf)):
        head = graph.value(node, predicate) if operator in features else None
        if head is not None:
            members = [class_expression(graph, member, _depth + 1, features=features, problems=problems)
                       for member in rdf_list_members(graph, head)]
            return {"operator": operator, "members": members} if members and None not in members else None
    if "ONE_OF" in features and graph.value(node, OWL.oneOf) is not None:
        return one_of_expression(graph, graph.value(node, OWL.oneOf))
    if "DATATYPE_RESTRICTION" in features and graph.value(node, OWL.onDatatype) is not None:
        return _datatype_restriction(graph, node, problems)

    on_property = graph.value(node, OWL.onProperty)
    if "RESTRICTION" not in features or not isinstance(on_property, URIRef):
        return None
    restriction = {"operator": "RESTRICTION", "on_property": str(on_property)}
    for predicate, kind in _VALUE_RESTRICTIONS:
        value = graph.value(node, predicate)
        if value is not None:
            value = class_expression(graph, value, _depth + 1, features=features, problems=problems)
            return None if value is None else {**restriction, "restriction": kind, "value": value}
    for predicate, kind in _CARDINALITY_RESTRICTIONS:
        value = graph.value(node, predicate)
        if value is None:
            continue
        try:
            restriction.update(restriction=kind, value=int(str(value)))
        except ValueError:
            return None
        if "QUALIFIED" in kind:
            on = graph.value(node, OWL.onClass) or graph.value(node, OWL.onDataRange)
            qualified = class_expression(graph, on, _depth + 1, features=features, problems=problems) \
                if on is not None else None
            if qualified is None:
                return None
            restriction["qualified_on"] = qualified
        return restriction
    if "HAS_VALUE" in features and graph.value(node, OWL.hasValue) is not None:
        value = context_value(graph, graph.value(node, OWL.hasValue))
        return None if value is None else {**restriction, "restriction": "HAS_VALUE", "value": value}
    return None


def _datatype_restriction(graph, node, problems):
    """owl:onDatatype + owl:withRestrictions as a DATATYPE_RESTRICTION: each facet
    an XSD facet predicate with its literal, in list order. Any other facet makes
    the whole restriction unreadable (dropping it would widen the datatype)."""
    on_datatype = graph.value(node, OWL.onDatatype)
    head = graph.value(node, OWL.withRestrictions)
    if not isinstance(on_datatype, URIRef) or head is None:
        return None
    facets = []
    for item in rdf_list_members(graph, head):
        pairs = [(p, o) for p, o in graph.predicate_objects(item) if p != RDF.type]
        if len(pairs) != 1 or not str(pairs[0][0]).startswith(str(XSD)) or not isinstance(pairs[0][1], Literal):
            if problems is not None:
                problems.append(("OWL_DATATYPE_RESTRICTION",
                                 f"a facet of {qname(graph, on_datatype)} is not one XSD facet with a literal "
                                 f"({', '.join(sorted(qname(graph, p) for p, _ in pairs)) or 'empty'})"))
            return None
        facets.append({"predicate": str(pairs[0][0]), "value": context_value(graph, pairs[0][1])})
    return {"operator": "DATATYPE_RESTRICTION", "on_datatype": context_value(graph, on_datatype), "facets": facets}


def expressions_listing(graph, node) -> list:
    """The union and intersection expressions that list ``node`` as a member."""
    found = []
    for cell in graph.subjects(RDF.first, node):
        head, seen = cell, {cell}
        while (previous := graph.value(predicate=RDF.rest, object=head)) is not None and previous not in seen:
            head = previous
            seen.add(head)
        found += [e for p in (OWL.unionOf, OWL.intersectionOf) for e in graph.subjects(p, head)]
    return found


def domain_types(graph, node) -> list:
    """The classes a resource is an instance of: its rdf:type objects outside
    RDF, RDFS and OWL (owl:Class, owl:NamedIndividual... say what a term is,
    not which domain class it belongs to)."""
    return sorted((t for t in graph.objects(node, RDF.type)
                   if isinstance(t, URIRef) and not str(t).startswith((str(RDF), str(RDFS), str(OWL)))), key=str)


def _node_relations(graph, node, anchor: bool, ancestor: bool):
    """The schema triples read from one named node, as (kind, subject, predicate, object).

    Always: its outgoing domain, range, hierarchy and equivalence triples, and
    incoming equivalences. For an anchor or an ancestor, also the properties
    whose domain or range is it or a union/intersection listing it — the
    properties that apply to it. For an anchor, also its direct subclasses
    and, for an anchor that is an instance (a configured target node), its
    classes (TYPE).
    """
    relations = [(kind, node, predicate, obj)
                 for kind, predicates in _OUTGOING_RELATIONS for predicate in predicates
                 for obj in graph.objects(node, predicate)]
    relations += [(kind, subject, predicate, node)
                  for kind, predicate in (("EQUIVALENT_CLASS", OWL.equivalentClass),
                                          ("EQUIVALENT_PROPERTY", OWL.equivalentProperty))
                  for subject in graph.subjects(predicate, node)]
    if anchor or ancestor:
        listed = [node, *expressions_listing(graph, node)]
        relations += [(kind, subject, predicate, target)
                      for kind, predicates in (("DOMAIN", DOMAIN_PREDICATES), ("RANGE", RANGE_PREDICATES))
                      for predicate in predicates for target in listed
                      for subject in graph.subjects(predicate, target)]
    if anchor:
        relations += [("SUBCLASS_OF", subject, RDFS.subClassOf, node)
                      for subject in graph.subjects(RDFS.subClassOf, node)]
        relations += [("TYPE", node, RDF.type, cls) for cls in domain_types(graph, node)]
    return [relation for relation in relations if isinstance(relation[1], URIRef)]


def _priority(fact, anchors: set, ancestors: set) -> str:
    """The first ``CONTEXT_PRIORITIES`` entry the fact belongs to."""
    kind, subject = fact["kind"], fact["subject"]
    parts = list(expression_parts(fact["expression"])) if fact["expression"] else []
    objects = {fact["object"]} if fact["object"] else {part for part in parts if isinstance(part, str)}
    restricted = {part["on_property"] for part in parts
                  if isinstance(part, dict) and part["operator"] == "RESTRICTION"}
    from_anchor = subject in anchors
    if from_anchor and objects & anchors:
        return "anchor_link"
    if from_anchor and kind in ("DOMAIN", "RANGE"):
        return "anchor_domain_range"
    if restricted & anchors:
        return "anchor_restriction"
    if from_anchor and kind in ("SUBCLASS_OF", "SUBPROPERTY_OF") and fact["object"]:
        return "anchor_hierarchy"
    if kind.startswith("EQUIVALENT") and (from_anchor or objects & anchors):
        return "anchor_equivalence"
    if from_anchor:
        return "anchor_expression"
    if kind in ("DOMAIN", "RANGE") and objects & anchors:
        return "anchor_incoming"
    if subject in ancestors or objects & ancestors:
        return "ancestor"
    if kind == "SUBCLASS_OF" and fact["object"] in anchors:
        return "descendant"
    return "second_hop"


def _fact_order(fact):
    return (CONTEXT_PRIORITIES.index(fact["priority"]), fact["distance"], fact["subject"],
            fact["predicate"], fact["object"] or json.dumps(fact["expression"], sort_keys=True))


def entity_annotations(graph, node, predicates) -> list:
    values = {(str(value), value.language) for predicate in predicates
              for value in graph.objects(node, predicate) if isinstance(value, Literal)}
    return [{"value": value, "language": language}
            for value, language in sorted(values, key=lambda item: (item[1] or "", item[0]))]


def entity_kind(graph, node) -> str:
    types = set(graph.objects(node, RDF.type))
    kind = next((kind for rdf_type, kind in _ENTITY_KINDS if rdf_type in types), None)
    return kind or ("Datatype" if str(node).startswith(str(XSD)) else "Unknown")


def source_key(source: Mapping[str, Any]) -> tuple:
    """A typed retrieval source (``ontology_context_retrieval``: link — mention id, link id —, or configured —
    configured term id, role) as a hashable key: the provenance unit retrieval and expansion carry."""
    return tuple(sorted(source.items()))


def anchor_sources(keys) -> List[dict]:
    """The typed sources of ``keys`` (``source_key``), each once, in a canonical order."""
    return [dict(key) for key in sorted(set(keys))]


def entity_provenance(entity: Mapping[str, Any]) -> set:
    """The typed source keys (``source_key``) that reach an entity (its ``anchor_sources``)."""
    return {source_key(source) for source in entity["anchor_sources"]}


def context_entity(graph, iri: str, distance: int, provenance, annotations: bool = True) -> ContextEntity:
    """One ``ContextEntity``: its qname, its kind from the graph, its annotations
    (left empty when ``annotations`` is False) and where the anchors reach it:
    ``provenance``, the typed source keys (``source_key``) of the retrieval anchors
    (``anchor_sources``: a configured term reaches an entity without a mention; a
    small ontology's vocabulary entity is reached by none)."""
    node = URIRef(iri)
    return {
        "iri": iri, "qname": qname(graph, node), "kind": entity_kind(graph, node),
        **{field: entity_annotations(graph, node, predicates) if annotations else []
           for field, predicates in _ANNOTATIONS},
        "distance": distance, "anchor_sources": anchor_sources(provenance),
    }


def retrieve_context(
    graph,
    anchors: Mapping[str, Sequence],
    *,
    max_hops: int = CONTEXT_MAX_HOPS,
    max_entities: int = CONTEXT_MAX_ENTITIES,
    max_facts: int = CONTEXT_MAX_FACTS,
) -> Tuple[List[ContextEntity], List[dict], dict]:
    """The schema facts within ``max_hops`` of ``anchors`` (IRI -> its typed
    source keys, ``source_key``), kept by priority up to the budget.

    Walks from each anchor separately (an instance anchor with its classes),
    so every entity keeps its smallest distance and the union of the anchors
    that reach it. Superclasses and
    superproperties are walked like any neighbour; direct subclasses are not
    walked further. A fact is kept only if it and the entities it names fit
    the budget, so every IRI a kept fact names is a context entity. Returns
    entities, facts (without ``fact_id``) and the truncation record.
    """
    anchor_iris = set(anchors)
    ancestors = {str(node) for iri in anchors for predicate in (RDFS.subClassOf, RDFS.subPropertyOf)
                 for node in hierarchy_closure(graph, URIRef(iri), predicate)}
    # An anchor that is an instance: its classes and their superclasses say which properties apply to it.
    ancestors |= {str(node) for iri in anchors for cls in domain_types(graph, URIRef(iri))
                  for node in hierarchy_closure(graph, cls, RDFS.subClassOf)}
    ancestors -= anchor_iris
    reach: Dict[str, list] = {}
    candidates: Dict[tuple, dict] = {}
    too_deep: set = set()  # facts left out because their class expression exceeds CONTEXT_MAX_EXPRESSION_DEPTH
    for anchor, sources in sorted(anchors.items()):
        # An instance anchor (a configured target node) is walked together with its classes, from
        # distance 0: what applies to it is what applies to them, within the same hops as a class anchor.
        types = [str(cls) for cls in domain_types(graph, URIRef(anchor))]
        distances, leaves, frontier = {anchor: 0, **dict.fromkeys(types, 0)}, set(), [anchor, *types]
        for distance in range(max_hops + 1):
            next_frontier = []
            for iri in sorted(frontier):
                entry = reach.setdefault(iri, [distance, set()])
                entry[0] = min(entry[0], distance)
                entry[1].update(sources)
                if distance == max_hops or iri in leaves:
                    continue
                node = URIRef(iri)
                for kind, subject, predicate, obj in _node_relations(graph, node, iri in anchor_iris,
                                                                     iri in ancestors):
                    problems = []
                    expression = None if isinstance(obj, URIRef) else class_expression(graph, obj, problems=problems)
                    if not isinstance(obj, URIRef) and not isinstance(expression, dict):
                        if any(handler == "EXPRESSION_DEPTH" for handler, _ in problems):
                            too_deep.add((str(subject), str(predicate), str(obj)))
                        continue
                    fact = {"kind": kind, "subject": str(subject), "predicate": str(predicate),
                            "object": str(obj) if isinstance(obj, URIRef) else None,
                            "expression": expression, "distance": distance}
                    key = (fact["subject"], fact["predicate"],
                           fact["object"] or json.dumps(expression, sort_keys=True))
                    if key not in candidates or candidates[key]["distance"] > distance:
                        candidates[key] = fact
                    for named in sorted(fact_iris(fact) - set(distances)):
                        distances[named] = distance + 1
                        next_frontier.append(named)
                        if kind == "SUBCLASS_OF" and obj == node:
                            leaves.add(named)
            frontier = next_frontier

    for fact in candidates.values():
        fact["priority"] = _priority(fact, anchor_iris, ancestors)
    included, kept, omitted = set(anchor_iris), [], []
    for fact in sorted(candidates.values(), key=_fact_order):
        new = fact_iris(fact) - included
        if len(kept) < max_facts and len(included) + len(new) <= max_entities:
            kept.append(fact)
            included |= new
        else:
            omitted.append(fact)
    named = anchor_iris.union(*(fact_iris(fact) for fact in candidates.values()))

    entities = [context_entity(graph, iri, reach[iri][0], reach[iri][1])
                for iri in sorted(included, key=lambda iri: (reach[iri][0], iri))]
    truncation = {
        "omitted_entities": len(named - included),
        "omitted_facts": len(omitted) + len(too_deep),
        "omitted_priorities": [p for p in CONTEXT_PRIORITIES if any(f["priority"] == p for f in omitted)],
    }
    return entities, kept, truncation


# How many vocabulary entities may be added beyond the walk around the anchors (a SAFETY CAP since
# The mention-level policy decides how many each mention needs, and need not fill it).
CONTEXT_VOCABULARY_BUDGET = CONTEXT_MAX_ENTITIES

VOCABULARY_POLICY_VERSION = "mention-adaptive-vocabulary/1"
# Mention states, in the order their alternatives are served (most uncertain first).
MENTION_STATES = ("UNRESOLVED", "KIND_CONFLICT", "AMBIGUOUS", "WEAK_SUPPORT", "GROUNDED_EXACT")


@dataclass(frozen=True)
class VocabularyPolicy:
    """How the Initial Context's vocabulary evidence is chosen when the ontology does not fit the budget.

    ``per_mention`` (default): each mention of the constraint gets alternatives according to its LINKING STATE, read
    deterministically from the linking result and the Linker's recorded retrieval order — never from a model:

    * ``UNRESOLVED``     no active ``linked`` link (no_link, or no decision): ``unresolved`` alternatives;
    * ``KIND_CONFLICT``  linked to a term whose entity types the mention's expected kind does not allow (the Linker may
                         take an exact name across kinds): ``conflict``;
    * ``AMBIGUOUS``      its retrieval found several EXACT matches: every other exact match (protected, beyond the
                         quota) plus ``ambiguous``;
    * ``WEAK_SUPPORT``   linked to a candidate that is not an exact match of the mention (lexical / semantic evidence
                         only): ``weak``;
    * ``GROUNDED_EXACT`` linked to its single exact match, kind-compatible: ``grounded`` (an exact name is a strong
                         lexical fact, not proof of meaning: one alternative by default, not zero).

    Alternatives are each mention's own retrieval order (the Linker's fused rank when recorded), minus the linked URI and
    everything already in the context; served round robin, most uncertain state first, one per mention per turn, each
    mention up to its quota, deduplicated by IRI across mentions, until every quota is met or the ``budget`` safety cap
    is reached. Quotas are a deliberate selection (``withheld_by_policy``), not a cut; only alternatives a quota
    admits but the cap leaves out are a truncation (``omitted``). The default quotas are the preregistered fallback: the
    development-partition grid (144 quota sets, per case and per constraint) found no set that justified a change
    (recorded retrieval measurements).

    ``fixed``: every mention's alternatives (unlinked mentions first), round robin, up to ``budget``.
    """

    mode: str = "per_mention"
    budget: int = CONTEXT_VOCABULARY_BUDGET
    unresolved: int = 8
    conflict: int = 8
    ambiguous: int = 3
    weak: int = 3
    grounded: int = 1

    def __post_init__(self):
        if self.mode not in ("per_mention", "fixed"):
            raise ValueError(f"vocabulary policy mode must be per_mention or fixed, not {self.mode!r}")
        if any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in (
                self.budget, self.unresolved, self.conflict, self.ambiguous, self.weak, self.grounded)):
            raise ValueError("vocabulary policy budget and quotas are integers >= 0")

    def quota(self, state: str) -> int:
        return {"UNRESOLVED": self.unresolved, "KIND_CONFLICT": self.conflict, "AMBIGUOUS": self.ambiguous,
                "WEAK_SUPPORT": self.weak, "GROUNDED_EXACT": self.grounded}[state]

    def record(self) -> dict:
        return {"version": VOCABULARY_POLICY_VERSION, "mode": self.mode, "budget": self.budget,
                "quotas": {s: self.quota(s) for s in MENTION_STATES}}


def small_vocabulary(terms, max_entities: int = CONTEXT_MAX_ENTITIES) -> List[str]:
    """The full IRIs of every class and property of the ontology (``ontology_terms``) when they all fit the entity
    budget, else none. The former rule, kept for comparison (``adaptive_vocabulary`` replaces it)."""
    iris = sorted({term["full_iri"] for term in terms or [] if term.get("full_iri")})
    return iris if iris and len(iris) <= max_entities else []


def _recorded_orders(linking_result) -> Dict[str, Tuple[List[str], set]]:
    """mention -> (the Linker's kept URIs in fused-rank order, its exact URIs), from the linking result's
    ``retrieval_order`` (recorded by the hybrid runner): the order itself, not rebuilt."""
    out = {}
    for record in linking_result.get("retrieval_order") or ():
        kept = sorted(record["kept"], key=lambda entry: entry["fused_rank"])
        out[record["mention_id"]] = ([entry["uri"] for entry in kept],
                                     {entry["uri"] for entry in kept if entry["exact"]})
    return out


def _approximated_orders(linking_result) -> Dict[str, Tuple[List[str], set]]:
    """mention -> (an approximation of the Linker's order, its exact URIs) from the persisted evidence, for a result
    without ``retrieval_order`` (no hybrid retrieval, or older evidence). Exact matches first, tied
    at the same rank, then Reciprocal Rank Fusion of the lexical ranking and the per-representation cosine rankings
    with the fusion policy each semantic signal names (``+fusion:<vector_fusion>/k<rrf_k>``;
    ``LinkerHybridPolicy`` defaults for evidence without it). APPROXIMATED: the evidence keeps only the
    retained candidates, so their channel ranks are recomputed within that set."""
    exact: Dict[str, set] = {}
    channels: Dict[str, Dict[str, Dict[str, float]]] = {}  # mention -> channel -> uri -> score
    policies: Dict[str, Tuple[str, int]] = {}             # mention -> (vector_fusion, rrf_k) its signals declare
    for record in linking_result.get("evidence", []):
        mention_id = record.get("mention_id")
        if not mention_id:
            continue
        if record.get("kind") == "lexical_match":
            exact.setdefault(mention_id, set()).add(record["uri"])
        elif record.get("kind") == "retrieval_signal" and record.get("score") is not None:
            method = record.get("method") or "lexical"
            if method == "semantic":
                found = re.search(r"\+repr:([A-Za-z_]+)\+", record.get("method_version") or "")
                method = f"semantic:{found.group(1) if found else 'any'}"
                declared = re.search(r"\+fusion:([a-z]+)/k(\d+)", record.get("method_version") or "")
                if declared:
                    policies[mention_id] = (declared.group(1), int(declared.group(2)))
            slot = channels.setdefault(mention_id, {}).setdefault(method, {})
            slot[record["uri"]] = max(slot.get(record["uri"], float(record["score"])), float(record["score"]))

    from text2shacl.ontology.retrieval.hybrid import LinkerHybridPolicy
    default = LinkerHybridPolicy()   # For evidence that names no policy

    def fused(lists: Dict[str, List[str]], rrf_k: int) -> Dict[str, float]:
        scores: Dict[str, float] = {}
        for uris in lists.values():
            for rank, uri in enumerate(uris, start=1):
                scores[uri] = scores.get(uri, 0.0) + 1.0 / (rrf_k + rank)
        return scores

    def ranking(scores: Dict[str, float]) -> List[str]:
        return sorted(scores, key=lambda u: (-scores[u], u))

    out = {}
    for mention_id in set(exact) | set(channels):
        vector_fusion, rrf_k = policies.get(mention_id, (default.vector_fusion, default.rrf_k))
        methods = channels.get(mention_id, {})
        vectors = {m: ranking(v) for m, v in methods.items() if m.startswith("semantic:")}
        lists = {m: ranking(v) for m, v in methods.items() if not m.startswith("semantic:")}
        if vectors and vector_fusion == "flat":
            lists.update(vectors)
        elif vectors and vector_fusion == "grouped":
            lists["semantic"] = ranking(fused(vectors, rrf_k))
        elif vectors:  # max: each term by its best representation rank
            best: Dict[str, int] = {}
            for uris in vectors.values():
                for rank, uri in enumerate(uris, start=1):
                    best[uri] = min(best.get(uri, rank), rank)
            lists["semantic"] = sorted(best, key=lambda u: (best[u], u))
        scores = fused(lists, rrf_k)
        exacts = sorted(exact.get(mention_id, ()), key=lambda u: (-scores.get(u, 0.0), u))
        out[mention_id] = (exacts + [u for u in ranking(scores) if u not in set(exacts)], set(exacts))
    return out


def mention_retrieval_orders(linking_result) -> Tuple[Dict[str, Tuple[List[str], set]], str]:
    """Per mention, (its retrieval order, its exact URIs), and the source of the order: ``linker_fused_rank`` (the
    recorded order, ``retrieval_order``) or ``approximated_from_evidence`` (older results / non-hybrid runs); a
    mention the record does not cover falls back to the approximation."""
    if not linking_result:
        return {}, "none"
    approximated = _approximated_orders(linking_result)
    recorded = _recorded_orders(linking_result)
    if not recorded:
        return approximated, "approximated_from_evidence" if approximated else "none"
    return {**approximated, **recorded}, "linker_fused_rank"


def mention_states(linking_result, orders) -> Dict[str, str]:
    """mention -> its state (``VocabularyPolicy``), from the active links, the mentions' expected kinds and the
    exact URIs of each mention's retrieval: deterministic, no model, never the gold."""
    from text2shacl.ontology.retrieval.candidates import kind_allows
    kinds = {m["mention_id"]: m.get("expected_kind", "UNKNOWN") for m in linking_result.get("mentions") or ()}
    links = {link["mention_id"]: link for link in linking_result.get("links") or ()
             if link.get("status", "active") == "active"}
    states = {}
    for mention_id in sorted(set(kinds) | set(orders) | set(links)):
        link = links.get(mention_id) or {}
        exacts = orders.get(mention_id, ([], set()))[1]
        if link.get("outcome") != "linked" or not link.get("uri"):
            states[mention_id] = "UNRESOLVED"
        elif link.get("entity_types") and not kind_allows(kinds.get(mention_id, "UNKNOWN"), link["entity_types"]):
            states[mention_id] = "KIND_CONFLICT"
        elif len(exacts) >= 2:
            states[mention_id] = "AMBIGUOUS"
        elif link["uri"] in exacts:
            states[mention_id] = "GROUNDED_EXACT"
        else:
            states[mention_id] = "WEAK_SUPPORT"
    return states


def _mention_order(linking_result) -> Dict[str, int]:
    """The mentions' own order (span order in a result; else by id), for deterministic tie-breaking."""
    ids = [m["mention_id"] for m in linking_result.get("mentions") or ()]
    return {mention_id: n for n, mention_id in enumerate(ids)}


def retrieval_alternatives(linking_result, exclude=()) -> List[str]:
    """The candidates the Linker's retrieval already found for the constraint's mentions, minus ``exclude`` and each
    mention's linked URI, most relevant first: per mention its retrieval order (``mention_retrieval_orders``: the
    Linker's recorded fused rank, or the approximation from the evidence for results without it); mentions left
    unlinked first, then the alternatives of linked mentions; one per mention in turn (round robin). No new search:
    the same retrieval, reused. (The order used by ``VocabularyPolicy(mode="fixed")``.)"""
    orders, _ = mention_retrieval_orders(linking_result)
    if not orders:
        return []
    linked = {link["mention_id"]: link for link in linking_result.get("links", [])}
    excluded = set(exclude)
    ranked: Dict[str, List[str]] = {}
    for mention_id, (order, _) in orders.items():
        link = linked.get(mention_id) or {}
        chosen = link.get("uri") if link.get("outcome") == "linked" else None
        ranked[mention_id] = [u for u in order if u != chosen and u not in excluded]

    def unlinked_first(mention_id):
        link = linked.get(mention_id) or {}
        return (link.get("outcome") == "linked", mention_id)
    out, seen = [], set()
    queues = [ranked[m] for m in sorted(ranked, key=unlinked_first)]
    while any(queues):
        for queue in queues:
            while queue:
                uri = queue.pop(0)
                if uri not in seen:
                    seen.add(uri)
                    out.append(uri)
                    break
    return out


def mention_alternatives(linking_result, exclude=(), policy: Optional[VocabularyPolicy] = None,
                         report: Optional[dict] = None) -> List[str]:
    """The ``per_mention`` selection (``VocabularyPolicy``): each mention's alternatives up to its state's quota,
    most uncertain states first, round robin, deduplicated by IRI, within ``policy.budget``. ``report`` receives the
    policy record, the order source, per mention its state / quota / protected / admitted / included / cut by the
    budget, and the totals ``omitted`` (admitted by a quota, left out by the cap: a truncation) and
    ``withheld_by_policy`` (beyond a quota: the policy's selection)."""
    policy = policy or VocabularyPolicy()
    orders, source = mention_retrieval_orders(linking_result)
    states = mention_states(linking_result or {}, orders) if orders else {}
    linked = {link["mention_id"]: link for link in (linking_result or {}).get("links", [])}
    excluded = set(exclude)
    position = _mention_order(linking_result or {})
    mentions = sorted(orders, key=lambda m: (MENTION_STATES.index(states[m]), position.get(m, len(position)), m))
    queues, protected, quota = {}, {}, {}
    for mention_id in mentions:
        link = linked.get(mention_id) or {}
        chosen = link.get("uri") if link.get("outcome") == "linked" else None
        order, exacts = orders[mention_id]
        queue = [u for u in order if u != chosen and u not in excluded]
        protected[mention_id] = [u for u in queue if u in exacts] if states[mention_id] == "AMBIGUOUS" else []
        queues[mention_id] = [u for u in queue if u not in set(protected[mention_id])]
        quota[mention_id] = policy.quota(states[mention_id])
    out, seen = [], set(excluded)
    taken = {m: 0 for m in mentions}
    included = {m: 0 for m in mentions}
    guarded = {m: 0 for m in mentions}      # protected alternatives this mention contributed (not already present)

    def add(mention_id, uri) -> bool:
        if uri in seen:
            return False
        seen.add(uri)
        if len(out) < policy.budget:
            out.append(uri)
            included[mention_id] += 1
        return True
    for mention_id in mentions:                       # protected exact alternatives first (never behind a scored one)
        for uri in protected[mention_id]:
            if add(mention_id, uri):
                guarded[mention_id] += 1
    progress = True
    while progress:
        progress = False
        for mention_id in mentions:
            queue = queues[mention_id]
            while queue and taken[mention_id] < quota[mention_id]:
                uri = queue.pop(0)
                if add(mention_id, uri):
                    taken[mention_id] += 1
                    progress = True
                    break
    if report is not None:
        per = []
        for mention_id in mentions:
            per.append({"mention_id": mention_id, "state": states[mention_id], "quota": quota[mention_id],
                        "protected": len(protected[mention_id]), "included": included[mention_id],
                        "admitted": guarded[mention_id] + taken[mention_id],
                        # a protected alternative another mention already contributed is shared, not cut
                        "cut_by_budget": guarded[mention_id] + taken[mention_id] - included[mention_id]})
        report.update({"policy": policy.record(), "order_source": source, "mentions": per,
                       "omitted": sum(p["cut_by_budget"] for p in per),
                       # alternatives each mention's quota left unoffered (a selection, not a cut)
                       "withheld_by_policy": sum(len(queues[m]) for m in mentions)})
    return out


def adaptive_vocabulary(terms, present, *, linking_result=None, budget: Optional[int] = None,
                        report: Optional[dict] = None,
                        policy: Optional[VocabularyPolicy] = None) -> List[Tuple[str, str]]:
    """Vocabulary evidence beyond the walk: ``(iri, reason)``.

    The whole vocabulary (every class and property) when it fits the budget (``whole_vocabulary``, the small-ontology
    case, unchanged); otherwise the Linker's retrieval alternatives for this constraint's mentions
    (``retrieval_alternative``), which the walk did not reach, chosen by ``policy`` (``VocabularyPolicy``; default
    ``per_mention``: by each mention's linking state, possibly none) within the ``budget`` safety cap (``budget``
    overrides ``policy.budget``) — never the whole of a large ontology, never a new search. Evidence, never a term to
    use. ``report`` (a dict, optional) receives ``omitted``, the alternatives the cap left out (never a silent
    cut), and for ``per_mention`` the selection itself (``mention_alternatives``)."""
    import dataclasses as _dataclasses
    policy = policy or VocabularyPolicy()
    if budget is not None and budget != policy.budget:
        policy = _dataclasses.replace(policy, budget=budget)
    present = set(present)
    iris = sorted({term["full_iri"] for term in terms or [] if term.get("full_iri")})
    if iris and len(iris) <= policy.budget:
        if report is not None:
            report["omitted"] = 0
            report["mode"] = "whole_vocabulary"
        return [(iri, "whole_vocabulary") for iri in iris if iri not in present]
    if policy.mode == "fixed":
        alternatives = retrieval_alternatives(linking_result, exclude=present)
        if report is not None:
            report["omitted"] = max(0, len(alternatives) - policy.budget)
            report["mode"] = "fixed"
            report["policy"] = policy.record()
        return [(iri, "retrieval_alternative") for iri in alternatives[:policy.budget]]
    selection: dict = {}
    alternatives = mention_alternatives(linking_result, exclude=present, policy=policy, report=selection)
    if report is not None:
        report.update(selection)
        report.setdefault("omitted", 0)
        report["mode"] = "per_mention"
    return [(iri, "retrieval_alternative") for iri in alternatives]


@dataclass(frozen=True)
class RetrievedContext:
    """One constraint's initial evidence: the canonical retrieval anchors (every URI and its sources) and the
    OntologyContext record retrieval wrote (entities, facts, the anchor and unlinked mention records)."""

    anchors: List[ContextRetrievalAnchor]
    context: dict


def retrieve_constraint_context(*, context_seed: ConstraintContextSeed,
                                configured_seeds: Sequence[ConfiguredContextSeed] = (), graph, terms=None,
                                max_hops: int = CONTEXT_MAX_HOPS, max_entities: int = CONTEXT_MAX_ENTITIES,
                                max_facts: int = CONTEXT_MAX_FACTS, target_selection=None,
                                linking_result=None,
                                vocabulary_budget: Optional[int] = None) -> RetrievedContext:
    """The evidence around one constraint's retrieval anchors, from the run's ontology resources (``graph``,
    ``terms`` = ``ontology_graph``, ``ontology_terms``). The record keeps the canonical anchors
    (``retrieval_anchors``) and each entity the sources that reach it (``anchor_sources``); its status (READY /
    PARTIAL / NO_ANCHORS) is diagnostic only. ``vocabulary_budget`` defaults to the entity budget (``max_entities``),
    the bound the former ``small_vocabulary`` used."""
    if vocabulary_budget is None:
        vocabulary_budget = max_entities
    anchors = context_retrieval_anchors(context_seed=context_seed, configured_seeds=configured_seeds,
                                       target_selection=target_selection)
    sources = {anchor["uri"]: [source_key(source) for source in anchor["sources"]] for anchor in anchors}
    entities, facts, truncation = retrieve_context(graph, sources, max_hops=max_hops, max_entities=max_entities,
                                                   max_facts=max_facts)
    # Vocabulary evidence beyond the walk (adaptive_vocabulary): a small ontology whole, else the Linker's
    # retrieval alternatives for this constraint, within the budget — appended after the retrieved entities (beyond
    # the hops, reached by no source, no fact claimed): evidence, never a term to use.
    present = {entity["iri"] for entity in entities}
    vocabulary_report: dict = {}
    entities += [context_entity(graph, iri, max_hops + 1, set())
                 for iri, reason in adaptive_vocabulary(terms, present, linking_result=linking_result,
                                                        budget=vocabulary_budget, report=vocabulary_report)
                 if reason == "whole_vocabulary" or (URIRef(iri), None, None) in graph]
    anchor_mentions, unlinked = initial_context_mentions(context_seed)
    constraint_id = context_seed["constraint_id"]
    status = "NO_ANCHORS" if not anchors else "PARTIAL" if unlinked else "READY"
    context = {"constraint_id": constraint_id, "status": status,
               "reason": "no_resolved_anchors" if status == "NO_ANCHORS" else None,
               "retrieval_anchors": copy.deepcopy(anchors), "anchor_mentions": anchor_mentions,
               "unresolved_mentions": unlinked, "entities": entities,
               "facts": [{"fact_id": f"{constraint_id}.F{n}", **fact} for n, fact in enumerate(facts, start=1)],
               "truncated": bool(truncation["omitted_entities"] or truncation["omitted_facts"]
                                 or vocabulary_report.get("omitted")),
               # vocabulary alternatives the budget left out are Initial Context entities left
               # out — counted in omitted_entities, so the evidence.incomplete notice reaches every model reader —
               # and also named apart (present only when > 0: an uncut context is unchanged)
               "truncation": {**truncation,
                              "omitted_entities": truncation["omitted_entities"] + vocabulary_report.get("omitted", 0),
                              **({"omitted_vocabulary_alternatives": vocabulary_report["omitted"]}
                                 if vocabulary_report.get("omitted") else {})}}
    return RetrievedContext(anchors, context)
