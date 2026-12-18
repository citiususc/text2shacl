"""Deterministic textual representations of ontology terms, for embedding: up to three per eligible term.

    reps = build_term_representations(catalog, graph)
    reps.records                 # TermRepresentation(uri, kind, representation, text, provenance), sorted
    reps.eligibility[uri]        # Eligibility(eligible, kind, reason): every catalog entity has one

Three independent representations (never one enriched text mixing everything):

* ``lexical``      how the term is NAMED: its primary name, then its other labels, aliases and derived names
                   (local name, split local name);
* ``descriptive``  what the ontology SAYS it means: its definitions / comments / descriptions and scope notes;
* ``structural``   where it SITS in the ontology: its kind, types, super-terms, domains and ranges, restrictions,
                   associated properties, scheme membership.

A term only gets the representations for which the ontology holds valid information (no empty text, ever: a term
without a definition has no descriptive representation). Nothing is invented — no model, no paraphrase, no
translation; only what the catalog and the graph assert, rendered by fixed templates (``TEMPLATE_VERSION``). The
benchmark's snippets, gold shapes and cases are never read here.

Language policy (``LANGUAGE_POLICY``): only literals tagged English (``en``, ``en-*``) or untagged are used: Text2SHACL's
requirements are written in English and several ontologies carry dozens of languages (DBpedia, EU tables); mixing
them would dilute every vector. A term whose only names are in other languages is still named by its derived names.

Eligibility (``INCLUSION_VERSION``), deterministic and from the ontology only — catalog membership is NOT
eligibility:

* classes, object / datatype / annotation properties and generic RDF properties: eligible;
* individuals: eligible only with an explicit semantic function in the schema — a ``skos:Concept`` (typed so, or
  ``skos:inScheme`` a scheme), a member of an ``owl:oneOf`` enumeration, or the value of an ``owl:hasValue``
  restriction; every other individual is not vectorized (it stays retrievable by the exact and lexical channels);
* ``undeclared`` terms (used, never declared) and datatypes: not vectorized (datatypes are resolved
  deterministically); blank nodes are never terms (restrictions on blank nodes only feed the structural text of the
  named term they describe).

Opaque identifiers: when a term has an English/untagged label, derived names that are codes (``CHEBI_36371``) are
left out of its lexical text (they name nothing a requirement says); without a label they stay (the only name).

Bounds: structural lists show at most ``MAX_ITEMS`` related terms each, in name order, and say how many were left out
("(+N more)", ``text2shacl.text.bounds.bounded_join``); definitions are never cut. Read-only on its inputs.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS, SKOS

from text2shacl.text.bounds import bounded_join

TEMPLATE_VERSION = "term-representations/1"
LANGUAGE_POLICY = "en-or-untagged/1"
INCLUSION_VERSION = "vector-eligibility/1"
REPRESENTATIONS = ("lexical", "descriptive", "structural")
MAX_ITEMS = 10
MAX_ALTERNATIVE_NAMES = 8

PROPERTY_TYPES = ("object_property", "datatype_property", "annotation_property", "rdf_property")
_KIND_LABEL = {"object_property": "Object property", "datatype_property": "Datatype property",
               "annotation_property": "Annotation property", "rdf_property": "Property"}
# Descriptive annotations besides the catalog's definitions (rdfs:comment, skos:definition, dcterms:description):
# scope notes and general notes; never editorial / change / history notes (internal metadata).
_DESCRIPTIVE_ANNOTATIONS = (str(SKOS.scopeNote), str(SKOS.note))
_WHITESPACE = re.compile(r"\s+")
# A local name that is a code: letters then (optionally "_" / " " / ":") at least three digits.
_OPAQUE = re.compile(r"[A-Za-z]{1,12}[_ :]?\d{3,}")


@dataclass(frozen=True)
class Eligibility:
    eligible: bool
    kind: Optional[str]          # class | property | individual (eligible terms); None otherwise
    reason: str


@dataclass(frozen=True)
class TermRepresentation:
    uri: str
    kind: str
    representation: str          # lexical | descriptive | structural
    text: str
    provenance: Tuple[Tuple[str, str], ...]   # (field or predicate, value) pairs the text was built from


@dataclass(frozen=True)
class TermRepresentations:
    records: Tuple[TermRepresentation, ...]
    eligibility: Mapping[str, Eligibility]
    template_version: str = TEMPLATE_VERSION
    language_policy: str = LANGUAGE_POLICY
    inclusion_version: str = INCLUSION_VERSION

    def contract(self) -> Dict[str, str]:
        return {"template_version": self.template_version, "language_policy": self.language_policy,
                "inclusion_version": self.inclusion_version}


def _clean(text: str) -> str:
    return _WHITESPACE.sub(" ", str(text)).strip()


def english(annotation: Mapping) -> bool:
    """The language policy: an English-tagged or untagged literal."""
    if annotation.get("value_kind", "literal") != "literal":
        return False
    language = (annotation.get("language") or "").lower()
    return language == "" or language == "en" or language.startswith("en-")


def _unique(values: Iterable[str]) -> List[str]:
    seen, out = set(), []
    for value in values:
        value = _clean(value)
        key = value.casefold()
        if value and key not in seen:
            seen.add(key)
            out.append(value)
    return out


def _derived(entity: Mapping) -> List[str]:
    # split local name first (readable), then the local name itself.
    order = {"split_local_name": 0, "local_name": 1}
    return [d["value"] for d in sorted(entity["derived_names"], key=lambda d: (order.get(d["method"], 2), d["value"]))]


def primary_name(entity: Mapping) -> Optional[str]:
    """The first English/untagged label (catalog order), else the split local name, else the local name."""
    names = _unique([a["value"] for a in entity["labels"] if english(a)] + _derived(entity))
    return names[0] if names else None


def _fallback_name(uri: str) -> str:
    local = re.split(r"[#/:]", uri.rstrip("#/"))[-1] or uri
    return _clean(re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", local).replace("_", " "))


class _Graph:
    """The structural facts the templates read, indexed once (IRIs only; blank nodes decoded where they state a
    union, an enumeration or a restriction)."""

    def __init__(self, graph: Graph):
        self.graph = graph
        self.domain_of: Dict[str, Set[str]] = defaultdict(set)
        self.range_of: Dict[str, Set[str]] = defaultdict(set)
        for predicate, index in ((RDFS.domain, self.domain_of), (RDFS.range, self.range_of)):
            for prop, value in graph.subject_objects(predicate):
                if isinstance(prop, URIRef):
                    for cls in self.named_members(value):
                        index[cls].add(str(prop))
        self.one_of: Dict[str, Set[str]] = defaultdict(set)      # individual -> enumerated classes
        for cls, head in graph.subject_objects(OWL.oneOf):
            for member in self.list_items(head):
                if isinstance(member, URIRef):
                    self.one_of[str(member)].add(str(cls) if isinstance(cls, URIRef) else "")
        self.has_value: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)  # individual -> (property, class)
        for restriction, value in graph.subject_objects(OWL.hasValue):
            if isinstance(value, URIRef):
                prop = graph.value(restriction, OWL.onProperty)
                owners = [str(c) for c in graph.subjects(RDFS.subClassOf, restriction) if isinstance(c, URIRef)]
                owners += [str(c) for c in graph.subjects(OWL.equivalentClass, restriction) if isinstance(c, URIRef)]
                for owner in owners or [""]:
                    self.has_value[str(value)].add((str(prop) if isinstance(prop, URIRef) else "", owner))
        self.concepts = {str(s) for s in graph.subjects(RDF.type, SKOS.Concept) if isinstance(s, URIRef)}
        self.concepts |= {str(s) for s in graph.subjects(SKOS.inScheme, None) if isinstance(s, URIRef)}

    def list_items(self, head, limit: int = 10000) -> List:
        items, node, seen = [], head, set()
        while node is not None and node != RDF.nil and node not in seen and len(items) < limit:
            seen.add(node)
            first = self.graph.value(node, RDF.first)
            if first is None:
                break
            items.append(first)
            node = self.graph.value(node, RDF.rest)
        return items

    def named_members(self, node) -> List[str]:
        """A named class, or the named members of a union (one level): what a domain / range names."""
        if isinstance(node, URIRef):
            return [str(node)]
        if isinstance(node, BNode):
            head = self.graph.value(node, OWL.unionOf)
            if head is not None:
                return [str(m) for m in self.list_items(head) if isinstance(m, URIRef)]
        return []

    def named(self, subject: str, predicate) -> List[str]:
        return sorted({str(o) for o in self.graph.objects(URIRef(subject), predicate) if isinstance(o, URIRef)})

    def restrictions(self, cls: str) -> List[Tuple[str, str, Optional[str]]]:
        """(property, operator, filler or value) of the restrictions a class is a subclass of / equivalent to,
        directly or as an operand of an intersection."""
        nodes = []
        for predicate in (RDFS.subClassOf, OWL.equivalentClass):
            for obj in self.graph.objects(URIRef(cls), predicate):
                if isinstance(obj, BNode):
                    nodes.append(obj)
                    head = self.graph.value(obj, OWL.intersectionOf)
                    if head is not None:
                        nodes += [m for m in self.list_items(head) if isinstance(m, BNode)]
        found = set()
        for node in nodes:
            prop = self.graph.value(node, OWL.onProperty)
            if not isinstance(prop, URIRef):
                continue
            for predicate, operator in ((OWL.someValuesFrom, "some"), (OWL.allValuesFrom, "only"),
                                        (OWL.hasValue, "value"), (OWL.onClass, "of")):
                filler = self.graph.value(node, predicate)
                if isinstance(filler, (URIRef, Literal)):
                    found.add((str(prop), operator, str(filler)))
            for predicate, operator in ((OWL.cardinality, "exactly"), (OWL.qualifiedCardinality, "exactly"),
                                        (OWL.minCardinality, "at least"), (OWL.minQualifiedCardinality, "at least"),
                                        (OWL.maxCardinality, "at most"), (OWL.maxQualifiedCardinality, "at most")):
                number = self.graph.value(node, predicate)
                if isinstance(number, Literal):
                    found.add((str(prop), operator, str(number)))
        return sorted(found)


def eligibility(entity: Mapping, facts: _Graph) -> Eligibility:
    types = set(entity["entity_types"])
    if "class" in types:
        return Eligibility(True, "class", "class")
    if types & set(PROPERTY_TYPES):
        return Eligibility(True, "property", sorted(types & set(PROPERTY_TYPES))[0])
    if "individual" in types:
        uri = entity["uri"]
        if uri in facts.concepts:
            return Eligibility(True, "individual", "skos_concept")
        if uri in facts.one_of:
            return Eligibility(True, "individual", "owl_one_of_member")
        if uri in facts.has_value:
            return Eligibility(True, "individual", "owl_has_value")
        return Eligibility(False, None, "individual_without_schema_function")
    if "datatype" in types:
        return Eligibility(False, None, "datatype")
    return Eligibility(False, None, "undeclared" if "undeclared" in types else "other")


def build_term_representations(catalog, graph: Graph) -> TermRepresentations:
    """Every eligible catalog entity's representations (see the module docstring), and every entity's eligibility.
    Records sorted by (uri, representation order)."""
    facts = _Graph(graph)
    entities = {uri: catalog[uri] for uri in catalog}
    names: Dict[str, str] = {}

    def name(uri: str) -> str:
        if uri not in names:
            entity = entities.get(uri)
            names[uri] = (primary_name(entity) if entity is not None else None) or _fallback_name(uri)
        return names[uri]

    def names_of(uris: Iterable[str]) -> List[str]:
        return sorted({name(u) for u in uris if u}, key=lambda n: (n.casefold(), n))

    records: List[TermRepresentation] = []
    table: Dict[str, Eligibility] = {}
    for uri in sorted(entities):
        entity = entities[uri]
        decision = eligibility(entity, facts)
        table[uri] = decision
        if not decision.eligible:
            continue
        kind = decision.kind
        # lexical
        labels = [a["value"] for a in entity["labels"] if english(a)]
        aliases = [a["value"] for a in entity["aliases"] if english(a)]
        derived = _derived(entity)
        if labels and any(_OPAQUE.fullmatch(d) for d in derived):
            derived = []  # an opaque identifier (CHEBI_36371, CHEMINF 000107) names nothing a requirement says
        lexical_names = _unique(labels + aliases + derived)
        if lexical_names:
            head, others = lexical_names[0], lexical_names[1:]
            text = head if not others else f"{head}; also: {bounded_join(others, MAX_ALTERNATIVE_NAMES, '; ')}"
            provenance = tuple([("label", v) for v in labels] + [("alias", v) for v in aliases]
                               + [("derived_name", v) for v in derived])
            records.append(TermRepresentation(uri, kind, "lexical", text, provenance))
        # descriptive
        definitions = [a["value"] for a in entity["definitions"] if english(a)]
        notes = [a["value"] for a in entity["annotations"] if a["predicate"] in _DESCRIPTIVE_ANNOTATIONS and english(a)]
        descriptive = _unique(definitions + notes)
        if descriptive:
            records.append(TermRepresentation(uri, kind, "descriptive", " ".join(
                d if d.endswith((".", "!", "?")) else d + "." for d in descriptive),
                tuple([("definition", v) for v in definitions] + [("note", v) for v in notes])))
        # structural
        lines, provenance = _structural(uri, entity, kind, facts, name, names_of)
        if lines:
            records.append(TermRepresentation(uri, kind, "structural", " ".join(lines), provenance))
    order = {r: n for n, r in enumerate(REPRESENTATIONS)}
    records.sort(key=lambda r: (r.uri, order[r.representation]))
    # the module's versions at call time (not frozen at import): the index contract follows them
    return TermRepresentations(tuple(records), table, template_version=TEMPLATE_VERSION,
                               language_policy=LANGUAGE_POLICY, inclusion_version=INCLUSION_VERSION)


def _structural(uri, entity, kind, facts: _Graph, name, names_of):
    lines: List[str] = []
    provenance: List[Tuple[str, str]] = []

    def add(label: str, uris: Sequence[str], field: str):
        rendered = names_of(uris)
        if rendered:
            lines.append(f"{label}: {bounded_join(rendered, MAX_ITEMS)}.")
            provenance.extend((field, u) for u in sorted(set(uris)))

    own = name(uri)
    if kind == "class":
        lines.append(f"Class: {own}.")
        add("Subclass of", facts.named(uri, RDFS.subClassOf), "rdfs:subClassOf")
        add("Equivalent to", facts.named(uri, OWL.equivalentClass), "owl:equivalentClass")
        add("Properties with this domain", sorted(facts.domain_of.get(uri, ())), "domain_of")
        add("Properties with this range", sorted(facts.range_of.get(uri, ())), "range_of")
        restrictions = facts.restrictions(uri)
        if restrictions:
            rendered = sorted({f"{name(p)} {op} {name(v) if v.startswith(('http://', 'https://', 'urn:')) else v}"
                               for p, op, v in restrictions}, key=str.casefold)
            lines.append(f"Restrictions: {bounded_join(rendered, MAX_ITEMS, '; ')}.")
            provenance.extend(("restriction", f"{p} {op} {v}") for p, op, v in restrictions)
    elif kind == "property":
        types = [t for t in entity["entity_types"] if t in PROPERTY_TYPES]
        lines.append(f"{_KIND_LABEL[sorted(types)[0]]}: {own}.")
        for field, label, key in (("domain_declarations", "Domain", "rdfs:domain"),
                                  ("range_declarations", "Range", "rdfs:range")):
            members = []
            for declaration in entity[field]:
                expression = declaration["expression"]
                members += _expression_names(expression)
            add(label, members, key)
        add("Subproperty of", facts.named(uri, RDFS.subPropertyOf), "rdfs:subPropertyOf")
        add("Inverse of", facts.named(uri, OWL.inverseOf), "owl:inverseOf")
        add("Equivalent to", facts.named(uri, OWL.equivalentProperty), "owl:equivalentProperty")
        if entity["characteristics"]:
            lines.append(f"Characteristics: {', '.join(entity['characteristics'])}.")
            provenance.extend(("characteristic", c) for c in entity["characteristics"])
    else:  # individual
        lines.append(f"Individual: {own}.")
        classes = [t for t in facts.named(uri, RDF.type) if t != str(OWL.NamedIndividual)]
        add("Instance of", classes, "rdf:type")
        add("In scheme", facts.named(uri, SKOS.inScheme), "skos:inScheme")
        add("Broader", facts.named(uri, SKOS.broader), "skos:broader")
        add("Enumerated value of", sorted(c for c in facts.one_of.get(uri, ()) if c), "owl:oneOf")
        restricted = sorted(facts.has_value.get(uri, ()))
        if restricted:
            rendered = sorted({f"{name(p)}" + (f" of {name(c)}" if c else "") for p, c in restricted if p},
                              key=str.casefold)
            if rendered:
                lines.append(f"Required value of: {bounded_join(rendered, MAX_ITEMS, '; ')}.")
                provenance.extend(("owl:hasValue", f"{p} {c}") for p, c in restricted)
    # A structural text that only names the kind says nothing structural: no representation.
    return (lines, tuple(provenance)) if len(lines) > 1 else ([], ())


def _expression_names(expression: Mapping) -> List[str]:
    """The named IRIs of a catalog expression: a named class / datatype, or the operands of a union."""
    if not isinstance(expression, Mapping):
        return []
    if expression.get("expression_type") == "named_entity":
        return [expression["uri"]]
    if expression.get("expression_type") == "union":
        return [o["uri"] for o in expression["operands"]
                if isinstance(o, Mapping) and o.get("expression_type") == "named_entity"]
    return []
