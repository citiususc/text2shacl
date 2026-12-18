"""The canonical ontology catalog: an RDF/OWL graph organised as ``OntologyEntity`` records, by URI.

    catalog = build_ontology_catalog(graph)
    catalog["http://example.org/Book"]["labels"]

Deterministic and read-only. It organises what the ontology states and creates
no knowledge: no label, alias, definition, translation, domain or range that the
graph does not assert, no model, no inference. The only computed texts are the
``DerivedName``s of a URI. The Ontology Linker's retrieval and its Ontology
Context read it (``text2shacl.ontology.ontology_entities`` is the run's plain term
list, ``ontology_terms``); no search index lives here — the catalog holds the
data, the indexes are retrieval's.

Which IRIs are entities (``_classify``):

* declared terms: an IRI typed ``owl:Class`` / ``rdfs:Class`` (class),
  ``rdfs:Datatype`` (datatype), ``owl:ObjectProperty`` / ``owl:DatatypeProperty``
  / ``owl:AnnotationProperty`` (each its own type), ``rdf:Property`` or an OWL
  property characteristic (``owl:FunctionalProperty``, ...) with no more
  specific OWL property type (rdf_property), ``owl:NamedIndividual``
  (individual);
* individuals: an IRI typed with a class this ontology declares
  (``owl:Class`` / ``rdfs:Class``, outside the structural vocabularies) —
  never one typed only with an undeclared or a standard class;
* undeclared: an IRI the ontology's schema uses with no declaration this
  catalog recognizes (no ``rdf:type``, or only types that are none of the
  above — ``declared_types`` keeps them): subject or object of ``rdfs:subClassOf``, ``rdfs:subPropertyOf``,
  equivalences, ``owl:inverseOf``, disjointness; subject or object of a domain
  or range declaration; the class of an ``rdf:type``; the property, class or
  data range a restriction names; a member of an ``owl:unionOf`` /
  ``owl:intersectionOf`` / ``owl:complementOf``; the predicate of any triple
  (``ex:book1 ex:author ex:alice``), unless the builder reads that predicate
  as annotation metadata (``ANNOTATION_CATEGORIES``,
  ``BUILTIN_ANNOTATION_PREDICATES``, ``ANNOTATION_NAMESPACES``). Using a
  predicate says only that it is a predicate: never object_property or
  datatype_property, whatever its objects;
* never: an IRI of the structural vocabularies (``STRUCTURAL_NAMESPACES``:
  RDF, RDFS, OWL, XSD, SHACL, XML) — ``rdf:type``, ``owl:Restriction``,
  ``xsd:string`` ... appear inside expressions, not as entries — nor a blank
  node. SKOS, Dublin Core and other vocabularies are not structural: a term of
  them the ontology declares (``dct:title a owl:DatatypeProperty``) is an entity.

What a record holds: annotations are the values of the classified predicates
(``ANNOTATION_CATEGORIES``), of declared ``owl:AnnotationProperty``s, of OWL's
built-in annotation properties and of the SKOS / Dublin Core vocabularies —
literal or IRI values (``value_kind``). Not represented in an OntologyEntity
(the contract has no field for them; a future Ontology Context operation reads
them from the graph): an annotation whose value is a blank node, and an
individual's data or object property assertions. Every domain or range triple
is its own Declaration, even when two of them (two blank nodes with the same
structure) expand to identical expressions: the catalog keeps what is asserted
and never decides that two assertions are redundant.

Several types (punning) are kept together; ``declared_types`` keeps every
``rdf:type`` as written. Anonymous structures become ``OntologyExpression``s
(``build_expression``) within explicit limits: a limit, a cycle or an unknown
construct is a ``truncated``, ``cycle_ref`` or ``unsupported`` node, never a
silent gap and never a raw blank node.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Mapping as MappingABC
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Set, Tuple

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS, SH, SKOS, XSD

from text2shacl.ontology.vocabulary import DOMAIN_PREDICATES, RANGE_PREDICATES
from text2shacl.ontology.model import (
    ENTITY_TYPES,
    PROPERTY_CHARACTERISTICS,
    AnnotationValue,
    Declaration,
    DerivedName,
    OntologyEntity,
    OntologyExpression,
    RestrictedProperty,
    fact_key,
    validate_entity,
)
from text2shacl.ontology.retrieval.term_matching import split_camel

CATALOG_SCHEMA_VERSION = "ontology_catalog/1"
DERIVED_NAME_VERSION = "1"
# Defaults for a direct call of the builder only (an Ontology Context operation passes its own limits).
DEFAULT_MAX_EXPRESSION_DEPTH = 8
DEFAULT_MAX_EXPRESSION_NODES = 256

DCTERMS = "http://purl.org/dc/terms/"
DC = "http://purl.org/dc/elements/1.1/"

# The structural vocabularies: their terms are the language of the ontology, never its entries.
STRUCTURAL_NAMESPACES = (str(RDF), str(RDFS), str(OWL), str(XSD), str(SH), "http://www.w3.org/XML/1998/namespace")

# --- annotation policy (the one place to change it) -----------------------------------------------------

# Predicate -> the OntologyEntity field its literal values go to. A value classified here is not repeated
# in ``annotations``.
ANNOTATION_CATEGORIES = MappingProxyType({
    str(RDFS.label): "labels",
    str(SKOS.prefLabel): "labels",
    str(SKOS.altLabel): "aliases",
    str(SKOS.definition): "definitions",
    str(RDFS.comment): "definitions",
    DCTERMS + "description": "definitions",
})
# Predicates whose values are annotations besides the declared owl:AnnotationProperty ones: OWL's
# built-in annotation properties and the annotation vocabularies SKOS and Dublin Core. Any other
# triple (an individual's data, a schema axiom) is not an annotation of the entity.
BUILTIN_ANNOTATION_PREDICATES = frozenset({
    str(RDFS.label), str(RDFS.comment), str(RDFS.seeAlso), str(RDFS.isDefinedBy), str(OWL.versionInfo),
    str(OWL.priorVersion), str(OWL.backwardCompatibleWith), str(OWL.incompatibleWith), str(OWL.deprecated)})
ANNOTATION_NAMESPACES = (str(SKOS), DCTERMS, DC)

# --- types ----------------------------------------------------------------------------------------------

_DECLARED_TYPES = {
    str(OWL.Class): "class", str(RDFS.Class): "class", str(RDFS.Datatype): "datatype",
    str(OWL.ObjectProperty): "object_property", str(OWL.DatatypeProperty): "datatype_property",
    str(OWL.AnnotationProperty): "annotation_property", str(RDF.Property): "rdf_property",
    str(OWL.NamedIndividual): "individual",
}
CHARACTERISTIC_TYPES = MappingProxyType({
    str(OWL.FunctionalProperty): "functional", str(OWL.InverseFunctionalProperty): "inverse_functional",
    str(OWL.TransitiveProperty): "transitive", str(OWL.SymmetricProperty): "symmetric",
    str(OWL.AsymmetricProperty): "asymmetric", str(OWL.ReflexiveProperty): "reflexive",
    str(OWL.IrreflexiveProperty): "irreflexive",
})
_SPECIFIC_PROPERTY_TYPES = ("object_property", "datatype_property", "annotation_property")
# Schema predicates whose subject and object are vocabulary (both may be undeclared entities).
_SCHEMA_PAIRS = (RDFS.subClassOf, RDFS.subPropertyOf, OWL.equivalentClass, OWL.equivalentProperty,
                 OWL.inverseOf, OWL.disjointWith, OWL.propertyDisjointWith, *DOMAIN_PREDICATES, *RANGE_PREDICATES)
# Predicates whose (named) object is vocabulary.
_SCHEMA_OBJECTS = (OWL.onProperty, OWL.someValuesFrom, OWL.allValuesFrom, OWL.onClass, OWL.onDataRange,
                   OWL.onDatatype, OWL.complementOf)
_SCHEMA_LISTS = (OWL.unionOf, OWL.intersectionOf)


def is_structural(iri: str) -> bool:
    return any(iri.startswith(namespace) for namespace in STRUCTURAL_NAMESPACES)


def _named(node) -> bool:
    return isinstance(node, URIRef) and not is_structural(str(node))


# --- RDF lists -----------------------------------------------------------------------------------------

class ListProblem(Exception):
    """An RDF list that cannot be read: ``kind`` cycle, malformed or too_long."""

    def __init__(self, kind: str):
        super().__init__(kind)
        self.kind = kind


def read_rdf_list(graph: Graph, head, max_items: int) -> List[Any]:
    """The members of the RDF list at ``head``, in order. A list node must have exactly one ``rdf:first``
    and one ``rdf:rest``; a node met twice is a cycle; more than ``max_items`` members is too_long.
    Raises ListProblem; never loops."""
    members, seen, node = [], set(), head
    while node != RDF.nil:
        if isinstance(node, Literal) or node in seen:
            raise ListProblem("malformed" if isinstance(node, Literal) else "cycle")
        seen.add(node)
        firsts, rests = list(graph.objects(node, RDF.first)), list(graph.objects(node, RDF.rest))
        if len(firsts) != 1 or len(rests) != 1:
            raise ListProblem("malformed")
        if len(members) >= max_items:
            raise ListProblem("too_long")
        members.append(firsts[0])
        node = rests[0]
    return members


# --- expressions ---------------------------------------------------------------------------------------

def read_restricted_property(graph: Graph, node) -> Optional[RestrictedProperty]:
    """``node`` as a property reference: a named property, or a blank node that is one ``owl:inverseOf`` of a
    named property and nothing else (``rdf:type`` aside). None for anything else."""
    if isinstance(node, URIRef):
        return {"uri": str(node), "inverse": False}
    if isinstance(node, BNode):
        inverted = list(graph.objects(node, OWL.inverseOf))
        if len(inverted) == 1 and isinstance(inverted[0], URIRef) \
                and set(graph.predicates(node, None)) <= {OWL.inverseOf, RDF.type}:
            return {"uri": str(inverted[0]), "inverse": True}
    return None


_RESTRICTION_KINDS = (
    (OWL.someValuesFrom, "some_values_from"), (OWL.allValuesFrom, "all_values_from"),
    (OWL.hasValue, "has_value"), (OWL.hasSelf, "has_self"),
    (OWL.minCardinality, "min_cardinality"), (OWL.maxCardinality, "max_cardinality"),
    (OWL.cardinality, "exact_cardinality"),
    (OWL.minQualifiedCardinality, "min_cardinality"), (OWL.maxQualifiedCardinality, "max_cardinality"),
    (OWL.qualifiedCardinality, "exact_cardinality"),
)
_QUALIFIED = (OWL.minQualifiedCardinality, OWL.maxQualifiedCardinality, OWL.qualifiedCardinality)
_UNQUALIFIED = (OWL.minCardinality, OWL.maxCardinality, OWL.cardinality)
# What makes a blank node an expression this builder reads.
_CONSTRUCTS = (OWL.unionOf, OWL.intersectionOf, OWL.complementOf, OWL.oneOf, OWL.onProperty, OWL.onDatatype)


class _Budget:
    def __init__(self, max_nodes: int):
        self.left = max_nodes


class _ExpressionBuilder:
    """One expansion (one root node): its own node budget and its own cycle ids."""

    def __init__(self, graph: Graph, types_of: Callable[[str], List[str]], max_depth: int, max_nodes: int):
        self.graph, self.types_of = graph, types_of
        self.max_depth, self.max_nodes, self.budget = max_depth, max_nodes, _Budget(max_nodes)

    def build(self, node, depth: int = 0, ancestors: Optional[Dict[Any, str]] = None,
              path: str = "$") -> OntologyExpression:
        ancestors = ancestors or {}
        if isinstance(node, Literal):
            return _literal(node)
        if isinstance(node, URIRef):
            return {"expression_type": "named_entity", "uri": str(node), "entity_types": self.types_of(str(node))}
        if node in ancestors:
            # A local id: the path of the node revisited, valid within this one expansion only.
            return {"expression_type": "cycle_ref", "expression_id": f"local:{ancestors[node]}"}
        if depth >= self.max_depth:
            return {"expression_type": "truncated", "reason": "max_depth", "expression_id": None,
                    "omitted_node_count": None}
        if self.budget.left <= 0:
            return {"expression_type": "truncated", "reason": "max_nodes", "expression_id": None,
                    "omitted_node_count": None}
        self.budget.left -= 1
        inner = {**ancestors, node: path}
        constructs = [c for c in _CONSTRUCTS if (node, c, None) in self.graph]
        if len(constructs) != 1:
            return self._unsupported(node, "several constructs on one node" if constructs else None)
        construct = constructs[0]
        if construct in (OWL.unionOf, OWL.intersectionOf, OWL.oneOf):
            return self._list_expression(node, construct, depth, inner, path)
        if construct == OWL.complementOf:
            operand = self._single(node, OWL.complementOf)
            if operand is None:
                return self._unsupported(node, "owl:complementOf with several operands")
            return {"expression_type": "complement",
                    "operand": self.build(operand, depth + 1, inner, f"{path}.operand")}
        if construct == OWL.onDatatype:
            return self._datatype_restriction(node, path)
        return self._restriction(node, depth, inner, path)

    def _single(self, node, predicate):
        values = list(self.graph.objects(node, predicate))
        return values[0] if len(values) == 1 else None

    def _unsupported(self, node, detail: Optional[str] = None) -> OntologyExpression:
        predicates = sorted({_short(str(p)) for p in self.graph.predicates(node, None)})
        kind = "blank node" if isinstance(node, BNode) else "named node"
        construct = f"{kind} (" + (", ".join(predicates) or "no triples") + ")"
        return {"expression_type": "unsupported", "construct": f"{construct}: {detail}" if detail else construct,
                "expression_id": None}

    def _list_expression(self, node, construct, depth, inner, path) -> OntologyExpression:
        head = self._single(node, construct)
        if head is None:
            return self._unsupported(node, f"{_short(str(construct))} with several lists")
        return self.list_members(node, construct, head, depth, inner, path)

    def list_members(self, node, construct, head, depth=0, inner=None, path="$") -> OntologyExpression:
        """The expression that the list at ``head``, the object of ``(node, construct, head)``, states."""
        name, inner = _short(str(construct)), inner or {}
        try:
            members = read_rdf_list(self.graph, head, self.max_nodes)
        except ListProblem as problem:
            if problem.kind == "too_long":
                return {"expression_type": "truncated", "reason": "max_nodes", "expression_id": None,
                        "omitted_node_count": None}
            return self._unsupported(node, f"{name} rdf:List is {problem.kind}")
        if construct == OWL.oneOf:
            if not members:
                return self._unsupported(node, "owl:oneOf with no member")
            if any(isinstance(m, BNode) for m in members):
                return self._unsupported(node, "owl:oneOf with an anonymous member")
            return {"expression_type": "one_of", "members": [self.build(m, depth + 1, inner, f"{path}.members[{n}]")
                                                             for n, m in enumerate(members)]}
        if len(members) < 2:
            return self._unsupported(node, f"{name} with {len(members)} member(s)")
        kind = "union" if construct == OWL.unionOf else "intersection"
        return {"expression_type": kind, "operands": [self.build(m, depth + 1, inner, f"{path}.operands[{n}]")
                                                      for n, m in enumerate(members)]}

    def _datatype_restriction(self, node, path) -> OntologyExpression:
        datatype, head = self._single(node, OWL.onDatatype), self._single(node, OWL.withRestrictions)
        if not isinstance(datatype, URIRef) or head is None:
            return self._unsupported(node, "owl:onDatatype without one named datatype and one owl:withRestrictions")
        try:
            facet_nodes = read_rdf_list(self.graph, head, self.max_nodes)
        except ListProblem as problem:
            if problem.kind == "too_long":
                return {"expression_type": "truncated", "reason": "max_nodes", "expression_id": None,
                        "omitted_node_count": None}
            return self._unsupported(node, f"owl:withRestrictions rdf:List is {problem.kind}")
        facets = []
        for facet_node in facet_nodes:
            pairs = list(self.graph.predicate_objects(facet_node))
            if len(pairs) != 1 or not isinstance(pairs[0][1], Literal) or not isinstance(pairs[0][0], URIRef):
                return self._unsupported(node, "a facet that is not one predicate with one literal")
            facets.append({"facet": str(pairs[0][0]), "value": _literal(pairs[0][1])})
        if not facets:
            return self._unsupported(node, "owl:withRestrictions with no facet")
        return {"expression_type": "datatype_restriction", "on_datatype": str(datatype), "facets": facets}

    def _restriction(self, node, depth, inner, path) -> OntologyExpression:
        on_property = read_restricted_property(self.graph, self._single(node, OWL.onProperty))
        if on_property is None:
            return self._unsupported(node, "owl:onProperty is not one named property or one owl:inverseOf")
        kinds = [(predicate, kind) for predicate, kind in _RESTRICTION_KINDS if (node, predicate, None) in self.graph]
        if len(kinds) != 1:
            return self._unsupported(node, "owl:Restriction with " + ("several restriction kinds" if kinds
                                                                      else "no supported restriction kind"))
        predicate, kind = kinds[0]
        value = self._single(node, predicate)
        if value is None:
            return self._unsupported(node, f"{_short(str(predicate))} with several values")
        restriction: Dict[str, Any] = {"expression_type": "restriction", "on_property": on_property,
                                       "restriction_type": kind, "cardinality": None, "filler": None}
        if kind in ("some_values_from", "all_values_from"):
            restriction["filler"] = self.build(value, depth + 1, inner, f"{path}.filler")
        elif kind == "has_value":
            if isinstance(value, BNode):
                return self._unsupported(node, "owl:hasValue with an anonymous individual")
            restriction["filler"] = self.build(value, depth + 1, inner, f"{path}.filler")
        elif kind == "has_self":
            if not (isinstance(value, Literal) and value.toPython() is True):
                return self._unsupported(node, "owl:hasSelf with a value other than true")
        else:
            count = value.toPython() if isinstance(value, Literal) else None
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                return self._unsupported(node, f"{_short(str(predicate))} is not a non-negative integer")
            restriction["cardinality"] = count
            qualifiers = [(q, name) for q, name in ((OWL.onClass, "on_class"), (OWL.onDataRange, "on_data_range"))
                          if (node, q, None) in self.graph]
            if predicate in _QUALIFIED:
                if len(qualifiers) != 1 or self._single(node, qualifiers[0][0]) is None:
                    return self._unsupported(node, "a qualified cardinality without one owl:onClass or "
                                                   "owl:onDataRange")
                restriction["filler"] = self.build(self._single(node, qualifiers[0][0]), depth + 1, inner,
                                                   f"{path}.filler")
                restriction["qualifier"] = qualifiers[0][1]
            elif qualifiers:
                return self._unsupported(node, "an unqualified cardinality with owl:onClass or owl:onDataRange")
        return restriction


def _literal(node: Literal) -> OntologyExpression:
    return {"expression_type": "literal", "lexical_form": str(node),
            "datatype": str(node.datatype) if node.datatype is not None else None, "language": node.language}


_PREFIXES = {str(OWL): "owl:", str(RDFS): "rdfs:", str(RDF): "rdf:", str(XSD): "xsd:"}


def _short(iri: str) -> str:
    for namespace, prefix in _PREFIXES.items():
        if iri.startswith(namespace):
            return prefix + iri[len(namespace):]
    return iri


def standard_datatype_types(iri: str) -> List[str]:
    """Entity types of a node no catalog entry describes: an XSD datatype (or rdfs:Literal / rdf:langString)
    is a datatype by the standard; anything else, nothing known."""
    if iri.startswith(str(XSD)) or iri in (str(RDFS.Literal), str(RDF.langString), str(RDF.PlainLiteral)):
        return ["datatype"]
    return []


def build_expression(graph: Graph, node, *, types_of: Optional[Callable[[str], List[str]]] = None,
                     max_depth: int = DEFAULT_MAX_EXPRESSION_DEPTH,
                     max_nodes: int = DEFAULT_MAX_EXPRESSION_NODES) -> OntologyExpression:
    """``node`` (an IRI, a literal or a blank node) as an OntologyExpression, within ``max_depth`` nested
    anonymous nodes and ``max_nodes`` expanded ones. ``types_of``: the entity types of a named node (default:
    the standard datatypes only)."""
    if max_depth < 1 or max_nodes < 1:
        raise ValueError("max_depth and max_nodes are positive")
    return _ExpressionBuilder(graph, types_of or standard_datatype_types, max_depth, max_nodes).build(node)


def build_list_construct(graph: Graph, subject, construct, head, *, types_of: Optional[Callable[[str], List[str]]] = None,
                         max_depth: int = DEFAULT_MAX_EXPRESSION_DEPTH,
                         max_nodes: int = DEFAULT_MAX_EXPRESSION_NODES) -> OntologyExpression:
    """The expression stated by one triple ``(subject, construct, head)``, with ``construct`` ``owl:unionOf``,
    ``owl:intersectionOf`` or ``owl:oneOf``, whatever ``subject`` is: ``build_expression`` reads a named node as
    its name, so ``ex:C owl:oneOf (ex:A ex:B)`` is read from here. Same limits as ``build_expression``."""
    if max_depth < 1 or max_nodes < 1:
        raise ValueError("max_depth and max_nodes are positive")
    if construct not in (OWL.unionOf, OWL.intersectionOf, OWL.oneOf):
        raise ValueError(f"{construct} is not a list construct")
    builder = _ExpressionBuilder(graph, types_of or standard_datatype_types, max_depth, max_nodes)
    return builder.list_members(subject, construct, head)


def _children(expression: Mapping[str, Any]) -> List[Tuple[str, Optional[int]]]:
    kind = expression["expression_type"]
    if kind in ("union", "intersection"):
        return [("operands", n) for n in range(len(expression["operands"]))]
    if kind == "one_of":
        return [("members", n) for n in range(len(expression["members"]))]
    if kind == "complement":
        return [("operand", None)]
    if kind == "restriction" and expression["filler"] is not None:
        return [("filler", None)]
    return []


def _child(expression, key, index):
    return expression[key] if index is None else expression[key][index]


def _size(expression) -> int:
    return 1 + sum(_size(_child(expression, key, index)) for key, index in _children(expression))


def _cut(expression: Dict[str, Any], depth: int, limit: int) -> Tuple[Dict[str, Any], int]:
    children = _children(expression)
    if not children:
        return expression, 0
    if depth >= limit:
        size = _size(expression)
        return {"expression_type": "truncated", "reason": "max_depth", "expression_id": None,
                "omitted_node_count": size}, size
    projected = {key: list(value) if isinstance(value, list) else value for key, value in expression.items()}
    omitted = 0
    for key, index in children:
        cut, count = _cut(_child(expression, key, index), depth + 1, limit)
        omitted += count
        if index is None:
            projected[key] = cut
        else:
            projected[key][index] = cut
    return projected, omitted


def cut_expression(expression: Dict[str, Any], limit: int) -> Tuple[Dict[str, Any], int]:
    """A projection of ``expression`` no deeper than ``limit`` (the root is depth 1): a node at the limit
    that still has sub-expressions becomes a ``truncated`` marker counting the nodes it stands for. Returns
    (projection, omitted nodes). The input is not modified."""
    return _cut(expression, 1, limit)


def expression_gaps(expression: Mapping[str, Any]) -> Dict[str, int]:
    """How many nodes of ``expression`` mark something it does not show (``truncated``, ``cycle_ref``,
    ``unsupported``); only the kinds found."""
    gaps: Dict[str, int] = {}
    kind = expression["expression_type"]
    if kind in ("truncated", "cycle_ref", "unsupported"):
        gaps[kind] = 1
    for key, index in _children(expression):
        for name, count in expression_gaps(_child(expression, key, index)).items():
            gaps[name] = gaps.get(name, 0) + count
    return gaps


# --- derived names -------------------------------------------------------------------------------------

def local_name(iri: str) -> Optional[str]:
    """What follows the last '#', else the last '/' (else the last ':'); None when that is empty."""
    for separator in ("#", "/", ":"):
        if separator in iri:
            tail = iri.rsplit(separator, 1)[1]
            return tail or None
    return None


def derived_names(iri: str) -> List[DerivedName]:
    """``local_name``, then ``split_local_name`` (camelCase split as ``term_matching.split_camel``, ``_`` and
    ``-`` as spaces, case kept) when it differs. Version ``DERIVED_NAME_VERSION``."""
    name = local_name(iri)
    if not name:
        return []
    names = [{"value": name, "method": "local_name", "method_version": DERIVED_NAME_VERSION}]
    split = re.sub(r"\s+", " ", re.sub(r"[_-]+", " ", split_camel(name))).strip()
    if split and split != name:
        names.append({"value": split, "method": "split_local_name", "method_version": DERIVED_NAME_VERSION})
    return names


# --- the catalog ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class OntologyCatalog(MappingABC):
    """URI -> OntologyEntity, in URI order. Read-only: every read returns a copy, so no caller changes the
    catalog. Holds data only — no lexical, semantic or label index."""

    _entities: Mapping[str, OntologyEntity]
    schema_version: str
    max_expression_depth: int
    max_expression_nodes: int

    def __getitem__(self, uri: str) -> OntologyEntity:
        return copy.deepcopy(self._entities[uri])

    def __iter__(self) -> Iterator[str]:
        return iter(self._entities)

    def __len__(self) -> int:
        return len(self._entities)

    @property
    def entity_count(self) -> int:
        return len(self._entities)

    def uris(self) -> Tuple[str, ...]:
        return tuple(self._entities)

    def types_of(self, uri: str) -> List[str]:
        """The entity types an expression's named node carries: the entry's, else the standard datatypes'."""
        entity = self._entities.get(uri)
        return list(entity["entity_types"]) if entity is not None else standard_datatype_types(uri)


def _classify(graph: Graph) -> Dict[str, Tuple[List[str], List[str]]]:
    """URI -> (entity types, declared types): which IRIs are entities, and as what (module docstring)."""
    declared: Dict[str, Set[str]] = {}
    for subject, rdf_type in graph.subject_objects(RDF.type):
        if _named(subject) and isinstance(rdf_type, URIRef):
            declared.setdefault(str(subject), set()).add(str(rdf_type))
    domain_classes = {uri for uri, types in declared.items()
                      if types & {str(OWL.Class), str(RDFS.Class)}}
    entities: Dict[str, Tuple[List[str], List[str]]] = {}
    for uri, types in declared.items():
        kinds = {_DECLARED_TYPES[t] for t in types if t in _DECLARED_TYPES}
        if types & set(CHARACTERISTIC_TYPES):
            kinds.add("rdf_property")
        if kinds & set(_SPECIFIC_PROPERTY_TYPES):
            kinds.discard("rdf_property")
        if types & domain_classes:
            kinds.add("individual")
        if kinds:
            entities[uri] = (sorted(kinds, key=ENTITY_TYPES.index), sorted(types))
    used: Set[str] = set()
    for predicate in _SCHEMA_PAIRS:
        for subject, obj in graph.subject_objects(predicate):
            used.update(str(n) for n in (subject, obj) if _named(n))
    for predicate in (*_SCHEMA_OBJECTS, RDF.type):
        used.update(str(obj) for obj in graph.objects(None, predicate) if _named(obj))
    for predicate in _SCHEMA_LISTS:
        for head in graph.objects(None, predicate):
            try:
                used.update(str(m) for m in read_rdf_list(graph, head, 10_000) if _named(m))
            except ListProblem:
                continue
    # A predicate in use is vocabulary too, unless it is one the builder reads as annotation metadata.
    used.update(str(p) for p in graph.predicates() if _named(p) and not _annotation_metadata(str(p)))
    for uri in sorted(used):
        if uri not in entities:
            entities[uri] = (["undeclared"], sorted(declared.get(uri, ())))
    return entities


def _annotation_metadata(predicate: str) -> bool:
    """A predicate the builder reads as annotation metadata whatever the ontology declares."""
    return predicate in ANNOTATION_CATEGORIES or predicate in BUILTIN_ANNOTATION_PREDICATES \
        or predicate.startswith(ANNOTATION_NAMESPACES)


def _annotation_predicates(graph: Graph) -> Set[str]:
    declared = {str(s) for s in graph.subjects(RDF.type, OWL.AnnotationProperty) if isinstance(s, URIRef)}
    return declared | set(BUILTIN_ANNOTATION_PREDICATES) | set(ANNOTATION_CATEGORIES)


def _annotation(subject: str, predicate: str, value) -> AnnotationValue:
    if isinstance(value, Literal):
        literal = {"lexical_form": str(value), "datatype": str(value.datatype) if value.datatype else None,
                   "language": value.language}
        return {"predicate": predicate, "value": str(value), "language": value.language,
                "datatype": literal["datatype"], "fact_key": fact_key(subject, predicate, {"literal": literal})}
    return {"predicate": predicate, "value": str(value), "language": None, "datatype": None,
            "fact_key": fact_key(subject, predicate, {"uri": str(value)}), "value_kind": "iri"}


def _object_fact_key(subject: str, predicate: str, value) -> Optional[str]:
    """The fact key of a simple triple; None for a blank-node object (no key in this version)."""
    if isinstance(value, URIRef):
        return fact_key(subject, predicate, {"uri": str(value)})
    if isinstance(value, Literal):
        return fact_key(subject, predicate, {"literal": {"lexical_form": str(value),
                                                         "datatype": str(value.datatype) if value.datatype else None,
                                                         "language": value.language}})
    return None


def _sorted_annotations(values: List[AnnotationValue]) -> List[AnnotationValue]:
    return sorted(values, key=lambda a: (a["predicate"], a.get("value_kind", "literal"), a["value"],
                                         a["language"] or "", a["datatype"] or ""))


def _qname(graph: Graph, uri: str) -> Optional[str]:
    try:
        name = graph.namespace_manager.normalizeUri(URIRef(uri))
    except Exception:
        return None
    return None if not name or name.startswith("<") else name


def _deprecated(graph: Graph, subject: URIRef) -> Optional[bool]:
    """True when a value of owl:deprecated is true, False when every value is false, None when there is no
    (boolean) assertion — absence is not "not deprecated". The raw values stay in ``annotations``."""
    values = [v.toPython() for v in graph.objects(subject, OWL.deprecated) if isinstance(v, Literal)]
    booleans = [v for v in values if isinstance(v, bool)]
    if not booleans:
        return None
    return any(booleans)


def build_ontology_catalog(graph: Graph, *, max_expression_depth: int = DEFAULT_MAX_EXPRESSION_DEPTH,
                           max_expression_nodes: int = DEFAULT_MAX_EXPRESSION_NODES) -> OntologyCatalog:
    """The catalog of ``graph`` (see the module docstring). Every record satisfies the OntologyEntity
    contract (``validate_entity``); building twice gives the same catalog, whatever the triples' order."""
    classification = _classify(graph)

    def types_of(uri: str) -> List[str]:
        found = classification.get(uri)
        return list(found[0]) if found else standard_datatype_types(uri)

    def expression(node) -> OntologyExpression:
        return _ExpressionBuilder(graph, types_of, max_expression_depth, max_expression_nodes).build(node)

    annotation_predicates = _annotation_predicates(graph)
    entities: Dict[str, OntologyEntity] = {}
    for uri in sorted(classification):
        entity_types, declared_types = classification[uri]
        subject = URIRef(uri)
        fields: Dict[str, List[AnnotationValue]] = {"labels": [], "aliases": [], "definitions": [], "annotations": []}
        for predicate, value in graph.predicate_objects(subject):
            name = str(predicate)
            category = ANNOTATION_CATEGORIES.get(name)
            if category is not None and isinstance(value, Literal):
                fields[category].append(_annotation(uri, name, value))
            elif (name in annotation_predicates or name.startswith(ANNOTATION_NAMESPACES)) \
                    and isinstance(value, (Literal, URIRef)):
                fields["annotations"].append(_annotation(uri, name, value))
        declarations = {}
        for key, predicates in (("domain_declarations", DOMAIN_PREDICATES), ("range_declarations", RANGE_PREDICATES)):
            found: List[Declaration] = []
            for predicate in predicates:
                for value in graph.objects(subject, predicate):
                    found.append({"predicate": str(predicate), "expression": expression(value),
                                  "fact_key": _object_fact_key(uri, str(predicate), value)})
            # One Declaration per triple (multiplicity kept). Equal sort keys mean identical serializations, so
            # their relative order is unobservable; blank-node identifiers are never used.
            declarations[key] = sorted(found, key=lambda d: (d["predicate"], json.dumps(d["expression"],
                                                                                         sort_keys=True),
                                                             d["fact_key"] or ""))
        characteristics = sorted({CHARACTERISTIC_TYPES[t] for t in declared_types if t in CHARACTERISTIC_TYPES},
                                 key=PROPERTY_CHARACTERISTICS.index)
        entity: OntologyEntity = {
            "uri": uri, "qname": _qname(graph, uri), "entity_types": list(entity_types),
            "declared_types": list(declared_types),
            **{key: _sorted_annotations(values) for key, values in fields.items()},
            "derived_names": derived_names(uri),
            **declarations,
            "characteristics": characteristics, "deprecated": _deprecated(graph, subject)}
        entities[uri] = validate_entity(entity)
    return OntologyCatalog(MappingProxyType(entities), CATALOG_SCHEMA_VERSION, max_expression_depth,
                           max_expression_nodes)
