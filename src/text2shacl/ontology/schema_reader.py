"""Read-only structural access to an ontology graph, for Ontology Context's executors: what the
``OntologyCatalog`` does not hold (hierarchy, inverses, chains, arbitrary triples).

    reader = OntologySchemaReader(graph, catalog)
    reader.outgoing(uri, predicates=(str(RDFS.subClassOf),)).triples

Primitives only, one hop at most: no hierarchy walk, no path search, no inference, no operation. Deterministic,
stateless (nothing is kept between calls) and domain-agnostic; the graph and the catalog are never changed. It
decides nothing: a URI read here is evidence, as anywhere in Ontology Context.

* Blank nodes. Their identifiers never leave this module, and no blank node is ever read as an entity. An input
  must be an IRI or a literal. As an object, a blank node becomes an ``OntologyExpression``, or an explicit
  ``unsupported`` node when it is nothing the expression model represents (``TermRead.gaps``). A triple with an
  anonymous subject is left out and counted (``TripleRead.omitted``): it belongs to the expression above it.
* RDF lists are decoded, never shown: ``rdf:first`` and ``rdf:rest`` triples are left out and counted, whatever
  their subject. A list is read with ``read_lists``, ``property_chains`` or as the expression it states.
* Predicates. ``DEFAULT_TRAVERSAL_PREDICATES`` relate concepts: what an operation may walk by default. The two
  sets of decoding predicates (``RDF_LIST_PREDICATES``, ``EXPRESSION_PREDICATES``) only encode structure: walking
  them would present a list cell or a restriction node as if it were a relation of the domain.
* Depth. An expression is built whole, within the catalog's limits, and then cut at ``max_expression_depth``
  exactly as ``describe_entities`` cuts it (``cut_expression``). ``TermRead.whole`` keeps the uncut form for what
  must be decided before a cut (``axiom_type_of``).
* Order. A collection never depends on rdflib's iteration: triples by subject, predicate, then IRI objects,
  literals and anonymous ones, each by the canonical JSON of the term as stated, then of the whole term.
* Provenance. ``fact_key`` is None for an anonymous object, as in the catalog. A structural key is not derived
  here on purpose: a serialized expression would be an opaque string, is cut by limits and carries type hints
  that are not part of the triple, and it would merge two asserted triples that merely look alike.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS

from text2shacl.ontology.vocabulary import DOMAIN_PREDICATES, RANGE_PREDICATES
from text2shacl.ontology.catalog import (
    CHARACTERISTIC_TYPES,
    DEFAULT_MAX_EXPRESSION_DEPTH,
    DEFAULT_MAX_EXPRESSION_NODES,
    ListProblem,
    OntologyCatalog,
    build_expression,
    build_list_construct,
    cut_expression,
    expression_gaps,
    read_rdf_list,
    read_restricted_property,
)
from text2shacl.ontology.model import (
    PROPERTY_CHARACTERISTICS,
    ContractViolation,
    Declaration,
    OntologyExpression,
    RestrictedProperty,
    _iri,
    fact_key,
    is_iri,
    validate_expression,
    validate_literal,
)

# The bounds of the operations' max_expression_depth (a test keeps them equal to the YAML's).
DEFAULT_EXPRESSION_DEPTH = 4
MAX_EXPRESSION_DEPTH = DEFAULT_MAX_EXPRESSION_DEPTH
MAX_LIST_ITEMS = DEFAULT_MAX_EXPRESSION_NODES

# What an operation may walk unless asked otherwise: RDF, RDFS and OWL relations between concepts, nothing of
# any domain. A property chain is not here: its object is a list, read with ``property_chains``. schema.org's
# domainIncludes and rangeIncludes are read by ``declarations``, and a caller may filter on them explicitly.
# rdf:type also reaches owl:Class and the like, which every class shares: a walk must not go on from a node of
# the structural vocabularies (``ontology_catalog.is_structural``), or everything is connected through them.
DEFAULT_TRAVERSAL_PREDICATES = tuple(str(predicate) for predicate in (
    RDF.type, RDFS.subClassOf, RDFS.subPropertyOf, RDFS.domain, RDFS.range, OWL.equivalentClass,
    OWL.equivalentProperty, OWL.inverseOf, OWL.disjointWith, OWL.propertyDisjointWith))
# The encoding of an RDF list: never a relation.
RDF_LIST_PREDICATES = (str(RDF.first), str(RDF.rest))
# The encoding of an OWL expression: read through OntologyExpression, not walked.
EXPRESSION_PREDICATES = tuple(str(predicate) for predicate in (
    OWL.unionOf, OWL.intersectionOf, OWL.complementOf, OWL.oneOf, OWL.onProperty, OWL.someValuesFrom,
    OWL.allValuesFrom, OWL.hasValue, OWL.hasSelf, OWL.minCardinality, OWL.maxCardinality, OWL.cardinality,
    OWL.minQualifiedCardinality, OWL.maxQualifiedCardinality, OWL.qualifiedCardinality, OWL.onClass,
    OWL.onDataRange, OWL.onDatatype, OWL.withRestrictions))

DECLARATION_PREDICATES = MappingProxyType({"domain": DOMAIN_PREDICATES, "range": RANGE_PREDICATES})

_LIST_CONSTRUCTS = (OWL.unionOf, OWL.intersectionOf, OWL.oneOf)
_RDF_LIST_NODES = (RDF.first, RDF.rest)
_FORM_ORDER = ("uri", "literal", "expression")
_POSITIONS = ("subject", "predicate", "object")


@dataclass(frozen=True)
class TermRead:
    """One RDF term, structured. ``object``: as results state it, ``{"uri"}``, ``{"literal": {...}}`` or
    ``{"expression"}``. ``expression``: the same term as an OntologyExpression, cut at the requested depth;
    ``whole``: uncut. ``omitted_nodes``: what that cut left out, for a truncation record. ``gaps``: the nodes of
    ``expression`` that mark something not shown (``truncated``, ``cycle_ref``, ``unsupported``)."""

    object: Mapping[str, Any]
    expression: OntologyExpression
    whole: OntologyExpression
    omitted_nodes: int
    gaps: Mapping[str, int]

    @property
    def complete(self) -> bool:
        return not self.gaps


@dataclass(frozen=True)
class SchemaTriple:
    """One asserted triple with a named subject. ``fact_key``: None for an anonymous object."""

    subject: str
    predicate: str
    term: TermRead
    fact_key: Optional[str]

    def declaration(self) -> Declaration:
        return {"predicate": self.predicate, "expression": self.term.expression, "fact_key": self.fact_key}


@dataclass(frozen=True)
class TripleRead:
    """``triples``: in order, at most ``limit``. ``total``: how many there were before that limit. ``omitted``:
    the matches that are no triple of a consumer, by reason: ``rdf_list_encoding``, ``anonymous_subject``,
    ``invalid_iri`` (a subject or predicate no contract can state)."""

    triples: Tuple[SchemaTriple, ...]
    total: int
    omitted: Mapping[str, int]

    @property
    def truncated(self) -> int:
        return self.total - len(self.triples)


@dataclass(frozen=True)
class ListRead:
    """The object of one triple, read as an RDF list. ``members``: in list order; empty for an empty list or
    when it cannot be read. ``problem``: ``cycle``, ``malformed`` or ``too_long``, else None."""

    members: Tuple[TermRead, ...]
    problem: Optional[str]


@dataclass(frozen=True)
class ChainRead:
    """A property's chains, each one once (a chain has no key: two triples stating the same chain are not told
    apart). ``problems``: one per ``owl:propertyChainAxiom`` that is no chain: ``cycle``, ``malformed``,
    ``too_long``, ``too_short`` (under two members) or ``unsupported_member``. Never a partial chain."""

    chains: Tuple[List[RestrictedProperty], ...]
    problems: Tuple[str, ...]


def _depth(value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= MAX_EXPRESSION_DEPTH:
        raise ValueError(f"max_expression_depth must be between 1 and {MAX_EXPRESSION_DEPTH}, not {value!r}")
    return value


def _positive(value: int, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer, not {value!r}")
    return value


def _object_node(value: Mapping[str, Any]):
    # A triple's object in a query: {"uri"} or {"literal": {...}}. A blank node cannot be asked for.
    if not isinstance(value, Mapping) or len(value) != 1 or next(iter(value)) not in ("uri", "literal"):
        raise ContractViolation("object", 'must be {"uri"} or {"literal"}')
    if "uri" in value:
        return URIRef(_iri(value["uri"], "object.uri"))
    literal = validate_literal({"expression_type": "literal", "datatype": None, "language": None, **value["literal"]},
                               "object.literal")
    datatype = URIRef(literal["datatype"]) if literal["datatype"] else None
    return Literal(literal["lexical_form"], datatype=datatype, lang=literal["language"])


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _triple_order(triple: SchemaTriple) -> Tuple:
    return (triple.subject, triple.predicate, _FORM_ORDER.index(next(iter(triple.term.object))),
            _canonical(triple.term.object), _canonical(triple.term.whole))


def _catalog_order(triple: SchemaTriple) -> Tuple:
    # build_ontology_catalog's order of declarations.
    return (triple.predicate, json.dumps(triple.term.whole, sort_keys=True), triple.fact_key or "")


@dataclass(frozen=True, eq=False)
class OntologySchemaReader:
    """The primitives over one graph and its catalog (``catalog`` gives named nodes their entity types)."""

    graph: Graph
    catalog: OntologyCatalog

    def __post_init__(self):
        if not isinstance(self.graph, Graph):
            raise TypeError(f"{type(self.graph).__name__} is not an rdflib Graph")
        if not isinstance(self.catalog, OntologyCatalog):
            raise TypeError(f"{type(self.catalog).__name__} is not an OntologyCatalog")

    # --- presence ----------------------------------------------------------------------------------------

    def uri_positions(self, uri: str) -> Tuple[str, ...]:
        """Where ``uri`` occurs as a term of a triple: ``subject``, ``predicate``, ``object``. A literal with the
        same text is not the URI, and neither is a literal's datatype: it annotates the literal, no triple
        states it."""
        node = URIRef(_iri(uri, "uri"))
        patterns = ((node, None, None), (None, node, None), (None, None, node))
        return tuple(position for position, pattern in zip(_POSITIONS, patterns) if pattern in self.graph)

    def contains_uri(self, uri: str) -> bool:
        """What ``uri_coverage(in_graph=...)`` asks."""
        return bool(self.uri_positions(uri))

    # --- terms ---------------------------------------------------------------------------------------------

    def read_term(self, node, *, max_expression_depth: int = DEFAULT_EXPRESSION_DEPTH) -> TermRead:
        """An RDF term structured. No limit, cycle or unknown construct raises: it is a node of the expression."""
        if not isinstance(node, (URIRef, Literal, BNode)):
            raise TypeError(f"{type(node).__name__} is not an RDF term")
        built = build_expression(self.graph, node, types_of=self.catalog.types_of, max_depth=MAX_EXPRESSION_DEPTH,
                                 max_nodes=DEFAULT_MAX_EXPRESSION_NODES)
        return self._term(built, _depth(max_expression_depth))

    def _term(self, built: OntologyExpression, limit: int) -> TermRead:
        try:
            whole = validate_expression(built)
        except ContractViolation:  # e.g. a URIRef that is no absolute IRI: the graph holds it, no contract can
            whole = {"expression_type": "unsupported", "construct": "a term no ontology contract can state",
                     "expression_id": None}
        expression, omitted = cut_expression(whole, limit)
        kind = expression["expression_type"]
        if kind == "named_entity":
            stated: Dict[str, Any] = {"uri": expression["uri"]}
        elif kind == "literal":
            stated = {"literal": {key: expression[key] for key in ("lexical_form", "datatype", "language")}}
        else:
            stated = {"expression": expression}
        return TermRead(stated, expression, whole, omitted, MappingProxyType(expression_gaps(expression)))

    # --- triples -------------------------------------------------------------------------------------------

    def triples(self, *, subject: Optional[str] = None, predicates: Optional[Iterable[str]] = None,
                object: Optional[Mapping[str, Any]] = None, limit: Optional[int] = None,
                max_expression_depth: int = DEFAULT_EXPRESSION_DEPTH) -> TripleRead:
        """The asserted triples matching a pattern, in order: one hop, never a walk. A named subject that states
        a list construct (``ex:C owl:oneOf (ex:A ex:B)``) gives that expression as its object. ``limit`` is
        optional only around a given node (``subject`` or ``object``); a scan of a predicate must state it, and
        a pattern with nothing given is refused."""
        depth = _depth(max_expression_depth)
        if limit is not None:
            _positive(limit, "limit")
        if subject is None and object is None:
            if predicates is None:
                raise ValueError("a pattern needs a subject, an object or predicates")
            if limit is None:
                raise ValueError("a scan of predicates needs a limit")
        s = None if subject is None else URIRef(_iri(subject, "subject"))
        o = None if object is None else _object_node(object)
        wanted = [None] if predicates is None else [URIRef(_iri(p, "predicate")) for p in sorted(set(predicates))]
        found: List[SchemaTriple] = []
        omitted: Dict[str, int] = {}
        for predicate in wanted:
            for triple in self.graph.triples((s, predicate, o)):
                reason = self._omission(*triple)
                if reason is not None:
                    omitted[reason] = omitted.get(reason, 0) + 1
                else:
                    found.append(self._triple(*triple, depth))
        found.sort(key=_triple_order)
        return TripleRead(tuple(found if limit is None else found[:limit]), len(found), MappingProxyType(omitted))

    def outgoing(self, uri: str, *, predicates: Optional[Iterable[str]] = None, limit: Optional[int] = None,
                 max_expression_depth: int = DEFAULT_EXPRESSION_DEPTH) -> TripleRead:
        return self.triples(subject=uri, predicates=predicates, limit=limit, max_expression_depth=max_expression_depth)

    def incoming(self, uri: str, *, predicates: Optional[Iterable[str]] = None, limit: Optional[int] = None,
                 max_expression_depth: int = DEFAULT_EXPRESSION_DEPTH) -> TripleRead:
        return self.triples(object={"uri": uri}, predicates=predicates, limit=limit,
                            max_expression_depth=max_expression_depth)

    @staticmethod
    def _omission(subject, predicate, _object) -> Optional[str]:
        if predicate in _RDF_LIST_NODES:
            return "rdf_list_encoding"
        if isinstance(subject, BNode):
            return "anonymous_subject"
        return None if is_iri(str(subject)) and is_iri(str(predicate)) else "invalid_iri"

    def _triple(self, subject, predicate, obj, depth: int) -> SchemaTriple:
        if predicate in _LIST_CONSTRUCTS:
            term = self._term(build_list_construct(self.graph, subject, predicate, obj, types_of=self.catalog.types_of,
                                                   max_depth=MAX_EXPRESSION_DEPTH,
                                                   max_nodes=DEFAULT_MAX_EXPRESSION_NODES), depth)
        else:
            term = self.read_term(obj, max_expression_depth=depth)
        key = None if "expression" in term.object else fact_key(str(subject), str(predicate), term.object)
        return SchemaTriple(str(subject), str(predicate), term, key)

    # --- structures ----------------------------------------------------------------------------------------

    def declarations(self, uri: str, kind: str, *, max_expression_depth: int = DEFAULT_EXPRESSION_DEPTH
                     ) -> Tuple[SchemaTriple, ...]:
        """One triple per ``domain`` or ``range`` declaration of ``uri``, unmerged, in the catalog's order."""
        if kind not in DECLARATION_PREDICATES:
            raise ValueError(f"{kind!r} is not one of {', '.join(DECLARATION_PREDICATES)}")
        return tuple(sorted(self.outgoing(uri, predicates=[str(p) for p in DECLARATION_PREDICATES[kind]],
                                          max_expression_depth=max_expression_depth).triples, key=_catalog_order))

    def characteristics(self, uri: str) -> List[Dict[str, str]]:
        """``{"characteristic", "fact_key"}`` of each one ``uri`` is typed with, in the contract's order."""
        subject = URIRef(_iri(uri, "uri"))
        found = {name: type_iri for type_iri, name in CHARACTERISTIC_TYPES.items()
                 if (subject, RDF.type, URIRef(type_iri)) in self.graph}
        return [{"characteristic": name, "fact_key": fact_key(uri, str(RDF.type), {"uri": found[name]})}
                for name in PROPERTY_CHARACTERISTICS if name in found]

    def read_lists(self, subject: str, predicate: str, *, max_items: int = MAX_LIST_ITEMS,
                   max_expression_depth: int = DEFAULT_EXPRESSION_DEPTH) -> Tuple[ListRead, ...]:
        """One ListRead per triple ``(subject, predicate, ?)``, its object read as an RDF list. A cycle, a
        malformed list or one over ``max_items`` is a ``problem``, never a partial list. In order of their
        contents (problems last)."""
        s, p = URIRef(_iri(subject, "subject")), URIRef(_iri(predicate, "predicate"))
        depth, reads = _depth(max_expression_depth), []
        _positive(max_items, "max_items")
        for head in self.graph.objects(s, p):
            try:
                members = read_rdf_list(self.graph, head, max_items)
            except ListProblem as problem:
                reads.append(ListRead((), problem.kind))
                continue
            reads.append(ListRead(tuple(self.read_term(m, max_expression_depth=depth) for m in members), None))
        return tuple(sorted(reads, key=lambda read: (read.problem or "", _canonical([m.object for m in read.members]),
                                                     _canonical([m.whole for m in read.members]))))

    def property_chains(self, uri: str, *, max_items: int = MAX_LIST_ITEMS) -> ChainRead:
        """The ``owl:propertyChainAxiom``s of ``uri`` as ``RestrictedProperty`` lists: a member is a property or,
        written as a blank node, the inverse of one. Chains in order of their contents."""
        subject = URIRef(_iri(uri, "uri"))
        _positive(max_items, "max_items")
        chains, problems = [], []
        for head in self.graph.objects(subject, OWL.propertyChainAxiom):
            try:
                members = read_rdf_list(self.graph, head, max_items)
            except ListProblem as problem:
                problems.append(problem.kind)
                continue
            chain = [read_restricted_property(self.graph, member) for member in members]
            if len(chain) < 2:
                problems.append("too_short")
            elif any(item is None or not is_iri(item["uri"]) for item in chain):
                problems.append("unsupported_member")
            elif chain not in chains:
                chains.append(chain)
        return ChainRead(tuple(sorted(chains, key=_canonical)), tuple(sorted(problems)))
