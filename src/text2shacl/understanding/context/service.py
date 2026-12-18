"""Ontology Context, executed: an EffectiveContextRequest -> registry checks -> an operation over the
OntologyCatalog and the graph -> a ContextResponse. Implemented: ``describe_entities``, ``compare_entities`` and
``get_property_structure``, ``find_properties``, ``check_relation``, ``get_hierarchy``, ``get_axioms``,
``get_neighborhood`` and ``find_connections``: every operation of the registry.

    response = execute_context_request(request, catalog=catalog, mentions={"C1.M1": mention},
                                       new_evidence_id=allocator)

The registry (``ontology_context_operations.yaml``) says which operations exist, who may request them and
their parameters; this module says how some of them run. An operation declared but without an executor
here is answered ``operation_not_implemented`` — distinct from an unknown operation, which the registry
refuses. ``context_profiles.yaml`` (Initial Context's retrieval profiles) is another matter.

Retrieval is not authorization: an entity described or compared here is evidence only. Nothing here
creates an EntityLink, accepts a term or decides a link; ``compare_entities`` never ranks, scores or
selects — only the Ontology Linker decides.

Inputs are explicit — the request, the catalog, the registry, the mention store (``mentions``, mention
id -> OntologyMention: ``compare_entities`` reads a mention's text and expected kind there, never from
the request), an optional evidence-id allocator and an optional schema reader (``schema_reader``, the
graph access of operations the catalog cannot answer); no global or execution state is read.
* An executor receives everything it reads in ``ContextExecutionInputs``. The dispatcher, not the executor,
  closes a result: build it -> the operation's ``RESULT_VALIDATORS`` entry -> ``validate_response``
  (citations) -> ContextResponse, so no operation can skip its validator.

* Errors. A malformed EffectiveContextRequest raises (``ContractViolation``: there is no request to
  answer), so do a broken registry or catalog. What a request may legitimately get wrong is answered as
  ``ContextResponse(status="error")``: unknown operation, requester not allowed, invalid parameters or a
  declared value not available yet (the registry's codes, ``unsupported_parameter_value`` for a comparison
  aspect not implemented), operation declared but not implemented. An
  input absent from the ontology is never an error: it is ``not_found`` coverage (``partial``, or
  ``empty`` when nothing was found).
* Incomplete, for two different reasons. A limit reached is a ``TruncationRecord``: the structure could be stated. A
  structure the contracts or the operation cannot state or evaluate is an ``UNSUPPORTED_STRUCTURE`` warning. Either
  makes a response with results ``partial``, and they stay told apart.
* Ontology identity. The catalog has no ontology identity yet: the request's ``ontology_ref.snapshot_id``
  is propagated to the response, not checked against the catalog (lifecycle and caching will).
* Budget. Each operation honours its own size parameters. The run's execution budget (``text2shacl.runtime.execution_budget``) is
  charged by whoever executes a request, and nothing here reads it: the request's own is a view.
* Results are structured data that carry their own provenance — fact keys of annotations and
  declarations, method and version of derived names — with or without evidence.
* Evidence, an optional audit layer. Without an allocator, operations run and create no evidence (no id is
  invented). With one: an EntityCard gets one ``operation_result`` pointer; each asserted fact in a
  CandidateComparison's data becomes an ``ontology_annotation`` or ``ontology_assertion`` Evidence (with its
  fact key) that the aspect cites; so does each triple behind a PropertyStructure, whose chains, RDF lists with no
  key, get one ``operation_result`` pointer, and each declaration behind a PropertyMatch, each HierarchyEdge, each
  Axiom, each asserted RelationCheck, each NeighborhoodTriple and each step of a ConnectionPath; a path as a whole
  is no triple, and has none. Derived names have no triple and no evidence.

Nothing here imports LangGraph, the agents, the inference layer or a model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Set, Tuple

from rdflib.namespace import OWL, RDF, RDFS

from text2shacl.ontology.retrieval.candidates import (
    EXACT_NORMALIZATION_VERSION,
    LEXICAL_NORMALIZATION_VERSION,
    kind_allows,
    normalize_exact,
    normalize_lexical,
)
from text2shacl.ontology.catalog import OntologyCatalog, cut_expression, expression_gaps, is_structural
from text2shacl.understanding.context.contracts import (
    _PROPERTY_FACTS,
    _term_of,
    CHARACTERISTIC_CLASSES,
    HIERARCHY_PREDICATES,
    MATCH_CRITERIA,
    PROPERTY_STRUCTURE_FIELDS,
    RESULT_VALIDATORS,
    UNSUPPORTED_STRUCTURE,
    ContextResponse,
    axiom_type_of,
    direct_match_uris,
    uri_coverage,
    validate_candidate_comparison,
    validate_effective_request,
    validate_response,
)
from text2shacl.understanding.context.registry import (
    OperationRegistry,
    OperationRequestError,
    default_operation_registry,
    requester_allowed,
    validate_operation_request,
)
from text2shacl.understanding.ontology_contracts import PROPERTY_ENTITY_TYPES, validate_entity_card, validate_evidence
from text2shacl.ontology.schema_reader import (
    DECLARATION_PREDICATES,
    DEFAULT_EXPRESSION_DEPTH,
    DEFAULT_TRAVERSAL_PREDICATES,
    MAX_EXPRESSION_DEPTH,
    MAX_LIST_ITEMS,
    OntologySchemaReader,
    SchemaTriple,
    TermRead,
    _triple_order,
)

# produced_by.component of the evidence this service creates.
SERVICE_COMPONENT = "ontology_context"

SCOPE_NOTES = MappingProxyType({
    "describe_entities": "EntityCard projections of the canonical ontology catalogue: asserted data and derived "
                         "names only; an empty requested field means nothing asserted, never negation.",
    "compare_entities": "Ontology data per candidate only: the comparison does not rank, score or select "
                        "candidates; a missing declaration is not negation.",
    "get_property_structure": "Structure directly asserted about each property, each declaration separately: no "
                              "inference, no transitive closure, no semantic ranking; an empty field means nothing "
                              "asserted, never negation. What the contract cannot state (a related anonymous "
                              "property, an unreadable property chain) is omitted and warned about as unsupported.",
    "find_properties": "Structural search over asserted domain and range declarations only: a declaration matches "
                       "when its root is a given URI or a union with it as a direct member. No hierarchy, lexical or "
                       "semantic matching, no ranking: results in URI order. A property with no matching declaration "
                       "says nothing about whether it is the right one. A declaration or union member that could not "
                       "be read matches nothing, and the response warns that the search was incomplete.",
    "check_relation": "Whether this triple is asserted in the snapshot. No inference. not_found means not found in "
                      "this scope, never false.",
    "get_hierarchy": "Asserted edges reached from the given entities, each as written, with its distance. An edge at "
                     "depth 2 or more is no direct relation of the start: only the path of edges states it. An "
                     "equivalence is one explicit edge. No inference, no closure. An anonymous object is returned as "
                     "structure and ends its branch: the operands it names are shown, not walked, and no warning says "
                     "so.",
    "get_axioms": "Asserted axioms of the supported kinds, each triple once. A named superclass or equivalent class "
                  "is a hierarchy edge, not an axiom here. No inference. A form no axiom can state (owl:hasKey, an "
                  "anonymous subject) is omitted and warned about as unsupported; owl:AllDisjointClasses is not read.",
    "get_neighborhood": "Asserted triples around the given entities, each as written, with its smallest distance. "
                        "Without predicate_filters, the RDF, RDFS and OWL relations between concepts only. No "
                        "inference. A structural term (owl:Class, xsd:string) ends a walk. An anonymous expression may be "
                        "returned as structure and is no way through. A term that is only a member of a union, an "
                        "intersection or a list does not see the triple whose object that expression is.",
    "find_connections": "Simple bounded paths of asserted triples, fewest hops first, then in a fixed order of their "
                        "steps: no score, no ranking, and each step is what supports a path. A path never passes "
                        "through a structural term, an anonymous node or an RDF list, and repeats no node, a self-loop "
                        "being a whole path of one hop; a connection they hide may come with no warning. Without allowed_predicates, the RDF, RDFS and OWL "
                        "relations between concepts only. Paths over max_hops are not searched: no path found means none "
                        "within this scope, never that the entities are unrelated.",
})
_NOT_EXECUTED_NOTE = "The request was not executed."

# describe_entities: annotation fields ordered by preferred_languages; declaration fields cut by depth.
_LANGUAGE_FIELDS = frozenset({"labels", "aliases", "definitions", "annotations"})
_DECLARATION_FIELDS = frozenset({"domain_declarations", "range_declarations"})

# compare_entities: the aspects that read the mention (its text, its expected kind).
_MENTION_ASPECTS = frozenset({"lexical_alignment", "entity_type_fit"})


# --- evidence ----------------------------------------------------------------------------------------------

class _EvidenceWriter:
    """The response's evidence: created only with an allocator, each fact once (by fact key or content)."""

    def __init__(self, new_evidence_id: Optional[Callable[[], str]], request: Mapping[str, Any], ontology_ref: str):
        self.new_evidence_id, self.request_id, self.ontology_ref = new_evidence_id, request["request_id"], ontology_ref
        self.records: List[Dict[str, Any]] = []
        self._ids: Dict[Tuple, str] = {}

    def _add(self, key: Tuple, kind: str, fact: Optional[str], payload: Dict[str, Any]) -> List[str]:
        if self.new_evidence_id is None:
            return []
        if key not in self._ids:
            record = validate_evidence({
                "evidence_id": self.new_evidence_id(), "kind": kind, "dedupe_key": fact, "fact_key": fact,
                "ontology_ref": self.ontology_ref,
                "produced_by": {"component": SERVICE_COMPONENT, "request_id": self.request_id}, **payload})
            self.records.append(record)
            self._ids[key] = record["evidence_id"]
        return [self._ids[key]]

    def annotation(self, subject: str, value: Mapping[str, Any]) -> List[str]:
        key = ("annotation", subject, value["predicate"], value["value"], value["language"], value["datatype"])
        return self._add(key, "ontology_annotation", value["fact_key"],
                         {"subject": subject, "predicate": value["predicate"], "value": value["value"],
                          "language": value["language"], "datatype": value["datatype"]})

    def assertion(self, subject: str, declaration: Mapping[str, Any]) -> List[str]:
        expression = declaration["expression"]
        key = ("assertion", subject, declaration["predicate"], json.dumps(expression, sort_keys=True))
        obj = _term_of(expression) or {"expression": expression}
        return self._add(key, "ontology_assertion", declaration["fact_key"],
                         {"subject": subject, "predicate": declaration["predicate"], "object": obj})

    def operation_result(self, pointer: str) -> List[str]:
        return self._add(("result", pointer), "operation_result", None,
                         {"request_id": self.request_id, "result_pointer": pointer, "supporting_evidence_ids": []})


@dataclass
class _Outcome:
    results: List[Dict[str, Any]] = field(default_factory=list)
    coverage: List[Dict[str, str]] = field(default_factory=list)
    truncation: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[Dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True, eq=False)
class ContextExecutionInputs:
    """Everything an executor reads. ``parameters``: validated, defaults applied. ``evidence``: where it records
    the evidence it cites. ``schema()``: the graph, for an operation the catalog cannot answer."""

    catalog: OntologyCatalog
    parameters: Mapping[str, Any]
    mentions: Optional[Mapping[str, Mapping[str, Any]]]
    evidence: _EvidenceWriter
    schema_reader: Optional[OntologySchemaReader] = None

    def schema(self) -> OntologySchemaReader:
        # A caller that wires an operation without its graph is broken, which no request can fix.
        if self.schema_reader is None:
            raise ValueError("this operation reads the ontology graph: execute_context_request needs a schema_reader")
        return self.schema_reader


class _Completeness:
    """What one response leaves out, by its reason: limits reached (``cut``) and structures it cannot state
    (``unsupported``). ``close`` turns them into truncation records and warnings, in a fixed order."""

    def __init__(self):
        self._cuts: Dict[Tuple[str, int], Optional[int]] = {}
        self._unsupported: Dict[Tuple[Optional[str], str], int] = {}

    def cut(self, dimension: str, limit: int, omitted: Optional[int] = None) -> None:
        """``omitted`` None: how much was left out is not known."""
        known = self._cuts.get((dimension, limit), 0)
        self._cuts[(dimension, limit)] = None if omitted is None or known is None else known + omitted

    def unsupported(self, item: Optional[str], what: str, count: int = 1) -> None:
        self._unsupported[(item, what)] = self._unsupported.get((item, what), 0) + count

    def term(self, term: TermRead, item: str, what: str, depth: int) -> None:
        """Of a term returned: its cut, and what its whole form lacks whatever the requested depth."""
        if term.omitted_nodes:
            self.cut("max_expression_depth", depth, term.omitted_nodes)
        gaps = expression_gaps(term.whole)
        if gaps.get("truncated"):  # the markers of a catalog limit (depth 8 or 256 nodes): their size is unknown
            self.cut("expression_build_limit", MAX_EXPRESSION_DEPTH)
        unreadable = gaps.get("unsupported", 0) + gaps.get("cycle_ref", 0)
        if unreadable:
            self.unsupported(item, f"{what}: expression nodes that could not be read (unsupported or cyclic)", unreadable)

    def close(self, outcome: _Outcome) -> None:
        outcome.truncation.extend({"dimension": dimension, "limit": limit, "omitted": omitted}
                                  for (dimension, limit), omitted in sorted(self._cuts.items()))
        outcome.warnings.extend({"code": UNSUPPORTED_STRUCTURE, "item": item, "message": f"{what}: {count}"}
                                for (item, what), count in self._unsupported.items())


def _uri_status(inputs: ContextExecutionInputs, uri: str, applicable: bool) -> str:
    # What the graph holds beyond an applicable catalog entry is not_applicable, never not_found.
    return uri_coverage(catalogued=applicable, in_graph=applicable or inputs.schema().contains_uri(uri))


# --- describe_entities -------------------------------------------------------------------------------------

def _by_language(values: List[Dict[str, Any]], preferred: List[str]) -> List[Dict[str, Any]]:
    # An ordering preference, never a filter: values in a preferred language first (in the preference's
    # order, tags compared case-insensitively and exactly), then every other value, language-less included,
    # in the catalog's order.
    if not preferred:
        return values
    rank = {tag.lower(): n for n, tag in enumerate(preferred)}
    return sorted(values, key=lambda value: rank.get((value["language"] or "").lower(), len(rank)))


def _describe_entities(inputs: ContextExecutionInputs, outcome: _Outcome) -> None:
    """One EntityCard per found URI, in the request's order (a request-oriented operation:
    ``one_per_found_input``); exactly the requested ``fields`` — a requested field the entity lacks is an
    empty list (or None), listed in ``fields_included``; annotation values ordered by
    ``preferred_languages``; domain/range expressions cut at ``max_expression_depth``."""
    catalog, parameters, evidence = inputs.catalog, inputs.parameters, inputs.evidence
    fields, preferred, limit = parameters["fields"], parameters["preferred_languages"], parameters["max_expression_depth"]
    omitted_total = 0
    for uri in parameters["entity_uris"]:
        if uri not in catalog:
            outcome.coverage.append({"input": uri, "status": "not_found"})
            continue
        outcome.coverage.append({"input": uri, "status": "found"})
        entity = catalog[uri]  # a copy: the catalog is never changed
        card: Dict[str, Any] = {"uri": uri, "entity_types": entity["entity_types"], "fields_included": list(fields),
                                "truncation": [], "evidence_ids": []}
        for name in fields:
            value = entity[name]
            if name in _LANGUAGE_FIELDS:
                value = _by_language(value, preferred)
            if name in _DECLARATION_FIELDS:
                omitted = 0
                for declaration in value:
                    declaration["expression"], count = cut_expression(declaration["expression"], limit)
                    omitted += count
                if omitted:
                    card["truncation"].append({"field": name, "reason": "max_depth", "omitted": omitted})
                    omitted_total += omitted
            card[name] = value
        card["evidence_ids"] = evidence.operation_result(f"results[{len(outcome.results)}]")
        outcome.results.append(validate_entity_card(card))
    if omitted_total:
        outcome.truncation.append({"dimension": "max_expression_depth", "limit": limit, "omitted": omitted_total})


# --- compare_entities --------------------------------------------------------------------------------------
#
# Each aspect executor gives, for one candidate, its typed data (with the catalog's provenance: fact keys,
# derived methods), an equality key and the evidence it cites (empty without an allocator). Two candidates
# share an aspect when their keys are equal — a structural equality, never a similarity:
#   lexical_alignment      the set of (match_kind, text) of the aligned names: both align with the mention
#                          the same way through the same texts, whichever kind of name carries them;
#   entity_type_fit        (the set of entity types, compatible) — the expected kind is the mention's;
#   declared_domain_range  the multisets of domain and of range declarations (predicate + expression), fact
#                          keys aside: those name each candidate's own triples;
#   annotations            per field, the multiset of (predicate, value, language, datatype, value_kind),
#                          fact keys aside.

def _canonical(items) -> Tuple[str, ...]:
    return tuple(sorted(json.dumps(item, sort_keys=True) for item in items))


def _lexical_alignment(uri, entity, mention, evidence):
    text, alignments, cited = mention["text"], [], []
    names = ([("label", value) for value in entity["labels"]] + [("alias", value) for value in entity["aliases"]]
             + [("derived_name", name) for name in entity["derived_names"]])
    for source, name in names:
        value = name["value"]
        if value == text:
            match, normalization = "literal_exact", None
        elif normalize_exact(value) == normalize_exact(text):
            match, normalization = "normalized_exact", EXACT_NORMALIZATION_VERSION
        elif normalize_lexical(value) == normalize_lexical(text):
            match, normalization = "lexical_normalized", LEXICAL_NORMALIZATION_VERSION
        else:
            continue
        if source == "derived_name":
            alignment = {"source_kind": source, "text": value, "language": None, "match_kind": match,
                         "normalization": normalization, "predicate": None, "fact_key": None,
                         "derived_method": name["method"], "derived_method_version": name["method_version"]}
        else:
            alignment = {"source_kind": source, "text": value, "language": name["language"], "match_kind": match,
                         "normalization": normalization, "predicate": name["predicate"],
                         "fact_key": name["fact_key"], "derived_method": None, "derived_method_version": None}
            cited += evidence.annotation(uri, name)
        if alignment not in alignments:
            alignments.append(alignment)
    key = frozenset((a["match_kind"], a["text"]) for a in alignments)
    return {"alignments": alignments}, key, cited


def _entity_type_fit(uri, entity, mention, evidence):
    types, kind = entity["entity_types"], mention["expected_kind"]
    compatible = kind_allows(kind, types)
    return {"entity_types": types, "expected_kind": kind, "compatible": compatible}, (frozenset(types), compatible), []


def _declared_domain_range(uri, entity, mention, evidence):
    data = {"domain_declarations": entity["domain_declarations"], "range_declarations": entity["range_declarations"]}
    cited = [i for field in data for declaration in data[field] for i in evidence.assertion(uri, declaration)]
    key = tuple(_canonical({"predicate": d["predicate"], "expression": d["expression"]} for d in data[field])
                for field in data)
    return data, key, cited


def _annotations(uri, entity, mention, evidence):
    data = {field: entity[field] for field in ("labels", "aliases", "definitions", "annotations")}
    cited = [i for field in data for value in data[field] for i in evidence.annotation(uri, value)]
    key = tuple(_canonical({k: v for k, v in value.items() if k != "fact_key"} for value in data[field])
                for field in data)
    return data, key, cited


# The comparison aspects this service executes: exactly the registry's available comparison_aspects (a test
# keeps them equal). Which values a request may use is the registry's to say, not this table's.
COMPARISON_ASPECT_EXECUTORS = MappingProxyType({
    "lexical_alignment": _lexical_alignment, "entity_type_fit": _entity_type_fit,
    "declared_domain_range": _declared_domain_range, "annotations": _annotations})


def _compare_entities(inputs: ContextExecutionInputs, outcome: _Outcome) -> None:
    """One CandidateComparison per found candidate, in the request's order (``one_per_candidate``): per
    requested aspect, the candidate's structured data and which other compared candidates share it
    (``shared_with``) or not (``different_from``). Only the given candidates, only the catalog; no retrieval
    score, no rank, no selection."""
    catalog, parameters, mentions, evidence = inputs.catalog, inputs.parameters, inputs.mentions, inputs.evidence
    aspects = parameters["comparison_aspects"]
    missing = [aspect for aspect in aspects if aspect not in COMPARISON_ASPECT_EXECUTORS]
    if missing:  # the registry lets only available aspects through: this is drift, not a request error
        raise ValueError(f"available comparison aspects without an executor: {', '.join(missing)}")
    mention_id = parameters["mention"]
    entities: Dict[str, Dict[str, Any]] = {}
    for uri in parameters["candidate_uris"]:
        found = uri in catalog
        outcome.coverage.append({"input": uri, "status": "found" if found else "not_found"})
        if found:
            entities[uri] = catalog[uri]
    mention = None
    if _MENTION_ASPECTS & set(aspects):
        mention = (mentions or {}).get(mention_id)
        if mention is not None and mention["mention_id"] != mention_id:
            raise ValueError(f"the mention store holds {mention['mention_id']} under {mention_id}")
        outcome.coverage.append({"input": mention_id, "status": "found" if mention else "not_found"})
        if mention is None:
            outcome.warnings.append({"code": "mention_not_found", "item": mention_id,
                                     "message": "the mention is not in the mention store: aspects that read it "
                                                "(lexical_alignment, entity_type_fit) are not reported"})
    else:
        outcome.coverage.append({"input": mention_id, "status": "not_applicable"})
    computed = [aspect for aspect in aspects if not (aspect in _MENTION_ASPECTS and mention is None)]
    rows = {uri: {aspect: COMPARISON_ASPECT_EXECUTORS[aspect](uri, entity, mention, evidence) for aspect in computed}
            for uri, entity in entities.items()}
    for uri in entities:
        results = []
        for aspect in computed:
            data, key, cited = rows[uri][aspect]
            shared = [other for other in entities if other != uri and rows[other][aspect][1] == key]
            results.append({"aspect": aspect, "data": data, "shared_with": shared,
                            "different_from": [other for other in entities if other != uri and other not in shared],
                            "evidence_ids": list(dict.fromkeys(cited))})
        outcome.results.append(validate_candidate_comparison(
            {"candidate_uri": uri, "mention_id": mention_id, "aspects": results}, list(entities)))


# --- get_property_structure --------------------------------------------------------------------------------
#
# Only an entry that reads as a property: a declared one, or an undeclared IRI whose use says so. An undeclared IRI
# may just as well be a class (the object of an rdfs:domain), which is no property to describe.
_RELATION_PREDICATES = tuple(predicate for predicate, _ in _PROPERTY_FACTS.values())
_PROPERTY_SUBJECT_OF = (*(str(p) for kind in DECLARATION_PREDICATES.values() for p in kind),
                        *_RELATION_PREDICATES, str(OWL.propertyChainAxiom))
_PROPERTY_OBJECT_OF = (*_RELATION_PREDICATES, str(OWL.onProperty))


def _reads_as_property(reader: OntologySchemaReader, uri: str, entity_types: List[str]) -> bool:
    if set(entity_types) & set(PROPERTY_ENTITY_TYPES):
        return True
    if "undeclared" not in entity_types:
        return False
    if "predicate" in reader.uri_positions(uri) or reader.outgoing(uri, predicates=_PROPERTY_SUBJECT_OF).total:
        return True
    incoming = reader.incoming(uri, predicates=_PROPERTY_OBJECT_OF)
    return bool(incoming.total or incoming.omitted)  # a restriction's owl:onProperty has an anonymous subject


class _StructureRead:
    """The fields of the PropertyStructures of one response, read one by one so that one not requested costs nothing.
    Each gives (the field's value, the fact keys behind it, the evidence it cites) and adds up what was left out."""

    def __init__(self, inputs: ContextExecutionInputs, completeness: _Completeness):
        self.reader, self.evidence, self.completeness = inputs.schema(), inputs.evidence, completeness
        self.depth = inputs.parameters["max_expression_depth"]

    def declarations(self, uri: str, kind: str) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
        """One per triple, never merged; a known anonymous expression stays one, with no fact key of its own."""
        declarations, cited = [], []
        for triple in self.reader.declarations(uri, kind, max_expression_depth=self.depth):
            declaration = triple.declaration()
            declarations.append(declaration)
            cited += self.evidence.assertion(uri, declaration)
            self.completeness.term(triple.term, uri, kind, self.depth)
        return declarations, [], cited

    def related(self, uri: str, field: str) -> Tuple[List[str], List[str], List[str]]:
        """The properties a direct triple relates to ``uri``, in the readings the field's contract states; never a
        second hop. An item stated both ways is one item with both keys."""
        predicate, readings = _PROPERTY_FACTS[field]
        items, keys, cited, omitted = set(), set(), [], 0
        for reading in readings:
            read = (self.reader.outgoing if reading == "out" else self.reader.incoming)(uri, predicates=[predicate])
            for triple in read.triples:
                item = triple.subject if reading == "in" else triple.term.object.get("uri")
                if item is None:  # a list of URIs cannot state an anonymous property or a literal
                    omitted += 1
                    continue
                items.add(item)
                keys.add(triple.fact_key)
                cited += self.evidence.assertion(triple.subject, triple.declaration())
            # [ owl:inverseOf p ] is how an expression writes inverse(p): it encodes a term, it relates no property.
            encoding = read.omitted.get("anonymous_subject", 0) if predicate == str(OWL.inverseOf) else 0
            omitted += sum(read.omitted.values()) - encoding
        if omitted:
            self.completeness.unsupported(uri, f"{field}: asserted triples that relate something other than a named "
                                               "property", omitted)
        return sorted(items), sorted(keys), cited

    def characteristics(self, uri: str) -> Tuple[List[str], List[str], List[str]]:
        names, keys, cited = [], [], []
        for item in self.reader.characteristics(uri):
            names.append(item["characteristic"])
            keys.append(item["fact_key"])
            type_class = {"expression_type": "named_entity", "uri": CHARACTERISTIC_CLASSES[item["characteristic"]],
                          "entity_types": []}
            cited += self.evidence.assertion(uri, {"predicate": str(RDF.type), "expression": type_class,
                                                   "fact_key": item["fact_key"]})
        return names, keys, cited

    def chains(self, uri: str, pointer: str) -> Tuple[List[List[Dict[str, Any]]], List[str], List[str]]:
        """Whole chains only. One over the list limit is a truncation; one that cannot be read at all is left out and
        warned about, never interpreted. A chain has no fact key: what it can cite is a pointer to this field."""
        read = self.reader.property_chains(uri)
        for problem in read.problems:
            if problem == "too_long":
                self.completeness.cut("property_chain_items", MAX_LIST_ITEMS, 1)
            else:
                self.completeness.unsupported(uri, f"property_chains: axioms left out as {problem}")
        return list(read.chains), [], self.evidence.operation_result(pointer) if read.chains else []

    def field(self, name: str, uri: str, pointer: str) -> Tuple[List[Any], List[str], List[str]]:
        if name in DECLARATION_PREDICATES:
            return self.declarations(uri, name)
        if name == "characteristics":
            return self.characteristics(uri)
        if name == "property_chains":
            return self.chains(uri, pointer)
        return self.related(uri, PROPERTY_STRUCTURE_FIELDS[name])


def _get_property_structure(inputs: ContextExecutionInputs, outcome: _Outcome) -> None:
    """One PropertyStructure per property found, in the request's order (``one_per_found_input``); exactly the
    ``include``d fields, an ``include`` value naming its field through ``PROPERTY_STRUCTURE_FIELDS``. A URI in the
    graph that is no property is ``not_applicable``, not ``not_found``."""
    catalog, reader = inputs.catalog, inputs.schema()
    completeness = _Completeness()
    read = _StructureRead(inputs, completeness)
    for uri in inputs.parameters["property_uris"]:
        applicable = uri in catalog and _reads_as_property(reader, uri, catalog.types_of(uri))
        status = _uri_status(inputs, uri, applicable)
        outcome.coverage.append({"input": uri, "status": status})
        if status != "found":
            continue
        structure: Dict[str, Any] = {"property_uri": uri, "entity_types": catalog.types_of(uri),
                                     "fields_included": list(inputs.parameters["include"])}
        support, cited = set(), []
        for name in inputs.parameters["include"]:
            pointer = f"results[{len(outcome.results)}].{PROPERTY_STRUCTURE_FIELDS[name]}"
            structure[PROPERTY_STRUCTURE_FIELDS[name]], keys, field_cited = read.field(name, uri, pointer)
            support.update(keys)
            cited += field_cited
        structure["support_fact_keys"] = sorted(support)
        structure["evidence_ids"] = list(dict.fromkeys(cited))
        outcome.results.append(structure)
    completeness.close(outcome)


# --- find_properties ---------------------------------------------------------------------------------------

def _matched_declarations(entity: Mapping[str, Any], criterion: str, requested: List[str]) -> List[Dict[str, Any]]:
    """Each declaration of ``criterion`` that matches a requested URI directly, one by one, in the catalog's order."""
    matched = []
    for declaration in entity[f"{criterion}_declarations"]:
        direct = direct_match_uris(declaration["expression"])
        uris = [uri for uri in requested if uri in direct]
        if uris:
            matched.append({"criterion": criterion, "declaration": declaration, "matched_uris": uris})
    return matched


def _note_undecidable(expression: Mapping[str, Any], completeness: _Completeness) -> None:
    # Where direct_match_uris looks and could miss a URI: the root, or a root union's direct members. An unreadable
    # node deeper down cannot change a direct match.
    nodes = expression["operands"] if expression["expression_type"] == "union" else [expression]
    for node in nodes:
        if node["expression_type"] == "truncated":
            completeness.cut("expression_build_limit", MAX_EXPRESSION_DEPTH)
        elif node["expression_type"] in ("unsupported", "cycle_ref"):
            completeness.unsupported(None, "the search is incomplete: declarations of a candidate that could not be "
                                           "evaluated, so a match there may be missing")


def _find_properties(inputs: ContextExecutionInputs, outcome: _Outcome) -> None:
    """The catalog's properties with (a domain matching any ``domain_uris``) AND (a range matching any ``range_uris``),
    a criterion with no URIs not being one; ``property_kinds`` then filters them, by their types. In URI order, at most
    ``limit``: no score, no rank. Nothing but declarations is read: never a label, an alias or a definition."""
    catalog, parameters = inputs.catalog, inputs.parameters
    inputs.schema()  # whatever the inputs: a miswired caller fails on every request, not on some
    if parameters["match_mode"] != "direct":  # the registry lets only direct through: this is drift, no request's error
        raise ValueError(f"match_mode {parameters['match_mode']!r} has no implementation")
    criteria = [(criterion, parameters[f"{criterion}_uris"]) for criterion in MATCH_CRITERIA
                if parameters[f"{criterion}_uris"]]
    # A URI asked for on both sides is one input. A filter is not an authorization, and a structural term (xsd:string)
    # is a filter like any other: it is not_applicable as an entity and still matches what declares it.
    for uri in dict.fromkeys(uri for _, requested in criteria for uri in requested):
        outcome.coverage.append({"input": uri, "status": _uri_status(inputs, uri, uri in catalog)})
    # An undeclared IRI with a domain or range declaration is used as a property, but has no kind to filter by.
    accepted = set(parameters["property_kinds"]) or {*PROPERTY_ENTITY_TYPES, "undeclared"}
    matches, completeness = [], _Completeness()
    for uri in sorted(catalog.uris()):
        if not set(catalog.types_of(uri)) & accepted:
            continue
        entity = catalog[uri]
        for criterion, _ in criteria:
            for declaration in entity[f"{criterion}_declarations"]:
                _note_undecidable(declaration["expression"], completeness)
        found = [_matched_declarations(entity, criterion, requested) for criterion, requested in criteria]
        if all(found):
            matches.append((uri, entity, [item for items in found for item in items]))
    limit = parameters["limit"]
    if len(matches) > limit:
        completeness.cut("limit", limit, len(matches) - limit)
    completeness.close(outcome)
    for uri, entity, matched in matches[:limit]:
        cited = [i for item in matched for i in inputs.evidence.assertion(uri, item["declaration"])]
        outcome.results.append({"property_uri": uri, "entity_types": entity["entity_types"],
                                "matched_on": [criterion for criterion, _ in criteria],
                                "matched_declarations": matched,
                                "declaration_evidence_ids": list(dict.fromkeys(cited))})


# --- check_relation ----------------------------------------------------------------------------------------

def _check_relation(inputs: ContextExecutionInputs, outcome: _Outcome) -> None:
    """Exactly one RelationCheck. ``asserted``: the triple is in the graph, and the result states it as the graph holds
    it (rdflib normalizes literals: "01"^^xsd:integer is "1"), so its key names that triple. ``not_found``: what the
    request asked, as asked; never false. No inference exists to answer anything else."""
    catalog, parameters, reader = inputs.catalog, inputs.parameters, inputs.schema()
    if parameters["evidence_scope"] != "asserted":  # the registry lets only asserted through: drift, no request's error
        raise ValueError(f"evidence_scope {parameters['evidence_scope']!r} has no implementation")
    subject, predicate, asked = parameters["subject_uri"], parameters["predicate_uri"], parameters["object"]
    for uri in dict.fromkeys((subject, predicate, *([asked["uri"]] if "uri" in asked else []))):
        outcome.coverage.append({"input": uri, "status": _uri_status(inputs, uri, uri in catalog)})
    if "literal" in asked:  # a value, no entity the catalog or the graph holds as such
        outcome.coverage.append({"input": asked["literal"]["lexical_form"], "status": "not_applicable"})
    read = reader.triples(subject=subject, predicates=[predicate], object=asked)
    # The reader states a list's encoding as nothing (rdf:first, rdf:rest) and a list construct as an expression.
    stated = [triple for triple in read.triples if "expression" not in triple.term.object]
    triple = stated[0] if stated else None
    unstated = sum(read.omitted.values()) + len(read.triples) - len(stated)
    if triple is None and unstated:
        completeness = _Completeness()
        completeness.unsupported(subject, "triples that exist but are no relation this operation can state", unstated)
        completeness.close(outcome)
    outcome.results.append({
        "subject_uri": subject, "predicate_uri": predicate, "object": triple.term.object if triple else asked,
        "relation_status": "asserted" if triple else "not_found", "evidence_scope": "asserted",
        "fact_key": triple.fact_key if triple else None,
        "evidence_ids": inputs.evidence.assertion(subject, triple.declaration()) if triple else []})


# --- get_hierarchy -----------------------------------------------------------------------------------------
#
# A walk reads asserted triples one hop at a time and returns them as written. It never states what they imply: with
# A -> B -> C it returns (A, B) at depth 1 and (B, C) at depth 2, each with its own triple's key, never (A, C).

_HIERARCHY_RELATIONS = MappingProxyType({"class": ("subclass_of", "equivalent_class"),
                                         "property": ("subproperty_of", "equivalent_property")})
_CLASS_SUBJECT_OF = (str(RDFS.subClassOf), str(OWL.equivalentClass), str(OWL.disjointWith))
_CLASS_OBJECT_OF = (*_CLASS_SUBJECT_OF, str(RDF.type), *(str(p) for kind in DECLARATION_PREDICATES.values() for p in kind))


def _reads_as_class(reader: OntologySchemaReader, uri: str, entity_types: List[str]) -> bool:
    if "class" in entity_types:
        return True
    return "undeclared" in entity_types and bool(reader.outgoing(uri, predicates=_CLASS_SUBJECT_OF).total
                                                 or reader.incoming(uri, predicates=_CLASS_OBJECT_OF).total)


class _Walk:
    """One get_hierarchy's edges. ``steps``: what one node gives in one direction, (relation, triple, the node a walk
    may go on to). A literal or an anonymous subject is no edge the contract can state: ``omissions`` holds them per
    node and predicate, so that reading a node again (both directions) does not count them twice."""

    def __init__(self, reader: OntologySchemaReader, hierarchy: str, include_equivalents: bool, depth: int):
        self.reader, self.depth = reader, depth
        main, equivalent = _HIERARCHY_RELATIONS[hierarchy]
        self.main, self.equivalent = main, equivalent if include_equivalents else None
        self.edges: Dict[Tuple, Tuple[int, str, SchemaTriple]] = {}
        self.omissions: Dict[Tuple[str, str], int] = {}

    def _read(self, node: str, relation: str, reading: str) -> Iterator[Tuple[str, SchemaTriple, Optional[str]]]:
        predicate = HIERARCHY_PREDICATES[relation]
        read = (self.reader.outgoing if reading == "out" else self.reader.incoming)(
            node, predicates=[predicate], max_expression_depth=self.depth)
        literal = sum(1 for triple in read.triples if "literal" in triple.term.object)
        self.omissions[(node, f"{relation}/{reading}")] = literal + sum(read.omitted.values())
        for triple in read.triples:
            if "literal" not in triple.term.object:
                # Never on from an anonymous object, or from a structural term: owl:Thing has everything below it.
                onward = triple.subject if reading == "in" else triple.term.object.get("uri")
                yield relation, triple, None if onward is None or is_structural(onward) else onward

    def steps(self, node: str, direction: str) -> Iterator[Tuple[str, SchemaTriple, Optional[str]]]:
        yield from self._read(node, self.main, "out" if direction == "up" else "in")
        if self.equivalent:  # symmetric: as written either way, and in both directions
            yield from self._read(node, self.equivalent, "out")
            yield from self._read(node, self.equivalent, "in")

    def _keyed_steps(self, node: str, direction: str) -> Iterator[Tuple[Tuple, str, SchemaTriple, Optional[str]]]:
        # An edge's identity: its key names its triple, however often it is read. Two triples with equal anonymous
        # objects have no key and stay two edges.
        twins: Dict[Tuple, int] = {}
        for relation, triple, onward in self.steps(node, direction):
            key = (triple.subject, relation, triple.fact_key or _canonical([triple.term.whole]))
            if triple.fact_key is None:
                twins[key] = twins.get(key, 0) + 1
                key = (*key, twins[key])
            yield key, relation, triple, onward

    def walk(self, starts: Iterable[str], direction: str, max_depth: int) -> bool:
        """Breadth first, each node once: a cycle ends the walk, and each edge keeps its smallest depth. Returns whether
        ``max_depth`` left an edge unread."""
        visited: Set[str] = set(starts)
        frontier = sorted(visited)
        for depth in range(1, max_depth + 1):
            reached: Set[str] = set()
            for node in frontier:
                for key, relation, triple, onward in self._keyed_steps(node, direction):
                    if key not in self.edges or depth < self.edges[key][0]:
                        self.edges[key] = (depth, relation, triple)
                    if onward is not None and onward not in visited:
                        reached.add(onward)
            visited |= reached
            frontier = sorted(reached)
            if not frontier:
                return False
        known = dict(self.omissions)  # what lies beyond max_depth was not read for the response: only whether it exists
        beyond = any(key not in self.edges for node in frontier for key, *_ in self._keyed_steps(node, direction))
        self.omissions = known
        return beyond


def _get_hierarchy(inputs: ContextExecutionInputs, outcome: _Outcome) -> None:
    """Asserted edges from each entity of ``hierarchy_kind``, up, down or both (never zigzag: a direction is kept for the
    whole walk), through named nodes, up to ``max_depth`` edges from the nearest start. By depth and then as the reader
    orders triples, so a cut at ``max_results`` keeps the path to whatever it keeps."""
    catalog, parameters, reader = inputs.catalog, inputs.parameters, inputs.schema()
    hierarchy, depth = parameters["hierarchy_kind"], parameters["max_expression_depth"]
    starts = []
    for uri in parameters["entity_uris"]:
        reads_as = _reads_as_class if hierarchy == "class" else _reads_as_property
        status = _uri_status(inputs, uri, uri in catalog and reads_as(reader, uri, catalog.types_of(uri)))
        outcome.coverage.append({"input": uri, "status": status})
        if status == "found":
            starts.append(uri)
    completeness, walk = _Completeness(), _Walk(reader, hierarchy, parameters["include_equivalents"], depth)
    directions = ("up", "down") if parameters["direction"] == "both" else (parameters["direction"],)
    if starts and any([walk.walk(starts, direction, parameters["max_depth"]) for direction in directions]):
        completeness.cut("max_depth", parameters["max_depth"])
    for (node, what), count in sorted(walk.omissions.items()):
        if count:
            completeness.unsupported(node, f"{what}: asserted triples with a literal object or an anonymous subject, "
                                           "which no hierarchy edge states", count)
    edges = sorted(walk.edges.values(), key=lambda edge: (edge[0], *_triple_order(edge[2])))
    limit = parameters["max_results"]
    if len(edges) > limit:
        completeness.cut("max_results", limit, len(edges) - limit)
    for edge_depth, relation, triple in edges[:limit]:
        completeness.term(triple.term, triple.subject, relation, depth)
        cited = inputs.evidence.assertion(triple.subject, triple.declaration())
        outcome.results.append({"subject": triple.subject, "relation": relation, "object": triple.term.expression,
                                "depth": edge_depth, "fact_key": triple.fact_key,
                                "evidence_id": cited[0] if cited else None})
    completeness.close(outcome)


# --- get_axioms --------------------------------------------------------------------------------------------

_AXIOM_PREDICATES = tuple(str(p) for p in (RDFS.subClassOf, OWL.equivalentClass, OWL.disjointWith, OWL.oneOf))
_DISJOINT_WITH = str(OWL.disjointWith)
# Statements about a named subject that no Axiom can state, whatever the request's axiom_types.
_UNSUPPORTED_AXIOMS = tuple(str(p) for p in (OWL.hasKey, OWL.disjointUnionOf, OWL.unionOf, OWL.intersectionOf,
                                             OWL.complementOf, OWL.onProperty))


def _get_axioms(inputs: ContextExecutionInputs, outcome: _Outcome) -> None:
    """The requested kinds of axiom about each entity: one Axiom per triple, of its one classification
    (``axiom_type_of``, from the whole expression, before any cut). Disjointness is symmetric, so a triple stating it
    towards an entity is about that entity too, as written. In the reader's order of triples, at most ``max_results``."""
    catalog, parameters, reader = inputs.catalog, inputs.parameters, inputs.schema()
    wanted, depth = set(parameters["axiom_types"]), parameters["max_expression_depth"]
    completeness, axioms, seen = _Completeness(), [], set()
    for uri in parameters["entity_uris"]:
        status = _uri_status(inputs, uri, uri in catalog)
        outcome.coverage.append({"input": uri, "status": status})
        if status != "found":
            continue
        triples = list(reader.outgoing(uri, predicates=_AXIOM_PREDICATES, max_expression_depth=depth).triples)
        incoming = reader.incoming(uri, predicates=_AXIOM_PREDICATES[:3], max_expression_depth=depth)
        triples += [triple for triple in incoming.triples if triple.predicate == _DISJOINT_WITH]
        for reason, count in sorted(incoming.omitted.items()):
            completeness.unsupported(uri, f"axioms not stated: {reason.replace('_', ' ')}", count)
        for read in reader.outgoing(uri, predicates=_UNSUPPORTED_AXIOMS, max_expression_depth=depth).triples:
            completeness.unsupported(uri, f"axioms not stated: {read.predicate}")
        for triple in triples:
            axiom_type = axiom_type_of(triple.predicate, triple.term.whole)
            if "literal" in triple.term.object:
                completeness.unsupported(uri, f"axioms not stated: {triple.predicate} with a literal object")
            elif axiom_type is None:
                # A named superclass or equivalent is a hierarchy edge. An owl:oneOf that is no list of terms is no axiom.
                if triple.predicate == str(OWL.oneOf):
                    completeness.unsupported(uri, "axioms not stated: an owl:oneOf that cannot be read")
            elif axiom_type in wanted and not (triple.fact_key and triple.fact_key in seen):
                seen.add(triple.fact_key)
                axioms.append((axiom_type, triple))
    axioms.sort(key=lambda axiom: _triple_order(axiom[1]))
    limit = parameters["max_results"]
    if len(axioms) > limit:
        completeness.cut("max_results", limit, len(axioms) - limit)
    for axiom_type, triple in axioms[:limit]:
        completeness.term(triple.term, triple.subject, axiom_type, depth)
        cited = inputs.evidence.assertion(triple.subject, triple.declaration())
        outcome.results.append({"subject": triple.subject, "axiom_type": axiom_type, "predicate": triple.predicate,
                                "expression": triple.term.expression, "fact_key": triple.fact_key,
                                "evidence_id": cited[0] if cited else None})
    completeness.close(outcome)


# --- the walk get_neighborhood and find_connections share ------------------------------------------------------
#
# One hop around a named node: asserted triples only, as written. ``end`` is the IRI at the triple's other end (None:
# a literal or an anonymous object, where no walk can go). A structural term is an end, never a way through: every
# class reaches owl:Class by rdf:type, so going on from it would connect the whole ontology.

_Adjacent = Tuple[str, SchemaTriple, Optional[str]]
_READINGS = MappingProxyType({"outgoing": ("out",), "incoming": ("in",), "both": ("out", "in"),
                              "forward": ("out",)})
_INVERSE_OF = str(OWL.inverseOf)


def _adjacent(reader: OntologySchemaReader, node: str, predicates: List[str], readings: Tuple[str, ...]
              ) -> Tuple[List[_Adjacent], int]:
    """The node's triples, and how many exist that no result can state (a list's encoding, an anonymous subject)."""
    adjacent: List[_Adjacent] = []
    omitted = 0
    if "out" in readings:
        read = reader.outgoing(node, predicates=predicates)
        omitted += sum(read.omitted.values())
        adjacent += [("out", triple, triple.term.object.get("uri")) for triple in read.triples]
    if "in" in readings:
        # [ owl:inverseOf p ] is how an expression writes inverse(p): it encodes a term, it relates no property.
        encoding = reader.incoming(node, predicates=[_INVERSE_OF]) if _INVERSE_OF in predicates else None
        read = reader.incoming(node, predicates=[p for p in predicates if p != _INVERSE_OF])
        omitted += sum(read.omitted.values())
        triples = list(read.triples)
        if encoding is not None:
            triples += encoding.triples
            omitted += sum(encoding.omitted.values()) - encoding.omitted.get("anonymous_subject", 0)
        # A self-loop read both ways is one triple: it stays the outgoing one.
        adjacent += [("in", triple, triple.subject) for triple in triples
                     if "out" not in readings or triple.subject != node]
    return adjacent, omitted


def _keyed(adjacent: List[_Adjacent]) -> Iterator[Tuple[Tuple, str, SchemaTriple, Optional[str]]]:
    # A triple's identity: its key, however often it is read. Equal anonymous objects have none and stay two.
    twins: Dict[Tuple, int] = {}
    for reading, triple, end in adjacent:
        key = (triple.subject, triple.predicate, triple.fact_key or _canonical([triple.term.whole]))
        if triple.fact_key is None:
            twins[key] = twins.get(key, 0) + 1
            key = (*key, twins[key])
        yield key, reading, triple, end


# --- get_neighborhood --------------------------------------------------------------------------------------

def _get_neighborhood(inputs: ContextExecutionInputs, outcome: _Outcome) -> None:
    """The asserted triples around the anchors, breadth first from all of them at once: each triple once, at its
    smallest distance from any anchor, as written, with the direction that first reached it (outgoing on a tie). By
    distance and then as the reader orders triples, so a cut at ``max_results`` keeps what is nearest."""
    catalog, parameters, reader = inputs.catalog, inputs.parameters, inputs.schema()
    predicates = parameters["predicate_filters"] or list(DEFAULT_TRAVERSAL_PREDICATES)
    readings = _READINGS[parameters["direction"]]
    anchors = []
    for uri in parameters["entity_uris"]:
        status = _uri_status(inputs, uri, uri in catalog)
        outcome.coverage.append({"input": uri, "status": status})
        if status == "found":
            anchors.append(uri)
    completeness = _Completeness()
    edges: Dict[Tuple, Tuple[Tuple[int, bool], str, SchemaTriple]] = {}
    visited: Set[str] = set(anchors)
    frontier = sorted(visited)
    for distance in range(1, parameters["max_depth"] + 1):
        reached: Set[str] = set()
        for node in frontier:
            adjacent, omitted = _adjacent(reader, node, predicates, readings)
            if omitted:
                completeness.unsupported(node, "asserted triples with an anonymous subject or a list's encoding, which "
                                               "no result can state", omitted)
            for key, reading, triple, end in _keyed(adjacent):
                rank = (distance, reading != "out")
                if key not in edges or rank < edges[key][0]:
                    edges[key] = (rank, reading, triple)
                if end is not None and end not in visited and not is_structural(end):
                    reached.add(end)
        visited |= reached
        frontier = sorted(reached)
        if not frontier:
            break
    else:
        if any(key not in edges for node in frontier
               for key, *_ in _keyed(_adjacent(reader, node, predicates, readings)[0])):
            completeness.cut("max_depth", parameters["max_depth"])
    ordered = sorted(edges.values(), key=lambda edge: (edge[0][0], *_triple_order(edge[2])))
    limit = parameters["max_results"]
    if len(ordered) > limit:
        completeness.cut("max_results", limit, len(ordered) - limit)
    for (distance, _), reading, triple in ordered[:limit]:
        completeness.term(triple.term, triple.subject, triple.predicate, DEFAULT_EXPRESSION_DEPTH)
        cited = inputs.evidence.assertion(triple.subject, triple.declaration())
        outcome.results.append({"subject": triple.subject, "predicate": triple.predicate, "object": triple.term.object,
                                "direction": "outgoing" if reading == "out" else "incoming", "distance": distance,
                                "fact_key": triple.fact_key, "evidence_id": cited[0] if cited else None})
    completeness.close(outcome)


# --- find_connections --------------------------------------------------------------------------------------
#
# Breadth first over simple paths, so the fewest hops come first, with no weight of any kind. A path repeats no node,
# which also ends every cycle; the one exception is a self-loop, which is a whole path of one hop.

# Candidate steps one request may explore. max_hops and max_paths do not bound a dense graph: the number of paths grows
# with its fan-out to the power of the hops. Local to this operation, and a limit of this version, not a request budget.
MAX_SEARCH_STATES = 10_000


def _uris_named(expression: Any) -> Iterator[str]:
    if isinstance(expression, Mapping):
        for key, value in expression.items():
            if key == "uri":
                yield value
            else:
                yield from _uris_named(value)
    elif isinstance(expression, list):
        for item in expression:
            yield from _uris_named(item)


def _note_blocked(term: TermRead, node: str, targets: Set[str], completeness: _Completeness) -> None:
    # An anonymous object is no node of a path. It only matters where it may hide a connection: a target named inside
    # it, or a form that cannot be read. Every class with a restriction has an anonymous object, and that alone says
    # nothing about this search. A connection further on, through what the expression names, is not looked for.
    gaps = expression_gaps(term.whole)
    if gaps.get("truncated"):
        completeness.cut("expression_build_limit", MAX_EXPRESSION_DEPTH)
    if gaps.get("unsupported") or gaps.get("cycle_ref") or targets & set(_uris_named(term.whole)):
        completeness.unsupported(node, "a connection may pass through an anonymous node, which no path can state")


def _find_connections(inputs: ContextExecutionInputs, outcome: _Outcome) -> None:
    """Each path of at most ``max_hops`` asserted triples from a source to a target, each once. Steps keep the triple as
    written and say how the path walked it. Fewest hops first, then by the steps; at most ``max_paths``. A source must
    be an entity; a target may be anything the graph holds, a structural term too, reached and never gone through."""
    catalog, parameters, reader = inputs.catalog, inputs.parameters, inputs.schema()
    predicates = parameters["allowed_predicates"] or list(DEFAULT_TRAVERSAL_PREDICATES)
    readings = _READINGS[parameters["traversal_direction"]]
    statuses = {uri: _uri_status(inputs, uri, uri in catalog)
                for uri in dict.fromkeys((*parameters["source_uris"], *parameters["target_uris"]))}
    outcome.coverage.extend({"input": uri, "status": status} for uri, status in statuses.items())
    targets = {uri for uri in parameters["target_uris"] if statuses[uri] != "not_found"}
    sources = sorted(uri for uri in parameters["source_uris"] if statuses[uri] == "found")
    completeness = _Completeness()
    around: Dict[str, List[_Adjacent]] = {}

    def steps_from(node: str) -> List[_Adjacent]:
        if node not in around:
            adjacent, omitted = _adjacent(reader, node, predicates, readings)
            if omitted:
                completeness.unsupported(node, "a connection may pass through a triple with an anonymous subject or a "
                                               "list's encoding, which no path can state", omitted)
            for _, triple, _end in adjacent:
                if "expression" in triple.term.object:
                    _note_blocked(triple.term, node, targets, completeness)
            around[node] = [item for item in adjacent if item[2] is not None]
        return around[node]

    states: List[Tuple[str, str, Tuple[Tuple[str, SchemaTriple], ...], frozenset]] = [
        (source, source, (), frozenset((source,))) for source in sources]
    paths: Dict[Tuple, Dict[str, Any]] = {}
    explored, exhausted, level_done = 0, False, 0

    def step_key(reading: str, triple: SchemaTriple) -> Tuple[str, str, str, str]:
        return triple.subject, triple.predicate, triple.term.object["uri"], reading

    for hops in range(1, parameters["max_hops"] + 1):
        following = []
        for source, node, steps, on_path in states:
            for reading, triple, end in steps_from(node):
                explored += 1
                if explored > MAX_SEARCH_STATES:
                    exhausted = True
                    break
                loop = end == node and not steps
                if end in on_path and not loop:
                    continue
                walked = (*steps, (reading, triple))
                if end in targets:
                    key = tuple(step_key(*step) for step in walked)
                    paths.setdefault(key, {"source": source, "target": end, "steps": walked})
                if not loop and not is_structural(end):
                    following.append((source, end, walked, on_path | {end}))
            if exhausted:
                break
        level_done = hops
        states = following
        if exhausted or len(paths) > parameters["max_paths"] or not states:
            break
    complete = not exhausted and (not states or level_done == parameters["max_hops"])
    if exhausted:
        completeness.cut("search_states", MAX_SEARCH_STATES)
    elif states and level_done == parameters["max_hops"]:
        beyond = {node: _adjacent(reader, node, predicates, readings)[0] for node in {state[1] for state in states}}
        if any(item[2] in targets and item[2] not in state[3] for state in states for item in beyond[state[1]]):
            completeness.cut("max_hops", parameters["max_hops"])  # one hop further there is a path, at least
    limit = parameters["max_paths"]
    if len(paths) > limit:
        completeness.cut("max_paths", limit, len(paths) - limit if complete else None)
    for key in sorted(paths, key=lambda steps: (len(steps), steps))[:limit]:
        path = paths[key]
        steps = []
        for reading, triple in path["steps"]:
            cited = inputs.evidence.assertion(triple.subject, triple.declaration())
            steps.append({"subject": triple.subject, "predicate": triple.predicate, "object": triple.term.object["uri"],
                          "direction": "forward" if reading == "out" else "backward", "fact_key": triple.fact_key,
                          "evidence_id": cited[0] if cited else None})
        outcome.results.append({"source_uri": path["source"], "target_uri": path["target"], "steps": steps})
    completeness.close(outcome)


# --- the service -------------------------------------------------------------------------------------------

Executor = Callable[[ContextExecutionInputs, _Outcome], None]
# The implemented operations; an operation of the registry with no entry here is declared but not executable yet.
EXECUTORS: Mapping[str, Executor] = MappingProxyType({"describe_entities": _describe_entities,
                                                      "compare_entities": _compare_entities,
                                                      "get_property_structure": _get_property_structure,
                                                      "find_properties": _find_properties,
                                                      "check_relation": _check_relation,
                                                      "get_hierarchy": _get_hierarchy,
                                                      "get_axioms": _get_axioms,
                                                      "get_neighborhood": _get_neighborhood,
                                                      "find_connections": _find_connections})


def _response(request, status, ontology_ref, scope_note, outcome=None, evidence=(), error=None) -> ContextResponse:
    outcome = outcome or _Outcome()
    return validate_response({
        "request_id": request["request_id"], "request_type": request["request_type"], "status": status,
        "results": outcome.results, "evidence": list(evidence),
        "metadata": {"ontology_ref": ontology_ref, "truncated": bool(outcome.truncation),
                     "truncation": outcome.truncation, "input_coverage": outcome.coverage, "scope_note": scope_note},
        "warnings": outcome.warnings, "error": error})


def _error(request, ontology_ref, code: str, message: str, parameter: Optional[str]) -> ContextResponse:
    return _response(request, "error", ontology_ref, _NOT_EXECUTED_NOTE,
                     error={"code": code, "message": message, "retryable": False, "parameter": parameter})


def execute_context_request(request, *, catalog: OntologyCatalog, registry: Optional[OperationRegistry] = None,
                            mentions: Optional[Mapping[str, Mapping[str, Any]]] = None,
                            new_evidence_id: Optional[Callable[[], str]] = None,
                            schema_reader: Optional[OntologySchemaReader] = None) -> ContextResponse:
    """Execute ``request`` (an EffectiveContextRequest, its envelope validated) against ``catalog``:

    1. the registry (``registry`` or the packaged one) knows the operation (else ``unknown_operation``);
    2. the requester may ask for it (else ``requester_not_allowed`` — the YAML's matrix, nothing hard-coded);
    3. the parameters satisfy the declaration, defaults applied (else the registry's code);
    4. an executor exists (else ``operation_not_implemented``);
    5. the executor runs, and every result it built passes the validator of the operation's result type (a
       failure raises: the service broke its own contract, which is no request's error);
    6. status from the outcome: ``success`` (results, all inputs found, nothing cut or unsupported), ``partial``
       (results, and an input not found, a truncation or an unsupported structure), ``empty`` (no result — not found
       is not an error).

    Each refusal is a ``ContextResponse`` with status ``error`` and nothing executed. ``mentions``: the
    mention store ``compare_entities`` reads. ``new_evidence_id``: the evidence-id allocator (None: no
    evidence). ``schema_reader``: the graph, over this same ``catalog``, for the operations that read it. The
    request, the catalog and the registry are not changed."""
    validate_effective_request(request)
    if not isinstance(catalog, OntologyCatalog):
        raise TypeError(f"{type(catalog).__name__} is not an OntologyCatalog")
    if schema_reader is not None:
        if not isinstance(schema_reader, OntologySchemaReader):
            raise TypeError(f"{type(schema_reader).__name__} is not an OntologySchemaReader")
        if schema_reader.catalog is not catalog:
            raise ValueError("schema_reader reads another catalog than the request's")
    registry = registry or default_operation_registry()
    ontology_ref = request["ontology_ref"]["snapshot_id"]
    operation = request["request_type"]
    try:
        if not requester_allowed(operation, request["requester"], registry):
            return _error(request, ontology_ref, "requester_not_allowed",
                          f"{request['requester']} may not request {operation}", None)
        parameters = validate_operation_request(operation, request["parameters"], registry)["parameters"]
    except OperationRequestError as exc:
        return _error(request, ontology_ref, exc.code, str(exc), exc.parameter)
    executor = EXECUTORS.get(operation)
    if executor is None:
        return _error(request, ontology_ref, "operation_not_implemented",
                      f"{operation} is declared in the operation registry but has no executor yet", None)
    evidence = _EvidenceWriter(new_evidence_id, request, ontology_ref)
    outcome = _Outcome()
    executor(ContextExecutionInputs(catalog, parameters, mentions, evidence, schema_reader), outcome)
    validate_result = RESULT_VALIDATORS[registry.operation(operation).result_type]
    for n, result in enumerate(outcome.results):
        validate_result(result, where=f"results[{n}]")
    unresolved = any(item["status"] == "not_found" for item in outcome.coverage)
    unsupported = any(warning["code"] == UNSUPPORTED_STRUCTURE for warning in outcome.warnings)
    status = "empty" if not outcome.results else "partial" if outcome.truncation or unresolved or unsupported \
        else "success"
    return _response(request, status, ontology_ref, SCOPE_NOTES[operation], outcome, evidence.records)
