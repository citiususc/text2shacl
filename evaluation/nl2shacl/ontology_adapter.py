"""One NL2SHACL ontology snippet as a minimal ontology plus supplementary values.

The policy: serialize only the semantics the snippet states explicitly; never
enrich, infer or invent an assertion. A snippet maps term IRIs to entries; each
entry is one of the structures observed in the frozen dataset, and anything
else is an error (never guessed):

* an entry with RDF content. Its key is the subject, and its fields map as:

      types        rdf:type <t>        one triple per IRI of the list
      label        rdfs:label "..."    the string exactly as given
      description  rdfs:comment "..."  ADAPTER DECISION, not an NL2SHACL
                                       guarantee: the dataset documents the
                                       field as the term's description, and
                                       rdfs:comment is the closest RDF reading.
                                       An empty description states nothing and
                                       is skipped (recorded in the audit)
      domain       rdfs:domain <d>
      range        rdfs:range <r>

  An IRI is written in full (``http://`` or ``https://``) except in one
  observed case: CHEMROF writes ``types`` as the W3C prefixed names
  ``owl:Class`` and ``rdf:Property``. Exactly the prefixes ``owl:`` and
  ``rdf:`` are expanded, to their fixed W3C namespaces (ADAPTER DECISION,
  recorded in the audit); any other prefixed name or IRI form is an error.
      source       not RDF: provenance of the entry, kept in the audit only
      doc_url      not RDF: documentation link, kept in the audit only

* a standalone value: an entry that is exactly ``{"uri_only": true}``. Its key
  is a value the description may refer to, with no relation stating its role.
  RDF cannot hold a lone node without asserting something about it, so it
  produces no triple at all: it becomes ``SupplementaryValue(key, "AMBIGUOUS")``,
  the key kept exactly. Whether it is read as an IRI or as a literal is left to
  the system that consumes it; nothing here decides it from its form.

Input protocols (``INPUT_PROTOCOLS``). ``text2shacl-native`` serializes every RDF
field above. ``paper`` exposes only what the published translator input shows:
the official prompt formatter (``generate_prompts.py``,
``format_ontology_snippet``) prints each term's URI, types, label and
description and never ``domain`` or ``range``, so under ``paper`` those two
fields are withheld (recorded in the audit as ``withheld_fields``). Nothing is
added under either protocol.

The Turtle is the N-Triples subset of Turtle (one ``<s> <p> <o> .`` line per
triple, no prefixes), each distinct triple once, lines sorted: the same snippet
always yields the same bytes. Supplementary values keep the snippet's own order
(the JSON object's, i.e. the source order); a key is unique within a snippet,
so no value can repeat in one case.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Tuple

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS

from text2shacl.workflows import SupplementaryValue

RDF_FIELDS = ("types", "label", "description", "domain", "range")
INPUT_PROTOCOLS = ("paper", "text2shacl-native")
# The RDF fields the published translator input never shows (withheld under the paper protocol).
PAPER_WITHHELD_FIELDS = ("domain", "range")
METADATA_FIELDS = ("source", "doc_url")
STANDALONE_FIELD = "uri_only"
# What the adapter decided rather than read; recorded with every adaptation.
ADAPTER_DECISIONS = (
    "description -> rdfs:comment is an adapter decision, not an NL2SHACL guarantee",
    "an empty description is skipped: it states nothing",
    "source and doc_url are provenance/documentation, kept in the audit, never serialized",
    'an entry {"uri_only": true} becomes SupplementaryValue(key, "AMBIGUOUS") and no triple',
    "the W3C prefixed names owl:<local> and rdf:<local> are expanded to their fixed namespaces",
)
# The only prefixed names the dataset uses, all W3C vocabularies with fixed namespaces.
STANDARD_PREFIXES = {"owl": str(OWL), "rdf": str(RDF)}
_FULL_IRI = re.compile(r"^https?://")
_PREFIXED_NAME = re.compile(r"^([A-Za-z][\w-]*):([A-Za-z_][\w.-]*)$")
_IRI_FORBIDDEN = re.compile(r'[\x00-\x20<>"{}|\\^`]')


class AdapterError(Exception):
    """A snippet the adapter does not recognize; the message names the case, the entity and the field."""


class UnexpectedEntry(AdapterError):
    """An entry or field of a structure or type not observed in the dataset."""


class InvalidIri(AdapterError):
    """A value used as an IRI that is not an absolute IRI writable in N-Triples."""


@dataclass(frozen=True)
class IgnoredField:
    entity: str
    field: str
    value: str


@dataclass(frozen=True)
class AdaptationAudit:
    """How one snippet was adapted. Never sent to a system: for reproducibility and inspection."""

    case_id: str
    entities: int
    triples_emitted: int
    supplementary_values_emitted: int
    field_counts: Mapping[str, int]                # entries holding each field, as read
    ignored_metadata_fields: Tuple[IgnoredField, ...]
    adapter_decisions: Tuple[str, ...]
    prefixed_names_expanded: Tuple[str, ...]       # "<entity>: <field> owl:Class -> <full IRI>"
    warnings: Tuple[str, ...]                      # e.g. an empty description skipped
    input_protocol: str = "text2shacl-native"
    withheld_fields: Tuple[IgnoredField, ...] = ()  # fields the input protocol does not expose


@dataclass(frozen=True)
class AdaptedOntology:
    turtle: str
    supplementary_values: Tuple[SupplementaryValue, ...]
    audit: AdaptationAudit


def _iri(value: Any, case_id: str, entity: str, field: str, expanded: List[str]) -> URIRef:
    """A full http(s) IRI as is, or a W3C prefixed name (``STANDARD_PREFIXES``)
    expanded and recorded in ``expanded``; anything else is an error."""
    if not isinstance(value, str):
        raise UnexpectedEntry(f"{case_id}: {entity}: {field} holds a {type(value).__name__}, not an IRI string")
    prefixed = _PREFIXED_NAME.match(value)
    if prefixed and not _FULL_IRI.match(value):
        if prefixed.group(1) not in STANDARD_PREFIXES:
            raise InvalidIri(f"{case_id}: {entity}: {field} {value!r} uses the prefix {prefixed.group(1)!r}, "
                             f"which the adapter does not expand (only {', '.join(STANDARD_PREFIXES)})")
        expanded.append(f"{entity}: {field} {value} -> {STANDARD_PREFIXES[prefixed.group(1)]}{prefixed.group(2)}")
        return URIRef(STANDARD_PREFIXES[prefixed.group(1)] + prefixed.group(2))
    if not _FULL_IRI.match(value) or _IRI_FORBIDDEN.search(value):
        raise InvalidIri(f"{case_id}: {entity}: {field} {value!r} is not a full http(s) IRI")
    return URIRef(value)


def _string(value: Any, case_id: str, entity: str, field: str) -> str:
    if not isinstance(value, str):
        raise UnexpectedEntry(f"{case_id}: {entity}: {field} holds a {type(value).__name__}, not a string")
    return value


def _nt_term(term) -> str:
    """A term in N-Triples syntax: an IRI in angle brackets, a plain literal
    with only the characters N-Triples requires escaped."""
    if isinstance(term, URIRef):
        return f"<{term}>"
    text = str(term).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
    return f'"{text}"'


def adapt_snippet(snippet: Mapping[str, Any], case_id: str = "<snippet>",
                  input_protocol: str = "text2shacl-native") -> AdaptedOntology:
    """The minimal ontology (Turtle), the supplementary values and the audit of one snippet, under
    ``input_protocol`` (``INPUT_PROTOCOLS``)."""
    if input_protocol not in INPUT_PROTOCOLS:
        raise ValueError(f"input_protocol must be one of {', '.join(INPUT_PROTOCOLS)}, not {input_protocol!r}")
    withheld: List[IgnoredField] = []
    if not isinstance(snippet, Mapping) or not snippet:
        raise UnexpectedEntry(f"{case_id}: a snippet is a non-empty object of term IRI -> entry")
    triples = set()
    supplementary: List[SupplementaryValue] = []
    ignored: List[IgnoredField] = []
    warnings: List[str] = []
    expanded: List[str] = []
    counts: Dict[str, int] = {}
    for entity, entry in snippet.items():
        if not isinstance(entity, str) or not entity:
            raise UnexpectedEntry(f"{case_id}: a snippet key is a non-empty string, not {entity!r}")
        if not isinstance(entry, Mapping):
            raise UnexpectedEntry(f"{case_id}: {entity}: an entry is an object, not a {type(entry).__name__}")
        for field in entry:
            counts[field] = counts.get(field, 0) + 1
        unknown = sorted(set(entry) - set(RDF_FIELDS) - set(METADATA_FIELDS) - {STANDALONE_FIELD})
        if unknown:
            raise UnexpectedEntry(f"{case_id}: {entity}: unexpected field(s) {unknown}")
        if STANDALONE_FIELD in entry:
            if dict(entry) != {STANDALONE_FIELD: True}:
                raise UnexpectedEntry(f"{case_id}: {entity}: {STANDALONE_FIELD} is only ever alone and true, "
                                      f"not {dict(entry)!r}")
            # The key exactly as written; nothing about its form is checked or assumed.
            supplementary.append(SupplementaryValue(value=entity, rdf_term_kind="AMBIGUOUS"))
            continue
        subject = _iri(entity, case_id, entity, "key", expanded)
        if "types" not in entry:
            raise UnexpectedEntry(f"{case_id}: {entity}: an entry without types or uri_only is not a recognized "
                                  f"structure (fields {sorted(entry)})")
        types = entry["types"]
        if not isinstance(types, list) or not types:
            raise UnexpectedEntry(f"{case_id}: {entity}: types is a non-empty list, not {types!r}")
        for n, value in enumerate(types):
            triples.add((subject, RDF.type, _iri(value, case_id, entity, f"types[{n}]", expanded)))
        if "label" in entry:
            label = _string(entry["label"], case_id, entity, "label")
            if not label:
                raise UnexpectedEntry(f"{case_id}: {entity}: an empty label")
            triples.add((subject, RDFS.label, Literal(label)))
        if "description" in entry:
            description = _string(entry["description"], case_id, entity, "description")
            if description:
                triples.add((subject, RDFS.comment, Literal(description)))
            else:
                warnings.append(f"{entity}: empty description skipped")
        for field, predicate in (("domain", RDFS.domain), ("range", RDFS.range)):
            if field in entry:
                value = _iri(entry[field], case_id, entity, field, expanded)
                if input_protocol == "paper" and field in PAPER_WITHHELD_FIELDS:
                    withheld.append(IgnoredField(entity, field, str(value)))
                else:
                    triples.add((subject, predicate, value))
        for field in METADATA_FIELDS:
            if field in entry:
                ignored.append(IgnoredField(entity, field, _string(entry[field], case_id, entity, field)))

    lines = sorted(f"{_nt_term(s)} {_nt_term(p)} {_nt_term(o)} ." for s, p, o in triples)
    turtle = "".join(f"{line}\n" for line in lines)
    _check_round_trip(turtle, triples, case_id)
    audit = AdaptationAudit(case_id=case_id, entities=len(snippet), triples_emitted=len(lines),
                            supplementary_values_emitted=len(supplementary), field_counts=dict(sorted(counts.items())),
                            ignored_metadata_fields=tuple(ignored), adapter_decisions=ADAPTER_DECISIONS,
                            prefixed_names_expanded=tuple(expanded), warnings=tuple(warnings),
                            input_protocol=input_protocol, withheld_fields=tuple(withheld))
    return AdaptedOntology(turtle=turtle, supplementary_values=tuple(supplementary), audit=audit)


def adapt_case(case, input_protocol: str = "text2shacl-native") -> AdaptedOntology:
    """``adapt_snippet`` on a ``dataset.BenchmarkCase``."""
    return adapt_snippet(case.snippet, case.case_id, input_protocol)


def _check_round_trip(turtle: str, triples, case_id: str) -> None:
    """The text parses as Turtle into exactly the triples built: no escaping slip."""
    parsed = set(Graph().parse(data=turtle, format="turtle"))
    if parsed != triples:
        raise AdapterError(f"{case_id}: the serialized Turtle does not round-trip "
                           f"({len(parsed - triples)} unexpected, {len(triples - parsed)} missing)")
