"""Supplementary values, for the agents that interpret the request's text.

The grounder and the direct synthesizer see a request's supplementary values
under closed, ephemeral ids (SV1, SV2, ... in request order) and select one by
id. ``read_selection`` turns a selection into the exact RDF term it stands for.
Past interpretation nothing sees the ids or the values' origin: only ordinary
terms (a SemanticValue in the IR, or a direct synthesis's authorized terms).

Which term a value is — an IRI or a literal — is decided here, by code, and
always: ``resolve_term_kind`` is total. The caller's ``IRI`` / ``LITERAL`` is
final (EXPLICIT); an ``AMBIGUOUS`` value is resolved by the first level that
decides, in this order:

    DATATYPE          a datatype presupposes a literal
    ONTOLOGY          the property whose values it is compared with: an
                      owl:ObjectProperty, a class range or an inverse step
                      says IRI; an owl:DatatypeProperty or a literal range
                      (xsd:*, rdfs:Literal, rdf:langString, ...) says LITERAL.
                      Insufficient or contradictory evidence decides nothing.
    LANGUAGE          what the constraint's wording says about the value, as the
                      model that reads it reports (IRI, URI, resource,
                      individual, entity / literal, string, text, code, date,
                      number, ...); NONE decides nothing
    QUOTED_LITERAL    the value is written between quotes in the constraint
    LEXICAL_FALLBACK  conservative: an IRI only on strong evidence
                      (``lexical_evidence``) — the exact IRI occurs in the
                      verified ontology (URIREF_IN_CONTEXT), a prefixed name
                      whose prefix is declared (DECLARED_PREFIX, expanded), or
                      an http, https or urn IRI (SAFE_SCHEME); anything else,
                      however IRI-like (ABC:123, T12:30, ex:Book with ex
                      undeclared, did:example:1), a literal (DEFAULT_LITERAL)

An IRI verdict of ONTOLOGY or LANGUAGE applies only to a value that names an
IRI — an absolute IRI, or a prefixed name of a declared prefix, which is then
expanded; otherwise it decides nothing and the next level does.
``is_absolute_iri`` stays the syntactic check (any scheme): a value the caller
declares an IRI is one if it passes it. A literal's datatype: the caller's, else the ontology range's, else the
model's, else STRING — the first the lexical form is valid for.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, get_args

from langchain_core.prompts import ChatPromptTemplate

from text2shacl.text.literal_forms import lexically_valid
from text2shacl.workflows.base import SupplementaryValue
from text2shacl.workflows.state import (
    DATATYPE_IRIS,
    DATATYPE_NAMES,
    SemanticValue,
    TermResolution,
)

SELECTION_KEYS = {"supplementary_value", "language_evidence", "datatype"}
LANGUAGE_EVIDENCE = ("IRI", "LITERAL", "NONE")
# The levels of the resolution, in precedence order (EXPLICIT: the caller's own kind).
TERM_RESOLUTIONS = get_args(TermResolution)

_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")
_IRI_FORBIDDEN = re.compile(r'[\s\x00-\x20<>"{}|\\^`\x7f-\x9f]')
_BAD_PERCENT = re.compile(r"%(?![0-9A-Fa-f]{2})")
# Schemes whose IRIs always name an authority (``scheme://host...``).
_AUTHORITY_SCHEMES = {"http", "https", "ftp", "ftps", "ws", "wss"}
_RDF, _RDFS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#", "http://www.w3.org/2000/01/rdf-schema#"
_XSD = "http://www.w3.org/2001/XMLSchema#"
# Ranges whose values are literals (beside every xsd datatype).
_LITERAL_RANGES = {f"{_RDFS}Literal", f"{_RDF}langString", f"{_RDF}PlainLiteral", f"{_RDF}HTML",
                   f"{_RDF}XMLLiteral", f"{_RDF}JSON"}
# Ranges that say nothing about IRI or literal.
_NEUTRAL_RANGES = {f"{_RDFS}Resource"}
_RANGE_DATATYPES = {iri: name for name, iri in DATATYPE_IRIS.items()}
# The schemes the lexical fallback reads as IRIs on their own.
_SAFE_SCHEMES = {"http", "https", "urn"}
# A prefixed name: a PN_PREFIX, a colon, a local name without '/', ':' or IRI-excluded characters.
_PREFIXED_NAME = re.compile(r"([A-Za-z][A-Za-z0-9_.-]*):([^\s/:<>\"{}|\\^`]*)")
LEXICAL_EVIDENCE = ("URIREF_IN_CONTEXT", "DECLARED_PREFIX", "SAFE_SCHEME", "DEFAULT_LITERAL")
_QUOTES = (('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"), ("«", "»"), ("`", "`"))


class SelectionError(Exception):
    """A selection that cannot be used; ``type`` is the caller's error type."""

    def __init__(self, error_type: str, message: str):
        super().__init__(message)
        self.type = error_type


# -- resolution -----------------------------------------------------------------------------------

def is_absolute_iri(text) -> bool:
    """Whether ``text`` can be written as an absolute IRI (RFC 3987, structurally):
    a scheme, ``:`` and a non-empty rest; none of the characters an IRI
    excludes (spaces, controls, ``<>"{}|\\^```); well-formed percent escapes;
    and, for the web schemes (http, https, ftp, ws ...), ``//`` and a host.
    No network access, no normalization."""
    if not isinstance(text, str):
        return False
    scheme, colon, rest = text.partition(":")
    if not colon or not _SCHEME.fullmatch(scheme) or not rest:
        return False
    if _IRI_FORBIDDEN.search(text) or _BAD_PERCENT.search(text):
        return False
    if scheme.lower() in _AUTHORITY_SCHEMES:
        if not rest.startswith("//"):
            return False
        authority = re.split(r"[/?#]", rest[2:], maxsplit=1)[0]
        host = authority.rsplit("@", 1)[-1]
        if not host or host.startswith(":"):
            return False
    return True


def expand_prefixed(value: str, prefixes: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """The IRI a prefixed name stands for when its prefix is declared in
    ``prefixes`` (and the expansion is an absolute IRI); None otherwise."""
    match = _PREFIXED_NAME.fullmatch(value) if isinstance(value, str) else None
    namespace = (prefixes or {}).get(match.group(1)) if match else None
    expanded = f"{namespace}{match.group(2)}" if namespace else None
    return expanded if expanded and is_absolute_iri(expanded) else None


def lexical_evidence(value: str, *, known_iri: Optional[Callable[[str], bool]] = None,
                     prefixes: Optional[Mapping[str, str]] = None) -> Tuple[str, Optional[str]]:
    """The conservative fallback's evidence: ``(kind of evidence, the IRI or None)``.
    URIREF_IN_CONTEXT: the exact IRI occurs in the verified ontology;
    DECLARED_PREFIX: a prefixed name of a declared prefix, expanded; SAFE_SCHEME:
    an http, https or urn IRI; DEFAULT_LITERAL: none of these, so a literal."""
    if known_iri is not None and is_absolute_iri(value) and known_iri(value):
        return "URIREF_IN_CONTEXT", value
    expanded = expand_prefixed(value, prefixes)
    if expanded:
        return "DECLARED_PREFIX", expanded
    if value.partition(":")[0].lower() in _SAFE_SCHEMES and is_absolute_iri(value):
        return "SAFE_SCHEME", value
    return "DEFAULT_LITERAL", None


@dataclass(frozen=True)
class TermDecision:
    """A resolved term kind, how it was decided, the IRI it names (an expanded
    prefixed name, or the value itself) and, for the lexical fallback, its evidence."""

    kind: str
    resolved_by: str
    iri: Optional[str] = None
    evidence: Optional[str] = None


def resolve_term(value: SupplementaryValue, *, ontology: Optional[str] = None, language: Optional[str] = None,
                 quoted: bool = False, known_iri: Optional[Callable[[str], bool]] = None,
                 prefixes: Optional[Mapping[str, str]] = None) -> TermDecision:
    """The total resolution: IRI or LITERAL, never a third state.

    ``ontology`` and ``language`` are each level's verdict (IRI, LITERAL, or
    None when it decides nothing); ``quoted``: the value is written between
    quotes in the constraint. ``known_iri`` and ``prefixes`` are the verified
    ontology's IRIs and declared prefixes, for the conservative fallback (and
    for expanding a prefixed name read as an IRI)."""
    if value.rdf_term_kind == "IRI":
        return TermDecision("IRI", "EXPLICIT", value.value)
    if value.rdf_term_kind == "LITERAL":
        return TermDecision("LITERAL", "EXPLICIT")
    if value.datatype is not None:
        return TermDecision("LITERAL", "DATATYPE")
    named = expand_prefixed(value.value, prefixes) or (value.value if is_absolute_iri(value.value) else None)
    for verdict, level in ((ontology, "ONTOLOGY"), (language, "LANGUAGE")):
        if verdict == "LITERAL":
            return TermDecision("LITERAL", level)
        if verdict == "IRI" and named:
            return TermDecision("IRI", level, named)
    if quoted:
        return TermDecision("LITERAL", "QUOTED_LITERAL")
    evidence, iri = lexical_evidence(value.value, known_iri=known_iri, prefixes=prefixes)
    return TermDecision("IRI" if iri else "LITERAL", "LEXICAL_FALLBACK", iri, evidence)


def resolve_term_kind(value: SupplementaryValue, *, ontology: Optional[str] = None,
                      language: Optional[str] = None, quoted: bool = False,
                      known_iri: Optional[Callable[[str], bool]] = None,
                      prefixes: Optional[Mapping[str, str]] = None) -> Tuple[str, str]:
    """``(IRI | LITERAL, how it was decided)`` of ``resolve_term``."""
    decision = resolve_term(value, ontology=ontology, language=language, quoted=quoted, known_iri=known_iri,
                            prefixes=prefixes)
    return decision.kind, decision.resolved_by


def lexical_scope(graph=None, explicit_block: str = "") -> Tuple[Optional[Callable[[str], bool]], Dict[str, str]]:
    """What the conservative fallback may rely on: whether an IRI occurs in the
    verified ontology graph, and the prefixes the ontology document and the
    request's ``generation.prefixes`` declare. Nothing is invented: ``graph``
    is the ontology as Text2SHACL parses it (``parse_ontology_graph``,
    ``bind_namespaces="none"``), so only the document's own prefixes are bound."""
    from rdflib import Graph, URIRef

    prefixes: Dict[str, str] = {}
    if graph is not None:
        prefixes.update({str(p): str(n) for p, n in graph.namespaces() if p})
    if explicit_block and explicit_block.strip():
        try:
            block = Graph(bind_namespaces="none").parse(data=explicit_block, format="turtle")
            prefixes.update({str(p): str(n) for p, n in block.namespaces() if p})
        except Exception:  # a malformed block is the configuration's problem, reported before any agent
            pass
    if graph is None:
        return None, prefixes

    def known(value: str) -> bool:
        node = URIRef(value)
        return any(True for pattern in ((node, None, None), (None, node, None), (None, None, node))
                   for _ in graph.triples(pattern))

    return known, prefixes


def ontology_term_evidence(context, steps) -> Tuple[Optional[str], Optional[str]]:
    """What the ontology context says about the values at the end of a path:
    ``(IRI | LITERAL | None, a literal datatype name or None)``.

    An inverse last step walks back to subjects, which are never literals.
    Otherwise the last property's declared kind and its RANGE facts vote; no
    vote or votes that disagree decide nothing (None). The datatype is the
    one literal range the property has, when it is one Text2SHACL names."""
    if not steps:
        return None, None
    last = steps[-1]
    if last.get("inverse"):
        return "IRI", None
    prop = last["property_iri"]
    kinds = {entity["iri"]: entity["kind"] for entity in context.get("entities") or []}
    votes, datatypes = set(), set()
    if kinds.get(prop) == "ObjectProperty":
        votes.add("IRI")
    elif kinds.get(prop) == "DatatypeProperty":
        votes.add("LITERAL")
    for fact in context.get("facts") or []:
        if fact.get("kind") != "RANGE" or fact.get("subject") != prop or not fact.get("object"):
            continue
        range_iri = fact["object"]
        if range_iri in _NEUTRAL_RANGES:
            continue
        if range_iri.startswith(_XSD) or range_iri in _LITERAL_RANGES or kinds.get(range_iri) == "Datatype":
            votes.add("LITERAL")
            datatypes.add(_RANGE_DATATYPES.get(range_iri))
        elif kinds.get(range_iri) == "Class":
            votes.add("IRI")
    verdict = votes.pop() if len(votes) == 1 else None
    datatype = datatypes.pop() if verdict == "LITERAL" and len(datatypes) == 1 else None
    return verdict, datatype


def combined_evidence(evidence: Iterable[Tuple[Optional[str], Optional[str]]]) -> Tuple[Optional[str], Optional[str]]:
    """Several places' evidence for one value: a verdict only when every place
    that decides agrees, and a datatype only when one is named."""
    verdicts, datatypes = set(), set()
    for verdict, datatype in evidence:
        if verdict is not None:
            verdicts.add(verdict)
        if datatype is not None:
            datatypes.add(datatype)
    verdict = verdicts.pop() if len(verdicts) == 1 else None
    return verdict, (datatypes.pop() if verdict == "LITERAL" and len(datatypes) == 1 else None)


def placeholder_steps(query: str, ref: str) -> List[dict]:
    """The one-step paths whose values the placeholder ``<ref>`` of a query is
    compared with, read from the query text (evidence only, never a decision):
    the object of a predicate IRI (``<p> <SVn>``; ``^<p> <SVn>`` walks it
    back), a subject (``<SVn> <p>``: a subject, so an inverse step), or a
    variable compared with it (``=``, ``!=``, ``sameTerm``, ``IN``,
    ``VALUES``) that is the object or subject of a predicate IRI."""
    placeholder = re.escape(f"<{ref}>")
    steps = [{"property_iri": iri, "inverse": bool(caret)}
             for caret, iri in re.findall(rf"(\^?)<([^<>\s]+)>\s+{placeholder}", query)]
    steps += [{"property_iri": iri, "inverse": True} for iri in re.findall(rf"{placeholder}\s+<([^<>\s]+)>", query)]
    variables = set(re.findall(rf"(\?\w+)\s*!?=\s*{placeholder}", query))
    variables |= set(re.findall(rf"{placeholder}\s*!?=\s*(\?\w+)", query))
    variables |= set(re.findall(rf"sameTerm\(\s*(\?\w+)\s*,\s*{placeholder}\s*\)", query, re.IGNORECASE))
    variables |= set(re.findall(rf"sameTerm\(\s*{placeholder}\s*,\s*(\?\w+)\s*\)", query, re.IGNORECASE))
    variables |= {var for var, members in re.findall(r"(\?\w+)\s+(?:NOT\s+)?IN\s*\(([^)]*)\)", query, re.IGNORECASE)
                  if f"<{ref}>" in members}
    variables |= {var for var, members in re.findall(r"VALUES\s+(\?\w+)\s*\{([^}]*)\}", query, re.IGNORECASE)
                  if f"<{ref}>" in members}
    for var in sorted(variables):
        name = re.escape(var)
        steps += [{"property_iri": iri, "inverse": bool(caret)}
                  for caret, iri in re.findall(rf"(\^?)<([^<>\s]+)>\s+{name}\b", query)]
        steps += [{"property_iri": iri, "inverse": True}
                  for iri in re.findall(rf"{name}\s+<([^<>\s]+)>", query)]
    return [step for step in steps if not re.fullmatch(r"SV\d+", step["property_iri"])]


def quoted_in(texts: Iterable[Optional[str]], value: str) -> bool:
    """Whether ``value`` is written between matching quotes in one of ``texts``."""
    return any(f"{opening}{value}{closing}" in text for text in texts if text for opening, closing in _QUOTES)


# -- listing and selection ------------------------------------------------------------------------

def supplementary_ids(values: Sequence[SupplementaryValue]) -> Dict[str, SupplementaryValue]:
    """The request's values under their prompt ids, in request order."""
    return {f"SV{n}": value for n, value in enumerate(values, start=1)}


def supplementary_listing(supplied: Dict[str, SupplementaryValue]) -> str:
    """One line per value: its id, what the caller asserted, and the exact value
    as a JSON string (data, never prompt text)."""
    return "\n".join(f"{ref} | kind={value.rdf_term_kind}"
                     + (f" | datatype={value.datatype}" if value.datatype else "")
                     + f" | {json.dumps(value.value, ensure_ascii=False)}"
                     for ref, value in supplied.items())


def supplementary_entries(supplied: Dict[str, SupplementaryValue]) -> List[dict]:
    """The same values as JSON records, for a JSON payload."""
    return [{"id": ref, "kind": value.rdf_term_kind, "datatype": value.datatype, "value": value.value}
            for ref, value in supplied.items()]


def read_selection(data, supplied: Dict[str, SupplementaryValue], where: str, *,
                   ontology: Tuple[Optional[str], Optional[str]] = (None, None),
                   quoted_texts: Iterable[Optional[str]] = (),
                   known_iri: Optional[Callable[[str], bool]] = None,
                   prefixes: Optional[Mapping[str, str]] = None) -> Tuple[SemanticValue, dict]:
    """``{"supplementary_value": "SV<n>", "language_evidence"?: "IRI" | "LITERAL"
    | "NONE", "datatype"?}`` as (the term it stands for, ``{"value",
    "interpreted_as", "resolved_by"}``, plus ``"iri"`` when the IRI is not the
    value itself — an expanded prefixed name — and ``"lexical_evidence"`` when
    the conservative fallback decided).

    The value is the request's, exactly as supplied, never text a model wrote.
    Its kind is decided by ``resolve_term_kind`` from the caller's kind, the
    ``ontology`` evidence (``ontology_term_evidence``), the model's
    ``language_evidence`` (NONE when absent) and whether it is quoted in one
    of ``quoted_texts``. The model's ``datatype`` only types a value that ends
    up a literal. Raises SelectionError (invalid_schema for a malformed
    selection, invalid_supplementary_value for a value the caller declared in
    a form that cannot be written: an IRI that is not one, a literal invalid
    for its declared datatype)."""
    if not isinstance(data, dict) or set(data) - SELECTION_KEYS:
        raise SelectionError("invalid_schema", f'{where}: a supplementary value is {{"supplementary_value", '
                                               f'"language_evidence", "datatype"?}}')
    ref = data.get("supplementary_value")
    value = supplied.get(ref) if isinstance(ref, str) else None
    if value is None:
        listed = f"SV1..SV{len(supplied)}" if supplied else "none was supplied"
        raise SelectionError("invalid_supplementary_value",
                             f"{where}: {ref!r} is not a listed supplementary value ({listed}); refer to one by its "
                             f"id, never by its text")
    language, hinted = data.get("language_evidence", "NONE"), data.get("datatype")
    if language not in LANGUAGE_EVIDENCE:
        raise SelectionError("invalid_schema", f"{where}: language_evidence must be one of "
                                               f"{', '.join(LANGUAGE_EVIDENCE)}")
    if hinted is not None and hinted not in DATATYPE_NAMES:
        raise SelectionError("invalid_schema", f"{where}: datatype must be one of {', '.join(DATATYPE_NAMES)}")
    ontology_kind, range_datatype = ontology
    text = value.value
    decision = resolve_term(value, ontology=ontology_kind, language=None if language == "NONE" else language,
                            quoted=quoted_in(quoted_texts, text), known_iri=known_iri, prefixes=prefixes)
    kind, resolved_by = decision.kind, decision.resolved_by
    if kind == "IRI":
        if not is_absolute_iri(decision.iri):  # only a value the caller declared an IRI can get here
            raise SelectionError("invalid_supplementary_value",
                                 f"{where}: {ref} was supplied as an IRI and cannot be written as one")
        term: SemanticValue = {"iri": decision.iri}
    else:
        candidates = [value.datatype] if value.datatype else [range_datatype, hinted, "STRING"]
        datatype = next((name for name in candidates if name and lexically_valid(text, name)), None)
        if datatype is None:  # only a datatype the caller declared can be invalid here
            raise SelectionError("invalid_supplementary_value",
                                 f"{where}: {ref} was supplied as a {value.datatype} and is not a valid one")
        term = {"lexical_form": text, "datatype": datatype}
    use = {"value": text, "interpreted_as": kind, "resolved_by": resolved_by}
    if kind == "IRI" and decision.iri != text:
        use["iri"] = decision.iri
    if decision.evidence:
        use["lexical_evidence"] = decision.evidence
    return term, use


_USE_KEYS = ("value", "interpreted_as", "resolved_by", "iri", "lexical_evidence")


def unique_uses(uses) -> List[dict]:
    """Each use once (value, reading, resolution and its optional details), sorted."""
    keyed = {tuple(use.get(key) for key in _USE_KEYS) for use in uses}
    return [{key: field for key, field in zip(_USE_KEYS, row) if field is not None}
            for row in sorted(keyed, key=lambda row: tuple("" if f is None else f for f in row))]


def prompt_with_supplementary_values(path: Path, key: str) -> ChatPromptTemplate:
    """The prompt ``key`` of ``path`` for a request with supplementary values:
    their rules (``supplementary_values.instructions``) as one more system
    message before the last message, and ``supplementary_values.section``, if
    any, appended to it. A request without any gets prompt ``key`` as it is."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    messages, extra = data[key], data["supplementary_values"]
    composed = [(m["role"], m["content"]) for m in messages[:-1]]
    composed.append(("system", extra["instructions"]))
    composed.append((messages[-1]["role"], messages[-1]["content"] + extra.get("section", "")))
    return ChatPromptTemplate.from_messages(composed)
