"""The integrated document as Turtle bytes, under a closed prefix policy.

Pure and deterministic, no model, no files. It never decides whether the
document is valid, runs SHACL or revalidates anything: it writes the
IntegrationResult's graph as UTF-8 Turtle and says how it did it.

Prefixes: the integrated graph deliberately carries none. The serializer
builds a fresh graph whose bindings come from one closed map — the standard
prefixes (rdf, rdfs, xsd, sh, reserved), the registry's well-known namespaces,
the domain ontology's declared prefixes and the configured shape prefix bound
to the configured shape namespace — validated first as a bijection, so rdflib
never gets to replace one binding by another or invent ``ns1``. Only the
namespaces the document uses are bound; no prefix is ever derived from an IRI.

Determinism: blank nodes are relabelled canonically
(``rdflib.compare.to_canonical_graph``), so isomorphic graphs give the same
bytes whatever their original labels. The contract is: same RDF graph + same
prefix map + same rdflib version -> same bytes (``byte_sha256``). Across
rdflib versions only the semantic identity (``graph_digest``) is promised.
"""

from __future__ import annotations

import hashlib
import re
from typing import Dict, Iterable, Mapping, Optional, Set

import rdflib
from rdflib import RDF, RDFS, SH, XSD, Graph, Literal, URIRef
from rdflib.compare import to_canonical_graph

from text2shacl.workflows.state import IntegrationResult, SerializationResult

STANDARD_PREFIXES = {"rdf": str(RDF), "rdfs": str(RDFS), "xsd": str(XSD), "sh": str(SH)}
# Only a complete document is ever serialized.
SERIALIZABLE = ("COMPLETE",)

# Turtle's PN_PREFIX: PN_CHARS_BASE ((PN_CHARS | '.')* PN_CHARS)?
_PN_CHARS_BASE = ("A-Za-zÀ-ÖØ-öø-˿Ͱ-ͽͿ-῿‌-‍"
                  "⁰-↏Ⰰ-⿯、-퟿豈-﷏ﷰ-�\U00010000-\U000EFFFF")
_PN_CHARS = _PN_CHARS_BASE + "_\\-0-9·̀-ͯ‿-⁀"
_PN_PREFIX = re.compile(f"[{_PN_CHARS_BASE}](?:[{_PN_CHARS}.]*[{_PN_CHARS}])?")
_ABSOLUTE_IRI = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*:[^\s<>\"{}|\\^`]*")


class SerializationFailure(Exception):
    def __init__(self, error_type: str, message: str):
        super().__init__(message)
        self.type = error_type


def is_prefix_name(text) -> bool:
    """Whether ``text`` is a (non-empty) Turtle PN_PREFIX."""
    return isinstance(text, str) and _PN_PREFIX.fullmatch(text) is not None


def _namespace_ok(namespace) -> bool:
    return isinstance(namespace, str) and _ABSOLUTE_IRI.fullmatch(namespace) is not None


def closed_prefix_map(shape_prefix: str, shape_namespace: str, registry_namespaces: Mapping[str, str],
                      domain_prefixes: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """Every binding the document may use, validated as a bijection. Exact
    duplicates collapse into one entry; any other overlap is an error."""
    if not is_prefix_name(shape_prefix):
        raise SerializationFailure("invalid_shape_prefix", f"shape prefix {shape_prefix!r} is not a Turtle PN_PREFIX")
    if shape_prefix in STANDARD_PREFIXES:
        raise SerializationFailure("invalid_shape_prefix", f"shape prefix {shape_prefix!r} is reserved")
    if not _namespace_ok(shape_namespace):
        raise SerializationFailure("invalid_prefix_configuration",
                                   f"shape namespace {shape_namespace!r} is not an absolute IRI")
    entries = [*(("standard", p, n) for p, n in STANDARD_PREFIXES.items()),
               *(("registry", p, n) for p, n in sorted(registry_namespaces.items())),
               *(("domain", p, n) for p, n in sorted((domain_prefixes or {}).items())),
               ("shape", shape_prefix, shape_namespace)]
    by_prefix: Dict[str, tuple] = {}
    by_namespace: Dict[str, tuple] = {}
    for source, prefix, namespace in entries:
        if not is_prefix_name(prefix) or not _namespace_ok(namespace):
            raise SerializationFailure("invalid_prefix_configuration",
                                       f"{source} binding {prefix!r} -> {namespace!r} is not a PN_PREFIX and an "
                                       f"absolute IRI")
        if prefix in STANDARD_PREFIXES and namespace != STANDARD_PREFIXES[prefix]:
            raise SerializationFailure("invalid_prefix_configuration",
                                       f"{source} binding rebinds the reserved prefix {prefix!r} to {namespace}")
        for index, key, other_key in ((by_prefix, prefix, namespace), (by_namespace, namespace, prefix)):
            seen = index.get(key)
            if seen is not None and seen[1] != other_key:
                first, second = sorted((f"{seen[0]} {seen[2]} -> {seen[3]}", f"{source} {prefix} -> {namespace}"))
                raise SerializationFailure("prefix_collision", f"{first} conflicts with {second}")
            index.setdefault(key, (source, other_key, prefix, namespace))
    return {prefix: entry[3] for prefix, entry in sorted(by_prefix.items())}


def document_iris(graph: Graph) -> Set[str]:
    """Every IRI the document writes, literal datatypes included."""
    found = set()
    for triple in graph:
        for term in triple:
            if isinstance(term, URIRef):
                found.add(str(term))
            elif isinstance(term, Literal) and term.datatype is not None:
                found.add(str(term.datatype))
    return found


def used_prefixes(prefixes: Mapping[str, str], iris: Iterable[str]) -> Dict[str, str]:
    """The bindings whose namespace some IRI of the document starts with."""
    iris = list(iris)
    return {p: n for p, n in prefixes.items() if any(iri.startswith(n) for iri in iris)}


def check_shape_namespace(integration: IntegrationResult, shape_namespace: str):
    """Every integrated root is a name in the configured shape namespace."""
    for cid, root in integration["report"]["shape_iris"].items():
        local = root[len(shape_namespace):] if root.startswith(shape_namespace) else None
        if not local or "/" in local or "#" in local:
            raise SerializationFailure("shape_namespace_mismatch",
                                       f"{cid}'s root {root} is not in the shape namespace {shape_namespace}")


def declared_prefixes(turtle: bytes) -> Dict[str, str]:
    """The prefixes Turtle bytes declare (nothing rdflib binds by default)."""
    graph = Graph(bind_namespaces="none")
    graph.parse(data=turtle, format="turtle")
    return {str(p): str(n) for p, n in sorted(graph.namespaces())}


def serialize_document(integration: IntegrationResult, shape_namespace: str, shape_prefix: str,
                       registry_namespaces: Mapping[str, str],
                       domain_prefixes: Optional[Mapping[str, str]] = None) -> SerializationResult:
    """The IntegrationResult's graph as Turtle bytes, or NOT_APPLICABLE for an
    INCOMPLETE integration. Raises SerializationFailure. The integration
    result (graph, digest, report) is never modified."""
    status = integration["status"]
    common = {"graph_digest": integration["graph_digest"], "rdflib_version": rdflib.__version__,
              "integration_status": status, "document_complete": integration["document_complete"]}
    if status not in SERIALIZABLE:
        return {"status": "NOT_APPLICABLE", "turtle_bytes": None, "byte_sha256": None, "prefix_map": {},
                "reason": f"integration_{status.lower()}", **common}
    prefixes = closed_prefix_map(shape_prefix, shape_namespace, registry_namespaces, domain_prefixes)
    check_shape_namespace(integration, shape_namespace)

    document = Graph(bind_namespaces="none")
    for triple in sorted(to_canonical_graph(integration["graph"]), key=lambda t: tuple(x.n3() for x in t)):
        document.add(triple)
    bound = used_prefixes(prefixes, document_iris(document))
    for prefix, namespace in bound.items():
        document.bind(prefix, namespace)
    try:
        turtle = document.serialize(format="turtle", encoding="utf-8")
    except Exception as exc:
        raise SerializationFailure("serialization_failure", f"rdflib cannot write the document: "
                                                            f"{type(exc).__name__}: {exc}")
    invented = sorted(str(n) for p, n in document.namespaces() if p not in bound)
    if invented:
        raise SerializationFailure("invalid_prefix_configuration",
                                   f"no prefix of the closed map covers the predicate namespace(s) "
                                   f"{', '.join(invented)}; rdflib would invent one")
    return {"status": "SERIALIZED", "turtle_bytes": turtle, "byte_sha256": hashlib.sha256(turtle).hexdigest(),
            "prefix_map": declared_prefixes(turtle), "reason": None, **common}
