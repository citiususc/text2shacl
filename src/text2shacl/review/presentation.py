"""ReviewPresentation: WHERE to show an already-admitted Review and HOW to explain it. Deterministic, no model.

Review admission is upstream and deterministic
(``text2shacl.review.semantic_reviews.admit_reviews``); this module never decides whether a Review exists, never sees a suppressed
candidate, and never changes a Review, an Assumption, an artifact, the document or the status. It owns:

- the exact SOURCE of one Review: its constraint's included contribution (the selected approved artifact or the admitted
  HITL draft), checked against the Review's own ``materiality`` identity (constraint, contribution, generation mode,
  artifact digest) and its anchors; anything else is ``STALE_SOURCE``, never a search elsewhere;
- the FRAGMENT CANDIDATES: one per anchor of the Review (the AnchorResolver's, ``fragment_id`` = its ``anchor_id``),
  each a deterministic view of the real source graph, rendered as Turtle (or the real SPARQL text). When the
  document was composed, the view shown is the anchor's counterpart in the DELIVERED document (``_delivered_fragment``:
  ``localization`` EXACT / SHAPE / CONTAINING_SHAPE), never the internal one; one that cannot be localized is
  ``NOT_LOCALIZED`` (nothing shown, the Review unchanged);
- the REQUEST the ReviewAgent model gets (the Review as data, the candidates under local labels F1..Fn), and the
  VALIDATION of its reply: exactly ``{review_id, fragment_ids, comment}``, the input's id, offered labels only, a short
  comment naming only allowed terms and numbers;
- the PRESENTATION record (``details.review_presentations``) and its code-owned status: PRESENTED (fragments + comment),
  NO_ARTIFACT (no contribution exists: comment only, a success), UNAVAILABLE (``failure_reason``);
- the legacy projection onto the Review's presentation-only fields (``comment``, ``comment_source``,
  ``fallback_reason``); the Review's semantic fields are compared before and after and must be identical.

The model's text is presentation only: no record reads it for a decision.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Callable, List, Mapping, Optional, Sequence

from rdflib import BNode, Graph, Literal, RDF, SH, URIRef
from rdflib.compare import to_canonical_graph

from text2shacl.inference.calls.output import decode_model_json
from text2shacl.generation.artifact_lineage import artifact_digest, graph_digest
from text2shacl.review.anchors import MAX_FRAGMENT, artifact_shapes, fragment_view, physical_line
from text2shacl.text.bounds import bounded_fragment
from text2shacl.review.semantic_reviews import (MAX_REVIEW_AGENT_CALLS, _param_iris, compact, fallback_comment, numbers_of,
                                    validate_review_comment)

PRESENTATION_STATUSES = ("PRESENTED", "NO_ARTIFACT", "UNAVAILABLE")
PRESENTATION_FAILURES = ("NO_MODEL", "BUDGET_EXHAUSTED", "BACKEND_FAILURE", "INVALID_OUTPUT", "VALIDATION_FAILED",
                         "CALL_LIMIT", "STALE_SOURCE", "NOT_LOCALIZED")
# where a fragment's text comes from
# in the DELIVERED document. EXACT: every triple of the anchor's view is in the delivered document (renamed by the
# composition). SHAPE: the anchored shape is delivered but restructured (for instance a lifted sh:and), so its delivered
# view is shown. CONTAINING_SHAPE: the anchored node no longer exists (an internal list cell, for instance), so the
# nearest delivered shape that contains it is shown. NOT_LOCALIZED: none can be found, so nothing is shown and the
# Review stays as it is.
LOCALIZATIONS = ("EXACT", "SHAPE", "CONTAINING_SHAPE", "NOT_LOCALIZED")
# What a Review IS: identical before and after its presentation, whatever the model replied.
SEMANTIC_REVIEW_FIELDS = ("review_id", "constraint_id", "kind", "params", "anchors", "anchors_total", "source_kind",
                          "assumption_ids", "reason_code", "subject", "materiality", "sources", "issue_key")
# The Review's presentation-only fields, now a projection of its presentation.
LEGACY_PRESENTATION_FIELDS = ("comment", "comment_source", "fallback_reason")
OUTPUT_KEYS = ("review_id", "fragment_ids", "comment")
MAX_SELECTED_FRAGMENTS = 3
MAX_PRESENTATION_COMMENT = 300
MAX_PRESENTATION_SENTENCES = 2
ARTIFACT_CONTRIBUTIONS = ("APPROVED_ARTIFACT", "HITL_DRAFT")
# The reply's error types: a schema error (shape, id, fragment ids) or a content error (the comment). Both get the
# existing bounded format retry (``ask_json``); exhausted, they are INVALID_OUTPUT and VALIDATION_FAILED.
SCHEMA_ERROR, COMMENT_ERROR = "invalid_schema", "invalid_comment"
RETRYABLE = ("malformed_json", SCHEMA_ERROR, COMMENT_ERROR)

_STRUCTURAL = (SH.property, SH.node, SH["not"], SH.qualifiedValueShape)
_LISTS = (SH["and"], SH["or"], SH.xone)
_DECLARED = "DECLARED_PROPERTY"  # a property shape that exists only to implement CLOSED
# What a user-facing comment must not carry: internal identifiers and codes, and code of any kind.
# Internal identifiers a user-facing comment must not carry. Always refused: these forms never name a domain term.
_INTERNAL = re.compile(r"\bRV:|\bSA:|\bAI:|\bLR:\d|\bG:C\d|\bA:[0-9a-f]{6}|\b[CR]\d*\.M\d+\b|"
                       r"\b(?:semantic_ir|artifact_digest|issue_key|review_id|fragment_id|constraint_id)\b")
# A code: an enum value (BEST_EFFORT, TERM_MAPPING) or a short reference (T1, F2). Refused when the request holds it or
# (enum form) whatever its source — never when the constraint text uses the word, or when it is an allowed term's name.
_CODE_LIKE = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+|[A-Z]\d+")
_ENUM = re.compile(r"[A-Z]{2,}(?:_[A-Z0-9]+)+")
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_TERM_REF = re.compile(r"<[^<>\s]*>|\b[A-Za-z][\w.-]*:[^\s,;()]*")  # IRIs and QNames: checked as terms, not codes
_CODE = re.compile(r"[{}`]|@prefix|\bPREFIX\s|\b(?:SELECT|CONSTRUCT|ASK|DESCRIBE)\s")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
# "Template-first presentation": the shape's SHACL structure (an AND list,
# list cells, operands, a shape's internal layout) is what the Document Composer rewrites for readability, so a comment
# about it may be false of the delivered document (a comment once said a deadline constraint was missing because its
# fragment showed only the AND list). A comment explains meaning, never structure.
_STRUCTURE = re.compile(r"\b(?:and|or|xone)[- ]lists?\b|\blist cells?\b|\boperands?\b|\bsh:(?:and|or|xone|not|node|"
                        r"property|qualifiedValueShape)\b|\brdf:(?:first|rest|nil)\b|\bblank nodes?\b", re.IGNORECASE)
# The Reviews whose deterministic template already says everything the structured record holds: presented without a
# model (``presenter`` TEMPLATE). The ReviewAgent words the rest (a reading, a draft, an unclassified record).
TEMPLATE_KINDS = ("TERM_MAPPING", "TARGET_SELECTION", "VALUE_ASSUMPTION", "UNREPRESENTED_MENTION")
PRESENTERS = ("TEMPLATE", "REVIEW_AGENT")


def sentences(comment: str) -> int:
    """The number of sentences: segments split after ., ! or ? and whitespace (a last unpunctuated one counts)."""
    return len([part for part in _SENTENCE_BREAK.split(comment.strip()) if part.strip()])


def _codes_in(value, found) -> None:
    if isinstance(value, str):
        if _CODE_LIKE.fullmatch(value):
            found.add(value)
    elif isinstance(value, dict):
        for item in value.values():
            _codes_in(item, found)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _codes_in(item, found)


def internal_identifiers(comment: str, *, codes=(), domain_words=(), term_names=()) -> List[str]:
    """The internal identifiers a comment carries: the always-refused forms, then every word that is one of ``codes``
    (the request's own codes and labels) or has the enum form — unless the constraint text uses it (``domain_words``) or
    it names an allowed term (``term_names``). IRIs and QNames are left to the term check."""
    found = [m.group(0) for m in _INTERNAL.finditer(comment)]
    prose = _TERM_REF.sub(" ", comment)
    for word in _WORD.findall(prose):
        if word in domain_words or word in term_names:
            continue
        if word in codes or _ENUM.fullmatch(word):
            found.append(word)
    return found

Ask = Callable[["PresentationContract"], Mapping[str, Any]]


class StaleSource(Exception):
    """The source offered is not the Review's exact contribution."""


# -- the source --------------------------------------------------------------------------------------------------

def _contribution_of(item) -> str:
    if not item or not item.get("included") or not item.get("artifact"):
        return "NOT_GENERATED"
    return "HITL_DRAFT" if item.get("generation_mode") == "HITL_DRAFT_FALLBACK" else "APPROVED_ARTIFACT"


def review_source(review: Mapping[str, Any], items: Sequence[Mapping[str, Any]], graphs: Mapping[str, Graph]) -> dict:
    """The Review's own constraint's contribution item and the graph it contributes to the document (never another
    constraint's, never the merged document)."""
    cid = review["constraint_id"]
    item = next((i for i in items if i["constraint_id"] == cid), None)
    return {"constraint_id": cid, "item": item, "graph": graphs.get(cid) if _contribution_of(item) != "NOT_GENERATED"
            else None}


def source_identity(source: Mapping[str, Any]) -> dict:
    """What the source IS, recomputed from its item (never trusted from the source's own fields)."""
    item = (source or {}).get("item")
    contribution = _contribution_of(item)
    if contribution == "NOT_GENERATED":
        return {"constraint_id": (item or {}).get("constraint_id") or (source or {}).get("constraint_id"),
                "contribution": contribution, "generation_mode": None, "artifact_digest": None, "graph_digest": None}
    graph = source.get("graph")
    return {"constraint_id": item["constraint_id"], "contribution": contribution,
            "generation_mode": item.get("generation_mode"), "artifact_digest": artifact_digest(item["artifact"]),
            "graph_digest": graph_digest(graph) if graph is not None else None}


def _named_terms(params) -> List[str]:
    """The labels of the terms a Review's params name (a label is domain text, never a code)."""
    found = []

    def walk(value):
        if isinstance(value, dict):
            if isinstance(value.get("label"), str):
                found.append(value["label"])
            for item in value.values():
                walk(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item)
    walk(params)
    return found


def _check_source(review, source) -> dict:
    """The source's identity when it is exactly the Review's contribution; StaleSource otherwise."""
    identity = source_identity(source)
    materiality = review.get("materiality") or {}
    if identity["constraint_id"] != review["constraint_id"]:
        raise StaleSource("another constraint's contribution")
    if identity["contribution"] != (materiality.get("contribution") or "NOT_GENERATED"):
        raise StaleSource("not the Review's contribution (an artifact where none is material, or none where one is)")
    if materiality.get("contribution") in ARTIFACT_CONTRIBUTIONS:
        item = source["item"]
        if (identity["contribution"] != materiality["contribution"]
                or identity["generation_mode"] != materiality.get("generation_mode")
                or identity["artifact_digest"] != materiality.get("artifact_digest")
                or (item.get("selection") or {}).get("artifact_digest") != identity["artifact_digest"]
                or identity["graph_digest"] != graph_digest(item["artifact"]["graph"])):
            raise StaleSource("not the Review's selected artifact or draft")
        if not review.get("anchors"):
            raise StaleSource("an artifact-backed Review with no anchor")
    elif review.get("anchors"):
        raise StaleSource("anchors without a contribution")
    return identity


# -- fragments ------------------------------------------------------------------------------------------------------

def _locate(anchor, shapes) -> Optional[dict]:
    """The shape an anchor names, by its structural identity (named IRI, or blank-shape route), never a label."""
    iri = (anchor.get("shape") or {}).get("iri")
    if iri:
        return next((s for s in shapes if s["iri"] == iri), None)
    blank = anchor.get("blank_shape")
    return next((s for s in shapes if s["blank"] and {k: v for k, v in s["blank"].items() if k != "key"} == blank), None)


def _list_items(graph, head) -> list:
    try:
        return list(graph.items(head))
    except Exception:  # noqa: BLE001 - not a well-formed list: no items
        return []


def _matches(graph, obj, term) -> bool:
    if not term:
        return True
    if term.get("iri"):
        return obj == URIRef(term["iri"]) or URIRef(term["iri"]) in _list_items(graph, obj)
    if isinstance(obj, Literal):
        datatype = str(obj.datatype) if obj.datatype else None
        return str(obj) == term.get("lexical_form") and datatype == term.get("datatype_iri")
    return any(isinstance(i, Literal) and str(i) == term.get("lexical_form") for i in _list_items(graph, obj))


def _is_list(graph, node) -> bool:
    return node != RDF.nil and (node, RDF.first, None) in graph


def _list_cells(graph, head) -> set:
    """The rdf:first/rdf:rest triples of a list (its members' own triples left out)."""
    out, cell, seen = set(), head, set()
    while cell is not None and cell != RDF.nil and cell not in seen:
        seen.add(cell)
        first, rest = graph.value(cell, RDF.first), graph.value(cell, RDF.rest)
        if first is None:
            break
        out.add((cell, RDF.first, first))
        if rest is not None:
            out.add((cell, RDF.rest, rest))
        cell = rest
    return out


def _context(graph, node) -> set:
    """One level of structural context: the triple linking a nested shape to its parent (``sh:property``, ``sh:node``,
    ``sh:not``, ``sh:qualifiedValueShape``), or the logical list (``sh:and``/``sh:or``/``sh:xone``) it is a member of
    — the list cells only, IRI cells included — and, when the parent is a property shape, the parent's path."""
    out, parents = set(), []
    for predicate in _STRUCTURAL:
        for parent in graph.subjects(predicate, node):
            out.add((parent, predicate, node))
            parents.append(parent)
    for cell in graph.subjects(RDF.first, node):
        head, seen = cell, {cell}
        while True:
            previous = next(iter(graph.subjects(RDF.rest, head)), None)
            if previous is None or previous in seen:
                break
            seen.add(previous)
            head = previous
        for predicate in _LISTS:
            for parent in graph.subjects(predicate, head):
                out.add((parent, predicate, head))
                out |= _list_cells(graph, head)
                parents.append(parent)
    for parent in parents:
        path = graph.value(parent, SH.path)
        if path is not None:
            out.add((parent, SH.path, path))
            out |= fragment_view(graph, path) if isinstance(path, BNode) or _is_list(graph, path) else set()
    return out


def _triples(anchor, shape, graph) -> set:
    """The fragment of one anchor, deterministically: a property shape whole (its path gives a cardinality, a datatype
    or a value its meaning), a node-level triple alone (a target declaration is enough by itself), a whole shape for a
    SHAPE anchor, the ``sh:select`` of a SHACL-SPARQL constraint; plus one level of structural context."""
    node, kind = shape["node"], anchor["kind"]
    if kind in ("SPARQL_TOKEN", "SPARQL_CONSTRAINT"):
        return {(node, SH.select, o) for o in graph.objects(node, SH.select)}
    if kind == "SHAPE" or shape["role"] in ("PROPERTY", _DECLARED):
        out = fragment_view(graph, node)
    else:
        predicate = URIRef(anchor["predicate"])
        out = set()
        for obj in graph.objects(node, predicate):
            if _matches(graph, obj, anchor.get("term")):
                out.add((node, predicate, obj))
                if isinstance(obj, BNode) or _is_list(graph, obj):
                    out |= fragment_view(graph, obj)
    return out | _context(graph, node)


def _render(triples, prefixes) -> str:
    """Canonical Turtle of the fragment: a blank node referenced once is written inline, one referenced more than once
    gets its canonical label (``to_canonical_graph``: a function of the graph's structure, never of the source's labels)."""
    loose = Graph()
    for triple in triples:
        loose.add(triple)
    sub = Graph(bind_namespaces="none")
    for triple in sorted(to_canonical_graph(loose), key=lambda t: tuple(x.n3() for x in t)):
        sub.add(triple)
    bound = dict(prefixes)
    bound.setdefault("rdf", str(RDF))
    bound.setdefault("sh", str(SH))
    for prefix, namespace in sorted(bound.items()):
        sub.bind(prefix, namespace)
    return "\n".join(line for line in sub.serialize(format="turtle").splitlines()
                     if not line.startswith(("@prefix", "PREFIX", "@base")) and line.strip())


def _sparql_text(anchor, graph, node) -> str:
    query = str(next(graph.objects(node, SH.select), ""))
    if anchor["kind"] == "SPARQL_TOKEN":
        token = anchor.get("token") or {}
        start = token.get("start")
        if not isinstance(start, int) or not 0 <= start <= len(query) or query[start:token.get("end")] != token.get("text"):
            return ""  # the token is not at its offset in this query: _triples' caller treats an empty view as stale
        return physical_line(query, start)
    return query


def _nearest_named(graph, node) -> Optional[str]:
    seen = set()
    while isinstance(node, BNode) and node not in seen:
        seen.add(node)
        parent = next((s for p in _STRUCTURAL for s in graph.subjects(p, node)), None)
        if parent is None:
            cell = next(iter(graph.subjects(RDF.first, node)), None)
            while cell is not None and next(iter(graph.subjects(RDF.rest, cell)), None) is not None:
                cell = next(iter(graph.subjects(RDF.rest, cell)))
            parent = next((s for p in _LISTS for s in graph.subjects(p, cell)), None) if cell is not None else None
        node = parent
    return str(node) if isinstance(node, URIRef) else None


class NotLocalized(Exception):
    """A Review anchor with no counterpart in the delivered document: no fragment is shown (never an internal one)."""


def delivered_view(composition, constraint_id: str) -> Optional[dict]:
    """The delivered document's view of one contribution in a COMPOSED document (``text2shacl.shacl.composition``): its
    delivered triples (``Composition.graphs``) and how its internal nodes were renamed. None for an uncomposed document,
    whose delivered text IS the internal graphs."""
    if composition is None or constraint_id not in (composition.graphs or {}):
        return None
    return {"graph": composition.graphs[constraint_id], "iri_map": dict(composition.iri_map or {}),
            "named": dict((composition.named_blank_nodes or {}).get(constraint_id) or {})}


def _delivered_term(term, view):
    """The delivered counterpart of an internal term: the composition's renaming when it has one, else the term."""
    if not isinstance(term, (URIRef, BNode)):
        return term
    graph, key = view["graph"], str(term)
    for renamed in (view["named"].get(key), view["iri_map"].get(key)):
        if renamed is None:
            continue
        for candidate in (URIRef(renamed), BNode(renamed)):
            if (candidate, None, None) in graph or (None, None, candidate) in graph:
                return candidate
    return term


def _subject_in(graph, node) -> bool:
    return (node, None, None) in graph


def _internal_parent(graph, node):
    """The internal node that holds ``node`` structurally: a sh:property / sh:node / sh:not / qualified shape, or the
    owner of the logical list it is a cell or member of."""
    parent = next((s for p in _STRUCTURAL for s in sorted(graph.subjects(p, node), key=lambda x: x.n3())), None)
    if parent is not None:
        return parent
    cell = node if (node, RDF.first, None) in graph else next(iter(sorted(graph.subjects(RDF.first, node),
                                                                          key=lambda x: x.n3())), None)
    seen = set()
    while cell is not None and cell not in seen:
        seen.add(cell)
        owner = next((s for p in _LISTS for s in sorted(graph.subjects(p, cell), key=lambda x: x.n3())), None)
        if owner is not None:
            return owner
        cell = next(iter(sorted(graph.subjects(RDF.rest, cell), key=lambda x: x.n3())), None)
    return None


def _delivered_fragment(anchor, shape, graph, triples, view):
    """(delivered triples, localization, delivered node) of one anchor whose internal view is ``triples``."""
    mapped = {tuple(_delivered_term(t, view) for t in triple) for triple in triples}
    node = _delivered_term(shape["node"], view)
    delivered = view["graph"]
    if mapped and all(triple in delivered for triple in mapped):
        return mapped, "EXACT", node
    if _subject_in(delivered, node):
        return fragment_view(delivered, node) | _context(delivered, node), "SHAPE", node
    current, seen = shape["node"], set()
    while current is not None and current not in seen:
        seen.add(current)
        current = _internal_parent(graph, current)
        if current is None:
            break
        ancestor = _delivered_term(current, view)
        if _subject_in(delivered, ancestor):
            return fragment_view(delivered, ancestor) | _context(delivered, ancestor), "CONTAINING_SHAPE", ancestor
    raise NotLocalized("no delivered counterpart of the anchored shape or of any shape containing it")


def _candidate_anchors(review) -> list:
    """The Review's anchors to offer: all of them, except that a property declared only to implement CLOSED is offered
    only when nothing else shows the issue."""
    anchors = list(review.get("anchors") or ())
    return [a for a in anchors if (a.get("shape") or {}).get("role") != _DECLARED] or anchors


def _fragments(review, source, prefixes) -> List[dict]:
    if not review.get("anchors"):
        return []
    item, graph = source["item"], source["graph"]
    view = source.get("delivered")
    shapes = artifact_shapes(item, graph)
    found = []
    for number, anchor in enumerate(_candidate_anchors(review), 1):
        shape = _locate(anchor, shapes)
        if shape is None:
            raise StaleSource("an anchor that is not in the source")
        triples = _triples(anchor, shape, graph)
        if not triples:
            raise StaleSource("an anchor with no triple in the source")
        sparql = anchor["kind"] in ("SPARQL_TOKEN", "SPARQL_CONSTRAINT")
        text = _sparql_text(anchor, graph, shape["node"]) if sparql else _render(triples, prefixes)
        if not text:
            raise StaleSource("an anchor whose fragment is not in the source")
        # In a composed document the fragment shown is the DELIVERED one, renamed and restructured as the user reads
        # it. Uncomposed, the delivered document is the internal graph itself (EXACT).
        localization, shown_graph, shown_node = "EXACT", graph, shape["node"]
        if view is not None:
            delivered, localization, shown_node = _delivered_fragment(anchor, shape, graph, triples, view)
            shown_graph = view["graph"]
            if sparql:
                text = _sparql_text(anchor, shown_graph, shown_node) if localization != "CONTAINING_SHAPE" else ""
                if not text:  # the query is not where the anchor says: its delivered shape instead
                    sparql, localization = False, "CONTAINING_SHAPE"
            if not sparql:
                text = _render(delivered, prefixes)
        # A view longer than MAX_FRAGMENT is cut only at a safe boundary, with an omission line and its sizes.
        bounded = bounded_fragment(text, MAX_FRAGMENT, syntax="SPARQL" if sparql else "TURTLE")
        found.append({"fragment_id": anchor["anchor_id"], "label": f"F{number}", "kind": anchor["kind"],
                      "format": "SPARQL" if sparql else "TURTLE",
                      "shape_iri": (str(shown_node) if isinstance(shown_node, URIRef) else
                                    _nearest_named(shown_graph, shown_node)),
                      "artifact": "DELIVERED", "localization": localization,
                      "role": shape["role"], "predicate": compact(anchor["predicate"], prefixes)
                      if anchor.get("predicate") else None,
                      "text": bounded["text"], "truncated": bounded["truncated"],
                      **({"truncation": bounded["truncation"]} if bounded["truncated"] else {}), "_triples": triples})
    return found


def fragment_candidates(review, source, *, prefixes: Mapping[str, str]) -> List[dict]:
    """The fragment candidates of a Review over its exact source (StaleSource when it is not), in anchor order."""
    _check_source(review, source)
    return [{k: v for k, v in f.items() if k != "_triples"} for f in _fragments(review, source, prefixes)]


def fragment_graph(review, source, fragment_id: str) -> Graph:
    """One fragment as a graph: a subgraph of the source graph (what it shows is never authority)."""
    _check_source(review, source)
    found = next((f for f in _fragments(review, source, {}) if f["fragment_id"] == fragment_id), None)
    graph = Graph()
    for triple in (found or {}).get("_triples") or ():
        graph.add(triple)
    return graph


# -- the request and its reply --------------------------------------------------------------------------------------

def _text(state, cid) -> str:
    return next((c.get("text") or "" for c in (state or {}).get("constraints") or () if c["constraint_id"] == cid), "")


def _basis(review, state) -> dict:
    """Why the Review exists, from structured records only: its ACTIVE Assumptions, its gap, or its draft."""
    kind_of = review.get("source_kind")
    if kind_of == "ASSUMPTION":
        active = {a["assumption_id"]: a for a in (state or {}).get("semantic_assumptions") or ()}
        return {"assumptions": [{"kind": a["kind"], "decision": copy.deepcopy(a.get("decision")),
                                 "source": a.get("source"), "origin": (a.get("basis") or {}).get("origin")}
                                for i in review.get("assumption_ids") or () for a in [active.get(i)] if a]}
    if kind_of == "GAP":
        refs = {s["ref"] for s in review.get("sources") or () if s.get("type") in ("grounding", "gap")}
        gaps = [{"kind": g["kind"], "phrase": g.get("phrase"), "role": g.get("role"), "mention_id": g.get("mention_id")}
                for g in (state or {}).get("semantic_gaps") or () if g.get("gap_id") in refs]
        return {"gaps": gaps, "gap_kinds": list((review.get("materiality") or {}).get("gap_kinds") or ()),
                "artifact": "no SHACL was generated for this constraint"}
    if kind_of == "DRAFT":
        return {"draft": "a best-effort draft written when the normal path produced no approved artifact"}
    return {"source_kind": kind_of}


class PresentationContract:
    """One Review's request to the ReviewAgent model and the validator of its reply (``parse(content)`` ->
    ``(value, error)``, the reader ``ask_json`` takes). The request holds deep copies: nothing the model or the agent
    does reaches the Review."""

    def __init__(self, review, source, fragments, *, state, prefixes):
        cid = review["constraint_id"]
        self.review_id, self.constraint_id = review["review_id"], cid
        self.labels = {f["label"]: f["fragment_id"] for f in fragments}
        anchors = review.get("anchors") or ()
        terms = [a["term"] for a in anchors if a.get("term")]
        self.allowed_iris = _param_iris(review["params"]) | {t["iri"] for t in terms if t.get("iri")} \
            | {a["shape"]["iri"] for a in anchors if (a.get("shape") or {}).get("iri")}
        self.allowed_numbers = numbers_of(_text(state, cid), review["params"], terms)
        self.prefixes = dict(prefixes)
        self.domain_words = set(_WORD.findall(_text(state, cid)))
        self.term_names = {re.split(r"[#/:]", iri)[-1] for iri in self.allowed_iris} \
            | {w for t in _named_terms(review["params"]) for w in _WORD.findall(t)}
        item = (source or {}).get("item") or {}
        # Every prefix the request's fragments use — in their text, their shape name or their predicate — is declared.
        shown = [f["text"] for f in fragments] + [compact(f["shape_iri"], prefixes) for f in fragments if f["shape_iri"]] \
            + [f["predicate"] for f in fragments if f.get("predicate")]
        used = {p: n for p, n in sorted(prefixes.items()) if any(f"{p}:" in text for text in shown) or p in ("sh", "rdf")}
        self.request = {
            "review_id": review["review_id"], "constraint_id": cid,
            "review": {"kind": review["kind"], "reason": review.get("reason_code"),
                       "params": copy.deepcopy(review["params"]),
                       "explanation": fallback_comment(review["kind"], review["params"], anchors, prefixes=prefixes,
                                                       comment=review.get("comment") if review["kind"] == "OTHER"
                                                       else None)},
            "basis": _basis(review, state),
            "constraint": {"text": _text(state, cid)},
            "source": {"contribution": (review.get("materiality") or {}).get("contribution"),
                       "implementation": (item.get("artifact") or {}).get("implementation")},
            "fragments": [{"fragment_id": f["label"], "role": f["role"], "shape": compact(f["shape_iri"], prefixes)
                           if f["shape_iri"] else None, "predicate": f["predicate"], "format": f["format"],
                           "text": f["text"], **({"truncated": True} if f.get("truncated") else {})}
                          for f in fragments],
            # The Review holds at most MAX_ANCHORS of its anchors_total places; say how many are not offered.
            **({"fragments_omitted": review["anchors_total"] - len(anchors)}
               if isinstance(review.get("anchors_total"), int) and review["anchors_total"] > len(anchors) else {}),
            "prefixes": used,
            "limits": {"max_fragments": min(MAX_SELECTED_FRAGMENTS, len(fragments)),
                       "max_sentences": MAX_PRESENTATION_SENTENCES, "max_characters": MAX_PRESENTATION_COMMENT}}
        self.codes = set(self.labels)
        for key in ("review", "basis", "source"):
            _codes_in(self.request[key], self.codes)

    def parse(self, content):
        data, error = decode_model_json(content, allow_fence=True)
        if error is not None:
            return None, error
        try:
            return self.validate(data), None
        except _Refused as refused:
            return None, {"type": refused.kind, "message": str(refused)}

    def validate(self, data) -> dict:
        if not isinstance(data, dict) or set(data) != set(OUTPUT_KEYS):
            raise _Refused(SCHEMA_ERROR, "reply with exactly the keys review_id, fragment_ids and comment")
        if data["review_id"] != self.review_id:
            raise _Refused(SCHEMA_ERROR, f"review_id must be exactly {self.review_id!r}")
        chosen = data["fragment_ids"]
        if not isinstance(chosen, list) or not all(isinstance(f, str) for f in chosen):
            raise _Refused(SCHEMA_ERROR, "fragment_ids must be a list of the supplied fragment ids")
        if len(set(chosen)) != len(chosen):
            raise _Refused(SCHEMA_ERROR, "fragment_ids must not repeat an id")
        unknown = [f for f in chosen if f not in self.labels]
        if unknown:
            raise _Refused(SCHEMA_ERROR, f"fragment_ids may only name supplied fragments ({', '.join(self.labels) or 'none'})")
        if self.labels and not 1 <= len(chosen) <= MAX_SELECTED_FRAGMENTS:
            raise _Refused(SCHEMA_ERROR, f"choose 1 to {MAX_SELECTED_FRAGMENTS} of the supplied fragments")
        comment = data["comment"]
        if not isinstance(comment, str):
            raise _Refused(SCHEMA_ERROR, "comment must be a string")
        comment = comment.strip()
        if not comment:
            raise _Refused(COMMENT_ERROR, "the comment is empty")
        if len(comment) > MAX_PRESENTATION_COMMENT:
            raise _Refused(COMMENT_ERROR, f"the comment exceeds {MAX_PRESENTATION_COMMENT} characters")
        if sentences(comment) > MAX_PRESENTATION_SENTENCES:
            raise _Refused(COMMENT_ERROR, f"the comment has more than {MAX_PRESENTATION_SENTENCES} sentences")
        if internal_identifiers(comment, codes=self.codes, domain_words=self.domain_words, term_names=self.term_names):
            raise _Refused(COMMENT_ERROR, "the comment names an internal identifier or code; use domain terms")
        if _STRUCTURE.search(comment):
            raise _Refused(COMMENT_ERROR, "the comment describes the shape's SHACL structure; explain the meaning only")
        if _CODE.search(comment):
            raise _Refused(COMMENT_ERROR, "the comment contains code (Turtle, SPARQL or JSON); plain text only")
        try:
            comment = validate_review_comment(comment, allowed_iris=self.allowed_iris,
                                              allowed_numbers=self.allowed_numbers, prefixes=self.prefixes)
        except ValueError as exc:
            raise _Refused(COMMENT_ERROR, f"the comment names a term or number the input does not hold ({exc})")
        return {"review_id": self.review_id, "fragment_ids": [self.labels[f] for f in chosen], "comment": comment}


class _Refused(Exception):
    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


# -- the presentation -----------------------------------------------------------------------------------------------

def semantic_fields(review) -> dict:
    return {key: copy.deepcopy(review.get(key)) for key in SEMANTIC_REVIEW_FIELDS}


def _record(review, identity, *, status, failure=None, candidates=(), chosen=(), fragments=(), comment=None,
            answer=None, presenter=None) -> dict:
    answer = answer or {}
    return {"review_id": review["review_id"], "constraint_id": review["constraint_id"], "status": status,
            "failure_reason": failure, "presenter": presenter if status != "UNAVAILABLE" else None,
            "source": {k: identity.get(k) for k in ("constraint_id", "contribution", "generation_mode",
                                                    "artifact_digest", "graph_digest")} if identity else None,
            "candidate_ids": list(candidates), "fragment_ids": list(chosen),
            "fragments": [{**{k: f[k] for k in ("fragment_id", "kind", "format", "shape_iri", "role", "predicate",
                                                "text", "truncated", "artifact", "localization")},
                           **({"truncation": f["truncation"]} if f.get("truncation") else {})} for f in fragments],
            "comment": comment, "prompt_version": answer.get("prompt_version"),
            "attempts": int(answer.get("attempts") or 0), "retry_reason": answer.get("retry_reason")}


def present_review(review: Mapping[str, Any], source: Mapping[str, Any], ask: Optional[Ask], *, state,
                   prefixes: Mapping[str, str], template_kinds: Sequence[str] = ()) -> dict:
    """The presentation of ONE admitted Review over its exact source: the service on demand. ``ask(contract)`` is the
    ReviewAgent (``{"value"}`` validated, or ``{"failure"}``, with ``attempts``/``retry_reason``/``prompt_version``);
    None means no model. ``template_kinds``: the kinds presented by their deterministic template, without the model
    (finalization passes ``TEMPLATE_KINDS``). Never raises for a model outcome; the Review is only read."""
    before = semantic_fields(review)
    review = copy.deepcopy(review)
    try:
        identity = _check_source(review, source)
        fragments = _fragments(review, source, prefixes)
    except StaleSource:
        return _record(review, source_identity(source) if source else None, status="UNAVAILABLE", failure="STALE_SOURCE")
    except NotLocalized:  # Never an internal fragment shown as the delivered one; the Review itself is unchanged
        return _record(review, identity, status="UNAVAILABLE", failure="NOT_LOCALIZED")
    candidates = [f["fragment_id"] for f in fragments]
    if review["kind"] in template_kinds:
        # Template-first: the Review's own deterministic template (always valid: it names only the record's terms and
        # values) and EVERY fragment candidate, in anchor order. No model call, so none can fail or mislead. Nothing is
        # cut here: the candidates are already bounded (at most MAX_ANCHORS anchors, the rest counted in
        # anchors_total; each view by bounded_fragment), and MAX_SELECTED_FRAGMENTS bounds a model's CHOICE, not code.
        chosen = list(fragments)
        record = _record(review, identity, status="PRESENTED" if fragments else "NO_ARTIFACT", candidates=candidates,
                         chosen=[f["fragment_id"] for f in chosen], fragments=chosen, comment=review["comment"],
                         presenter="TEMPLATE")
    elif ask is None:
        record = _record(review, identity, status="UNAVAILABLE", failure="NO_MODEL", candidates=candidates)
    else:
        contract = PresentationContract(review, source, fragments, state=state, prefixes=prefixes)
        answer = dict(ask(contract) or {})
        value = answer.get("value")
        failure = answer.get("failure") if value is None else None
        if value is None and failure not in PRESENTATION_FAILURES:
            failure = "BACKEND_FAILURE"
        if failure is not None:
            record = _record(review, identity, status="UNAVAILABLE", failure=failure, candidates=candidates,
                             answer=answer)
        else:
            chosen = [f for f in fragments if f["fragment_id"] in value["fragment_ids"]]
            record = _record(review, identity, status="PRESENTED" if fragments else "NO_ARTIFACT",
                             candidates=candidates, chosen=[f["fragment_id"] for f in chosen], fragments=chosen,
                             comment=value["comment"], answer=answer, presenter="REVIEW_AGENT")
    if semantic_fields(review) != before:  # a defect, never a model outcome: nothing may change a Review
        raise RuntimeError(f"Review {before['review_id']} changed while it was presented")
    return record


def present_reviews(reviews: Sequence[Mapping[str, Any]], items, graphs, ask: Optional[Ask], *, state,
                    prefixes: Mapping[str, str], call_limit: int = MAX_REVIEW_AGENT_CALLS,
                    template_kinds: Sequence[str] = (), composition=None) -> List[dict]:
    """One presentation per admitted Review, in the Reviews' (admitted) order; each independent of the others. At
    most ``call_limit`` Reviews are sent to the model (the rest: CALL_LIMIT). ``composition``: the accepted Composition
    of the delivered document when it was composed (fragments are then read from it), None when uncomposed."""
    records, sent = [], 0
    for review in reviews:
        allowed = ask if ask is None or sent < call_limit else None
        source = review_source(review, items, graphs)
        view = delivered_view(composition, review["constraint_id"])
        if view is not None:
            source = {**source, "delivered": view}
        record = present_review(review, source, allowed, state=state, prefixes=prefixes,
                                template_kinds=template_kinds)
        if ask is not None and allowed is None and record["failure_reason"] == "NO_MODEL":
            record["failure_reason"] = "CALL_LIMIT"
        if allowed is not None and record["failure_reason"] != "STALE_SOURCE" and record["presenter"] != "TEMPLATE":
            sent += 1
        records.append(record)
    return records


def apply_presentation(review: Mapping[str, Any], presentation: Mapping[str, Any]) -> dict:
    """The Review with its presentation-only fields projected from its presentation (compatibility): the model's
    comment when presented, else the deterministic template it already holds and why. Semantic fields untouched."""
    out = copy.deepcopy(dict(review))
    if presentation["review_id"] != out["review_id"]:
        raise RuntimeError("a presentation applied to another Review")
    if presentation["status"] in ("PRESENTED", "NO_ARTIFACT"):
        source = "TEMPLATE" if presentation.get("presenter") == "TEMPLATE" else "REVIEW_AGENT"
        out.update(comment=presentation["comment"], comment_source=source, fallback_reason=None)
    else:
        out.update(comment_source="FALLBACK", fallback_reason=presentation["failure_reason"])
    if semantic_fields(out) != semantic_fields(review):
        raise RuntimeError(f"Review {out['review_id']} changed while its presentation was applied")
    return out


def presentation_audit(presentations: Sequence[Mapping[str, Any]]) -> dict:
    """The review_audit's presentation counts (and its legacy ``fallback_counts`` / ``agent_calls``)."""
    statuses, failures = {}, {}
    for p in presentations:
        statuses[p["status"]] = statuses.get(p["status"], 0) + 1
        if p["failure_reason"]:
            failures[p["failure_reason"]] = failures.get(p["failure_reason"], 0) + 1
    calls = sum(p["attempts"] for p in presentations)
    return {"presentation": {"statuses": statuses, "failures": failures, "model_calls": calls,
                             "retries": sum(1 for p in presentations if p["attempts"] > 1),
                             "deterministic": sum(1 for p in presentations if p.get("presenter") == "TEMPLATE")},
            "fallback_counts": failures, "agent_calls": calls}


__all__ = ["PRESENTATION_STATUSES", "PRESENTATION_FAILURES", "SEMANTIC_REVIEW_FIELDS", "LEGACY_PRESENTATION_FIELDS",
           "OUTPUT_KEYS", "LOCALIZATIONS", "NotLocalized", "delivered_view", "MAX_SELECTED_FRAGMENTS", "MAX_PRESENTATION_COMMENT", "MAX_PRESENTATION_SENTENCES",
           "RETRYABLE", "SCHEMA_ERROR", "COMMENT_ERROR", "PresentationContract", "StaleSource", "review_source",
           "source_identity", "fragment_candidates", "fragment_graph", "present_review", "present_reviews",
           "apply_presentation", "presentation_audit", "semantic_fields", "TEMPLATE_KINDS", "PRESENTERS"]
