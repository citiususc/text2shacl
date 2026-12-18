"""The AnchorResolver: where a Review's issue is in the final emitted SHACL. Pure and deterministic, no model.

Input: a validated ReviewCandidate, the included
contribution item (its artifact, selected version, generation mode) and the graph it contributes to the document
(``standardize_apart``). Output: (at most MAX_ANCHORS anchors in structural order, the total), or ([], 0) when the
candidate's effect is not in that artifact: the candidate does not survive.

Identity is structural: a named shape IRI (every shape Text2SHACL generates is named), its canonical path text, the SHACL
predicate, the RDF term, a path step, or a SPARQL token by its occurrence in the query with strings and comments masked.
Never a blank-node label, never a line number: those, and the rendered fragment, are presentation only.
"""

from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Mapping, Optional, Tuple

from rdflib import BNode, Graph, Literal, RDF, SH, URIRef, XSD

from text2shacl.generation.artifact_lineage import graph_digest
from text2shacl.understanding.grounding.semantic_completion import SPARQL_IRI_REF, _SPARQL_LEXICAL, meaning_sha256, vacuous_target
from text2shacl.text.bounds import bounded_fragment, line_window

# presentation bounds only. MAX_ANCHORS bounds the anchors a Review
# carries (``anchors_total`` keeps the count; admission reads only whether there is one); MAX_FRAGMENT (characters)
# bounds a fragment view, cut only at a safe boundary and marked (``text_bounds.bounded_fragment``); MAX_QUERY_LINE
# (characters) bounds the line shown around a SPARQL token, as a window that always holds the token.
MAX_ANCHORS = 8
MAX_FRAGMENT = 1500
MAX_QUERY_LINE = 300
KIND_ORDER = ("SHAPE", "TRIPLE", "SPARQL_CONSTRAINT", "SPARQL_TOKEN")
_STRUCTURAL = (SH.property, SH.node, SH["not"], SH.qualifiedValueShape)
_LISTS = (SH["and"], SH["or"], SH.xone)
_ROLE_PREDICATES = {
    "property": (SH.equals, SH.disjoint, SH.lessThan, SH.lessThanOrEquals, SH.targetSubjectsOf, SH.targetObjectsOf),
    "class": (SH["class"], SH.targetClass),
    "individual": (SH.hasValue, SH.targetNode),
}
_VALUE_PREDICATES = (SH.minCount, SH.maxCount, SH.qualifiedMinCount, SH.qualifiedMaxCount, SH.minLength, SH.maxLength,
                     SH.minInclusive, SH.maxInclusive, SH.minExclusive, SH.maxExclusive, SH.hasValue, SH.pattern)
_TARGETS = {"CLASS": SH.targetClass, "NODE": SH.targetNode, "SUBJECTS_OF": SH.targetSubjectsOf, "OBJECTS_OF": SH.targetObjectsOf}
_XSD = {"STRING": XSD.string, "INTEGER": XSD.integer, "DECIMAL": XSD.decimal, "BOOLEAN": XSD.boolean, "DATE": XSD.date,
        "DATETIME": XSD.dateTime}
_NUMERIC = {str(XSD.integer), str(XSD.decimal), str(XSD.double), str(XSD.float), str(XSD.int), str(XSD.long),
            str(XSD.nonNegativeInteger), str(XSD.positiveInteger)}


# -- structure ----------------------------------------------------------------------------------------------------

def path_text(graph: Graph, node) -> str:
    """A property path as text, from its structure only: <p>, ^<p>, <p>/<q> (the forms Text2SHACL emits)."""
    if isinstance(node, URIRef):
        return f"<{node}>"
    inverse = graph.value(node, SH.inversePath) if node is not None else None
    if inverse is not None:
        return "^" + path_text(graph, inverse)
    try:
        items = list(graph.items(node)) if node is not None else []
    except Exception:
        items = []
    return "/".join(path_text(graph, item) for item in items) if items else "UNSUPPORTED_PATH"


def _steps(graph, node) -> List[Tuple[Any, bool]]:
    """(property, inverse) of each step of a path Text2SHACL emits."""
    if isinstance(node, URIRef):
        return [(node, False)]
    inverse = graph.value(node, SH.inversePath)
    if inverse is not None:
        return [(inverse, True)]
    found = []
    try:
        for item in graph.items(node):
            found += _steps(graph, item)
    except Exception:
        pass
    return found


def _closure(graph, node) -> Graph:
    """The triples of a node and of every blank node reachable from it (no named node beyond)."""
    out, pending, seen = Graph(), [node], set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        for p, o in graph.predicate_objects(current):
            out.add((current, p, o))
            if isinstance(o, BNode):
                pending.append(o)
    return out


def fragment_view(graph, node) -> set:
    """The triples of a node, of every blank node reachable from it AND of every RDF list cell reachable from it
    (``rdf:first``/``rdf:rest``, an IRI cell included: Text2SHACL names its list cells), never a named node beyond. What a
    fragment shows; ``_closure`` (blank nodes only) stays the identity fingerprint's."""
    out, pending, seen = set(), [node], set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        for p, o in graph.predicate_objects(current):
            out.add((current, p, o))
            if isinstance(o, BNode) or (o != RDF.nil and (o, RDF.first, None) in graph):
                pending.append(o)
    return out


def _shapes(item, graph) -> List[dict]:
    """The shapes of the included artifact, in structural order: the named ones of ``shape_nodes`` (root first), the
    SHACL-SPARQL constraint node, then any blank shape under them (identity: parent, route, content, occurrence)."""
    artifact = item["artifact"]
    shapes, keys = [], {}
    for node in artifact.get("shape_nodes") or ():
        iri = URIRef(node["shape_iri"])
        if (iri, None, None) not in graph or node["shape_iri"] in keys:
            continue
        keys[node["shape_iri"]] = len(shapes)
        shapes.append({"node": iri, "iri": node["shape_iri"], "role": node["role"], "expression_path": node["expression_path"],
                       "blank": None})
    for constraint in sorted(graph.subjects(RDF.type, SH.SPARQLConstraint), key=str):
        if isinstance(constraint, URIRef) and str(constraint) not in keys:
            keys[str(constraint)] = len(shapes)
            shapes.append({"node": constraint, "iri": str(constraint), "role": "SPARQL", "expression_path": None, "blank": None})
    index = 0
    while index < len(shapes):
        parent = shapes[index]
        children = []
        for predicate in _STRUCTURAL:
            children += [(predicate, o) for o in graph.objects(parent["node"], predicate) if isinstance(o, BNode)]
        for predicate in _LISTS:
            for head in graph.objects(parent["node"], predicate):
                try:
                    children += [(predicate, o) for o in graph.items(head) if isinstance(o, BNode)]
                except Exception:
                    pass
        counts: Dict[tuple, int] = {}
        for predicate, child in sorted(children, key=lambda pc: (str(pc[0]), graph_digest(_closure(graph, pc[1])))):
            fingerprint = graph_digest(_closure(graph, child))
            parent_key = parent["iri"] or parent["blank"]["key"]
            counts[(predicate, fingerprint)] = counts.get((predicate, fingerprint), 0) + 1
            blank = {"parent": parent_key, "via": str(predicate), "fingerprint": fingerprint,
                     "occurrence": counts[(predicate, fingerprint)]}
            blank["key"] = f"{parent_key}|{predicate}|{fingerprint}|{blank['occurrence']}"
            shapes.append({"node": child, "iri": None, "role": "PROPERTY" if (child, SH.path, None) in graph else "NODE",
                           "expression_path": None, "blank": blank})
        index += 1
    for order, shape in enumerate(shapes):
        shape["order"] = order
        path = graph.value(shape["node"], SH.path)
        shape["path"] = path_text(graph, path) if path is not None else None
    return shapes


# -- anchors ------------------------------------------------------------------------------------------------------

def _term_of(value) -> Optional[dict]:
    if isinstance(value, URIRef):
        return {"iri": str(value)}
    if isinstance(value, Literal):
        return {"lexical_form": str(value), "datatype_iri": str(value.datatype) if value.datatype else None}
    return None


def _identity(anchor) -> dict:
    identity = {k: v for k, v in anchor.items() if k not in ("anchor_id", "fragment", "token")}
    if anchor.get("token"):
        identity["token"] = {"text": anchor["token"]["text"], "occurrence": anchor["token"]["occurrence"]}
    identity["blank_shape"] = {k: v for k, v in (anchor.get("blank_shape") or {}).items() if k != "key"} or None
    return identity


def _anchor(cid, kind, shape, *, predicate=None, term=None, path_step=None, token=None, fragment=None) -> dict:
    anchor = {"constraint_id": cid, "kind": kind,
              "shape": {"iri": shape["iri"], "role": shape["role"], "path": shape["path"],
                        "expression_path": shape["expression_path"]},
              "blank_shape": {k: v for k, v in shape["blank"].items() if k != "key"} if shape["blank"] else None,
              "predicate": str(predicate) if predicate is not None else None, "term": term, "path_step": path_step,
              "token": token, "fragment": fragment or {}}
    digest = hashlib.sha256(json.dumps(_identity(anchor), sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    anchor["anchor_id"] = "A:" + digest[:24]
    anchor["_order"] = shape["order"]
    return anchor


def anchor_order(anchor) -> tuple:
    term = anchor.get("term") or {}
    return (anchor.get("_order", 0), KIND_ORDER.index(anchor["kind"]), anchor.get("predicate") or "",
            json.dumps(term, sort_keys=True), (anchor.get("path_step") or {}).get("index", -1),
            (anchor.get("token") or {}).get("text", ""), (anchor.get("token") or {}).get("occurrence", 0))


def _fragment(graph, shape, prefixes) -> dict:
    sub = Graph(bind_namespaces="none")
    for triple in sorted(fragment_view(graph, shape["node"]), key=lambda t: tuple(x.n3() for x in t)):
        sub.add(triple)
    for prefix, namespace in prefixes.items():
        sub.bind(prefix, namespace)
    text = "\n".join(line for line in sub.serialize(format="turtle").splitlines()
                     if not line.startswith(("@prefix", "PREFIX", "@base")) and line.strip())
    return _view(text, "TURTLE")


def _view(text: str, syntax: str) -> dict:
    """An anchor's fragment record: the whole view, or its safe-boundary cut with the truncation metadata."""
    bounded = bounded_fragment(text, MAX_FRAGMENT, syntax=syntax)
    view = {"turtle": bounded["text"], "truncated": bounded["truncated"]}
    if bounded["truncated"]:
        view["truncation"] = bounded["truncation"]
    return view


# -- SPARQL tokens -----------------------------------------------------------------------------------------------

def _masked(query: str, *, keep_iris: bool) -> str:
    """The query with strings and comments (and IRIs unless ``keep_iris``) blanked, offsets and lines preserved."""
    def blank(match):
        if keep_iris and match.group(0).startswith("<"):
            return match.group(0)
        return re.sub(r"[^\n]", " ", match.group(0))
    return _SPARQL_LEXICAL.sub(blank, query)


def physical_line(query: str, start: int) -> str:
    """The text of the line holding offset ``start``, whatever its terminator (LF, CR or CRLF): read around the offset,
    never by a line count (a CR-only query once showed another line)."""
    begin = max(query.rfind("\n", 0, start), query.rfind("\r", 0, start)) + 1
    ends = [i for i in (query.find("\n", start), query.find("\r", start)) if i >= 0]
    return query[begin:min(ends) if ends else len(query)].strip()


def _line(query, start, end) -> Tuple[int, dict]:
    """The line number of the token at ``[start, end)`` and its line's view (``line_window``: the token always whole)."""
    number = query.count("\n", 0, start) + 1
    begin = max(query.rfind("\n", 0, start), query.rfind("\r", 0, start)) + 1
    raw = query[begin:]
    line = physical_line(query, start)
    offset = start - begin - (len(raw) - len(raw.lstrip()))
    return number, line_window(line, offset, offset + (end - start), MAX_QUERY_LINE)


def _tokens(query: str) -> List[dict]:
    """Every IRI, literal and number token of the query in text order: {kind, text, value, datatype, start, end}."""
    found = []
    masked = _masked(query, keep_iris=True)
    for match in SPARQL_IRI_REF.finditer(masked):
        found.append({"kind": "IRI", "text": match.group(0), "value": match.group(1), "datatype": None,
                      "start": match.start(), "end": match.end()})
    for match in _SPARQL_LEXICAL.finditer(query):
        text = match.group(0)
        if text.startswith(("<", "#")):
            continue
        quote = 3 if text[:3] in ('"""', "'''") else 1
        content = _unescape(text[quote:-quote]) if len(text) >= 2 * quote else ""
        end, datatype = match.end(), None
        typed = re.match(r"\^\^<([^<>\s]+)>", query[end:])
        if typed:
            datatype, end = typed.group(1), end + typed.end()
        found.append({"kind": "LITERAL", "text": query[match.start():end], "value": content, "datatype": datatype,
                      "start": match.start(), "end": end})
    blanked = _masked(query, keep_iris=False)
    for match in re.finditer(r"(?<![\w.?$])[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?![\w.])|\b(?:true|false)\b", blanked):
        text = match.group(0)
        boolean = text in ("true", "false")
        found.append({"kind": "LITERAL", "text": text, "value": text,
                      "datatype": str(XSD.boolean) if boolean else str(XSD.decimal if re.search(r"[.eE]", text) else XSD.integer),
                      "start": match.start(), "end": match.end()})
    found.sort(key=lambda t: t["start"])
    counts: Dict[str, int] = {}
    for token in found:
        counts[token["text"]] = counts.get(token["text"], 0) + 1
        token["occurrence"] = counts[token["text"]]
    return found


_ESCAPES = {"t": "\t", "n": "\n", "r": "\r", "b": "\b", "f": "\f", '"': '"', "'": "'", "\\": "\\"}


def _unescape(text: str) -> str:
    """A SPARQL string's value: its ECHAR and UCHAR escapes read, every other character as written (non-ASCII included)."""
    def one(match):
        escape = match.group(1)
        if escape[0] in "uU":
            return chr(int(escape[1:], 16))
        return _ESCAPES.get(escape, match.group(0))
    return re.sub(r"\\(u[0-9A-Fa-f]{4}|U[0-9A-Fa-f]{8}|.)", one, text)


def _number(text) -> Optional[Decimal]:
    try:
        return Decimal(str(text))
    except (InvalidOperation, ValueError):
        return None


def _value_matches(lexical: str, datatype: str, term_value: str, term_datatype: Optional[str]) -> bool:
    """A recorded IR value against an RDF or SPARQL literal: by value for numbers, exactly otherwise."""
    if datatype in ("INTEGER", "DECIMAL"):
        if term_datatype is not None and term_datatype not in _NUMERIC:
            return False
        left, right = _number(lexical), _number(term_value)
        return left is not None and right is not None and left == right
    if datatype == "BOOLEAN":
        return term_datatype == str(XSD.boolean) and str(term_value).lower() == str(lexical).lower()
    if datatype == "STRING":
        return term_datatype in (None, str(XSD.string)) and term_value == lexical
    return term_datatype == str(_XSD[datatype]) and term_value == lexical


def _sparql_anchors(cid, shapes, query, predicate) -> List[dict]:
    constraint = next((s for s in shapes if s["role"] == "SPARQL"), None)
    if constraint is None or query is None:
        return []
    anchors = []
    for token in _tokens(query):
        if predicate(token):
            line, view = _line(query, token["start"], token["end"])
            anchors.append(_anchor(cid, "SPARQL_TOKEN", constraint, predicate=SH.select,
                                   term={"iri": token["value"]} if token["kind"] == "IRI" else
                                   {"lexical_form": token["value"], "datatype_iri": token["datatype"]},
                                   token={"text": token["text"], "occurrence": token["occurrence"], "start": token["start"],
                                          "end": token["end"], "line": line},
                                   fragment={"query_line": view["text"],
                                             **({"truncated": True} if view["truncated"] else {})}))
    return anchors


def _query(graph) -> Optional[str]:
    value = next(graph.objects(None, SH.select), None)
    return str(value) if value is not None else None


# -- resolution by kind ---------------------------------------------------------------------------------

def _term_anchors(cid, shapes, graph, iri, role) -> List[dict]:
    target = URIRef(iri)
    anchors = []
    for shape in shapes:
        node = shape["node"]
        if role == "property":
            path = graph.value(node, SH.path)
            if path == target:
                anchors.append(_anchor(cid, "TRIPLE", shape, predicate=SH.path, term={"iri": iri}))
            elif isinstance(path, BNode):
                for index, (prop, inverse) in enumerate(_steps(graph, path)):
                    if prop == target:
                        anchors.append(_anchor(cid, "TRIPLE", shape, predicate=SH.path, term={"iri": iri},
                                               path_step={"index": index, "inverse": inverse}))
        for predicate in _ROLE_PREDICATES.get(role, ()):
            if (node, predicate, target) in graph:
                anchors.append(_anchor(cid, "TRIPLE", shape, predicate=predicate, term={"iri": iri}))
        if role == "individual":
            for head in graph.objects(node, SH["in"]):
                if target in list(graph.items(head)):
                    anchors.append(_anchor(cid, "TRIPLE", shape, predicate=SH["in"], term={"iri": iri}))
    return anchors + _sparql_anchors(cid, shapes, _query(graph), lambda t: t["kind"] == "IRI" and t["value"] == iri)


def _value_anchors(cid, shapes, graph, value) -> List[dict]:
    lexical, datatype = value["lexical_form"], value["datatype"]
    anchors = []
    for shape in shapes:
        node = shape["node"]
        candidates = [(p, o) for p in _VALUE_PREDICATES for o in graph.objects(node, p)]
        for head in graph.objects(node, SH["in"]):
            candidates += [(SH["in"], o) for o in graph.items(head)]
        for predicate, obj in candidates:
            if isinstance(obj, Literal) and _value_matches(lexical, datatype, str(obj), str(obj.datatype) if obj.datatype else None):
                anchors.append(_anchor(cid, "TRIPLE", shape, predicate=predicate, term=_term_of(obj)))
    return anchors + _sparql_anchors(cid, shapes, _query(graph), lambda t: t["kind"] == "LITERAL"
                                     and _value_matches(lexical, datatype, t["value"], t["datatype"]))


def _root(shapes):
    return next((s for s in shapes if s["role"] == "ROOT"), shapes[0] if shapes else None)


def _whole(cid, shapes, graph, prefixes, *, sparql_first=False) -> List[dict]:
    constraint = next((s for s in shapes if s["role"] == "SPARQL"), None)
    if sparql_first and constraint is not None:
        query = _query(graph) or ""
        return [_anchor(cid, "SPARQL_CONSTRAINT", constraint, predicate=SH.select, fragment=_view(query, "SPARQL"))]
    root = _root(shapes)
    return [_anchor(cid, "SHAPE", root, fragment=_fragment(graph, root, prefixes))] if root else []


def _draft(item) -> bool:
    return item.get("generation_mode") == "HITL_DRAFT_FALLBACK" or (item.get("selected_version") or {}).get("version") == "HITL_DRAFT"


def _approved(item) -> bool:
    return (item.get("selected_version") or {}).get("version") == "IN_FORCE"


def resolve_anchors(candidate, item, graph: Graph, *, prefixes: Mapping[str, str], linking=None, grounding=None,
                    assumption_basis: Optional[Mapping[str, Any]] = None) -> Tuple[List[dict], int]:
    """(anchors, total): every place the candidate's decision is in the final artifact, or ([], 0) when it is not."""
    cid, kind, params = candidate["constraint_id"], candidate["kind"], candidate["params"]
    shapes = _shapes(item, graph)
    if not shapes:
        return [], 0
    artifact = item["artifact"]
    anchors: List[dict] = []
    if kind == "TERM_MAPPING":
        anchors = _term_anchors(cid, shapes, graph, params["selected_term"]["iri"], params["role"])
    elif kind == "TARGET_SELECTION":
        root = _root(shapes)
        predicate = _TARGETS[params["target"]["kind"]]
        if root and (root["node"], predicate, URIRef(params["target"]["iri"])) in graph:
            anchors = [_anchor(cid, "TRIPLE", root, predicate=predicate, term={"iri": params["target"]["iri"]},
                               fragment=_fragment(graph, root, prefixes))]
    elif kind == "VALUE_ASSUMPTION":
        anchors = _value_anchors(cid, shapes, graph, params["value"])
    elif kind == "UNREPRESENTED_MENTION":
        if _mention_unrepresented(params, graph, linking, grounding):
            anchors = _whole(cid, shapes, graph, prefixes)
    elif kind == "INTERPRETATION":
        anchors = _interpretation(cid, params, shapes, graph, item, prefixes, grounding, assumption_basis)
    elif kind == "UNVERIFIED_IMPLEMENTATION":
        if not _approved(item) and not _draft(item):
            anchors = _whole(cid, shapes, graph, prefixes, sparql_first=artifact.get("implementation") == "SPARQL")
    else:
        anchors = _whole(cid, shapes, graph, prefixes)
    for anchor in anchors:
        if not anchor.get("fragment"):
            shape = next(s for s in shapes if s["order"] == anchor["_order"])
            anchor["fragment"] = _fragment(graph, shape, prefixes)
    unique = {}
    for anchor in sorted(anchors, key=anchor_order):
        unique.setdefault(anchor["anchor_id"], anchor)
    ordered = list(unique.values())
    total = len(ordered)
    result = []
    for anchor in ordered[:MAX_ANCHORS]:
        anchor = dict(anchor)
        anchor.pop("_order", None)
        result.append(anchor)
    return result, total


def artifact_shapes(item, graph) -> List[dict]:
    """The shapes of an included artifact as the AnchorResolver indexes them (public for Review fragments)."""
    return _shapes(item, graph)


def _mention_unrepresented(params, graph, linking, grounding) -> bool:
    mention_id = params["mention"]["mention_id"]
    links = (linking or {}).get("links") or ()
    link = next((l for l in links if l["mention_id"] == mention_id), None)
    if link is None or mention_id in ((grounding or {}).get("immaterial_mentions") or ()):
        return False
    if params["reason"] in ("UNRESOLVED_MENTION_DISMISSED", "UNAUTHORIZED_MENTION"):
        return link["outcome"] == "no_link"
    iri = params["linked_term"]["iri"]
    if link["outcome"] != "linked" or link["uri"] != iri:
        return False
    query = _query(graph) or ""
    return not any(URIRef(iri) in triple for triple in graph) and f"<{iri}>" not in _masked(query, keep_iris=True)


def _interpretation(cid, params, shapes, graph, item, prefixes, grounding, basis) -> List[dict]:
    reason = params["reason"]
    if reason == "AUTOMATIC_ALTERNATIVE":
        expression = ((grounding or {}).get("semantic_constraint") or {}).get("expression")
        if _draft(item) or expression is None or meaning_sha256(expression) != params["alternative"]["meaning_sha256"]:
            return []
        return _whole(cid, shapes, graph, prefixes)
    if reason == "DETERMINISTIC_FALLBACK":
        if not _draft(item) or item["artifact"].get("implementation") != "CORE":
            return []
        iri = URIRef(params["property"]["iri"])
        return [_anchor(cid, "SHAPE", s) for s in shapes if graph.value(s["node"], SH.path) == iri][:1]
    if reason == "BEST_EFFORT_DRAFT":
        if not _draft(item) or item["artifact"].get("implementation") != "SPARQL":
            return []
        return _whole(cid, shapes, graph, prefixes, sparql_first=True)
    if reason == "VACUOUS_CONFIGURED_TARGET":
        meaning = (grounding or {}).get("semantic_constraint") or {}
        root = _root(shapes)
        if not meaning or not vacuous_target(meaning) or root is None:
            return []
        anchors = []
        for predicate in (SH.targetSubjectsOf, SH.targetObjectsOf):
            for obj in graph.objects(root["node"], predicate):
                anchors.append(_anchor(cid, "TRIPLE", root, predicate=predicate, term={"iri": str(obj)}))
                anchors += [_anchor(cid, "SHAPE", s) for s in shapes if s["path"] in (f"<{obj}>", f"^<{obj}>")]
        return anchors
    return _whole(cid, shapes, graph, prefixes)  # UNSETTLED_GAP: the contribution, coarsely (OPEN_GAP has none)


__all__ = ["MAX_ANCHORS", "MAX_FRAGMENT", "MAX_QUERY_LINE", "anchor_order", "artifact_shapes", "fragment_view", "path_text", "physical_line",
           "resolve_anchors"]
