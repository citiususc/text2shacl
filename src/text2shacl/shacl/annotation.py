"""Human-review comments in a Turtle document — never RDF.

Text2SHACL's result is one shapes.ttl for a knowledge engineer. Each contribution
(a constraint's shapes, or a batch item's document) is preceded by a short,
deterministic comment block saying its status (READY, REVIEW_REQUIRED) and,
when it needs review, the stage and code of each reason; the document opens
with a header saying the document's status and which contributions are
missing. Comments are not part of the RDF graph: ``annotated_turtle`` checks
that parsing the text gives back exactly the graph it was given, so the graph,
its digest and any benchmark reading the file are unchanged. No sh:message,
no sh:severity, no annotation triple is ever added.

System-neutral: it knows graphs, prefixes and statuses, nothing of how they
were produced.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple

from rdflib import Graph, Literal, URIRef
from rdflib.compare import isomorphic

RULE = "# " + "=" * 60
_CODE = re.compile(r"[^A-Za-z0-9_.:/-]+")


# How many document review reasons the document header lists (the rest: counted, in result.json).
DOCUMENT_HEADER_REASONS = 3

def comment_code(value) -> str:
    """A value as it may appear in a comment: one line, identifier characters only."""
    return _CODE.sub("_", str(value or "")).strip("_") or "unspecified"


def status_block(title: str, status: str, reasons: Sequence[Mapping] = (), extra: Sequence[str] = (),
                 limit: int = 3) -> List[str]:
    """The comment before one contribution: its title and status; for one to
    review, the stage and code of its first reasons and a recommendation. READY
    claims only what its checks did."""
    lines = [RULE, f"# {' '.join(comment_code(part) for part in str(title).split())}", f"# Text2SHACL STATUS: {status}"]
    if status == "READY":
        lines.append("# No unresolved issue was detected by Text2SHACL's automatic checks.")
    else:
        for reason in list(reasons)[:limit]:
            lines += [f"# Review stage: {comment_code(reason.get('stage'))}",
                      f"# Review code: {comment_code(reason.get('code'))}"]
        if len(reasons) > limit:
            lines.append(f"# ... {len(reasons) - limit} more reason(s) in result.json")
    lines += [f"# {line}" for line in extra]
    if status != "READY":
        lines.append("# Human review recommended.")
    return lines + [RULE]


def document_header(status: str, missing: Sequence[str] = (), any_review: bool = False,
                    reasons: Sequence[Mapping] = (), label: str = "constraints",
                    listing: Sequence[str] = ()) -> List[str]:
    """The document's opening comment. READY never claims more than its checks:
    all applicable automatic Text2SHACL checks passed."""
    lines = [RULE, f"# Text2SHACL DOCUMENT STATUS: {status}"]
    if status == "READY":
        lines.append("# All applicable automatic Text2SHACL checks passed.")
    else:
        if missing:
            lines.append("# WARNING: No usable SHACL proposal could be produced for:")
            lines += [f"# - {comment_code(item)}" for item in missing]
            lines.append("# See result.json for diagnostics.")
        else:
            lines.append(f"# All top-level {label} have a usable SHACL proposal.")
        if any_review:
            lines.append(f"# One or more {label} require human review.")
        for reason in list(reasons)[:DOCUMENT_HEADER_REASONS]:
            lines.append(f"# Document review: {comment_code(reason.get('stage'))} / {comment_code(reason.get('code'))}")
        if len(reasons) > DOCUMENT_HEADER_REASONS:  # The header's bound is visible
            lines.append(f"# ... {len(reasons) - DOCUMENT_HEADER_REASONS} more document review reason(s) in result.json")
    lines += [f"# {line}" for line in listing]
    return lines + [RULE]


def composed_header(status: str, missing: Sequence[str] = (), label: str = "constraints",
                    listing: Sequence[str] = ()) -> List[str]:
    """The opening comment of a document the Document Composer organized: one status line, and what a reader must
    not miss (the {label} without a usable proposal, the listing). The reasons, provenance and Reviews stay in the
    result's records, never repeated as banners."""
    if status == "READY":
        lines = ["# Text2SHACL status: READY (all applicable automatic Text2SHACL checks passed)"]
    else:
        lines = [f"# Text2SHACL status: {status}: human review recommended; reasons and Reviews in result.json"]
        if missing:
            lines.append(f"# No usable SHACL proposal for: {', '.join(comment_code(m) for m in missing)}")
    return lines + [f"# {line}" for line in listing]


def status_line(status: str, reasons: Sequence[Mapping] = (), draft: bool = False, limit: int = 3) -> List[str]:
    """The short comment before one composed NodeShape: nothing when READY; else one line with its status and the
    stage/code of its first reasons (the rest counted; every detail in result.json)."""
    if status == "READY" and not draft:
        return []
    codes = [f"{comment_code(r.get('stage'))}/{comment_code(r.get('code'))}" for r in reasons]
    codes = list(dict.fromkeys(codes))
    shown = ", ".join(codes[:limit]) + (f", +{len(codes) - limit} more" if len(codes) > limit else "")
    kind = "HITL draft, not automatically checked" if draft else ""
    detail = "; ".join(part for part in (kind, shown) if part)
    return [f"# {status}" + (f": {detail}" if detail else "")]


def _iris(graph: Graph) -> set:
    found = set()
    for triple in graph:
        for term in triple:
            if isinstance(term, URIRef):
                found.add(str(term))
            elif isinstance(term, Literal) and term.datatype is not None:
                found.add(str(term.datatype))
    return found


def _body(graph: Graph, bindings: Mapping[str, str]) -> str:
    """``graph`` as Turtle without its prefix declarations (they are the document's)."""
    document = Graph(bind_namespaces="none")
    for triple in sorted(graph, key=lambda t: tuple(x.n3() for x in t)):
        document.add(triple)
    for prefix, namespace in bindings.items():
        document.bind(prefix, namespace)
    lines = document.serialize(format="turtle").splitlines()
    body = [line for line in lines if not line.startswith(("@prefix", "PREFIX", "@base"))]
    while body and not body[0].strip():
        body.pop(0)
    return "\n".join(body).rstrip() + "\n"


def annotated_turtle(blocks: Sequence[Tuple[List[str], Graph]], header_lines: List[str],
                     prefixes: Mapping[str, str]) -> str:
    """One Turtle document: the header comment, the prefixes the blocks use (of
    ``prefixes``), then each block's comment and triples. Blank nodes must be
    distinct across blocks (standardized apart). Raises ValueError unless
    parsing the text gives back exactly the union of the blocks' graphs."""
    union = Graph()
    for _, graph in blocks:
        union += graph
    iris = _iris(union)
    bindings = dict(sorted((p, n) for p, n in prefixes.items() if any(iri.startswith(n) for iri in iris)))
    parts = ["\n".join(header_lines), "\n".join(f"@prefix {p}: <{n}> ." for p, n in bindings.items())]
    for comment, graph in blocks:
        parts.append(("\n".join(comment) + "\n" if comment else "") + (_body(graph, bindings) if len(graph) else ""))
    text = "\n\n".join(part for part in parts if part.strip()) + "\n"
    if not isomorphic(Graph().parse(data=text, format="turtle"), union):
        raise ValueError("the annotated document does not parse back to its graph")
    return text


def with_header(header_lines: Iterable[str], turtle: str) -> str:
    """A header comment before an existing Turtle document (its bytes unchanged)."""
    return "\n".join(header_lines) + "\n\n" + turtle


def parse_turtle(text: str) -> Optional[Graph]:
    try:
        return Graph(bind_namespaces="none").parse(data=text, format="turtle")
    except Exception:
        return None
