"""SHACL-for-SHACL profiles: the configurable validation of generated shapes.

Neutral ground: any multi-agent system and the batch orchestration
(``text2shacl.runtime.batch_runs``) validate with it; it knows no system.

A profile is a SHACL shapes graph that validates SHACL shapes (the generated
artifacts and documents are its data). The effective profiles of a run are the
packaged generic one (``validation.generic_shacl_for_shacl``) plus every custom
one (``validation.custom_shacl_for_shacl``). They are validation only: never
semantic guidance, never evidence. Text2SHACL's internal structural invariants
(pySHACL's SHACL-SHACL meta-validation of every artifact and document, the
validator's layers) are separate and always on.

Each profile runs on its own, so every result names the profile it came from.
A violation is attributed to the constraint whose generated shapes hold its
focus node. It is repairable only when another implementation of the same
decided meaning can avoid it: a violation of a Core artifact's shapes (a route
fallback writes other shapes), or of a SPARQL artifact's query text (its
``sh:select``, the one thing a model writes there). A violation of the
SPARQL wrapper code builds the same way on every route (its root, the
constraint node's other triples), or about anything else (a domain term the
decided meaning names), cannot be repaired without changing WHAT or the
system: terminal.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from pyshacl import validate
from pyshacl.entrypoints import meta_validate
from rdflib import RDF, SH, BNode, Graph, URIRef
from rdflib.compare import to_canonical_graph
from rdflib.util import guess_format

from text2shacl.shacl.rdf_io import copy_bnode_closure
from text2shacl.text.bounds import bounded_join
from text2shacl.ontology.graph_cache import SharedGraphCache
from text2shacl.shacl.validation import GENERIC_SHACL_PROFILE_NAME, GENERIC_SHACL_PROFILE_PATH, PROFILE_CATEGORY

PROFILE_LAYER = PROFILE_CATEGORY  # the category of every check a profile validation writes
# The check codes a profile validation writes into a validation record.
PROFILE_PASS, PROFILE_VIOLATION, PROFILE_TERMINAL = ("profile_conforms", "profile_violation",
                                                     "profile_violation_non_repairable")
# What a recovery receives of a responsible fragment, at most.
MAX_FRAGMENT_TRIPLES = 40
_SEVERITIES = {SH.Violation: "Violation", SH.Warning: "Warning", SH.Info: "Info"}


@dataclass(frozen=True)
class ShaclProfile:
    """One effective profile: ``profile_id`` ("generic:shacl-shacl.ttl",
    "custom[0]:rules.ttl") names it in every result and trace."""

    profile_id: str
    scope: str  # GENERIC | CUSTOM
    name: str
    sha256: str
    content: str = field(repr=False)
    path: Optional[str] = None

    def graph(self) -> Graph:
        """The profile's shapes graph: parsed once, a private copy for each caller."""
        def parse() -> Graph:
            graph = Graph()
            graph.parse(data=self.content, format=guess_format(self.name) or "turtle")
            return graph

        return _GRAPHS.get((self.sha256, self.name), parse)

    def identity(self) -> dict:
        return {"profile_id": self.profile_id, "scope": self.scope, "name": self.name, "path": self.path,
                "sha256": self.sha256}


# Parsed profiles by SHA-256 and name (its syntax): bounded, isolated (``text2shacl.ontology.graph_cache``).
_GRAPHS = SharedGraphCache()


def generated_iris(graph: Graph, root: str) -> Set[str]:
    """The IRIs generated for the shape rooted at ``root``: the root and every IRI
    of the graph named from it (``<root>-…``: property, nested and logical shapes,
    list cells, the SPARQL constraint). Domain and vocabulary IRIs never are."""
    return {root} | {str(t) for triple in graph for t in triple
                     if isinstance(t, URIRef) and str(t).startswith(root + "-")}


def generic_profile() -> ShaclProfile:
    content = GENERIC_SHACL_PROFILE_PATH.read_text(encoding="utf-8")
    return ShaclProfile(f"generic:{GENERIC_SHACL_PROFILE_NAME}", "GENERIC", GENERIC_SHACL_PROFILE_NAME,
                        hashlib.sha256(content.encode("utf-8")).hexdigest(), content, str(GENERIC_SHACL_PROFILE_PATH))


def effective_profiles(generic: bool, custom: Iterable[Tuple[str, str, str]]) -> Tuple[ShaclProfile, ...]:
    """The generic profile when enabled, then each custom one ((path, content, sha256), in order)."""
    profiles = [generic_profile()] if generic else []
    for n, (path, content, sha256) in enumerate(custom):
        name = path.replace("\\", "/").rsplit("/", 1)[-1]
        profiles.append(ShaclProfile(f"custom[{n}]:{name}", "CUSTOM", name, sha256, content, path))
    return tuple(profiles)


# A blank node is named by its structure, never by rdflib's process-local label (``_:n…``, a
# fresh UUID in every process). Its name is a digest of its canonical closure (``to_canonical_graph``, the
# canonicalization the serializer, the presentation and the export signatures already use): the triples it reaches
# through blank nodes, with the node itself written as one fixed IRI. Stable across processes, PYTHONHASHSEED,
# serializations and reparsings; two blank nodes of different structure get different names, two of the same
# structure the same one. A name only: no graph is changed, no result is decided by it.
_CANONICAL_ROOT = URIRef("urn:text2shacl:canonical-blank-node")  # nominal identity of canonical blank-node closures
CANONICAL_BLANK_PREFIX = "_:c"


def canonical_blank_label(graph: Graph, node: BNode) -> str:
    """``node``'s process-independent name in ``graph``: ``_:c`` + the sha256 (hex) of its canonical closure."""
    closure = Graph(bind_namespaces="none")
    for predicate, obj in graph.predicate_objects(node):
        closure.add((_CANONICAL_ROOT, predicate, _CANONICAL_ROOT if obj == node else obj))
        copy_bnode_closure(graph, closure, obj)
    rows = sorted(" ".join(term.n3() for term in triple) for triple in to_canonical_graph(closure))
    return CANONICAL_BLANK_PREFIX + hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


def _term(node, *graphs: Graph) -> Optional[str]:
    """An IRI or literal as it is; a blank node by its canonical name in the first of ``graphs`` that describes it
    (the validated data for a focus node or a value, the report — which carries pySHACL's copy of the shape — for a
    source shape or a result path)."""
    if node is None:
        return None
    if not isinstance(node, BNode):
        return str(node)
    graph = next((g for g in graphs if (node, None, None) in g), graphs[0])
    return canonical_blank_label(graph, node)


# The internal invariant (pySHACL's SHACL-SHACL meta-validation), named like a profile in results.
META_PROFILE_ID = "internal:shacl-shacl-meta"


def _results(report: Graph, data: Graph, profile_id: str) -> List[dict]:
    results = []
    for result in sorted(report.subjects(RDF.type, SH.ValidationResult), key=str):
        focus = report.value(result, SH.focusNode)
        results.append({
            "profile_id": profile_id,
            "severity": _SEVERITIES.get(report.value(result, SH.resultSeverity), "Violation"),
            "focus_node": _term(focus, data, report), "_focus": focus,
            "result_path": _term(report.value(result, SH.resultPath), report, data),
            "source_shape": _term(report.value(result, SH.sourceShape), report),
            "component": _term(report.value(result, SH.sourceConstraintComponent), report),
            "message": str(report.value(result, SH.resultMessage) or "") or None,
            "value": _term(report.value(result, SH.value), data, report)})
    return results


def _sorted(results: List[dict]) -> List[dict]:
    return sorted(results, key=lambda r: (r["profile_id"], r["focus_node"] or "", r["component"] or "",
                                          r["message"] or ""))


def run_profiles(data: Graph, profiles: Sequence[ShaclProfile]) -> List[dict]:
    """Every profile result on ``data`` (a copy is validated: pySHACL adds triples), one pySHACL run per profile."""
    results = []
    for profile in profiles:
        copy = Graph()
        copy += data
        _, report, _ = validate(copy, shacl_graph=profile.graph(), inference="none", advanced=True,
                                allow_warnings=True, allow_infos=True, abort_on_first=False)
        results += _results(report, data, profile.profile_id)
    return _sorted(results)


def meta_results(data: Graph) -> List[dict]:
    """The internal invariant on ``data``: pySHACL's SHACL-SHACL meta-validation, always on, never configurable."""
    copy = Graph()
    copy += data
    _, report, _ = meta_validate(copy)
    return _sorted(_results(report, data, META_PROFILE_ID))


def public(result: dict) -> dict:
    """A result without its internal RDF term."""
    return {k: v for k, v in result.items() if k != "_focus"}


def fragment(graph: Graph, focus) -> List[str]:
    """The triples about ``focus`` (and the blank nodes it reaches), as sorted N-Triples, at most MAX_FRAGMENT_TRIPLES."""
    seen, stack, lines, names = set(), [focus], set(), {}

    def name(term) -> str:  # blank nodes by their canonical name, as in the result's fields
        if not isinstance(term, BNode):
            return term.n3()
        if term not in names:
            names[term] = canonical_blank_label(graph, term)
        return names[term]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        for p, o in graph.predicate_objects(node):
            lines.add(f"{name(node)} {p.n3()} {name(o)} .")
            if isinstance(o, BNode):
                stack.append(o)
    ordered = sorted(lines)
    if len(ordered) <= MAX_FRAGMENT_TRIPLES:
        return ordered
    # The bound is explicit — an N-Triples comment line says how many triples are not shown.
    return ordered[:MAX_FRAGMENT_TRIPLES] + [f"# ... {len(ordered) - MAX_FRAGMENT_TRIPLES} more triple(s) not shown"]


def _owned(graph: Graph, root: str, node) -> bool:
    """Whether ``node`` is part of the implementation rooted at ``root`` in ``graph``."""
    if isinstance(node, BNode):
        return (node, None, None) in graph or (None, None, node) in graph
    return isinstance(node, URIRef) and (str(node) == root or str(node).startswith(root + "-"))


def _repairable(graph: Graph, root: str, implementation: str, result: dict) -> bool:
    if not _owned(graph, root, result["_focus"]):
        return False
    if implementation == "CORE":
        return True
    return str(result["_focus"]) == f"{root}-sparql" and result["result_path"] == str(SH.select)


def profile_report(graph: Graph, root: str, profiles: Sequence[ShaclProfile], scope: str = "ARTIFACT",
                   results: Optional[List[dict]] = None, implementation: str = "SPARQL") -> dict:
    """The effective profiles on one implementation (``graph`` rooted at
    ``root``, written as ``implementation``): PASS, FAIL (repairable: another
    implementation of the same meaning can avoid every violation) or
    FAIL_NON_REPAIRABLE, with each violation's
    profile, focus node, shape, component and responsible fragment. Warnings
    and infos are kept, never failing. ``results``: already computed (a
    document's, attributed to this implementation)."""
    results = run_profiles(graph, profiles) if results is None else results
    violations = [r for r in results if r["severity"] == "Violation"]
    repairable = all(_repairable(graph, root, implementation, r) for r in violations)
    status = "PASS" if not violations else "FAIL" if repairable else "FAIL_NON_REPAIRABLE"
    shown = [public(r) for r in results]
    for item, result in zip(shown, results):
        if result["severity"] == "Violation" and result["_focus"] is not None:
            item["fragment"] = fragment(graph, result["_focus"])
    return {"scope": scope, "status": status, "profile_ids": [p.profile_id for p in profiles],
            "violations": [r for r in shown if r["severity"] == "Violation"],
            "warnings": [r for r in shown if r["severity"] != "Violation"]}


def attribute(document: Graph, roots: Dict[str, str], results: List[dict]) -> Tuple[Dict[str, List[dict]], List[dict]]:
    """Each violation of a document to the constraint that owns its focus node
    (its root or an IRI generated from it, or a blank node only that
    constraint's shapes reach), and the violations no constraint owns."""
    owners: Dict[str, List[dict]] = {}
    orphans = []
    generated = {cid: generated_iris(document, root) for cid, root in roots.items()}
    reach = {cid: _blank_reach(document, root) for cid, root in roots.items()}
    for result in results:
        if result["severity"] != "Violation":
            continue
        focus = result["_focus"]
        owner = [cid for cid in roots if (str(focus) in generated[cid] if isinstance(focus, URIRef)
                                          else focus in reach[cid])]
        if len(owner) == 1:
            owners.setdefault(owner[0], []).append(result)
        else:
            orphans.append(result)
    return owners, orphans


def _blank_reach(graph: Graph, root: str) -> set:
    found, stack = set(), [URIRef(root)]
    seen = set()
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        for o in graph.objects(node):
            if isinstance(o, BNode):
                found.add(o)
                stack.append(o)
            elif isinstance(o, URIRef) and str(o).startswith(root + "-"):
                stack.append(o)
    return found


def with_profile_report(validation: dict, report: dict) -> dict:
    """The validation record of an approved implementation, with its profile
    verdict added as SHACL_PROFILE checks: a violation makes it INVALID (the
    verdict on the same artifact, now complete); the other layers' checks stay.
    An INVALID record carries no assurance (the earlier
    assurance described the artifact before the profile verdict)."""
    checks, issues = list(validation["checks"]), list(validation["issues"])
    profiles = ", ".join(report["profile_ids"])
    if report["status"] == "PASS":
        checks.append({"layer": PROFILE_LAYER, "code": PROFILE_PASS, "status": "PASS",
                       "detail": f"{report['scope'].lower()} conforms to {profiles}"})
        return {**validation, "checks": checks, "profile_validation": report}
    code = PROFILE_VIOLATION if report["status"] == "FAIL" else PROFILE_TERMINAL
    detail = bounded_join((f"{v['profile_id']}: {v['focus_node']} {v['component'] or ''} {v['message'] or ''}".strip()
                           for v in report["violations"]), 5, "; ")
    checks.append({"layer": PROFILE_LAYER, "code": code, "status": "FAIL", "detail": detail})
    issues.append({"layer": PROFILE_LAYER, "code": code, "severity": "ERROR", "category": "SYNTHESIS_ERROR",
                   "expression_path": None, "shape_iri": None, "detail": detail})
    return {**validation, "status": "INVALID", "assurance": None, "checks": checks, "issues": issues,
            "profile_validation": report}


def profile_checked(validation: Optional[dict]) -> bool:
    """Whether a validation record already holds a profile verdict (a revalidation starts a new record)."""
    return any(c["layer"] == PROFILE_LAYER for c in (validation or {}).get("checks") or [])


def profile_failure(validation: Optional[dict]) -> Optional[str]:
    """PROFILE_VIOLATION / PROFILE_TERMINAL when the record fails a profile, else None."""
    for check in (validation or {}).get("checks") or []:
        if check["layer"] == PROFILE_LAYER and check["status"] == "FAIL":
            return check["code"]
    return None
