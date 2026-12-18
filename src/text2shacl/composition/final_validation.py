"""Is the serialized document the integrated one, and is it whole?

Pure and deterministic, no model, no files. Its input is what would be
emitted — the Serializer's actual Turtle bytes — checked against the
IntegrationResult that produced them; the integrator's graph is only ever the
reference the reparsed bytes are compared with. Seven layers:

    SERIALIZATION_INTEGRITY  the bytes are the hashed ones: UTF-8, no BOM, LF
    RDF_ROUNDTRIP            they parse, into the integrated graph, with the declared prefixes
    DOCUMENT_DIGEST          the reparsed graph's semantic digest is the integration's
    GLOBAL_SHACL_META        SHACL-SHACL on the whole document
    GLOBAL_SPARQL            every sh:select belongs to one included root and passes the shared inspection
    SHAPE_OWNERSHIP          each generated IRI has one owner; no orphan shape, no cross-constraint reference
    ROOT_TARGET_CONSISTENCY  the approved roots, only them, each with its one target

Not repeated (v1): the per-artifact approval checks (each artifact entered approved, and
integration renames nothing but blank nodes) and any global semantic analysis
(contradictions, redundancy, satisfiability). An INVALID document is a result,
never an operational error. Only a complete document reaches it: an
incomplete integration is never serialized.
"""

from __future__ import annotations

import codecs
import hashlib
import re
from typing import Dict, List, Optional, Set

from pyshacl.entrypoints import meta_validate
from pyshacl.errors import ReportableRuntimeError
from rdflib import RDF, SH, XSD, BNode, Graph, Literal, URIRef
from rdflib.compare import graph_diff, isomorphic, to_isomorphic

from text2shacl.generation.artifact_lineage import graph_digest
from text2shacl.composition.serialization import SERIALIZABLE
from text2shacl.shacl.target_specs import (
    TARGET_DECLARATIONS,
    declared_targets,
    target_predicate_name,
    target_triple,
)
from text2shacl.generation.sparql.inspection import (
    inspect_sparql_query,
    sparql_parse_error,
)
from text2shacl.workflows.state import (
    FinalDocumentCheck,
    FinalDocumentIssue,
    FinalDocumentValidationResult,
    IntegrationResult,
    SerializationResult,
)
from text2shacl.shacl.profiles import generated_iris

_SHA256 = re.compile(r"[0-9a-f]{64}")
_SHAPE_TYPES = (SH.NodeShape, SH.PropertyShape, SH.SPARQLConstraint)
# Predicates only a shape (or a SHACL-SPARQL constraint) has.
_SHAPE_PREDICATES = (*TARGET_DECLARATIONS, SH.path, SH.property, SH.sparql, SH.select)


class FinalValidationFailure(Exception):
    def __init__(self, error_type: str, message: str):
        super().__init__(message)
        self.type = error_type


class _Report:
    def __init__(self):
        self.checks: List[FinalDocumentCheck] = []
        self.issues: List[FinalDocumentIssue] = []

    def expect(self, layer: str, code: str, problems, passed: str):
        """One check: PASS, or FAIL with one issue per problem
        (``detail`` or ``(detail, constraint_id, shape_iri)``)."""
        problems = [p if isinstance(p, tuple) else (p, None, None) for p in problems]
        for detail, cid, shape in problems:
            self.issues.append({"layer": layer, "code": code, "severity": "ERROR", "constraint_id": cid,
                                "shape_iri": shape, "detail": detail})
        detail = passed if not problems else problems[0][0] + (f" (and {len(problems) - 1} more)"
                                                              if len(problems) > 1 else "")
        self.checks.append({"layer": layer, "code": code, "status": "FAIL" if problems else "PASS",
                            "detail": detail})

    def skip(self, layer: str, code: str, why: str):
        self.checks.append({"layer": layer, "code": code, "status": "NOT_APPLICABLE", "detail": why})

    def status(self) -> str:
        statuses = {c["status"] for c in self.checks}
        return "INVALID" if "FAIL" in statuses else "VALID_WITH_WARNINGS" if "WARNING" in statuses else "VALID"


def _consistent_inputs(serialization: SerializationResult, integration: IntegrationResult):
    """The serialization belongs to this integration, whose report agrees with itself."""
    status = integration["status"]
    for field, mine, theirs in (("integration_status", serialization["integration_status"], status),
                                ("graph_digest", serialization["graph_digest"], integration["graph_digest"]),
                                ("document_complete", serialization["document_complete"],
                                 integration["document_complete"])):
        if mine != theirs:
            raise FinalValidationFailure("inconsistent_state", f"the serialization's {field} {mine!r} is not "
                                                               f"the integration's {theirs!r}")
    if (serialization["status"] == "SERIALIZED") != (status in SERIALIZABLE):
        raise FinalValidationFailure("inconsistent_state", f"a {serialization['status']} serialization of a "
                                                           f"{status} integration")
    report = integration["report"]
    included = [e["constraint_id"] for e in report["entries"] if e["included"]]
    if not (set(report["shape_iris"]) == set(report["targets"]) == set(included)
            and len(included) == report["integrated_constraints"]):
        raise FinalValidationFailure("inconsistent_state", "the report's shape and target maps are not its "
                                                           "included constraints")


def _integrity(report: _Report, serialization: SerializationResult) -> Optional[bytes]:
    layer, data, declared = "SERIALIZATION_INTEGRITY", serialization["turtle_bytes"], serialization["byte_sha256"]
    if not isinstance(data, bytes):
        report.expect(layer, "turtle_bytes", [f"the document is a {type(data).__name__}, not bytes"], "")
        return None
    report.expect(layer, "turtle_bytes", [], f"{len(data)} bytes")
    actual = hashlib.sha256(data).hexdigest()
    report.expect(layer, "serialized_bytes_hash_mismatch",
                  [] if isinstance(declared, str) and _SHA256.fullmatch(declared) and declared == actual
                  else [f"byte_sha256 {declared!r} is not the SHA-256 of the bytes ({actual})"],
                  "byte_sha256 is the SHA-256 of the bytes")
    try:
        data.decode("utf-8")
        undecodable = []
    except UnicodeDecodeError as exc:
        undecodable = [f"not UTF-8: {exc}"]
    report.expect(layer, "utf8", undecodable, "UTF-8")
    report.expect(layer, "no_bom", ["the bytes start with a UTF-8 BOM"] if data.startswith(codecs.BOM_UTF8) else [],
                  "no byte order mark")
    report.expect(layer, "lf_line_endings", ["carriage returns in the bytes"] if b"\r" in data else [],
                  "LF line ends only")
    return data


def _roundtrip(report: _Report, data: bytes, serialization: SerializationResult,
               integration: IntegrationResult) -> Optional[Graph]:
    layer = "RDF_ROUNDTRIP"
    parsed = Graph(bind_namespaces="none")
    try:
        parsed.parse(data=data, format="turtle")
    except Exception as exc:
        report.expect(layer, "turtle_parse_error", [f"the bytes are not Turtle: {type(exc).__name__}: {exc}"], "")
        return None
    report.expect(layer, "turtle_parse_error", [], f"{len(parsed)} triples parsed from the bytes")
    problems = []
    if not isomorphic(parsed, integration["graph"]):
        _, extra, missing = graph_diff(to_isomorphic(parsed), to_isomorphic(integration["graph"]))
        sample = sorted(f"{s.n3()} {p.n3()} {o.n3()}" for s, p, o in extra)[:1] or \
            sorted(f"{s.n3()} {p.n3()} {o.n3()}" for s, p, o in missing)[:1]
        problems.append(f"{len(extra)} triples only in the bytes, {len(missing)} only in the integrated graph "
                        f"(e.g. {sample[0] if sample else '-'})")
    report.expect(layer, "serialization_roundtrip_failed", problems,
                  "the reparsed bytes are isomorphic to the integrated graph")
    declared = {str(p): str(n) for p, n in sorted(parsed.namespaces())}
    report.expect(layer, "prefix_map", [] if declared == serialization["prefix_map"] else
                  [f"the bytes declare {declared}, the serialization reports {serialization['prefix_map']}"],
                  "the declared prefixes are the reported prefix map")
    return parsed


def _meta(report: _Report, parsed: Graph):
    """pySHACL reads a copy: it adds triples to the graphs it is given. A
    shapes graph it cannot load is an invalid document; any other exception
    is the validator's own failure and propagates."""
    copy = Graph()
    copy += parsed
    try:
        conforms, results, _ = meta_validate(copy)
        problems = [] if conforms else [
            (f"{results.value(r, SH.focusNode)} {results.value(r, SH.resultPath)}: "
             f"{results.value(r, SH.resultMessage)}", None, str(results.value(r, SH.focusNode)))
            for r in sorted(results.subjects(RDF.type, SH.ValidationResult), key=str)]
    except ReportableRuntimeError as exc:
        problems = [f"pySHACL cannot load the shapes graph: {type(exc).__name__}: {exc}"]
    report.expect("GLOBAL_SHACL_META", "meta_shacl", problems, "the document conforms to SHACL-SHACL")


def _owners(iri: str, owned: Dict[str, Set[str]]) -> List[str]:
    return [cid for cid, iris in owned.items() if iri in iris]


def _sparql(report: _Report, parsed: Graph, roots: Dict[str, str], owned: Dict[str, Set[str]], implementations):
    layer = "GLOBAL_SPARQL"
    attached = {}  # SPARQL constraint node -> the included constraint whose root holds it
    for cid, root in roots.items():
        for node in parsed.objects(URIRef(root), SH.sparql):
            attached[node] = cid
    orphans, forms, select_form, forbidden, prefixed, parse_errors = [], [], [], [], [], []
    for node, query in sorted(parsed.subject_objects(SH.select), key=lambda p: (str(p[0]), str(p[1]))):
        cid = attached.get(node)
        if cid is None or (node, RDF.type, SH.SPARQLConstraint) not in parsed or _owners(str(node), owned) != [cid]:
            orphans.append((f"sh:select on {node}, which is not the SPARQL constraint of one included root",
                            cid, str(node)))
        if not isinstance(query, Literal) or query.datatype not in (None, XSD.string) or query.language:
            forms.append((f"{node}: sh:select is not a plain string", cid, str(node)))
            continue
        inspection = inspect_sparql_query(str(query))
        if not inspection["selects_this"]:
            select_form.append((f"{node}: not a SELECT projecting $this", cid, str(node)))
        if inspection["forbidden"]:
            forbidden.append((f"{node}: forbidden forms {', '.join(inspection['forbidden'])}", cid, str(node)))
        if inspection["prefixed_names"]:
            prefixed.append((f"{node}: a prefixed name instead of a full IRI", cid, str(node)))
        error = sparql_parse_error(str(query))
        if error:
            parse_errors.append((f"{node}: {error}", cid, str(node)))
    report.expect(layer, "sparql_select_orphan", orphans, "every sh:select is the query of one included root")
    report.expect(layer, "sparql_select_literal", forms, "every sh:select is a plain string")
    report.expect(layer, "sparql_select_form", select_form, "every query is a SELECT projecting $this")
    report.expect(layer, "sparql_forbidden_form", forbidden, "no forbidden form")
    report.expect(layer, "sparql_prefixed_name", prefixed, "full IRIs only")
    report.expect(layer, "sparql_parse_error", parse_errors, "rdflib parses and prepares every query")
    report.expect(layer, "sparql_constraint_orphan",
                  [(f"{node} is a sh:SPARQLConstraint no included root holds", None, str(node))
                   for node in sorted(parsed.subjects(RDF.type, SH.SPARQLConstraint), key=str)
                   if node not in attached], "every sh:SPARQLConstraint hangs from an included root")
    counts = []
    for cid, root in roots.items():
        nodes = list(parsed.objects(URIRef(root), SH.sparql))
        if implementations[cid] == "SPARQL":
            expected = URIRef(f"{root}-sparql")
            if nodes != [expected] or len(list(parsed.objects(expected, SH.select))) != 1:
                counts.append((f"{cid}: a SPARQL root needs exactly one sh:sparql <{expected}> with one sh:select, "
                               f"found {len(nodes)} constraint(s)", cid, root))
        elif nodes or any((URIRef(iri), RDF.type, SH.SPARQLConstraint) in parsed for iri in owned[cid]):
            counts.append((f"{cid}: a CORE artifact holding a SHACL-SPARQL constraint", cid, root))
    report.expect(layer, "sparql_count_mismatch", counts,
                  "CORE roots hold no SPARQL constraint; SPARQL roots exactly one, with one query")


def _ownership(report: _Report, parsed: Graph, roots: Dict[str, str], owned: Dict[str, Set[str]]):
    layer = "SHAPE_OWNERSHIP"
    shared = sorted({iri for cid in owned for iri in owned[cid] if len(_owners(iri, owned)) > 1})
    report.expect(layer, "multiple_owners",
                  [(f"{iri} is generated by {', '.join(_owners(iri, owned))}", None, iri) for iri in shared],
                  "every generated IRI has one owner")
    shapes = {s for t in _SHAPE_TYPES for s in parsed.subjects(RDF.type, t)} | {
        s for p in _SHAPE_PREDICATES for s in parsed.subjects(p, None)}
    orphans = sorted(str(s) for s in shapes if isinstance(s, URIRef) and not _owners(str(s), owned))
    report.expect(layer, "orphan_shape", [(f"{iri} is a shape no included constraint generated", None, iri)
                                          for iri in orphans], "every named shape belongs to an included constraint")
    crossings, reached = [], {}
    for cid, root in roots.items():
        seen, todo = {URIRef(root)}, [URIRef(root)]
        while todo:
            subject = todo.pop()
            for _, value in sorted(parsed.predicate_objects(subject)):
                if isinstance(value, URIRef):
                    others = [o for o in _owners(str(value), owned) if o != cid]
                    if others:
                        crossings.append((f"{cid} ({subject}) references {value}, generated by {others[0]}",
                                          cid, str(subject)))
                    elif str(value) in owned[cid] and value not in seen:
                        seen.add(value)
                        todo.append(value)
                elif isinstance(value, BNode) and value not in seen:
                    seen.add(value)
                    todo.append(value)
                    reached.setdefault(value, []).append(cid)
    crossings += [(f"a blank node reachable from {', '.join(sorted(set(cids)))}", sorted(set(cids))[0], None)
                  for _, cids in sorted(reached.items()) if len(set(cids)) > 1]
    report.expect(layer, "cross_constraint_shape_reference", crossings,
                  "no constraint reaches another constraint's shapes or blank nodes")


def _roots(report: _Report, parsed: Graph, integration: IntegrationResult):
    layer, ir = "ROOT_TARGET_CONSISTENCY", integration["report"]
    roots, targets = ir["shape_iris"], ir["targets"]
    report.expect(layer, "missing_root", [(f"{cid}'s root {root} is not a sh:NodeShape of the document", cid, root)
                                          for cid, root in roots.items()
                                          if (URIRef(root), RDF.type, SH.NodeShape) not in parsed],
                  f"{len(roots)} approved roots, each a sh:NodeShape")
    report.expect(layer, "non_included_root",
                  [(f"{e['constraint_id']} ({e['status']}) has its root {e['root_shape_iri']} in the document",
                    e["constraint_id"], e["root_shape_iri"]) for e in ir["entries"]
                   if not e["included"] and e["root_shape_iri"]
                   and (URIRef(e["root_shape_iri"]), None, None) in parsed],
                  "no root of a constraint left out")
    report.expect(layer, "root_count", [] if len(set(roots.values())) == ir["integrated_constraints"] == len(roots)
                  else [f"{len(set(roots.values()))} distinct roots for {ir['integrated_constraints']} integrated "
                        f"constraints"], f"{ir['integrated_constraints']} distinct roots")
    expected = {URIRef(r) for r in roots.values()}
    targeted = sorted({s for p in TARGET_DECLARATIONS for s in parsed.subjects(p, None)} - expected, key=str)
    report.expect(layer, "unexpected_root", [(f"{s} declares a target but is no approved root", None, str(s))
                                             for s in targeted], "only approved roots declare targets")
    mismatches = []
    for cid, root in roots.items():
        declared = declared_targets(parsed, URIRef(root))
        if declared != [target_triple(URIRef(root), targets[cid])[1:]]:
            found = ", ".join(f"{p.n3()} {o.n3()}" for p, o in declared) or "nothing"
            mismatches.append((f"{cid}: the root targets {found}; the report says "
                               f"{target_predicate_name(targets[cid]['kind'])} <{targets[cid]['iri']}>", cid, root))
    report.expect(layer, "target_mismatch", mismatches, "each root has exactly its reported target")


def validate_document(serialization: SerializationResult,
                      integration: IntegrationResult) -> FinalDocumentValidationResult:
    """The verdict on the serialized bytes. Raises FinalValidationFailure."""
    _consistent_inputs(serialization, integration)
    result = {"graph_digest": integration["graph_digest"], "byte_sha256": serialization["byte_sha256"],
              "document_complete": integration["document_complete"], "integration_status": integration["status"]}
    if serialization["status"] == "NOT_APPLICABLE":
        return {"status": "NOT_APPLICABLE", "checks": [], "issues": [], "reason": serialization["reason"], **result}
    report = _Report()
    data = _integrity(report, serialization)
    parsed = _roundtrip(report, data, serialization, integration) if data is not None else None
    if parsed is None:
        for layer in ("DOCUMENT_DIGEST", "GLOBAL_SHACL_META", "GLOBAL_SPARQL", "SHAPE_OWNERSHIP",
                      "ROOT_TARGET_CONSISTENCY"):
            report.skip(layer, "unreadable_document", "no graph to check: the bytes do not parse")
        return {"status": "INVALID", "checks": report.checks, "issues": report.issues, "reason": None, **result}
    digest = graph_digest(parsed)
    report.expect("DOCUMENT_DIGEST", "graph_digest_mismatch", [] if digest == integration["graph_digest"] else
                  [f"the reparsed graph's digest {digest} is not the integration's {integration['graph_digest']}"],
                  "the reparsed graph has the integration's semantic digest")
    _meta(report, parsed)
    roots = integration["report"]["shape_iris"]
    owned = {cid: generated_iris(parsed, root) for cid, root in roots.items()}
    implementations = {e["constraint_id"]: e["implementation"] for e in integration["report"]["entries"]}
    _sparql(report, parsed, roots, owned, implementations)
    _ownership(report, parsed, roots, owned)
    _roots(report, parsed, integration)
    return {"status": report.status(), "checks": report.checks, "issues": report.issues, "reason": None, **result}


def can_emit(integration: Optional[IntegrationResult], serialization: Optional[SerializationResult],
             validation: Optional[FinalDocumentValidationResult], *, system_error=None,
             execution_failures=(), assumptions=()) -> bool:
    """Whether the document may be emitted. All of: no system error and no
    constraint stopped by the orchestrator (``execution_failures``); a
    COMPLETE integration whose report covers every AtomicConstraint (no
    missing id, one root shape per expected id); the document serialized; and
    the final validation VALID (warnings allowed). Hence ``valid=True`` implies
    ``document_complete`` and full coverage; a run whose constraints are all NO_CONSTRAINT is complete with an
    empty document."""
    if system_error or execution_failures or assumptions or integration is None:
        return False
    report = integration.get("report") or {}
    expected = report.get("expected_constraint_ids") or []
    # Nothing expected is covered only when every constraint is NO_CONSTRAINT (an intentionally empty document).
    covered = (integration["status"] == "COMPLETE" and integration["document_complete"]
               and (bool(expected) or bool(report.get("no_constraint_ids")))
               and not report.get("missing_constraint_ids") and report.get("approved_constraint_ids") == expected
               and set(report.get("shape_iris") or {}) == set(expected))
    return (covered and serialization is not None and serialization["status"] == "SERIALIZED"
            and validation is not None and validation["status"] in ("VALID", "VALID_WITH_WARNINGS"))


def document_provenance(integration: IntegrationResult, serialization: Optional[SerializationResult],
                        validation: Optional[FinalDocumentValidationResult], *, system_error=None,
                        execution_failures=()) -> dict:
    """What a sidecar would hold, as plain JSON, outside the SHACL document
    (annotation triples would change the graph and its digest)."""
    report = integration["report"]
    return {
        "document_graph_digest": integration["graph_digest"],
        "serialized_byte_sha256": (serialization or {}).get("byte_sha256"),
        "rdflib_version": (serialization or {}).get("rdflib_version"),
        "prefix_map": dict((serialization or {}).get("prefix_map") or {}),
        "integration_status": integration["status"],
        "document_complete": integration["document_complete"],
        "final_validation_status": (validation or {}).get("status"),
        "can_emit": can_emit(integration, serialization, validation, system_error=system_error,
                             execution_failures=execution_failures),
        "coverage": dict(report["coverage"]),
        "constraints": {e["constraint_id"]: {
            "status": e["status"], "included": e["included"], "reason_code": e["reason_code"],
            "root_shape_iri": e["root_shape_iri"] if e["included"] else None,
            "target": e["target"] if e["included"] else None,
            "generation_mode": e["generation_mode"], "implementation": e["implementation"],
            "corrected": e["corrected"], "original_query_sha256": e["lineage"]["original_query_sha256"],
            "corrected_query_sha256": e["lineage"]["corrected_query_sha256"],
            "correction_count": e["lineage"]["correction_count"],
            # Why this artifact was selected and which artifact it is (absent in older reports).
            "selection_reason": e.get("selection_reason"), "artifact_digest": e.get("artifact_digest")}
            for e in report["entries"]},
    }
