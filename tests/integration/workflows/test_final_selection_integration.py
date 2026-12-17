"""Final per-constraint artifact selection and lossless, monotonic integration assembly.

Groups (each a function; ``integration_mutations`` re-runs them with one selection or assembly defect patched in):

    S  selection: one selected artifact per constraint, approval beats chronology, lineage-only supersession,
       explicit inconsistencies (missing body, wrong constraint, duplicates), never a draft over an approved artifact
    B  sibling isolation: success + GAP / NO_CONSTRAINT / operational failure / draft fallback / corrected Direct
    G  graph collisions: roots, blank nodes, RDF lists, paths, nested shapes, literals, SPARQL text, prefixes
    D  assembled behaviour (pySHACL): mixed document, conjunction, CLOSED, targets, unselected candidates absent
    F  post-integration fidelity: structured I <-> project(G, C) (evaluator), Direct graph preservation
    P  provenance: selection reason, artifact identity, lineage, generation mode, assembly manifest, report survival
    O  ordering, determinism, idempotence, non-mutation, serialization round trip, PYTHONHASHSEED
    A  architecture: integration reads finalized state only (no evaluation, no upstream agent), errors never reroute

No model is called. Tests may use the evaluator; production never does (group A).

    python tests/integration/workflows/test_final_selection_integration.py [--no-mutations]
"""

from __future__ import annotations
from tests.support.paths import ROOT as TEST_ROOT

import ast
import json
import os
import random
import subprocess
import sys
import traceback
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = str(TEST_ROOT)

from pyshacl import validate  # noqa: E402
from rdflib import RDF, RDFS, BNode, Graph, Literal, URIRef  # noqa: E402
from rdflib.compare import isomorphic  # noqa: E402
from rdflib.namespace import SH  # noqa: E402

import tests.support.integration_corpus as corpus  # noqa: E402
import tests.unit.semantic_ir.test_semantic_ir_representability as ir  # noqa: E402
from text2shacl.shacl.constraint_registry import default_constraint_registry  # noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.composition import integrator as integrator_module# noqa: E402
from text2shacl.composition.integrator import IntegratorAgent, standardize_apart  # noqa: E402
from text2shacl.composition import review_records as review_module# noqa: E402
from text2shacl.generation.artifact_lineage import graph_digest, query_sha256  # noqa: E402
from text2shacl.composition.final_validation import (  # noqa: E402
    document_provenance,
    validate_document,
)
from text2shacl.composition.serialization import serialize_document  # noqa: E402
from text2shacl.generation.sparql.compiler import artifact_query  # noqa: E402

from evaluation.metrics.semantic_fidelity import fidelity, graphs, semantics, witnesses  # noqa: E402

CHECKS: list = []
FAILED: list = []
QUIET = [False]
EX, NS, BOOK = corpus.EX, corpus.NS, corpus.BOOK
Case = corpus.Case


def check(name, condition):
    CHECKS.append(bool(condition))
    if not condition:
        FAILED.append(name)
    if not QUIET[0]:
        print(f"{'ok  ' if condition else 'FAIL'} {name}")


def guarded(name, probe):
    """A check whose probe may crash: a crash fails it (with its reason), never the suite."""
    try:
        condition = probe()
    except Exception as exc:  # noqa: BLE001
        condition = False
        name = f"{name} [crash: {type(exc).__name__}: {str(exc)[:160]}]"
        if os.environ.get("STEP22_TRACE"):
            traceback.print_exc()
    check(name, condition)


# -- the stages under test, exactly as the run calls them -------------------------------------------------------------

def integrated(state):
    """The integrate node: the IntegratorAgent's update, and the run-level stop it becomes when it fails."""
    update = IntegratorAgent()(state)
    full = {**state, **update}
    error = update.get("integration_error")
    if error:
        full["system_error"] = {"node": "integrate", "agent": "integrator", "type": error["type"],
                                "message": error["message"], "constraint_id": error.get("constraint_id")}
    return full


def assembled(state):
    """(state after integration, contributions after compose, the delivered graph) — what ``_review`` composes."""
    full = integrated(state)
    items = review_module.contributions(full)
    graph = review_module.compose(items)
    return full, items, graph


def item_of(items, cid):
    return next(i for i in items if i["constraint_id"] == cid)


def entry_of(full, cid):
    return next(e for e in full["integration_result"]["report"]["entries"] if e["constraint_id"] == cid)


def undrafted(full):
    return [cid for cid, _ in system_module._undrafted(full)]


def codes(item):
    return {(r["stage"], r["code"]) for r in item.get("review_reasons") or ()}


def selection(item):
    return item.get("selection") or {}


def excluded(item):
    return {(e.get("candidate"), e.get("reason")) for e in selection(item).get("excluded") or ()}


def project(graph, root):
    """project(G, C): the shapes reachable from C's root only (the closure: never a sibling, never a value)."""
    return graphs.isolate(graph, [URIRef(root)])


def conforms(shapes, data_ttl):
    data = Graph().parse(data=PREFIXES + data_ttl, format="turtle")
    ok, report, _ = validate(data, shacl_graph=shapes, advanced=True, allow_warnings=True)
    return ok, report


def violating_roots(shapes, data_ttl, roots):
    """The constraint roots a witness violates: each result's sh:sourceShape mapped to the root it was generated from
    (the root itself or an IRI ``<root>-…``), so a violation is attributed to exactly one constraint."""
    _, report = conforms(shapes, data_ttl)
    # A blank-node shape belongs to the root whose closure holds it (each artifact's blank nodes are its own).
    closure = {node: cid for cid, root in roots.items() for node in project(shapes, root).subjects()}
    found = set()
    for result in report.subjects(RDF.type, SH.ValidationResult):
        source = report.value(result, SH.sourceShape)
        owners = [cid for cid, root in roots.items() if str(source) == root or str(source).startswith(root + "-")]
        if not owners and source in closure:
            owners = [closure[source]]
        found |= set(owners) if owners else {"UNATTRIBUTED"}
    return found


PREFIXES = """@prefix ex: <http://example.org/lib#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
"""


XSD_INTEGER = URIRef("http://www.w3.org/2001/XMLSchema#integer")
XSD_DECIMAL = URIRef("http://www.w3.org/2001/XMLSchema#decimal")


def _replace_literal(graph, old, new):
    for s_, p_, o_ in list(graph.triples((None, None, None))):
        if isinstance(o_, Literal) and (str(o_), o_.datatype, o_.language) == (str(old), old.datatype, old.language):
            graph.remove((s_, p_, o_))
            graph.add((s_, p_, new))


# == S: selection ======================================================================================================

def group_s():
    # S1 a single approved artifact is the selection, with its reason
    case = Case()
    core = case.structured("C1", ir.card(1))
    full, items, graph = assembled(case.state)
    item = item_of(items, "C1")
    check("S1 a single approved COMPILED_CORE artifact is selected in force, READY",
          item["included"] and item["status"] == "READY" and item["artifact"] is core)
    guarded("S1 ... its selection reason is approved_compiled_core, from the normal path",
            lambda: selection(item).get("reason") == "approved_compiled_core"
            and selection(item).get("source") == "NORMAL_PATH")
    guarded("S1 ... and the Integrator's entry says the same", lambda: entry_of(full, "C1").get("selection_reason")
            == "approved_compiled_core")

    # S2 approved + later HITL draft: the approved artifact wins; the draft has no effect at all
    case = Case()
    case.structured("C1", ir.card(1))
    case.draft("C1", corpus.missing_query("title"))
    full, items, graph = assembled(case.state)
    item = item_of(items, "C1")
    check("S2 approved Core + a later HITL draft: the approved Core artifact is selected, the draft is not",
          item["included"] and item["generation_mode"] == "COMPILED_CORE"
          and item["selected_version"]["version"] == "IN_FORCE")
    guarded("S2 ... the draft is a recorded excluded candidate: approved_artifact_in_force",
            lambda: ("HITL_DRAFT", "approved_artifact_in_force") in excluded(item))
    check("S2 ... completion never drafts over it", undrafted(full) == [])
    roots = {"C1": item["root_shape_iri"]}
    check("S2 ... the draft's own constraint is absent semantically (a Book with an author and no title conforms)",
          conforms(graph, "ex:b a ex:Book ; ex:author ex:p .")[0])
    check("S2 ... the selected constraint is present semantically (a Book with no author violates it)",
          violating_roots(graph, "ex:b a ex:Book .", roots) == {"C1"})

    # S3 the historical shape (chemrof-73/C12): an approved vacuous Core artifact (sh:minCount 0) with a draft present
    case = Case()
    vacuous = case.structured("C1", ir.card(0))
    case.draft("C1", corpus.missing_query("smiles"))
    full, items, graph = assembled(case.state)
    item = item_of(items, "C1")
    check("S3 precondition — the vacuous COMPILED_CORE artifact is approved by its route (COMPILED_FROM_IR)",
          entry_of(full, "C1")["approved"])
    check("S3 approved vacuous Core + a later draft: the approved artifact stays the selection (approval beats any "
          "later heuristic), never the draft", item["included"] and item["artifact"] is vacuous
          and item["generation_mode"] == "COMPILED_CORE")
    check("S3 ... no 'approved_artifact_invalidated' set-aside, no HITL reason",
          ("COMPLETION", "approved_artifact_invalidated") not in codes(item)
          and ("HITL_DRAFT_FALLBACK", "hitl_draft") not in codes(item))
    check("S3 ... completion never drafts over it", undrafted({**full, "hitl_drafts": []}) == [])

    # S4 approved Direct + later draft
    case = Case()
    direct = case.direct("C1", corpus.violation_query("pages", 1))
    case.draft("C1", corpus.missing_query("title"))
    full, items, graph = assembled(case.state)
    item = item_of(items, "C1")
    check("S4 approved Direct + a later draft: the Direct artifact is selected", item["included"]
          and item["artifact"] is direct and item["generation_mode"] == corpus.DIRECT)
    guarded("S4 ... reason approved_direct", lambda: selection(item).get("reason") == "approved_direct")
    check("S4 ... no draft requested", undrafted(full) == [])

    # S5 accepted artifact + a failed correction attempt: the accepted artifact remains
    case = Case()
    direct = case.direct("C1", corpus.violation_query("pages", 1))
    case.failed_correction("C1")
    full, items, graph = assembled(case.state)
    item = item_of(items, "C1")
    check("S5 accepted Direct + a FAILED correction (no artifact): the accepted artifact remains selected",
          item["included"] and item["artifact"] is direct)
    guarded("S5 ... the failed correction is a recorded excluded candidate",
            lambda: ("CORRECTION", "failed_correction") in excluded(item))

    # S6 rejected artifact + a failed correction: no selected artifact (nothing resurrected)
    case = Case()
    case.direct("C1", corpus.violation_query("pages", 1), critique="REJECTED")
    case.failed_correction("C1")
    full, items, graph = assembled(case.state)
    item = item_of(items, "C1")
    check("S6 rejected Direct + a FAILED correction: no selected artifact, the rejected candidate never resurrected",
          not item["included"] and item["artifact"] is None and len(graph) == 0)
    guarded("S6 ... the rejected artifact is a recorded excluded candidate: unapproved",
            lambda: ("IN_FORCE", "unapproved") in excluded(item))
    check("S6 ... recovery may proceed (Direct is not a structured route)", undrafted(full) == ["C1"])

    # S7 rejected artifact + approved corrected successor: the successor supersedes it through lineage
    case = Case()
    original = case.direct("C1", corpus.violation_query("pages", 1), critique="REJECTED")
    corrected = case.correct("C1", corpus.violation_query("pages", 5))
    full, items, graph = assembled(case.state)
    item, entry = item_of(items, "C1"), entry_of(full, "C1")
    check("S7 rejected Direct + an approved corrected successor: the successor is selected",
          item["included"] and item["artifact"] is corrected and entry["corrected"]
          and entry["lineage"]["original_query_sha256"] == query_sha256(original)
          and entry["lineage"]["corrected_query_sha256"] == query_sha256(corrected))
    guarded("S7 ... reason approved_corrected_direct; the predecessor is excluded as superseded",
            lambda: selection(item).get("reason") == "approved_corrected_direct"
            and ("GENERATED", "superseded") in excluded(item))
    texts = {str(o) for o in graph.objects(None, SH.select)}
    check("S7 ... the delivered graph holds the corrected query, never the pre-correction one",
          texts == {artifact_query(corrected)})
    check("S7 ... the report points to the selected (corrected) artifact, never its predecessor",
          item["selected_version"]["query_sha256"] == query_sha256(corrected)
          and selection(item).get("lineage", {}).get("corrected_query_sha256") == query_sha256(corrected))

    # S8 rejected artifact + an unapproved successor: nothing selected
    case = Case()
    case.direct("C1", corpus.violation_query("pages", 1), critique="REJECTED")
    unapproved = case.correct("C1", corpus.violation_query("pages", 5), approved=False)
    full, items, graph = assembled(case.state)
    item = item_of(items, "C1")
    check("S8 rejected Direct + an UNAPPROVED corrected successor: no selected artifact, its query nowhere",
          not item["included"] and item["artifact"] is None
          and artifact_query(unapproved) not in {str(o) for o in graph.objects(None, SH.select)})

    # S9 unapproved artifact + an admitted draft: the draft, marked as such
    case = Case()
    case.direct("C1", corpus.violation_query("pages", 1), critique="REJECTED")
    draft = case.draft("C1", corpus.violation_query("pages", 2), outcome={"stage": "CRITIC", "reason_code":
                                                                          "semantic_mismatch", "detail": None})
    full, items, graph = assembled(case.state)
    item = item_of(items, "C1")
    check("S9 rejected Direct + an admitted HITL draft: the draft is selected, HITL_DRAFT_FALLBACK, REVIEW_REQUIRED",
          item["included"] and item["artifact"] is draft and item["generation_mode"] == corpus.HITL
          and item["status"] == "REVIEW_REQUIRED")
    guarded("S9 ... reason admitted_hitl_draft; the rejected artifact excluded as unapproved",
            lambda: selection(item).get("reason") == "admitted_hitl_draft"
            and ("IN_FORCE", "unapproved") in excluded(item))

    # S10 two unrelated approved artifacts for one constraint: an explicit inconsistency, never an arbitrary pick
    case = Case()
    case.structured("C1", ir.card(1))
    other = corpus.plan_of(ir.card(2), "C1")[0]
    from text2shacl.generation.core_generator import generate_core_artifact
    twin = generate_core_artifact(other, NS, "R2")
    case.state["core_artifacts"].append(twin)
    case.state["constraint_validations"].append(corpus.validation("C1", twin))
    full = integrated(case.state)
    check("S10 two unrelated approved artifacts for C1: the Integrator refuses the state (duplicate_artifact)",
          (full.get("integration_error") or {}).get("type") == "duplicate_artifact")
    try:
        review_module.contributions(full)
        refused = False
    except integrator_module.IntegrationFailure as failure:
        refused = failure.type == "duplicate_artifact"
    check("S10 ... and the selection refuses it too, deterministically (no timestamp, no order)", refused)
    check("S10 ... an integration error never hands the constraint to a draft", undrafted(full) == [])

    # S10b duplicate validation records: never last-wins
    case = Case()
    core = case.structured("C1", ir.card(1))
    case.state["constraint_validations"].append(corpus.validation("C1", core, status="INVALID"))
    full = integrated(case.state)
    check("S10b two validation records for C1: the Integrator refuses the state",
          (full.get("integration_error") or {}).get("type") == "duplicate_validation" or
          (full.get("integration_error") or {}).get("type") == "duplicate_constraint_id")

    def refuses_duplicates():
        try:
            review_module.contributions({k: v for k, v in full.items() if k != "system_error"})
        except integrator_module.IntegrationFailure:
            return True
        return False
    guarded("S10b ... and so does the selection (no dictionary overwrite picks one)", refuses_duplicates)

    # S11 a missing selected artifact body: explicit failure, never skipped, never drafted over
    case = Case()
    core = case.structured("C1", ir.card(1))
    broken = case.copy()
    broken["core_artifacts"][0]["graph"] = None
    full = integrated(broken)
    check("S11 an approved artifact whose graph is missing: an explicit invalid_artifact_graph integration error",
          (full.get("integration_error") or {}).get("type") == "invalid_artifact_graph")

    def broken_contribution():
        items = review_module.contributions(full)
        review_module.compose(items)
        item = item_of(items, "C1")
        return not item["included"] and ("INTEGRATION", "invalid_artifact_graph") in codes(item)
    guarded("S11 ... the selection records the inconsistency instead of crashing or skipping it", broken_contribution)
    guarded("S11 ... and never drafts over it", lambda: undrafted(full) == [])
    rootless = case.copy()
    rootless["core_artifacts"][0]["graph"] = Graph()
    # the validation bound to that very (rootless) graph: approved, yet not a usable selection
    rootless["constraint_validations"][0]["artifact_digest"] = graph_digest(Graph())
    full = integrated(rootless)
    check("S11 an approved artifact whose graph lacks its root shape: invalid_artifact_graph",
          (full.get("integration_error") or {}).get("type") == "invalid_artifact_graph")

    # S12 a correction holding another constraint's artifact
    case = Case()
    case.direct("C1", corpus.violation_query("pages", 1), critique="REJECTED")
    case.direct("C2", corpus.violation_query("pages", 9))
    corrected = case.correct("C1", corpus.violation_query("pages", 5))
    foreign = corpus.build_sparql_artifact("C2", corpus.BOOK_TARGET, artifact_query(corrected), corpus.DIRECT, [], NS,
                                           "R9")
    case.state["constraint_corrections"][0]["artifact"] = foreign
    full = integrated(case.state)
    check("S12 a correction of C1 holding C2's artifact: artifact_constraint_mismatch",
          (full.get("integration_error") or {}).get("type") == "artifact_constraint_mismatch"
          and full["integration_error"]["constraint_id"] == "C1")
    guarded("S12 ... the selection never includes it as C1's", lambda: not item_of(
        review_module.contributions(full), "C1")["included"])

    # S13 a draft record of C1 holding C2's artifact
    case = Case()
    case.direct("C1", corpus.violation_query("pages", 1), critique="REJECTED")
    case.draft("C1", corpus.violation_query("pages", 2), constraint_id="C2")
    full, items, graph = assembled(case.state)
    item = item_of(items, "C1")
    check("S13 a draft record of C1 holding C2's artifact is never C1's selection", not item["included"])
    guarded("S13 ... recorded as artifact_constraint_mismatch",
            lambda: ("INTEGRATION", "artifact_constraint_mismatch") in codes(item))

    # S14 an integrated approval whose artifact disappeared from the state
    case = Case()
    case.direct("C1", corpus.violation_query("pages", 1))
    full = integrated(case.state)
    full["direct_sparql_synthesis_results"] = []
    items = review_module.contributions(full)
    review_module.compose(items)
    item = item_of(items, "C1")
    check("S14 the entry approved C1 but its artifact is gone: no contribution", not item["included"])
    guarded("S14 ... an explicit missing_selected_artifact, never 'no artifact' handed to a draft",
            lambda: ("INTEGRATION", "missing_selected_artifact") in codes(item) and undrafted(full) == [])

    # S15 two drafts for one constraint
    case = Case()
    case.direct("C1", corpus.violation_query("pages", 1), critique="REJECTED")
    case.draft("C1", corpus.violation_query("pages", 2))
    case.draft("C1", corpus.violation_query("pages", 3))
    full = integrated(case.state)

    def duplicate_drafts_refused():
        try:
            items = review_module.contributions(full)
        except integrator_module.IntegrationFailure as failure:
            return failure.type == "duplicate_draft"
        return not item_of(items, "C1")["included"]
    guarded("S15 two drafts for C1: refused, never the last one by list order", duplicate_drafts_refused)

    # S16 a compiled artifact is never corrected: a correction of one is an inconsistent lineage
    case = Case()
    core = case.structured("C1", corpus.ir.compare(">=", corpus.ir.literal("1"), at="pages"), preference="PREFER_SPARQL")
    corrected = corpus.build_sparql_artifact("C1", corpus.BOOK_TARGET, corpus.violation_query("pages", 2),
                                             core["generation_mode"], [], NS, corpus.REQUIREMENT)
    case.state["constraint_corrections"].append({"constraint_id": "C1", "status": "CORRECTED", "artifact": corrected,
                                                 "trace": {"lineage": [query_sha256(core), query_sha256(corrected)]}})
    case.state["constraint_validations"][0]["artifact_query_sha256"] = query_sha256(corrected)
    full = integrated(case.state)
    check("S16 a 'correction' of a COMPILED_SPARQL artifact: inconsistent_correction_lineage (compiled stay pristine)",
          core["generation_mode"] == "COMPILED_SPARQL"
          and (full.get("integration_error") or {}).get("type") == "inconsistent_correction_lineage")


# == B: sibling isolation ==============================================================================================

def _alone(artifact, cid):
    return standardize_apart(artifact, cid)


def group_b():
    # B1 two sibling successes
    case = Case()
    a1, a2 = case.structured("C1", ir.card(1)), case.structured("C2", ir.datatype("INTEGER"))
    full, items, graph = assembled(case.state)
    result = full["integration_result"]
    check("B1 two approved siblings: COMPLETE, both included, the union is exactly their two graphs",
          result["status"] == "COMPLETE" and all(i["included"] for i in items)
          and len(result["graph"]) == len(a1["graph"]) + len(a2["graph"])
          and isomorphic(result["graph"], _alone(a1, "C1") + _alone(a2, "C2")))

    for label, add in (("SEMANTIC_GAP", lambda c: c.gap("C2")),
                       ("operational failure", lambda c: c.operational_failure("C2")),
                       ("rejected Direct, no draft", lambda c: c.direct("C2", corpus.violation_query("pages", 1),
                                                                         critique="REJECTED"))):
        case = Case()
        a1 = case.structured("C1", ir.card(1))
        add(case)
        full, items, graph = assembled(case.state)
        first = item_of(items, "C1")
        check(f"B2 approved C1 + {label} C2: integration INCOMPLETE, C1 approved but not emitted by the Integrator",
              full["integration_result"]["status"] == "INCOMPLETE" and entry_of(full, "C1")["approved"])
        check(f"B2 ({label}) C1's approved contribution is unchanged in the delivered document (READY, isomorphic)",
              first["included"] and first["artifact"] is a1 and isomorphic(project(graph, a1["root_shape_iri"]), a1["graph"]))
        check(f"B2 ({label}) C2 contributes no shape: no placeholder, the delivered graph is exactly C1's",
              not item_of(items, "C2")["included"] and item_of(items, "C2")["artifact"] is None
              and len(graph) == len(a1["graph"]))
        check(f"B2 ({label}) C1 is never handed to a draft; only C2 may be (when its route allows)",
              "C1" not in undrafted(full))

    # B3 NO_CONSTRAINT sibling
    case = Case()
    a1 = case.structured("C1", ir.card(1))
    case.no_constraint("C2")
    full, items, graph = assembled(case.state)
    check("B3 approved C1 + NO_CONSTRAINT C2: COMPLETE, the graph holds C1 only, C2 is NO_CONSTRAINT (no placeholder)",
          full["integration_result"]["status"] == "COMPLETE" and len(full["integration_result"]["graph"]) == len(a1["graph"])
          and entry_of(full, "C2")["status"] == "NO_CONSTRAINT" and item_of(items, "C2")["status"] == "NO_CONSTRAINT"
          and not item_of(items, "C2")["included"] and undrafted(full) == [])

    # B4 every constraint NO_CONSTRAINT: COMPLETE and empty
    case = Case()
    case.no_constraint("C1")
    case.no_constraint("C2")
    full, items, graph = assembled(case.state)
    check("B4 every constraint NO_CONSTRAINT: COMPLETE with an empty graph, nothing fabricated",
          full["integration_result"]["status"] == "COMPLETE" and len(full["integration_result"]["graph"]) == 0
          and len(graph) == 0 and all(i["status"] == "NO_CONSTRAINT" for i in items))

    # B5 approved C1 + C2 HITL draft fallback
    case = Case()
    a1 = case.structured("C1", ir.card(1))
    case.direct("C2", corpus.violation_query("pages", 1), critique="REJECTED")
    d2 = case.draft("C2", corpus.violation_query("pages", 2))
    full, items, graph = assembled(case.state)
    check("B5 approved C1 + C2's admitted draft: C1 exactly its Core artifact, C2 exactly its draft",
          item_of(items, "C1")["artifact"] is a1 and item_of(items, "C2")["artifact"] is d2
          and isomorphic(project(graph, a1["root_shape_iri"]), a1["graph"])
          and isomorphic(project(graph, d2["root_shape_iri"]), d2["graph"]) and len(graph) == len(a1["graph"]) + len(d2["graph"]))

    # B6 pristine Core + corrected Direct
    case = Case()
    a1 = case.structured("C1", ir.card(1))
    case.direct("C2", corpus.violation_query("pages", 1), critique="REJECTED")
    c2 = case.correct("C2", corpus.violation_query("pages", 5))
    full, items, graph = assembled(case.state)
    e1, e2 = entry_of(full, "C1"), entry_of(full, "C2")
    check("B6 pristine Core + corrected Direct: COMPLETE, exactly C1's Core and C2's corrected artifact",
          full["integration_result"]["status"] == "COMPLETE"
          and isomorphic(full["integration_result"]["graph"], _alone(a1, "C1") + _alone(c2, "C2")))
    check("B6 ... provenance: C1 COMPILED_CORE pristine (not corrected), C2 SYNTHESIZED_FROM_REQUIREMENT corrected",
          (e1["generation_mode"], e1["corrected"], e2["generation_mode"], e2["corrected"])
          == ("COMPILED_CORE", False, corpus.DIRECT, True))


# == G: graph collisions ===============================================================================================

def _pair(first, second):
    """Two approved hand-made Core artifacts (validated as such)."""
    case = Case()
    for artifact in (first, second):
        cid = artifact["constraint_id"]
        case._constraint(cid, "t")
        case._grounding(cid, "GROUNDED")
        plan = corpus.plan_of(ir.card(1), cid)[0]
        case.state["constraint_plans"].append({"constraint_id": cid, "status": "PLANNED", "plan": plan,
                                               "skip_reason": None})
        case.state["core_artifacts"].append(artifact)
        case.state["constraint_validations"].append(corpus.validation(cid, artifact))
        case._selection(cid, plan["target"])
    return case


def _list(graph, head):
    return list(graph.items(head))


def group_g():
    # G1 root collision: two artifacts minting the same root IRI with different content
    first = corpus.labelled_in_shape("C1", [Literal("a")])
    second = corpus.labelled_in_shape("C2", [Literal("z")])
    second = corpus.hand_artifact("C2", Graph(), first["root_shape_iri"]) | {"graph": Graph()}
    for s, p, o in corpus.labelled_in_shape("C2", [Literal("z")])["graph"]:
        second["graph"].add((URIRef(first["root_shape_iri"]) if str(s).endswith("-C2") else s, p, o))
    case = _pair(first, second)
    full, items, graph = assembled(case.state)
    check("G1 two artifacts with the same root IRI: the Integrator refuses them (shape_iri_collision), never merges",
          (full.get("integration_error") or {}).get("type") == "shape_iri_collision")
    root = URIRef(first["root_shape_iri"])
    check("G1 ... the delivered document never holds one root with both artifacts' triples (the second is left out)",
          len(list(graph.objects(root, SH.property))) == 1 and not item_of(items, "C2")["included"]
          and ("INTEGRATION", "shape_iri_collision") in codes(item_of(items, "C2")))
    check("G1 ... and the collision never hands either constraint to a draft", undrafted(full) == [])

    # G2/G3 blank-node and RDF-list collisions: identical local labels in two artifacts
    for label, make, values in (("sh:in", corpus.labelled_in_shape, ([Literal("a"), Literal("b")], [Literal("c")])),):
        a1, a2 = make("C1", values[0]), make("C2", values[1])
        full, items, graph = assembled(_pair(a1, a2).state)
        doc = full["integration_result"]["graph"]
        lists = {}
        for cid, artifact in (("C1", a1), ("C2", a2)):
            prop = doc.value(URIRef(artifact["root_shape_iri"]), SH.property)
            lists[cid] = (prop, _list(doc, doc.value(prop, SH["in"])))
        check(f"G2 same blank-node labels in two artifacts ({label}): two distinct property shapes after integration",
              lists["C1"][0] != lists["C2"][0] and isinstance(lists["C1"][0], BNode))
        check(f"G2 ... each {label} list stays independent, ordered and terminated (a b) / (c)",
              lists["C1"][1] == values[0] and lists["C2"][1] == values[1])
        check("G2 ... the union is exactly the two graphs (nothing shared, nothing lost)",
              len(doc) == len(a1["graph"]) + len(a2["graph"])
              and all(isomorphic(project(doc, a["root_shape_iri"]), a["graph"]) for a in (a1, a2)))

    a1, a2 = corpus.labelled_or_shape("C1", ["author", "title"]), corpus.labelled_or_shape("C2", ["isbn"])
    full, items, graph = assembled(_pair(a1, a2).state)
    doc = full["integration_result"]["graph"]

    def members(artifact):
        head = doc.value(URIRef(artifact["root_shape_iri"]), SH["or"])
        return [str(doc.value(doc.value(m, SH.property), SH.path)) for m in doc.items(head)]
    check("G3 sh:or lists with identical labels: each keeps its own members, in order, no shared tail",
          members(a1) == [EX + "author", EX + "title"] and members(a2) == [EX + "isbn"])
    check("G3 ... each projection is isomorphic to its artifact",
          all(isomorphic(project(doc, a["root_shape_iri"]), a["graph"]) for a in (a1, a2)))
    roots = {"C1": a1["root_shape_iri"], "C2": a2["root_shape_iri"]}
    check("G3 ... behaviour: a Book with only an author satisfies C1's OR but not C2's",
          violating_roots(doc, "ex:b a ex:Book ; ex:author ex:p .", roots) == {"C2"})

    # G4 path blank nodes
    a1, a2 = corpus.labelled_path_shape("C1", "inverse"), corpus.labelled_path_shape("C2", "sequence")
    full, items, graph = assembled(_pair(a1, a2).state)
    doc = full["integration_result"]["graph"]
    p1 = doc.value(doc.value(URIRef(a1["root_shape_iri"]), SH.property), SH.path)
    p2 = doc.value(doc.value(URIRef(a2["root_shape_iri"]), SH.property), SH.path)
    check("G4 inverse and sequence path nodes with identical labels: never the same node after integration",
          p1 != p2 and doc.value(p1, SH.inversePath) == URIRef(EX + "author") and doc.value(p2, SH.inversePath) is None
          and _list(doc, p2) == [URIRef(EX + "copy"), URIRef(EX + "limit")])
    roots = {"C1": a1["root_shape_iri"], "C2": a2["root_shape_iri"]}
    check("G4 ... behaviour: a Book that is someone's author but has no copy.limit violates only C2",
          violating_roots(doc, "ex:b a ex:Book . ex:p ex:author ex:b .", roots) == {"C2"})

    # G5 nested shapes
    a1 = corpus.labelled_nested_shape("C1", EX + "Person")
    a2 = corpus.labelled_nested_shape("C2", EX + "Agent")
    full, items, graph = assembled(_pair(a1, a2).state)
    doc = full["integration_result"]["graph"]
    nested = [doc.value(doc.value(URIRef(a["root_shape_iri"]), SH.property), SH.node) for a in (a1, a2)]
    check("G5 nested sh:node shapes with identical labels stay inside their own artifact",
          nested[0] != nested[1] and doc.value(nested[0], SH["class"]) == URIRef(EX + "Person")
          and doc.value(nested[1], SH["class"]) == URIRef(EX + "Agent"))
    roots = {"C1": a1["root_shape_iri"], "C2": a2["root_shape_iri"]}
    check("G5 ... behaviour: an author that is only a Person violates C2 only",
          violating_roots(doc, "ex:b a ex:Book ; ex:author ex:p . ex:p a ex:Person .", roots) == {"C2"})

    # G6 literal preservation (typed, language-tagged, plain)
    a1, a2 = corpus.literal_shape("C1"), corpus.literal_shape("C2")
    full, items, graph = assembled(_pair(a1, a2).state)
    doc = full["integration_result"]["graph"]

    def literals(graph_, root):
        return sorted((str(o), str(o.datatype), o.language) for p in graph_.objects(URIRef(root), SH.property)
                      for o in graph_.objects(p, SH.hasValue))
    check("G6 literals keep their lexical form, datatype and language tag through integration",
          all(literals(doc, a["root_shape_iri"]) == literals(a["graph"], a["root_shape_iri"]) for a in (a1, a2))
          and any(lang == "fr" for _, _, lang in literals(doc, a1["root_shape_iri"])))

    # G7 SPARQL text and association
    case = Case()
    q1 = ("PREFIX ex: <http://example.org/other#>\nSELECT DISTINCT $this WHERE {\n  $this <" + EX + "pages> ?v .\n"
          '  FILTER(?v < "1"^^<http://www.w3.org/2001/XMLSchema#integer>) }')
    q2 = corpus.missing_query("title")
    d1, d2 = case.direct("C1", q1), case.direct("C2", q2)
    full, items, graph = assembled(case.state)
    doc = full["integration_result"]["graph"]

    def query_of(root):
        node = doc.value(URIRef(root), SH.sparql)
        return str(doc.value(node, SH.select)) if node is not None else None
    check("G7 two Direct SPARQL artifacts: each root keeps exactly its own query text (byte-equal, no concatenation, "
          "no PREFIX leakage)", query_of(d1["root_shape_iri"]) == q1 and query_of(d2["root_shape_iri"]) == q2
          and len(list(doc.objects(None, SH.select))) == 2)

    # G8 prefix bindings are serialization conveniences
    case = Case()
    c1 = case.structured("C1", ir.card(1))
    c2 = case.structured("C2", ir.card(1, at="title"))
    c1["graph"].bind("ex", "http://example.org/one#", override=True, replace=True)
    c2["graph"].bind("ex", "http://example.org/two#", override=True, replace=True)
    full = integrated(case.state)
    result = full["integration_result"]
    text = serialize_document(result, NS, "shape", default_constraint_registry().namespaces, None)["turtle_bytes"]
    parsed = Graph().parse(data=text.decode("utf-8"), format="turtle")
    check("G8 conflicting lexical prefix bindings in two artifacts never change an IRI: the serialized document "
          "re-parses isomorphic to the union", isomorphic(parsed, result["graph"])
          and {URIRef(EX + "author"), URIRef(EX + "title")} <= set(parsed.objects(None, SH.path)))


    # G9 an identical vocabulary triple in two artifacts is kept once (RDF set semantics) and counted; shapes stay apart
    a1, a2 = corpus.labelled_in_shape("C1", [Literal("a")]), corpus.labelled_in_shape("C2", [Literal("b")])
    for artifact in (a1, a2):
        artifact["graph"].add((URIRef(BOOK), RDFS.label, Literal("Book")))
    full = integrated(_pair(a1, a2).state)
    assembly = full["integration_result"]["report"]["assembly"]
    check("G9 one identical vocabulary triple in two artifacts: COMPLETE, kept once and recorded (shared_triples 1), "
          "each projection still isomorphic to its artifact",
          full["integration_result"]["status"] == "COMPLETE" and assembly["shared_triples"] == 1
          and assembly["triples_after"] == assembly["triples_before"] - 1
          and all(isomorphic(project(full["integration_result"]["graph"], a["root_shape_iri"]) +
                             Graph().parse(data=f"<{BOOK}> <{RDFS.label}> \"Book\" .", format="nt"), a["graph"])
                  for a in (a1, a2)))


# == D: assembled behaviour ============================================================================================

def mixed_case():
    """C1 CARDINALITY, C2 DATATYPE, C3 CLOSED, C4 EVERY_VALUE, C5 logical OR, C6 path comparison (all compiled from
    their IR), C7 Direct SPARQL, C8 SYNTHESIZED_FROM_REQUIREMENT."""
    case = Case()
    declared = [EX + p for p in ("author", "code", "title", "isbn", "age", "other", "pages")]
    case.structured("C1", ir.card(1))
    case.structured("C2", ir.datatype("INTEGER"))
    case.structured("C3", ir.closed(declared))
    case.structured("C4", ir.every_value(ir.path("author"), ir.klass(EX + "Person", on=ir.FOCUS)))
    case.structured("C5", ir.logical("OR", ir.card(1, at="title"), ir.card(1, at="isbn")))
    case.structured("C6", ir.compare("<", ir.path("other")))
    case.direct("C7", corpus.violation_query("pages", 1))
    case.direct("C8", corpus.violation_query("pages", 100, operator=">"))
    return case


GOOD = ('ex:b a ex:Book ; ex:author ex:p ; ex:code 5 ; ex:title "T" ; ex:age 1 ; ex:other 2 ; ex:pages 10 . '
        "ex:p a ex:Person .")
VIOLATIONS = {  # witness -> the one constraint it violates
    "C1": 'ex:b a ex:Book ; ex:code 5 ; ex:title "T" ; ex:age 1 ; ex:other 2 ; ex:pages 10 .',
    "C2": 'ex:b a ex:Book ; ex:author ex:p ; ex:code "x" ; ex:title "T" ; ex:age 1 ; ex:other 2 ; ex:pages 10 . '
          "ex:p a ex:Person .",
    "C3": GOOD[:-1].replace(" . ex:p a", " ; ex:extra 1 . ex:p a") + ".",
    "C4": 'ex:b a ex:Book ; ex:author ex:p ; ex:code 5 ; ex:title "T" ; ex:age 1 ; ex:other 2 ; ex:pages 10 .',
    "C5": "ex:b a ex:Book ; ex:author ex:p ; ex:code 5 ; ex:age 1 ; ex:other 2 ; ex:pages 10 . ex:p a ex:Person .",
    "C6": 'ex:b a ex:Book ; ex:author ex:p ; ex:code 5 ; ex:title "T" ; ex:age 3 ; ex:other 2 ; ex:pages 10 . '
          "ex:p a ex:Person .",
    "C7": 'ex:b a ex:Book ; ex:author ex:p ; ex:code 5 ; ex:title "T" ; ex:age 1 ; ex:other 2 ; ex:pages 0 . '
          "ex:p a ex:Person .",
    "C8": 'ex:b a ex:Book ; ex:author ex:p ; ex:code 5 ; ex:title "T" ; ex:age 1 ; ex:other 2 ; ex:pages 500 . '
          "ex:p a ex:Person .",
}


def group_d():
    case = mixed_case()
    full, items, graph = assembled(case.state)
    result = full["integration_result"]
    doc = result["graph"]
    roots = {e["constraint_id"]: e["root_shape_iri"] for e in result["report"]["entries"]}
    check("D1 the mixed document (Core, compiled SPARQL, Direct, SYNTHESIZED_FROM_REQUIREMENT) integrates COMPLETE",
          result["status"] == "COMPLETE" and len(roots) == 8)
    modes = {e["generation_mode"] for e in result["report"]["entries"]}
    check("D1 ... four generation modes coexist", modes >= {"COMPILED_CORE", corpus.DIRECT, "SYNTHESIZED_FROM_REQUIREMENT"})
    alone = {cid: case.artifacts[cid]["graph"] for cid in roots}
    check("D2 the conforming witness passes each constraint alone and the assembled document",
          all(conforms(alone[cid], GOOD)[0] for cid in roots) and conforms(doc, GOOD)[0])
    for cid, witness in VIOLATIONS.items():
        alone_hits = {other for other in roots if not conforms(alone[other], witness)[0]}
        check(f"D3 witness against {cid}: alone only {cid} rejects it; assembled, exactly {cid} is violated",
              alone_hits == {cid} and violating_roots(doc, witness, roots) == {cid})
    check("D4 the delivered (review-composed) document behaves like the Integrator's on every witness",
          all(violating_roots(graph, w, roots) == violating_roots(doc, w, roots) for w in [GOOD, *VIOLATIONS.values()]))

    # D5 conjunction: four witness categories on one focus
    case = Case()
    case.structured("C1", ir.card(1))
    case.direct("C2", corpus.violation_query("pages", 1))
    doc = integrated(case.state)["integration_result"]["graph"]
    roots = {"C1": case.artifacts["C1"]["root_shape_iri"], "C2": case.artifacts["C2"]["root_shape_iri"]}
    table = {"ex:b a ex:Book ; ex:author ex:p ; ex:pages 2 .": set(),
             "ex:b a ex:Book ; ex:pages 2 .": {"C1"},
             "ex:b a ex:Book ; ex:author ex:p ; ex:pages 0 .": {"C2"},
             "ex:b a ex:Book ; ex:pages 0 .": {"C1", "C2"}}
    check("D5 A AND B: (sat, sat) / (viol, sat) / (sat, viol) / (viol, viol) on one focus",
          all(violating_roots(doc, w, roots) == expected for w, expected in table.items()))

    # D6 same target, D7 same path: independent shapes, no merging
    case = Case()
    a1, a2 = case.structured("C1", ir.card(1)), case.structured("C2", ir.card(None, 2))
    doc = integrated(case.state)["integration_result"]["graph"]
    roots = {"C1": a1["root_shape_iri"], "C2": a2["root_shape_iri"]}
    check("D6 two shapes with the same targetClass stay two roots, each keeping its own target",
          all(set(doc.objects(URIRef(r), SH.targetClass)) == {URIRef(BOOK)} for r in roots.values()))
    paths = [(s, o) for s, o in doc.subject_objects(SH.path) if o == URIRef(EX + "author")]
    check("D7 two property constraints on ex:author stay two property shapes (no deduplication by path)",
          len(paths) == 2 and len({s for s, _ in paths}) == 2)
    check("D7 ... behaviour: 0 authors violates only C1, 3 authors only C2",
          violating_roots(doc, "ex:b a ex:Book .", roots) == {"C1"}
          and violating_roots(doc, "ex:b a ex:Book ; ex:author ex:p, ex:q, ex:r .", roots) == {"C2"})

    # D8 CLOSED + another constraint on the same target: the sibling's property shapes never extend the closure
    case = Case()
    a1 = case.structured("C1", ir.closed([EX + "author"]))
    a2 = case.structured("C2", ir.card(1, at="title"))
    doc = integrated(case.state)["integration_result"]["graph"]
    roots = {"C1": a1["root_shape_iri"], "C2": a2["root_shape_iri"]}
    own = set(doc.objects(URIRef(roots["C1"]), SH.property))
    check("D8 CLOSED: the closed root keeps exactly its own sh:property set after integration",
          own == set(project(doc, roots["C1"]).objects(URIRef(roots["C1"]), SH.property))
          and len(own) == len(set(a1["graph"].objects(URIRef(roots["C1"]), SH.property))))
    check("D8 ... behaviour: a title (declared only by C2) still violates the closed C1; no title violates C2",
          violating_roots(doc, 'ex:b a ex:Book ; ex:author ex:p ; ex:title "T" .', roots) == {"C1"}
          and violating_roots(doc, "ex:b a ex:Book ; ex:author ex:p .", roots) == {"C2"})

    # D9 targetSubjectsOf survives assembly, and never spreads to a sibling
    case = Case()
    a1 = case.structured("C1", ir.card(1, at="title"), focus=EX + "author", kind="SUBJECTS_OF")
    a2 = case.structured("C2", ir.card(1))
    doc = integrated(case.state)["integration_result"]["graph"]
    r1, r2 = URIRef(a1["root_shape_iri"]), URIRef(a2["root_shape_iri"])
    check("D9 SUBJECTS_OF target preserved on its root, the sibling keeps only its targetClass",
          set(doc.objects(r1, SH.targetSubjectsOf)) == {URIRef(EX + "author")}
          and not set(doc.objects(r1, SH.targetClass)) and set(doc.objects(r2, SH.targetClass)) == {URIRef(BOOK)}
          and not set(doc.objects(r2, SH.targetSubjectsOf)))
    roots = {"C1": str(r1), "C2": str(r2)}
    check("D9 ... behaviour: a non-Book subject of ex:author without a title violates C1 only",
          violating_roots(doc, "ex:x ex:author ex:p .", roots) == {"C1"})


# == F: post-integration fidelity ======================================================================================

def group_f():
    case = mixed_case()
    full = integrated(case.state)
    doc = full["integration_result"]["graph"]
    structured = [e for e in full["integration_result"]["report"]["entries"] if e["generation_mode"] == "COMPILED_CORE"
                  or e["generation_mode"] == "COMPILED_SPARQL"]
    for entry in structured:
        cid = entry["constraint_id"]
        semantic = case.artifacts[cid + ":ir"]
        target = {"kind": semantic["focus"]["target_kind"], "iri": semantic["focus"]["entity_iri"]}
        i_side = semantics.ir_semantics(semantic["expression"], target, label="I")
        before = semantics.shacl_semantics(case.artifacts[cid]["graph"], roots=[entry["root_shape_iri"]], label="A")
        after = semantics.shacl_semantics(project(doc, entry["root_shape_iri"]), roots=[entry["root_shape_iri"]],
                                          label="A")
        ws = witnesses.witness_set({"IR": i_side, "ARTIFACT": before})
        first = fidelity.compare(i_side, before, ws)["status"]
        second = fidelity.compare(i_side, after, ws)["status"]
        check(f"F1 {cid} ({entry['generation_mode']}): I<->A MATCH before integration and I<->project(G,{cid}) MATCH "
              f"after", (first, second) == ("MATCH", "MATCH"))
    for entry in full["integration_result"]["report"]["entries"]:
        artifact = case.artifacts[entry["constraint_id"]]
        check(f"F2 {entry['constraint_id']} ({entry['generation_mode']}): project(G) is isomorphic to the selected "
              f"artifact (only blank nodes renamed)", isomorphic(project(doc, entry["root_shape_iri"]), artifact["graph"]))
    projected = Graph()
    for entry in full["integration_result"]["report"]["entries"]:
        projected += project(doc, entry["root_shape_iri"])
    check("F3 the document is exactly the union of the projections: no triple outside every selected closure",
          len(projected) == len(doc))
    named = {t for triple in doc for t in triple if isinstance(t, URIRef)}
    selected = {t for a in (case.artifacts[e["constraint_id"]] for e in full["integration_result"]["report"]["entries"])
                for triple in a["graph"] for t in triple if isinstance(t, URIRef)}
    check("F4 no IRI appears in the document that no selected artifact names (integration adds no vocabulary)",
          named == selected)


# == P: provenance =====================================================================================================

def group_p():
    case = Case()
    case.structured("C1", ir.card(1))
    case.structured("C2", ir.compare("<", ir.path("other")), preference="PREFER_SPARQL")
    case.direct("C3", corpus.violation_query("pages", 1))
    case.direct("C4", corpus.violation_query("pages", 1), critique="REJECTED")
    corrected = case.correct("C4", corpus.violation_query("pages", 2))
    full, items, graph = assembled(case.state)
    report = full["integration_result"]["report"]
    expected = {"C1": "approved_compiled_core", "C2": "approved_compiled_sparql", "C3": "approved_direct",
                "C4": "approved_corrected_direct"}
    guarded("P1 every integrated entry carries its selection reason", lambda: {
        e["constraint_id"]: e.get("selection_reason") for e in report["entries"]} == expected)
    guarded("P2 every integrated entry carries the selected artifact's identity (its graph digest)", lambda: all(
        e.get("artifact_digest") == graph_digest((corrected if e["constraint_id"] == "C4" else case.artifacts[
            e["constraint_id"]])["graph"]) for e in report["entries"]))
    check("P3 generation mode, corrected flag and lineage survive integration",
          [(e["generation_mode"], e["corrected"]) for e in report["entries"]]
          == [("COMPILED_CORE", False), ("COMPILED_SPARQL", False), ("SYNTHESIZED_FROM_REQUIREMENT", False), (corpus.DIRECT, True)]
          and report["entries"][3]["lineage"]["corrected_query_sha256"] == query_sha256(corrected))
    guarded("P4 the assembly manifest: selected artifacts, triples before == after, blank nodes remapped", lambda: (
        report["assembly"]["selected_artifacts"] == 4
        and report["assembly"]["triples_before"] == report["assembly"]["triples_after"]
        == len(full["integration_result"]["graph"]) and report["assembly"]["shared_triples"] == 0
        and report["assembly"]["blank_nodes_remapped"] == len({t for triple in full["integration_result"]["graph"]
                                                               for t in triple if isinstance(t, BNode)})))
    public = review_module.public(items)
    guarded("P5 the delivered contributions carry the selection (reason, source, lineage) as plain JSON",
            lambda: json.loads(json.dumps(public)) == public and [p["selection"]["reason"] for p in public]
            == list(expected.values()) and public[3]["selection"]["lineage"]["corrected_query_sha256"]
            == query_sha256(corrected))
    serialized = serialize_document(full["integration_result"], NS, "shape", default_constraint_registry().namespaces,
                                    None)
    validation = validate_document(serialized, full["integration_result"])
    provenance = document_provenance(full["integration_result"], serialized, validation)
    guarded("P6 the final report's provenance keeps the selection reason and artifact identity per constraint",
            lambda: all(provenance["constraints"][cid]["selection_reason"] == reason
                        and provenance["constraints"][cid]["artifact_digest"] for cid, reason in expected.items()))
    check("P7 the final validation of the assembled document passes (parse, round trip, SHACL-SHACL, roots, ownership)",
          validation["status"] == "VALID")


# == O: ordering, determinism, idempotence ==============================================================================

def _snapshot(state):
    full, items, graph = assembled(state)
    result = full.get("integration_result") or {}
    return (result.get("graph_digest"), json.dumps((result.get("report") or {}).get("entries"), sort_keys=True),
            json.dumps([{k: v for k, v in i.items() if k != "artifact"} for i in items], sort_keys=True, default=str),
            graph_digest(graph))


def group_o():
    case = mixed_case()
    case.draft("C7", corpus.missing_query("title"))
    base = _snapshot(case.copy())
    rng = random.Random(22)
    same = True
    for _ in range(4):
        state = case.copy()
        for key in Case.KEYS:
            if key != "constraints":
                rng.shuffle(state[key])
        same = same and _snapshot(state) == base
    check("O1 four fixed permutations of every record list: same selection, same entries, same digests", same)
    reversed_state = case.copy()
    reversed_state["constraints"].reverse()
    full = integrated(reversed_state)
    check("O2 constraint order reversed: same graph digest (the order only orders the report)",
          full["integration_result"]["graph_digest"] == base[0])

    relabelled = case.copy()
    for record in relabelled["core_artifacts"]:
        record["graph"] = graphs.relabel_blank_nodes(record["graph"], "zz")
    check("O3 blank nodes relabelled in every artifact: the assembled graph is isomorphic (digest equal)",
          integrated(relabelled)["integration_result"]["graph_digest"] == base[0])

    state = case.copy()
    before = {a["constraint_id"]: (id(a["graph"]), len(a["graph"]), graph_digest(a["graph"])) for a in state["core_artifacts"]}
    first, second = integrated(state)["integration_result"], integrated(state)["integration_result"]
    after = {a["constraint_id"]: (id(a["graph"]), len(a["graph"]), graph_digest(a["graph"])) for a in state["core_artifacts"]}
    check("O4 idempotent: integrating the same state twice gives isomorphic graphs and identical reports",
          isomorphic(first["graph"], second["graph"]) and first["report"] == second["report"])
    check("O5 the selected artifacts are never mutated (same objects, same triples)", before == after)

    serialized = serialize_document(first, NS, "shape", default_constraint_registry().namespaces, None)
    parsed = Graph().parse(data=serialized["turtle_bytes"].decode("utf-8"), format="turtle")
    check("O6 serialize -> parse: isomorphic (nested shapes, RDF lists, SPARQL literals)",
          isomorphic(parsed, first["graph"]))
    literal_case = _pair(corpus.literal_shape("C1"), corpus.labelled_in_shape("C2", [Literal("a"), Literal("b", lang="en")]))
    result = integrated(literal_case.state)["integration_result"]
    text = serialize_document(result, NS, "shape", default_constraint_registry().namespaces, None)["turtle_bytes"]
    check("O6 ... typed and language-tagged literals survive the round trip",
          isomorphic(Graph().parse(data=text.decode("utf-8"), format="turtle"), result["graph"]))

    script = ("import sys, json; sys.path[:0] = [%r, %r]\n"
              "import tests.integration.workflows.test_final_selection_integration as t\n"
              "case = t.mixed_case(); case.draft('C7', t.corpus.missing_query('title'))\n"
              "print(json.dumps(t._snapshot(case.copy())))") % (os.path.join(ROOT, "src"), ROOT)
    outputs = set()
    for seed in ("0", "1", "4242"):
        done = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True, cwd=ROOT,
                              env={**os.environ, "PYTHONHASHSEED": seed})
        outputs.add(done.stdout.strip().splitlines()[-1] if done.returncode == 0 and done.stdout.strip() else
                    f"error {seed}: {done.stderr[-300:]}")
    check("O7 PYTHONHASHSEED 0 / 1 / 4242: byte-identical selection and entries, identical digests",
          len(outputs) == 1 and not next(iter(outputs)).startswith("error"))


# == A: architecture ===================================================================================================

PRODUCTION = [os.path.join(ROOT, "src", "text2shacl", relative) for relative in
              ("composition/integrator.py", "composition/review_records.py",
               "generation/artifact_lineage.py", "composition/final_validation.py")]
FORBIDDEN = ("evaluation", "text2shacl.understanding.linking.decision", "text2shacl.understanding.linking.node",
             "text2shacl.understanding.target_selection.selector", "text2shacl.understanding.target_selection.node",
             "text2shacl.understanding.grounding.node", "text2shacl.generation.planning.planner",
             "text2shacl.generation.critic.agent", "text2shacl.generation.corrector",
             "text2shacl.generation.direct_sparql.synthesizer", "text2shacl.composition.review_agent",
             "text2shacl.generation.hitl_draft_fallback", "text2shacl.understanding.grounding.grounder",
             "text2shacl.understanding.linking.contracts", "text2shacl.understanding.target_selection.result")


def _source(path):
    return Path(path).read_text(encoding="utf-8")


def _imports(path):
    tree = ast.parse(_source(path))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def group_a():
    for path in PRODUCTION:
        imports = _imports(path)
        bad = sorted(m for m in imports if any(m == prefix or m.startswith(prefix + ".") for prefix in FORBIDDEN))
        check(f"A1 {os.path.relpath(path, ROOT)} imports no evaluation code and no upstream agent: {bad or 'none'}",
              not bad)
        text = _source(path).lower()
        check(f"A2 {os.path.basename(path)} never reads gold / reference / benchmark material",
              not any(word in text for word in ("gold", "benchmark", "expected_outcome", "step19")))
    # integration errors never reroute: the node after a failed integrate is finalize, never a fallback route
    case = Case()
    case.structured("C1", ir.card(1))
    case.direct("C2", corpus.violation_query("pages", 1), critique="REJECTED")
    broken = case.copy()
    broken["core_artifacts"][0]["graph"] = None
    full = integrated(broken)
    check("A3 an integration error is a run-level stop: no draft for any constraint (no HITL, no Direct, no R3/R4)",
          bool(full.get("system_error")) and undrafted(full) == [])
    check("A4 the IntegratorAgent never changes routes or records: its update is the integration result or error only",
          set(IntegratorAgent()(case.copy())) <= {"integration_result", "integration_error"})


# == I: exact artifact identity (approval bound to the artifact digest) ================================================

def _with_graph(artifact, change):
    """The same artifact record (constraint, mode, root, shape map, plan reasons) with its graph changed."""
    graph = Graph()
    for triple in artifact["graph"]:
        graph.add(triple)
    change(graph)
    return {**artifact, "graph": graph}


def _swap(state, key, cid, replacement):
    for n, record in enumerate(state[key]):
        if key in ("core_artifacts", "sparql_artifacts") and record["constraint_id"] == cid:
            state[key][n] = replacement
        elif key not in ("core_artifacts", "sparql_artifacts") and record["constraint_id"] == cid:
            state[key][n] = {**record, "artifact": replacement}
    return state


def _set(graph, predicate, value):
    for s_, p_, o_ in list(graph.triples((None, predicate, None))):
        graph.remove((s_, p_, o_))
        graph.add((s_, p_, value))


def _error(full):
    return (full.get("integration_error") or {}).get("type")


def group_i():
    from text2shacl.generation.artifact_lineage import artifact_digest

    # A. same metadata (constraint, COMPILED_CORE, IR, root), different graph: never inherits the approval
    case = Case()
    a1 = case.structured("C1", ir.card(1))
    a2 = _with_graph(a1, lambda g: _set(g, SH.minCount, Literal(2)))
    check("I-A precondition — A2 has A1's constraint, mode, root and shape map, but another graph (digest D2 != D1)",
          (a2["constraint_id"], a2["generation_mode"], a2["root_shape_iri"]) == (
              a1["constraint_id"], a1["generation_mode"], a1["root_shape_iri"])
          and artifact_digest(a2) != artifact_digest(a1) and query_sha256(a2) == query_sha256(a1) is None)
    swapped = _swap(case.copy(), "core_artifacts", "C1", a2)
    full = integrated(swapped)
    check("I-A Core: A1's approval is not A2's — artifact_identity_mismatch, nothing integrated",
          _error(full) == "artifact_identity_mismatch" and full.get("integration_result") is None)
    approved = integrated(case.copy())
    after = {**approved, "core_artifacts": [a2]}
    items = review_module.contributions(after)
    review_module.compose(items)
    guarded("I-A ... with the earlier integration entry (about A1) in the state: A2 is never selected, the identity "
            "mismatch is recorded, no draft over it", lambda: not item_of(items, "C1")["included"]
            and ("INTEGRATION", "artifact_identity_mismatch") in codes(item_of(items, "C1")) and undrafted(after) == [])
    guarded("I-A ... and without any integration entry (the route contract on the validation record): not approved",
            lambda: "C1" not in review_module.approved_ids(swapped))

    # B / C. the same graph re-serialized (other triple order, other blank-node labels): the same artifact
    for label, rebuild in (("re-serialized Turtle (other triple order and labels)",
                            lambda g: Graph().parse(data=g.serialize(format="turtle"), format="turtle")),
                           ("blank nodes relabelled", lambda g: graphs.relabel_blank_nodes(g, "zz"))):
        case = Case()
        a1 = case.structured("C1", ir.logical("OR", ir.card(1, at="title"), ir.card(1, at="isbn")))
        same = {**a1, "graph": rebuild(a1["graph"])}
        state = _swap(case.copy(), "core_artifacts", "C1", same)
        full, items, graph = assembled(state)
        check(f"I-{'B' if 'Turtle' in label else 'C'} {label}: same digest, still the approved artifact, integrated",
              artifact_digest(same) == artifact_digest(a1) and full["integration_result"]["status"] == "COMPLETE"
              and item_of(items, "C1")["included"])

    # D. a changed SPARQL literal (Direct): another artifact
    case = Case()
    d1 = case.direct("C1", corpus.violation_query("pages", 1))
    d2 = _with_graph(d1, lambda g: _set(g, SH.select, Literal(corpus.violation_query("pages", 2), normalize=False)))
    full = integrated(_swap(case.copy(), "direct_sparql_synthesis_results", "C1", d2))
    check("I-D a changed SPARQL query literal: another digest, never A1's approval",
          artifact_digest(d2) != artifact_digest(d1) and _error(full) in ("artifact_identity_mismatch",
                                                                          "validation_artifact_mismatch"))

    # E. a changed target (same query): another digest; identity mismatch before the target guard
    retargeted = _with_graph(d1, lambda g: _set(g, SH.targetClass, URIRef(EX + "Article")))
    full = integrated(_swap(case.copy(), "direct_sparql_synthesis_results", "C1", retargeted))
    check("I-E a changed target, same query (same query sha): another digest -> artifact_identity_mismatch",
          artifact_digest(retargeted) != artifact_digest(d1) and query_sha256(retargeted) == query_sha256(d1)
          and _error(full) == "artifact_identity_mismatch")

    # F. a changed language tag / datatype / lexical form
    base = corpus.literal_shape("C1", canonical=False)
    for label, change in (("language tag", lambda g: _set(g, SH.hasValue, Literal("Livre", lang="en"))),
                          ("datatype", lambda g: _replace_literal(g, Literal("01", datatype=XSD_INTEGER, normalize=False),
                                                                  Literal("01", datatype=XSD_DECIMAL, normalize=False))),
                          ("lexical form", lambda g: _replace_literal(g, Literal("01", datatype=XSD_INTEGER, normalize=False),
                                                                      Literal("1", datatype=XSD_INTEGER)))):
        changed = _with_graph(base, change)
        check(f"I-F a changed literal {label}: another digest", artifact_digest(changed) != artifact_digest(base))
    case = _pair(corpus.literal_shape("C1"), corpus.labelled_in_shape("C2", [Literal("a")]))
    relang = _with_graph(case.state["core_artifacts"][0],
                         lambda g: _replace_literal(g, Literal("Livre", lang="fr"), Literal("Livre", lang="en")))
    full = integrated(_swap(case.copy(), "core_artifacts", "C1", relang))
    check("I-F ... and the language-changed artifact never inherits the approval", _error(full) == "artifact_identity_mismatch")

    # G. RDF list member / order
    listed = corpus.labelled_in_shape("C1", [Literal("a"), Literal("b")])
    reordered = corpus.labelled_in_shape("C1", [Literal("b"), Literal("a")])
    member = corpus.labelled_in_shape("C1", [Literal("a"), Literal("c")])
    check("I-G a changed RDF list order or member: another digest",
          len({artifact_digest(listed), artifact_digest(reordered), artifact_digest(member)}) == 3)
    case = _pair(listed, corpus.labelled_in_shape("C2", [Literal("z")]))
    full = integrated(_swap(case.copy(), "core_artifacts", "C1", reordered))
    check("I-G ... and the reordered list never inherits the approval", _error(full) == "artifact_identity_mismatch")

    # corrected Direct: the approval is the successor's, bound to its own digest; a later mutation is rejected
    case = Case()
    original = case.direct("C1", corpus.violation_query("pages", 1), critique="REJECTED")
    corrected = case.correct("C1", corpus.violation_query("pages", 5))
    full, items, graph = assembled(case.state)
    entry = entry_of(full, "C1")
    check("I-E2 approved corrected Direct: the approval digest is the corrected artifact's, not its predecessor's",
          entry["approved"] and entry.get("artifact_digest") == artifact_digest(corrected) != artifact_digest(original)
          and case.state["constraint_validations"][0]["artifact_digest"] == artifact_digest(corrected)
          and item_of(items, "C1")["artifact"] is corrected)
    mutated = _with_graph(corrected, lambda g: g.add((URIRef(corrected["root_shape_iri"]), SH.deactivated, Literal(False))))
    state = case.copy()
    state["constraint_corrections"][0]["artifact"] = mutated
    # (authorized, documented): the verdicts name the correction VERSION they judged, and a mutated corrected
    # artifact always has another version (its digest is part of it), so it is refused one check earlier, as
    # validation_artifact_mismatch; the digest-identity refusal still guards uncorrected artifacts (I-G).
    check("I-H a corrected artifact mutated after its approval (same lineage, same query): validation_artifact_mismatch",
          _error(integrated(state)) == "validation_artifact_mismatch")
    after = {**full, "constraint_corrections": [{**full["constraint_corrections"][0], "artifact": mutated}]}
    items = review_module.contributions(after)
    review_module.compose(items)
    guarded("I-H ... with the earlier entry: never selected, identity mismatch recorded, no draft",
            lambda: not item_of(items, "C1")["included"]
            and ("INTEGRATION", "artifact_identity_mismatch") in codes(item_of(items, "C1")) and undrafted(after) == [])

    # every mode: the same rule (COMPILED_SPARQL, SYNTHESIZED_FROM_REQUIREMENT included)
    for label, build in (("COMPILED_SPARQL", lambda c: c.structured("C1", ir.compare("<", ir.path("other")),
                                                                     preference="PREFER_SPARQL")),
                         ("SYNTHESIZED_FROM_REQUIREMENT", lambda c: c.direct("C1", corpus.violation_query("pages", 1)))):
        case = Case()
        artifact = build(case)
        key = "sparql_artifacts" if label == "COMPILED_SPARQL" else "direct_sparql_synthesis_results"
        other = _with_graph(artifact, lambda g: g.add((URIRef(artifact["root_shape_iri"]), SH.deactivated, Literal(False))))
        check(f"I-M {label}: same query, another graph -> artifact_identity_mismatch (no weaker rule per mode)",
              _error(integrated(_swap(case.copy(), key, "C1", other))) == "artifact_identity_mismatch")

    # resume: a validation record without the binding (a state from before) is never trusted by mode + input
    case = Case()
    case.structured("C1", ir.card(1))
    unbound = case.copy()
    del unbound["constraint_validations"][0]["artifact_digest"]
    full = integrated(unbound)
    entry = entry_of(full, "C1")
    check("I-R a validation record without artifact_digest: not approved (approval_not_bound), never selected",
          not entry["approved"] and entry["reason_code"] == "approval_not_bound"
          and full["integration_result"]["status"] == "INCOMPLETE")
    guarded("I-R ... and the selection, without an integration entry, does not trust it either",
            lambda: "C1" not in review_module.approved_ids(unbound))
    stale_entry = integrated(case.copy())
    stale_entry["integration_result"]["report"]["entries"][0].pop("artifact_digest", None)
    guarded('I-R... nor an integration entry without the binding (resumed report)',
            lambda: "C1" not in review_module.approved_ids(stale_entry))

    # the validator itself records the binding, for the artifact it validated (approval time, not integration time)
    from text2shacl.generation.validation.validator import validate_artifact
    case = Case()
    core = case.structured("C1", ir.card(1))
    plan = case.state["constraint_plans"][0]["plan"]
    record = validate_artifact(core, plan, case.artifacts["C1:ir"], shape_namespace=NS, requirement=corpus.REQUIREMENT)
    check("I-V the Validator's record carries the artifact_digest of the very artifact it validated",
          record.get("artifact_digest") == artifact_digest(core) and record["status"] in ("VALID", "VALID_WITH_WARNINGS"))


GROUPS = {"S": group_s, "B": group_b, "G": group_g, "D": group_d, "F": group_f, "P": group_p, "O": group_o,
          "A": group_a, "I": group_i}


def main():
    for name, group in GROUPS.items():
        try:
            group()
        except Exception as exc:  # a RED group that cannot run counts as failing, with its reason
            traceback.print_exc()
            check(f"group {name} raised {type(exc).__name__}: {exc}", False)
    print(f"\ncorpus: {len(corpus.SELECTION_SCENARIOS)} selection, {len(corpus.GRAPH_COLLISION_SCENARIOS)} graph-collision, "
          f"{len(corpus.ASSEMBLY_SCENARIOS)} assembly, {len(corpus.SEMANTIC_SCENARIOS)} semantic scenarios")
    if "--no-mutations" not in sys.argv:
        print("\n# mutations")
        import tests.support.integration_mutations as integration_mutations
        for name, letters, caught in integration_mutations.run(GROUPS, CHECKS, QUIET):
            check(f"MUT {name} is caught by {' '.join(letters)}", caught)
    ok = all(CHECKS)
    # The official script runner must count failed suites as well as successful ones.
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
