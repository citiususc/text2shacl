"""IntegratorAgent: approved artifacts into one graph, complete-only, with a full report.

Artifacts come from the real generators and wrappers (Core, compiled SPARQL,
SYNTHESIZED_FROM_REQUIREMENT, SYNTHESIZED_FROM_REQUIREMENT); validation and critique
records carry what the integrator reads from them (status, assurance, mode,
query hash, critique status and lineage). No model.

    python tests/unit/composition/test_integrator.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import ast

import copy
import hashlib
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(str(TEST_ROOT), "src")

from rdflib import OWL, RDF, BNode, Graph, URIRef  # noqa: E402
from rdflib.compare import isomorphic  # noqa: E402

import text2shacl.composition.integrator as integrator_module  # noqa: E402
import text2shacl.generation.artifact_lineage as lineage_module  # noqa: E402
from text2shacl.shacl.constraint_registry import default_constraint_registry  # noqa: E402
from text2shacl.workflows import Agent  # noqa: E402
from text2shacl.composition.integrator import IntegratorAgent  # noqa: E402
from text2shacl.generation.planning.planner import plan_constraint  # noqa: E402
from text2shacl.generation.core_generator import generate_core_artifact  # noqa: E402
from text2shacl.generation.sparql.generator import generate_sparql_artifact  # noqa: E402
from text2shacl.generation.artifact_lineage import (  # noqa: E402
    effective_artifact,
    graph_digest,
    query_sha256,
)
from text2shacl.understanding.grounding.registry_classification import classify  # noqa: E402
from text2shacl.generation.sparql.compiler import (  # noqa: E402
    build_sparql_artifact,
)

CHECKS = []
EX = "http://example.org/lib#"
XSD = "http://www.w3.org/2001/XMLSchema#"
NS = "http://example.org/shapes/"
REGISTRY = default_constraint_registry()
IR_MODES = ("COMPILED_CORE", "COMPILED_SPARQL")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def path(*names):
    return {"steps": [{"property_iri": EX + n.lstrip("^"), "inverse": n.startswith("^"), "mention_id": None,
                       "supporting_fact_ids": []} for n in names]}


def node(kind, **fields):
    return {"kind": kind, **fields, "mention_ids": [], "supporting_fact_ids": []}


def card(*steps, low=None, high=None):
    return node("CARDINALITY", path=path(*steps), **{k: v for k, v in (("min_count", low), ("max_count", high))
                                                    if v is not None})


def compare(left, operator, right):
    return node("COMPARISON", path=left, operator=operator,
                **{"right_path" if "steps" in right else "right_literal": right})


def planned(cid, expression, preference="AUTO"):
    semantic = {"constraint_id": cid, "expression": expression,
                "focus": {"entity_iri": EX + "Book", "mention_id": None, "supporting_fact_ids": [], "target_kind": "CLASS",
                          "origin": "EXPLICIT_MENTION"},
                "provenance": {"entity_iris": [], "mention_ids": [], "fact_ids": []}}
    return plan_constraint(semantic, classify(semantic, REGISTRY), REGISTRY, {"implementation_preference": preference})


def query(bound):
    return (f"SELECT DISTINCT $this WHERE {{ $this <{EX}pages> ?v . "
            f'FILTER(!(isNumeric(?v) && ?v >= "{bound}"^^<{XSD}integer>)) }}')


class Scenario:
    """A state built constraint by constraint: kind decides the route, approval the records."""

    def __init__(self):
        self.state = {"constraints": [], "constraint_plans": [], "core_artifacts": [], "sparql_artifacts": [],
                      "direct_sparql_synthesis_results": [], "semantic_groundings": [],
                      "constraint_validations": [], "constraint_critiques": [], "constraint_corrections": []}

    def _constraint(self, cid):
        self.state["constraints"].append({"constraint_id": cid, "source_requirement": "r", "text": "t",
                                          "logical_operator": None})

    def _validation(self, cid, artifact, status, assurance):
        self.state["constraint_validations"].append({
            "constraint_id": cid, "status": status, "assurance": assurance, "implementation": artifact["implementation"],
            "generation_mode": artifact["generation_mode"], "reason": None, "checks": [], "issues": [],
            "semantic_case_count": 0, "artifact_query_sha256": query_sha256(artifact),
            "artifact_digest": lineage_module.artifact_digest(artifact)})  # Bound to the exact artifact

    def compiled(self, cid, expression, sparql=False, status="VALID", assurance="COMPILED_FROM_IR"):
        self._constraint(cid)
        plan = planned(cid, expression, "PREFER_SPARQL" if sparql else "AUTO")
        self.state["constraint_plans"].append({"constraint_id": cid, "status": "PLANNED", "plan": plan,
                                               "skip_reason": None})
        artifact = (generate_sparql_artifact if sparql else generate_core_artifact)(plan, NS, "R1")
        self.state["sparql_artifacts" if sparql else "core_artifacts"].append(artifact)
        self._validation(cid, artifact, status, assurance)
        return artifact


    def direct(self, cid, bound=1, critique="APPROVED", category=None, status="VALID", reevaluated=None):
        self._constraint(cid)
        self.state["constraint_plans"].append({"constraint_id": cid, "status": "SKIPPED", "plan": None,
                                               "skip_reason": "direct_synthesis_required"})
        self.state["semantic_groundings"].append({"constraint_id": cid, "status": "DIRECT_SYNTHESIS_REQUIRED"})
        artifact = build_sparql_artifact(cid, {"kind": "CLASS", "iri": EX + "Book"}, query(bound), "SYNTHESIZED_FROM_REQUIREMENT", [], NS, "R1")
        self.state["direct_sparql_synthesis_results"].append({"constraint_id": cid, "status": "GENERATED",
                                                              "artifact": artifact, "target": {"kind": "CLASS", "iri": EX + "Book"}})
        self._validation(cid, artifact, status, "STRUCTURALLY_VERIFIED" if status != "INVALID" else None)
        self.state["constraint_critiques"].append({"constraint_id": cid, "status": critique, "category": category,
                                                   "trace": {"reevaluated_query_sha256": reevaluated}})
        return artifact

    def failed_direct(self, cid, reason="unresolved_target"):
        self._constraint(cid)
        self.state["constraint_plans"].append({"constraint_id": cid, "status": "SKIPPED", "plan": None,
                                               "skip_reason": "direct_synthesis_required"})
        self.state["semantic_groundings"].append({"constraint_id": cid, "status": "DIRECT_SYNTHESIS_REQUIRED"})
        self.state["direct_sparql_synthesis_results"].append({"constraint_id": cid, "status": "FAILED",
                                                              "artifact": None, "reason_code": reason})
        self.state["constraint_validations"].append({"constraint_id": cid, "status": "NOT_APPLICABLE",
                                                     "generation_mode": None, "artifact_query_sha256": None})

    def pending(self, cid):
        self._constraint(cid)
        self.state["constraint_plans"].append({"constraint_id": cid, "status": "SKIPPED", "plan": None,
                                               "skip_reason": "upstream_requires_context"})
        self.state["semantic_groundings"].append({"constraint_id": cid, "status": "RETRIEVE_MORE_CONTEXT"})
        self.state["constraint_validations"].append({"constraint_id": cid, "status": "NOT_APPLICABLE",
                                                     "generation_mode": None, "artifact_query_sha256": None})

    def correct(self, cid, original, bound):
        """A correction of ``cid``'s synthesized artifact; the validation (and critique) now about it."""
        corrected = build_sparql_artifact(cid, {"kind": "CLASS", "iri": EX + "Book"}, query(bound), original["generation_mode"],
                                          original["planning_reasons"], NS, "R1")
        correction = {
            "constraint_id": cid, "status": "CORRECTED", "artifact": corrected,
            "trace": {"correction_of_query_sha256": query_sha256(original),
                      "corrected_query_sha256": query_sha256(corrected),
                      "lineage": [query_sha256(original), query_sha256(corrected)]}}
        self.state["constraint_corrections"].append(correction)
        # (authorized): the verdicts about a corrected artifact name the correction VERSION they judged.
        version = lineage_module.correction_version(correction)
        for validation in self.state["constraint_validations"]:
            if validation["constraint_id"] == cid:
                validation["artifact_query_sha256"] = query_sha256(corrected)
                validation["artifact_digest"] = lineage_module.artifact_digest(corrected)
                validation["correction_version"] = version
        for critique in self.state["constraint_critiques"]:
            if critique["constraint_id"] == cid:
                critique.update(status="APPROVED", category=None,
                                trace={"reevaluated_query_sha256": query_sha256(corrected),
                                       "reevaluated_correction_version": version})
        return corrected


def rebind(state):
    """Every validation bound again to its artifact in force: a test that edits an artifact after building its record
    models a Validator that judged the edited graph (binds the verdict to the exact artifact)."""
    corrections = {c["constraint_id"]: c for c in state.get("constraint_corrections") or [] if c.get("artifact")}
    generated = integrator_module.generated_artifacts(state)
    for validation in state["constraint_validations"]:
        artifact = effective_artifact(generated.get(validation["constraint_id"]), corrections.get(validation["constraint_id"]))
        if artifact is not None and validation.get("artifact_digest") is not None:
            validation["artifact_digest"] = lineage_module.artifact_digest(artifact)
            correction = corrections.get(validation["constraint_id"])
            if correction is not None and "correction_version" in validation:  # The version judged, re-bound
                validation["correction_version"] = lineage_module.correction_version(correction)
    return state


def integrate(state):
    return IntegratorAgent()(state)


def subgraph(graph, root):
    """The triples reachable from a root."""
    seen, todo, found = {URIRef(root)}, [URIRef(root)], Graph()
    while todo:
        subject = todo.pop()
        for p, o in graph.predicate_objects(subject):
            found.add((subject, p, o))
            if isinstance(o, (URIRef, BNode)) and o not in seen:
                seen.add(o)
                todo.append(o)
    return found


def four():
    s = Scenario()
    artifacts = [s.compiled("C1", card("author", low=1)),
                 s.compiled("C2", compare(path("s"), "=", path("e")), sparql=True),
                 s.direct("C3"), s.direct("C4")]
    return s, artifacts


def main():
    try:
        IntegratorAgent({"policy": "PARTIAL_WITH_REPORT"})
        configurable = True
    except TypeError:
        configurable = False
    check("IntegratorAgent is an Agent named integrator, complete-only: no policy, no preferences",
          isinstance(IntegratorAgent(), Agent) and IntegratorAgent.name == "integrator" and not configurable
          and not hasattr(IntegratorAgent(), "preferences") and "policy" not in integrate(four()[0].state)[
              "integration_result"])

    # -- all four routes approved ------------------------------------------------------------------------
    s, artifacts = four()
    result = integrate(s.state)["integration_result"]
    report = result["report"]
    check("all four routes approved: COMPLETE, 4 included, document_complete",
          (result["status"], result["document_complete"], report["integrated_constraints"]) == ("COMPLETE", True, 4)
          and [e["status"] for e in report["entries"]] == ["INCLUDED"] * 4)
    check("the graph holds the four roots, each typed sh:NodeShape",
          all((URIRef(a["root_shape_iri"]), RDF.type, URIRef("http://www.w3.org/ns/shacl#NodeShape")) in result["graph"]
              for a in artifacts))
    check("constraint -> final root shape, and -> sh:targetClass, read from the artifacts",
          report["shape_iris"] == {f"C{n}": NS + f"R1-C{n}" for n in range(1, 5)}
          and report["targets"] == {f"C{n}": {"kind": "CLASS", "iri": EX + "Book"} for n in range(1, 5)})
    check("four shapes with the same target are no conflict", len({t["iri"] for t in report["targets"].values()}) == 1)
    check("per generation mode: one generated, approved and integrated each",
          report["by_generation_mode"] == {m: {key: count for key in ("generated", "approved", "integrated")} for m, count in
                                          (("COMPILED_CORE", 1), ("COMPILED_SPARQL", 1), ("SYNTHESIZED_FROM_REQUIREMENT", 2))})
    check("coverage by constraint id: expected (state.constraints) == approved == emitted roots, nothing missing",
          report["expected_constraint_ids"] == report["approved_constraint_ids"] == list(report["shape_iris"])
          == ["C1", "C2", "C3", "C4"] and report["missing_constraint_ids"] == []
          and report["approved_but_not_emitted_ids"] == [])
    check("each artifact's subgraph in the document is isomorphic to the artifact (nothing renamed but blank nodes)",
          all(isomorphic(subgraph(result["graph"], a["root_shape_iri"]), a["graph"]) for a in artifacts))
    check("the graph digest is rdflib's canonical one and matches a recomputation; no prefixes are set here",
          result["graph_digest"] == graph_digest(result["graph"]) and len(result["graph_digest"]) == 64
          and not any(prefix == "shape" for prefix, _ in result["graph"].namespaces()))
    check("the report is plain JSON (no encoder needed)", json.loads(json.dumps(report)) == report)
    again = integrate(copy.deepcopy(s.state))["integration_result"]
    check("deterministic: same report, status and digest, isomorphic graph",
          again["report"] == report and again["status"] == result["status"]
          and again["graph_digest"] == result["graph_digest"] and isomorphic(again["graph"], result["graph"]))
    shuffled = copy.deepcopy(s.state)
    rng = random.Random(7)
    for key in ("core_artifacts", "sparql_artifacts", "direct_sparql_synthesis_results",
                "constraint_validations", "constraint_critiques", "constraint_plans", "semantic_groundings"):
        rng.shuffle(shuffled[key])
    shuffled_result = integrate(shuffled)["integration_result"]
    check("lists shuffled, constraints kept: the report follows the constraints' order, the digest is unchanged",
          [e["constraint_id"] for e in shuffled_result["report"]["entries"]] == ["C1", "C2", "C3", "C4"]
          and shuffled_result["report"] == report and shuffled_result["graph_digest"] == result["graph_digest"])
    reordered = copy.deepcopy(s.state)
    reordered["constraints"].reverse()
    check("the authoritative order is state.constraints",
          [e["constraint_id"] for e in integrate(reordered)["integration_result"]["report"]["entries"]]
          == ["C4", "C3", "C2", "C1"])

    # -- the approval gate: complete-only -----------------------------------------------------------------
    s = Scenario()
    s.compiled("C1", card("author", low=1))
    s.direct("C2", critique="REJECTED", category="SEMANTIC_MISMATCH")
    s.direct("C3")
    update = integrate(s.state)
    result = update["integration_result"]
    entries = {e["constraint_id"]: e for e in result["report"]["entries"]}
    check("C1, C3 approved, C2 (VALID, STRUCTURALLY_VERIFIED, critique REJECTED) not: INCOMPLETE, empty graph and "
          "digest, document_complete False — a result, not an error; never C1 + C3",
          (result["status"], len(result["graph"]), result["graph_digest"], result["document_complete"])
          == ("INCOMPLETE", 0, "0" * 64, False) and "integration_error" not in update)
    check("... the report keeps the diagnosis: approved 2, integrated 0, missing C2 with its reason, approved but "
          "not emitted C1 and C3",
          (result["report"]["approved_constraints"], result["report"]["integrated_constraints"]) == (2, 0)
          and result["report"]["missing_constraint_ids"] == ["C2"]
          and result["report"]["approved_constraint_ids"] == ["C1", "C3"]
          and result["report"]["approved_but_not_emitted_ids"] == ["C1", "C3"]
          and (entries["C2"]["status"], entries["C2"]["reason_code"], entries["C2"]["failure_category"])
          == ("NOT_APPROVED", "semantic_mismatch", "SEMANTIC_MISMATCH")
          and result["report"]["coverage"]["approved"] > 0 == result["report"]["coverage"]["integrated"]
          and [e["status"] for e in result["report"]["entries"]] == ["APPROVED_NOT_EMITTED", "NOT_APPROVED",
                                                                      "APPROVED_NOT_EMITTED"])
    s = Scenario()
    s.direct("C1", critique="REJECTED", category="IMPLEMENTATION_DEFECT")
    s.failed_direct("C2")
    check("nothing approved: INCOMPLETE, empty",
          integrate(s.state)["integration_result"]["status"] == "INCOMPLETE"
          and len(integrate(s.state)["integration_result"]["graph"]) == 0)

    # I. The reference is state.constraints, not the artifacts that reached integration: C2 has nothing at all.
    gap = Scenario()
    gap.compiled("C1", card("author", low=1))
    gap._constraint("C2")
    gap.direct("C3")
    result = integrate(gap.state)["integration_result"]
    check("I. constraints C1, C2, C3 and final artifacts for C1 and C3 only: INCOMPLETE, nothing emitted, C2 missing "
          "(NO_ARTIFACT, not_processed)",
          (result["status"], len(result["graph"])) == ("INCOMPLETE", 0)
          and result["report"]["expected_constraint_ids"] == ["C1", "C2", "C3"]
          and result["report"]["missing_constraint_ids"] == ["C2"]
          and result["report"]["entries"][1]["status"] == "NO_ARTIFACT")
    original_apart = integrator_module.standardize_apart
    integrator_module.standardize_apart = lambda artifact, cid: (Graph() if cid == "C2" else original_apart(artifact,
                                                                                                             cid))
    try:
        lost = integrate(four()[0].state)
    finally:
        integrator_module.standardize_apart = original_apart
    check("I. a COMPLETE document whose graph lost one constraint's root shape -> coverage_mismatch, no graph",
          (lost.get("integration_error") or {}).get("type") == "coverage_mismatch" and lost["integration_result"] is None)

    # -- corrections -------------------------------------------------------------------------------------
    s = Scenario()
    original = s.direct("C1", bound=2, critique="REJECTED", category="IMPLEMENTATION_DEFECT")
    corrected = s.correct("C1", original, 1)
    result = integrate(s.state)["integration_result"]
    entry = result["report"]["entries"][0]
    check("a corrected artifact (hash B) is the one integrated, not the original (hash A)",
          entry["status"] == "INCLUDED" and isomorphic(subgraph(result["graph"], corrected["root_shape_iri"]),
                                                       corrected["graph"])
          and not isomorphic(subgraph(result["graph"], corrected["root_shape_iri"]), original["graph"]))
    check("lineage: corrected, original hash A, corrected hash B",
          entry["lineage"] == {"corrected": True, "original_query_sha256": query_sha256(original),
                               "corrected_query_sha256": query_sha256(corrected), "correction_count": 1}
          and query_sha256(original) != query_sha256(corrected)
          and (result["report"]["corrected_constraints"], result["report"]["corrections_approved"]) == (1, 1))
    check("the original artifact stays in the state, untouched", artifact_text(original) == query(2)
          and s.state["direct_sparql_synthesis_results"][0]["artifact"] is original)
    carried = copy.deepcopy(s.state)
    carried["constraint_corrections"][0].update(status="NOT_APPLICABLE", reason_code="no_correction_needed")
    check("a later corrector run that only carries the correction forward: B is still the artifact in force",
          integrate(carried)["integration_result"]["report"]["entries"][0]["lineage"]["corrected_query_sha256"]
          == query_sha256(corrected))
    check("effective_artifact is the one rule (validator and integrator share it)",
          effective_artifact(original, s.state["constraint_corrections"][0]) is corrected
          and effective_artifact(original, None) is original
          and effective_artifact(original, {"status": "FAILED", "artifact": None}) is original)
    exhausted = Scenario()
    first = exhausted.direct("C1", bound=2, status="INVALID")
    exhausted.correct("C1", first, 3)
    entry = integrate(exhausted.state)["integration_result"]["report"]["entries"][0]
    check("a correction that is still not approved: NOT_APPROVED, correction_exhausted",
          (entry["status"], entry["reason_code"], entry["corrected"]) == ("NOT_APPROVED", "correction_exhausted", True))

    # -- stale records are refused ---------------------------------------------------------------------------
    def error(state):
        update = integrate(state)
        return (update.get("integration_error") or {}).get("type"), update["integration_result"]

    stale = copy.deepcopy(s.state)
    stale["constraint_validations"][0]["artifact_query_sha256"] = query_sha256(original)
    check("the validation is about A, the artifact in force is B -> validation_artifact_mismatch, no graph",
          error(stale) == ("validation_artifact_mismatch", None))
    stale = copy.deepcopy(s.state)
    stale["constraint_critiques"][0]["trace"]["reevaluated_query_sha256"] = query_sha256(original)
    check("the approving critique was re-evaluated for A, not B -> critique_artifact_mismatch",
          error(stale)[0] == "critique_artifact_mismatch")
    stale["constraint_critiques"][0]["trace"]["reevaluated_query_sha256"] = None
    check("an approving critique never re-evaluated after the correction -> critique_artifact_mismatch",
          error(stale)[0] == "critique_artifact_mismatch")
    stale = copy.deepcopy(s.state)
    stale["constraint_corrections"][0]["trace"]["lineage"][0] = "0" * 64
    check("a correction whose lineage does not start at the generated query -> inconsistent_correction_lineage",
          error(stale)[0] == "inconsistent_correction_lineage")
    stale = copy.deepcopy(s.state)
    stale["constraint_corrections"][0]["trace"]["lineage"][-1] = "0" * 64
    check("... or does not end at the query in force -> inconsistent_correction_lineage",
          error(stale)[0] == "inconsistent_correction_lineage")
    chained = copy.deepcopy(s.state)
    chained["constraint_corrections"][0]["trace"]["lineage"] = [query_sha256(original), "1" * 64,
                                                               query_sha256(corrected)]
    check("a chain of two corrections (generated -> first -> second, in force): integrated, correction_count 2",
          integrate(chained)["integration_result"]["report"]["entries"][0]["lineage"]["correction_count"] == 2)

    # -- ownership and collisions ------------------------------------------------------------------------------
    s, artifacts = four()
    twin = copy.deepcopy(s.state)
    twin_artifact = copy.deepcopy(artifacts[3])
    twin_artifact["constraint_id"] = "C5"
    twin["constraints"].append({"constraint_id": "C5", "source_requirement": "r", "text": "t", "logical_operator": None})
    twin["direct_sparql_synthesis_results"].append({"constraint_id": "C5", "status": "GENERATED",
                                                    "artifact": twin_artifact, "target": {"kind": "CLASS", "iri": EX + "Book"}})
    twin["constraint_validations"].append({**twin["constraint_validations"][3], "constraint_id": "C5"})
    twin["constraint_critiques"].append({**twin["constraint_critiques"][0], "constraint_id": "C5"})
    check("two constraints with the same root -> shape_iri_collision, nothing merged (even identical triples)",
          error(twin) == ("shape_iri_collision", None))
    core = Scenario()
    first = core.compiled("C1", logical_or())
    second = core.compiled("C2", card("pages", low=1))
    second["graph"].add((URIRef(NS + "R1-C2"), URIRef("http://www.w3.org/ns/shacl#property"),
                         URIRef(NS + "R1-C1-o0")))
    owned = integrator_module.owned_iris(first)
    check(f"ownership covers descendants: the logical shape's operands and list cells ({len(owned)} IRIs)",
          {NS + "R1-C1", NS + "R1-C1-o0", NS + "R1-C1-o1", NS + "R1-C1-or-0"} <= owned
          and not any(iri.startswith(EX) for iri in owned))
    check("a nested shape of C1 (R1-C1-o0) used by C2 -> shape_iri_collision", error(rebind(core.state))[0] == "shape_iri_collision")
    sparql_pair = Scenario()
    sparql_pair.direct("C1")
    other = sparql_pair.direct("C2")
    other["graph"].add((URIRef(NS + "R1-C1-sparql"), RDF.type, URIRef("http://www.w3.org/ns/shacl#SPARQLConstraint")))
    check("C2 claiming C1's SPARQL constraint IRI (R1-C1-sparql) -> shape_iri_collision",
          error(rebind(sparql_pair.state))[0] == "shape_iri_collision")
    shared = Scenario()
    a = shared.compiled("C1", card("author", low=1))
    b = shared.compiled("C2", card("pages", low=1))
    for artifact in (a, b):
        artifact["graph"].add((URIRef(EX + "Book"), RDF.type, OWL.Class))
    result = integrate(rebind(shared.state))["integration_result"]
    check("an identical vocabulary triple in two artifacts: no error, kept once (set semantics)",
          result["status"] == "COMPLETE" and len(list(result["graph"].triples((URIRef(EX + "Book"), RDF.type, None)))) == 1
          and len(result["graph"]) == len(a["graph"]) + len(b["graph"]) - 1)

    # -- blank nodes standardized apart ------------------------------------------------------------------------
    bn = Scenario()
    left = bn.compiled("C1", card("^author", "pages", low=1))
    right = copy.deepcopy(left)
    rename = {t: URIRef(str(t).replace("R1-C1", "R1-C2")) for triple in right["graph"] for t in triple
              if isinstance(t, URIRef) and "R1-C1" in str(t)}
    renamed = Graph()
    for triple in right["graph"]:
        renamed.add(tuple(rename.get(t, t) for t in triple))
    right.update(graph=renamed, constraint_id="C2", root_shape_iri=NS + "R1-C2",
                 shape_nodes=[{**n, "shape_iri": str(rename.get(URIRef(n["shape_iri"]), n["shape_iri"]))}
                              for n in right["shape_nodes"]])
    bn.state["constraints"].append({"constraint_id": "C2", "source_requirement": "r", "text": "t", "logical_operator": None})
    bn.state["constraint_plans"].append({"constraint_id": "C2", "status": "PLANNED",
                                         "plan": bn.state["constraint_plans"][0]["plan"], "skip_reason": None})
    bn.state["core_artifacts"].append(right)
    bn.state["constraint_validations"].append({**bn.state["constraint_validations"][0], "constraint_id": "C2"})
    labels = lambda g: {t for triple in g for t in triple if isinstance(t, BNode)}  # noqa: E731
    result = integrate(rebind(bn.state))["integration_result"]
    check(f"two Core artifacts with the very same blank node labels ({len(labels(left['graph']))} each, "
          f"inverse + sequence path): none shared after integration",
          labels(left["graph"]) == labels(right["graph"]) and len(labels(result["graph"])) == 2 * len(labels(left["graph"])))
    check("both paths survive: each subgraph isomorphic to its artifact (structure kept, only bnodes renamed)",
          isomorphic(subgraph(result["graph"], NS + "R1-C1"), left["graph"])
          and isomorphic(subgraph(result["graph"], NS + "R1-C2"), right["graph"]))
    renamed_ids = integrator_module.standardize_apart(left, "C1")
    check("the renaming is a function of (constraint, root, label): stable and order-independent",
          labels(renamed_ids) == labels(integrator_module.standardize_apart(left, "C1"))
          and labels(renamed_ids) != labels(integrator_module.standardize_apart(left, "C9")))

    # -- coverage ------------------------------------------------------------------------------------------------
    s = Scenario()
    s.compiled("C1", card("author", low=1))
    s.direct("C2", status="INVALID", critique="NOT_APPLICABLE")
    s.direct("C3", critique="REJECTED", category="SEMANTIC_MISMATCH")
    s.failed_direct("C4", "unresolved_target")
    s.pending("C5")
    report = integrate(s.state)["integration_result"]["report"]
    check("coverage over 5 constraints: attempt 4/5, artifact 3/5, validated 2/5, approved 1/5, integrated 0 "
          "(incomplete: nothing emitted)",
          report["coverage"] == {"attempt": 0.8, "artifact": 0.6, "validated": 0.4, "approved": 0.2, "integrated": 0.0})
    reasons = {e["constraint_id"]: (e["status"], e["reason_code"]) for e in report["entries"]}
    check("each non-approved constraint keeps its own terminal reason",
          reasons == {"C1": ("APPROVED_NOT_EMITTED", None), "C2": ("NOT_APPROVED", "validation_failed"),
                      "C3": ("NOT_APPROVED", "semantic_mismatch"), "C4": ("FAILED", "unresolved_target"),
                      "C5": ("NO_ARTIFACT", "pending_context")})
    check("attempted means an explicit terminal outcome: the FAILED synthesis counts, the pending one does not",
          [e["attempted"] for e in report["entries"]] == [True, True, True, True, False])

    # -- execution failures recorded by the orchestrator ----------------------------------------------------------
    def stopped(cid, stage, kind, reason, error_type=None):
        return {"constraint_id": cid, "stage": stage, "kind": kind, "reason_code": reason, "error_type": error_type,
                "detail": None}

    s = Scenario()
    s.compiled("C1", card("author", low=1))
    s.pending("C2")
    s._constraint("C3")
    s.direct("C4")
    s.state["constraint_critiques"] = [c for c in s.state["constraint_critiques"] if c["constraint_id"] != "C4"]
    plain = integrate(copy.deepcopy(s.state))["integration_result"]["report"]
    s.state["constraint_execution_failures"] = [
        stopped("C2", "GROUNDING", "CONTEXT_ROUNDS_EXHAUSTED", "grounding_context_exhausted"),
        stopped("C3", "TARGET_IDENTIFICATION", "OPERATIONAL", "target_identifier_backend_failure", "backend"),
        stopped("C4", "CRITIC", "OPERATIONAL", "critic_backend_failure", "backend")]
    report = integrate(s.state)["integration_result"]["report"]
    outcomes = {e["constraint_id"]: (e["status"], e["reason_code"], e["attempted"]) for e in report["entries"]}
    check("without the orchestrator's records: pending context and an untouched constraint look unattempted",
          {e["constraint_id"]: (e["status"], e["reason_code"], e["attempted"]) for e in plain["entries"]
           if e["constraint_id"] in ("C2", "C3")}
          == {"C2": ("NO_ARTIFACT", "pending_context", False), "C3": ("NO_ARTIFACT", "not_processed", False)})
    check("with them: exhausted context and a backend failure are FAILED and attempted, with their reason first; "
          "a critic backend failure after an artifact is NOT_APPROVED critic_backend_failure",
          outcomes == {"C1": ("APPROVED_NOT_EMITTED", None, True), "C2": ("FAILED", "grounding_context_exhausted", True),
                       "C3": ("FAILED", "target_identifier_backend_failure", True),
                       "C4": ("NOT_APPROVED", "critic_backend_failure", True)})
    check("attempt coverage counts them (4/4, it was 2/4); the entry keeps the failure record; plain JSON",
          (report["coverage"]["attempt"], plain["coverage"]["attempt"]) == (1.0, 0.5)
          and report["entries"][1]["execution_failure"]["kind"] == "CONTEXT_ROUNDS_EXHAUSTED"
          and report["entries"][0]["execution_failure"] is None and json.loads(json.dumps(report)) == report)
    check("two failure records for one constraint -> duplicate_constraint_id",
          integrate({**s.state, "constraint_execution_failures": s.state["constraint_execution_failures"] * 2})[
              "integration_error"]["type"] == "duplicate_constraint_id")

    # -- operational errors and independence ---------------------------------------------------------------------
    check("missing constraints or validations -> missing_input",
          error({"constraint_validations": []})[0] == "missing_input" and error({"constraints": []})[0] == "missing_input")
    duplicated = copy.deepcopy(four()[0].state)
    duplicated["constraints"].append(duplicated["constraints"][0])
    check("a constraint id twice -> duplicate_constraint_id", error(duplicated)[0] == "duplicate_constraint_id")
    doubled = copy.deepcopy(four()[0].state)
    doubled["sparql_artifacts"].append(doubled["core_artifacts"][0])
    check("two artifacts for one constraint -> duplicate_artifact", error(doubled)[0] == "duplicate_artifact")
    s, artifacts = four()
    before = copy.deepcopy({k: v for k, v in s.state.items() if k not in ("core_artifacts", "sparql_artifacts",

                                                                          "direct_sparql_synthesis_results")})
    sizes = [len(a["graph"]) for a in artifacts]
    integrate(s.state)
    check("integration mutates no upstream record or artifact",
          {k: v for k, v in s.state.items() if k in before} == before and [len(a["graph"]) for a in artifacts] == sizes)
    for module in (integrator_module, lineage_module):
        tree = ast.parse(open(module.__file__).read())
        imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {
            a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        source = open(module.__file__).read()
        check(f"{os.path.basename(module.__file__)}: no model, prompt, inference, LangGraph, pySHACL or file I/O",
              not any((m == "text2shacl.inference" or m.startswith(("langchain", "text2shacl.inference.prompts", "text2shacl.inference.providers", "text2shacl.inference.context", "text2shacl.inference.models", "text2shacl.inference.policy", "text2shacl.inference.rate_limit",
                                    "langgraph", "pyshacl")) or m.endswith((".utils.shared", ".utils.synthesis")))
                      for m in imported)
              and "open(" not in source and ".serialize(" not in source and "invoke(" not in source)
    check("the empty graph's digest is defined (all zeros)", graph_digest(Graph()) == "0" * 64)
    check("query hashes are SHA-256 of the sh:select text", query_sha256(artifacts[3])
          == hashlib.sha256(query(1).encode("utf-8")).hexdigest() and query_sha256(artifacts[0]) is None)

    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


def artifact_text(artifact):
    return str(next(artifact["graph"].objects(None, URIRef("http://www.w3.org/ns/shacl#select"))))


def logical_or():
    return node("LOGICAL", operator="OR", operands=[card("author", low=1), card("pages", low=1)])


if __name__ == "__main__":
    main()
