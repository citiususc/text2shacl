"""corpus: model-free run states for final artifact selection and integration assembly.

Every artifact comes from the real generators and wrappers (the Core generator, the compiled SPARQL generator,
``build_sparql_artifact`` for SYNTHESIZED_FROM_REQUIREMENT / SYNTHESIZED_FROM_REQUIREMENT / HITL_DRAFT_FALLBACK); the records
around it (validation, critique, correction, draft, grounding, plan, target selection, execution failure) carry what
the Integrator and ``review.contributions`` read. Hand-made graphs appear only where a scenario needs an adversarial
shape no generator writes (shared blank-node labels, a colliding root).

Used by ``tests/integration/workflows/test_final_selection_integration.py`` and ``tests/support/integration_mutations.py``. No model, no network.
"""

from __future__ import annotations
from tests.support.paths import ROOT as TEST_ROOT

import copy
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = str(TEST_ROOT)

from rdflib import RDF, XSD, BNode, Graph, Literal, URIRef  # noqa: E402
from rdflib.namespace import SH  # noqa: E402

import tests.unit.semantic_ir.test_semantic_ir_representability as ir  # noqa: E402
from text2shacl.generation.planning import planner# noqa: E402
from text2shacl.generation import core_generator
from text2shacl.generation.sparql import generator as sparql_generator# noqa: E402
from text2shacl.generation.artifact_lineage import (  # noqa: E402
    artifact_digest,
    correction_version,
    query_sha256,
)
from text2shacl.understanding.grounding.registry_classification import classify  # noqa: E402
from text2shacl.generation.sparql.compiler import (  # noqa: E402
    build_sparql_artifact,
)

EX = ir.EX
NS = "http://example.org/shapes/"
REQUIREMENT = "R1"
BOOK, PERSON = EX + "Book", EX + "Person"
BOOK_TARGET = {"kind": "CLASS", "iri": BOOK}
REGISTRY = ir.REGISTRY
HITL = "HITL_DRAFT_FALLBACK"
DIRECT = "SYNTHESIZED_FROM_REQUIREMENT"


def meaning(expression, cid, focus=BOOK, kind="CLASS"):
    m = ir.meaning(expression, cid)
    m["focus"] = {**m["focus"], "entity_iri": focus, "target_kind": kind}
    return m


def plan_of(expression, cid, preference="AUTO", focus=BOOK, kind="CLASS"):
    m = meaning(expression, cid, focus, kind)
    return planner.plan_constraint(m, classify(m, REGISTRY), REGISTRY, {"implementation_preference": preference}), m


def violation_query(prop, bound, operator="<", datatype="integer"):
    """A SHACL-SPARQL violation query: a value of ``prop`` on the wrong side of ``bound``."""
    return (f"SELECT DISTINCT $this WHERE {{ $this <{EX}{prop}> ?v . "
            f'FILTER(!isNumeric(?v) || ?v {operator} "{bound}"^^<{XSD}{datatype}>) }}')


def missing_query(prop):
    return f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{EX}{prop}> ?v }} }}"


def validation(cid, artifact, status="VALID", assurance="COMPILED_FROM_IR", checks=()):
    return {"constraint_id": cid, "status": status, "assurance": assurance if status != "INVALID" else None,
            "implementation": artifact["implementation"], "generation_mode": artifact["generation_mode"],
            "reason": None, "checks": list(checks), "issues": [], "semantic_case_count": 0,
            "artifact_query_sha256": query_sha256(artifact),
            # The validator binds its verdict to the exact artifact it validated.
            "artifact_digest": artifact_digest(artifact)}


class Case:
    """One run state, built constraint by constraint, in constraint order."""

    KEYS = ("constraints", "constraint_plans", "core_artifacts", "sparql_artifacts",
            "direct_sparql_synthesis_results", "semantic_groundings", "constraint_validations", "constraint_critiques",
            "constraint_corrections", "ontology_target_selections", "hitl_drafts", "constraint_execution_failures")

    def __init__(self):
        self.state = {key: [] for key in self.KEYS}
        self.artifacts = {}

    # -- shared records --------------------------------------------------------------------------------------------
    def _constraint(self, cid, text):
        self.state["constraints"].append({"constraint_id": cid, "source_requirement": text, "text": text,
                                          "logical_operator": None})

    def _selection(self, cid, target, source="selected"):
        self.state["ontology_target_selections"].append({"constraint_id": cid, "selection": {
            "target": {"kind": target["kind"], "uri": target["iri"]}, "source": source}})

    def _grounding(self, cid, status, semantic=None):
        record = {"constraint_id": cid, "status": status}
        if semantic is not None:
            record["semantic_constraint"] = semantic
        self.state["semantic_groundings"].append(record)

    # -- the normal path's routes ----------------------------------------------------------------------------------
    def structured(self, cid, expression, *, preference="AUTO", focus=BOOK, kind="CLASS", status="VALID",
                   assurance="COMPILED_FROM_IR", text="t"):
        """A GROUNDED meaning, planned, compiled (COMPILED_CORE, or COMPILED_SPARQL when not Core-expressible or
        PREFER_SPARQL), validated: approved with the defaults."""
        self._constraint(cid, text)
        plan, semantic = plan_of(expression, cid, preference, focus, kind)
        self._grounding(cid, "GROUNDED", semantic)
        self._selection(cid, plan["target"])
        self.state["constraint_plans"].append({"constraint_id": cid, "status": "PLANNED", "plan": plan,
                                               "skip_reason": None})
        core = plan["implementation"] == "CORE"
        artifact = (core_generator.generate_core_artifact if core else sparql_generator.generate_sparql_artifact)(
            plan, NS, REQUIREMENT)
        self.state["core_artifacts" if core else "sparql_artifacts"].append(artifact)
        self.state["constraint_validations"].append(validation(cid, artifact, status, assurance))
        self.artifacts[cid] = artifact
        self.artifacts[cid + ":ir"] = semantic
        return artifact


    def direct(self, cid, query, *, critique="APPROVED", status="VALID", target=BOOK_TARGET, text="t"):
        """DIRECT_SYNTHESIS_REQUIRED: a synthesized query (SYNTHESIZED_FROM_REQUIREMENT), Validator then Critic."""
        self._constraint(cid, text)
        self._grounding(cid, "DIRECT_SYNTHESIS_REQUIRED")
        self._selection(cid, target)
        self.state["constraint_plans"].append({"constraint_id": cid, "status": "SKIPPED", "plan": None,
                                               "skip_reason": "direct_synthesis_required"})
        artifact = build_sparql_artifact(cid, target, query, DIRECT, [], NS, REQUIREMENT)
        self.state["direct_sparql_synthesis_results"].append({"constraint_id": cid, "status": "GENERATED",
                                                              "artifact": artifact, "target": dict(target)})
        self.state["constraint_validations"].append(validation(cid, artifact, status, "STRUCTURALLY_VERIFIED"))
        self.state["constraint_critiques"].append({"constraint_id": cid, "status": critique,
                                                   "category": "SEMANTIC_MISMATCH" if critique == "REJECTED" else None,
                                                   "trace": {"reevaluated_query_sha256": None}})
        self.artifacts[cid] = artifact
        return artifact

    def correct(self, cid, query, *, approved=True):
        """The Corrector's successor of ``cid``'s artifact, with its lineage; when ``approved`` the revalidation and the
        re-evaluation are about it (an approved successor), else the revalidation rejects it."""
        original = self.artifacts[cid]
        target = next(r for r in [*self.state["direct_sparql_synthesis_results"]]
                      if r["constraint_id"] == cid).get("target") or BOOK_TARGET
        corrected = build_sparql_artifact(cid, target, query, original["generation_mode"], original["planning_reasons"],
                                          NS, REQUIREMENT)
        correction = {
            "constraint_id": cid, "status": "CORRECTED", "artifact": corrected,
            "used_iris": [], "supporting_fact_ids": [],
            "trace": {"correction_of_query_sha256": query_sha256(original),
                      "corrected_query_sha256": query_sha256(corrected),
                      "lineage": [query_sha256(original), query_sha256(corrected)]}}
        self.state["constraint_corrections"].append(correction)
        # (authorized): the revalidation and the re-evaluation name the correction VERSION they judged.
        version = correction_version(correction)
        for record in self.state["constraint_validations"]:
            if record["constraint_id"] == cid:
                record.update(artifact_query_sha256=query_sha256(corrected), artifact_digest=artifact_digest(corrected),
                              correction_version=version, status="VALID" if approved else "INVALID",
                              assurance=record["assurance"] if approved else None)
        for record in self.state["constraint_critiques"]:
            if record["constraint_id"] == cid:
                record.update(status="APPROVED" if approved else "REJECTED", category=None if approved else
                              "SEMANTIC_MISMATCH", trace={"reevaluated_query_sha256": query_sha256(corrected),
                                                          "reevaluated_correction_version": version})
        self.artifacts[cid + ":corrected"] = corrected
        return corrected

    def failed_correction(self, cid):
        self.state["constraint_corrections"].append({"constraint_id": cid, "status": "FAILED", "artifact": None,
                                                     "reason_code": "cannot_satisfy_regression_cases",
                                                     "detail": "no repair", "trace": {}})

    # -- outcomes without a normal-path artifact ------------------------------------------------------------------
    def gap(self, cid, text="t"):
        self._constraint(cid, text)
        self._grounding(cid, "SEMANTIC_GAP")

    def no_constraint(self, cid, text="t"):
        self._constraint(cid, text)
        self._grounding(cid, "NO_CONSTRAINT")

    def operational_failure(self, cid, stage="GROUNDING", reason="grounding_output_invalid", text="t"):
        self._constraint(cid, text)
        self.state["constraint_execution_failures"].append({"constraint_id": cid, "stage": stage,
                                                            "reason_code": reason, "error_type": reason,
                                                            "detail": "operational"})

    # -- the HITL fallback ----------------------------------------------------------------------------------------
    def draft(self, cid, query, *, status="DRAFTED", target=None, outcome=None, constraint_id=None):
        """A HITL_DRAFT_FALLBACK record for ``cid`` (its artifact built for ``constraint_id``, by default ``cid``)."""
        target = target or BOOK_TARGET
        if not any(s["constraint_id"] == cid for s in self.state["ontology_target_selections"]):
            self._selection(cid, target)
        artifact = build_sparql_artifact(constraint_id or cid, target, query, HITL, [], NS, REQUIREMENT)
        self.state["hitl_drafts"].append({
            "constraint_id": cid, "status": status, "generation_mode": HITL,
            "artifact": artifact if status == "DRAFTED" else None, "artifact_valid": status == "DRAFTED",
            "summary": "draft", "uncertainties": [], "reason_code": None if status == "DRAFTED" else "draft_unusable",
            "detail": None, "normal_path_outcome": outcome or {"stage": "GENERATION", "reason_code": "no_artifact",
                                                               "detail": None},
            "trace": {}})
        self.artifacts[cid + ":draft"] = artifact
        return artifact

    def copy(self):
        return copy.deepcopy(self.state)


# -- adversarial hand-made artifacts ---------------------------------------------------------------------------------

def hand_artifact(cid, graph, root, mode="COMPILED_CORE", implementation="CORE"):
    return {"constraint_id": cid, "implementation": implementation, "generation_mode": mode, "graph": graph,
            "root_shape_iri": str(root), "shape_nodes": [{"expression_path": "$", "shape_iri": str(root), "role": "ROOT"}],
            "planning_reasons": []}


def labelled_in_shape(cid, values, label_prefix="b"):
    """A Core shape ``sh:in ( values )`` on ex:status whose blank nodes carry FIXED labels (b0, b1, ...): two such
    artifacts share every blank-node label, the adversarial case for standardizing apart."""
    root = URIRef(f"{NS}{REQUIREMENT}-{cid}")
    graph = Graph()
    prop = BNode(f"{label_prefix}0")
    graph.add((root, RDF.type, SH.NodeShape))
    graph.add((root, SH.targetClass, URIRef(BOOK)))
    graph.add((root, SH.property, prop))
    graph.add((prop, SH.path, URIRef(EX + "status")))
    cells = [BNode(f"{label_prefix}{n + 1}") for n in range(len(values))]
    graph.add((prop, SH["in"], cells[0]))
    for n, (cell, value) in enumerate(zip(cells, values)):
        graph.add((cell, RDF.first, value))
        graph.add((cell, RDF.rest, cells[n + 1] if n + 1 < len(cells) else RDF.nil))
    return hand_artifact(cid, graph, root)


def labelled_or_shape(cid, props, label_prefix="b"):
    """``sh:or ( [sh:property [sh:path p1; sh:minCount 1]] ... )`` with FIXED blank-node labels."""
    root = URIRef(f"{NS}{REQUIREMENT}-{cid}")
    graph = Graph()
    graph.add((root, RDF.type, SH.NodeShape))
    graph.add((root, SH.targetClass, URIRef(BOOK)))
    labels = iter(range(100))
    cells = [BNode(f"{label_prefix}{next(labels)}") for _ in props]
    graph.add((root, SH["or"], cells[0]))
    for n, prop in enumerate(props):
        member, property_shape = BNode(f"{label_prefix}m{n}"), BNode(f"{label_prefix}p{n}")
        graph.add((cells[n], RDF.first, member))
        graph.add((cells[n], RDF.rest, cells[n + 1] if n + 1 < len(cells) else RDF.nil))
        graph.add((member, SH.property, property_shape))
        graph.add((property_shape, SH.path, URIRef(EX + prop)))
        graph.add((property_shape, SH.minCount, Literal(1)))
    return hand_artifact(cid, graph, root)


def labelled_path_shape(cid, kind, label_prefix="b"):
    """A property shape on an inverse path (``^ex:author``) or a sequence path (``( ex:copy ex:limit )``) with FIXED
    blank-node labels, ``sh:minCount 1``."""
    root = URIRef(f"{NS}{REQUIREMENT}-{cid}")
    graph = Graph()
    prop, path = BNode(f"{label_prefix}0"), BNode(f"{label_prefix}1")
    graph.add((root, RDF.type, SH.NodeShape))
    graph.add((root, SH.targetClass, URIRef(BOOK)))
    graph.add((root, SH.property, prop))
    graph.add((prop, SH.path, path))
    graph.add((prop, SH.minCount, Literal(1)))
    if kind == "inverse":
        graph.add((path, SH.inversePath, URIRef(EX + "author")))
    else:
        second = BNode(f"{label_prefix}2")
        graph.add((path, RDF.first, URIRef(EX + "copy")))
        graph.add((path, RDF.rest, second))
        graph.add((second, RDF.first, URIRef(EX + "limit")))
        graph.add((second, RDF.rest, RDF.nil))
    return hand_artifact(cid, graph, root)


def labelled_nested_shape(cid, klass, label_prefix="b"):
    """EVERY_VALUE-like: ``sh:property [ sh:path ex:author ; sh:node [ sh:class klass ] ]`` with FIXED labels."""
    root = URIRef(f"{NS}{REQUIREMENT}-{cid}")
    graph = Graph()
    prop, nested = BNode(f"{label_prefix}0"), BNode(f"{label_prefix}1")
    graph.add((root, RDF.type, SH.NodeShape))
    graph.add((root, SH.targetClass, URIRef(BOOK)))
    graph.add((root, SH.property, prop))
    graph.add((prop, SH.path, URIRef(EX + "author")))
    graph.add((prop, SH.node, nested))
    graph.add((nested, SH["class"], URIRef(klass)))
    return hand_artifact(cid, graph, root)


def literal_shape(cid, label_prefix="b", canonical=True):
    """Literals whose exact form matters: a typed literal ("1"^^xsd:integer; ``canonical=False``: the non-canonical
    "01", which rdflib's Turtle parser canonicalizes, so only digest checks use it), a language-tagged literal and a
    plain string, each in its own property shape (FIXED labels)."""
    root = URIRef(f"{NS}{REQUIREMENT}-{cid}")
    graph = Graph()
    graph.add((root, RDF.type, SH.NodeShape))
    graph.add((root, SH.targetClass, URIRef(BOOK)))
    for n, (prop, value) in enumerate((("edition", Literal("1" if canonical else "01", datatype=XSD.integer, normalize=False)),
                                       ("label", Literal("Livre", lang="fr")), ("code", Literal("X-1")))):
        shape = BNode(f"{label_prefix}{n}")
        graph.add((root, SH.property, shape))
        graph.add((shape, SH.path, URIRef(EX + prop)))
        graph.add((shape, SH.hasValue, value))
    return hand_artifact(cid, graph, root)


def approved_core(case, cid, expression, **options):
    return case.structured(cid, expression, **options)


# -- named scenarios (the corpus) -----------------------------------------------------------------------------------

SELECTION_SCENARIOS = (
    "single_approved", "approved_then_later_draft", "approved_vacuous_core_then_draft", "approved_direct_then_draft",
    "approved_then_failed_correction", "rejected_then_failed_correction", "rejected_then_approved_successor",
    "rejected_then_unapproved_successor", "unapproved_then_admitted_draft", "multiple_unrelated_approved",
    "missing_selected_artifact_body", "wrong_constraint_correction", "wrong_constraint_draft",
    "approved_entry_without_artifact", "duplicate_drafts",
)
GRAPH_COLLISION_SCENARIOS = (
    "root_collision", "blank_node_collision", "rdf_list_in_collision", "rdf_list_or_collision", "inverse_path_collision",
    "sequence_path_collision", "nested_shape_collision", "literal_preservation", "sparql_text_preservation",
    "prefix_binding_conflict",
)
ASSEMBLY_SCENARIOS = (
    "two_sibling_successes", "success_and_gap", "success_and_no_constraint", "success_and_operational_failure",
    "success_and_draft_fallback", "same_target", "same_path", "closed_and_sibling", "subjects_of_target",
    "mixed_generation_modes", "corrected_direct_and_pristine_core", "ordering_permutations",
    "serialization_round_trip", "all_no_constraint",
)
SEMANTIC_SCENARIOS = (
    "cardinality", "datatype", "closed", "every_value", "logical_or", "path_comparison", "direct_sparql",
)
