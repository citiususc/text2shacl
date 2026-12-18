"""The human-in-the-loop result: READY / REVIEW_REQUIRED / FAILED and one shapes.ttl — model-free.

Text2SHACL keeps the admissible SHACL for a knowledge engineer: an approved artifact, or a marked HITL draft — never an
artifact that failed its route's approval (test_unapproved_artifact_admission). READY means only that all automatic
Text2SHACL checks applicable to the result passed and no unresolved issue was detected — never a guarantee of
correctness. REVIEW_REQUIRED keeps a usable document with its reasons; FAILED means there is none.

J-V    a single run: READY, review cases (validator, critic, corrector, profile: the rejected artifact withheld, its
       reason recorded; final validation), the HITL draft fallback, artifact_valid as structure only;
W-AC   ``best_version``, the ordinal choice among the versions a run produced (what it reports, never what it emits);
AD-AN  batches (independent, combined) and the comments that are never RDF.

    python tests/integration/workflows/test_hitl_result.py
"""
from tests.support.private_run import private_run

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from rdflib import BNode, Graph, Literal, URIRef  # noqa: E402
from rdflib.compare import isomorphic  # noqa: E402
from rdflib.namespace import RDF, SH  # noqa: E402

import text2shacl.composition.serializer as serializer_agent_module  # noqa: E402
from text2shacl.workflows import GenerationResult  # noqa: E402
from text2shacl.generation.validation.validator import structural_validation  # noqa: E402
from text2shacl.composition.review_records import best_version  # noqa: E402
from text2shacl.generation.sparql.compiler import build_sparql_artifact  # noqa: E402
from text2shacl.workflows.full.workflow import FullWorkflowConfig  # noqa: E402
from text2shacl.shacl.annotation import annotated_turtle, document_header, status_block  # noqa: E402

CHECKS = []
EX = "http://example.org/lib#"
NS = "http://example.org/shapes/"
DRAFT_QUERY = f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{EX}author> ?a . }} }}"
# A HITL draft DIRECT's text admits: it keeps the explicit "over 18" (tests/integration/workflows/test_fallback_admission.py A1).
ADULT_DRAFT = {"status": "DRAFTED", "constraint_id": "C1", "summary": "a book with no author over 18 violates",
               "uncertainties": [], "used_iris": [EX + "author", EX + "age"],
               "select_query": f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{EX}author> ?a . "
                               f"?a <{EX}age> ?g . FILTER(?g > 18) }} }}"}


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def main():
    contract()
    single()
    draft_fallback()
    structure()
    best_artifact()
    comments()
    batches()
    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


def composed_of(document, internal, iri_map):
    """``document`` is ``internal`` composed: every internal triple under ``iri_map`` is in it, and it adds only
    rdf:type sh:NodeShape / sh:PropertyShape declarations."""
    def mapped(term):
        return URIRef(iri_map.get(str(term), str(term))) if isinstance(term, URIRef) else term
    renamed = {tuple(mapped(t) for t in triple) for triple in internal}
    if any(isinstance(t, BNode) for triple in internal for t in triple):  # blank nodes: compare by isomorphism
        keep = Graph()
        for triple in document:
            if not (triple[1] == RDF.type and triple[2] in (SH.NodeShape, SH.PropertyShape)):
                keep.add(triple)
        target = Graph()
        for triple in renamed:
            if not (triple[1] == RDF.type and triple[2] in (SH.NodeShape, SH.PropertyShape)):
                target.add(triple)
        return isomorphic(keep, target)
    extra = set(document) - renamed
    return renamed <= set(document) and all(p == RDF.type and o in (SH.NodeShape, SH.PropertyShape)
                                            for _, p, o in extra)


def parsed(text):
    return Graph().parse(data=text, format="turtle")


def contributions(run):
    return {c["constraint_id"]: c for c in run.details["contributions"]}


def draft(query=DRAFT_QUERY, used=(EX + "author",)):
    return {"status": "DRAFTED", "constraint_id": "C1", "select_query": query, "used_iris": list(used),
            "summary": "a book without an author violates", "uncertainties": ["whether every author counts"]}


# -- the public contract ------------------------------------------------------------------------------------------

def contract():
    def refused(**kwargs):
        try:
            GenerationResult(**kwargs)
        except ValueError:
            return True
        return False

    check("the invariants hold by construction: valid => READY => complete, structurally usable, no review, a "
          "document; FAILED => no document; REVIEW_REQUIRED => a document; never valid with REVIEW_REQUIRED",
          refused(shape="x", valid=True, status="REVIEW_REQUIRED")
          and refused(shape="x", valid=True, document_complete=False)
          and refused(shape="", valid=True) and refused(shape="x", valid=False, status="FAILED")
          and refused(shape="", valid=False, status="REVIEW_REQUIRED") and refused(shape="x", valid=False,
                                                                                  status="READY"))
    check("allowed: valid=False, REVIEW_REQUIRED, complete or not, with a structurally usable document",
          GenerationResult(shape="x", valid=False, status="REVIEW_REQUIRED", document_complete=True,
                           artifact_valid=True).review_required
          and GenerationResult(shape="x", valid=False, status="REVIEW_REQUIRED", document_complete=False,
                               artifact_valid=True).status == "REVIEW_REQUIRED")
    check("an older system (shape and valid only) is read compatibly: valid -> READY, a document -> "
          "REVIEW_REQUIRED, none -> FAILED",
          [GenerationResult(shape=s, valid=v).status for s, v in (("x", True), ("x", False), ("", False))]
          == ["READY", "REVIEW_REQUIRED", "FAILED"])


# -- J-O: a single run ----------------------------------------------------------------------------------------

def single():
    from tests.support.workflow import (CORE, DIRECT, INTERPRETATION, STILL_WRONG, UNIVERSAL_QUERY, AGE_IRIS,
                                               Run, axis, binding, cases, correction, direct, review)

    run = Run(CORE)
    result = run.go()
    head = result.shape.split("@prefix", 1)[0]
    check("J. all checks pass: READY, valid, a document, artifact_valid, nothing to review, complete; the header "
          "claims only what the checks did (never 'correct' or 'guaranteed')",
          (result.status, result.valid, result.review_required, result.document_complete, result.artifact_valid)
          == ("READY", True, False, True, True) and result.shape
          and "# Text2SHACL DOCUMENT STATUS: READY" in head and "All applicable automatic Text2SHACL checks passed." in head
          and not re.search(r"\b(correct|guarantee|certif)", result.shape, re.IGNORECASE)
          and contributions(run)["C1"]["status"] == "READY")
    # the delivered document is the integrated graph composed (public IRIs, declared
    # PropertyShape types); the comments are still never RDF.
    check("AJ. the comments change neither the graph nor its digest: the parsed shape is the integrated graph, "
          "composed (its triples under the iri_map, plus only shape type declarations)",
          composed_of(parsed(result.shape),
                      parsed(run.state["serialization_result"]["turtle_bytes"].decode("utf-8")),
                      run.details["document_composition"].get("iri_map") or {}))

    def no_budget(*kits):
        return Run(*kits, config=FullWorkflowConfig(recovery_max_retries=0))

    author_only = f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{EX}author> ?a . }} }}"
    interpretation = {**INTERPRETATION, "semantic_summary": "A Book conforms when it has an author.",
                      "path_bindings": [binding("author", "author")],
                      "quantification": [{"role": "author", "kind": "EXISTS", "n": None, "detail": None}],
                      "existence_conditions": [{"role": "author", "requirement": "MUST_EXIST", "detail": None}]}
    # The rejected artifact's recovery: an admissible HITL draft (R4's sh:minCount 1 would drop "over 18": refused).
    run = no_budget(DIRECT).script("direct_synthesizer", {**direct(author_only, "C1"), "used_iris": [EX + "author"],
                                                          "interpretation": interpretation}) \
        .script("hitl_draft_fallback", ADULT_DRAFT)
    result = run.go()
    c1 = contributions(run)["C1"]
    # An artifact that failed its route's approval is never a contribution (test_unapproved_artifact_admission): the
    # constraint goes to recovery, here the HITL draft fallback, and the Validator's rejection is its reason.
    check("K. the validator finds a semantic mismatch (decided_terms_covered: ex:age left out) in a structurally "
          "usable artifact: not valid, never READY, the rejected artifact not a contribution (recovery: a marked HITL "
          "draft), the VALIDATOR reason recorded",
          not result.valid and result.status != "READY" and c1["generation_mode"] in (None, "HITL_DRAFT_FALLBACK")
          and author_only not in (result.shape or "")
          and "VALIDATOR" in {r["stage"] for r in c1["review_reasons"]})
    check("S. artifact_valid does not depend on decided_terms_*: the validation is INVALID, the structure usable",
          run.entry("C1")["validation_status"] == "INVALID" and c1["artifact_valid"] is True)

    run = no_budget(DIRECT).script("direct_synthesizer", direct(UNIVERSAL_QUERY, "C1")) \
        .script("critic_cases", cases("C1")).script("critic_review", review(
            "C1", QUANTIFICATION=axis("QUANTIFICATION", "MISMATCH", detail="every author, not at least one"))) \
        .script("hitl_draft_fallback", ADULT_DRAFT)
    result = run.go()
    c1 = contributions(run)["C1"]
    check("L. the critic REJECTS: the structurally valid artifact is not a contribution (no SYNTHESIZED_FROM_REQUIREMENT "
          "contribution, its query nowhere), the CRITIC reason first",
          result.status != "READY" and "FILTER(!" not in (result.shape or "")
          and c1["generation_mode"] in (None, "HITL_DRAFT_FALLBACK") and c1["review_reasons"][0]["stage"] == "CRITIC")
    check("R. artifact_valid does not depend on the critic: REJECTED, the artifact structurally usable",
          run.entry("C1")["critique_status"] == "REJECTED" and c1["artifact_valid"] is True)
    check("V/AB. a semantic rejection with a correct structure: never READY; what is included is the recovery's marked "
          "draft, never the rejected artifact",
          c1["status"] != "READY" and (not c1["included"] or c1["selected_version"]["version"] == "HITL_DRAFT"))

    refused = {"status": "FAILED", "constraint_id": "C1", "reason_code": "cannot_satisfy_regression_cases",
               "detail": "x"}
    run = Run(DIRECT, config=FullWorkflowConfig(recovery_max_retries=2)) \
        .script("direct_synthesizer", direct(UNIVERSAL_QUERY, "C1")).script("critic_cases", cases("C1")) \
        .script("critic_review", review("C1")).script("corrector", correction(STILL_WRONG, AGE_IRIS), refused)
    result = run.go()
    c1 = contributions(run)["C1"]
    check("M/AC. corrections exhausted (both versions pass the validator, the Critic rejects both): neither version is "
          "a contribution; recovery is told the correction was exhausted",
          result.status != "READY" and c1["generation_mode"] in (None, "HITL_DRAFT_FALLBACK")
          and "FILTER(!" not in (result.shape or "") and 'FILTER(?h <= "18"' not in (result.shape or "")
          and ("CORRECTOR", "correction_exhausted") in {(r["stage"], r["code"]) for r in c1["review_reasons"]})

    from tests.integration.workflows.test_workflow_profile_recovery import MULTILINE, ONE_LINE_QUERY, SYNTH, go, profiles, synthesized
    run = Run(CORE, SYNTH).script("direct_synthesizer", synthesized(ONE_LINE_QUERY, "C2"))
    result = go(run, profiles(MULTILINE), budget=0, synth=["C2"])
    c2 = contributions(run)["C2"]
    # A profile FAIL makes the validation INVALID: the artifact is not approved, so it is no contribution.
    check("N/AA. a profile FAIL no recovery resolves: the artifact is not approved (validation INVALID) and not a "
          "contribution (recovery: a marked HITL draft, the VALIDATOR reason), C1 READY beside it",
          result.status == "REVIEW_REQUIRED" and run.entry("C2")["validation_status"] == "INVALID"
          and not run.entry("C2")["approved"] and c2["generation_mode"] in (None, "HITL_DRAFT_FALLBACK")
          and "VALIDATOR" in {r["stage"] for r in c2["review_reasons"]}
          and contributions(run)["C1"]["status"] == "READY" and result.artifact_valid is True)

    original = serializer_agent_module.serialize_document

    def tampered(*args, **kwargs):
        out = original(*args, **kwargs)
        data = out["turtle_bytes"].replace(b"sh:minCount 1", b"sh:minCount 2")
        import hashlib
        return {**out, "turtle_bytes": data, "byte_sha256": hashlib.sha256(data).hexdigest()}

    serializer_agent_module.serialize_document = tampered
    try:
        run = Run(CORE)
        result = run.go()
    finally:
        serializer_agent_module.serialize_document = original
    check("O. the final validation finds a non-structural problem (the bytes are not the integrated graph): the "
          "approved artifact kept, recomposed (never the tampered bytes), REVIEW_REQUIRED for FINAL_VALIDATION",
          result.status == "REVIEW_REQUIRED" and "sh:minCount 1" in result.shape and "sh:minCount 2" not in result.shape
          and [r["stage"] for r in result.review_reasons] == ["FINAL_VALIDATION"])


# -- P-Q: the HITL draft fallback -------------------------------------------------------------------------------

def draft_fallback():
    from tests.support.workflow import CORE, Run

    bad = {"status": "NOT_A_STATUS"}
    run = Run(CORE, grounder=[bad, bad]).script("hitl_draft_fallback", draft())
    result = run.go()
    c1 = contributions(run)["C1"]
    sent = json.loads(run.models["hitl_draft_fallback"].calls[0][-1].content.split("\n", 1)[1]) \
        if run.calls("hitl_draft_fallback") else {}
    check("P. the grounder fails before any artifact; the HITL draft fallback proposes a structurally usable "
          "query: REVIEW_REQUIRED, a document, complete, generation mode HITL_DRAFT_FALLBACK, marked in its comment",
          (result.status, result.valid, result.document_complete, result.artifact_valid)
          == ("REVIEW_REQUIRED", False, True, True)
          and c1["generation_mode"] == "HITL_DRAFT_FALLBACK" and c1["included"]
          and "# Generation mode: HITL_DRAFT_FALLBACK" in result.shape
          and [r["stage"] for r in c1["review_reasons"]] == ["GROUNDING", "HITL_DRAFT_FALLBACK"])
    check("P. what the fallback received: the requirement, the authoritative target, the verified context and "
          "allowed IRIs, why the normal path stopped — never a decided meaning",
          sent.get("target", {}).get("iri") == EX + "Book" and EX + "author" in sent.get("allowed_iris", [])
          and sent.get("normal_path_outcome", {}).get("reason_code") == "grounding_output_invalid"
          # (authorized): the payload always carries decided_meaning; null here, the Grounder having failed.
          and "decided_meaning" in sent and sent["decided_meaning"] is None
          and "Every Book must have an author" in json.dumps(sent))
    check("P. the normal path is untouched: C1 stays missing from the automatic integration, never validated, "
          "critiqued or corrected; the draft never reaches it",
          run.details["integration_report"]["missing_constraint_ids"] == ["C1"]
          and run.entry("C1")["validation_status"] is None and run.calls("critic_cases") == 0
          and run.calls("corrector") == 0 and run.details["hitl_drafts"][0]["status"] == "DRAFTED")
    run = Run(CORE, grounder=[bad, bad]).script("hitl_draft_fallback", {
        "status": "FAILED", "constraint_id": "C1", "reason_code": "insufficient_verified_evidence", "detail": None})
    result = run.go()
    # a fallback's refusal is no dead end: R4 answers, explicitly, with a real term.
    check("Q. the fallback finds no usable proposal either: R4's explicit best effort, a real Shape to review",
          result.status == "REVIEW_REQUIRED" and "sh:path" in result.shape and result.document_complete is True
          # The R4 draft is reviewed as a draft (its own Review), never an INTERPRETATION Assumption
          and not any(a["kind"] == "INTERPRETATION" for a in run.details["completion"]["assumptions"])
          and [(r["reason_code"], r["source_kind"]) for r in run.details.get("reviews") or []
               if r["kind"] == "INTERPRETATION"] == [("DETERMINISTIC_FALLBACK", "DRAFT")])
    unsafe = draft(f"SELECT DISTINCT $this WHERE {{ $this <{EX}invented> ?x . }}", [EX + "invented"])
    run = Run(CORE, grounder=[bad, bad]).script("hitl_draft_fallback", unsafe, unsafe)
    result = run.go()
    check("Q. a draft naming an IRI outside the verified context is refused (one structured retry, no more); R4 answers",
          result.status == "REVIEW_REQUIRED" and run.calls("hitl_draft_fallback") == 2
          and run.details["hitl_drafts"][0]["trace"]["r3_outcome"] == "draft_unusable"
          and all(iri not in result.shape for iri in unsafe["used_iris"]))


# -- T-U: structural usability ----------------------------------------------------------------------------------

def structure():
    target = {"kind": "CLASS", "iri": EX + "Book"}
    good = build_sparql_artifact("C1", target, DRAFT_QUERY, "HITL_DRAFT_FALLBACK", [], NS, "R1")
    broken = build_sparql_artifact("C1", target, f"SELECT DISTINCT $this WHERE {{ $this <{EX}author> }}",
                                   "HITL_DRAFT_FALLBACK", [], NS, "R1")
    check("T. a SPARQL parse failure: artifact_valid false (sparql_parse); a well-formed query: true",
          structural_validation(good)["usable"] and not structural_validation(broken)["usable"]
          and "sparql_parse" in structural_validation(broken)["failed"])
    graph, root, shape = Graph(), URIRef(NS + "R1-C1"), BNode()
    graph.add((root, RDF.type, SH.NodeShape))
    graph.add((root, SH.targetClass, URIRef(EX + "Book")))
    graph.add((root, SH.property, shape))
    graph.add((shape, SH.path, URIRef(EX + "author")))
    graph.add((shape, SH.minCount, Literal("many")))
    core = {"constraint_id": "C1", "implementation": "CORE", "generation_mode": "COMPILED_CORE", "graph": graph,
            "root_shape_iri": str(root), "shape_nodes": []}
    check("U. a SHACL-SHACL violation (sh:minCount \"many\"): artifact_valid false (meta_shacl)",
          "meta_shacl" in structural_validation(core)["failed"])


# -- W-Z: the best artifact ----------------------------------------------------------------------------------------

def best_artifact():
    def version(n, usable, status):
        return {"artifact": {"n": n}, "version": n, "validation_status": status, "structurally_usable": usable,
                "query_sha256": str(n), "generation_mode": "SYNTHESIZED_FROM_REQUIREMENT"}

    def pick(*candidates):
        best = best_version(list(candidates))
        return best and best["version"]

    check("W. original structurally usable, the correction broken: the original", pick(version(1, True, "INVALID"),
                                                                                     version(2, False, "INVALID")) == 1)
    check("X. original broken, the correction usable: the correction", pick(version(1, False, "INVALID"),
                                                                           version(2, True, "INVALID")) == 2)
    check("Y. original passes the validator, the correction does not: the original",
          pick(version(1, True, "VALID"), version(2, True, "INVALID")) == 1)
    check("Z. the correction passes the validator, the original does not: the correction",
          pick(version(1, True, "INVALID"), version(2, True, "VALID_WITH_WARNINGS")) == 2)
    check("... both equal: the latest (an exhausted correction keeps the best earlier version only when better); "
          "none usable: none (never a broken artifact)",
          pick(version(1, True, "VALID"), version(2, True, "VALID")) == 2
          and best_version([version(1, False, "VALID")]) is None)


# -- AI-AK: comments -------------------------------------------------------------------------------------------

def comments():
    first, second = Graph(), Graph()
    first.add((URIRef(NS + "A"), RDF.type, SH.NodeShape))
    second.add((URIRef(NS + "B"), RDF.type, SH.NodeShape))
    second.add((URIRef(NS + "B"), SH.targetClass, URIRef(EX + "Book")))
    blocks = [(status_block("Constraint C1", "READY"), first),
              (status_block("Constraint C2", "REVIEW_REQUIRED", [{"stage": "CRITIC", "code": "semantic_mismatch"}]),
               second)]
    text = annotated_turtle(blocks, document_header("REVIEW_REQUIRED", any_review=True),
                            {"sh": str(SH), "shape": NS, "ex": EX})
    union = Graph()
    union += first
    union += second
    stripped = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
    check("AI. the comments vanish when parsed: the document parses to the union, with or without its comments",
          isomorphic(parsed(text), union) and isomorphic(parsed(stripped), union)
          and "# Text2SHACL STATUS: REVIEW_REQUIRED" in text and "# Review code: semantic_mismatch" in text)
    check("AK. no metadata triple: no sh:message, sh:severity or Text2SHACL term in the graph — only the contributions'",
          len(parsed(text)) == len(union) and "sh:message" not in text and "sh:severity" not in text
          and "text2shacl:" not in stripped)


# -- AD-AN: batches ----------------------------------------------------------------------------------------------

def batches():
    from tests.integration.batches.test_batch_runs import (AB, PAGES, TMP, item, load, models_for, read)
    from tests.support.workflow import CORE
    from text2shacl.runtime.runs import EXIT_INVALID, EXIT_VALID, execute_run

    def run(name, mode, lines, items, drafts=(), **kwargs):
        models = models_for(*items)
        models["hitl_draft_fallback"].replies += list(drafts)
        return execute_run(load(name, mode, lines, **kwargs), models=models, cwd=TMP)

    outcome = run("hitl-independent", "independent", AB, [(CORE,), "unusable"],
                  drafts=[{**draft(), "select_query": DRAFT_QUERY}])
    a, b = item(outcome, "a"), item(outcome, "b")
    check("AD. independent: a READY, b REVIEW_REQUIRED (its draft) — both items' outputs kept, each its own "
          "shapes.ttl; exit 1 (not every item READY)",
          (a.status, b.status) == ("READY", "REVIEW_REQUIRED") and outcome.exit_code == EXIT_INVALID
          and read(os.path.join(a.directory, "shapes.ttl")) and read(os.path.join(b.directory, "shapes.ttl")))
    result_b = json.loads(read(os.path.join(b.directory, "result.json")))
    check("AH. each contribution in result.json: status, included, artifact_valid, review_reasons (no comment to "
          "parse)", result_b["status"] == "REVIEW_REQUIRED" and result_b["constraints"]
          and {"status", "included", "artifact_valid", "review_reasons"} <= set(result_b["constraints"][0]))

    three = [*AB, {"id": "c", "constraint": CORE["text"]}]
    outcome = run("hitl-combined", "combined", three, [(CORE,), "unusable", (PAGES,)],
                  drafts=[{**draft(), "select_query": DRAFT_QUERY}])
    shapes = read(os.path.join(private_run(outcome.run_directory), "shapes.ttl"))
    check("AE. combined: a READY, b REVIEW_REQUIRED (usable), c READY: one shapes.ttl with all three, b marked; "
          "REVIEW_REQUIRED, not valid, complete, structurally usable",
          [i.status for i in outcome.items] == ["READY", "REVIEW_REQUIRED", "READY"]
          and (outcome.status, outcome.valid, outcome.document_complete) == ("REVIEW_REQUIRED", False, True)
          and outcome.combined["artifact_valid"] is True and outcome.combined["included_items"] == ["a", "b", "c"]
          # one block per public NodeShape, naming its constraints (item/constraint)
          # (final Turtle presentation: one short status line; the constraints in the composition record)
          and "# REVIEW_REQUIRED: HITL draft, not automatically checked; GROUNDING/" in shapes
          and [sorted(g["contributions"]) for g in outcome.combined["document_composition"]["groups"]
               if g["partition"] == "Draft"] == [["b/C1"]]
          and any(sorted(g["contributions"]) == ["a/C1", "c/C1"]
                  for g in outcome.combined["document_composition"]["groups"]))
    union = Graph()
    for item_id in ("a", "b", "c"):
        union += parsed(item(outcome, item_id).result.shape)
    groups = {tuple(g["contributions"]) for g in outcome.combined["document_composition"]["groups"]}
    check("AE. the READY items are exactly their own documents (never regenerated, never altered by b): the "
          "combined graph is the union of the three items' own documents, composed — b's draft in a NodeShape of its "
          "own, never merged into the READY one",
          composed_of(parsed(shapes), union, outcome.combined["document_composition"]["iri_map"])
          and groups == {("a/C1", "c/C1"), ("b/C1",)})

    outcome = run("hitl-combined-missing", "combined", three, [(CORE,), "fail", (PAGES,)],
                  drafts=[{"status": "FAILED", "constraint_id": "C1", "reason_code": "insufficient_verified_evidence",
                           "detail": None}])
    shapes = read(os.path.join(private_run(outcome.run_directory), "shapes.ttl"))
    check("AF. combined: a READY, b FAILED (no usable artifact), c READY: shapes.ttl holds a and c, its header "
          "names b; REVIEW_REQUIRED, not valid, incomplete",
          (outcome.status, outcome.valid, outcome.document_complete) == ("REVIEW_REQUIRED", False, False)
          and outcome.combined["included_items"] == ["a", "c"] and "# No usable SHACL proposal for: item_b" in shapes
          and "# Item b" not in shapes)

    outcome = run("hitl-combined-ready", "combined", AB, [(CORE,), (PAGES,)])
    check("AM. every item READY and the combined checks pass: READY, valid, exit 0",
          (outcome.status, outcome.valid, outcome.exit_code) == ("READY", True, EXIT_VALID))
    outcome = run("hitl-combined-failed", "combined", AB, ["fail", "fail"],
                  drafts=[{"status": "FAILED", "constraint_id": "C1", "reason_code": "insufficient_verified_evidence",
                           "detail": None}] * 2)
    check("AN. no item has a usable contribution: FAILED, no document",
          outcome.status == "FAILED" and read(os.path.join(private_run(outcome.run_directory), "shapes.ttl")) == ""
          and not outcome.valid)

    from text2shacl.runtime.batch_runs import BatchItemResult, CombinedRun
    config = load("hitl-broken", "combined", AB)
    good = GenerationResult(shape=read(os.path.join(item(run("hitl-good", "independent", [AB[0]], [(CORE,)]), "a")
                                                    .directory, "shapes.ttl")), valid=True)
    broken = GenerationResult(shape="this is not ( turtle", valid=False, status="REVIEW_REQUIRED")
    items = [BatchItemResult("a", 1, "a", "READY", TMP, good), BatchItemResult("b", 2, "b", "REVIEW_REQUIRED", TMP,
                                                                                 broken)]
    combined = CombinedRun(config, TMP, "hitl-broken", items, {})
    record = {"terminal": {"reason": "item_not_ready"}}
    text = combined._review_document(record)
    check("AG. a structurally unusable item never breaks the combined document: left out, the rest still parses",
          record["included_items"] == ["a"] and record["excluded_items"] == ["b"] and len(parsed(text)) > 0
          and "# - item_b" in text)


if __name__ == "__main__":
    main()
