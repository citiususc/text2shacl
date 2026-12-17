"""A generated artifact becomes a usable final contribution only when it satisfies its route's approval contract.

The approval contract is ``critic_validation.is_approved``, per generation mode: COMPILED_CORE, COMPILED_SPARQL and
COMPILED_SPARQL need a validator pass with COMPILED_removed repair (the Semantic IR is the oracle, no runtime
Critic); SYNTHESIZED_FROM_REQUIREMENT (Direct) needs a validator pass and either the decided IR's cases or a Critic
APPROVED about the very artifact in force. The Integrator applies it (its report's ``approved``); the human-in-the-loop
result (``composition/review.py`` ``contributions``) admits a normal-path artifact only when it is approved and no
later check invalidated it. An artifact that exists but was rejected (Validator, Critic), or whose mandatory check
never completed, with no approved successor, is never a contribution: the constraint is left without one, so
completion (``system._undrafted``) may hand it to HITL_DRAFT_FALLBACK — a separate route with its own admission
(preflight, structural validation, faithfulness floor), always marked as a best-effort proposal — and records why the
normal path stopped (the rejecting stage and code, never "no artifact"). ``REVIEW_REQUIRED`` is orthogonal: an approved
artifact with a material assumption is a REVIEW_REQUIRED contribution.

A   a rejected artifact (Validator) never becomes a contribution, for an IR route and for Direct;
B   an approved artifact with a semantic assumption: REVIEW_REQUIRED, and still the contribution;
C   a rejected original superseded by a corrected, re-approved artifact: only the latter survives;
D   an approved artifact explicitly invalidated by a later check: set aside, recovery proceeds;
E   Direct: Validator VALID, Critic REJECTED (or its output invalid), no approved correction: no contribution, a
    draft requested with the Critic's reason; control: Critic APPROVED, the Direct artifact is the contribution;
F   chemrof-13: the persisted Direct artifact the Critic rejected, the Corrector declined, beside an
    approved COMPILED_CORE artifact — reconstructed from the persisted records at the state the result is built from;
G   a run that stops before integration: the route contract decides, never the artifact's existence;
H   an integration approval is about the very artifact it integrated, never a later replacement.

Scripted end to end where the pipeline can be driven (no provider; the HITL draft fallback's model has no script unless
stated, so a request for a draft is visible as a call); F is state-level (a persisted run cannot be replayed upstream
without its model).

    python tests/integration/workflows/test_unapproved_artifact_admission.py
"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))

from rdflib import Graph  # noqa: E402

from tests.support.workflow import (  # noqa: E402
    AGE_IRIS,
    DIRECT,
    EX,
    EXISTS_QUERY,
    INTERPRETATION,
    STILL_WRONG,
    UNIVERSAL_QUERY,
    Run,
    axis,
    binding,
    cases,
    correction,
    direct,
    review,
)
from tests.integration.workflows.test_approved_artifact_preservation import BOUNDED, OPTIONAL, vacuous_meaning_reaches_planning  # noqa: E402

from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.composition import review_records as review_module# noqa: E402
from text2shacl.generation.artifact_lineage import artifact_digest, query_sha256  # noqa: E402
from text2shacl.workflows.full.workflow import FullWorkflowConfig  # noqa: E402

CHECKS = []
DRAFT_ROLE = system_module.HITL_DRAFT_ROLE
NO_RECOVERY = FullWorkflowConfig(recovery_max_retries=0)


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def contribution(run, cid="C1"):
    return next(c for c in run.details["contributions"] if c["constraint_id"] == cid)


def codes(item):
    return {(r["stage"], r["code"]) for r in item["review_reasons"]}


def draft_outcome(run, cid="C1"):
    drafts = [d for d in run.state.get("hitl_drafts") or [] if d["constraint_id"] == cid]
    return (drafts[0].get("normal_path_outcome") or {}) if drafts else {}


def withheld(run, query, cid="C1"):
    """The normal path's artifact is not a contribution: not included under its route, its query nowhere in the
    document."""
    item = contribution(run, cid)
    return item["generation_mode"] in (None, "HITL_DRAFT_FALLBACK") and query not in (run.result.shape or "")


AUTHOR_ONLY = f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{EX}author> ?a . }} }}"
AUTHOR_ONLY_INTERPRETATION = {
    **INTERPRETATION, "semantic_summary": "A Book conforms when it has an author.",
    "path_bindings": [binding("author", "author")],
    "quantification": [{"role": "author", "kind": "EXISTS", "n": None, "detail": None}],
    "existence_conditions": [{"role": "author", "requirement": "MUST_EXIST", "detail": None}]}
DRAFT = {"status": "DRAFTED", "constraint_id": "C1", "select_query": AUTHOR_ONLY, "used_iris": [EX + "author"],
         "summary": "a book without an author violates", "uncertainties": ["whether an adult author is meant"]}
# A draft HITL_DRAFT_FALLBACK can admit for DIRECT's text: it keeps the requirement's explicit threshold ("over 18"),
# as its admission requires (tests/integration/workflows/test_fallback_admission.py A1); AUTHOR_ONLY drops it and is refused.
ADULT_AUTHOR = (f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{EX}author> ?a . ?a <{EX}age> ?g . "
                f"FILTER(?g > 18) }} }}")
ADULT_DRAFT = {**DRAFT, "select_query": ADULT_AUTHOR, "used_iris": [EX + "author", EX + "age"],
               "summary": "a book with no author over 18 violates"}


# -- A. a rejected artifact is never a contribution --------------------------------------------------------------

def validator_rejection():
    run = Run(DIRECT, config=NO_RECOVERY).script(
        "direct_synthesizer", {**direct(AUTHOR_ONLY, "C1"), "used_iris": [EX + "author"],
                               "interpretation": AUTHOR_ONLY_INTERPRETATION})
    run.go()
    entry, item = run.entry("C1"), contribution(run)
    check("A (Direct): precondition — the Validator rejects it (decided_terms_covered: ex:age left out), not approved",
          entry["generation_mode"] == "SYNTHESIZED_FROM_REQUIREMENT" and entry["validation_status"] == "INVALID"
          and not entry["approved"])
    check("A (Direct): the Validator-rejected artifact is not a contribution", withheld(run, AUTHOR_ONLY))
    check("A (Direct): it is not dropped silently: the Validator's rejection is a review reason of the constraint",
          "VALIDATOR" in {s for s, _ in codes(item)})
    check("A (Direct): the HITL draft fallback is requested for it, with the Validator's reason",
          run.calls(DRAFT_ROLE) == 1 and draft_outcome(run).get("stage") == "VALIDATOR")


# -- B. REVIEW_REQUIRED does not mean unapproved -----------------------------------------------------------------

def review_required_but_approved():
    run = Run(BOUNDED)
    run.go()
    entry = run.entry("C1")
    assumption = {"assumption_id": "SA:C1:1", "constraint_id": "C1", "kind": "TARGET", "gap_id": "G:C1:target"}
    # Only a material Assumption drives REVIEW_REQUIRED; this one is declared material.
    state = {**run.state, "semantic_assumptions": [assumption], "material_assumption_ids": ["SA:C1:1"]}
    immaterial = next(i for i in review_module.contributions({**state, "material_assumption_ids": []})
                      if i["constraint_id"] == "C1")
    items = review_module.contributions(state)
    review_module.compose(items)
    item = next(i for i in items if i["constraint_id"] == "C1")
    check("B: precondition — the COMPILED_CORE artifact is approved by its route (VALID, COMPILED_FROM_IR), no "
          "Critic call", entry["approved"] and entry["assurance"] == "COMPILED_FROM_IR"
          and run.calls("critic_review") == 0 and run.calls("critic_cases") == 0)
    check("B: approved + a material assumption: the contribution is REVIEW_REQUIRED (COMPLETION/semantic_assumption)",
          item["status"] == "REVIEW_REQUIRED" and ("COMPLETION", "semantic_assumption") in codes(item))
    check("B: approved + the same assumption, active but not material: READY, still listed (follow-up)",
          immaterial["status"] == "READY" and immaterial["assumption_ids"] == ["SA:C1:1"]
          and ("COMPLETION", "semantic_assumption") not in codes(immaterial))
    check("B: ... and it is still the approved artifact in force, included",
          item["included"] and item["generation_mode"] == "COMPILED_CORE"
          and item["selected_version"]["version"] == "IN_FORCE" and item["artifact_valid"] is True)
    check("B: completion never drafts over it", system_module._undrafted({**state, "hitl_drafts": []}) == [])


# -- C. a corrected, re-approved artifact supersedes the rejected original ---------------------------------------

def corrected_and_reapproved():
    run = Run(DIRECT).script("direct_synthesizer", direct(UNIVERSAL_QUERY, "C1")) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1")) \
        .script("corrector", correction(EXISTS_QUERY, AGE_IRIS))
    run.go()
    entry, item = run.entry("C1"), contribution(run)
    check("C: precondition — R1 rejected by the Critic, R2 corrected and re-approved",
          entry["approved"] and entry["corrected"] and entry["critique_status"] == "APPROVED")
    check("C: R2, the approved correction in force, is the contribution",
          item["included"] and item["generation_mode"] == "SYNTHESIZED_FROM_REQUIREMENT"
          and item["selected_version"]["version"] == "IN_FORCE"
          and item["selected_version"]["query_sha256"] == entry["lineage"]["corrected_query_sha256"])
    check("C: R1 (the rejected original) does not survive anywhere in the document",
          "FILTER(!(isNumeric(?g)" not in run.result.shape and "FILTER NOT EXISTS" in run.result.shape)
    check("C: no draft requested", run.calls(DRAFT_ROLE) == 0)


# -- D. a later heuristic never sets an approved artifact aside ------------------------------------------------------------------

def explicit_invalidation():
    run = Run(OPTIONAL)
    # The Grounder reads this text as NO_CONSTRAINT; the seam hands planning the pre-vacuous meaning,
    # so the explicit invalidation of an approved artifact keeps being exercised end to end.
    with vacuous_meaning_reaches_planning():
        run.go()
    entry, item = run.entry("C1"), contribution(run)
    outcome = draft_outcome(run)
    check("D: precondition — the vacuous COMPILED_CORE artifact (sh:minCount 0) is approved", entry["approved"])
    # The invalidated artifact is the GROUNDED meaning's structured-route outcome: no draft replaces it.
    check("D: no draft is requested for the approved artifact",
          run.calls(DRAFT_ROLE) == 0 and outcome == {})
    # the completion floor no longer re-judges an approved artifact.
    check("D: the approved artifact stays the contribution under its route",
          item["generation_mode"] == "COMPILED_CORE" and item["included"])
    check("D: no set-aside is recorded", ("COMPLETION", "approved_artifact_invalidated") not in codes(item))


# -- E. Direct: Critic approval is mandatory -----------------------------------------------------------------------

def direct_critic_rejection():
    def rejected():
        return Run(DIRECT, config=NO_RECOVERY).script("direct_synthesizer", direct(UNIVERSAL_QUERY, "C1")) \
            .script("critic_cases", cases("C1")).script("critic_review", review(
                "C1", QUANTIFICATION=axis("QUANTIFICATION", "MISMATCH", detail="every author, not at least one")))

    run = rejected()
    run.go()
    entry, item = run.entry("C1"), contribution(run)
    check("E: precondition — Direct generated, Validator VALID, Critic REJECTED, no correction, not approved",
          entry["generation_mode"] == "SYNTHESIZED_FROM_REQUIREMENT" and entry["validation_status"] == "VALID"
          and entry["critique_status"] == "REJECTED" and not entry["approved"] and not entry["corrected"])
    check("E: the Critic-rejected Direct artifact is not the contribution (only a recovery draft may be included)",
          item["generation_mode"] != "SYNTHESIZED_FROM_REQUIREMENT"
          and (not item["included"] or item["selected_version"]["version"] == "HITL_DRAFT"))
    check("E: withheld — no SYNTHESIZED_FROM_REQUIREMENT contribution, its query nowhere in the document",
          withheld(run, "FILTER(!(isNumeric(?g)"))
    check("E: the Critic's rejection is the constraint's review reason", "CRITIC" in {s for s, _ in codes(item)})
    check("E: recovery may proceed: the HITL draft fallback is requested, told the Critic stopped the normal path",
          run.calls(DRAFT_ROLE) == 1 and draft_outcome(run).get("stage") == "CRITIC"
          and draft_outcome(run).get("reason_code") not in (None, "no_artifact"))

    run = rejected().script(DRAFT_ROLE, ADULT_DRAFT)
    run.go()
    item = contribution(run)
    check("E: with a usable draft, the contribution is the draft — marked HITL_DRAFT_FALLBACK, never the rejected "
          "artifact", item["included"] and item["generation_mode"] == "HITL_DRAFT_FALLBACK"
          and item["selected_version"]["version"] == "HITL_DRAFT" and "FILTER(!(isNumeric(?g)" not in run.result.shape
          and ("HITL_DRAFT_FALLBACK", "hitl_draft") in codes(item) and "CRITIC" in {s for s, _ in codes(item)})

    run = Run(DIRECT, config=FullWorkflowConfig(recovery_max_retries=2)) \
        .script("direct_synthesizer", direct(UNIVERSAL_QUERY, "C1")).script("critic_cases", cases("C1")) \
        .script("critic_review", review("C1")).script("corrector", correction(STILL_WRONG, AGE_IRIS), {
            "status": "FAILED", "constraint_id": "C1", "reason_code": "cannot_satisfy_regression_cases", "detail": "x"})
    run.go()
    entry, item = run.entry("C1"), contribution(run)
    check("E: precondition — corrections exhausted: R1 rejected, R2 still rejected, not approved",
          entry["corrected"] and not entry["approved"] and entry["reason_code"] == "correction_exhausted")
    check("E: neither the original nor the exhausted correction is a contribution",
          withheld(run, "FILTER(!(isNumeric(?g)") and withheld(run, 'FILTER(?h <= "18"'))
    check("E: the draft is told the correction was exhausted",
          (draft_outcome(run).get("stage"), draft_outcome(run).get("reason_code")) == ("CORRECTOR", "correction_exhausted"))

    bad = {"status": "NOT_A_STATUS"}
    run = Run(DIRECT, config=NO_RECOVERY).script("direct_synthesizer", direct(UNIVERSAL_QUERY, "C1")) \
        .script("critic_cases", bad, bad)
    run.go()
    entry, item = run.entry("C1"), contribution(run)
    check("E: precondition — the Critic's output is invalid (its mandatory check never completed), not approved",
          entry["validation_status"] == "VALID" and not entry["approved"]
          and entry["reason_code"] == "critic_output_invalid")
    check("E: an artifact whose mandatory Critic check never completed is not a contribution",
          withheld(run, "FILTER(!(isNumeric(?g)"))
    check("E: the draft is told why: CRITIC/critic_output_invalid",
          (draft_outcome(run).get("stage"), draft_outcome(run).get("reason_code")) == ("CRITIC", "critic_output_invalid"))


def direct_critic_approval():
    run = Run(DIRECT).script("direct_synthesizer", direct(EXISTS_QUERY, "C1")) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1"))
    run.go()
    entry, item = run.entry("C1"), contribution(run)
    check("E control: Direct generated, Validator VALID (STRUCTURALLY_VERIFIED), Critic APPROVED: approved",
          entry["approved"] and entry["validation_status"] == "VALID" and entry["critique_status"] == "APPROVED"
          and entry["assurance"] == "STRUCTURALLY_VERIFIED")
    check("E control: the approved Direct artifact is the contribution, in force, READY",
          item["included"] and item["generation_mode"] == "SYNTHESIZED_FROM_REQUIREMENT"
          and item["selected_version"]["version"] == "IN_FORCE" and item["status"] == "READY" and run.result.valid)
    check("E control: no draft requested", run.calls(DRAFT_ROLE) == 0)


# -- F. chemrof-13, state level -------------------------------------------------------------------------

CHEMROF = "https://w3id.org/chemrof/"
SHAPES = CHEMROF + "shapes/req-77ec83e7781c-"
# The persisted artifacts (trace/artifacts/S000027-C1-artifact.ttl and S000030-C2-artifact.ttl), as written by the run.
CHEMROF_C1_TTL = f"""@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
<{SHAPES}C1> a sh:NodeShape ; sh:and <{SHAPES}C1-and-0> ; sh:targetClass <{CHEMROF}Charged> .
<{SHAPES}C1-and-0> rdf:first <{SHAPES}C1-o0> ; rdf:rest <{SHAPES}C1-and-1> .
<{SHAPES}C1-and-1> rdf:first <{SHAPES}C1-o1> ; rdf:rest () .
<{SHAPES}C1-o0> a sh:PropertyShape ; sh:maxCount 1 ; sh:minCount 0 ; sh:path <{CHEMROF}elemental_charge> .
<{SHAPES}C1-o1> a sh:PropertyShape ; sh:datatype xsd:integer ; sh:path <{CHEMROF}elemental_charge> .
"""
CHEMROF_C2_QUERY = (f"SELECT DISTINCT $this WHERE {{\n  $this <{CHEMROF}elemental_charge> ?val .\n"
                    "  FILTER ( !isLiteral(?val) || datatype(?val) != <http://www.w3.org/2001/XMLSchema#integer> )\n}")
CHEMROF_C2_TTL = f'''@prefix sh: <http://www.w3.org/ns/shacl#> .
<{SHAPES}C2> a sh:NodeShape ; sh:sparql <{SHAPES}C2-sparql> ; sh:targetSubjectsOf <{CHEMROF}elemental_charge> .
<{SHAPES}C2-sparql> a sh:SPARQLConstraint ; sh:select """{CHEMROF_C2_QUERY}""" .
'''


def chemrof_13_state():
    """The records chemrof-13's result was built from (details.json integration_report entries, the persisted
    artifacts, the validation/critique/correction outcomes they report), for C1 (approved COMPILED_CORE) and C2
    (Direct: VALID, STRUCTURALLY_VERIFIED, Critic REJECTED IMPLEMENTATION_DEFECT, Corrector FAILED
    semantics_not_implementable)."""
    core = {"constraint_id": "C1", "implementation": "CORE", "generation_mode": "COMPILED_CORE",
            "graph": Graph().parse(data=CHEMROF_C1_TTL, format="turtle"), "root_shape_iri": SHAPES + "C1",
            "shape_nodes": [{"expression_path": "$", "shape_iri": SHAPES + "C1", "role": "ROOT"},
                            {"expression_path": "$.operands[0]", "shape_iri": SHAPES + "C1-o0", "role": "PROPERTY"},
                            {"expression_path": "$.operands[1]", "shape_iri": SHAPES + "C1-o1", "role": "PROPERTY"}],
            "planning_reasons": []}
    sparql = {"constraint_id": "C2", "implementation": "SPARQL", "generation_mode": "SYNTHESIZED_FROM_REQUIREMENT",
              "graph": Graph().parse(data=CHEMROF_C2_TTL, format="turtle"), "root_shape_iri": SHAPES + "C2",
              "shape_nodes": [{"expression_path": "$", "shape_iri": SHAPES + "C2", "role": "ROOT"}],
              "planning_reasons": []}
    sha = query_sha256(sparql)
    # Every recorded verdict (validation, integration entry) is bound to the exact artifact it judged.
    digests = {"C1": artifact_digest(core), "C2": artifact_digest(sparql)}

    def entry(cid, approved, status, mode, implementation, assurance, critique, category, reason):
        return {"constraint_id": cid, "status": status, "approved": approved, "included": False, "attempted": True,
                "generation_mode": mode, "implementation": implementation, "corrected": False,
                "validation_status": "VALID", "assurance": assurance, "critique_status": critique,
                "failure_category": category, "reason_code": reason, "execution_failure": None,
                "root_shape_iri": SHAPES + cid, "target": None,
                "lineage": {"corrected": False, "original_query_sha256": sha if cid == "C2" else None,
                            "corrected_query_sha256": None, "correction_count": 0},
                "selection_reason": "approved_compiled_core" if approved else None, "artifact_digest": digests[cid]}
    return {
        "constraints": [{"constraint_id": "C1", "text": "Within this structure, you may specify at most one elemental "
                                                         "charge."},
                        {"constraint_id": "C2", "text": "If this property is included, it must be recorded as a whole "
                                                         "number integer that represents the net difference calculated "
                                                         "by subtracting the number of electrons from the number of "
                                                         "protons."}],
        "core_artifacts": [core],
        "direct_sparql_synthesis_results": [{"constraint_id": "C2", "status": "GENERATED", "artifact": sparql}],
        "semantic_groundings": [{"constraint_id": "C1", "status": "GROUNDED"},
                                {"constraint_id": "C2", "status": "DIRECT_SYNTHESIS_REQUIRED"}],
        "constraint_validations": [
            {"constraint_id": "C1", "status": "VALID", "generation_mode": "COMPILED_CORE", "artifact_query_sha256": None,
             "artifact_digest": digests["C1"], "assurance": "COMPILED_FROM_IR", "checks": []},
            {"constraint_id": "C2", "status": "VALID", "generation_mode": "SYNTHESIZED_FROM_REQUIREMENT",
             "artifact_query_sha256": sha, "artifact_digest": digests["C2"], "assurance": "STRUCTURALLY_VERIFIED",
             "checks": []}],
        "constraint_critiques": [{"constraint_id": "C2", "status": "REJECTED", "category": "IMPLEMENTATION_DEFECT",
                                  "reason_code": "failing_cases"}],
        "constraint_corrections": [{"constraint_id": "C2", "status": "FAILED", "artifact": None,
                                    "reason_code": "semantics_not_implementable", "detail": None}],
        "integration_result": {"status": "INCOMPLETE", "report": {"entries": [
            entry("C1", True, "APPROVED_NOT_EMITTED", "COMPILED_CORE", "CORE", "COMPILED_FROM_IR",
                  "NOT_APPLICABLE", None, None),
            entry("C2", False, "NOT_APPROVED", "SYNTHESIZED_FROM_REQUIREMENT", "SPARQL", "STRUCTURALLY_VERIFIED",
                  "REJECTED", "IMPLEMENTATION_DEFECT", "semantics_not_implementable")]}},
        "hitl_drafts": [],
    }


def chemrof_13():
    state = chemrof_13_state()
    items = review_module.contributions(state)
    review_module.compose(items)
    by_id = {i["constraint_id"]: i for i in items}
    c1, c2 = by_id["C1"], by_id["C2"]
    check("F chemrof-13: C1, the approved COMPILED_CORE artifact, stays the contribution (in force, included)",
          c1["included"] and c1["generation_mode"] == "COMPILED_CORE" and c1["selected_version"]["version"] == "IN_FORCE")
    check("F chemrof-13: C2, the Direct artifact the Critic rejected and the Corrector declined, is not a contribution",
          not c2["included"] and c2["artifact"] is None)
    check("F chemrof-13: C2's reasons say why: the Critic's rejection and the Corrector's refusal",
          {("CRITIC", "implementation_defect"), ("CORRECTOR", "semantics_not_implementable")} <= codes(c2))
    needed = dict(system_module._undrafted(state))
    check("F chemrof-13: completion hands C2 (only) to recovery, recording the Corrector's refusal, never 'no artifact'",
          set(needed) == {"C2"}
          and (needed["C2"]["stage"], needed["C2"]["reason_code"]) == ("CORRECTOR", "semantics_not_implementable"))


# -- G. a run that stops before integration -----------------------------------------------------------------------

def without_integration():
    """No integration_result (the run stopped before the integrate node): admission by the same route contract on the
    artifact in force, never by the artifact's existence."""
    approved = Run(DIRECT).script("direct_synthesizer", direct(EXISTS_QUERY, "C1")) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1"))
    approved.go()
    state = {k: v for k, v in approved.state.items() if k != "integration_result"}
    items = review_module.contributions(state)
    review_module.compose(items)
    item = items[0]
    check("G: an artifact its route approved (VALID, Critic APPROVED about it) stays the contribution without an "
          "integration entry: in force, READY", item["included"] and item["selected_version"]["version"] == "IN_FORCE"
          and item["status"] == "READY")
    check("G: ... and completion never drafts over it", system_module._undrafted({**state, "hitl_drafts": []}) == [])

    rejected = Run(DIRECT, config=NO_RECOVERY).script("direct_synthesizer", direct(UNIVERSAL_QUERY, "C1")) \
        .script("critic_cases", cases("C1")).script("critic_review", review(
            "C1", QUANTIFICATION=axis("QUANTIFICATION", "MISMATCH", detail="every author, not at least one")))
    rejected.go()
    state = {k: v for k, v in rejected.state.items() if k != "integration_result"} | {"hitl_drafts": []}
    items = review_module.contributions(state)
    review_module.compose(items)
    check("G: an artifact its route rejected is no contribution without an integration entry either",
          not items[0]["included"] and items[0]["artifact"] is None)
    check("G: ... and completion hands it to recovery", [cid for cid, _ in system_module._undrafted(
        {**state, "hitl_drafts": []})] == ["C1"])

    corrected = Run(DIRECT).script("direct_synthesizer", direct(UNIVERSAL_QUERY, "C1")) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1")) \
        .script("corrector", correction(EXISTS_QUERY, AGE_IRIS))
    corrected.go()
    lineage = corrected.entry("C1")["lineage"]
    state = {k: v for k, v in corrected.state.items() if k != "integration_result"} | {"hitl_drafts": []}
    approving = state["constraint_critiques"][0]
    check("G: a corrected Direct artifact whose approving re-evaluation is about it: admitted without an entry",
          (approving.get("trace") or {}).get("reevaluated_query_sha256") == lineage["corrected_query_sha256"]
          and "C1" in review_module.approved_ids(state))
    stale = {**approving, "trace": {**(approving.get("trace") or {}),
                                    "reevaluated_query_sha256": lineage["original_query_sha256"]}}
    check("G: ... an approving critique about another version never admits the correction in force",
          "C1" not in review_module.approved_ids({**state, "constraint_critiques": [stale]}))


# -- H. an integration approval is about the artifact it integrated ---------------------------------------------

def stale_approval():
    """Recovery installs a correction after integration and the run stops before integrating again: the earlier
    entry's approval is not about the artifact now in force."""
    run = Run(DIRECT).script("direct_synthesizer", direct(EXISTS_QUERY, "C1")) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1"))
    run.go()
    generated = run.state["direct_sparql_synthesis_results"][0]["artifact"]
    graph = Graph()
    for s_, p_, o_ in generated["graph"]:
        graph.add((s_, p_, o_.__class__(str(o_).replace("> \"18\"", "> \"21\"")) if p_.endswith("#select") else o_))
    replacement = {**generated, "graph": graph}
    state = {**run.state, "hitl_drafts": [],
             "constraint_corrections": [{"constraint_id": "C1", "status": "CORRECTED", "artifact": replacement}]}
    check("H: precondition — the integrated artifact was approved, the replacement is a different query",
          run.entry("C1")["approved"] and query_sha256(replacement) != query_sha256(generated))
    items = review_module.contributions(state)
    review_module.compose(items)
    check("H: the replacement is not admitted on the strength of the earlier approval",
          not items[0]["included"] and items[0]["artifact"] is None and "C1" not in review_module.approved_ids(state))
    check("H: ... and completion hands the constraint to recovery",
          [cid for cid, _ in system_module._undrafted(state)] == ["C1"])


def main():
    validator_rejection()
    review_required_but_approved()
    corrected_and_reapproved()
    explicit_invalidation()
    direct_critic_rejection()
    direct_critic_approval()
    chemrof_13()
    without_integration()
    stale_approval()
    failed = len(CHECKS) - sum(CHECKS)
    print(f"{len(CHECKS)} checks, {'all passed' if not failed else f'{failed} FAILED'}")
    assert not failed


if __name__ == "__main__":
    main()
