"""The human-in-the-loop result: one shapes.ttl, each constraint's status, and why to review it.

Text2SHACL helps a knowledge engineer. Its result carries the admissible SHACL
contributions the run produced as one document, and says of every top-level
constraint — and of the document — one of three statuses:

* READY: all automatic Text2SHACL checks applicable to it passed and no unresolved
  issue was detected. Not a guarantee of correctness: a knowledge engineer may
  review and modify any generated shape, READY included;
* REVIEW_REQUIRED: an admissible contribution exists, but it needs explicit
  human attention: a material assumption, a document-level check, or a HITL
  draft (the reasons say which, machine-readably). REVIEW_REQUIRED never means
  "an implementation that failed approval, emitted anyway";
* FAILED: no admissible contribution exists.

A constraint the Semantic Grounder decided NO_CONSTRAINT (a valid
statement with nothing to enforce — a pure permission, an open shape) has the
contribution status NO_CONSTRAINT: no artifact is expected, it is no failure,
it is not listed as missing and it never asks for a HITL draft.

Admissible: a normal-path artifact only when it satisfies its route's approval
contract (``approved_in_force``); a HITL draft
only through its own route's admission (``HITL_DRAFT_FALLBACK``,
``hitl_draft_fallback.draft_admission``: preflight, structural validation,
faithfulness floor, the decided target, authorized terms, every explicit
threshold kept — the floor, target and thresholds checked again here), always
marked as a best-effort proposal. An artifact's existence, structural usability or validator pass alone
never makes it a contribution: a rejected artifact with no approved successor
leaves its constraint without one, and the reasons say which check rejected it.

Pure and deterministic, no model. It never generates, corrects or revalidates:
it reads what the run recorded and

* selects each constraint's contribution (``contributions``): an
  approved artifact in force as it is (READY, or REVIEW_REQUIRED for an
  assumption or a document check) — whatever exists later: a draft, a failed
  correction or an unapproved successor never replaces it, and no heuristic
  re-judges it once its route approved it; otherwise a usable HITL draft;
  otherwise none (FAILED). A correction supersedes its predecessor only as the
  artifact in force with its own approval (lineage checked by the Integrator).
  Each contribution says why (``selection``: source, reason, lineage, the
  excluded candidates and why). A state that contradicts itself — another
  constraint's artifact, an artifact without a graph, an integrated approval
  whose artifact is gone, two records for one constraint — is an explicit
  inconsistency (an INTEGRATION reason, or IntegrationFailure for duplicates),
  never a selection and never a reason to draft;
* composes them in constraint order — READY contributions first, so a
  REVIEW_REQUIRED one can never replace or alter a READY one: a review
  contribution that would share a generated IRI with an included one is left
  out (FAILED, ``shape_iri_collision``);
* writes one Turtle document with comments around each contribution. Comments
  are not RDF: parsing the document gives exactly the composed graph (checked
  here), so neither the graph nor its digest changes. No sh:message, no
  sh:severity, no annotation triple.
"""

from __future__ import annotations

import hashlib
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

from rdflib import Graph, URIRef

from text2shacl.text.bounds import clip_prose
from text2shacl.generation.validation.validator import (
    structural_validation,
    structurally_usable,
)
from text2shacl.composition.integrator import (
    IntegrationFailure,
    generated_artifacts,
    owned_iris,
    selection_reason,
    standardize_apart,
)
from text2shacl.generation.artifact_lineage import (
    ARTIFACT_IDENTITY_MISMATCH,
    admitted_direct_feature,
    approval_binding,
    artifact_digest,
    artifact_problem,
    correction_version,
    effective_artifact,
    graph_digest,
    query_sha256,
)
from text2shacl.generation.critic.validation import CRITIC_REVIEWED_MODES, is_approved
from text2shacl.composition.serialization import closed_prefix_map
from text2shacl.shacl.target_specs import shacl_target_predicate
from text2shacl.shacl.targets import TARGET_PREDICATES
from text2shacl.understanding.grounding.semantic_completion import OMITTED_SEMANTICS_ORIGINS, faithfulness_floor as _floor, no_synthetic_terms, \
    unpreserved_thresholds, vacuous_target


def faithfulness_floor(artifact, *, allow_vacuous_target=False) -> bool:
    """What counts as a contribution: the floor, and no reserved or placeholder term anywhere in the Shape."""
    return bool(artifact) and _floor(artifact, allow_vacuous_target=allow_vacuous_target) and no_synthetic_terms(artifact["graph"])
from text2shacl.shacl.annotation import annotated_turtle, composed_header, document_header, status_block
from text2shacl.shacl.profiles import meta_results

READY, REVIEW_REQUIRED, FAILED = "READY", "REVIEW_REQUIRED", "FAILED"
NO_CONSTRAINT = "NO_CONSTRAINT"
_VALID = ("VALID", "VALID_WITH_WARNINGS")
_DETAIL_LIMIT = 300


def review_reason(stage: str, code: str, detail: Optional[str] = None) -> dict:
    return {"stage": stage, "code": code, "detail": clip_prose(detail or "", _DETAIL_LIMIT) or None}


# -- each constraint: its contribution ------------------------------------------------------------------------

def iri_safe(record) -> bool:
    """A recorded IRI safety failure disqualifies this artifact version."""
    return record.get("iri_safe") is not False and not any(
        check.get("layer") == "IRI_SAFETY" and check.get("status") == "FAIL"
        for check in record.get("checks") or ())


def approved_in_force(entry: Optional[dict], in_force, validation, critique, corrected: bool, *,
                      correction=None) -> bool:
    """Whether the artifact in force satisfies its route's approval contract: the only way a normal-path artifact
    becomes a contribution. The Integrator's decision (its report entry's ``approved``) when it integrated the
    constraint; otherwise — the run stopped before integration — the same contract, ``critic_validation.is_approved``
    per generation mode, on a validation (and, for a SYNTHESIZED_FROM_REQUIREMENT artifact, an approving critique)
    about this very artifact, as the Integrator checks it. Existence, structural usability or a validator pass alone
    never approve."""
    if in_force is None or artifact_problem(in_force, in_force.get("constraint_id"), rooted=True):
        return False
    validation, sha = validation or {}, query_sha256(in_force)
    if entry is not None:
        # The entry's approval is about the artifact it integrated: a later correction or route change (recovery
        # after integration, the run stopped before integrating again) is never approved by it.
        # and it is bound to the exact artifact (the entry's artifact_digest, which the Integrator verified
        # against the Validator's): mode, lineage and input never stand in for the artifact itself.
        return _about(entry, in_force, corrected) and bool(entry.get("approved")) \
            and approval_binding(entry.get("artifact_digest"), in_force, corrected=corrected) is None
    if validation.get("generation_mode") != in_force["generation_mode"] or validation.get("artifact_query_sha256") != sha:
        return False
    # A corrected artifact's verdicts are about its exact correction version (interpretation included).
    version = correction_version(correction) if corrected else None
    if corrected and validation.get("correction_version") != version:
        return False
    if not is_approved(validation, critique) or approval_binding(validation.get("artifact_digest"), in_force,
                                                                 corrected=corrected) is not None:
        return False
    if in_force["generation_mode"] in CRITIC_REVIEWED_MODES:
        trace = (critique or {}).get("trace") or {}
        reevaluated = trace.get("reevaluated_query_sha256")
        return (reevaluated == sha and trace.get("reevaluated_correction_version") == version) if corrected \
            else reevaluated in (None, sha)
    return True


def _about(entry: dict, in_force, corrected: bool) -> bool:
    """Whether an integration entry claims, by mode and lineage, to be about the artifact in force."""
    lineage = entry.get("lineage") or {}
    about = lineage.get("corrected_query_sha256") if lineage.get("corrected") else lineage.get("original_query_sha256")
    return entry.get("generation_mode") == in_force["generation_mode"] and bool(lineage.get("corrected")) == corrected \
        and about == query_sha256(in_force)


def identity_mismatch(entry: Optional[dict], validation: Optional[dict], in_force, corrected: bool) -> bool:
    """An approving record that claims, by mode and lineage, to be about the artifact in force, but is bound
    to another graph (its artifact_digest differs) — the artifact changed after it was judged. An inconsistency, never
    an approval and never a stale record awaiting recovery (a stale one is about another lineage step)."""
    if in_force is None:
        return False
    claims = []
    if entry is not None and entry.get("approved") and _about(entry, in_force, corrected):
        claims.append(entry.get("artifact_digest"))
    if validation and validation.get("status") in _VALID and validation.get("generation_mode") == \
            in_force["generation_mode"] and validation.get("artifact_query_sha256") == query_sha256(in_force):
        claims.append(validation.get("artifact_digest"))
    return any(digest is not None and approval_binding(digest, in_force, corrected=corrected)
               == ARTIFACT_IDENTITY_MISMATCH for digest in claims)


def best_version(candidates: Sequence[dict]) -> Optional[dict]:
    """The best structurally usable candidate, or None. A candidate is
    ``{"artifact", "version", "validation_status", "structurally_usable"}``
    (later versions have higher numbers). Deterministic and ordinal, no score:
    structurally usable first (never a broken one); among those, one that
    passed the full validator; among those, the latest version. It describes
    what a run produced, never what it may emit: a version is a contribution
    only when approved (``approved_in_force``). ``contributions`` uses it to
    tell an unapproved but structurally usable artifact from a broken one."""
    usable = [c for c in candidates if c["structurally_usable"] and iri_safe(c)]
    if not usable:
        return None
    return max(usable, key=lambda c: (c["validation_status"] in _VALID, c["version"]))


def _candidates(cid: str, state, in_force, validation) -> List[dict]:
    """Every version of ``cid`` the run validated, and the artifact in force with
    its latest validation; structural usability from the validation record, or
    checked here (``structural_validation``) when a record has none."""
    found = [dict(v) for v in state.get("artifact_versions") or [] if v["constraint_id"] == cid]
    if in_force is not None:
        sha = query_sha256(in_force)
        status = (validation or {}).get("status") \
            if (validation or {}).get("artifact_query_sha256") in (None, sha) else None
        latest = [c for c in found if c["query_sha256"] == sha and c["generation_mode"] == in_force["generation_mode"]]
        if latest:
            latest[-1]["validation_status"] = status or latest[-1]["validation_status"]
            if status:
                latest[-1]["iri_safe"] = iri_safe(validation)
        else:
            found.append({"constraint_id": cid, "version": len(found) + 1, "artifact": in_force, "query_sha256": sha,
                          "generation_mode": in_force["generation_mode"], "validation_status": status,
                          "structurally_usable": structurally_usable(validation) if status else None,
                          "iri_safe": iri_safe(validation or {}) if status else True})
    for candidate in found:
        if candidate["structurally_usable"] is None:
            candidate["structurally_usable"] = structural_validation(candidate["artifact"])["usable"]
    return found


# An approved artifact whose own validation record says its IRI safety failed: a state that contradicts itself
# (approval requires a VALID validation, and an IRI safety failure makes it INVALID). It is left out — never emitted
# unsafe — and, being approved, never replaced by a draft.
APPROVED_ARTIFACT_INVALIDATED = "approved_artifact_invalidated"
# A state the selection cannot read as one artifact per constraint (never a selection, never a draft's cue).
SELECTION_INCONSISTENCIES = ("missing_selected_artifact", "artifact_constraint_mismatch", "invalid_artifact_graph",
                             "artifact_identity_mismatch")


def _unsafe(validation) -> Optional[dict]:
    """The review reason for an approved artifact whose validation records an IRI safety failure, or None. Approval
    is the authority on everything else: no later heuristic (the completion floor included) re-judges an approved
    artifact — the floor is the admission of a draft, never a check on an approved one."""
    if not iri_safe(validation or {}):
        return review_reason("COMPLETION", APPROVED_ARTIFACT_INVALIDATED, "iri_safety: the validator's IRI safety layer failed")
    return None


def inconsistency(item: dict) -> Optional[str]:
    """The selection inconsistency a contribution records (``SELECTION_INCONSISTENCIES``), or None."""
    return (item.get("selection") or {}).get("inconsistency")


def _strict(items, what: str) -> Dict[str, dict]:
    """One record per constraint, or IntegrationFailure: a duplicate is never resolved by list or dictionary order."""
    indexed: Dict[str, dict] = {}
    for item in items or []:
        if item["constraint_id"] in indexed:
            raise IntegrationFailure(f"duplicate_{what}" if what == "draft" else "duplicate_constraint_id",
                                     f"two {what} records for one constraint", item["constraint_id"])
        indexed[item["constraint_id"]] = item
    return indexed


def _records(state) -> Dict[str, Dict[str, dict]]:
    return {key: _strict(state.get(key), what) for key, what in (
        ("constraint_validations", "validation"), ("constraint_critiques", "critique"),
        ("constraint_corrections", "correction"), ("hitl_drafts", "draft"))}


def _review_reasons(entry: dict, validation, critique, correction, invalidated: Sequence[dict] = ()) -> List[dict]:
    """Why a constraint needs review, from the run's own diagnostics: why its approved
    artifact was set aside, where it stopped, its validator failures, its critique,
    its correction, its profiles."""
    reasons = list(invalidated)
    failure = entry.get("execution_failure")
    if failure:
        reasons.append(review_reason(failure.get("stage") or "EXECUTION", failure.get("reason_code") or "stopped",
                               failure.get("detail")))
    if (validation or {}).get("status") == "INVALID":
        failing = [c for c in validation.get("checks") or () if c["status"] == "FAIL"]
        for check in failing:  # Every failing check is a reason (never the first five only)
            reasons.append(review_reason("VALIDATOR", check["code"], check.get("detail")))
    profile = (validation or {}).get("profile_validation") or {}
    if profile.get("status") == "FAIL":
        reasons.append(review_reason("SHACL_PROFILE", "shacl_profile_violation", f"{len(profile.get('violations') or [])} "
                                                                            f"violation(s)"))
    if (critique or {}).get("status") == "REJECTED":
        reasons.append(review_reason("CRITIC", str(critique.get("category") or "rejected").lower(),
                               critique.get("reason_code") or critique.get("detail")))
    if (correction or {}).get("status") == "FAILED" and not (correction or {}).get("artifact"):
        reasons.append(review_reason("CORRECTOR", correction.get("reason_code") or "correction_failed",
                               correction.get("detail")))
    code = entry.get("reason_code")
    if code and not any(r["code"] == code for r in reasons):
        reasons.append(review_reason(_STAGES.get(code, "AUTOMATIC_CHECKS"), code))
    return reasons or [review_reason("AUTOMATIC_CHECKS", "not_approved")]


# Where an integration reason code comes from (the stage a reviewer looks at).
_STAGES = {"approval_not_bound": "VALIDATOR", "correction_exhausted": "CORRECTOR", "correction_failed": "CORRECTOR", "validation_failed": "VALIDATOR",
           "not_validated": "VALIDATOR", "not_semantically_verified": "VALIDATOR", "not_criticised": "CRITIC",
           "critique_requires_context": "CRITIC", "semantic_mismatch": "CRITIC", "implementation_defect": "CRITIC",
           "critic_output_invalid": "CRITIC", "insufficient_evidence": "CRITIC",
           "insufficient_behavioral_coverage": "CRITIC", "semantics_not_implementable": "CORRECTOR",
           "cannot_satisfy_regression_cases": "CORRECTOR", "correction_requires_new_evidence": "CORRECTOR",
           "pending_context": "CONTEXT", "generation_failed": "GENERATION",
           "grounding_output_invalid": "GROUNDING",
           # The orchestrator's stops before generation.
           "grounding_no_target": "GROUNDING", "grounding_unauthorized_term": "GROUNDING",
           "linking_runner_failure": "LINKING", "linking_output_invalid": "LINKING",
           "target_selection_runner_failure": "TARGET_SELECTION", "target_selection_output_invalid": "TARGET_SELECTION"}


def _integration_entries(state) -> Dict[str, dict]:
    return {e["constraint_id"]: e for e in ((state.get("integration_result") or {}).get("report") or {}).get("entries") or []}


def approved_ids(state) -> set:
    """The top-level constraints whose artifact in force satisfies its route's approval contract
    (``approved_in_force``): the only normal-path artifacts that may become contributions."""
    entries = _integration_entries(state)
    generated = generated_artifacts(state)  # first, as the Integrator: two artifacts of one constraint are refused
    by_id = _records(state)
    found = set()
    for constraint in state.get("constraints") or []:
        cid = constraint["constraint_id"]
        correction = by_id["constraint_corrections"].get(cid)
        corrected = bool((correction or {}).get("artifact"))
        in_force = effective_artifact(generated.get(cid), correction if corrected else None)
        if artifact_problem(in_force, cid):
            continue  # another constraint's artifact, or one without a graph, is never this constraint's approval
        if approved_in_force(entries.get(cid), in_force, by_id["constraint_validations"].get(cid),
                             by_id["constraint_critiques"].get(cid), corrected, correction=correction):
            found.add(cid)
    return found


def reason_stage(code: str) -> str:
    """The stage a reviewer looks at for an integration reason code."""
    return _STAGES.get(code, "AUTOMATIC_CHECKS")


def contributions(state, document_owners: Mapping[str, List[dict]] = None) -> List[dict]:
    """Each top-level constraint's contribution, in constraint order:
    ``{constraint_id, status, included (set by ``compose``), artifact_valid,
    generation_mode, root_shape_iri, review_reasons, selected_version,
    selection, artifact}``. ``document_owners``: constraint id -> document-level reasons
    it owns (its approved artifact is then REVIEW_REQUIRED).

    The selected-artifact contract, per constraint, decided on recorded approval and lineage only — never
    on order, timestamps, generation mode or any evaluation material:

    1. NO_CONSTRAINT: no artifact expected, none selected;
    2. a state that contradicts itself (``SELECTION_INCONSISTENCIES``): none selected, the inconsistency recorded;
    3. the artifact in force when it satisfies its route's approval contract (``approved_in_force``) — the generated
       artifact, or the correction that superseded it through its lineage: selected; every other candidate (a draft,
       a superseded predecessor) is excluded and says why;
    4. otherwise a HITL draft through its own admission: selected, marked HITL_DRAFT_FALLBACK;
    5. otherwise none.

    Duplicated records for one constraint raise IntegrationFailure (``_strict``)."""
    entries = _integration_entries(state)
    admitted = approved_ids(state)
    by_id = {**_records(state), "ontology_target_selections": {
        item["constraint_id"]: item for item in state.get("ontology_target_selections") or []}}
    generated = generated_artifacts(state)
    drafts = by_id["hitl_drafts"]
    groundings = {g["constraint_id"]: g for g in state.get("semantic_groundings") or []}
    document_owners = document_owners or {}
    found = []
    for constraint in state.get("constraints") or []:
        cid = constraint["constraint_id"]
        if (groundings.get(cid) or {}).get("status") == "NO_CONSTRAINT" and cid not in admitted \
                and cid not in generated and cid not in drafts:
            # nothing to enforce, by decision — no contribution expected, no failure, no review reason.
            found.append({"assumption_ids": [], "completion_mode": "NORMAL", "constraint_id": cid,
                          "status": NO_CONSTRAINT, "included": False, "artifact_valid": None, "generation_mode": None,
                          "root_shape_iri": None, "review_reasons": [], "selected_version": None,
                          "selection": _selection(None, "no_constraint"), "artifact": None})
            continue
        entry = entries.get(cid) or {"approved": False, "reason_code": "not_integrated"}
        validation, critique = by_id["constraint_validations"].get(cid), by_id["constraint_critiques"].get(cid)
        correction = by_id["constraint_corrections"].get(cid)
        corrected = bool((correction or {}).get("artifact"))
        in_force = effective_artifact(generated.get(cid), correction if corrected else None)
        draft = drafts.get(cid)
        assumptions = [a["assumption_id"] for a in state.get("semantic_assumptions") or [] if a["constraint_id"] == cid]
        # Only a material Assumption makes this contribution best effort / a reason for review (an immaterial
        # one stays active and listed). Before materiality is computed, every active one counts.
        material_ids = state.get("material_assumption_ids")
        material = assumptions if material_ids is None else [a for a in assumptions if a in set(material_ids)]
        # a material Assumption the uncertainty policy accepted is a
        # provisional decision — still best effort, but no reason for review (the same predicate as the run's status).
        accepted = set(state.get("accepted_assumption_ids") or ())
        pending = [a for a in material if a not in accepted]
        clarified = any(c.get("constraint_id") in (None, cid) and c["clarification_id"] in
                        (state.get("used_clarification_ids") or []) for c in state.get("semantic_clarifications") or [])
        item = {"assumption_ids": assumptions, "completion_mode": "BEST_EFFORT" if material else "CLARIFIED" if clarified else "NORMAL",
                "constraint_id": cid, "status": FAILED, "included": False, "artifact_valid": None,
                "generation_mode": None, "root_shape_iri": None, "review_reasons": [], "selected_version": None,
                "selection": _selection(None, None), "artifact": None}
        lineage = {"original_query_sha256": query_sha256(generated.get(cid)) if not artifact_problem(generated.get(cid), cid) else None,
                   "corrected_query_sha256": query_sha256(in_force) if corrected and not artifact_problem(in_force, cid) else None}
        # A state that contradicts itself is never a selection, and never a reason to draft.
        problem = artifact_problem(in_force, cid) or (artifact_problem(draft.get("artifact"), cid) if draft else None)
        if problem is None and entry.get("approved") and in_force is None:
            problem = "missing_selected_artifact"  # the Integrator approved an artifact the state no longer holds
        if problem is None and identity_mismatch(entries.get(cid), validation, in_force, corrected):
            problem = ARTIFACT_IDENTITY_MISMATCH  # the artifact changed after its approval: never inherits it
        if problem:
            found.append({**item, "review_reasons": [review_reason("INTEGRATION", problem, "the state does not hold "
                                                                   "exactly one artifact of this constraint")],
                          "selection": _selection(None, None, inconsistency=problem)})
            continue
        # A configured target stays where the caller put it; its vacuity is a reason for review (not an assumption).
        configured = ((by_id["ontology_target_selections"].get(cid) or {}).get("selection") or {}).get("source") == "configured"
        approved = cid in admitted
        # An approved artifact in force is the selection. Only a self-contradicting record (an IRI safety failure on
        # its own validation) leaves it out — and, approved, it is never replaced by a draft.
        set_aside = _unsafe(validation) if approved else None
        superseded = [{"candidate": "GENERATED", "reason": "superseded",
                       "query_sha256": lineage["original_query_sha256"]}] if corrected else []
        failed_correction = [{"candidate": "CORRECTION", "reason": "failed_correction"}] \
            if (correction or {}).get("status") == "FAILED" and not corrected else []
        if approved and set_aside is None:
            owned = list(document_owners.get(cid) or [])
            # an omitted mention is missing semantics, not an uncertain decision.
            # Its reason says so (unrepresented_mention); semantic_assumption is kept for the decisions Text2SHACL took.
            omitted = {a["assumption_id"] for a in state.get("semantic_assumptions") or []
                       if (a.get("basis") or {}).get("origin") in OMITTED_SEMANTICS_ORIGINS}
            if [a for a in pending if a not in omitted]:
                owned.append(review_reason("COMPLETION", "semantic_assumption"))
            if [a for a in pending if a in omitted]:
                owned.append(review_reason("COMPLETION", "unrepresented_mention"))
            # What was an Assumption and is not one still keeps this contribution for review: its configured
            # target makes the decided reading vacuous; the Linker failed with no exact match (operational).
            grounding = groundings.get(cid) or {}
            if configured and grounding.get("status") in ("GROUNDED", "DIRECT_SYNTHESIS_REQUIRED") \
                    and vacuous_target(grounding["semantic_constraint"]):
                owned.append(review_reason("COMPLETION", "vacuous_configured_target"))
            if any(d["constraint_id"] == cid and not d["terms"] for d in state.get("linker_degradations") or []):
                owned.append(review_reason("LINKING", "linker_degraded_no_term"))
            losers = superseded + failed_correction + (
                [{"candidate": "HITL_DRAFT", "reason": "approved_artifact_in_force"}] if draft is not None else [])
            found.append({**item, "status": REVIEW_REQUIRED if owned else READY, "artifact": in_force,
                          "artifact_valid": True, "generation_mode": in_force["generation_mode"],
                          "root_shape_iri": in_force["root_shape_iri"], "review_reasons": owned,
                          "selected_version": {"version": "IN_FORCE", "query_sha256": query_sha256(in_force),
                                               "corrected": bool(entry.get("corrected")) or corrected,
                                               "validation_status": (validation or {}).get("status")},
                          "selection": _selection("NORMAL_PATH", entry.get("selection_reason")
                                                  or selection_reason(in_force, corrected), lineage,
                                                  losers, approval="INTEGRATION" if cid in entries else "ROUTE_CONTRACT",
                                                  artifact=in_force, corrected=corrected, grounding=groundings.get(cid))})
            continue
        if set_aside is not None:
            found.append({**item, "review_reasons": [set_aside], "artifact_valid": False,
                          "selection": _selection(None, None, lineage, superseded + [
                              {"candidate": "IN_FORCE", "reason": "approved_artifact_unsafe"}] + (
                              [{"candidate": "HITL_DRAFT", "reason": "approved_artifact_in_force"}] if draft else []))})
            continue
        # Not approved: no version of the normal path is a contribution, however usable its structure — a rejected
        # artifact never becomes one. Only a HITL draft, through its own admission, may be.
        rejected = superseded + failed_correction + (
            [{"candidate": "IN_FORCE", "reason": "unapproved", "query_sha256": query_sha256(in_force)}] if in_force else [])
        refusal = _draft_refusal(draft, constraint, by_id["ontology_target_selections"].get(cid), configured) \
            if draft is not None else None
        if draft is not None and refusal is None:
            outcome = draft.get("normal_path_outcome") or {}
            # A draft is a best-effort contribution by nature (no longer because of an Assumption it carries).
            found.append({**item, "status": REVIEW_REQUIRED, "completion_mode": "BEST_EFFORT",
                          "artifact": draft["artifact"], "artifact_valid": True,
                          "generation_mode": draft["generation_mode"],
                          "root_shape_iri": draft["artifact"]["root_shape_iri"],
                          "review_reasons": [review_reason(outcome.get("stage") or "GROUNDING",
                                                     outcome.get("reason_code") or "no_artifact",
                                                     outcome.get("detail")),
                                             review_reason("HITL_DRAFT_FALLBACK", "hitl_draft",
                                                     "the normal path reached no accepted result: a best-effort "
                                                     "proposal for human review")],
                          "selected_version": {"version": "HITL_DRAFT", "query_sha256": query_sha256(draft["artifact"])},
                          "selection": _selection("HITL_DRAFT", "admitted_hitl_draft", lineage, rejected,
                                                  approval="DRAFT_ADMISSION", artifact=draft["artifact"])})
            continue
        reasons = _review_reasons(entry, validation, critique, correction) if entry.get("reason_code") else []
        candidates = _candidates(cid, state, in_force, validation)
        usable = best_version([c for c in candidates if faithfulness_floor(c["artifact"], allow_vacuous_target=configured)])
        if candidates and usable is None:
            reasons.append(review_reason("STRUCTURE", "no_structurally_usable_artifact"))
        if draft is not None:
            reasons.append(refusal)
            rejected.append({"candidate": "HITL_DRAFT", "reason": "draft_not_admitted"})
        found.append({**item, "artifact_valid": False if candidates or (draft or {}).get("artifact") else None,
                      "review_reasons": reasons or [review_reason("GENERATION", "no_artifact")],
                      "selection": _selection(None, None, lineage, rejected)})
    return found


def _selection(source, reason, lineage=None, excluded=(), *, approval=None, inconsistency=None, artifact=None,
               corrected=False, grounding=None) -> dict:
    """A contribution's selection provenance: where the selected artifact comes from (NORMAL_PATH,
    HITL_DRAFT or None), why (``reason``), what approved it, its lineage, and every candidate left out and why. Provenance:
    which exact artifact it is (``artifact_digest``, the Validator's identity), whether it is a correction, and — for a
    SYNTHESIZED_FROM_REQUIREMENT artifact only — the Direct feature it was admitted for (None otherwise)."""
    direct = (artifact or {}).get("generation_mode") == "SYNTHESIZED_FROM_REQUIREMENT"
    return {"source": source, "reason": reason, "approval": approval,
            "lineage": dict(lineage or {"original_query_sha256": None, "corrected_query_sha256": None}),
            "excluded": [dict(e) for e in excluded], "inconsistency": inconsistency,
            "artifact_digest": artifact_digest(artifact) if artifact is not None else None, "corrected": bool(corrected),
            "admitted_direct_feature": admitted_direct_feature(grounding) if direct else None}


def _draft_refusal(draft: dict, constraint: dict, selection: Optional[dict], configured: bool) -> Optional[dict]:
    """Why a HITL draft is not admitted, as a review reason, or None: admitted. Only a DRAFTED record — its route
    applied the whole admission (``hitl_draft_fallback.draft_admission``) — and, checked again here on the artifact
    itself, the faithfulness floor, the selection's target and every explicit threshold of the constraint's text."""
    if draft["status"] != "DRAFTED":
        return review_reason("HITL_DRAFT_FALLBACK", draft.get("reason_code") or "draft_failed", draft.get("detail"))
    artifact = draft.get("artifact") or {}
    if not faithfulness_floor(artifact, allow_vacuous_target=configured):
        return review_reason("HITL_DRAFT_FALLBACK", "draft_failed", "faithfulness_floor")
    target = ((selection or {}).get("selection") or {}).get("target")
    root = URIRef(artifact["root_shape_iri"])
    found = {(p, o) for p in TARGET_PREDICATES.values() for o in artifact["graph"].objects(root, p)}
    if target is None or found != {(shacl_target_predicate(target["kind"]), URIRef(target["uri"]))}:
        return review_reason("HITL_DRAFT_FALLBACK", "target_mismatch", "the draft is not rooted at the selection's target")
    missing = unpreserved_thresholds(constraint.get("text"), artifact)
    if missing:
        return review_reason("HITL_DRAFT_FALLBACK", "unpreserved_threshold", "the draft does not keep: " + "; ".join(
            f"'{m['phrase']}' ({m['operator']} {m['value']}: {m['problem']})" for m in missing))
    return None


# -- the document ---------------------------------------------------------------------------------------------

def compose(items: List[dict], scope_of=lambda item: item["constraint_id"]) -> Graph:
    """The included contributions as one graph, marking each item's ``included``.
    READY ones first, then REVIEW_REQUIRED ones, each in the given order: a
    review contribution sharing a generated IRI with an included one stays out
    (FAILED, shape_iri_collision) — it never replaces or alters another."""
    graph, owned, named = Graph(), set(), set()
    for status in (READY, REVIEW_REQUIRED):
        for item in items:
            if item["status"] != status or item.get("artifact") is None:
                continue
            artifact = item["artifact"]
            mine = owned_iris(artifact)
            names = {str(t) for triple in artifact["graph"] for t in triple if isinstance(t, URIRef)}
            if mine & (owned | named) or owned & names:
                item.update(status=FAILED, included=False,
                            review_reasons=item["review_reasons"] + [review_reason(
                                "INTEGRATION", "shape_iri_collision",
                                "it would share a generated IRI with another contribution")])
                continue
            graph += standardize_apart(artifact, scope_of(item))
            owned |= mine
            named |= names
            item["included"] = True
    return graph


def block_comment(title: str, item: dict) -> List[str]:
    """The comment before one constraint's contribution (``text2shacl.shacl.annotation``)."""
    extra = ["Generation mode: HITL_DRAFT_FALLBACK (a best-effort draft, not automatically checked)"] \
        if item.get("generation_mode") == "HITL_DRAFT_FALLBACK" else []
    return status_block(title, item["status"], item["review_reasons"], extra)


def _inert_listing(items: Sequence[dict]) -> List[str]:
    inert = [item["title"] for item in items if item["status"] == NO_CONSTRAINT]
    return (["NO_CONSTRAINTS_TO_ENFORCE: every constraint states nothing to enforce; this document is intentionally "
             "empty."] if inert and len(inert) == len(items) else []) + \
        [f"{title}: NO_CONSTRAINT (nothing to enforce)" for title in inert]


def composed_document_header(status: str, items: Sequence[dict], label="constraints") -> List[str]:
    """The opening comment of a composed document (``text2shacl.shacl.annotation.composed_header``): its status, the
    constraints without a contribution and the NO_CONSTRAINT ones; the reasons stay in the result."""
    return composed_header(status, [item["title"] for item in items
                                    if not item.get("included") and item["status"] != NO_CONSTRAINT],
                           label, _inert_listing(items))


def header(status: str, items: Sequence[dict], document_reasons: Sequence[dict] = (), label="constraints") -> List[str]:
    """The document's opening comment: its status, the constraints without a contribution, the document reasons, and
    the NO_CONSTRAINT ones (nothing to enforce, by decision; NO_CONSTRAINTS_TO_ENFORCE when all are)."""
    listing = _inert_listing(items)
    return document_header(status, [item["title"] for item in items
                                    if not item.get("included") and item["status"] != NO_CONSTRAINT],
                           any(item["status"] == REVIEW_REQUIRED for item in items), document_reasons, label,
                           listing=listing)


def document_prefixes(state, registry_namespaces, shape_namespace: str, shape_prefix: str) -> Dict[str, str]:
    return closed_prefix_map(shape_prefix, shape_namespace, registry_namespaces,
                             dict(state.get("domain_prefixes") or {}))


def structurally_usable_document(graph: Graph) -> bool:
    """The whole document as structurally usable SHACL: non-empty and conforming
    to SHACL-SHACL (each contribution's own structure was checked already)."""
    return len(graph) > 0 and not meta_results(graph)


def public(items: Iterable[dict]) -> List[dict]:
    """The contributions as plain JSON (their artifacts are in the document)."""
    return [{k: v for k, v in item.items() if k != "artifact"} for item in items]


def document_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


__all__ = ["READY", "REVIEW_REQUIRED", "FAILED", "review_reason", "block_comment", "best_version", "approved_in_force",
           "approved_ids", "reason_stage", "contributions", "compose", "header",
           "annotated_turtle", "document_prefixes", "structurally_usable_document", "public", "document_sha256",
           "graph_digest"]
