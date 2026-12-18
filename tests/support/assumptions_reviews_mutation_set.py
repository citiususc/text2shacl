"""Mutations of the Assumption / Review policy (test-only). Each mutation, applied as a context manager,
breaks one part of the contract in production (a runtime patch, restored on exit; one writes a temporary module under
``src/`` and removes it); ``test_assumptions_reviews_mutations`` checks that the named groups of
``assumptions_reviews_checks`` detect it. Numbers follow section 97 of the prompt; M46+ are specific.
"""

from __future__ import annotations

import contextlib
import copy
import os

HERE = os.path.dirname(os.path.abspath(__file__))

from text2shacl.review import anchors as review_anchors# noqa: E402
from text2shacl.review import presentation as RP# noqa: E402
from text2shacl.review import semantic_reviews as SR# noqa: E402
from text2shacl.workflows.full import workflow as S# noqa: E402

Sys = S.FullWorkflow


@contextlib.contextmanager
def patched(*triples):
    """Patch every (target, name, value); restore all on exit."""
    originals = [(target, name, getattr(target, name)) for target, name, _ in triples]
    for target, name, value in triples:
        setattr(target, name, value)
    try:
        yield
    finally:
        for target, name, value in originals:
            setattr(target, name, value)


def _wrap_method(name, after):
    original = getattr(Sys, name)

    def mutated(self, state, config=None, *args, **kwargs):
        update = original(self, state, config, *args, **kwargs)
        return after(self, state, update, config)
    return patched((Sys, name, mutated))


def _assume_into(self, state, update, items, config):
    """``update`` with every (cid, gap, kind, decision, origin) of ``items`` recorded through production's ``_assume``."""
    current = {**state, **update}
    for cid, gap, kind, decision, origin in items:
        current.update(self._assume(current, cid, {"gap_id": gap}, kind, decision, "AUTOMATIC_FALLBACK", origin=origin,
                                    config=config))
    keys = ("semantic_assumptions", "assumption_history", "assumption_counts", "execution_trace")
    return {**update, **{k: current[k] for k in keys if k in current}}


# -- the mutations --------------------------------------------------------------------------------------------------

def m01_deterministic_link_assumption():
    def after(self, state, update, config):
        current = {**state, **update}
        items = [(r["constraint_id"], f"G:{r['constraint_id']}:MISSING_TERM:{m['mention_id']}", "TERM",
                  {"term": {"iri": l["uri"], "role": "property", "mention_id": m["mention_id"]}}, "BEST_EFFORT_TERM")
                 for r in current.get("ontology_linking_results") or [] for m, l in zip(r["mentions"], r["links"])
                 if l["outcome"] == "linked"]
        return _assume_into(self, state, update, items, config)
    return _wrap_method("_link_ontology", after)


def m02_deterministic_target_assumption():
    def after(self, state, update, config):
        current = {**state, **update}
        items = [(r["constraint_id"], f"G:{r['constraint_id']}:VACUOUS_TARGET:t-1", "TARGET",
                  {"target": {"kind": r["selection"]["target"]["kind"], "iri": r["selection"]["target"]["uri"],
                              "strategy": "T1"}}, "TARGET_BEST_EFFORT")
                 for r in current.get("ontology_target_selections") or [] if (r.get("selection") or {}).get("target")]
        return _assume_into(self, state, update, items, config)
    return _wrap_method("_select_ontology_target", after)


def _no_dedup(kinds):
    original = S.assumption_identity
    counter = iter(range(10 ** 9))

    def identity(assumption):
        return f"AI:{next(counter)}" if assumption.get("kind") in kinds else original(assumption)
    return patched((S, "assumption_identity", identity))


def m03_linker_retry_duplicates():
    return _no_dedup(("TERM",))


def m04_grounder_retry_duplicates():
    return _no_dedup(("TARGET", "VALUE", "INTERPRETATION"))


def m05_resume_duplicates():
    original = S._settled_liveness

    def mutated(state, *, final=False):
        update = original(state, final=final)
        if final:  # the resumed finalize records the active decisions again
            current = {**state, **update}
            update["assumption_history"] = [*(current.get("assumption_history") or []),
                                            *(S.assumption_created(a) for a in current.get("semantic_assumptions") or [])]
        return update
    return patched((S, "_settled_liveness", mutated))


def _retiring_without(reasons=(), keep_active=False, no_history=False, delete_created=False, drop_groundings=False):
    original = S._retiring

    def mutated(state, retired, reason, ref=None):
        if reason in reasons:
            return {}
        update = original(state, retired, reason, ref)
        if keep_active and update:
            update["semantic_assumptions"] = list(state.get("semantic_assumptions") or [])
        if no_history and update:
            update["assumption_history"] = list(state.get("assumption_history") or [])
        if delete_created and update:
            gone = {a["assumption_id"] for a in retired}
            update["assumption_history"] = [e for e in update["assumption_history"] if e["assumption_id"] not in gone]
        if drop_groundings and update:
            gone = {a["constraint_id"] for a in retired}
            update["semantic_groundings"] = [g for g in state.get("semantic_groundings") or [] if g["constraint_id"] not in gone]
        return update
    return mutated


def _liveness_without(kinds=(), origins=()):
    original = S._stale_assumptions

    def mutated(state, *, final=False):
        return [(a, r) for a, r in original(state, final=final) if a["kind"] not in kinds
                and (a.get("basis") or {}).get("origin") not in origins]
    return mutated


def m06_superseded_mapping_active():
    return patched((S, "_retiring", _retiring_without(("SUPERSEDED_BY_LINK_REVISION",))),
                   (S, "_stale_assumptions", _liveness_without(kinds=("TERM",))))


def _historical_candidates(reasons):
    original = SR._admission_candidates

    def mutated(state, items, in_force_sha):
        lifecycle = S.assumption_lifecycle(state.get("assumption_history"), state.get("semantic_assumptions"))
        revived = [r["assumption"] for r in lifecycle if r["status"] == "RETIRED" and r["retired"]["reason"] in reasons]
        return original({**state, "semantic_assumptions": [*(state.get("semantic_assumptions") or []), *revived]},
                        items, in_force_sha)
    return patched((SR, "_admission_candidates", mutated))


def m07_revision_leaves_mapping_review():
    return _historical_candidates(("SUPERSEDED_BY_LINK_REVISION",))


def m08_superseded_target_active():
    return patched((S, "_retiring", _retiring_without(("REPLACED", "SUPERSEDED_BY_TARGET_SELECTION"))),
                   (S, "_stale_assumptions", _liveness_without(kinds=("TARGET",))))


def m09_resolved_assumption_review():
    return _historical_candidates(("STALE_DECISION", "RESOLVED_BY_PERSON"))


def m10_retired_not_on_history():
    return patched((S, "_retiring", _retiring_without(no_history=True)))


def m11_gap_fake_assumption():
    def after(self, state, update, config):
        current = {**state, **update}
        items = [(g["constraint_id"], g["gap_id"], "INTERPRETATION", {"detail": "assumed despite the gap"}, "UNSETTLED_GAP")
                 for g in current.get("semantic_gaps") or [] if g["kind"] == "MISSING_TERM"]
        return _assume_into(self, state, update, items, config)
    return _wrap_method("_resolve_semantic_gaps", after)


def m12_operational_failure_assumption():
    def after(self, state, update, config):
        current = {**state, **update}
        items = [(d["constraint_id"], f"G:{d['constraint_id']}:AMBIGUOUS_INTERPRETATION:d-1", "INTERPRETATION",
                  {"detail": "best-effort draft"}, "UNSETTLED_GAP") for d in current.get("hitl_drafts") or []]
        return _assume_into(self, state, update, items, config)
    return _wrap_method("_hitl_draft_fallback", after)


def m13_compiler_failure_review():
    original = SR._gap_candidates

    def mutated(records, cid):
        found = original(records, cid)
        if found:
            return found
        return [{"constraint_id": cid, "kind": "INTERPRETATION", "comment": None,
                 "params": {"reason": "OPEN_GAP", "source": "MODEL_INFERENCE", "gap_kind": "AMBIGUOUS_INTERPRETATION"},
                 "sources": [{"type": "grounding", "ref": cid}]}]
    return patched((SR, "_gap_candidates", mutated))


def _unverified_always():
    original_candidate, original_anchors = SR._implementation_candidate, review_anchors.resolve_anchors

    def candidate(records, item, in_force_sha):
        found = original_candidate(records, item, in_force_sha)
        if found is not None:
            return found
        artifact = item["artifact"]
        return {"constraint_id": item["constraint_id"], "kind": "UNVERIFIED_IMPLEMENTATION", "comment": None,
                "params": {"failed_checks": ["NOT_SEMANTICALLY_VERIFIED"], "implementation": artifact["implementation"],
                           "generation_mode": artifact.get("generation_mode") or "SYNTHESIZED_FROM_REQUIREMENT"},
                "sources": [{"type": "validation", "ref": item["constraint_id"]}]}

    def anchors(candidate_, item, graph, **kwargs):
        if candidate_["kind"] == "UNVERIFIED_IMPLEMENTATION":
            return original_anchors({**candidate_, "kind": "OTHER", "params": {}}, item, graph, **kwargs)
        return original_anchors(candidate_, item, graph, **kwargs)
    return patched((SR, "_implementation_candidate", candidate), (review_anchors, "resolve_anchors", anchors))


def m14_repaired_critic_review():
    return _unverified_always()


def m15_duplicate_mapping_reviews():
    original = SR.issue_key

    def mutated(constraint_id, kind, params, sources=()):  # the key now depends on which record found the issue
        return original(f"{constraint_id}|{sources[0]['ref'] if sources else ''}", kind, params, sources)
    return patched((SR, "issue_key", mutated))


def m16_derivative_target_survives():
    return patched((SR, "_derivative_of", lambda records, target, terms: None))


def m17_independent_target_suppressed():
    def naive(records, target, terms):
        chosen = target["params"]["target"]
        return next((t for t in terms if t["constraint_id"] == target["constraint_id"]
                     and t["params"]["selected_term"]["iri"] == chosen["iri"]), None)
    return patched((SR, "_derivative_of", naive))


def m18_unrelated_reviews_merged():
    return patched((SR, "decision_key", lambda kind, params, sources=(): []))


def m19_review_duplicated_across_retries():
    return _no_dedup(("TERM", "TARGET", "VALUE", "INTERPRETATION"))


def m20_review_duplicated_across_resume():
    return m05_resume_duplicates()


def m21_irrelevant_mention_review():
    original = Sys._resolve_semantic_gaps

    def mutated(self, state, config=None):
        blind = {**state, "semantic_groundings": [{k: v for k, v in g.items() if k != "immaterial_mentions"}
                                                  for g in state.get("semantic_groundings") or []]}
        return original(self, blind, config)
    return patched((Sys, "_resolve_semantic_gaps", mutated))


def _skip_assumption_candidates(predicate):
    original = SR._assumption_candidate

    def mutated(records, assumption, item):
        candidate = original(records, assumption, item)
        if predicate(assumption, item):
            candidate["constraint_id"] = "__dropped__"
        return candidate
    original_admission = SR._admission_candidates

    def admission(state, items, in_force_sha):
        valid, invalid, meta, duplicates = original_admission(state, items, in_force_sha)
        return ([c for c in valid if c["constraint_id"] != "__dropped__"], invalid, meta, duplicates)
    return patched((SR, "_assumption_candidate", mutated), (SR, "_admission_candidates", admission))


def m22_artifact_loses_review():
    return _skip_assumption_candidates(lambda a, item: a["kind"] == "TERM"
                                       and (item or {}).get("generation_mode") != "HITL_DRAFT_FALLBACK")


def m23_draft_loses_review():
    return _skip_assumption_candidates(lambda a, item: (item or {}).get("generation_mode") == "HITL_DRAFT_FALLBACK")


def m24_material_gap_loses_review():
    return patched((SR, "_gap_candidates", lambda records, cid: []))


def m25_no_constraint_review():
    original = S._completion_reasons

    def mutated(state):
        reasons = original(state)
        if any(g.get("status") == "NO_CONSTRAINT" for g in state.get("semantic_groundings") or []):
            reasons.append(S.review_reason("COMPLETION", "semantic_assumption"))
        return reasons
    return patched((S, "_completion_reasons", mutated))


def m26_direct_route_assumption():
    def after(self, state, update, config):
        current = {**state, **update}
        items = [(g["constraint_id"], f"G:{g['constraint_id']}:AMBIGUOUS_INTERPRETATION:d-1", "INTERPRETATION",
                  {"detail": "Direct route"}, "UNSETTLED_GAP")
                 for g in current.get("semantic_groundings") or [] if g["status"] == "DIRECT_SYNTHESIS_REQUIRED"]
        return _assume_into(self, state, update, items, config)
    return _wrap_method("_plan", after)


def m27_structured_route_review():
    original = SR._vacuous_candidate

    def mutated(records, item):
        found = original(records, item)
        if found or item.get("generation_mode") not in ("COMPILED_CORE", "COMPILED_SPARQL") or not item.get("included"):
            return found
        return {"constraint_id": item["constraint_id"], "kind": "INTERPRETATION", "comment": None,
                "params": {"reason": "UNSETTLED_GAP", "source": "MODEL_INFERENCE", "gap_kind": "AMBIGUOUS_INTERPRETATION"},
                "sources": [{"type": "grounding", "ref": item["constraint_id"]}]}
    return patched((SR, "_vacuous_candidate", mutated))


def m28_stale_resume_active():
    return patched((S, "_settled_liveness", lambda state, *, final=False: {}))


def m29_failed_correction_review():
    return _unverified_always()


def m30_run_error_reviews():
    original = SR.admit_reviews

    def mutated(state, items, **kwargs):
        with patched((SR, "_source_kind", lambda candidate: "GAP")):
            return original({**state, "system_error": None}, items, **kwargs)
    return patched((SR, "admit_reviews", mutated))


def m31_sibling_contamination():
    original = SR._draft_candidate

    def mutated(records, item):
        found = original(records, item)
        if found is None and records.drafts and item.get("included") and item.get("artifact") is not None:
            return {"constraint_id": item["constraint_id"], "kind": "INTERPRETATION", "comment": None,
                    "params": {"reason": "BEST_EFFORT_DRAFT", "source": "MODEL_INFERENCE"},
                    "sources": [{"type": "draft", "ref": item["constraint_id"]}]}
        return found
    return patched((SR, "_draft_candidate", mutated))


def m32_review_order_by_hash():
    original = SR.admit_reviews

    def mutated(state, items, **kwargs):
        admitted, audit = original(state, items, **kwargs)
        return sorted(admitted, key=lambda e: e["candidate"]["issue_key"], reverse=True), audit
    return patched((SR, "admit_reviews", mutated))


def m33_assumption_order_by_hash():
    original = S._settled_liveness

    def mutated(state, *, final=False):
        update = original(state, final=final)
        current = {**state, **update}
        update["semantic_assumptions"] = sorted(current.get("semantic_assumptions") or [],
                                                key=lambda a: S.assumption_identity(a), reverse=True)
        return update
    return patched((S, "_settled_liveness", mutated))


def m34_other_for_specific():
    stages = {k: v for k, v in SR._REASON_STAGES.items() if k != "SYNTHESIS"}
    return patched((SR, "_REASON_STAGES", stages))


def m35_agent_sees_suppressed():
    # The ReviewAgent is reached through text2shacl.review.presentation.present_reviews (no more build_reviews hook).
    original = RP.present_reviews

    class _Contract:
        def __init__(self, entry):
            self.request = {"review": {"kind": entry["kind"], "params": {}}, "fragments": []}
            self.constraint_id = entry["candidate_id"].split(":")[1]

    def mutated(reviews, items, graphs, ask, *, state, prefixes, **kwargs):
        if ask is not None:
            _, audit = SR.admit_reviews(state, items, graphs=graphs, in_force_sha={}, prefixes=prefixes)
            for entry in audit["discarded"]:
                ask(_Contract(entry))
        return original(reviews, items, graphs, ask, state=state, prefixes=prefixes, **kwargs)
    # system.py imports present_reviews lazily from text2shacl.review.presentation at call time: patching it there suffices.
    return patched((RP, "present_reviews", mutated))


def m36_agent_decides_admission():
    original = RP.present_reviews

    def mutated(reviews, items, graphs, ask, *, state, prefixes, **kwargs):
        verdicts = []

        def recording(contract):
            answer = ask(contract) if ask else {}
            verdicts.append(answer.get("admit", True) is not False)
            return answer
        records = original(reviews, items, graphs, recording if ask else None, state=state, prefixes=prefixes, **kwargs)
        return [r for r, keep in zip(records, verdicts or [True] * len(records)) if keep]
    # system.py imports present_reviews lazily from text2shacl.review.presentation at call time: patching it there suffices.
    return patched((RP, "present_reviews", mutated))


def m37_ready_with_assumption():
    original = S._completion_reasons

    original_emit = S.can_emit

    def reasons(state):
        return [r for r in original(state) if r["code"] != "semantic_assumption"]

    def emit(*args, **kwargs):
        return original_emit(*args, **{**kwargs, "assumptions": ()})
    return patched((S, "_completion_reasons", reasons), (S, "can_emit", emit))


def m38_resolved_duplicate_keeps_status():
    return patched((S, "_retiring", _retiring_without(keep_active=True)),
                   (S, "_stale_assumptions", lambda state, *, final=False: []))


def m39_artifact_changes():
    return patched((S, "_retiring", _retiring_without(drop_groundings=True)))


def m40_route_changes():
    original = S._settled_liveness

    def mutated(state, *, final=False):
        update = original(state, final=final)
        if not final:
            current = {**state, **update}
            cids = [c["constraint_id"] for c in current.get("constraints") or []]
            update.update(S._invalidated(current, cids, S._PIPELINE_RECORDS.index("constraint_grounding_inputs")))
        return update
    return patched((S, "_settled_liveness", mutated))


def m41_model_calls_change():
    original = S._settled_liveness

    def mutated(state, *, final=False):
        update = original(state, final=final)
        if not final and (state.get("semantic_assumptions") or update.get("semantic_assumptions")):
            current = {**state, **update}
            cids = sorted({a["constraint_id"] for a in current.get("semantic_assumptions") or []})
            update.update(S._invalidated(current, cids, S._PIPELINE_RECORDS.index("ontology_linking_errors")))
        return update
    return patched((S, "_settled_liveness", mutated))


def m42_gold_influences_admission():
    original = SR.admit_reviews

    def mutated(state, items, **kwargs):
        if any("gold" in key or "reference" in key for key in state):
            return [], {"candidates": 0, "admitted": 0, "discarded": [], "invalid": [], "duplicates": [], "retired": []}
        return original(state, items, **kwargs)
    return patched((SR, "admit_reviews", mutated))


@contextlib.contextmanager
def m43_production_imports_evaluation():
    from tests.support.source_mutation import temporary_source_import
    with temporary_source_import('review/semantic_reviews.py', "import evaluation"):
        yield


def m44_history_record_deleted():
    return patched((S, "_retiring", _retiring_without(delete_created=True)))


def m45_review_without_provenance():
    original = SR.build_reviews

    def mutated(*args, **kwargs):
        reviews, audit = original(*args, **kwargs)
        return [{**r, "assumption_ids": [], "source_kind": None} for r in reviews], audit
    return patched((SR, "build_reviews", mutated), (S, "build_reviews", mutated))


def m46_alternative_liveness_off():
    return patched((S, "_stale_assumptions", _liveness_without(origins=("AUTOMATIC_ALTERNATIVE",))))


def m47_term_liveness_ignores_authority():
    original = S._stale_assumptions

    def mutated(state, *, final=False):
        return [(a, r) for a, r in original(state, final=final) if not (a["kind"] == "TERM" and _same_uri(state, a))]
    return patched((S, "_stale_assumptions", mutated))


def _same_uri(state, assumption):
    """Whether the mention's active link still has the assumption's URI (whatever its authority)."""
    term = assumption["decision"]["term"]
    for record in state.get("ontology_linking_results") or []:
        if record["constraint_id"] == assumption["constraint_id"]:
            return any(l["uri"] == term["iri"] for l in record["links"]
                       if term.get("mention_id") is None or l["mention_id"] == term["mention_id"])
    return False


def m48_draft_is_assumption():
    def after(self, state, update, config):
        current = {**state, **update}
        items = [(d["constraint_id"], f"G:{d['constraint_id']}:AMBIGUOUS_INTERPRETATION:r3-1", "INTERPRETATION",
                  {"detail": "R3 best-effort interpretation"}, "UNSETTLED_GAP")
                 for d in current.get("hitl_drafts") or [] if d["status"] == "DRAFTED"]
        return _assume_into(self, state, update, items, config)
    return _wrap_method("_hitl_draft_fallback", after)


def m49_value_liveness_off():
    return patched((S, "_stale_assumptions", _liveness_without(origins=("RESOLVED_GAP_VALUE",))))


def m50_external_term_retires_omission():
    original = S._stale_assumptions

    def mutated(state, *, final=False):
        found = original(state, final=final)
        retired = {a["assumption_id"] for a, _ in found}
        found += [(a, "STALE_READING") for a in state.get("semantic_assumptions") or []
                  if (a.get("basis") or {}).get("origin") == "DISMISSED_UNRESOLVED_MENTION"
                  and (state.get("explicit_terms") or {}).get(a["constraint_id"]) and a["assumption_id"] not in retired]
        return found
    return patched((S, "_stale_assumptions", mutated))


def m51_open_gaps_merged():
    original = SR.decision_key

    def mutated(kind, params, sources=()):
        key = original(kind, params, sources)
        return key[:5] if params.get("reason") == "OPEN_GAP" else key
    return patched((SR, "decision_key", mutated))


# -- follow-up (active vs material) ------------------------------------------------------------------------------------

def m52_any_active_forces_review():
    return patched((S, "_material_assumptions", lambda state: list(state.get("semantic_assumptions") or [])))


def m53_material_permits_ready():
    return patched((S, "_material_assumptions", lambda state: []))


def _status_from_reviews(full):
    import dataclasses
    original = Sys._result

    def mutated(self, state, present=None):
        result = original(self, state, present)
        reviewed = bool((result.details or {}).get("reviews"))
        if result.status == "REVIEW_REQUIRED" and not reviewed:
            return dataclasses.replace(result, status="READY", review_required=False)
        if full and result.status == "READY" and reviewed:
            return dataclasses.replace(result, status="REVIEW_REQUIRED", review_required=True)
        return result
    return patched((Sys, "_result", mutated))


def m54_status_mirrors_reviews():
    return _status_from_reviews(True)


def m55_operational_ready_without_reviews():
    return _status_from_reviews(False)


def m56_immaterial_falsely_retired():
    original = S._settled_liveness

    def mutated(state, *, final=False):
        update = original(state, final=final)
        if not final:
            return update
        current = {**state, **update}
        system = Sys.__new__(Sys)
        system.registry = _REGISTRY()
        records = Sys._materiality(system, current)["assumption_materiality"]
        gone = [a for a in current.get("semantic_assumptions") or []
                if any(r["assumption_id"] == a["assumption_id"] and r["material"] is False for r in records)]
        update.update(S._retiring(current, gone, "STALE_READING"))
        return update
    return patched((S, "_settled_liveness", mutated))


def _REGISTRY():
    return S.default_constraint_registry()


def m57_status_materiality_differs():
    def everything_material(state, items, *, graphs, prefixes):
        return [{"assumption_id": a["assumption_id"], "constraint_id": a["constraint_id"], "material": True,
                 "basis": "ANCHORED"} for a in state.get("semantic_assumptions") or []]
    return patched((S, "assumption_materiality", everything_material))  # Reviews keep SR's own predicate


def m58_draft_assumption_immaterial():
    original = SR.assumption_materiality

    def mutated(state, items, *, graphs, prefixes):
        drafts = {i["constraint_id"] for i in items if i.get("generation_mode") == "HITL_DRAFT_FALLBACK"}
        return [{**r, "material": False, "basis": "NOT_IN_CONTRIBUTION"} if r["constraint_id"] in drafts else r
                for r in original(state, items, graphs=graphs, prefixes=prefixes)]
    return patched((SR, "assumption_materiality", mutated), (S, "assumption_materiality", mutated))




def m60_vacuous_target_loses_review():
    original = SR._gap_candidates

    def mutated(records, cid):
        return [c for c in original(records, cid) if c["kind"] != "TARGET_SELECTION"]
    return patched((SR, "_gap_candidates", mutated))


# name -> (mutation, groups that must detect it)
MUTATIONS = {
    "M01 deterministic link creates an Assumption": (m01_deterministic_link_assumption, ("g02", "g07")),
    "M02 deterministic target creates an Assumption": (m02_deterministic_target_assumption, ("g02", "g07")),
    "M03 a Linker retry duplicates the Assumption": (m03_linker_retry_duplicates, ("g06",)),
    "M04 a Grounder retry duplicates the Assumption": (m04_grounder_retry_duplicates, ("g06",)),
    "M05 resume duplicates the Assumption": (m05_resume_duplicates, ("g03", "g05")),
    "M06 superseded mapping remains active": (m06_superseded_mapping_active, ("g04",)),
    "M07 authoritative LinkRevision fails to resolve the mapping Review": (m07_revision_leaves_mapping_review, ("g17",)),
    "M08 superseded target remains active": (m08_superseded_target_active, ("g06", "g07", "g22")),
    "M09 resolved assumption still generates a Review": (m09_resolved_assumption_review, ("g17",)),
    "M10 inactive assumption removed from historical provenance": (m10_retired_not_on_history, ("g04", "g05")),
    "M11 GAP creates a fake Assumption": (m11_gap_fake_assumption, ("g09",)),
    "M12 operational failure creates a semantic Assumption": (m12_operational_failure_assumption, ("g12", "g13")),
    "M13 compiler failure creates a semantic Review": (m13_compiler_failure_review, ("g12",)),
    "M14 successful Critic repair leaves an implementation Review": (m14_repaired_critic_review, ("g17",)),
    "M15 same mapping issue produces duplicate Reviews": (m15_duplicate_mapping_reviews, ("g21",)),
    "M16 derivative target Review survives the upstream mapping Review": (m16_derivative_target_survives, ("g07",)),
    "M17 independent target uncertainty incorrectly suppressed": (m17_independent_target_suppressed, ("g07",)),
    "M18 unrelated Reviews on one constraint merged": (m18_unrelated_reviews_merged, ("g21", "g07")),
    "M19 same Review duplicated across retries": (m19_review_duplicated_across_retries, ("g06",)),
    "M20 same Review duplicated across resume": (m20_review_duplicated_across_resume, ("g05",)),
    "M21 irrelevant unlinked mention creates a Review": (m21_irrelevant_mention_review, ("g10",)),
    "M22 selected artifact depending on an assumption loses its Review": (m22_artifact_loses_review, ("g03",)),
    "M23 selected HITL draft depending on an assumption loses its Review": (m23_draft_loses_review, ("g13",)),
    "M24 material GAP loses its Review": (m24_material_gap_loses_review, ("g09",)),
    "M25 NO_CONSTRAINT creates a Review": (m25_no_constraint_review, ("g11", "g15")),
    "M26 Direct route alone creates an Assumption": (m26_direct_route_assumption, ("g11",)),
    "M27 structured deterministic route creates a Review": (m27_structured_route_review, ("g09", "g14")),
    "M28 stale rejected resume state creates an active Review": (m28_stale_resume_active, ("g05",)),
    "M29 failed correction candidate creates a Review": (m29_failed_correction_review, ("g13",)),
    "M30 final run internal error converts all assumptions into Reviews": (m30_run_error_reviews, ("g12", "g17")),
    "M31 one sibling's uncertainty creates Reviews for siblings": (m31_sibling_contamination, ("g14",)),
    "M32 Review order becomes hash-dependent": (m32_review_order_by_hash, ("g16",)),
    "M33 assumption order becomes hash-dependent": (m33_assumption_order_by_hash, ("g16",)),
    "M34 OTHER used where a specific type exists": (m34_other_for_specific, ("g12",)),
    "M35 the ReviewAgent receives a suppressed Review": (m35_agent_sees_suppressed, ("g17",)),
    "M36 the ReviewAgent decides admission itself": (m36_agent_decides_admission, ("g17",)),
    "M37 READY despite an active material assumption": (m37_ready_with_assumption, ("g03", "g15")),
    "M38 REVIEW_REQUIRED only because a resolved duplicate survives": (m38_resolved_duplicate_keeps_status, ("g04", "g15")),
    "M39 semantic artifact changes due to Step 25": (m39_artifact_changes, ("g20",)),
    "M40 route changes due to Step 25": (m40_route_changes, ("g20",)),
    "M41 model-call count outside the ReviewAgent changes": (m41_model_calls_change, ("g20",)),
    "M42 gold influences Review admission": (m42_gold_influences_admission, ("g19",)),
    "M43 production imports evaluation": (m43_production_imports_evaluation, ("g19",)),
    "M44 historical Assumption record deleted instead of inactivated": (m44_history_record_deleted, ("g04", "g05")),
    "M45 Review lacks its source assumption / decision provenance": (m45_review_without_provenance, ("g18",)),
    "M46 a superseded automatic reading stays active (liveness off)": (m46_alternative_liveness_off, ("g22",)),
    "M47 TERM liveness ignores authority (an authoritative re-decision keeps the best effort)":
        (m47_term_liveness_ignores_authority, ("g05", "g22")),
    "M48 a fallback draft becomes an Assumption again": (m48_draft_is_assumption, ("g09", "g13")),
    "M49 an assumed value outlives a NO_CONSTRAINT reading": (m49_value_liveness_off, ("g22",)),
    "M50 an unrelated external term retires a live omission": (m50_external_term_retires_omission, ("g22",)),
    "M51 two open questions of one phrase merge into one Review": (m51_open_gaps_merged, ("g21",)),
    "M52 any active Assumption forces REVIEW_REQUIRED regardless of materiality": (m52_any_active_forces_review, ("g23", "g15")),
    "M53 a material Assumption incorrectly permits READY": (m53_material_permits_ready, ("g23", "g03")),
    "M54 status simply mirrors whether Reviews are empty": (m54_status_mirrors_reviews, ("g23",)),
    "M55 operational REVIEW_REQUIRED becomes READY because Reviews are empty": (m55_operational_ready_without_reviews, ("g23",)),
    "M56 an immaterial Assumption is falsely retired to obtain READY": (m56_immaterial_falsely_retired, ("g23",)),
    "M57 status materiality differs from Review materiality": (m57_status_materiality_differs, ("g23", "g15")),
    "M58 a HITL draft's Assumption is considered immaterial": (m58_draft_assumption_immaterial, ("g23", "g13")),
    # Removed mutation of the retired baseline/merge mechanism.
    "M60 an actionable VACUOUS_TARGET gap loses its Review": (m60_vacuous_target_loses_review, ("g25",)),
}

__all__ = ["MUTATIONS", "copy"]
