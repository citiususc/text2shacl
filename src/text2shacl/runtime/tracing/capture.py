"""What a trace keeps of each step of the ontology-grounded system: the FULL capture below, and (call provenance, the last
section) each step's decision provenance on its light-trace event, always on (``decision_*``).

For every step: the agent's relevant logical input (read from the
one-constraint view it was given, never the whole state), its structured
output, the decision it took, and references resolved to their content (a
fact id comes with its subject, predicate and object; a constraint id with its
text). Large values go to artifacts (an artifact as Turtle, a query as .rq);
the step keeps their hashes, using the lineage hashes the system already has
(query SHA-256, graph digest, byte SHA-256). Read-only and deterministic: no
model, no file, nothing recomputed that the run decided.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence

from rdflib import Graph

from text2shacl.shacl.generation_guidance import generation_instructions
from text2shacl.inference.calls.provenance import decision_attempts
from text2shacl.generation.artifact_lineage import (
    admitted_direct_feature,
    artifact_digest,
    effective_result,
    graph_digest,
    query_sha256,
)
from text2shacl.generation.critic.validation import (
    correction_eligibility,
    not_applicable_reason,
)
from text2shacl.composition.final_validation import can_emit
from text2shacl.generation.sparql.compiler import artifact_query


def _one(view, key) -> Optional[dict]:
    items = view.get(key) or []
    return items[0] if items else None


def facts(view, ids) -> List[dict]:
    """The facts ``ids`` name, with their content, from the constraint's context."""
    context = _one(view, "ontology_contexts") or {}
    by_id = {fact["fact_id"]: fact for fact in context.get("facts") or []}
    return [by_id.get(fact_id, {"fact_id": fact_id, "missing": True}) for fact_id in ids or []]


def linking_summary(result) -> Optional[dict]:
    """A ConstraintLinkingResult as a capture keeps it: each mention and its active link's outcome and URI, no
    candidate, decision or evidence."""
    if result is None:
        return None
    mentions = {mention["mention_id"]: mention for mention in result["mentions"]}
    return {"mentions": [{"mention_id": link["mention_id"], "text": mentions[link["mention_id"]]["text"],
                          "expected_kind": mentions[link["mention_id"]]["expected_kind"], "link_id": link["link_id"],
                          "outcome": link["outcome"], "uri": link["uri"]}
                         for link in result["links"] if link["status"] == "active" and link["mention_id"] in mentions]}


def selection_summary(record) -> Optional[dict]:
    """A ConstraintTargetSelection's selection: its target (kind, URI), its source and what it cites, or why none."""
    if record is None:
        return None
    selection = record["selection"]
    return {key: selection[key] for key in ("target", "source", "link_ids", "configured_term", "none_reason")}


def grounding_input_summary(grounding_input) -> Optional[dict]:
    """A ConstraintGroundingInput as a capture keeps it: its target selection, its authorized terms (URI, source,
    reference, mention or configured role) and its unlinked mentions."""
    if grounding_input is None:
        return None
    from text2shacl.understanding.grounding.grounding_input import authorized_terms

    return {"target_selection": selection_summary(grounding_input["target_selection"]),
            "authorized_terms": [{key: term[key] for key in ("uri", "source", "ref", "mention_id", "role")}
                                 for term in authorized_terms(grounding_input)],
            "unlinked_mentions": [link["mention_id"] for link in grounding_input["links"]
                                  if link["outcome"] != "linked"]}


def _turtle(graph: Graph) -> str:
    """An artifact's graph as Turtle, written from a copy (serializing binds prefixes)."""
    copy = Graph(bind_namespaces="none")
    for prefix, namespace in graph.namespaces():
        copy.bind(prefix, namespace)
    copy += graph
    return copy.serialize(format="turtle")


def artifact(artifact_, label: str):
    """(summary, artifact files) of a ConstraintArtifact: the artifact as Turtle
    (authoritative), its query inline and as .rq (both checked by query_sha256)."""
    if artifact_ is None:
        return None, []
    cid, graph = artifact_["constraint_id"], artifact_["graph"]
    query = artifact_query(artifact_)
    summary = {key: artifact_.get(key) for key in ("constraint_id", "implementation", "generation_mode",
                                                   "root_shape_iri", "shape_nodes")}
    summary.update(triple_count=len(graph), graph_digest=graph_digest(graph), query=query,
                   query_sha256=query_sha256(artifact_), artifact_file=f"{cid}-{label}.ttl")
    files = [{"name": f"{cid}-{label}.ttl", "content": _turtle(graph), "media_type": "text/turtle",
              "kind": "artifact"}]
    if query is not None:
        files.append({"name": f"{cid}-{label}.rq", "content": query, "media_type": "application/sparql-query",
                      "kind": "query"})
    return summary, files


def _result_without_artifact(result, label):
    """A synthesis / correction result with its artifact summarized (and filed)."""
    if result is None:
        return None, []
    summary, files = artifact(result.get("artifact"), label)
    return {**{k: v for k, v in result.items() if k != "artifact"}, "artifact": summary}, files


def layers(validation) -> Dict[str, str]:
    """Each validation layer's worst check status, in the order they ran."""
    rank = {"PASS": 0, "NOT_APPLICABLE": 0, "WARNING": 1, "FAIL": 2}
    out: Dict[str, str] = {}
    for check in validation.get("checks") or []:
        current = out.get(check["layer"])
        if current is None or rank.get(check["status"], 0) > rank.get(current, 0):
            out[check["layer"]] = check["status"]
    return out


def _context(view) -> Optional[dict]:
    context = _one(view, "ontology_contexts")
    if context is None:
        return None
    return {key: context.get(key) for key in ("status", "reason", "retrieval_anchors", "anchor_mentions",
                                              "unresolved_mentions", "entities", "facts", "truncated", "truncation",
                                              "expansions")}


def _effective_artifact(view):
    """The artifact the validator judged: a correction's, else the generated one."""
    correction = _one(view, "constraint_corrections")
    if correction and correction.get("artifact") is not None:
        return correction["artifact"], "corrected"
    for key in ("core_artifacts", "sparql_artifacts"):
        if _one(view, key):
            return _one(view, key), "artifact"
    for key in ("direct_sparql_synthesis_results", "ir_free_generation_results"):
        result = _one(view, key)
        if result and result.get("artifact") is not None:
            return result["artifact"], "artifact"
    return None, "artifact"


def target_selection_capture(constraint_id: str, record, error=None) -> dict:
    """The FULL record of the Target Selector on one constraint: whether it selected a target, from which source
    and of which kind, or the error's type — never the URI, a mention, a label or the rationale."""
    if error:
        output: Dict[str, Any] = {"error": {"type": error["type"]}}
    elif record is None:
        output = {"selection": None}
    else:
        selection = record["selection"]
        output = {"selection": {"selected": selection["target"] is not None, "source": selection["source"],
                                "target_kind": (selection["target"] or {}).get("kind"),
                                "decided_by": record["decision"]["decided_by"]["method"]}}
    return {"input": {"constraint_id": constraint_id}, "output": output,
            "decision": {"type": "ONTOLOGY_TARGET_SELECTION",
                         "selected": bool(record and record["selection"]["target"])}}


def capture_local(agent, view, items, error=None, answered=None) -> dict:
    """The FULL record of one agent call on one constraint. ``answered``: what the agent answered with beside its
    records (the grounder's grounding input)."""
    name = agent.name
    constraint = view["constraints"][0]
    result = items[0] if items else None
    if name == "ontology_target_selector":  # its structure only (no URI, text or rationale)
        return target_selection_capture(constraint["constraint_id"], result, error)
    request = view["request"]
    out: Dict[str, Any] = {"output": result, "references": {"constraint": constraint}}
    if error:
        out["output"] = {"error": error}

    if name == "ontology_linker":
        out["input"] = {"constraint_id": constraint["constraint_id"], "scope_text": constraint["text"]}
        if result:
            out["decision"] = {"type": "ONTOLOGY_LINKING", "mentions": len(result["mentions"]),
                               "linked": sum(link["outcome"] == "linked" for link in result["links"])}
    elif name == "ontology_context":
        out["input"] = {"constraint": constraint,
                        "linking": linking_summary(_one(view, "ontology_linking_results")),
                        "target_selection": selection_summary(_one(view, "ontology_target_selections")),
                        "configured_terms": [{key: term[key] for key in ("evidence_id", "role", "uri")}
                                             for term in agent.configured_terms],
                        "limits": {"max_hops": agent.max_hops, "max_entities": agent.max_entities,
                                   "max_facts": agent.max_facts}}
        if result:
            out["decision"] = {"type": "CONTEXT", "selected": result["status"], "reason": result["reason"],
                               "retrieval_anchors": len(result.get("retrieval_anchors") or [])}
    elif name == "semantic_grounder":
        out["input"] = {"constraint": constraint, "domain_context": request.domain_context,
                        "grounding_input": grounding_input_summary((answered or [None])[0]),
                        "final_context_attempt": bool(view.get("final_context_attempt")),
                        "context": _context(view)}
        out["input"].update(_supplementary(request))
        if result:
            semantic = result.get("semantic_constraint") or {}
            out["references"]["facts"] = facts(view, (semantic.get("provenance") or {}).get("fact_ids") or [])
            reason = ((result.get("reason") or {}).get("reason_code")
                      or (result.get("retrieval_request") or {}).get("reason_code"))
            out["decision"] = {"type": "GROUNDING", "selected": result["status"], "reason": reason}
            if result.get("context_use"):  # Whether the expansions' facts mattered to this decision
                out["decision"]["context_use"] = result["context_use"]
    elif name == "constraint_planner":
        grounding = _one(view, "semantic_groundings") or {}
        out["input"] = {"grounding_status": grounding.get("status"),
                        "semantic_constraint": grounding.get("semantic_constraint"),
                        "grounding_reason": grounding.get("reason"),
                        "registry_classification": grounding.get("registry_classification"),
                        "implementation_preference": agent.preferences.get("implementation_preference")}
        if result:
            plan = result.get("plan") or {}
            out["decision"] = {"type": "GENERATION_ROUTE",
                               "selected": plan.get("selection") if result["status"] == "PLANNED" else "SKIPPED",
                               "implementation": plan.get("implementation"), "skip_reason": result["skip_reason"],
                               "reasons": [r["code"] for r in plan.get("planning_reasons") or []]}
    elif name in ("core_generator", "sparql_generator"):
        plan = (_one(view, "constraint_plans") or {}).get("plan") or {}
        out["input"] = {"plan": {key: plan.get(key) for key in ("implementation", "selection", "target", "core_plan",
                                                                 "sparql_plan", "planning_reasons")}}
        summary, files = artifact(result, "artifact")
        out["output"], out["artifacts"] = summary if not error else out["output"], files
        if summary:
            out["decision"] = {"type": "ARTIFACT", "selected": summary["generation_mode"]}
    elif name == "direct_sparql_synthesizer":
        grounding = _one(view, "semantic_groundings") or {}
        out["input"] = {"constraint": constraint, "domain_context": request.domain_context,
                        "generation_guidance": generation_instructions(view),
                        "grounding_input": grounding_input_summary(_one(view, "constraint_grounding_inputs")),
                        "grounding": {key: grounding.get(key) for key in ("status", "reason")},
                        "decided_meaning": grounding.get("semantic_constraint"),
                        "context": _context(view), **_supplementary(request)}
        if result:
            output, files = _result_without_artifact(result, "artifact")
            out["output"], out["artifacts"] = output, files
            out["references"]["facts"] = facts(view, result.get("supporting_fact_ids"))
            out["decision"] = {"type": "SYNTHESIS", "selected": result["status"], "reason": result.get("reason_code")}
    elif name == "ir_free_authority":  # the ablations' IR-free route
        out["input"] = {"constraint": constraint}
        if result:
            out["decision"] = {"type": "IR_FREE_AUTHORITY", "selected": result["source"], "terms": len(result["terms"]),
                               "target": (result.get("target") or {}).get("iri"),
                               "target_candidates": len(result["target_candidates"])}
    elif name == "constraint_strategy_planner":
        out["input"] = {"constraint": constraint, "authority": _one(view, "ir_free_authorities"),
                        "context": _context(view)}
        if result:
            out["decision"] = {"type": "IMPLEMENTATION_STRATEGY",
                               "selected": result["implementation"] if result["status"] == "PLANNED" else "FAILED",
                               "reason": result.get("reason_code")}
    elif name == "ir_free_generator":
        out["input"] = {"constraint": constraint, "domain_context": request.domain_context,
                        "generation_guidance": generation_instructions(view),
                        "authority": _one(view, "ir_free_authorities"), "strategy": _one(view, "constraint_strategies"),
                        "context": _context(view)}
        if result:
            output, files = _result_without_artifact(result, "artifact")
            out["output"], out["artifacts"] = output, files
            out["references"]["facts"] = facts(view, result.get("supporting_fact_ids"))
            out["decision"] = {"type": "GENERATION_WITHOUT_IR", "selected": result["status"],
                               "implementation": result.get("implementation"), "reason": result.get("reason_code")}
    elif name == "constraint_validator":
        effective, label = _effective_artifact(view)
        summary, _ = artifact(effective, label)
        grounding = _one(view, "semantic_groundings") or {}
        direct = _one(view, "direct_sparql_synthesis_results") or _one(view, "ir_free_generation_results") or {}
        plan_result = _one(view, "constraint_plans") or {}
        out["input"] = {"artifact": summary, "corrected": label == "corrected",
                        "plan_selection": (plan_result.get("plan") or {}).get("selection"),
                        "plan_status": plan_result.get("status"),
                        "semantic_constraint": grounding.get("semantic_constraint"),
                        "direct_interpretation": direct.get("interpretation")}
        if result:
            out["output"] = {**result, "layers": layers(result)}
            out["decision"] = {"type": "VALIDATION", "selected": result["status"], "assurance": result["assurance"],
                               "reason": result.get("reason")}
    elif name == "constraint_critic":
        validation = _one(view, "constraint_validations") or {}
        correction = _one(view, "constraint_corrections") or {}
        rereview = correction.get("interpretation") is not None
        # A re-review after a SEMANTIC_MISMATCH repair sees the corrected artifact and interpretation.
        generated = _one(view, "direct_sparql_synthesis_results") or _one(view, "ir_free_generation_results")
        direct = effective_result(generated or {"status": None}, correction) if rereview else generated or {}
        reason = not_applicable_reason(validation)
        out["input"] = {"eligibility": reason or "ELIGIBLE", "rereview_after_correction": rereview,
                        # Why: the repair that changed the interpretation (SEMANTIC_MISMATCH or DECIDED_TERMS).
                        "rereview_reason": ((correction.get("trace") or {}).get("motivated_by") or {}).get(
                            "critique_category") if rereview else None,
                        "decided_meaning": (_one(view, "semantic_groundings") or {}).get("semantic_constraint")
                        if not reason else None,
                        "validation": {key: validation.get(key) for key in ("status", "assurance", "generation_mode",
                                                                            "artifact_query_sha256", "artifact_digest")},
                        "constraint": constraint if not reason else None,
                        "interpretation": direct.get("interpretation") if not reason else None,
                        "query": artifact_query(direct["artifact"]) if not reason and direct.get("artifact") else None}
        if result:
            out["decision"] = {"type": "CRITIQUE", "selected": result["status"], "category": result.get("category"),
                               "reason": result.get("reason_code")}
    elif name == "corrector":
        validation = _one(view, "constraint_validations") or {}
        critique = _one(view, "constraint_critiques")
        route, reason = correction_eligibility(validation, critique)
        original, _ = _effective_artifact(view)  # the artifact this attempt corrects: the one in force
        grounding = _one(view, "semantic_groundings") or {}
        out["input"] = {"eligibility": {"route": route, "reason": reason},
                        # The authority the correction received, and the validation that motivated it.
                        "decided_meaning": grounding.get("semantic_constraint"),
                        "validation": {key: validation.get(key) for key in ("status", "assurance", "generation_mode",
                                                                            "issues")},
                        "validation_failures": sorted({c["code"] for c in validation.get("checks") or []
                                                       if c["status"] == "FAIL"}),
                        "critique": {key: (critique or {}).get(key) for key in ("status", "category", "reason_code")},
                        "original_query": artifact_query(original) if original else None,
                        "original_query_sha256": query_sha256(original) if original else None}
        if result:
            output, files = _result_without_artifact(result, "corrected")
            out["output"], out["artifacts"] = output, files
            out["decision"] = {"type": "CORRECTION", "selected": result["status"], "route": route,
                               "reason": result.get("reason_code")}
    return out


def capture_decomposition(request, constraints, error=None) -> dict:
    return {"input": {"requirement": request.constraint, "constraint_number": request.constraint_number,
                      "constraint_title": request.constraint_title, "domain_context": request.domain_context},
            "output": {"error": error} if error else {"constraints": constraints},
            "decision": None if error else {"type": "DECOMPOSITION", "selected": len(constraints),
                                            "constraint_ids": [c["constraint_id"] for c in constraints]}}


def capture_expansion(stage, cid, request, fingerprint, done, limit, before, after, outcome) -> dict:
    """An expansion of one constraint's context (or why it was refused)."""
    out = {"input": {"requesting_stage": stage, "retrieval_request": request, "fingerprint": fingerprint,
                     "round_before": done, "round_limit": limit,
                     "existing_fact_ids": [f["fact_id"] for f in (before or {}).get("facts") or []]},
           "decision": {"type": "CONTEXT_EXPANSION", "selected": outcome}}
    if after is not None:
        expansion = after["expansions"][-1]
        new = set(expansion["new_fact_ids"])
        out["output"] = {"round": expansion["round"], "new_facts": [f for f in after["facts"] if f["fact_id"] in new],
                         "new_entities": [e for e in after["entities"] if e["iri"] in set(expansion["new_entity_iris"])],
                         "matched_existing_fact_ids": expansion["matched_existing_fact_ids"],
                         "existing_facts_preserved": [f["fact_id"] for f in after["facts"]][:len(before["facts"])]
                         == [f["fact_id"] for f in before["facts"]],
                         "unsupported_features": expansion["unsupported_features"],
                         "truncated": expansion["truncated"], "no_new_evidence": expansion["no_new_evidence"]}
    else:
        out["output"] = {"refused": outcome}
    return out


def capture_reevaluation(critique_before, artifact_, validation, critique_after) -> dict:
    return {"input": {"frozen_case_ids": [c["case_id"] for c in critique_before.get("cases") or []],
                      "axis_reviews": len(critique_before.get("axis_reviews") or []),
                      "previous": {k: critique_before.get(k) for k in ("status", "category")},
                      "corrected_query_sha256": query_sha256(artifact_),
                      "validation": {k: validation.get(k) for k in ("status", "assurance")}},
            "output": critique_after,
            "decision": {"type": "CRITIQUE", "selected": critique_after["status"],
                         "category": critique_after.get("category"), "llm_used": False}}


def capture_global(node, state, update) -> dict:
    """Integration, serialization and the final document validation."""
    constraints = [{"constraint_id": c["constraint_id"], "text": c["text"]} for c in state.get("constraints") or []]
    if node == "integrate":
        result = update.get("integration_result")
        return {"input": {"constraints": constraints,
                          "execution_failures": state.get("constraint_execution_failures") or []},
                "output": {"error": update.get("integration_error")} if result is None else {
                    **{k: v for k, v in result.items() if k != "graph"}, "triple_count": len(result["graph"])},
                "decision": None if result is None else {"type": "INTEGRATION", "selected": result["status"],
                                                         "document_complete": result["document_complete"]}}
    if node == "serialize":
        result = update.get("serialization_result")
        integration = state.get("integration_result") or {}
        files = []
        if result and result.get("turtle_bytes") is not None:
            files = [{"name": "document.ttl", "content": result["turtle_bytes"], "media_type": "text/turtle",
                      "kind": "document"}]
        return {"input": {"integration_status": integration.get("status"),
                          "graph_digest": integration.get("graph_digest"),
                          "domain_prefixes": state.get("domain_prefixes"),
                          "shape_namespace": state["request"].options.get("generation", {}).get("shape_namespace"),
                          "shape_prefix": state["request"].options.get("generation", {}).get("shape_prefix")},
                "output": {"error": update.get("serialization_error")} if result is None else
                {k: v for k, v in result.items() if k != "turtle_bytes"},
                "decision": None if result is None else {"type": "SERIALIZATION", "selected": result["status"],
                                                         "reason": result["reason"]},
                "artifacts": files}
    result = update.get("final_document_validation")
    serialization = state.get("serialization_result") or {}
    emit = can_emit(state.get("integration_result"), serialization or None, result)
    return {"input": {"byte_sha256": serialization.get("byte_sha256"),
                      "integration_status": (state.get("integration_result") or {}).get("status")},
            "output": {"error": update.get("final_document_validation_error")} if result is None else
            {**result, "layers": layers(result), "can_emit": emit},
            "decision": None if result is None else {"type": "FINAL_VALIDATION", "selected": result["status"],
                                                     "can_emit": emit}}


def _supplementary(request) -> dict:
    """The request's supplementary values as an interpreting agent was given
    them, under their prompt ids; nothing when the request has none."""
    if not request.supplementary_values:
        return {}
    return {"supplementary_values": [
        {"id": f"SV{n}", "value": value.value, "rdf_term_kind": value.rdf_term_kind, "datatype": value.datatype}
        for n, value in enumerate(request.supplementary_values, start=1)]}


# -- decision provenance: the light trace's, always on ------------------------------------------------
#
# Decision provenance: what each step of the ontology-grounded system decided, why, on what authority and
# evidence, and which artifact or state resulted — as compact, deterministic facts on the step's light-trace event
# (``TraceEvent.provenance``), always on, whatever the trace level.
#
# Observational only. Every function here reads the records the step has just produced (and the step's slice of the
# run's call log, ``text2shacl.inference.calls.provenance``) and returns plain JSON; nothing in the pipeline reads it back to
# decide anything. It records facts and codes, never a rationale written after the fact, a prompt body, a model reply or
# evaluation material. A large value is referenced, never copied: an artifact by its ``artifact_digest``
# (``artifact_lineage``: which exact RDF artifact was judged), a Semantic IR by its ``ir_digest`` (which authoritative
# meaning it was to implement) — two identities that answer different questions and are never conflated.
#
# Each record has a ``category`` (DECISION, SKIP, RETRY, FAILURE, SELECTION, SUPERSESSION, APPROVAL, FALLBACK_DECISION)
# and a ``decision`` (the kind of decision: DECOMPOSITION, LINKING, TARGET_SELECTION, CONTEXT, GROUNDING,
# CONTEXT_EXPANSION, GENERATION_ROUTE, ARTIFACT, VALIDATION, CRITIQUE, CORRECTION, LINK_REVISION, DRAFT, RESUME).
# Events are appended, never rewritten: a later decision that replaces an earlier one is a new event (SUPERSESSION),
# and the earlier one stays where it was.

DECISION_CATEGORIES = ("DECISION", "SKIP", "RETRY", "FAILURE", "SELECTION", "SUPERSESSION", "APPROVAL", "FALLBACK_DECISION")
DIRECT_CONTRACT, SEMANTIC_IR = "ADMITTED_DIRECT_CONTRACT", "SEMANTIC_IR"


def _decision(category: str, decision: str, **facts) -> dict:
    return {"category": category, "decision": decision, **facts}


def ir_digest(semantic_constraint: Optional[Mapping[str, Any]]) -> Optional[str]:
    """The identity of a decided Semantic IR: SHA-256 of its canonical JSON (None without one)."""
    if not semantic_constraint:
        return None
    return hashlib.sha256(json.dumps(semantic_constraint, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()



direct_feature = admitted_direct_feature  # the one definition (``artifact_lineage``)


def semantic_authority(generation_mode: Optional[str], grounding: Optional[Mapping[str, Any]]) -> Optional[dict]:
    """The authority an artifact of ``generation_mode`` implements: the decided Semantic IR (by digest) for a structured
    route, the admitted Direct contract (its feature) for SYNTHESIZED_FROM_REQUIREMENT, None for a draft."""
    if generation_mode == "SYNTHESIZED_FROM_REQUIREMENT":
        return {"kind": DIRECT_CONTRACT, "admitted_direct_feature": direct_feature(grounding)}
    if generation_mode in ("COMPILED_CORE", "COMPILED_SPARQL"):
        return {"kind": SEMANTIC_IR, "ir_digest": ir_digest((grounding or {}).get("semantic_constraint"))}
    return None


def target_authority(record: Optional[Mapping[str, Any]]) -> str:
    """Who decided a target selection: CONFIGURED, MODEL, DETERMINISTIC, BEST_EFFORT, HUMAN, or NONE (no target)."""
    if not record:
        return "NONE"
    selection, method = record["selection"], ((record.get("decision") or {}).get("decided_by") or {}).get("method") or ""
    if selection.get("target") is None:
        return "NONE"
    if selection.get("source") == "configured":
        return "CONFIGURED"
    if "best_effort" in method:
        return "BEST_EFFORT"
    if method.startswith("model"):
        return "MODEL"
    if "human" in method or "person" in method or "interaction" in method:
        return "HUMAN"
    return "DETERMINISTIC"


def _p_selection_facts(record: Optional[Mapping[str, Any]]) -> dict:
    """A target selection as provenance keeps it: its source, who decided, the target's kind and the link or
    configured term it rests on (the URI is the linking record's, never repeated here), or why none."""
    if not record:
        return {"selected": False, "source": None, "decided_by": None, "target_kind": None, "link_ids": [],
                "configured_term": None, "none_reason": None, "decision_id": None}
    selection = record["selection"]
    return {"selected": selection.get("target") is not None, "source": selection.get("source"),
            "decided_by": ((record.get("decision") or {}).get("decided_by") or {}).get("method"),
            "target_kind": (selection.get("target") or {}).get("kind"), "link_ids": list(selection.get("link_ids") or []),
            "configured_term": (selection.get("configured_term") or {}).get("evidence_id")
            if isinstance(selection.get("configured_term"), Mapping) else selection.get("configured_term"),
            "none_reason": selection.get("none_reason"), "decision_id": selection.get("decision_id")}


# -- the per-constraint agents -------------------------------------------------------------------------------------

def decision_local(agent_name: str, view: Mapping[str, Any], items: Sequence[dict], error: Optional[Mapping[str, Any]],
          calls: Sequence[Mapping[str, Any]], *, context_round: Optional[int] = None, recovery: Optional[dict] = None,
          answered: Sequence[dict] = (), context_recovery: Optional[str] = None) -> Optional[dict]:
    """The provenance of one agent's step on one constraint (``items``: its records; ``error``: its failure)."""
    model = decision_attempts(list(calls))
    if error:
        return _decision("FAILURE", _DECISION_KINDS.get(agent_name, agent_name.upper()), error_type=error.get("type"),
                       model=model)
    record = items[0] if items else None
    if record is None:
        return None
    builder = _DECISION_BUILDERS.get(agent_name)
    if builder is None:
        return None
    facts = builder(view, record, answered=answered, context_round=context_round, recovery=recovery,
                    context_recovery=context_recovery)
    if facts is None:
        return None
    facts["model"] = model
    return facts


def _p_linking(view, record, **_):
    mentions = {m["mention_id"]: m for m in record["mentions"]}
    decisions = {d["mention_id"]: d for d in record["decisions"]}
    return _decision("DECISION", "LINKING", mentions=[{
        "mention_id": link["mention_id"], "expected_kind": (mentions.get(link["mention_id"]) or {}).get("expected_kind"),
        "outcome": link["outcome"], "link_id": link["link_id"],
        "decided_by": ((decisions.get(link["mention_id"]) or {}).get("decided_by") or {}).get("method"),
        "no_link_reason": (decisions.get(link["mention_id"]) or {}).get("no_link_reason"),
        # Whether the candidates it chose among came from a complete or a bounded search (provenance).
        "candidate_search": copy.deepcopy((decisions.get(link["mention_id"]) or {}).get("candidate_search"))}
        for link in record["links"] if link["status"] == "active"])


def _p_target(view, record, **_):
    return _decision("DECISION", "TARGET_SELECTION", authority=target_authority(record), **_p_selection_facts(record))


def _p_context(view, record, **_):
    return _decision("DECISION", "CONTEXT", status=record["status"], reason=record.get("reason"),
                   anchors=len(record.get("retrieval_anchors") or []), entities=len(record.get("entities") or []),
                   facts=len(record.get("facts") or []), truncated=bool(record.get("truncated")))


def _p_grounding(view, record, answered=(), context_round=None, context_recovery=None, **_):
    from text2shacl.understanding.grounding.grounding_input import authorized_terms

    grounding_input = answered[0] if answered else _one(view, "constraint_grounding_inputs")
    semantic = record.get("semantic_constraint") or {}
    reason = record.get("reason") or {}
    request = record.get("retrieval_request") or {}
    authorized = [{"ref": term["ref"], "uri": term["uri"], "source": term["source"], "role": term.get("role")}
                  for term in authorized_terms(grounding_input)] if grounding_input else []
    selection = (grounding_input or {}).get("target_selection") or {}
    return _decision(
        "DECISION", "GROUNDING", status=record["status"], context_round=context_round,
        final_attempt=bool(view.get("final_context_attempt")), context_recovery=context_recovery,
        root_kind=(semantic.get("expression") or {}).get("kind"), ir_digest=ir_digest(semantic or None),
        direct_feature=direct_feature(record),
        reason_code=reason.get("reason_code") or request.get("reason_code"),
        no_constraint_reason=reason.get("reason_code") if record["status"] == "NO_CONSTRAINT" else None,
        gap_kinds=sorted({gap.get("kind") for gap in record.get("gaps") or () if gap.get("kind")}) or None,
        retrieval_question=(request.get("question") or {}).get("kind") if isinstance(request.get("question"), Mapping)
        else request.get("question"),
        # Authority (the A<n> the decision could use: the target's and the linked/configured terms) apart from
        # evidence (the context facts the decided meaning cites): never flattened into one list.
        authority={"authorized": authorized, "target": _p_selection_facts(selection)},
        evidence_fact_ids=list((semantic.get("provenance") or {}).get("fact_ids") or []))



def _p_plan(view, record, **_):
    from text2shacl.generation.planning.planner import plan_route

    plan = record.get("plan") or {}
    grounding = _one(view, "semantic_groundings")
    feature = direct_feature(grounding) if record["status"] == "SKIPPED" else None
    return _decision("DECISION", "GENERATION_ROUTE", status=record["status"], selection=plan.get("selection"),
                   implementation=plan.get("implementation"), skip_reason=record.get("skip_reason"),
                   reasons=[r["code"] for r in plan.get("planning_reasons") or ()],
                   route=plan_route(plan) if plan else {"route_family": "DIRECT" if feature else None,
                                                        "skip_reason": record.get("skip_reason")},
                   ir_digest=ir_digest((grounding or {}).get("semantic_constraint")) if plan else None,
                   admitted_direct_feature=feature)


def _p_artifact_facts(artifact, grounding, prompt_versions) -> dict:
    mode = (artifact or {}).get("generation_mode")
    return {"generation_mode": mode, "artifact_digest": artifact_digest(artifact) if artifact else None,
            "root_shape_iri": (artifact or {}).get("root_shape_iri"),
            "semantic_authority": semantic_authority(mode, grounding),
            "prompt_version": prompt_versions[0] if prompt_versions else None}


def _p_generated(view, record, **_):
    grounding = _one(view, "semantic_groundings")
    return _decision("DECISION", "ARTIFACT", status="GENERATED", **_p_artifact_facts(record, grounding, ()))


def _p_synthesized(view, record, **_):
    grounding = _one(view, "semantic_groundings")
    trace = record.get("trace") or {}
    version = trace.get("prompt_version")
    facts = _p_artifact_facts(record.get("artifact"), grounding, [version] if version else ())
    if facts["semantic_authority"] is None:  # no artifact: the route's own authority still says what it implemented
        facts["semantic_authority"] = semantic_authority("SYNTHESIZED_FROM_REQUIREMENT", grounding)
        facts["prompt_version"] = version
    return _decision("DECISION", "ARTIFACT", status=record["status"], reason_code=record.get("reason_code"), **facts)


def _p_validated(view, record, **_):
    correction = _one(view, "constraint_corrections") or {}
    grounding = _one(view, "semantic_groundings")
    failing = sorted({c["code"] for c in record.get("checks") or () if c.get("status") == "FAIL"})
    return _decision("APPROVAL", "VALIDATION", status=record["status"], assurance=record.get("assurance"),
                   reason=record.get("reason"), artifact_digest=record.get("artifact_digest"),
                   generation_mode=record.get("generation_mode"), corrected=bool(correction.get("artifact")),
                   failing_codes=failing, semantic_authority=semantic_authority(record.get("generation_mode"), grounding))


def _p_critique(view, record, **_):
    scope = ((record.get("trace") or {}).get("review_scope") or {})
    validation = _one(view, "constraint_validations") or {}
    category = "SKIP" if record["status"] == "NOT_APPLICABLE" else "DECISION"
    return _decision(category, "CRITIQUE", status=record["status"], category_code=record.get("category"),
                   reason_code=record.get("reason_code"), artifact_digest=validation.get("artifact_digest"),
                   admitted_direct_feature=scope.get("direct_feature"))


def _p_correction(view, record, recovery=None, **_):
    trace = record.get("trace") or {}
    return _decision("DECISION", "CORRECTION", status=record["status"], reason_code=record.get("reason_code"),
                   recovery_index=(recovery or {}).get("index"), correction_round=trace.get("correction_round"),
                   semantic_authority=trace.get("semantic_authority"),
                   admitted_direct_feature=trace.get("admitted_direct_feature"),
                   artifact_digest=artifact_digest(record.get("artifact")) if record.get("artifact") else None)


_DECISION_BUILDERS = {"ontology_linker": _p_linking, "ontology_target_selector": _p_target, "ontology_context": _p_context,
             "semantic_grounder": _p_grounding, "constraint_planner": _p_plan, "core_generator": _p_generated,
             "sparql_generator": _p_generated,
             "direct_sparql_synthesizer": _p_synthesized, "constraint_validator": _p_validated,
             "constraint_critic": _p_critique, "corrector": _p_correction}
_DECISION_KINDS = {"ontology_linker": "LINKING", "ontology_target_selector": "TARGET_SELECTION", "ontology_context": "CONTEXT",
              "semantic_grounder": "GROUNDING", "constraint_planner": "GENERATION_ROUTE", "core_generator": "ARTIFACT",
              "sparql_generator": "ARTIFACT", "direct_sparql_synthesizer": "ARTIFACT",
              "constraint_validator": "VALIDATION", "constraint_critic": "CRITIQUE", "corrector": "CORRECTION"}


# -- the orchestrator's own decisions ---------------------------------------------------------------------------------

def decision_decomposition(constraints: Sequence[Mapping[str, Any]], calls: Sequence[Mapping[str, Any]],
                  excluded: int = 0, unresolved: int = 0, duplicates: Sequence[Mapping[str, Any]] = ()) -> dict:
    main = [c for c in calls if c.get("purpose") != "classify_uncovered_sentence"]
    classify = [c for c in calls if c.get("purpose") == "classify_uncovered_sentence"]
    return _decision("DECISION", "DECOMPOSITION", constraint_ids=[c["constraint_id"] for c in constraints],
                   source_texts={c["constraint_id"]: c.get("source_text") for c in constraints},
                   origins={c["constraint_id"]: c.get("origin") for c in constraints},
                   excluded_statements=excluded, unresolved_candidates=unresolved,
                   # restatements of an existing constraint the classification produced, dropped (only when some).
                   **({"duplicates_dropped": [dict(d) for d in duplicates]} if duplicates else {}),
                   model=decision_attempts(main), classification_model=decision_attempts(classify))


def decision_expansion(stage: str, request: Mapping[str, Any], done: int, outcome: str, after: Optional[Mapping[str, Any]] = None,
              final_attempt_granted: bool = False) -> dict:
    """A context expansion round, or why there was none (CONTEXT_REQUEST_REPEATED, CONTEXT_ROUNDS_EXHAUSTED)."""
    question = request.get("question")
    facts = {"stage": stage, "requested_by": request.get("requested_by") or stage,
             "question": question.get("kind") if isinstance(question, Mapping) else question,
             "reason_code": request.get("reason_code"), "anchor_iris": list(request.get("additional_anchor_iris") or [])}
    if after is None:
        return _decision("SKIP", "CONTEXT_EXPANSION", round=done, new_facts=0, new_entities=0, no_new_evidence=None,
                       stop_reason=outcome, final_attempt_granted=final_attempt_granted, **facts)
    last = after["expansions"][-1]
    no_new = bool(last["no_new_evidence"])
    return _decision("DECISION", "CONTEXT_EXPANSION", round=last["round"], new_facts=len(last["new_fact_ids"]),
                   new_entities=len(last["new_entity_iris"]), no_new_evidence=no_new,
                   # nothing new because the expansion's bound left every new candidate out is a search
                   # limit, not a search that found nothing.
                   stop_reason=("SEARCH_LIMIT_REACHED" if last.get("truncated") else "NO_NEW_EVIDENCE")
                   if no_new and final_attempt_granted else None,
                   final_attempt_granted=final_attempt_granted, truncated=bool(last.get("truncated")), **facts)


def decision_link_revision(record: Mapping[str, Any]) -> dict:
    """One line of ``link_revision_log`` as a decision: considered and refused (SKIP, with why), revised, unchanged or
    failed; the request and the old and new link."""
    status = record["status"]
    category = {"REFUSED": "SKIP", "FAILED": "FAILURE", "REVISED": "SUPERSESSION"}.get(status, "DECISION")
    return _decision(category, "LINK_REVISION", status=status, reason_code=record.get("reason_code"),
                   source=record.get("source"), revision_request_id=record.get("revision_request_id"),
                   mention_id=record.get("mention_id"),
                   previous_link_id=(record.get("previous_link") or {}).get("link_id"),
                   new_link_id=record.get("new_link_id"), nomination_driven=bool(record.get("nomination_driven")),
                   eligibility=(record.get("eligibility") or {}).get("status")
                   if isinstance(record.get("eligibility"), Mapping) else record.get("eligibility"))


def decision_best_effort_target(previous: Optional[Mapping[str, Any]], record: Mapping[str, Any], strategy: str,
                       assumption_id: Optional[str]) -> dict:
    """A best-effort target replacing the Selector's selection (none, or none usable): a SUPERSESSION, never an
    authoritative decision; its strategy and the assumption that carries its uncertainty."""
    return _decision("SUPERSESSION", "TARGET_SELECTION", authority="BEST_EFFORT", strategy=strategy,
                   assumption_id=assumption_id, supersedes=_p_selection_facts(previous), **_p_selection_facts(record))


def decision_draft(decision: Mapping[str, Any], calls: Sequence[Mapping[str, Any]]) -> dict:
    return _decision("FALLBACK_DECISION", "DRAFT", draft_decision=decision["decision"], reason=decision.get("reason"),
                   draft_status=decision.get("draft_status"), draft_path=decision.get("draft_path"),
                   draft_reason_code=decision.get("draft_reason_code"), model=decision_attempts(list(calls)))


def decision_resume(decision: Mapping[str, Any], before: Mapping[str, Any], after: Mapping[str, Any],
           keys: Sequence[str]) -> dict:
    """A person's answer applied to a suspended run: what it superseded, and every record of the constraint the answer
    made stale (dropped, to be decided again by its owner) — never reused."""
    cid = decision["constraint_id"]

    def held(state, key):
        return sum(1 for item in state.get(key) or () if isinstance(item, Mapping) and item.get("constraint_id") == cid)

    stale = {key: held(before, key) for key in keys if key in after and held(before, key) > held(after, key)}
    return _decision("SUPERSESSION", "RESUME", interaction_id=decision["interaction_id"], action=decision["action"],
                   request_type=decision.get("request_type"), stale_records=stale,
                   superseded_selection=_p_selection_facts(next((s for s in before.get("ontology_target_selections") or ()
                                                               if s["constraint_id"] == cid), None))
                   if decision.get("request_type") == "choose_target" else None)
