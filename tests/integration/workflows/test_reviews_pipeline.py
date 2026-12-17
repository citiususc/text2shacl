"""REVIEWS-B end to end, with scripted models: which runs have Reviews, of which kind, anchored where, worded by whom; the
ReviewAgent's normal model resolution, its failures and budget; HITL; the result contract; and the observational
invariant (Reviews change no semantic record, no Shape byte, no status).

    python tests/integration/workflows/test_reviews_pipeline.py
"""

import copy
import dataclasses
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.integration.workflows.test_generalized_hitl as g  # noqa: E402
import tests.integration.workflows.test_link_revision_orchestration as o  # noqa: E402
import tests.support.workflow as s  # noqa: E402
import tests.integration.workflows.test_semantic_completion_pipeline as p  # noqa: E402
from tests.support.workflow import EX, Run, ScriptedModel  # noqa: E402
from tests.support.composer_models import PlanComposer  # noqa: E402

from rdflib import Graph, URIRef, SH  # noqa: E402

from text2shacl.runtime.execution_budget import BudgetLimits, ResourceLimits  # noqa: E402
from text2shacl.workflows.base import SemanticClarificationInput  # noqa: E402
from text2shacl.generation.artifact_lineage import graph_digest  # noqa: E402
from text2shacl.review.anchors import resolve_anchors  # noqa: E402
from text2shacl.review.presentation import present_reviews  # noqa: E402
from text2shacl.review.semantic_reviews import build_reviews, review_candidates  # noqa: E402

CHECKS = []
TEXT = "Every Book must have an emergency contact."
UNLINKED = (("emergency contact", "PROPERTY", None, ()),)
PHONE, EMAIL = EX + "contactPhone", EX + "contactEmail"
# The ReviewAgent replies {review_id, fragment_ids, comment}.
WORDED = {"review_id": "RV:C1:1", "fragment_ids": ["F1"],
          "comment": "The property was chosen automatically as the closest available mapping for the emergency contact. "
                     "Review this mapping if a more specific property is intended."}


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def reviews(run):
    return (run.result.details or {}).get("reviews") or []


def audit(run):
    return (run.result.details or {}).get("review_audit")


def kinds(run):
    return [r["kind"] for r in reviews(run)]


def term_run(*agent_replies, default=None, budgets=None, review_model=True, composer=False):
    run = Run(p.book(TEXT, *UNLINKED), ontology=p.EXTRA, grounder=[p.contact_gap("C1.M2"), p.has_property])
    if composer:  # the delivered document composed (public IRIs)
        run.models["document_composer"] = PlanComposer()
    if review_model:
        run.models["review_agent"] = ScriptedModel(*agent_replies)
    if default is not None:
        run.models["default"] = default
        # the Document Composer is an on-demand role too, and would inherit the default;
        # its own model keeps these checks about the ReviewAgent's resolution alone.
        run.models["document_composer"] = PlanComposer()
    # (2026-11-26): production presents a TERM_MAPPING by its template
    # (template-first); these REVIEWS-B checks are about the ReviewAgent's own path, so they ask for it explicitly.
    return p.execute(run, review_presentation="MODEL", **({"budgets": budgets} if budgets else {}))


def automatic():
    run = term_run(WORDED)
    review = reviews(run)[0] if reviews(run) else {}
    anchor = (review.get("anchors") or [{}])[0]
    chosen = review.get("params", {}).get("selected_term", {}).get("iri")
    check("AUTOMATIC best-effort term -> one TERM_MAPPING anchored at the exact final sh:path, worded by the ReviewAgent",
          kinds(run) == ["TERM_MAPPING"] and anchor.get("predicate") == str(SH.path) and anchor.get("term") == {"iri": chosen}
          and chosen in p.paths(run) and review["comment"] == WORDED["comment"] and review["comment_source"] == "REVIEW_AGENT"
          and run.result.details["review_presentations"][0]["fragment_ids"] == [anchor.get("anchor_id")]
          and review["fallback_reason"] is None and run.result.status == "REVIEW_REQUIRED")
    check("  ... one Review for the assumption, its best-effort link revision and its completion reason",
          [s["type"] for s in review["sources"]] == ["assumption", "link_revision", "review_reason"]
          and audit(run)["candidates"] == 1 and audit(run)["other_count"] == 0 and not audit(run)["invalid"])
    check("  ... the contribution lists exactly its Review ids; ids are RV:<cid>:<n>",
          [c.get("review_ids") for c in run.result.details["contributions"]] == [["RV:C1:1"]] and review["review_id"] == "RV:C1:1")
    check("  ... and the ReviewAgent got the structured issue as data: kind, params, fragment candidates, constraint text",
          _payload(run.models["review_agent"])["review"]["kind"] == "TERM_MAPPING"
          and _payload(run.models["review_agent"])["constraint"]["text"] == TEXT
          and "sh:path" in _payload(run.models["review_agent"])["fragments"][0]["text"])

    pages = p.kit("Must have pages.", ("pages", "PROPERTY", s.PAGES, s.DATATYPE))
    run = p.execute(Run(pages, grounder=[p.has_property]))
    target = [r for r in reviews(run) if r["kind"] == "TARGET_SELECTION"]
    check("AUTOMATIC best-effort target -> TARGET_SELECTION anchored at the root's target triple",
          len(target) == 1 and target[0]["anchors"][0]["predicate"] == str(SH.targetClass)
          and target[0]["anchors"][0]["shape"]["role"] == "ROOT" and target[0]["params"]["strategy"] == "T2")

    links = (("pages", "PROPERTY", s.PAGES, s.DATATYPE),)
    run = p.execute(Run(p.book("Every Book must have an adequate number of pages.", *links),
                        grounder=[p.value_gap("adequate"), lambda m: p.compared(m, "100")]))
    value = [r for r in reviews(run) if r["kind"] == "VALUE_ASSUMPTION"]
    check("AUTOMATIC assumed value -> VALUE_ASSUMPTION anchored at the literal 100 and its component",
          len(value) == 1 and value[0]["anchors"][0]["term"]["lexical_form"] == "100"
          and value[0]["anchors"][0]["predicate"] == str(SH.minInclusive) and "100" in value[0]["comment"])

    run = p.execute(Run(s.CORE))
    check("a fully grounded READY result: no reviews, no review_audit, no review_ids, no ReviewAgent call",
          run.result.status == "READY" and "reviews" not in run.result.details and "review_audit" not in run.result.details
          and not any("review_ids" in c for c in run.result.details["contributions"]) and not run.models.get("review_agent"))


def _payload(model):
    """The request of the last first call (the JSON after "INPUT\\n" in the user message)."""
    content = next(m.content for m in model.calls[-1] if "INPUT\n" in getattr(m, "content", ""))
    return json.loads(content.split("INPUT\n", 1)[1])


def resolution():
    default = ScriptedModel(WORDED)
    run = term_run(review_model=False, default=default)
    check("no dedicated review_agent model: the normal default model words the Review",
          len(default.calls) == 1 and reviews(run)[0]["comment_source"] == "REVIEW_AGENT")
    default = ScriptedModel(WORDED)
    run = term_run(WORDED, default=default)
    check("a dedicated review_agent model overrides the default", not default.calls
          and len(run.models["review_agent"].calls) == 1 and reviews(run)[0]["comment_source"] == "REVIEW_AGENT")
    run = term_run(review_model=False)
    check("a mapping with neither: NO_MODEL, the template, no call, the Review kept",
          reviews(run)[0]["fallback_reason"] == "NO_MODEL" and audit(run)["agent_calls"] == 0
          and "Review this mapping" in reviews(run)[0]["comment"])
    default = ScriptedModel()
    run = Run(s.CORE)
    run.models["default"] = default
    run.models["document_composer"] = PlanComposer()
    p.execute(run)
    check("zero Reviews: zero ReviewAgent calls, even with a default model available", run.result.status == "READY"
          and not default.calls)
    check("a run configuration resolves the role like every other: inherited settings when it names none, its own "
          "when it does, built only on demand", _run_config_resolution())


def _run_config_resolution():
    from text2shacl.inference import models as inference_models
    from text2shacl.workflows.full.workflow import FullWorkflow as System
    from text2shacl.config import ON_DEMAND_AGENT_ROLES, parse_run_config
    import tests.architecture.test_architecture_audit as audit
    plain = System.from_run_config(parse_run_config(audit.document(None), base_dir=HERE))
    dedicated_document = audit.document(None)
    dedicated_document["inference"] = {**dedicated_document["inference"],
                                       "agents": {"review_agent": {"model": "a-review-model", "temperature": 0.3}}}
    dedicated = System.from_run_config(parse_run_config(dedicated_document, base_dir=HERE))
    built, original = [], inference_models.build_chat_model
    inference_models.build_chat_model = lambda **kwargs: built.append((kwargs["role"], kwargs["model"])) or object()
    try:
        agents = dedicated._agents(Run(s.CORE).request, None, "run-x")
        before = list(built)
        model = agents["review_agent"]._built()
    finally:
        inference_models.build_chat_model = original
    inherited = plain.on_demand_settings["review_agent"]
    # the guidance resolver, the Planner's and the Document Composer's models are on-demand
    # roles too, none of them built with the run's agents.
    return (ON_DEMAND_AGENT_ROLES == ("review_agent", "guidance_resolver", "planner", "document_composer")
            and not any(role in ("guidance_resolver", "planner", "document_composer") for role, _ in built)
            and inherited.model == plain.model_settings["grounder"].model
            and inherited.backend == plain.model_settings["grounder"].backend
            and dedicated.on_demand_settings["review_agent"].model == "a-review-model"
            and not any(role == "review_agent" for role, _ in before)
            and ("review_agent", "a-review-model") in built and model is not None)


def _reply(**changes):
    return {**WORDED, **changes}


def failures():
    base = term_run(WORDED)
    # An unusable reply gets the existing bounded format retry (one more call); a backend failure does not.
    cases = {"BACKEND_FAILURE": RuntimeError("backend down"), "INVALID_OUTPUT": "not json",
             "INVALID_OUTPUT ": {"comment": "fine", "kind": "OTHER", "anchors": []},
             "VALIDATION_FAILED": _reply(comment=f"Replace it with <{EX}emergencyPhone>."),
             "VALIDATION_FAILED ": _reply(comment="Use a threshold of 42 instead."),
             "VALIDATION_FAILED  ": _reply(comment="word " * 120)}
    results = {}
    for reason, reply in cases.items():
        retried = not isinstance(reply, Exception)
        run = term_run(reply, *([reply] if retried else []))
        results[reason] = run
        review = reviews(run)[0] if reviews(run) else {}
        check(f"ReviewAgent reply {str(reply)[:40]!r}: same Review, template comment, fallback {reason.strip()}",
              review.get("fallback_reason") == reason.strip() and review.get("comment_source") == "FALLBACK"
              and review.get("kind") == "TERM_MAPPING" and review.get("anchors") == reviews(base)[0]["anchors"]
              and run.result.shape == base.result.shape and run.result.status == base.result.status
              and len(run.models["review_agent"].calls) == (2 if retried else 1))
    check("fallbacks are auditable by reason", audit(results["BACKEND_FAILURE"])["fallback_counts"] == {"BACKEND_FAILURE": 1})
    check("a reply naming another kind or anchor changes nothing: the output has exactly one key",
          reviews(results["INVALID_OUTPUT "])[0]["kind"] == "TERM_MAPPING"
          and reviews(results["INVALID_OUTPUT "])[0]["anchors"] == reviews(base)[0]["anchors"])

    probe = term_run(WORDED)
    used = probe.state["budget_usage"]["run"]["model_calls"]
    run = term_run(WORDED, budgets=BudgetLimits(run=ResourceLimits(model_calls=used - 1)))
    check("model budget exhausted before the ReviewAgent: BUDGET_EXHAUSTED template, no call, nothing else changes",
          reviews(run)[0]["fallback_reason"] == "BUDGET_EXHAUSTED" and not run.models["review_agent"].calls
          and run.result.shape == probe.result.shape and run.result.status == "REVIEW_REQUIRED"
          and not run.state.get("system_error") and run.state["budget_usage"]["run"]["model_calls"] == used - 1)
    check("  ... and a ReviewAgent call is charged like any other (no new budget kind, no reset)",
          probe.state["budget_usage"]["run"]["model_calls"] == term_run(review_model=False).state["budget_usage"]["run"]["model_calls"] + 1)

    run = term_run(WORDED)
    state = run.state
    items, graphs, prefixes = _composition(run)
    found, _ = build_reviews(state, items, graphs=graphs, in_force_sha={}, prefixes=prefixes)
    asked = []
    capped = present_reviews(found, items, graphs, lambda contract: asked.append(contract) or {"failure": "NO_MODEL"},
                             state=state, prefixes=prefixes, call_limit=0)
    check("beyond MAX_REVIEW_AGENT_CALLS: CALL_LIMIT, no call", [p["failure_reason"] for p in capped] == ["CALL_LIMIT"]
          and not asked and capped[0]["attempts"] == 0)


def _composition(run):
    review = run.system._review(run.state, False, "", False)
    return review["items"], review["graphs"], review["prefixes"]


def people():
    run = g.hitl(Run(g.term_kit(), ontology=p.EXTRA, grounder=[p.contact_gap("C1.M2"), p.has_property]))
    g.answer(run, option_id=g.option_for(run, EMAIL))
    check("HITL: a person settles the term -> no assumption, READY, no Review", run.result.status == "READY" and not reviews(run))

    run = g.hitl(Run(g.term_kit(), ontology=p.EXTRA, grounder=[p.contact_gap("C1.M2"), p.has_property]))
    g.answer(run, action="decline")
    term = [r for r in reviews(run) if r["kind"] == "TERM_MAPPING"]
    # (2026-11-26, deliberate contract change): a decline is "I don't know",
    # a delegation. The automatic assumption still records it (basis.declined_interaction), but an admissible delegated
    # decision is kept as an internal Assumption (USER_DELEGATED): no TERM_MAPPING Review, READY with one provisional
    # decision, never asked again.
    delegated = [d for d in (run.result.details.get("uncertainty_policy") or {}).get("decisions") or ()
                 if d["kind"] == "TERM_MAPPING"]
    check("HITL: a decline -> automatic assumption carrying declined_interaction -> delegated (USER_DELEGATED), no "
          "Review, READY with one provisional decision, never asked again",
          not term and len(delegated) == 1 and delegated[0]["reason"] == "USER_DELEGATED"
          and delegated[0]["proposed"].get("declined_interaction") is True
          and all(a["basis"].get("declined_interaction") for a in run.state["semantic_assumptions"])
          and run.result.status == "READY" and run.result.details.get("provisional_decisions") == 1
          and len(run.state.get("interaction_history") or []) == 1)

    clarified = (SemanticClarificationInput(kind="TERM", selector={"mention_text": "emergency contact"},
                                            answer={"iri": PHONE, "role": "property"}),)

    def objects(messages):
        return p.contact_gap("C1.M2")
    run = Run(p.book(TEXT, *UNLINKED), ontology=p.EXTRA, grounder=[objects] * 4)
    run.request = dataclasses.replace(run.request, semantic_clarifications=clarified)
    p.execute(run)
    check("a person's term the reading keeps objecting to: only the remaining INTERPRETATION is reviewed, never a "
          "TERM_MAPPING against the person's choice",
          kinds(run) and set(kinds(run)) == {"INTERPRETATION"} and run.result.status == "REVIEW_REQUIRED"
          and PHONE in p.paths(run))

    run = o.with_revision(Run(p.book(TEXT, *UNLINKED), ontology=o.ONTOLOGY, grounder=[p.contact_gap("C1.M2"), p.has_property]),
                          lambda r: PHONE)
    p.execute(run)
    check("a strong LinkRevision alone: a normal decision, READY, no Review",
          o.log_of(run)[0]["status"] == "REVISED" and run.result.status == "READY" and not reviews(run))


def implementation():
    run = s.Run(s.DIRECT, config=s.BUDGET_ONE).script("direct_synthesizer", s.direct(s.UNIVERSAL_QUERY, "C1")) \
        .script("critic_cases", s.cases("C1")).script("critic_review", s.review("C1")) \
        .script("corrector", s.correction(s.STILL_WRONG, s.AGE_IRIS))
    run.go()
    found = [r for r in run.result.details.get("reviews") or [] if r["kind"] == "UNVERIFIED_IMPLEMENTATION"]
    emitted = [str(q) for q in Graph().parse(data=run.result.shape, format="turtle").objects(None, SH.select)] \
        if run.result.shape else []
    # An artifact with an unresolved Critic/Corrector concern is not approved, so it is no contribution
    # (test_unapproved_artifact_admission): there is no included unverified implementation to anchor a Review on.
    check("an unresolved Critic/Corrector concern: neither version is emitted (no query of the normal path in the "
          "document)", not any(q in emitted for q in (s.UNIVERSAL_QUERY, s.STILL_WRONG)))
    check("  ... so no UNVERIFIED_IMPLEMENTATION Review: never about an artifact the document does not hold",
          not found and run.result.status != "READY")
    run = s.Run(s.DIRECT).script("direct_synthesizer", s.direct(s.UNIVERSAL_QUERY, "C1")) \
        .script("critic_cases", s.cases("C1")).script("critic_review", s.review("C1")) \
        .script("corrector", s.correction(s.EXISTS_QUERY, s.AGE_IRIS))
    run.go()
    check("a Critic disagreement the Corrector fixed before the final version: READY, no Review",
          run.result.status == "READY" and not run.result.details.get("reviews"))


def filtering():
    run = term_run(WORDED, composer=True)
    state = copy.deepcopy(run.state)
    stale = {"assumption_id": "SA:C1:9", "constraint_id": "C1", "gap_id": "G:C1:MISSING_VALUE:adequate-1", "kind": "VALUE",
             "decision": {"value": {"lexical_form": "777", "datatype": "INTEGER"}}, "source": "MODEL_INFERENCE",
             "basis": {"origin": "RESOLVED_GAP_VALUE"}}
    state["semantic_assumptions"] = [*state["semantic_assumptions"], stale]
    items, graphs, prefixes = _composition(run)
    found, found_audit = build_reviews(state, items, graphs=graphs, in_force_sha={}, prefixes=prefixes)
    check("an assumption whose value is not in the final artifact: no Review, listed as discarded NOT_SURVIVING",
          [r["kind"] for r in found] == ["TERM_MAPPING"]
          and [(d["kind"], d["reason"]) for d in found_audit["discarded"]] == [("VALUE_ASSUMPTION", "NOT_SURVIVING")])
    excluded = [dict(item, included=False) for item in items]
    found, found_audit = build_reviews(state, excluded, graphs={}, in_force_sha={}, prefixes=prefixes)
    check("a contribution left out of the document: no Review, discarded NOT_INCLUDED",
          not found and {d["reason"] for d in found_audit["discarded"]} == {"NOT_INCLUDED"})
    parsed = Graph().parse(data=run.result.shape, format="turtle")
    review = reviews(run)[0]
    # the delivered shapes.ttl is the emitted contributions composed (public IRIs); a Review
    # anchors the selected artifact by its own identity, and document_composition.review_anchor_shapes says where each
    # anchored shape is in the published document.
    emitted = Graph()
    for graph in graphs.values():
        emitted += graph
    again, _ = resolve_anchors({k: review[k] for k in ("constraint_id", "kind", "params")}, items[0], emitted,
                               prefixes=prefixes)
    where = run.result.details["document_composition"]["review_anchor_shapes"][review["review_id"]]
    check("anchors re-resolve identically on the emitted contributions (Reviews anchor exactly the emitted artifact), "
          "and every anchored shape is in the published shapes.ttl under its public IRI",
          [a["anchor_id"] for a in again] == [a["anchor_id"] for a in review["anchors"]]
          and set(where) == {a["anchor_id"] for a in review["anchors"]}
          and all((URIRef(iri), None, None) in parsed for iri in where.values()))


def dedup():
    run = term_run(WORDED)
    state = copy.deepcopy(run.state)
    first = state["semantic_assumptions"][0]
    twin = {**copy.deepcopy(first), "assumption_id": "SA:C1:8", "basis": {"origin": "LINKER_DEGRADED_TERM"},
            "source": "ONTOLOGY_SUPPORTED"}
    state["semantic_assumptions"] = [*state["semantic_assumptions"], twin]
    items, graphs, prefixes = _composition(run)
    found, _ = build_reviews(state, items, graphs=graphs, in_force_sha={}, prefixes=prefixes)
    check("two records of the same decision (same term, same mention) -> one Review carrying both sources",
          len(found) == 1 and {"SA:C1:1", "SA:C1:8"} <= {s["ref"] for s in found[0]["sources"]})
    other = copy.deepcopy(first)
    other["assumption_id"], other["decision"]["term"]["mention_id"] = "SA:C1:7", "C1.M1"
    state["semantic_assumptions"] = [*run.state["semantic_assumptions"], other]
    found, _ = build_reviews(state, items, graphs=graphs, in_force_sha={}, prefixes=prefixes)
    check("the same term for two different mentions -> two distinct Reviews, never merged",
          len(found) == 2 and len({r["issue_key"] for r in found}) == 2)


def _semantic(run):
    """Every semantic record of the run, graphs by digest: what Reviews must never change."""
    def plain(value):
        if isinstance(value, Graph):
            return graph_digest(value)
        if isinstance(value, dict):
            return {k: plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(v) for v in value]
        return value
    keys = ("ontology_linking_results", "ontology_target_selections", "semantic_groundings", "constraint_plans",
            "semantic_assumptions", "artifact_versions", "link_revision_log", "core_artifacts", "sparql_artifacts",
            "constraint_validations", "constraint_critiques", "constraint_corrections", "hitl_drafts", "integration_result")
    return json.dumps({k: plain(run.state.get(k)) for k in keys}, sort_keys=True, default=str)


def _details(run):
    details = copy.deepcopy(run.result.details)
    for key in ("reviews", "review_audit", "review_presentations", "execution_trace"):
        details.pop(key, None)
    for contribution in details.get("contributions") or ():
        contribution.pop("review_ids", None)
    # The call log records the ReviewAgent's own calls (made or not); every other call must be the same.
    details["model_call_log"] = [c for c in details.get("model_call_log") or () if c["role"] != "review_agent"]
    # (documented): the phase records persist the Reviews too; only their presentation-only fields (the ones
    # the ReviewAgent words) may differ, every semantic field of every Review is still compared.
    from text2shacl.review.presentation import LEGACY_PRESENTATION_FIELDS
    for review in ((details.get("phase_records") or {}).get("understanding") or {}).get("semantic_reviews") or ():
        for field in LEGACY_PRESENTATION_FIELDS:
            review.pop(field, None)
    return json.dumps(details, sort_keys=True, default=str)


def observational():
    worded, failed, absent = term_run(WORDED), term_run(RuntimeError("down")), term_run(review_model=False)
    check("Reviews are observational: links, selections, groundings, plans, assumptions, versions and LinkRevision records "
          "identical whether the ReviewAgent words, fails or is absent",
          _semantic(worded) == _semantic(failed) == _semantic(absent))
    import hashlib
    check("the shapes.ttl bytes are exactly the composed document (its digest was taken before any Review)",
          worded.result.details["document_sha256"] == hashlib.sha256(worded.result.shape.encode("utf-8")).hexdigest())
    check("  ... the shapes.ttl bytes, the status and every other detail too",
          worded.result.shape == failed.result.shape == absent.result.shape
          and worded.result.status == failed.result.status == absent.result.status
          and _details(worded) == _details(failed) == _details(absent))
    from text2shacl.workflows.full import workflow as system_module
    real = system_module.build_reviews
    system_module.build_reviews = lambda *args, **kwargs: ([], {"candidates": 0, "invalid": []})
    try:
        control = term_run(WORDED)
    finally:
        system_module.build_reviews = real
    check("against a control run whose ReviewManager does nothing: the same semantic records and the same shapes.ttl",
          _semantic(control) == _semantic(worded) and control.result.shape == worded.result.shape
          and control.result.status == worded.result.status and not reviews(control) and reviews(worded))
    state = worded.state
    before = _semantic(worded)
    items, graphs, prefixes = _composition(worded)
    build_reviews(state, items, graphs=graphs, in_force_sha={}, prefixes=prefixes)
    check("the ReviewManager reads the state and writes nothing back", _semantic(worded) == before)
    check("the run keeps its Reviews in semantic_reviews, the same as details.reviews",
          worded.state.get("semantic_reviews") == reviews(worded))


def ready_invariant():
    for name, run in (("CORE", p.execute(Run(s.CORE))),
                      ("person's term", o.with_revision(Run(p.book(TEXT, *UNLINKED), ontology=o.ONTOLOGY,
                                                            grounder=[p.has_property]), lambda r: EMAIL))):
        if name == "person's term":
            run.request = dataclasses.replace(run.request, ontology=o.ONTOLOGY, semantic_clarifications=(
                SemanticClarificationInput(kind="TERM", selector={"mention_text": "emergency contact"},
                                           answer={"iri": PHONE, "role": "property"}),))
            p.execute(run)
        items, _, _ = _composition(run)
        found, invalid = review_candidates(run.state, items, {})
        check(f"READY ({name}) has no candidate at all, hence no Review", run.result.status == "READY" and not found
              and not invalid and not reviews(run))


def review_findings():
    """Review findings for REVIEWS: each reproduced here before its fix."""
    run = term_run("[" * 1100 + "0" + "]" * 1100, "[" * 1100 + "0" + "]" * 1100)
    check("review 1: a reply whose JSON cannot even be decoded (too deep) is INVALID_OUTPUT, the run is not aborted",
          reviews(run) and reviews(run)[0]["fallback_reason"] == "INVALID_OUTPUT" and run.result.status == "REVIEW_REQUIRED")
    for reply in ("Replace it with ex:p.", "The assumed threshold is 1e99."):
        run = term_run(_reply(comment=reply), _reply(comment=reply))
        check(f'review 5/6:{reply!r} names an unsupported term or number: VALIDATION_FAILED',
              reviews(run)[0]["fallback_reason"] == "VALIDATION_FAILED")

    # the best effort binds only with evidence, so the phrase gap nominates the
    # contact properties (as p.contact_gap does for a mention gap).
    def phrase(messages):
        return {"status": "SEMANTIC_GAP", "gaps": [{"kind": "MISSING_TERM", "mention": None, "phrase": "emergency contact",
                                                    "role": "property", "detail": "missing term", "nominated": [
                                                        s.ref(messages, s.EX + uri) for uri in ("contactEmail", "contactPhone")]}]}

    def make():
        return Run(g.term_kit(), ontology=p.EXTRA, grounder=[phrase, p.contact_gap("C1.M2"), p.has_property])
    run = p.execute(make())
    check("review 2: a best effort on a phrase that is an existing mention records that mention: one Review, not two",
          kinds(run) == ["TERM_MAPPING"] and reviews(run)[0]["params"]["mention"]["mention_id"] == "C1.M2"
          and all(a["decision"]["term"]["mention_id"] == "C1.M2" for a in run.state["semantic_assumptions"]))
    run = g.hitl(make())
    g.answer(run, action="decline")
    chosen = run.state["semantic_assumptions"][0]["decision"]["term"]["iri"]
    g.answer(run, action="provide", supplied={"term": {"iri": chosen, "role": "property"}})
    check("review 2: a person then deciding that mention retires the best effort: no TERM_MAPPING against their choice",
          "TERM_MAPPING" not in kinds(run) and not [a for a in run.state["semantic_assumptions"] if a["kind"] == "TERM"])

    def ambiguous(messages, inverse=False, missing=False):
        ref = s.ref(messages, s.EX + "code")
        gap = {"kind": "AMBIGUOUS_INTERPRETATION", "detail": "direction", "alternatives": [
            {"summary": str(flag), "expression": {"kind": "CARDINALITY", "min_count": 1,
                                                  "path": [{"property": ref, "inverse": flag}]}} for flag in (inverse, not inverse)]}
        return {"status": "SEMANTIC_GAP", "gaps": [gap] + (p.contact_gap("C1.M3")(messages)["gaps"] if missing else [])}
    run = p.execute(Run(p.book("Every Book must have a code and an emergency contact.",
                               ("code", "PROPERTY", s.EX + "code", s.DATATYPE), ("emergency contact", "PROPERTY", None, ())),
                        ontology=p.EXTRA, grounder=[lambda m: ambiguous(m, False, True), lambda m: ambiguous(m, True)]))
    interpretation = [r for r in reviews(run) if r["kind"] == "INTERPRETATION"]
    final = next(g_["semantic_constraint"]["expression"] for g_ in run.state["semantic_groundings"])
    from text2shacl.understanding.grounding.semantic_completion import meaning_sha256
    stale = [r for r in audit(run).get("retired") or [] if r["origin"] == "AUTOMATIC_ALTERNATIVE"]
    check("review 3: two automatic readings both named I1 stay two issues; the one in the final SHACL is reviewed "
          "(the earlier reading is no longer the grounding, so its Assumption is retired STALE_READING, kept on "
          "the history, instead of staying active as a non-surviving candidate)",
          len(interpretation) == 1 and interpretation[0]["params"]["alternative"]["meaning_sha256"] == meaning_sha256(final)
          and [(r["reason"], r["suppression"]) for r in stale] == [("STALE_READING", "SUPERSEDED")]
          and len([a for a in run.state["semantic_assumptions"] if a["basis"]["origin"] == "AUTOMATIC_ALTERNATIVE"]) == 1)


def main():
    review_findings()
    automatic()
    resolution()
    failures()
    people()
    implementation()
    filtering()
    dedup()
    observational()
    ready_invariant()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
