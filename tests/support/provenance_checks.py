"""Provenance checks over the REAL pipeline runs (test-only; never imported by production code).

Every group runs scenarios (``expected_pipeline_corpus`` / ``expected_pipeline_scenarios``: the production orchestration, the
production Linker and Target Selector runners, strict scripted models) or a small new run built with the same harness,
and asserts what Text2SHACL's OWN provenance records — never the ``Ledger``, except to compare against it:

* the run's model-call log (``state["model_call_log"]`` = ``details["model_call_log"]``): every call with its role,
  constraint, node, prompt name/version, call kind (INITIAL / FORMAT_RETRY / CONSULTATION_FOLLOWUP / CONTEXT_RECOVERY),
  attempt and retry reason;
* each light-trace event's ``provenance`` (``details["execution_trace"]["events"][i]["provenance"]``): the decision the
  step made, its reason codes, its authority and evidence, the artifact it is about, and its model attempts;
* the per-constraint R3/R4 draft decisions (``state["draft_decisions"]`` / ``details["draft_decisions"]``);
* the per-constraint finalization records (``details["constraint_outcomes"]``), also after a run-level inconsistency;
* the Direct feature and the artifact digest on the Integrator entries and the selected contribution's ``selection``.

The groups only read: no production logic is duplicated. ``run_provenance(check)`` runs them all.
"""

from __future__ import annotations
from tests.support.paths import ROOT as TEST_ROOT

import copy
import io
import json
import os
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.support.expected_pipeline_harness as H  # noqa: E402
import tests.support.expected_pipeline_corpus as corpus  # noqa: E402
from tests.support.expected_pipeline_harness import E2E, iri  # noqa: E402
from tests.support.expected_pipeline_scenarios import BOOK, TITLE, TITLE_TERMS, TITLE_TEXT, min_count, single  # noqa: E402

# -- capturing the runs the scenarios build -------------------------------------------------------------------------

RUNS = []
_ORIGINAL_RUN = H.E2E.run


def _capturing_run(self):
    RUNS.append(self)
    return _ORIGINAL_RUN(self)


H.E2E.run = _capturing_run  # test-only: records which E2E objects ran (a resume mutates the same object)

_SCENARIOS = {item["id"]: item for item in corpus.SCENARIOS}
_CACHE = {}


def scenario(sid: str):
    """The (last) run a scenario built, run once per process; its own checks are not re-asserted here."""
    if sid not in _CACHE:
        if sid == "E2E-12":  # reads E2E-08H's run for it (the same suspended state)
            _CACHE[sid] = scenario("E2E-08H")
            return _CACHE[sid]
        before = len(RUNS)
        corpus.LAST.pop(sid, None)
        with redirect_stdout(io.StringIO()):
            _SCENARIOS[sid]["fn"](lambda name, ok: None, sid)
        # The scenario's own run when it names one (a resume scenario builds donors after it), else the last built.
        _CACHE[sid] = corpus.LAST.get(sid) or (RUNS[-1] if len(RUNS) > before else None)
    return _CACHE[sid]


def fresh(builder):
    """A new run of ``builder()`` (an unrun E2E), run quietly."""
    with redirect_stdout(io.StringIO()):
        return builder().run()


# -- views of Text2SHACL's own provenance --------------------------------------------------------------------------------

def call_log(run) -> list:
    return list((run.state or {}).get("model_call_log") or [])


def detail_call_log(run) -> list:
    return list((run.details or {}).get("model_call_log") or [])


def events(run, node=None) -> list:
    found = (run.details.get("execution_trace") or {}).get("events") if run.result is not None else \
        (run.state or {}).get("execution_trace")
    return [e for e in found or [] if node is None or e["node"] == node]


def provenance(run, node, cid=None, decision=None) -> list:
    """The provenance records of ``node``'s events (for ``cid``; of one ``decision`` kind), in trace order."""
    return [e["provenance"] for e in events(run, node) if e.get("provenance")
            and (cid is None or cid in e["constraint_ids"])
            and (decision is None or e["provenance"].get("decision") == decision)]


def last(items):
    return items[-1] if items else {}


def draft_decisions(run) -> list:
    return list((run.state or {}).get("draft_decisions") or [])


def draft_decision(run, cid) -> dict:
    return last([d for d in draft_decisions(run) if d["constraint_id"] == cid])


def outcome(run, cid) -> dict:
    return next((o for o in (run.details or {}).get("constraint_outcomes") or () if o["constraint_id"] == cid), {})


def roles(log) -> dict:
    counted = {}
    for record in log:
        counted[record["role"]] = counted.get(record["role"], 0) + 1
    return counted


# -- the prompt versions every model-backed agent must record --------------------------------------------------------

def expected_versions() -> dict:
    """Role -> the prompt versions its calls may carry (each the agent's own constant)."""
    from text2shacl.generation.critic import agent as constraint_critic
    from text2shacl.generation import corrector
    from text2shacl.generation.direct_sparql import synthesizer as direct_sparql_synthesizer
    from text2shacl.generation import hitl_draft_fallback
    from text2shacl.understanding import requirement_decomposer
    from text2shacl.composition import review_agent
    from text2shacl.understanding.linking import decision as ontology_linker
    from text2shacl.understanding.linking import agent as ontology_linker_agent
    from text2shacl.understanding.linking import mention_extractor as ontology_mention_extractor
    from text2shacl.understanding.grounding import grounder as ontology_semantic_grounder
    from text2shacl.understanding.target_selection import selector as ontology_target_selector

    return {
        "decomposer": {getattr(requirement_decomposer, "DECOMPOSER_PROMPT_VERSION", "missing")},
        "ontology_mention_extractor": {ontology_mention_extractor.MENTION_EXTRACTOR_PROMPT_VERSION},
        "ontology_linker": {ontology_linker_agent.LINKER_PROMPT_VERSION, ontology_linker_agent.LINKER_REVISION_PROMPT_VERSION,
                            ontology_linker_agent.LINKER_CONTEXT_PROMPT_VERSION,
                            getattr(ontology_linker, "BEST_EFFORT_CHOICE_PROMPT_VERSION", "missing")},
        "ontology_target_selector": {ontology_target_selector.TARGET_SELECTOR_PROMPT_VERSION},
        "grounder": {ontology_semantic_grounder.SEMANTIC_GROUNDER_PROMPT_VERSION},
        "direct_synthesizer": {getattr(direct_sparql_synthesizer, "DIRECT_SYNTHESIZER_PROMPT_VERSION", "missing")},
        "hitl_draft_fallback": {getattr(hitl_draft_fallback, "HITL_DRAFT_PROMPT_VERSION", "missing")},
        "critic_cases": {constraint_critic.CRITIC_CASES_PROMPT_VERSION},
        "critic_review": {constraint_critic.CRITIC_REVIEW_PROMPT_VERSION},
        "corrector": {corrector.CORRECTOR_PROMPT_VERSION},
        "review_agent": {getattr(review_agent, "REVIEW_AGENT_PROMPT_VERSION", "missing")},
    }


CALL_FIELDS = {"seq", "component", "role", "constraint_id", "node", "prompt_name", "prompt_version", "purpose",
               "call_kind", "attempt", "retry_reason", "context_round", "recovery_index",
               # extends the record with each attempt's lifecycle:
               # its operation and what came of it — still identifiers and codes only.
               "operation_id", "operation_attempt", "subject", "provider_result", "finish", "disposition",
               "rejection_code", "rejection_cause", "result", "retry_eligible", "retry_disposition"}


# -- the groups -----------------------------------------------------------------------------------------------------

# Scenarios that together exercise every model-backed role of the pipeline (ReviewAgent aside: no model in E2E).
ROLE_SCENARIOS = ("E2E-02", "E2E-04", "E2E-06", "E2E-08", "E2E-11", "E2E-21", "E2E-30")


def g01_prompt_versions(check):
    """Every actual call of every model-backed agent carries its prompt name and version, tied to the call."""
    versions = expected_versions()
    seen = {}
    for sid in ROLE_SCENARIOS:
        run = scenario(sid)
        for record in call_log(run):
            seen.setdefault(record["role"], set()).add(record["prompt_version"])
            check(f"G01 {sid} call {record.get('seq')} ({record.get('role')}): prompt_name/prompt_version recorded and "
                  f"the agent's own ({record.get('prompt_version')})",
                  record.get("prompt_version") in versions.get(record.get("role"), set())
                  and record.get("prompt_name") == str(record.get("prompt_version")).rsplit("/", 1)[0])
    required = ("decomposer", "ontology_mention_extractor", "ontology_linker", "ontology_target_selector", "grounder",
                 "direct_synthesizer", "hitl_draft_fallback", "critic_cases", "critic_review",
                "corrector")
    check(f"G01 the scenarios exercise every required model-backed role ({sorted(set(required) - set(seen))} missing)",
          set(required) <= set(seen))
    for role, constants in versions.items():
        check(f"G01 {role}: a versioned prompt constant exists ({sorted(constants)})", "missing" not in constants)


def g02_call_log_shape(check):
    """A call record holds identifiers and codes only — no prompt body, reply, credential or gold."""
    for sid in ROLE_SCENARIOS:
        run = scenario(sid)
        log = call_log(run)
        check(f"G02 {sid} the production call log exists and is the result's ({len(log)} calls)",
              bool(log) and log == detail_call_log(run))
        check(f"G02 {sid} every record has exactly the call fields", all(set(r) == CALL_FIELDS for r in log))
        check(f"G02 {sid} seq is 1..n in order (run-local, deterministic)",
              [r["seq"] for r in log] == list(range(1, len(log) + 1)))
        text = json.dumps(log)
        check(f"G02 {sid} no prompt body, reply text or secret in the log (short values only)",
              all(len(str(v)) <= 80 for r in log for v in r.values())
              and not any(word in text for word in ("INPUT\n", "You ", "api_key", "token", "Bearer", "gold")))


def g03_decomposer_retry(check):
    """Decomposer format retry: attempt 1 (malformed), retry reason, attempt 2 (valid), then success."""
    def build():
        run = E2E(TITLE_TEXT)
        run.expect("decomposer", "decompose", "not JSON at all")
        run.expect("decomposer", "decompose_retry", {"constraints": [{"text": TITLE_TEXT, "logical_operator": None}]},
                   retry=True)
        return run.linking("C1", TITLE_TERMS).select("C1", BOOK).ground("C1", min_count("title"))
    run = fresh(build)
    check(f"G03 strict script: the retried decomposition ran as scripted ({run.strict_problems()})",
          not run.strict_problems())
    calls = [r for r in call_log(run) if r["role"] == "decomposer"]
    check(f"G03 call log: attempt 1 INITIAL, then attempt 2 FORMAT_RETRY for malformed_json "
          f"({[(r['attempt'], r['call_kind'], r['retry_reason']) for r in calls]})",
          [(r["attempt"], r["call_kind"], r["retry_reason"]) for r in calls]
          == [(1, "INITIAL", None), (2, "FORMAT_RETRY", "malformed_json")])
    decided = last(provenance(run, "decompose", decision="DECOMPOSITION"))
    model = decided.get("model") or {}
    check(f"G03 the decomposition event: attempt_count 2, 1 format retry, its reason, the prompt version ({model})",
          model.get("model_calls") == 2 and model.get("format_retries") == 1
          and model.get("retry_reasons") == ["malformed_json"]
          and model.get("prompt_versions") == sorted(expected_versions()["decomposer"]))
    check(f"G03 the decomposition event lists the constraints and their source mapping ({decided.get('constraint_ids')})",
          decided.get("constraint_ids") == ["C1"] and "C1" in (decided.get("source_texts") or {}))
    check("G03 final: decomposed and READY", run.status == "READY")


def g04_grounder_retry(check):
    """Grounder format retry, exact attempt numbering, never a semantic round."""
    run = scenario("E2E-30")
    calls = [r for r in call_log(run) if r["role"] == "grounder"]
    check(f"G04 call log: INITIAL attempt 1, FORMAT_RETRY attempt 2 (malformed_json), both context round 0 "
          f"({[(r['attempt'], r['call_kind'], r['retry_reason'], r['context_round']) for r in calls]})",
          [(r["attempt"], r["call_kind"], r["retry_reason"], r["context_round"]) for r in calls]
          == [(1, "INITIAL", None, 0), (2, "FORMAT_RETRY", "malformed_json", 0)])
    grounding = provenance(run, "ground", "C1", "GROUNDING")
    model = last(grounding).get("model") or {}
    check(f"G04 one grounding decision (not two rounds) with attempt_count 2 and the retry reason ({model})",
          len(grounding) == 1 and model.get("model_calls") == 2 and model.get("format_retries") == 1
          and model.get("retry_reasons") == ["malformed_json"] and last(grounding).get("context_round") == 0)
    run = scenario("E2E-10")
    calls = [r for r in call_log(run) if r["role"] == "grounder"]
    check(f"G04 E2E-10: a semantic round is a context round, never a retry: round 0 INITIAL; round 1 INITIAL then "
          f"FORMAT_RETRY ({[(r['context_round'], r['call_kind']) for r in calls]})",
          [(r["context_round"], r["call_kind"], r["attempt"]) for r in calls]
          == [(0, "INITIAL", 1), (1, "INITIAL", 1), (1, "FORMAT_RETRY", 2)])


def g05_direct_feature(check, sid="E2E-05", corrected=False):
    """The admitted Direct feature, the same through every stage up to the final contribution."""
    run = scenario(sid)
    cid = "C1"
    grounding = run.grounding(cid) or {}
    feature = (grounding.get("reason") or {}).get("feature")
    synthesis = next((r for r in (run.state or {}).get("direct_sparql_synthesis_results") or ()
                      if r["constraint_id"] == cid), {})
    critique = run.critique(cid) or {}
    correction = run.correction(cid) or {}
    entry = run.entry(cid) or {}
    selection = (run.contribution(cid) or {}).get("selection") or {}
    stages = {"grounder": feature,
              "plan": last(provenance(run, "plan", cid)).get("admitted_direct_feature"),
              "synthesizer": (synthesis.get("trace") or {}).get("admitted_direct_feature"),
              "synthesis_event": last(provenance(run, "direct_synthesis", cid)).get("semantic_authority", {}).get(
                  "admitted_direct_feature"),
              "critic": ((critique.get("trace") or {}).get("review_scope") or {}).get("direct_feature"),
              "integration_entry": entry.get("admitted_direct_feature"),
              "selected_contribution": selection.get("admitted_direct_feature"),
              "constraint_outcome": outcome(run, cid).get("admitted_direct_feature")}
    if corrected:
        stages["corrector"] = (correction.get("trace") or {}).get("admitted_direct_feature")
    check(f"G05 {sid} the admitted feature is QUALIFIED_VALUE_COUNT and identical at every stage ({stages})",
          feature == "QUALIFIED_VALUE_COUNT" and all(value == feature for value in stages.values()))
    check(f"G05 {sid} the selected contribution keeps generation mode, digest and corrected flag "
          f"({selection.get('artifact_digest')}, {outcome(run, cid).get('corrected')})",
          selection.get("artifact_digest") == entry.get("artifact_digest") is not None
          and outcome(run, cid).get("artifact_digest") == entry.get("artifact_digest")
          and outcome(run, cid).get("generation_mode") == "SYNTHESIZED_FROM_REQUIREMENT"
          and outcome(run, cid).get("corrected") is corrected and selection.get("corrected") is corrected)


def g05b_direct_feature_corrected(check):
    """The corrected Direct path: the same feature through the Corrector too, and the corrected flag kept."""
    g05_direct_feature(check, "E2E-06", corrected=True)


def g06_direct_feature_never_structured_authority(check):
    """The Direct feature is never semantic authority for a structured route."""
    for sid in ("E2E-01", "E2E-03"):
        run = scenario(sid)
        entry, sel = run.entry("C1") or {}, (run.contribution("C1") or {}).get("selection") or {}
        check(f"G06 {sid} no Direct feature on a structured entry/selection/outcome",
              "admitted_direct_feature" in entry and entry["admitted_direct_feature"] is None
              and sel.get("admitted_direct_feature") is None and outcome(run, "C1").get("admitted_direct_feature") is None)


def g07_draft_generated(check):
    """A constraint the normal path left without an artifact: GENERATED, with its exact policy reason."""
    run = scenario("E2E-08")
    decided = draft_decision(run, "C1")
    draft = next((d for d in (run.state or {}).get("hitl_drafts") or () if d["constraint_id"] == "C1"), {})
    check(f"G07 E2E-08 C1 draft decision GENERATED, the normal-path outcome as reason, the draft's status ({decided})",
          decided.get("decision") == "GENERATED" and decided.get("normal_path_outcome") == draft.get("normal_path_outcome")
          and decided.get("reason") == (draft.get("normal_path_outcome") or {}).get("reason_code")
          and decided.get("draft_status") == draft.get("status") == "DRAFTED" and decided.get("draft_path") == "R3")
    fallback = provenance(run, "hitl_draft_fallback", "C1")
    check(f"G07 the fallback trace event records the decision and the R3 prompt version ({last(fallback)})",
          last(fallback).get("decision") == "DRAFT" and last(fallback).get("draft_decision") == "GENERATED"
          and (last(fallback).get("model") or {}).get("prompt_versions") == sorted(expected_versions()["hitl_draft_fallback"]))


def g08_draft_not_generated(check):
    """Per constraint, why no draft — approved artifact, NO_CONSTRAINT, structured route final."""
    run = scenario("E2E-24")  # Core + SPARQL + Direct + NO_CONSTRAINT
    found = {cid: (draft_decision(run, cid).get("decision"), draft_decision(run, cid).get("reason"))
             for cid in ("C1", "C2", "C3", "C4")}
    check(f"G08 E2E-24 every constraint has its own draft decision: approved -> NOT_GENERATED "
          f"APPROVED_ARTIFACT_EXISTS; NO_CONSTRAINT -> NOT_APPLICABLE ({found})",
          found == {"C1": ("NOT_GENERATED", "APPROVED_ARTIFACT_EXISTS"), "C2": ("NOT_GENERATED", "APPROVED_ARTIFACT_EXISTS"),
                    "C3": ("NOT_GENERATED", "APPROVED_ARTIFACT_EXISTS"), "C4": ("NOT_APPLICABLE", "NO_CONSTRAINT")})
    run = scenario("E2E-17")
    decided = draft_decision(run, "C1")
    check(f"G08 E2E-17 a structured route that ran and failed: NOT_GENERATED STRUCTURED_FAILURE_NO_NL_FALLBACK ({decided})",
          (decided.get("decision"), decided.get("reason")) == ("NOT_GENERATED", "STRUCTURED_FAILURE_NO_NL_FALLBACK"))
    run = scenario("E2E-16")
    decided = draft_decision(run, "C1")
    check(f"G08 E2E-16 a run stopped by a software failure: BLOCKED SYSTEM_ERROR, the error type kept ({decided})",
          (decided.get("decision"), decided.get("reason"), decided.get("system_error_type"))
          == ("BLOCKED", "SYSTEM_ERROR", "invalid_core_plan"))
    for sid in ("E2E-01", "E2E-24", "E2E-17", "E2E-16", "E2E-08", "E2E-15", "E2E-28", "E2E-25"):
        run = scenario(sid)
        cids = [c["constraint_id"] for c in run.constraints()]
        check(f"G08 {sid} every constraint reaching finalization has exactly one current draft decision",
              cids and all(draft_decision(run, cid).get("decision") in ("GENERATED", "NOT_GENERATED", "NOT_APPLICABLE",
                                                                        "BLOCKED") for cid in cids)
              and (run.details.get("draft_decisions") or []) == draft_decisions(run))


def g09_draft_hitl_suspended(check):
    """Under HITL suspension the run decides no draft, and says so per constraint."""
    run = scenario("E2E-08H")
    decided = draft_decision(run, "C1")
    pending = ((run.state or {}).get("pending_interaction") or {}).get("request") or {}
    check(f"G09 E2E-08H C1: BLOCKED HITL_SUSPENDED with the pending interaction, distinct from an ordinary no-draft "
          f"({decided})", (decided.get("decision"), decided.get("reason")) == ("BLOCKED", "HITL_SUSPENDED")
          and decided.get("interaction_id") == pending.get("interaction_id") is not None)


def _inconsistent_two_constraints():
    """C1 and C2 both approved; then C2 gets a second, unrelated approved artifact (the E2E-26 seam) and the run resumes
    at integrate: duplicate_artifact for C2, while C1's approved state must stay traceable."""
    run = fresh(corpus.title_and_isbn)

    def duplicate(state):
        from text2shacl.generation.artifact_lineage import artifact_digest
        second = next(a for a in state["core_artifacts"] if a["constraint_id"] == "C2")
        other = corpus._graph_plus(second, corpus._deactivated)
        validation = next(v for v in state["constraint_validations"] if v["constraint_id"] == "C2")
        state["core_artifacts"] = [*state["core_artifacts"], other]
        state["constraint_validations"] = [*state["constraint_validations"],
                                           {**validation, "artifact_digest": artifact_digest(other)}]
        return state

    with redirect_stdout(io.StringIO()):
        corpus.resume_at(run, "integrate", duplicate)
    return run


def g10_inconsistent_run_keeps_outcomes(check):
    """/a run-level inconsistency keeps per-constraint finalization records; nothing fake is emitted."""
    run = scenario("E2E-26")
    c1 = outcome(run, "C1")
    check(f"G10 E2E-26 FAILED with no contribution list, yet C1 has a finalization record naming the inconsistency "
          f"({c1})", run.status == "FAILED" and c1.get("inconsistency") == "duplicate_artifact"
          and c1.get("emitted") is False and c1.get("run_error_constraint") is True)
    run = _inconsistent_two_constraints()
    c1, c2 = outcome(run, "C1"), outcome(run, "C2")
    error = run.system_error() or {}
    check(f"G10 two constraints: duplicate_artifact names C2 ({error.get('type')}, {error.get('constraint_id')})",
          error.get("type") == "duplicate_artifact" and error.get("constraint_id") == "C2" and run.status == "FAILED")
    check(f"G10 C2 (the offender): inconsistency duplicate_artifact, not emitted, no fabricated contribution ({c2})",
          c2.get("inconsistency") == "duplicate_artifact" and c2.get("emitted") is False
          and c2.get("run_error_constraint") is True and c2.get("contribution_status") is None)
    digest = next(v["artifact_digest"] for v in run.state["constraint_validations"] if v["constraint_id"] == "C1")
    check(f"G10 C1 (unrelated): its approved state and digest stay traceable, but nothing is emitted ({c1})",
          c1.get("approved") is True and c1.get("artifact_digest") == digest and c1.get("emitted") is False
          and c1.get("generation_mode") == "COMPILED_CORE" and c1.get("run_error_constraint") is False
          and c1.get("no_contribution_reason") == "RUN_FAILED")
    check("G10 no draft hides it: both constraints BLOCKED SYSTEM_ERROR",
          all((draft_decision(run, c).get("decision"), draft_decision(run, c).get("reason"))
              == ("BLOCKED", "SYSTEM_ERROR") for c in ("C1", "C2")))


def g11_link_revision_skip(check):
    """LinkRevision considered and skipped for no new evidence, without a model call."""
    run = scenario("E2E-12")
    revisions = provenance(run, "resolve_semantic_gaps", "C1", "LINK_REVISION")
    refused = [p for p in revisions if p.get("reason_code") == "no_new_evidence"]
    check(f"G11 E2E-12 the revision event: SKIP, REFUSED, no_new_evidence, the request id and the unchanged link "
          f"({last(refused)})", bool(refused) and last(refused).get("category") == "SKIP"
          and last(refused).get("status") == "REFUSED" and last(refused).get("revision_request_id")
          and last(refused).get("new_link_id") is None)
    check("G11 no revision model call (no call with purpose link_revision)",
          not any(r.get("purpose") == "link_revision" for r in call_log(run)))
    run = scenario("E2E-11")
    revised = [p for p in provenance(run, "resolve_semantic_gaps", "C1", "LINK_REVISION") if p.get("status") == "REVISED"]
    calls = [r for r in call_log(run) if r.get("purpose") == "link_revision"]
    check(f"G11 E2E-11 a legitimate revision: REVISED with the old and the new link, and its revision prompt call "
          f"({last(revised)}, {[(r['prompt_version']) for r in calls]})",
          bool(revised) and last(revised).get("previous_link_id") and last(revised).get("new_link_id")
          and last(revised).get("previous_link_id") != last(revised).get("new_link_id") and len(calls) == 1)


def g12_target_provenance(check):
    """Model, deterministic and best-effort targets are distinguishable, and history is appended."""
    run = scenario("E2E-01")
    selected = provenance(run, "select_ontology_target", "C1", "TARGET_SELECTION")
    check(f"G12 E2E-01 model-selected target: authority MODEL, decided_by model_selection, its prompt call "
          f"({last(selected)})", len(selected) == 1 and last(selected).get("authority") == "MODEL"
          and last(selected).get("decided_by") == "model_selection" and last(selected).get("selected") is True
          and (last(selected).get("model") or {}).get("model_calls") == 1)
    run = scenario("E2E-13")
    selected = provenance(run, "select_ontology_target", "C1", "TARGET_SELECTION")
    check(f"G12 E2E-13 inherited scope: authority DETERMINISTIC (deterministic_inherited_scope), no model call "
          f"({last(selected)})", last(selected).get("authority") == "DETERMINISTIC"
          and last(selected).get("decided_by") == "deterministic_inherited_scope" and not last(selected).get("model"))
    run = scenario("E2E-14")
    selected = provenance(run, "select_ontology_target", "C1", "TARGET_SELECTION")
    best = provenance(run, "resolve_semantic_gaps", "C1", "TARGET_SELECTION")
    assumption = next((a for a in run.state.get("semantic_assumptions") or () if a["kind"] == "TARGET"), {})
    check(f"G12 E2E-14 the Selector's own decision stays in the trace: no target, its none_reason "
          f"({last(selected)})", len(selected) == 1 and last(selected).get("selected") is False
          and last(selected).get("authority") == "NONE" and last(selected).get("none_reason"))
    check(f"G12 E2E-14 then a separate best-effort decision: SUPERSESSION, authority BEST_EFFORT, its strategy and "
          f"assumption, superseding the Selector's ({last(best)})",
          len(best) == 1 and last(best).get("category") == "SUPERSESSION" and last(best).get("authority") == "BEST_EFFORT"
          and last(best).get("strategy") == ((assumption.get("decision") or {}).get("target") or {}).get("strategy")
          and last(best).get("assumption_id") == assumption.get("assumption_id")
          and (last(best).get("supersedes") or {}).get("decided_by") == "model_selection")
    check("G12 the final state holds only the current (best-effort) selection",
          ((run.target_selection("C1") or {}).get("decision") or {}).get("decided_by", {}).get("method")
          == "automatic_best_effort")


def g13_context_provenance(check):
    """Each expansion round, its question, new evidence and why the consultation stopped."""
    run = scenario("E2E-10")
    rounds = provenance(run, "expand_grounding_context", "C1", "CONTEXT_EXPANSION")
    check(f"G13 E2E-10 one round: question DOMAIN_RANGE, no new evidence, stop NO_NEW_EVIDENCE (final attempt granted) "
          f"({rounds})", len(rounds) == 1 and rounds[0].get("round") == 1 and rounds[0].get("question") == "DOMAIN_RANGE"
          and rounds[0].get("new_facts") == 0 and rounds[0].get("no_new_evidence") is True
          and rounds[0].get("stop_reason") == "NO_NEW_EVIDENCE")
    grounding = provenance(run, "ground", "C1", "GROUNDING")
    check(f"G13 E2E-10 the grounder's decisions: round 0 RETRIEVE_MORE_CONTEXT, round 1 final attempt GROUNDED "
          f"({[(g.get('context_round'), g.get('status'), g.get('final_attempt')) for g in grounding]})",
          [(g.get("context_round"), g.get("status"), g.get("final_attempt")) for g in grounding]
          == [(0, "RETRIEVE_MORE_CONTEXT", False), (1, "GROUNDED", True)])
    run = scenario("E2E-09")
    rounds = provenance(run, "expand_grounding_context", "C1", "CONTEXT_EXPANSION")
    check(f"G13 E2E-09 one round with new evidence: HIERARCHY, new facts > 0, no stop ({rounds})",
          len(rounds) == 1 and rounds[0].get("question") == "HIERARCHY" and rounds[0].get("new_facts", 0) > 0
          and rounds[0].get("stop_reason") is None)


def g14_grounding_authority(check):
    """The grounding's status, IR identity, and authorized refs kept apart from evidence."""
    run = scenario("E2E-09")
    grounding = last(provenance(run, "ground", "C1", "GROUNDING"))
    authority = grounding.get("authority") or {}
    check(f"G14 E2E-09 authority: the authorized terms by their stable refs (link ids) and sources, exactly the "
          f"grounding input's, never an evidence entity ({authority})",
          authority.get("authorized") and all(str(t.get("ref", "")).startswith("L:") and t.get("source") == "link"
                                              for t in authority["authorized"])
          and {t["uri"] for t in authority["authorized"]} == run.authorized("C1")
          and iri("wrote") not in {t["uri"] for t in authority["authorized"]}
          and (authority.get("target") or {}).get("link_ids") == ["L:C1.M1#1"])
    check(f"G14 E2E-09 evidence is separate: the fact ids the IR cites ({grounding.get('evidence_fact_ids')})",
          isinstance(grounding.get("evidence_fact_ids"), list))
    check(f"G14 E2E-09 GROUNDED with its root kind and IR digest ({grounding.get('root_kind')}, {grounding.get('ir_digest')})",
          grounding.get("status") == "GROUNDED" and grounding.get("root_kind") == "CARDINALITY"
          and isinstance(grounding.get("ir_digest"), str) and len(grounding["ir_digest"]) == 64)
    run = scenario("E2E-15")
    grounding = last(provenance(run, "ground", "C1", "GROUNDING"))
    check(f"G14 E2E-15 NO_CONSTRAINT with its reason ({grounding})", grounding.get("status") == "NO_CONSTRAINT"
          and grounding.get("no_constraint_reason") == "PERMISSION_ONLY")
    run = scenario("E2E-08")
    grounding = provenance(run, "ground", "C1", "GROUNDING")
    check(f"G14 E2E-08 SEMANTIC_GAP with its gap kinds ({[g.get('gap_kinds') for g in grounding]})",
          grounding and all(g.get("status") == "SEMANTIC_GAP" and g.get("gap_kinds") == ["MISSING_TERM"] for g in grounding))
    run = scenario("E2E-05")
    grounding = last(provenance(run, "ground", "C1", "GROUNDING"))
    check(f"G14 E2E-05 DIRECT_SYNTHESIS_REQUIRED with its feature ({grounding.get('direct_feature')})",
          grounding.get("status") == "DIRECT_SYNTHESIS_REQUIRED" and grounding.get("direct_feature") == "QUALIFIED_VALUE_COUNT")


def g15_planner(check):
    """COMPILED_CORE, COMPILED_SPARQL and Direct/SKIPPED routes, each with its reasons."""
    for sid, expected in (("E2E-01", ("PLANNED", "CORE", None)), ("E2E-03", ("PLANNED", "SPARQL", None)),
                          ("E2E-05", ("SKIPPED", None, "direct_synthesis_required"))):
        run = scenario(sid)
        plan = last(provenance(run, "plan", "C1", "GENERATION_ROUTE"))
        check(f"G15 {sid} route ({plan.get('status')}, {plan.get('implementation')}, {plan.get('skip_reason')}) and "
              f"its route family / reason codes ({plan.get('route')}, {plan.get('reasons')})",
              (plan.get("status"), plan.get("implementation"), plan.get("skip_reason")) == expected
              and isinstance(plan.get("reasons"), list) and isinstance(plan.get("route"), dict)
              and plan["route"].get("route_family"))


def g16_generation_and_approval(check):
    """Each artifact: mode, digest, semantic authority, prompt (synthesized) or none (compiled); the
    validation approves that exact digest, which the integration and the selection carry."""
    for sid, node, mode, kind in (("E2E-01", "generate_core", "COMPILED_CORE", "SEMANTIC_IR"),
                                  ("E2E-03", "generate_compiled_sparql", "COMPILED_SPARQL", "SEMANTIC_IR"),
                                  ("E2E-05", "direct_synthesis", "SYNTHESIZED_FROM_REQUIREMENT", "ADMITTED_DIRECT_CONTRACT")):
        run = scenario(sid)
        made = last(provenance(run, node, "C1", "ARTIFACT"))
        validated = last(provenance(run, "validate", "C1", "VALIDATION"))
        entry = run.entry("C1") or {}
        grounding = last(provenance(run, "ground", "C1", "GROUNDING"))
        authority = made.get("semantic_authority") or {}
        check(f"G16 {sid} the {node} artifact: mode {made.get('generation_mode')}, digest, authority {authority}",
              made.get("generation_mode") == mode and made.get("artifact_digest") and authority.get("kind") == kind
              and (authority.get("ir_digest") == grounding.get("ir_digest") if kind == "SEMANTIC_IR"
                   else authority.get("admitted_direct_feature") == grounding.get("direct_feature")))
        synthesized = mode.startswith("SYNTHESIZED")
        check(f"G16 {sid} prompt version only when synthesized ({made.get('prompt_version')})",
              bool(made.get("prompt_version")) == synthesized)
        selection = (run.contribution("C1") or {}).get("selection") or {}
        check(f"G16 {sid} the validation is about that exact digest, the integration and the selection carry it",
              validated.get("artifact_digest") == made.get("artifact_digest") == entry.get("artifact_digest")
              == selection.get("artifact_digest")
              and validated.get("category") == "APPROVAL" and validated.get("status") == "VALID")


def g17_critic_corrector(check):
    """Critic and Corrector provenance stays reconstructable, under the same call log."""
    run = scenario("E2E-06")
    critiques = provenance(run, "criticise", "C1", "CRITIQUE")
    corrections = provenance(run, "correct", "C1", "CORRECTION")
    correction = run.correction("C1") or {}
    check(f"G17 E2E-06 critique decision with its prompt versions ({[(c.get('status'), (c.get('model') or {}).get('prompt_versions')) for c in critiques]})",
          critiques and (critiques[0].get("model") or {}).get("prompt_versions")
          == sorted(expected_versions()["critic_cases"] | expected_versions()["critic_review"]))
    check(f"G17 E2E-06 correction: round, recovery index, authority, feature, prompt ({last(corrections)})",
          last(corrections).get("status") == "CORRECTED" and last(corrections).get("recovery_index") == 1
          and last(corrections).get("correction_round") == (correction.get("trace") or {}).get("correction_round")
          and last(corrections).get("semantic_authority") == "ADMITTED_DIRECT_CONTRACT"
          and (last(corrections).get("model") or {}).get("prompt_versions") == sorted(expected_versions()["corrector"]))
    calls = [r for r in call_log(run) if r["role"] == "corrector"]
    check(f"G17 E2E-06 the corrector's call is in recovery round 1 ({[(r['recovery_index'], r['call_kind']) for r in calls]})",
          [(r["recovery_index"], r["call_kind"]) for r in calls] == [(1, "INITIAL")])
    run = scenario("E2E-01")
    critique = last(provenance(run, "criticise", "C1"))
    check(f"G17 E2E-01 Critic skipped on a structured route: SKIP with its eligibility reason ({critique})",
          critique.get("category") == "SKIP" and critique.get("reason_code") == "compiled_from_ir")


def g18_calls_from_production(check):
    """The production log alone gives the calls per agent and the retries — equal to the
    strict ledger for every scenario that ran."""
    for item in corpus.SCENARIOS:
        run = scenario(item["id"])
        if run is None or run.result is None and not run.state:
            continue
        log = call_log(run)
        check(f"G18{item['id']} calls per role from the production log == the ledger ({roles(log)} vs {run.calls()})", roles(log) == run.calls())
        check(f"G18 {item['id']} format retries from the production log == the ledger's ({run.retries()})",
              sum(r["call_kind"] == "FORMAT_RETRY" for r in log) == run.retries())


def g19_final_report(check):
    """A successful run's details keep the route, mode, digest, selection reason, Direct feature and corrected
    flag per constraint; the SHACL document carries none of it."""
    run = scenario("E2E-24")
    for cid in ("C1", "C2", "C3"):
        item = outcome(run, cid)
        entry = run.entry(cid) or {}
        check(f"G19 E2E-24 {cid} outcome: emitted, route, mode, digest, selection reason, corrected ({item})",
              item.get("emitted") is True and item.get("route") and item.get("generation_mode") == entry.get("generation_mode")
              and item.get("artifact_digest") == entry.get("artifact_digest") and item.get("selection_reason")
              == entry.get("selection_reason") and item.get("corrected") is False)
    check("G19 E2E-24 C4 NO_CONSTRAINT: no contribution emitted, reason recorded",
          outcome(run, "C4").get("emitted") is False and outcome(run, "C4").get("no_contribution_reason") == "NO_CONSTRAINT")
    check("G19 the SHACL document holds no provenance field", "model_call_log" not in run.result.shape
          and "draft_decision" not in run.result.shape and "prompt_version" not in run.result.shape)


def g20_resume(check):
    """A resumed run goes on with the same call log, and what a person's answer replaced stays recorded."""
    run = scenario("R-01")
    log = call_log(run)
    check(f"G20 R-01 the resumed run's call log continues the first run's (seq 1..n, one log) ({len(log)} calls)",
          [r["seq"] for r in log] == list(range(1, len(log) + 1)) and roles(log) == run.calls())
    resumed = provenance(run, "resume_with_interaction", "C1", "RESUME")
    stale = last(resumed).get("stale_records") or {}
    check(f"G20 R-01 the answer is a recorded decision: SUPERSESSION of the earlier selection (no target), with the "
          f"interaction id and action ({last(resumed).get('interaction_id')}, {last(resumed).get('action')})",
          len(resumed) == 1 and last(resumed).get("category") == "SUPERSESSION"
          and (last(resumed).get("superseded_selection") or {}).get("selected") is False
          and last(resumed).get("action") in ("select", "provide"))
    check(f"G20 R-01 the obsolete Direct history injected into the persisted state is recorded as stale (dropped, never "
          f"reused): its grounding, Direct synthesis, validation and critique ({stale})",
          {"semantic_groundings", "direct_sparql_synthesis_results", "constraint_validations",
           "constraint_critiques"} <= set(stale))
    selected = provenance(run, "select_ontology_target", "C1", "TARGET_SELECTION")
    first = [e["seq"] for e in events(run, "select_ontology_target") if e.get("provenance")]
    later = [e["seq"] for e in events(run, "resume_with_interaction")]
    check(f"G20 R-01 the Selector's earlier decision stays in the trace, before the resume ({first}, {later})",
          len(selected) >= 1 and first and later and first[0] < later[0])


def g21_no_behavior_from_provenance(check):
    """Production imports no evaluation code; no gold/reference material in production provenance."""
    import ast
    import pathlib

    root = pathlib.Path(str(TEST_ROOT)) / "src" / "text2shacl"
    offending = []
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                if any((n.startswith(("evaluation", "tests", "step23", "step24")) or n.split(".")[0] in (
                        'corrector_corpus',
                        'critic_corpus',
                        'direct_corpus',
                        'integration_corpus',
                        'direct_route_fixture',
                        'grounder_contract_followup_mutations',
                        'grounder_contract_mutations',
                        'grounder_context_mutations',
                        'direct_admission_mutations',
                        'direct_corpus_mutations',
                        'semantic_fidelity_mutations',
                        'critic_mutations',
                        'corrector_mutations',
                        'integration_mutations',
                        'expected_pipeline_corpus',
                        'expected_pipeline_harness',
                        'expected_pipeline_mutation_set',
                        'expected_pipeline_scenarios',
                        'provenance_mutation_set',
                        'provenance_checks',
                        'assumptions_reviews_checks',
                        'assumptions_reviews_mutation_set',
                        'review_presentation_mutation_set',
                        'review_presentation_checks',
                        'truncation_mutation_set',
                        'truncation_checks',
                        'truncation_audit',
                        'lifecycle_checks',
                        'lifecycle_mutation_set',
                        'redundancy_mutation_set',
                        'redundancy_checks',
                        'focused_regression_checks',
                        'focused_regression_mutation_set',
                    )) for n in names):
                    offending.append(str(path))
    check(f"G21 no production module imports evaluation/test code ({offending})", not offending)
    words = ("gold", "reference_shacl", "expected_shacl", "point12", "prompt_body", "messages")
    leaked = sorted({sid for sid in ROLE_SCENARIOS for e in events(scenario(sid)) if e.get("provenance")
                     and any(word in json.dumps(e["provenance"]).lower() for word in words)})
    check(f"G21 no gold/reference material or prompt body in any decision provenance ({leaked})", not leaked)
    allowed = {"__future__", "contextlib", "contextvars", "types", "typing"}
    for module in ("inference/calls/provenance.py",):  # the call-log module imports nothing of Text2SHACL
        tree = ast.parse((root / module).read_text(encoding="utf-8"))
        imported = {(n.module if isinstance(n, ast.ImportFrom) else a.name) for n in ast.walk(tree)
                    if isinstance(n, (ast.Import, ast.ImportFrom)) for a in (n.names if isinstance(n, ast.Import) else [n])}
        check(f"G21 {module} imports only neutral modules and the records it reads ({sorted(imported - allowed)})",
              imported <= allowed)


# Each JSON prompt file's digest under the version that names it: a prompt changed without its version bumped
# fails here — the version alone then identifies the exact static template; no hash travels in the call log.
PINNED_PROMPTS = {
    "requirement-decomposer-prompt/1": ("understanding/requirement_decomposer.json",
                                        "9abc4dd2ecefa917e987c1e114d23e0cfe748696829c7b814d99a7b48cd28d44"),
    # The retired IR synthesizer has no prompt/version to pin.
    "direct-sparql-synthesizer-prompt/1": ("generation/direct_sparql_synthesizer.json",
                                           "f107afe19ec086db171db3b8394333e07f6f663ea4abaec249f318d83fc0f2d1"),
    # (documented, authorized): /1 57f909ca...d5e5 -> /2 (the payload's decided_meaning); diff in the evidence.
    "hitl-draft-fallback-prompt/3": ("generation/hitl_draft_fallback.json",
                                     "0006bca396738f40ee044f44bab2ca4467f85a1d1faccf05ae7f6d1adda9ac21"),
    # The ReviewAgent's contract changed (fragment selection + comment, format retry): version /2.
    "review-agent-prompt/3": ("composition/review_agent.json",
                              "773d285a6bc253616333d951a229eb5ada5b24484f96a0394c97f8f2488866b2"),
    "constraint-critic-cases-prompt/2": ("generation/constraint_critic_cases.json",
                                         "33ac654883a605120317ee856bac8602de357c4face04cf3568e8a7823fe20a2"),
    "constraint-critic-review-prompt/2": ("generation/constraint_critic_review.json",
                                          "84ffb87d8f534539cba59014c7d4ef655de1e73fbacc80eb26ed1444acd0713c"),
    "constraint-corrector-prompt/3": ("generation/sparql_corrector.json",
                                      "590c89a6c28def3d2fec10fe4971524e0aa837772bf26c70f19269e0091edc89"),
}


def g22_prompt_versions_pinned(check):
    """Each versioned JSON prompt is pinned to its file's digest; every version is a known agent constant."""
    import hashlib
    from text2shacl.inference.agent_io import PROMPTS_DIR

    known = set().union(*expected_versions().values())
    for version, (name, digest) in PINNED_PROMPTS.items():
        actual = hashlib.sha256((PROMPTS_DIR / name).read_bytes()).hexdigest()
        check(f"G22 {version} names exactly {name} as pinned (bump the version when the prompt changes)",
              version in known and actual == digest)


def g23_behavior_unchanged(check):
    """Every scenario behaves exactly as before status, routes, grounding statuses, calls per role and retries, Reviews and
    assumptions (count and content), contributions and integration decisions (fields left out), the document
    and the event sequence. Provenance creates no Review, no assumption, no call and no route."""
    from tests.support.behavior_projection import project  # tests/support/behavior_projection.py (rescued from evaluation/)

    # SO-R (2026-12-06): pinned now in provenance_baseline_behavior.json, the same projection on the tree
    # after the Semantic Oracle removal (provenance_baseline_behavior_before_oracle_removal.json, the pre-pin, is kept untouched). Of the
    # 41 scenarios, 21 are unchanged; in 19 only `entries` differs, and reverse-mapping its pre-image (COMPILED_removed repair
    # -> revoked historical assurance, compiled_from_ir -> ir_semantically_verified) gives the old pinned digest exactly;
    # E2E-04 (removed structured synthesis no longer approved: status, document, contributions, entries) and E2E-17 (fixture
    # rewritten: a tampered artifact caught by exact regeneration: contributions) are the declared behaviour changes.
    # Evidence: the recorded analysis
    with open(str(TEST_ROOT / 'tests/integration/persistence/provenance_baseline_behavior.json'), encoding="utf-8") as handle:
        pinned = json.load(handle)["scenarios"]
    # changes, on purpose and per scenario, only the fields its reviewed manifest lists (Assumptions, Reviews,
    # contributions' review fields, completion_assumption events, the document's comment header); every other field
    # stays pinned to the pre-behavior.
    with open(str(TEST_ROOT / 'tests/integration/workflows/assumptions_reviews_intended_changes.json'), encoding="utf-8") as handle:
        intended = json.load(handle)["scenarios"]
    from tests.support.guidance_neutral import pre_guidance_behavior, without_guidance_records

    # its two deliberate changes (the composed document, the Effective Guidance in the
    # Direct payload) and their records neutralized, on fresh runs (never the cached ones the other groups read).
    reset()
    try:
        with pre_guidance_behavior():
            runs = {sid: scenario(sid) for sid in sorted(pinned)}
    finally:
        reset()
    # documented: the workflow stages merge_baseline, synthesize_from_ir and validate_merged are
    # retired. The pin above stays untouched; the expected event sequence and events digest WITHOUT those stages' events
    # are derived from the frozen pre-retirement tree A (provenance_retired_stage_events.json: its provenance block;
    # that derivation reproduces the pin exactly on all 41 scenarios). Three scenarios change beyond the removed events,
    # each as an authorized decision, asserted explicitly below rather than ignored.
    with open(str(TEST_ROOT / 'tests/integration/persistence/provenance_retired_stage_events.json'), encoding="utf-8") as handle:
        without_retired = json.load(handle)["scenarios"]
    authorized = {
        # The IR SPARQL synthesizer is retired. A grounded constraint the compilers cannot implement stops in
        # PLANNING (no route, no synthesizer call); the final status is unchanged (compared as usual).
        "E2E-04": {"call_labels", "calls", "contributions", "entries", "routes", "selected_digests", "snapshot", "events"},
        "E2E-16B": {"call_labels", "calls", "contributions", "entries", "routes", "snapshot", "events"},
        # The correction version binds the artifact digest, so the tampered corrected artifact is refused one check
        # earlier (validation_artifact_mismatch instead of artifact_identity_mismatch); same node, same constraint.
        "E2E-23": {"system_error", "events"},
    }
    for sid, pin in sorted(pinned.items()):
        run = runs[sid]
        if run is not None:
            without_guidance_records(run)
        actual = project(run, H) if run is not None else {}
        actual = {**actual, "selected_digests": (actual.get("snapshot") or {}).get("digests")}
        expected = {**pin, "event_nodes": without_retired[sid]["event_nodes"], "events": without_retired[sid]["events"]}
        differing = sorted(key for key in expected if actual.get(key) != expected[key]
                           and key not in intended.get(sid, ()) and key not in authorized.get(sid, ()))
        check(f'G23 {sid} behaves as the retired stages aside' + (f' (differs: {differing})' if differing else ''), not differing)
        if sid in ("E2E-04", "E2E-16B"):
            synthesis = "sparql_synthesizer:C1:synthesize_from_ir"
            check(f"G23{sid} exactly the pinned calls without the IR synthesizer's, and a PLANNING stop",
                  actual.get("call_labels") == [label for label in pin["call_labels"] if label != synthesis]
                  and actual.get("calls") == {r: n for r, n in pin["calls"].items() if r != "sparql_synthesizer"}
                  and actual.get("routes") == {"C1": [None, None]})
        if sid == "E2E-23":
            check(f'G23{sid} the same refusal one check earlier: validation_artifact_mismatch at integrate, C1',
                  actual.get("system_error") == {**pin["system_error"], "type": "validation_artifact_mismatch"})


GROUPS = [g01_prompt_versions, g02_call_log_shape, g03_decomposer_retry, g04_grounder_retry, g05_direct_feature,
          g05b_direct_feature_corrected, g06_direct_feature_never_structured_authority,
          g07_draft_generated, g08_draft_not_generated, g09_draft_hitl_suspended, g10_inconsistent_run_keeps_outcomes,
          g11_link_revision_skip, g12_target_provenance, g13_context_provenance, g14_grounding_authority, g15_planner,
          g16_generation_and_approval, g17_critic_corrector, g18_calls_from_production, g19_final_report, g20_resume,
          g21_no_behavior_from_provenance, g22_prompt_versions_pinned, g23_behavior_unchanged]


def run_provenance(check, only=None) -> None:
    """Every group; a group that crashes fails visibly (never hides the rest)."""
    for index, group in enumerate(GROUPS, start=1):
        name = getattr(group, "__name__", f"group{index}")
        if only and not any(name.startswith(prefix) for prefix in only):
            continue
        try:
            group(check)
        except Exception as exc:  # noqa: BLE001 - a crash is a failure, never hidden
            import traceback
            traceback.print_exc()
            check(f"{name} ran without crashing ({type(exc).__name__}: {exc})", False)


def provenance_projection() -> dict:
    """Every scenario's provenance as Text2SHACL recorded it (call log, decision events, draft decisions, constraint
    outcomes, selected digests): what must be identical under every PYTHONHASHSEED (no timing is in it)."""
    found = {}
    for item in corpus.SCENARIOS:
        run = scenario(item["id"])
        if run is None or (run.result is None and not run.state):
            continue
        found[item["id"]] = {
            "calls": call_log(run),
            "decisions": [[e["node"], e["outcome"], e.get("constraint_ids"), e.get("provenance")]
                          for e in events(run) if e.get("provenance")],
            "drafts": draft_decisions(run),
            "outcomes": (run.details or {}).get("constraint_outcomes") if run.result is not None else None}
    return found


def reset() -> None:
    """Forget the cached runs (a mutation must run its scenarios again)."""
    _CACHE.clear()
    RUNS.clear()


_ = (copy, iri, single, TITLE)
