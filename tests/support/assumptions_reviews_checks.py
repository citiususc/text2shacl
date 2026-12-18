"""Assumptions and Reviews: only genuine, unresolved, material uncertainty (test-only).

The canonical corpus of run through the REAL orchestration with the
harness (strict scripted models, production Linker / Target Selector runners, no ReviewAgent model) or, where
the corpus already holds the scenario, reusing it. Each ``g*`` group checks one part of the contract over these
runs; ``semantic_projection`` is what must NOT change (pinned from the pre-tree in
``assumptions_reviews_semantic_pins.json``); ``projection`` is what the determinism suite compares across hash seeds.
"""

from __future__ import annotations
from tests.support.paths import ROOT as TEST_ROOT

import contextlib
import copy
import hashlib
import io
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

from tests.support.expected_pipeline_harness import (  # noqa: E402
    CLASS, E2E, ONTOLOGY, PROPERTY, _cid_of, _mention_key, graph_digest, iri, link, mentions, no_target, select_uri,
    snapshot)
from tests.support.expected_pipeline_scenarios import AUTHOR, BOOK, TITLE, TITLE_TERMS, TITLE_TEXT, min_count, single, term_gap  # noqa: E402
from tests.support.expected_pipeline_scenarios import EDITOR_NOMINATED, TOME_NOMINATED, legacy_best_effort_choice  # noqa: E402
import tests.support.expected_pipeline_corpus as corpus  # noqa: E402
from tests.support.expected_pipeline_corpus import (  # noqa: E402
    EDITION_ONTOLOGY_TEXT, EDITION_TEXT, EDITOR_TERMS, EDITOR_TEXT, _best_effort_choice, _deactivated, _graph_plus,
    _is_best_effort, _revision, resume_at)

from text2shacl.review.anchors import anchor_order as _ANCHOR_ORDER  # noqa: E402
from text2shacl.review.semantic_reviews import REVIEW_KINDS as _REVIEW_KINDS  # noqa: E402

MAIN_AUTHOR = iri("mainAuthor")
ACME_TEXT = "Every Book must have an author named Acme."
ASSUMPTION_KINDS_SEMANTIC = ("TERM_MAPPING", "TARGET_SELECTION", "VALUE_ASSUMPTION", "INTERPRETATION")


def _quiet(build):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return build()


# -- the canonical corpus (section 59-80) ------------------------------------------------------------------------------

def clean():
    """Exact Linker links, the Selector's own target, a grounded Core IR, an approved artifact."""
    return single(TITLE_TEXT, TITLE_TERMS, BOOK, min_count("title")).run()


def _best_effort_mapping(run, nominate=EDITOR_NOMINATED, visible_only=False):
    run.ground("C1", term_gap("C1.M2", nominate=nominate, visible_only=visible_only))  # The nomination is the best effort's evidence (expected_pipeline_scenarios.term_gap)
    run.expect("ontology_linker", "C1:best_effort", _best_effort_choice, key=_is_best_effort)
    return run


def live_mapping():
    """The Linker's best effort for "editor" (no authority) -> ex:author -> the approved artifact's sh:path."""
    run = E2E(EDITOR_TEXT).decompose(EDITOR_TEXT).linking("C1", EDITOR_TERMS).select("C1", BOOK)
    return _best_effort_mapping(run).ground("C1", min_count("author"), label="reground").run()


def revised_mapping():
    """A best-effort class for "edition", then the reading needs a property (new evidence): the Linker revises the
    link authoritatively to ex:edition; the final artifact uses the revised link."""
    run = E2E(EDITION_TEXT, ontology=ONTOLOGY + EDITION_ONTOLOGY_TEXT).decompose(EDITION_TEXT)
    run.linking("C1", [("Book", CLASS, BOOK), ("edition", CLASS, None)]).select("C1", BOOK)
    run.ground("C1", term_gap("C1.M2", role="class"))
    # One term with evidence (named by the mention) is bound with no choice call; scripted only when reproduced
    # as before (expected_pipeline_scenarios.legacy_best_effort_choice).
    if legacy_best_effort_choice():
        run.expect("ontology_linker", "C1:best_effort", _best_effort_choice, key=_is_best_effort)
    run.expect("ontology_target_selector", "C1:target2", select_uri(BOOK), cid="C1")
    run.ground("C1", term_gap("C1.M2", role="property"), label="reground_property")
    run.expect("ontology_linker", "C1:revision", _revision(iri("edition")), key=lambda d: "revision" in d)
    run.expect("ontology_target_selector", "C1:target3", select_uri(BOOK), cid="C1")
    run.ground("C1", min_count("edition"), label="reground_final")
    return run.run()


def retried_mapping():
    """The same best-effort decision around two Grounder format retries (malformed JSON, then repaired)."""
    run = E2E(EDITOR_TEXT).decompose(EDITOR_TEXT).linking("C1", EDITOR_TERMS).select("C1", BOOK)
    run.ground("C1", "not json", label="ground_malformed")
    run.ground("C1", term_gap("C1.M2", nominate=EDITOR_NOMINATED), label="ground_retry", retry=True)  # The nomination is the best effort's evidence (expected_pipeline_scenarios.term_gap)
    run.expect("ontology_linker", "C1:best_effort", _best_effort_choice, key=_is_best_effort)
    run.ground("C1", "{not json either", label="reground_malformed")
    run.ground("C1", min_count("author"), label="reground_retry", retry=True)
    return run.run()


def resumed_mapping():
    """The live best effort, resumed at the planner over the same state (production's own invalidation)."""
    run = live_mapping()
    return resume_at(run, "plan", lambda state: state, drop_from="semantic_groundings")


def stale_on_resume():
    """Resumed after the Linker re-decided the same mention authoritatively (its decision now model_selection):
    the best-effort decision is no longer the one in force."""
    run = live_mapping()

    def settle(state):
        for record in state["ontology_linking_results"]:
            for decision in record["decisions"]:
                if decision["mention_id"] == "C1.M2":
                    decision["decided_by"] = {**decision["decided_by"], "method": "model_selection"}
        return state
    return resume_at(run, "plan", settle, drop_from="semantic_groundings")


def _main_author(two):
    text = "Every Book or Tome must have a main author." if two else "Every Tome must have a main author."
    terms = ([("Book", CLASS, BOOK)] if two else []) + [("Tome", CLASS, None), ("main author", PROPERTY, MAIN_AUTHOR)]
    run = E2E(text).decompose(text).linking("C1", terms)
    if two:
        run.expect("ontology_target_selector", "C1:target", no_target("ambiguous_focus"), cid="C1")
    run.ground("C1", term_gap("C1.M2" if two else "C1.M1", role="class", nominate=TOME_NOMINATED))  # The nomination is the best effort's evidence (expected_pipeline_scenarios.term_gap)
    run.expect("ontology_linker", "C1:best_effort", _best_effort_choice, key=_is_best_effort)
    run.expect("ontology_target_selector", "C1:target2", no_target("ambiguous_focus"), cid="C1")
    return run.ground("C1", min_count("mainAuthor"), label="reground").run()


def derivative_target():
    """"Tome" mapped by best effort to ex:Book, the only class link; the Selector then has nothing to choose and its
    best effort (T1) takes that one linked class."""
    return _main_author(False)


def mapping_and_target():
    """The same best-effort mapping, plus an authoritative "Book" mention: the Selector's own focus ambiguity
    (Book or Tome) is an independent uncertainty.

    Built with the evidence-gated best effort (tests/support/best_effort_neutral.py): "Tome" -> ex:Book binds a term the "Book"
    mention already authorizes, which the Grounder cannot nominate and "Tome" does not name, so this premise no longer
    occurs on the normal path. It stays the canonical two-Review state for the Review machinery's suites."""
    from tests.support.best_effort_neutral import recorded_best_effort_behavior
    with recorded_best_effort_behavior():
        return _main_author(True)


def _choose(uri):
    def reply(m, data):
        return {"candidate_ref": next(c["ref"] for c in data["candidates"] if c.get("uri") == uri), "rationale": "closest"}
    return reply


RESTRICTIVE_BASELINE = ("@prefix ex: <http://example.org/e2e#> . @prefix sh: <http://www.w3.org/ns/shacl#> .\n"
                        "<urn:base#BookShape> a sh:NodeShape ; sh:targetClass ex:Book ;\n"
                        "  sh:property [ sh:path ex:mainAuthor ; sh:minCount 2 ] .\n")


def _active_immaterial():
    """Follow-up §E: "Tome" mapped by best effort to ex:Novel (a live, unsettled decision), while the Selector's own
    target ex:Book and the reading (a main author) never use it: active, not material."""
    text = "Every Book of the Tome series must have a main author."
    run = E2E(text).decompose(text)
    run.linking("C1", [("Book", CLASS, BOOK), ("Tome", CLASS, None), ("main author", PROPERTY, MAIN_AUTHOR)]).select("C1", BOOK)
    run.ground("C1", term_gap("C1.M2", role="class", nominate=TOME_NOMINATED))  # The nomination is the best effort's evidence (expected_pipeline_scenarios.term_gap)
    # Ex:Book is authorized (the "Book" mention), so ex:Novel is the one nominated term: bound with no choice
    # call; scripted only when reproduced as before (expected_pipeline_scenarios.legacy_best_effort_choice).
    if legacy_best_effort_choice():
        run.expect("ontology_linker", "C1:best_effort", _choose(iri("Novel")), key=_is_best_effort)
    run.expect("ontology_target_selector", "C1:target2", select_uri(BOOK), cid="C1")
    return run.ground("C1", min_count("mainAuthor"), label="reground").run()


def active_immaterial():
    return _active_immaterial()




def _acme(drafted=False, sibling=False):
    texts = [ACME_TEXT] + ([TITLE_TEXT] if sibling else [])
    run = E2E(" ".join(texts)).decompose(*texts)
    run.expect("ontology_mention_extractor", "C1:mentions",
               mentions([("Book", CLASS), ("author", PROPERTY), ("Acme", "INDIVIDUAL")]), cid="C1")
    for span, uri in (("Book", BOOK), ("author", AUTHOR)):
        run.expect("ontology_linker", f"C1:link:{span}", link(span, uri, run.ledger.problems), key=_mention_key("C1", span))
    run.select("C1", BOOK)
    if sibling:
        run.linking("C2", TITLE_TERMS).select("C2", BOOK)
        run.expect("grounder", "C2:ground", min_count("title"), key=lambda d: _cid_of(d) == "C2")
    # "Acme": no individual exists, so the Linker cannot even make a best effort; Text2SHACL refuses to choose.
    run.expect("grounder", "C1:ground", term_gap("C1.M3", role="individual"), key=lambda d: _cid_of(d) == "C1")
    if drafted:
        run.expect("hitl_draft_fallback", "C1:r3", lambda m, d: {
            "status": "DRAFTED", "constraint_id": "C1", "summary": "a book without an author violates",
            "uncertainties": ["Acme has no ontology term"], "used_iris": [AUTHOR],
            "select_query": f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{AUTHOR}> ?x }} }}"}, cid="C1")
    else:
        def refusal(m, d):
            return {"status": "FAILED", "constraint_id": "C1", "reason_code": "ambiguous_semantics", "detail": None}
        run.expect("hitl_draft_fallback", "C1:r3", refusal, cid="C1")
        run.expect("hitl_draft_fallback", "C1:r3_retry", refusal, cid="C1", retry=True)
    return run.run()


def gap_alone():
    """The GAP leaves the only constraint with no artifact (R3 refuses, R4 abstains on "named")."""
    return _acme()


def gap_with_sibling():
    """The same GAP beside an authorized sibling C2."""
    return _acme(sibling=True)


def gap_draft():
    """An R3 draft of the GAP, with no Assumption."""
    return _acme(drafted=True)


def run_failure():
    """The live best effort, then the Integrator's duplicate_artifact (the E2E-26 seam)."""
    run = live_mapping()

    def duplicate(state):
        from text2shacl.generation.artifact_lineage import artifact_digest
        first = state["core_artifacts"][0]
        other = _graph_plus(first, _deactivated)
        state["core_artifacts"] = [*state["core_artifacts"], other]
        state["constraint_validations"] = [*state["constraint_validations"],
                                           {**state["constraint_validations"][0], "artifact_digest": artifact_digest(other)}]
        return state
    return resume_at(run, "integrate", duplicate)


def _completion(text, *links, grounder):
    import tests.integration.workflows.test_semantic_completion_pipeline as p
    from tests.support.workflow import Run
    return p.execute(Run(p.book(text, *links), ontology=p.EXTRA, grounder=grounder))


def _completion_wrap(run):
    """A pipeline run (test_semantic_completion_pipeline) seen through the same views as an E2E run."""
    class View:
        state, result = run.state, run.result
        details = run.result.details or {}
        status = run.result.status
        exception = None

        def labels(self):
            return []
    return View()


def value_assumption():
    """The Grounder reports a MISSING_VALUE with a proposal; Text2SHACL applies it unasked (RESOLVED_GAP_VALUE)."""
    import tests.integration.workflows.test_semantic_completion_pipeline as p
    import tests.support.workflow as s
    return _completion_wrap(_completion("Every Book must have an adequate number of pages.",
                                        ("pages", "PROPERTY", s.PAGES, s.DATATYPE),
                                        grounder=[p.value_gap("adequate"), lambda m: p.compared(m, "100")]))


def _verified(immaterial):
    import tests.integration.workflows.test_semantic_completion_pipeline as p
    import tests.support.workflow as s

    def reply(messages):
        outcome = p.has_property(messages)
        unresolved = [m["mention_id"] for m in p.grounder_input(messages).get("unresolved_mentions") or ()]
        return {**outcome, "immaterial_mentions": unresolved} if immaterial else outcome
    return _completion_wrap(_completion("Every Book must have a verified author.", ("author", "PROPERTY", s.AUTHOR, s.OBJECT),
                                        ("verified", "PROPERTY", None, ()), grounder=[reply]))


def irrelevant_mention():
    """"verified" has no ontology term and the reading names it immaterial (the requirement means the same)."""
    return _verified(True)


def relevant_unlinked_mention():
    """counterpart: the same unlinked mention, NOT named immaterial: the reading leaves it out by assumption."""
    return _verified(False)


def _corpus(sid):
    """A corpus scenario's run (its own checks discarded: the suite owns them): the run it records, else
    the last one it ran (as the recorded baseline does)."""
    item = next(i for i in corpus.SCENARIOS if i["id"] == sid)
    corpus.LAST.pop(sid, None)
    runs, original = [], E2E.run

    def capturing(self):
        runs.append(self)
        return original(self)
    E2E.run = capturing
    try:
        item["fn"](lambda name, ok: None, sid)
    finally:
        E2E.run = original
    return corpus.LAST.get(sid) or runs[-1]


BUILDERS = {
    "S25-CLEAN": clean, "S25-LIVE": live_mapping, "S25-REVISED": revised_mapping, "S25-RETRY": retried_mapping,
    "S25-RESUME": resumed_mapping, "S25-STALE": stale_on_resume, "S25-DERIVATIVE": derivative_target,
    "S25-INDEPENDENT": mapping_and_target, "S25-VALUE": value_assumption, "S25-GAP": gap_alone,
    "S25-GAP-SIBLING": gap_with_sibling, "S25-GAP-DRAFT": gap_draft, "S25-RUN-FAILURE": run_failure,
    "S25-IMMATERIAL": irrelevant_mention, "S25-UNLINKED": relevant_unlinked_mention,
    "S25-ACTIVE-IMMATERIAL": active_immaterial,
    # corpus scenarios the canonical corpus names
    "E2E-05": lambda: _corpus("E2E-05"), "E2E-06": lambda: _corpus("E2E-06"), "E2E-08": lambda: _corpus("E2E-08"),
    "E2E-14": lambda: _corpus("E2E-14"), "E2E-15": lambda: _corpus("E2E-15"), "E2E-16": lambda: _corpus("E2E-16"),
    "E2E-20": lambda: _corpus("E2E-20"), "E2E-25": lambda: _corpus("E2E-25"), "E2E-29": lambda: _corpus("E2E-29"),
    "E2E-31": lambda: _corpus("E2E-31"), "E2E-32": lambda: _corpus("E2E-32"), "S-02": lambda: _corpus("S-02"),
    "E2E-27": lambda: _corpus("E2E-27"),
}
# The harness scenarios whose semantic outcome is pinned against the pre-tree (section 98).
E2E_BUILT = [sid for sid in BUILDERS if sid.startswith("S25-") and sid not in ("S25-VALUE", "S25-IMMATERIAL", "S25-UNLINKED")]
RUNS = {}


def run_of(sid):
    if sid not in RUNS:
        RUNS[sid] = _quiet(BUILDERS[sid])
    return RUNS[sid]


# -- views ----------------------------------------------------------------------------------------------------------

def active(run):
    return list((run.state or {}).get("semantic_assumptions") or [])


def history(run):
    return list((run.state or {}).get("assumption_history") or [])


def materiality(run):
    """assumption id -> its materiality record (details.completion.assumption_materiality)."""
    return {m["assumption_id"]: m for m in ((run.details or {}).get("completion") or {}).get("assumption_materiality") or []}


def lifecycle(run):
    return list(((run.details or {}).get("completion") or {}).get("assumption_history") or [])


def reviews(run):
    return list((run.details or {}).get("reviews") or [])


def audit(run):
    return dict((run.details or {}).get("review_audit") or {})


def suppressed(run):
    return [(d["kind"], d["suppression"]) for d in audit(run).get("discarded") or []]


def kinds(run, cid=None):
    return [r["kind"] for r in reviews(run) if cid is None or r["constraint_id"] == cid]


def strict_ok(run):
    return not getattr(run, "strict_problems", lambda: [])()


def semantic_projection(run) -> dict:
    """What must not change (section 98): links, targets, grounding status and IR, routes, generation modes,
    selected artifact digests, the integrated graph and every model call (role and label, in order)."""
    state = run.state or {}
    cids = [c["constraint_id"] for c in state.get("constraints") or []]
    links = {r["constraint_id"]: [(l["mention_id"], l["outcome"], l.get("uri")) for l in r["links"]]
             for r in state.get("ontology_linking_results") or []}
    targets = {r["constraint_id"]: ((r.get("selection") or {}).get("target") or {}).get("uri")
               for r in state.get("ontology_target_selections") or []}
    groundings = {g["constraint_id"]: (g["status"], hashlib.sha256(json.dumps(
        g.get("semantic_constraint"), sort_keys=True, default=str).encode()).hexdigest()[:16])
        for g in state.get("semantic_groundings") or []}
    snap = snapshot(run) if run.result is not None else {}
    # Text2SHACL's own integrated graph (never the emitted document, which a configured baseline merge of a READY result
    # legitimately extends: follow-up §K).
    integrated = run.integrated_graph() if run.result is not None else None
    return {"links": links, "targets": targets, "groundings": groundings,
            "routes": {cid: list(run.route(cid)) for cid in cids}, "modes": snap.get("modes"),
            "digests": snap.get("digests"), "graph": graph_digest(integrated) if integrated is not None else None,
            "calls": run.labels(),
            "drafts": [(d["constraint_id"], d["status"]) for d in (run.details or {}).get("hitl_drafts") or []]}


def projection() -> dict:
    """The determinism suite's projection: every surface of every scenario."""
    out = {}
    for sid in BUILDERS:
        run = run_of(sid)
        out[sid] = {"status": run.status,
                    "active": [(a["assumption_id"], a["kind"], a["basis"]["origin"]) for a in active(run)],
                    "history": [(e["event"], e["assumption_id"], e["identity"], e.get("reason")) for e in history(run)],
                    "reviews": [(r["review_id"], r["kind"], r["issue_key"], r["source_kind"], r["assumption_ids"],
                                 r["reason_code"]) for r in reviews(run)],
                    "suppressed": suppressed(run), "retired": [(r["assumption_id"], r["suppression"])
                                                               for r in audit(run).get("retired") or []]}
    return out


# -- the groups -------------------------------------------------------------------------------------------------------

def g01_definitions(check):
    """the closed origin table holds genuine Assumptions only; the four retired origins are gone."""
    from text2shacl.understanding.grounding.semantic_completion import ASSUMPTION_ORIGINS, RETIREMENT_REASONS
    from text2shacl.review.semantic_reviews import ORIGIN_REVIEWS, SOURCE_KINDS, SUPPRESSIONS
    retired = {"BEST_EFFORT_DRAFT", "DETERMINISTIC_FALLBACK", "LINKER_DEGRADED_NO_TERM", "VACUOUS_CONFIGURED_TARGET"}
    check("G01 a fallback draft, an operational failure and a configured decision are no Assumption origin",
          not retired & set(ASSUMPTION_ORIGINS) and len(ASSUMPTION_ORIGINS) == 13)
    check("G01 every Assumption origin maps to a specific Review kind (never OTHER)",
          set(ORIGIN_REVIEWS) == set(ASSUMPTION_ORIGINS) and all(k != "OTHER" for k, _ in ORIGIN_REVIEWS.values()))
    check("G01 closed codes: retirement reasons, source kinds, suppressions",
          set(RETIREMENT_REASONS) == {"RESOLVED_BY_PERSON", "SUPERSEDED_BY_LINK_REVISION", "SUPERSEDED_BY_TARGET_SELECTION",
                                      "REPLACED", "REPLACED_BY_DRAFT", "STALE_READING", "STALE_DECISION"}
          and set(SOURCE_KINDS) == {"ASSUMPTION", "DRAFT", "GAP", "CONFIGURED_TARGET", "IMPLEMENTATION", "REVIEW_REASON"}
          and set(SUPPRESSIONS) == {"RESOLVED", "SUPERSEDED", "IMMATERIAL", "DERIVATIVE_DUPLICATE", "DUPLICATE",
                                    "INTERNAL_FAILURE"})


def g02_clean(check):
    """All authorized and deterministic: neither an Assumption nor a Review."""
    run = run_of("S25-CLEAN")
    check("G02 clean authorized case: 0 active, 0 historical Assumptions, 0 Reviews, READY (strict script)",
          strict_ok(run) and not active(run) and not history(run) and not reviews(run) and run.status == "READY")


def g03_live_mapping(check):
    """A best-effort mapping the approved artifact depends on: one Assumption, one TERM_MAPPING Review."""
    run = run_of("S25-LIVE")
    found = reviews(run)
    check("G03 live best-effort mapping: exactly 1 active TERM Assumption (BEST_EFFORT_TERM), 1 CREATED event",
          strict_ok(run) and [(a["kind"], a["basis"]["origin"]) for a in active(run)] == [("TERM", "BEST_EFFORT_TERM")]
          and [e["event"] for e in history(run)] == ["CREATED"])
    check("G03 ... exactly 1 Review: TERM_MAPPING, source_kind ASSUMPTION, assumption_ids [SA:C1:1], reason_code "
          "BEST_EFFORT, anchored on the approved artifact; no duplicate from a later stage",
          [(r["kind"], r["source_kind"], r["assumption_ids"], r["reason_code"]) for r in found]
          == [("TERM_MAPPING", "ASSUMPTION", ["SA:C1:1"], "BEST_EFFORT")] and found[0]["anchors"]
          and found[0]["materiality"]["contribution"] == "APPROVED_ARTIFACT"
          and found[0]["materiality"]["artifact_digest"] == (run.entry("C1") or {}).get("artifact_digest"))
    check("G03... validation passed and the Review stays (VALID never resolves a semantic Assumption); "
          "REVIEW_REQUIRED, never READY", run.validation("C1")["status"] in ("VALID", "VALID_WITH_WARNINGS")
          and run.status == "REVIEW_REQUIRED")


def g04_revised_mapping(check):
    """An authoritative LinkRevision supersedes the best effort: historical only, no Review, READY."""
    run = run_of("S25-REVISED")
    retired = [(e["event"], e["assumption_id"], e.get("reason")) for e in history(run)]
    check("G04 revised mapping: the best effort stays on the history, retired SUPERSEDED_BY_LINK_REVISION",
          strict_ok(run) and retired == [("CREATED", "SA:C1:1", None),
                                         ("RETIRED", "SA:C1:1", "SUPERSEDED_BY_LINK_REVISION")])
    check("G04 ... 0 active Assumptions, 0 Reviews, READY; the final artifact uses the revised ex:edition",
          not active(run) and not reviews(run) and run.status == "READY" and iri("edition") in run.domain_iris())
    check("G04 ... the published lifecycle says RETIRED and why",
          [(r["status"], (r["retired"] or {}).get("reason")) for r in lifecycle(run)]
          == [("RETIRED", "SUPERSEDED_BY_LINK_REVISION")])


def g05_retry_and_resume(check):
    """identity is the decision, never the attempt or the resume."""
    from text2shacl.understanding.grounding.semantic_completion import assumption_identity
    live, retry, resumed, stale = (run_of(s) for s in ("S25-LIVE", "S25-RETRY", "S25-RESUME", "S25-STALE"))
    retries = sum(1 for c in retry.state.get("model_call_log") or [] if c.get("call_kind") == "FORMAT_RETRY")
    check(f"G05 two Grounder format retries ({retries}) around one best-effort decision: 1 Assumption, 1 Review",
          strict_ok(retry) and retries == 2 and len(active(retry)) == 1 and len(history(retry)) == 1
          and kinds(retry) == ["TERM_MAPPING"])
    check("G05 ... the same identity as the decision taken without retries",
          [assumption_identity(a) for a in active(retry)] == [assumption_identity(a) for a in active(live)])
    check("G05 resume over the same live decision: one active Assumption (same id and identity), one CREATED event, "
          "one Review", strict_ok(resumed) and [a["assumption_id"] for a in active(resumed)] == ["SA:C1:1"]
          and [e["event"] for e in history(resumed)] == ["CREATED"] and kinds(resumed) == ["TERM_MAPPING"])
    check("G05 resume after the Linker re-decided the mention authoritatively: the stale best effort is retired "
          "STALE_DECISION (history kept), 0 active, 0 Reviews, READY",
          strict_ok(stale) and [(e["event"], e.get("reason")) for e in history(stale)]
          == [("CREATED", None), ("RETIRED", "STALE_DECISION")] and not active(stale) and not reviews(stale)
          and stale.status == "READY")


def g06_identity_unit(check):
    """one decision, one record — the orchestrator's own ``_assume`` over a state."""
    from text2shacl.workflows.full.workflow import FullWorkflow as System
    from text2shacl.understanding.grounding.semantic_completion import assumption_identity
    system = System.__new__(System)
    state = {"semantic_assumptions": [], "assumption_counts": {}, "execution_trace": [], "constraints": []}
    gap = {"gap_id": "G:C1:MISSING_TERM:C1.M2"}
    decision = {"term": {"iri": AUTHOR, "role": "property", "mention_id": "C1.M2"}}
    first = system._assume(state, "C1", gap, "TERM", decision, "AUTOMATIC_FALLBACK", origin="BEST_EFFORT_TERM",
                           basis={"detail": "attempt 1"})
    state = {**state, **first}
    again = system._assume(state, "C1", gap, "TERM", decision, "MODEL_INFERENCE", origin="BEST_EFFORT_TERM",
                           basis={"detail": "attempt 2 (a retry, other prose)"})
    check("G06 the same decision recorded again (another attempt, other prose, other source): no second record",
          again == {} and len(state["semantic_assumptions"]) == 1 and len(state["assumption_history"]) == 1)
    other = system._assume(state, "C1", gap, "TERM", {"term": {**decision["term"], "iri": TITLE}}, "AUTOMATIC_FALLBACK",
                           origin="BEST_EFFORT_TERM")
    check("G06 another term for the same mention is another decision: a second record, another identity",
          len(other["semantic_assumptions"]) == 2
          and len({assumption_identity(a) for a in other["semantic_assumptions"]}) == 2)
    target = {"target": {"kind": "CLASS", "iri": BOOK, "strategy": "T1"}}
    tgap = {"gap_id": "G:C1:VACUOUS_TARGET:x-1"}
    one = system._assume(state, "C1", tgap, "TARGET", target, "AUTOMATIC_FALLBACK", origin="TARGET_BEST_EFFORT",
                         replace_kind=True)
    state2 = {**state, **one}
    same = system._assume(state2, "C1", tgap, "TARGET", {"target": {**target["target"], "strategy": "T4"}},
                          "AUTOMATIC_FALLBACK", origin="TARGET_BEST_EFFORT", replace_kind=True)
    moved = system._assume(state2, "C1", tgap, "TARGET", {"target": {**target["target"], "iri": iri("Magazine")}},
                           "AUTOMATIC_FALLBACK", origin="TARGET_BEST_EFFORT", replace_kind=True)
    check("G06 the same target by another strategy is the same decision (no new record); another target replaces it "
          "(REPLACED, on the history)", same == {} and [a["decision"]["target"]["iri"] for a in moved["semantic_assumptions"]
                                                          if a["kind"] == "TARGET"] == [iri("Magazine")]
          and [(e["event"], e.get("reason")) for e in moved["assumption_history"]][-2:] == [("RETIRED", "REPLACED"),
                                                                                             ("CREATED", None)])


def g07_targets(check):
    """independent target uncertainty stays; a derivative one is suppressed."""
    independent, derivative, both = run_of("E2E-14"), run_of("S25-DERIVATIVE"), run_of("S25-INDEPENDENT")
    check("G07 independent best-effort target (two linked classes, the Selector undecided): TARGET Assumption and "
          "TARGET_SELECTION Review", [a["kind"] for a in active(independent)] == ["TARGET"]
          and kinds(independent) == ["TARGET_SELECTION"])
    check("G07 deterministic targets never create a TARGET Assumption (clean, live mapping, revised, Direct)",
          all(not [a for a in active(run_of(s)) + [e["assumption"] for e in history(run_of(s)) if e["event"] == "CREATED"]
                   if a["kind"] == "TARGET"] for s in ("S25-CLEAN", "S25-LIVE", "S25-REVISED", "E2E-05")))
    t1 = [a for a in active(derivative) if a["kind"] == "TARGET"]
    check("G07 derivative target: the T1 target is the only (best-effort) class: the TARGET Assumption is active",
          strict_ok(derivative) and [a["decision"]["target"]["strategy"] for a in t1] == ["T1"])
    term = [r for r in reviews(derivative) if r["kind"] == "TERM_MAPPING"]
    check("G07 ... but only the upstream TERM_MAPPING is admitted; the TARGET_SELECTION is suppressed "
          "DERIVATIVE_DUPLICATE and its Assumption joins the TERM_MAPPING's provenance",
          kinds(derivative) == ["TERM_MAPPING"] and ("TARGET_SELECTION", "DERIVATIVE_DUPLICATE") in suppressed(derivative)
          and t1 and t1[0]["assumption_id"] in term[0]["assumption_ids"]
          and next(d for d in audit(derivative)["discarded"] if d["kind"] == "TARGET_SELECTION")["dominated_by"]
          == term[0]["issue_key"])
    check("G07 mapping + independent focus ambiguity (an authoritative Book mention too): both Reviews stay",
          strict_ok(both) and sorted(kinds(both)) == ["TARGET_SELECTION", "TERM_MAPPING"]
          and ("TARGET_SELECTION", "DERIVATIVE_DUPLICATE") not in suppressed(both))
    replaced = [(e["event"], e.get("reason")) for e in history(derivative) if e["assumption_id"] == "SA:C1:1"]
    check("G07 the first best-effort target (T3) replaced by the later T1 stays on the history (REPLACED), not active",
          replaced == [("CREATED", None), ("RETIRED", "REPLACED")]
          and "SA:C1:1" not in [a["assumption_id"] for a in active(derivative)])


def g08_value(check):
    """A value Text2SHACL supplied unasked is an Assumption and a VALUE_ASSUMPTION Review."""
    run = run_of("S25-VALUE")
    values = [a for a in active(run) if a["kind"] == "VALUE"]
    check("G08 RESOLVED_GAP_VALUE: one active VALUE Assumption (100 INTEGER) and one VALUE_ASSUMPTION Review naming it",
          [(a["basis"]["origin"], a["decision"]["value"]["lexical_form"]) for a in values] == [("RESOLVED_GAP_VALUE", "100")]
          and [(r["kind"], r["assumption_ids"]) for r in reviews(run)] == [("VALUE_ASSUMPTION", [values[0]["assumption_id"]])]
          and run.status == "REVIEW_REQUIRED")


def g09_gap(check):
    """A GAP Text2SHACL refused to fill is no Assumption; it is reviewed when it is material."""
    alone, sibling, draft = run_of("S25-GAP"), run_of("S25-GAP-SIBLING"), run_of("S25-GAP-DRAFT")
    for name, run in (("alone", alone), ("with a sibling", sibling), ("drafted by R3", draft)):
        check(f"G09 GAP ({name}): no Assumption at all (nothing was chosen), strict script",
              strict_ok(run) and not active(run) and not history(run))
    gap = [r for r in reviews(alone)]
    check("G09 GAP with no artifact: one UNREPRESENTED_MENTION (UNAUTHORIZED_MENTION) Review for 'Acme', source_kind GAP, "
          "no assumption_ids, no anchor (no fragment exists), sourced from the gap id; FAILED stays FAILED",
          [(r["kind"], r["reason_code"], r["source_kind"], r["assumption_ids"], r["anchors"], r["anchors_total"])
           for r in gap] == [("UNREPRESENTED_MENTION", "UNAUTHORIZED_MENTION", "GAP", [], [], 0)]
          and gap[0]["params"]["mention"]["text"] == "Acme" and gap[0]["sources"] == [
              {"type": "grounding", "ref": "G:C1:MISSING_TERM:C1.M3"}]
          and gap[0]["materiality"] == {"contribution": "NOT_GENERATED", "generation_mode": None, "artifact_digest": None,
                                        "grounding_status": "SEMANTIC_GAP", "gap_kinds": ["MISSING_TERM"]}
          and alone.status == "FAILED")
    check("G09 GAP beside an authorized sibling: C1's GAP Review only; C2 none (no contamination); REVIEW_REQUIRED",
          [(r["constraint_id"], r["kind"]) for r in reviews(sibling)] == [("C1", "UNREPRESENTED_MENTION")]
          and sibling.status == "REVIEW_REQUIRED")
    drafted = reviews(draft)
    # R3 needs evidence
    check("G09 R3 draft of the GAP: the draft's Review (BEST_EFFORT_DRAFT, source_kind DRAFT) and the unresolved "
          "mention's (UNAUTHORIZED_MENTION 'Acme', source_kind GAP, anchored to the draft), both with the materiality "
          "naming the open MISSING_TERM; no second generic 'draft' item, no Assumption",
          sorted((r["kind"], r["reason_code"], r["source_kind"], r["assumption_ids"]) for r in drafted)
          == [("INTERPRETATION", "BEST_EFFORT_DRAFT", "DRAFT", []),
              ("UNREPRESENTED_MENTION", "UNAUTHORIZED_MENTION", "GAP", [])]
          and all(r["materiality"]["contribution"] == "HITL_DRAFT" and r["materiality"]["gap_kinds"] == ["MISSING_TERM"]
                  for r in drafted)
          and next(r for r in drafted if r["source_kind"] == "GAP")["params"]["mention"]["text"] == "Acme")


def g10_mentions(check):
    """An unlinked mention the reading names immaterial is no Assumption and no Review; one it leaves out by
    assumption is reviewed."""
    immaterial, relevant = run_of("S25-IMMATERIAL"), run_of("S25-UNLINKED")
    check("G10 irrelevant unlinked mention ('verified', named immaterial): 0 Assumptions, 0 Reviews, READY",
          not active(immaterial) and not history(immaterial) and not reviews(immaterial) and immaterial.status == "READY")
    check("G10 relevant unlinked mention (not named immaterial): one DISMISSED_UNRESOLVED_MENTION Assumption, one "
          "UNREPRESENTED_MENTION Review, REVIEW_REQUIRED",
          [a["basis"]["origin"] for a in active(relevant)] == ["DISMISSED_UNRESOLVED_MENTION"]
          and kinds(relevant) == ["UNREPRESENTED_MENTION"] and relevant.status == "REVIEW_REQUIRED")


def g11_no_constraint_and_direct(check):
    """NO_CONSTRAINT, Direct and a repaired Direct carry no Assumption and no Review."""
    for sid, what in (("E2E-15", "NO_CONSTRAINT (READY, empty graph)"), ("E2E-05", "Direct, Critic APPROVED"),
                      ("E2E-06", "Direct repaired by the Corrector, then approved")):
        run = run_of(sid)
        check(f"G11 {what}: 0 Assumptions, 0 Reviews, READY", not active(run) and not history(run) and not reviews(run)
              and run.status == "READY")


def g12_failures(check):
    """, Compiler and operational failures never become semantic Assumptions or Reviews."""
    compiler = run_of("E2E-16")
    check("G12 internal compiler failure: no Assumption, no Review, FAILED",
          not active(compiler) and not reviews(compiler) and compiler.status == "FAILED")
    for sid in ("E2E-20", "E2E-25"):
        run = run_of(sid)
        check(f"G12 {sid}: a failed synthesis (SYNTHESIS stage, operational) is no OTHER Review any more; the draft it "
              "left is reviewed as the draft, once", "OTHER" not in kinds(run) and kinds(run) == ["INTERPRETATION"]
              and not active(run))
    stop = run_of("E2E-29")
    check("G12 operational stop (E2E-29): no semantic Assumption; no TERM/TARGET/VALUE Review; C1 (approved) has none",
          not active(stop) and not set(kinds(stop)) & {"TERM_MAPPING", "TARGET_SELECTION", "VALUE_ASSUMPTION"}
          and not kinds(stop, "C1"))
    failed = run_of("S25-RUN-FAILURE")
    check("G12 run-level duplicate_artifact with a live best effort: FAILED; the Assumption stays recorded (active, "
          "history), never a Review: its candidate is suppressed INTERNAL_FAILURE",
          failed.status == "FAILED" and [a["assumption_id"] for a in active(failed)] == ["SA:C1:1"]
          and not reviews(failed) and suppressed(failed) == [("TERM_MAPPING", "INTERNAL_FAILURE")])


def g13_drafts(check):
    """, A draft keeps the Reviews of its live Assumptions and adds exactly its own."""
    for sid in ("E2E-08", "E2E-32"):
        run = run_of(sid)
        cid = "C1" if sid == "E2E-08" else "C2"
        check(f"G13 {sid}: HITL draft with a live best-effort mapping: the TERM Assumption stays active; TERM_MAPPING + "
              "the draft's own Review; no INTERPRETATION Assumption for the draft",
              [a["kind"] for a in active(run)] == ["TERM"] and sorted(kinds(run, cid)) == ["INTERPRETATION", "TERM_MAPPING"]
              and next(r for r in reviews(run) if r["kind"] == "INTERPRETATION")["source_kind"] == "DRAFT")
    drafts = [c for sid in ("E2E-08", "E2E-31", "S-02", "S25-GAP-DRAFT") for c in run_of(sid).details["contributions"]
              if c.get("generation_mode") == "HITL_DRAFT_FALLBACK"]
    check("G13 a draft contribution stays BEST_EFFORT (completion_mode) whether or not an Assumption remains on it",
          len(drafts) == 4 and all(c["completion_mode"] == "BEST_EFFORT" for c in drafts))
    r4 = run_of("S-02")
    check("G13 R4 draft: no Assumption; one DETERMINISTIC_FALLBACK Review, source_kind DRAFT",
          not active(r4) and [(r["reason_code"], r["source_kind"]) for r in reviews(r4)] == [("DETERMINISTIC_FALLBACK", "DRAFT")])
    rejected = run_of("E2E-31")
    check("G13 E2E-31 (Critic rejected, Corrector failed, R3 draft): only the draft's Review — the failed correction "
          "candidate is never one", kinds(rejected) == ["INTERPRETATION"] and not active(rejected))


def g14_siblings(check):
    """One constraint's uncertainty never reaches a sibling — not even as a candidate the anchors then discard."""
    for sid, clean_cid in (("E2E-32", "C1"), ("S25-GAP-SIBLING", "C2"), ("E2E-29", "C1")):
        run = run_of(sid)
        candidates = [d for d in audit(run).get("discarded") or [] if d["candidate_id"].split(":")[1] == clean_cid]
        check(f"G14 {sid}: the authorized {clean_cid} has no Review, no Assumption and no candidate at all",
              not kinds(run, clean_cid) and not [a for a in active(run) if a["constraint_id"] == clean_cid]
              and not candidates and kinds(run))


def g15_status_matrix(check):
    """, The product status of every class of the matrix (existing aggregation, unchanged)."""
    expected = {"S25-CLEAN": "READY", "S25-LIVE": "REVIEW_REQUIRED", "S25-REVISED": "READY", "S25-STALE": "READY",
                "S25-DERIVATIVE": "REVIEW_REQUIRED", "S25-GAP": "FAILED", "S25-GAP-SIBLING": "REVIEW_REQUIRED",
                "S25-GAP-DRAFT": "REVIEW_REQUIRED", "S25-RUN-FAILURE": "FAILED", "S25-IMMATERIAL": "READY",
                "E2E-15": "READY", "E2E-16": "FAILED", "E2E-29": "REVIEW_REQUIRED", "E2E-08": "REVIEW_REQUIRED",
                "S25-ACTIVE-IMMATERIAL": "READY", "E2E-27": "REVIEW_REQUIRED"}
    actual = {sid: run_of(sid).status for sid in expected}
    check(f"G15 status matrix as specified ({sorted(k for k in expected if actual[k] != expected[k])} differ)",
          actual == expected)
    # Follow-up §B: an active but immaterial Assumption may coexist with READY; a material one never.
    check("G15 never READY with a material Assumption, never READY with a Review",
          all(not (run_of(s).status == "READY" and (any(m["material"] is not False for m in materiality(run_of(s)).values())
                                                    or reviews(run_of(s)))) for s in BUILDERS))


def g16_order_and_identity(check):
    """deterministic order and identity, never by text, attempt or position."""
    for sid in ("E2E-08", "S25-INDEPENDENT", "E2E-32"):
        run = run_of(sid)
        found = reviews(run)
        cids = [c["constraint_id"] for c in run.state["constraints"]]
        key = [(cids.index(r["constraint_id"]), _ANCHOR_ORDER(r["anchors"][0]) if r["anchors"] else (),
                _REVIEW_KINDS.index(r["kind"]), r["issue_key"]) for r in found]
        check(f"G16 {sid}: Reviews in constraint order, then anchor, kind, issue key; ids RV:<cid>:<n> in that order",
              key == sorted(key) and [r["review_id"] for r in found] == [
                  f"RV:{r['constraint_id']}:{[x['constraint_id'] for x in found[:i + 1]].count(r['constraint_id'])}"
                  for i, r in enumerate(found)])
    for sid in ("S25-DERIVATIVE", "S25-INDEPENDENT", "E2E-08"):
        run = run_of(sid)
        created = [e["assumption_id"] for e in history(run) if e["event"] == "CREATED"]
        live = {a["assumption_id"] for a in active(run)}
        check(f"G16 {sid}: the active view keeps creation order (a subsequence of the history's CREATED events)",
              [a["assumption_id"] for a in active(run)] == [i for i in created if i in live])


def _composition(run):
    review = run.system._review(run.state, False, "", False)
    return review["items"], review["graphs"], review["prefixes"]


def g17_review_agent_boundary(check):
    """the ReviewAgent receives admitted Reviews only, and cannot change admission. (the
    ReviewAgent presents the Reviews ``build_reviews`` admitted, through ``text2shacl.review.presentation.present_reviews``.)"""
    from text2shacl.review.presentation import apply_presentation, present_reviews
    from text2shacl.review.semantic_reviews import admit_reviews, build_reviews
    for sid, admitted in (("S25-DERIVATIVE", ["TERM_MAPPING"]), ("S25-REVISED", []), ("S25-STALE", []),
                          ("S25-RUN-FAILURE", []), ("S25-LIVE", ["TERM_MAPPING"]), ("E2E-06", [])):
        run = run_of(sid)
        items, graphs, prefixes = _composition(run)
        seen = []

        def explain(contract, seen=seen):
            seen.append(contract.request["review"]["kind"])
            # it tries to decide; nothing reads it (and its reply is no valid presentation)
            return {"value": None, "failure": "INVALID_OUTPUT", "admit": False, "kind": "OTHER", "attempts": 1}
        found, found_audit = build_reviews(run.state, items, graphs=graphs, in_force_sha={}, prefixes=prefixes)
        found = [apply_presentation(r, p) for r, p in zip(found, present_reviews(
            found, items, graphs, explain, state=run.state, prefixes=prefixes))]
        entries, _ = admit_reviews(run.state, items, graphs=graphs, in_force_sha={}, prefixes=prefixes)
        check(f"G17 {sid}: the ReviewAgent is asked exactly about the admitted Reviews {admitted} (never a suppressed, "
              "resolved, duplicate or derivative candidate)", seen == admitted
              and [e["candidate"]["kind"] for e in entries] == admitted)
        check(f"G17 {sid}: whatever it answers, the Reviews are the admitted ones (kinds, keys) — it decides nothing",
              [(r["kind"], r["issue_key"]) for r in found] == [(e["candidate"]["kind"], e["candidate"]["issue_key"])
                                                              for e in entries])
        if sid in ("S25-REVISED", "S25-STALE"):
            check(f"G17 {sid}: a retired Assumption is no candidate at all (not even a discarded one); it is listed "
                  "retired with its suppression", not found_audit["discarded"] and not found_audit["candidates"]
                  and [r["suppression"] for r in found_audit.get("retired") or []] == ["SUPERSEDED"])
    # A best effort the Linker then revised to the SAME term: the term is in the artifact, so only the lifecycle (never the
    # anchors) can tell that nothing is uncertain any more.
    run = run_of("S25-LIVE")
    items, graphs, prefixes = _composition(run)
    assumption = active(run)[0]
    from text2shacl.understanding.grounding.semantic_completion import assumption_retired
    settled = {**run.state, "semantic_assumptions": [],
               "assumption_history": [*history(run), assumption_retired(assumption, "SUPERSEDED_BY_LINK_REVISION", "LR:2")]}
    seen = []
    found, found_audit = build_reviews(settled, items, graphs=graphs, in_force_sha={}, prefixes=prefixes)
    present_reviews(found, items, graphs, lambda contract: seen.append(contract) or {}, state=settled, prefixes=prefixes)
    check("G17 a mapping revised authoritatively to the same term (still in the artifact): no Review, no candidate, no "
          "ReviewAgent call", not found and not found_audit["candidates"] and not seen)


def g18_schema(check):
    """, Every admitted Review carries its structured admission record."""
    fields = {"review_id", "constraint_id", "kind", "params", "anchors", "anchors_total", "comment", "comment_source",
              "fallback_reason", "sources", "issue_key", "source_kind", "assumption_ids", "reason_code", "subject",
              "materiality"}
    found = [(sid, r) for sid in BUILDERS for r in reviews(run_of(sid))]
    check(f'G18 every admitted Review ({len(found)}) has exactly the fields',
          found and all(set(r) == fields for _, r in found))
    check("G18 an Assumption-sourced Review names its Assumptions (live ones), any other names none and has a "
          "non-assumption first source", all(
              (r["source_kind"] == "ASSUMPTION") == bool(r["assumption_ids"]) and
              all(i in {a["assumption_id"] for a in active(run_of(sid))} for i in r["assumption_ids"])
              and (r["source_kind"] == "ASSUMPTION") == (r["sources"][0]["type"] == "assumption") for sid, r in found))
    check("G18 materiality names the contribution, and the selected artifact digest of an approved one",
          all(r["materiality"]["contribution"] in ("APPROVED_ARTIFACT", "HITL_DRAFT", "NOT_GENERATED")
              and (r["materiality"]["contribution"] != "APPROVED_ARTIFACT" or r["materiality"]["artifact_digest"])
              for _, r in found))
    check("G18 no Review is OTHER in the canonical corpus", all(r["kind"] != "OTHER" for _, r in found))


def g19_no_gold_no_evaluation(check):
    """admission reads no benchmark material; production imports no evaluation code."""
    from text2shacl.review.semantic_reviews import admit_reviews
    run = run_of("S25-INDEPENDENT")
    items, graphs, prefixes = _composition(run)
    plain, _ = admit_reviews(run.state, items, graphs=graphs, in_force_sha={}, prefixes=prefixes)
    poisoned = {**run.state, "gold_shacl": "ex:x a sh:NodeShape .", "reference_semantics": {"C1": "nothing"},
                "expected_output": {"reviews": []}}
    again, _ = admit_reviews(poisoned, items, graphs=graphs, in_force_sha={}, prefixes=prefixes)
    check("G19 admission is identical with gold / reference / expected-output keys in the state",
          [e["candidate"]["issue_key"] for e in plain] == [e["candidate"]["issue_key"] for e in again])
    check("G19 no production module imports evaluation.* (S-05 scan)", not corpus.production_import_violations())


def g20_semantic_invariance(check):
    """Links, targets, grounding and IR, routes, modes, artifact digests, the graph and every model call are
    those of the pre-tree (pinned by the recorded baseline, kept in the frozen tree)."""
    with open(str(TEST_ROOT / 'tests/integration/workflows/assumptions_reviews_semantic_pins.json'), encoding="utf-8") as handle:
        pins = json.load(handle)["scenarios"]
    from tests.support.best_effort_neutral import recorded_best_effort_behavior
    for sid in E2E_BUILT:
        # (tests/support/best_effort_neutral.py): the pre-tree had the earlier best effort and no scripted
        # nominations; the scenario is built again with both neutralized, and every pinned key is compared.
        with recorded_best_effort_behavior():
            built = _quiet(BUILDERS[sid])
        actual = json.loads(json.dumps(semantic_projection(built), sort_keys=True, default=str))
        differing = sorted(k for k in pins.get(sid, {}) if actual.get(k) != pins[sid][k])
        check(f'G20 {sid}: semantic outcome identical to the tree' + (f' (differs: {differing})' if differing else ''),
              sid in pins and not differing)


def g21_dedup(check):
    """one underlying decision found twice is one Review (every source kept); two decisions are two Reviews."""
    from text2shacl.review.semantic_reviews import build_reviews
    run = run_of("S25-LIVE")
    items, graphs, prefixes = _composition(run)
    base = active(run)[0]
    twin = {**copy.deepcopy(base), "assumption_id": "SA:C1:7", "source": "CONTEXT_SUPPORTED",
            "basis": {"origin": "NOMINATION_REVISION"}}
    state = {**run.state, "semantic_assumptions": [base, twin]}
    found, found_audit = build_reviews(state, items, graphs=graphs, in_force_sha={}, prefixes=prefixes)
    check("G21 the same mapping recorded by two stages (best effort, nomination revision): one TERM_MAPPING naming both "
          "Assumptions; the duplicate listed DUPLICATE", [(r["kind"], r["assumption_ids"]) for r in found]
          == [("TERM_MAPPING", ["SA:C1:1", "SA:C1:7"])]
          and [d["suppression"] for d in found_audit.get("duplicates") or []] == ["DUPLICATE"])
    other = {**copy.deepcopy(base), "assumption_id": "SA:C1:8", "gap_id": "G:C1:MISSING_TERM:C1.M1",
             "decision": {"term": {"iri": BOOK, "role": "class", "mention_id": "C1.M1"}}}
    state = {**run.state, "semantic_assumptions": [base, other]}
    found, _ = build_reviews(state, items, graphs=graphs, in_force_sha={}, prefixes=prefixes)
    check("G21 two independent mappings on one constraint (editor, Book): two TERM_MAPPING Reviews, never merged",
          sorted(r["assumption_ids"][0] for r in found if r["kind"] == "TERM_MAPPING") == ["SA:C1:1", "SA:C1:8"])
    # review 3: two open MISSING_VALUE questions on the same phrase (different parameters, different gap ids), no
    # artifact: answering one does not answer the other — two Reviews.
    gap = run_of("S25-GAP")
    items, graphs, prefixes = _composition(gap)
    gaps = [{"gap_id": f"G:C1:MISSING_VALUE:adequate-{n}", "constraint_id": "C1", "kind": "MISSING_VALUE", "mention_id": None,
             "phrase": "author", "role": None, "nominated": [], "parameter": {"datatype": dt}, "proposed_value": None,
             "alternatives": [], "detail": None} for n, dt in ((1, "INTEGER"), (2, "STRING"))]
    found, found_audit = build_reviews({**gap.state, "semantic_gaps": gaps}, items, graphs=graphs, in_force_sha={},
                                       prefixes=prefixes)
    check("G21 two open gaps of one kind and phrase (distinct questions): two OPEN_GAP Reviews, no DUPLICATE",
          [r["reason_code"] for r in found] == ["OPEN_GAP", "OPEN_GAP"] and not found_audit.get("duplicates"))


def g22_liveness_unit(check):
    """The liveness rule per kind, on the current state (``_stale_assumptions``)."""
    from text2shacl.workflows.full.workflow import _stale_assumptions
    from text2shacl.understanding.grounding.semantic_completion import meaning_sha256
    live = run_of("S25-LIVE")
    state = copy.deepcopy({k: v for k, v in live.state.items() if k not in ("ontology_graph", "request")})
    term = active(live)[0]
    check("G22 a live state retires nothing", _stale_assumptions(state, final=True) == [])

    def with_method(method, uri=None):
        changed = copy.deepcopy(state)
        for decision, entity_link in zip(changed["ontology_linking_results"][0]["decisions"],
                                         changed["ontology_linking_results"][0]["links"]):
            if decision["mention_id"] == "C1.M2":
                decision["decided_by"]["method"] = method
                entity_link["uri"] = uri or entity_link["uri"]
        return [r for _, r in _stale_assumptions(changed, final=True)]
    check("G22 TERM: a person's term settles it (RESOLVED_BY_PERSON); an authoritative Linker decision or another term "
          "makes it stale; a revision to the same term keeps it",
          with_method("human_clarification") == ["RESOLVED_BY_PERSON"] and with_method("model_selection") == ["STALE_DECISION"]
          and with_method("automatic_best_effort", TITLE) == ["STALE_DECISION"] and with_method("linker_revision") == [])
    grounding = state["semantic_groundings"][0]
    alternative = {**copy.deepcopy(term), "assumption_id": "SA:C1:5", "kind": "INTERPRETATION",
                   "gap_id": "G:C1:AMBIGUOUS_INTERPRETATION:x-1",
                   "decision": {"alternative_id": "I1", "expression_sha256": "a" * 64},
                   "basis": {"origin": "AUTOMATIC_ALTERNATIVE",
                             "meaning_sha256": meaning_sha256(grounding["semantic_constraint"]["expression"])}}
    stale = {**alternative, "assumption_id": "SA:C1:6", "basis": {**alternative["basis"], "meaning_sha256": "b" * 64}}
    reasons = {a["assumption_id"]: r for a, r in _stale_assumptions({**state, "semantic_assumptions": [alternative, stale]})}
    check("G22 AUTOMATIC_ALTERNATIVE: live while its reading is the grounding, STALE_READING once it is not",
          reasons == {"SA:C1:6": "STALE_READING"})
    target = {**copy.deepcopy(term), "assumption_id": "SA:C1:9", "kind": "TARGET", "gap_id": "G:C1:VACUOUS_TARGET:x-1",
              "decision": {"target": {"kind": "CLASS", "iri": BOOK, "strategy": "T1"}},
              "basis": {"origin": "TARGET_BEST_EFFORT"}}
    reasons = [r for _, r in _stale_assumptions({**state, "semantic_assumptions": [target]})]
    check("G22 TARGET: the Selector's own (non-best-effort) selection supersedes a best-effort target",
          reasons == ["SUPERSEDED_BY_TARGET_SELECTION"])
    draft_value = {**copy.deepcopy(term), "assumption_id": "SA:C1:4", "kind": "VALUE", "gap_id": "G:C1:MISSING_VALUE:x-1",
                   "decision": {"value": {"lexical_form": "3", "datatype": "INTEGER"}}, "basis": {"origin": "DRAFT_VALUE"}}
    value = {**copy.deepcopy(term), "assumption_id": "SA:C1:3", "kind": "VALUE", "gap_id": "G:C1:MISSING_VALUE:x-2",
             "decision": {"value": {"lexical_form": "100", "datatype": "INTEGER"}}, "basis": {"origin": "RESOLVED_GAP_VALUE"}}
    inert = {**state, "semantic_groundings": [{**grounding, "status": "NO_CONSTRAINT", "semantic_constraint": None}]}
    check("G22 RESOLVED_GAP_VALUE (review 1): live while the constraint has a reading; STALE_READING once the "
          "reading is NO_CONSTRAINT (the assumed value enforces nothing)",
          _stale_assumptions({**state, "semantic_assumptions": [value]}) == []
          and [r for _, r in _stale_assumptions({**inert, "semantic_assumptions": [value]})] == ["STALE_READING"])
    unlinked = run_of("S25-UNLINKED")
    ustate = {k: v for k, v in unlinked.state.items() if k not in ("ontology_graph", "request")}
    external = {**ustate, "explicit_terms": {"C1": [{"iri": "http://example.org/elsewhere#x", "role": "property",
                                                      "external": True}]}}
    check("G22 DISMISSED_UNRESOLVED_MENTION (review 2): an unrelated external term on the constraint never retires "
          "a still-unresolved, material omission", _stale_assumptions(ustate) == [] and _stale_assumptions(external) == [])
    check("G22 DRAFT_VALUE: judged only at finalization: stale when no drafted R3 draft holds it",
          _stale_assumptions({**state, "semantic_assumptions": [draft_value]}) == []
          and [r for _, r in _stale_assumptions({**state, "semantic_assumptions": [draft_value]}, final=True)]
          == ["STALE_DECISION"])


def g23_active_vs_material(check):
    """Follow-up §A-I: active and material are distinct; only a material Assumption drives REVIEW_REQUIRED, through one
    shared predicate, and never by mirroring whether Reviews are empty."""
    run = run_of("S25-ACTIVE-IMMATERIAL")
    term = [a for a in active(run) if a["kind"] == "TERM"]
    check("G23 active-immaterial: the best-effort mapping (Tome -> ex:Novel) stays ACTIVE (never falsely retired), "
          "one CREATED event, no RETIRED", strict_ok(run) and [a["decision"]["term"]["iri"] for a in term] == [iri("Novel")]
          and [e["event"] for e in history(run)] == ["CREATED"])
    check("G23 ... it is not material (the approved artifact does not use ex:Novel): materiality false, basis "
          "NOT_IN_CONTRIBUTION", term and materiality(run).get(term[0]["assumption_id"], {}).get("material") is False
          and materiality(run)[term[0]["assumption_id"]]["basis"] == "NOT_IN_CONTRIBUTION"
          and iri("Novel") not in run.domain_iris())
    from text2shacl.review.semantic_reviews import admit_reviews
    items, graphs, prefixes = _composition(run)
    entries, admission = admit_reviews(run.state, items, graphs=graphs, in_force_sha={}, prefixes=prefixes)
    check("G23 ... READY (the only status-driving reason was the immaterial Assumption) and no Review: admission over the "
          "same state suppresses its candidate IMMATERIAL by the same predicate",
          not reviews(run) and run.status == "READY" and not entries
          and [(d["kind"], d["suppression"]) for d in admission["discarded"]] == [("TERM_MAPPING", "IMMATERIAL")]
          and not any(r["code"] == "semantic_assumption" for r in run.result.review_reasons))
    live = run_of("S25-LIVE")
    check("G23 material countercase: the live mapping the artifact uses is material; TERM_MAPPING; REVIEW_REQUIRED",
          [m["material"] for m in materiality(live).values()] == [True] and kinds(live) == ["TERM_MAPPING"]
          and live.status == "REVIEW_REQUIRED")
    draft = run_of("E2E-08")
    check("G23 material HITL Assumption: the draft uses the best-effort term: material, Review, REVIEW_REQUIRED",
          [m["material"] for m in materiality(draft).values()] == [True] and "TERM_MAPPING" in kinds(draft)
          and draft.status == "REVIEW_REQUIRED")
    operational = run_of("E2E-27")
    check("G23 operational REVIEW_REQUIRED (shape IRI collision) stays REVIEW_REQUIRED with zero semantic Reviews and "
          "no Assumption (status never mirrors an empty Review set)",
          operational.status == "REVIEW_REQUIRED" and not reviews(operational) and not active(operational))
    consistent = []
    for sid in BUILDERS:
        r = run_of(sid)
        reviewed = {i for rv in reviews(r) for i in rv["assumption_ids"]}
        records = materiality(r)
        material_ids = {i for i, m in records.items() if m["material"] is True}
        consistent.append(set(records) == {a["assumption_id"] for a in active(r)}
                          and all(records[i]["material"] is True for i in reviewed)
                          and (r.status == "READY" or r.status is None or material_ids <= reviewed
                               or bool((r.state or {}).get("system_error")))
                          and not (r.status == "READY" and material_ids))
    check("G23 one predicate: every active Assumption has a materiality record; a Review stands only on material ones, and "
          "every material one is in an admitted Review; no READY result holds a material Assumption (all scenarios)",
          all(consistent))




def g25_vacuous_target(check):
    """Follow-up §J (Outcome 1): an open VACUOUS_TARGET (the target makes the reading vacuous, code-raised, never for a
    configured target) that leaves the constraint with no artifact is an unresolved, user-actionable target question: a
    TARGET_SELECTION Review without an Assumption."""
    from text2shacl.review.semantic_reviews import admit_reviews
    from text2shacl.understanding.grounding.semantic_completion import gap_id
    run = run_of("S25-GAP")
    items, graphs, prefixes = _composition(run)
    target = run.state["ontology_target_selections"][0]["selection"]["target"]
    gap = {"gap_id": gap_id("C1", "VACUOUS_TARGET", phrase=ACME_TEXT), "constraint_id": "C1", "kind": "VACUOUS_TARGET",
           "mention_id": None, "phrase": ACME_TEXT, "role": None, "nominated": [], "parameter": None, "proposed_value": None,
           "alternatives": [], "detail": "Target makes this existence test vacuous."}
    entries, _ = admit_reviews({**run.state, "semantic_gaps": [gap]}, items, graphs=graphs, in_force_sha={}, prefixes=prefixes)
    found = [e["candidate"] for e in entries]
    check("G25 open VACUOUS_TARGET, no artifact: one TARGET_SELECTION Review, source GAP (the gap id), no Assumption, "
          "naming the current target and reason UNRESOLVED_TARGET",
          [(c["kind"], c["params"].get("strategy"), c["params"]["target"]["iri"], c["sources"][0]["ref"]) for c in found]
          == [("TARGET_SELECTION", "UNRESOLVED_TARGET", target["uri"], gap["gap_id"])]
          and [e["assumption_ids"] for e in entries] == [[]] and [e["source_kind"] for e in entries] == ["GAP"])
    live = run_of("S25-LIVE")
    items, graphs, prefixes = _composition(live)
    entries, _ = admit_reviews({**live.state, "semantic_gaps": [{**gap, "phrase": EDITOR_TEXT}]}, items, graphs=graphs,
                               in_force_sha={}, prefixes=prefixes)
    check("G25 ... never when the constraint has a contribution (the gap no longer prevents an artifact)",
          [e["candidate"]["kind"] for e in entries] == ["TERM_MAPPING"])


GROUPS = [g01_definitions, g02_clean, g03_live_mapping, g04_revised_mapping, g05_retry_and_resume, g06_identity_unit,
          g07_targets, g08_value, g09_gap, g10_mentions, g11_no_constraint_and_direct, g12_failures, g13_drafts,
          g14_siblings, g15_status_matrix, g16_order_and_identity, g17_review_agent_boundary, g18_schema,
          g19_no_gold_no_evaluation, g20_semantic_invariance, g21_dedup, g22_liveness_unit, g23_active_vs_material,
          g25_vacuous_target]


def run_groups(check, only=None, fresh=True) -> None:
    if fresh:
        RUNS.clear()
    for group in GROUPS:
        name = group.__name__
        if only and not any(name.startswith(prefix) for prefix in only):
            continue
        try:
            group(check)
        except Exception as exc:  # noqa: BLE001 - a crashing group fails visibly, never hides the rest
            check(f"{name} crashed: {type(exc).__name__}: {exc}", False)


__all__ = ["BUILDERS", "GROUPS", "RUNS", "run_groups", "run_of", "projection", "semantic_projection", "graph_digest",
           "copy"]
