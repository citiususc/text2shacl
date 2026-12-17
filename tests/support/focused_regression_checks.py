"""Focused cross-component regressions (test-only; never imported by production code).

Each scenario below drives the REAL ontology-grounded pipeline (``FullWorkflow`` through
``generate_with_state``, ``recover_document`` or ``resume_with_interaction``) with the strict scripted models
(``expected_pipeline_harness``: an unexpected call, an unused reply or a call for another constraint fails the scenario) and
asserts one cross-step SEAM of the pipeline: where individually correct components interact. Coverage that an
existing suite already owns is reused, never duplicated.

Every scenario is built fresh by its group (no cache shared between groups, no order dependence), and every one ends
with the common invariants: strict script, lifecycle validator with zero findings, no phantom model call
(the run's call log equals the scripted invocations, per role), contiguous log sequence and unique attempt
identities. A failing check names ``S30-<scenario> [constraint:stage] invariant — actual``.

    python tests/end_to_end/test_focused_regressions.py [--only f01,f13]
"""

from __future__ import annotations
from tests.support.paths import ROOT as TEST_ROOT

import contextlib
import copy
import io
import json
import os
import sys
from typing import Any, Callable, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from langchain_core.messages import AIMessage  # noqa: E402
from rdflib import Graph  # noqa: E402
from rdflib.compare import isomorphic  # noqa: E402

from tests.support.expected_pipeline_harness import (  # noqa: E402
    BASE,
    CLASS,
    E2E,
    ONTOLOGY,
    PREFIXES,
    PROPERTY,
    A,
    _cid_of,
    _mention_key,
    grounder_input,
    graph_digest,
    iri,
    link,
    mentions,
    no_target,
    payload_of,
    select_uri,
    witness_ok,
)
from tests.support.expected_pipeline_scenarios import (  # noqa: E402
    EDITOR_NOMINATED,
    legacy_best_effort_choice,
    INTERPRETATION,
    QVC_COUNTS_ALL,
    QVC_IRIS,
    QVC_QUERY,
    QVC_TERMS,
    QVC_TEXT,
    TITLE_TERMS,
    TITLE_TEXT,
    _axis,
    corrector_reply,
    critic_cases,
    critic_review,
    direct_reply,
    min_count,
    permission,
    qualified_count,
    single,
    term_gap,
)

from text2shacl.inference.calls.lifecycle import validate_model_attempt_lifecycle  # noqa: E402
from text2shacl.generation.artifact_lineage import artifact_digest  # noqa: E402

from text2shacl.review.presentation import present_reviews as _PRESENT_REVIEWS  # noqa: E402

BOOK, NOVEL, TITLE, AUTHOR, AGE, ISBN = (iri(n) for n in ("Book", "Novel", "title", "author", "age", "isbn"))
EDITOR_TEXT = "Every Book must have an editor."
EDITOR_TERMS = [("Book", CLASS, BOOK), ("editor", PROPERTY, None)]
ACME_TEXT = "Every Book must have an author named Acme."
ISBN_PERMISSION = "A Book may have an isbn."
ISBN_TEXT = "Every Book must have at least one isbn."
ISBN_TERMS = [("Book", CLASS, BOOK), ("isbn", PROPERTY, ISBN)]
NOVEL_TEXT = "Every novel must have a title."
AMBIGUOUS_ISBN = "Every Book or Novel must have at least one isbn."
# A SHACL profile a caller (a combined batch) may enforce on the whole document: a SPARQL constraint's text starts on
# two lines. One-line Direct SELECTs violate it; the violation is on the generated sh:select (repairable, owned).
TWO_LINE_SELECT = ("@prefix sh: <http://www.w3.org/ns/shacl#> .\n"
                   "<urn:rules#Layout> a sh:NodeShape ; sh:targetClass sh:SPARQLConstraint ;\n"
                   '  sh:property [ sh:path sh:select ; sh:pattern "^SELECT DISTINCT \\\\$this\\nWHERE" ] .\n')
QVC_TWO_LINES = QVC_QUERY.replace("SELECT DISTINCT $this WHERE", "SELECT DISTINCT $this\nWHERE")
QVC_MISMATCH = critic_review(QUANTIFICATION=_axis("QUANTIFICATION", "MISMATCH", detail="counts authors of any age"))
SELECTOR, GROUNDER, LINKER = "ontology_target_selector", "grounder", "ontology_linker"


# -- running quietly --------------------------------------------------------------------------------------------------

def quiet(build: Callable[[], Any]) -> Any:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return build()


# -- the scripted ReviewAgent (the presentation suite's Presenter: a policy model; reused, never re-implemented) -

def presenter(policy=None):
    import tests.support.review_presentation_checks as review_presentation_checks
    return review_presentation_checks.Presenter(policy or review_presentation_checks.faithful)


def with_presenter(run: E2E, policy=None) -> E2E:
    run.models["review_agent"] = run.presenter = presenter(policy)
    # (2026-11-26): these focused regressions exercise the ReviewAgent's
    # own presentation path; production presents the templated kinds by code (template-first).
    run.system_options.setdefault("review_presentation", "MODEL")
    return run


@contextlib.contextmanager
def presenting(policy=None):
    """Runs built inside (by an existing builder) get a scripted ReviewAgent (the presentation suite's own seam)."""
    import tests.support.review_presentation_checks as review_presentation_checks
    with review_presentation_checks.presenting(policy or review_presentation_checks.faithful) as built:
        yield built


# -- views ------------------------------------------------------------------------------------------------------------

def details(run) -> dict:
    return dict((getattr(getattr(run, "result", None), "details", None) or {}))


def log_of(run) -> List[dict]:
    return list(details(run).get("model_call_log") or (getattr(run, "state", None) or {}).get("model_call_log") or [])


def refusals_of(run) -> List[dict]:
    return list(details(run).get("model_call_refusals") or (getattr(run, "state", None) or {}).get("model_call_refusals")
                or [])


def of_role(log, role):
    return [r for r in log if r.get("role") == role]


def operations(run, role) -> List[str]:
    seen = []
    for r in of_role(log_of(run), role):
        if r["operation_id"] not in seen:
            seen.append(r["operation_id"])
    return seen


def reviews(run) -> List[dict]:
    return list(details(run).get("reviews") or [])


def presentations(run) -> List[dict]:
    return list(details(run).get("review_presentations") or [])


def assumptions(run) -> List[dict]:
    return list((run.state or {}).get("semantic_assumptions") or [])


def assumption_history(run) -> List[dict]:
    return list((run.state or {}).get("assumption_history") or [])


def semantic(review) -> dict:
    import tests.support.review_presentation_checks as review_presentation_checks
    return review_presentation_checks.semantic(review)


def entry_digest(run, cid) -> Optional[str]:
    return (run.entry(cid) or {}).get("artifact_digest")


def selection_reason(run, cid) -> Optional[str]:
    return ((run.contribution(cid) or {}).get("selection") or {}).get("reason")


def short(value, limit=240) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str, sort_keys=True)
    return text if len(text) <= limit else text[:limit] + "…"


# -- assertions (test-only invariant helpers) -------------------------------------------------------------------------

class Checker:
    """``check`` with scenario / constraint / stage in every message, and the actual value shown on a failure only."""

    def __init__(self, check, sid: str):
        self.check, self.sid = check, sid

    def __call__(self, cid: Optional[str], stage: str, invariant: str, ok, actual: Any = None) -> bool:
        ok = bool(ok)
        suffix = "" if ok or actual is None else f" — actual: {short(actual)}"
        self.check(f"{self.sid} [{cid or '-'}:{stage}] {invariant}{suffix}", ok)
        return ok


def assert_no_phantom_model_calls(ck: Checker, run) -> None:
    """Every call-log record is a scripted invocation and every scripted invocation has its record (per role); a
    refusal is a separate record, never a call. The ReviewAgent is the Presenter (not in the strict ledger)."""
    log = log_of(run)
    offset = getattr(run, "log_offset", 0)  # a resume by a fresh system: the snapshot's records are another run's
    logged: Dict[str, int] = {}
    for record in log[offset:]:
        logged[record["role"]] = logged.get(record["role"], 0) + 1
    invoked = dict(run.calls()) if hasattr(run, "calls") else {}
    shown = getattr(run, "presenter", None)
    if shown is not None:
        invoked["review_agent"] = len(shown.calls)
    invoked = {role: n for role, n in invoked.items() if n}
    ck(None, "observability", "no phantom model call: call-log records per role == scripted invocations per role",
       logged == invoked, {"logged": logged, "invoked": invoked})
    ck(None, "observability", "the call log is one contiguous sequence (seq 1..n) and every (operation, attempt) is "
       "unique", [r["seq"] for r in log] == list(range(1, len(log) + 1))
       and len({(r["operation_id"], r["operation_attempt"]) for r in log}) == len(log),
       [(r.get("seq"), r.get("operation_id"), r.get("operation_attempt")) for r in log])


def assert_lifecycle_valid(ck: Checker, run) -> None:
    found = validate_model_attempt_lifecycle(log_of(run), refusals_of(run))
    ck(None, "observability", "Step 28 lifecycle validator: 0 findings", found == [], found)


def assert_strict(ck: Checker, run) -> None:
    problems = run.strict_problems() if hasattr(run, "strict_problems") else []
    ck(None, "script", "strict script: no unexpected call, no unused reply, no exception", not problems, problems)


def common(ck: Checker, run) -> None:
    assert_strict(ck, run)
    assert_lifecycle_valid(ck, run)
    assert_no_phantom_model_calls(ck, run)


def assert_exact_selected_artifact(ck: Checker, run, cid: str, reason: str, digest: Optional[str] = None,
                                   corrected=None) -> None:
    """The selected artifact of ``cid`` is the one its own validation approved (exact digest binding); with
    ``corrected`` (the corrected artifact), the contribution's selected version and lineage name its query too."""
    entry, validation = run.entry(cid) or {}, run.validation(cid) or {}
    if corrected is not None:
        from text2shacl.generation.artifact_lineage import query_sha256
        contribution = run.contribution(cid) or {}
        version = (contribution.get("selected_version") or {}).get("query_sha256")
        lineage = ((contribution.get("selection") or {}).get("lineage") or {}).get("corrected_query_sha256")
        ck(cid, "integration", "the contribution's selected version and its lineage name the corrected artifact's "
           "query (never the predecessor's)", version == lineage == query_sha256(corrected) is not None,
           {"selected_version": version, "lineage": lineage, "corrected": query_sha256(corrected)})
    ck(cid, "integration", f"selected for its own approval ({reason}): entry digest == validation digest"
       + (" == expected" if digest else ""), selection_reason(run, cid) == reason and entry.get("approved")
       and entry.get("artifact_digest") == validation.get("artifact_digest") is not None
       and (digest is None or entry.get("artifact_digest") == digest),
       {"reason": selection_reason(run, cid), "entry": entry.get("artifact_digest"),
        "validation": validation.get("artifact_digest"), "expected": digest})


def assert_review_semantics_unchanged(ck: Checker, before: List[dict], after: List[dict], stage: str) -> None:
    ck(None, stage, "the semantic Reviews are unchanged (every semantic field)",
       [semantic(r) for r in before] == [semantic(r) for r in after],
       [r.get("review_id") for r in after])


def domain_uris(run) -> set:
    return run.domain_iris()


# -- scenario builders (each one fresh) -------------------------------------------------------------------------------

def _best_effort(uri: Optional[str] = None):
    """The Linker's best-effort choice: ``uri`` among its offered candidates (the first one when None)."""
    def reply(m, data):
        offered = data["candidates"]
        ref = offered[0]["ref"] if uri is None else next(c["ref"] for c in offered if c.get("uri") == uri)
        return {"candidate_ref": ref, "rationale": "the closest available term"}
    return reply


def _is_best_effort(data) -> bool:
    return "candidates" in data and "phrase" in data and "mention" not in data


def _for(cid):
    return lambda data: _cid_of(data) == cid


def _refusal(cid):
    return lambda m, d: {"status": "FAILED", "constraint_id": cid, "reason_code": "ambiguous_semantics", "detail": None}


def build_link_revision_target() -> E2E:
    """S30-LINK-REVISION-TARGET: "novel" first linked to ex:Book (target A); the Grounder says the class link does not
    fit; the authoritative LinkRevision is refused (no new evidence, closed policy) and the Linker's best effort
    re-decides the mention to ex:Novel; the target citing the old link is stale: the Selector decides again (B)."""
    run = E2E(NOVEL_TEXT).decompose(NOVEL_TEXT).linking("C1", [("novel", CLASS, BOOK), ("title", PROPERTY, TITLE)])
    run.select("C1", BOOK)
    run.ground("C1", term_gap("C1.M1", role="class"))
    # "novel" names ex:Novel, the one term with evidence: bound with no choice call (scripted only when
    # reproduced as before, expected_pipeline_scenarios.legacy_best_effort_choice).
    if legacy_best_effort_choice():
        run.expect(LINKER, "C1:best_effort", _best_effort(NOVEL), key=_is_best_effort)
    run.select("C1", NOVEL)
    run.ground("C1", min_count("title"), label="reground")
    return quiet(run.run)


def build_selector_repeat():
    """S30-SELECTOR-REPEAT: S25-REVISED (best-effort class, then the authoritative revision to a property):
    three Selector operations whose first and third inputs are identical (A→B→A)."""
    import tests.support.assumptions_reviews_checks as assumptions_reviews_checks
    return quiet(assumptions_reviews_checks.revised_mapping)


def build_linker_topk():
    """S30-LINKER-TOPK: the bounded lexical search (the intended term outside the top 5)."""
    import tests.support.truncation_checks as truncation_checks_module
    return quiet(truncation_checks_module.editor_bound_run)


CONTEXT_ONTOLOGY = ONTOLOGY + """ex:author owl:inverseOf ex:wrote .
ex:wrote a owl:ObjectProperty ; rdfs:label "wrote" .
ex:coAuthor a owl:ObjectProperty ; rdfs:label "co-author" ; rdfs:subPropertyOf ex:mainAuthor .
"""
GROUNDER_INPUTS: Dict[str, List[dict]] = {}


def _recording(key: str, reply):
    def answer(m, data):
        GROUNDER_INPUTS.setdefault(key, []).append(grounder_input(m))
        return reply(m, data)
    return answer


def build_context_recovery() -> E2E:
    """S30-CONTEXT-RECOVERY: the Grounder asks a structured HIERARCHY question about the authorized ex:author; the
    Context expansion adds evidence (ex:wrote, ex:coAuthor, ...); a second Grounder operation decides GROUNDED."""
    GROUNDER_INPUTS.pop("context", None)

    def ask(m, data):
        return {"status": "RETRIEVE_MORE_CONTEXT", "question": "HIERARCHY", "term_refs": [A(m, AUTHOR)],
                "detail": "Need the structure of author."}
    run = E2E("Every Book must have an author.", ontology=CONTEXT_ONTOLOGY).decompose("Every Book must have an author.")
    run.linking("C1", [("Book", CLASS, BOOK), ("author", PROPERTY, AUTHOR)]).select("C1", BOOK)
    run.ground("C1", _recording("context", ask))
    run.ground("C1", _recording("context", min_count("author")), label="after_expansion")
    return quiet(run.run)


def _wide_ontology(bounded: bool) -> str:
    """A synthetic ontology: Book ⊑ Work; with ``bounded``, Work ⊑ (K0 ⊔ … ⊔ K34) — one fact naming 35 new entities,
    more than the initial Context and an expansion may add (30 / 20): every expansion candidate is left out."""
    union = " ".join(f"ex:K{n}" for n in range(35))
    text = PREFIXES + ('ex:Book a owl:Class ; rdfs:label "Book" ; rdfs:subClassOf ex:Work .\n'
                       'ex:Work a owl:Class ; rdfs:label "Work" .\n'
                       'ex:title a owl:DatatypeProperty ; rdfs:label "title" ; rdfs:domain ex:Book ; '
                       'rdfs:range xsd:string .\n')
    if bounded:
        text += f"ex:Work rdfs:subClassOf [ a owl:Class ; owl:unionOf ( {union} ) ] .\n"
        text += "".join(f'ex:K{n} a owl:Class ; rdfs:label "kind {n}" .\n' for n in range(35))
    return text


def build_context_gap(bounded: bool) -> E2E:
    """S30-CONTEXT-LIMIT-GAP (``bounded``) / S30-CONTEXT-NO-NEW-GAP: one HIERARCHY consultation about the authorized
    ex:Book; nothing new is added (left out by the bound, or nothing exists); the final attempt reports a GAP (HITL:
    the run waits for a person)."""
    key = "limit" if bounded else "no_new"
    GROUNDER_INPUTS.pop(key, None)

    def ask(m, data):
        return {"status": "RETRIEVE_MORE_CONTEXT", "question": "HIERARCHY", "term_refs": [A(m, BOOK)],
                "detail": "Need the hierarchy of Book."}
    gap = term_gap("C1.M1", role="class")
    run = E2E(TITLE_TEXT, ontology=_wide_ontology(bounded), system_options={"interaction_mode": "hitl"})
    run.decompose(TITLE_TEXT).linking("C1", TITLE_TERMS).select("C1", BOOK)
    run.ground("C1", _recording(key, ask)).ground("C1", _recording(key, gap), label="final_attempt")
    return quiet(run.run)


def build_direct_corrected() -> E2E:
    """S30-DIRECT-CORRECTED: QUALIFIED_VALUE_COUNT → Direct (counts every author) → Validator / Critic REJECTED
    (QUANTIFICATION mismatch) → Corrector (the interpretation repaired) → revalidation → Critic APPROVED."""
    from tests.support.expected_pipeline_corpus import direct_correction_run
    run = direct_correction_run(review=QVC_MISMATCH, interpretation=INTERPRETATION)
    run.expect("critic_review", "C1:rereview", critic_review(), cid="C1")
    return quiet(run.run)


def build_failed_correction() -> E2E:
    """S30-DIRECT-FAILED-CORRECTION (E2E-33): the corrected candidate still fails the frozen cases."""
    from tests.support.expected_pipeline_corpus import direct_correction_run
    from text2shacl.workflows.full.workflow import FullWorkflowConfig
    run = direct_correction_run(query=QVC_COUNTS_ALL.replace("?a != ?b", "?b != ?a"),
                                config=FullWorkflowConfig(recovery_max_retries=1))
    run.expect("hitl_draft_fallback", "C1:r3", lambda m, d: {
        "status": "DRAFTED", "constraint_id": "C1", "summary": "two adult authors", "uncertainties": [],
        "used_iris": QVC_IRIS, "select_query": QVC_QUERY}, cid="C1")
    return quiet(run.run)


def _cut(m, data):
    return AIMessage(content='{"status": "GROUNDED", "expression": {"kind": "CARDIN',
                     response_metadata={"finish_reason": "length"})


def build_truncated(twice: bool) -> E2E:
    """S30-TRUNCATED-RETRY / S30-TRUNCATED-TERMINAL: the Grounder's reply cut by the provider (finish LENGTH)."""
    run = single(TITLE_TEXT, TITLE_TERMS, BOOK, _cut)
    if twice:
        run.ground("C1", _cut, label="retry", retry=True)
        run.expect("hitl_draft_fallback", "C1:r3", _refusal("C1"), cid="C1")
        run.expect("hitl_draft_fallback", "C1:r3_retry", _refusal("C1"), cid="C1", retry=True)
    else:
        run.ground("C1", min_count("title"), label="retry", retry=True)
    return with_presenter(run) and quiet(run.run)


def build_gap_alone():
    """S30-GAP-NO-ASSUMPTION: S25-GAP ("Acme": no individual, no best effort, R3 refuses) with a ReviewAgent."""
    import tests.support.assumptions_reviews_checks as assumptions_reviews_checks
    with presenting() as built:
        run = quiet(assumptions_reviews_checks.gap_alone)
    run.presenter = built[-1]
    return run


def build_vacuous_natural() -> E2E:
    """S30-VACUOUS-NATURAL: the Selector's only candidate is SUBJECTS_OF ex:author and the reading is "has an author"
    (vacuous on that target, code-raised); AUTOMATIC: the target's best effort (T2, ex:author's domain)."""
    text = "Anything with an author must have an author."
    run = E2E(text).decompose(text).linking("C1", [("author", PROPERTY, AUTHOR)]).ground("C1", min_count("author"))
    return with_presenter(run) and quiet(run.run)


def build_binding(variant: str) -> E2E:
    """S30-BINDING-MUTATED / S30-BINDING-RESERIALIZED (FAULT_INJECTION seam ``expected_pipeline_corpus.resume_at``): an approved
    Core artifact's body changed after its approval, or the same graph rebuilt from its own serialization (new blank
    node labels); the run resumed at the Integrator."""
    from rdflib import Literal, URIRef
    from rdflib.namespace import SH
    from tests.support.expected_pipeline_corpus import _swap, resume_at
    run = quiet(single(TITLE_TEXT, TITLE_TERMS, BOOK, min_count("title")).run)
    run.approved = entry_digest(run, "C1")
    run.document_before = run.graph()

    def change(artifact):
        graph = Graph()
        if variant == "mutated":
            for t in artifact["graph"]:
                graph.add(t)
            graph.add((URIRef(artifact["root_shape_iri"]), SH.deactivated, Literal(False)))
        else:
            graph.parse(data=artifact["graph"].serialize(format="nt"), format="nt")
        run.body_digest = artifact_digest({"graph": graph})
        return {**artifact, "graph": graph}
    return quiet(lambda: resume_at(run, "integrate", lambda s: _swap(s, "core_artifacts", "C1", change)))


def _acme_linking(run: E2E, cid: str) -> None:
    run.expect("ontology_mention_extractor", f"{cid}:mentions",
               mentions([("Book", CLASS), ("author", PROPERTY), ("Acme", "INDIVIDUAL")]), cid=cid)
    for span, uri in (("Book", BOOK), ("author", AUTHOR)):
        run.expect(LINKER, f"{cid}:link:{span}", link(span, uri, run.ledger.problems), key=_mention_key(cid, span))


MIXED_TEXTS = [TITLE_TEXT, ISBN_PERMISSION, ACME_TEXT, QVC_TEXT, EDITOR_TEXT]


MIXED_CIDS = ("C1", "C2", "C3", "C4", "C5")


def build_mixed(presenter_model: bool = True) -> E2E:
    """S30-MIXED-RUN: one requirement, five outcomes. C1 COMPILED_CORE; C2 NO_CONSTRAINT (a permission); C3 a GAP Text2SHACL
    refuses to fill (no artifact, an actionable Review); C4 a Direct QUALIFIED_VALUE_COUNT REJECTED by the Critic and
    corrected; C5 a best-effort mapping ("editor" → ex:author) on the same target and property as C4 (TERM_MAPPING
    Review on its own Core artifact). A scripted ReviewAgent presents the admitted Reviews."""
    run = E2E(" ".join(MIXED_TEXTS)).decompose(*MIXED_TEXTS)
    run.linking("C1", TITLE_TERMS).linking("C2", ISBN_TERMS)
    _acme_linking(run, "C3")
    run.linking("C4", QVC_TERMS).linking("C5", EDITOR_TERMS)
    for cid in ("C1", "C2", "C3", "C4", "C5"):
        run.select(cid, BOOK)
    run.ground("C1", min_count("title"), key=_for("C1"))
    run.ground("C2", permission("may have"), key=_for("C2"))
    run.ground("C3", term_gap("C3.M3", role="individual"), key=_for("C3"))
    run.ground("C4", qualified_count(), key=_for("C4"))
    run.ground("C5", term_gap("C5.M2", nominate=EDITOR_NOMINATED), key=_for("C5"))  # The nomination is the best effort's evidence (expected_pipeline_scenarios.term_gap)
    run.expect(LINKER, "C5:best_effort", _best_effort(), key=_is_best_effort)
    run.ground("C5", min_count("author"), label="reground", key=_for("C5"))
    run.expect("direct_synthesizer", "C4:synthesize", direct_reply(QVC_COUNTS_ALL), cid="C4")
    run.expect("critic_cases", "C4:cases", critic_cases, cid="C4")
    run.expect("critic_review", "C4:review", QVC_MISMATCH, cid="C4")
    run.expect("corrector", "C4:correct", corrector_reply(QVC_QUERY, interpretation=INTERPRETATION), cid="C4")
    run.expect("critic_review", "C4:rereview", critic_review(), cid="C4")
    run.expect("hitl_draft_fallback", "C3:r3", _refusal("C3"), cid="C3")
    run.expect("hitl_draft_fallback", "C3:r3_retry", _refusal("C3"), cid="C3", retry=True)
    if presenter_model:
        with_presenter(run)
    return quiet(run.run)


def build_operational() -> E2E:
    """S30-OPERATIONAL-ISOLATION: C1's Grounder backend fails (the first constraint); C2 is an approved Core sibling."""
    texts = [ISBN_TEXT, TITLE_TEXT]
    run = E2E(" ".join(texts)).decompose(*texts).linking("C1", ISBN_TERMS).linking("C2", TITLE_TERMS)
    run.select("C1", BOOK).select("C2", BOOK)
    run.ground("C1", RuntimeError("HTTP 503"), key=_for("C1"))
    run.ground("C2", min_count("title"), key=_for("C2"))
    run.expect("hitl_draft_fallback", "C1:r3", _refusal("C1"), cid="C1")
    run.expect("hitl_draft_fallback", "C1:r3_retry", _refusal("C1"), cid="C1", retry=True)
    return with_presenter(run) and quiet(run.run)


def build_budget() -> E2E:
    """S30-BUDGET-EXHAUSTED: a run budget of 5 model calls, spent before the Grounder (L12's fixture)."""
    from text2shacl.runtime.execution_budget import BudgetLimits, ResourceLimits
    run = single(TITLE_TEXT, TITLE_TERMS, BOOK, min_count("title"))
    run.system_options["budgets"] = BudgetLimits(run=ResourceLimits(model_calls=5))
    run.models[GROUNDER].queue.clear()
    return with_presenter(run) and quiet(run.run)


def run_caller_profile(document, state):
    """The caller's (a combined batch's) document profile ``TWO_LINE_SELECT`` on ``document``: (violations owned per
    constraint, orphans), attributed by production's own ``attribute``."""
    import hashlib
    from text2shacl.shacl.profiles import attribute, effective_profiles, run_profiles
    profile = effective_profiles(False, [("rules/layout.ttl", TWO_LINE_SELECT,
                                          hashlib.sha256(TWO_LINE_SELECT.encode()).hexdigest())])
    return attribute(document, state["integration_result"]["report"]["shape_iris"], run_profiles(document, profile))


RECOVER_TEXTS = ["Every Book or Magazine must have more than one author whose age is over 18.", EDITOR_TEXT]


def build_recover(fail_after: bool = False) -> E2E:
    """S30-RECOVER-MULTI-REVIEW / S30-RECOVER-PRESENTATION-FAILURE: C1 a Direct QUALIFIED_VALUE_COUNT on a best-effort
    target (TARGET_SELECTION Review); C2 a best-effort mapping "editor" → ex:author on ex:Book (TERM_MAPPING Review),
    the same target and property. Then the caller's document profile (``TWO_LINE_SELECT``) fails through C1's
    generated sh:select only, and ``recover_document`` (public API) recovers C1; C2 is untouched. ``fail_after``: in
    the recovery the ReviewAgent answers C1's Review with unusable replies (every attempt)."""
    import tests.support.review_presentation_checks as review_presentation_checks
    phase = {"recovery": False}

    def policy(request, attempt):
        if fail_after and phase["recovery"] and request.get("review_id") == "RV:C1:1":
            return "not json"
        return review_presentation_checks.faithful(request, attempt)
    run = E2E(" ".join(RECOVER_TEXTS)).decompose(*RECOVER_TEXTS)
    run.linking("C1", [("Book", CLASS, BOOK), ("Magazine", CLASS, iri("Magazine")), ("author", PROPERTY, AUTHOR),
                       ("age", PROPERTY, AGE)])
    run.linking("C2", EDITOR_TERMS)
    run.expect(SELECTOR, "C1:target", no_target("ambiguous_focus"), cid="C1")
    run.select("C2", BOOK)
    run.ground("C1", qualified_count(), key=_for("C1"))
    run.ground("C2", term_gap("C2.M2", nominate=EDITOR_NOMINATED), key=_for("C2"))  # The nomination is the best effort's evidence (expected_pipeline_scenarios.term_gap)
    run.expect(LINKER, "C2:best_effort", _best_effort(AUTHOR), key=_is_best_effort)
    run.ground("C2", min_count("author"), label="reground", key=_for("C2"))
    run.expect("direct_synthesizer", "C1:synthesize", direct_reply(QVC_QUERY), cid="C1")
    run.expect("critic_cases", "C1:cases", critic_cases, cid="C1")
    run.expect("critic_review", "C1:review", critic_review(), cid="C1")
    with_presenter(run, policy)
    quiet(run.run)
    run.before = {"result": run.result, "state": run.state, "reviews": reviews(run), "presentations": presentations(run),
                  "calls": len(run.presenter.calls), "requests": list(run.presenter.requests),
                  "digests": {c: entry_digest(run, c) for c in ("C1", "C2")},
                  "validations": {c: copy.deepcopy(run.validation(c)) for c in ("C1", "C2")},
                  "log": list(log_of(run)), "log_len": len(log_of(run))}
    document = run.state["integration_result"]["graph"]
    owned, orphans = run_caller_profile(document, run.state)
    run.findings, run.orphans = owned, orphans
    run.expect("corrector", "C1:recover", corrector_reply(QVC_TWO_LINES), cid="C1")
    phase["recovery"] = True
    try:
        outcome = quiet(lambda: run.system.recover_document(run.state, owned, document, "COMBINED"))
    except Exception as exc:  # noqa: BLE001 - the scenario reports it
        run.exception, outcome = exc, None
    run.recovered = outcome is not None
    if outcome is not None:
        run.result, run.state = outcome
    return run


def _hitl_two(loan: bool = False) -> E2E:
    from tests.support.expected_pipeline_scenarios import LOAN_TERMS, LOAN_TEXT
    texts = [LOAN_TEXT if loan else TITLE_TEXT, AMBIGUOUS_ISBN]
    run = E2E(" ".join(texts), system_options={"interaction_mode": "hitl"}).decompose(*texts)
    run.linking("C1", LOAN_TERMS if loan else TITLE_TERMS)
    run.linking("C2", [("Book", CLASS, BOOK), ("Novel", CLASS, NOVEL), ("isbn", PROPERTY, ISBN)])
    run.select("C1", iri("Loan") if loan else BOOK).expect(SELECTOR, "C2:target", no_target("ambiguous_focus"), cid="C2")
    return with_presenter(run)


def build_resume(stale_review: bool = False) -> E2E:
    """S30-RESUME-REVIEW: C1 clean; C2's target is ambiguous and the run waits for a person (HITL). The person
    declines (public ``resume_with_interaction`` over the persisted state): automatic completion settles C2's target
    by best effort (a TARGET Assumption) and its TARGET_SELECTION Review is the only one the ReviewAgent presents."""
    from text2shacl.runtime.human_interaction import DECLINE
    from tests.support.expected_pipeline_corpus import _persisted
    run = _hitl_two()
    quiet(run.run)
    run.suspended = {"result": run.result, "state": run.state, "log": list(log_of(run)),
                     "presenter_calls": len(run.presenter.calls)}
    pending = (run.state.get("pending_interaction") or {}).get("request") or {}
    run.persisted = _persisted(run.state)
    if stale_review:  # FAULT_INJECTION seam: a Review of C1 (TERM_MAPPING, no live decision) persisted with the state
        run.persisted["semantic_reviews"] = [{"review_id": "RV:C1:9", "constraint_id": "C1", "kind": "TERM_MAPPING",
                                              "params": {"selected_term": {"iri": TITLE}}, "assumption_ids": ["SA:C1:9"]}]
    run.ground("C1", min_count("title"), label="after_resume", key=_for("C1"))
    run.ground("C2", min_count("isbn"), label="after_resume", key=_for("C2"))
    answer = {"interaction_id": pending.get("interaction_id"), "action": DECLINE, "option_id": None, "note": None}
    try:
        run.result, run.state = quiet(lambda: run.system.resume_with_interaction(run.persisted, answer))
    except Exception as exc:  # noqa: BLE001
        run.exception = exc
    return run


def build_corrector_repeat():
    """S30-CORRECTOR-REPEAT (S29-CORRECTOR-REPEAT): FAILED, then an identical-input round that repairs."""
    import tests.support.redundancy_checks as redundancy_checks
    return redundancy_checks.corrector_repeat()


# -- F01..F18: the groups --------------------------------------------------------------------------------------------

def f01_link_revision_target(check):
    ck = Checker(check, "S30-LINK-REVISION-TARGET")
    run = build_link_revision_target()
    common(ck, run)
    log = run.state.get("link_revision_log") or []
    ck("C1", "link_revision", "the authoritative revision is refused (no_new_evidence); the Linker's best effort "
       "revises C1.M1 and invalidates from TARGET_SELECTION",
       [(e["source"], e["status"], e.get("reason_code"), e.get("invalidated_from")) for e in log]
       == [("link_revision", "REFUSED", "no_new_evidence", None), ("best_effort", "REVISED", None, "TARGET_SELECTION")],
       [(e["source"], e["status"], e.get("reason_code"), e.get("invalidated_from")) for e in log])
    links = {l["mention_id"]: l for l in (run.linking_result("C1") or {}).get("links") or ()}
    ck("C1", "linker", "the current link of C1.M1 is ex:Novel, superseding L:C1.M1#1 (ex:Book) — the old link is "
       "history, not authority", links.get("C1.M1", {}).get("uri") == NOVEL
       and links["C1.M1"].get("supersedes") == "L:C1.M1#1" and log[-1]["previous_link"]["uri"] == BOOK,
       links.get("C1.M1"))
    history = [h for h in run.state.get("target_selection_history") or [] if h["constraint_id"] == "C1"]
    old = [((h.get("selection") or {}).get("selection") or {}).get("target", {}).get("uri") for h in history]
    ck("C1", "target", "the stale target (ex:Book, from the superseded link) is kept in the target history only; the "
       "current target is ex:Novel, decided by the Selector from the new link",
       old == [BOOK] and run.target("C1") == NOVEL
       and (run.target_selection("C1") or {}).get("selection", {}).get("link_ids") == ["L:C1.M1#2"],
       {"history": old, "current": run.target("C1"), "selection": run.target_selection("C1")})
    ck("C1", "target", "two Selector operations (the reselection is a new decision, never a reuse)",
       len(operations(run, SELECTOR)) == 2 and run.calls(SELECTOR) == 2, operations(run, SELECTOR))
    authorized = run.authorized("C1")
    ck("C1", "grounding", "the Grounder's authority is the new state: authorized {Novel, title}, focus ex:Novel; "
       "ex:Book is not authorized", authorized == {NOVEL, TITLE} and run.focus("C1") == NOVEL, authorized)
    ck("C1", "document", "the final document targets ex:Novel and never the stale ex:Book",
       NOVEL in domain_uris(run) and BOOK not in domain_uris(run), sorted(domain_uris(run)))
    context_only = {e.get("iri") for e in (run._by("ontology_contexts", "C1") or {}).get("entities") or ()} - authorized
    ck("C1", "context", "no Context entity is authority: every authorized term is an active link or the target",
       authorized <= {l["uri"] for l in links.values()} | {run.target("C1")} and not (context_only & authorized),
       sorted(authorized))
    term = [a for a in assumptions(run) if a["kind"] == "TERM"]
    ck("C1", "reviews", "the best effort is a live TERM Assumption and its TERM_MAPPING Review: REVIEW_REQUIRED",
       len(term) == 1 and [r["kind"] for r in reviews(run)] == ["TERM_MAPPING"] and run.status == "REVIEW_REQUIRED",
       {"assumptions": term, "reviews": [r["kind"] for r in reviews(run)], "status": run.status})


def f02_selector_repeat(check):
    ck = Checker(check, "S30-SELECTOR-REPEAT")
    run = build_selector_repeat()
    common(ck, run)
    calls = run.models[SELECTOR].calls
    ops = operations(run, SELECTOR)
    ck("C1", "target", "three Selector operations, three distinct operation ids, each one provider call (no reuse)",
       len(ops) == 3 and len(calls) == 3 and len(of_role(log_of(run), SELECTOR)) == 3, ops)
    ck("C1", "target", "the first and the third Selector inputs are identical (A→B→A over the link state) and both "
       "were asked: a repeated target operation is a necessary decision, not redundant work",
       len(calls) == 3 and calls[0] == calls[2] and calls[0] != calls[1])
    ck("C1", "assumptions", "the superseded best-effort mapping is history only: no live Assumption, no stale "
       "Review; READY over the authoritative revision", not assumptions(run) and assumption_history(run)
       and not reviews(run) and run.status == "READY",
       {"active": assumptions(run), "reviews": [r["kind"] for r in reviews(run)], "status": run.status})
    ck("C1", "target", "every selection in force was ex:Book (history keeps the superseded ones)",
       run.target("C1") == BOOK and len([h for h in run.state.get("target_selection_history") or []
                                         if h["constraint_id"] == "C1"]) == 2,
       run.state.get("target_selection_history"))


def f03_linker_topk(check):
    ck = Checker(check, "S30-LINKER-TOPK")
    run = build_linker_topk()
    common(ck, run)
    linker = of_role(log_of(run), LINKER)
    editor = [r for r in linker if r.get("subject") == "C1.M2"]
    ck("C1", "linker", "the no_link for 'editor' (the term outside the lexical top 5) is an ACCEPTED response, not an "
       "output failure; no linking error", [(r["disposition"], r.get("result")) for r in editor][:1]
       == [("RESPONSE_ACCEPTED", "no_link")] and not run.state.get("ontology_linking_errors"),
       [(r["disposition"], r.get("result")) for r in editor])
    request = next(payload_of(c) for c in run.models[LINKER].calls
                   if (payload_of(c).get("mention") or {}).get("text") == "editor")
    lexical = next((e for e in request.get("candidate_search") or () if e.get("method") == "lexical"), None)
    ck("C1", "linker", "the Linker is told its lexical list is bounded: candidate_search lexical complete=false, "
       "5 of limit 5", lexical == {"method": "lexical", "complete": False, "returned": 5, "limit": 5}, lexical)
    decision = next(d for d in (run.linking_result("C1") or {}).get("decisions") or () if d["mention_id"] == "C1.M2")
    offered = {c["uri"] for c in payload_of(run.models[LINKER].calls[1]).get("candidates") or ()}
    ck("C1", "completion", "the existing completion policy decides: the best effort chooses one SUPPLIED candidate "
       "(no invented URI), recorded automatic_best_effort", decision["decided_by"]["method"] == "automatic_best_effort"
       and decision.get("uri") in offered and decision.get("uri") == iri("editorRole01"), decision)
    term = [a for a in assumptions(run) if a["kind"] == "TERM"]
    ck("C1", "reviews", "a material TERM Assumption and its TERM_MAPPING Review: REVIEW_REQUIRED (Step 25)",
       len(term) == 1 and [r["kind"] for r in reviews(run)] == ["TERM_MAPPING"] and run.status == "REVIEW_REQUIRED",
       {"assumptions": term, "status": run.status})


def f04_context_recovery(check):
    ck = Checker(check, "S30-CONTEXT-RECOVERY")
    run = build_context_recovery()
    common(ck, run)
    inputs = GROUNDER_INPUTS.get("context") or []
    grounder = of_role(log_of(run), GROUNDER)
    ck("C1", "grounding", "two Grounder operations (context rounds 0 and 1), two provider calls: the decision after "
       "new Context is asked again, never reused (Step 29)", len(inputs) == 2 and len(operations(run, GROUNDER)) == 2
       and [r.get("context_round") for r in grounder] == [0, 1] and run.calls(GROUNDER) == 2,
       [(r["operation_id"], r.get("context_round"), r["call_kind"]) for r in grounder])
    expansions = (run._by("ontology_contexts", "C1") or {}).get("expansions") or []
    ck("C1", "context", "one expansion with new evidence", len(expansions) == 1 and expansions[0]["new_fact_ids"]
       and not expansions[0].get("no_new_evidence"), expansions)
    if len(inputs) == 2:
        first, second = ({f["fact_id"] for f in i["evidence"]["facts"]} for i in inputs)
        ids = [f["fact_id"] for f in inputs[1]["evidence"]["facts"]]
        ck("C1", "context", "the second Grounder input sees the new facts; the old ones once each (never duplicated)",
           first < second and set(expansions[0]["new_fact_ids"]) <= second - first and len(ids) == len(set(ids)),
           {"first": sorted(first), "second": sorted(second)})
        ck("C1", "context", "the authorized terms are unchanged by the expansion (Context is evidence, never authority)",
           inputs[0]["authorized_terms"] == inputs[1]["authorized_terms"],
           [t["uri"] for t in inputs[1]["authorized_terms"]])
        evidence = {e.get("iri", e.get("uri")) for e in inputs[1]["evidence"]["entities"]}
        ck("C1", "context", "the new evidence (ex:wrote) reached the Grounder, and is not authorized anywhere",
           iri("wrote") in evidence and iri("wrote") not in run.authorized("C1")
           and iri("wrote") not in domain_uris(run), sorted(evidence))
    ck("C1", "result", "GROUNDED over ex:author; COMPILED_CORE; READY", run.grounding_status("C1") == "GROUNDED"
       and run.generation_mode("C1") == "COMPILED_CORE" and run.status == "READY",
       (run.grounding_status("C1"), run.generation_mode("C1"), run.status))


def f05_context_gap(check):
    for bounded, sid, reason in ((True, "S30-CONTEXT-LIMIT-GAP", "SEARCH_LIMIT_REACHED"),
                                 (False, "S30-CONTEXT-NO-NEW-GAP", "NO_NEW_EVIDENCE")):
        ck = Checker(check, sid)
        run = build_context_gap(bounded)
        common(ck, run)
        expansions = (run._by("ontology_contexts", "C1") or {}).get("expansions") or []
        ck("C1", "context", f"one expansion, no new evidence, truncated={bounded} (the bound left every candidate out"
           if bounded else "one expansion, no new evidence, nothing left out (a complete search)",
           len(expansions) == 1 and expansions[0]["no_new_evidence"] and not expansions[0]["new_fact_ids"]
           and bool(expansions[0].get("truncated")) is bounded, expansions)
        events = (run.state or {}).get("execution_trace") or []  # suspended: no result yet, the state's trace
        decisions = [e.get("provenance") or {} for e in events
                     if e.get("node") == "expand_grounding_context" and e.get("outcome") != "no_constraints"]
        ck("C1", "context", f"the expansion's stop reason is {reason} — SEARCH_LIMIT_REACHED != NO_NEW_EVIDENCE",
           [d.get("stop_reason") for d in decisions] == [reason], decisions)
        inputs = GROUNDER_INPUTS.get("limit" if bounded else "no_new") or []
        marker = (inputs[-1]["evidence"].get("incomplete") if inputs else None) or {}
        ck("C1", "grounding", "the final Grounder input says whether retrieval was bounded: an incomplete marker that "
           "says a missing fact is no evidence of absence (bounded), none for a complete search",
           (bool(marker) and "not evidence that the ontology lacks it" in marker.get("note", "")) if bounded
           else not marker, marker)
        ck("C1", "grounding", "the final attempt is a GAP: SEMANTIC_GAP, the run waits for a person, no Assumption",
           run.grounding_status("C1") == "SEMANTIC_GAP" and run.result is None
           and ((run.state.get("pending_interaction") or {}).get("request") or {}).get("request_type")
           == "clarify_term" and not assumptions(run), (run.grounding_status("C1"), assumptions(run)))


def f06_direct_corrected(check):
    ck = Checker(check, "S30-DIRECT-CORRECTED")
    run = build_direct_corrected()
    common(ck, run)
    nodes = [(e["node"], e["outcome"]) for e in run.events() if e["node"] in ("criticise", "correct",
                                                                              "revalidate_corrected",
                                                                              "reevaluate_corrected_critiques")]
    ck("C1", "critic", "the Critic's semantic decision is REJECTED, then the Corrector, the revalidation and the "
       "re-review APPROVED", nodes == [("criticise", "REJECTED"), ("correct", "CORRECTED"),
                                       ("revalidate_corrected", "VALID"), ("reevaluate_corrected_critiques", "APPROVED")],
       nodes)
    critic = of_role(log_of(run), "critic_review")
    ck("C1", "critic", "...while every Critic model response is RESPONSE_ACCEPTED (REJECTED is a verdict, not a "
       "malformed output); no format retry", critic and all(r["disposition"] == "RESPONSE_ACCEPTED"
                                                            and r["call_kind"] == "INITIAL" for r in critic),
       [(r["disposition"], r["call_kind"]) for r in critic])
    attempts = (details(run).get("recovery") or {}).get("attempts") or []
    ck("C1", "corrector", "one repair round answering the CRITIC (semantic_mismatch); its response accepted",
       [(a["originating_check"], a["reason_code"], a["outcome"]) for a in attempts]
       == [("CRITIC", "semantic_mismatch", "CORRECTED")]
       and [r["disposition"] for r in of_role(log_of(run), "corrector")] == ["RESPONSE_ACCEPTED"], attempts)
    predecessor = artifact_digest(run.state["direct_sparql_synthesis_results"][0]["artifact"])
    corrected = artifact_digest((run.correction("C1") or {}).get("artifact"))
    ck("C1", "integration", "the corrected artifact's digest differs from its predecessor's",
       predecessor and corrected and predecessor != corrected, (predecessor, corrected))
    assert_exact_selected_artifact(ck, run, "C1", "approved_corrected_direct", corrected,
                                   corrected=(run.correction("C1") or {}).get("artifact"))
    shape = run.result.shape if run.result else ""
    ck("C1", "document", "the document holds the corrected query and never the predecessor's",
       QVC_QUERY.split("FILTER NOT EXISTS")[1][:40] in shape and "FILTER(?a != ?b) } }" in shape
       and QVC_COUNTS_ALL not in shape and witness_ok(run.graph(), ["ex:b a ex:Book ; ex:author ex:p1, ex:p2 . "
                                                                    "ex:p1 ex:age 20 . ex:p2 ex:age 30 ."],
                                                      ["ex:b a ex:Book ; ex:author ex:p1, ex:p2 . ex:p1 ex:age 20 . "
                                                       "ex:p2 ex:age 10 ."]))
    seen = [payload_of(c) for c in run.models["corrector"].calls]
    grounding = run.grounding("C1") or {}
    ck("C1", "authority", "the Direct feature, the target and the authorized vocabulary are unchanged through the "
       "Critic and the Corrector", run.direct_feature("C1") == "QUALIFIED_VALUE_COUNT" and run.target("C1") == BOOK
       and set((run.correction("C1") or {}).get("used_iris") or ()) <= set(QVC_IRIS)
       and grounding.get("status") == "DIRECT_SYNTHESIS_REQUIRED" and seen
       and ((run.correction("C1") or {}).get("trace") or {}).get("semantic_authority") == "ADMITTED_DIRECT_CONTRACT",
       (run.direct_feature("C1"), run.target("C1")))
    ck("C1", "result", "READY", run.status == "READY", run.status)


def f07_failed_correction(check):
    ck = Checker(check, "S30-DIRECT-FAILED-CORRECTION")
    run = build_failed_correction()
    common(ck, run)
    correction = run.correction("C1") or {}
    corrector = of_role(log_of(run), "corrector")
    ck("C1", "corrector", "the Corrector's response is ACCEPTED although its candidate fails downstream (Step 28: a "
       "later rejection never rewrites the attempt)", corrector and all(r["disposition"] == "RESPONSE_ACCEPTED"
                                                                        for r in corrector)
       and correction.get("status") == "CORRECTED", [(r["disposition"], r.get("result")) for r in corrector])
    candidate = artifact_digest(correction.get("artifact"))
    predecessor = artifact_digest(run.state["direct_sparql_synthesis_results"][0]["artifact"])
    contribution = run.contribution("C1") or {}
    selection = contribution.get("selection") or {}
    from text2shacl.generation.artifact_lineage import query_sha256
    excluded = [(e["candidate"], e["reason"], e["query_sha256"]) for e in selection.get("excluded") or ()]
    ck("C1", "integration", "the failed candidate is the record's in-force artifact, NOT approved; neither it nor its "
       "predecessor is selected (both excluded: superseded / unapproved); the selected source is the marked HITL "
       "draft (admitted for review only); never READY",
       (run.entry("C1") or {}).get("status") == "NOT_APPROVED" and entry_digest(run, "C1") == candidate != predecessor
       and selection.get("source") == "HITL_DRAFT" and selection_reason(run, "C1") == "admitted_hitl_draft"
       and contribution.get("generation_mode") == "HITL_DRAFT_FALLBACK"
       and excluded == [("GENERATED", "superseded", query_sha256(run.state["direct_sparql_synthesis_results"][0]["artifact"])),
                        ("IN_FORCE", "unapproved", query_sha256(correction.get("artifact")))]
       and run.status == "REVIEW_REQUIRED",
       {"selection": selection, "status": run.status})


def f08_truncated(check):
    ck = Checker(check, "S30-TRUNCATED-RETRY")
    run = build_truncated(False)
    common(ck, run)
    grounder = of_role(log_of(run), GROUNDER)
    ck("C1", "grounding", "the cut reply is TRUNCATED_OUTPUT (finish LENGTH, malformed_json, RETRIED); one bounded "
       "format retry in the same operation decides", [(r["call_kind"], r["disposition"], r["finish"],
                                                       r["rejection_code"], r["retry_disposition"]) for r in grounder]
       == [("INITIAL", "TRUNCATED_OUTPUT", "LENGTH", "malformed_json", "RETRIED"),
           ("FORMAT_RETRY", "RESPONSE_ACCEPTED", "NOT_EXPOSED", None, "NOT_NEEDED")]
       and len({r["operation_id"] for r in grounder}) == 1, grounder)
    ck("C1", "result", "the partial semantics was never accepted: GROUNDED from the retry; COMPILED_CORE; READY",
       run.grounding_status("C1") == "GROUNDED" and run.status == "READY", run.status)
    ck = Checker(check, "S30-TRUNCATED-TERMINAL")
    run = build_truncated(True)
    common(ck, run)
    grounder = of_role(log_of(run), GROUNDER)
    ck("C1", "grounding", "cut twice: the retry limit is reached (RETRY_LIMIT_REACHED); no third call",
       [(r["disposition"], r["retry_disposition"]) for r in grounder]
       == [("TRUNCATED_OUTPUT", "RETRIED"), ("TRUNCATED_OUTPUT", "RETRY_LIMIT_REACHED")], grounder)
    failures = [(f.get("stage"), f.get("error_type")) for f in run.failures("C1")]
    ck("C1", "result", "an explicit operational failure (GROUNDING malformed_json): no grounding, nothing approved, "
       "no Assumption; the only Review is the existing fallback draft's (INTERPRETATION, DRAFT, the deterministic R4 "
       "after R3 refused); never READY", failures == [("GROUNDING", "malformed_json")]
       and run.grounding("C1") is None and not assumptions(run) and not (run.entry("C1") or {}).get("approved")
       and [(r["kind"], r["source_kind"], r["reason_code"]) for r in reviews(run)]
       == [("INTERPRETATION", "DRAFT", "DETERMINISTIC_FALLBACK")] and run.status == "REVIEW_REQUIRED",
       {"failures": failures, "reviews": [(r["kind"], r["source_kind"]) for r in reviews(run)], "status": run.status})


def f09_gap_reviews(check):
    ck = Checker(check, "S30-GAP-NO-ASSUMPTION")
    run = build_gap_alone()
    common(ck, run)
    found = reviews(run)
    ck("C1", "reviews", "a GAP Text2SHACL refused to fill: no Assumption at all; one actionable Review sourced from the gap",
       not assumptions(run) and not assumption_history(run)
       and [(r["kind"], r["source_kind"], r["assumption_ids"]) for r in found]
       == [("UNREPRESENTED_MENTION", "GAP", [])], [(r["kind"], r["source_kind"]) for r in found])
    shown = presentations(run)
    ck("C1", "review_agent", "the ReviewAgent presents it with NO artifact: source NOT_GENERATED, fragment_ids [], "
       "no fabricated SHACL; the document has no shape for C1", [(p["status"], p["source"]["contribution"],
                                                                  p["fragment_ids"], p["fragments"]) for p in shown]
       == [("NO_ARTIFACT", "NOT_GENERATED", [], [])] and not run.shape_iris() and len(run.presenter.calls) == 1
       and run.status == "FAILED", shown)
    ck = Checker(check, "S30-VACUOUS-NATURAL")
    run = build_vacuous_natural()
    common(ck, run)
    gaps = [a.get("gap_id", "") for a in assumptions(run)]
    ck("C1", "target", "a vacuous reading on SUBJECTS_OF ex:author (code-raised VACUOUS_TARGET) in AUTOMATIC: the "
       "target's best effort T2 (ex:author's domain, ex:Book) is a TARGET Assumption, never a silent target",
       [(a["kind"], a["decision"]["target"]["iri"], a["decision"]["target"]["strategy"]) for a in assumptions(run)]
       == [("TARGET", BOOK, "T2")] and all(":VACUOUS_TARGET:" in g for g in gaps), assumptions(run))
    ck("C1", "reviews", "its TARGET_SELECTION Review cites that Assumption; the artifact targets ex:Book; "
       "REVIEW_REQUIRED", [(r["kind"], r["assumption_ids"]) for r in reviews(run)]
       == [("TARGET_SELECTION", [a["assumption_id"] for a in assumptions(run)])]
       and BOOK in domain_uris(run) and run.status == "REVIEW_REQUIRED", [r["kind"] for r in reviews(run)])


def f10_binding(check):
    ck = Checker(check, "S30-BINDING-MUTATED")
    run = build_binding("mutated")
    assert_strict(ck, run)
    contribution = run.contribution("C1") or {}
    error = json.dumps([(run.state or {}).get("integration_result"), run.system_error(),
                        contribution.get("selection"), details(run).get("review_reasons")], default=str)
    ck("C1", "integration", "an approved artifact whose body changed after approval: artifact_identity_mismatch; it "
       "is not selected as approved, no draft substitutes it, never READY",
       "artifact_identity_mismatch" in error and not contribution.get("included") and run.status != "READY"
       and run.calls("hitl_draft_fallback") == 0 and run.body_digest != run.approved,
       {"status": run.status, "contribution": contribution})
    ck = Checker(check, "S30-BINDING-RESERIALIZED")
    run = build_binding("reserialized")
    assert_strict(ck, run)
    ck("C1", "integration", "the same graph rebuilt from its own serialization (new blank node labels): the canonical "
       "digest is identical, the approval still binds it, it is selected, READY, the same document graph",
       run.body_digest == run.approved and entry_digest(run, "C1") == run.approved
       and selection_reason(run, "C1") == "approved_compiled_core" and run.status == "READY"
       and isomorphic(run.graph(), run.document_before),
       {"body": run.body_digest, "approved": run.approved, "status": run.status})


def f11_mixed(check):
    ck = Checker(check, "S30-MIXED-RUN")
    run = build_mixed()
    common(ck, run)
    ck(None, "routes", "each constraint its own outcome: C1 COMPILED_CORE, C2 NO_CONSTRAINT, C3 SEMANTIC_GAP, C4 "
       "SYNTHESIZED_FROM_REQUIREMENT (corrected), C5 COMPILED_CORE",
       [run.grounding_status(c) for c in ("C1", "C2", "C3", "C4", "C5")]
       == ["GROUNDED", "NO_CONSTRAINT", "SEMANTIC_GAP", "DIRECT_SYNTHESIS_REQUIRED", "GROUNDED"]
       and [run.generation_mode(c) for c in ("C1", "C4", "C5")]
       == ["COMPILED_CORE", "SYNTHESIZED_FROM_REQUIREMENT", "COMPILED_CORE"],
       {c: (run.grounding_status(c), run.generation_mode(c)) for c in ("C1", "C2", "C3", "C4", "C5")})
    assert_exact_selected_artifact(ck, run, "C1", "approved_compiled_core")
    assert_exact_selected_artifact(ck, run, "C4", "approved_corrected_direct",
                                   artifact_digest((run.correction("C4") or {}).get("artifact")),
                                   corrected=(run.correction("C4") or {}).get("artifact"))
    assert_exact_selected_artifact(ck, run, "C5", "approved_compiled_core")
    report = run.manifest() or {}
    included = sorted(c for c in ("C1", "C2", "C3", "C4", "C5") if (run.contribution(c) or {}).get("included"))
    ck(None, "integration", "only C1, C4 and C5 contribute: NO_CONSTRAINT (C2) contributes no artifact, the GAP (C3) "
       "nothing; three distinct digests", included == ["C1", "C4", "C5"]
       and report.get("approved_constraint_ids") == ["C1", "C4", "C5"] and report.get("no_constraint_ids") == ["C2"]
       and len({entry_digest(run, c) for c in ("C1", "C4", "C5")}) == 3
       and (run.entry("C2") or {}).get("status") == "NO_CONSTRAINT" and not entry_digest(run, "C2"),
       {"included": included, "approved": report.get("approved_constraint_ids"),
        "no_constraint": report.get("no_constraint_ids")})
    integrated = (run.state.get("integration_result") or {}).get("graph")
    from rdflib import URIRef
    from rdflib.namespace import RDF, SH
    roots = [(run.entry(c) or {}).get("root_shape_iri") for c in ("C1", "C4", "C5")]
    def node_shapes(graph):
        return sorted(str(s) for s in (graph.subjects(RDF.type, SH.NodeShape) if graph is not None else ())
                      if isinstance(s, URIRef))
    # the emitted document names the roots by their public IRIs (composition iri_map).
    iri_map = (run.details.get("document_composition") or {}).get("iri_map") or {}
    public = {iri_map.get(r, r) for r in roots if r}
    stray = [s for s in node_shapes(integrated) if not any(s == r or s.startswith(r + "-") for r in roots if r)] + \
        [s for s in node_shapes(run.graph()) if s not in public]
    ck(None, "integration", "no shape for the NO_CONSTRAINT (C2) nor the GAP (C3) anywhere: the integrated graph "
       "(empty: integration incomplete) and the emitted review document hold only C1/C4/C5 roots, all three present",
       integrated is not None and not stray and public <= set(node_shapes(run.graph())),
       {"stray": stray, "document": node_shapes(run.graph())})
    ck("C4", "critic", "only C4 reaches the Critic and the Corrector (one review, one repair, one re-review)",
       run.calls("critic_cases") == 1 and run.calls("critic_review") == 2 and run.calls("corrector") == 1
       and all(_cid_of(payload_of(c)) in (None, "C4") for c in run.models["corrector"].calls))
    found = [(r["constraint_id"], r["kind"], r["source_kind"], bool(r["assumption_ids"])) for r in reviews(run)]
    ck(None, "reviews", "exactly C3's GAP Review (no Assumption) and C5's TERM_MAPPING Review (its Assumption); none "
       "for C1, C2, C4", found == [("C3", "UNREPRESENTED_MENTION", "GAP", False), ("C5", "TERM_MAPPING", "ASSUMPTION", True)],
       found)
    shown = {p["constraint_id"]: p for p in presentations(run)}
    ck(None, "review_agent", "C3 presented with NO artifact; C5 presented on C5's own artifact (same target and "
       "property as C4, never C4's corrected one)",
       shown.get("C3", {}).get("source", {}).get("contribution") == "NOT_GENERATED"
       and shown.get("C3", {}).get("fragment_ids") == []
       and shown.get("C5", {}).get("source", {}).get("artifact_digest") == entry_digest(run, "C5")
       != entry_digest(run, "C4") and len(run.presenter.calls) == 2,
       {c: p.get("source") for c, p in shown.items()})
    ck(None, "result", "the run status follows the existing aggregation: REVIEW_REQUIRED", run.status == "REVIEW_REQUIRED",
       run.status)
    bare = build_mixed(presenter_model=False)
    ck(None, "review_agent", "the ReviewAgent only presents: the same run without it has the same semantic Reviews, "
       "Assumptions, selected digests, status and document graph",
       [semantic(r) for r in reviews(run)] == [semantic(r) for r in reviews(bare)]
       and assumptions(run) == assumptions(bare) and run.status == bare.status
       and {c: entry_digest(run, c) for c in MIXED_CIDS} == {c: entry_digest(bare, c) for c in MIXED_CIDS}
       and isomorphic(run.graph(), bare.graph()))
    good = ("ex:b a ex:Book ; ex:title 'T' ; ex:author ex:p1, ex:p2 . ex:p1 ex:age 20 . ex:p2 ex:age 30 .")
    ck(None, "document", "the document enforces each contributing sibling alone: a full witness conforms; a missing "
       "title (C1), one adult author (C4), no author (C4, C5) violate",
       witness_ok(run.graph(), [good], [good.replace("ex:title 'T' ; ", ""), good.replace("ex:p2 ex:age 30", "ex:p2 ex:age 10"),
                                        "ex:b a ex:Book ; ex:title 'T' ."]))


def build_call_limit():
    """S30-CALL-LIMIT: two Reviews of one constraint (S25-INDEPENDENT) and a presentation call limit of one."""
    import tests.support.assumptions_reviews_checks as assumptions_reviews_checks
    present = _PRESENT_REVIEWS  # production's function (a wrapper around it still calls it with its defaults)
    defaults = dict(present.__kwdefaults__)
    present.__kwdefaults__["call_limit"] = 1
    try:
        with presenting() as built:
            run = quiet(assumptions_reviews_checks.mapping_and_target)
    finally:
        present.__kwdefaults__.update(defaults)
    run.presenter = built[-1]
    return run


def f12_operational(check):
    ck = Checker(check, "S30-OPERATIONAL-ISOLATION")
    run = build_operational()
    common(ck, run)
    failures = [(f.get("stage"), f.get("error_type")) for f in run.failures()]
    c1 = [(r["disposition"], r["retry_disposition"]) for r in of_role(log_of(run), GROUNDER)
          if r.get("constraint_id") == "C1"]
    ck("C1", "grounding", "C1's backend failure is operational (BACKEND_FAILURE, NOT_RETRYABLE) and only C1's",
       c1 == [("BACKEND_FAILURE", "NOT_RETRYABLE")] and len(run.failures("C1")) == 1 and not run.failures("C2"),
       {"c1": c1, "failures": failures})
    assert_exact_selected_artifact(ck, run, "C2", "approved_compiled_core")
    found = [(r["constraint_id"], r["kind"], r["source_kind"]) for r in reviews(run)]
    ck("C1", "reviews", "an operational failure creates no semantic Assumption; C1's only Review is the existing "
       "fallback draft's (INTERPRETATION, DRAFT); none for C2; the existing aggregation: REVIEW_REQUIRED with the "
       "approved sibling included", not assumptions(run) and found == [("C1", "INTERPRETATION", "DRAFT")]
       and run.status == "REVIEW_REQUIRED" and (run.contribution("C2") or {}).get("included"),
       {"assumptions": assumptions(run), "reviews": found, "status": run.status})
    ck = Checker(check, "S30-BUDGET-EXHAUSTED")
    run = build_budget()
    common(ck, run)
    from text2shacl.runtime.execution_budget import BUDGET_EXHAUSTED
    refused = [(r["role"], r["subject"], r["reason"], r["call_kind"]) for r in refusals_of(run)]
    ck("C1", "budget", "spent before the Grounder: no Grounder call record nor refusal (never attempted: the "
       "orchestrator saw no call left), five call records for five calls; the failure says budget exhausted",
       not of_role(log_of(run), GROUNDER) and len(log_of(run)) == 5
       and not [r for r in refusals_of(run) if r["role"] == GROUNDER]
       and [(f.get("stage"), f.get("error_type")) for f in run.failures()] == [("GROUNDING", BUDGET_EXHAUSTED)],
       [(f.get("stage"), f.get("error_type")) for f in run.failures()])
    ck("C1", "reviews", "budget exhaustion is no semantic decision: no Assumption; the only Review is the existing "
       "deterministic fallback draft's (INTERPRETATION, DRAFT); not READY", not assumptions(run)
       and [(r["kind"], r["source_kind"]) for r in reviews(run)] == [("INTERPRETATION", "DRAFT")]
       and run.status == "REVIEW_REQUIRED", {"reviews": [r["kind"] for r in reviews(run)], "status": run.status})
    ck_limit = Checker(check, "S30-CALL-LIMIT")
    limited = build_call_limit()
    common(ck_limit, limited)
    ck_limit("C1", "review_agent", "two Reviews, call limit 1: one PRESENTED, one CALL_LIMIT with no model attempt — one "
             "ReviewAgent call, one call record, no refusal record (a limit is no call)",
             [p.get("failure_reason") for p in presentations(limited)] == [None, "CALL_LIMIT"]
             and len(limited.presenter.calls) == 1 and len(of_role(log_of(limited), "review_agent")) == 1
             and not refusals_of(limited), [(p["status"], p.get("failure_reason")) for p in presentations(limited)])
    ck("C1", "review_agent", "its presentation is refused by the budget: ONE refusal record (INITIAL, RV:C1:1, "
       "BUDGET_EXHAUSTED), zero ReviewAgent calls (no phantom call), the presentation UNAVAILABLE",
       refused == [("review_agent", "RV:C1:1", "BUDGET_EXHAUSTED", "INITIAL")] and not run.presenter.calls
       and [(p["status"], p.get("failure_reason")) for p in presentations(run)] == [("UNAVAILABLE", "BUDGET_EXHAUSTED")],
       {"refusals": refused, "presentations": [(p["status"], p.get("failure_reason")) for p in presentations(run)]})


def _recovery_common(ck: Checker, run) -> None:
    ck(None, "recover", "the caller's profile is owned by C1 alone (its generated sh:select), no orphan; the public "
       "recover_document resumes (not None)", set(run.findings) == {"C1"} and not run.orphans and run.recovered,
       {"owned": sorted(run.findings), "orphans": len(run.orphans)})
    before = run.before
    ck(None, "recover", "before recovery: C1 TARGET_SELECTION and C2 TERM_MAPPING Reviews, both PRESENTED (2 calls)",
       [(r["constraint_id"], r["kind"]) for r in before["reviews"]]
       == [("C1", "TARGET_SELECTION"), ("C2", "TERM_MAPPING")] and before["calls"] == 2
       and [p["status"] for p in before["presentations"]] == ["PRESENTED", "PRESENTED"],
       [(r["constraint_id"], r["kind"]) for r in before["reviews"]])
    corrected = artifact_digest((run.correction("C1") or {}).get("artifact"))
    ck("C1", "recover", "C1 recovered by one Corrector repair: a new exact identity (≠ before), approved and "
       "selected as approved_corrected_direct", corrected and corrected != before["digests"]["C1"]
       and [r["disposition"] for r in of_role(log_of(run), "corrector")] == ["RESPONSE_ACCEPTED"])
    assert_exact_selected_artifact(ck, run, "C1", "approved_corrected_direct", corrected,
                                   corrected=(run.correction("C1") or {}).get("artifact"))
    assert_exact_selected_artifact(ck, run, "C2", "approved_compiled_core", before["digests"]["C2"])
    from rdflib.namespace import SH
    artifact = (run.correction("C1") or {}).get("artifact") or {}
    selects = [str(o) for o in artifact.get("graph", Graph()).objects(None, SH.select)]
    ck("C1", "recover", "the recovered artifact carries exactly the Corrector's two-line query", selects == [QVC_TWO_LINES],
       selects)
    document = (run.state.get("integration_result") or {}).get("graph")
    remaining = run_caller_profile(document, run.state) if document is not None and len(document) else None
    ck("C1", "recover", "the caller's own profile, rerun on the recovered integrated document: 0 violations (the "
       "violation it reported is repaired, not just the digest changed)", remaining == ({}, []), remaining)
    ck("C2", "recover", "the untouched C2: its validation record and approval binding are exactly those of before",
       run.validation("C2") == before["validations"]["C2"], run.validation("C2"))
    after = reviews(run)
    expected = [semantic(r) for r in before["reviews"]]
    if expected and expected[0]["constraint_id"] == "C1":  # the one change recovery owes: C1's in-force artifact
        expected[0]["materiality"] = {**expected[0]["materiality"], "artifact_digest": corrected}
    ck(None, "reviews", "both semantic Reviews survive with every semantic field unchanged — except C1's materiality, "
       "now bound to its recovered artifact; C2's exactly as before",
       [semantic(r) for r in after] == expected and len(after) == 2,
       [(r["review_id"], [k for k in semantic(r) if semantic(r)[k] != (e or {}).get(k)])
        for r, e in zip(after, expected)])
    firsts = run.presenter.first_requests(before["calls"])
    ck(None, "recover", "current policy (Step 29 LOW_VALUE_DEFERRED, not optimized): the recovery presents EVERY "
       "admitted Review again — one new presentation operation per Review; C2's request identical to its first one",
       [r.get("review_id") for r in firsts] == ["RV:C1:1", "RV:C2:1"] and firsts[1] == before["requests"][1]
       and sorted({r["subject"] for r in of_role(log_of(run)[before["log_len"]:], "review_agent")})
       == ["RV:C1:1", "RV:C2:1"], [r.get("review_id") for r in firsts])
    added = log_of(run)[before["log_len"]:]
    ck(None, "recover", "model work of the recovery: exactly one Corrector call, then the ReviewAgent's; the log goes "
       "on from the run's (prefix preserved)", [r["role"] for r in added if r["role"] != "review_agent"]
       == ["corrector"] and log_of(run)[:before["log_len"]] == before["log"], [r["role"] for r in added])
    ck(None, "result", "status REVIEW_REQUIRED (both Reviews still material)", run.status == "REVIEW_REQUIRED", run.status)


def f13_recover_multi_review(check):
    ck = Checker(check, "S30-RECOVER-MULTI-REVIEW")
    run = build_recover()
    common(ck, run)
    _recovery_common(ck, run)
    shown = {p["constraint_id"]: p for p in presentations(run)}
    ck("C1", "review_agent", "C1's presentation is bound to the RECOVERED artifact (its new digest)",
       shown.get("C1", {}).get("status") == "PRESENTED"
       and shown["C1"]["source"]["artifact_digest"] == entry_digest(run, "C1") != run.before["digests"]["C1"],
       shown.get("C1", {}).get("source"))
    ck("C2", "review_agent", "the unchanged C2's presentation stays on C2's own artifact (never C1's changed one)",
       shown.get("C2", {}).get("status") == "PRESENTED"
       and shown["C2"]["source"]["artifact_digest"] == run.before["digests"]["C2"] != entry_digest(run, "C1"),
       shown.get("C2", {}).get("source"))


def f14_recover_presentation_failure(check):
    ck = Checker(check, "S30-RECOVER-PRESENTATION-FAILURE")
    run = build_recover(fail_after=True)
    common(ck, run)
    _recovery_common(ck, run)
    shown = {p["constraint_id"]: p for p in presentations(run)}
    ck("C1", "review_agent", "C1's presentation fails after recovery (unusable replies): UNAVAILABLE, no fragment",
       shown.get("C1", {}).get("status") == "UNAVAILABLE" and not shown["C1"].get("fragment_ids"),
       shown.get("C1"))
    ck("C2", "review_agent", "C2's presentation is unaffected: PRESENTED on its own artifact",
       shown.get("C2", {}).get("status") == "PRESENTED"
       and shown["C2"]["source"]["artifact_digest"] == run.before["digests"]["C2"], shown.get("C2"))
    ref = build_recover()
    ck(None, "reviews", "the semantic recovery outcome is the one of the successful presentation run: the same "
       "Reviews' semantics, the same selected digests, the same status, the same document graph",
       [semantic(r) for r in reviews(run)] == [semantic(r) for r in reviews(ref)]
       and {c: entry_digest(run, c) for c in ("C1", "C2")} == {c: entry_digest(ref, c) for c in ("C1", "C2")}
       and run.status == ref.status and isomorphic(run.graph(), ref.graph()))


def f15_resume(check):
    ck = Checker(check, "S30-RESUME-REVIEW")
    run = build_resume()
    common(ck, run)
    suspended = run.suspended
    ck(None, "suspend", "before the answer: suspended on C2's target (choose_target), no result, no Review "
       "presented", suspended["result"] is None and suspended["presenter_calls"] == 0
       and ((suspended["state"].get("pending_interaction") or {}).get("request") or {}).get("request_type")
       == "choose_target")
    log = log_of(run)
    pre = suspended["log"]
    ck(None, "resume", "the pre-resume call log is preserved exactly; the resumed work continues its sequence",
       log[:len(pre)] == pre and [r["seq"] for r in log[len(pre):]] == list(range(len(pre) + 1, len(log) + 1)),
       {"pre": len(pre), "after": len(log)})
    old_ids = {(r["operation_id"], r["operation_attempt"]) for r in pre}
    new = log[len(pre):]
    ck(None, "resume", "the recomputed operations are visibly distinct (new operation identities; no pre-resume "
       "attempt duplicated)", new and not ({(r["operation_id"], r["operation_attempt"]) for r in new} & old_ids)
       and sorted(r["role"] for r in new) == [GROUNDER, GROUNDER],
       [(r["role"], r["operation_id"]) for r in new])
    target = [a for a in assumptions(run) if a["kind"] == "TARGET"]
    ck("C2", "assumptions", "the declined choice: automatic completion settles C2's target by best effort (one live "
       "TARGET Assumption, material)", len(target) == 1 and target[0]["constraint_id"] == "C2"
       and run.target("C2") == target[0]["decision"]["target"]["iri"], target)
    # (2026-11-26, deliberate contract change): a decline is "I don't
    # know", a delegation: C2's best-effort target is kept as an internal Assumption (USER_DELEGATED), so after the
    # resume no Review is admitted, none is presented, and the ReviewAgent is not called.
    delegated = [d for d in (details(run).get("uncertainty_policy") or {}).get("decisions") or ()
                 if d["constraint_id"] == "C2" and d["kind"] == "TARGET_SELECTION"]
    ck(None, "reviews", "Reviews recomputed after the answer: none — the declined choice is delegated, C2's "
       "best-effort target kept as an internal Assumption (USER_DELEGATED); no ReviewAgent call",
       reviews(run) == [] and len(run.presenter.calls) == 0 and not of_role(log, "review_agent")
       and [d["reason"] for d in delegated] == ["USER_DELEGATED"],
       [(r["constraint_id"], r["kind"]) for r in reviews(run)])
    shown = presentations(run)
    ck("C2", "review_agent", "nothing to present after the delegation; C1 and C2 keep their own distinct approved "
       "artifacts", shown == [] and entry_digest(run, "C2") != entry_digest(run, "C1"),
       [(p["status"], p["source"]) for p in shown])
    assert_exact_selected_artifact(ck, run, "C1", "approved_compiled_core")
    assert_exact_selected_artifact(ck, run, "C2", "approved_compiled_core")
    stale = build_resume(stale_review=True)
    ck(None, "reviews", "FAULT_INJECTION (persisted-state mutation): a stale admitted Review planted in the persisted "
       "state never survives the resume — the recomputed set is empty (the decline delegated C2's target), no "
       "presentation", reviews(stale) == [] and len(stale.presenter.calls) == 0 and not stale.strict_problems(),
       [(r["constraint_id"], r["kind"]) for r in reviews(stale)])
    ck(None, "result", "READY with one provisional decision (C2's delegated best-effort target): no human Review is "
       "pending", run.status == "READY" and details(run).get("provisional_decisions") == 1, run.status)


def f16_reuse_scope(check):
    """scopes across resumes: ONE persisted suspended state resumed twice, by two fresh systems (a retried
    resume). The second resume inspects the very same SPARQL texts the first one did: it must compute them again
    (its own scope), never reuse the first resume's results. Natural suspensions (target / term questions) come
    before any generation, so the suspended run itself has no inspection to carry over (asserted)."""
    ck = Checker(check, "S30-REUSE-SCOPE")
    from text2shacl.runtime import exact_reuse as ER
    from text2shacl.runtime.human_interaction import DECLINE
    from tests.support.expected_pipeline_corpus import _persisted
    from tests.support.expected_pipeline_scenarios import LOAN_COMPARISON, LOAN_TEXT
    import tests.support.redundancy_checks as redundancy_checks
    from tests.support.regression_fingerprint import functional
    scopes, original = [], ER.run_scope

    @contextlib.contextmanager
    def watched():
        with original() as scope:
            scopes.append(scope)
            yield scope
    runs, parses = [], []
    ER.run_scope = watched
    try:
        first = _hitl_two(loan=True)
        quiet(first.run)
        pending = (first.state.get("pending_interaction") or {}).get("request") or {}
        snapshot = _persisted(first.state)
        answer = {"interaction_id": pending.get("interaction_id"), "action": DECLINE, "option_id": None, "note": None}
        for n in range(2):
            run = first if n == 0 else with_presenter(E2E(f"{LOAN_TEXT} {AMBIGUOUS_ISBN}",
                                                          system_options={"interaction_mode": "hitl"}))
            run.ground("C1", LOAN_COMPARISON, label="after_resume", key=_for("C1"))
            run.ground("C2", min_count("isbn"), label="after_resume", key=_for("C2"))
            if n == 1:
                run.system = run.build()
                run.log_offset = len(snapshot.get("model_call_log") or [])
            with redundancy_checks.parse_attribution() as calls:
                run.result, run.state = quiet(lambda: run.system.resume_with_interaction(copy.copy(snapshot), answer))
            parses.append(sorted((name, query) for name, query, parsed in calls if parsed))
            runs.append(run)
    finally:
        ER.run_scope = original
    for run in runs:
        common(ck, run)
    stats = [s.stats() for s in scopes]
    ck(None, "reuse", "three runs (the suspension, two resumes of the one snapshot), three distinct scopes; none open "
       "afterwards", len(scopes) == 3 and len({id(s) for s in scopes}) == 3 and ER.current_scope() is None, len(scopes))
    ck(None, "reuse", "the suspended run inspected no SPARQL (nothing to carry over)",
       not any(stats[0].get(k) for k in ("hits", "misses", "uncached")), stats[0])
    ck(None, "reuse", "the second resume parses exactly the texts the first one parsed (computed again in its own "
       "scope, never the first resume's results); each reuses only within itself, identically",
       parses[0] and parses[0] == parses[1] and stats[1] == stats[2] and sum(stats[1]["hits"].values()) > 0
       and sum(stats[2]["misses"].values()) > 0, {"parses": [len(p) for p in parses], "stats": stats[1:]})
    fa, fb = (functional(r) for r in runs)
    ck(None, "reuse", "the two resumed runs are functionally identical (Step 29 functional fingerprint)",
       fa == fb, [k for k in fa if fa[k] != fb.get(k)])
    for run in runs:
        assert_exact_selected_artifact(ck, run, "C1", "approved_compiled_sparql")
    import dataclasses
    import types
    changed = dataclasses.replace(runs[0].result, shape=(runs[0].result.shape or "") + "\n<urn:x> <urn:y> <urn:z> .\n")
    other = functional(types.SimpleNamespace(result=changed, state=runs[0].state, exception=None))
    ck(None, "reuse", "the fingerprint is not blind: a changed document makes it differ (document and total)",
       other["document"] != fa["document"] and other["functional_fingerprint"] != fa["functional_fingerprint"])


def f17_corrector_repeat(check):
    ck = Checker(check, "S30-CORRECTOR-REPEAT")
    run = build_corrector_repeat()
    common(ck, run)
    attempts = (details(run).get("recovery") or {}).get("attempts") or []
    ck("C1", "corrector", "two deliberate rounds over identical input (no progress rule): FAILED, then CORRECTED",
       [a["outcome"] for a in attempts] == ["FAILED", "CORRECTED"] and len(operations(run, "corrector")) == 2
       and run.models["corrector"].calls[0] == run.models["corrector"].calls[1], attempts)
    assert_exact_selected_artifact(ck, run, "C1", "approved_corrected_direct",
                                   artifact_digest((run.correction("C1") or {}).get("artifact")),
                                   corrected=(run.correction("C1") or {}).get("artifact"))
    ck("C1", "result", "the second round's repair is the document's (READY)", run.status == "READY", run.status)


# -- f18: S30-Q1 — process-independent blank-node names in SHACL-profile findings ----------------------------------------

Q1_DATA = """@prefix sh: <http://www.w3.org/ns/shacl#> . @prefix ex: <http://example.org/e2e#> .
<http://example.org/e2e-shapes/R1-C1> a sh:NodeShape ; sh:targetClass ex:Book ;
  sh:property [ sh:path ex:author ; sh:minCount 50 ] , [ sh:path ex:title ; sh:minCount 60 ] .
"""
Q1_PROFILE = """@prefix sh: <http://www.w3.org/ns/shacl#> .
<urn:rules#SmallMin> a sh:NodeShape ; sh:targetSubjectsOf sh:minCount ;
  sh:property [ sh:path sh:minCount ; sh:maxInclusive 10 ] .
"""
Q1_ROOT = "http://example.org/e2e-shapes/R1-C1"


def _q1_profile():
    import hashlib
    from text2shacl.shacl.profiles import effective_profiles
    return effective_profiles(False, [("rules/p.ttl", Q1_PROFILE, hashlib.sha256(Q1_PROFILE.encode()).hexdigest())])


def _q1_findings(graph):
    from text2shacl.shacl.profiles import profile_report, public, run_profiles
    results = run_profiles(graph, _q1_profile())
    report = profile_report(graph, Q1_ROOT, _q1_profile(), results=results, implementation="CORE")
    return [public(r) for r in results], report


def _reparsed_reversed(graph):
    """The same RDF graph rebuilt with fresh blank nodes, its triples added in reverse order."""
    import re
    lines = [line for line in reversed(sorted(graph.serialize(format="nt").splitlines())) if line.strip()]
    renamed = re.sub(r"_:([A-Za-z0-9]+)", r"_:reparsed\1", "\n".join(lines))  # other raw labels, one parse
    return Graph().parse(data=renamed, format="nt")


RAW_BLANK = r"_:(?!c[0-9a-f]{64}\b)[A-Za-z0-9]+"


def f18_q1_canonical_blank_nodes(check):
    import re
    import subprocess
    from rdflib import BNode, Literal, URIRef
    from rdflib.namespace import SH
    from text2shacl.shacl.profiles import canonical_blank_label
    ck = Checker(check, "S30-Q1")
    graph = Graph().parse(data=Q1_DATA, format="turtle")
    before, digest_before, size_before = copy.deepcopy(graph), artifact_digest({"graph": graph}), len(graph)
    results, report = _q1_findings(graph)
    text = json.dumps([results, report], sort_keys=True, default=str)
    labels = [r["focus_node"] for r in results]
    ck(None, "S30-Q1-C", "two anonymous property shapes violating the profile stay two distinct canonical names "
       "(never one placeholder); the anonymous profile shape too", len(results) == 2 and len(set(labels)) == 2
       and all(re.fullmatch(r"_:c[0-9a-f]{64}", x or "") for x in labels + [r["source_shape"] for r in results]),
       labels)
    ck(None, "S30-Q1-A", "no raw rdflib blank-node label anywhere in the findings, the verdict or its fragments",
       not re.search(RAW_BLANK, text), re.findall(RAW_BLANK, text)[:3])
    ck(None, "S30-Q1-G", "the verdict itself is unchanged by naming: two Violations (MaxInclusive), FAIL "
       "(repairable for CORE), each fragment naming its focus by the same canonical name",
       [r["severity"] for r in results] == ["Violation", "Violation"]
       and {r["component"] for r in results} == {str(SH.MaxInclusiveConstraintComponent)}
       and report["status"] == "FAIL" and len(report["violations"]) == 2
       and all(any(v["focus_node"] in line for line in v["fragment"]) for v in report["violations"]),
       report["status"])
    other = _reparsed_reversed(graph)
    raw = {str(n) for t in graph for n in t if isinstance(n, BNode)}
    raw_other = {str(n) for t in other for n in t if isinstance(n, BNode)}
    again, report_again = _q1_findings(other)
    ck(None, "S30-Q1-D", "the same graph reparsed (different raw labels, triples in reverse order): identical "
       "findings and verdict", raw and raw_other and not (raw & raw_other) and again == results
       and report_again["violations"] == report["violations"], [r["focus_node"] for r in again])
    changed = Graph().parse(data=Q1_DATA.replace("sh:minCount 50", "sh:minCount 51"), format="turtle")
    after, _ = _q1_findings(changed)
    by_path = {r["value"]: r["focus_node"] for r in results}
    by_path_changed = {r["value"]: r["focus_node"] for r in after}
    ck(None, "S30-Q1-E", "a genuinely different anonymous structure gets a different name; the untouched one keeps its "
       "name", by_path.get("50") and by_path.get("50") != by_path_changed.get("51")
       and by_path.get("60") == by_path_changed.get("60"), {"before": by_path, "after": by_path_changed})
    ck(None, "S30-Q1-F", "naming never changes the graph: isomorphic, same size, same artifact_digest",
       isomorphic(graph, before) and len(graph) == size_before and artifact_digest({"graph": graph}) == digest_before)
    # The same name whichever graph describes the node: the report's pySHACL copy (source_shape) and the profile's own
    # parse give the anonymous profile shape one name.
    profile_graph = Graph().parse(data=Q1_PROFILE, format="turtle")
    shape = next(o for o in profile_graph.objects(URIRef("urn:rules#SmallMin"), SH.property))
    ck(None, "S30-Q1-C", "the source shape's name is the one its own profile graph gives it (structure, not origin)",
       {r["source_shape"] for r in results} == {canonical_blank_label(profile_graph, shape)})
    run = build_recover()
    common(ck, run)
    finding = payload_of(run.models["corrector"].calls[0]).get("shacl_profile_findings") or {}
    layout = Graph().parse(data=TWO_LINE_SELECT, format="turtle")
    layout_shape = next(o for o in layout.objects(URIRef("urn:rules#Layout"), SH.property))
    ck("C1", "S30-Q1-G", "E2E: the Corrector's profile finding names the caller's anonymous profile shape canonically; "
       "one Corrector call, accepted, the recovery as before", [v.get("source_shape") for v in finding.get("violations") or ()]
       == [canonical_blank_label(layout, layout_shape)] and len(run.models["corrector"].calls) == 1
       and [r["disposition"] for r in of_role(log_of(run), "corrector")] == ["RESPONSE_ACCEPTED"]
       and run.recovered and selection_reason(run, "C1") == "approved_corrected_direct"
       and not re.search(RAW_BLANK, json.dumps(payload_of(run.models["corrector"].calls[0]))),
       finding.get("violations"))
    # S30-Q1-A / -B: fresh interpreters (PYTHONHASHSEED 0 and 1337) compare the REAL values — unmasked. An active
    # mutation (``S30_ACTIVE_MUTATION``) is applied in the children too.
    script = os.path.join(REPO, "tests", "support", "profile_process_probe.py")
    outs = []
    for seed in ("0", "1337"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "DATABRICKS_BASE_URL": "", "DATABRICKS_TOKEN": "", "HF_TOKEN": "",
               "HUGGINGFACEHUB_API_TOKEN": "", "HF_HUB_OFFLINE": "1"}
        done = subprocess.run([sys.executable, "-B", script, "--child"], cwd=REPO, env=env, capture_output=True,
                              text=True)
        outs.append(json.loads(done.stdout.strip().splitlines()[-1]) if done.returncode == 0 else
                    {"error": done.stderr[-500:]})
    a, b = outs
    ck(None, "S30-Q1-A", "two fresh processes: identical structured profile finding, Corrector model-facing input "
       "and trace input_sha256 (no masking)", "error" not in a and "error" not in b
       and a["recover"]["profile_finding"] == b["recover"]["profile_finding"]
       and a["recover"]["corrector_input_sha256"] == b["recover"]["corrector_input_sha256"]
       and a["recover"]["trace_input_sha256"] == b["recover"]["trace_input_sha256"],
       [o.get("error") or o["recover"]["trace_input_sha256"] for o in outs])
    ck(None, "S30-Q1-B", "PYTHONHASHSEED 0 vs 1337: identical unit findings and verdict",
       "error" not in a and "error" not in b and a["unit"] == b["unit"])
    _ = Literal


GROUPS = {"f01": f01_link_revision_target, "f02": f02_selector_repeat, "f03": f03_linker_topk,
          "f04": f04_context_recovery, "f05": f05_context_gap, "f06": f06_direct_corrected,
          "f07": f07_failed_correction, "f08": f08_truncated, "f09": f09_gap_reviews, "f10": f10_binding,
          "f11": f11_mixed, "f12": f12_operational, "f13": f13_recover_multi_review,
          "f14": f14_recover_presentation_failure, "f15": f15_resume, "f16": f16_reuse_scope,
          "f17": f17_corrector_repeat, "f18": f18_q1_canonical_blank_nodes}


def run_groups(check, only=None) -> None:
    unknown = sorted(set(only or ()) - set(GROUPS))
    if unknown:
        raise ValueError(f"unknown focused regression group(s): {', '.join(unknown)}")
    for name, group in GROUPS.items():
        if only and name not in only:
            continue
        try:
            group(check)
        except Exception as exc:  # noqa: BLE001 - a crash is a failing check that names its group
            check(f"{name}: crashed ({type(exc).__name__}: {exc})", False)


# -- the determinism projection ---------------------------------------------------------------------------------------

PROJECTED = {"S30-LINK-REVISION-TARGET": build_link_revision_target, "S30-CONTEXT-RECOVERY": build_context_recovery,
             "S30-CONTEXT-LIMIT-GAP": lambda: build_context_gap(True), "S30-DIRECT-CORRECTED": build_direct_corrected,
             "S30-MIXED-RUN": build_mixed, "S30-RECOVER-MULTI-REVIEW": build_recover,
             "S30-RECOVER-PRESENTATION-FAILURE": lambda: build_recover(True), "S30-RESUME-REVIEW": build_resume,
             "S30-TRUNCATED-TERMINAL": lambda: build_truncated(True)}


def projection() -> dict:
    """What must not depend on the hash seed: semantic outputs, digests, graphs, Reviews, Assumptions, status,
    operation identities, presentation fragments, and the functional fingerprint."""
    from tests.support.regression_fingerprint import functional
    out = {}
    for sid, build in PROJECTED.items():
        run = build()
        corrector_inputs = [json.dumps(payload_of(c), sort_keys=True, default=str)  # as sent: never normalized
                            for c in (run.models["corrector"].calls if hasattr(run, "models") else ())]
        cids = [c["constraint_id"] for c in run.constraints()]
        out[sid] = {
            "status": run.status,
            "groundings": {c: run.grounding_status(c) for c in cids},
            "routes": {c: list(run.route(c)) for c in cids},
            "digests": {c: entry_digest(run, c) for c in cids},
            "graph": graph_digest(run.graph()) if run.result is not None and run.result.shape else None,
            "reviews": [semantic(r) for r in reviews(run)],
            "assumptions": assumptions(run),
            "operations": [(r["role"], r["operation_id"], r["operation_attempt"]) for r in log_of(run)],
            "fragments": [(p["review_id"], p["status"], p["fragment_ids"], [f.get("text") for f in p["fragments"]])
                          for p in presentations(run)],
            "functional": functional(run)["functional_fingerprint"],
            "corrector_inputs": corrector_inputs,
        }
    return out


__all__ = ["GROUPS", "run_groups", "projection", "PROJECTED"]
_ = (BASE, select_uri, Optional)
