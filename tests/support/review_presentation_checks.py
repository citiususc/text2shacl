"""The ReviewAgent as a presentation service for already-admitted Reviews (test-only).

The corpus reuses the canonical runs (assumptions_reviews_checks)
and the corpus, run through the REAL orchestration with a scripted ``review_agent`` model (``Presenter``) that
reads the real request it answers; plus a few scenarios (sibling isolation, corrected Direct with a target
Review, a baseline configured beside a Review) and service-level fixtures over real artifacts (nested logical shape,
CLOSED shape, IRI list heads, blank-node relabelling). Each ``g*`` group checks one part of the contract.

No live model: every reply is scripted. Nothing here reads gold, reference SHACL or data.
"""

from __future__ import annotations
from tests.support.paths import ROOT as TEST_ROOT

import contextlib

import copy
import hashlib
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from langchain_core.messages import AIMessage  # noqa: E402
from rdflib import BNode, Graph, Literal, RDF, SH, URIRef  # noqa: E402

import tests.support.assumptions_reviews_checks as assumptions_reviews_checks_module  # noqa: E402
from tests.support.expected_pipeline_harness import (  # noqa: E402
    CLASS, E2E, PROPERTY, _cid_of, graph_digest, iri, no_target)
from tests.support.expected_pipeline_scenarios import (  # noqa: E402
    EDITOR_NOMINATED,
    AGE, AUTHOR, BOOK, QVC_COUNTS_ALL, QVC_QUERY, min_count, qualified_count, term_gap)
from tests.support.expected_pipeline_corpus import (  # noqa: E402
    EDITOR_TERMS, EDITOR_TEXT, _best_effort_choice, _is_best_effort)

PROMPT_VERSION = "review-agent-prompt/3"
INTERNAL_ID = re.compile(r"\bRV:|\bSA:|\bAI:|\bLR:\d|\bA:[0-9a-f]{6}|\bF\d+\b|\b[A-Z]{2,}(?:_[A-Z0-9]+)+\b|"
                         r"\b(?:semantic_ir|artifact_digest|issue_key|review_id|fragment_id)\b")
SEMANTIC = ("review_id", "constraint_id", "kind", "params", "anchors", "anchors_total", "source_kind", "assumption_ids",
            "reason_code", "subject", "materiality", "sources", "issue_key")


def _quiet(build):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return build()


# -- the scripted ReviewAgent model ------------------------------------------------------------------------------------

def request_of(messages) -> dict:
    """The ReviewAgent request a call carries: the JSON after "INPUT\\n" in the first message that has one."""
    for message in messages:
        content = message["content"] if isinstance(message, dict) else getattr(message, "content", "")
        if isinstance(content, str) and "INPUT\n" in content:
            try:
                return json.loads(content.split("INPUT\n", 1)[1])
            except ValueError:
                return {}
    return {}


def _label(term) -> str:
    return (term or {}).get("label") or str((term or {}).get("iri") or "").rsplit("#", 1)[-1] or "this term"


def faithful_comment(request) -> str:
    """A short, specific, user-facing comment written only from the request's own facts (no IRI, no internal id)."""
    review = request.get("review") or {}
    kind, params = review.get("kind"), review.get("params") or {}
    if kind == "TERM_MAPPING":
        mention = (params.get("mention") or {}).get("text")
        subject = f'"{mention}"' if mention else "this constraint"
        return f"Please confirm that {subject} should be mapped to {_label(params.get('selected_term'))} here."
    if kind == "TARGET_SELECTION":
        return f"Please confirm that this constraint should apply to every {_label(params.get('target'))}."
    if kind == "VALUE_ASSUMPTION":
        value = (params.get("value") or {}).get("lexical_form")
        return f"The value {value} was assumed for this constraint; please confirm it or give the intended value."
    if kind == "UNREPRESENTED_MENTION":
        mention = (params.get("mention") or {}).get("text") or "part of the requirement"
        return f'"{mention}" could not be represented in this constraint; please confirm how it should be handled.'
    if kind == "INTERPRETATION":
        return "Please confirm that this shape matches the intended meaning of the requirement."
    return "Please check this part of the constraint against the requirement."


def faithful(request, attempt):
    fragments = request.get("fragments") or []
    return {"review_id": request.get("review_id"),
            "fragment_ids": [fragments[0]["fragment_id"]] if fragments else [],
            "comment": faithful_comment(request)}


class Presenter:
    """The ``review_agent`` model: ``policy(request, attempt)`` -> a dict (sent as JSON), a str (sent raw) or an
    Exception (raised). ``attempt`` is 1 for a first call, 2 for its format retry."""

    def __init__(self, policy=faithful):
        self.policy, self.calls, self.requests = policy, [], []

    def invoke(self, messages, *args, **kwargs):
        messages = list(messages)
        self.calls.append(messages)
        request = request_of(messages)
        self.requests.append(request)
        attempt = 1 + sum(1 for m in messages if isinstance(m, AIMessage))
        reply = self.policy(request, attempt)
        if isinstance(reply, Exception):
            raise reply
        return AIMessage(content=reply if isinstance(reply, str) else json.dumps(reply))

    def first_requests(self, start=0):
        return [r for r, m in list(zip(self.requests, self.calls))[start:] if not any(isinstance(x, AIMessage) for x in m)]

    def unused(self):  # the E2E strict gate: a policy model has no queue of expected replies
        return []


@contextlib.contextmanager
def presenting(policy=faithful):
    """Every E2E run built inside gets ``models["review_agent"] = Presenter(policy)`` (the production resolution of the
    role; nothing else of the run changes). Yields the list of presenters, one per run, in build order."""
    import tests.support.workflow as s
    built, original, original_init = [], E2E.build, s.Run.__init__

    def build(self):
        presenter = Presenter(policy)
        self.models["review_agent"] = presenter
        self.presenter = presenter
        built.append(presenter)
        # (2026-11-26): production presents the templated kinds without the
        # ReviewAgent; this seam exists to exercise the ReviewAgent, so its runs present every Review through it.
        self.system_options.setdefault("review_presentation", "MODEL")
        return original(self)

    def init(self, *args, **kwargs):  # the pipeline harness (S25-IMMATERIAL, S25-UNLINKED)
        original_init(self, *args, **kwargs)
        presenter = Presenter(policy)
        self.models["review_agent"] = presenter
        built.append(presenter)
    E2E.build, s.Run.__init__ = build, init
    try:
        yield built
    finally:
        E2E.build, s.Run.__init__ = original, original_init


@contextlib.contextmanager
def capturing_runs():
    """The harness runs built inside (a ``_completion_wrap`` view keeps no system: it is attached back)."""
    import tests.support.workflow as s
    runs, original_init = [], s.Run.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        runs.append(self)
    s.Run.__init__ = init
    try:
        yield runs
    finally:
        s.Run.__init__ = original_init


def _attach(run, runs):
    if not hasattr(run, "system") and runs:
        run.system = runs[-1].system
    return run


# -- scenarios --------------------------------------------------------------------------------------------------------

def sibling_isolation():
    """Two constraints sharing target ex:Book and path ex:author: C1 authoritative (no Review), C2 a best-effort
    mapping of "editor" to ex:author (one TERM_MAPPING Review)."""
    texts = ["Every Book must have an author.", EDITOR_TEXT]
    run = E2E(" ".join(texts)).decompose(*texts)
    run.linking("C1", [("Book", CLASS, BOOK), ("author", PROPERTY, AUTHOR)]).select("C1", BOOK)
    run.linking("C2", EDITOR_TERMS).select("C2", BOOK)
    run.ground("C1", min_count("author"), key=lambda d: _cid_of(d) == "C1")
    run.ground("C2", term_gap("C2.M2", nominate=EDITOR_NOMINATED), key=lambda d: _cid_of(d) == "C2")  # The nomination is the best effort's evidence (expected_pipeline_scenarios.term_gap)
    run.expect("ontology_linker", "C2:best_effort", _best_effort_choice, key=_is_best_effort)
    run.ground("C2", min_count("author"), label="reground", key=lambda d: _cid_of(d) == "C2")
    return run.run()


DIRECT_TARGET_TEXT = "Every Book or Magazine must have more than one author whose age is over 18."


def corrected_direct_target():
    """A Direct QUALIFIED_VALUE_COUNT corrected by the Corrector (the selected artifact is the corrected one), on a
    best-effort target (Book or Magazine): one TARGET_SELECTION Review on the corrected Direct artifact."""
    from tests.support.expected_pipeline_scenarios import corrector_reply, critic_cases, critic_review, direct_reply
    run = E2E(DIRECT_TARGET_TEXT).decompose(DIRECT_TARGET_TEXT)
    run.linking("C1", [("Book", CLASS, BOOK), ("Magazine", CLASS, iri("Magazine")), ("author", PROPERTY, AUTHOR),
                       ("age", PROPERTY, AGE)])
    run.expect("ontology_target_selector", "C1:target", no_target("ambiguous_focus"), cid="C1")
    run.ground("C1", qualified_count())
    run.expect("direct_synthesizer", "C1:synthesize", direct_reply(QVC_COUNTS_ALL), cid="C1")
    run.expect("critic_cases", "C1:cases", critic_cases, cid="C1")
    run.expect("critic_review", "C1:review", critic_review(), cid="C1")
    run.expect("corrector", "C1:correct", corrector_reply(QVC_QUERY), cid="C1")
    return run.run()




def value_assumption(model=None):
    """S25-VALUE (pipeline harness) with the ReviewAgent model given."""
    import tests.integration.workflows.test_semantic_completion_pipeline as p
    import tests.support.workflow as s
    from tests.support.workflow import Run
    run = Run(p.book("Every Book must have an adequate number of pages.", ("pages", "PROPERTY", s.PAGES, s.DATATYPE)),
              ontology=p.EXTRA, grounder=[p.value_gap("adequate"), lambda m: p.compared(m, "100")])
    if model is not None:
        run.models["review_agent"] = model
    p.execute(run)
    return assumptions_reviews_checks_module._completion_wrap(run), run


def corpus(sid):
    return assumptions_reviews_checks_module._corpus(sid)


# canonical scenarios + corpus scenarios + scenarios, all E2E-harness builds.
BUILDERS = {**{sid: assumptions_reviews_checks_module.BUILDERS[sid] for sid in assumptions_reviews_checks_module.BUILDERS if sid != "S25-VALUE"},
            "E2E-33": lambda: corpus("E2E-33"), "E2E-02": lambda: corpus("E2E-02"),
            "P26-SIBLING": sibling_isolation, "P26-DIRECT-TARGET": corrected_direct_target}
PRESENTED, ABSENT = {}, {}


def presented(sid, policy=faithful):
    """The scenario run with a scripted ReviewAgent (``faithful`` unless a policy is given; non-default policies are
    never cached)."""
    if policy is faithful and sid in PRESENTED:
        return PRESENTED[sid]
    with capturing_runs() as runs, presenting(policy) as built:
        run = _attach(_quiet(BUILDERS[sid]), runs)
    run.presenter = built[-1] if built else Presenter(policy)
    if policy is faithful:
        PRESENTED[sid] = run
    return run


def absent(sid):
    """The scenario run with no ReviewAgent model at all (the baseline behaviour)."""
    if sid not in ABSENT:
        with capturing_runs() as runs:
            ABSENT[sid] = _attach(_quiet(BUILDERS[sid]), runs)
    return ABSENT[sid]


# -- views ------------------------------------------------------------------------------------------------------------

def reviews(run):
    return list(((run.result.details if run.result else {}) or {}).get("reviews") or [])


def presentations(run):
    return list(((run.result.details if run.result else {}) or {}).get("review_presentations") or [])


def audit(run):
    return ((run.result.details if run.result else {}) or {}).get("review_audit") or {}


def call_log(run, role=None):
    log = ((run.result.details if run.result else {}) or {}).get("model_call_log") or []
    return [c for c in log if role is None or c.get("role") == role]


def semantic(review) -> dict:
    return {k: copy.deepcopy(review.get(k)) for k in SEMANTIC}


def resumed_from(run) -> int:
    """How many ReviewAgent calls the run made before a resume (``resume_at`` keeps the call log going): the calls of
    the final run are the presenter's after that many."""
    before = getattr(run, "before_resume", None)
    if not before or before[0] is None:
        return 0
    return len([c for c in (before[0].details or {}).get("model_call_log") or () if c.get("role") == "review_agent"])


def own_calls(run):
    return run.presenter.calls[resumed_from(run):]


def own_requests(run):
    return run.presenter.first_requests(resumed_from(run))


def composition(run):
    review = run.system._review(run.state, False, "", False)
    return review["items"], review["graphs"], review["prefixes"]


def labels_without_review_agent(run):
    return [label for label in run.labels() if not label.startswith("review_agent:")]


def product_projection(run) -> dict:
    """Everything must not change: the semantic projection (links, targets, groundings and IR, routes,
    modes, selected digests, integrated graph, drafts) without the ReviewAgent's own calls, plus the status, the
    document bytes, every Review's semantic fields, the Assumptions and their history, the review audit's admission
    record, and every contribution."""
    if hasattr(run, "route"):
        projection = assumptions_reviews_checks_module.semantic_projection(run)
        projection["calls"] = labels_without_review_agent(run)
    else:  # a pipeline view: its semantic records, graphs by digest
        projection = {"records": state_records(run)}
    details = (run.result.details if run.result else {}) or {}
    review_audit = audit(run)
    return {**projection, "status": run.status, "shape": run.result.shape if run.result else None,
            "valid": run.result.valid if run.result else None,
            "reviews": [semantic(r) for r in reviews(run)],
            "assumptions": (run.state or {}).get("semantic_assumptions"),
            "assumption_history": (run.state or {}).get("assumption_history"),
            "admission": {k: review_audit.get(k) for k in ("candidates", "reviews", "discarded", "invalid", "duplicates",
                                                           "retired", "other_count")},
            "contributions": details.get("contributions"), "review_reasons": details.get("review_reasons"),
            "document_sha256": details.get("document_sha256"),
            "non_review_calls": [{k: v for k, v in c.items() if k != "seq"} for c in call_log(run)
                                 if c.get("role") != "review_agent"]}


def state_records(run) -> str:
    def plain(value):
        if isinstance(value, Graph):
            return graph_digest(value)
        if isinstance(value, dict):
            return {k: plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(v) for v in value]
        return value
    keys = ("ontology_linking_results", "ontology_target_selections", "semantic_groundings", "constraint_plans",
            "artifact_versions", "link_revision_log", "core_artifacts", "sparql_artifacts", "constraint_validations",
            "constraint_critiques", "constraint_corrections", "hitl_drafts", "integration_result")
    return json.dumps({k: plain((run.state or {}).get(k)) for k in keys}, sort_keys=True, default=str)


def fragment_triples(fragment_graph):
    return set(fragment_graph)


# -- service fixtures -------------------------------------------------------------------------------------------------

def nested_fixture(run=None, *, iri_heads=True, relabel=None):
    """A TERM_MAPPING Review of ex:isbn inside E2E-02's C4 (``sh:or`` of two property shapes, whose RDF list cells are
    IRIs as Text2SHACL emits them), anchored by the production AnchorResolver on the real artifact."""
    from text2shacl.review.anchors import resolve_anchors
    run = run or absent("E2E-02")
    items, graphs, prefixes = composition(run)
    item = next(i for i in items if i["constraint_id"] == "C4")
    graph = graphs["C4"]
    if not iri_heads:  # the same shape with blank list cells
        graph = blank_lists(graph)
    if relabel is not None:
        graph = relabel(graph)
    if not iri_heads or relabel is not None:  # a consistent item for that graph: its artifact and selected digest
        from text2shacl.generation.artifact_lineage import artifact_digest
        item = {**item, "artifact": {**item["artifact"], "graph": graph}}
        item["selection"] = {**(item.get("selection") or {}), "artifact_digest": artifact_digest(item["artifact"])}
    candidate = {"constraint_id": "C4", "kind": "TERM_MAPPING",
                 "params": {"selected_term": {"iri": iri("isbn"), "label": "isbn"}, "role": "property",
                            "selection_basis": "BEST_EFFORT", "source": "MODEL_INFERENCE",
                            "mention": {"mention_id": "C4.M3", "text": "isbn"}, "alternatives": []}}
    anchors, total = resolve_anchors(candidate, item, graph, prefixes=prefixes)
    review = fixture_review(candidate, anchors, total, item)
    return review, item, graph, prefixes, run


def closed_fixture(run=None):
    """A TERM_MAPPING Review of ex:title in E2E-02's C5 (a CLOSED shape whose declared properties exist only for
    closedness) — anchored on the real artifact."""
    from text2shacl.review.anchors import resolve_anchors
    run = run or absent("E2E-02")
    items, graphs, prefixes = composition(run)
    item = next(i for i in items if i["constraint_id"] == "C5")
    candidate = {"constraint_id": "C5", "kind": "TERM_MAPPING",
                 "params": {"selected_term": {"iri": iri("title"), "label": "title"}, "role": "property",
                            "selection_basis": "BEST_EFFORT", "source": "MODEL_INFERENCE",
                            "mention": {"mention_id": "C5.M2", "text": "title"}, "alternatives": []}}
    anchors, total = resolve_anchors(candidate, item, graphs["C5"], prefixes=prefixes)
    return fixture_review(candidate, anchors, total, item), item, graphs["C5"], prefixes, run


def fixture_review(candidate, anchors, total, item, *, kind_extra=None, review_id=None):
    from text2shacl.review.semantic_reviews import decision_key
    cid = candidate["constraint_id"]
    review = {"review_id": review_id or f"RV:{cid}:1", "constraint_id": cid, "kind": candidate["kind"],
              "params": copy.deepcopy(candidate["params"]), "anchors": anchors, "anchors_total": total,
              "comment": "template", "comment_source": "FALLBACK", "fallback_reason": "NO_MODEL",
              "sources": [{"type": "assumption", "ref": f"SA:{cid}:1"}], "issue_key": "fixture",
              "source_kind": "ASSUMPTION", "assumption_ids": [f"SA:{cid}:1"], "reason_code": "BEST_EFFORT",
              "subject": decision_key(candidate["kind"], candidate["params"], []),
              "materiality": {"contribution": "APPROVED_ARTIFACT", "generation_mode": item.get("generation_mode"),
                              "artifact_digest": (item.get("selection") or {}).get("artifact_digest"),
                              "grounding_status": "GROUNDED", "gap_kinds": []}}
    review.update(kind_extra or {})
    return review


def blank_lists(graph) -> Graph:
    """The same graph with every RDF list cell an anonymous node (the list content unchanged)."""
    cells = {s for s in graph.subjects(RDF.first, None)}
    mapping = {cell: BNode() for cell in cells if not isinstance(cell, BNode)}
    out = Graph()
    for triple in graph:
        out.add(tuple(mapping.get(t, t) for t in triple))
    return out


def relabelled(graph) -> Graph:
    """The same graph, every blank node renamed, triples inserted in reverse sorted order."""
    mapping = {}
    out = Graph()
    for triple in sorted(graph, key=lambda t: tuple(x.n3() for x in t), reverse=True):
        out.add(tuple(mapping.setdefault(t, BNode()) if isinstance(t, BNode) else t for t in triple))
    return out


def scripted_agent(*replies):
    """A real ReviewAgent over a scripted model (each reply consumed in order)."""
    from text2shacl.composition.review_agent import ReviewAgent
    queue = list(replies)

    def policy(request, attempt):
        reply = queue.pop(0) if queue else faithful(request, attempt)
        return reply(request, attempt) if callable(reply) and not isinstance(reply, Exception) else reply
    model = Presenter(policy)
    return ReviewAgent(lambda: model), model


def service_present(review, item, graph, prefixes, *replies, state=None):
    """``present_review`` over one source, with a real ReviewAgent and a scripted model."""
    from text2shacl.review import presentation as RP
    agent, model = scripted_agent(*replies)
    source = RP.review_source(review, [item], {review["constraint_id"]: graph})
    record = RP.present_review(review, source, agent.present, state=state or {"constraints": []}, prefixes=prefixes)
    return record, model, source


# -- the groups -------------------------------------------------------------------------------------------------------

def g01_zero_reviews(check):
    """A READY result has no Review: no ReviewAgent call (no model built), no presentation, the artifact the
    same as without a ReviewAgent."""
    for sid in ("S25-CLEAN", "S25-ACTIVE-IMMATERIAL", "S25-REVISED", "S25-STALE"):
        run, base = presented(sid), absent(sid)
        check(f"G01 {sid}: {run.status}, 0 Reviews -> 0 ReviewAgent calls, no review_presentations, no review_agent "
              "call-log entry", run.status == "READY" and not reviews(run) and not own_calls(run)
              and "review_presentations" not in run.result.details
              and len(call_log(run, "review_agent")) == resumed_from(run))
        check(f"G01 {sid}: the document and the integrated graph are those of the run without a ReviewAgent",
              run.result.shape == base.result.shape
              and graph_digest(run.integrated_graph()) == graph_digest(base.integrated_graph()))


def g02_term_mapping(check):
    """A best-effort mapping (S25-LIVE) -> one call, the fragment of the reviewed artifact where ex:author is
    used, a mapping-confirmation comment; the Review and the artifact unchanged."""
    run, base = presented("S25-LIVE"), absent("S25-LIVE")
    found, shown = reviews(run), presentations(run)
    check("G02 one admitted TERM_MAPPING -> exactly one ReviewAgent call and one presentation for its review_id",
          [r["kind"] for r in found] == ["TERM_MAPPING"] and len(run.presenter.calls) == 1
          and [p["review_id"] for p in shown] == ["RV:C1:1"])
    p = shown[0] if shown else {}
    anchor_ids = [a["anchor_id"] for a in found[0]["anchors"]] if found else []
    check("G02 PRESENTED, the selected fragment one of the Review's own anchors, from the selected approved artifact",
          p.get("status") == "PRESENTED" and p.get("fragment_ids") and set(p["fragment_ids"]) <= set(anchor_ids)
          and (p.get("source") or {}).get("artifact_digest") == found[0]["materiality"]["artifact_digest"]
          and (p.get("source") or {}).get("contribution") == "APPROVED_ARTIFACT")
    text = " ".join(f.get("text") or "" for f in p.get("fragments") or ())
    check("G02 the rendered fragment is the real property shape: sh:path ex:author with its sh:minCount (the path "
          f"gives the cardinality its meaning) ({text!r})", "sh:path ex:author" in text and "sh:minCount 1" in text)
    check("G02 the comment names the mention and asks for confirmation; it is short and exposes no internal id",
          "editor" in (p.get("comment") or "") and "confirm" in (p.get("comment") or "").lower()
          and len(p.get("comment") or "") <= 300 and not INTERNAL_ID.search(p.get("comment") or ""))
    check("G02 the Review's semantic fields, the status, the document and the integrated graph are those of the run "
          "without a ReviewAgent", [semantic(r) for r in found] == [semantic(r) for r in reviews(base)]
          and run.status == base.status == "REVIEW_REQUIRED" and run.result.shape == base.result.shape
          and graph_digest(run.integrated_graph()) == graph_digest(base.integrated_graph()))
    request = run.presenter.requests[0] if run.presenter.requests else {}
    check("G02 the request is the admitted Review as data: its id, kind, reason, constraint text, the exact source "
          "identity and only the fragment candidates of its anchors (no other constraint, no document)",
          request.get("review_id") == "RV:C1:1" and (request.get("review") or {}).get("kind") == "TERM_MAPPING"
          and (request.get("constraint") or {}).get("text") == EDITOR_TEXT
          and (request.get("source") or {}).get("contribution") == "APPROVED_ARTIFACT"
          and [f["fragment_id"] for f in request.get("fragments") or ()] == ["F1"]
          and "@prefix" not in json.dumps(request))


def g03_target_selection(check):
    """A best-effort target (E2E-14) -> the target declaration, alone (the smallest sufficient fragment)."""
    run = presented("E2E-14")
    shown = presentations(run)
    p = shown[0] if shown else {}
    text = " ".join(f.get("text") or "" for f in p.get("fragments") or ())
    check(f"G03 TARGET_SELECTION -> PRESENTED with the sh:targetClass declaration only, never the property shape "
          f"({text!r})", [r["kind"] for r in reviews(run)] == ["TARGET_SELECTION"] and p.get("status") == "PRESENTED"
          and "sh:targetClass ex:Book" in text and "sh:path" not in text and "sh:minCount" not in text)
    check("G03 the comment asks to confirm the target in domain terms",
          "confirm" in (p.get("comment") or "").lower() and "Book" in (p.get("comment") or ""))


def _vacuous_reviews():
    """The G25 seam: an open VACUOUS_TARGET that leaves C1 with no artifact (S25-GAP's state)."""
    from text2shacl.understanding.grounding.semantic_completion import gap_id
    from text2shacl.review.semantic_reviews import build_reviews
    run = absent("S25-GAP")
    items, graphs, prefixes = composition(run)
    gap = {"gap_id": gap_id("C1", "VACUOUS_TARGET", phrase=assumptions_reviews_checks_module.ACME_TEXT), "constraint_id": "C1",
           "kind": "VACUOUS_TARGET", "mention_id": None, "phrase": assumptions_reviews_checks_module.ACME_TEXT, "role": None, "nominated": [],
           "parameter": None, "proposed_value": None, "alternatives": [], "detail": "Target makes this test vacuous."}
    state = {**run.state, "semantic_gaps": [gap]}
    found, _ = build_reviews(state, items, graphs=graphs, in_force_sha={}, prefixes=prefixes)
    return found, state, items, graphs, prefixes


def g04_no_artifact(check):
    """, No-artifact Reviews are presented with no fragment, as a first-class success
    (NO_ARTIFACT), never by fabricating SHACL nor by searching a sibling."""
    from text2shacl.review import presentation as RP
    found, state, items, graphs, prefixes = _vacuous_reviews()
    agent, model = scripted_agent()
    records = RP.present_reviews(found, items, graphs, agent.present, state=state, prefixes=prefixes)
    target = [(r, p) for r, p in zip(found, records) if r["kind"] == "TARGET_SELECTION"]
    p = target[0][1] if target else {}
    check("G04 VACUOUS_TARGET (no artifact): the ReviewAgent is called, offered no fragment, and the presentation is "
          "NO_ARTIFACT with fragment_ids [] and a short comment",
          target and p.get("status") == "NO_ARTIFACT" and p.get("fragment_ids") == [] and p.get("fragments") == []
          and p.get("comment") and len(model.calls) == len(found)
          and all(r.get("fragments") == [] for r in model.first_requests()))
    for sid in ("S25-GAP", "S25-GAP-SIBLING"):
        run = presented(sid)
        mention = [(r, p) for r, p in zip(reviews(run), presentations(run)) if r["kind"] == "UNREPRESENTED_MENTION"]
        r, p = mention[0] if mention else ({}, {})
        request = run.presenter.requests[0] if run.presenter.requests else {}
        check(f"G04 {sid} UNREPRESENTED_MENTION (no artifact): NO_ARTIFACT, no fragment, the comment names \"Acme\"; "
              "the request offers no fragment (never the sibling's artifact)",
              mention and p.get("status") == "NO_ARTIFACT" and p.get("fragment_ids") == []
              and "Acme" in (p.get("comment") or "") and request.get("fragments") == []
              and (p.get("source") or {}).get("contribution") == "NOT_GENERATED"
              and (p.get("source") or {}).get("artifact_digest") is None)
    run = presented("S25-GAP")
    check("G04 a no-artifact presentation keeps the status (FAILED) and fabricates no document",
          run.status == "FAILED" == absent("S25-GAP").status and run.result.shape == "")
    agent, _ = scripted_agent(lambda request, attempt: {"review_id": request["review_id"], "fragment_ids": ["F1"],
                                                        "comment": "Please confirm the target."})
    records = RP.present_reviews(found, items, graphs, agent.present, state=state, prefixes=prefixes)
    check("G04 a no-artifact reply naming a fragment is invalid (none was offered): retried, then the valid reply",
          [p["status"] for p in records][:1] == ["NO_ARTIFACT"] and records[0]["attempts"] == 2)


def g05_value_assumption(check):
    """A value Text2SHACL supplied unasked (100) -> the property shape holding the literal and its path."""
    view, run = value_assumption(Presenter())
    found = reviews(view)
    shown = presentations(view)
    p = shown[0] if shown else {}
    text = " ".join(f.get("text") or "" for f in p.get("fragments") or ())
    check(f"G05 VALUE_ASSUMPTION -> PRESENTED with sh:minInclusive 100 and its sh:path ({text!r})",
          [r["kind"] for r in found] == ["VALUE_ASSUMPTION"] and p.get("status") == "PRESENTED"
          and "100" in text and "sh:path" in text and "100" in (p.get("comment") or ""))
    base_view, _ = value_assumption()
    check("G05 the Review semantic fields and the document equal those of the run without a ReviewAgent",
          [semantic(r) for r in found] == [semantic(r) for r in reviews(base_view)]
          and view.result.shape == base_view.result.shape)


def g06_interpretation_drafts(check):
    """A draft-backed INTERPRETATION is localised on the exact admitted draft (SPARQL), never on a
    failed corrected candidate or its predecessor."""
    run = presented("S25-GAP-DRAFT")
    # the drafted GAP also has its unresolved mention's Review: pick the draft's.
    r, p = next(((r, p) for r, p in zip(reviews(run), presentations(run)) if r["kind"] == "INTERPRETATION"), ({}, {}))
    text = " ".join(f.get("text") or "" for f in p.get("fragments") or ())
    check("G06 S25-GAP-DRAFT: INTERPRETATION on the HITL draft -> PRESENTED with the draft's real SPARQL query, the "
          "draft's digest", r.get("kind") == "INTERPRETATION" and p.get("status") == "PRESENTED"
          and (p.get("source") or {}).get("contribution") == "HITL_DRAFT"
          and (p.get("source") or {}).get("artifact_digest") == r["materiality"]["artifact_digest"]
          and "FILTER NOT EXISTS" in text)
    run = presented("E2E-33")
    found = [(r, p) for r, p in zip(reviews(run), presentations(run)) if r["kind"] == "INTERPRETATION"]
    r, p = found[0] if found else ({}, {})
    correction = run.correction("C1") or {}
    from text2shacl.generation.artifact_lineage import artifact_digest
    failed = artifact_digest(correction["artifact"]) if correction.get("artifact") else None
    original = next((artifact_digest(a) for a in run.state.get("sparql_artifacts") or ()
                     if a.get("constraint_id") == "C1"), None)
    selected = (run.contribution("C1") or {}).get("selection", {}).get("artifact_digest")
    check("G06 E2E-33: the presentation's source is the selected draft (its digest), never the failed corrected "
          "candidate nor its predecessor", found and p.get("status") == "PRESENTED"
          and (p.get("source") or {}).get("artifact_digest") == selected
          and selected not in (failed, original) and (p.get("source") or {}).get("contribution") == "HITL_DRAFT")
    view = presented("S-02") if "S-02" in BUILDERS else None
    if view is not None:
        found = [(r, p) for r, p in zip(reviews(view), presentations(view)) if r["kind"] == "INTERPRETATION"]
        check("G06 S-02 (R4 deterministic Core draft): the INTERPRETATION is presented on the draft",
              found and found[0][1].get("status") == "PRESENTED"
              and found[0][1]["source"]["contribution"] == "HITL_DRAFT")


def g07_direct_corrected(check):
    """, A TARGET_SELECTION on a corrected Direct artifact: the corrected selected digest, the target
    declaration of that artifact; the Direct feature, the Critic and the Corrector are not re-run."""
    run, base = presented("P26-DIRECT-TARGET"), absent("P26-DIRECT-TARGET")
    selection = (run.contribution("C1") or {}).get("selection") or {}
    found = [(r, p) for r, p in zip(reviews(run), presentations(run)) if r["kind"] == "TARGET_SELECTION"]
    r, p = found[0] if found else ({}, {})
    check("G07 the scenario is what it claims: a corrected Direct artifact is selected and a TARGET_SELECTION Review "
          f"is admitted on it ({selection.get('reason')}, {[x['kind'] for x in reviews(run)]}, {run.strict_problems()})",
          selection.get("reason") == "approved_corrected_direct"
          and [x["kind"] for x in reviews(run)] == ["TARGET_SELECTION"] and not run.strict_problems())
    check("G07 the presentation source is the corrected selected digest", p.get("status") == "PRESENTED"
          and (p.get("source") or {}).get("artifact_digest") == selection.get("artifact_digest")
          == r.get("materiality", {}).get("artifact_digest")
          and (p.get("source") or {}).get("generation_mode") == "SYNTHESIZED_FROM_REQUIREMENT")
    text = " ".join(f.get("text") or "" for f in p.get("fragments") or ())
    check(f"G07 the fragment is the corrected artifact's target declaration only ({text!r})",
          "sh:targetClass ex:Book" in text and "SELECT" not in text)
    roles = ("direct_synthesizer", "critic_cases", "critic_review", "corrector")
    check("G07 Direct synthesis, Critic and Corrector calls are those of the run without a ReviewAgent (nothing is "
          "re-criticised or repaired)", all(run.calls(role) == base.calls(role) for role in roles)
          and (run.correction("C1") or {}).get("trace") == (base.correction("C1") or {}).get("trace"))
    request = run.presenter.requests[0] if run.presenter.requests else {}
    check("G07 the request carries no Direct feature, no Critic finding, no correction to make",
          not any(word in json.dumps(request) for word in ("QUALIFIED_VALUE_COUNT", "critic", "correct")))


def g08_sibling_isolation(check):
    """, The Review of C2 (same target, same path as C1) localises into C2's contribution only."""
    run = presented("P26-SIBLING")
    found = reviews(run)
    check("G08 the scenario is what it claims: only C2 has a Review (TERM_MAPPING); C1 and C2 both use ex:author on "
          f"ex:Book ({[(r['constraint_id'], r['kind']) for r in found]}, {run.strict_problems()})",
          [(r["constraint_id"], r["kind"]) for r in found] == [("C2", "TERM_MAPPING")]
          and not run.strict_problems())
    p = (presentations(run) or [{}])[0]
    items, graphs, _ = composition(run)
    shapes = {f.get("shape_iri") for f in p.get("fragments") or ()}
    check(f"G08 the fragment is in C2's contribution, never C1's ({shapes})",
          p.get("status") == "PRESENTED" and shapes and all("-C2" in (s or "") for s in shapes)
          and (p.get("source") or {}).get("constraint_id") == "C2")
    request = run.presenter.requests[0] if run.presenter.requests else {}
    check("G08 the request names no C1 shape", "R1-C1" not in json.dumps(request))


def g09_nested_closed(check):
    """, A Review inside ``sh:or`` (IRI list cells, as Text2SHACL emits them) and inside a CLOSED shape."""
    from text2shacl.review import presentation as RP
    review, item, graph, prefixes, _ = nested_fixture()
    record, model, source = service_present(review, item, graph, prefixes)
    text = " ".join(f.get("text") or "" for f in record.get("fragments") or ())
    check(f"G09 sh:or member (IRI list head): PRESENTED, the isbn property shape with its logical context — the "
          f"sh:or list traversed ({text!r})", record.get("status") == "PRESENTED" and "sh:path ex:isbn" in text
          and "sh:or" in text and "rdf:first" in text)
    for fid in record.get("fragment_ids") or ():
        sub = RP.fragment_graph(review, source, fid)
        check(f"G09 fragment {fid} is a subgraph of the exact source graph", set(sub) <= set(graph) and len(sub) > 0)
    review2, item2, graph2, prefixes2, _ = nested_fixture(iri_heads=False)
    candidates = RP.fragment_candidates(review2, RP.review_source(review2, [item2], {"C4": graph2}), prefixes=prefixes2)
    check("G09 the same shape with blank list cells: candidates found and the list traversed",
          candidates and any("sh:or" in c["text"] and "sh:path ex:isbn" in c["text"] for c in candidates))
    review, item, graph, prefixes, _ = closed_fixture()
    record, _, _ = service_present(review, item, graph, prefixes)
    text = " ".join(f.get("text") or "" for f in record.get("fragments") or ())
    candidates = RP.fragment_candidates(review, RP.review_source(review, [item], {"C5": graph}), prefixes=prefixes)
    check(f"G09 CLOSED shape: no sibling declaration that exists only for closedness, no ignoredProperties ({text!r})",
          "sh:path ex:title" in text and "ex:author" not in text and "ex:pages" not in text
          and "ignoredProperties" not in text and candidates)


def g10_invalid_replies(check):
    """, Invalid replies get the existing bounded format retry; exactly one presentation."""
    review, item, graph, prefixes, _ = nested_fixture()
    good = faithful
    cases = {
        "an unoffered fragment F99": lambda request, attempt: {**good(request, attempt), "fragment_ids": ["F99"]},
        "another Review's id": lambda request, attempt: {**good(request, attempt), "review_id": "RV:C9:1"},
        "replacement Turtle": lambda request, attempt: {**good(request, attempt),
                                                        "turtle": "ex:S sh:path ex:other ."},
        "a changed kind/materiality": lambda request, attempt: {**good(request, attempt), "kind": "OTHER",
                                                                "materiality": {"contribution": "NONE"}},
        "duplicate fragment ids": lambda request, attempt: {**good(request, attempt), "fragment_ids": ["F1", "F1"]},
        "an empty selection with candidates": lambda request, attempt: {**good(request, attempt), "fragment_ids": []},
        "an empty comment": lambda request, attempt: {**good(request, attempt), "comment": "  "},
        "a long essay": lambda request, attempt: {**good(request, attempt), "comment": "Please confirm this. " * 30},
        "three sentences": lambda request, attempt: {**good(request, attempt),
                                                     "comment": "Please confirm it. It matters. Thanks."},
        "an internal id": lambda request, attempt: {**good(request, attempt),
                                                    "comment": "Please confirm RV:C4:1 for TERM_MAPPING."},
        "an internal code alone": lambda request, attempt: {**good(request, attempt),
                                                            "comment": "Please confirm the BEST_EFFORT mapping of isbn."},
        "embedded Turtle": lambda request, attempt: {**good(request, attempt),
                                                     "comment": "Use { ex:S sh:path ex:isbn } instead."},
        "a replacement IRI": lambda request, attempt: {**good(request, attempt),
                                                       "comment": "Please use ex:title instead of this term."},
        "malformed JSON": lambda request, attempt: "not json",
    }
    before = semantic(review)
    for name, bad in cases.items():
        record, model, _ = service_present(review, item, graph, prefixes, bad, good)
        check(f"G10 {name}: rejected, one bounded retry, then PRESENTED from the valid reply — one presentation",
              len(model.calls) == 2 and record.get("status") == "PRESENTED" and record.get("attempts") == 2
              and record.get("retry_reason") and record.get("review_id") == review["review_id"])
    check("G10 whatever the replies said, the Review's semantic fields are untouched", semantic(review) == before)
    record, model, _ = service_present(review, item, graph, prefixes, cases["an unoffered fragment F99"],
                                       cases["another Review's id"])
    check("G10 two invalid replies: UNAVAILABLE (INVALID_OUTPUT), no fragment, no comment, two calls, the Review intact",
          record.get("status") == "UNAVAILABLE" and record.get("failure_reason") == "INVALID_OUTPUT"
          and record.get("fragment_ids") == [] and record.get("comment") is None and len(model.calls) == 2
          and semantic(review) == before)
    record, model, _ = service_present(review, item, graph, prefixes, cases["a replacement IRI"],
                                       cases["a replacement IRI"])
    check("G10 two replies with unauthorized content: UNAVAILABLE (VALIDATION_FAILED)",
          record.get("status") == "UNAVAILABLE" and record.get("failure_reason") == "VALIDATION_FAILED")
    record, model, _ = service_present(review, item, graph, prefixes, RuntimeError("backend down"))
    check("G10 a backend failure: UNAVAILABLE (BACKEND_FAILURE), no retry", record.get("status") == "UNAVAILABLE"
          and record.get("failure_reason") == "BACKEND_FAILURE" and len(model.calls) == 1)


def g11_pipeline_failure(check):
    """, An exhausted presentation failure in a real run changes nothing but the sidecar."""
    def broken(request, attempt):
        return {"review_id": request["review_id"], "fragment_ids": ["F99"], "comment": "x"}
    run, base = presented("S25-LIVE", broken), absent("S25-LIVE")
    p = (presentations(run) or [{}])[0]
    check("G11 both attempts invalid: the Review remains, the presentation UNAVAILABLE, 2 calls",
          [r["review_id"] for r in reviews(run)] == ["RV:C1:1"] and p.get("status") == "UNAVAILABLE"
          and len(run.presenter.calls) == 2)
    check("G11 ... and the status, the document, the integrated graph and every semantic record are exactly those of "
          "the run without a ReviewAgent (no fallback route, no new Review)",
          product_projection(run) == product_projection(base))
    check("G11 ... the Review's template comment is the user-facing text (comment_source FALLBACK, its reason)",
          reviews(run)[0]["comment"] == reviews(base)[0]["comment"] and reviews(run)[0]["comment_source"] == "FALLBACK"
          and reviews(run)[0]["fallback_reason"] == "INVALID_OUTPUT")

    run, base = presented("S25-GAP-SIBLING", broken), absent("S25-GAP-SIBLING")
    p = (presentations(run) or [{}])[0]
    check("G11 a no-artifact presentation that fails (S25-GAP-SIBLING): UNAVAILABLE, the Review kept, the status, "
          "the document and every semantic record unchanged (never a system failure)",
          p.get("status") == "UNAVAILABLE" and p.get("failure_reason") == "INVALID_OUTPUT"
          and [r["review_id"] for r in reviews(run)] == [r["review_id"] for r in reviews(base)]
          and product_projection(run) == product_projection(base) and run.status == "REVIEW_REQUIRED"
          and not (run.state or {}).get("system_error"))

    def first_fails(request, attempt):
        if request.get("review_id") == "RV:C1:1":
            return {"review_id": request["review_id"], "fragment_ids": ["F99"], "comment": "x"}
        return faithful(request, attempt)
    run = presented("S25-INDEPENDENT", first_fails)
    statuses = [(p["review_id"], p["status"]) for p in presentations(run)]
    check(f"G11 independent failure: R1 UNAVAILABLE, R2 PRESENTED, both Reviews kept ({statuses})",
          statuses == [("RV:C1:1", "UNAVAILABLE"), ("RV:C1:2", "PRESENTED")]
          and [r["review_id"] for r in reviews(run)] == ["RV:C1:1", "RV:C1:2"])


def g12_suppressed(check):
    """, Suppressed candidates and retired Assumptions never reach the ReviewAgent."""
    run = presented("S25-DERIVATIVE")
    asked = [r.get("review", {}).get("kind") for r in run.presenter.first_requests()]
    check(f"G12 S25-DERIVATIVE: the DERIVATIVE_DUPLICATE TARGET_SELECTION is never sent; only the admitted "
          f"TERM_MAPPING ({asked})", asked == ["TERM_MAPPING"]
          and assumptions_reviews_checks_module.suppressed(run) == [("TARGET_SELECTION", "DERIVATIVE_DUPLICATE")])
    for sid in ("S25-ACTIVE-IMMATERIAL", "S25-REVISED", "S25-STALE", "S25-IMMATERIAL"):
        if sid not in BUILDERS:
            continue
        run = presented(sid)
        check(f"G12 {sid}: suppressed/retired only -> 0 ReviewAgent calls", not own_calls(run))
    run = presented("S25-INDEPENDENT")
    check("G12 every request names an admitted Review id, in admitted order, one each",
          [r.get("review_id") for r in run.presenter.first_requests()] == [r["review_id"] for r in reviews(run)])
    blob = json.dumps(run.presenter.requests)
    check("G12 no request carries a suppression code, a retired Assumption or the audit",
          not any(word in blob for word in ("DERIVATIVE_DUPLICATE", "SUPERSEDED", "IMMATERIAL", "discarded", "retired")))


def g13_counts_order(check):
    """N Reviews -> N independent attempts in admitted order; one presentation each, never two."""
    for sid in ("S25-INDEPENDENT", "E2E-08", "E2E-32"):
        if sid not in BUILDERS:
            continue
        run = presented(sid)
        found, shown = reviews(run), presentations(run)
        check(f"G13 {sid}: {len(found)} Reviews -> {len(found)} first attempts, {len(found)} presentations, same order",
              len(run.presenter.first_requests()) == len(found) == len(shown) and found
              and [p["review_id"] for p in shown] == [r["review_id"] for r in found])

    def retry_once(request, attempt):
        return "not json" if attempt == 1 else faithful(request, attempt)
    run = presented("S25-INDEPENDENT", retry_once)
    shown = presentations(run)
    check("G13 a retry per Review: 4 calls, still exactly 2 presentations (one per review_id)",
          len(run.presenter.calls) == 4 and [p["review_id"] for p in shown] == ["RV:C1:1", "RV:C1:2"]
          and all(p["status"] == "PRESENTED" and p["attempts"] == 2 for p in shown))


def g14_invariance(check):
    """, Across the corpus, every product surface with a ReviewAgent equals the run without one;
    only the presentation sidecar, the legacy wording fields and the ReviewAgent's own calls differ."""
    differing = []
    for sid in sorted(BUILDERS):
        run, base = presented(sid), absent(sid)
        if product_projection(run) != product_projection(base):
            a, b = product_projection(run), product_projection(base)
            differing.append((sid, sorted(k for k in a if a[k] != b.get(k))))
    check(f"G14 every scenario: identical links, targets, groundings/IR, routes, modes, digests, integrated graph, "
          f"drafts, status, document, Reviews (semantic), Assumptions, admission, contributions and non-ReviewAgent "
          f"calls ({differing})", not differing)
    with_reviews = [sid for sid in sorted(BUILDERS) if reviews(presented(sid))]
    check(f"G14 ... over {len(with_reviews)} scenarios with Reviews, each Review has exactly one presentation",
          with_reviews and all(len(presentations(presented(s))) == len(reviews(presented(s))) for s in with_reviews))


def g15_provenance(check):
    """Each ReviewAgent call is in the call log (role, prompt name/version, constraint,
    attempt, retry reason); the presentation records the source, the candidates, the selection and the attempts."""
    def retry_once(request, attempt):
        return "not json" if attempt == 1 else faithful(request, attempt)
    run = presented("S25-LIVE", retry_once)
    log = call_log(run, "review_agent")
    check("G15 two review_agent calls logged with prompt_version review-agent-prompt/2, constraint C1, attempts 1 and "
          "2, the retry's reason", [(c.get("prompt_version"), c.get("constraint_id"), c.get("attempt"))
                                    for c in log] == [(PROMPT_VERSION, "C1", 1), (PROMPT_VERSION, "C1", 2)]
          and log[1].get("retry_reason") and log[0].get("prompt_name"))
    p = (presentations(run) or [{}])[0]
    check("G15 the presentation reconstructs Review -> source -> candidates -> selection -> prompt -> attempts",
          p.get("review_id") == "RV:C1:1" and p.get("prompt_version") == PROMPT_VERSION and p.get("attempts") == 2
          and p.get("candidate_ids") and set(p.get("fragment_ids") or ()) <= set(p["candidate_ids"])
          and (p.get("source") or {}).get("artifact_digest"))
    blob = json.dumps(call_log(run))
    check("G15 no prompt body, no request payload in the call log", "INPUT" not in blob and "fragments" not in blob)


def g16_prompt(check):
    """a new prompt version; the prompt states the role contract."""
    from text2shacl.composition import review_agent
    text = review_agent.REVIEW_AGENT_PROMPT_FILE.read_text(encoding="utf-8")
    check("G16 the ReviewAgent prompt version is review-agent-prompt/2",
          getattr(review_agent, "REVIEW_AGENT_PROMPT_VERSION", None) == PROMPT_VERSION)
    from tests.support.provenance_checks import PINNED_PROMPTS
    pinned = PINNED_PROMPTS.get(PROMPT_VERSION, (None, None))[1]
    check("G16 the prompt file is the one its version pins (a changed prompt needs a new version)",
          hashlib.sha256(review_agent.REVIEW_AGENT_PROMPT_FILE.read_bytes()).hexdigest() == pinned)
    lowered = text.lower()
    check("G16 the prompt says the Review is already admitted and that the agent does not decide whether it exists",
          "already admitted" in lowered and "not deciding" in lowered)
    check("G16 the prompt restricts the selection to the supplied fragment ids and covers the no-artifact case",
          "fragment_ids" in text and "supplied" in lowered and "no fragment" in lowered)
    check("G16 the prompt forbids new mappings, targets, values and rewritten SHACL/SPARQL",
          all(word in lowered for word in ("mapping", "target", "value", "shacl", "sparql")) and "never" in lowered)
    check("G16 the prompt asks for no hidden reasoning and no verdict",
          not re.search(r"step[- ]by[- ]step|chain[- ]of[- ]thought|think (?:aloud|carefully)", lowered)
          and not re.search(r'"(?:correct|incorrect|approve|reject)"', lowered))


def g17_fragment_identity(check):
    """fragment identity and rendering are stable under blank-node relabelling and triple
    order; ids are the Review's own anchor ids."""
    from text2shacl.review import presentation as RP
    review, item, graph, prefixes, _ = nested_fixture(iri_heads=False)
    source = RP.review_source(review, [item], {"C4": graph})
    first = RP.fragment_candidates(review, source, prefixes=prefixes)
    again = relabelled(graph)
    review2, item2, graph2, prefixes2, _ = nested_fixture(iri_heads=False, relabel=lambda g: again)
    second = RP.fragment_candidates(review2, RP.review_source(review2, [item2], {"C4": graph2}), prefixes=prefixes2)
    check("G17 candidates are the Review's anchors (ids = anchor ids, in anchor order)",
          [c["fragment_id"] for c in first] == [a["anchor_id"] for a in review["anchors"]] and first)
    check("G17 relabelled blank nodes + reversed triple order: same ids, same labels, same rendered text",
          [(c["fragment_id"], c["label"], c["text"]) for c in first]
          == [(c["fragment_id"], c["label"], c["text"]) for c in second])
    check("G17 the rendered text never shows a raw blank-node label",
          not any(re.search(r"_:\w", c["text"]) for c in first + second))


def g18_stale_source(check):
    """, A source that is not the Review's exact contribution is refused before any call."""
    from text2shacl.review import presentation as RP
    run = absent("S25-LIVE")
    review = reviews(run)[0]
    items, graphs, prefixes = composition(run)
    stale = copy.deepcopy(review)
    stale["materiality"]["artifact_digest"] = "0" * 64
    agent, model = scripted_agent()
    record = RP.present_review(stale, RP.review_source(stale, items, graphs), agent.present, state=run.state,
                               prefixes=prefixes)
    check("G18 a changed artifact digest: UNAVAILABLE STALE_SOURCE, no model call",
          record.get("status") == "UNAVAILABLE" and record.get("failure_reason") == "STALE_SOURCE" and not model.calls)
    sib = absent("P26-SIBLING")
    review = reviews(sib)[0]
    items, graphs, prefixes = composition(sib)
    wrong = {"constraint_id": "C2", "contribution": "APPROVED_ARTIFACT",
             "item": next(i for i in items if i["constraint_id"] == "C1"), "graph": graphs["C1"]}
    agent, model = scripted_agent()
    record = RP.present_review(review, wrong, agent.present, state=sib.state, prefixes=prefixes)
    check("G18 a sibling's artifact offered as source: STALE_SOURCE, no call",
          record.get("failure_reason") == "STALE_SOURCE" and not model.calls)
    record_a = RP.present_review(review, RP.review_source(review, items, graphs), scripted_agent()[0].present,
                                 state=sib.state, prefixes=prefixes)
    record_b = RP.present_review(review, RP.review_source(review, items, graphs), scripted_agent()[0].present,
                                 state=sib.state, prefixes=prefixes)
    check("G18 repeatable: the same Review, source and scripted reply give the same presentation", record_a == record_b
          and record_a.get("status") == "PRESENTED")


def g19_fidelity(check):
    """every selected fragment of the corpus is a view of the exact source: no triple absent from it,
    and an anchor of the Review."""
    from text2shacl.review import presentation as RP
    bad = []
    count = 0
    for sid in sorted(BUILDERS):
        run = presented(sid)
        if not reviews(run):
            continue
        items, graphs, _ = composition(run)
        for review, p in zip(reviews(run), presentations(run)):
            source = RP.review_source(review, items, graphs)
            anchors = {a["anchor_id"] for a in review["anchors"]}
            for fid in p.get("fragment_ids") or ():
                count += 1
                sub = RP.fragment_graph(review, source, fid)
                if fid not in anchors or not set(sub) <= set(source["graph"]):
                    bad.append((sid, review["review_id"], fid))
    check(f"G19 {count} selected fragments, each a subgraph of the Review's own source and one of its anchors ({bad})",
          count and not bad)




def g21_architecture(check):
    """, An on-demand service, not a pipeline stage; production imports no evaluation code; the
    service reads no gold."""
    import ast
    from text2shacl.workflows.full import workflow as system
    check("G21 review_agent is no _LINEAR stage and no graph node",
          "review_agent" not in [getattr(n, "name", n) for n in getattr(system, "_LINEAR", ())]
          and not any("review_agent" in str(n) for n in getattr(system, "_LINEAR", ())))
    root = TEST_ROOT / "src" / "text2shacl"
    path = root / "review/presentation.py"
    imported = set()
    if path.exists():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported = {(n.module if isinstance(n, ast.ImportFrom) else a.name) or "" for n in ast.walk(tree)
                    if isinstance(n, (ast.Import, ast.ImportFrom)) for a in (n.names if isinstance(n, ast.Import) else [n])}
    check(f"G21 text2shacl.review.presentation exists and imports no agent, pipeline, evaluation or test module "
          f"({sorted(imported)})", path.exists() and not any(
              m.startswith(("evaluation", "tests", "step2", "text2shacl.workflows.full.workflow",
                            "text2shacl.understanding.linking.decision", "text2shacl.understanding.grounding.grounder", "text2shacl.understanding.target_selection.selector"))
              or m.split(".")[0] in (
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
              )
              for m in imported))
    source = path.read_text(encoding="utf-8") if path.exists() else ""
    check("G21 the service source names no gold/reference/benchmark material",
          source and not re.search(r"gold|reference_shacl|expected_shacl|point12|benchmark", source, re.I))
    import subprocess
    broken = []
    for module in ("text2shacl.review.presentation", "text2shacl.review.anchors", "text2shacl.review.semantic_reviews",
                   "text2shacl.composition.review_agent"):
        done = subprocess.run([sys.executable, "-B", "-c", f"import sys; sys.path.insert(0, {str(root.parent)!r}); "
                               f"import {module}"], capture_output=True, text=True)
        if done.returncode:
            broken.append((module, done.stderr.strip().splitlines()[-1:]))
    check(f"G21 every presentation module imports first in a fresh interpreter (no import cycle) ({broken})",
          not broken)
    import tests.support.expected_pipeline_corpus as expected_pipeline_corpus
    check("G21 no production module imports evaluation or test code (S-05 scan)",
          not expected_pipeline_corpus.production_import_violations())
    from text2shacl.review import presentation as RP
    base = absent("S25-LIVE")
    review = reviews(base)[0]
    items, graphs, prefixes = composition(base)
    poisoned = {**base.state, "gold_shacl": "ex:x a sh:NodeShape .", "reference_semantics": {"C1": "nothing"},
                "expected_output": {"review_presentations": []}}
    plain = RP.present_review(review, RP.review_source(review, items, graphs), scripted_agent()[0].present,
                              state=base.state, prefixes=prefixes)
    agent, model = scripted_agent()
    again = RP.present_review(review, RP.review_source(review, items, graphs), agent.present, state=poisoned,
                              prefixes=prefixes)
    check("G21 the presentation is identical with gold / reference / expected-output keys in the state, and the "
          "request carries none of them", plain == again and plain.get("status") == "PRESENTED"
          and not any(w in json.dumps(model.requests) for w in ("gold", "reference_semantics", "expected_output")))
    run = presented("S25-LIVE")
    blob = json.dumps(run.presenter.requests).lower()
    check("G21 no request carries gold, reference or benchmark material",
          not any(word in blob for word in ("gold", "reference_shacl", "expected_shacl", "point12", "benchmark")))


def g22_comment_contract(check):
    """, Every comment the corpus presents is short, specific, user-facing and asks for confirmation."""
    bad = []
    for sid in sorted(BUILDERS):
        for p in presentations(presented(sid)):
            comment = p.get("comment") or ""
            if p.get("status") in ("PRESENTED", "NO_ARTIFACT") and (
                    not comment or len(comment) > 300 or INTERNAL_ID.search(comment)
                    or re.search(r"\b(wrong|incorrect)\b", comment, re.I)):
                bad.append((sid, p.get("review_id"), comment))
    check(f"G22 every presented comment is non-empty, <= 300 characters, without internal ids or verdicts ({bad})",
          not bad)


def g23_unreachable_kinds(check):
    """UNVERIFIED_IMPLEMENTATION and OTHER have no reachable producer in the current corpora; their
    presentation path is kept defensively and checked on focused fixtures over real artifacts — no production behaviour
    is invented to reach them."""
    from text2shacl.review.anchors import resolve_anchors
    run = absent("S25-LIVE")
    items, graphs, prefixes = composition(run)
    item = next(i for i in items if i["constraint_id"] == "C1")
    other = {"constraint_id": "C1", "kind": "OTHER", "params": {}, "comment": "An unclassified note about the shape."}
    anchors, total = resolve_anchors(other, item, graphs["C1"], prefixes=prefixes)
    review = fixture_review(other, anchors, total, item, kind_extra={"comment": other["comment"], "source_kind": "OTHER",
                                                                       "assumption_ids": [], "reason_code": None})
    record, model, _ = service_present(review, item, graphs["C1"], prefixes)
    request = model.requests[0] if model.requests else {}
    check("G23 OTHER (fixture): the whole root shape is the only candidate; PRESENTED with a generic comment",
          record.get("status") == "PRESENTED" and [f["role"] for f in request.get("fragments") or ()] == ["ROOT"]
          and "Review note" in (request.get("review") or {}).get("explanation", ""))
    unverified_item = {**item, "selected_version": {**(item.get("selected_version") or {}), "version": "UNVERIFIED"}}
    candidate = {"constraint_id": "C1", "kind": "UNVERIFIED_IMPLEMENTATION",
                 "params": {"failed_checks": ["CRITIC_REJECTED"], "implementation": "CORE",
                            "generation_mode": "COMPILED_CORE"}}
    anchors, total = resolve_anchors(candidate, unverified_item, graphs["C1"], prefixes=prefixes)
    review = fixture_review(candidate, anchors, total, unverified_item,
                            kind_extra={"source_kind": "IMPLEMENTATION", "assumption_ids": [], "reason_code": None})
    record, model, _ = service_present(review, unverified_item, graphs["C1"], prefixes)
    check(f"G23 UNVERIFIED_IMPLEMENTATION (fixture): anchored on the whole shape, PRESENTED "
          f"({record.get('status')}, {[a['kind'] for a in anchors]})",
          anchors and record.get("status") == "PRESENTED" and len(model.calls) == 1)


def g24_review_regressions(check):
    """Review regressions: each finding reproduced here before its fix."""
    from text2shacl.review import presentation as RP
    from text2shacl.review.anchors import resolve_anchors
    from text2shacl.generation.artifact_lineage import artifact_digest

    # 1. a blank shape referenced twice (sh:node and sh:not): its label must not reach the rendering or the request
    def artifact_for(label):
        g = Graph()
        root, shared, path = URIRef("http://ex.org/s#R1-C1"), BNode(label), URIRef("http://ex.org/o#p")
        g.add((root, RDF.type, SH.NodeShape))
        g.add((root, SH.targetClass, URIRef("http://ex.org/o#Book")))
        g.add((root, SH.node, shared))
        g.add((root, SH["not"], shared))
        g.add((shared, SH["class"], URIRef("http://ex.org/o#Person")))
        g.add((shared, SH.path, path))
        artifact = {"constraint_id": "C1", "generation_mode": "COMPILED_CORE", "graph": g, "implementation": "CORE",
                    "root_shape_iri": str(root), "shape_nodes": [{"shape_iri": str(root), "role": "ROOT",
                                                                  "expression_path": "$"}]}
        item = {"constraint_id": "C1", "included": True, "artifact": artifact, "generation_mode": "COMPILED_CORE",
                "selected_version": {"version": "IN_FORCE"},
                "selection": {"artifact_digest": artifact_digest(artifact)}}
        return item, g
    texts = []
    for label in ("AAA", "ZZZ"):
        item, graph = artifact_for(label)
        candidate = {"constraint_id": "C1", "kind": "TERM_MAPPING",
                     "params": {"selected_term": {"iri": "http://ex.org/o#Person", "label": "Person"}, "role": "class",
                                "selection_basis": "BEST_EFFORT", "source": "MODEL_INFERENCE",
                                "mention": {"mention_id": "C1.M2", "text": "person"}, "alternatives": []}}
        anchors, total = resolve_anchors(candidate, item, graph, prefixes={"ex": "http://ex.org/o#"})
        review = fixture_review(candidate, anchors, total, item)
        source = RP.review_source(review, [item], {"C1": graph})
        texts.append([c["text"] for c in RP.fragment_candidates(review, source, prefixes={"ex": "http://ex.org/o#"})])
    check(f'G24 review 1: a blank shape referenced twice renders identically under relabelling, no raw label ({texts})', texts[0] and texts[0] == texts[1] and not any("AAA" in t or "ZZZ" in t for t in texts[1] + texts[0]))

    # 2. a no-artifact Review offered an artifact-backed source: STALE_SOURCE, no call
    run = absent("S25-GAP-SIBLING")
    review = next(r for r in reviews(run) if r["kind"] == "UNREPRESENTED_MENTION")
    items, graphs, prefixes = composition(run)
    sibling = next(i for i in items if i["constraint_id"] == "C2")
    forged = {"constraint_id": "C1", "item": {**sibling, "constraint_id": "C1"}, "graph": graphs["C2"]}
    agent, model = scripted_agent()
    record = RP.present_review(review, forged, agent.present, state=run.state, prefixes=prefixes)
    check("G24 review 2: a no-artifact Review offered an included artifact as its source: STALE_SOURCE, no call",
          record.get("failure_reason") == "STALE_SOURCE" and not model.calls)

    # 3. a SPARQL query with a bare CR line break: the token's own line is shown
    g = Graph()
    root, constraint = URIRef("http://ex.org/s#R1-C1"), URIRef("http://ex.org/s#R1-C1-sparql")
    query = "SELECT $this\rWHERE { $this <http://ex.org/o#p> ?v . }"
    g.add((root, RDF.type, SH.NodeShape))
    g.add((root, SH.sparql, constraint))
    g.add((constraint, RDF.type, SH.SPARQLConstraint))
    g.add((constraint, SH.select, Literal(query)))
    artifact = {"constraint_id": "C1", "generation_mode": "HITL_DRAFT_FALLBACK", "graph": g, "implementation": "SPARQL",
                "root_shape_iri": str(root), "shape_nodes": [{"shape_iri": str(root), "role": "ROOT", "expression_path": "$"}]}
    item = {"constraint_id": "C1", "included": True, "artifact": artifact, "generation_mode": "HITL_DRAFT_FALLBACK",
            "selected_version": {"version": "HITL_DRAFT"}, "selection": {"artifact_digest": artifact_digest(artifact)}}
    candidate = {"constraint_id": "C1", "kind": "TERM_MAPPING",
                 "params": {"selected_term": {"iri": "http://ex.org/o#p", "label": "p"}, "role": "property",
                            "selection_basis": "BEST_EFFORT", "source": "MODEL_INFERENCE",
                            "mention": {"mention_id": "C1.M2", "text": "p"}, "alternatives": []}}
    anchors, total = resolve_anchors(candidate, item, g, prefixes={})
    review = fixture_review(candidate, anchors, total, item,
                            kind_extra={"materiality": {"contribution": "HITL_DRAFT",
                                                        "generation_mode": "HITL_DRAFT_FALLBACK",
                                                        "artifact_digest": artifact_digest(artifact)}})
    shown = RP.fragment_candidates(review, RP.review_source(review, [item], {"C1": g}), prefixes={})
    check(f"G24 review 3: a CR-separated SPARQL query shows the anchored token's line ({[c['text'] for c in shown]})",
          shown and all("<http://ex.org/o#p>" in c["text"] for c in shown))

    # 4. legitimate domain text and allowed terms are not internal identifiers
    contract_review = fixture_review({"constraint_id": "C1", "kind": "TERM_MAPPING", "params": {
        "selected_term": {"iri": "http://ex.org/o#GO_0008150", "label": "biological process"}, "role": "class",
        "selection_basis": "BEST_EFFORT", "source": "MODEL_INFERENCE",
        "mention": {"mention_id": "C1.M2", "text": "process"}, "alternatives": []}}, [], 0, item)
    contract = RP.PresentationContract(contract_review, {"item": None}, [],
                                       state={"constraints": [{"constraint_id": "C1",
                                                               "text": "Every sample must report its F1 score."}]},
                                       prefixes={"ex": "http://ex.org/o#"})
    accepted = []
    for comment in ("Please confirm that ex:GO_0008150 is the intended process.",
                    "Please confirm the F1 score requirement for this sample."):
        _, error = contract.parse(json.dumps({"review_id": "RV:C1:1", "fragment_ids": [], "comment": comment}))
        accepted.append(error is None)
    rejected = []
    for comment in ("Please confirm the BEST_EFFORT mapping.", "Please confirm mention C1.M2 here."):
        _, error = contract.parse(json.dumps({"review_id": "RV:C1:1", "fragment_ids": [], "comment": comment}))
        rejected.append(error is not None)
    check(f"G24 review 4: an allowed QName with an underscore and domain words like 'F1 score' pass; real internal codes of the input are still refused ({accepted},{rejected})", all(accepted) and all(rejected))

    # 5. budget exhaustion on the retry keeps the first attempt's retry reason
    from text2shacl.runtime.execution_budget import BudgetExhausted
    review, item4, graph4, prefixes4, _ = nested_fixture()
    record, model, _ = service_present(review, item4, graph4, prefixes4, "not json",
                                       BudgetExhausted({"scope": "run", "resource": "model_calls", "used": 1, "limit": 1,
                                                        "requested": 1}))
    check(f"G24 review 5: malformed reply then budget exhausted on the retry: BUDGET_EXHAUSTED, attempts 1, retry_reason malformed_json ({record.get('failure_reason')},{record.get('attempts')},{record.get('retry_reason')})",
          record.get("failure_reason") == "BUDGET_EXHAUSTED" and record.get("attempts") == 1
          and record.get("retry_reason") == "malformed_json")

    # 6. a third, unpunctuated sentence is a third sentence
    _, error = contract.parse(json.dumps({"review_id": "RV:C1:1", "fragment_ids": [],
                                          "comment": "Please check this mapping. Confirm the term. Tell us if it differs"}))
    check("G24 review 6: three sentences, the last unpunctuated, exceed the two-sentence limit", error is not None)


def projection() -> dict:
    """The determinism suite's projection: every presentation of every scenario and every request the ReviewAgent got,
    plus the nested/CLOSED service fixtures (blank-node and IRI list cells)."""
    out = {}
    for sid in sorted(BUILDERS):
        run = presented(sid)
        out[sid] = {"status": run.status, "reviews": [r["review_id"] for r in reviews(run)],
                    "presentations": presentations(run), "requests": run.presenter.requests}
    for name, build in (("nested-iri", lambda: nested_fixture()), ("nested-blank", lambda: nested_fixture(iri_heads=False)),
                        ("closed", lambda: closed_fixture())):
        review, item, graph, prefixes, _ = build()
        record, model, _ = service_present(review, item, graph, prefixes)
        out[name] = {"presentation": record, "requests": model.requests}
    return out


GROUPS = [g01_zero_reviews, g02_term_mapping, g03_target_selection, g04_no_artifact, g05_value_assumption,
          g06_interpretation_drafts, g07_direct_corrected, g08_sibling_isolation, g09_nested_closed, g10_invalid_replies,
          g11_pipeline_failure, g12_suppressed, g13_counts_order, g14_invariance, g15_provenance, g16_prompt,
          g17_fragment_identity, g18_stale_source, g19_fidelity, g21_architecture, g22_comment_contract,
          g23_unreachable_kinds, g24_review_regressions]


def run_groups(check, only=None, fresh=False) -> None:
    """``fresh``: rebuild every presented run (the mutation suite: each mutation runs its scenarios again). The runs
    without a ReviewAgent (``absent``) are the unmutated reference and stay cached."""
    if fresh:
        PRESENTED.clear()
    for group in GROUPS:
        name = group.__name__
        if only and not any(name.startswith(prefix) for prefix in only):
            continue
        try:
            group(check)
        except Exception as exc:  # noqa: BLE001 - a crashing group fails visibly, never hides the rest
            check(f"{name} crashed: {type(exc).__name__}: {exc}", False)


__all__ = ["BUILDERS", "GROUPS", "run_groups", "projection", "presented", "absent", "product_projection", "Presenter", "faithful",
           "presenting", "nested_fixture", "closed_fixture", "service_present", "reviews", "presentations"]
