"""LinkRevision with several constraints at once: several AtomicConstraints of one generation, the items of an independent
batch, and a combined batch's document recovery. The case that matters most: a revision of one constraint's link never
invalidates or alters another constraint's work. Models are scripted;

    python tests/integration/batches/test_link_revision_batch.py
"""

import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.integration.batches.test_batch_runs as tb  # noqa: E402
import tests.integration.workflows.test_generalized_hitl as g  # noqa: E402
import tests.integration.workflows.test_link_revision_orchestration as o  # noqa: E402
import tests.support.workflow as s  # noqa: E402
import tests.integration.workflows.test_semantic_completion_pipeline as p  # noqa: E402
from tests.support.workflow import grounder_input  # noqa: E402

from text2shacl.runtime.execution_budget import BudgetLimits, ResourceLimits  # noqa: E402
from text2shacl.runtime.human_interaction import InteractionRefused  # noqa: E402

CHECKS = []
PHONE, EMAIL, NOVEL = o.PHONE, o.EMAIL, o.NOVEL
CONTACT = p.book("Every Book must have an emergency contact.", ("emergency contact", "PROPERTY", None, ()))
MAIL = p.book("Every Book must have a mailing email.", ("mailing email", "PROPERTY", None, ()))
# The real Linker decides again only with new evidence (link_revision.md section 13). For the productive runner, the
# mention is worded as a class that the reading needs as a property: a new role, and new candidates.
CONTACT_WORDED = p.book(CONTACT["text"], ("emergency contact", "CLASS", None, ()))
MAIL_WORDED = p.book(MAIL["text"], ("mailing email", "CLASS", None, ()))
PAGES = p.book("Every Book must have pages.", ("pages", "PROPERTY", s.PAGES, s.DATATYPE))
AUTHORED = p.kit("Every Book must have an author.", ("Book", "CLASS", s.BOOK, s.CLASS), ("author", "PROPERTY", s.AUTHOR, s.OBJECT))
PERSON_CONTACT = p.kit("Every Person must have an emergency contact.", ("Person", "CLASS", s.PERSON, s.CLASS),
                       ("emergency contact", "PROPERTY", None, ()))
# State records that are a run's own bookkeeping rather than one constraint's work.
RUN_RECORDS = ("execution_trace", "budget_usage", "link_revision_log", "interaction_history", "pending_interaction")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def per_constraint(**scripts):
    """One grounder whose replies are scripted per constraint, whatever the order the pipeline visits them in."""
    queues = {cid: list(replies) for cid, replies in scripts.items()}
    calls = {cid: 0 for cid in scripts}

    def reply(messages):
        cid = grounder_input(messages)["constraint"]["constraint_id"]
        calls[cid] += 1
        answer = queues[cid].pop(0)
        return answer(messages) if callable(answer) else answer
    reply.calls = calls
    return [reply] * sum(len(replies) for replies in scripts.values())


def calls_of(grounder):
    return grounder[0].calls


def by_mention(**answers):
    """A scripted Linker decision per mention id (C1_M2 -> "C1.M2")."""
    table = {key.replace("_", "."): value for key, value in answers.items()}

    def decide(request):
        answer = table[request["mention_id"]]
        if isinstance(answer, BaseException):
            raise answer
        return answer
    return decide


def work_of(state, cid):
    """Everything the state holds for one constraint: each per-constraint record, as JSON text."""
    work = {}
    for key, value in sorted(state.items()):
        if key in RUN_RECORDS or not isinstance(value, list):
            continue
        records = [r for r in value if isinstance(r, dict) and r.get("constraint_id") == cid]
        if records:
            work[key] = json.dumps(records, sort_keys=True, default=str)
    for key in ("completion_rounds", "target_strategies_tried"):
        if isinstance(state.get(key), dict) and cid in state[key]:
            work[key] = json.dumps(state[key][cid], sort_keys=True, default=str)
    return work


def link_uri(run, cid, mention):
    return next(l for l in o.links_of(run, cid) if l["mention_id"] == mention)["uri"]


def records(run, cid):
    return [r for r in o.log_of(run) if r["constraint_id"] == cid]


# --- several AtomicConstraints of one generation ---------------------------------------------------------------------

def one_generation():
    grounder = per_constraint(C1=[p.term_gap("C1.M2"), p.has_property], C2=[p.term_gap("C2.M2"), p.has_property])
    run = o.with_revision(o.Run(CONTACT, MAIL, ontology=o.ONTOLOGY, grounder=grounder), by_mention(C1_M2=PHONE, C2_M2=EMAIL))
    p.execute(run)
    ids = [r["revision_request_id"] for r in o.log_of(run)]
    check("two constraints, two independent revisions: one record each, under its own constraint's request id",
          [(r["constraint_id"], r["status"], r["source"]) for r in o.log_of(run)]
          == [("C1", "REVISED", "link_revision"), ("C2", "REVISED", "link_revision")]
          and ids[0].startswith("RR:C1:") and ids[1].startswith("RR:C2:") and len(o.published(run)) == 2)
    check("  ... each link revised on its own mention only, READY over both terms, each constraint grounded twice",
          link_uri(run, "C1", "C1.M2") == PHONE and link_uri(run, "C2", "C2.M2") == EMAIL
          and run.result.status == "READY" and p.paths(run) == {PHONE, EMAIL} and calls_of(grounder) == {"C1": 2, "C2": 2})

    # The other constraint's work is the same, record for record, whether or not the first one was revised.
    def isolated(decision):
        grounder = per_constraint(C1=[p.term_gap("C1.M2"), p.has_property], C2=[p.has_property])
        run = o.with_revision(o.Run(CONTACT, PAGES, ontology=o.ONTOLOGY, grounder=grounder), by_mention(C1_M2=decision))
        p.execute(run)
        return run, grounder
    revised, grounded = isolated(PHONE)
    kept, _ = isolated("same")
    check("a revision of C1 leaves every C2 record exactly as a run where C1 was not revised: links, target, context, "
          "grounding, plan, artifacts, validations",
          o.log_of(revised)[0]["status"] == "REVISED" and o.log_of(kept)[0]["status"] == "UNCHANGED"
          and work_of(revised.state, "C2") == work_of(kept.state, "C2") and len(work_of(revised.state, "C2")) >= 6
          and not records(revised, "C2") and calls_of(grounded)["C2"] == 1)
    check("  ... and the revised constraint is the only one with a rebuilt context",
          o.log_of(revised)[0]["invalidated_from"] == "CONTEXT" and calls_of(grounded)["C1"] == 2)

    # A revision that moves C1's target: only C1's selection is dropped and decided again.
    def moved(decision):
        grounder = per_constraint(C1=[p.term_gap("C1.M1", role="class"), p.has_property], C2=[p.has_property])
        run = o.with_revision(o.Run(AUTHORED, PAGES, ontology=o.ONTOLOGY, grounder=grounder), by_mention(C1_M1=decision))
        p.execute(run)
        return run
    run, still = moved(NOVEL), moved("same")
    selections = {r["constraint_id"]: r["selection"] for r in run.state["ontology_target_selections"]}
    check("a revision moving C1's target: C1 is selected again on the new class, C2 keeps its selection and every record",
          selections["C1"]["target"]["uri"] == NOVEL and selections["C2"]["target"]["uri"] == s.BOOK
          and [h["constraint_id"] for h in run.state.get("target_selection_history") or []] == ["C1"]
          and o.log_of(run)[0]["invalidated_from"] == "TARGET_SELECTION"
          and work_of(run.state, "C2") == work_of(still.state, "C2") and run.result.status == "READY")
    check("  ... the Selector is asked once more, for C1 alone",
          len(run.models[o.SELECTOR].calls) == len(still.models[o.SELECTOR].calls) + 1 == 3)

    # The same words in two constraints are two occurrences: identity is per constraint, nothing is deduplicated across.
    grounder = per_constraint(C1=[p.term_gap("C1.M2"), p.has_property], C2=[p.term_gap("C2.M2"), p.has_property])
    run = o.with_revision(o.Run(CONTACT, PERSON_CONTACT, ontology=o.ONTOLOGY, grounder=grounder),
                          by_mention(C1_M2=PHONE, C2_M2=PHONE))
    p.execute(run)
    check("the same phrase in two constraints: two requests, two revisions, never one taken for the other",
          len(run.linker.requests) == 2 and len({r["revision_request_id"] for r in o.log_of(run)}) == 2
          and [r["status"] for r in o.log_of(run)] == ["REVISED", "REVISED"]
          and link_uri(run, "C1", "C1.M2") == link_uri(run, "C2", "C2.M2") == PHONE and run.result.status == "READY")

    # A duplicate request in C1 is refused, and C2's revision goes on as if alone.: the
    # reading whose revision changed nothing nominates the contact properties, the evidence the normal-path best effort
    # requires to bind one.
    grounder = per_constraint(C1=[p.contact_gap("C1.M2"), p.term_gap("C1.M2"), p.has_property],
                              C2=[p.term_gap("C2.M2"), p.has_property])
    run = o.with_revision(o.Run(CONTACT, MAIL, ontology=o.ONTOLOGY, grounder=grounder), by_mention(C1_M2="same", C2_M2=EMAIL))
    p.execute(run)
    asked = [r["mention_id"] for r in run.linker.requests]
    identity = records(run, "C1")[0]["revision_request_id"]
    check("a repeated request in C1: one Linker call for that occurrence, whose one record explains the repeat; "
          "the repeat goes on down the ladder to an assumption; C2 revised once",
          asked.count("C1.M2") == 1 and asked.count("C2.M2") == 1 and calls_of(grounder)["C1"] == 2
          and [r["revision_request_id"] for r in o.log_of(run)].count(identity) == 1
          and [r["status"] for r in records(run, "C2") if r["source"] == "link_revision"] == ["REVISED"]
          and link_uri(run, "C2", "C2.M2") == EMAIL and p.review_with_shape(run) and p.assumptions(run)
          and not run.state.get("system_error"))

    # A partial failure: C1's revision raises, C2's succeeds, the run goes on to a Shape covering both.
    grounder = per_constraint(C1=[p.term_gap("C1.M2"), p.has_property], C2=[p.term_gap("C2.M2"), p.has_property])
    run = o.with_revision(o.Run(CONTACT, MAIL, ontology=o.ONTOLOGY, grounder=grounder),
                          by_mention(C1_M2=RuntimeError("backend down"), C2_M2=EMAIL))
    p.execute(run)
    failed = records(run, "C1")
    entries = {e["constraint_id"]: e for e in run.result.details["integration_report"]["entries"]}
    # R3 needs evidence (no evidence here: the last rung binds nothing)
    check("C1's revision fails: FAILED runner_failure for C1, then its evidence-gated best effort leaves it unresolved; "
          "C2 REVISED by the Linker; no system error, a Shape for C2",
          [(r["status"], r["reason_code"], r["source"]) for r in failed] == [("FAILED", "runner_failure", "link_revision")]
          and [r["status"] for r in records(run, "C2")] == ["REVISED"] and link_uri(run, "C2", "C2.M2") == EMAIL
          and not run.state.get("system_error") and set(entries) == {"C1", "C2"}
          and p.review_with_shape(run) and not p.assumptions(run, "TERM") and o.unresolved(run, "C1"))


# --- budgets of several constraints --------------------------------------------------------------------------------

class Counted(o.ProductiveRun):
    """The productive Linker, noting how many model calls the run had made before each revision call."""

    def __init__(self, *kits, **kwargs):
        super().__init__(*kits, **kwargs)
        self.before = []
        revise = self.models["ontology_linker"].reply

        def counted(messages):
            reply = revise(messages)
            if self.before_revision is not None and len(self.before) < len(self.revision_calls):
                self.before.append(self.before_revision)
            return reply
        self.models["ontology_linker"].reply = counted


def budgets():
    def fresh(**kwargs):
        grounder = per_constraint(C1=[p.term_gap("C1.M2"), p.has_property], C2=[p.term_gap("C2.M2"), p.has_property])
        return Counted(CONTACT_WORDED, MAIL_WORDED, ontology=o.ONTOLOGY, grounder=grounder,
                       revisions=lambda data: {"emergency contact": PHONE, "mailing email": EMAIL}[data["mention"]["text"]],
                       **kwargs)
    probe = p.execute(fresh())
    usage = probe.state["budget_usage"]
    check("each revision's model call is charged to its own constraint; the run total holds both",
          len(probe.revision_calls) == 2 and usage["constraints"]["C1"]["model_calls"] > 0
          and usage["constraints"]["C2"]["model_calls"] > 0
          and usage["run"]["model_calls"] >= usage["constraints"]["C1"]["model_calls"] + usage["constraints"]["C2"]["model_calls"])

    second = probe.before[1]
    run = p.execute(fresh(), budgets=BudgetLimits(run=ResourceLimits(model_calls=second)))
    check("the run budget runs out at C2's revision: C2 FAILED budget_exhausted with no call; C1's revision stands",
          [(r["constraint_id"], r["status"], r["reason_code"]) for r in o.log_of(run) if r["source"] == "link_revision"]
          == [("C1", "REVISED", None), ("C2", "FAILED", "budget_exhausted")]
          and len(run.revision_calls) == 1 and link_uri(run, "C1", "C1.M2") == PHONE
          and run.state["budget_usage"]["run"]["model_calls"] <= second and bool(run.result.shape.strip()))

    # A per-constraint limit that the revising constraint reaches and the plain one does not.
    def mixed(**kwargs):
        grounder = per_constraint(C1=[p.term_gap("C1.M2"), p.has_property], C2=[p.has_property])
        return Counted(CONTACT_WORDED, PAGES, ontology=o.ONTOLOGY, grounder=grounder, revisions=lambda data: PHONE, **kwargs)
    probe = p.execute(mixed())
    plain = probe.state["budget_usage"]["constraints"]["C2"]["model_calls"]
    run = p.execute(mixed(), budgets=BudgetLimits(constraint=ResourceLimits(model_calls=plain)))
    check("a constraint-scope limit the plain constraint fits in: C2's work is the same as without the limit, "
          "C1 alone is stopped at its revision",
          [(r["constraint_id"], r["reason_code"]) for r in o.log_of(run) if r["source"] == "link_revision"]
          == [("C1", "budget_exhausted")]
          and run.state["budget_usage"]["constraints"]["C1"]["model_calls"] <= plain
          and not run.revision_calls and work_of(run.state, "C2") == work_of(probe.state, "C2")
          and s.PAGES in p.paths(run) and bool(run.result.shape.strip()))


# --- a person in the loop, with two constraints ------------------------------------------------------------------------

def people():
    grounder = per_constraint(C1=[p.term_gap("C1.M2"), p.has_property, p.has_property],
                              C2=[p.term_gap("C2.M2"), p.has_property, p.has_property])
    run = o.with_revision(o.Run(CONTACT, MAIL, ontology=o.ONTOLOGY, grounder=grounder), by_mention(C1_M2="same", C2_M2=EMAIL))
    g.hitl(run)
    asked, suspended = g.pending(run), run.state
    usage = dict(run.state["budget_usage"]["run"])
    log_at_suspension = json.loads(json.dumps(o.log_of(run)))
    check("HITL: C1's revision changes nothing, so a person is asked about C1 alone; the log so far is in the state",
          asked is not None and asked["request_type"] == "clarify_term" and asked.get("constraint_id", "C1") == "C1"
          and any(r["constraint_id"] == "C1" and r["status"] == "UNCHANGED" for r in log_at_suspension))
    g.answer(run, action="provide", supplied={"term": {"iri": PHONE, "role": "property"}})
    asked_c2 = [r for r in run.linker.requests if r["mention_id"] == "C2.M2"]
    check("  ... after the answer: C1 holds the person's term, C2 is revised once in all, no question left, READY",
          g.pending(run) is None and link_uri(run, "C1", "C1.M2") == PHONE and link_uri(run, "C2", "C2.M2") == EMAIL
          and len(asked_c2) == 1 and [r["status"] for r in records(run, "C2")] == ["REVISED"]
          and run.result.status == "READY" and p.paths(run) == {PHONE, EMAIL})
    check("  ... the resume adds to the budget and keeps every record logged before the question",
          run.state["budget_usage"]["run"]["model_calls"] >= usage["model_calls"]
          and o.log_of(run)[:len(log_at_suspension)] == log_at_suspension)
    check("  ... the person's term is not revised again by anyone: no Linker request on C1.M2 after the answer",
          [r["mention_id"] for r in run.linker.requests].count("C1.M2") == 1
          and not any(r["constraint_id"] == "C1" and r["source"] == "link_revision" and r["status"] == "REVISED"
                      for r in o.log_of(run)))
    try:
        run.system.resume_with_interaction(suspended, {"interaction_id": asked["interaction_id"], "action": "provide",
                                                       "option_id": None, "note": None,
                                                       "supplied": {"term": {"iri": EMAIL, "role": "property"}}})
        late = None
    except InteractionRefused as exc:
        late = exc.code
    check("  ... a late second answer to the spent question is refused, and changes nothing",
          late == "interaction_consumed" and link_uri(run, "C1", "C1.M2") == PHONE)

    # Another system instance does not know the state was spent: owns that. Whatever
    # it does with it, neither the spent state nor the finished run changes. Its acceptance is NOT asserted here.
    finished = json.dumps(o.log_of(run)), json.dumps(suspended["link_revision_log"])
    other = o.System(run.config, models=run.models, run_id_factory=lambda: run.run_id,
                     ontology_linker_runner_factory=run.linker_factory, interaction_mode="hitl")
    try:
        other.resume_with_interaction(suspended, {"interaction_id": asked["interaction_id"], "action": "provide",
                                                  "option_id": None, "note": None,
                                                  "supplied": {"term": {"iri": EMAIL, "role": "property"}}})
    except InteractionRefused:
        pass
    check("  ... another system answering the spent state changes neither that state nor the finished run",
          (json.dumps(o.log_of(run)), json.dumps(suspended["link_revision_log"])) == finished
          and link_uri(run, "C1", "C1.M2") == PHONE and run.result.status == "READY")


# --- batch runs: every item its own system, state and budget; the models shared, in JSONL order -------------------

def batch_models(*items, revisions):
    """The models of a batch, item by item in JSONL order: (kits, grounder replies) each. The Linker is the productive
    runner a run configuration builds; ``revisions`` answers its revision calls by mention text (URI or None)."""
    models = {role: s.ScriptedModel() for role in (*s.system_module.MODEL_ROLES, s.system_module.HITL_DRAFT_ROLE)}
    models[s.SELECTOR_ROLE], links = s.SelectorModel(), {}
    for kits, grounder in items:
        run = o.Run(*kits, grounder=list(grounder))
        links.update(run.linker.links)
        for role, model in run.models.items():
            models[role].replies += model.replies
    models["ontology_mention_extractor"], inner = s.KitMentions(links), s.KitLinker(links)
    asked = []

    def linker(messages):
        content = messages[-1]["content"]
        data = json.loads(content[content.rindex("INPUT\n") + len("INPUT\n"):])
        if "revision" not in data:
            return json.loads(s.KitLinker.invoke(inner, messages).content)
        asked.append(data["mention"]["text"])
        uri = revisions.get(data["mention"]["text"])
        ref = next((c["candidate_ref"] for c in data["candidates"] if c["uri"] == uri), None)
        return {"outcome": "linked" if ref else "no_link", "candidate_ref": ref,
                "no_link_reason": None if ref else "no_suitable_candidate", "rationale": "revised"}
    models["ontology_linker"] = o._Forever(linker)
    return models, asked


def item_file(outcome, item_id, name):
    return tb.read_json(os.path.join(tb.item(outcome, item_id).directory, name))


def item_details(outcome, item_id):
    from text2shacl.runtime.persistence.records import load_case_details
    return load_case_details(tb.item(outcome, item_id).directory)


def item_revisions(outcome, item_id):
    return (item_details(outcome, item_id).get("completion") or {}).get("link_revisions") or []


def item_shape(outcome, item_id):
    return tb.turtle(os.path.join(tb.item(outcome, item_id).directory, "shapes.ttl"))


LINES = [{"id": "a", "constraint": CONTACT["text"]}, {"id": "b", "constraint": PAGES["text"]}]
REVISE = {"emergency contact": PHONE, "mailing email": EMAIL}


def independent():
    shared = {"input": {"ontology": o.ONTOLOGY}}
    models, asked = batch_models(((CONTACT_WORDED,), [p.term_gap("C1.M2"), p.has_property]), ((PAGES,), [p.has_property]),
                                 revisions=REVISE)
    outcome = tb.execute_run(tb.load("lr-independent", "independent", LINES, **shared), models=models, cwd=tb.TMP)
    alone_models, _ = batch_models(((PAGES,), [p.has_property]), revisions=REVISE)
    alone = tb.execute_run(tb.load("lr-independent-b", "independent", LINES[1:], **shared), models=alone_models, cwd=tb.TMP)
    a = item_revisions(outcome, "a")
    check("independent batch: item a's revision is in a's result alone, item b has none; both READY, the batch READY",
          [(r["constraint_id"], r["source"], r["status"]) for r in a] == [("C1", "link_revision", "REVISED")]
          and item_revisions(outcome, "b") == [] and asked == ["emergency contact"]
          and [i.status for i in outcome.items] == ["READY", "READY"] and outcome.status == "READY"
          and tb.unused(models) == {})
    def published_b(run):
        result = item_file(run, "b", "result.json")
        return (result["shape"]["sha256"], result["status"],
                *(json.dumps(item_details(run, "b")[key], sort_keys=True) for key in ("completion", "contributions", "coverage")))
    check("  ... item b's result is that of b run alone (Shape hash, status, completion, contributions, coverage): "
          "a's revision touches nothing of b",
          tb.isomorphic(item_shape(outcome, "b"), item_shape(alone, "b")) and published_b(outcome) == published_b(alone)
          and tb.paths(item_shape(outcome, "a")) == {tb.URIRef(PHONE)})

    # A person in the loop: item a waits, item b goes on with its own revision; then a is answered by another system
    # of the same configuration (a batch keeps an item's state, not its system).
    hitl = {**shared, "system": {"interaction_mode": "hitl"}}
    mail = [{"id": "a", "constraint": CONTACT["text"]}, {"id": "b", "constraint": MAIL["text"]}]
    models, asked = batch_models(((CONTACT_WORDED,), [p.term_gap("C1.M2")]), ((MAIL_WORDED,), [p.term_gap("C1.M2"), p.has_property]),
                                 revisions={"mailing email": EMAIL})
    config = tb.load("lr-hitl", "independent", mail, **hitl)
    outcome = tb.execute_run(config, models=models, cwd=tb.TMP)
    waiting, b_before = tb.item(outcome, "a"), item_file(outcome, "b", "result.json")
    request = waiting.interaction
    check("HITL batch: item a waits on clarify_term after its revision changed nothing, item b is READY with its own "
          "revision; the batch is SUSPENDED",
          waiting.status == "SUSPENDED" and request["request_type"] == "clarify_term"
          and [(r["status"]) for r in waiting.state["link_revision_log"]] == ["UNCHANGED"]
          and [r["status"] for r in item_revisions(outcome, "b")] == ["REVISED"] and tb.item(outcome, "b").status == "READY"
          and outcome.status == "SUSPENDED" and asked == ["emergency contact", "mailing email"])
    models["grounder"].replies.append(p.has_property)
    other = s.system_module.FullWorkflow.from_run_config(config, models=models)
    used = dict(waiting.state["budget_usage"]["run"])
    result, state = other.resume_with_interaction(waiting.state, {
        "interaction_id": request["interaction_id"], "action": "provide", "option_id": None, "note": None,
        "supplied": {"term": {"iri": PHONE, "role": "property"}}})
    check("  ... a's answer, through a new system: a holds the person's term, READY, its own log kept and grown; "
          "no revision asked again; b's result untouched",
          result.status == "READY" and tb.paths(tb.Graph().parse(data=result.shape, format="turtle")) == {tb.URIRef(PHONE)}
          and [r["status"] for r in state["link_revision_log"]][:1] == ["UNCHANGED"]
          and asked == ["emergency contact", "mailing email"]
          and state["budget_usage"]["run"]["model_calls"] >= used["model_calls"]
          and item_file(outcome, "b", "result.json") == b_before)


UNLINKED_AUTHOR = p.kit(s.CORE_TEXT, ("Book", "CLASS", s.BOOK, s.CLASS), ("author", "CLASS", None, ()))  # A new role


# Flags a root whose author property shape (with a minCount: Text2SHACL's) stands beside another root's author group on the
# same class: only in the combined document, where the sibling contributes the second author group.
AUTHOR_BESIDE = (
    "@prefix sh: <http://www.w3.org/ns/shacl#> .\n"
    "<urn:rules#AuthorBeside> a sh:NodeShape ; sh:targetSubjectsOf sh:targetClass ;\n"
    "  sh:sparql [ sh:message \"another shape constrains author on this class\" ; sh:select \"\"\"\n"
    "    SELECT $this WHERE { $this <http://www.w3.org/ns/shacl#targetClass> ?c ;\n"
    "        <http://www.w3.org/ns/shacl#property> ?p . ?p <http://www.w3.org/ns/shacl#path> <" + s.AUTHOR + "> ;\n"
    "        <http://www.w3.org/ns/shacl#minCount> ?m .\n"
    "      ?o <http://www.w3.org/ns/shacl#targetClass> ?c ; <http://www.w3.org/ns/shacl#property> ?q .\n"
    "      ?q <http://www.w3.org/ns/shacl#path> <" + s.AUTHOR + "> . FILTER (?o != $this) }\"\"\" ] .\n")
# A CURRENT sibling supplies the second author group; no baseline/merge mechanism.
AUTHOR_MAX = {**p.kit("Each Book may have at most three authors.",
                     ("Book", "CLASS", s.BOOK, s.CLASS), ("author", "PROPERTY", s.AUTHOR, s.OBJECT)),
              "ground": s.grounded(lambda messages: {
                  "kind": "CARDINALITY", "max_count": 3,
                  "path": [{"property": s.ref(messages, s.AUTHOR), "inverse": False}]})}


def combined():
    """A combined batch whose merged document fails through item a's root alone, a's author term having come from a
    LinkRevision. A's route is compiled Core — never corrected and never rerouted to the direct synthesizer —
    so no document recovery can help it: the round ends not_recoverable, and the revision is neither repeated nor
    recorded again."""
    blocks = dict(files={"rules.ttl": AUTHOR_BESIDE}, validation={"custom_shacl_for_shacl": ["rules.ttl"]})
    models, asked = batch_models(((UNLINKED_AUTHOR,), [p.term_gap("C1.M2"), s.CORE["ground"]("C1")]),
                                 ((AUTHOR_MAX,), [AUTHOR_MAX["ground"]("C1")]), revisions={"author": s.AUTHOR})
    outcome = tb.execute_run(tb.load("lr-combined", "combined", [{"id": "a", "constraint": UNLINKED_AUTHOR["text"]},
               {"id": "b", "constraint": AUTHOR_MAX["text"]}], **blocks), models=models, cwd=tb.TMP)
    final, a = outcome.combined, item_revisions(outcome, "a")
    check("combined batch: a's author came from a revision; the merged document fails through a alone, whose "
          "compiled Core route nothing recovers (no route fallback): one round, NOT_RECOVERABLE, terminal "
          "not_recoverable naming (a, C1); not accepted",
          asked == ["author"] and final["recoveries"] == [{"round": 1, "item": "a", "constraints": ["C1"],
                                                            "scope": "COMBINED", "outcome": "NOT_RECOVERABLE"}]
          and {k: final["terminal"][k] for k in ("reason", "items", "constraints")}
          == {"reason": "not_recoverable", "items": ["a"], "constraints": ["C1"]}
          and final["status"] == "INCOMPLETE" and not outcome.valid and outcome.exit_code == 1
          and tb.unused(models) == {} and not models["direct_synthesizer"].calls)
    check("  ... the revision is neither repeated nor recorded again: a's log is the one revision",
          [(r["source"], r["status"]) for r in a] == [("link_revision", "REVISED")])
    check("  ... item b is never resumed and has no revision; neither item has a recovery run",
          item_revisions(outcome, "b") == []
          and not any(os.path.exists(os.path.join(tb.item(outcome, i).directory, "trace", "recovery-1"))
                      for i in ("a", "b")))


def main():
    try:
        one_generation()
        budgets()
        people()
        independent()
        combined()
    finally:
        shutil.rmtree(tb.TMP, ignore_errors=True)
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
