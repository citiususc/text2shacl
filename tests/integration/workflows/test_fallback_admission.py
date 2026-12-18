"""HITL_DRAFT_FALLBACK is a last-resort recovery route, with an eligibility gate and an admission gate of its own.

Eligibility (``system._undrafted``): a draft is requested only for a top-level constraint with no admissible artifact in
force, and only when recovery is meaningful:

E1  an approved artifact in force blocks it (``tests/integration/workflows/test_approved_artifact_preservation.py`` A); an explicit later
    invalidation reopens recovery (``tests/integration/workflows/test_unapproved_artifact_admission.py`` D); a rejected or unchecked artifact
    with no approved successor is no contribution, so recovery is requested (``tests/integration/workflows/test_unapproved_artifact_admission.py``
    A, E). Re-checked here from the fallback's side;
E2  a statement the Decomposer excluded as NOT_SHACL_EXPRESSIBLE is no constraint: nothing drafts it, and an
    exclusion-only requirement stays without SHACL;
E3  a run-level software failure (a broken invariant, ``system_error``) is terminal: no draft hides it. A constraint-local
    operational failure (a backend failure) is recoverable: a draft is requested, with that stage and code. Resource
    exhaustion leaves R4 (no model call) only.

Admission (``hitl_draft_fallback.draft_admission``, applied to R3 and R4 by the route, and the threshold and target
checks again by ``review.contributions``): a draft must be structurally usable and pass the faithfulness floor, and

A1  keep every explicit quantitative threshold of its constraint's text (``semantic_completion.unpreserved_thresholds``):
    "at least 100 authors" is never admitted as ``sh:minCount 1`` (R4) nor as a presence-only query (R3);
A2  keep the threshold's side: "at most one" is never admitted as ``sh:minCount 1``, "no more than one" never as
    ``sh:maxCount 0``;
A3  name only authorized ontology terms (the selection's target, linked and configured terms, standard vocabulary);
A4  keep the decided target;
A5  a draft the route refused never becomes a contribution, and a draft is never READY.

Scripted end to end (no provider); A5's re-check is state-level, on a run's own state.

    python tests/integration/workflows/test_fallback_admission.py
"""

import copy
import os

HERE = os.path.dirname(os.path.abspath(__file__))

from rdflib import SH, Graph, URIRef  # noqa: E402

import tests.support.workflow as s  # noqa: E402
from tests.support.workflow import EX, Run  # noqa: E402
from tests.integration.workflows.test_semantic_completion_pipeline import book, execute, replacing  # noqa: E402

from text2shacl.runtime.execution_budget import BudgetLimits, ResourceLimits  # noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.generation import core_generator# noqa: E402
from text2shacl.generation import hitl_draft_fallback as draft_module# noqa: E402
from text2shacl.composition import review_records as review_module# noqa: E402

CHECKS = []
DRAFT_ROLE = system_module.HITL_DRAFT_ROLE
AUTHOR_LINK = ("author", "PROPERTY", s.AUTHOR, s.OBJECT)
# An unusable grounding, twice (the Grounder's one repair): the normal path stops at GROUNDING.
UNUSABLE = {"status": "GROUNDED", "expression": {"kind": "CARDINALITY", "min_count": 1, "path": [{"property": "X99"}]}}
PRESENCE = f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{s.AUTHOR}> ?a . }} }}"
AT_LEAST_100 = (f"SELECT DISTINCT $this WHERE {{ OPTIONAL {{ $this <{s.AUTHOR}> ?a . }} }} GROUP BY $this "
                f"HAVING (COUNT(DISTINCT ?a) < 100)")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def drafted(query, uncertainties=()):
    return {"status": "DRAFTED", "constraint_id": "C1", "select_query": query, "used_iris": [s.AUTHOR],
            "summary": "a best-effort reading", "uncertainties": list(uncertainties)}


def recovery(text, *r3_replies, **options):
    """A one-constraint run whose normal path stops at grounding, so completion asks for a draft; R3 answers
    ``r3_replies`` in order. With none, R3's call fails (no script: a backend failure) and R4 is what remains."""
    run = Run(book(text, AUTHOR_LINK), grounder=[UNUSABLE, UNUSABLE]).script(DRAFT_ROLE, *r3_replies)
    return execute(run, **options)


def contribution(run, cid="C1"):
    return next(c for c in run.result.details["contributions"] if c["constraint_id"] == cid)


def draft(run, cid="C1"):
    return next((d for d in run.state.get("hitl_drafts") or [] if d["constraint_id"] == cid), None)


def codes(item):
    return {(r["stage"], r["code"]) for r in item["review_reasons"]}


def document(run):
    return Graph().parse(data=run.result.shape, format="turtle") if run.result.shape else Graph()


def counts(run, predicate):
    return {o.toPython() for o in document(run).objects(None, predicate)}


def admitted(run, cid="C1"):
    item = contribution(run, cid)
    return item["included"] and item["generation_mode"] == "HITL_DRAFT_FALLBACK"


def is_r4(run):
    return (draft(run) or {}).get("summary") == "Deterministic cardinality interpretation (R4)."


# -- E1. eligibility: what an approved, an invalidated and a rejected artifact leave to recovery -------------------

def approved_blocks_fallback():
    run = execute(Run(s.CORE, grounder=[s.CORE["ground"]("C1")]))
    check("E1: an approved artifact in force: no draft requested (no call, node not applicable), READY",
          run.calls(DRAFT_ROLE) == 0 and not run.state.get("hitl_drafts") and run.result.status == "READY"
          and [e["outcome"] for e in run.events("hitl_draft_fallback")] == ["not_applicable"])
    check("E1: the eligibility list is empty for it", system_module._undrafted(run.state) == [])


# -- E2. terminal non-expressibility is never masked ----------------------------------------------------------

def not_expressible_is_not_drafted():
    import dataclasses
    run = Run(s.CORE, grounder=[])
    run.models["decomposer"].replies[:] = [{"constraints": [], "excluded_statements": [
        {"text": s.CORE["text"], "reason": "NOT_SHACL_EXPRESSIBLE"}]}]
    execute(run)
    check("E2: an exclusion-only NOT_SHACL_EXPRESSIBLE requirement: no draft call, no SHACL, FAILED, "
          "NO_EXPRESSIBLE_CONSTRAINT",
          run.calls(DRAFT_ROLE) == 0 and not run.result.shape and run.result.status == "FAILED"
          and run.result.details["completion"]["outcome"] == "NO_EXPRESSIBLE_CONSTRAINT"
          and not run.result.details["hitl_drafts"])

    extra = "Its address must really exist."
    text = "Every Book must have an author."
    run = Run(book(text, AUTHOR_LINK), grounder=[UNUSABLE, UNUSABLE]).script(DRAFT_ROLE, drafted(PRESENCE))
    run.request = dataclasses.replace(run.request, constraint=f"{text} {extra}")
    run.models["decomposer"].replies[:] = [{"constraints": [{"text": text, "logical_operator": None}],
                                            "excluded_statements": [{"text": extra, "reason": "NOT_SHACL_EXPRESSIBLE"}]}]
    execute(run)
    sent = [m for call in run.models[DRAFT_ROLE].calls for m in call]
    check("E2: beside a recoverable constraint, only the constraint is drafted: one call, about C1, the excluded "
          "statement in no draft request",
          run.calls(DRAFT_ROLE) == 1 and [d["constraint_id"] for d in run.state["hitl_drafts"]] == ["C1"]
          and not any(extra in str(getattr(m, "content", m)) for m in sent))
    check("E2: the exclusion stays explicit: DECOMPOSITION/NOT_SHACL_EXPRESSIBLE in the document's reasons",
          ("DECOMPOSITION", "NOT_SHACL_EXPRESSIBLE") in {(r["stage"], r["code"]) for r in run.result.review_reasons})


# -- E3. operational and system failures ------------------------------------------------------------------------

def failures_are_classified():
    broken = {"constraint_plans": [], "constraint_planning_error": {
        "type": "inconsistent_input", "message": "a broken invariant", "constraint_id": "C1"}}
    run = replacing(Run(s.CORE, grounder=[s.CORE["ground"]("C1")]), "constraint_planner",
                    lambda view, calls: broken)
    check("E3: a run-level software failure (system_error, a broken invariant): no draft hides it — no call, "
          "nothing eligible, FAILED, SOFTWARE_FAILURE",
          run.result.details["system_error"]["type"] == "inconsistent_input" and run.calls(DRAFT_ROLE) == 0
          and system_module._undrafted(run.state) == [] and run.result.status == "FAILED"
          and run.result.details["completion"]["outcome"] == "SOFTWARE_FAILURE")

    down = {"semantic_groundings": [], "constraint_grounding_inputs": [],
            "semantic_grounding_error": {"type": "backend", "message": "the provider is down", "constraint_id": "C1"}}
    run = Run(book("Every Book must have an author.", AUTHOR_LINK), grounder=[]).script(DRAFT_ROLE, drafted(PRESENCE))
    run = replacing(run, "semantic_grounder", lambda view, calls: down)
    outcome = (draft(run) or {}).get("normal_path_outcome") or {}
    check("E3: a constraint-local backend failure is recoverable: one draft requested, its outcome the failure's own "
          "stage and code, admitted as REVIEW_REQUIRED",
          not run.result.details["system_error"] and run.calls(DRAFT_ROLE) == 1
          and (outcome.get("stage"), outcome.get("reason_code")) == ("GROUNDING", "grounding_backend_failure")
          and admitted(run) and contribution(run)["status"] == "REVIEW_REQUIRED")

    run = Run(book("Every Book must have an author.", AUTHOR_LINK), grounder=[])
    execute(run, budgets=BudgetLimits(run=ResourceLimits(model_calls=2)))
    check("E3: model calls exhausted: no R3 call (nothing to attempt), R4 recovers with no call",
          run.calls(DRAFT_ROLE) == 0 and is_r4(run) and admitted(run))


# -- A1. explicit numbers -----------------------------------------------------------------------------------------

def numeric_threshold_is_kept():
    text = "Every Book must have at least 100 authors."
    run = recovery(text)
    record = draft(run)
    check("A1 (R4): 'at least 100 authors' is never admitted as sh:minCount 1: no draft contribution, no minCount 1",
          not admitted(run) and 1 not in counts(run, SH.minCount))
    # R4 abstains before generating (its bounded domain, B): a number is outside it; the Core threshold check of the
    # admission still guards any Core draft (A2's draft_admission checks).
    check("A1 (R4): the constraint is FAILED, the refusal explicit: R4 abstains (unsupported_fallback_semantics, "
          "QUANTITY), never a weaker Shape",
          contribution(run)["status"] == "FAILED" and record["status"] == "FAILED"
          and record["reason_code"] == "unsupported_fallback_semantics" and "QUANTITY" in (record["detail"] or "")
          and ("HITL_DRAFT_FALLBACK", "unsupported_fallback_semantics") in codes(contribution(run)))
    check("A1 (R4): provenance kept: the normal path's stage and code, R3's own outcome, the admission failures",
          (record["normal_path_outcome"] or {}).get("stage") == "GROUNDING"
          and record["trace"].get("r3_outcome") == "backend"
          and [f["code"] for f in record["trace"].get("r4_admission_failures") or []] == ["unsupported_fallback_semantics"])
    check("E1: a refused recovery is not requested again for the same stop: one fallback visit, one R3 call",
          [e["outcome"] for e in run.events("hitl_draft_fallback")] == ["completion_fallback"]
          and run.calls(DRAFT_ROLE) == 1 and system_module._undrafted(run.state) == [])
    check("A1 (R4): no R4 interpretation assumption is recorded for a reading that was not applied",
          not any(a["constraint_id"] == "C1" and (a.get("basis") or {}).get("origin") == "DETERMINISTIC_FALLBACK"
                  or a.get("origin") == "DETERMINISTIC_FALLBACK" for a in run.state.get("semantic_assumptions") or []))

    run = recovery(text, drafted(PRESENCE), drafted(PRESENCE))
    check("A1 (R3): a presence-only query for 'at least 100 authors' is not admitted: refused at preflight "
          "(unpreserved_threshold, within its one retry), and R4 refused too",
          not admitted(run) and run.calls(DRAFT_ROLE) == 2
          and "unpreserved_threshold" in draft(run)["trace"]["preflight_codes"] and PRESENCE not in run.result.shape)

    run = recovery(text, drafted(AT_LEAST_100))
    check("A1 (R3) control: a draft that keeps 100 is admitted, REVIEW_REQUIRED, one call",
          admitted(run) and run.calls(DRAFT_ROLE) == 1 and "< 100" in run.result.shape
          and contribution(run)["status"] == "REVIEW_REQUIRED")

    run = recovery("Every Book must have at least one author.")
    check("A1 (R4) control: 'at least one author' as sh:minCount 1 keeps its threshold: admitted, REVIEW_REQUIRED",
          is_r4(run) and admitted(run) and 1 in counts(run, SH.minCount)
          and contribution(run)["status"] == "REVIEW_REQUIRED")


# -- A2. comparator side ------------------------------------------------------------------------------------------

def comparator_side_is_kept():
    run = recovery("Every Book must have at most one author.")
    check("A2 (R4): 'at most one author' is never admitted as sh:minCount 1: R4 abstains",
          not admitted(run) and 1 not in counts(run, SH.minCount)
          and draft(run)["reason_code"] == "unsupported_fallback_semantics")

    run = recovery("Every Book must have no more than one author.")
    check("A2 (R4): 'no more than one author' is never admitted as sh:maxCount 0: R4 abstains",
          not admitted(run) and 0 not in counts(run, SH.maxCount)
          and draft(run)["reason_code"] == "unsupported_fallback_semantics")

    core = draft(recovery("Every Book must have at least one author."))["artifact"]   # sh:minCount 1
    absent = draft(recovery("Every Book must not have an author."))["artifact"]        # sh:maxCount 0
    target, authorized = {"kind": "CLASS", "iri": s.BOOK}, {s.AUTHOR}

    def refusal(artifact, text):
        return [f["code"] for f in draft_module.draft_admission(artifact, text=text, target=target, authorized=authorized)]
    check("A2 (Core admission): sh:minCount 1 keeps neither 'at least 100' nor 'at most one' (its side reversed); "
          "sh:maxCount 0 does not keep 'no more than one'",
          refusal(core, "Every Book must have at least 100 authors.") == ["unpreserved_threshold"]
          and refusal(core, "Every Book must have at most one author.") == ["unpreserved_threshold"]
          and refusal(absent, "Every Book must have no more than one author.") == ["unpreserved_threshold"]
          and refusal(core, "Every Book must have at least one author.") == [])

    run = recovery("Every Book must not have an author.")
    check("A2 (R4) control: a prohibition with no threshold is still R4's sh:maxCount 0, admitted",
          is_r4(run) and admitted(run) and 0 in counts(run, SH.maxCount))


# -- A3/A4. authorized terms and the decided target ---------------------------------------------------------------

class patched:
    def __init__(self, owner, name, wrap):
        self.owner, self.name, self.wrap = owner, name, wrap

    def __enter__(self):
        self.original = getattr(self.owner, self.name)
        setattr(self.owner, self.name, self.wrap(self.original))

    def __exit__(self, *exc):
        setattr(self.owner, self.name, self.original)


def _replace(artifact, old, new):
    graph = Graph()
    for triple in artifact["graph"]:
        graph.add(tuple(new if term == old else term for term in triple))
    return {**artifact, "graph": graph}


def authority_and_target_are_kept():
    run = recovery("Every Book must have an author.", {**drafted(f"SELECT DISTINCT $this WHERE {{ $this <{EX}invented> ?v . }}"),
                                                        "used_iris": [EX + "invented"]})
    check("A3 (R3): a query naming an IRI outside the authorized terms is refused at preflight (unauthorized_iri)",
          "unauthorized_iri" in draft(run)["trace"]["preflight_codes"] and EX + "invented" not in run.result.shape)

    def foreign_path(original):
        return lambda *a, **k: _replace(original(*a, **k), URIRef(s.AUTHOR), URIRef(EX + "invented"))
    with patched(core_generator, "generate_core_artifact", foreign_path):
        run = recovery("Every Book must have an author.")
    check("A3 (R4): an artifact naming an unauthorized term is not admitted (unauthorized_iri)",
          not admitted(run) and EX + "invented" not in (run.result.shape or "")
          and draft(run)["reason_code"] == "unauthorized_iri")

    def other_target(original):
        return lambda *a, **k: _replace(original(*a, **k), URIRef(s.BOOK), URIRef(s.PERSON))
    with patched(core_generator, "generate_core_artifact", other_target):
        run = recovery("Every Book must have an author.")
    check("A4 (R4): an artifact whose target is not the decided one is not admitted (target_mismatch)",
          not admitted(run) and draft(run)["reason_code"] == "target_mismatch")

    def sparql_other_target(original):
        return lambda cid, target, *rest: original(cid, {**target, "iri": s.PERSON}, *rest)
    with patched(draft_module, "build_sparql_artifact", sparql_other_target):
        run = recovery("Every Book must have an author.", drafted(PRESENCE))
    check("A4 (R3): a draft built on another target is refused (target_mismatch), and R4 recovers on the decided one",
          draft(run)["trace"].get("r3_outcome") == "target_mismatch" and is_r4(run) and admitted(run)
          and str(s.PERSON) not in {str(o) for o in document(run).objects(None, SH.targetClass)})


# -- A5. a refused draft never becomes a contribution; a draft is never READY --------------------------------------

def refused_draft_is_never_final():
    run = recovery("Every Book must have at least one author.")
    check("A5: precondition — an admitted R4 draft (sh:minCount 1)", is_r4(run) and admitted(run))
    state = copy.deepcopy(run.state)
    state["constraints"] = [{**c, "text": "Every Book must have at least 100 authors."} for c in state["constraints"]]
    items = review_module.contributions(state)
    review_module.compose(items)
    check("A5: the same draft under 'at least 100 authors' is no contribution (the result's own threshold re-check)",
          not items[0]["included"] and items[0]["status"] == "FAILED")

    state = copy.deepcopy(run.state)
    state["hitl_drafts"] = [{**d, "status": "FAILED", "reason_code": "unpreserved_threshold"} for d in state["hitl_drafts"]]
    items = review_module.contributions(state)
    review_module.compose(items)
    check("A5: a draft the route refused (FAILED, its artifact still on the record) is no contribution",
          not items[0]["included"] and items[0]["status"] == "FAILED"
          and ("HITL_DRAFT_FALLBACK", "unpreserved_threshold") in codes(items[0]))

    state = copy.deepcopy(run.state)
    state["semantic_assumptions"] = []
    items = review_module.contributions(state)
    review_module.compose(items)
    check("A5: an admitted draft is REVIEW_REQUIRED even with no assumption: never READY, marked as a draft",
          items[0]["included"] and items[0]["status"] == "REVIEW_REQUIRED"
          and ("HITL_DRAFT_FALLBACK", "hitl_draft") in codes(items[0]))
    check("A5: the run with an admitted draft is REVIEW_REQUIRED, not READY, and not emitted as valid",
          run.result.status == "REVIEW_REQUIRED" and not run.result.valid)


# -- adversarial edges (independent review) --------------------------------------------------------------------

def fractional_and_datatype_edges():
    from rdflib import Literal as RDFLiteral
    from text2shacl.understanding.grounding.semantic_completion import unpreserved_thresholds
    presence = "SELECT DISTINCT $this WHERE { FILTER NOT EXISTS { $this <http://e.example/p> ?v } }"
    check("A1: a fractional threshold below 1 is no 0/1 pattern: 'at least 0.5' is not kept by a presence query",
          [m["value"] for m in unpreserved_thresholds("p must be at least 0.5", query=presence)] == ["0.5"])
    below = 'SELECT DISTINCT $this WHERE { $this <http://e.example/p> ?v . FILTER(?v <= 1.5) }'
    exact = 'SELECT DISTINCT $this WHERE { $this <http://e.example/p> ?v . FILTER(?v < 2.5) }'
    check("A1: an integer neighbour keeps only an integer threshold: 'at least 2.5' is not kept by <= 1.5, is by < 2.5",
          unpreserved_thresholds("p must be at least 2.5", query=below)
          and not unpreserved_thresholds("p must be at least 2.5", query=exact))

    run = recovery("Every Book must have at least one author.")
    artifact = copy.copy(draft(run)["artifact"])
    graph = Graph()
    for triple in artifact["graph"]:
        graph.add(triple)
    node = next(graph.subjects(SH.path, URIRef(s.AUTHOR)))
    graph.add((node, SH.hasValue, RDFLiteral("x", datatype=URIRef("http://evil.example/type"))))
    failures = draft_module.draft_admission({**artifact, "graph": graph}, text="Every Book must have at least one author.",
                                            target={"kind": "CLASS", "iri": s.BOOK}, authorized={s.AUTHOR})
    check("A3: a literal's datatype IRI is a name too: an unauthorized one is refused (unauthorized_iri)",
          "http://evil.example/type" in " ".join(f["detail"] for f in failures if f["code"] == "unauthorized_iri"))
    check("A3 control: the admitted R4 artifact itself passes the same admission",
          draft_module.draft_admission(draft(run)["artifact"], text="Every Book must have at least one author.",
                                       target={"kind": "CLASS", "iri": s.BOOK}, authorized={s.AUTHOR}) == [])


# -- C. SPARQL comparison direction (a violation query states the opposite of the requirement) ------------------

def sparql_comparison_direction():
    from text2shacl.understanding.grounding.semantic_completion import unpreserved_thresholds

    def kept(text, where, having=False):
        query = (f"SELECT DISTINCT $this WHERE {{ OPTIONAL {{ $this <{s.AUTHOR}> ?a . }} }} GROUP BY $this HAVING ({where})"
                 if having else f"SELECT DISTINCT $this WHERE {{ {where} }}")
        return not unpreserved_thresholds(text, query=query)

    count = "COUNT(DISTINCT ?a)"
    value = f"$this <{s.PAGES}> ?v . "
    check("C1: 'at least 100' — the violation count < 100 (or <= 99) is kept; count > 100 and count >= 100 are not",
          kept("at least 100 authors", f"{count} < 100", True) and kept("at least 100 authors", f"{count} <= 99", True)
          and not kept("at least 100 authors", f"{count} > 100", True)
          and not kept("at least 100 authors", f"{count} >= 100", True))
    check("C2: 'at most 5' — count > 5 is kept; count < 5 is not",
          kept("at most 5 authors", f"{count} > 5", True) and not kept("at most 5 authors", f"{count} < 5", True))
    check("C3: strictness — 'more than 3': count <= 3 (or < 4) is kept; count < 3 (3 itself left valid) is not",
          kept("more than 3 authors", f"{count} <= 3", True) and kept("more than 3 authors", f"{count} < 4", True)
          and not kept("more than 3 authors", f"{count} < 3", True))
    check("C4: decimal — 'at least 0.5': ?v < 0.5 is kept; ?v > 0.5 is not, and no integer neighbour stands for 0.5",
          kept("pages must be at least 0.5", value + "FILTER(?v < 0.5)")
          and not kept("pages must be at least 0.5", value + "FILTER(?v > 0.5)")
          and not kept("pages must be at least 0.5", value + "FILTER(?v <= -0.5)"))
    check("C5: exact — 'exactly 3': count != 3, or count < 3 || count > 3, is kept; count = 3 alone is not",
          kept("exactly 3 authors", f"{count} != 3", True) and kept("exactly 3 authors", f"{count} < 3 || {count} > 3", True)
          and not kept("exactly 3 authors", f"{count} = 3", True))
    check("C6: negated context — inside NOT EXISTS the comparison states the requirement itself: '> 18' kept, '< 18' not",
          kept("an author whose age is over 18", f"FILTER NOT EXISTS {{ $this <{s.AUTHOR}> ?x . ?x <{s.AGE}> ?g . FILTER(?g > 18) }}")
          and not kept("an author whose age is over 18",
                       f"FILTER NOT EXISTS {{ $this <{s.AUTHOR}> ?x . ?x <{s.AGE}> ?g . FILTER(?g < 18) }}")
          and kept("an author whose age is over 18", f"$this <{s.AUTHOR}> ?x . ?x <{s.AGE}> ?g . FILTER(!(?g > 18))"))
    check("C7: a comparison whose polarity is not read (inside IF) is not taken as keeping the threshold",
          not kept("at least 100 authors", f"IF({count} < 100, true, false)", True))
    check("C8: 'between 10 and 500' — ?v < 10 || ?v > 500 is kept; ?v > 10 && ?v < 500 (the range itself) is not",
          kept("between 10 and 500 pages", value + "FILTER(?v < 10 || ?v > 500)")
          and not kept("between 10 and 500 pages", value + "FILTER(?v > 10 && ?v < 500)"))

    length = f"$this <{s.AUTHOR}> ?x . "
    check("C9: a negation right before the comparison turns it round — 'cannot exceed three': STRLEN > 3 (the "
          "violation) is kept, STRLEN <= 3 is not (invoice-23/C2 shape)",
          kept("cannot exceed three characters", length + "FILTER(STRLEN(STR(?x)) > 3)")
          and not kept("cannot exceed three characters", length + "FILTER(STRLEN(STR(?x)) <= 3)")
          and kept("must not be more than 5 authors", f"{count} > 5", True))
    core = draft(recovery("Every Book must have at least one author."))["artifact"]   # sh:minCount 1
    check("C9 (Core): the same reading for a Core bound — 'cannot have fewer than one' is kept by sh:minCount 1; "
          "'cannot have more than one' is not",
          not unpreserved_thresholds("A Book cannot have fewer than one author.", core)
          and unpreserved_thresholds("A Book cannot have more than one author.", core))
    check("C11: a comparison nested in another expression is not read: (count < 100) = false, (count < 100) IN "
          "(false) — both the opposite violation — keep nothing (independent review)",
          not kept("at least 100 authors", f"({count} < 100) = false", True)
          and not kept("at least 100 authors", f"({count} < 100) IN (false)", True)
          and not kept("at least 100 authors", f"COALESCE({count} < 100, false)", True))
    check("C12: a violation ANDing below and above one number reports nothing ('at least 3 and at most 3': "
          "count < 3 && count > 3) — contradictory; the OR of both is kept (independent review)",
          not kept("at least 3 authors and at most 3 authors", f"{count} < 3 && {count} > 3", True)
          and kept("at least 3 authors and at most 3 authors", f"{count} < 3 || {count} > 3", True))
    check("C13: IN / NOT IN of a number is a comparison: 'at least 3' with count IN (3) is reversed, not ignored",
          not kept("at least 3 authors", f"{count} < 3 && {count} IN (3)", True)
          and kept("exactly 3 authors", f"{count} NOT IN (3)", True))
    check("C14: a contracted negation is read: \"doesn't exceed three\" — count > 3 kept, count <= 3 not",
          kept("Every Book's author count doesn't exceed three.", f"{count} > 3", True)
          and not kept("Every Book's author count doesn't exceed three.", f"{count} <= 3", True))
    check("C10: a negated 'exactly' or 'between' is not read: nothing keeps it",
          not kept("not exactly 3 authors", f"{count} = 3", True)
          and not kept("not between 10 and 500 pages", value + "FILTER(?v >= 10 && ?v <= 500)"))

    reversed_query = (f"SELECT DISTINCT $this WHERE {{ OPTIONAL {{ $this <{s.AUTHOR}> ?a . }} }} GROUP BY $this "
                      f"HAVING (COUNT(DISTINCT ?a) > 100)")
    run = recovery("Every Book must have at least 100 authors.", drafted(reversed_query), drafted(reversed_query))
    check("C (R3): a draft writing 100 in the reversed direction is refused at preflight (unpreserved_threshold, "
          "within its one retry); no contribution",
          not admitted(run) and "unpreserved_threshold" in draft(run)["trace"]["preflight_codes"]
          and "> 100" not in (run.result.shape or ""))


# -- B. R4's bounded semantic domain ----------------------------------------------------------------------------

def r4_reason(run):
    record = draft(run) or {}
    return record.get("reason_code"), [f["code"] for f in (record.get("trace") or {}).get("r4_admission_failures") or []]


def r4_domain():
    run = recovery("Every Book must have an author.")
    check("B1: existence of the one linked property — R4 sh:minCount 1, admitted", is_r4(run) and admitted(run)
          and 1 in counts(run, SH.minCount))
    run = recovery("Every Book must not have an author.")
    check("B1: absence of the one linked property — R4 sh:maxCount 0, admitted", is_r4(run) and admitted(run)
          and 0 in counts(run, SH.maxCount))

    cases = (
        ("B2 closedness", "Every Book is closed: no property other than an author is allowed."),
        ("B3 pattern", "The author of every Book must match the pattern [A-Z]+."),
        ("B4 exemption", "If a Book is not printed, it is exempt from the author requirement."),
        ("B5 permission/closedness (snik-7/C2 shape)", "A Book may only include an author."),
        ("B5 optional (chemrof-25/C1 shape)", "A single optional author may be specified for a Book."),
        ("B5 threshold + condition (chemrof-4/C2 shape)", "A Book may include at most one author, provided that the author is named."),
        # One family cue beside a plain existence statement: the family alone makes R4 abstain.
        ("B2 closedness beside an existence", "Every Book must have only an author."),
        ("B3 pattern beside an existence", "Every Book must have an author whose name matches the pattern [A-Z]+."),
        ("B4 condition beside an existence", "If a Book is printed, it must have an author."),
        ("B no statement R4 can read", "Every Book is authored."),
        # Independent review: cues a first version missed.
        ("B implicit negation", "Every Book must not fail to have an author."),
        ("B condition (subject to)", "Every Book must have an author subject to approval."),
        ("B value (named)", "Every Book must have an author named Alice."),
        ("B pattern (beginning with)", "Every Book must have an author beginning with A."),
        ("B two statements", "Every Book must have an author and must be published."),
    )
    for name, text in cases:
        run = recovery(text)
        check(f"{name}: R4 abstains — no generic sh:minCount/sh:maxCount, unsupported_fallback_semantics, FAILED",
              not admitted(run) and not counts(run, SH.minCount) and not counts(run, SH.maxCount)
              and r4_reason(run) == ("unsupported_fallback_semantics", ["unsupported_fallback_semantics"])
              and contribution(run)["status"] == "FAILED")
    run = Run(book("Every Book must not have an author or an age.", AUTHOR_LINK, ("age", "PROPERTY", s.AGE, s.DATATYPE)),
              grounder=[UNUSABLE, UNUSABLE])
    execute(run)
    check("B6: several properties — R4 never reads one of them as the whole requirement: abstains",
          not admitted(run) and r4_reason(run)[0] == "unsupported_fallback_semantics")
    run = Run(book("Every Book must have an author with an age.", AUTHOR_LINK, ("age", "PROPERTY", s.AGE, s.DATATYPE)),
              grounder=[UNUSABLE, UNUSABLE])
    execute(run)
    record = draft(run) or {}
    check("B6: two linked properties and no other cue — the property bound alone makes R4 abstain",
          not admitted(run) and record.get("reason_code") == "unsupported_fallback_semantics"
          and "linked properties" in (record.get("detail") or ""))
    closed = (f"SELECT DISTINCT $this WHERE {{ $this ?p ?o . FILTER(?p != <{s.AUTHOR}> && "
              f"?p != <http://www.w3.org/1999/02/22-rdf-syntax-ns#type>) }}")
    run = recovery("Every Book is closed: no property other than an author is allowed.",
                   {**drafted(closed), "used_iris": [s.AUTHOR, "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"]})
    check("B7: R4's domain is R4's alone: an R3 draft for the same closedness requirement is still admitted",
          admitted(run) and not is_r4(run))


def main():
    approved_blocks_fallback()
    not_expressible_is_not_drafted()
    failures_are_classified()
    numeric_threshold_is_kept()
    comparator_side_is_kept()
    authority_and_target_are_kept()
    refused_draft_is_never_final()
    fractional_and_datatype_edges()
    sparql_comparison_direction()
    r4_domain()
    failed = len(CHECKS) - sum(CHECKS)
    print(f"{len(CHECKS)} checks, {'all passed' if not failed else f'{failed} FAILED'}")
    assert not failed


if __name__ == "__main__":
    main()
