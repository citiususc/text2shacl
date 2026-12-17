"""Configured terms as retrieval seeds and the unified retrieval anchors (``text2shacl.understanding.context.retrieval``):
the configured target (only when the target selection's source is configured: its own durable term) and the
applicable configured properties seed retrieval with their real provenance — a ConfiguredTerm id and role, never a
pseudo-mention — and, merged with the Linker's anchors, one entry per URI keeps every source. Retrieval walks the
URIs with their typed sources: an instance target (NODE) is recognised from the graph.

Records from the real ``select_target`` and contract-valid linking results; the real retrieval; no model.

    python tests/unit/understanding/test_ontology_context_retrieval.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import copy
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

import tests.support.workflow as scenarios  # noqa: E402
from tests.support.linking_fixtures import mention, new_result  # noqa: E402
from tests.support.target_selection import Model, configured, pick  # noqa: E402

from text2shacl.understanding.context.initial_retrieval import (  # noqa: E402
    retrieve_constraint_context,
)
from text2shacl.ontology import shared_ontology_graph  # noqa: E402
from text2shacl.understanding.context.retrieval import (  # noqa: E402
    ContextRetrievalError,
    configured_context_seeds,
    context_retrieval_anchors,
    retrieval_uris,
    validate_configured_context_seeds,
    validate_context_retrieval_anchors,
)
from text2shacl.understanding.context.seed import build_constraint_context_seed  # noqa: E402
from text2shacl.understanding.target_selection.result import constraint_target_selection  # noqa: E402
from text2shacl.understanding.target_selection.selector import select_target  # noqa: E402

CHECKS = []
LIB = scenarios.EX
BOOK, AUTHOR, PERSON, B1 = LIB + "Book", LIB + "author", LIB + "Person", LIB + "b1"
SCOPE = "Every Book must have an author."
ONTOLOGY = scenarios.ONTOLOGY + "ex:b1 a ex:Book ; rdfs:label \"b1\" .\n"
GRAPH = shared_ontology_graph(ONTOLOGY)
TARGET = configured("target", BOOK, n=1)
PROPERTY = configured("property", AUTHOR, n=2)


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def constraint(text=SCOPE, cid="C1"):
    return {"constraint_id": cid, "source_requirement": text, "text": text, "logical_operator": None}


LINKED = new_result(SCOPE, mention("Book", "CLASS", BOOK), mention("author", "PROPERTY", AUTHOR))
SEED = build_constraint_context_seed(constraint=constraint(), linking_result=LINKED)


def textual(result=LINKED):
    return constraint_target_selection(result["constraint_id"], select_target(result, scope_text=SCOPE,
                                                                                model=Model(pick("T1"))))


def configured_selection(term, kind, result=LINKED):
    return constraint_target_selection(result["constraint_id"], select_target(
        result, scope_text=SCOPE, model=None, configured_terms=[term], configured_target_kind=kind))


def seeds(selection, terms=(), cid="C1"):
    return configured_context_seeds(constraint_id=cid, target_selection=selection, configured_terms=terms)


def refused(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except ContextRetrievalError as exc:
        return exc.field
    return None


def keys_and_values(value):
    if isinstance(value, dict):
        return set(value) | {str(v) for v in value.values() if not isinstance(v, (dict, list))} \
            | {k for v in value.values() for k in keys_and_values(v)}
    if isinstance(value, list):
        return {k for v in value for k in keys_and_values(v)}
    return set()


def main():
    configured_checks()
    unified_checks()
    refusal_checks()
    record_checks()
    retrieval_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


# -- configured seeds --------------------------------------------------------------------------------------

def configured_checks():
    selection = configured_selection(TARGET, "CLASS")
    check("configured target CLASS ex:Book: one configured seed — the selection's own term id, role target, URI",
          seeds(selection, [TARGET]) == [{"configured_term_id": TARGET["evidence_id"], "role": "target",
                                          "uri": BOOK}])
    node = configured_selection(configured("target", B1, n=1), "NODE")
    check("configured target NODE ex:b1: the seed is its URI and provenance — all retrieval needs (an instance is "
          "recognised from the graph, below); no kind is copied",
          seeds(node) == [{"configured_term_id": "ev:run-1:1", "role": "target", "uri": B1}])
    for kind in ("SUBJECTS_OF", "OBJECTS_OF"):
        selection = configured_selection(configured("target", AUTHOR, n=1), kind)
        check(f"configured {kind} on ex:author: a target seed on that URI, role target — never degraded to a "
              f"property seed; the kind stays the selection's",
              seeds(selection) == [{"configured_term_id": "ev:run-1:1", "role": "target", "uri": AUTHOR}]
              and selection["selection"]["target"]["kind"] == kind)
    check("configured property ex:author, named by no mention: a property seed",
          seeds(textual(), [PROPERTY]) == [{"configured_term_id": PROPERTY["evidence_id"], "role": "property",
                                            "uri": AUTHOR}])
    unlinked = new_result(SCOPE, mention("Book", "CLASS"), mention("author", "PROPERTY"))
    none = constraint_target_selection("C1", select_target(unlinked, scope_text=SCOPE, model=None))
    check("only a property (no target at all): the property still seeds retrieval, no target seed",
          none["selection"]["target"] is None
          and seeds(none, [PROPERTY]) == [{"configured_term_id": PROPERTY["evidence_id"], "role": "property",
                                           "uri": AUTHOR}])
    check("a textual target: no configured target seed (its link is already an anchor); nothing configured: none",
          seeds(textual()) == [] and seeds(textual(), [PROPERTY])[0]["role"] == "property")
    scoped = configured("property", PERSON, n=3, scope={"type": "constraint", "constraint_id": "C2"})
    check("a C2 property seeds nothing for C1 (scope); a requirement-scoped one does",
          [s["configured_term_id"] for s in seeds(textual(), [scoped, PROPERTY])] == [PROPERTY["evidence_id"]])


# -- the unified anchors -----------------------------------------------------------------------------------

def unified_checks():
    view = context_retrieval_anchors(context_seed=SEED)
    check("textual only: one entry per linked URI, its link source — exactly the context seed's anchors",
          view == [{"uri": BOOK, "sources": [{"source": "link", "mention_id": "C1.M1", "link_id": "L:C1.M1#1"}]},
                   {"uri": AUTHOR, "sources": [{"source": "link", "mention_id": "C1.M2", "link_id": "L:C1.M2#1"}]}]
          and retrieval_uris(view) == [a["uri"] for a in SEED["anchors"]])
    both = context_retrieval_anchors(context_seed=SEED, configured_seeds=seeds(configured_selection(TARGET, "CLASS"),
                                                                                [TARGET, PROPERTY]))
    check("textual and configured on one URI: Book once, its link source then its configured target source; author "
          "once, its link then the configured property — retrieved once, no provenance lost",
          both == [{"uri": BOOK, "sources": [{"source": "link", "mention_id": "C1.M1", "link_id": "L:C1.M1#1"},
                                             {"source": "configured", "configured_term_id": TARGET["evidence_id"],
                                              "role": "target"}]},
                   {"uri": AUTHOR, "sources": [{"source": "link", "mention_id": "C1.M2", "link_id": "L:C1.M2#1"},
                                               {"source": "configured", "configured_term_id": PROPERTY["evidence_id"],
                                                "role": "property"}]}])
    twice = "Every Person must know a Person."
    repeated = build_constraint_context_seed(constraint=constraint(twice), linking_result=new_result(
        twice, mention("Person", "CLASS", PERSON), mention("Person", "CLASS", PERSON, occurrence=1)))
    view = context_retrieval_anchors(context_seed=repeated)
    check("the same URI linked twice: one entry, two mention/link sources in span order",
          [(a["uri"], [s["mention_id"] for s in a["sources"]]) for a in view] == [(PERSON, ["C1.M1", "C1.M2"])])
    same = configured("property", AUTHOR, n=2)
    selection = configured_selection(configured("target", AUTHOR, n=1), "SUBJECTS_OF")
    view = context_retrieval_anchors(context_seed=build_constraint_context_seed(
        constraint=constraint(), linking_result=new_result(SCOPE)), configured_seeds=seeds(selection, [same]))
    check("a configured target and property on one URI: one entry, two configured sources, both roles kept (the "
          "URI does not decide the role)",
          view == [{"uri": AUTHOR, "sources": [{"source": "configured", "configured_term_id": "ev:run-1:1",
                                                "role": "target"},
                                               {"source": "configured", "configured_term_id": "ev:run-1:2",
                                                "role": "property"}]}])
    order = context_retrieval_anchors(context_seed=SEED, configured_seeds=seeds(
        configured_selection(configured("target", B1, n=1), "NODE"),
        [configured("property", PERSON, n=4), configured("property", LIB + "pages", n=3)]))
    check("order: URIs as their first source comes — textual (span order), then the configured target, then the "
          "properties by id; no ranking",
          retrieval_uris(order) == [BOOK, AUTHOR, B1, LIB + "pages", PERSON])
    empty = context_retrieval_anchors(context_seed=build_constraint_context_seed(
        constraint=constraint(), linking_result=new_result(SCOPE, mention("Book", "CLASS"))),
        configured_seeds=seeds(constraint_target_selection("C1", select_target(
            new_result(SCOPE, mention("Book", "CLASS")), scope_text=SCOPE, model=None))))
    check("no link, no target, no property: no retrieval URI (a no_link mention seeds nothing, not even its "
          "decision's candidates)", empty == [])


# -- refusals ----------------------------------------------------------------------------------------------

def refusal_checks():
    selection = configured_selection(TARGET, "CLASS")
    wrong = configured("property", PERSON, n=2, scope={"type": "constraint", "constraint_id": "C2"})
    check("wrong scope: a C2 property seed in C1's seeds -> refused against the run's terms",
          refused(validate_configured_context_seeds,
                  [{"configured_term_id": "ev:run-1:2", "role": "property", "uri": PERSON}], constraint_id="C1",
                  configured_terms=[wrong]) == "configured_seeds")
    check("wrong role: a property term backing the configured target -> refused (the selection's own validators); "
          "a target term in the property slot -> refused",
          refused(seeds, copy.deepcopy(selection) | {"configured_terms": [{**TARGET, "role": "property"}]})
          == "target_selection.selection.configured_term"
          and refused(validate_configured_context_seeds,
                      [{"configured_term_id": TARGET["evidence_id"], "role": "property", "uri": BOOK}],
                      constraint_id="C1", configured_terms=[TARGET]) == "configured_seeds")
    check("a configured source without its provenance -> refused",
          refused(seeds, copy.deepcopy(selection) | {"configured_terms": []})
          == "target_selection.selection.configured_term")
    check("one id, two contents -> refused; another role than target or property -> refused",
          refused(seeds, textual(), [PROPERTY, {**PROPERTY, "uri": PERSON}]) == "configured_terms[1]"
          and refused(seeds, textual(), [{**PROPERTY, "role": "focus"}]) == "configured_terms[0].role")
    check("the run's target term differing from the selection's, or an applicable target the textual selection "
          "does not cite -> refused",
          refused(seeds, selection, [{**TARGET, "config_path": "elsewhere"}]) == "configured_terms"
          and refused(seeds, textual(), [TARGET]) == "configured_terms")
    import text2shacl.understanding.linking.contracts as linking_contract

    original = linking_contract.CONFIGURED_ROLES
    linking_contract.CONFIGURED_ROLES = (*original, "anchor")  # a future role the contract would accept
    try:
        future = refused(seeds, textual(), [{**PROPERTY, "role": "anchor"}])
    finally:
        linking_contract.CONFIGURED_ROLES = original
    check("strict even if the ConfiguredTerm contract grows: a future role (accepted by the contract) seeds nothing "
          "silently -> refused here", future == "configured_terms[0].role")
    check("another constraint's selection -> refused",
          refused(seeds, selection, cid="C2") == "target_selection.constraint_id")
    view = context_retrieval_anchors(context_seed=SEED, configured_seeds=seeds(selection, [TARGET, PROPERTY]))
    check("validator: a URI twice, a source twice, a configured source before a textual one, a source with a fake "
          "mention for a configured term -> refused",
          refused(validate_context_retrieval_anchors, view + [copy.deepcopy(view[0])]) == "anchors[2].uri"
          and refused(validate_context_retrieval_anchors,
                      [{**view[0], "sources": view[0]["sources"] + [view[0]["sources"][0]]}])
          == "anchors[0].sources[2]"
          and refused(validate_context_retrieval_anchors,
                      [{**view[0], "sources": list(reversed(view[0]["sources"]))}]) == "anchors[0].sources"
          and refused(validate_context_retrieval_anchors,
                      [{"uri": BOOK, "sources": [{"source": "configured", "configured_term_id": "ev:run-1:1",
                                                  "role": "target", "mention_id": "C1.T"}]}])
          == "anchors[0].sources[0]")
    check("validator against its sources: an extra URI -> refused",
          refused(validate_context_retrieval_anchors, view + [{"uri": PERSON, "sources": [
              {"source": "configured", "configured_term_id": "ev:run-1:9", "role": "property"}]}],
              context_seed=SEED, configured_seeds=seeds(selection, [TARGET, PROPERTY])) == "anchors")


# -- the records -------------------------------------------------------------------------------------------

def record_checks():
    selection = configured_selection(configured("target", B1, n=1), "NODE")
    configured_seeds = seeds(selection, [PROPERTY])
    view = context_retrieval_anchors(context_seed=SEED, configured_seeds=configured_seeds)
    check("plain JSON: seeds and anchors round-trip and validate",
          validate_context_retrieval_anchors(json.loads(json.dumps(view)), context_seed=SEED,
                                             configured_seeds=configured_seeds) == view)
    check("deterministic: the run's terms in another order -> the same seeds and anchors",
          seeds(selection, [configured("property", PERSON, n=4), PROPERTY])
          == seeds(selection, [PROPERTY, configured("property", PERSON, n=4)]))
    before = (copy.deepcopy(SEED), copy.deepcopy(selection), copy.deepcopy(PROPERTY))
    context_retrieval_anchors(context_seed=SEED, configured_seeds=seeds(selection, [PROPERTY]))[0]["sources"].append({})
    check("no input changed", (SEED, selection, PROPERTY) == before)
    found = keys_and_values(view) | keys_and_values(configured_seeds)
    check("no pseudo-mention (.T, .P, target_mention_id, configured_mention) and no candidate or score, anywhere",
          not any(value.endswith((".T", ".P")) for value in found)
          and not found & {"target_mention_id", "configured_mention", "candidates", "candidate_uris", "score",
                           "scores", "mention_text", "span"})
    check("no authorization API here: where to retrieve, not what grounding may use",
          not any("authoriz" in name for name in dir(sys.modules["text2shacl.understanding.context.retrieval"])))
    code = ("import sys, text2shacl.understanding.context.retrieval\n"
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('langgraph', 'langchain_core', 'openai') "
            "or m.startswith(('text2shacl.config', 'text2shacl.inference.providers', 'text2shacl.inference.context', 'text2shacl.inference.models', 'text2shacl.inference.policy', 'text2shacl.inference.rate_limit', 'text2shacl.workflows', "
            "'text2shacl.ontology_linking_comparison'))))")

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.path.join(REPO, "src"), "PYTHONDONTWRITEBYTECODE": "1"})
    check("isolation: imports no LangGraph, system, state, request, inference, Target Identifier, Grounder or "
          "comparator", done.returncode == 0 and done.stdout.strip() == "[]")


# -- retrieval from the unified anchors ------------------------------------------------------------------

def retrieval_checks():
    from text2shacl.workflows.base import GenerationRequest, RequestedTarget
    from text2shacl.understanding.configured_terms import configured_terms

    request = GenerationRequest(constraint=SCOPE, ontology=ONTOLOGY, target=RequestedTarget(
        iri=B1, kind="NODE", property_iri=AUTHOR, property_type="object_property"))
    terms = configured_terms(request, "run-A")
    linked = new_result(SCOPE, mention("Book", "CLASS", BOOK), mention("author", "PROPERTY"))
    selection = constraint_target_selection("C1", select_target(
        linked, scope_text=SCOPE, model=None, configured_terms=[terms[0]], configured_target_kind="NODE"))
    seed = build_constraint_context_seed(constraint=constraint(), linking_result=linked)
    configured_seeds = seeds(selection, terms)
    view = context_retrieval_anchors(context_seed=seed, configured_seeds=configured_seeds)
    check("the URIs retrieval walks from: the linked Book, the configured target b1 and the configured property "
          "author (its mention unlinked), from the real request projection",
          retrieval_uris(view) == [BOOK, B1, AUTHOR])
    retrieved = retrieve_constraint_context(context_seed=seed, configured_seeds=configured_seeds, graph=GRAPH)
    node = {e["iri"]: e for e in retrieved.context["entities"]}
    check("NODE (instance) retrieval: ex:b1 is walked with its class ex:Book from distance 0 — recognised from the "
          "graph (rdf:type), no kind needed",
          node[B1]["distance"] == 0 and node[BOOK]["distance"] == 0
          and any(f["kind"] == "TYPE" and f["subject"] == B1 for f in retrieved.context["facts"]))
    check("typed provenance: the configured-only URI is reached by its ConfiguredTerm (id and role), never a "
          "mention; the context keeps its canonical anchors",
          node[B1]["anchor_sources"] == [{"configured_term_id": "ev:run-A.configuration:1", "role": "target",
                                          "source": "configured"}]
          and retrieved.context["retrieval_anchors"] == view and retrieved.anchors == view
          and "anchor_mention_ids" not in node[B1])


if __name__ == "__main__":
    sys.exit(main())
