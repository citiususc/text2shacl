"""The evidence-retrieval seed of one constraint (``text2shacl.understanding.context.seed``):
its anchors (mentions the Linker linked: URI and entity types from the active EntityLink, the link as provenance)
and its unlinked mentions (no_link, with the decision's reason) — from the AtomicConstraint and the
ConstraintLinkingResult alone: no candidate, score or signal, no target, no graph or context, no authorization.
And that Initial Context retrieves from it: its anchor and unlinked mention records, its link anchors.

Contract-valid linking results (``linking_fixtures``) and a real scripted run; no model.

    python tests/unit/understanding/test_ontology_context_seed.py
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
from tests.support.target_selection import linking, term  # noqa: E402

import text2shacl.understanding.context.seed as seed_module  # noqa: E402
from text2shacl.ontology import ontology_entities, shared_ontology_graph  # noqa: E402
from text2shacl.understanding.context.seed import (  # noqa: E402
    ContextSeedError,
    build_constraint_context_seed,
    initial_context_mentions,
    validate_constraint_context_seed,
)
from text2shacl.understanding.context.retrieval import context_retrieval_anchors  # noqa: E402

CHECKS = []
LIB = scenarios.EX
BOOK, AUTHOR, PERSON, LOAN = LIB + "Book", LIB + "author", LIB + "Person", LIB + "Loan"
SCOPE = "Every Book must have an author."
MIXED = "Every Book must have an author who is a Person."
GRAPH = shared_ontology_graph(scenarios.ONTOLOGY)


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def constraint(text=SCOPE, cid="C1"):
    return {"constraint_id": cid, "source_requirement": text, "text": text, "logical_operator": None}


def seed_of(result, text=SCOPE, cid="C1"):
    return build_constraint_context_seed(constraint=constraint(text, cid), linking_result=result)


def refused(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except ContextSeedError as exc:
        return exc.field
    return None


def keys_of(value):
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in keys_of(v)}
    if isinstance(value, list):
        return {k for v in value for k in keys_of(v)}
    return set()


def main():
    shape_checks()
    boundary_checks()
    refusal_checks()
    record_checks()
    run_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


# -- the shape ---------------------------------------------------------------------------------------------

def shape_checks():
    seed = seed_of(new_result(SCOPE, mention("Book", "CLASS", BOOK)))
    check("a linked class: one anchor — its mention, text, link (provenance), the link's URI exactly and its types",
          seed == {"constraint_id": "C1", "anchors": [{"mention_id": "C1.M1", "text": "Book", "link_id": "L:C1.M1#1",
                                                       "uri": BOOK, "entity_types": ["class"]}],
                   "unlinked_mentions": []})
    prop = seed_of(linking(SCOPE, term("author", "PROPERTY", AUTHOR, ["object_property"]), cid="C1"))
    check("a linked property is an anchor too (today's Initial Context anchors every resolved mention, any kind)",
          [(a["uri"], a["entity_types"]) for a in prop["anchors"]] == [(AUTHOR, ["object_property"])])
    ordered = seed_of(new_result(MIXED, mention("Person", "CLASS", PERSON), mention("Book", "CLASS", BOOK),
                                 mention("author", "PROPERTY", AUTHOR)), MIXED)
    check("several links: in the mentions' span order (Book, author, Person), not by URI or type",
          [a["text"] for a in ordered["anchors"]] == ["Book", "author", "Person"]
          and [a["mention_id"] for a in ordered["anchors"]] == ["C1.M1", "C1.M2", "C1.M3"])
    unlinked = seed_of(new_result(SCOPE, mention("Book", "CLASS", BOOK), mention("author", "PROPERTY")))
    check("a no_link mention: no anchor; an unlinked mention with its text and the decision's no_link_reason",
          [a["mention_id"] for a in unlinked["anchors"]] == ["C1.M1"]
          and unlinked["unlinked_mentions"] == [{"mention_id": "C1.M2", "text": "author",
                                                 "no_link_reason": "no_suitable_candidate"}])
    with_candidates = new_result(SCOPE, mention("Book", "CLASS", BOOK),
                                 mention("author", "PROPERTY", None, candidates=[AUTHOR, PERSON]))
    seed = seed_of(with_candidates)
    check("a no_link mention whose decision kept candidate URIs: none of them reaches the seed",
          with_candidates["decisions"][1]["candidate_uris"] == [AUTHOR, PERSON]
          and AUTHOR not in json.dumps(seed) and PERSON not in json.dumps(seed))
    mixed = seed_of(new_result(MIXED, mention("Book", "CLASS", BOOK), mention("author", "PROPERTY"),
                               mention("Person", "CLASS", PERSON)), MIXED)
    check("mixed (Book linked, author no_link, Person linked): exactly those three states, no candidate",
          [(a["mention_id"], a["uri"]) for a in mixed["anchors"]] == [("C1.M1", BOOK), ("C1.M3", PERSON)]
          and [u["mention_id"] for u in mixed["unlinked_mentions"]] == ["C1.M2"])
    check("zero mentions: a valid seed with no anchor and no unlinked mention",
          seed_of(new_result(SCOPE)) == {"constraint_id": "C1", "anchors": [], "unlinked_mentions": []})
    twice = "Every Person must know a Person."
    repeated = seed_of(new_result(twice, mention("Person", "CLASS", PERSON),
                                  mention("Person", "CLASS", PERSON, occurrence=1)), twice)
    check("the same text twice: two anchors, their own mention and link ids — never merged; retrieval walks the URI "
          "once, standing for both",
          [(a["mention_id"], a["link_id"]) for a in repeated["anchors"]]
          == [("C1.M1", "L:C1.M1#1"), ("C1.M2", "L:C1.M2#1")]
          and [(a["uri"], [s["mention_id"] for s in a["sources"]]) for a in
               context_retrieval_anchors(context_seed=repeated)] == [(PERSON, ["C1.M1", "C1.M2"])])
    punned = seed_of(linking(SCOPE, term("Book", "CLASS", BOOK, ["class", "object_property"])))
    check("punning: every entity type of the link kept",
          punned["anchors"][0]["entity_types"] == ["class", "object_property"])


# -- the boundary ------------------------------------------------------------------------------------------

def boundary_checks():
    result = new_result(SCOPE, mention("Book", "CLASS", BOOK), mention("author", "PROPERTY", AUTHOR))
    try:
        build_constraint_context_seed(constraint=constraint(), linking_result=result, ontology_graph=GRAPH)
        takes_graph = True
    except TypeError:
        takes_graph = False
    check("graph, context or terms cannot change the seed: the builder takes none of them",
          not takes_graph and seed_of(result) == seed_of(copy.deepcopy(result)))
    other = copy.deepcopy(result)
    other["decisions"][0]["candidate_uris"] = [BOOK, PERSON, LOAN]  # the linked URI first, others after it
    other["decisions"][0]["rationale"] = "a longer deliberation"
    check("linking internals do not reach the seed: other candidates and rationale for the same final link -> the "
          "same seed", seed_of(other) == seed_of(result))
    check("no candidate population, score, signal, fact, card or authorization field, at any level",
          not keys_of(seed_of(other)) & {"candidate_uris", "candidates", "scores", "score", "retrieval_signals",
                                         "facts", "entities", "authorized_uris", "authorized_terms", "evidence"})
    check("no target and no authorization API: the module neither takes a target selection nor names an "
          "authorized URI",
          not any("authoriz" in name or "target" in name for name in dir(seed_module) if not name.startswith("_")))
    terms = ontology_entities(GRAPH)
    check("a small ontology's vocabulary is not seed: anchors are the linked URIs only, never ontology_terms",
          {a["uri"] for a in seed_of(result)["anchors"]} == {BOOK, AUTHOR}
          and len({t["full_iri"] for t in terms}) > 2)


# -- refusals ----------------------------------------------------------------------------------------------

def refusal_checks():
    result = new_result(SCOPE, mention("Book", "CLASS", BOOK), mention("author", "PROPERTY", AUTHOR))
    foreign = copy.deepcopy(result)
    foreign["links"][1].update(mention_id="C2.M1", link_id="L:C2.M1#1")
    check("a link of C2 in C1's result -> refused (the linking result's own invariants)",
          (refused(seed_of, foreign) or "").startswith("linking_result."))
    check("another constraint's result -> refused; a text the spans are not over -> refused",
          refused(seed_of, new_result(SCOPE, mention("Book", "CLASS", BOOK), cid="C2")) is not None
          and (refused(seed_of, result, "Every Loan must have a start date.") or "").startswith("linking_result."))
    missing = copy.deepcopy(result)
    missing["links"].pop()
    check("a mention without its active link -> refused (one link per mention), never an invented unlinked mention",
          refused(seed_of, missing) == "linking_result.result")
    seed = seed_of(result)

    def invalid(edit, **kwargs):
        value = copy.deepcopy(seed)
        edit(value)
        try:
            validate_constraint_context_seed(value, **kwargs)
        except ContextSeedError as exc:
            return exc.field
        return None

    against = {"constraint": constraint(), "linking_result": result}
    check("validator: an anchor URI other than its link's -> refused; an anchor no link gives -> refused",
          invalid(lambda v: v["anchors"][0].update(uri=PERSON), **against) == "anchors"
          and invalid(lambda v: v["anchors"].append({**v["anchors"][0], "mention_id": "C1.M3",
                                                    "link_id": "L:C1.M3#1"}), **against) == "anchors")
    check("validator: a candidate field, an extra key, one mention in two states, a reason outside the contract -> "
          "refused",
          invalid(lambda v: v["unlinked_mentions"].append({"mention_id": "C1.M2", "text": "author",
                                                           "no_link_reason": "no_suitable_candidate",
                                                           "candidate_uris": [AUTHOR]})) == "unlinked_mentions[0]"
          and invalid(lambda v: v.update(authorized_uris=[BOOK])) == "seed"
          and invalid(lambda v: v["unlinked_mentions"].append({"mention_id": "C1.M1", "text": "Book",
                                                               "no_link_reason": "no_suitable_candidate"}))
          == "unlinked_mentions[0].mention_id"
          and invalid(lambda v: v["unlinked_mentions"].append({"mention_id": "C1.M3", "text": "x",
                                                               "no_link_reason": "unknown"}))
          == "unlinked_mentions[0].no_link_reason")
    check("validator: a link id of another mention, a C2 mention -> refused; a seed checked against only one of its "
          "sources -> refused",
          invalid(lambda v: v["anchors"][0].update(link_id="L:C1.M2#1")) == "anchors[0].link_id"
          and invalid(lambda v: v["anchors"][0].update(mention_id="C2.M1")) == "anchors[0].mention_id"
          and invalid(lambda v: None, constraint=constraint()) == "seed")


# -- the record --------------------------------------------------------------------------------------------

def record_checks():
    result = new_result(MIXED, mention("Book", "CLASS", BOOK), mention("author", "PROPERTY"),
                        mention("Person", "CLASS", PERSON))
    item = constraint(MIXED)
    before = (copy.deepcopy(result), copy.deepcopy(item))
    seed = build_constraint_context_seed(constraint=item, linking_result=result)
    check("plain JSON: a round trip validates to the same seed, against its sources too",
          validate_constraint_context_seed(json.loads(json.dumps(seed)), constraint=item, linking_result=result)
          == seed)
    check("deterministic: the same inputs -> the same seed", seed_of(result, MIXED) == seed)
    seed["anchors"][0]["entity_types"].append("datatype")
    check("no input changed, and the seed shares nothing with them", (result, item) == before)
    code = ("import sys, text2shacl.understanding.context.seed\n"
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('langgraph', 'langchain_core', 'openai') "
            # The provider-neutral call/output helpers of text2shacl.inference (calls, agent_io, prompts) are allowed
            # (placed them there; they lived outside the inference package before); providers, the facade,
            # request context, model construction, policy and rate limiting are not.
            "or m.startswith(('text2shacl.config', 'text2shacl.workflows', 'text2shacl.inference.providers', "
            "'text2shacl.inference.facade', 'text2shacl.inference.context', 'text2shacl.inference.models', "
            "'text2shacl.inference.policy', 'text2shacl.inference.rate_limit'))))")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.path.join(REPO, "src"), "PYTHONDONTWRITEBYTECODE": "1"})
    check("isolation: imports no LangGraph, system, state, inference or Grounder",
          done.returncode == 0 and done.stdout.strip() == "[]")


# -- what Initial Context retrieves from ------------------------------------------------------------------

def run_checks():
    run = scenarios.Run(scenarios.CORE, scenarios.SPARQL)
    run.go()
    state = run.state
    by_cid = {key: {item["constraint_id"]: item for item in state[key]}
              for key in ("ontology_linking_results", "ontology_contexts")}
    seeds = {c["constraint_id"]: build_constraint_context_seed(constraint=c, linking_result=by_cid[
        "ontology_linking_results"][c["constraint_id"]]) for c in state["constraints"]}
    check("a real run (C1 Book/author, C2 Loan...): each Initial Context is retrieved from the seed of the constraint "
          "and its linking result — its anchor and unlinked mention records, and its link anchors among the "
          "retrieval anchors with their link sources",
          all(list(initial_context_mentions(seed)) == [by_cid["ontology_contexts"][cid]["anchor_mentions"],
                                                      by_cid["ontology_contexts"][cid]["unresolved_mentions"]]
              and all({"source": "link", "mention_id": a["mention_id"], "link_id": a["link_id"]}
                      in next(r["sources"] for r in by_cid["ontology_contexts"][cid]["retrieval_anchors"]
                              if r["uri"] == a["uri"]) for a in seed["anchors"])
              for cid, seed in seeds.items()))


if __name__ == "__main__":
    sys.exit(main())
