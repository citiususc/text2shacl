"""The durable Ontology Linker result per constraint (``text2shacl.understanding.linking.result``): builder and
validator (mention -> decision -> link -> evidence), projections, the Decomposer adapter (exact scope text),
the orchestrator's real replace-by-constraint merge on these records.

Real components feed the fixtures: the Decomposer's ``atomic_constraints``, ``extract_mentions`` with a fake
model, ``finalize_link_selection`` / ``link_mention``. No model, no network.

    python tests/unit/understanding/test_ontology_linking_result.py
"""
from tests.support.paths import ROOT as TEST_ROOT

from tests.support.architecture_contracts import references_module, semantic_root_file
import copy
import itertools
import json
import os
import random
import re
import subprocess
import sys
from types import MappingProxyType

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from text2shacl.ontology.retrieval.combination import combine_candidate_retrievals  # noqa: E402
from text2shacl.ontology.retrieval.candidates import EXACT_NORMALIZATION_VERSION, ExactRetrieval  # noqa: E402
from text2shacl.understanding.linking.decision import finalize_link_selection  # noqa: E402
from text2shacl.understanding.linking.agent import link_mention  # noqa: E402
from text2shacl.understanding.linking.result import (  # noqa: E402
    ConstraintLinkingInput,
    LinkingResultError,
    UnknownMentionError,
    active_entity_links,
    build_constraint_linking_result,
    constraint_linking_input,
    link_for_mention,
    linked_entity_links,
    mention_index,
    validate_constraint_linking_result,
)
from text2shacl.understanding.linking.mention_extractor import MentionExtractionResult, extract_mentions  # noqa: E402

CHECKS = []
EX = "http://example.org/"
REQUIREMENT = "Every book must have exactly one author, and each person has a name."
SCOPE = "Every Book must have exactly one author."
BOOK = {"text": "Book", "start": 6, "end": 10, "expected_kind": "CLASS"}
AUTHOR = {"text": "author", "start": 33, "end": 39, "expected_kind": "PROPERTY"}
EXACTLY = {"text": "exactly", "start": 21, "end": 28, "expected_kind": "UNKNOWN"}
INPUT = ConstraintLinkingInput("C1", SCOPE)


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


class FakeModel:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def invoke(self, messages):
        self.calls += 1
        return json.dumps(self.reply)


def extraction(*items, scope=SCOPE, constraint_id="C1"):
    return extract_mentions(scope, constraint_id=constraint_id, model=FakeModel({"mentions": list(items)}))


def record(eid, name, mention_id):
    return {"evidence_id": eid, "kind": "retrieval_signal", "dedupe_key": None, "fact_key": None,
            "ontology_ref": None, "produced_by": {"component": "retrieval", "request_id": None},
            "mention_id": mention_id, "uri": EX + name, "method": "exact", "score": 1.0,
            "method_version": EXACT_NORMALIZATION_VERSION}


def retrieval(mention_id, *names, types=("class",), evidence=True):
    candidates = [{"mention_id": mention_id, "uri": EX + name, "entity_types": list(types),
                   "display": {"qname": f"ex:{name}", "label": name},
                   "retrieval_evidence": [{"method": "exact", "score": 1.0, "matched_text": name,
                                           "matched_source": "annotation",
                                           "evidence_id": EVIDENCE_IDS[name] if evidence else None,
                                           "method_version": EXACT_NORMALIZATION_VERSION}]}
                  for name in names]
    records = [record(EVIDENCE_IDS[name], name, mention_id) for name in names] if evidence else []
    return combine_candidate_retrievals([ExactRetrieval(
        {"mention_id": mention_id, "methods_run": [{"method": "exact", "truncated": False}], "candidates": candidates},
        (), tuple(records))])


EVIDENCE_IDS = {"Book": "ev:run:1", "author": "ev:run:2", "Other": "ev:run:4"}
EXTRACTED = extraction(BOOK, AUTHOR)
M1, M2 = EXTRACTED.mentions
BOOK_COMBINED = retrieval("C1.M1", "Book")
AUTHOR_COMBINED = retrieval("C1.M2", "author", types=("object_property",))


def linked(mention, combined, name, evidence=True, **options):
    return finalize_link_selection(mention, combined, {
        "outcome": "linked", "uri": EX + name, "evidence_ids": [EVIDENCE_IDS[name]] if evidence else [],
        "rationale": "fits", "no_link_reason": None}, scope_text=SCOPE,
        decision_id=options.pop("decision_id", f"D:link:{mention['mention_id']}#1"), **options)


def no_link(mention, combined):
    return finalize_link_selection(mention, combined, {"outcome": "no_link", "uri": None, "evidence_ids": [],
                                                       "rationale": "nothing fits", "no_link_reason":
                                                       "no_suitable_candidate"},
                                   scope_text=SCOPE, decision_id=f"D:link:{mention['mention_id']}#1")


BOOK_LINK = linked(M1, BOOK_COMBINED, "Book")
AUTHOR_LINK = linked(M2, AUTHOR_COMBINED, "author")
AUTHOR_NO_LINK = no_link(M2, AUTHOR_COMBINED)
EVIDENCE = list(BOOK_COMBINED.evidence) + list(AUTHOR_COMBINED.evidence) + [record("ev:run:3", "Spare", "C1.M2")]


def build(links=(BOOK_LINK, AUTHOR_LINK), evidence=EVIDENCE, extracted=EXTRACTED, linking_input=INPUT):
    return build_constraint_linking_result(linking_input, extracted, list(links), evidence)


def refused(function):
    return isinstance(_raises(function), LinkingResultError)


def main():
    basic_checks()
    projection_checks()
    empty_checks()
    correspondence_checks()
    invariant_checks()
    evidence_checks()
    determinism_checks()
    adapter_checks()
    state_checks()
    isolation_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


def basic_checks():
    result = build()
    check("basic: C1 with C1.M1 Book and C1.M2 author, one decision and one link each, valid",
          result["constraint_id"] == "C1" and validate_constraint_linking_result(result, scope_text=SCOPE)
          and [m["mention_id"] for m in result["mentions"]] == ["C1.M1", "C1.M2"]
          and [d["mention_id"] for d in result["decisions"]] == ["C1.M1", "C1.M2"]
          and [link["mention_id"] for link in result["links"]] == ["C1.M1", "C1.M2"])
    check("basic: exactly the record's fields — no scope text, CandidateSet, index, model or context response",
          set(result) == {"constraint_id", "mentions", "decisions", "links", "evidence"}
          and "scope_text" not in json.dumps(result) and "candidate_set" not in json.dumps(result))
    check("basic: decisions and links are the components' own (4A output), links active revision 1",
          result["decisions"][0] == BOOK_LINK.decision and result["links"][1] == AUTHOR_LINK.link
          and all(link["status"] == "active" and link["revision"] == 1 for link in result["links"]))
    check("basic: evidence once per id, in (execution, sequence) order, the cited ones included",
          [e["evidence_id"] for e in result["evidence"]] == ["ev:run:1", "ev:run:2", "ev:run:3"])
    check("basic: the result is a plain JSON record (the state's convention)",
          json.loads(json.dumps(result)) == result)


def projection_checks():
    result = build(links=(BOOK_LINK, AUTHOR_NO_LINK))
    check("linked + no_link: both stay in the result", [link["outcome"] for link in result["links"]]
          == ["linked", "no_link"])
    check("active_entity_links: both active links, linked and no_link, in mention order",
          [link["mention_id"] for link in active_entity_links(result)] == ["C1.M1", "C1.M2"])
    check("linked_entity_links: only the active linked one (C1.M1 -> ex:Book)",
          [(link["mention_id"], link["uri"]) for link in linked_entity_links(result)] == [("C1.M1", EX + "Book")])
    check("link_for_mention: a linked mention gives its linked link with its URI",
          link_for_mention(result, "C1.M1")["outcome"] == "linked" and link_for_mention(result, "C1.M1")["uri"]
          == EX + "Book")
    check("link_for_mention: a no_link mention gives its no_link link (not None)",
          link_for_mention(result, "C1.M2")["outcome"] == "no_link" and link_for_mention(result, "C1.M2")["uri"] is None)
    check("link_for_mention: an unknown mention raises UnknownMentionError",
          isinstance(_raises(lambda: link_for_mention(result, "C1.M9")), UnknownMentionError)
          and isinstance(_raises(lambda: link_for_mention(result, "C2.M1")), UnknownMentionError))
    index = mention_index(result)
    check("mention_index: mention id -> OntologyMention, read-only, derived on demand",
          list(index) == ["C1.M1", "C1.M2"] and index["C1.M2"]["text"] == "author"
          and isinstance(index, MappingProxyType) and _raises(lambda: index.__setitem__("x", {}))
          and "mention_index" not in json.dumps(result))
    before = copy.deepcopy(result)
    active_entity_links(result)[0]["uri"] = EX + "Changed"
    linked_entity_links(result)[0]["entity_types"].append("individual")
    link_for_mention(result, "C1.M1")["status"] = "superseded"
    index["C1.M1"]["text"] = "changed"
    check("projections return copies: changing them never changes the record", result == before)


def empty_checks():
    empty_extraction = extraction(scope="Values must be unique.")
    empty = build_constraint_linking_result(ConstraintLinkingInput("C2", "Values must be unique."), empty_extraction,
                                            [], [])
    check("zero mentions: an empty result is valid", empty == {"constraint_id": "C2", "mentions": [], "decisions": [],
                                                                "links": [], "evidence": []}
          and validate_constraint_linking_result(empty, scope_text="Values must be unique."))
    check("zero mentions: projections are empty", active_entity_links(empty) == () and linked_entity_links(empty) == ()
          and dict(mention_index(empty)) == {})
    check("zero mentions take zero link results (a link result is refused)",
          refused(lambda: build_constraint_linking_result(ConstraintLinkingInput("C2", "Values must be unique."),
                                                          empty_extraction, [BOOK_LINK], [])))
    no_candidates = link_mention(M2, retrieval("C1.M2", evidence=False), scope_text=SCOPE, model=FakeModel({}),
                                 decision_id="D:link:C1.M2#1")
    result = build(links=(BOOK_LINK, no_candidates))
    check("no candidates (deterministic_no_candidates): the mention keeps its no_link decision and link",
          result["decisions"][1]["decided_by"]["method"] == "deterministic_no_candidates"
          and result["decisions"][1]["candidate_uris"] == [] and result["links"][1]["outcome"] == "no_link"
          and len(result["links"]) == 2 and linked_entity_links(result)[0]["mention_id"] == "C1.M1")


def correspondence_checks():
    check("a mention without a link result is refused", refused(lambda: build(links=(BOOK_LINK,))))
    # A valid span of the text, never extracted (built by hand: "exactly" is an operator, which extraction sets aside).
    unextracted = {"mention_id": "C1.M3", "text": EXACTLY["text"], "expected_kind": EXACTLY["expected_kind"],
                   "text_scope": "constraint", "scope_ref": "C1",
                   "span": {"start": EXACTLY["start"], "end": EXACTLY["end"]}}
    stray = linked(unextracted, retrieval("C1.M3", "Other"), "Other")
    check("a link result for a mention that was not extracted (C1.M3) is refused",
          refused(lambda: build(links=(BOOK_LINK, AUTHOR_LINK, stray))))
    check("two link results for one mention are refused",
          refused(lambda: build(links=(BOOK_LINK, AUTHOR_LINK, AUTHOR_NO_LINK))))
    person_scope = "Each Person has a name."
    c2 = extraction({"text": "Person", "start": 5, "end": 11, "expected_kind": "CLASS"},
                    scope=person_scope, constraint_id="C2")
    person = c2.mentions[0]
    person_link = finalize_link_selection(person, retrieval("C2.M1", "Person", evidence=False), {
        "outcome": "linked", "uri": EX + "Person", "evidence_ids": [], "rationale": "fits", "no_link_reason": None},
        scope_text=person_scope, decision_id="D:link:C2.M1#1")
    own = build_constraint_linking_result(ConstraintLinkingInput("C2", person_scope), c2, [person_link], [])
    check("ownership: a coherent C2 result is valid as C2", own["constraint_id"] == "C2")
    check("ownership: the same extraction and links cannot make a C1 result (C2.M1 in C1)",
          refused(lambda: build_constraint_linking_result(ConstraintLinkingInput("C1", person_scope), c2,
                                                          [person_link], [])))
    check("ownership: a C1 result holding C2.M1 (everything else coherent) is refused",
          refused(lambda: validate_constraint_linking_result({**own, "constraint_id": "C1"}, scope_text=person_scope)))


def invariant_checks():
    result = build()

    def broken(change, scope=SCOPE):
        value = copy.deepcopy(result)
        change(value)
        return refused(lambda: validate_constraint_linking_result(value, scope_text=scope))

    check("span: a mention that does not hold over the canonical scope text is refused",
          refused(lambda: validate_constraint_linking_result(result, scope_text="Every book must have one author."))
          and broken(lambda v: v["mentions"][0]["span"].update(start=5)))
    check("outcome: decision linked ex:Book, link linked ex:Other -> refused",
          broken(lambda v: v["links"][0].update(uri=EX + "Other")))
    check("outcome: decision linked, link no_link -> refused",
          broken(lambda v: v["links"][0].update(outcome="no_link", uri=None, entity_types=[])))
    check("decision id: a link citing another decision -> refused",
          broken(lambda v: v["links"][0].update(decision_id="D:link:other")))
    check("mention ids: a decision for another mention -> refused",
          broken(lambda v: v["decisions"].reverse()))
    check("mention ids: a mention listed twice -> refused",
          broken(lambda v: (v["mentions"].append(copy.deepcopy(v["mentions"][0])), v["decisions"].append(
              copy.deepcopy(v["decisions"][0])), v["links"].append(copy.deepcopy(v["links"][0])))))
    check("order: mentions out of span order -> refused",
          broken(lambda v: [v[k].reverse() for k in ("mentions", "decisions", "links")]))
    check("a superseded link as a mention's one link -> refused",
          broken(lambda v: v["links"][0].update(status="superseded")))
    check("a decision without its link (counts differ) -> refused", broken(lambda v: v["links"].pop()))
    check("an extra key (scope text, CandidateSet, context response) -> refused",
          broken(lambda v: v.update(scope_text=SCOPE)) and broken(lambda v: v.update(combined_retrieval={})))
    check("a constraint id that is not C<n> -> refused", broken(lambda v: v.update(constraint_id="constraint-1")))
    revised = linked(M1, BOOK_COMBINED, "Book", revision=2, supersedes="L:C1.M1#1", decision_id="D:link:C1.M1#2")
    check("revisions are not hard-coded away: an active revision 2 superseding #1 is valid",
          build(links=(revised, AUTHOR_LINK))["links"][0]["link_id"] == "L:C1.M1#2")


def evidence_checks():
    check("dangling: a decision citing evidence the result does not hold -> refused",
          refused(lambda: build(evidence=[e for e in EVIDENCE if e["evidence_id"] != "ev:run:1"])))
    clash = {**EVIDENCE[0], "score": 0.5}
    check("collision: one id for two different records -> refused", refused(lambda: build(evidence=EVIDENCE + [clash])))
    check("the same record twice is kept once", [e["evidence_id"] for e in build(evidence=EVIDENCE + EVIDENCE[:1])
                                                ["evidence"]] == ["ev:run:1", "ev:run:2", "ev:run:3"])
    uncited = build(links=(BOOK_LINK, AUTHOR_NO_LINK))
    check("uncited evidence (ev:run:2 of a no_link mention, ev:run:3) is kept as the run's audit trail",
          {"ev:run:2", "ev:run:3"} <= {e["evidence_id"] for e in uncited["evidence"]}
          and uncited["decisions"][1]["evidence_ids"] == [])
    check("an invalid evidence record -> refused", refused(lambda: build(evidence=EVIDENCE + [{"evidence_id": "x"}])))
    result = build()
    duplicate = copy.deepcopy(result)
    duplicate["evidence"].append(copy.deepcopy(duplicate["evidence"][0]))
    check("validator: an evidence id listed twice -> refused",
          refused(lambda: validate_constraint_linking_result(duplicate, scope_text=SCOPE)))
    unordered = copy.deepcopy(result)
    unordered["evidence"].reverse()
    check("validator: evidence out of (execution, sequence) order -> refused",
          refused(lambda: validate_constraint_linking_result(unordered, scope_text=SCOPE)))
    many = [record(f"ev:run:{n}", "Spare", "C1.M1") for n in (10, 2, 1)]
    check("evidence order: ev:run:2 before ev:run:10 (sequence numbers, not strings)",
          [e["evidence_id"] for e in build(links=(no_link(M1, BOOK_COMBINED), AUTHOR_NO_LINK),
                                           evidence=many)["evidence"]] == ["ev:run:1", "ev:run:2", "ev:run:10"])


def determinism_checks():
    expected = json.dumps(build())
    outputs = set()
    for links in itertools.permutations((BOOK_LINK, AUTHOR_LINK)):
        for seed in (1, 2, 3):
            evidence = list(EVIDENCE)
            random.Random(seed).shuffle(evidence)
            reordered = MentionExtractionResult(tuple(reversed(EXTRACTED.mentions)), None)
            outputs.add(json.dumps(build(links=links, evidence=evidence, extracted=reordered)))
    check("determinism: link results, evidence and mentions in any order give the same result",
          outputs == {expected})
    original = json.dumps([BOOK_LINK.decision, BOOK_LINK.link, EVIDENCE, list(EXTRACTED.mentions)])
    result = build()
    result["links"][0]["uri"] = EX + "Changed"
    check("the builder copies: changing the result changes no input",
          json.dumps([BOOK_LINK.decision, BOOK_LINK.link, EVIDENCE, list(EXTRACTED.mentions)]) == original)


def adapter_checks():
    from text2shacl.understanding.requirement_decomposer import atomic_constraints

    odd = "Every  Book’s “author” — exactly one."
    constraints = atomic_constraints(REQUIREMENT, [(SCOPE, None), ("Each Person has a name.", None), (odd, "OR")])
    inputs = [constraint_linking_input(c) for c in constraints]
    check("adapter: the Decomposer's ids (C1, C2, C3) and texts, exactly",
          [(i.constraint_id, i.scope_text) for i in inputs] == [("C1", SCOPE), ("C2", "Each Person has a name."),
                                                               ("C3", odd)])
    check("adapter: the scope is the constraint's text, not its source requirement",
          all(i.scope_text != REQUIREMENT for i in inputs))
    start = odd.index("Book")
    spanned = extraction({"text": "Book", "start": start, "end": start + 4, "expected_kind": "CLASS"},
                         {"text": "author", "start": odd.index("author"), "end": odd.index("author") + 6,
                          "expected_kind": "PROPERTY"}, scope=inputs[2].scope_text, constraint_id="C3")
    check("adapter: double spaces, curly quotes and dashes are kept, so spans over the text stay valid",
          inputs[2].scope_text == odd and all(odd[m["span"]["start"]:m["span"]["end"]] == m["text"]
                                              for m in spanned.mentions))
    check("adapter: a malformed constraint (no C<n> id, empty text) is refused",
          refused(lambda: constraint_linking_input({**constraints[0], "constraint_id": "constraint-1"}))
          and refused(lambda: constraint_linking_input({**constraints[0], "text": ""})))
    check("adapter: ConstraintLinkingInput is read-only and holds nothing else",
          _raises(lambda: setattr(inputs[0], "scope_text", "x"))
          and set(vars(inputs[0])) == {"constraint_id", "scope_text"})


def state_checks():
    from text2shacl.workflows.full import workflow as system
    from text2shacl.workflows.state import WorkflowState

    annotations = WorkflowState.__annotations__
    check("state: declared, written by the ontology_linker node, beside the other per-constraint records",
          "ontology_linking_results" in annotations
          and {"constraints", "ontology_contexts", "semantic_groundings", "constraint_execution_failures"}
          <= set(annotations) and "target_identifications" not in annotations)
    c1 = build()
    c2 = build_constraint_linking_result(ConstraintLinkingInput("C2", "Values must be unique."),
                                         extraction(scope="Values must be unique."), [], [])
    order = ["C1", "C2"]
    merged = system._merged([], ["C2", "C1"], [c2, c1], order)
    check("merge (the orchestrator's _merged): C1 and C2 results both kept, in constraint order",
          [r["constraint_id"] for r in merged] == ["C1", "C2"])
    rewritten = build(links=(BOOK_LINK, AUTHOR_NO_LINK))
    again = system._merged(merged, ["C1"], [rewritten], order)
    check("merge: rewriting C1 replaces it (one C1, upsert by constraint id), C2 untouched",
          [r["constraint_id"] for r in again] == ["C1", "C2"] and again[0] == rewritten and again[1] == c2)
    check("a keyed per-constraint list written by the ontology_linker only",
          "ontology_linking_results" in system._KEYED
          and [agent for agent, outputs in {**system._OUTPUTS, **system._SNAPSHOT_OUTPUTS}.items()
               if "ontology_linking_results" in outputs] == ["ontology_linker"])
    state = {"constraints": [{"constraint_id": "C1"}, {"constraint_id": "C2"}],
             "ontology_contexts": [{"constraint_id": "C1", "x": 1}], "ontology_linking_results": merged}
    view = system._view(state, "C1")
    check("_view of C1 holds only C1's linking result",
          [r["constraint_id"] for r in view["ontology_linking_results"]] == ["C1"])
    check("the other lists untouched: an agent's view of them is unchanged by the linking results",
          view["ontology_contexts"] == [{"constraint_id": "C1", "x": 1}]
          and {k: v for k, v in system._view({k: v for k, v in state.items() if k != "ontology_linking_results"},
                                              "C1").items() if k != "ontology_linking_results"}
          == {k: v for k, v in view.items() if k != "ontology_linking_results"})


def isolation_checks():
    code = ("import sys, text2shacl.understanding.linking.result; print(sorted(m for m in sys.modules "
            "if m.split('.')[0] in ('langgraph', 'langchain_core', 'openai', 'torch', 'httpx') "
            "or m.startswith(('text2shacl.workflows', 'text2shacl.inference.providers', 'text2shacl.inference.context', 'text2shacl.inference.models', 'text2shacl.inference.policy', 'text2shacl.inference.rate_limit', 'text2shacl.understanding.linking.decision', "
            "'text2shacl.understanding.linking.mention_extractor', 'text2shacl.ontology.catalog', 'text2shacl.ontology.retrieval.candidates', "
            "'text2shacl.understanding.context'))))")

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.path.join(REPO, "src"), "PYTHONDONTWRITEBYTECODE": "1"})
    check("the result module imports no LangGraph, LLM, inference, Linker, extractor, catalog, retrieval or "
          "Ontology Context", done.returncode == 0 and done.stdout.strip() == "[]")

    text2shacl_root = os.path.join(REPO, "src", "text2shacl")
    users = []
    for root, _, files in os.walk(os.path.join(REPO, "src", "text2shacl")):
        for name in files:
            core = semantic_root_file(os.path.join(root, name), text2shacl_root)
            if name.endswith(".py") and not core:
                with open(os.path.join(root, name), encoding="utf-8") as handle:
                    if re.search(r"text2shacl\.ontology_linking_result\b", (text := handle.read())) or references_module(text, "text2shacl.understanding.linking.result"):
                        users.append(os.path.relpath(os.path.join(root, name), os.path.join(REPO, "src", "text2shacl")))
    check(f"only the integration layer uses the result — state, the ontology_linker agent, its runtime and the "
          f"grounding runtime ({sorted(users)})",
          sorted(users) == ["understanding/grounding/factory.py", "understanding/linking/factory.py",
                            "understanding/linking/node.py", "workflows/state.py"])


def _raises(function):
    try:
        function()
    except Exception as exc:  # the caller checks which
        return exc
    return None


if __name__ == "__main__":
    sys.exit(main())
