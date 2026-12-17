"""The productive ConstraintLinkingRunner (``text2shacl.understanding.linking.runner``): extraction, the three
retrieval channels (semantic explicit), combination, the Linker with Ontology Context, the result builder —
resources built once per run, run-scoped ids, every cited evidence record persisted, errors propagated.

Real catalog, indexes, registry and context service; fake mention/linker models and a fake asymmetric
embedder. No model, no network.

    python tests/unit/understanding/test_ontology_linking_runner.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import copy
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from rdflib import Graph  # noqa: E402

import text2shacl.understanding.linking.agent as linker_agent  # noqa: E402
import text2shacl.understanding.linking.runner as runner_module  # noqa: E402
from text2shacl.understanding.linking.agent import LinkerModelOutputError  # noqa: E402
from text2shacl.understanding.linking.result import (  # noqa: E402
    ConstraintLinkingInput,
    LinkingResultError,
    validate_constraint_linking_result,
)
from text2shacl.understanding.linking.runner import (  # noqa: E402
    CONTEXT_BUDGET,
    OntologyLinkingRunner,
    RetrievalPolicy,
    build_constraint_linking_runner,
)
from text2shacl.understanding.linking.mention_extractor import MentionExtractionOutputError  # noqa: E402

CHECKS = []
EX = "http://example.org/lib#"
ONTOLOGY = """@prefix ex: <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
ex:Book a owl:Class ; rdfs:label "Book"@en .
ex:Person a owl:Class ; rdfs:label "Person"@en .
ex:Volume a owl:Class ; skos:definition "A bound collection of pages"@en .
ex:author a owl:ObjectProperty ; rdfs:label "author"@en ; rdfs:domain ex:Book ; rdfs:range ex:Person .
ex:writer a owl:ObjectProperty ; rdfs:label "writer"@en ; skos:altLabel "author"@en ; rdfs:domain ex:Book ;
    rdfs:range ex:Person .
ex:title a owl:DatatypeProperty ; rdfs:label "title"@en .
"""
REF = {"snapshot_id": "snap-lib-1", "filename": "lib.ttl", "format": "turtle"}
POLICY = RetrievalPolicy(lexical_limit=5, lexical_min_score=0.6, semantic_limit=3, semantic_min_score=0.5)
TERMS = {
    "Every Book must have an author.": [("Book", "CLASS"), ("author", "PROPERTY")],
    "Each Person has a title.": [("Person", "CLASS"), ("title", "PROPERTY")],
    "Every Bok must have a title.": [("Bok", "CLASS")],
    "Every codex has pages.": [("codex", "CLASS")],
    "Every Qwxz has a size.": [("Qwxz", "CLASS")],
    "Values must be unique.": [],
}
CHOICE = {"Book": EX + "Book", "author": EX + "author", "Person": EX + "Person", "title": EX + "title",
          "Bok": EX + "Book", "codex": EX + "Volume"}


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def payload(messages):
    content = messages[-1]["content"]
    return json.loads(content[content.rindex("INPUT\n") + len("INPUT\n"):])


class MentionModel:
    """Replies the TERMS of the scope text with their real spans (optionally in reverse order)."""

    def __init__(self, reverse=False, reply=None):
        self.reverse, self.reply, self.calls = reverse, reply, 0

    def invoke(self, messages):
        self.calls += 1
        if self.reply is not None:
            return self.reply
        text = payload(messages)["scope_text"]
        mentions = [{"text": term, "start": text.index(term), "end": text.index(term) + len(term),
                     "expected_kind": kind} for term, kind in TERMS[text]]
        return json.dumps({"mentions": list(reversed(mentions)) if self.reverse else mentions})


class LinkerModel:
    """Decides by the mention's text: ``first(payload)`` on a first call (None: decide at once), ``decide``
    on a final call. Records every call."""

    def __init__(self, first=None, decide=None):
        self.first, self.decide, self.calls = first, decide or pick, []

    def invoke(self, messages):
        self.calls.append(copy.deepcopy(messages))
        data = payload(messages)
        if "context" not in data and self.first is not None:
            reply = self.first(data)
            if reply is not None:
                return json.dumps(reply)
        return json.dumps(self.decide(data))


def ref_of(data, uri):
    return next((c["candidate_ref"] for c in data["candidates"] if c["uri"] == uri), None)


def pick(data):
    ref = ref_of(data, CHOICE.get(data["mention"]["text"]))
    if ref is None:
        return {"outcome": "no_link", "candidate_ref": None, "no_link_reason": "no_suitable_candidate",
                "rationale": "no candidate fits"}
    return {"outcome": "linked", "candidate_ref": ref, "no_link_reason": None, "rationale": "it fits"}


def refuse(data):
    return {"outcome": "no_link", "candidate_ref": None, "no_link_reason": "no_suitable_candidate",
            "rationale": "none fits"}


def compare_authors(data):
    if data["mention"]["text"] != "author":
        return None
    return {"request_type": "compare_entities", "candidate_refs": [ref_of(data, EX + "author"),
                                                                   ref_of(data, EX + "writer")],
            "comparison_aspects": ["declared_domain_range", "annotations"], "purpose": "Two properties named author."}


def describe_first(data):
    return {"request_type": "describe_entities", "candidate_refs": [data["candidates"][0]["candidate_ref"]],
            "fields": ["labels", "definitions"], "purpose": "Inspect the candidate."}


class Embedder:
    """Asymmetric fake: documents and queries from separate tables; counts both operations."""

    embedding_model_id = "fake-embedder/1"
    DOCUMENTS = {"A bound collection of pages": (1, 0, 0), "Volume": (0.9, 0.1, 0)}
    QUERIES = {"codex": (1, 0, 0)}

    def __init__(self):
        self.documents, self.queries = [], []

    def embed_documents(self, texts):
        self.documents.append(list(texts))
        return [self.DOCUMENTS.get(text, (0, 0, 1)) for text in texts]

    def embed_query(self, text):
        self.queries.append(text)
        return self.QUERIES.get(text, (0, 1, 0))


def graph():
    return Graph().parse(data=ONTOLOGY, format="turtle")


def runner(embedder=None, mention=None, linker=None, **options):
    return build_constraint_linking_runner(graph(), execution_id=options.pop("execution_id", "exec-1"),
                                           ontology_ref=options.pop("ontology_ref", REF),
                                           mention_model=mention or MentionModel(), linker_model=linker or LinkerModel(),
                                           retrieval=options.pop("retrieval", POLICY), semantic_embedder=embedder,
                                           **options)


def run(text, cid="C1", **options):
    built = runner(**options)
    return built(ConstraintLinkingInput(cid, text)), built


class ContextSpy:
    """Counts the real context service's calls, keeping each effective request and its mention store."""

    def __init__(self, fail=None):
        self.fail, self.requests, self.stores = fail, [], []

    def __enter__(self):
        self.original = linker_agent.execute_context_request

        def spy(request, **options):
            self.requests.append(copy.deepcopy(request))
            self.stores.append(dict(options["mentions"]))
            if self.fail:
                raise self.fail
            return self.original(request, **options)

        linker_agent.execute_context_request = spy
        return self

    def __exit__(self, *exc):
        linker_agent.execute_context_request = self.original


def signals(result, n):
    return {s["method"] for s in candidates_of(result, n)}


def candidates_of(result, n):
    # The decision keeps candidate URIs; the signals live in the evidence of that mention.
    mention_id = result["mentions"][n]["mention_id"]
    return [e for e in result["evidence"] if e.get("mention_id") == mention_id and "method" in e]


def main():
    zero_checks()
    exact_checks()
    channel_checks()
    no_candidate_checks()
    multiple_checks()
    context_checks()
    evidence_checks()
    id_checks()
    resource_checks()
    error_checks()
    construction_checks()
    isolation_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


def zero_checks():
    mention, linker, embedder = MentionModel(), LinkerModel(), Embedder()
    built = runner(embedder, mention, linker)
    with ContextSpy() as spy:
        result = built(ConstraintLinkingInput("C1", "Values must be unique."))
    check("zero mentions: an empty, valid result (mentions, decisions, links, evidence all empty)",
          result == {"constraint_id": "C1", "mentions": [], "decisions": [], "links": [], "evidence": []})
    check("zero mentions: 1 mention-model call, no retrieval query, no linker call, no context",
          mention.calls == 1 and embedder.queries == [] and linker.calls == [] and spy.requests == [])


def exact_checks():
    linker = LinkerModel()
    result, built = run("Every Book must have an author.", linker=linker)
    check("exact: mention -> combined retrieval -> decision -> link -> a valid ConstraintLinkingResult",
          validate_constraint_linking_result(result, scope_text="Every Book must have an author.")
          and [(m["mention_id"], m["text"]) for m in result["mentions"]] == [("C1.M1", "Book"), ("C1.M2", "author")]
          and [link["uri"] for link in result["links"]] == [EX + "Book", EX + "author"])
    check("exact: no auto-link — the linker model is called for each mention (2 calls)", len(linker.calls) == 2)
    check("exact: the Book decision considered ex:Book; the author decision both properties named author",
          result["decisions"][0]["candidate_uris"] == [EX + "Book"]
          and result["decisions"][1]["candidate_uris"] == [EX + "author", EX + "writer"]
          and result["decisions"][0]["decided_by"]["method"] == "model_selection")
    check("exact: the cited retrieval evidence is persisted (exact lexical_match evidence of ex:Book)",
          set(result["decisions"][0]["evidence_ids"]) <= {e["evidence_id"] for e in result["evidence"]}
          and any(e["kind"] == "lexical_match" and e["uri"] == EX + "Book" for e in result["evidence"]))


def channel_checks():
    result, _ = run("Every Bok must have a title.")
    check("lexical-only: 'Bok' finds ex:Book by lexical retrieval alone, and it is selected",
          result["links"][0]["uri"] == EX + "Book" and signals(result, 0) == {"lexical"})
    embedder = Embedder()
    result, built = run("Every codex has pages.", embedder=embedder)
    check("semantic-only: 'review' finds ex:Volume by its definition through semantic retrieval, and it is selected",
          result["links"][0]["uri"] == EX + "Volume" and signals(result, 0) == {"semantic"})
    check("semantic: the index embedded documents once at build (embed_documents), the mention as a query",
          len(embedder.documents) == 1 and embedder.queries == ["codex"])
    unused = Embedder()
    result, built = run("Every Bok must have a title.")
    check("without a semantic channel (explicit None): exact + lexical only, no embedding attempted",
          built.resources.semantic_index is None and built.resources.semantic_embedder is None
          and unused.documents == unused.queries == [] and "semantic" not in {e.get("method") for e in result["evidence"]})


def no_candidate_checks():
    linker = LinkerModel()
    result, _ = run("Every Qwxz has a size.", embedder=Embedder(), linker=linker)
    check("no candidates: deterministic_no_candidates no_link, and no linker call",
          result["decisions"][0]["decided_by"]["method"] == "deterministic_no_candidates"
          and result["links"][0]["outcome"] == "no_link" and linker.calls == [])


def multiple_checks():
    result, _ = run("Every Book must have an author.", mention=MentionModel(reverse=True))
    check("several mentions: in span order whatever the model's order, one result, decisions and links aligned",
          [m["mention_id"] for m in result["mentions"]] == ["C1.M1", "C1.M2"]
          and [d["mention_id"] for d in result["decisions"]] == ["C1.M1", "C1.M2"]
          and [m["text"] for m in result["mentions"]] == ["Book", "author"])
    check("several mentions: retrieval per mention (no candidate of one in the other's decision)",
          EX + "author" not in result["decisions"][0]["candidate_uris"]
          and EX + "Book" not in result["decisions"][1]["candidate_uris"])


def context_checks():
    linker = LinkerModel(first=compare_authors)
    with ContextSpy() as spy:
        result, built = run("Every Book must have an author.", linker=linker)
    author = result["decisions"][1]
    by_id = {e["evidence_id"]: e for e in result["evidence"]}
    context_ids = [i for i in author["evidence_ids"] if by_id[i]["kind"] in ("ontology_annotation",
                                                                              "ontology_assertion")]
    check("context compare: the linker asked compare_entities once (2 calls for author, 1 for Book), real service",
          len(spy.requests) == 1 and spy.requests[0]["request_type"] == "compare_entities" and len(linker.calls) == 3)
    check("context compare: the decision cites retrieval and context evidence, every id persisted in the result",
          context_ids and all(i in by_id for i in author["evidence_ids"])
          and any(by_id[i]["kind"] == "lexical_match" for i in author["evidence_ids"])
          and validate_constraint_linking_result(result, scope_text="Every Book must have an author."))
    check("context compare: context evidence is about the selected candidate only (ex:author)",
          all(by_id[i]["subject"] == EX + "author" for i in context_ids))
    check("context compare: the persisted audit set also keeps the other candidate's context evidence",
          any(e.get("subject") == EX + "writer" for e in result["evidence"]))
    request = spy.requests[0]
    check("context: runtime metadata injected by code — execution, constraint, ontology ref, requester, budget",
          request["execution_id"] == "exec-1" and request["constraint_id"] == "C1"
          and request["ontology_ref"] == REF and request["requester"] == "ontology_linker"
          and request["budget"] == dict(CONTEXT_BUDGET) and request["parameters"]["mention"] == "C1.M2")
    check("context: the mention store holds this constraint's extracted mentions (C1.M1, C1.M2), no other",
          set(spy.stores[0]) == {"C1.M1", "C1.M2"})
    linker = LinkerModel(first=describe_first)
    with ContextSpy() as spy:
        result, _ = run("Every Book must have an author.", linker=linker)
    check("context describe: valid result, the describe evidence of the selected card persisted and cited",
          len(spy.requests) == 2 and validate_constraint_linking_result(result, scope_text="Every Book must have an author.")
          and any(e["kind"] == "operation_result" and e["evidence_id"] in result["decisions"][0]["evidence_ids"]
                  for e in result["evidence"]))
    with ContextSpy() as spy:
        result, _ = run("Every Book must have an author.", linker=LinkerModel(first=compare_authors),
                        context_evidence=False)
    check("context without its evidence allocator: valid, no context evidence invented, retrieval evidence only",
          len(spy.requests) == 1 and validate_constraint_linking_result(result, scope_text="Every Book must have an author.")
          and {e["kind"] for e in result["evidence"]} <= {"lexical_match", "retrieval_signal"})


def evidence_checks():
    result, _ = run("Every Book must have an author.", linker=LinkerModel(decide=refuse))
    check("no_link: the decisions cite no evidence, yet the result keeps the retrieval audit evidence",
          all(d["evidence_ids"] == [] and d["outcome"] == "no_link" for d in result["decisions"])
          and len(result["evidence"]) > 0)
    original = runner_module.execute_link_mention

    def stripped(*args, **kwargs):
        execution = original(*args, **kwargs)
        return type(execution)(execution.selection, ())

    runner_module.execute_link_mention = stripped
    try:
        error = _raises(lambda: run("Every Book must have an author.", linker=LinkerModel(first=compare_authors)))
    finally:
        runner_module.execute_link_mention = original
    check("the builder refuses a result that dropped cited context evidence (dangling ids), never a silent pass",
          isinstance(error, LinkingResultError) and "not in the result's evidence" in str(error))


def id_checks():
    built = runner(linker=LinkerModel(first=compare_authors))
    with ContextSpy() as spy:
        c1 = built(ConstraintLinkingInput("C1", "Every Book must have an author."))
        c2 = built(ConstraintLinkingInput("C2", "Each Person has a title."))
    ids1, ids2 = {e["evidence_id"] for e in c1["evidence"]}, {e["evidence_id"] for e in c2["evidence"]}
    by_mention = {}
    for e in c1["evidence"]:
        if "mention_id" in e:
            by_mention.setdefault(e["mention_id"], set()).add(e["evidence_id"])
    check("evidence ids: unique across the mentions of a constraint", not by_mention["C1.M1"] & by_mention["C1.M2"])
    check("evidence ids: unique across constraints of one run (one run-scoped allocator), ev:exec-1:<n>",
          not ids1 & ids2 and all(i.startswith("ev:exec-1:") for i in ids1 | ids2))
    decisions = [d["decision_id"] for d in c1["decisions"] + c2["decisions"]]
    check("decision ids: unique and deterministic (D:link:C1.M1#1, C1.M2, C2.M1, C2.M2)",
          decisions == ["D:link:C1.M1#1", "D:link:C1.M2#1", "D:link:C2.M1#1", "D:link:C2.M2#1"])
    check("context request ids: one per context call, run-scoped; direct decisions consume none",
          [r["request_id"] for r in spy.requests] == ["Q:exec-1:1"])
    built = runner(linker=LinkerModel(first=describe_first))
    with ContextSpy() as spy:
        built(ConstraintLinkingInput("C1", "Every Bok must have a title."))
        built(ConstraintLinkingInput("C2", "Each Person has a title."))
    check("context request ids: a context call in C1 and in C2 get different ids (Q:exec-1:1, :2, :3)",
          [r["request_id"] for r in spy.requests] == ["Q:exec-1:1", "Q:exec-1:2", "Q:exec-1:3"]
          and [r["constraint_id"] for r in spy.requests] == ["C1", "C2", "C2"])


def resource_checks():
    counts = {"catalog": 0, "exact": 0, "lexical": 0, "semantic": 0}
    originals = {name: getattr(runner_module, name) for name in ("build_ontology_catalog", "build_exact_index",
                                                                 "build_lexical_index", "build_semantic_index")}

    def counting(key, function):
        def wrapper(*args, **kwargs):
            counts[key] += 1
            return function(*args, **kwargs)
        return wrapper

    for (name, function), key in zip(originals.items(), counts):
        setattr(runner_module, name, counting(key, function))
    try:
        embedder = Embedder()
        built = runner(embedder)
        resources = built.resources
        built(ConstraintLinkingInput("C1", "Every Book must have an author."))
        built(ConstraintLinkingInput("C2", "Every codex has pages."))
    finally:
        for name, function in originals.items():
            setattr(runner_module, name, function)
    check("resources: catalog, exact, lexical and semantic indexes built once per runner, reused by constraints",
          counts == {"catalog": 1, "exact": 1, "lexical": 1, "semantic": 1} and built.resources is resources)
    check("resources: embed_documents only at build; embed_query once per mention (3 mentions)",
          len(embedder.documents) == 1 and embedder.queries == ["Book", "author", "codex"])
    source = graph()
    triples = len(source)
    before = json.dumps({uri: built.resources.catalog[uri] for uri in built.resources.catalog}, sort_keys=True)
    linking_input = ConstraintLinkingInput("C1", "Every Book must have an author.")
    built(linking_input)
    check("immutability: the catalog, the input and the graph source are unchanged by runs",
          json.dumps({uri: built.resources.catalog[uri] for uri in built.resources.catalog}, sort_keys=True) == before
          and linking_input == ConstraintLinkingInput("C1", "Every Book must have an author.")
          and len(source) == triples and isinstance(built, OntologyLinkingRunner))


def error_checks():
    error = _raises(lambda: run("Every Book must have an author.", mention=MentionModel(reply="not json")))
    check("invalid mention-model output propagates (MentionExtractionOutputError), no empty result",
          isinstance(error, MentionExtractionOutputError))
    linker = LinkerModel(decide=lambda data: {"outcome": "linked", "candidate_ref": EX + "Book",
                                              "no_link_reason": None, "rationale": "uri"})
    check("invalid linker output propagates (LinkerModelOutputError), no fallback",
          isinstance(_raises(lambda: run("Every Book must have an author.", linker=linker)), LinkerModelOutputError))
    linker = LinkerModel(first=compare_authors)
    with ContextSpy(fail=RuntimeError("context invariant broken")):
        error = _raises(lambda: run("Every Book must have an author.", linker=linker))
    check("a context failure propagates, no retry (the author mention's linker called once)",
          isinstance(error, RuntimeError) and len(linker.calls) == 2)


def construction_checks():
    for label, options in (("an execution id with ':'", {"execution_id": "run:1"}),
                           ("an empty execution id", {"execution_id": ""}),
                           ("an ontology_ref without snapshot_id", {"ontology_ref": {"filename": "x", "format": None}}),
                           ("a blank snapshot_id", {"ontology_ref": {**REF, "snapshot_id": " "}})):
        check(f"construction refuses {label}", isinstance(_raises(lambda options=options: runner(**options)),
                                                          ValueError))
    check("construction refuses a retrieval policy that is not a RetrievalPolicy",
          isinstance(_raises(lambda: runner(retrieval={"lexical_limit": 5})), TypeError))
    check("the two model roles are kept apart (one may be the other's backend, never assumed)",
          runner().mention_model is not runner().linker_model)


def isolation_checks():
    code = ("import sys, text2shacl.understanding.linking.runner; print(sorted(m for m in sys.modules "
            "if m.split('.')[0] in ('langgraph', 'langchain_core', 'openai', 'torch', 'httpx') "
            "or m.startswith(('text2shacl.workflows', 'text2shacl.inference.providers', 'text2shacl.inference.context', 'text2shacl.inference.models', 'text2shacl.inference.policy', 'text2shacl.inference.rate_limit'))))")

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.path.join(REPO, "src"), "PYTHONDONTWRITEBYTECODE": "1"})
    check("the runner imports no LangGraph, multi-agent system (Target Identifier, Grounder), inference or LLM client",
          done.returncode == 0 and done.stdout.strip() == "[]")


def _raises(function):
    try:
        function()
    except Exception as exc:  # the caller checks which
        return exc
    return None


if __name__ == "__main__":
    sys.exit(main())
