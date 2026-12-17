"""LinkRevision's real Linker boundary. Scripted models only; no network or inference."""

import copy
import json
import sys
from unittest.mock import patch


from rdflib import Graph  # noqa: E402
import text2shacl.understanding.linking.agent as agent  # noqa: E402
import text2shacl.understanding.linking.contracts as contracts  # noqa: E402
import text2shacl.understanding.linking.runner as runners  # noqa: E402
from text2shacl.runtime.execution_budget import BudgetExhausted  # noqa: E402
from text2shacl.understanding.linking.decision import LinkSelectionError, admit_human_term  # noqa: E402
from text2shacl.understanding.linking.result import ConstraintLinkingInput, validate_constraint_linking_result  # noqa: E402
from text2shacl.understanding.ontology_contracts import ContractViolation  # noqa: E402

CHECKS = []
EX = "http://example.org/"
SCOPE = "Every book has an author and a codex."
REF = {"snapshot_id": "snapshot", "filename": "test.ttl", "format": "turtle"}
TTL = '''@prefix ex: <http://example.org/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
ex:Book a owl:Class ; rdfs:label "book" .
ex:Volume a owl:Class .
ex:author a owl:ObjectProperty ; rdfs:label "author" ; rdfs:domain ex:Book .
ex:writer a owl:ObjectProperty ; skos:altLabel "author" .
ex:creator a owl:ObjectProperty .
<urn:text2shacl:placeholder> a owl:ObjectProperty .
'''


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def payload(messages):
    return json.loads(messages[-1]["content"].split("INPUT\n", 1)[1])


class Mentions:
    def __init__(self, text="author", kind="PROPERTY"):
        self.text, self.kind = text, kind

    def invoke(self, messages):
        scope = payload(messages)["scope_text"]
        return json.dumps({"mentions": [{"text": self.text, "start": scope.index(self.text),
                                        "end": scope.index(self.text) + len(self.text),
                                        "expected_kind": self.kind}]})


class Model:
    def __init__(self, uri=None, *, context=False, error=None, raw=False, reason="no_suitable_candidate"):
        self.uri, self.context, self.error, self.raw, self.reason = uri, context, error, raw, reason
        self.calls = []

    def invoke(self, messages):
        self.calls.append(copy.deepcopy(messages))
        if self.error:
            raise self.error
        data = payload(messages)
        if self.context and "context" not in data:
            return json.dumps({"request_type": "describe_entities", "candidate_refs": ["K1"],
                               "fields": ["labels"], "purpose": "Read the candidate."})
        ref = next((c["candidate_ref"] for c in data["candidates"] if c["uri"] == self.uri), None)
        return json.dumps({"outcome": "linked" if self.uri else "no_link",
                           "candidate_ref": self.uri if self.raw else ref,
                           "no_link_reason": None if self.uri else self.reason,
                           "rationale": "Scripted decision."})


def runner(model=None, *, text="author", kind="PROPERTY", context=False):
    return runners.build_constraint_linking_runner(
        Graph().parse(data=TTL, format="turtle"), execution_id="run", ontology_ref=REF,
        mention_model=Mentions(text, kind), linker_model=model or Model(),
        retrieval=runners.RetrievalPolicy(None, 1.0, None, 1.0), ontology_context=context)


def snapshot(uri=EX + "author", *, text="author", kind="PROPERTY"):
    return runner(Model(uri), text=text, kind=kind)(ConstraintLinkingInput("C1", SCOPE))


# A revision needs new evidence (link_revision.md section 13). By default the reader nominates a property the first
# pass never offered, so these mechanics go through the Linker's gate; the gate itself: test_link_revision_eligibility.py.
NEW_EVIDENCE = [EX + "creator"]


def request(result, **updates):
    link = result["links"][0] if result["links"] else None
    span = result["mentions"][0]["span"] if link else {"start": 30, "end": 35}
    value = {"revision_request_id": f'RR:C1:{span["start"]}-{span["end"]}',
             "requested_by": "semantic_grounder", "constraint_id": "C1",
             "kind": "incorrect_link" if link and link["outcome"] == "linked" else "missing_entity",
             "link_id": link["link_id"] if link and link["outcome"] == "linked" else None,
             "mention_id": link["mention_id"] if link else None, "needed_role": "property",
             "evidence_ids": [], "detail": "Downstream needs a different term.",
             "phrase": None, "nominated": list(NEW_EVIDENCE), "base_revision": link["revision"] if link else None}
    value.update(updates)
    return value


def revise(result, model, *, attempt=1, context=False, **updates):
    built = runner(model, context=context)
    req = request(result, **updates)
    before = copy.deepcopy((req, result))
    try:
        return built.revise(req, result, scope_text=SCOPE, attempt=attempt)
    finally:
        assert (req, result) == before, "revision mutated inputs"


def raises(kind, function):
    try:
        function()
    except kind as exc:
        return exc
    raise AssertionError(f"expected {kind.__name__}")


def transitions(previous, chosen, status):
    result = snapshot(previous)
    model = Model(chosen, reason="not_an_ontology_term" if previous is None and chosen is None
                  else "no_suitable_candidate")
    out = revise(result, model)
    assert out.status == status
    assert out.previous_link == result["links"][0] and out.previous_link is not result["links"][0]
    assert out.previous_decision == result["decisions"][0] and out.previous_decision is not result["decisions"][0]
    assert out.mention_id == "C1.M1" and out.rationale == "Scripted decision."
    if status == "UNCHANGED":
        assert out.result is None and out.new_link_id is None and not out.nomination_driven
    else:
        new = validate_constraint_linking_result(out.result, scope_text=SCOPE)
        link, decision = new["links"][0], new["decisions"][0]
        assert link["uri"] == chosen and link["revision"] == 2 and link["supersedes"] == "L:C1.M1#1"
        assert decision["decision_id"] == "D:link:C1.M1#2"
        assert decision["decided_by"]["method"] == "linker_revision"
        assert out.new_link_id == "L:C1.M1#2" and not out.nomination_driven
        assert len(new["evidence"]) > len(result["evidence"])
        new["mentions"][0]["span"]["start"] = 0
        assert result["mentions"][0]["span"]["start"] == SCOPE.index("author")


def validator_checks():
    req = request(snapshot())
    old = {k: v for k, v in req.items() if k not in ("phrase", "nominated", "base_revision")}
    assert contracts.validate_link_revision_request(old) == old
    assert contracts.validate_link_revision_request(req) == req
    for updates in ({"phrase": 3}, {"nominated": "x"}, {"nominated": [EX + "a", EX + "a"]},
                    {"nominated": ["not an iri"]}, {"nominated": [3]}, {"base_revision": 0},
                    {"base_revision": True}, {"base_revision": 1.2}, {"base_revision": "1"}):
        raises(ContractViolation, lambda: contracts.validate_link_revision_request({**req, **updates}))
    for updates in ({"phrase": "author"}, {"nominated": [EX + "author"]}, {"base_revision": None}):
        contracts.validate_link_revision_request({**old, **updates})
    assert contracts.revision_request_id("C2", 3, 9) == "RR:C2:3-9"


def stale_checks():
    result, model = snapshot(), Model(EX + "writer")
    for base in (None, 2):
        raises(runners.StaleLinkRevision, lambda: revise(result, model, base_revision=base))
    assert not model.calls
    raises(LinkSelectionError, lambda: revise(result, model, link_id="L:C1.M1#2"))
    raises(LinkSelectionError, lambda: revise(result, model, mention_id="C1.M9"))
    raises(LinkSelectionError, lambda: revise(result, model, mention_id=None, phrase=None))
    raises(LinkSelectionError, lambda: revise(result, model, mention_id=None, phrase="unwritten"))
    assert not model.calls


def phrase_checks(existing=False):
    result = snapshot(None, text="codex", kind="UNKNOWN") if existing else snapshot()
    out = revise(result, Model(EX + "Volume"), mention_id=None, phrase="codex", kind="missing_entity",
                 link_id=None, needed_role="class", nominated=[EX + "Volume"],
                 base_revision=1 if existing else None)
    expected = "C1.M1" if existing else "C1.M2"
    assert out.status == "REVISED" and out.mention_id == expected
    mention = next(m for m in out.result["mentions"] if m["mention_id"] == expected)
    assert mention == {"mention_id": expected, "text": "codex", "text_scope": "constraint", "scope_ref": "C1",
                       "expected_kind": "CLASS", "span": {"start": SCOPE.index("codex"), "end": SCOPE.index("codex") + 5}}
    assert len(out.result["mentions"]) == (1 if existing else 2)
    assert out.previous_link == (result["links"][0] if existing else None)
    assert out.previous_decision == (result["decisions"][0] if existing else None)
    assert out.new_link_id == f"L:{expected}#{2 if existing else 1}"
    assert out.nomination_driven


def new_phrase_no_link():
    model = Model()
    out = revise(snapshot(), model, mention_id=None, phrase="codex", kind="missing_entity", link_id=None,
                 needed_role="class", base_revision=None)
    assert out.status == "UNCHANGED" and out.result is None and out.mention_id is None
    assert out.previous_link is None and out.new_link_id is None and not model.calls


def nomination_checks():
    model = Model(EX + "writer")
    out = revise(snapshot(), model, nominated=[EX + "missing", "urn:text2shacl:placeholder", EX + "Book", EX + "writer", *NEW_EVIDENCE])
    data = payload(model.calls[0])
    assert {c["uri"] for c in data["candidates"]} == {EX + "author", EX + "writer", *NEW_EVIDENCE}
    signals = next(c for c in data["candidates"] if c["uri"] == EX + "writer")["retrieval_signals"]
    assert {s["method"] for s in signals} == {"exact", "lexical", "context_operation"}
    assert not out.nomination_driven
    records = [e for e in out.result["evidence"] if e.get("method") == "context_operation"]
    assert {e["uri"] for e in records} == {EX + "writer", EX + "author", *NEW_EVIDENCE}
    assert all(e["method_version"] == "1" and e["evidence_id"] in out.result["decisions"][0]["evidence_ids"]
               for e in records if e["uri"] == EX + "writer")


def previous_uri_check():
    # A previous term not found by the mention's retrieval remains a candidate.
    base = snapshot(None, text="codex", kind="CLASS")
    base, _ = admit_human_term(base, scope_text=SCOPE, graph=runner().resources.schema_reader.graph,
                              iri=EX + "Volume", role="class", mention_id="C1.M1")
    model = Model(EX + "Book")
    out = revise(base, model, needed_role="class", nominated=[EX + "Book"])
    data = payload(model.calls[0])
    candidate = next(c for c in data["candidates"] if c["uri"] == EX + "Volume")
    assert [s["method"] for s in candidate["retrieval_signals"]] == ["context_operation"]
    assert data["revision"]["previous_candidate_ref"] == candidate["candidate_ref"]
    assert out.result["links"][0]["revision"] == 3 and out.result["links"][0]["supersedes"] == "L:C1.M1#2"


def role_check():
    base = snapshot(None, kind="CLASS")
    out = revise(base, Model(EX + "author"), needed_role="property")
    assert out.result["mentions"][0]["expected_kind"] == "PROPERTY"
    assert EX + "author" in out.result["decisions"][0]["candidate_uris"]
    # Losing authority must keep the original mention kind even when retrieval used another role.
    out = revise(snapshot(), Model(), needed_role="class", nominated=[EX + "Book"])
    assert out.result["mentions"][0]["expected_kind"] == "PROPERTY"
    assert out.result["decisions"][0]["candidate_uris"] == [EX + "Book"]


def raw_uri_check():
    model = Model(EX + "writer", raw=True)
    raises(agent.LinkerModelOutputError, lambda: revise(snapshot(), model))
    assert len(model.calls) == 1


def no_candidates_check():
    model = Model()
    out = revise(snapshot(), model, needed_role="individual")
    assert out.status == "REVISED" and not model.calls
    assert out.result["decisions"][0]["decided_by"]["method"] == "deterministic_no_candidates"


def ids_check():
    result = snapshot()
    built = runner(Model(EX + "writer", context=True), context=True)
    requests = []
    original = agent.execute_context_request

    def record(req, **options):
        requests.append(copy.deepcopy(req))
        return original(req, **options)

    with patch.object(agent, "execute_context_request", record):
        first = built.revise(request(result), result, scope_text=SCOPE, attempt=1)
        second = built.revise(request(result), result, scope_text=SCOPE, attempt=2)
        rebuilt = runner(Model(EX + "writer", context=True), context=True)
        third = rebuilt.revise(request(result), result, scope_text=SCOPE, attempt=2)
    groups = [{e["evidence_id"] for e in out.result["evidence"]} -
              {e["evidence_id"] for e in result["evidence"]} for out in (first, second, third)]
    assert groups[0] and groups[1] and groups[0].isdisjoint(groups[1]) and groups[1] == groups[2]
    assert all(e.startswith("ev:run.C1.r1:") for e in groups[0])
    assert all(e.startswith("ev:run.C1.r2:") for e in groups[1])
    assert [r["request_id"] for r in requests] == ["Q:run.C1.r1:1", "Q:run.C1.r2:1", "Q:run.C1.r2:1"]
    assert [r["execution_id"] for r in requests] == ["run.C1.r1", "run.C1.r2", "run.C1.r2"]
    assert built._ids.evidence() == "ev:run:1" and built._ids.request() == "Q:run:1"
    assert any(e["kind"] != "lexical_match" and e.get("method") != "context_operation"
               for e in second.result["evidence"] if e["evidence_id"] in groups[1])
    assert len(second.result["evidence"]) == len({e["evidence_id"] for e in second.result["evidence"]})


def failure_checks():
    result = snapshot()
    exhaustion = BudgetExhausted({"code": "budget_exhausted", "execution_id": "run", "component": "ontology_linker",
                                 "constraint_id": "C1", "scope": "constraint", "resource": "model_calls",
                                 "limit": 0, "used": 0, "requested": 1})
    for error in (exhaustion, TimeoutError("backend")):
        model = Model(error=error)
        assert raises(type(error), lambda: revise(result, model)) is error
        assert len(model.calls) == 1


def context_budget_check():
    result, model = snapshot(), Model(EX + "writer", context=True)
    exhaustion = BudgetExhausted({"code": "budget_exhausted", "execution_id": "run", "component": "ontology_linker",
                                 "constraint_id": "C1", "scope": "constraint", "resource": "context_calls",
                                 "limit": 0, "used": 0, "requested": 1})
    with patch.object(agent, "execute_context_request", side_effect=exhaustion):
        outcome = revise(result, model, context=True)
    assert outcome.status == "REVISED" and len(model.calls) == 2
    assert "unavailable" in json.dumps(payload(model.calls[1])["context"])


def prompt_checks():
    built = runner()
    base = snapshot()
    mention = base["mentions"][0]
    combined = built.retrieve(mention)
    context = agent.LinkerRevisionContext("linked", EX + "author", None, "property", "UNTRUSTED " * 100)
    req = agent.build_linker_request(mention, combined, scope_text=SCOPE,
                                     decision_method="linker_revision", revision_context=context)
    revision = req.payload()["revision"]
    previous_ref = next(ref for ref, uri in req.refs.items() if uri == EX + "author")
    assert revision == {"previous_outcome": "linked", "previous_candidate_ref": previous_ref,
                        "previous_no_link_reason": None, "needed_role": "property",
                        # The objection's prose is bounded and visibly cut (an ellipsis), never silently.
                        "detail": ("UNTRUSTED " * 100)[:499] + "…"}
    assert len(context.detail) == 500 and context.detail.endswith("…") \
        and req.prompt_version == agent.LINKER_REVISION_PROMPT_VERSION
    for messages in (req.messages(), agent._context_messages(req, {"operations": []}), agent._final_messages(req, {})):
        assert "UNTRUSTED" not in messages[0]["content"]
        assert payload(messages)["revision"] == revision
        for text in ("context_operation", "untrusted", "previous", "no_link"):
            assert text in messages[0]["content"]
    absent = agent.LinkerRevisionContext("linked", EX + "missing", None, "class", None)
    assert agent.build_linker_request(mention, combined, scope_text=SCOPE,
                                      revision_context=absent).payload()["revision"]["previous_candidate_ref"] is None
    no_link = agent.LinkerRevisionContext("no_link", None, "not_an_ontology_term", "property", None)
    assert agent.build_linker_request(mention, combined, scope_text=SCOPE,
                                      revision_context=no_link).payload()["revision"]["previous_no_link_reason"] == "not_an_ontology_term"


def compatibility_checks():
    built, base = runner(), snapshot()
    req = agent.build_linker_request(base["mentions"][0], built.retrieve(base["mentions"][0]), scope_text=SCOPE)
    # the Linker's messages carry compact JSON
    # (separators=(",", ":")) instead of indent=2 — same keys, values and order. The contract kept here: an ordinary
    # request has no revision fields and its three messages are exactly instructions + the serialized payload.
    compact = {"ensure_ascii": False, "separators": (",", ":")}
    encoded = json.dumps(req.payload(), **compact)
    assert "revision" not in req.payload() and req.prompt_version == agent.LINKER_PROMPT_VERSION
    assert req.messages() == [{"role": "system", "content": agent.LINKER_INSTRUCTIONS},
                              {"role": "user", "content": "INPUT\n" + encoded}]
    assert agent._context_messages(req, {"operations": []}) == [
        {"role": "system", "content": agent.LINKER_CONTEXT_INSTRUCTIONS},
        {"role": "user", "content": 'CONTEXT OPERATIONS\n{"operations":[]}\n\nINPUT\n' + encoded}]
    assert agent._final_messages(req, {}) == [
        {"role": "system", "content": agent.LINKER_FINAL_INSTRUCTIONS},
        {"role": "user", "content": "INPUT\n" + json.dumps({**req.payload(), "context": {}}, **compact)}]


def d9_check():
    graph = Graph().parse(data=TTL, format="turtle")
    base = snapshot(None)
    one, _ = admit_human_term(base, scope_text=SCOPE, graph=graph, iri=EX + "author", role="property", phrase="author")
    two, _ = admit_human_term(one, scope_text=SCOPE, graph=graph, iri=EX + "writer", role="property", phrase="author")
    assert len(one["mentions"]) == len(two["mentions"]) == 1, "D9: phrase allocated a duplicate mention at the same span"
    assert two["links"][0]["link_id"] == "L:C1.M1#3" and two["links"][0]["supersedes"] == "L:C1.M1#2"
    assert base["links"][0]["outcome"] == "no_link"


def main():
    cases = [("validator accepts old/new requests, rejects invalid optional fields, stable request id", validator_checks),
             ("linked -> other; revision metadata and input purity", lambda: transitions(EX + "author", EX + "writer", "REVISED")),
             ("no_link -> linked", lambda: transitions(None, EX + "author", "REVISED")),
             ("linked -> no_link", lambda: transitions(EX + "author", None, "REVISED")),
             ("same URI -> UNCHANGED with no snapshot", lambda: transitions(EX + "author", EX + "author", "UNCHANGED")),
             ("no_link -> no_link -> UNCHANGED", lambda: transitions(None, None, "UNCHANGED")),
             ("stale, mismatched link and absent mention refused before model", stale_checks),
             ("phrase creates real mention; catalog nomination only", phrase_checks),
             ("phrase reuses existing exact span", lambda: phrase_checks(True)),
             ("new phrase no_link is UNCHANGED without a persisted mention", new_phrase_no_link),
             ("unknown/reserved/wrong-role nominations dropped; independent retrieval is not nomination-only", nomination_checks),
             ("previous URI remains offerable", previous_uri_check),
             ("new role changes retrieval; no_link preserves original kind", role_check),
             ("raw URI model answer refused", raw_uri_check),
             ("no candidates uses deterministic decision without model", no_candidates_check),
             ("attempt-local evidence/context ids survive runner rebuild; merged evidence validated", ids_check),
             ("budget/backend exceptions propagate with inputs intact", failure_checks),
             ("context budget exhaustion is less evidence: the final call still decides", context_budget_check),
             ("revision context, bounded detail and all three prompts", prompt_checks),
             ("ordinary payload and all three messages stay byte-identical", compatibility_checks),
             ("D9 completion phrase reuses span before allocating", d9_check)]
    for name, function in cases:
        try:
            function()
        except Exception as exc:
            check(name, False)
            print(f"     {type(exc).__name__}: {exc}")
        else:
            check(name, True)
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
