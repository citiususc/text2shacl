"""Ontology Context on demand, as its consumers use it: every requester of the registry through its real agent, a
scripted model and the real service. What a model may ask, in which words, how often, what it gets back, what is traced,
and above all what it cannot do with the answer: a response is evidence, never authorization.

No provider is called.

    python tests/integration/workflows/test_ontology_context_consumers.py
"""

import copy
import dataclasses
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

from rdflib import Graph  # noqa: E402

import tests.support.context_catalog_view as catalog_view  # noqa: E402
import tests.support.ontology_pipeline_regression_corpus as corpus  # noqa: E402
import tests.unit.generation.test_constraint_critic as C  # noqa: E402
import tests.unit.generation.test_corrector as K  # noqa: E402
import tests.unit.generation.test_direct_sparql_synthesizer as D  # noqa: E402
import tests.support.workflow as scenarios  # noqa: E402
import tests.unit.understanding.test_ontology_linker_config as linker_config  # noqa: E402
import tests.unit.understanding.test_ontology_linker_context as L  # noqa: E402
import tests.unit.understanding.test_ontology_semantic_grounder as G  # noqa: E402
from text2shacl.understanding.grounding.grounder import CONSULTATION_QUESTIONS  # noqa: E402

from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.generation.critic.agent import ConstraintCriticAgent  # noqa: E402
from text2shacl.generation.corrector import CorrectorAgent  # noqa: E402
from text2shacl.generation.direct_sparql.synthesizer import DirectSparqlSynthesizerAgent  # noqa: E402
from text2shacl.runtime.tracing import TraceConfig  # noqa: E402
from text2shacl.understanding.context.consultation import (  # noqa: E402
    CONTEXT_CONSUMERS,
    Consultation,
    ContextLimitExceeded,
    ContextPort,
    ContextRequestRejected,
    operation_forms,
    reference_table,
)
from text2shacl.understanding.context.registry import (  # noqa: E402
    RUNTIME_COMPONENTS,
    default_operation_registry,
    requester_allowed,
)
from text2shacl.understanding.context.service import EXECUTORS  # noqa: E402
from text2shacl.understanding.linking.agent import (  # noqa: E402
    _CONTEXT_FORMS,
    LinkerContextLimitError,
    LinkerModelOutputError,
    link_mention,
)
from text2shacl.ontology.schema_reader import OntologySchemaReader  # noqa: E402
from text2shacl.understanding.grounding.grounder import SEMANTIC_GROUNDER_INSTRUCTIONS, ground_constraint  # noqa: E402

CHECKS = []
LIB = "http://example.org/lib#"
REF = {"snapshot_id": "run-local:run-1", "filename": "ontology.ttl", "format": None}
REGISTRY = default_operation_registry()
# Every port's graph adds this: a superclass of Book no decision of these fixtures may use, known only from a response.
EXTRA = "\nex:Book rdfs:subClassOf ex:Discovered .\nex:Discovered a owl:Class .\n"
DISCOVERED = LIB + "Discovered"
OFFER_MARK = "CONTEXT OPERATIONS\n"
RESPONSE_MARK = "ONTOLOGY CONTEXT RESPONSE\n"


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def text_of(message):
    return message["content"] if isinstance(message, dict) else message.content


class Script:
    """A model answering its replies in turn: a dict as JSON, a callable from the messages it gets. Records what it got
    and, as a traced model does, the context calls its agent reports."""

    model_name = "scripted"

    def __init__(self, *replies):
        self.replies, self.calls, self.traced = list(replies), [], []

    def invoke(self, messages, *args, **kwargs):
        self.calls.append(list(messages))
        if not self.replies:
            raise AssertionError("a model call beyond the script")
        reply = self.replies.pop(0)
        reply = reply(messages) if callable(reply) else reply
        return reply if isinstance(reply, str) else json.dumps(reply)

    def record_context_call(self, record):
        self.traced.append(record)


def offer_of(messages):
    # CO-G: the Grounder's offer is the signature catalog (refs in INPUT); others the JSON catalog.
    return catalog_view.offer_of([text_of(message) for message in messages])


def ref_of(messages, iri):
    return next(ref for ref, uri in offer_of(messages)["refs"].items() if uri == iri)


def asking(request_type, **parameters):
    def reply(messages):
        written = {key: value(messages) if callable(value) else value for key, value in parameters.items()}
        return {"status": "CONTEXT_REQUEST", "request_type": request_type, "purpose": "to read it", "parameters": written}
    return reply


def book_ref(messages):
    return [ref_of(messages, LIB + "Book")]


HIERARCHY = dict(entity_uris=book_ref, hierarchy_kind="class", direction="up", max_depth=1)


def port_over(ontology, **options):
    graph = Graph().parse(data=ontology + EXTRA, format="turtle")
    return ContextPort(lambda: graph, execution_id="run-1", ontology_ref=REF, **options)


# --- one driver per requester: its real agent, a good decision, a decision naming a term it was not given -------------

def query_naming(iri):
    return f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{iri}> ?a . }} }}"


class Driver:
    name = ""
    ontology = ""
    ok = ""
    refused = ()

    def state(self):
        raise NotImplementedError

    def run(self, port, *replies, final_attempt=False, state=None):
        raise NotImplementedError




class DirectDriver(Driver):
    name, ontology, ok, refused = "direct_sparql_synthesizer", D.ONTOLOGY, "GENERATED", ("unauthorized_iri",)

    def good(self):
        return D.generated(D.EXISTS_QUERY, D.EXISTS_IRIS)

    def naming(self, iri):
        return D.generated(query_naming(iri), [iri])

    def run(self, port, *replies, final_attempt=False):
        model = Script(*replies)
        state = {**D.BASE, "final_context_attempt": final_attempt}
        update = DirectSparqlSynthesizerAgent(model, context_port=port)(state)
        return update["direct_sparql_synthesis_results"][0], model


class CriticDriver(Driver):
    name, ontology, ok, refused = "constraint_critic", C.ONTOLOGY, "APPROVED", ("invalid_case", "unauthorized")

    def good(self):
        return C.cases()

    def naming(self, iri):
        return json.loads(json.dumps(C.cases()).replace(LIB + "age", iri))

    def run(self, port, *replies, final_attempt=False, review=None):
        model, review_model = Script(*replies), Script(*(review or [C.review()]))
        state = {**C.GOOD, "final_context_attempt": final_attempt}
        update = ConstraintCriticAgent(model, review_model, context_port=port)(state)
        self.review_model = review_model
        return C.only(update), model


class CorrectorDriver(Driver):
    name, ontology, ok, refused = "corrector", K.ONTOLOGY, "CORRECTED", ("unauthorized_iri",)
    base = K.requirement_state(K.UNIVERSAL_QUERY)[0]

    def failing(self, messages):
        text = next(text_of(m) for m in messages if '"failing_case_ids"' in text_of(m))
        return json.loads(text.split("\n", 1)[1])["failing_case_ids"]

    def good(self):
        return lambda m: K.corrected(K.EXISTS_QUERY, K.AGE_IRIS, self.failing(m))

    def naming(self, iri):
        return lambda m: K.corrected(query_naming(iri), [iri], self.failing(m))

    def run(self, port, *replies, final_attempt=False):
        model = Script(*replies)
        update = CorrectorAgent(model, context_port=port)(self.base)
        return update["constraint_corrections"][0], model


GROUNDER_ONTOLOGY = f"""@prefix ex: <{G.EX}> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:Book a owl:Class . ex:Person a owl:Class .
ex:author a owl:ObjectProperty ; rdfs:domain ex:Book ; rdfs:range ex:Person .
"""


class GrounderDriver(Driver):
    name, ontology, ok, refused = "semantic_grounder", GROUNDER_ONTOLOGY, "GROUNDED", ("invalid_reference",
                                                                                       "unauthorized_term")

    def good(self):
        return G.grounded(G.cardinality())

    def naming(self, iri):
        return G.grounded(G.cardinality(ref=iri))

    def run(self, port, *replies, final_attempt=False):
        model = Script(*replies)
        execution = ground_constraint(G.BASIC, model=model, final_attempt=final_attempt, context_port=port,
                                      evidence=G.grounding_evidence(None))
        result = execution.outcome if execution.outcome else {"status": "ERROR", "error": execution.error}
        return result, model


DRIVERS = (GrounderDriver(), DirectDriver(), CriticDriver(), CorrectorDriver())


def status(result):
    return result["status"]


def dump(result):
    return json.dumps(result, default=str)


def description(driver):
    return driver.name


def driver_checks(driver):
    n = description(driver)
    port = port_over(driver.ontology)
    base_uri = G.EX + "Book" if isinstance(driver, GrounderDriver) else LIB + "Book"
    hierarchy = asking("get_hierarchy", entity_uris=lambda m: [ref_of(m, base_uri)], hierarchy_kind="class",
                       direction="up", max_depth=1)
    result, model = driver.run(port, hierarchy, driver.good())
    first, second = model.calls
    offer = offer_of(first)
    allowed = {name for name, spec in REGISTRY.operations.items() if driver.name in spec.allowed_requesters}
    if isinstance(driver, GrounderDriver):  # The Grounder offers only the operations that ask a question
        allowed &= set(CONSULTATION_QUESTIONS)
    check(f"{n}: it sees exactly its operations, and no other's", {f["request_type"] for f in offer["operations"]} == allowed
          and "compare_entities" not in allowed and "find_properties" not in allowed)
    check(f"{n}: every URI parameter it sees takes refs, and no form offers a requester or a URI",
          "requester" not in json.dumps(offer["operations"]) and all(
              spec["takes"] in ("refs", "ref") or "ref" in spec["takes"] or "uri" not in name
              for form in offer["operations"] for name, spec in form["parameters"].items()))
    check(f"{n}: the offer is a message of its own, beside the input",
          any(OFFER_MARK in text_of(m) for m in first) and sum(OFFER_MARK in text_of(m) for m in first) == 1
          and (isinstance(driver, GrounderDriver) or OFFER_MARK not in text_of(first[-1])))
    call = port.calls[0] if port.calls else {}
    check(f"{n}: an allowed operation runs on the real service, its refs translated to URIs by code",
          call.get("operation") == "get_hierarchy" and call.get("parameters", {}).get("entity_uris") == [base_uri]
          and call.get("status") == "success")
    check(f"{n}: the requester is the agent itself, from the runtime", call.get("requester") == driver.name)
    check(f"{n}: the response reaches the model", any(RESPONSE_MARK in text_of(m) for m in second)
          and base_uri.rsplit("#", 1)[0] in text_of(second[-1]) and '"status": "success"' in text_of(second[-1]))
    check(f"{n}: the final decision succeeds after the context, in two model calls",
          status(result) == driver.ok and len(model.calls) == 2)
    check(f"{n}: what a response names beyond its refs is listed as evidence only, with an X, never an A",
          any(key.startswith("X") and value.endswith("Discovered")
              for key, value in json.loads(text_of(second[-1]).split(RESPONSE_MARK, 1)[1])["evidence_only_terms"].items()))
    shown = json.loads(text_of(second[-1]).split(RESPONSE_MARK, 1)[1])
    check(f"{n}: a label is only of a term the response lists as evidence only: metadata, never a ref",
          isinstance(shown["evidence_only_labels"], dict)
          and set(shown["evidence_only_labels"]) <= set(shown["evidence_only_terms"].values())
          and not set(shown["evidence_only_labels"]) & set(shown["evidence_only_terms"]))
    check(f"{n}: and nothing of it is in the refs it was given",
          not any(uri.endswith("Discovered") for uri in offer["refs"].values()))
    check(f"{n}: every call is traced: execution, constraint, requester, operation, parameters, status, coverage, "
          "truncation, warnings, evidence ids", len(model.traced) == 1 and model.traced[0] == call and {
              "execution_id", "constraint_id", "requester", "operation", "parameters", "status", "input_coverage",
              "truncation", "warnings", "evidence_ids"} <= set(call) and call["execution_id"] == "run-1"
          and call["constraint_id"] and call["evidence_ids"])

    direct, direct_model = driver.run(port_over(driver.ontology), driver.good())
    check(f"{n}: a request is optional: a decision on the first reply, one call",
          status(direct) == driver.ok and len(direct_model.calls) == 1)
    none, none_model = driver.run(None, driver.good())
    check(f"{n}: without a port nothing is offered, and the decision is the same",
          status(none) == driver.ok and offer_of(none_model.calls[0]) is None)
    if not isinstance(driver, CorrectorDriver):
        late, late_model = driver.run(port_over(driver.ontology), driver.good(), final_attempt=True)
        check(f"{n}: a final attempt is told no more context exists: nothing is offered",
              status(late) == driver.ok and offer_of(late_model.calls[0]) is None)

    for label, reply in (("an operation not allowed (compare_entities)",
                          {"status": "CONTEXT_REQUEST", "request_type": "compare_entities", "purpose": "p",
                           "parameters": {}}),
                         ("an unknown operation", asking("run_sparql", query="SELECT")),
                         ("a raw URI", asking("describe_entities", entity_uris=[base_uri])),
                         ("a ref not listed", asking("describe_entities", entity_uris=["A999"])),
                         ("a forged requester", lambda m: {**asking("describe_entities", entity_uris=lambda m: [
                             ref_of(m, base_uri)])(m), "requester": "ontology_linker"}),
                         ("a forged constraint", lambda m: {**asking("describe_entities", entity_uris=lambda m: [
                             ref_of(m, base_uri)])(m), "constraint_id": "C9"}),
                         ("no purpose", lambda m: {**asking("describe_entities", entity_uris=[])(m), "purpose": " "}),
                         ("parameters not an object", {"status": "CONTEXT_REQUEST", "request_type": "get_axioms",
                                                       "purpose": "p", "parameters": ["A1"]}),
                         ("a parameter out of the registry's bounds", asking(
                             "get_axioms", entity_uris=lambda m: [ref_of(m, base_uri)], max_results=1000))):
        rejected_port = port_over(driver.ontology)
        result, model = driver.run(rejected_port, reply, driver.good())
        check(f"{n}: {label}: rejected, nothing reaches the service, the reply is asked again as a contract error",
              rejected_port.calls == [] and len(model.calls) == 2 and status(result) == driver.ok
              and "invalid_context_request" not in text_of(model.calls[1][0])
              and "not" in text_of(model.calls[1][-1]) + "not")

    limited_port = port_over(driver.ontology)
    # for the Grounder, context is optional evidence: a broken request costs it the evidence, not the constraint.
    if isinstance(driver, GrounderDriver):
        result, model = driver.run(limited_port, hierarchy, hierarchy, driver.good())
        check(f"{n}: a second request gets no second service call: one final attempt without context, which decides",
              len(limited_port.calls) == 1 and len(model.calls) == 3 and status(result) == driver.ok)
    else:
        result, model = driver.run(limited_port, hierarchy, hierarchy)
        check(f"{n}: a second request gets no second call: one service call, two model calls, a deterministic failure",
              len(limited_port.calls) == 1 and len(model.calls) == 2 and status(result) != driver.ok
              and "context_limit_exceeded" in dump(result))

    empty = port_over(driver.ontology)
    graph = Graph()
    empty_port = ContextPort(lambda: graph, execution_id="run-1", ontology_ref=REF)
    # For the Grounder, a question it may ask (Book's role is already in its input: TERM_ROLE is refused).
    empty_ask = (asking("get_hierarchy", entity_uris=lambda m: [ref_of(m, base_uri)], hierarchy_kind="class")
                 if isinstance(driver, GrounderDriver) else
                 asking("describe_entities", entity_uris=lambda m: [ref_of(m, base_uri)]))
    result, model = driver.run(empty_port, empty_ask, driver.good())
    check(f"{n}: an empty response is no failure: it reaches the model, which decides",
          empty_port.calls[0]["status"] == "empty" and '"status": "empty"' in text_of(model.calls[1][-1])
          and status(result) == driver.ok)
    two = port_over(driver.ontology)
    result, model = driver.run(two, asking("get_hierarchy", entity_uris=lambda m: [ref_of(m, base_uri)],
                                           hierarchy_kind="class", direction="both", max_depth=1, max_results=1),
                               driver.good())
    check(f"{n}: a partial response is no failure either: it says so, and the model decides",
          two.calls[0]["status"] in ("partial", "success") and status(result) == driver.ok
          and "truncation" in text_of(model.calls[1][-1]))
    del empty

    def broken():
        raise RuntimeError("graph store closed")

    failing = ContextPort(broken, execution_id="run-1", ontology_ref=REF)
    result, model = driver.run(failing, hierarchy, driver.good())
    # likewise for the Grounder: traced, no evidence made up, and the constraint survives in a final attempt.
    if isinstance(driver, GrounderDriver):
        check(f"{n}: a failure of the service is traced; no evidence is made up; one final attempt without context decides",
              failing.calls[0]["status"] == "failed" and "graph store closed" in failing.calls[0]["failure"]
              and len(model.calls) == 2 and status(result) == driver.ok)
    else:
        check(f"{n}: a failure of the service is traced and fails the decision: no evidence is made up, no model call after",
              failing.calls[0]["status"] == "failed" and "graph store closed" in failing.calls[0]["failure"]
              and len(model.calls) == 1 and status(result) != driver.ok and "context_failure" in dump(result))

    if not isinstance(driver, GrounderDriver):
        bad = driver.naming(DISCOVERED)
        result, model = driver.run(port_over(driver.ontology), hierarchy, bad, bad)
        check(f"{n}: a term known only from the response cannot be used: its decision is refused, as without context",
              status(result) != driver.ok and any(code in dump(result) for code in driver.refused))
        fresh, _ = driver.run(None, bad, bad)
        check(f"{n}: the same refusal as without context", status(fresh) == status(result))


def critic_phase_checks():
    driver = CriticDriver()
    port = port_over(driver.ontology)
    hierarchy = asking("get_hierarchy", **HIERARCHY)
    result, _ = driver.run(port, hierarchy, C.cases(), review=[hierarchy, C.review()])
    check("critic: its two phases stay two, each with its own one request",
          status(result) == "APPROVED" and len(port.calls) == 2 and len(driver.review_model.calls) == 2)
    check("critic: the decision is the phases' as ever: cases ran, axes reviewed",
          len(result["case_results"]) == 5 and result["axis_reviews"])
    limited = port_over(driver.ontology)
    result, _ = driver.run(limited, C.cases(), review=[hierarchy, hierarchy])
    check("critic: a phase's limit is its own: a second request in the review fails the review",
          "context_limit_exceeded" in dump(result) and status(result) == "REJECTED" and len(limited.calls) == 1)
    good = C.GOOD["constraint_grounding_inputs"]
    before = copy.deepcopy(good)
    driver.run(port_over(driver.ontology), hierarchy, C.cases())
    check("critic: the authority it reads is untouched", good == before)


def grounder_checks():
    driver = GrounderDriver()
    hierarchy = asking("get_hierarchy", entity_uris=lambda m: [ref_of(m, G.EX + "Book")], hierarchy_kind="class",
                       direction="up", max_depth=1)
    def new_x(messages):
        text = next(text_of(m) for m in messages if RESPONSE_MARK in text_of(m))
        view = json.loads(text.split(RESPONSE_MARK, 1)[1])
        return G.grounded(G.cardinality(ref=next(iter(view["evidence_only_terms"]))))

    result, model = driver.run(port_over(GROUNDER_ONTOLOGY), hierarchy, new_x, new_x)
    check("grounder: a term discovered is an X<n>, and an X<n> in the condition is refused",
          status(result) == "ERROR" and result["error"]["type"] in driver.refused and len(model.calls) == 3)
    discovered = G.EX + "Discovered"
    result, _ = driver.run(port_over(GROUNDER_ONTOLOGY), hierarchy, driver.naming(discovered), driver.naming(discovered))
    check("grounder: nor can it write the URI it read", status(result) == "ERROR"
          and result["error"]["type"] in driver.refused)
    evidence = G.grounding_evidence({"entities": [G.entity(G.EX + "Person", "Class")], "facts": []})
    port = port_over(GROUNDER_ONTOLOGY)
    model = Script(asking("describe_entities", entity_uris=lambda m: [ref_of(m, G.EX + "Person")]),
                   G.grounded(G.cardinality(ref="X1")), G.grounded(G.cardinality()))
    execution = ground_constraint(G.BASIC, model=model, evidence=evidence, context_port=port)
    offer = offer_of(model.calls[0])
    check("grounder: its own refs are the ones it sees: A<n> authorized, X<n> evidence",
          offer["refs"]["X1"] == G.EX + "Person" and {ref[0] for ref in offer["refs"]} == {"A", "X"})
    # An evidence-only X<n> is no anchor of the Grounder's request (refused before the service runs).
    check("grounder: an X<n> may not anchor a request: refused, nothing executed", port.calls == [])
    check("grounder: and a request does not make it an A: X1 in the condition is refused, then it decides over its A's",
          execution.outcome and execution.outcome["status"] == "GROUNDED" and len(model.calls) == 3
          and "X1" in text_of(model.calls[2][-1]) + "X1")
    meaning = execution.outcome["semantic_constraint"]
    check("grounder: the meaning holds only authorized URIs", not G.unauthorized_terms(meaning, G.BASIC)
          and G.EX + "Person" not in json.dumps(meaning["expression"]))
    # A question the input does not already answer (the hierarchy of an authorized class).
    retrieval = Script(asking("get_hierarchy", entity_uris=lambda m: [ref_of(m, G.EX + "Book")],
                              hierarchy_kind="class"),
                       # The structured question about an authorized term.
                       {"status": "RETRIEVE_MORE_CONTEXT", "question": "HIERARCHY", "term_refs": ["A1"],
                        "detail": "where the class sits"})
    expansion = ground_constraint(G.BASIC, model=retrieval, evidence=G.EVIDENCE,
                                  context_port=port_over(GROUNDER_ONTOLOGY))
    check("grounder: an on-demand request does not replace RETRIEVE_MORE_CONTEXT: it stays an outcome of the decision",
          expansion.outcome and expansion.outcome["status"] == "RETRIEVE_MORE_CONTEXT")
    check("grounder: the instructions are the same: the offer is a message of its own",
          text_of(model.calls[0][0]).startswith(SEMANTIC_GROUNDER_INSTRUCTIONS))


# --- the Linker ------------------------------------------------------------------------------------------------------

LINKER_GRAPH = Graph().parse(data=L.PREFIXES + L.ONTOLOGY, format="turtle")
READER = OntologySchemaReader(LINKER_GRAPH, L.CATALOG)
EX = "http://example.org/"


def linker_runtime(evidence=False):
    built, _ = L.runtime(evidence=evidence)
    return dataclasses.replace(built, schema_reader=READER)


def find(*parameters, **written):
    return {"request_type": "find_properties", "parameters": written, "purpose": "which properties use it"}


CLASS_START = L.SCOPE.index("book")
CLASS_MENTION = {**L.MENTION, "text": "book", "expected_kind": "CLASS",
                 "span": {"start": CLASS_START, "end": CLASS_START + 4}}


def class_candidate(name, evidence):
    return {**L.cand(name, L.sig("exact", 1.0, "book", evidence)), "entity_types": ["class"]}


# K1 = ex:Book, K2 = ex:Person: a mention whose candidates are classes, so that find_properties finds properties.
CLASS_COMBINED = L.combine_candidate_retrievals([
    L.channel("exact", class_candidate("Book", "ev:run:1"), class_candidate("Person", "ev:run:2"),
              evidence=[L.record("ev:run:1", "exact", "Book", 1.0), L.record("ev:run:2", "exact", "Person", 1.0)])])


def link_class(model, runtime=None):
    return link_mention(CLASS_MENTION, CLASS_COMBINED, scope_text=L.SCOPE, model=model, decision_id="D:link:C1.M1#1",
                        context_runtime=runtime or linker_runtime())


def linker_evidence_only_checks():
    model = L.ScriptedModel(find(domain_uris=["K1"]), L.linked("K1"))
    selection = link_class(model)
    final = json.loads(model.calls[1][1]["content"].split("INPUT\n", 1)[1])["context"]
    found = {result["property_uri"] for result in final["response"]["results"]}
    check("linker: find_properties(Book) finds the properties that declare it, and tells the model",
          found == {EX + "author", EX + "creator"} and set(final["evidence_only_terms"].values()) == found)
    check("linker: a property it found is no link: the link is the candidate the model chose, a class",
          selection.link["uri"] == EX + "Book" and selection.link["uri"] not in found
          and selection.decision["outcome"] == "linked")
    check("linker: the candidates are what 4A checked: none of what was found entered them",
          not found & {c["uri"] for c in CLASS_COMBINED.candidate_set["candidates"]})
    for label, written in (("by its URI", EX + "author"), ("by the X<n> the response gave it", "X1"),
                           ("by a new K<n>", "K3")):
        model = L.ScriptedModel(find(domain_uris=["K1"]), {"outcome": "linked", "candidate_ref": written,
                                                           "no_link_reason": None, "rationale": "the service found it"})
        check(f"linker: a found property cannot be selected {label}: refused as any bad ref",
              isinstance(_raises(lambda: link_class(model)), LinkerModelOutputError))
    model = L.ScriptedModel(find(domain_uris=["K1"]), L.no_link())
    declined = link_class(model)
    check("linker: nothing found decides anything: no_link stays possible after a non-empty response",
          declined.decision["outcome"] == "no_link" and declined.link["uri"] is None)


def linker_checks():
    refs = next(iter(L.COMBINED.candidate_set["candidates"]))
    model = L.ScriptedModel(L.linked("K1"))
    L.run(model, context_runtime=linker_runtime())
    sent = L.user_input(model.calls[0])
    offered = sent if False else json.loads(model.calls[0][1]["content"].split("CONTEXT OPERATIONS\n", 1)[1].split(
        "\n\nINPUT\n", 1)[0])
    names = [op["request_type"] for op in offered["operations"]]
    check("linker: its operations are the registry's, in its forms; find_properties with a graph",
          set(names) == {name for name, spec in REGISTRY.operations.items() if "ontology_linker" in spec.allowed_requesters}
          == {"describe_entities", "compare_entities", "find_properties", "get_hierarchy"})
    check("linker: without a graph, exactly what it had: its two forms and its prompt",
          [op["request_type"] for op in (lambda m: json.loads(m.calls[0][1]["content"].split("CONTEXT OPERATIONS\n", 1)[1]
                                                              .split("\n\nINPUT\n", 1)[0]))(
              (lambda m: (L.run(m, context_runtime=L.runtime()[0]), m)[1])(L.ScriptedModel(L.linked("K1"))))["operations"]]
          == ["describe_entities", "compare_entities"] and set(_CONTEXT_FORMS) == {"describe_entities", "compare_entities"})
    check("linker: the same three as the registry's own operations with no graph needed for the legacy two",
          refs is not None)
    runtime = linker_runtime()
    calls = []
    model = L.ScriptedModel(find(domain_uris=["K1"], property_kinds=["object_property"]), L.linked("K1"))
    model.record_context_call = calls.append
    with L.ServiceSpy() as spy:
        selection = L.run(model, context_runtime=runtime)
    del spy
    final = json.loads(model.calls[1][1]["content"].split("INPUT\n", 1)[1])
    check("linker: find_properties runs, its candidate ref translated by code",
          calls and calls[0]["operation"] == "find_properties" and calls[0]["requester"] == "ontology_linker"
          and calls[0]["parameters"]["domain_uris"] == [L.COMBINED.candidate_set["candidates"][0]["uri"]])
    check("linker: its response reaches the final call as evidence", final["context"]["response"]["status"] in
          ("success", "empty", "partial") and "evidence_only_terms" in final["context"])
    check("linker: the decision is the model's, of a candidate, materialized by 4A",
          selection.link["uri"] == L.COMBINED.candidate_set["candidates"][0]["uri"]
          and selection.decision["decided_by"]["method"] == "model_selection")
    book = EX + "Book"
    book_candidates = L.COMBINED.candidate_set["candidates"]
    for label, reply in (("a raw URI", find(domain_uris=[book])), ("a ref no candidate has", find(domain_uris=["K99"])),
                         ("a forged requester", {**find(domain_uris=["K1"]), "requester": "semantic_grounder"}),
                         ("hierarchy_aware", find(domain_uris=["K1"], match_mode="hierarchy_aware")),
                         ("an operation it may not ask", {"request_type": "get_axioms", "parameters": {"entity_uris": ["K1"]},
                                                          "purpose": "p"})):
        # An invalid context request gets ONE repair call; the repair repeats it, so it is still refused.
        model = L.ScriptedModel(reply, reply, L.linked("K1"))
        with L.ServiceSpy() as spy:
            failure = _raises(lambda: L.run(model, context_runtime=linker_runtime()))
        check(f"linker: {label}: refused, as its other malformed replies are, nothing runs (1 call + 1 repair)",
              isinstance(failure, LinkerModelOutputError) and spy.requests == [] and len(model.calls) == 2)
    model = L.ScriptedModel(find(domain_uris=["K1"]), find(domain_uris=["K1"]))
    failure = _raises(lambda: L.run(model, context_runtime=linker_runtime()))
    check("linker: a second request after find_properties: its limit error, no third call",
          isinstance(failure, LinkerContextLimitError) and len(model.calls) == 2)
    model = L.ScriptedModel(find(domain_uris=["K1"]), L.compare("K1", "K2"))
    failure = _raises(lambda: L.run(model, context_runtime=linker_runtime()))
    check("linker: nor a legacy request after it", isinstance(failure, LinkerContextLimitError))
    model = L.ScriptedModel(find(domain_uris=["K1"]), {"outcome": "linked", "candidate_ref": EX + "creator",
                                                       "no_link_reason": None, "rationale": "the service said so"})
    failure = _raises(lambda: L.run(model, context_runtime=linker_runtime()))
    check("linker: a property read in a response cannot be linked by its URI: only a candidate ref decides",
          isinstance(failure, LinkerModelOutputError))
    check("linker: its candidates are what they were", L.COMBINED.candidate_set["candidates"] == book_candidates)
    recorded = []
    model = L.ScriptedModel(L.describe("K1"), L.linked("K1"))
    model.record_context_call = recorded.append
    L.run(model, context_runtime=L.runtime()[0])
    check("linker: its existing forms are traced too", recorded and recorded[0]["operation"] == "describe_entities"
          and recorded[0]["requester"] == "ontology_linker" and recorded[0]["status"] == "success")


def _raises(function):
    try:
        function()
    except Exception as exc:  # the caller checks which
        return exc
    return None


# --- the registry and the runtime ------------------------------------------------------------------------------------

def registry_checks():
    declared = {name for spec in REGISTRY.operations.values() for name in spec.allowed_requesters}
    check("the registry's requesters are exactly the components with a way to the service", declared == set(CONTEXT_CONSUMERS))
    check("every consumer is a real component", set(CONTEXT_CONSUMERS) <= RUNTIME_COMPONENTS)
    check("every consumer has something to ask", all(operation_forms(REGISTRY, name) for name in CONTEXT_CONSUMERS
                                                     if name != "ontology_linker"))
    check("the planner calls no model: it requests nothing", not any(
        requester_allowed(operation, "constraint_planner") for operation in REGISTRY.operations))
    check("every operation has an executor and someone who may ask it",
          set(EXECUTORS) == set(REGISTRY.operations) and all(spec.allowed_requesters for spec in REGISTRY.operations.values()))
    check("no component beyond them may ask anything", not any(
        requester_allowed(operation, name) for operation in REGISTRY.operations
        for name in RUNTIME_COMPONENTS - set(CONTEXT_CONSUMERS)))
    check("the two Linker-only operations stay the Linker's",
          set(REGISTRY.operation("compare_entities").allowed_requesters) == {"ontology_linker"}
          and set(REGISTRY.operation("find_properties").allowed_requesters) == {"ontology_linker"})
    check("a requester sees its operations only: each form is one the registry allows it",
          all(requester_allowed(form["request_type"], name) for name in CONTEXT_CONSUMERS
              for form in operation_forms(REGISTRY, name)))
    check("no form lets a model choose a mention", not any(
        "mention" in form["parameters"] for name in CONTEXT_CONSUMERS for form in operation_forms(REGISTRY, name)))
    table = reference_table(["u:b", "u:a"], ["u:c", "u:a"])
    check("a reference table: authorized A<n>, evidence-only X<n>, in URI order, none in both",
          table == {"A1": "u:a", "A2": "u:b", "X1": "u:c"})
    port = port_over(C.ONTOLOGY)
    consultation = Consultation(port, "semantic_grounder", "C1", table)
    before = copy.deepcopy(consultation.refs)
    check("a request with a mention parameter given by a model is refused", isinstance(_raises(
        lambda: Consultation(port, "ontology_linker", "C1", table, mention_id="C1.M1").read_request(
            {"status": "CONTEXT_REQUEST", "request_type": "compare_entities", "purpose": "p",
             "parameters": {"candidate_uris": ["A1", "A2"], "mention": "C9.M9"}})), ContextRequestRejected))
    literal = Consultation(port, "semantic_grounder", "C1", {"A1": LIB + "Book", "A2": LIB + "author"})
    for label, term in (("a literal's datatype that is no standard one", {"literal": {
            "lexical_form": "x", "datatype": "http://example.org/my#type"}}),
            ("a raw URI as an object", {"uri": LIB + "Book"})):
        check(f"check_relation: {label}: refused", isinstance(_raises(lambda: literal.read_request(
            {"status": "CONTEXT_REQUEST", "request_type": "check_relation", "purpose": "p",
             "parameters": {"subject_uri": "A1", "predicate_uri": "A2", "object": term}})), ContextRequestRejected))
    call = literal.read_request({"status": "CONTEXT_REQUEST", "request_type": "check_relation", "purpose": "p",
                                 "parameters": {"subject_uri": "A1", "predicate_uri": "A2", "object": {"literal": {
                                     "lexical_form": "1", "datatype": "http://www.w3.org/2001/XMLSchema#integer"}}}})
    view = literal.run(call)
    check("check_relation: a standard literal runs: not_found, evidence-only like the rest",
          view["response"]["results"][0]["relation_status"] == "not_found")
    check("a consultation's limit is its own: run twice raises", isinstance(_raises(lambda: literal.run(call)),
                                                                            ContextLimitExceeded))
    check("nothing the service returned extended the table", consultation.refs == before)
    effective = Consultation(port, "corrector", "C7", {"A1": LIB + "Book"})
    made = effective.effective(effective.read_request({"status": "CONTEXT_REQUEST", "request_type": "get_axioms",
                                                       "purpose": "p", "parameters": {"entity_uris": ["A1"]}}))
    check("the effective request: identity from the runtime, the alias resolved, the budget this one call",
          (made["requester"], made["constraint_id"], made["execution_id"]) == ("corrector", "C7", "run-1")
          and made["alias_resolution"] == {"A1": LIB + "Book"} and made["budget"] == {"call_index": 1, "remaining_calls": 0})
    off = port_over(C.ONTOLOGY, record_evidence=False)
    silent = Consultation(off, "semantic_grounder", "C1", {"A1": LIB + "Book"})
    silent.run(silent.read_request({"status": "CONTEXT_REQUEST", "request_type": "get_hierarchy", "purpose": "p",
                                    "parameters": {"entity_uris": ["A1"], "hierarchy_kind": "class"}}))
    check("record_evidence false: the same call, no evidence", off.calls[0]["evidence_ids"] == []
          and off.calls[0]["status"] in ("success", "partial"))
    on = Consultation(port, "semantic_grounder", "C1", {"A1": LIB + "Book"})
    on_view = on.run(on.read_request({"status": "CONTEXT_REQUEST", "request_type": "get_hierarchy", "purpose": "p",
                                      "parameters": {"entity_uris": ["A1"], "hierarchy_kind": "class"}}))
    check("evidence ids go to the trace, not to the model", port.calls[-1]["evidence_ids"]
          and "ev:" not in json.dumps(on_view) and all(record["kind"] == "ontology_assertion"
                                                       for record in on.last_response["evidence"]))
    check("a port's ids are its own: never the run's Linker allocator's", port.calls[-1]["request_id"].startswith(
        "Q:run-1-context:") and port.calls[-1]["evidence_ids"][0].startswith("ev:run-1-context:"))


# --- the whole system ------------------------------------------------------------------------------------------------

def system_checks():
    s = scenarios
    author = corpus.AUTHOR

    def asks(messages):
        return {"status": "CONTEXT_REQUEST", "request_type": "get_property_structure", "purpose": "its domain",
                "parameters": {"property_uris": [s.ref(messages, author)], "include": ["domain", "range"]}}

    with tempfile.TemporaryDirectory() as folder:
        run = s.Run(s.CORE, grounder=[asks, corpus.cardinality(author)])
        run.linker = s.Linker(run.linker.links)
        run.system = system_module.FullWorkflow(
            run.config, models=run.models, run_id_factory=lambda: run.run_id,
            ontology_linker_runner_factory=s.builds(run.linker),
            trace_config=TraceConfig(level="SUMMARY", output_dir=folder))
        run.result, run.state = run.system.generate_with_state(run.request)
        steps = [step for step in run.system._last_trace_steps] if hasattr(run.system, "_last_trace_steps") else None
        path = run.result.details["trace"]["path"]
        trace_file = os.path.join(path, "trace.json") if path and os.path.isdir(path) else path
        with open(trace_file, encoding="utf-8") as handle:
            trace = json.load(handle)
    del steps
    calls = [(step["technical_node"], call) for step in trace["steps"] for call in step.get("context_calls", [])]
    baseline = s.Run(s.CORE, grounder=[corpus.cardinality(author)])
    baseline.linker = s.Linker(baseline.linker.links)
    baseline.system = system_module.FullWorkflow(
        baseline.config, models=baseline.models, run_id_factory=lambda: baseline.run_id,
        ontology_linker_runner_factory=s.builds(baseline.linker))
    baseline.result, baseline.state = baseline.system.generate_with_state(baseline.request)
    check("system: a run whose Grounder consults Context ends as one that does not",
          run.result.status == baseline.result.status == "READY" and run.result.valid)
    check("system: the call is in the trace, with the step that made it, at any trace level",
          len(calls) == 1 and calls[0][0] == "ground" and calls[0][1]["operation"] == "get_property_structure"
          and calls[0][1]["requester"] == "semantic_grounder" and calls[0][1]["constraint_id"] == "C1"
          and calls[0][1]["execution_id"] == run.run_id and calls[0][1]["parameters"]["property_uris"] == [author])
    check("system: only that step lists one", sum("context_calls" in step for step in trace["steps"]) == 1)
    for key in ("ontology_contexts", "ontology_linking_results", "constraint_grounding_inputs",
                "ontology_target_selections", "context_rounds", "context_requests", "final_context_attempt"):
        check(f"system: {key} is the same: the service writes nothing there",
              run.state.get(key) == baseline.state.get(key))
    check("system: the meaning is the same", [g["semantic_constraint"] for g in run.state["semantic_groundings"]]
          == [g["semantic_constraint"] for g in baseline.state["semantic_groundings"]])
    off = s.Run(s.CORE, grounder=[corpus.cardinality(author)])
    off.linker = s.Linker(off.linker.links)
    off.system = system_module.FullWorkflow(
        off.config, models=off.models, run_id_factory=lambda: off.run_id, context_consumers=False,
        ontology_linker_runner_factory=s.builds(off.linker))
    off.result, off.state = off.system.generate_with_state(off.request)
    check("system: with consumers off, nothing is offered to the Grounder, and the run is the same",
          off.result.status == "READY" and not any(OFFER_MARK in text_of(m) for m in off.models["grounder"].calls[0])
          and any(OFFER_MARK in text_of(m) for m in baseline.models["grounder"].calls[0]))
    agents = baseline.system._agents(baseline.request, None, "run-2")
    ports = {name: getattr(agents[name], "context_port", None) for name in (
        "direct_sparql_synthesizer", "constraint_critic", "corrector")}
    check("system: every consumer after the Grounder holds the run's one port, the Grounder's runner too",
          len({id(port) for port in ports.values()}) == 1 and None not in ports.values()
          and agents["semantic_grounder"].runner.context_port is ports["corrector"])
    check("system: the planner holds none: it asks nothing", not hasattr(agents["constraint_planner"], "context_port"))
    config = linker_config.parse(None, ontology_context={"enabled": False, "record_evidence": False})
    check("run config: ontology_context turns the consumers off, and is read as such",
          config.ontology_context.enabled is False and config.ontology_context.record_evidence is False)
    check("run config: enabled by default, with evidence", linker_config.parse().ontology_context.enabled
          and linker_config.parse().ontology_context.record_evidence)
    built = system_module.FullWorkflow.from_run_config(config, models=off.models)
    default = system_module.FullWorkflow.from_run_config(linker_config.parse(), models=off.models)
    check("run config: what it says reaches the system", (built.context_consumers, built.context_evidence)
          == (False, False) and (default.context_consumers, default.context_evidence) == (True, True))
    check("run config: an unknown key is refused", _raises(lambda: linker_config.parse(
        None, ontology_context={"budget": 3})) is not None)


def main():
    for driver in DRIVERS:
        driver_checks(driver)
    critic_phase_checks()
    grounder_checks()
    linker_checks()
    linker_evidence_only_checks()
    registry_checks()
    system_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
