"""the Linker's way to a hierarchy, the labels of what a response names, and text that says what is true.

What these checks hold: the evidence is safely available and cannot leave the candidate and authorization boundary. No
check here says linking got better: scripted models prove no such thing, which is experimental evaluation's to measure.

Real catalog, reader, registry, service and Linker; scripted models only. No provider.

    python tests/unit/understanding/test_ontology_context_structural_hardening.py
"""

import copy
import dataclasses
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from rdflib import Graph  # noqa: E402

import text2shacl.understanding.context.consultation as consultation_module  # noqa: E402
import tests.unit.understanding.test_ontology_linker_context as L  # noqa: E402

from text2shacl.runtime.execution_budget import (  # noqa: E402
    BudgetedModel,
    BudgetLedger,
    BudgetLimits,
    BudgetMeter,
    ResourceLimits,
)
from text2shacl.ontology.catalog import build_ontology_catalog  # noqa: E402
from text2shacl.understanding.context.consultation import (  # noqa: E402
    MAX_CONTEXT_REQUESTS,
    Consultation,
    ContextLimitExceeded,
    ContextPort,
    ContextRequestRejected,
    operation_forms,
    reference_table,
)
from text2shacl.understanding.context.registry import (  # noqa: E402
    OPERATION_NAMES,
    OperationRequestError,
    default_operation_registry,
    requester_allowed,
    validate_operation_request,
)
from text2shacl.understanding.context.service import SCOPE_NOTES  # noqa: E402
from text2shacl.understanding.linking.agent import (  # noqa: E402
    LINKER_CONTEXT_PROMPT_VERSION,
    LINKER_FINAL_INSTRUCTIONS,
    LINKER_HIERARCHY_INSTRUCTIONS,
    LinkerContextLimitError,
    LinkerModelOutputError,
    build_linker_request,
    link_mention,
)
from text2shacl.ontology.schema_reader import OntologySchemaReader  # noqa: E402

CHECKS = []
EX = "http://example.org/"
OBO = "http://purl.obolibrary.org/obo/"
SCOPE = "Every agent must have a licence number."
MENTION = {**L.MENTION, "text": "agent", "expected_kind": "CLASS",
           "span": {"start": SCOPE.index("agent"), "end": SCOPE.index("agent") + 5}}
MENTIONS = {MENTION["mention_id"]: MENTION}
ONTOLOGY = """
@prefix ex: <http://example.org/> . @prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix obo: <http://purl.obolibrary.org/obo/> . @prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> . @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:InsuranceAgent a owl:Class ; rdfs:label "agent" ; rdfs:subClassOf ex:Employee ,
    [ a owl:Restriction ; owl:onProperty ex:holdsLicence ; owl:someValuesFrom ex:Licence ] .
ex:SoftwareAgent a owl:Class ; rdfs:label "agent" ; rdfs:subClassOf ex:Process .
ex:Employee a owl:Class ; rdfs:label "employee" . ex:Process a owl:Class ; rdfs:label "process" .
ex:Licence a owl:Class ; rdfs:label "licence" . ex:holdsLicence a owl:ObjectProperty ; rdfs:label "holds licence" .

obo:CHEBI_46787 a owl:Class ; rdfs:label "solvent" ; rdfs:subClassOf obo:CHEBI_51086 .
obo:CHEBI_51086 a owl:Class ; rdfs:label "chemical role" ; rdfs:subClassOf obo:CHEBI_50906 , obo:CHEBI_99999 .
obo:CHEBI_50906 a owl:Class ; rdfs:label "role" , "zeta role"@en , "   " ; skos:prefLabel "preferred role" .
obo:CHEBI_99999 a owl:Class .
obo:hasPart a owl:ObjectProperty ; rdfs:range xsd:string .
"""
GRAPH = Graph().parse(data=ONTOLOGY, format="turtle")
CATALOG = build_ontology_catalog(GRAPH)
READER = OntologySchemaReader(GRAPH, CATALOG)
REGISTRY = default_operation_registry()
INSURANCE, SOFTWARE = EX + "InsuranceAgent", EX + "SoftwareAgent"
SOLVENT, ROLE = OBO + "CHEBI_46787", OBO + "CHEBI_51086"
PORT_REF = {"snapshot_id": "s", "filename": "t.ttl", "format": None}
BLANK_NODE_ID = re.compile(r"\bN[0-9a-f]{32}\b|_:")

COMBINED = L.combine_candidate_retrievals([L.channel(
    "exact",
    {**L.cand("InsuranceAgent", L.sig("exact", 1.0, "agent", "ev:run:1"), label="agent"), "entity_types": ["class"]},
    {**L.cand("SoftwareAgent", L.sig("exact", 1.0, "agent", "ev:run:2"), label="agent"), "entity_types": ["class"]},
    evidence=[L.record("ev:run:1", "exact", "InsuranceAgent", 1.0), L.record("ev:run:2", "exact", "SoftwareAgent", 1.0)])])


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def hierarchy(*refs, kind="class", **more):
    return {"request_type": "get_hierarchy", "parameters": {"entity_uris": list(refs), "hierarchy_kind": kind, **more},
            "purpose": "what are these candidates kinds of?"}


class ServiceCalls:
    """Counts the real service's executions through a Consultation; the service still runs."""

    def __enter__(self):
        self.original, self.requests = consultation_module.execute_context_request, []

        def counted(request, **options):
            self.requests.append(copy.deepcopy(request))
            return self.original(request, **options)

        consultation_module.execute_context_request = counted
        return self

    def __exit__(self, *exc):
        consultation_module.execute_context_request = self.original


def runtime():
    built, _ = L.runtime(mentions=MENTIONS)
    return dataclasses.replace(built, catalog=CATALOG, schema_reader=READER)


def link(model, context_runtime="default"):
    return link_mention(MENTION, COMBINED, scope_text=SCOPE, model=model, decision_id="D:link:C1.M1#1",
                        context_runtime=runtime() if context_runtime == "default" else context_runtime)


def offered(model_call):
    return json.loads(model_call[1]["content"].split("CONTEXT OPERATIONS\n", 1)[1].split("\n\nINPUT\n", 1)[0])


def final_input(model_call):
    return json.loads(model_call[1]["content"].split("INPUT\n", 1)[1])


def raises(call, kind=Exception):
    try:
        call()
    except kind as exc:
        return exc
    return None


def meter_of(run_context=None):
    limits = BudgetLimits(run=ResourceLimits(model_calls=None, context_calls=run_context),
                          constraint=ResourceLimits(model_calls=None, context_calls=None))
    return BudgetMeter(BudgetLedger(limits), execution_id="run-1")


def context_calls(meter):
    return meter.ledger.used("context_calls", "run"), meter.ledger.used("context_calls", "constraint", "C1")


# --- M1: who may ask, in which words ------------------------------------------------------------------------------

def linker_access_checks():
    check("the Linker may request get_hierarchy", requester_allowed("get_hierarchy", "ontology_linker", REGISTRY))
    check("and what it may request is exactly that more: four operations",
          {name for name in OPERATION_NAMES if requester_allowed(name, "ontology_linker", REGISTRY)}
          == {"describe_entities", "compare_entities", "find_properties", "get_hierarchy"})
    check("the planner and the selector still may request nothing",
          not any(requester_allowed(name, requester, REGISTRY) for name in OPERATION_NAMES
                  for requester in ("constraint_planner", "ontology_target_selector")))
    check("no other operation was opened to the Linker: get_axioms, get_neighborhood, find_connections, check_relation "
          "and get_property_structure stay refused",
          not any(requester_allowed(name, "ontology_linker", REGISTRY)
                  for name in ("get_axioms", "get_neighborhood", "find_connections", "check_relation",
                               "get_property_structure")))
    check("nine operations, still", len(OPERATION_NAMES) == 9 and set(OPERATION_NAMES) == set(REGISTRY.operations))

    model = L.ScriptedModel(hierarchy("K1", "K2"), L.linked("K1", "A kind of employee."))
    selection = link(model)
    operations = {operation["request_type"]: operation for operation in offered(model.calls[0])["operations"]}
    check("the real Linker offers it, its entity parameter taking refs",
          operations["get_hierarchy"]["parameters"]["entity_uris"]["takes"] == "refs")
    context = final_input(model.calls[1])["context"]
    objects = {(edge["subject"], edge["object"].get("uri")) for edge in context["response"]["results"]}
    check("the request by K<n> reaches the real service and tells the two candidates apart",
          {(INSURANCE, EX + "Employee"), (SOFTWARE, EX + "Process")} <= objects
          and context["response"]["status"] == "success")
    check("a candidate's restriction comes with it, as structure: no get_axioms was needed",
          any(edge["object"].get("expression_type") == "restriction"
              and edge["object"]["on_property"]["uri"] == EX + "holdsLicence" for edge in context["response"]["results"]))
    check("the model chose among its candidates, and the link is that candidate",
          selection.link["uri"] == INSURANCE and selection.decision["outcome"] == "linked")
    check("the semantics of get_hierarchy are its own: the Linker's request and the Grounder's answer alike",
          _results("ontology_linker") == _results("semantic_grounder"))


def _results(requester):
    port = ContextPort(reader=READER, execution_id="X1", ontology_ref=PORT_REF, registry=REGISTRY)
    table = reference_table([INSURANCE, SOFTWARE])
    consultation = Consultation(port, requester, "C1", table, mentions=MENTIONS)
    call = consultation.read_request({"status": "CONTEXT_REQUEST", **hierarchy("A1", "A2")})
    return consultation.run(call)["response"]["results"]


def safe_ref_checks():
    discovered = EX + "Employee"
    for label, refs in (("a raw URI of a candidate", [INSURANCE]), ("a raw URI of another term", [discovered]),
                        ("a blank node's identifier", ["_:b123"]), ("an X<n>", ["X1"]), ("an A<n>", ["A1"]),
                        ("a K<n> that is no candidate", ["K3"]), ("a discovered term by its qname", ["ex:Employee"])):
        # An invalid context request gets ONE repair call; the repair repeats it, so it is still refused.
        model = L.ScriptedModel(hierarchy(*refs), hierarchy(*refs), L.linked("K1"))
        with ServiceCalls() as service:
            failure = raises(lambda: link(model), LinkerModelOutputError)
        check(f"refused, before the service: {label}", failure is not None and service.requests == []
              and len(model.calls) == 2)
    with ServiceCalls() as service:
        link(L.ScriptedModel(hierarchy("K1"), L.linked("K1")))
    check("what reaches the service is the URI the code translated, under the runtime's requester",
          service.requests[0]["parameters"]["entity_uris"] == [INSURANCE]
          and service.requests[0]["requester"] == "ontology_linker"
          and service.requests[0]["alias_resolution"] == {"K1": INSURANCE})
    # An invalid context request gets ONE repair call; the repair repeats it, so it is still refused.
    forged = {**hierarchy("K1"), "requester": "semantic_grounder"}
    model = L.ScriptedModel(forged, forged, L.linked("K1"))
    check("a reply cannot forge its identity", raises(lambda: link(model), LinkerModelOutputError) is not None
          and len(model.calls) == 2)


def discovery_boundary_checks():
    request = build_linker_request(MENTION, COMBINED, scope_text=SCOPE)
    model = L.ScriptedModel(hierarchy("K1", "K2"), L.linked("K1"))
    link(model)
    before, after = json.loads(model.calls[0][1]["content"].split("INPUT\n", 1)[1]), final_input(model.calls[1])
    check("the candidates are the same before and after the answer: no K<n> was added",
          before["candidates"] == after["candidates"] and len(after["candidates"]) == 2)
    check("the Linker's refs are its candidates and nothing else", set(request.refs.values()) == {INSURANCE, SOFTWARE})
    terms = after["context"]["evidence_only_terms"]
    check("the superclass is evidence only, under an X<n> no decision reads",
          EX + "Employee" in terms.values() and all(ref.startswith("X") for ref in terms))
    for label, reply in (("a K<n> beyond the candidates", L.linked("K3", "The superclass.")),
                         ("the X<n> it was shown", L.linked(next(iter(terms)), "The superclass.")),
                         ("the superclass's URI", L.linked(EX + "Employee", "The superclass."))):
        model = L.ScriptedModel(hierarchy("K1", "K2"), reply)
        check(f"a decision naming {label} is refused", raises(lambda: link(model), LinkerModelOutputError) is not None)
    model = L.ScriptedModel(hierarchy("K1", "K2"), L.linked("K2"))
    selection = link(model)
    dumped = json.dumps({"decision": selection.decision, "link": selection.link})
    check("no decision or link names the term discovered", EX + "Employee" not in dumped and EX + "Process" not in dumped)
    check("a candidate stays selectable, whichever the model reads the evidence for", selection.link["uri"] == SOFTWARE)
    no_link = link(L.ScriptedModel(hierarchy("K1"), L.no_link()))
    check("and no_link stays possible after an answer", no_link.decision["outcome"] == "no_link" and no_link.link["uri"] is None)


# --- M1: one request, one charge, and no failure without it -------------------------------------------------------

def budget_checks():
    meter = meter_of()
    script = L.ScriptedModel(hierarchy("K1", "K2"), L.linked("K1"))
    with meter.constraint("C1"), ServiceCalls() as service:
        link(BudgetedModel(script, meter, "ontology_linker"))
    check("a real consultation: exactly 1 context call, and the service ran once",
          context_calls(meter) == (1, 1) and len(service.requests) == 1)
    meter = meter_of()
    script = L.ScriptedModel(L.linked("K1"))
    with meter.constraint("C1"), ServiceCalls() as service:
        link(BudgetedModel(script, meter, "ontology_linker"))
    check("offered and not asked: nothing charged, nothing run", context_calls(meter) == (0, 0) and service.requests == [])
    meter = meter_of()
    # An invalid context request gets ONE repair call; the repair repeats it, so it is still refused.
    script = L.ScriptedModel(hierarchy(INSURANCE), hierarchy(INSURANCE), L.linked("K1"))
    with meter.constraint("C1"), ServiceCalls() as service:
        failure = raises(lambda: link(BudgetedModel(script, meter, "ontology_linker")), LinkerModelOutputError)
    check("a refused ref: nothing charged, nothing run",
          failure is not None and context_calls(meter) == (0, 0) and service.requests == [])
    meter = meter_of()
    script = L.ScriptedModel(hierarchy("K1"), hierarchy("K2"))
    with meter.constraint("C1"), ServiceCalls() as service:
        failure = raises(lambda: link(BudgetedModel(script, meter, "ontology_linker")), LinkerContextLimitError)
    check("one request per decision: a second is the local limit; one service run, one charge",
          failure is not None and len(service.requests) == 1 and context_calls(meter) == (1, 1))
    check("and the limit itself did not move", MAX_CONTEXT_REQUESTS == 1)
    model = L.ScriptedModel(hierarchy("K1"), hierarchy("K2"))
    failure = raises(lambda: link(model), LinkerContextLimitError)
    check("a discovered term gives no second request: after an answer only a decision is read",
          failure is not None and len(model.calls) == 2)

    script = L.ScriptedModel(L.linked("K1"))
    selection = link(script, context_runtime=None)
    check("Context disabled: one call, nothing offered, the decision as ever",
          len(script.calls) == 1 and "CONTEXT OPERATIONS" not in json.dumps(script.calls[0])
          and selection.link["uri"] == INSURANCE)
    meter = meter_of(run_context=0)
    script = L.ScriptedModel(L.linked("K1"))
    with meter.constraint("C1"), ServiceCalls() as service:
        selection = link(BudgetedModel(script, meter, "ontology_linker"))
    check("context_calls 0: nothing offered, no failure, no no_link imposed, nothing charged",
          len(script.calls) == 1 and "get_hierarchy" not in json.dumps(script.calls[0]) and service.requests == []
          and selection.link["uri"] == INSURANCE and context_calls(meter) == (0, 0))

    meter = meter_of(run_context=1)

    class SpentMeanwhile:
        """The budget runs out between the offer and the request: another component spends the last call."""

        def __init__(self, script):
            self.script, self.first = script, True

        def invoke(self, messages):
            if self.first:
                self.first = False
                meter.ledger.consume("context_calls", component="test")
            return self.script.invoke(messages)

    script = L.ScriptedModel(hierarchy("K1", "K2"), L.linked("K1"))
    with meter.constraint("C1"), ServiceCalls() as service:
        selection = link(BudgetedModel(SpentMeanwhile(script), meter, "ontology_linker"))
    context = final_input(script.calls[1])["context"]
    check("exhausted at the request: the service does not run, the model is told unavailable and still decides",
          service.requests == [] and context["response"]["status"] == "unavailable"
          and selection.link["uri"] == INSURANCE and meter.ledger.used("context_calls", "run") == 1)
    check("and an unavailable answer states no term and no label",
          context["evidence_only_terms"] == {} and context["evidence_only_labels"] == {})


def prompt_checks():
    check("a new text is a new version", LINKER_CONTEXT_PROMPT_VERSION == "ontology-linker-prompt/10")  # /8
    model = L.ScriptedModel(L.linked("K1"))
    link(model)
    system = model.calls[0][0]["content"]
    check("offered, the prompt says what get_hierarchy is for: the structure of existing candidates",
          LINKER_HIERARCHY_INSTRUCTIONS in system and "get_hierarchy" in system and "structural" in system)
    for phrase in ("evidence only", "cannot be selected", "only among the candidate"):
        check(f"offered, the prompt says: {phrase!r}", phrase in LINKER_HIERARCHY_INSTRUCTIONS)
    check("and the final call says it again, the only one that decides",
          "evidence only" in LINKER_FINAL_INSTRUCTIONS and "cannot be selected" in LINKER_FINAL_INSTRUCTIONS)
    built, _ = L.runtime(mentions=MENTIONS)
    model = L.ScriptedModel(L.linked("K1"))
    link(model, context_runtime=dataclasses.replace(built, catalog=CATALOG))
    check("not offered (no graph): not mentioned", "get_hierarchy" not in model.calls[0][0]["content"])


# --- M2: labels ---------------------------------------------------------------------------------------------------

def view_of(table, reader=READER, requester="semantic_grounder", **parameters):
    port = ContextPort(reader=reader, execution_id="X1", ontology_ref=PORT_REF, registry=REGISTRY)
    consultation = Consultation(port, requester, "C1", table)
    call = consultation.read_request({"status": "CONTEXT_REQUEST", "request_type": parameters.pop("operation", "get_hierarchy"),
                                      "purpose": "audit", "parameters": parameters})
    return consultation, consultation.run(call)


def strings_in(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from strings_in(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings_in(item)
    elif isinstance(value, str):
        yield value


def opaque_iri_checks():
    table = reference_table([SOLVENT])
    _, view = view_of(table, entity_uris=["A1"], hierarchy_kind="class", max_depth=1)
    edge = view["response"]["results"][0]
    check("opaque IRIs: the relation is stated as written", (edge["subject"], edge["object"]["uri"]) == (SOLVENT, ROLE))
    check("and the term discovered reads by its ontology label", view["evidence_only_labels"] == {ROLE: "chemical role"})
    check("the term is still listed as evidence only", list(view["evidence_only_terms"].values()) == [ROLE])
    model_text = consultation_module.Consultation.view_text(view)
    check("what the model reads holds it", '"chemical role"' in model_text and "evidence_only_labels" in model_text)


def label_contract_checks():
    table = reference_table([SOLVENT])
    _, view = view_of(table, entity_uris=["A1"], hierarchy_kind="class", max_depth=3)
    named = set(strings_in(view["response"]["results"]))
    labels = view["evidence_only_labels"]
    check("keys(labels) are terms the response's own results name, always", set(labels) and set(labels) <= named)
    check("and are terms it lists as discovered: nothing more", set(labels) <= set(view["evidence_only_terms"].values()))
    check("the term the request already holds is not repeated", SOLVENT not in labels)
    check("a term with no label has no entry, and no invented one: no local name, no derived name",
          OBO + "CHEBI_99999" in view["evidence_only_terms"].values() and OBO + "CHEBI_99999" not in labels)
    check("one label per term: the first with text, in the catalog's fixed order, as candidates display it (a blank one "
          "is none; never a list)", labels[OBO + "CHEBI_50906"] == "role" and all(isinstance(v, str) for v in labels.values()))
    check("what the walk did not reach is not looked up: a limited walk labels only what it returned",
          view_of(table, entity_uris=["A1"], hierarchy_kind="class", max_depth=1, max_results=1)[1]["evidence_only_labels"]
          == {ROLE: "chemical role"})
    check("in URI order", list(labels) == sorted(labels))

    other = Graph()
    for triple in sorted(GRAPH, key=str, reverse=True):
        other.add(triple)
    reader = OntologySchemaReader(other, build_ontology_catalog(other))
    again = view_of(reference_table([SOLVENT]), reader=reader, entity_uris=["A1"], hierarchy_kind="class", max_depth=3)[1]
    check("the same labels in the same order, whatever the graph's insertion order",
          json.dumps(again["evidence_only_labels"]) == json.dumps(labels))

    restricted = view_of(reference_table([INSURANCE]), entity_uris=["A1"], hierarchy_kind="class")[1]
    check("no blank node's identifier: not as a key, not in a value, not anywhere in the view",
          not BLANK_NODE_ID.search(json.dumps(restricted)) and restricted["evidence_only_labels"][EX + "holdsLicence"]
          == "holds licence" and restricted["evidence_only_labels"][EX + "Licence"] == "licence")
    check("every key is a named catalog entry: an anonymous expression stays its structure",
          all(key in CATALOG for key in restricted["evidence_only_labels"]))

    ranged = view_of(reference_table([OBO + "hasPart"]), entity_uris=["A1"], operation="get_neighborhood")[1]
    check("structural vocabulary is not padded in: xsd:string, owl:ObjectProperty and the predicates have no entry",
          ranged["evidence_only_labels"] == {} and "XMLSchema#string" in json.dumps(ranged["response"]["results"]))
    check("the literal text of a label is no term of a later response: labels are no input to a listing",
          "chemical role" not in view["evidence_only_terms"].values())


def not_a_term_checks():
    graph = Graph().parse(data="""
@prefix ex: <http://example.org/> . @prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:A a owl:Class ; rdfs:subClassOf _:c .
_:c owl:complementOf _:c .
<local:$> a owl:Class ; rdfs:label "Unrelated class" .
<ex:Unrelated> a owl:Class ; rdfs:label "Another unrelated class" .
""", format="turtle")
    reader = OntologySchemaReader(graph, build_ontology_catalog(graph))
    _, view = view_of(reference_table([EX + "A"]), reader=reader, entity_uris=["A1"], hierarchy_kind="class")
    check("a local expression id is no term, whatever the catalog holds under that text: not listed, not labelled",
          "local:$" in json.dumps(view["response"]["results"]) and "local:$" not in view["evidence_only_labels"]
          and "local:$" not in view["evidence_only_terms"].values())
    other = Graph().parse(data="""
@prefix ex: <ex:> . @prefix owl: <http://www.w3.org/2002/07/owl#> . @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:A a owl:Class . <ex:A> rdfs:label "the same text" .
""", format="turtle")
    other_reader = OntologySchemaReader(other, build_ontology_catalog(other))
    catalog_view = view_of(reference_table([]) or {"X1": "ex:A"}, reader=other_reader, entity_uris=["X1"],
                           operation="describe_entities", fields=["qname"])[1]
    check("nor is a qname a term: describing an entity's qname names nothing new",
          catalog_view["evidence_only_terms"] == {} and catalog_view["evidence_only_labels"] == {})


def label_safety_checks():
    table = reference_table([SOLVENT])
    original = dict(table)
    consultation, view = view_of(table, entity_uris=["A1"], hierarchy_kind="class", max_depth=1)
    check("labels create no ref: the table is what it was", consultation.refs == original and table == original)
    check("nor an A<n>, a K<n> or an SV<n>: only X<n> are listed, as before",
          all(ref.startswith("X") for ref in view["evidence_only_terms"]))
    check("the second request of this decision is refused, whatever it names",
          raises(lambda: consultation.read_request({"status": "CONTEXT_REQUEST", **hierarchy("A1")}), ContextLimitExceeded))
    port = ContextPort(reader=READER, execution_id="X1", ontology_ref=PORT_REF, registry=REGISTRY)
    fresh = Consultation(port, "semantic_grounder", "C1", table)
    for label, ref in (("the discovered term's X<n>", next(iter(view["evidence_only_terms"]))), ("its URI", ROLE),
                       ("its label", "chemical role")):
        check(f"nor can another decision's table name {label}",
              raises(lambda r=ref: fresh.read_request({"status": "CONTEXT_REQUEST", **hierarchy(r)}), ContextRequestRejected))
    dumped = json.dumps(view)
    check("a label brings no link, configured term or authorization",
          not any(word in dumped for word in ("link_id", "EntityLink", "ConfiguredTerm", "authorized")))
    check("the model is told a label only describes", "only describes" in view["note"])

    meter = meter_of()
    port = ContextPort(reader=READER, execution_id="X1", ontology_ref=PORT_REF, registry=REGISTRY)
    with meter.constraint("C1"), ServiceCalls() as service:
        script = L.ScriptedModel(L.linked("K1"))
        counted = Consultation(port, "semantic_grounder", "C1", reference_table([SOLVENT]),
                               budget=BudgetedModel(script, meter, "semantic_grounder"))
        counted.run(counted.read_request({"status": "CONTEXT_REQUEST", **hierarchy("A1")}))
    check("labels are part of the same response: one service run, one context call, no second request",
          len(service.requests) == 1 and context_calls(meter) == (1, 1) and len(port.calls) == 1)

    model = L.ScriptedModel({"request_type": "describe_entities", "candidate_refs": ["K1"],
                             "fields": ["labels", "domain_declarations"], "purpose": "x"}, L.linked("K1"))
    link(model)
    check("the Linker's own forms have the map too, and do not repeat their candidates",
          final_input(model.calls[1])["context"]["evidence_only_labels"] == {})


# --- M3 and M4: what is said --------------------------------------------------------------------------------------

def wording_checks():
    described = REGISTRY.operation("check_relation").description
    form = next(f for f in operation_forms(REGISTRY, "semantic_grounder") if f["request_type"] == "check_relation")
    check("check_relation's offer is what the registry says", form["description"] == described)
    for phrase in ("asserted RDF triple", "No inference", "entailment"):
        check(f"check_relation says before it is invoked: {phrase!r}", phrase in described)
    check("check_relation no longer says a relation holds", " holds" not in described)
    check("check_relation promises no exactness it does not keep: rdflib normalizes a literal, a list's encoding is not "
          "stated", "exactly as given" not in described and "not found" in described and "never false" in described)
    check("nor offers a scope that does not exist", form["parameters"]["evidence_scope"]["values"] == ["asserted"])
    for operation, phrases in (
            ("get_hierarchy", ("No inference", "no closure", "explicit", "operands", "not walked")),
            ("get_neighborhood", ("returned as structure", "no way through", "member", "No inference")),
            ("find_connections", ("simple", "structural term", "anonymous node", "RDF list", "no warning", "self-loop"))):
        for phrase in phrases:
            check(f"{operation}'s scope note says: {phrase!r}", phrase.lower() in SCOPE_NOTES[operation].lower())
    check("get_hierarchy's offer states the boundary before it is invoked too",
          "No inference" in REGISTRY.operation("get_hierarchy").description)


def hierarchy_position_checks():
    spec = REGISTRY.operation("compare_entities").parameters["comparison_aspects"]
    check("hierarchy_position is retired: no allowed value, no default, no available value",
          "hierarchy_position" not in spec.allowed_values and "hierarchy_position" not in spec.default
          and "hierarchy_position" not in spec.available_values)
    refused = raises(lambda: validate_operation_request("compare_entities", {
        "candidate_uris": [INSURANCE, SOFTWARE], "mention": "C1.M1", "comparison_aspects": ["hierarchy_position"]},
        REGISTRY), OperationRequestError)
    check("a request with it is what it always was: refused, nothing run", refused is not None)
    check("the Link Revision aspect stays designed and unavailable, not this block's",
          "compatibility_with_linked_entities" in spec.allowed_values
          and "compatibility_with_linked_entities" not in spec.available_values)


def main():
    linker_access_checks()
    safe_ref_checks()
    discovery_boundary_checks()
    budget_checks()
    prompt_checks()
    opaque_iri_checks()
    label_contract_checks()
    not_a_term_checks()
    label_safety_checks()
    wording_checks()
    hierarchy_position_checks()
    failed = CHECKS.count(False)
    print(f"\n{len(CHECKS)} checks, {'FAILED' if failed else 'all passed'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
