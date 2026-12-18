"""Profile-driven incremental context expansion — no model, no network.

Initial contexts come from the real OntologyContextAgent (over contract-valid linking results and the real
``select_target``); expansion requests
use the packaged registry, or a copy of it with test profiles for directions,
depths, budgets and unsupported edges (the YAML files are never modified).

    python tests/unit/understanding/test_context_expansion.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import ast
import copy
import json
import os
import sys
from dataclasses import replace
from types import MappingProxyType

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(str(TEST_ROOT), "src")

from langchain_core.messages import AIMessage  # noqa: E402
from rdflib import BNode, Literal, URIRef  # noqa: E402

import text2shacl.understanding.context.expansion as context_expansion  # noqa: E402
from text2shacl.shacl.constraint_registry import default_constraint_registry  # noqa: E402
from text2shacl.understanding.context.node import OntologyContextAgent  # noqa: E402
from text2shacl.understanding.context.expansion import (  # noqa: E402
    CONTEXT_MAX_TOTAL_FACTS,
    EDGE_PRIORITY_RANK,
    compile_retrieval_plan,
    expand_context,
    retrieval_request_fingerprint,
)
from text2shacl.ontology import parse_ontology_graph  # noqa: E402
from text2shacl.generation.validation.authority import (  # noqa: E402
    grounding_authority,
)
from text2shacl.understanding.grounding.grounding_input import build_constraint_grounding_input  # noqa: E402
from text2shacl.understanding.grounding.grounder import ground_constraint, grounding_evidence  # noqa: E402
from text2shacl.understanding.target_selection.result import constraint_target_selection  # noqa: E402
from text2shacl.understanding.target_selection.selector import select_target  # noqa: E402
from tests.support.target_selection import Model, linking, pick, term  # noqa: E402

CHECKS = []
EX = "http://example.org/lib#"
OWL = "http://www.w3.org/2002/07/owl#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
XSD = "http://www.w3.org/2001/XMLSchema#"
REGISTRY = default_constraint_registry()

ONTOLOGY = """@prefix ex: <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:Work a owl:Class .
ex:Book a owl:Class ; rdfs:label "Book"@en ; rdfs:subClassOf ex:Work ;
    owl:disjointWith ex:Person ;
    rdfs:subClassOf [ a owl:Restriction ; owl:onProperty ex:status ; owl:hasValue "published" ] ,
                    [ a owl:Restriction ; owl:onProperty ex:format ; owl:hasValue ex:Hardcover ] ,
                    [ a owl:Class ; owl:complementOf ex:Person ] .
ex:Person a owl:Class .
ex:Novel a owl:Class ; rdfs:subClassOf ex:Book .
ex:Status a owl:Class ; owl:oneOf ( ex:Draft ex:Published ) .
ex:Format a owl:Class ; owl:equivalentClass [ a owl:Class ; owl:oneOf ( ex:Hardcover ex:Paperback ) ] .
ex:Draft a owl:NamedIndividual , ex:Status .
ex:Published a owl:NamedIndividual , ex:Status .
ex:Hardcover a owl:NamedIndividual , ex:Format .
ex:Paperback a owl:NamedIndividual , ex:Format .

ex:author a owl:ObjectProperty ; rdfs:label "author"@en ; rdfs:domain ex:Book ; rdfs:range ex:Person ;
    owl:inverseOf ex:writtenBy ; rdfs:subPropertyOf ex:contributor .
ex:writtenBy a owl:ObjectProperty ; rdfs:label "written by"@en .
ex:contributor a owl:ObjectProperty .
ex:primaryAuthor a owl:ObjectProperty ; rdfs:subPropertyOf ex:author .
ex:status a owl:DatatypeProperty ; rdfs:domain ex:Book ;
    rdfs:range [ a rdfs:Datatype ; owl:oneOf ( "draft" "published"@en "1.50"^^xsd:decimal "01"^^xsd:integer ) ] .
ex:docStatus a owl:ObjectProperty ; rdfs:domain ex:Book ; rdfs:range ex:Status .
ex:pages a owl:DatatypeProperty ; rdfs:domain ex:Book ; rdfs:range ex:PageCount .
ex:PageCount a rdfs:Datatype ; owl:equivalentClass [ a rdfs:Datatype ; owl:onDatatype xsd:integer ;
    owl:withRestrictions ( [ xsd:minInclusive 0 ] [ xsd:maxInclusive 10000 ] ) ] .
ex:weight a owl:DatatypeProperty ; rdfs:range ex:Weight .
ex:Weight a rdfs:Datatype ; owl:equivalentClass [ a rdfs:Datatype ; owl:onDatatype xsd:decimal ;
    owl:withRestrictions ( [ ex:customFacet 1 ] ) ] .
ex:format a owl:ObjectProperty ; rdfs:domain ex:Book ; rdfs:range ex:Format .
ex:oldTitle a owl:DatatypeProperty ; owl:deprecated true .
"""

# Relations the initial retrieval does not walk (incoming subPropertyOf, inverseOf),
# more of them than one expansion's budget.
WIDE = """@prefix ex: <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:root a owl:ObjectProperty ; owl:inverseOf ex:i0 , ex:i1 , ex:i2 .
""" + "".join(f"ex:p{n:02d} a owl:ObjectProperty ; rdfs:subPropertyOf ex:root .\n" for n in range(12))

GRAPH = parse_ontology_graph(ONTOLOGY, "ontology.ttl")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


TYPES = {"Class": ["class"], "ObjectProperty": ["object_property"], "DatatypeProperty": ["datatype_property"]}


def types_of(name, graph):
    kind = next((str(t).rsplit("#", 1)[1] for t in graph.objects(URIRef(EX + name),
                                                                 URIRef("http://www.w3.org/1999/02/22-rdf-syntax-ns#type"))
                 if str(t).rsplit("#", 1)[1] in TYPES), "Class")
    return TYPES[kind]


def initial_state(*mentions, graph=GRAPH, text=None):
    """One constraint's records up to its Initial Context: ``mentions`` are names (the mention is the name) or
    (surface, name) pairs, linked to ex:<name>; ``text`` defaults to the surfaces, in order."""
    pairs = [m if isinstance(m, tuple) else (m, m) for m in mentions]
    text = text or ", ".join(surface for surface, _ in pairs) + "."
    placed = []
    for surface, name in pairs:  # the standalone occurrence of each surface, never one inside a longer word
        position = next(n for n in range(len(text)) if text.startswith(surface, n)
                        and (n == 0 or not text[n - 1].isalpha())
                        and (n + len(surface) == len(text) or not text[n + len(surface)].isalpha()))
        placed.append(term(surface, "UNKNOWN", EX + name, types_of(name, graph), text[:position].count(surface)))
    result = linking(text, *placed)
    selection = constraint_target_selection("C1", select_target(result, scope_text=text, model=Model(pick("T1"))))
    constraint = {"constraint_id": "C1", "source_requirement": text, "text": text, "logical_operator": None}
    state = {"constraints": [constraint], "ontology_linking_results": [result],
             "ontology_target_selections": [selection], "ontology_graph": graph}
    state.update(OntologyContextAgent()(state))
    state["constraint_grounding_inputs"] = [build_constraint_grounding_input(
        constraint=constraint, linking_result=result, target_selection=selection)]
    return state


def initial(*names, graph=GRAPH):
    return initial_state(*names, graph=graph)["ontology_contexts"][0]


def request(anchors, needs, hops=2, registry=REGISTRY):
    return {"constraint_id": "C1", "additional_anchor_iris": [EX + a for a in anchors], "requested_max_hops": hops,
            "reason_code": "missing_relation_context", "context_needs": list(needs),
            "context_profiles": list(registry.context_profiles_for_needs(needs)), "detail": None}


def test_registry(*edges, handlers=(), strategies=(), start_from=("mentionedEntities",)):
    """The packaged registry with a TEST profile behind the GRAPH_NEIGHBORHOOD need."""
    profile = {"start_from": list(start_from), "include_annotations": True, "special_handlers": list(handlers),
               "strategies": list(strategies),
               "edges": [{"predicate": p, "direction": d, "max_depth": depth, "priority": prio}
                         for p, d, depth, prio in edges]}
    return replace(REGISTRY,
                   context_profiles=MappingProxyType({**REGISTRY.context_profiles, "TEST": profile}),
                   context_needs=MappingProxyType({**REGISTRY.context_needs,
                                                   "GRAPH_NEIGHBORHOOD": {"profiles": ("TEST",)}}))


def new_facts(context, expansion):
    return [f for f in context["facts"] if f["fact_id"] in expansion["new_fact_ids"]]


def triples(facts):
    return {(f["subject"].replace(EX, "ex:"), f["kind"], (f["object"] or "").replace(EX, "ex:")) for f in facts}


def facts_of(context, kind):
    return [f for f in context["facts"] if f["kind"] == kind]


def main():
    # -- the initial retrieval is untouched -----------------------------------------
    book = initial("Book", "author")
    everything = initial("Book", "author", "status", "docStatus", "pages", "Status", "PageCount", "oldTitle")
    new_kinds = {"INVERSE_OF", "DISJOINT_WITH", "ONE_OF", "TYPE", "DEPRECATED"}
    dumped = json.dumps(everything)
    check("initial retrieval: no expansion-only fact kinds, values or expression operators",
          not {f["kind"] for f in everything["facts"]} & new_kinds
          and not any("value" in f for f in everything["facts"])
          and not any(op in dumped for op in ('"ONE_OF"', '"DATATYPE_RESTRICTION"', '"HAS_VALUE"')))
    check("initial retrieval: contexts carry no expansions field", "expansions" not in everything)

    # -- PROPERTY_SCHEMA around author: inverseOf, incoming subPropertyOf ---------------
    before = copy.deepcopy(book)
    req = request(["author"], ["PROPERTY_SCHEMA"])
    expanded, expansion = expand_context(GRAPH, book, req, REGISTRY, round=1)
    added = new_facts(expanded, expansion)
    check("the input context is left deeply unchanged", book == before)
    check("owl:inverseOf -> an INVERSE_OF fact with the exact IRIs and predicate",
          any(f["kind"] == "INVERSE_OF" and f["subject"] == EX + "author" and f["object"] == EX + "writtenBy"
              and f["predicate"] == OWL + "inverseOf" for f in added))
    check("incoming subPropertyOf -> primaryAuthor subPropertyOf author, not inverted",
          any(f["kind"] == "SUBPROPERTY_OF" and f["subject"] == EX + "primaryAuthor" and f["object"] == EX + "author"
              and f["predicate"] == RDFS + "subPropertyOf" for f in added))
    n = len(book["facts"])
    check("existing facts keep ids and content; new ones continue the numbering",
          expanded["facts"][:n] == book["facts"]
          and expansion["new_fact_ids"] == [f"C1.F{i}" for i in range(n + 1, n + 1 + len(added))])
    check("existing entities keep their positions; new ones are appended",
          expanded["entities"][:len(book["entities"])] == book["entities"]
          and [e["iri"] for e in expanded["entities"][len(book["entities"]):]] == expansion["new_entity_iris"]
          and {EX + "writtenBy", EX + "primaryAuthor"} <= set(expansion["new_entity_iris"]))
    domain_fact = next(f["fact_id"] for f in book["facts"]
                       if f["subject"] == EX + "author" and f["kind"] == "DOMAIN")
    check("a fact found again is not added again and not rewritten (reported as matched)",
          domain_fact in expansion["matched_existing_fact_ids"]
          and sum(f["subject"] == EX + "author" and f["kind"] == "DOMAIN" for f in expanded["facts"]) == 1)
    sources = {s["fact_id"]: s for s in expansion["fact_sources"]}
    inverse_id = next(f["fact_id"] for f in added if f["kind"] == "INVERSE_OF")
    check("provenance: every new fact has a source (profile, edge, direction)",
          set(sources) == set(expansion["new_fact_ids"])
          and sources[inverse_id] == {"fact_id": inverse_id, "profile": "PROPERTY_BASIC", "via": "EDGE",
                                      "identifier": "owl:inverseOf", "direction": "both"})
    check("the expansion is recorded in the context's history, with its round",
          expanded["expansions"] == [expansion] and expansion["round"] == 1 and expansion["request"] == req)
    again, again_expansion = expand_context(GRAPH, book, req, REGISTRY, round=1)
    check("deterministic: same graph, context, request, registry and budget -> equal results",
          (again, again_expansion) == (expanded, expansion))
    _, repeat = expand_context(GRAPH, expanded, req, REGISTRY, round=2)
    check("asking again finds only known facts: no_new_evidence, nothing added",
          repeat["no_new_evidence"] and repeat["new_fact_ids"] == [] and repeat["new_entity_iris"] == []
          and set(expansion["new_fact_ids"]) <= set(repeat["matched_existing_fact_ids"]))
    check("expansion facts carry their edge priority", {f["priority"] for f in added} <= set(EDGE_PRIORITY_RANK))

    # -- CLASS_HIERARCHY around Book: disjointWith, hasValue, unsupported complement ------
    expanded, expansion = expand_context(GRAPH, book, request(["Book"], ["CLASS_HIERARCHY"]), REGISTRY)
    added = new_facts(expanded, expansion)
    check("owl:disjointWith -> DISJOINT_WITH Book Person, and no invented reverse triple",
          ("ex:Book", "DISJOINT_WITH", "ex:Person") in triples(added)
          and ("ex:Person", "DISJOINT_WITH", "ex:Book") not in triples(expanded["facts"]))
    restrictions = [f["expression"] for f in added if f["expression"] and f["expression"].get("restriction") == "HAS_VALUE"]
    check("owl:hasValue with a literal -> RESTRICTION HAS_VALUE with the exact literal",
          {"operator": "RESTRICTION", "on_property": EX + "status", "restriction": "HAS_VALUE",
           "value": {"lexical_form": "published", "datatype_iri": None, "language": None}} in restrictions)
    check("owl:hasValue with an IRI -> a ContextIriValue, not an entity",
          {"operator": "RESTRICTION", "on_property": EX + "format", "restriction": "HAS_VALUE",
           "value": {"iri": EX + "Hardcover", "qname": "ex:Hardcover"}} in restrictions
          and EX + "Hardcover" not in {e["iri"] for e in expanded["entities"]})
    check("a profile is executed partially: its facts are added and OWL_COMPLEMENT is reported, no error",
          bool(added) and {"kind": "SPECIAL_HANDLER", "identifier": "OWL_COMPLEMENT", "profile": "CLASS_HIERARCHY",
                           "detail": None} in expansion["unsupported_features"])

    # -- VALUE_SET: oneOf with IRIs and with literals --------------------------------------
    status = initial("docStatus", "Status", "status")
    expanded, expansion = expand_context(GRAPH, status, request(["docStatus", "Status", "status"], ["VALUE_SET"]),
                                         REGISTRY)
    one_of = {f["subject"]: f for f in new_facts(expanded, expansion) if f["expression"]
              and f["expression"]["operator"] == "ONE_OF"}
    check("owl:oneOf of IRIs -> ONE_OF of ContextIriValues, from the range class Status",
          one_of[EX + "Status"]["kind"] == "ONE_OF" and one_of[EX + "Status"]["expression"]["members"]
          == [{"iri": EX + "Draft", "qname": "ex:Draft"}, {"iri": EX + "Published", "qname": "ex:Published"}])
    check("enumeration members are not turned into entities",
          not {EX + "Draft", EX + "Published"} & {e["iri"] for e in expanded["entities"]})
    members = one_of[EX + "status"]["expression"]["members"]
    graph_literals = [o for o in GRAPH.objects() if isinstance(o, Literal) and o.datatype == URIRef(XSD + "integer")
                      and str(o) in ("1", "01")]
    check("owl:oneOf of literals -> exact lexical forms, languages and datatypes",
          members[:3] == [{"lexical_form": "draft", "datatype_iri": None, "language": None},
                          {"lexical_form": "published", "datatype_iri": None, "language": "en"},
                          {"lexical_form": "1.50", "datatype_iri": XSD + "decimal", "language": None}])
    check("literals are copied as the parsed graph holds them (rdflib already normalises 01^^integer)",
          members[3]["lexical_form"] == str(graph_literals[0]) and members[3]["datatype_iri"] == XSD + "integer")
    check("VALUE_SET reports the start role it cannot derive (mentionedValues)",
          {"kind": "START_FROM_ROLE", "identifier": "mentionedValues", "profile": "VALUE_SET_CONTEXT",
           "detail": "no start nodes can be derived for this role yet"} in expansion["unsupported_features"])
    bnodes = {str(node) for t in GRAPH for node in t if isinstance(node, BNode)}
    check("no blank node id reaches the expanded context or the expansion record",
          not any(b in json.dumps([expanded, expansion]) for b in bnodes))

    # -- DATATYPE_CONTEXT: datatype restrictions ---------------------------------------------
    pages = initial("pages", "weight")
    expanded, expansion = expand_context(GRAPH, pages, request(["pages", "weight"], ["DATATYPE_CONTEXT"]), REGISTRY)
    restriction = next(f["expression"] for f in new_facts(expanded, expansion) if f["subject"] == EX + "PageCount")
    check("onDatatype + withRestrictions -> DATATYPE_RESTRICTION with XSD facets and literal values",
          restriction == {"operator": "DATATYPE_RESTRICTION",
                          "on_datatype": {"iri": XSD + "integer", "qname": "xsd:integer"},
                          "facets": [{"predicate": XSD + "minInclusive",
                                      "value": {"lexical_form": "0", "datatype_iri": XSD + "integer", "language": None}},
                                     {"predicate": XSD + "maxInclusive",
                                      "value": {"lexical_form": "10000", "datatype_iri": XSD + "integer",
                                                "language": None}}]})
    check("a non-XSD facet is not invented: no fact for Weight, an unsupported feature instead",
          not any(f["subject"] == EX + "Weight" for f in expanded["facts"])
          and any(u["identifier"] == "OWL_DATATYPE_RESTRICTION" and "ex:customFacet" in (u["detail"] or "")
                  for u in expansion["unsupported_features"]))

    # -- SCHEMA_STATUS: rdf:type and owl:deprecated only when asked ------------------------------
    old = initial("oldTitle")
    expanded, expansion = expand_context(GRAPH, old, request(["oldTitle"], ["SCHEMA_STATUS"]), REGISTRY)
    added = new_facts(expanded, expansion)
    check("rdf:type is read when the profile asks: TYPE with a value, not an entity; kind unchanged",
          any(f["kind"] == "TYPE" and f["value"] == {"iri": OWL + "DatatypeProperty", "qname": "owl:DatatypeProperty"}
              for f in added)
          and expanded["entities"][0]["kind"] == "DatatypeProperty"
          and OWL + "DatatypeProperty" not in {e["iri"] for e in expanded["entities"]})
    check("owl:deprecated -> DEPRECATED with the literal",
          any(f["kind"] == "DEPRECATED" and f["value"]["lexical_form"] == "true" for f in added))
    check("unsupported strategies are reported, not guessed (domain-context hints, replacement hints)",
          {("STRATEGY", "APPLY_DOMAIN_CONTEXT_SCHEMA_HINTS"), ("STRATEGY", "DISCOVER_REPLACEMENT_HINTS"),
           ("STRATEGY", "CHECK_TERM_DECLARATION")}
          <= {(u["kind"], u["identifier"]) for u in expansion["unsupported_features"]})

    # -- directions and depths (test profiles) ---------------------------------------------------
    author = initial("author")
    results = {}
    for direction in ("out", "in", "both"):
        registry = test_registry(("rdfs:subPropertyOf", direction, 1, "high"))
        results[direction] = expand_context(GRAPH, author, request(["author"], ["GRAPH_NEIGHBORHOOD"],
                                                                   registry=registry), registry)
    contributor_fact = next(f["fact_id"] for f in author["facts"] if f["object"] == EX + "contributor")
    child = ("ex:primaryAuthor", "SUBPROPERTY_OF", "ex:author")
    check("direction out: only author subPropertyOf contributor (already known -> matched)",
          results["out"][1]["new_fact_ids"] == [] and results["out"][1]["matched_existing_fact_ids"] == [contributor_fact])
    check("direction in: only the child primaryAuthor subPropertyOf author",
          triples(new_facts(*results["in"])) == {child} and results["in"][1]["matched_existing_fact_ids"] == [])
    check("direction both: the child is new, the parent matched",
          triples(new_facts(*results["both"])) == {child}
          and results["both"][1]["matched_existing_fact_ids"] == [contributor_fact])
    contributor = initial("contributor")
    for depth, hops, expected in ((2, 1, {("ex:author", "SUBPROPERTY_OF", "ex:contributor")}),
                                  (2, 2, {("ex:author", "SUBPROPERTY_OF", "ex:contributor"), child}),
                                  (1, 3, {("ex:author", "SUBPROPERTY_OF", "ex:contributor")})):
        registry = test_registry(("rdfs:subPropertyOf", "in", depth, "high"))
        result = expand_context(GRAPH, contributor, request(["contributor"], ["GRAPH_NEIGHBORHOOD"], hops, registry),
                                registry)
        check(f"profile depth {depth}, requested hops {hops} -> {min(depth, hops)} hop(s)",
              triples(new_facts(*result)) == expected)

    # -- the plan -------------------------------------------------------------------------------
    plan = compile_retrieval_plan(REGISTRY, REGISTRY.context_profiles_for_needs(["PATH_CONTEXT"]), 1)
    inverse = next(e for e in plan.edges if e.curie == "owl:inverseOf")
    sub = next(e for e in plan.edges if e.curie == "rdfs:subPropertyOf")
    check("plan: one edge per predicate and direction, every requesting profile kept, highest priority",
          inverse.profiles == ("PATH_CONTEXT", "RELATED_PROPERTIES") and inverse.priority == "high"
          and sub.priority == "medium" and len([e for e in plan.edges if e.curie == "owl:inverseOf"]) == 1)
    check("plan: depth is min(deepest profile depth, requested hops)", sub.depth == 1 and inverse.depth == 1)
    check("plan: priorities are an explicit order critical > high > medium > low",
          sorted(EDGE_PRIORITY_RANK, key=EDGE_PRIORITY_RANK.get) == ["critical", "high", "medium", "low"])
    check("plan: PATH_CONTEXT's unsupported parts are listed (property paths, mentionedPaths, path resolution)",
          {("SPECIAL_HANDLER", "SHACL_PROPERTY_PATH"), ("START_FROM_ROLE", "mentionedPaths"),
           ("STRATEGY", "RESOLVE_PROPERTY_PATH")} <= {(u["kind"], u["identifier"]) for u in plan.unsupported})
    registry = test_registry(("skos:broader", "both", 1, "medium"), ("rdfs:subPropertyOf", "in", 1, "high"))
    expanded, expansion = expand_context(GRAPH, author, request(["author"], ["GRAPH_NEIGHBORHOOD"],
                                                                registry=registry), registry)
    check("an unknown edge is reported unsupported while the known one still runs",
          {"kind": "EDGE", "identifier": "skos:broader", "profile": "TEST", "detail": "direction both"}
          in expansion["unsupported_features"] and triples(new_facts(expanded, expansion)) == {child})

    # -- budgets ---------------------------------------------------------------------------------
    wide_graph = parse_ontology_graph(WIDE, "wide.ttl")
    root = initial("root", graph=wide_graph)
    registry = test_registry(("rdfs:subPropertyOf", "in", 1, "low"), ("owl:inverseOf", "out", 1, "critical"))
    wide_request = request(["root"], ["GRAPH_NEIGHBORHOOD"], registry=registry)
    expanded, expansion = expand_context(wide_graph, root, wide_request, registry, max_new_facts=4, max_new_entities=10)
    added = new_facts(expanded, expansion)
    check("budget: at most max_new_facts, critical edges first, then by subject",
          [(f["kind"], f["subject"].replace(EX, "ex:"), f["object"].replace(EX, "ex:")) for f in added]
          == [("INVERSE_OF", "ex:root", "ex:i0"), ("INVERSE_OF", "ex:root", "ex:i1"),
              ("INVERSE_OF", "ex:root", "ex:i2"), ("SUBPROPERTY_OF", "ex:p00", "ex:root")])
    check("budget: truncation counted on the expansion, apart from the initial one",
          expansion["truncated"] and expansion["truncation"] == {"omitted_entities": 11, "omitted_facts": 11,
                                                                 "omitted_priorities": ["low"]}
          and expanded["truncation"] == root["truncation"])
    _, expansion = expand_context(wide_graph, root, wide_request, registry, max_new_entities=2)
    check("budget: a fact enters only if its new entities fit", len(expansion["new_fact_ids"]) == 2
          and len(expansion["new_entity_iris"]) == 2)
    crowded = copy.deepcopy(root)
    crowded["facts"] = crowded["facts"] + [
        {"fact_id": f"C1.F{len(root['facts']) + i + 1}", "kind": "SUBCLASS_OF", "subject": f"urn:x:{i}",
         "predicate": RDFS + "subPropertyOf", "object": f"urn:y:{i}", "expression": None, "distance": 3,
         "priority": "second_hop"} for i in range(CONTEXT_MAX_TOTAL_FACTS - len(root["facts"]) - 1)]
    _, expansion = expand_context(wide_graph, crowded, wide_request, registry)
    check("total budget: a context near CONTEXT_MAX_TOTAL_FACTS gets only what still fits",
          len(expansion["new_fact_ids"]) == 1 and expansion["new_fact_ids"] == [f"C1.F{CONTEXT_MAX_TOTAL_FACTS}"])

    # -- inconsistent input ----------------------------------------------------------------------
    def raises(function):
        try:
            function()
        except ValueError as exc:
            return str(exc)
        return None

    tampered = {**request(["author"], ["PROPERTY_SCHEMA"]), "context_profiles": ["GRAPH_NEIGHBORHOOD"]}
    check("profiles that do not match the needs -> ValueError (inconsistent system input)",
          "context profiles" in (raises(lambda: expand_context(GRAPH, book, tampered, REGISTRY)) or ""))
    check("an anchor outside the context -> ValueError",
          "outside the context" in (raises(lambda: expand_context(GRAPH, book, request(["oldTitle"], ["CLASS_HIERARCHY"]),
                                                                  REGISTRY)) or ""))
    check("a request for another constraint -> ValueError",
          raises(lambda: expand_context(GRAPH, book, {**request(["Book"], ["CLASS_HIERARCHY"]), "constraint_id": "C2"},
                                        REGISTRY)) is not None)
    check("fingerprint: same anchors, needs, profiles and hops in any order are the same retrieval",
          retrieval_request_fingerprint(request(["Book", "author"], ["PATH_CONTEXT", "CLASS_HIERARCHY"]))
          == retrieval_request_fingerprint(request(["author", "Book"], ["CLASS_HIERARCHY", "PATH_CONTEXT"]))
          != retrieval_request_fingerprint(request(["author", "Book"], ["CLASS_HIERARCHY", "PATH_CONTEXT"], hops=1)))

    # -- the grounder over an expanded context -------------------------------------------------
    text = "Every Book must be written by someone."

    class Scripted:
        def __init__(self, *replies):
            self.replies, self.calls = list(replies), []

        def invoke(self, messages):
            self.calls.append(copy.deepcopy(messages))
            return AIMessage(content=json.dumps(self.replies.pop(0)))

    def payload(model, call=0):
        return json.loads(model.calls[call][1]["content"][len("INPUT\n"):])

    state = initial_state("Book", ("written by", "writtenBy"), text=text)
    context, grounding_input = state["ontology_contexts"][0], state["constraint_grounding_inputs"][0]
    # The question (DOMAIN_RANGE: PROPERTY_SCHEMA, one hop, derived by code) about A2.
    model = Scripted({"status": "RETRIEVE_MORE_CONTEXT", "question": "DOMAIN_RANGE", "term_refs": ["A2"],
                      "detail": "the inverse of written by"})
    first = ground_constraint(grounding_input, model=model, evidence=grounding_evidence(context), registry=REGISTRY)
    rmc = first.outcome["retrieval_request"]
    expanded, expansion = expand_context(GRAPH, context, rmc, REGISTRY, round=1)
    inverse_id = next(f["fact_id"] for f in new_facts(expanded, expansion) if f["kind"] == "INVERSE_OF")
    before = payload(model)
    model = Scripted({"status": "GROUNDED", "expression": {"kind": "CARDINALITY", "min_count": 1, "path": [
        {"property": "A2", "fact_ids": [inverse_id]}]}})
    second = ground_constraint(grounding_input, model=model, evidence=grounding_evidence(expanded), registry=REGISTRY)
    check("RMC -> expansion -> grounder: the request names the authorized term by its ref (its IRI kept), and the "
          "second pass is GROUNDED on the new fact",
          first.outcome["status"] == "RETRIEVE_MORE_CONTEXT" and rmc["additional_anchor_iris"] == [EX + "writtenBy"]
          and second.outcome["status"] == "GROUNDED"
          and inverse_id in second.outcome["semantic_constraint"]["provenance"]["fact_ids"])
    after = payload(model)
    check("the round-1 refs still mean the same terms and entities in round 2 (the expansion authorizes nothing new: "
          "the same authorized terms), and the new fact is shown",
          after["authorized_terms"] == before["authorized_terms"]
          and all(e in after["evidence"]["entities"] for e in before["evidence"]["entities"])
          and any(f["fact_id"] == inverse_id and f["kind"] == "INVERSE_OF" for f in after["evidence"]["facts"]))
    linked = initial_state("Book", "author")
    linked_context, linked_input = linked["ontology_contexts"][0], linked["constraint_grounding_inputs"][0]
    grown_context, grown_expansion = expand_context(GRAPH, linked_context, request(["author"], ["PROPERTY_SCHEMA"]),
                                                    REGISTRY, round=1)
    plain, grown = (grounding_authority(linked_input, c, None) for c in (linked_context, grown_context))
    brought = set(grown_expansion["new_entity_iris"]) - plain.terms
    check(f"downstream too, an expansion authorizes nothing: the constraint's authority (target, terms, ontology "
          f"and value IRIs) is the same over the initial and the expanded context, and no entity the expansion "
          f"brought ({', '.join(sorted(i.rsplit('#', 1)[-1] for i in brought))}) is an authorized IRI",
          brought and (plain.target, plain.terms, plain.ontology_iris, plain.value_iris)
          == (grown.target, grown.terms, grown.ontology_iris, grown.value_iris)
          and not brought & grown.ontology_iris)

    # -- enumeration values are evidence, never selectable entities ----------------------------------
    text = "The document status of a Book must be a Status."
    state = initial_state(("document status", "docStatus"), "Book", "Status", text=text)
    context, grounding_input = state["ontology_contexts"][0], state["constraint_grounding_inputs"][0]
    expanded, expansion = expand_context(GRAPH, context, request(["docStatus", "Status"], ["VALUE_SET"]), REGISTRY)
    entities = {e["iri"] for e in expanded["entities"]}
    check("enumeration members are no entities of the context (no ref of any kind)",
          EX + "Draft" not in entities and EX + "Published" not in entities)
    for label, bad_class, error in (("its prefixed name", "ex:Draft", "unauthorized_term"),
                                    ("its IRI", EX + "Draft", "unauthorized_term"),
                                    ("a ref past the terms", "A9", "invalid_reference")):
        reply = {"status": "GROUNDED", "expression": {"kind": "VALUE_TYPE", "path": [{"property": "A1"}],
                                                      "class": bad_class}}
        model = Scripted(reply, reply)
        execution = ground_constraint(grounding_input, model=model, evidence=grounding_evidence(expanded),
                                      registry=REGISTRY)
        check(f"an enumeration member used as a class via {label} is rejected ({error})",
              (execution.error or {}).get("type") == error)
    check("the grounder sees the enumeration as evidence: a ONE_OF expression over the members' values",
          any(f.get("expression", {}).get("operator") == "ONE_OF" and EX + "Draft" in json.dumps(f["expression"])
              for f in payload(model)["evidence"]["facts"]))

    # -- what the expansion module does not touch ----------------------------------------------------
    source = open(context_expansion.__file__).read()
    calls = {node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
             for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)}
    check("no model, no embeddings, no planner metadata (possible_shacl, planner_hint), no SHACL plans",
          not calls & {"invoke", "rank_semantic", "prepare_embeddings"}
          and not any(term in source for term in ("possible_shacl", "planner_hint", "CorePlan", "SparqlPlan")))

    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
