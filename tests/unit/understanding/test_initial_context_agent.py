"""OntologyContextAgent (Initial Context) and its retrieval engine (``understanding.context_retrieval``) on small
synthetic ontologies — no model, no embeddings, no network. Each constraint's linking result is a contract-valid
fake over a text made of its mentions; its target selection is the real ``select_target``.

    python tests/unit/understanding/test_initial_context_agent.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import ast

import inspect
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(str(TEST_ROOT), "src")

from rdflib import BNode, Literal, OWL, URIRef  # noqa: E402
from rdflib.collection import Collection  # noqa: E402

import text2shacl.inference.agent_io as _shared  # noqa: E402
import text2shacl.understanding.context.node as ontology_context  # noqa: E402
import text2shacl.understanding.context.initial_retrieval as context_retrieval  # noqa: E402
from text2shacl.workflows import Agent  # noqa: E402
from text2shacl.understanding.context.node import OntologyContextAgent  # noqa: E402
from text2shacl.ontology import parse_ontology_graph  # noqa: E402
from text2shacl.understanding.target_selection.result import constraint_target_selection  # noqa: E402
from text2shacl.understanding.target_selection.selector import select_target  # noqa: E402
from tests.support.target_selection import Model, linking, pick, term  # noqa: E402

CHECKS = []
EX = "http://example.org/lib#"
RDFS_NS = "http://www.w3.org/2000/01/rdf-schema#"
XSD_NS = "http://www.w3.org/2001/XMLSchema#"
SCHEMA_NS = "http://schema.org/"

ONTOLOGY = """@prefix ex: <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix schema: <http://schema.org/> .

ex:Work a owl:Class ; rdfs:label "Work"@en .
ex:Book a owl:Class ; rdfs:label "Book"@en , "Libro"@es ; rdfs:comment "A written work."@en ;
    skos:definition "A bound publication." ;
    rdfs:subClassOf ex:Work ,
        [ a owl:Restriction ; owl:onProperty ex:author ; owl:minCardinality "1"^^xsd:nonNegativeInteger ] ,
        [ a owl:Restriction ; owl:onProperty ex:publisher ; owl:someValuesFrom ex:Organisation ] ,
        [ a owl:Restriction ; owl:onProperty ex:isbn ; owl:qualifiedCardinality "1"^^xsd:nonNegativeInteger ;
          owl:onDataRange xsd:string ] .
ex:Novel a owl:Class ; rdfs:subClassOf ex:Book .
ex:Volume a owl:Class ; owl:equivalentClass ex:Book .
ex:Journal a owl:Class .
ex:Person a owl:Class .
ex:Organisation a owl:Class .
ex:Agent a owl:Class ; owl:equivalentClass [ a owl:Class ; owl:unionOf ( ex:Person ex:Organisation ) ] .
ex:Writer a owl:Class ; owl:equivalentClass [ a owl:Class ; owl:intersectionOf (
    ex:Person [ a owl:Restriction ; owl:onProperty ex:wrote ; owl:someValuesFrom ex:Book ] ) ] .

ex:author a owl:ObjectProperty ; rdfs:label "author"@en ; rdfs:domain ex:Book ; rdfs:range ex:Person .
ex:localAuthor a owl:ObjectProperty ; rdfs:label "local author" ; rdfs:subPropertyOf ex:author .
ex:creator a owl:ObjectProperty ; owl:equivalentProperty ex:author .
ex:publisher a owl:ObjectProperty ; schema:domainIncludes ex:Book , ex:Journal ;
    schema:rangeIncludes ex:Organisation .
ex:isbn a owl:DatatypeProperty ; rdfs:domain ex:Book ; rdfs:range xsd:string , xsd:token .
ex:wrote a owl:ObjectProperty .
ex:keeper a owl:ObjectProperty ; rdfs:domain [ a owl:Class ; owl:unionOf ( ex:Book ex:Journal ) ] .
"""

# A class with many restrictions, only one of them on the constraint's property.
CROWDED = """@prefix ex: <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:Book a owl:Class .
ex:author a owl:ObjectProperty .
""" + "".join(
    f"ex:p{n:02d} a owl:ObjectProperty .\n"
    f"ex:Book rdfs:subClassOf [ a owl:Restriction ; owl:onProperty ex:p{n:02d} ; owl:someValuesFrom ex:C{n:02d} ] .\n"
    for n in range(20)
) + "ex:Book rdfs:subClassOf [ a owl:Restriction ; owl:onProperty ex:author ; owl:minCardinality 1 ] .\n"


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def resolved(mention_id, text, name):
    """A mention of ``text`` the Linker linked to ex:<name> (its id given for readability: ids follow span order)."""
    return (mention_id, text, EX + name)


def unresolved(mention_id, text):
    """A mention of ``text`` the Linker linked to nothing (no_link)."""
    return (mention_id, text, None)


def view(cid, mentions, graph):
    """One constraint's view: its text (the mentions, in order), its linking result, its target selection, the
    run's graph — no small vocabulary (no ``ontology_terms``)."""
    text = ", ".join(text for _, text, _ in mentions) + "." if mentions else "No term here."
    result = linking(text, *[term(t, "UNKNOWN", iri, ["class"] if iri else None) for _, t, iri in mentions],
                     cid=cid)
    selection = constraint_target_selection(cid, select_target(result, scope_text=text, model=Model(pick("T1"))))
    return {"constraints": [{"constraint_id": cid, "source_requirement": text, "text": text,
                             "logical_operator": None}],
            "ontology_linking_results": [result], "ontology_target_selections": [selection], "ontology_graph": graph}


def context_for(*mentions, agent=None, ontology=ONTOLOGY, cid="C1", graph=None):
    graph = graph if graph is not None else parse_ontology_graph(ontology, "ontology.ttl")
    update = (agent or OntologyContextAgent())(view(cid, list(mentions), graph))
    return update, (update["ontology_contexts"] or [None])[0]


def reached_by(entity_, mention_id):
    return any(source.get("mention_id") == mention_id for source in entity_["anchor_sources"])


def short(value):
    return value.replace(EX, "ex:").replace(RDFS_NS, "rdfs:").replace(XSD_NS, "xsd:") \
        .replace(SCHEMA_NS, "schema:") if isinstance(value, str) else value


def facts(context, kind=None):
    """(subject, kind, object-or-expression) triples, with short names."""
    return [(short(f["subject"]), f["kind"],
             short(f["object"]) if f["object"] else json.loads(short(json.dumps(f["expression"]))))
            for f in context["facts"] if kind in (None, f["kind"])]


def entity(context, name):
    return next((e for e in context["entities"] if e["iri"] == EX + name), None)


def matches(graph, node, value):
    """Does ``node`` in the graph stand for ``value`` (an IRI or a ClassExpression)?
    Checked against the triples directly, independently of the agent."""
    if isinstance(value, str):
        return node == URIRef(value)
    if not isinstance(node, BNode):
        return False
    if value["operator"] in ("UNION", "INTERSECTION"):
        head = graph.value(node, OWL.unionOf if value["operator"] == "UNION" else OWL.intersectionOf)
        members = list(Collection(graph, head)) if head is not None else []
        return len(members) == len(value["members"]) and all(
            matches(graph, m, v) for m, v in zip(members, value["members"]))
    predicate = {"SOME_VALUES_FROM": OWL.someValuesFrom, "ALL_VALUES_FROM": OWL.allValuesFrom,
                 "MIN_CARDINALITY": OWL.minCardinality, "MAX_CARDINALITY": OWL.maxCardinality,
                 "CARDINALITY": OWL.cardinality, "MIN_QUALIFIED_CARDINALITY": OWL.minQualifiedCardinality,
                 "MAX_QUALIFIED_CARDINALITY": OWL.maxQualifiedCardinality,
                 "QUALIFIED_CARDINALITY": OWL.qualifiedCardinality}[value["restriction"]]
    if (node, OWL.onProperty, URIRef(value["on_property"])) not in graph:
        return False
    target = graph.value(node, predicate)
    if isinstance(value["value"], int):
        ok = isinstance(target, Literal) and int(str(target)) == value["value"]
    else:
        ok = target is not None and matches(graph, target, value["value"])
    if "qualified_on" in value:
        on = graph.value(node, OWL.onClass) or graph.value(node, OWL.onDataRange)
        ok = ok and on is not None and matches(graph, on, value["qualified_on"])
    return ok


def traceable(graph, fact):
    subject, predicate = URIRef(fact["subject"]), URIRef(fact["predicate"])
    if fact["object"]:
        return (subject, predicate, URIRef(fact["object"])) in graph
    return any(matches(graph, obj, fact["expression"]) for obj in graph.objects(subject, predicate))


def main():
    agent = OntologyContextAgent()
    check("OntologyContextAgent is an Agent named ontology_context, built without a model (the run's configured "
          "terms and the retrieval budget)",
          isinstance(agent, Agent) and agent.name == "ontology_context"
          and list(inspect.signature(OntologyContextAgent).parameters) == ["configured_terms", "max_hops",
                                                                           "max_entities", "max_facts"])

    # 1. basic anchors
    update, context = context_for(resolved("C1.M1", "book", "Book"), resolved("C1.M2", "author", "author"))
    check("basic: Book and author are entities at distance 0, each reached by its link (typed provenance)",
          entity(context, "Book")["distance"] == 0 and entity(context, "author")["distance"] == 0
          and {"source": "link", "mention_id": "C1.M1", "link_id": "L:C1.M1#1"} in entity(context, "Book")[
              "anchor_sources"] and "anchor_mention_ids" not in entity(context, "Book"))
    check("basic: author rdfs:domain Book is a fact linking the two anchors",
          ("ex:author", "DOMAIN", "ex:Book") in facts(context)
          and next(f for f in context["facts"] if f["kind"] == "DOMAIN" and f["subject"] == EX + "author"
                   and f["object"] == EX + "Book")["priority"] == "anchor_link")
    check("success returns only {'ontology_contexts'}", set(update) == {"ontology_contexts"})
    check("READY with every mention linked; anchors keep mention id, text and IRI; the canonical retrieval anchors "
          "are the links' URIs",
          context["status"] == "READY" and context["reason"] is None
          and [a["uri"] for a in context["retrieval_anchors"]] == [EX + "Book", EX + "author"]
          and context["anchor_mentions"] == [{"mention_id": "C1.M1", "text": "book", "iri": EX + "Book"},
                                             {"mention_id": "C1.M2", "text": "author", "iri": EX + "author"}])
    check("fact ids are C1.F1..C1.Fn in final order",
          [f["fact_id"] for f in context["facts"]] == [f"C1.F{n}" for n in range(1, len(context["facts"]) + 1)])

    # 2. incoming domain
    _, book_only = context_for(resolved("C1.M1", "book", "Book"))
    check("incoming: from Book alone, properties whose domain is Book are found",
          {("ex:author", "DOMAIN", "ex:Book"), ("ex:isbn", "DOMAIN", "ex:Book")} <= set(
              (s, k, o) for s, k, o in facts(book_only) if isinstance(o, str)))
    check("incoming through a union: ex:keeper rdfs:domain (Book OR Journal) is found from Book",
          ("ex:keeper", "DOMAIN", {"operator": "UNION", "members": ["ex:Book", "ex:Journal"]})
          in facts(book_only))

    # 3. multiple domains and ranges
    _, publisher = context_for(resolved("C1.M1", "publisher", "publisher"), resolved("C1.M2", "isbn", "isbn"))
    check("several schema:domainIncludes values are all kept",
          {("ex:publisher", "DOMAIN", "ex:Book"), ("ex:publisher", "DOMAIN", "ex:Journal")}
          <= {(s, k, o) for s, k, o in facts(publisher, "DOMAIN")})
    check("several rdfs:range values are all kept, each with its own predicate IRI",
          {("ex:isbn", "RANGE", "xsd:string"), ("ex:isbn", "RANGE", "xsd:token")}
          <= {(s, k, o) for s, k, o in facts(publisher, "RANGE")}
          and {short(f["predicate"]) for f in publisher["facts"] if f["subject"] == EX + "publisher"}
          == {"schema:domainIncludes", "schema:rangeIncludes"})

    # 4. subclass and ancestors
    _, novel = context_for(resolved("C1.M1", "novel", "Novel"))
    check("subclass: Novel subClassOf Book, then Book subClassOf Work (ancestor chain)",
          ("ex:Novel", "SUBCLASS_OF", "ex:Book") in facts(novel)
          and ("ex:Book", "SUBCLASS_OF", "ex:Work") in facts(novel)
          and entity(novel, "Work")["distance"] == 2)
    check("an ancestor's restrictions and properties come with it, as 'ancestor' facts",
          {f["priority"] for f in novel["facts"] if f["subject"] in (EX + "Book", EX + "author")} == {"ancestor"}
          and ("ex:author", "DOMAIN", "ex:Book") in facts(novel))
    check("direct subclasses of an anchor are included as descendants, and not walked further",
          next(f for f in book_only["facts"] if f["subject"] == EX + "Novel")["priority"] == "descendant"
          and [f for f in book_only["facts"] if f["subject"] == EX + "Novel"] ==
          [f for f in book_only["facts"] if EX + "Novel" in (f["subject"], f["object"])])

    # 5. subproperty and inherited schema context
    _, local = context_for(resolved("C1.M1", "local author", "localAuthor"))
    check("subproperty: localAuthor subPropertyOf author, and author's domain and range, as separate facts",
          {("ex:localAuthor", "SUBPROPERTY_OF", "ex:author"), ("ex:author", "DOMAIN", "ex:Book"),
           ("ex:author", "RANGE", "ex:Person")} <= set(facts(local)))
    check("the inherited facts are not rewritten onto localAuthor",
          not any(s == "ex:localAuthor" and k in ("DOMAIN", "RANGE") for s, k, _ in facts(local)))

    # 6-7. union and intersection
    _, classes = context_for(resolved("C1.M1", "agent", "Agent"), resolved("C1.M2", "writer", "Writer"))
    check("unionOf: Agent equivalentClass UNION [Person, Organisation]",
          ("ex:Agent", "EQUIVALENT_CLASS", {"operator": "UNION", "members": ["ex:Person", "ex:Organisation"]})
          in facts(classes))
    check("intersectionOf stays INTERSECTION, with a nested restriction",
          ("ex:Writer", "EQUIVALENT_CLASS", {"operator": "INTERSECTION", "members": [
              "ex:Person", {"operator": "RESTRICTION", "on_property": "ex:wrote",
                            "restriction": "SOME_VALUES_FROM", "value": "ex:Book"}]}) in facts(classes))

    # 8. restriction structure
    check("restriction: Book subClassOf [onProperty author, minCardinality 1] as structure",
          ("ex:Book", "SUBCLASS_OF", {"operator": "RESTRICTION", "on_property": "ex:author",
                                      "restriction": "MIN_CARDINALITY", "value": 1}) in facts(context))
    check("qualified restriction keeps its qualifier (onDataRange xsd:string)",
          ("ex:Book", "SUBCLASS_OF", {"operator": "RESTRICTION", "on_property": "ex:isbn",
                                      "restriction": "QUALIFIED_CARDINALITY", "value": 1,
                                      "qualified_on": "xsd:string"}) in facts(context))

    # 9. restriction relevance
    small = OntologyContextAgent(max_facts=3)
    _, crowded = context_for(resolved("C1.M1", "book", "Book"), resolved("C1.M2", "author", "author"),
                             agent=small, ontology=CROWDED)
    check("among 21 restrictions, the one on the constraint's property is kept first",
          facts(crowded)[0] == ("ex:Book", "SUBCLASS_OF", {"operator": "RESTRICTION", "on_property": "ex:author",
                                                           "restriction": "MIN_CARDINALITY", "value": 1})
          and crowded["facts"][0]["priority"] == "anchor_link")
    check("the other restrictions are what the budget dropped",
          len(crowded["facts"]) == 3 and crowded["truncated"]
          and crowded["truncation"]["omitted_facts"] == 18
          and crowded["truncation"]["omitted_priorities"] == ["anchor_expression"])

    # 10. equivalence
    _, equivalences = context_for(resolved("C1.M1", "book", "Book"), resolved("C1.M2", "author", "author"))
    check("equivalentClass / equivalentProperty are explicit facts; the anchors keep their IRIs",
          ("ex:Volume", "EQUIVALENT_CLASS", "ex:Book") in facts(equivalences)
          and ("ex:creator", "EQUIVALENT_PROPERTY", "ex:author") in facts(equivalences)
          and [a["iri"] for a in equivalences["anchor_mentions"]] == [EX + "Book", EX + "author"])

    # 11. annotations
    book = entity(context, "Book")
    check("annotations: every label with its language, comment and definition",
          book["labels"] == [{"value": "Book", "language": "en"}, {"value": "Libro", "language": "es"}]
          and book["comments"] == [{"value": "A written work.", "language": "en"}]
          and book["definitions"] == [{"value": "A bound publication.", "language": None}])
    check("entity kinds come from the graph's rdf:type (and xsd for datatypes)",
          book["kind"] == "Class" and entity(context, "author")["kind"] == "ObjectProperty"
          and entity(publisher, "isbn")["kind"] == "DatatypeProperty"
          and next(e for e in publisher["entities"] if e["iri"] == XSD_NS + "string")["kind"] == "Datatype")
    check("an entity reached by several paths appears once, with its minimum distance",
          len([e for e in context["entities"] if e["iri"] == EX + "Book"]) == 1
          and len({e["iri"] for e in context["entities"]}) == len(context["entities"]))

    # 12. PARTIAL
    update, partial = context_for(resolved("C1.M1", "book", "Book"), unresolved("C1.M2", "editor"))
    check("PARTIAL: context around the linked mention, the unlinked one listed with its no-link reason — the same "
          "facts as from the linked mention alone",
          partial["status"] == "PARTIAL" and [a["mention_id"] for a in partial["anchor_mentions"]] == ["C1.M1"]
          and partial["unresolved_mentions"] == [{"mention_id": "C1.M2", "text": "editor",
                                                  "unresolved_reason": "no_suitable_candidate"}]
          and partial["facts"] == book_only["facts"]
          and [e["iri"] for e in partial["entities"]] == [e["iri"] for e in book_only["entities"]])

    # 13. UNRESOLVED
    update, empty = context_for(unresolved("C1.M1", "editor"))
    check("no linked mention -> NO_ANCHORS, empty context, not an error",
          empty["status"] == "NO_ANCHORS" and empty["reason"] == "no_resolved_anchors"
          and empty["entities"] == [] and empty["facts"] == [] and not empty["truncated"]
          and "ontology_context_error" not in update)
    update, _ = context_for()
    check("a constraint without mentions is NO_ANCHORS too",
          update["ontology_contexts"][0]["status"] == "NO_ANCHORS")

    # 14. budgets
    tight = OntologyContextAgent(max_entities=5, max_facts=4)
    _, limited = context_for(resolved("C1.M1", "book", "Book"), resolved("C1.M2", "author", "author"), agent=tight)
    check("budgets: truncated, limits respected, omissions counted",
          limited["truncated"] and len(limited["entities"]) <= 5 and len(limited["facts"]) <= 4
          and limited["truncation"]["omitted_facts"] > 0 and limited["truncation"]["omitted_entities"] > 0)
    check("every IRI a kept fact names is an entity of the context",
          all(_shared.fact_iris(f) <= {e["iri"] for e in ctx["entities"]}
              for ctx in (limited, context, classes, novel) for f in ctx["facts"]))
    one_hop = OntologyContextAgent(max_hops=1)
    _, near = context_for(resolved("C1.M1", "novel", "Novel"), agent=one_hop)
    check("max_hops=1: only the anchor's own facts, nothing read from its neighbours",
          {f["distance"] for f in near["facts"]} == {0} and entity(near, "Work") is None)

    # 15. determinism across independently parsed graphs (different blank nodes)
    first = context_for(resolved("C1.M1", "book", "Book"), resolved("C1.M2", "writer", "Writer"))[0]
    second = context_for(resolved("C1.M1", "book", "Book"), resolved("C1.M2", "writer", "Writer"))[0]
    check("two runs over two parses of the ontology are deeply equal", first == second)

    # 16. no blank-node identity
    graph = parse_ontology_graph(ONTOLOGY, "ontology.ttl")
    everything = {"ontology_contexts": [
        context_for(resolved("C1.M1", "book", "Book"), resolved("C1.M2", "author", "author"), graph=graph)[1],
        context_for(resolved("C2.M1", "agent", "Agent"), resolved("C2.M2", "writer", "Writer"),
                    resolved("C2.M3", "keeper", "keeper"), cid="C2", graph=graph)[1]]}
    dumped = json.dumps(everything)
    bnodes = {str(node) for triple in graph for node in triple if isinstance(node, BNode)}
    check("no blank-node id, '_:' or rdf:first/rest reaches the IR",
          bnodes and not any(b in dumped for b in bnodes) and "_:" not in dumped
          and "rdf-syntax-ns#first" not in dumped and "rdf-syntax-ns#rest" not in dumped
          and "blank node" not in dumped)
    check("one context per constraint, fact ids restart per constraint",
          [c["constraint_id"] for c in everything["ontology_contexts"]] == ["C1", "C2"]
          and everything["ontology_contexts"][1]["facts"][0]["fact_id"] == "C2.F1")

    # traceability: every fact is a triple of the graph
    all_facts = [f for c in everything["ontology_contexts"] for f in c["facts"]]
    check(f"every fact ({len(all_facts)}) is justified by a triple of the original graph",
          all_facts and all(traceable(graph, f) for f in all_facts))

    # operational errors
    update = OntologyContextAgent()({"constraints": [], "ontology_linking_results": [],
                                     "ontology_target_selections": []})
    check("a view without its constraint, linking result, selection or graph -> ontology_context_error "
          "(missing_input)", update["ontology_context_error"]["type"] == "missing_input"
          and update["ontology_contexts"] == [])
    foreign = view("C1", [resolved("C1.M1", "book", "Book")], parse_ontology_graph(ONTOLOGY, "ontology.ttl"))
    foreign["ontology_target_selections"][0]["selection"]["link_ids"] = ["L:C1.M9#1"]
    check("a target selection that is not the linking result's -> inconsistent_input",
          OntologyContextAgent()(foreign)["ontology_context_error"]["type"] == "inconsistent_input")
    original = ontology_context.retrieve_constraint_context
    ontology_context.retrieve_constraint_context = lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("graph store closed"))
    try:
        update, _ = context_for(resolved("C1.M1", "book", "Book"))
    finally:
        ontology_context.retrieve_constraint_context = original
    check("a traversal failure -> ontology_context_error (traversal), no contexts",
          update == {"ontology_contexts": [], "ontology_context_error": {
              "type": "traversal", "message": "RuntimeError: graph store closed", "constraint_id": "C1"}})

    # no model, no embeddings
    called = set()
    for function in (OntologyContextAgent, context_retrieval.retrieve_context, context_retrieval.retrieve_constraint_context):
        for node in ast.walk(ast.parse(inspect.getsource(function).strip())):
            if isinstance(node, ast.Call):
                target = node.func
                called.add(target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", ""))
    module_imports = {node.module for module in (ontology_context, context_retrieval)
                      for node in ast.walk(ast.parse(open(module.__file__).read())) if isinstance(node, ast.ImportFrom)}
    check("the context agent calls no model and no embedding function",
          not called & {"invoke", "rank_semantic", "prepare_embeddings", "embedding_status", "semantic_ranker"}
          and not any((m == "text2shacl.inference" or m.startswith(("text2shacl.inference.providers", "text2shacl.inference.context", "text2shacl.inference.models", "text2shacl.inference.policy", "text2shacl.inference.rate_limit"))) for m in module_imports))

    import text2shacl.ontology as ontology
    users = (context_retrieval,)
    sources = [open(module.__file__).read() for module in users]
    check("graph primitives have one implementation, in text2shacl.ontology, used by the retrieval engine",
          all(getattr(module, name) is getattr(ontology, name) for module in users
              for name in ("DOMAIN_PREDICATES", "RANGE_PREDICATES", "rdf_list_members", "hierarchy_closure"))
          and not any("Collection(" in source or "transitive_objects" in source for source in sources)
          and all("rdf_list_members(" in source and "hierarchy_closure(" in source for source in sources))

    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
