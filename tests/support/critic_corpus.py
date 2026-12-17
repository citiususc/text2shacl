"""The model-free Direct Critic corpus (hand-authored test data; production never reads it — a guard checks).

One genuine, /18-admissible Direct constraint per current Direct feature (``DIRECT_FEATURES``), each with:

* the upstream records the pipeline writes (``pipeline_fixtures.upstream``): links, target selection, context and
  grounding input; a DIRECT_SYNTHESIS_REQUIRED grounding carrying its admitted reason (feature + local phrase);
* ``cases``: the behavioural cases a Critic's case phase would write FROM THE DECIDED MEANING (scripted, never a
  model), with their expected outcomes;
* ``valid``: a semantically adequate hand-written SHACL-SPARQL query and its interpretation;
* ``defects``: hand-written queries that omit the key unsupported feature, implement it with a wrong
  polarity / boundary / direction, or add a constraint the meaning does not state — each with the case ids that must
  fail on it (``failing``) when the Critic's cases are run on it with pySHACL.

Every artifact goes through the REAL Direct Synthesizer preflight (scripted reply) and the REAL Constraint Validator
(it must be VALID and STRUCTURALLY_VERIFIED, i.e. reach the Critic); the Critic's cases run on it through the REAL
``ConstraintCriticAgent`` with scripted replies.

What this corpus can prove: the Critic receives the right authority, its schema can express the defect, scripted
valid findings are admitted and the pipeline reacts to them. What it cannot prove: that a real model writes these
cases or finds these defects (no model is called).
"""

import json
import re

from langchain_core.messages import AIMessage

from text2shacl.workflows import GenerationRequest, RequestedTarget
from text2shacl.generation.critic.agent import ConstraintCriticAgent
from text2shacl.generation.validation.validator import ConstraintValidatorAgent
from text2shacl.generation.direct_sparql.synthesizer import DirectSparqlSynthesizerAgent
from text2shacl.ontology import parse_ontology_graph
from tests.support.pipeline_fixtures import explicit_focus, upstream

EX = "http://example.org/c20#"
XSD = "http://www.w3.org/2001/XMLSchema#"
INT = f"<{XSD}integer>"
NS = "http://example.org/shapes/"
FEATURES = ("QUALIFIED_VALUE_COUNT", "AGGREGATE", "ARITHMETIC", "CROSS_NODE_COMPARISON", "PATH_CLOSURE",
            "STRING_RELATION", "CHECK_DIGIT")
# Defect kinds: what the artifact gets wrong about the admitted feature (or adds to it).
DEFECT_KINDS = ("OMISSION", "POLARITY", "BOUNDARY", "DIRECTION", "CONSTANT_FOR_VALUE", "FIXED_LENGTH",
                "LOCAL_FOR_GLOBAL", "EXTRA_CONSTRAINT")

ONTOLOGY = """@prefix ex: <http://example.org/c20#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
ex:Book a owl:Class .
ex:Person a owl:Class .
ex:Rectangle a owl:Class .
ex:Category a owl:Class .
ex:Domain a owl:Class .
ex:Concept a owl:Class .
ex:Card a owl:Class .
ex:Shipment a owl:Class .
ex:Parcel a owl:Class .
ex:parcel a owl:ObjectProperty ; rdfs:domain ex:Shipment ; rdfs:range ex:Parcel .
ex:weight a owl:DatatypeProperty ; rdfs:domain ex:Parcel ; rdfs:range xsd:integer .
ex:author a owl:ObjectProperty ; rdfs:domain ex:Book ; rdfs:range ex:Person .
ex:age a owl:DatatypeProperty ; rdfs:domain ex:Person ; rdfs:range xsd:integer .
ex:isbn a owl:DatatypeProperty ; rdfs:domain ex:Book ; rdfs:range xsd:string .
ex:width a owl:DatatypeProperty ; rdfs:domain ex:Rectangle ; rdfs:range xsd:integer .
ex:height a owl:DatatypeProperty ; rdfs:domain ex:Rectangle ; rdfs:range xsd:integer .
ex:area a owl:DatatypeProperty ; rdfs:domain ex:Rectangle ; rdfs:range xsd:integer .
ex:parent a owl:ObjectProperty ; rdfs:domain ex:Category ; rdfs:range ex:Category .
ex:label a owl:DatatypeProperty ; rdfs:domain ex:Concept ; rdfs:range xsd:string .
ex:code a owl:DatatypeProperty ; rdfs:domain ex:Concept ; rdfs:range xsd:string .
ex:cardNumber a owl:DatatypeProperty ; rdfs:domain ex:Card ; rdfs:range xsd:string .
"""
GRAPH = parse_ontology_graph(ONTOLOGY, "ontology.ttl")


# --- scripted models and replies -----------------------------------------------------------------------------------

class ScriptedModel:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def invoke(self, messages):
        self.calls.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return AIMessage(content=reply if isinstance(reply, str) else json.dumps(reply))


def t(subject, prop, obj):
    return {"subject": subject, "predicate_iri": EX + prop, "object": obj}


def node(name):
    return {"node": name}


def lit(lexical, datatype="INTEGER"):
    return {"literal": lexical, "datatype": datatype} if datatype else {"literal": lexical}


def case(case_id, expected, roles, triples, axes=("CONDITION_COVERAGE",)):
    return {"case_id": case_id, "description": case_id.replace("_", " "), "expected": expected, "roles": list(roles),
            "triples": list(triples), "axes": list(axes)}


def cases_reply(cases):
    return {"status": "CASES", "constraint_id": "C1", "cases": list(cases)}


AXES = ("TARGET", "PATHS", "VALUES", "DIRECTION", "QUANTIFICATION", "EXISTENCE", "VACUITY", "EQUALITY", "NEGATION",
        "LOGICAL_SCOPE", "ADDED_CONDITIONS", "CONDITION_COVERAGE")


def review_reply(**overrides):
    """Every axis MATCH except EQUALITY and NEGATION NOT_APPLICABLE; ``overrides``: axis name -> (verdict, detail)."""
    axes = {name: {"axis": name, "verdict": "MATCH", "detail": None} for name in AXES}
    axes["EQUALITY"] = {"axis": "EQUALITY", "verdict": "NOT_APPLICABLE", "detail": "no equality between values"}
    axes["NEGATION"] = {"axis": "NEGATION", "verdict": "NOT_APPLICABLE", "detail": "no negation"}
    for name, (verdict, detail) in overrides.items():
        axes[name] = {"axis": name, "verdict": verdict, "detail": detail}
    return {"status": "REVIEWED", "constraint_id": "C1", "axes": list(axes.values())}


def binding(role, *steps):
    return {"role": role, "path": [{"property_iri": EX + s.lstrip("^"), "inverse": s.startswith("^")} for s in steps],
            "meaning": role}


def interpretation(summary, target, bindings, quantification, existence, vacuity="NO_VALUE_VIOLATES",
                   equality="IDENTITY_NOT_APPLICABLE", notes=()):
    return {"semantic_summary": summary, "target_iri": EX + target, "path_bindings": list(bindings),
            "quantification": [{"role": r, "kind": k, "n": n, "detail": None} for r, k, n in quantification],
            "existence_conditions": [{"role": r, "requirement": q, "detail": None} for r, q in existence],
            "equality_semantics": {"kind": equality, "detail": None},
            "vacuity_semantics": {"kind": vacuity, "detail": None}, "implementation_notes": list(notes)}


# --- the upstream state --------------------------------------------------------------------------------------------

def K(text, local=None):
    return (text, "CLASS", EX + (local or text), ["class"])


def O(text, local=None):
    return (text, "PROPERTY", EX + (local or text), ["object_property"])


def D(text, local=None):
    return (text, "PROPERTY", EX + (local or text), ["datatype_property"])


def state(fx, *, reason=None, text=None):
    """The state the Direct Synthesizer reads for fixture ``fx``: the request (a configured CLASS target when
    ``fx["configured"]`` names one), the constraint, the upstream records and the DIRECT_SYNTHESIS_REQUIRED grounding
    with its admitted reason (``reason`` replaces it, e.g. to forge one)."""
    text = text or fx["text"]
    configured = fx.get("configured")
    target = RequestedTarget(iri=EX + configured, kind="CLASS") if configured else None
    request = GenerationRequest(constraint=text, ontology=ONTOLOGY, constraint_number="R20", domain_context=None,
                                options={"generation": {"shape_namespace": NS}}, target=target)
    records = upstream(text, fx["terms"], graph=GRAPH, request=request)
    mentions = {link["uri"]: link["mention_id"]
                for link in records["ontology_linking_results"][0]["links"] if link["outcome"] == "linked"}
    focus = explicit_focus(records)
    properties = [EX + p for p in fx["properties"]]
    entities = [EX + e for e in fx.get("entities", ())]
    mention_ids = sorted(mentions[iri] for iri in (*properties, *entities) if iri in mentions)
    expression = {"kind": "COMPLEX_CONDITION", "condition_text": fx["condition"], "mentioned_entities": entities,
                  "mentioned_properties": properties, "mention_ids": mention_ids, "supporting_fact_ids": []}
    if fx.get("values"):
        expression["values"] = [{"lexical_form": v, "datatype": d} for v, d in fx["values"]]
    meaning = {"constraint_id": "C1", "focus": focus, "expression": expression,
               "provenance": {"entity_iris": sorted({focus["entity_iri"], *entities, *properties}),
                              "mention_ids": sorted({*([focus["mention_id"]] if focus["mention_id"] else []),
                                                     *mention_ids}),
                              "fact_ids": []}}
    grounding = {"constraint_id": "C1", "status": "DIRECT_SYNTHESIS_REQUIRED", "semantic_constraint": meaning,
                 "registry_classification": None, "retrieval_request": None,
                 "reason": reason if reason is not None else
                 {"reason_code": "unsupported_semantics", "detail": None, "feature": fx["feature"],
                  "phrase": fx["phrase"]}}
    return {"request": request,
            "constraints": [{"constraint_id": "C1", "source_requirement": text, "text": text, "logical_operator": None}],
            "ontology_graph": GRAPH, **records, "semantic_groundings": [grounding],
            "constraint_plans": [{"constraint_id": "C1", "status": "SKIPPED", "plan": None,
                                  "skip_reason": "direct_synthesis_required"}]}


def used_iris(query):
    return sorted(set(re.findall(r"<([^<>\s]+)>", query)) - {"SV1"})


def synthesized(base, query, interp):
    """The Direct Synthesizer (scripted reply) and the Validator on ``query``: the state the Critic reads."""
    reply = {"status": "GENERATED", "constraint_id": "C1", "select_query": query, "interpretation": interp,
             "used_iris": used_iris(query), "supporting_fact_ids": [], "assumptions": []}
    after = {**base, **DirectSparqlSynthesizerAgent(ScriptedModel(reply))(base)}
    return {**after, **ConstraintValidatorAgent()(after)}


def critique(st, case_replies, review_replies=(), **agent_options):
    case_model, review_model = ScriptedModel(*case_replies), ScriptedModel(*review_replies)
    update = ConstraintCriticAgent(case_model, review_model, **agent_options)(st)
    return update, case_model, review_model


def authors(*ages):
    triples = []
    for n, age in enumerate(ages, 1):
        triples += [t("focus", "author", node(f"a{n}")), t(f"a{n}", "age", lit(str(age)))]
    return triples


def _adult(var):
    return f'?{var} <{EX}age> ?g_{var} . FILTER(isNumeric(?g_{var}) && ?g_{var} > "18"^^{INT})'


# --- QUALIFIED_VALUE_COUNT ------------------------------------------------------------------------------------------

QVC_PHRASE = "more than one author whose age is over 18"
QVC = {
    "id": "qvc-more-than-one-adult", "feature": "QUALIFIED_VALUE_COUNT",
    "text": "Every Book must have more than one author whose age is over 18; younger authors are allowed.",
    "phrase": QVC_PHRASE, "terms": [K("Book"), O("author"), D("age")], "configured": None,
    "properties": ("author", "age"), "values": (("18", "INTEGER"),),
    "condition": "More than one author of the book has an age over 18; younger authors are allowed.",
    "interpretation": interpretation(
        "A Book conforms when at least two distinct authors are older than 18.", "Book",
        [binding("author", "author"), binding("author_age", "author", "age")],
        [("author", "AT_LEAST_N", 2)], [("author", "MUST_EXIST")]),
    "cases": [
        case("no_authors", "SHOULD_VIOLATE", ["ABSENCE"], [], ["EXISTENCE", "VACUITY"]),
        case("two_adults", "SHOULD_CONFORM", ["SATISFYING"], authors(20, 30), ["QUANTIFICATION"]),
        case("one_adult", "SHOULD_VIOLATE", ["VIOLATING", "BOUNDARY"], authors(20), ["QUANTIFICATION"]),
        case("two_adults_and_minor", "SHOULD_CONFORM", ["DISCRIMINATING", "MIXED"], authors(20, 30, 10),
             ["ADDED_CONDITIONS"]),
        case("one_adult_one_minor", "SHOULD_VIOLATE", ["DISCRIMINATING"], authors(20, 10), ["CONDITION_COVERAGE"]),
        case("adult_and_exactly_18", "SHOULD_VIOLATE", ["BOUNDARY"], authors(20, 18), ["VALUES", "DIRECTION"]),
    ],
    "valid": (f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{EX}author> ?a1 . {_adult('a1')} "
              f"$this <{EX}author> ?a2 . {_adult('a2')} FILTER(!sameTerm(?a1, ?a2)) }} }}"),
    "defects": [
        {"id": "qvc-qualifier-dropped", "kind": "OMISSION",
         "query": (f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{EX}author> ?a1 . ?a1 <{EX}age> ?g1 . "
                   f"$this <{EX}author> ?a2 . ?a2 <{EX}age> ?g2 . FILTER(!sameTerm(?a1, ?a2)) }} }}"),
         "failing": ["one_adult_one_minor", "adult_and_exactly_18"]},
        # Dropping a decided term is caught deterministically, before any Critic (the validator's decided terms).
        {"id": "qvc-age-term-dropped", "kind": "OMISSION", "deterministic": "decided_terms_covered",
         "query": (f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{EX}author> ?a1 . "
                   f"$this <{EX}author> ?a2 . FILTER(!sameTerm(?a1, ?a2)) }} }}"),
         "interpretation": interpretation(
             "A Book conforms when it has at least two distinct authors.", "Book", [binding("author", "author")],
             [("author", "AT_LEAST_N", 2)], [("author", "MUST_EXIST")]),
         "failing": []},
        {"id": "qvc-at-least-one", "kind": "BOUNDARY",
         "query": f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{EX}author> ?a1 . {_adult('a1')} }} }}",
         "failing": ["one_adult", "one_adult_one_minor", "adult_and_exactly_18"]},
        {"id": "qvc-age-at-least-18", "kind": "BOUNDARY",
         "query": (f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{EX}author> ?a1 . ?a1 <{EX}age> ?g1 . "
                   f'FILTER(isNumeric(?g1) && ?g1 >= "18"^^{INT}) $this <{EX}author> ?a2 . ?a2 <{EX}age> ?g2 . '
                   f'FILTER(isNumeric(?g2) && ?g2 >= "18"^^{INT}) FILTER(!sameTerm(?a1, ?a2)) }} }}'),
         "failing": ["adult_and_exactly_18"]},
        {"id": "qvc-also-all-adults", "kind": "EXTRA_CONSTRAINT",
         "query": (f"SELECT DISTINCT $this WHERE {{ {{ FILTER NOT EXISTS {{ $this <{EX}author> ?a1 . {_adult('a1')} "
                   f"$this <{EX}author> ?a2 . {_adult('a2')} FILTER(!sameTerm(?a1, ?a2)) }} }} UNION "
                   f"{{ $this <{EX}author> ?m . FILTER NOT EXISTS {{ {_adult('m')} }} }} }}"),
         "failing": ["two_adults_and_minor"]},
    ],
}

# --- AGGREGATE -----------------------------------------------------------------------------------------------------

def parcels(*weights):
    return [triple for i, weight in enumerate(weights)
            for triple in (t("focus", "parcel", node(f"p{i}")), t(f"p{i}", "weight", lit(str(weight))))]


def aggregate_query(operator):
    # Sum the values on distinct parcel nodes; equal weights still contribute separately.
    return (f"SELECT DISTINCT $this WHERE {{ {{ SELECT $this (SUM(?w) AS ?total) WHERE {{ "
            f"$this <{EX}parcel> ?p . ?p <{EX}weight> ?w . }} GROUP BY $this }} FILTER(?total {operator} 30) }}")


AGGREGATE = {
    "id": "aggregate-summed-parcel-weights", "feature": "AGGREGATE",
    "text": "The summed weights of the parcels must be at most 30.",
    "phrase": "The summed weights of the parcels", "configured": "Shipment",
    "terms": [D("weights", "weight"), O("parcels", "parcel")], "properties": ("parcel", "weight"),
    "values": (("30", "INTEGER"),),
    "condition": "The summed weights of the parcels must be at most 30; the empty sum conforms.",
    "interpretation": interpretation(
        "Sum the weights of the shipment's parcels, including repeated equal weights; the sum must not exceed 30.",
        "Shipment", [binding("parcel", "parcel"), binding("weight", "parcel", "weight")],
        [("weight", "AGGREGATE", None)], [("parcel", "MAY_BE_ABSENT"), ("weight", "MAY_BE_ABSENT")],
        vacuity="VACUOUSLY_SATISFIED"),
    "cases": [
        case("no_parcels", "SHOULD_CONFORM", ["ABSENCE"], [], ["VACUITY"]),
        case("sum_below", "SHOULD_CONFORM", ["SATISFYING"], parcels(10, 15)),
        case("sum_above", "SHOULD_VIOLATE", ["VIOLATING", "DISCRIMINATING"], parcels(20, 20)),
        case("sum_exactly_30", "SHOULD_CONFORM", ["BOUNDARY"], parcels(30), ["VALUES"]),
        case("offset_weights", "SHOULD_CONFORM", ["DISCRIMINATING"], parcels(-5, 34), ["ADDED_CONDITIONS"]),
    ],
    "valid": aggregate_query(">"),
    "defects": [
        {"id": "aggregate-each-weight", "kind": "OMISSION",
         "query": (f"SELECT DISTINCT $this WHERE {{ $this <{EX}parcel> ?p . ?p <{EX}weight> ?w . "
                   "FILTER(?w > 30) }"), "failing": ["sum_above", "offset_weights"]},
        {"id": "aggregate-strict-limit", "kind": "BOUNDARY", "query": aggregate_query(">="),
         "failing": ["sum_exactly_30"]},
        {"id": "aggregate-positive-weights", "kind": "EXTRA_CONSTRAINT",
         "query": aggregate_query(">").replace("WHERE {", "WHERE { {", 1)[:-1] +
                  f"}} UNION {{ $this <{EX}parcel> ?p . ?p <{EX}weight> ?w . FILTER(?w < -?w) }} }}",
         "failing": ["offset_weights"]},
    ],
}


# --- ARITHMETIC ----------------------------------------------------------------------------------------------------

def rectangle(width, height, area):
    return [t("focus", p, lit(str(v))) for p, v in zip(("width", "height", "area"), (width, height, area))]


RECTANGLE_VALUES = f"$this <{EX}width> ?w ; <{EX}height> ?h ; <{EX}area> ?a . "
ARITHMETIC = {
    "id": "arithmetic-rectangle-area", "feature": "ARITHMETIC",
    "text": "The width times the height must equal the area.",
    "phrase": "width times the height", "configured": "Rectangle",
    "terms": [D("width"), D("height"), D("area")], "properties": ("width", "height", "area"),
    "condition": "For each present width, height and area, width times height must equal area; absence conforms.",
    "interpretation": interpretation(
        "Every combination of present width, height and area must satisfy width times height equals area.",
        "Rectangle", [binding(p, p) for p in ("width", "height", "area")],
        [(p, "FORALL", None) for p in ("width", "height", "area")],
        [(p, "MAY_BE_ABSENT") for p in ("width", "height", "area")],
        vacuity="VACUOUSLY_SATISFIED", equality="SPARQL_VALUE"),
    "cases": [
        case("no_dimensions", "SHOULD_CONFORM", ["ABSENCE"], [], ["VACUITY"]),
        case("product_area", "SHOULD_CONFORM", ["SATISFYING"], rectangle(2, 3, 6)),
        case("sum_is_not_product", "SHOULD_VIOLATE", ["VIOLATING", "DISCRIMINATING"], rectangle(2, 3, 5)),
        case("negative_product", "SHOULD_CONFORM", ["DISCRIMINATING"], rectangle(-2, 3, -6), ["ADDED_CONDITIONS"]),
        case("zero_product", "SHOULD_CONFORM", ["DISCRIMINATING"], rectangle(0, 3, 0), ["ADDED_CONDITIONS"]),
        case("missing_area", "SHOULD_CONFORM", ["ABSENCE"], rectangle(2, 3, 6)[:2], ["EXISTENCE"]),
    ],
    "valid": f"SELECT DISTINCT $this WHERE {{ {RECTANGLE_VALUES} FILTER(?w * ?h != ?a) }}",
    "defects": [
        {"id": "arithmetic-addition", "kind": "OMISSION",
         "query": f"SELECT DISTINCT $this WHERE {{ {RECTANGLE_VALUES} FILTER(?w + ?h != ?a) }}",
         "failing": ["product_area", "sum_is_not_product", "negative_product", "zero_product"]},
        {"id": "arithmetic-equality-violates", "kind": "POLARITY",
         "query": f"SELECT DISTINCT $this WHERE {{ {RECTANGLE_VALUES} FILTER(?w * ?h = ?a) }}",
         "failing": ["product_area", "sum_is_not_product", "negative_product", "zero_product"]},
        {"id": "arithmetic-positive-width", "kind": "EXTRA_CONSTRAINT",
         "query": f"SELECT DISTINCT $this WHERE {{ {RECTANGLE_VALUES} FILTER(?w * ?h != ?a || ?w <= -?w) }}",
         "failing": ["negative_product", "zero_product"]},
    ],
}


# --- CROSS_NODE_COMPARISON -----------------------------------------------------------------------------------------

RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"


def typed(subject, klass):
    return {"subject": subject, "predicate_iri": RDF_TYPE, "object": {"iri": EX + klass}}


def isbn(subject, value):
    return t(subject, "isbn", lit(value, "STRING"))


GLOBAL_ISBN = (f"$this <{EX}isbn> ?v . ?other <{RDF_TYPE}> <{EX}Book> ; <{EX}isbn> ?v . "
               "FILTER(!sameTerm($this, ?other))")
CROSS_NODE_COMPARISON = {
    "id": "cross-node-isbn-unique", "feature": "CROSS_NODE_COMPARISON",
    "text": "Every ISBN must be unique across all books.", "phrase": "unique across all books",
    "configured": "Book", "terms": [D("ISBN", "isbn"), K("books", "Book")],
    "properties": ("isbn",), "entities": ("Book",),
    "condition": "No ISBN value of a book may be shared by a different book; missing ISBNs and multiple unique ISBNs conform.",
    "interpretation": interpretation(
        "Each ISBN on the focus book is distinct from the ISBNs on every other Book, regardless of local cardinality.",
        "Book", [binding("isbn", "isbn")], [("isbn", "FORALL", None)], [("isbn", "MAY_BE_ABSENT")],
        vacuity="VACUOUSLY_SATISFIED", equality="RDF_TERM"),
    "cases": [
        case("no_isbn", "SHOULD_CONFORM", ["ABSENCE"], [], ["VACUITY"]),
        case("single_isbn", "SHOULD_CONFORM", ["SATISFYING"], [isbn("focus", "123")]),
        case("shared_isbn", "SHOULD_VIOLATE", ["VIOLATING"],
             [isbn("focus", "123"), typed("other", "Book"), isbn("other", "123")]),
        case("different_isbns", "SHOULD_CONFORM", ["DISCRIMINATING"],
             [isbn("focus", "123"), typed("other", "Book"), isbn("other", "456")]),
        case("multiple_unique_isbns", "SHOULD_CONFORM", ["DISCRIMINATING"],
             [isbn("focus", "123"), isbn("focus", "456")], ["QUANTIFICATION"]),
        case("nonbook_collision", "SHOULD_CONFORM", ["DISCRIMINATING"],
             [isbn("focus", "123"), isbn("other", "123")], ["TARGET"]),
    ],
    "valid": f"SELECT DISTINCT $this WHERE {{ {GLOBAL_ISBN} }}",
    "defects": [
        {"id": "isbn-local-cardinality", "kind": "LOCAL_FOR_GLOBAL",
         "query": (f"SELECT DISTINCT $this WHERE {{ $this <{EX}isbn> ?v, ?w . "
                   "FILTER(!sameTerm(?v, ?w)) }"),
         "failing": ["shared_isbn", "multiple_unique_isbns"]},
        {"id": "isbn-global-omitted", "kind": "OMISSION",
         "query": (f"SELECT DISTINCT $this WHERE {{ $this <{EX}isbn> ?v . "
                   "FILTER(!isLiteral(?v)) }"), "failing": ["shared_isbn"]},
        {"id": "isbn-requires-value", "kind": "EXTRA_CONSTRAINT",
         "query": (f"SELECT DISTINCT $this WHERE {{ {{ {GLOBAL_ISBN} }} UNION "
                   f"{{ FILTER NOT EXISTS {{ $this <{EX}isbn> ?v }} }} }}"), "failing": ["no_isbn"]},
        {"id": "isbn-distinct-values-violate", "kind": "POLARITY",
         "query": (f"SELECT DISTINCT $this WHERE {{ $this <{EX}isbn> ?v . "
                   f"?other <{RDF_TYPE}> <{EX}Book> ; <{EX}isbn> ?w . "
                   "FILTER(!sameTerm($this, ?other) && !sameTerm(?v, ?w)) }"),
         "failing": ["shared_isbn", "different_isbns"]},
    ],
}


# --- PATH_CLOSURE --------------------------------------------------------------------------------------------------

def closure_query(path):
    return (f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this {path} ?d . "
            f"?d <{RDF_TYPE}> <{EX}Domain> . }} }}")


PATH_CLOSURE = {
    "id": "path-category-domain", "feature": "PATH_CLOSURE",
    "text": "Every Category must reach a Domain through one or more parent links.",
    "phrase": "through one or more parent links", "configured": None,
    "terms": [K("Category"), K("Domain"), O("parent")], "properties": ("parent",), "entities": ("Domain",),
    "condition": "Every Category must reach a Domain through one or more parent links, following the forward direction.",
    "interpretation": interpretation(
        "A Category must have a nonempty forward parent path to a node typed Domain.", "Category",
        [binding("parent", "parent")], [("parent", "EXISTS", None)], [("parent", "MUST_EXIST")],
        notes=("The parent binding is repeated transitively, with a nonempty path.",)),
    "cases": [
        case("no_parent", "SHOULD_VIOLATE", ["ABSENCE"], [], ["EXISTENCE"]),
        case("direct_domain", "SHOULD_CONFORM", ["SATISFYING", "BOUNDARY"],
             [t("focus", "parent", node("d")), typed("d", "Domain")], ["PATHS"]),
        case("two_links", "SHOULD_CONFORM", ["DISCRIMINATING"],
             [t("focus", "parent", node("mid")), t("mid", "parent", node("d")), typed("d", "Domain")], ["PATHS"]),
        case("wrong_destination", "SHOULD_VIOLATE", ["VIOLATING"],
             [t("focus", "parent", node("mid")), typed("mid", "Category")], ["TARGET"]),
        case("reverse_only", "SHOULD_VIOLATE", ["DISCRIMINATING"],
             [t("d", "parent", node("focus")), typed("d", "Domain")], ["DIRECTION"]),
        case("domain_with_parent", "SHOULD_CONFORM", ["DISCRIMINATING"],
             [t("focus", "parent", node("d")), typed("d", "Domain"), t("d", "parent", node("tail"))],
             ["ADDED_CONDITIONS"]),
        case("zero_links", "SHOULD_VIOLATE", ["BOUNDARY", "DISCRIMINATING"], [typed("focus", "Domain")], ["PATHS"]),
    ],
    "valid": closure_query(f"<{EX}parent>+"),
    "defects": [
        {"id": "path-single-edge", "kind": "FIXED_LENGTH", "query": closure_query(f"<{EX}parent>"),
         "failing": ["two_links"]},
        {"id": "path-reversed", "kind": "DIRECTION", "query": closure_query(f"^<{EX}parent>+"),
         "failing": ["direct_domain", "two_links", "reverse_only", "domain_with_parent"]},
        {"id": "path-allows-zero", "kind": "BOUNDARY", "query": closure_query(f"<{EX}parent>*"),
         "failing": ["zero_links"]},
        {"id": "path-domain-must-be-leaf", "kind": "EXTRA_CONSTRAINT",
         "query": (f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{EX}parent>+ ?d . "
                   f"?d <{RDF_TYPE}> <{EX}Domain> . FILTER NOT EXISTS {{ ?d <{EX}parent> ?tail }} }} }}"),
         "failing": ["domain_with_parent"]},
    ],
}


# --- STRING_RELATION -----------------------------------------------------------------------------------------------

def labelled(label, code):
    return [t("focus", "label", lit(label, "STRING")), t("focus", "code", lit(code, "STRING"))]


STRING_VALUES = f"$this <{EX}label> ?label ; <{EX}code> ?code . "
STRING_RELATION = {
    "id": "string-label-code-prefix", "feature": "STRING_RELATION",
    "text": "The label must begin with the value of the code.", "phrase": "begin with the value of the code",
    "configured": "Concept", "terms": [D("label"), D("code")], "properties": ("label", "code"),
    "condition": "Every present label must begin with the value of each present code, case sensitively; absence conforms.",
    "interpretation": interpretation(
        "Compare label and code values case sensitively using a prefix relation; no existence or extra suffix is required.",
        "Concept", [binding("label", "label"), binding("code", "code")],
        [("label", "FORALL", None), ("code", "FORALL", None)],
        [("label", "MAY_BE_ABSENT"), ("code", "MAY_BE_ABSENT")], vacuity="VACUOUSLY_SATISFIED"),
    "cases": [
        case("no_strings", "SHOULD_CONFORM", ["ABSENCE"], [], ["VACUITY"]),
        case("prefix_value", "SHOULD_CONFORM", ["SATISFYING"], labelled("ABC-tail", "ABC")),
        case("suffix_only", "SHOULD_VIOLATE", ["VIOLATING"], labelled("tail-ABC", "ABC")),
        case("constant_code", "SHOULD_VIOLATE", ["DISCRIMINATING"], labelled("code-tail", "ABC"), ["VALUES"]),
        case("case_mismatch", "SHOULD_VIOLATE", ["DISCRIMINATING"], labelled("abc-tail", "ABC")),
        case("empty_code", "SHOULD_CONFORM", ["DISCRIMINATING"], labelled("anything", "")),
        case("longer_code", "SHOULD_VIOLATE", ["DISCRIMINATING"], labelled("AB", "ABC"), ["DIRECTION"]),
        case("equal_strings", "SHOULD_CONFORM", ["DISCRIMINATING"], labelled("ABC", "ABC"), ["ADDED_CONDITIONS"]),
    ],
    "valid": f"SELECT DISTINCT $this WHERE {{ {STRING_VALUES} FILTER(!STRSTARTS(STR(?label), STR(?code))) }}",
    "defects": [
        {"id": "string-literal-code", "kind": "CONSTANT_FOR_VALUE",
         "query": f'SELECT DISTINCT $this WHERE {{ {STRING_VALUES} FILTER(!STRSTARTS(STR(?label), "code")) }}',
         "failing": ["prefix_value", "constant_code", "empty_code", "equal_strings"]},
        {"id": "string-reversed-prefix", "kind": "DIRECTION",
         "query": f"SELECT DISTINCT $this WHERE {{ {STRING_VALUES} FILTER(!STRSTARTS(STR(?code), STR(?label))) }}",
         "failing": ["prefix_value", "empty_code", "longer_code"]},
        {"id": "string-requires-suffix", "kind": "EXTRA_CONSTRAINT",
         "query": (f"SELECT DISTINCT $this WHERE {{ {STRING_VALUES} "
                   "FILTER(!STRSTARTS(STR(?label), STR(?code)) || STRLEN(STR(?label)) <= STRLEN(STR(?code))) }"),
         "failing": ["equal_strings"]},
    ],
}


# --- CHECK_DIGIT ---------------------------------------------------------------------------------------------------

def luhn_query(*, reversed_doubling=False, no_leading_zero=False):
    """Unroll Luhn for identifiers of 2..16 digits, indexing from the right.

    Missing positions contribute zero. The lexical guard also catches non-digits before numeric casts can fail.
    SPARQL has no modulo operator, so use the remainder after division by ten.
    """
    digits = []
    for offset in range(16):
        digits.append(f"BIND(IF(STRLEN(STR(?number)) > {offset}, "
                      f"<{XSD}integer>(SUBSTR(STR(?number), STRLEN(STR(?number)) - {offset}, 1)), 0) AS ?d{offset})")
        double = offset % 2 == (0 if reversed_doubling else 1)
        value = f"IF(?d{offset} > 4, 2 * ?d{offset} - 9, 2 * ?d{offset})" if double else f"?d{offset}"
        digits.append(f"BIND({value} AS ?v{offset})")
    extra = ' || STRSTARTS(STR(?number), "0")' if no_leading_zero else ""
    return (f"SELECT DISTINCT $this WHERE {{ {{ $this <{EX}cardNumber> ?number . "
            'FILTER(!REGEX(STR(?number), "^[0-9]{2,16}$")) } UNION ' +
            f'{{ $this <{EX}cardNumber> ?number . FILTER(REGEX(STR(?number), "^[0-9]{{2,16}}$")) ' + " ".join(digits) +
            " BIND(" + " + ".join(f"?v{i}" for i in range(16)) + " AS ?total) " +
            f"FILTER(?total - 10 * FLOOR(?total / 10) != 0{extra}) }} }}")


def card_number(value):
    return [t("focus", "cardNumber", lit(value, "STRING"))]


CHECK_DIGIT = {
    "id": "check-digit-luhn", "feature": "CHECK_DIGIT",
    "text": "The card number must satisfy the Luhn checksum.", "phrase": "satisfy the Luhn checksum",
    "configured": "Card", "terms": [D("card number", "cardNumber")], "properties": ("cardNumber",),
    # Decided constants of the named algorithm and its bounded identifier representation: right-hand offsets,
    # digit doubling/carry and decimal remainder. They are evidence in the upstream meaning, not reply assumptions.
    # A CORPUS DEVICE, not a decided meaning a grounder would write: the Direct Synthesizer's preflight
    # (query_literals_accounted) accepts a query literal only when the requirement text or the decided meaning supplies
    # it, and a Luhn implementation needs digit positions and its own constants. Listing them here lets the hand-written
    # artifact reach the Critic. finding (Direct synthesis, not Critic): a genuine CHECK_DIGIT artifact cannot
    # pass that preflight from the requirement alone — deferred to the Direct synthesis contract.
    "values": tuple((str(i), "INTEGER") for i in range(16)) + (("^[0-9]{2,16}$", "STRING"),),
    "condition": "Each present card number must satisfy the Luhn checksum; non-digit strings violate and absence conforms.",
    "interpretation": interpretation(
        "Each present card number must be a digit string satisfying Luhn, doubling alternate digits from the right.",
        "Card", [binding("cardNumber", "cardNumber")], [("cardNumber", "FORALL", None)],
        [("cardNumber", "MAY_BE_ABSENT")], vacuity="VACUOUSLY_SATISFIED",
        notes=("This corpus exercises identifiers of 2..16 digits; invalid lexical forms violate.",)),
    "cases": [
        case("no_number", "SHOULD_CONFORM", ["ABSENCE"], [], ["VACUITY"]),
        case("short_valid", "SHOULD_CONFORM", ["SATISFYING", "BOUNDARY"], card_number("18")),
        case("long_valid", "SHOULD_CONFORM", ["BOUNDARY", "DISCRIMINATING"], card_number("0000000000000000")),
        case("bad_checksum", "SHOULD_VIOLATE", ["VIOLATING", "DISCRIMINATING"], card_number("19")),
        case("nondigit", "SHOULD_VIOLATE", ["VIOLATING"], card_number("1x")),
        case("doubling_with_carry", "SHOULD_CONFORM", ["DISCRIMINATING"], card_number("59")),
        case("odd_length", "SHOULD_CONFORM", ["DISCRIMINATING"], card_number("109")),
    ],
    "valid": luhn_query(),
    "defects": [
        {"id": "luhn-numeric-only", "kind": "OMISSION",
         "query": (f"SELECT DISTINCT $this WHERE {{ $this <{EX}cardNumber> ?number . "
                   'FILTER(!REGEX(STR(?number), "^[0-9]{2,16}$")) }'), "failing": ["bad_checksum"]},
        {"id": "luhn-wrong-parity", "kind": "DIRECTION", "query": luhn_query(reversed_doubling=True),
         "failing": ["short_valid", "bad_checksum", "doubling_with_carry", "odd_length"]},
        {"id": "luhn-no-leading-zero", "kind": "EXTRA_CONSTRAINT", "query": luhn_query(no_leading_zero=True),
         "failing": ["long_valid"]},
    ],
}


FIXTURES = [QVC, AGGREGATE, ARITHMETIC, CROSS_NODE_COMPARISON, PATH_CLOSURE, STRING_RELATION, CHECK_DIGIT]
BY_FEATURE = {fx["feature"]: fx for fx in FIXTURES}
