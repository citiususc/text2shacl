"""The model-free Corrector corpus (hand-authored test data; production never reads it — a guard checks).

Two halves, one per semantic authority:

* STRUCTURED (``STRUCTURED``): a GROUNDED Semantic IR per family (CARDINALITY, DATATYPE incl. LANG_STRING, NODE_KIND,
  CLOSED, EVERY_VALUE, COMPARISON, LOGICAL, path COMPARISON), forced to removed structured synthesis by the planner's test seam
  (``selection = removed route``). ``bad``: a deliberately broken implementation of the IR (it passes the
  synthesizer's preflight and fails the IR's oracle); ``good``: a faithful one (the scripted Corrector reply);
  ``wrong``: replies that pass the preflight but still violate I (the oracle must refuse them). No NL reaches the
  Corrector: the requirement text exists only for the upstream records, and it may even disagree with I (the
  R != I cases) — the IR is the only authority.
* DIRECT (``DIRECT``): the seven Direct fixtures (``critic_corpus``: one genuine, /18-admissible
  Direct constraint per current feature, with the Critic's frozen cases), each turned into correction scenarios: a
  ``bad`` artifact (a defect the frozen cases catch), the scripted ``good`` repair (the fixture's valid query) and
  ``wrong`` repairs (another defect). CHECK_DIGIT is re-authored for WITHOUT the corpus device (no
  digit positions listed as decided values): the Luhn constants are implementation constants of the algorithm the
  requirement names.

What this corpus proves: authority, schema, preflight admission, post-correction validation, route preservation and
that a scripted repair is accepted while scripted drifts are refused. What it cannot prove: that a real model writes
these repairs (no model is called).
"""

import json

from langchain_core.messages import AIMessage

from text2shacl.shacl.constraint_registry import default_constraint_registry
from text2shacl.generation.validation.validator import ConstraintValidatorAgent
from text2shacl.generation.sparql.inspection import inspect_sparql_query
from text2shacl.ontology import parse_ontology_graph
import tests.support.critic_corpus as c20

EX = "http://example.org/c21#"
XSD = "http://www.w3.org/2001/XMLSchema#"
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
INT = f"<{XSD}integer>"
NS = "http://example.org/shapes/"
DOMAIN = "STEP21-DOMAIN-CONTEXT-MARKER"
REGISTRY = default_constraint_registry()

ONTOLOGY = """@prefix ex: <http://example.org/c21#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
ex:Book a owl:Class .
ex:Person a owl:Class .
ex:Loan a owl:Class .
ex:Copy a owl:Class .
ex:Magazine a owl:Class .
ex:author a owl:ObjectProperty ; rdfs:domain ex:Book ; rdfs:range ex:Person .
ex:age a owl:DatatypeProperty ; rdfs:domain ex:Person ; rdfs:range xsd:integer .
ex:pages a owl:DatatypeProperty ; rdfs:domain ex:Book ; rdfs:range xsd:integer .
ex:title a owl:DatatypeProperty ; rdfs:domain ex:Book ; rdfs:range rdf:langString .
ex:isbn a owl:DatatypeProperty ; rdfs:domain ex:Book ; rdfs:range xsd:string .
ex:startDate a owl:DatatypeProperty ; rdfs:domain ex:Loan ; rdfs:range xsd:date .
ex:copy a owl:ObjectProperty ; rdfs:domain ex:Loan ; rdfs:range ex:Copy .
ex:withdrawalDate a owl:DatatypeProperty ; rdfs:domain ex:Copy ; rdfs:range xsd:date .
ex:editor a owl:ObjectProperty ; rdfs:domain ex:Magazine ; rdfs:range ex:Person .
"""
GRAPH = parse_ontology_graph(ONTOLOGY, "ontology.ttl")


class ScriptedModel:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def invoke(self, messages):
        self.calls.append(list(messages))
        reply = self.replies.pop(0)
        if callable(reply):
            reply = reply(messages)
        if isinstance(reply, Exception):
            raise reply
        return AIMessage(content=reply if isinstance(reply, str) else json.dumps(reply))


def K(text, local=None):
    return (text, "CLASS", EX + (local or text), ["class"])


def O(text, local=None):
    return (text, "PROPERTY", EX + (local or text), ["object_property"])


def D(text, local=None):
    return (text, "PROPERTY", EX + (local or text), ["datatype_property"])


def used_iris(query):
    return inspect_sparql_query(query)["iris"]


def correction(query, cid="C1", **extra):
    """A scripted Corrector reply (CORRECTED) for ``query``: its IRIs declared exactly."""
    return {"status": "CORRECTED", "constraint_id": cid, "select_query": query, "used_iris": used_iris(query),
            "supporting_fact_ids": [], "assumptions": [], "change_summary": "repaired the implementation", **extra}


# --- STRUCTURED: Semantic IR families ------------------------------------------------------------------------------

def step(prop, inverse=False):
    return {"property_iri": EX + prop, "inverse": inverse, "mention_id": None, "supporting_fact_ids": []}


def path(*props):
    return {"steps": [step(p) for p in props]}


def node(kind, **fields):
    return {"kind": kind, **fields, "mention_ids": [], "supporting_fact_ids": []}


def literal(lexical, datatype="INTEGER"):
    return {"lexical_form": lexical, "datatype": datatype}


def P(prop, *, at="$this", var="v"):
    return f"{at} <{EX}{prop}> ?{var} ."


def count_query(prop, condition):
    """A count of the distinct values of ``prop``, reported when ``condition`` (over ?n) holds (?n unbound: none)."""
    return (f"SELECT DISTINCT $this WHERE {{ OPTIONAL {{ SELECT $this (COUNT(DISTINCT ?v) AS ?n) WHERE {{ {P(prop)} }} "
            f"GROUP BY $this }} FILTER({condition}) }}")


def numeric(prop, test):
    return f"SELECT DISTINCT $this WHERE {{ {P(prop)} FILTER(!(isNumeric(?v) && {test})) }}"


LOAN_COMPARE = (f"$this <{EX}startDate> ?l . $this <{EX}copy>/<{EX}withdrawalDate> ?r . ")


def loan_query(operator):
    return (f"SELECT DISTINCT $this WHERE {{ {LOAN_COMPARE}"
            f"FILTER(!(((isNumeric(?l) && isNumeric(?r)) || (isLiteral(?l) && isLiteral(?r) && "
            f"datatype(?l) = datatype(?r))) && ?l {operator} ?r)) }}")



STRUCTURED = [
    {"id": "cardinality-min2", "family": "CARDINALITY",
     "text": "Every Book must have at least 2 authors.", "terms": [K("Book"), O("authors", "author")],
     "expression": node("CARDINALITY", path=path("author"), min_count=2),
     # section 8: I = minCount 2, A = maxCount 2 (an implementation failure, repaired toward I).
     "bad": count_query("author", "?n > 2"),
     "good": count_query("author", "!BOUND(?n) || ?n < 2"),
     "wrong": {"weakened": f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ {P('author')} }} }}",
               # fixes the count and adds a maximum the IR never states
               "extra": count_query("author", "!BOUND(?n) || ?n < 2 || ?n > 2"),
               "still_max": count_query("author", "BOUND(?n) && ?n > 2")}},
    {"id": "datatype-lang-string", "family": "DATATYPE",
     "text": "Every title of a Book must be a language-tagged string.", "terms": [K("Book"), D("title")],
     "expression": node("VALUE_TYPE", path=path("title"), value_kind="DATATYPE", datatype="LANG_STRING"),
     # accepts any string (plain or tagged): an untagged "x" would conform
     "bad": f"SELECT DISTINCT $this WHERE {{ {P('title')} FILTER(!isLiteral(?v)) }}",
     # Rdf:langString needs a language tag
     "good": (f"SELECT DISTINCT $this WHERE {{ {P('title')} "
              f"FILTER(!(isLiteral(?v) && datatype(?v) = <{RDF}langString> && LANG(?v) != \"\")) }}"),
     "wrong": {"datatype_only": (f"SELECT DISTINCT $this WHERE {{ {P('title')} "
                                 f"FILTER(!(isLiteral(?v) && datatype(?v) = <{XSD}string>)) }}")}},
    {"id": "node-kind-iri", "family": "NODE_KIND",
     "text": "Every author of a Book must be an IRI.", "terms": [K("Book"), O("author")],
     "expression": node("VALUE_TYPE", path=path("author"), value_kind="NODE_KIND", node_kind="IRI"),
     "bad": f"SELECT DISTINCT $this WHERE {{ {P('author')} FILTER(isLiteral(?v)) }}",
     "good": f"SELECT DISTINCT $this WHERE {{ {P('author')} FILTER(!isIRI(?v)) }}",
     "wrong": {"inverted": f"SELECT DISTINCT $this WHERE {{ {P('author')} FILTER(isIRI(?v)) }}"}},
    {"id": "closed-title-author", "family": "CLOSED",
     "text": "A Book may only have a title and an author, besides its type.",
     "terms": [K("Book"), D("title"), O("author")],
     "expression": node("CLOSED", declared_properties=[EX + "author", EX + "title"],
                        ignored_properties=[RDF + "type"]),
     # forgets ex:title among the declared properties
     "bad": f"SELECT DISTINCT $this WHERE {{ $this ?p ?o . FILTER(?p != <{EX}author> && ?p != <{RDF}type>) }}",
     "good": (f"SELECT DISTINCT $this WHERE {{ $this ?p ?o . "
              f"FILTER(?p != <{EX}author> && ?p != <{EX}title> && ?p != <{RDF}type>) }}"),
     # drops the ignored rdf:type: every typed Book violates
     "wrong": {"type_not_ignored": (f"SELECT DISTINCT $this WHERE {{ $this ?p ?o . "
                                    f"FILTER(?p != <{EX}author> && ?p != <{EX}title>) }}")}},
    {"id": "every-value-adult", "family": "EVERY_VALUE",
     "text": "Every author of a Book must be older than 18.", "terms": [K("Book"), O("author"), D("older", "age")],
     "expression": node("EVERY_VALUE", path=path("author"),
                        condition=node("COMPARISON", path=path("age"), operator=">", right_literal=literal("18"))),
     # one hop too far: the book's own age
     "bad": numeric("age", '?v > "18"^^' + INT),
     "good": (f"SELECT DISTINCT $this WHERE {{ {P('author', var='a')} ?a <{EX}age> ?g . "
              f"FILTER(!(isNumeric(?g) && ?g > \"18\"^^{INT})) }}"),
     "wrong": {"existential": (f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ {P('author', var='a')} "
                               f"?a <{EX}age> ?g . FILTER(isNumeric(?g) && ?g > \"18\"^^{INT}) }} }}")}},
    {"id": "comparison-pages", "family": "COMPARISON",
     "text": "Every Book must have pages: at least 1 page.", "terms": [K("Book"), D("pages")],
     "expression": node("COMPARISON", path=path("pages"), operator=">=", right_literal=literal("1")),
     "bad": numeric("pages", '?v > "1"^^' + INT),
     "good": numeric("pages", '?v >= "1"^^' + INT),
     "wrong": {"inverted": numeric("pages", '?v <= "1"^^' + INT)}},
    {"id": "logical-or", "family": "LOGICAL",
     "text": "Every Book must have a title or an ISBN.", "terms": [K("Book"), D("title"), D("ISBN", "isbn")],
     "expression": node("LOGICAL", operator="OR",
                        operands=[node("CARDINALITY", path=path("title"), min_count=1),
                                  node("CARDINALITY", path=path("isbn"), min_count=1)]),
     # AND for OR: both required
     "bad": (f"SELECT DISTINCT $this WHERE {{ {{ FILTER NOT EXISTS {{ {P('title')} }} }} UNION "
             f"{{ FILTER NOT EXISTS {{ {P('isbn')} }} }} }}"),
     "good": (f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ {P('title')} }} "
              f"FILTER NOT EXISTS {{ {P('isbn')} }} }}"),
     "wrong": {"title_only": f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ {P('title')} }} }}"}},
    {"id": "path-comparison-loan", "family": "PATH_COMPARISON",
     "text": "Every Loan must have a start date before the withdrawal date of its copy.",
     "terms": [K("Loan"), D("start date", "startDate"), D("withdrawal date", "withdrawalDate"), O("copy")],
     "expression": node("COMPARISON", path=path("startDate"), operator="<",
                        right_path=path("copy", "withdrawalDate")),
     "bad": loan_query(">"),
     "good": loan_query("<"),
     "wrong": {"inclusive": loan_query("<=")}},
]

# The mandatory interpretation cases (R: the requirement's own words; I: the decided IR; A: the artifact).
# PROTECTED: R = minCount 2, I = minCount 1, A = minCount 1 — an INTERPRETATION_ERROR upstream, IR->SHACL PASS: the
# artifact implements I and the Corrector is never invoked to move it toward R.
PROTECTED = {"id": "interpretation-min2-decided-min1", "family": "CARDINALITY",
             "text": "Every Book must have at least 2 authors.", "terms": [K("Book"), O("authors", "author")],
             "expression": node("CARDINALITY", path=path("author"), min_count=1),
             "good": f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ {P('author')} }} }}",
             "toward_r": count_query("author", "!BOUND(?n) || ?n < 2")}
# ACCIDENTAL_END_TO_END_MATCH: R = "more than 1 page" (> 1), I = pages >= 1, A = pages > 1 (agrees with R, not with I):
# a structured route repairs A toward I, never preserves it because it agrees with the words. (An A implementing a
# minCount 2 that I does not state cannot even be synthesized: its literal 2 is no literal of I —.)
ACCIDENTAL = {"id": "accidental-match-strict-pages", "family": "COMPARISON",
              "text": "Every Book must have more than 1 page.", "terms": [K("Book"), D("page", "pages")],
              "expression": node("COMPARISON", path=path("pages"), operator=">=", right_literal=literal("1")),
              "bad": numeric("pages", '?v > "1"^^' + INT), "good": numeric("pages", '?v >= "1"^^' + INT),
              "wrong": {}}




def revalidated(state, update):
    """The state after a correction ``update`` and the revalidation of the artifact in force (the orchestrator's
    ``revalidate_corrected``: the earlier validation replaced)."""
    after = {**state, **update, "constraint_validations": []}
    return {**after, **ConstraintValidatorAgent()(after)}


# --- DIRECT: the seven current features ----------------------------------------------------------------------------

def luhn_query(*, reversed_doubling=False, regex_only=False, extra=""):
    """Luhn over identifiers of up to 19 digits (ISO/IEC 7812), indexing from the right; longer identifiers and non-digit
    strings are reported. Every constant is one of the algorithm's (positions 0..19, doubling 2, carry 9, the decimal
    remainder 10, the digit-string pattern): none is a requirement value. ``regex_only``: the fake implementation that
    checks the lexical form and never the checksum. In the corpus's namespace (its ontology)."""
    ex = c20.EX
    lexical = (f'$this <{ex}cardNumber> ?number . FILTER(!REGEX(STR(?number), "^[0-9]+$") '
               f"|| STRLEN(STR(?number)) > 19)")
    if regex_only:
        return f"SELECT DISTINCT $this WHERE {{ {lexical} }}"
    guard = f"{{ {lexical} }}"
    digits = []
    for offset in range(19):
        digits.append(f"BIND(IF(STRLEN(STR(?number)) > {offset}, "
                      f"<{XSD}integer>(SUBSTR(STR(?number), STRLEN(STR(?number)) - {offset}, 1)), 0) AS ?d{offset})")
        double = offset % 2 == (0 if reversed_doubling else 1)
        value = f"IF(?d{offset} > 4, 2 * ?d{offset} - 9, 2 * ?d{offset})" if double else f"?d{offset}"
        digits.append(f"BIND({value} AS ?v{offset})")
    return (f"SELECT DISTINCT $this WHERE {{ {guard} UNION "
            f'{{ $this <{ex}cardNumber> ?number . FILTER(REGEX(STR(?number), "^[0-9]+$") '
            f"&& STRLEN(STR(?number)) <= 19) " + " ".join(digits) +
            " BIND(" + " + ".join(f"?v{i}" for i in range(19)) + " AS ?total) " +
            f"FILTER(?total - 10 * FLOOR(?total / 10) != 0{extra}) }} }}")



CHECK_DIGIT = {
    **c20.CHECK_DIGIT,
    "id": "check-digit-luhn-step21",
    # No corpus device — the decided meaning lists no digit positions and no pattern; the requirement names
    # the algorithm (Luhn), whose implementation constants a correction may use.
    "values": (),
    "condition": "Each present card number must satisfy the Luhn checksum; absence conforms.",
    "valid": None, "defects": [],
}
DIRECT_FIXTURES = [c20.QVC, c20.AGGREGATE, c20.ARITHMETIC, c20.CROSS_NODE_COMPARISON, c20.PATH_CLOSURE,
                   c20.STRING_RELATION, CHECK_DIGIT]


def _defect(fx, defect_id):
    return next(d for d in fx["defects"] if d["id"] == defect_id)


def direct_scenarios():
    """(feature, fixture, bad query, good query, wrong queries, what the bad artifact gets wrong) per Direct feature,
    the bad artifact being caught by the Critic's frozen cases (an IMPLEMENTATION_DEFECT)."""
    q = c20
    plan = [
        ("QUALIFIED_VALUE_COUNT", q.QVC, "qvc-qualifier-dropped", ["qvc-at-least-one", "qvc-age-at-least-18"],
         "counts all authors instead of the adult ones"),
        ("QUALIFIED_VALUE_COUNT", q.QVC, "qvc-at-least-one", ["qvc-also-all-adults"], "threshold: one instead of two"),
        ("QUALIFIED_VALUE_COUNT", q.QVC, "qvc-also-all-adults", ["qvc-qualifier-dropped"],
         "extra universal restriction: every author an adult"),
        ("AGGREGATE", q.AGGREGATE, "aggregate-each-weight", ["aggregate-strict-limit"], "aggregate omitted"),
        ("AGGREGATE", q.AGGREGATE, "aggregate-strict-limit", ["aggregate-positive-weights"], "boundary"),
        ("ARITHMETIC", q.ARITHMETIC, "arithmetic-addition", ["arithmetic-equality-violates"], "plus for times"),
        ("ARITHMETIC", q.ARITHMETIC, "arithmetic-equality-violates", ["arithmetic-addition"], "polarity"),
        ("CROSS_NODE_COMPARISON", q.CROSS_NODE_COMPARISON, "isbn-local-cardinality",
         ["isbn-distinct-values-violate"], "local maxCount instead of global uniqueness"),
        ("CROSS_NODE_COMPARISON", q.CROSS_NODE_COMPARISON, "isbn-distinct-values-violate",
         ["isbn-requires-value"], "equality polarity"),
        ("PATH_CLOSURE", q.PATH_CLOSURE, "path-single-edge", ["path-allows-zero"], "one hop instead of closure"),
        ("PATH_CLOSURE", q.PATH_CLOSURE, "path-reversed", ["path-domain-must-be-leaf"], "relation direction"),
        ("STRING_RELATION", q.STRING_RELATION, "string-literal-code", ["string-reversed-prefix"],
         "constant instead of the other property's value"),
        ("STRING_RELATION", q.STRING_RELATION, "string-reversed-prefix", ["string-requires-suffix"],
         "direction of the prefix relation"),
    ]
    found = []
    for feature, fx, bad, wrong, what in plan:
        found.append({"feature": feature, "fixture": fx, "bad": _defect(fx, bad)["query"], "good": fx["valid"],
                      "wrong": {w: _defect(fx, w)["query"] for w in wrong}, "what": what, "id": bad})
    found.append({"feature": "CHECK_DIGIT", "fixture": CHECK_DIGIT, "bad": None, "good": None, "wrong": {},
                  "what": "regex-only fake implementation", "id": "luhn-regex-only"})
    return found


FEATURES = c20.FEATURES
STRUCTURED_FAMILIES = ("CARDINALITY", "DATATYPE", "NODE_KIND", "CLOSED", "EVERY_VALUE", "COMPARISON", "LOGICAL",
                       "PATH_COMPARISON")
