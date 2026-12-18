"""The semantic oracle corpus for Grounder -> Semantic IR (hand-authored; test data only).

Two kinds of case, both deterministic and model-free:

``SYNTHETIC`` (layer 1, contract): a minimal requirement over a small library vocabulary (``EX``), the terms the
Ontology Linker authorized, the decided focus, a scripted Grounder reply, what today's reader must do with it
(``reader``: the materialized IR, or the error type it must refuse it with) and the semantic oracle (``oracle``: the
status and the IR the requirement means, written by hand from the requirement, never from a Grounder output) with
the first divergence the oracle must report for that reply (``diagnosis``, None when the reply is right).
Replies refer to authorized terms as ``@name`` (the suite turns them into the A<n> ref the prompt would show).

``HISTORICAL`` (layer 2, quality): the oracle for the final Grounder attempt of a persisted constraint
(``grounder_ir_history.HISTORY``, verbatim), judged *on the evidence the Grounder actually had* (its payload: text,
focus, authorized terms), with the first divergence of what it actually produced and a short rationale. Gold SHACL
informed the reading of a few cases; it is never the oracle itself (a constraint is one fragment of a requirement).

Oracle forms: ``ir`` (one IR), or ``any_of`` (several IR forms the IR contract states are equally faithful, e.g. a
value test with or without the IF_THEN wrapper "if a value is given"). ``sibling_meanings``: another constraint's
meaning of the same requirement, so importing it is context misuse (O), not a generic extra (C). Status
``NO_CONSTRAINT`` (oracle only): the fragment states nothing checkable.

Production code never reads this module (``test_grounder_ir_semantics`` checks it).
"""

EX = "http://example.org/"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
CLASS, OBJECT, DATATYPE, INDIVIDUAL = ["class"], ["object_property"], ["datatype_property"], ["individual"]


# --- IR builders (the materialized form, full IRIs) ----------------------------------------------------------------

def step(iri, inverse=False):
    return {"property_iri": iri, "inverse": inverse, "mention_id": None, "supporting_fact_ids": []}


def path(*iris):
    return {"steps": [step(i[1:], True) if i.startswith("^") else step(i) for i in iris]}


def node(kind, **fields):
    return {"kind": kind, **fields, "mention_ids": [], "supporting_fact_ids": []}


def card(p, low=None, high=None):
    return node("CARDINALITY", path=path(*p) if isinstance(p, tuple) else path(p),
                **{k: v for k, v in (("min_count", low), ("max_count", high)) if v is not None})


def _p(p):
    return path(*p) if isinstance(p, tuple) else path(p) if p else {"steps": []}


def dt(p, name):
    return node("VALUE_TYPE", path=_p(p), value_kind="DATATYPE", datatype=name)


def cls(p, iri):
    return node("VALUE_TYPE", path=_p(p), value_kind="CLASS", class_iri=iri)


def nk(p, name):
    return node("VALUE_TYPE", path=_p(p), value_kind="NODE_KIND", node_kind=name)


def lit(form, datatype="INTEGER"):
    return {"lexical_form": form, "datatype": datatype}


def cmp(p, operator, form, datatype="INTEGER"):
    return node("COMPARISON", path=_p(p), operator=operator, right_literal=lit(form, datatype))


def sf(p, pattern=None, low=None, high=None):
    return node("STRING_FORM", path=_p(p), **{k: v for k, v in (("pattern", pattern), ("min_length", low),
                                                                 ("max_length", high)) if v is not None})


def vin(p, *values):
    return node("VALUE_IN", path=_p(p), values=list(values))


def has(p, value):
    return node("REQUIRED_VALUE", path=_p(p), value=value)


def iri(value):
    return {"iri": value}


def AND(*operands):
    return node("LOGICAL", operator="AND", operands=list(operands))


def OR(*operands):
    return node("LOGICAL", operator="OR", operands=list(operands))


def XOR(*operands):
    return node("LOGICAL", operator="XOR", operands=list(operands))


def NOT(operand):
    return node("LOGICAL", operator="NOT", operands=[operand])


def IF(condition, consequence):
    return node("IF_THEN", condition=condition, consequence=consequence)


def EVERY(p, condition):
    return node("EVERY_VALUE", path=_p(p), condition=condition)


def CLOSED(declared=(), ignored=()):
    return node("CLOSED", declared_properties=list(declared), ignored_properties=list(ignored))


def grounded(ir=None, any_of=None, **extra):
    return {"status": "GROUNDED", **({"any_of": any_of} if any_of else {"ir": ir}), **extra}


def gap(*gaps):
    return {"status": "SEMANTIC_GAP", "gaps": [{"kind": k, "mention_id": m, "role": r} for k, m, r in gaps]}


DIRECT = {"status": "DIRECT_SYNTHESIS_REQUIRED"}
NOTHING = {"status": "NO_CONSTRAINT"}

# --- layer 1: synthetic contract cases ----------------------------------------------------------------------------

B = EX + "Book"
AUTHOR, PERSON, TITLE, CODE, ISBN, DOI = (EX + n for n in ("author", "Person", "title", "code", "isbn", "doi"))
RATING, PRICE, STATUS, GENRE, FICTION, POETRY = (EX + n for n in ("rating", "price", "status", "genre", "Fiction",
                                                                  "Poetry"))
DATE, DESCRIPTION, NAME, PUBLISHER, PAGES, COPIES, IDENT = (EX + n for n in ("date", "description", "name",
                                                                            "publisher", "pages", "copies",
                                                                            "identifier"))
FILM = EX + "Film"

# term: (mention text, expected kind, local name or None for no_link, entity types)
T_BOOK = ("Book", "CLASS", "Book", CLASS)


def t(text, local=None, kind="PROPERTY", types=DATATYPE):
    return (text, kind, local or text, types)


def card_r(ref, low=None, high=None, inverse=False):
    return {"kind": "CARDINALITY", "path": [{"property": ref, "inverse": inverse}],
            **{k: v for k, v in (("min_count", low), ("max_count", high)) if v is not None}}


def on(ref, inverse=False):
    return [{"property": ref, "inverse": inverse}]


def vt_r(ref, **value):
    return {"kind": "VALUE_TYPE", "path": on(ref) if ref else [], **value}


def cmp_r(ref, operator, text, datatype="INTEGER"):
    return {"kind": "COMPARISON", "path": on(ref), "operator": operator, "literal": {"text": text,
                                                                                   "datatype": datatype}}


def sf_r(ref, **facets):
    return {"kind": "STRING_FORM", "path": on(ref), **facets}


def log_r(operator, *operands):
    return {"kind": "LOGICAL", "operator": operator, "operands": list(operands)}


def G(expression):
    return {"status": "GROUNDED", "expression": expression}


def case(cid, family, text, terms, reply, reader, oracle, diagnosis=None, operator=None, focus=None, tags=(),
         scope=None):
    return {"id": cid, "family": family, "text": text, "terms": terms, "reply": reply, "reader": reader,
            "oracle": oracle, "diagnosis": diagnosis, "operator": operator, "focus": focus, "tags": list(tags),
            "scope": scope}


def ok(ir):
    return {"ir": ir}


def refused(error_type):
    return {"error": error_type}


A_BOOK_AUTHOR = [T_BOOK, t("author", types=OBJECT)]
A_CODE = [T_BOOK, t("code")]
A_RATING = [T_BOOK, t("rating")]

SYNTHETIC = [
    # cardinality (A1-A6)
    case("card-required", "cardinality", "Every Book must have an author.", A_BOOK_AUTHOR,
         G(card_r("@author", 1)), ok(card(AUTHOR, 1)), grounded(card(AUTHOR, 1))),
    case("card-optional-at-most-one", "cardinality", "Every Book may have at most one author.", A_BOOK_AUTHOR,
         G(card_r("@author", 0, 1)), ok(card(AUTHOR, 0, 1)), grounded(card(AUTHOR, None, 1)), "K",
         tags=["min_count_0"]),
    case("card-optional-at-most-one-clean", "cardinality", "Every Book may have at most one author.", A_BOOK_AUTHOR,
         G(card_r("@author", None, 1)), ok(card(AUTHOR, None, 1)), grounded(card(AUTHOR, None, 1))),
    case("card-optional-only", "cardinality", "A Book may have an author.", A_BOOK_AUTHOR,
         G(card_r("@author", 0)), ok(card(AUTHOR, 0)), NOTHING, "K", tags=["min_count_0"]),
    case("card-at-most-one", "cardinality", "Every Book must have at most one author.", A_BOOK_AUTHOR,
         G(card_r("@author", None, 1)), ok(card(AUTHOR, None, 1)), grounded(card(AUTHOR, None, 1))),
    case("card-at-most-one-read-as-min", "cardinality", "Every Book must have at most one author.", A_BOOK_AUTHOR,
         G(card_r("@author", 1)), ok(card(AUTHOR, 1)), grounded(card(AUTHOR, None, 1)), "H"),
    case("card-exactly-one", "cardinality", "Every Book must have exactly one author.", A_BOOK_AUTHOR,
         G(card_r("@author", 1, 1)), ok(card(AUTHOR, 1, 1)), grounded(card(AUTHOR, 1, 1))),
    case("card-exactly-one-split", "cardinality", "Every Book must have exactly one author.", A_BOOK_AUTHOR,
         G(log_r("AND", card_r("@author", 1), card_r("@author", None, 1))),
         ok(AND(card(AUTHOR, 1), card(AUTHOR, None, 1))), grounded(card(AUTHOR, 1, 1)), tags=["normalization"]),
    case("card-at-least-100", "cardinality", "Every Book must have at least 100 authors.", A_BOOK_AUTHOR,
         G(card_r("@author", 100)), ok(card(AUTHOR, 100)), grounded(card(AUTHOR, 100))),
    case("card-unwritten-threshold", "cardinality", "Every Book must have at least 100 authors.", A_BOOK_AUTHOR,
         G(card_r("@author", 10)), refused("invalid_literal"), grounded(card(AUTHOR, 100)), "L"),
    case("card-none", "cardinality", "A Book must not have any author.", A_BOOK_AUTHOR,
         G(card_r("@author", None, 0)), ok(card(AUTHOR, None, 0)), grounded(card(AUTHOR, None, 0))),
    # datatypes
    *[case(f"datatype-{name.lower()}", "datatype", f"The code of a Book must be {words}.", A_CODE,
           G(vt_r("@code", datatype=name)), ok(dt(CODE, name)), grounded(dt(CODE, name)))
      for name, words in (("STRING", "a string"), ("INTEGER", "an integer"), ("DECIMAL", "a decimal"),
                          ("BOOLEAN", "a boolean"), ("DATE", "a date"), ("DATETIME", "a date-time"))],
    *[case(f"datatype-{name.lower()}-unavailable", "datatype", f"The code of a Book must be {words}.", A_CODE,
           G(vt_r("@code", datatype=name)), refused("invalid_schema"), grounded(dt(CODE, name)), "N",
           tags=["step10_kind"])
      for name, words in (("FLOAT", "a float"), ("LANG_STRING", "a language-tagged string"),
                          ("ANY_URI", "an anyURI literal"), ("DOUBLE", "a double"))],
    # node kinds
    *[case(f"nodekind-{name.lower()}", "nodeKind", f"The author of a Book must be {words}.", A_BOOK_AUTHOR,
           G(vt_r("@author", node_kind=name)), refused("invalid_schema"), grounded(nk(AUTHOR, name)), "N",
           tags=["step10_kind"])
      for name, words in (("IRI", "an IRI"), ("LITERAL", "a literal"), ("BLANK_NODE", "a blank node"),
                          ("BLANK_NODE_OR_IRI", "a blank node or an IRI"))],
    case("nodekind-iri-as-anyuri", "nodeKind", "The author of a Book must be an IRI.", A_BOOK_AUTHOR,
         G(vt_r("@author", datatype="STRING")), ok(dt(AUTHOR, "STRING")), grounded(nk(AUTHOR, "IRI")), "N",
         tags=["conflation"]),
    # class
    case("class-value", "class", "Every author of a Book must be a Person.",
         [T_BOOK, t("author", types=OBJECT), ("Person", "CLASS", "Person", CLASS)],
         G(vt_r("@author", **{"class": "@Person"})), ok(cls(AUTHOR, PERSON)), grounded(cls(AUTHOR, PERSON))),
    case("class-target-as-value", "class", "Every author of a Book must be a Person.",
         [T_BOOK, t("author", types=OBJECT), ("Person", "CLASS", "Person", CLASS)],
         G(vt_r("@author", **{"class": "@Book"})), ok(cls(AUTHOR, B)), grounded(cls(AUTHOR, PERSON)), "P",
         tags=["target_authority"]),
    # pattern / length
    case("pattern-verbatim", "pattern", "The code of a Book must match the pattern ^[A-Z]{3}$.", A_CODE,
         G(sf_r("@code", pattern="^[A-Z]{3}$")), ok(sf(CODE, "^[A-Z]{3}$")), grounded(sf(CODE, "^[A-Z]{3}$"))),
    case("pattern-starts-with", "pattern", "The code of a Book must start with ABC.", A_CODE,
         G(sf_r("@code", pattern="^ABC")), refused("invalid_literal"), grounded(sf(CODE, "^ABC")), "N",
         tags=["derived_pattern"]),
    case("length-exact", "length", "The code of a Book must be exactly 8 characters long.", A_CODE,
         G(sf_r("@code", min_length=8, max_length=8)), ok(sf(CODE, None, 8, 8)), grounded(sf(CODE, None, 8, 8))),
    case("length-max", "length", "The code of a Book must have at most 35 characters.", A_CODE,
         G(sf_r("@code", max_length=35)), ok(sf(CODE, None, None, 35)), grounded(sf(CODE, None, None, 35))),
    case("length-min", "length", "The code of a Book must have at least 1 character.", A_CODE,
         G(sf_r("@code", min_length=1)), ok(sf(CODE, None, 1)), grounded(sf(CODE, None, 1))),
    case("length-as-cardinality", "length", "The code of a Book must have at most 35 characters.", A_CODE,
         G(card_r("@code", None, 35)), ok(card(CODE, None, 35)), grounded(sf(CODE, None, None, 35)), "B"),
    # numeric comparisons
    *[case(f"compare-{label}", "numeric", f"The rating of a Book must be {words}.", A_RATING,
           G(cmp_r("@rating", op, number)), ok(cmp(RATING, op, number)), grounded(cmp(RATING, op, number)))
      for label, words, op, number in (("ge", "at least 1", ">=", "1"), ("le", "at most 5", "<=", "5"),
                                       ("gt", "greater than 0", ">", "0"), ("lt", "less than 100", "<", "100"))],
    case("compare-between", "numeric", "The rating of a Book must be between 1 and 5.", A_RATING,
         G(log_r("AND", cmp_r("@rating", ">=", "1"), cmp_r("@rating", "<=", "5"))),
         ok(AND(cmp(RATING, ">=", "1"), cmp(RATING, "<=", "5"))),
         grounded(AND(cmp(RATING, ">=", "1"), cmp(RATING, "<=", "5")))),
    case("compare-decimal", "numeric", "The price of a Book must be at least 2.5.", [T_BOOK, t("price")],
         G(cmp_r("@price", ">=", "2.5", "DECIMAL")), ok(cmp(PRICE, ">=", "2.5", "DECIMAL")),
         grounded(cmp(PRICE, ">=", "2.5", "DECIMAL"))),
    case("compare-strict-kept", "numeric", "The rating of a Book must be more than 3.", A_RATING,
         G(cmp_r("@rating", ">", "3")), ok(cmp(RATING, ">", "3")), grounded(cmp(RATING, ">", "3"))),
    case("compare-strict-to-adjacent", "numeric", "The rating of a Book must be more than 3.", A_RATING,
         G(cmp_r("@rating", ">=", "4")), refused("invalid_literal"), grounded(cmp(RATING, ">", "3")), "L"),
    case("compare-strict-to-inclusive", "numeric", "The rating of a Book must be more than 3.", A_RATING,
         G(cmp_r("@rating", ">=", "3")), refused("comparator_mismatch"), grounded(cmp(RATING, ">", "3")), "L"),
    # hasValue / in
    case("in-literals", "in", "The status of a Book must be one of draft or final.", [T_BOOK, t("status")],
         G({"kind": "VALUE_IN", "path": on("@status"), "values": [{"text": "draft", "datatype": "STRING"},
                                                                  {"text": "final", "datatype": "STRING"}]}),
         ok(vin(STATUS, lit("draft", "STRING"), lit("final", "STRING"))),
         grounded(vin(STATUS, lit("final", "STRING"), lit("draft", "STRING")))),
    case("in-iris", "in", "The genre of a Book must be one of Fiction or Poetry.",
         [T_BOOK, t("genre", types=OBJECT), ("Fiction", "INDIVIDUAL", "Fiction", INDIVIDUAL),
          ("Poetry", "INDIVIDUAL", "Poetry", INDIVIDUAL)],
         G({"kind": "VALUE_IN", "path": on("@genre"), "values": [{"term": "@Fiction"}, {"term": "@Poetry"}]}),
         ok(vin(GENRE, iri(FICTION), iri(POETRY))), grounded(vin(GENRE, iri(FICTION), iri(POETRY)))),
    case("hasvalue-iri", "hasValue", "A Book must have the genre Fiction.",
         [T_BOOK, t("genre", types=OBJECT), ("Fiction", "INDIVIDUAL", "Fiction", INDIVIDUAL)],
         G({"kind": "REQUIRED_VALUE", "path": on("@genre"), "value": {"term": "@Fiction"}}),
         ok(has(GENRE, iri(FICTION))), grounded(has(GENRE, iri(FICTION)))),
    case("hasvalue-literal", "hasValue", "A Book must have the status approved.", [T_BOOK, t("status")],
         G({"kind": "REQUIRED_VALUE", "path": on("@status"), "value": {"text": "approved", "datatype": "STRING"}}),
         ok(has(STATUS, lit("approved", "STRING"))), grounded(has(STATUS, lit("approved", "STRING")))),
    case("hasvalue-typed-literal", "hasValue", "The copies of a Book must include the value 3.",
         [T_BOOK, t("copies")],
         G({"kind": "REQUIRED_VALUE", "path": on("@copies"), "value": {"text": "3", "datatype": "INTEGER"}}),
         ok(has(COPIES, lit("3"))), grounded(has(COPIES, lit("3")))),
    case("in-written-iri-refused", "in", "The genre of a Book must be one of Fiction or Poetry.",
         [T_BOOK, t("genre", types=OBJECT)],
         G({"kind": "VALUE_IN", "path": on("@genre"), "values": [{"iri": FICTION}, {"iri": POETRY}]}),
         refused("unauthorized_term"), gap(("MISSING_TERM", None, "individual")), "F", tags=["authorization"]),
    # logic
    case("or-root", "OR", "A Book must have an isbn or a doi.", [T_BOOK, t("isbn"), t("doi")],
         G(log_r("OR", card_r("@isbn", 1), card_r("@doi", 1))), ok(OR(card(ISBN, 1), card(DOI, 1))),
         grounded(OR(card(DOI, 1), card(ISBN, 1))), operator="OR"),
    case("or-root-locked", "OR", "A Book must have an isbn or a doi.", [T_BOOK, t("isbn"), t("doi")],
         G(log_r("OR", card_r("@isbn", 1), card_r("@doi", 1))), refused("invalid_logical_structure"),
         grounded(OR(card(ISBN, 1), card(DOI, 1))), "N", tags=["root_operator_lock"]),
    case("or-flattened", "OR", "A Book must have an isbn or a doi.", [T_BOOK, t("isbn"), t("doi")],
         G(log_r("AND", card_r("@isbn", 1), card_r("@doi", 1))), refused("invalid_logical_structure"),
         grounded(OR(card(ISBN, 1), card(DOI, 1))), "L", operator="OR"),
    case("or-nested-unlocked", "AND", "A Book must have a title and must have an isbn or a doi.",
         [T_BOOK, t("title"), t("isbn"), t("doi")],
         G(log_r("AND", card_r("@title", 1), log_r("OR", card_r("@isbn", 1), card_r("@doi", 1)))),
         ok(AND(card(TITLE, 1), OR(card(ISBN, 1), card(DOI, 1)))),
         grounded(AND(card(TITLE, 1), OR(card(ISBN, 1), card(DOI, 1)))), tags=["root_operator_lock"]),
    case("not-root", "NOT", "A Book must not have the genre Poetry.",
         [T_BOOK, t("genre", types=OBJECT), ("Poetry", "INDIVIDUAL", "Poetry", INDIVIDUAL)],
         G(log_r("NOT", {"kind": "REQUIRED_VALUE", "path": on("@genre"), "value": {"term": "@Poetry"}})),
         ok(NOT(has(GENRE, iri(POETRY)))), grounded(NOT(has(GENRE, iri(POETRY)))), operator="NOT"),
    case("not-root-locked", "NOT", "A Book must not have the genre Poetry.",
         [T_BOOK, t("genre", types=OBJECT), ("Poetry", "INDIVIDUAL", "Poetry", INDIVIDUAL)],
         G(log_r("NOT", {"kind": "REQUIRED_VALUE", "path": on("@genre"), "value": {"term": "@Poetry"}})),
         refused("invalid_logical_structure"), grounded(NOT(has(GENRE, iri(POETRY)))), "N",
         tags=["root_operator_lock"]),
    case("xor-root", "XOR", "A Book must have either an isbn or a doi, but not both.",
         [T_BOOK, t("isbn"), t("doi")], G(log_r("XOR", card_r("@isbn", 1), card_r("@doi", 1))),
         ok(XOR(card(ISBN, 1), card(DOI, 1))), grounded(XOR(card(ISBN, 1), card(DOI, 1))), operator="XOR"),
    case("xor-as-or", "XOR", "A Book must have either an isbn or a doi, but not both.",
         [T_BOOK, t("isbn"), t("doi")], G(log_r("OR", card_r("@isbn", 1), card_r("@doi", 1))),
         refused("invalid_logical_structure"), grounded(XOR(card(ISBN, 1), card(DOI, 1))), "L", operator="XOR"),
    case("and-grouping", "AND", "A Book must have exactly one title, which must be a string.",
         [T_BOOK, t("title")], G(log_r("AND", card_r("@title", 1, 1), vt_r("@title", datatype="STRING"))),
         ok(AND(card(TITLE, 1, 1), dt(TITLE, "STRING"))), grounded(AND(dt(TITLE, "STRING"), card(TITLE, 1, 1)))),
    # value-level logic
    case("every-value-or-flattened", "EVERY_VALUE", "Each date of a Book must be a date or a date-time.",
         [T_BOOK, t("date")],
         G(log_r("OR", vt_r("@date", datatype="DATE"), vt_r("@date", datatype="DATETIME"))),
         ok(OR(dt(DATE, "DATE"), dt(DATE, "DATETIME"))),
         grounded(EVERY(DATE, OR(dt(None, "DATE"), dt(None, "DATETIME")))), "N", operator="OR",
         tags=["step10_kind", "flattened"]),
    case("every-value-langstring", "EVERY_VALUE",
         "Each description of a Book must be a string or a language-tagged string.", [T_BOOK, t("description")],
         G(log_r("OR", vt_r("@description", datatype="STRING"), vt_r("@description", datatype="LANG_STRING"))),
         refused("invalid_schema"),
         grounded(EVERY(DESCRIPTION, OR(dt(None, "STRING"), dt(None, "LANG_STRING")))), "N", operator="OR",
         tags=["step10_kind"]),
    # closed shapes
    case("closed", "closed", "A Book must not have any property other than title and author.",
         [T_BOOK, t("title"), t("author", types=OBJECT)],
         G({"kind": "CLOSED", "declared_properties": ["@title", "@author"], "ignored_properties": []}),
         refused("invalid_schema"), grounded(CLOSED([TITLE, AUTHOR])), "N", tags=["step10_kind"]),
    case("closed-as-max-zero", "closed", "A Book must not have any property other than title and author.",
         [T_BOOK, t("title"), t("author", types=OBJECT)], G(card_r("@author", None, 0)),
         ok(card(AUTHOR, None, 0)), grounded(CLOSED([TITLE, AUTHOR])), "N", tags=["closed_degraded"]),
    case("closed-ignored", "closed", "A Book must not have any property other than title, apart from its identifier.",
         [T_BOOK, t("title"), t("identifier")],
         G({"kind": "CLOSED", "declared_properties": ["@title"], "ignored_properties": ["@identifier"]}),
         refused("invalid_schema"), grounded(CLOSED([TITLE], [IDENT])), "N", tags=["step10_kind"]),
    case("open-shape", "closed", "A Book may have properties other than title.", [T_BOOK, t("title")],
         G(card_r("@title", 0)), ok(card(TITLE, 0)), NOTHING, "K", tags=["min_count_0"]),
    # paths
    case("path-sequence", "path", "The name of the author of a Book must be a string.",
         [t("name"), t("author", types=OBJECT), T_BOOK],
         G({"kind": "VALUE_TYPE", "path": [{"property": "@author"}, {"property": "@name"}], "datatype": "STRING"}),
         ok(dt((AUTHOR, NAME), "STRING")), grounded(dt((AUTHOR, NAME), "STRING"))),
    case("path-sequence-swapped", "path", "The name of the author of a Book must be a string.",
         [t("name"), t("author", types=OBJECT), T_BOOK],
         G({"kind": "VALUE_TYPE", "path": [{"property": "@name"}, {"property": "@author"}], "datatype": "STRING"}),
         ok(dt((NAME, AUTHOR), "STRING")), grounded(dt((AUTHOR, NAME), "STRING")), "D"),
    case("path-inverse", "path", "Every Person must be the author of at least one Book.",
         [("Person", "CLASS", "Person", CLASS), t("author", types=OBJECT), T_BOOK],
         G(card_r("@author", 1, inverse=True)), ok(card("^" + AUTHOR, 1)), grounded(card("^" + AUTHOR, 1))),
    case("path-inverse-lost", "path", "Every Person must be the author of at least one Book.",
         [("Person", "CLASS", "Person", CLASS), t("author", types=OBJECT), T_BOOK],
         G(card_r("@author", 1)), ok(card(AUTHOR, 1)), grounded(card("^" + AUTHOR, 1)), "D"),
    # conditional
    case("if-then", "IF_THEN", "If a Book has an isbn, it must have a publisher.",
         [T_BOOK, t("isbn"), t("publisher", types=OBJECT)],
         G({"kind": "IF_THEN", "condition": card_r("@isbn", 1), "consequence": card_r("@publisher", 1)}),
         ok(IF(card(ISBN, 1), card(PUBLISHER, 1))), grounded(IF(card(ISBN, 1), card(PUBLISHER, 1))),
         operator="IF_THEN"),
    case("if-then-as-and", "IF_THEN", "If a Book has an isbn, it must have a publisher.",
         [T_BOOK, t("isbn"), t("publisher", types=OBJECT)],
         G(log_r("AND", card_r("@isbn", 1), card_r("@publisher", 1))), refused("invalid_logical_structure"),
         grounded(IF(card(ISBN, 1), card(PUBLISHER, 1))), "L", operator="IF_THEN"),
    # DIRECT
    case("direct-outside-ir", "DIRECT", "The pages of a Book must equal the sum of the pages of its chapters.",
         [T_BOOK, t("pages")],
         {"status": "DIRECT_SYNTHESIS_REQUIRED", "reason_code": "unsupported_semantics", "detail": "an aggregate",
          "expression": {"kind": "COMPLEX_CONDITION", "condition": "the pages value equals the sum of the pages of "
                                                                   "the chapters", "mentioned_properties": ["@pages"]}},
         {"status": "DIRECT_SYNTHESIS_REQUIRED"}, DIRECT),
    case("direct-over-grounded", "DIRECT", "The pages of a Book must equal the sum of the pages of its chapters.",
         [T_BOOK, t("pages")], G(card_r("@pages", 1)), ok(card(PAGES, 1)), DIRECT, "A", tags=["over_grounding"]),
    case("direct-for-representable", "DIRECT", "Every Book must have at most one author.", A_BOOK_AUTHOR,
         {"status": "DIRECT_SYNTHESIS_REQUIRED", "reason_code": "unsupported_semantics", "detail": "a limit",
          "expression": {"kind": "COMPLEX_CONDITION", "condition": "at most one author",
                         "mentioned_properties": ["@author"]}},
         {"status": "DIRECT_SYNTHESIS_REQUIRED"}, grounded(card(AUTHOR, None, 1)), "A"),
    # SEMANTIC_GAP / authorization
    case("gap-missing-term", "gap", "Every Book must have a translator.", [T_BOOK, ("translator", "PROPERTY", None, [])],
         {"status": "SEMANTIC_GAP", "gaps": [{"kind": "MISSING_TERM", "mention": "C1.M2", "role": "property",
                                              "nominated": [], "detail": "no term for translator"}]},
         {"status": "SEMANTIC_GAP"}, gap(("MISSING_TERM", "C1.M2", "property"))),
    case("gap-invented-uri", "authorization", "Every Book must have a translator.",
         [T_BOOK, ("translator", "PROPERTY", None, [])],
         G({"kind": "CARDINALITY", "path": [{"property": EX + "translator"}], "min_count": 1}),
         refused("unauthorized_term"), gap(("MISSING_TERM", "C1.M2", "property")), "F", tags=["authorization"]),
    case("gap-despite-authorized", "gap", "Every Book must have an author.", A_BOOK_AUTHOR,
         {"status": "SEMANTIC_GAP", "gaps": [{"kind": "MISSING_TERM", "mention": "C1.M2", "role": "property",
                                              "nominated": [], "detail": "author not authorized"}]},
         {"status": "SEMANTIC_GAP"}, grounded(card(AUTHOR, 1)), "A", tags=["false_gap"]),
    # target / focus / scope
    case("focus-as-condition", "target", "A Film's rating must be an integer.",
         [("Film", "CLASS", "Film", CLASS), t("rating")],
         G(log_r("AND", vt_r("@rating", datatype="INTEGER"), vt_r(None, **{"class": "@Film"}))),
         ok(AND(dt(RATING, "INTEGER"), cls(None, FILM))), grounded(dt(RATING, "INTEGER")), "P",
         tags=["target_authority"]),
    case("scope-not-condition", "scope", "It must have a title.", [t("title")],
         G(card_r("@title", 1)), ok(card(TITLE, 1)), grounded(card(TITLE, 1)),
         focus=("configured", B, "CLASS"), scope=("When defining a Book, it must have a title.", "a Book")),
    case("scope-as-condition", "scope", "It must have a title.", [t("title")],
         G(log_r("AND", card_r("@title", 1), vt_r(None, **{"class": "@Book"}))),
         ok(AND(card(TITLE, 1), cls(None, B))), grounded(card(TITLE, 1)), "P",
         focus=("configured", B, "CLASS"), scope=("When defining a Book, it must have a title.", "a Book"),
         tags=["target_authority"]),
]

# --- layer 2: historical oracle (final Grounder attempt) ------------------------------------------------

DBO = "http://dbpedia.org/ontology/"
CHEM = "https://w3id.org/chemrof/"
EPO = "http://data.europa.eu/a4g/ontology#"
EDI = "https://purl.org/edifact/ontology#"
DCT = "http://purl.org/dc/terms/"
SNIK = "http://www.snik.eu/ontology/meta/"


def hist(oracle, diagnosis, rationale, tags=()):
    return {"oracle": oracle, "diagnosis": diagnosis, "rationale": rationale, "tags": list(tags)}


HISTORICAL = {
    "dbpedia-6/C1": hist(
        grounded(AND(dt(DBO + "rating", "INTEGER"), cmp(DBO + "rating", ">=", "1"), cmp(DBO + "rating", "<=", "5"))),
        "C", "Integer between 1 and 5 on rating; nothing requires a rating to exist. The Grounder adds min_count 1, "
             "which the prompt's existence rule ('a condition that triggers on a value presupposes it') asks for.",
        ["comparison", "datatype", "existence_rule"]),
    "chemrof-13/C1": hist(
        grounded(card(CHEM + "elemental_charge", None, 1),
                 sibling_meanings=[dt(CHEM + "elemental_charge", "INTEGER")]),
        "O", "Only 'at most one elemental charge'. The INTEGER datatype is C2's meaning, read from the source "
             "requirement; min_count 0 is vacuous.", ["cardinality", "min_count_0"]),
    "chemrof-13/C2": hist(
        grounded(any_of=[IF(card(CHEM + "elemental_charge", 1), dt(CHEM + "elemental_charge", "INTEGER")),
                         dt(CHEM + "elemental_charge", "INTEGER")]),
        "A", "A whole-number integer, if present; 'net difference of protons minus electrons' documents the value. "
             "Representable with the historical contract (IF_THEN root, as its operator demands), yet DIRECT: the "
             "historical system produced SPARQL for it.", ["datatype", "direct_representable"]),
    "chemrof-24/C1": hist(
        grounded(CLOSED([], [RDF_TYPE])),
        "N", "A closed node whose only exception is rdf:type: CLOSED with ignored rdf:type. No CLOSED kind and no "
             "way to authorize rdf:type in the Grounder contract.", ["closed", "step10_kind"]),
    "snik-4/C1": hist(
        gap(("MISSING_TERM", "C1.M4", "property")),
        "A", "On the evidence it had, 'categorized as' is linked to rdf:value, which does not fit (the gold walks "
             "rdfs:subClassOf/rdf:type): the right outcome is a MISSING_TERM on that mention, not DIRECT. With the "
             "right terms the meaning is NOT(REQUIRED_VALUE(subClassOf/type, Role)): see the synthetic NOT cases "
             "(root operator lock).", ["not", "hasValue", "sequence_path", "linker_mislink"]),
    "dbpedia-9/C1": hist(
        grounded(any_of=[sf(DBO + "countryCode", "^[A-Z]{2}$"),
                         AND(sf(DBO + "countryCode", "^[A-Z]{2}$"), sf(DBO + "countryCode", None, 2, 2))]),
        "N", "Two uppercase letters: a pattern the text describes but does not write (the contract only accepts a "
             "verbatim pattern).", ["pattern", "derived_pattern"]),
    "chemrof-15/C12": hist(
        grounded(sf(CHEM + "inchi_atom_connections_sublayer", "^c")),
        "N", "Begins with 'c': a derived pattern, refused as not written (invalid_literal) twice.",
        ["pattern", "derived_pattern"]),
    "dcat-14/C2": hist(
        grounded(any_of=[IF(card("http://www.w3.org/2004/02/skos/core#notation", 1),
                            nk("http://www.w3.org/2004/02/skos/core#notation", "LITERAL")),
                         nk("http://www.w3.org/2004/02/skos/core#notation", "LITERAL")]),
        "N", "A literal rather than a web link: nodeKind Literal (gold sh:nodeKind sh:Literal). The Grounder wrote "
             "DATATYPE STRING, the only approximation its contract allows.", ["nodeKind", "step10_kind"]),
    "epo-35/C2": hist(
        grounded(AND(card(EPO + "specifiesBuyer", 1, 1), cls(EPO + "specifiesBuyer", EPO + "Buyer"),
                     nk(EPO + "specifiesBuyer", "IRI"))),
        "N", "Exactly one Buyer given as an identifier URL: cardinality, class and nodeKind IRI. The node kind "
             "cannot be emitted.", ["nodeKind", "class", "step10_kind"]),
    "dcat-15/C12": hist(
        grounded(nk(DCT + "publisher", "IRI")),
        "N", "Publisher as an identifier URL: nodeKind IRI. The Grounder reports 'URL' as a missing class (a false "
             "gap born of the missing NODE_KIND).", ["nodeKind", "false_gap", "step10_kind"]),
    "invoice-53/C1": hist(
        grounded(OR(card(EDI + "hasProductIdentification", 1), card(EDI + "itemNumberSupplier", 1))),
        None, "Either identification: OR of two existence tests (operator OR). Correct.", ["or", "positive"]),
    "dcat-16/C4": hist(
        grounded(EVERY(DCT + "modified", OR(dt(None, "DATE"), dt(None, "DATETIME")))),
        "N", "Each modification date is a date or a date-time: value-level OR (EVERY_VALUE). The Grounder's OR was "
             "refused (no logical operator), then its DIRECT reply was invalid.", ["every_value", "or",
                                                                                   "root_operator_lock"]),
    "dcat-15/C14": hist(
        grounded(any_of=[AND(card(DCT + "modified", None, 1), OR(dt(DCT + "modified", "DATE"),
                                                                  dt(DCT + "modified", "DATETIME"))),
                         AND(card(DCT + "modified", None, 1), EVERY(DCT + "modified", OR(dt(None, "DATE"),
                                                                                          dt(None, "DATETIME"))))]),
        "A", "At most one modified date, a date or a date-time. With at most one value the flattened OR is as "
             "faithful as EVERY_VALUE, and was emittable (OR nested in an AND root). DIRECT instead.",
        ["or", "every_value", "direct_representable"]),
    "chemrof-16/C5": hist(
        grounded(CLOSED([], [RDF_TYPE])),
        "N", "No outside properties other than system types: CLOSED with ignored rdf:type. The Grounder degraded it "
             "to max_count 0 on id, which forbids a property the model allows. (The declared properties belong to "
             "the requirement's other constraints: a per-constraint Grounder does not see them.)",
        ["closed", "closed_degraded", "step10_kind"]),
    "chemrof-73/C12": hist(
        NOTHING, "K", "'May feature one or more SMILES strings' states nothing checkable; min_count 0 is vacuous.",
        ["min_count_0", "optional"]),
    "chemrof-15/C13": hist(
        grounded(AND(card(CHEM + "is_radical", None, 1), dt(CHEM + "is_radical", "BOOLEAN"))),
        "K", "A single boolean may be provided: at most one, boolean. Only divergence: a vacuous min_count 0 (the "
             "101-node min0+max1 pattern).", ["min_count_0", "datatype"]),
    "invoice-52/C1": hist(
        grounded(AND(card(EDI + "dateOrderNumberSupplier", 1, 1), dt(EDI + "dateOrderNumberSupplier", "STRING"))),
        "N", "Exactly one date, a string. The Decomposer labelled it IF_THEN ('When defining an item record'), so "
             "the reader demands an IF_THEN root; the Grounder wrapped it in IF(min_count 0, ...), a vacuous "
             "trigger.", ["root_operator_lock", "min_count_0", "decomposer_operator"]),
    "snik-7/C9": hist(
        grounded(card(SNIK + "softwareProduct", None, 0)), "K",
        "Must not include software products: max_count 0. The Grounder wrote it as min_count 0 + max_count 0: right, "
        "plus a vacuous lower bound.", ["cardinality", "min_count_0"]),
    "epo-1/C6": hist(
        grounded(AND(card(EPO + "concernsProcedure", 1, 1), cls(EPO + "concernsProcedure", EPO + "Procedure"))),
        None, "Exactly one Procedure: cardinality and class. Correct.", ["class", "positive"]),
    "invoice-23/C1": hist(
        gap(("MISSING_TERM", "C1.M2", "class")), None,
        "The Buyer role condition needs a term the input lacks ('Buyer' is linked to a country-code property): a "
        "real gap.", ["gap", "real_gap"]),
    "invoice-50/C1": hist(
        grounded(card(EDI + "hasNetPriceOfItem", 1, 1)),
        "N", "Exactly one net price. 'individual article' is the item itself, not a missing individual: a false "
             "gap; the faithful form is also blocked by the Decomposer's IF_THEN label.",
        ["false_gap", "root_operator_lock", "decomposer_operator"]),
    "dcat-16/C2": hist(
        grounded(cls("http://xmlns.com/foaf/0.1/primaryTopic", "http://www.w3.org/ns/dcat#Dataset"),
                 sibling_meanings=[card("http://xmlns.com/foaf/0.1/primaryTopic", 1, 1)]),
        "O", "Categorized as a dataset: the class only. 'Exactly one' is C1's meaning, imported from the source "
             "requirement.", ["class", "context_misuse"]),
    "chemrof-12/C2": hist(
        grounded(any_of=[IF(card(CHEM + "elemental_charge", 1), AND(dt(CHEM + "elemental_charge", "INTEGER"),
                                                                    cmp(CHEM + "elemental_charge", ">=", "1"))),
                         AND(dt(CHEM + "elemental_charge", "INTEGER"), cmp(CHEM + "elemental_charge", ">=", "1"))]),
        None, "If present, a whole number >= 1 (IF_THEN, as its operator demands). Correct.",
        ["if_then", "comparison", "positive"]),
    "chemrof-58/C7": hist(
        grounded(card(CHEM + "inchi_string", None, 1)),
        "D", "Focus SUBJECTS_OF inchi_string: the focus is the subject, so the path walks inchi_string forward. "
             "The Grounder walks it backwards (^inchi_string), plus a vacuous min_count 0.",
        ["subjects_of_focus", "inverse_path", "min_count_0"]),
    "chemrof-73/C11": hist(
        grounded(card(CHEM + "inchi_chemical_sublayer", None, 1)),
        "D", "At most one sublayer on a SUBJECTS_OF focus: the path is the property forward; the Grounder wrote "
             "^p/p.", ["subjects_of_focus", "sequence_path", "min_count_0"]),
    "dbpedia-4/C1": hist(
        grounded(AND(dt(DBO + "height", "DECIMAL"), cmp(DBO + "height", ">", "0", "DECIMAL"))),
        "N", "Positive decimal: DECIMAL and > 0. The 0 is not written, and the contract only takes written "
             "literals.", ["comparison", "unwritten_literal"]),
    "chemrof-30/C1": hist(
        DIRECT, None, "Pairwise transitive connectivity: outside the IR. DIRECT is right.", ["direct", "positive"]),
    "invoice-6/C3": hist(
        grounded(sf(EDI + "orderNumberSupplier", None, None, 35)), None,
        "At most 35 characters on a SUBJECTS_OF focus, path forward. Correct.", ["length", "positive"]),
}


# --- the layer 1 cases the contract change moved, deliberately ----------------------------------
# For each case whose reader behaviour changed: what the reader does with the case's reply (``reader``;
# ``"oracle"`` = exactly the case's oracle IR), the oracle's first divergence under the contract
# (``diagnosis``), why, and — only where the reply had to carry a field the contract requires — the reply
# (``reply``). The oracle meaning of a case never changes: the earlier diagnosis stays recorded in the case itself.
STEP12 = {
    "card-optional-at-most-one": {"reader": {"ir": card(EX + "author", None, 1)}, "diagnosis": None,
                                  "why": "min_count 0 is dropped beside its upper bound: max_count 1 only"},
    "card-optional-only": {"reader": {"status": "NO_CONSTRAINT"}, "diagnosis": None,
                           "why": "a lone min_count 0 states nothing: NO_CONSTRAINT (PERMISSION_ONLY), no artifact"},
    "datatype-float-unavailable": {"reader": {"ir": dt(EX + "code", "FLOAT")}, "diagnosis": None,
                                   "why": "FLOAT is in the Step 12 datatype list"},
    "datatype-lang_string-unavailable": {"reader": {"ir": dt(EX + "code", "LANG_STRING")}, "diagnosis": None,
                                         "why": "LANG_STRING is in the Step 12 datatype list"},
    "datatype-any_uri-unavailable": {"reader": {"ir": dt(EX + "code", "ANY_URI")}, "diagnosis": None,
                                     "why": "ANY_URI is in the Step 12 datatype list (an anyURI literal, stated)"},
    "datatype-double-unavailable": {"reader": {"ir": dt(EX + "code", "DOUBLE")}, "diagnosis": None,
                                    "why": "DOUBLE is in the Step 12 datatype list"},
    "nodekind-iri": {"reader": {"ir": nk(EX + "author", "IRI")}, "diagnosis": None,
                     "why": "NODE_KIND is model-emittable"},
    "nodekind-literal": {"reader": {"ir": nk(EX + "author", "LITERAL")}, "diagnosis": None,
                         "why": "NODE_KIND is model-emittable"},
    "nodekind-blank_node": {"reader": {"ir": nk(EX + "author", "BLANK_NODE")}, "diagnosis": None,
                            "why": "NODE_KIND is model-emittable"},
    "nodekind-blank_node_or_iri": {"reader": {"ir": nk(EX + "author", "BLANK_NODE_OR_IRI")}, "diagnosis": None,
                                   "why": "NODE_KIND is model-emittable"},
    "nodekind-iri-as-anyuri": {"reader": {"error": "unstated_semantics"}, "diagnosis": "L",
                               "why": "the STRING approximation of 'an IRI' is no longer accepted: no local word "
                                      "states a string"},
    "class-target-as-value": {"reader": {"error": "unauthorized_term"}, "diagnosis": "F",
                              "why": "target authority is not condition authority: the focus class is refused as a "
                                     "condition class"},
    "or-root-locked": {"reader": "oracle", "diagnosis": None,
                       "why": "logical_operator None is unspecified: an OR the text states is accepted"},
    "not-root-locked": {"reader": "oracle", "diagnosis": None,
                        "why": "logical_operator None is unspecified: a NOT the text states is accepted"},
    "every-value-langstring": {"reader": {"ir": OR(dt(EX + "description", "STRING"),
                                                   dt(EX + "description", "LANG_STRING"))}, "diagnosis": "J",
                               "why": "the flattened OR now parses (LANG_STRING exists, the explicit OR root kept); "
                                      "the oracle still reads it as the wrong structure: EVERY_VALUE was meant"},
    "closed": {"reader": "oracle", "diagnosis": None, "why": "CLOSED over the constraint's own authorized properties"},
    "closed-ignored": {"reader": "oracle", "diagnosis": None,
                       "why": "CLOSED with an ignored authorized property"},
    "open-shape": {"reader": {"status": "NO_CONSTRAINT"}, "diagnosis": None,
                   "why": "the lone min_count 0 is no artifact: NO_CONSTRAINT (OPEN_SHAPE, the text says the shape is "
                          "open)"},
    "direct-outside-ir": {"reply": {"status": "DIRECT_SYNTHESIS_REQUIRED", "reason_code": "unsupported_semantics",
                                    "detail": "an aggregate",
                                    "unrepresentable": {"feature": "AGGREGATE",
                                                        "phrase": "the sum of the pages of its chapters"},
                                    "expression": {"kind": "COMPLEX_CONDITION",
                                                   "condition": "the pages value equals the sum of the pages of the "
                                                                "chapters", "mentioned_properties": ["@pages"]}},
                          "reader": {"status": "DIRECT_SYNTHESIS_REQUIRED"}, "diagnosis": None,
                          "why": "DIRECT now names its unrepresentable feature (an aggregate) and the local phrase"},
    "direct-over-grounded": {"reader": {"error": "unstated_semantics"}, "diagnosis": "L",
                             "why": "the existence the reply invented is refused: no local word requires a value"},
    "direct-for-representable": {"reply": {"status": "DIRECT_SYNTHESIS_REQUIRED",
                                           "reason_code": "unsupported_semantics", "detail": "a limit",
                                           "unrepresentable": {"feature": "AGGREGATE", "phrase": "at most one author"},
                                           "expression": {"kind": "COMPLEX_CONDITION", "condition": "at most one author",
                                                          "mentioned_properties": ["@author"]}},
                                 "reader": {"error": "inadmissible_outcome"}, "diagnosis": "L",
                                 "why": "a representable bound cannot be DIRECT: its phrase states no unrepresentable "
                                        "feature"},
    "focus-as-condition": {"reader": {"error": "unauthorized_term"}, "diagnosis": "F",
                           "why": "the focus class (focus authority only) is refused as a condition class"},
    "scope-as-condition": {"reader": {"error": "unauthorized_term"}, "diagnosis": "F",
                           "why": "the configured focus is no condition term"},
    # The reader behaves as in; only the diagnosis moves: the oracle's meaning is no
    # longer a contract gap, so the first divergence is the reply's own mistake.
    "pattern-starts-with": {"diagnosis": "L", "why": "a derived pattern is emittable now (with its pattern_source); "
                                                    "this reply gives none, so it is refused (invalid_literal)"},
    "every-value-or-flattened": {"diagnosis": "J", "why": "EVERY_VALUE is emittable now; the flattened OR is the "
                                                         "reply's wrong structure"},
    "closed-as-max-zero": {"diagnosis": "J", "why": "CLOSED is emittable now; max_count 0 is the reply's wrong "
                                                   "structure"},
}
