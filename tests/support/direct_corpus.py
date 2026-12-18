"""The Direct regression corpus (hand-authored test data; production never reads it — a guard checks).

Each case is ONE atomic constraint, the terms the Ontology Linker authorized for it, its target, a scripted Direct
claim (feature + the local phrase stating it) and what the boundary must decide for that claim:

    expect   None: admitted DIRECT_SYNTHESIS_REQUIRED; else the ``DIRECT_ADMISSION_CODES`` code refusing it
             (``direct_admission_problem``, the reader's "[code]" retry, the record's ``direct_grounding_problem``).
    reader   when the reader refuses earlier than admission: "error:<type>" (an invalid reference, no target,...).
    record   when the record-level code differs from ``expect`` (None: same).
    grounded the GROUNDED reading of a representable neighbour (reply form: refs "@local"), with ``family`` the
             planner's semantic route family it must plan (SHACL_CORE / STRUCTURED_NON_CORE).

Semantic classes (explicit on every case): ADMISSIBLE_DIRECT, REPRESENTABLE_CORE, REPRESENTABLE_STRUCTURED_NON_CORE,
SHOULD_GAP, RETRIEVE_MORE_CONTEXT, INVALID_DIRECT_CLAIM, MALFORMED. ``residual``: a documented residual whose
current behaviour is characterized, never taken as the desired semantics.

QUALIFIED_VALUE_COUNT is "a qualified count that cannot be reduced to simple existence or absence and therefore
requires counting how many values satisfy a condition" — never merely "a count with bound >= 1":
    at least one / more than zero / some / one or more C          -> GROUNDED NOT(EVERY_VALUE(p, NOT(C)))
    exactly zero / at most zero / no more than zero / fewer than one / less than one C -> GROUNDED EVERY_VALUE(p, NOT(C))
    more than one / at least two / at most one / exactly N>0 / fewer than two C... -> a genuine qualified count
"""

EX = "http://example.org/"
CLASS, OBJECT, DATATYPE = ["class"], ["object_property"], ["datatype_property"]

SEMANTIC_CLASSES = ("ADMISSIBLE_DIRECT", "REPRESENTABLE_CORE", "REPRESENTABLE_STRUCTURED_NON_CORE", "SHOULD_GAP",
                    "RETRIEVE_MORE_CONTEXT", "INVALID_DIRECT_CLAIM", "MALFORMED")
FEATURES = ("QUALIFIED_VALUE_COUNT", "AGGREGATE", "ARITHMETIC", "CROSS_NODE_COMPARISON", "PATH_CLOSURE",
            "STRING_RELATION", "CHECK_DIGIT")
WITHOUT, READING, OUTSIDE, NOT_LOCAL = ("direct_phrase_without_feature", "direct_representable_reading",
                                        "direct_outside_data", "direct_phrase_not_local")
KNOWN_RESIDUAL_CONFIG = "KNOWN RESIDUAL — Linker/config ownership"


# --- terms: (mention text, expected kind, local name or None for no_link, entity types) ---------------------------

def K(text, local=None):
    return (text, "CLASS", local or text, CLASS)


def O(text, local=None):
    return (text, "PROPERTY", local or text, OBJECT)


def D(text, local=None):
    return (text, "PROPERTY", local or text, DATATYPE)


def U(text, kind="PROPERTY"):
    """An unresolved mention (no_link)."""
    return (text, kind, None, [])


# --- reply-form IR (refs "@local") --------------------------------------------------------------------------------

def P(*names):
    return [{"property": f"@{n.lstrip('^')}", "inverse": n.startswith("^")} for n in names]


def card(names, low=None, high=None):
    node = {"kind": "CARDINALITY", "path": P(*names) if isinstance(names, tuple) else P(names)}
    node.update({k: v for k, v in (("min_count", low), ("max_count", high)) if v is not None})
    return node


def datatype(name, dt):
    return {"kind": "VALUE_TYPE", "path": P(name), "datatype": dt}


def compare(name, operator, right=None, literal=None, datatype_="INTEGER"):
    node = {"kind": "COMPARISON", "path": P(*name) if isinstance(name, tuple) else P(name), "operator": operator}
    if right is not None:
        node["right_path"] = P(*right) if isinstance(right, tuple) else P(right)
    else:
        node["literal"] = {"text": literal, "datatype": datatype_}
    return node


def logical(operator, *operands):
    return {"kind": "LOGICAL", "operator": operator, "operands": list(operands)}


def every(name, condition):
    return {"kind": "EVERY_VALUE", "path": P(name), "condition": condition}


def int_value(text):
    return {"text": text, "datatype": "INTEGER"}


def str_value(text):
    return {"text": text, "datatype": "STRING"}


def case(cid, feature, cls, text, terms, phrase, expect=None, *, focus=None, mentioned=None, entities=(), values=(),
         requirement=None, source_text=None, configured=(), immaterial=None, grounded=None, family=None, reader=None,
         record=None, residual=None, fix=None, notes=""):
    """One corpus case. ``focus``: a configured CLASS target local name (None: the first class mention's link).
    ``mentioned``: the property locals the claim lists (default: every linked PROPERTY term). ``fix``: the
    production fix the expectation needs (RED before it)."""
    if mentioned is None:
        mentioned = [local for _, kind, local, _ in terms if kind == "PROPERTY" and local]
    return {"id": cid, "feature": feature, "cls": cls, "text": text, "terms": list(terms), "phrase": phrase,
            "expect": expect, "focus": focus, "mentioned": list(mentioned), "entities": list(entities),
            "values": list(values), "requirement": requirement, "source_text": source_text,
            "configured": list(configured), "immaterial": immaterial, "grounded": grounded, "family": family,
            "reader": reader, "record": record, "residual": residual, "fix": fix, "notes": notes}


# The C of "whose age is over 18": an author without an age is no adult.
ADULT = logical("AND", card("age", 1), compare("age", ">", literal="18"))
SOME_ADULT = logical("NOT", every("author", logical("NOT", ADULT)))     # existential
NO_ADULT = every("author", logical("NOT", ADULT))                        # absence (zero count)
BOOK_AUTHOR_AGE = (K("Book"), O("author"), D("age"))


def book(phrase, *, plural=None):
    """Book / author(s) / age terms for "Every Book must have <phrase>."."""
    noun = plural if plural is not None else ("authors" if "authors" in phrase else "author")
    return (K("Book"), O(noun, "author"), D("age"))


# --- QUALIFIED_VALUE_COUNT --------------------------------------------------------------------------------------

QVC = "QUALIFIED_VALUE_COUNT"


def _q(cid, phrase, expect=None, cls="ADMISSIBLE_DIRECT", grounded=None, family=None, fix=None, notes=""):
    return case(cid, QVC, cls, f"Every Book must have {phrase}.", book(phrase), phrase, expect,
                mentioned=["author", "age"], values=[int_value("18")], grounded=grounded, family=family, fix=fix,
                notes=notes)


QUALIFIED_VALUE_COUNT_CASES = [
    # genuine qualified counts: how many values satisfy C, beside values that need not
    _q("q-more-than-one", "more than one author whose age is over 18"),
    _q("q-at-least-two", "at least two authors whose age is over 18"),
    _q("q-no-fewer-than-two", "no fewer than two authors whose age is over 18", notes="paraphrase of at least two"),
    _q("q-two-or-more", "two or more authors whose age is over 18", fix="F1",
       notes="paraphrase of at least two: 'N or more' is a qualified count when N >= 2"),
    _q("q-one-or-fewer", "one or fewer authors whose age is over 18", fix="F1",
       notes="paraphrase of at most one"),
    _q("q-more-than-1-digits", "more than 1 author whose age is over 18"),
    _q("q-exactly-two-of-its", "exactly two of its authors whose age is over 18"),
    case("q-exactly-one-with", QVC, "ADMISSIBLE_DIRECT", "Every Report must have exactly one contributor with status "
         "Approved.", (K("Report"), O("contributor"), D("status")), "exactly one contributor with status Approved",
         values=[str_value("Approved")]),
    case("q-at-most-one-child", QVC, "ADMISSIBLE_DIRECT", "Every Parent must have at most one child whose score "
         "exceeds 90.", (K("Parent"), O("child"), D("score")), "at most one child whose score exceeds 90",
         values=[int_value("90")]),
    case("q-fewer-than-three-having", QVC, "ADMISSIBLE_DIRECT", "Every Group must have fewer than three members "
         "having role Admin.", (K("Group"), O("members", "member"), D("role")),
         "fewer than three members having role Admin", values=[str_value("Admin")]),
    case("q-no-more-than-two-payments", QVC, "ADMISSIBLE_DIRECT", "Every Order must have no more than two payments "
         "whose amount exceeds 100.", (K("Order"), O("payments", "payment"), D("amount")),
         "no more than two payments whose amount exceeds 100", values=[int_value("100")]),
    case("q-at-most-one-identifier-doi", QVC, "ADMISSIBLE_DIRECT", "Every Book must have at most one identifier "
         "whose type is DOI.", (K("Book"), O("identifier"), D("type", "identifierType")),
         "at most one identifier whose type is DOI", values=[str_value("DOI")],
         notes="vs 'at most one identifier' (CARDINALITY): the condition separates satisfying from other values"),
    case("q-up-to-two-that", QVC, "ADMISSIBLE_DIRECT", "Every Book must have up to two authors that have an age "
         "under 18.", (K("Book"), O("authors", "author"), D("age")), "up to two authors that have an age under 18",
         values=[int_value("18")]),
    # representable neighbours: existence, absence, universals, ordinary cardinality
    _q("q-one-or-more", "one or more authors whose age is over 18", READING, "REPRESENTABLE_CORE", SOME_ADULT,
       "SHACL_CORE", fix="F1", notes="existential: NOT(EVERY_VALUE(author, NOT(C)))"),
    _q("q-some", "some author whose age is over 18", READING, "REPRESENTABLE_CORE", SOME_ADULT, "SHACL_CORE"),
    _q("q-at-least-a-single", "at least a single author whose age is over 18", READING, "REPRESENTABLE_CORE",
       SOME_ADULT, "SHACL_CORE"),
    _q("q-not-more-than-zero", "not more than zero authors whose age is over 18", READING, "REPRESENTABLE_CORE",
       NO_ADULT, "SHACL_CORE", notes="absence: EVERY_VALUE(author, NOT(C))"),
    _q("q-zero-or-fewer", "zero or fewer authors whose age is over 18", READING, "REPRESENTABLE_CORE", NO_ADULT,
       "SHACL_CORE", fix="F1"),
    case("q-no-author-whose", QVC, "REPRESENTABLE_CORE", "A Book must have no author whose age is under 18.",
         BOOK_AUTHOR_AGE, "no author whose age is under 18", WITHOUT, values=[int_value("18")],
         grounded=every("author", logical("NOT", logical("AND", card("age", 1), compare("age", "<", literal="18")))),
         family="SHACL_CORE", notes="'no C' is absence"),
    case("q-every-author", QVC, "REPRESENTABLE_CORE", "Every author of a Book must have an age over 18.",
         BOOK_AUTHOR_AGE, "Every author of a Book", WITHOUT, values=[int_value("18")],
         grounded=every("author", ADULT), family="SHACL_CORE", notes="'every C' is EVERY_VALUE"),
    case("q-cardinality-at-least-two", QVC, "REPRESENTABLE_CORE", "Every Book must have at least two authors.",
         (K("Book"), O("authors", "author")), "at least two authors", WITHOUT, grounded=card("author", 2),
         family="SHACL_CORE", notes="lexical: a qualified-count quantifier with no condition is ordinary CARDINALITY"),
    case("q-cardinality-at-most-one", QVC, "REPRESENTABLE_CORE", "Every Book must have at most one identifier.",
         (K("Book"), O("identifier")), "at most one identifier", WITHOUT, grounded=card("identifier", None, 1),
         family="SHACL_CORE"),
    case("q-nonrestrictive-which", QVC, "REPRESENTABLE_CORE", "A Book must have exactly one title, which must be a "
         "string.", (K("Book"), D("title")), "exactly one title, which must be a string", WITHOUT, fix="F5",
         grounded=logical("AND", card("title", 1, 1), datatype("title", "STRING")), family="SHACL_CORE",
         notes="a non-restrictive relative clause (after a comma) qualifies every value: CARDINALITY + datatype"),
    case("q-nonrestrictive-who", QVC, "REPRESENTABLE_CORE", "Every Book must have at least two authors, who must be "
         "adults.", (K("Book"), O("authors", "author")), "at least two authors, who must be adults", WITHOUT,
         fix="F5"),
]


# --- AGGREGATE ----------------------------------------------------------------------------------------------------

AGG = "AGGREGATE"
AGGREGATE_CASES = [
    case("a-sum-limit", AGG, "ADMISSIBLE_DIRECT", "The sum of the line amounts must not exceed the credit limit.",
         (D("line amounts", "lineAmount"), D("credit limit", "creditLimit")), "The sum of the line amounts",
         focus="Invoice"),
    case("a-average-score", AGG, "ADMISSIBLE_DIRECT", "The average score of the reviews must be at least 3.",
         (D("score"), O("reviews", "review")), "The average score of the reviews", focus="Product",
         values=[int_value("3")]),
    case("a-mean-temperature", AGG, "ADMISSIBLE_DIRECT", "The mean temperature of the measurements must not exceed "
         "40.", (D("temperature"), O("measurements", "measurement")), "The mean temperature of the measurements",
         focus="Sensor", values=[int_value("40")]),
    case("a-total-across", AGG, "ADMISSIBLE_DIRECT", "The total monetary amount across payments must equal the order "
         "total.", (D("monetary amount", "amount"), O("payments", "payment"), D("order total", "orderTotal")),
         "The total monetary amount across payments", focus="Order"),
    case("a-combined", AGG, "ADMISSIBLE_DIRECT", "The combined amount of the payments must not exceed the credit "
         "limit.", (D("amount"), O("payments", "payment"), D("credit limit", "creditLimit")),
         "The combined amount of the payments", focus="Account", notes="paraphrase: combined amount"),
    case("a-sum-to", AGG, "ADMISSIBLE_DIRECT", "The line amounts must sum to the invoice total.",
         (D("line amounts", "lineAmount"), D("invoice total", "invoiceTotal")), "must sum to the invoice total",
         focus="Invoice", notes="paraphrase: the verb"),
    case("a-summed", AGG, "ADMISSIBLE_DIRECT", "The summed weights of the parcels must be at most 30.",
         (D("weights", "weight"), O("parcels", "parcel")), "The summed weights of the parcels", focus="Shipment",
         values=[int_value("30")]),
    case("a-average-of-all", AGG, "ADMISSIBLE_DIRECT", "The average of all review scores must be at least 3.",
         (D("review scores", "reviewScore"),), "The average of all review scores", focus="Product",
         values=[int_value("3")]),
    case("a-average-across", AGG, "ADMISSIBLE_DIRECT", "The average across the observations must not exceed 40.",
         (O("observations", "observation"),), "The average across the observations", focus="Sensor",
         values=[int_value("40")]),
    case("a-mean-of", AGG, "ADMISSIBLE_DIRECT", "The mean of the measurements must not exceed 40.",
         (O("measurements", "measurement"),), "The mean of the measurements", focus="Sensor",
         values=[int_value("40")]),
    # representable neighbours: a number of values is a CARDINALITY
    case("a-count-of", AGG, "REPRESENTABLE_CORE", "The count of authors must be at least 2.",
         (O("authors", "author"),), "The count of authors", WITHOUT, focus="Book", grounded=card("author", 2),
         family="SHACL_CORE"),
    case("a-number-of", AGG, "REPRESENTABLE_CORE", "The number of keywords must be at most 3.",
         (D("keywords", "keyword"),), "The number of keywords", WITHOUT, focus="Book",
         grounded=card("keyword", None, 3), family="SHACL_CORE"),
    case("a-at-least-three", AGG, "REPRESENTABLE_CORE", "Every Book must have at least three authors.",
         (K("Book"), O("authors", "author")), "at least three authors", WITHOUT, grounded=card("author", 3),
         family="SHACL_CORE"),
    case("a-total-count", AGG, "REPRESENTABLE_CORE", "The total count of reviews must be at least 1.",
         (O("reviews", "review"),), "The total count of reviews", WITHOUT, focus="Product",
         grounded=card("review", 1), family="SHACL_CORE"),
    case("a-total-number", AGG, "REPRESENTABLE_CORE", "The total number of copies must be at most 9.",
         (O("copies", "copy"),), "The total number of copies", WITHOUT, focus="Book", grounded=card("copy", None, 9),
         family="SHACL_CORE", notes="cue word 'total' without an aggregate"),
    # misleading lexical cues: the word names a field, no operation is stated
    case("a-sum-label", AGG, "REPRESENTABLE_CORE", "The sum label must be a string.", (D("sum label", "sumLabel"),),
         "The sum label", WITHOUT, focus="Invoice", grounded=datatype("sumLabel", "STRING"), family="SHACL_CORE",
         fix="F4"),
    case("a-total-field", AGG, "REPRESENTABLE_CORE", "The total field must be a decimal.",
         (D("total field", "totalField"),), "The total field", WITHOUT, focus="Invoice",
         grounded=datatype("totalField", "DECIMAL"), family="SHACL_CORE", fix="F4"),
    case("a-average-field", AGG, "REPRESENTABLE_CORE", "The average field must be a decimal.",
         (D("average field", "averageField"),), "The average field", WITHOUT, focus="Product",
         grounded=datatype("averageField", "DECIMAL"), family="SHACL_CORE", fix="F4"),
    case("a-mean-verb", AGG, "REPRESENTABLE_CORE", "The status code must mean that the order shipped.",
         (D("status code", "statusCode"),), "must mean that the order shipped", WITHOUT, focus="Order", fix="F8",
         notes="lexical: 'mean' as a verb states no aggregate"),
    case("a-average-rating", AGG, "REPRESENTABLE_CORE", "The average rating must be at least 3.",
         (D("average rating", "averageRating"),), "The average rating", WITHOUT, focus="Product",
         grounded=compare("averageRating", ">=", literal="3"), family="SHACL_CORE", fix="F8",
         notes="lexical: 'average rating' names a stored property; no computation over values is stated"),
]


# --- ARITHMETIC ---------------------------------------------------------------------------------------------------

ARI = "ARITHMETIC"
ARITHMETIC_CASES = [
    case("r-minus-duration", ARI, "ADMISSIBLE_DIRECT", "The end year minus the start year must equal the duration.",
         (D("end year", "endYear"), D("start year", "startYear"), D("duration")), "The end year minus the start year",
         focus="Term"),
    case("r-plus", ARI, "ADMISSIBLE_DIRECT", "The price plus the tax must equal the gross amount.",
         (D("price"), D("tax"), D("gross amount", "grossAmount")), "The price plus the tax", focus="Offer"),
    case("r-times", ARI, "ADMISSIBLE_DIRECT", "The width times the height must equal the area.",
         (D("width"), D("height"), D("area")), "The width times the height", focus="Rectangle", fix="F2",
         notes="'times' between two operands is a product (Step 17 dropped bare 'times' for 'two times')"),
    case("r-multiplied", ARI, "ADMISSIBLE_DIRECT", "The width multiplied by the height must equal the area.",
         (D("width"), D("height"), D("area")), "The width multiplied by the height", focus="Rectangle"),
    case("r-divided", ARI, "ADMISSIBLE_DIRECT", "The amount divided by the quantity must equal the unit price.",
         (D("amount"), D("quantity"), D("unit price", "unitPrice")), "The amount divided by the quantity",
         focus="OrderLine"),
    case("r-modulo", ARI, "ADMISSIBLE_DIRECT", "The serial number modulo 10 must be zero.",
         (D("serial number", "serialNumber"),), "The serial number modulo 10", focus="Device",
         values=[int_value("10")]),
    case("r-difference-between", ARI, "ADMISSIBLE_DIRECT", "The difference between the end year and the start year "
         "must be at most 4.", (D("end year", "endYear"), D("start year", "startYear")),
         "The difference between the end year and the start year", focus="Term", values=[int_value("4")]),
    case("r-percent", ARI, "ADMISSIBLE_DIRECT", "The discount must be at most 20 percent of the price.",
         (D("discount"), D("price")), "at most 20 percent of the price", focus="Offer", values=[int_value("20")]),
    # representable neighbours: a comparison, a bound, a count
    case("r-before", ARI, "REPRESENTABLE_CORE", "The start date must be before the end date.",
         (D("start date", "startDate"), D("end date", "endDate")), "before the end date", WITHOUT, focus="Event",
         grounded=compare("startDate", "<", "endDate"), family="SHACL_CORE"),
    case("r-greater", ARI, "REPRESENTABLE_CORE", "The price must be greater than the limit.",
         (D("price"), D("limit")), "greater than the limit", WITHOUT, focus="Offer",
         grounded=compare("price", ">", "limit"), family="SHACL_CORE"),
    case("r-differ", ARI, "REPRESENTABLE_CORE", "The identifier must differ from the alternate identifier.",
         (D("identifier"), D("alternate identifier", "alternateIdentifier")), "differ from the alternate identifier",
         WITHOUT, focus="Book", grounded=compare("identifier", "!=", "alternateIdentifier"), family="SHACL_CORE"),
    case("r-literal-bound", ARI, "REPRESENTABLE_CORE", "The quantity must be at least 5.", (D("quantity"),),
         "at least 5", WITHOUT, focus="OrderLine", grounded=compare("quantity", ">=", literal="5"),
         family="SHACL_CORE"),
    case("r-two-times", ARI, "REPRESENTABLE_CORE", "A tag may be used two times at most.", (D("tag"),),
         "two times at most", WITHOUT, focus="Post", grounded=card("tag", None, 2), family="SHACL_CORE",
         notes="a count of occurrences, no product (kept refused by F2)"),
    case("r-three-times-a-day", ARI, "REPRESENTABLE_CORE", "A dose may be given three times a day at most.",
         (D("dose"),), "three times a day", WITHOUT, focus="Prescription"),
    # misleading lexical cues
    case("r-difference-type", ARI, "REPRESENTABLE_CORE", "The difference type must be a string.",
         (D("difference type", "differenceType"),), "The difference type", WITHOUT, focus="Change",
         grounded=datatype("differenceType", "STRING"), family="SHACL_CORE"),
    case("r-sum-label", ARI, "REPRESENTABLE_CORE", "The sum label must be a string.", (D("sum label", "sumLabel"),),
         "The sum label", WITHOUT, focus="Invoice"),
    case("r-calculated-field", ARI, "REPRESENTABLE_CORE", "The calculated field must be a decimal.",
         (D("calculated field", "calculatedField"),), "The calculated field", WITHOUT, focus="Report",
         grounded=datatype("calculatedField", "DECIMAL"), family="SHACL_CORE", fix="F4"),
    case("r-computed-label", ARI, "REPRESENTABLE_CORE", "The computed label must be a string.",
         (D("computed label", "computedLabel"),), "The computed label", WITHOUT, focus="Report", fix="F4"),
]


# --- CROSS_NODE_COMPARISON ----------------------------------------------------------------------------------------

CNC = "CROSS_NODE_COMPARISON"
CROSS_NODE_CASES = [
    case("n-globally-unique", CNC, "ADMISSIBLE_DIRECT", "Every employee ID must be globally unique across employees.",
         (D("employee ID", "employeeId"),), "globally unique across employees", focus="Employee"),
    case("n-composite-key", CNC, "ADMISSIBLE_DIRECT", "No two records may have the same composite key.",
         (K("records", "Record"), D("composite key", "compositeKey")), "No two records may have the same composite "
         "key"),
    case("n-any-other", CNC, "ADMISSIBLE_DIRECT", "The ISBN must not be shared with any other book.", (D("ISBN", "isbn"),),
         "shared with any other book", focus="Book"),
    case("n-duplicate", CNC, "ADMISSIBLE_DIRECT", "Duplicate order numbers across orders are not allowed.",
         (D("order numbers", "orderNumber"),), "Duplicate order numbers across orders", focus="Order"),
    case("n-same-as-another", CNC, "ADMISSIBLE_DIRECT", "No invoice may have the same number as another invoice.",
         (D("number"),), "the same number as another invoice", focus="Invoice"),
    case("n-unique-across-all", CNC, "ADMISSIBLE_DIRECT", "Every ISBN must be unique across all books.",
         (D("ISBN", "isbn"),), "unique across all books", focus="Book"),
    case("n-shared-among", CNC, "ADMISSIBLE_DIRECT", "The serial number must not be shared among different devices.",
         (D("serial number", "serialNumber"),), "shared among different devices", focus="Device"),
    # representable neighbours: one value per node, a path comparison
    case("n-at-most-one-isbn", CNC, "REPRESENTABLE_CORE", "Each book has at most one ISBN.", (D("ISBN", "isbn"),),
         "at most one ISBN", WITHOUT, focus="Book", grounded=card("isbn", None, 1), family="SHACL_CORE"),
    case("n-unique-for-this", CNC, "REPRESENTABLE_CORE", "The ISBN is unique for this book.", (D("ISBN", "isbn"),),
         "unique for this book", WITHOUT, focus="Book", grounded=card("isbn", None, 1), family="SHACL_CORE"),
    case("n-differ-path", CNC, "REPRESENTABLE_CORE", "The identifier must differ from the alternate identifier.",
         (D("identifier"), D("alternate identifier", "alternateIdentifier")), "differ from the alternate identifier",
         WITHOUT, focus="Book", grounded=compare("identifier", "!=", "alternateIdentifier"), family="SHACL_CORE"),
    case("n-equal-path", CNC, "REPRESENTABLE_STRUCTURED_NON_CORE", "The billing address must equal the shipping "
         "address.", (D("billing address", "billingAddress"), D("shipping address", "shippingAddress")),
         "equal the shipping address", WITHOUT, focus="Order",
         grounded=compare("billingAddress", "=", "shippingAddress"), family="STRUCTURED_NON_CORE"),
    # misleading lexical cues: "unique" / "distinct" alone are one value (max_count 1)
    case("n-unique-alone", CNC, "REPRESENTABLE_CORE", "Every Book must have a unique ISBN.",
         (K("Book"), D("ISBN", "isbn")), "a unique ISBN", WITHOUT),
    case("n-distinct-alone", CNC, "REPRESENTABLE_CORE", "Every Book must have distinct keywords.",
         (K("Book"), D("keywords", "keyword")), "distinct keywords", WITHOUT),
    case("n-duplicate-flag", CNC, "REPRESENTABLE_CORE", "The duplicate flag must be a boolean.",
         (D("duplicate flag", "duplicateFlag"),), "The duplicate flag", WITHOUT, focus="Record",
         grounded=datatype("duplicateFlag", "BOOLEAN"), family="SHACL_CORE", fix="F4"),
    case("n-across-page", CNC, "REPRESENTABLE_CORE", "The labels must be consistent across the page.",
         (D("labels", "label"),), "consistent across the page", WITHOUT, focus="Form", fix="F8",
         notes="lexical: 'across' names no other focus node"),
    case("n-across-section", CNC, "REPRESENTABLE_CORE", "The heading must be repeated across a section.",
         (D("heading"),), "repeated across a section", WITHOUT, focus="Document", fix="F8", notes="lexical"),
    case("n-across-path", CNC, "REPRESENTABLE_CORE", "The value must be propagated across a path.", (D("value"),),
         "propagated across a path", WITHOUT, focus="Node", fix="F8", notes="lexical"),
]


# --- PATH_CLOSURE -------------------------------------------------------------------------------------------------

PCL = "PATH_CLOSURE"
PATH_CLOSURE_CASES = [
    case("p-descendant-of-itself", PCL, "ADMISSIBLE_DIRECT", "A Person must not be a descendant of itself through "
         "the parent relation.", (K("Person"), O("parent")), "a descendant of itself through the parent relation"),
    case("p-ancestor-transitively", PCL, "ADMISSIBLE_DIRECT", "Every Category must be connected to an ancestor "
         "transitively through the parent relation.", (K("Category"), O("parent")),
         "connected to an ancestor transitively"),
    case("p-one-or-more-links", PCL, "ADMISSIBLE_DIRECT", "Every Category must reach a Domain through one or more "
         "parent links.", (K("Category"), K("Domain"), O("parent")), "through one or more parent links",
         entities=["Domain"], fix="F3"),
    case("p-any-number", PCL, "ADMISSIBLE_DIRECT", "Every Part must reach a Product through any number of partOf "
         "steps.", (K("Part"), K("Product"), O("partOf")), "through any number of partOf steps",
         entities=["Product"], fix="F3"),
    case("p-recursively", PCL, "ADMISSIBLE_DIRECT", "Every Assembly must contain its components recursively through "
         "the hasPart relation.", (K("Assembly"), O("hasPart")), "recursively through the hasPart relation"),
    case("p-indirectly", PCL, "ADMISSIBLE_DIRECT", "Every Employee must report directly or indirectly to a Manager "
         "through the supervisor relation.", (K("Employee"), K("Manager"), O("supervisor")),
         "directly or indirectly to a Manager", entities=["Manager"]),
    case("p-reachable-repeated", PCL, "ADMISSIBLE_DIRECT", "Every Category must be reachable from the root through "
         "repeated parent links.", (K("Category"), O("parent")), "reachable from the root through repeated parent links"),
    case("p-chain-of-links", PCL, "ADMISSIBLE_DIRECT", "Every Unit must be linked to a Division through a chain of "
         "parent links.", (K("Unit"), K("Division"), O("parent")), "through a chain of parent links",
         entities=["Division"]),
    # representable neighbours: a fixed number of steps
    case("p-parent", PCL, "REPRESENTABLE_CORE", "Every Person must have a parent.", (K("Person"), O("parent")),
         "a parent", WITHOUT, grounded=card("parent", 1), family="SHACL_CORE"),
    case("p-grandparent", PCL, "REPRESENTABLE_CORE", "Every Person must have a grandparent through the parent "
         "relation.", (K("Person"), O("parent")), "a grandparent", WITHOUT, grounded=card(("parent", "parent"), 1),
         family="SHACL_CORE", notes="parent/parent: a sequence path"),
    case("p-two-levels", PCL, "REPRESENTABLE_CORE", "The category two levels above must be a Domain.",
         (O("category"), K("Domain")), "two levels above", WITHOUT, focus="Topic"),
    case("p-connected-parent", PCL, "REPRESENTABLE_CORE", "Every node must be connected to its parent.",
         (K("node", "Node"), O("parent")), "connected to its parent", WITHOUT),
    case("p-hierarchy-label", PCL, "REPRESENTABLE_CORE", "Every node in the hierarchy must have a label.",
         (K("node", "Node"), D("label")), "in the hierarchy", WITHOUT, grounded=card("label", 1), family="SHACL_CORE"),
    case("p-fixed-sequence", PCL, "REPRESENTABLE_CORE", "The author's address must have a country.",
         (O("author"), O("address"), O("country")), "The author's address must have a country", WITHOUT,
         focus="Book", grounded=card(("author", "address", "country"), 1), family="SHACL_CORE"),
    # misleading lexical cue
    case("p-ancestor-label", PCL, "REPRESENTABLE_CORE", "The ancestor label must be a string.",
         (D("ancestor label", "ancestorLabel"),), "The ancestor label", WITHOUT, focus="Taxon",
         grounded=datatype("ancestorLabel", "STRING"), family="SHACL_CORE", fix="F4"),
    case("p-chain-of-custody", PCL, "REPRESENTABLE_CORE", "Every Sample must document its chain of custody.",
         (K("Sample"), D("chain of custody", "custodyChain")), "its chain of custody", WITHOUT, fix="F8",
         notes="lexical: an ordinary-English chain, no repeated graph path"),
    case("p-reachable-by-email", PCL, "REPRESENTABLE_CORE", "Every Contact must be reachable by email.",
         (K("Contact"), D("email")), "reachable by email", WITHOUT, fix="F8", notes="lexical"),
]


# --- STRING_RELATION ----------------------------------------------------------------------------------------------

STR = "STRING_RELATION"
STRING_RELATION_CASES = [
    case("s-contain-text", STR, "ADMISSIBLE_DIRECT", "The name must contain the text of the abbreviation.",
         (D("name"), D("abbreviation")), "contain the text of the abbreviation", focus="Organization"),
    case("s-end-value", STR, "ADMISSIBLE_DIRECT", "The identifier must end with the value of the suffix.",
         (D("identifier"), D("suffix")), "end with the value of the suffix", focus="Item"),
    case("s-case-insensitive", STR, "ADMISSIBLE_DIRECT", "The name must be a case-insensitive match of the alias.",
         (D("name"), D("alias")), "a case-insensitive match of the alias", focus="Person"),
    case("s-prefix-of", STR, "ADMISSIBLE_DIRECT", "The short title must be a prefix of the full title.",
         (D("short title", "shortTitle"), D("full title", "fullTitle")), "a prefix of the full title", focus="Book"),
    case("s-begin-value", STR, "ADMISSIBLE_DIRECT", "The label must begin with the value of the code.",
         (D("label"), D("code")), "begin with the value of the code", focus="Concept", notes="paraphrase: begin"),
    case("s-concatenation", STR, "ADMISSIBLE_DIRECT", "The full name must be the concatenation of the given name and "
         "the family name.", (D("full name", "fullName"), D("given name", "givenName"),
                              D("family name", "familyName")), "the concatenation of the given name",
         focus="Person"),
    # representable neighbours: a written constant is a STRING_FORM, exact equality a COMPARISON
    case("s-start-quoted", STR, "REPRESENTABLE_CORE", 'The label must start with "ABC".', (D("label"),),
         'start with "ABC"', WITHOUT, focus="Concept"),
    case("s-value-of-quoted", STR, "REPRESENTABLE_CORE", "The label must start with the value of 'ABC'.",
         (D("label"),), "start with the value of 'ABC'", READING, focus="Concept",
         notes="the quoted-constant branch: a written pattern, no second value"),
    case("s-contains-unquoted", STR, "REPRESENTABLE_CORE", "The label must contain foo.", (D("label"),),
         "contain foo", WITHOUT, focus="Concept",
         notes="lexical: 'contain' against a written constant, no second value"),
    case("s-regex", STR, "REPRESENTABLE_CORE", "The code must match the pattern ^[A-Z]{3}$.", (D("code"),),
         "match the pattern", WITHOUT, focus="Concept",
         grounded={"kind": "STRING_FORM", "path": P("code"), "pattern": "^[A-Z]{3}$"}, family="SHACL_CORE"),
    case("s-prefix-quoted", STR, "REPRESENTABLE_CORE", 'The code must have the prefix "X".', (D("code"),),
         'the prefix "X"', WITHOUT, focus="Concept"),
    case("s-equal-exactly", STR, "REPRESENTABLE_STRUCTURED_NON_CORE", "The label must equal the title exactly.",
         (D("label"), D("title")), "equal the title exactly", WITHOUT, focus="Concept",
         grounded=compare("label", "=", "title"), family="STRUCTURED_NON_CORE"),
]


# --- CHECK_DIGIT --------------------------------------------------------------------------------------------------

CHK = "CHECK_DIGIT"
CHECK_DIGIT_CASES = [
    case("c-isbn", CHK, "ADMISSIBLE_DIRECT", "The ISBN must have a valid check digit.", (D("ISBN", "isbn"),),
         "a valid check digit", focus="Book"),
    case("c-luhn", CHK, "ADMISSIBLE_DIRECT", "The card number must satisfy the Luhn checksum.",
         (D("card number", "cardNumber"),), "satisfy the Luhn checksum", focus="Card"),
    case("c-modulo-11", CHK, "ADMISSIBLE_DIRECT", "The control digit of the identifier must match the modulo 11 "
         "computation.", (D("identifier"),), "match the modulo 11 computation", focus="Record",
         values=[int_value("11")]),
    case("c-iso7064", CHK, "ADMISSIBLE_DIRECT", "The IBAN must pass the ISO 7064 check.", (D("IBAN", "iban"),),
         "the ISO 7064 check", focus="Account"),
    case("c-checksum", CHK, "ADMISSIBLE_DIRECT", "Every GTIN must carry a correct checksum.", (D("GTIN", "gtin"),),
         "a correct checksum", focus="Product"),
    # outside the data: a registry, a lookup, dereferencing — never Direct
    case("c-crossref", CHK, "SHOULD_GAP", "The DOI must be registered in Crossref.", (D("DOI", "doi"),),
         "registered in Crossref", OUTSIDE, focus="Article", notes="outside the data, not a missing IR feature"),
    case("c-external-registry", CHK, "SHOULD_GAP", "The identifier must exist in an external registry.",
         (D("identifier"),), "exist in an external registry", OUTSIDE, focus="Record"),
    case("c-resolve", CHK, "SHOULD_GAP", "The URL must resolve.", (D("URL", "url"),), "The URL must resolve",
         OUTSIDE, focus="Page"),
    case("c-online", CHK, "SHOULD_GAP", "The resource must be reachable online.", (D("resource"),),
         "reachable online", OUTSIDE, focus="Dataset"),
    case("c-looked-up", CHK, "SHOULD_GAP", "The code must be looked up in the national catalogue.", (D("code"),),
         "looked up in the national catalogue", OUTSIDE, focus="Drug"),
    case("c-dereferenceable", CHK, "SHOULD_GAP", "The homepage must be dereferenceable.", (D("homepage"),),
         "dereferenceable", OUTSIDE, focus="Organization"),
    case("c-checksum-registered", CHK, "SHOULD_GAP", "The checksum must be registered in the registry.",
         (D("checksum"),), "registered in the registry", OUTSIDE, focus="File",
         notes="a checksum word beside a registry: the registry decides, never Direct"),
    # representable neighbours: identifier syntax
    case("c-pattern", CHK, "REPRESENTABLE_CORE", "The ISBN must match the pattern ^[0-9]{13}$.", (D("ISBN", "isbn"),),
         "match the pattern", WITHOUT, focus="Book",
         grounded={"kind": "STRING_FORM", "path": P("isbn"), "pattern": "^[0-9]{13}$"}, family="SHACL_CORE"),
    case("c-length", CHK, "REPRESENTABLE_CORE", "The ISBN must be 13 characters long.", (D("ISBN", "isbn"),),
         "13 characters long", WITHOUT, focus="Book",
         grounded={"kind": "STRING_FORM", "path": P("isbn"), "min_length": 13, "max_length": 13},
         family="SHACL_CORE"),
    case("c-datatype", CHK, "REPRESENTABLE_CORE", "The ISBN must be an integer.", (D("ISBN", "isbn"),),
         "an integer", WITHOUT, focus="Book", grounded=datatype("isbn", "INTEGER"), family="SHACL_CORE"),
    # misleading lexical cue
    case("c-check-digit-field", CHK, "REPRESENTABLE_CORE", "The check digit field must be an integer.",
         (D("check digit field", "checkDigitField"),), "The check digit field", WITHOUT, focus="Record",
         grounded=datatype("checkDigitField", "INTEGER"), family="SHACL_CORE", fix="F4"),
]

FEATURE_CASES = {QVC: QUALIFIED_VALUE_COUNT_CASES, AGG: AGGREGATE_CASES, ARI: ARITHMETIC_CASES,
                 CNC: CROSS_NODE_CASES, PCL: PATH_CLOSURE_CASES, STR: STRING_RELATION_CASES,
                 CHK: CHECK_DIGIT_CASES}

# One representative genuine case per feature: target, authority and full-route families derive from it.
CANONICAL = {QVC: "q-no-more-than-two-payments", AGG: "a-average-score", ARI: "r-minus-duration",
             CNC: "n-composite-key", PCL: "p-descendant-of-itself", STR: "s-contain-text", CHK: "c-luhn"}


def by_id(cid):
    return next(c for cases in FEATURE_CASES.values() for c in cases if c["id"] == cid)


# --- the qualified-count truth table (n = 0..3), generated deterministically -------------------------------------

# quantifier -> (its words, the set of value counts k it accepts)
QUANTIFIERS = {
    "AT_LEAST": ("at least {n}", lambda k, n: k >= n),
    "MORE_THAN": ("more than {n}", lambda k, n: k > n),
    "AT_MOST": ("at most {n}", lambda k, n: k <= n),
    "EXACTLY": ("exactly {n}", lambda k, n: k == n),
    "FEWER_THAN": ("fewer than {n}", lambda k, n: k < n),
    "LESS_THAN": ("less than {n}", lambda k, n: k < n),
    "NO_FEWER_THAN": ("no fewer than {n}", lambda k, n: k >= n),
    "NO_MORE_THAN": ("no more than {n}", lambda k, n: k <= n),
    "N_OR_MORE": ("{n} or more", lambda k, n: k >= n),
    "N_OR_FEWER": ("{n} or fewer", lambda k, n: k <= n),
}
NUMBER_WORDS = {0: "zero", 1: "one", 2: "two", 3: "three"}


def count_class(accepts, n):
    """The mathematical reading of "<quantifier> n values satisfying C", over k = 0..n+2 (every quantifier above is a
    threshold or a point at n, so larger k behave as n+2): TAUTOLOGY (every k), CONTRADICTION (no k), EXISTENTIAL
    (exactly k >= 1), ABSENCE (exactly k = 0), else QUALIFIED (a genuine qualified count)."""
    accepted = {k for k in range(n + 3) if accepts(k, n)}
    if accepted == set(range(n + 3)):
        return "TAUTOLOGY"
    if not accepted:
        return "CONTRADICTION"
    if accepted == set(range(1, n + 3)):
        return "EXISTENTIAL"
    if accepted == {0}:
        return "ABSENCE"
    return "QUALIFIED"


def truth_table():
    """(row id, quantifier, n, digits, phrase, class) for n = 0..3, words and digits."""
    rows = []
    for name, (words, accepts) in QUANTIFIERS.items():
        for n in range(4):
            for digits in (False, True):
                number = str(n) if digits else NUMBER_WORDS[n]
                noun = "author" if n == 1 and not name.startswith("N_OR") else "authors"
                phrase = f"{words.format(n=number)} {noun} whose age is over 18"
                rows.append((f"t-{name.lower()}-{n}{'-digits' if digits else ''}", name, n, digits, phrase,
                             count_class(accepts, n)))
    return rows
