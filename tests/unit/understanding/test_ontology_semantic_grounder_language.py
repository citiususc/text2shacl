"""The Semantic Grounder's condition language (``text2shacl.understanding.grounding.grounder``): every expression kind over
authorized terms, literals and counts only as the constraint writes them, the root the AtomicConstraint's logical
operator demands, nested logic, IRI values as authorized terms, supplementary values, the one retry and the
outcomes it may answer.

Scripted model replies over real grounding inputs (``select_target``, contract-valid linking results); no provider.

    python tests/unit/understanding/test_ontology_semantic_grounder_language.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from tests.unit.understanding.test_ontology_semantic_grounder import (  # noqa: E402
    BOOK,
    CLASS,
    DATATYPE,
    EX,
    OBJECT,
    Script,
    cardinality,
    error_type,
    grounded,
    grounding_input,
    run,
    term,
)

CHECKS = []
PERSON, AGE, CODE, STATUS, COUNTRY, START, END = (EX + n for n in ("Person", "age", "code", "status", "country",
                                                                     "startDate", "endDate"))
AUTHOR, ACTIVE, ARCHIVED = EX + "author", EX + "Active", EX + "Archived"


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def step(ref, inverse=False):
    return {"property": ref, "inverse": inverse}


def meaning(execution):
    return (execution.outcome or {}).get("semantic_constraint") or {}


def expression(execution):
    return meaning(execution).get("expression") or {}


def value(text, *terms_, operator=None):
    """A grounding input over ``text``: Book (A1) the target, then ``terms_`` in span order."""
    return grounding_input(text, term("Book", "CLASS", BOOK, CLASS), *terms_, operator=operator)


def main():
    cardinality_checks()
    value_checks()
    comparison_checks()
    string_form_and_path_checks()
    logical_checks()
    supplementary_checks()
    outcome_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


def cardinality_checks():
    text = "Every Book must have exactly 2 authors."
    two = value(text, term("authors", "PROPERTY", AUTHOR, OBJECT))
    execution, _ = run(grounded(cardinality("A2", 2, max_count=2)), two)
    check("exactly 2 authors -> CARDINALITY min_count 2, max_count 2",
          (expression(execution).get("min_count"), expression(execution).get("max_count")) == (2, 2))
    three = grounded(cardinality("A2", 3, max_count=3))
    check("a count that is not written (3 for '2') -> invalid_literal (after the one retry)",
          error_type(run(Script(three, three), two)[0]) == "invalid_literal")
    text = "A Book must not have a discount."
    discount = value(text, term("discount", "PROPERTY", EX + "discount", DATATYPE))
    execution, _ = run(grounded({"kind": "CARDINALITY", "path": [step("A2")], "max_count": 0}), discount)
    check("must not have a discount -> CARDINALITY max_count 0 (no NOT, no min_count)",
          expression(execution) and expression(execution)["max_count"] == 0 and "min_count" not in expression(execution))
    no_count = grounded({"kind": "CARDINALITY", "path": [step("A2")]})
    check("a CARDINALITY without a count -> invalid_schema", error_type(run(Script(no_count, no_count),
                                                                           discount)[0]) == "invalid_schema")


def value_checks():
    text = "Every Book must have a code that is a string."
    code = value(text, term("code", "PROPERTY", CODE, DATATYPE))
    execution, _ = run(grounded({"kind": "VALUE_TYPE", "path": [step("A2")], "datatype": "STRING"}), code)
    check("code must be a string -> VALUE_TYPE DATATYPE STRING (a name, never an IRI)",
          (expression(execution).get("value_kind"), expression(execution).get("datatype")) == ("DATATYPE", "STRING"))
    text = "Every Book must have a status of 'draft' or 'final'."
    status = value(text, term("status", "PROPERTY", STATUS, DATATYPE))
    reply = grounded({"kind": "VALUE_IN", "path": [step("A2")], "values": [{"text": "'draft'", "datatype": "STRING"},
                                                                          {"text": "final", "datatype": "STRING"}]})
    execution, _ = run(reply, status)
    check("VALUE_IN keeps both written values, quotes normalised away",
          expression(execution).get("values") == [{"lexical_form": "draft", "datatype": "STRING"},
                                                   {"lexical_form": "final", "datatype": "STRING"}])
    invented = grounded({"kind": "VALUE_IN", "path": [step("A2")], "values": [{"text": "archived",
                                                                             "datatype": "STRING"}]})
    execution, model = run(Script(invented, invented), status)
    check("an invented value ('archived') -> invalid_literal, after the one retry",
          error_type(execution) == "invalid_literal" and len(model.calls) == 2)
    empty = grounded({"kind": "VALUE_IN", "path": [step("A2")], "values": []})
    check("an empty VALUE_IN -> invalid_schema", error_type(run(Script(empty, empty), status)[0]) == "invalid_schema")
    text = "Every Book must have a status of Active or Archived."
    linked = value(text, term("status", "PROPERTY", STATUS, OBJECT), term("Active", "CLASS", ACTIVE, ["individual"]),
                   term("Archived", "CLASS", ARCHIVED, ["individual"]))
    reply = grounded({"kind": "VALUE_IN", "path": [step("A2")], "values": [{"term": "A3"}, {"term": "A4"}]})
    execution, _ = run(reply, linked)
    check("VALUE_IN with IRI members, each an authorized term by its ref -> the real IRIs, in order, their mentions "
          "in the node",
          expression(execution).get("values") == [{"iri": ACTIVE}, {"iri": ARCHIVED}]
          and expression(execution)["mention_ids"] == ["C1.M3", "C1.M4"])
    mixed = grounded({"kind": "VALUE_IN", "path": [step("A2")], "values": [{"term": "A3"},
                                                                         {"text": "Archived", "datatype": "STRING"}]})
    check("VALUE_IN mixing an IRI and a literal: both kept, each in its own form",
          expression(run(mixed, linked)[0]).get("values") == [{"iri": ACTIVE},
                                                              {"lexical_form": "Archived", "datatype": "STRING"}])
    raw = grounded({"kind": "VALUE_IN", "path": [step("A2")], "values": [{"iri": ACTIVE}]})
    check("an IRI member written as a raw IRI -> unauthorized_term (an IRI value is an authorized term's ref)",
          error_type(run(Script(raw, raw), linked)[0]) == "unauthorized_term")
    required = grounded({"kind": "REQUIRED_VALUE", "path": [step("A2")], "value": {"term": "A3"}})
    check("REQUIRED_VALUE with an IRI value -> the real IRI, never the ref",
          expression(run(required, linked)[0]).get("value") == {"iri": ACTIVE})
    literal = grounded({"kind": "REQUIRED_VALUE", "path": [step("A2")], "value": {"text": "final",
                                                                                "datatype": "STRING"}})
    check("REQUIRED_VALUE with a literal not written in the constraint -> invalid_literal",
          error_type(run(Script(literal, literal), linked)[0]) == "invalid_literal")


def comparison_checks():
    text = "Every Book's author must have an age of at least 18."
    age = value(text, term("author", "PROPERTY", AUTHOR, OBJECT), term("age", "PROPERTY", AGE, DATATYPE))

    def at_least(form):
        return grounded({"kind": "COMPARISON", "path": [step("A2"), step("A3")], "operator": ">=",
                         "literal": {"text": form, "datatype": "INTEGER"}})

    execution, _ = run(at_least("18"), age)
    check("age at least 18 -> COMPARISON(author/age >= 18 INTEGER), over a two-step path",
          expression(execution).get("operator") == ">="
          and expression(execution).get("right_literal") == {"lexical_form": "18", "datatype": "INTEGER"}
          and [s["property_iri"] for s in expression(execution)["path"]["steps"]] == [AUTHOR, AGE])
    check("19 for a written 18 -> invalid_literal",
          error_type(run(Script(at_least("19"), at_least("19")), age)[0]) == "invalid_literal")
    check("'1' is not accepted just because it occurs inside '18'",
          error_type(run(Script(at_least("1"), at_least("1")), age)[0]) == "invalid_literal")
    wrong_type = grounded({"kind": "COMPARISON", "path": [step("A2"), step("A3")], "operator": ">=",
                           "literal": {"text": "18", "datatype": "DATE"}})
    execution, model = run(Script(wrong_type, at_least("18")), age)
    check("a literal invalid for its datatype is retried, then the valid reply is kept",
          execution.error is None and len(model.calls) == 2)
    text = "Every Book's start date must be before its end date."
    dates = value(text, term("start date", "PROPERTY", START, DATATYPE), term("end date", "PROPERTY", END, DATATYPE))
    execution, _ = run(grounded({"kind": "COMPARISON", "path": [step("A2")], "operator": "<",
                                 "right_path": [step("A3")]}), dates)
    check("start date before end date -> COMPARISON(path < path)",
          expression(execution).get("operator") == "<"
          and expression(execution)["right_path"]["steps"][0]["property_iri"] == END)
    both = grounded({"kind": "COMPARISON", "path": [step("A2")], "operator": "<", "right_path": [step("A3")],
                     "literal": {"text": "18", "datatype": "INTEGER"}})
    check("a COMPARISON with both a literal and a right path -> invalid_schema",
          error_type(run(Script(both, both), dates)[0]) == "invalid_schema")


def string_form_and_path_checks():
    text = "Every Book must have a code matching ^[A-Z]{3}$ and at least 3 characters."
    code = value(text, term("code", "PROPERTY", CODE, DATATYPE))
    execution, _ = run(grounded({"kind": "STRING_FORM", "path": [step("A2")], "pattern": "^[A-Z]{3}$"}), code)
    check("STRING_FORM with a pattern written in the constraint", expression(execution).get("pattern") == "^[A-Z]{3}$")
    execution, _ = run(grounded({"kind": "STRING_FORM", "path": [step("A2")], "min_length": 3}), code)
    check("STRING_FORM with a written minimum length", expression(execution).get("min_length") == 3)
    invented = grounded({"kind": "STRING_FORM", "path": [step("A2")], "pattern": "^[0-9]+$"})
    check("a pattern the constraint does not write -> invalid_literal",
          error_type(run(Script(invented, invented), code)[0]) == "invalid_literal")
    text = "Every Book's author must have a country."
    country = value(text, term("author", "PROPERTY", AUTHOR, OBJECT), term("country", "PROPERTY", COUNTRY, OBJECT))
    execution, _ = run(grounded({"kind": "CARDINALITY", "path": [step("A2"), step("A3")], "min_count": 1}), country)
    check("a multi-step path Book -> author -> country",
          [s["property_iri"] for s in expression(execution)["path"]["steps"]] == [AUTHOR, COUNTRY])
    execution, _ = run(grounded({"kind": "CARDINALITY", "path": [step("A2", inverse=True)], "min_count": 1}),
                       country)
    check("an inverse step is kept inverse", expression(execution)["path"]["steps"][0]["inverse"] is True)
    # Not the focus's own class (that is focus authority only: unauthorized_term), a condition class.
    classed = value("Every Book must have an author who is a Person.", term("author", "PROPERTY", AUTHOR, OBJECT),
                    term("Person", "CLASS", PERSON, CLASS))
    not_property = grounded({"kind": "CARDINALITY", "path": [step("A3")], "min_count": 1})
    check("a class as a path step -> invalid_reference",
          error_type(run(Script(not_property, not_property), classed)[0]) == "invalid_reference")


def logical_checks():
    text = "Every Book must have an author or a code."
    terms_ = (term("author", "PROPERTY", AUTHOR, OBJECT), term("code", "PROPERTY", CODE, DATATYPE))
    either = value(text, *terms_, operator="OR")
    a, b = cardinality("A2"), cardinality("A3")
    execution, _ = run(grounded({"kind": "LOGICAL", "operator": "OR", "operands": [a, b]}), either)
    check("logical_operator OR -> an OR root is accepted",
          (expression(execution).get("kind"), expression(execution).get("operator")) == ("LOGICAL", "OR"))
    conjunction = grounded({"kind": "LOGICAL", "operator": "AND", "operands": [a, b]})
    check("logical_operator OR with an AND root -> invalid_logical_structure",
          error_type(run(Script(conjunction, conjunction), either)[0]) == "invalid_logical_structure")
    # An explicit XOR is still the constraint's own words ("either"), never only the Decomposer's label.
    exclusive = value("Every Book must have either an author or a code.", *terms_, operator="XOR")
    execution, _ = run(grounded({"kind": "LOGICAL", "operator": "XOR", "operands": [a, b]}), exclusive)
    check("XOR stays an XOR tree, GROUNDED", expression(execution).get("operator") == "XOR")
    negated = value("A Book must not have an author.", term("author", "PROPERTY", AUTHOR, OBJECT), operator="NOT")
    execution, _ = run(grounded({"kind": "LOGICAL", "operator": "NOT", "operands": [a]}), negated)
    check("a NOT composite -> NOT(single operand)", expression(execution).get("operator") == "NOT"
          and len(expression(execution)["operands"]) == 1)
    two = grounded({"kind": "LOGICAL", "operator": "NOT", "operands": [a, a]})
    check("NOT with two operands -> invalid_logical_structure",
          error_type(run(Script(two, two), negated)[0]) == "invalid_logical_structure")
    plain = value(text, *terms_)
    root_not = grounded({"kind": "LOGICAL", "operator": "NOT", "operands": [a]})
    # No logical operator is unspecified, not "no logical structure": a NOT the constraint's own words state
    # is accepted; one they do not state is refused (unstated_semantics).
    check("without a logical operator, a NOT root the text does not state -> unstated_semantics (after the retry)",
          error_type(run(Script(root_not, root_not), plain)[0]) == "unstated_semantics")
    unflagged = value("A Book must not have an author.", term("author", "PROPERTY", AUTHOR, OBJECT))
    execution, _ = run(grounded({"kind": "LOGICAL", "operator": "NOT", "operands": [a]}), unflagged)
    check("without a logical operator, a NOT root the text states ('must not') is accepted",
          expression(execution).get("operator") == "NOT")
    conditional = value("If a Book has a code, it must have an author.", term("code", "PROPERTY", CODE, DATATYPE),
                        term("author", "PROPERTY", AUTHOR, OBJECT), operator="IF_THEN")
    execution, _ = run(grounded({"kind": "IF_THEN", "condition": cardinality("A2"),
                                 "consequence": cardinality("A3")}), conditional)
    check("IF_THEN(condition, consequence) is GROUNDED",
          expression(execution).get("kind") == "IF_THEN"
          and expression(execution)["consequence"]["path"]["steps"][0]["property_iri"] == AUTHOR)
    nested = grounded({"kind": "LOGICAL", "operator": "OR", "operands": [
        a, {"kind": "LOGICAL", "operator": "AND", "operands": [b, cardinality("A2")]}]})
    execution, _ = run(nested, either)
    check("a nested OR(A, AND(B, C)) is accepted: an inner AND is not the decomposer's split",
          expression(execution)["operands"][1]["operator"] == "AND")


def supplementary_checks():
    text = "Every Book must have the status given."
    status = value(text, term("status", "PROPERTY", STATUS, OBJECT))
    unlisted = grounded({"kind": "REQUIRED_VALUE", "path": [step("A2")],
                         "value": {"supplementary_value": "SV1", "language_evidence": "NONE"}})
    check("without supplementary values, any SV id is unlisted -> invalid_supplementary_value",
          error_type(run(Script(unlisted, unlisted), status)[0]) == "invalid_supplementary_value")

    def resolver(selection, *, where, paths):
        return {"iri": "urn:code:7"}, {"value": "urn:code:7", "interpreted_as": "IRI", "resolved_by": "ONTOLOGY",
                                       "iri": "urn:code:7"}

    supplied = [{"value": "urn:code:7", "rdf_term_kind": "AMBIGUOUS", "datatype": None}]
    execution, model = run(unlisted, status, supplementary_values=supplied, supplementary_resolver=resolver)
    check("a listed supplementary value -> the resolver's term (an IRI value, never an ontology term), its use "
          "recorded in the provenance",
          expression(execution).get("value") == {"iri": "urn:code:7"}
          and "urn:code:7" not in meaning(execution)["provenance"]["entity_iris"]
          and meaning(execution)["provenance"]["supplementary_values"][0]["interpreted_as"] == "IRI")
    in_comparison = grounded({"kind": "COMPARISON", "path": [step("A2")], "operator": "=",
                              "literal": {"supplementary_value": "SV1", "language_evidence": "NONE"}})
    check("COMPARISON stays literal-only: a supplementary value there -> invalid_schema",
          error_type(run(Script(in_comparison, in_comparison), status, supplementary_values=supplied,
                         supplementary_resolver=resolver)[0]) == "invalid_schema")


def outcome_checks():
    basic = value("Every Book must have an author.", term("author", "PROPERTY", AUTHOR, OBJECT))
    execution, model = run(Script("not json", grounded(cardinality())), basic)
    check("malformed -> valid: one retry, success", execution.error is None and len(model.calls) == 2)
    execution, model = run(Script("not json", "still not"), basic)
    check("malformed twice -> malformed_json, no outcome", error_type(execution) == "malformed_json"
          and execution.outcome is None and len(model.calls) == 2)
    execution, model = run(Script(ConnectionError("down")), basic)
    check("a backend failure -> backend, no retry", error_type(execution) == "backend" and len(model.calls) == 1)
    # A qualified count (an existential "at least one author whose ..." is GROUNDED, not DIRECT).
    complex_ = {"kind": "COMPLEX_CONDITION", "condition": "More than one author has an age over 18.",
                "mentioned_properties": ["A2"], "values": [{"text": "18", "datatype": "INTEGER"}]}
    adult = value("Every Book must have more than one author whose age is over 18.",
                  term("author", "PROPERTY", AUTHOR, OBJECT))
    execution, _ = run({"status": "DIRECT_SYNTHESIS_REQUIRED", "reason_code": "unsupported_semantics",
                        "detail": "an existential over qualified values",
                        # The unrepresentable feature and the local words stating it.
                        "unrepresentable": {"feature": "QUALIFIED_VALUE_COUNT",
                                            "phrase": "more than one author whose age is over 18"},
                        "expression": complex_}, adult)
    check("DIRECT_SYNTHESIS_REQUIRED(unsupported_semantics) is a route, not an error: the decided COMPLEX_CONDITION, "
          "its terms in the provenance",
          execution.outcome["status"] == "DIRECT_SYNTHESIS_REQUIRED"
          and expression(execution)["kind"] == "COMPLEX_CONDITION"
          and AUTHOR in meaning(execution)["provenance"]["entity_iris"])
    misuse = grounded(complex_)
    check("a COMPLEX_CONDITION in a GROUNDED reply -> invalid_schema (only DIRECT_SYNTHESIS_REQUIRED's root)",
          error_type(run(Script(misuse, misuse), adult)[0]) == "invalid_schema")
    mixed = {**grounded(cardinality()), "reason_code": "unsupported_semantics"}
    check("a reply mixing outcomes -> invalid_schema", error_type(run(Script(mixed, mixed), basic)[0])
          == "invalid_schema")
    retired = {"status": "NOT_GROUNDED", "reason_code": "insufficient_evidence", "detail": "x"}
    check("a NOT_GROUNDED reply is no outcome -> invalid_schema",
          error_type(run(Script(retired, retired), basic)[0]) == "invalid_schema")


if __name__ == "__main__":
    sys.exit(main())
