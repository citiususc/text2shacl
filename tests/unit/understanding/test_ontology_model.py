"""The ontology contracts (``text2shacl.understanding.ontology_contracts``): spans, entities, expressions, evidence, fact keys.

Pure data and validators: no graph, no model, no multi-agent runtime.

    python tests/unit/understanding/test_ontology_model.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import copy
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(str(TEST_ROOT), "src")

from text2shacl.understanding.ontology_contracts import (  # noqa: E402
    ENTITY_CARD_FIELDS,
    ENTITY_FIELDS,
    ENTITY_TYPES,
    ContractViolation,
    evidence_id,
    fact_key,
    validate_entity,
    validate_entity_card,
    validate_evidence,
    validate_expression,
    validate_span,
)

CHECKS = []
EX = "http://example.org/"
XSD = "http://www.w3.org/2001/XMLSchema#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def rejected(function, *fragments):
    """The ContractViolation message when ``function`` raises it and the message has every fragment."""
    try:
        function()
    except ContractViolation as exc:
        return str(exc) if all(f in str(exc) for f in fragments) else None
    return None


def named(name, *types):
    return {"expression_type": "named_entity", "uri": EX + name, "entity_types": list(types)}


def literal(form, datatype=None, language=None):
    return {"expression_type": "literal", "lexical_form": form, "datatype": datatype, "language": language}


def entity(**changes):
    base = {"uri": EX + "author", "qname": "ex:author", "entity_types": ["object_property"],
            "declared_types": ["http://www.w3.org/2002/07/owl#ObjectProperty"],
            "labels": [{"predicate": RDFS + "label", "value": "author", "language": "en", "datatype": None,
                        "fact_key": fact_key(EX + "author", RDFS + "label",
                                             {"literal": {"lexical_form": "author", "language": "en"}})}],
            "aliases": [], "definitions": [], "annotations": [],
            "derived_names": [{"value": "author", "method": "local_name", "method_version": "1"}],
            "domain_declarations": [{"predicate": RDFS + "domain", "expression": named("Book", "class"),
                                     "fact_key": fact_key(EX + "author", RDFS + "domain", {"uri": EX + "Book"})}],
            "range_declarations": [], "characteristics": [], "deprecated": None}
    base.update(changes)
    return base


def main():
    span_checks()
    entity_checks()
    expression_checks()
    fact_key_checks()
    evidence_checks()
    isolation_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


def span_checks():
    text = "Every book must have an author."
    check("span: a valid [start, end) over the exact text", validate_span({"start": 24, "end": 30}, text, "author"))
    check("span: a negative start is refused",
          rejected(lambda: validate_span({"start": -1, "end": 3}, text, "Ev"), "span.start"))
    check("span: end <= start is refused",
          rejected(lambda: validate_span({"start": 5, "end": 5}, text, ""), "span.end", "greater than start"))
    check("span: an end beyond the text is refused",
          rejected(lambda: validate_span({"start": 24, "end": 99}, text, "author"), "beyond the text"))
    check("span: a slice other than the mention text is refused (no normalisation: case counts)",
          rejected(lambda: validate_span({"start": 24, "end": 30}, text, "Author"), "'author', not 'Author'"))
    check("span: extra or missing keys are refused",
          rejected(lambda: validate_span({"start": 0}, text, "E"), "missing end")
          and rejected(lambda: validate_span({"start": 0, "end": 1, "x": 1}, text, "E"), "unknown field"))
    check("span: a boolean is not an offset", rejected(lambda: validate_span({"start": False, "end": 1}, text, "E")))


def entity_checks():
    check("entity: a complete canonical record validates", validate_entity(entity()))
    check("entity: several entity types (punning) are kept",
          validate_entity(entity(entity_types=["class", "individual"])))
    check("entity: empty lists are absence of assertions, valid",
          validate_entity(entity(labels=[], domain_declarations=[], derived_names=[])))
    check("entity: deprecated None (not asserted), true or false; nothing else",
          validate_entity(entity(deprecated=True)) and rejected(lambda: validate_entity(entity(deprecated="no"))))
    check("entity: annotation_property is its own type, never datatype_property",
          validate_entity(entity(entity_types=["annotation_property"]))["entity_types"] == ["annotation_property"]
          and "annotation_property" in ENTITY_TYPES and "datatype_property" in ENTITY_TYPES)
    check("entity: rdf_property is its own type, independent of the OWL property types",
          validate_entity(entity(entity_types=["rdf_property"]))["entity_types"] == ["rdf_property"])
    check("entity: an unknown entity type is refused",
          rejected(lambda: validate_entity(entity(entity_types=["DatatypeProperty"])), "entity_types"))
    check("entity: at least one entity type ('undeclared' when there is none)",
          rejected(lambda: validate_entity(entity(entity_types=[])), "at least one"))
    check("entity: an empty URI is refused", rejected(lambda: validate_entity(entity(uri="")), "entity.uri"))
    check("entity: an unknown characteristic is refused",
          rejected(lambda: validate_entity(entity(characteristics=["cyclic"])), "characteristics")
          and validate_entity(entity(characteristics=["functional", "inverse_functional"])))
    check("entity: no fields_included in the canonical record",
          "fields_included" not in ENTITY_FIELDS
          and rejected(lambda: validate_entity(entity(fields_included=["labels"])), "unknown field"))
    check("entity: labels, aliases and definitions are explicit fields with provenance",
          {"labels", "aliases", "definitions", "annotations"} <= set(ENTITY_FIELDS)
          and rejected(lambda: validate_entity(entity(labels=[{"predicate": RDFS + "label", "value": "x"}])),
                       "missing"))
    check("entity: a language-tagged annotation has no datatype",
          rejected(lambda: validate_entity(entity(labels=[{"predicate": RDFS + "label", "value": "x",
                                                            "language": "en", "datatype": XSD + "string",
                                                            "fact_key": None}])), "no datatype"))
    card = {"uri": EX + "author", "entity_types": ["object_property"], "fields_included": ["labels", "aliases"],
            "truncation": [], "evidence_ids": ["ev:run-1:1"], "labels": [], "aliases": []}
    check("entity card: requested fields present (an empty list is 'requested, nothing found')",
          validate_entity_card(card))
    union = {"expression_type": "union", "operands": [named("A", "class"), named("B", "class")]}
    twice = [{"predicate": RDFS + "domain", "expression": union, "fact_key": None}] * 2
    check("entity: two identical domain (or range) declarations are valid — one per asserted triple",
          validate_entity(entity(domain_declarations=list(twice), range_declarations=list(twice))))
    check("entity card: the same rule for declarations (one validator for both)",
          validate_entity_card({"uri": EX + "p", "entity_types": ["object_property"],
                                "fields_included": ["domain_declarations", "range_declarations"], "truncation": [],
                                "evidence_ids": [], "domain_declarations": list(twice),
                                "range_declarations": list(twice)}))
    check("entity: declarations must still be a list of valid declarations",
          rejected(lambda: validate_entity(entity(domain_declarations=twice[0])), "must be a list")
          and rejected(lambda: validate_entity(entity(domain_declarations=[{**twice[0], "fact_key": "x"}])),
                       "fact key"))
    check("the relaxation is only for declarations: duplicated entity types, characteristics, labels, "
          "derived names are still refused",
          rejected(lambda: validate_entity(entity(entity_types=["class", "class"])), "twice")
          and rejected(lambda: validate_entity(entity(characteristics=["functional", "functional"])), "twice")
          and rejected(lambda: validate_entity(entity(labels=entity()["labels"] * 2)), "twice")
          and rejected(lambda: validate_entity(entity(derived_names=entity()["derived_names"] * 2)), "twice")
          and rejected(lambda: validate_entity(entity(declared_types=[RDFS + "Class", RDFS + "Class"])), "twice"))
    check("entity card: a field present but not listed in fields_included is refused",
          rejected(lambda: validate_entity_card({**card, "definitions": []}), "unknown field"))
    check("entity card: a listed field that is absent is refused",
          rejected(lambda: validate_entity_card({**card, "fields_included": ["labels", "aliases", "definitions"]}),
                   "missing definitions"))
    check("entity card: only EntityCard fields can be projected",
          rejected(lambda: validate_entity_card({**card, "fields_included": ["uri"]}), "fields_included")
          and set(ENTITY_CARD_FIELDS) < set(ENTITY_FIELDS))


def expression_checks():
    check("expression: named entity", validate_expression(named("Book", "class")))
    check("expression: literal (datatype or language, not both)",
          validate_expression(literal("18", XSD + "integer")) and validate_expression(literal("x", language="en"))
          and rejected(lambda: validate_expression(literal("x", XSD + "string", "en"))))
    union = {"expression_type": "union", "operands": [named("Person", "class"), named("Organisation", "class")]}
    check("expression: union keeps its operator and operands", validate_expression(union))
    check("expression: a union needs at least two operands",
          rejected(lambda: validate_expression({"expression_type": "union", "operands": [named("A")]}),
                   "at least two"))
    restriction = {"expression_type": "restriction", "on_property": {"uri": EX + "wrote", "inverse": False},
                   "restriction_type": "some_values_from", "cardinality": None, "filler": named("Book", "class")}
    check("expression: intersection with a nested restriction",
          validate_expression({"expression_type": "intersection", "operands": [named("Person"), restriction]}))
    check("expression: qualified exact cardinality",
          validate_expression({"expression_type": "restriction", "on_property": {"uri": EX + "isbn", "inverse": False},
                               "restriction_type": "exact_cardinality", "cardinality": 1,
                               "filler": named("string", "datatype")}))
    check("expression: a cardinality restriction without a count is refused",
          rejected(lambda: validate_expression({**restriction, "restriction_type": "min_cardinality"}),
                   "cardinality"))
    check("expression: some_values_from without a filler is refused; has_self with one is refused",
          rejected(lambda: validate_expression({**restriction, "filler": None}), "needs a filler")
          and rejected(lambda: validate_expression({**restriction, "restriction_type": "has_self"}), "no filler"))
    check("expression: has_value's filler is a named entity or a literal",
          validate_expression({**restriction, "restriction_type": "has_value", "filler": literal("x")})
          and rejected(lambda: validate_expression({**restriction, "restriction_type": "has_value",
                                                    "filler": union}), "has_value"))
    check("expression: complement and one_of",
          validate_expression({"expression_type": "complement", "operand": named("A")})
          and validate_expression({"expression_type": "one_of", "members": [named("red"), literal("blue")]})
          and rejected(lambda: validate_expression({"expression_type": "one_of", "members": [union]}), "member"))
    check("expression: datatype restriction with facets",
          validate_expression({"expression_type": "datatype_restriction", "on_datatype": XSD + "integer",
                               "facets": [{"facet": XSD + "minInclusive",
                                           "value": literal("0", XSD + "integer")}]}))
    check("expression: truncated (explicit, not a silent gap)",
          validate_expression({"expression_type": "truncated", "reason": "max_depth", "expression_id": None,
                               "omitted_node_count": None})
          and rejected(lambda: validate_expression({"expression_type": "truncated", "reason": "budget",
                                                    "expression_id": None, "omitted_node_count": None})))
    check("expression: cycle_ref names the node it refers to",
          validate_expression({"expression_type": "cycle_ref", "expression_id": "x:1"})
          and rejected(lambda: validate_expression({"expression_type": "cycle_ref", "expression_id": ""})))
    check("expression: unsupported construct reported",
          validate_expression({"expression_type": "unsupported", "construct": "owl:hasKey", "expression_id": None}))
    check("expression: unknown types and unknown fields are refused",
          rejected(lambda: validate_expression({"expression_type": "set"}), "expression_type")
          and rejected(lambda: validate_expression({**named("A"), "label": "a"}), "unknown field"))


def fact_key_checks():
    s, p, o = EX + "author", RDFS + "domain", {"uri": EX + "Book"}
    key = fact_key(s, p, o)
    check(f"fact_key: deterministic fk:<sha256> ({key[:14]}...)",
          key == fact_key(s, p, copy.deepcopy(o)) and key.startswith("fk:") and len(key) == 67)
    check("fact_key: another subject, another key", fact_key(EX + "editor", p, o) != key)
    check("fact_key: another predicate, another key", fact_key(s, RDFS + "range", o) != key)
    lit = lambda form, datatype=None, language=None: {"literal": {"lexical_form": form, "datatype": datatype,  # noqa
                                                                  "language": language}}
    check("fact_key: another lexical form, another key",
          fact_key(s, RDFS + "label", lit("author")) != fact_key(s, RDFS + "label", lit("Author")))
    check("fact_key: same lexical form, another datatype, another key (no implicit xsd:string)",
          len({fact_key(s, RDFS + "label", lit("1")), fact_key(s, RDFS + "label", lit("1", XSD + "integer")),
               fact_key(s, RDFS + "label", lit("1", XSD + "string"))}) == 3)
    check("fact_key: another language, another key; tag case does not matter",
          fact_key(s, RDFS + "label", lit("x", language="en")) != fact_key(s, RDFS + "label", lit("x", language="es"))
          and fact_key(s, RDFS + "label", lit("x", language="en-GB"))
          == fact_key(s, RDFS + "label", lit("x", language="en-gb")))
    check("fact_key: an IRI object and a literal with the same text never collide",
          fact_key(s, p, {"uri": EX + "Book"}) != fact_key(s, p, lit(EX + "Book")))
    check("fact_key: blank nodes have no key in this version (explicit None)",
          fact_key(s, p, {"blank_node": "b0"}) is None and fact_key("_:b0", p, o) is None)
    check("fact_key: a malformed fact raises (no IRI subject, unknown object shape)",
          rejected(lambda: fact_key("author", p, o), "fact.subject")
          and rejected(lambda: fact_key(s, p, {"value": "x"}), "fact.object")
          and rejected(lambda: fact_key(s, p, lit("x", XSD + "string", "en")), "no datatype"))


def evidence_checks():
    common = {"evidence_id": evidence_id("run-1", 3), "dedupe_key": None, "fact_key": None,
              "ontology_ref": "onto:1", "produced_by": {"component": "ontology_context", "request_id": "Q:run-1:2"}}
    check("evidence id: ev:<execution_id>:<seq>, seq from 1",
          common["evidence_id"] == "ev:run-1:3" and rejected(lambda: evidence_id("run-1", 0))
          and rejected(lambda: evidence_id("run:1", 1)))
    assertion = {**common, "kind": "ontology_assertion", "subject": EX + "author", "predicate": RDFS + "domain",
                 "object": {"uri": EX + "Book"}, "fact_key": fact_key(EX + "author", RDFS + "domain",
                                                                       {"uri": EX + "Book"})}
    check("evidence: an ontology assertion validates", validate_evidence(assertion))
    check("evidence: no 'authorizing' field (authorization is the policy's, not the fact's)",
          rejected(lambda: validate_evidence({**assertion, "authorizing": True}), "unknown field"))
    signal = {**common, "kind": "retrieval_signal", "mention_id": "C1.M1", "uri": EX + "author",
              "method": "semantic", "score": 0.91, "method_version": "semantic:1"}
    check("evidence: a retrieval signal (score a number or null)",
          validate_evidence(signal) and rejected(lambda: validate_evidence({**signal, "score": True}), "score"))
    check("evidence: every agreed kind is a contract; an unknown kind is refused",
          rejected(lambda: validate_evidence({**common, "kind": "hitl_decision"}), "kind"))
    check("evidence: a kind's payload is required",
          rejected(lambda: validate_evidence({**common, "kind": "text_span"}), "missing"))
    check("evidence: cited evidence ids are well formed",
          rejected(lambda: validate_evidence({**common, "kind": "operation_result", "request_id": "Q:1",
                                              "result_pointer": "/results/0", "supporting_evidence_ids": ["E1"]}),
                   "supporting_evidence_ids"))


def isolation_checks():
    code = ("import sys; import text2shacl.understanding.ontology_contracts, text2shacl.understanding.linking.contracts, text2shacl.understanding.context.contracts, "
            "text2shacl.understanding.context.registry; "
            "heavy = sorted(m for m in sys.modules if m.split('.')[0] in ('langgraph', 'langchain_core', 'rdflib') "
            "or m.startswith('text2shacl.workflows')); print(heavy)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": SRC, "PYTHONDONTWRITEBYTECODE": "1"})
    check(f"import isolation: the new contracts load no LangGraph, LangChain, rdflib or multi-agent module "
          f"({done.stdout.strip() or done.stderr.strip()[-200:]})", done.returncode == 0 and done.stdout.strip() == "[]")


if __name__ == "__main__":
    sys.exit(main())
