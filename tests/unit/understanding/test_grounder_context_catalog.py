"""CO-G: the Semantic Grounder's CONTEXT OPERATIONS as a compact signature catalog.

What changes is only the model view of the Grounder's offer: every operation, parameter, kind, bound, default and
description is still stated (the catalog parses back to the exact capabilities object), the refs table is replaced by
a note pointing at INPUT (which lists every ref with its IRI), and nothing a request is checked against changes: the
Consultation keeps the same refs, forms, admission, errors and execution. Every other requester keeps the JSON catalog.

No provider is called.   python tests/unit/understanding/test_grounder_context_catalog.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.integration.workflows.test_ontology_context_consumers as K  # noqa: E402
import tests.unit.understanding.test_ontology_semantic_grounder as G  # noqa: E402
from tests.support.context_catalog_view import input_refs, offer_of, parse_catalog  # noqa: E402
from text2shacl.understanding.context.consultation import (  # noqa: E402
    CATALOG_LEGEND,
    CONTEXT_CONSUMERS,
    OFFER_INSTRUCTIONS,
    Consultation,
    catalog_signatures,
    operation_forms,
)
from text2shacl.understanding.context.registry import default_operation_registry  # noqa: E402
from text2shacl.understanding.grounding.grounder import CONSULTATION_QUESTIONS, GROUNDER_CATALOG_REFS, ground_constraint  # noqa: E402

CHECKS = []
REGISTRY = default_operation_registry()
TABLE = {"A1": "http://example.org/a", "A2": "http://example.org/b", "X1": "http://example.org/x"}


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def catalog_checks():
    for requester in CONTEXT_CONSUMERS:
        for has_mention in (False, True):
            forms = operation_forms(REGISTRY, requester, has_mention=has_mention)
            if not forms:
                continue
            capabilities = {"max_requests": 1, "refs": dict(TABLE), "operations": forms}
            inline = catalog_signatures(capabilities)
            pointed = catalog_signatures(capabilities, GROUNDER_CATALOG_REFS)
            label = f"{requester}{' (mention)' if has_mention else ''}"
            check(f"{label}: the catalog parses back to the exact capabilities (refs inline)",
                  parse_catalog(inline) == capabilities)
            check(f"{label}: with the refs note, the same capabilities once the note's table is given; no IRI written",
                  parse_catalog(pointed, refs=TABLE) == capabilities
                  and not any(iri in pointed for iri in TABLE.values()) and f"refs: {GROUNDER_CATALOG_REFS}" in pointed)
            lines = pointed.split("\n")
            check(f"{label}: one signature line per operation, its description verbatim on the next",
                  [line.split("(", 1)[0] for line in lines[3::2]] == [f["request_type"] for f in forms]
                  and [line[2:] for line in lines[4::2]] == [f["description"] for f in forms]
                  and lines[0] == CATALOG_LEGEND)
            check(f"{label}: smaller than the indented JSON it replaces",
                  len(pointed) < len(json.dumps(capabilities, ensure_ascii=False, indent=2)))


def json_offer_unchanged():
    port = K.port_over(K.C.ONTOLOGY)
    plain = Consultation(port, "semantic_grounder", "C1", TABLE, role_note="note")
    check("without a refs note the offer is the indented JSON catalog, byte for byte as before",
          plain.offer_text() == f"{OFFER_INSTRUCTIONS}\nnote\n\nCONTEXT OPERATIONS\n"
          + json.dumps(plain.capabilities(), ensure_ascii=False, indent=2))
    noted = Consultation(port, "semantic_grounder", "C1", TABLE, catalog_refs_note=GROUNDER_CATALOG_REFS)
    check("a refs note changes the text only: same refs, same forms, same capabilities object",
          noted.refs == plain.refs == TABLE and noted.forms == plain.forms
          and noted.capabilities() == plain.capabilities())
    check("the noted offer keeps the instructions and the marker, then the signature catalog",
          noted.offer_text().startswith(OFFER_INSTRUCTIONS) and
          noted.offer_text().split("CONTEXT OPERATIONS\n", 1)[1] == catalog_signatures(noted.capabilities(),
                                                                                         GROUNDER_CATALOG_REFS))


def ref_for(messages, iri):
    return next(ref for ref, uri in offer_of(messages)["refs"].items() if uri == iri)


def grounder_run(port, *replies):
    model = K.Script(*replies)
    execution = ground_constraint(G.BASIC, model=model, context_port=port, evidence=G.grounding_evidence(None))
    return execution, model


def grounder_checks():
    port = K.port_over(K.GrounderDriver.ontology)
    book = G.EX + "Book"
    hierarchy = K.asking("get_hierarchy", entity_uris=lambda m: [ref_for(m, book)], hierarchy_kind="class",
                         direction="up", max_depth=1)
    execution, model = grounder_run(port, hierarchy, G.grounded(G.cardinality()))
    first = model.calls[0]
    offer = next(K.text_of(m) for m in first if K.OFFER_MARK in K.text_of(m))
    body = offer.split(K.OFFER_MARK, 1)[1]
    check("Grounder: its offer is the signature catalog with the refs note, no JSON and no IRI table",
          body.startswith(CATALOG_LEGEND) and f"refs: {GROUNDER_CATALOG_REFS}" in body and "\n{" not in body
          and '"refs"' not in body)
    offered = offer_of(first)
    check("Grounder: every ref the note stands for is in INPUT with its IRI (the table the code checks against)",
          offered["refs"] == input_refs(first) and offered["refs"] and book in offered["refs"].values())
    check("Grounder: its operations are exactly the forms it offered before, parameters included",
          offered["operations"] == operation_forms(REGISTRY, "semantic_grounder", only=tuple(CONSULTATION_QUESTIONS)))
    check("Grounder: a request by its ref runs once on the service and the decision follows",
          execution.outcome and execution.outcome["status"] == "GROUNDED" and len(port.calls) == 1
          and len(model.calls) == 2)
    for label, write in (("a raw IRI", lambda m: [book]), ("an unknown ref", lambda m: ["A99"])):
        port2 = K.port_over(K.GrounderDriver.ontology)
        bad = K.asking("get_hierarchy", entity_uris=write, hierarchy_kind="class")
        execution2, model2 = grounder_run(port2, bad, G.grounded(G.cardinality()), G.grounded(G.cardinality()))
        check(f"Grounder: {label} as a reference is refused as before: nothing runs on the service",
              port2.calls == [] and (execution2.outcome is None or execution2.outcome["status"] != "CONTEXT_REQUEST"))


def other_requesters_keep_json():
    seen = []
    for driver in K.DRIVERS:
        if isinstance(driver, K.GrounderDriver):
            continue
        port = K.port_over(driver.ontology)
        hierarchy = K.asking("get_hierarchy", entity_uris=lambda m: [K.ref_of(m, K.LIB + "Book")],
                             hierarchy_kind="class", direction="up", max_depth=1)
        _result, model = driver.run(port, hierarchy, driver.good())
        if not model.calls:
            continue  # a driver whose scenario makes no model call offers nothing to read
        seen.append(driver.name)
        offer = next((K.text_of(m) for m in model.calls[0] if K.OFFER_MARK in K.text_of(m)), "")
        check(f"{driver.name}: keeps the indented JSON catalog with its refs table",
              offer.split(K.OFFER_MARK, 1)[1].startswith("{\n") and json.loads(
                  offer.split(K.OFFER_MARK, 1)[1])["refs"])
    check(f"the JSON catalog is checked on at least three other requesters ({seen})", len(seen) >= 3)


def main():
    catalog_checks()
    json_offer_unchanged()
    grounder_checks()
    other_requesters_keep_json()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
