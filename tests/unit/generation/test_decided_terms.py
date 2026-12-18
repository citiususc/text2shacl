"""A decided meaning's terms are the implementation's — model-free where possible.

The Grounder decides WHAT a constraint means; once accepted, its decided meaning is authoritative and the direct
synthesizer, the validator, the critic and the corrector only decide HOW:

* context the direct synthesizer retrieves is implementation evidence: it never widens the decided terms nor what
  a query may name (a class the retrieval reveals stays unusable), and the decided meaning it is given after the
  retrieval is the grounder's, unchanged;
* the decided-terms rule (``decided_term_gaps``): a query naming a domain term outside the decided meaning has it
  foreign, one leaving a decided term out has it missing;
* a critic case types a node only with a class the decided meaning tests (rdf:type C of a schema-only class is an
  invalid case, repaired by the model, never removed by code); the focus's own typing is code's.

    python tests/unit/generation/test_decided_terms.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from text2shacl.generation.direct_sparql.synthesis import (  # noqa: E402
    decided_iris,
    decided_required_iris,
    decided_term_gaps,
)

CHECKS = []
EX = "http://example.org/lib#"
TEXT_08 = "Every book may have at most two authors who are younger than 18."


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def main():
    direct_retrieval()
    critic_type_tests()
    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


# -- retrieval by the direct synthesizer never widens the decided terms ------------------------------------------

def direct_retrieval():
    from tests.support.workflow import AGE_IRIS, DIRECT, INT, INTERPRETATION, Run, payload, retrieval, sent_payload

    typed = (f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{EX}author> ?a . "
             f"?a <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <{EX}Person> . ?a <{EX}age> ?g . "
             f'FILTER(isNumeric(?g) && ?g > "18"^^{INT}) }} }}')

    def generated(messages):
        sent = payload(messages)  # the request's payload (a retry appends its instruction after it)
        person = next(f["fact_id"] for f in sent["verified_evidence"]["context"]["facts"]
                      if f["object"] == EX + "Person" and f["kind"] == "RANGE")
        return {"status": "GENERATED", "constraint_id": "C1", "select_query": typed, "interpretation": INTERPRETATION,
                "used_iris": AGE_IRIS + [EX + "Person", "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"],
                "supporting_fact_ids": [person], "assumptions": []}

    run = Run(DIRECT).script("direct_synthesizer", retrieval("C1", ["Person"]), generated, generated)
    result = run.go()
    first, second = (sent_payload(c) for c in run.models["direct_synthesizer"].calls[:2])
    meaning = lambda p: (p.get("decided_meaning") or {}).get("semantic_constraint")  # noqa: E731
    direct = run.state["direct_sparql_synthesis_results"][0]
    check("G. the direct synthesizer's retrieval reveals a class: the decided meaning it receives after the retrieval "
          "is the grounder's, unchanged, and its allowed terms are the same — no term added by the retrieval",
          run.calls("direct_synthesizer") == 3 and meaning(first) is not None
          and decided_iris(meaning(second)) == decided_iris(meaning(first))
          and EX + "Person" not in decided_iris(meaning(second))
          and first["verified_evidence"]["allowed_iris"] == second["verified_evidence"]["allowed_iris"])
    check("H. a query writing that class in, citing the context fact that names it: refused twice (unauthorized_iri) "
          "— FAILED invalid_synthesis_response, no artifact, the run not valid",
          (direct["status"], direct["reason_code"], direct["artifact"]) == ("FAILED", "invalid_synthesis_response",
                                                                          None)
          and direct["trace"]["preflight_codes"] == ["unauthorized_iri", "unauthorized_iri"] and not result.valid)
    required = decided_required_iris(meaning(first))
    _, missing, foreign = decided_term_gaps({EX + "author", EX + "age", EX + "Person"}, meaning(first), EX + "Book")
    _, missing_age, none = decided_term_gaps({EX + "author"}, meaning(first), EX + "Book")
    check("H. ... the decided-terms rule itself: with author, age and Person, exactly Person is foreign; with author "
          "alone, age is missing and nothing foreign",
          required == {EX + "author", EX + "age"} and missing == set() and foreign == {EX + "Person"}
          and missing_age == {EX + "age"} and none == set())


# -- critic cases: a node typed only with a decided class --------------------------------------------------------

def critic_type_tests():
    from rdflib import RDF
    from text2shacl.generation.critic.validation import (
        CaseEvidence,
        CriticInputError,
        read_critic_cases,
    )
    from text2shacl.shacl.target_specs import focus_membership_triples, target_spec

    context = {"facts": [], "entities": [{"iri": EX + "Book", "kind": "Class"}, {"iri": EX + "Person", "kind": "Class"},
                                         {"iri": EX + "author", "kind": "ObjectProperty"},
                                         {"iri": EX + "age", "kind": "DatatypeProperty"}]}
    allowed = {EX + "Book", EX + "author", EX + "age", str(RDF.type)}

    def meaning(text, entities=()):
        return {"focus": {"entity_iri": EX + "Book"},
                "expression": {"kind": "COMPLEX_CONDITION", "condition_text": text,
                               "mentioned_properties": [EX + "author", EX + "age"],
                               "mentioned_entities": list(entities)}}

    def authors(*ages, typed=None):
        triples = []
        for n, age in enumerate(ages, 1):
            triples += [{"subject": "focus", "predicate_iri": EX + "author", "object": {"node": f"a{n}"}},
                        {"subject": f"a{n}", "predicate_iri": EX + "age", "object": {"literal": str(age),
                                                                                     "datatype": "INTEGER"}}]
            if typed:
                triples.append({"subject": f"a{n}", "predicate_iri": "a", "object": {"iri": typed}})
        return triples

    def cases(typed=None):
        return [{"description": "no authors", "expected": "SHOULD_CONFORM", "roles": ["ABSENCE"], "axes": ["VALUES"],
                 "triples": []},
                {"description": "one minor", "expected": "SHOULD_CONFORM", "roles": ["SATISFYING"],
                 "axes": ["VALUES"], "triples": authors(10, typed=typed)},
                {"description": "three minors", "expected": "SHOULD_VIOLATE", "roles": ["VIOLATING"],
                 "axes": ["VALUES"], "triples": authors(10, 11, 12, typed=typed)},
                {"description": "two minors and an adult", "expected": "SHOULD_CONFORM",
                 "roles": ["DISCRIMINATING"], "axes": ["VALUES"], "triples": authors(10, 12, 20)},
                {"description": "an author aged 18", "expected": "SHOULD_CONFORM", "roles": ["BOUNDARY"],
                 "axes": ["VALUES"], "triples": authors(18)},
                {"description": "exactly two minors", "expected": "SHOULD_CONFORM", "roles": ["BOUNDARY"],
                 "axes": ["VALUES"], "triples": authors(10, 12)}]

    def read(meaning_, case_list, authorized=allowed):
        try:
            return read_critic_cases(case_list, None, CaseEvidence(TEXT_08, context, authorized, meaning_)), None
        except CriticInputError as exc:
            return None, exc

    plain = meaning("For each Book, the number of authors whose age is less than 18 is at most 2.")
    _, error = read(plain, cases(typed=EX + "Person"))
    check("G. a case typing nodes with Person, only the range of author and no condition of the decided meaning: an "
          "invalid case; the repair says remove the triple, never cite Person; no case is kept (normal repair)",
          error is not None and error.type == "invalid_case" and "remove this triple" in str(error)
          and "cite" not in str(error) and getattr(error, "cases", None) is None)
    _, error = read(plain, cases(typed=EX + "Person"), allowed | {EX + "Person"})
    check("G. ... even when Person is an authorized term of the context: evidence never makes it a condition",
          error is not None and error.type == "invalid_case" and "remove this triple" in str(error))
    stated = meaning("For each Book, the number of authors that are a Person and whose age is less than 18 is at "
                     "most 2.", [EX + "Person"])
    read_cases, error = read(stated, cases(typed=EX + "Person"), allowed | {EX + "Person"})
    check("H. a class the decided meaning tests (Person, named in its condition and mentioned): typing with it is "
          "valid", error is None and read_cases is not None)
    read_cases, error = read(plain, cases())
    focus_typed = cases()
    focus_typed[1]["triples"] = focus_typed[1]["triples"] + [{"subject": "focus", "predicate_iri": "a",
                                                              "object": {"iri": EX + "Book"}}]
    typed_cases, typed_error = read(plain, focus_typed)
    check("target typing is code's: cases without any rdf:type are valid (the materializer adds the focus's type), "
          "and typing the focus with the target itself is allowed, never required",
          error is None and typed_error is None and typed_cases is not None
          and [(str(s), str(p), str(o)) for s, p, o in focus_membership_triples(
              __import__("rdflib").URIRef("urn:focus"), target_spec("CLASS", EX + "Book"))]
          == [("urn:focus", str(RDF.type), EX + "Book")])


if __name__ == "__main__":
    main()
