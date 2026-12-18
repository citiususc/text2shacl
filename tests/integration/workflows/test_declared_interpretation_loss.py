"""Declared interpretation loss: a GROUNDED reading that ignores a linked qualifier is never READY, no model.

Rescued from the retired hand-written fidelity benchmark suite (``tests/test_fidelity_benchmark.py``,
``pipeline_checks``): its production half -- the run's status and the named INTERPRETATION assumption --
with a scripted Grounder on that benchmark's ``qualifier-boolean`` case and ontology (verbatim). The benchmark's own
verdicts on the Shape (too strict, false READY) retired with its scorer.

    python tests/integration/workflows/test_declared_interpretation_loss.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import sys

ROOT = str(TEST_ROOT)

import tests.support.workflow as s  # noqa: E402
import tests.integration.workflows.test_semantic_completion_pipeline as p  # noqa: E402
from tests.support.workflow import Run, grounder_input  # noqa: E402

ONTOLOGY = '@prefix ex: <http://example.org/lib#> .\n@prefix owl: <http://www.w3.org/2002/07/owl#> .\n@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n\nex:Book a owl:Class ; rdfs:label "Book" .\nex:Person a owl:Class ; rdfs:label "Person" .\nex:Organization a owl:Class ; rdfs:label "Organization" .\nex:Member a owl:Class ; rdfs:label "Member" .\nex:Employee a owl:Class ; rdfs:label "Employee" .\nex:Loan a owl:Class ; rdfs:label "Loan" .\nex:Format a owl:Class ; rdfs:label "Format" .\nex:Hardcover a ex:Format , owl:NamedIndividual ; rdfs:label "Hardcover" .\nex:Paperback a ex:Format , owl:NamedIndividual ; rdfs:label "Paperback" .\nex:author a owl:ObjectProperty ; rdfs:label "author" ; rdfs:domain ex:Book .\nex:publisher a owl:ObjectProperty ; rdfs:label "publisher" ; rdfs:domain ex:Book .\nex:format a owl:ObjectProperty ; rdfs:label "format" ; rdfs:domain ex:Book ; rdfs:range ex:Format .\nex:pages a owl:DatatypeProperty ; rdfs:label "pages" ; rdfs:domain ex:Book ; rdfs:range xsd:integer .\nex:year a owl:DatatypeProperty ; rdfs:label "publication year" ; rdfs:domain ex:Book ; rdfs:range xsd:integer .\nex:archiveCode a owl:DatatypeProperty ; rdfs:label "archive code" ; rdfs:domain ex:Book ; rdfs:range xsd:string .\nex:language a owl:DatatypeProperty ; rdfs:label "language" ; rdfs:domain ex:Book ; rdfs:range xsd:string .\nex:isbn a owl:DatatypeProperty ; rdfs:label "ISBN" ; rdfs:domain ex:Book ; rdfs:range xsd:string .\nex:withdrawn a owl:DatatypeProperty ; rdfs:label "withdrawn" ; rdfs:domain ex:Book ; rdfs:range xsd:boolean .\nex:active a owl:DatatypeProperty ; rdfs:label "active" ; rdfs:domain ex:Member ; rdfs:range xsd:boolean .\nex:email a owl:DatatypeProperty ; rdfs:label "email" ; rdfs:domain ex:Member ; rdfs:range xsd:string .\nex:salary a owl:DatatypeProperty ; rdfs:label "salary" ; rdfs:domain ex:Employee ; rdfs:range xsd:integer .\nex:age a owl:DatatypeProperty ; rdfs:label "age" ; rdfs:domain ex:Person ; rdfs:range xsd:integer .\nex:copy a owl:ObjectProperty ; rdfs:label "copy" ; rdfs:domain ex:Loan ; rdfs:range ex:Book .\nex:startDate a owl:DatatypeProperty ; rdfs:label "start date" ; rdfs:domain ex:Loan ; rdfs:range xsd:date .\nex:dueDate a owl:DatatypeProperty ; rdfs:label "due date" ; rdfs:domain ex:Loan ; rdfs:range xsd:date .\nex:borrower a owl:ObjectProperty ; rdfs:label "borrower" ; rdfs:domain ex:Loan ; rdfs:range ex:Person .\nex:cardNumber a owl:DatatypeProperty ; rdfs:label "library card number" ; rdfs:domain ex:Loan ; rdfs:range xsd:string .\n'
REQUIREMENT = "Every active member must have an email."  # the retired benchmark's qualifier-boolean case

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def pipeline_checks():
    """A real run with a scripted model that drops a linked qualifier: the Shape is still wrong, and only a model can
    make it right, but the run no longer calls it READY."""
    ex = "http://example.org/lib#"
    terms = (("active", "PROPERTY", ex + "active", s.DATATYPE), ("member", "CLASS", ex + "Member", s.CLASS), ("email", "PROPERTY", ex + "email", s.DATATYPE))
    def reading(immaterial=()):
        def reply(messages):
            ref = next(t["ref"] for t in grounder_input(messages)["authorized_terms"] if t["uri"] == ex + "email")
            answer = {"status": "GROUNDED", "expression": {"kind": "CARDINALITY", "min_count": 1, "path": [{"property": ref}]}}
            return {**answer, "immaterial_mentions": list(immaterial)} if immaterial else answer
        return reply
    run = p.execute(Run(p.kit(REQUIREMENT, *terms), ontology=ONTOLOGY, grounder=[reading()]))
    check("a reading that ignores a linked qualifier is not READY: the loss is declared, by name",
          run.result.status == "REVIEW_REQUIRED"
          and any("active" in a["decision"].get("detail", "") for a in p.assumptions(run, "INTERPRETATION")))
    run = p.execute(Run(p.kit(REQUIREMENT, *terms), ontology=ONTOLOGY, grounder=[reading(["C1.M1"])]))
    check("  ... a reading that states the qualifier changes nothing is believed: READY", run.result.status == "READY")
    used = "Every member must have an email."
    run = p.execute(Run(p.kit(used, ("member", "CLASS", ex + "Member", s.CLASS), ("email", "PROPERTY", ex + "email", s.DATATYPE)), ontology=ONTOLOGY, grounder=[reading()]))
    check("the target's mention and a used term ask for nothing: READY", run.result.status == "READY" and not p.assumptions(run))


def main():
    pipeline_checks()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
