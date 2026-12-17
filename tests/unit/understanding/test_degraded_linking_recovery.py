"""the Linker's degraded (no-model, exact-label) recovery must never abort a run.

Recorded dcat-13 failure: the Linker failed on one constraint (a model output error), and the degraded
recovery matched the label of an *undeclared* vocabulary term (dc:coverage, entity_types ['undeclared']). It gave the
term the role "individual"; `_completion_revision` refused it ("term does not fit the requested role"), and the
uncaught LinkSelectionError ended the whole request as FAILED with no document. The same defect is present in the recorded earlier implementation.

Contract: a term whose catalog types do not fit the role the recovery would give it is skipped (it is not linked; the
mention stays unlinked, as when no label matches). Every other match is unchanged, so the output is identical whenever
the old code did not raise. Deterministic; no model call.
"""
import sys


from rdflib import Graph

from text2shacl.ontology.resources import ontology_catalog
from text2shacl.understanding.linking.decision import degraded_linking_result
from text2shacl.understanding.linking.result import validate_constraint_linking_result

CHECKS = []


def check(name, value):
    CHECKS.append(bool(value))
    print(("ok   " if value else "FAIL ") + name)


ONTOLOGY = """
@prefix ex: <http://example.org/ns#> .
@prefix dc: <http://purl.org/dc/elements/1.1/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:Dataset a owl:Class ; rdfs:label "Dataset" .
ex:Place a owl:Class ; rdfs:label "place" .
ex:spatial a owl:ObjectProperty ; rdfs:label "spatial" ; rdfs:subPropertyOf dc:coverage ; rdfs:range ex:Place .
"""
# dc:coverage is used by the schema with no declaration: catalog type 'undeclared', local name "coverage".

# The same phrase as an undeclared term AND (later in the catalog) a declared class: the declared one is adopted.
SHADOWED = ONTOLOGY + """
ex:Coverage a owl:Class ; rdfs:label "coverage" .
"""


def linked(result):
    return [(m["text"], link.get("uri")) for m, link in zip(result["mentions"], result["links"])]


def main():
    graph = Graph().parse(data=ONTOLOGY, format="turtle")
    catalog = ontology_catalog(graph)
    coverage = "http://purl.org/dc/elements/1.1/coverage"
    check("fixture: dc:coverage is in the catalog as an undeclared term",
          coverage in catalog and catalog[coverage]["entity_types"] == ["undeclared"])

    text = "If the spatial coverage of the Dataset is provided, it must link to a place."
    constraint = {"constraint_id": "C4", "text": text}
    try:
        result, raised = degraded_linking_result(constraint, graph=graph), None
    except Exception as exc:  # noqa: BLE001 - the defect: any exception aborts the request
        result, raised = None, exc
    check(f"DL1 an undeclared term matching the text does not abort the degraded recovery ({raised!r})",
          raised is None)
    if result is not None:
        pairs = linked(result)
        check("DL2 the unfit undeclared term is not linked", all(uri != coverage for _, uri in pairs))
        check("DL3 every fitting exact-label match is still linked (Dataset, place, spatial)",
              {uri for _, uri in pairs} == {"http://example.org/ns#Dataset", "http://example.org/ns#Place",
                                            "http://example.org/ns#spatial"})
        try:
            validate_constraint_linking_result(result, scope_text=text)
            valid = True
        except Exception:  # noqa: BLE001
            valid = False
        check("DL4 the recovered linking result is valid", valid)
    else:
        for name in ("DL2", "DL3", "DL4"):
            check(f"{name} (not reached: the recovery raised)", False)

    shadowed = Graph().parse(data=SHADOWED, format="turtle")
    try:
        pairs, raised = linked(degraded_linking_result(constraint, graph=shadowed)), None
    except Exception as exc:  # noqa: BLE001
        pairs, raised = [], exc
    check("DL5 a phrase matched by an unfit term and by a fitting declared term links the declared one",
          raised is None and ("coverage", "http://example.org/ns#Coverage") in
          [(t.lower(), u) for t, u in pairs])

    plain = "Every Dataset must link to a place."
    graph2 = Graph().parse(data=ONTOLOGY, format="turtle")
    first = linked(degraded_linking_result({"constraint_id": "C1", "text": plain}, graph=graph2))
    check("DL6 without an unfit match the recovery is unchanged (Dataset, place)",
          first == [("Dataset", "http://example.org/ns#Dataset"), ("place", "http://example.org/ns#Place")])

    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
