"""FinalDocumentValidator: the serialized bytes checked against the integration that produced them.

End to end over the real integrator and serializer (the integrator suite's
Scenario), then tampered bytes, one defect at a time. No model, no files.

    python tests/unit/composition/test_final_document_validator.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import ast

import copy
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(str(TEST_ROOT), "src")

from rdflib import RDF, SH, XSD, Graph, Literal, URIRef  # noqa: E402

import text2shacl.composition.final_document_validator as validator_agent_module  # noqa: E402
import text2shacl.composition.final_validation as final_validation_module  # noqa: E402
from text2shacl.shacl.constraint_registry import default_constraint_registry  # noqa: E402
from text2shacl.workflows import Agent, GenerationRequest  # noqa: E402
from text2shacl.composition.final_document_validator import FinalDocumentValidatorAgent  # noqa: E402
from text2shacl.composition.serializer import SerializerAgent  # noqa: E402
from text2shacl.generation.artifact_lineage import graph_digest  # noqa: E402
from text2shacl.shacl.profiles import generated_iris  # noqa: E402
from text2shacl.composition.final_validation import (  # noqa: E402
    FinalValidationFailure,
    can_emit,
    document_provenance,
    validate_document,
)
from text2shacl.composition.serialization import (  # noqa: E402
    declared_prefixes,
    serialize_document,
)
from tests.unit.composition.test_integrator import EX, NS, Scenario, card, four, integrate, rebind  # noqa: E402

CHECKS = []
REGISTRY = default_constraint_registry().namespaces
LAYERS = ["SERIALIZATION_INTEGRITY", "RDF_ROUNDTRIP", "DOCUMENT_DIGEST", "GLOBAL_SHACL_META", "GLOBAL_SPARQL",
          "SHAPE_OWNERSHIP", "ROOT_TARGET_CONSISTENCY"]


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def serialize(integration):
    return serialize_document(integration, NS, "shape", REGISTRY, {"ex": EX})


def failed(validation):
    return sorted({c["code"] for c in validation["checks"] if c["status"] == "FAIL"})


def rewritten(serialization, data: bytes):
    """Other bytes, hashed and described consistently: only their content differs."""
    try:
        prefixes = declared_prefixes(data)
    except Exception:
        prefixes = serialization["prefix_map"]  # unreadable bytes: keep the reported map
    return {**serialization, "turtle_bytes": data, "byte_sha256": hashlib.sha256(data).hexdigest(),
            "prefix_map": prefixes}


def tampered(serialization, mutate):
    """The serialized document, parsed, changed by ``mutate`` and written again."""
    graph = Graph(bind_namespaces="none")
    graph.parse(data=serialization["turtle_bytes"], format="turtle")
    mutate(graph)
    return rewritten(serialization, graph.serialize(format="turtle", encoding="utf-8"))


def verdict(integration, mutate=None, serialization=None):
    serialization = serialization or serialize(integration)
    if mutate is not None:
        serialization = tampered(serialization, mutate)
    return validate_document(serialization, integration)


def partial_scenario():
    s = Scenario()
    s.compiled("C1", card("author", low=1))
    s.direct("C2", critique="REJECTED", category="SEMANTIC_MISMATCH")
    s.direct("C3")
    return s


def main():
    agent = FinalDocumentValidatorAgent()
    check("FinalDocumentValidatorAgent is an Agent named final_document_validator",
          isinstance(agent, Agent) and agent.name == "final_document_validator")

    # -- happy paths -----------------------------------------------------------------------------------------
    complete = integrate(four()[0].state)["integration_result"]
    serialization = serialize(complete)
    result = validate_document(serialization, complete)
    check("four routes approved: SERIALIZED -> VALID, document_complete, can_emit",
          (serialization["status"], result["status"], result["document_complete"]) == ("SERIALIZED", "VALID", True)
          and can_emit(complete, serialization, result))
    check(f"structured checks over the seven layers, all PASS ({len(result['checks'])} checks), no issue",
          [layer for layer in LAYERS if any(c["layer"] == layer for c in result["checks"])] == LAYERS
          and all(c["status"] == "PASS" for c in result["checks"]) and result["issues"] == [])
    check("the result carries both identities and the integration status",
          (result["graph_digest"], result["byte_sha256"], result["integration_status"], result["reason"])
          == (complete["graph_digest"], serialization["byte_sha256"], "COMPLETE", None))
    incomplete = integrate(partial_scenario().state)["integration_result"]
    serialization = serialize(incomplete)
    result = validate_document(serialization, incomplete)
    check("INCOMPLETE (C1, C3 approved, C2 not): serializer NOT_APPLICABLE, final validator NOT_APPLICABLE "
          "(integration_incomplete), can_emit False — an incomplete document is never validated nor emitted",
          (incomplete["status"], serialization["status"], result["status"], result["reason"])
          == ("INCOMPLETE", "NOT_APPLICABLE", "NOT_APPLICABLE", "integration_incomplete")
          and result["checks"] == [] and not can_emit(incomplete, serialization, result))
    s = Scenario()
    s.direct("C1", critique="REJECTED", category="IMPLEMENTATION_DEFECT")
    empty = integrate(s.state)["integration_result"]
    serialization = serialize(empty)
    result = validate_document(serialization, empty)
    check("nothing approved: NOT_APPLICABLE, NOT_APPLICABLE (integration_incomplete), can_emit False; digests "
          "still 64 hex",
          (serialization["status"], result["status"], result["reason"]) == ("NOT_APPLICABLE", "NOT_APPLICABLE",
                                                                             "integration_incomplete")
          and not can_emit(empty, serialization, result) and len(result["graph_digest"]) == 64)
    s = Scenario()
    artifact = s.compiled("C1", card("author", low=1))
    artifact["graph"].add((URIRef(artifact["root_shape_iri"]), SH.message, Literal("título ñ")))
    unicode = integrate(rebind(s.state))["integration_result"]
    check("a document with 'título ñ' is VALID end to end", verdict(unicode)["status"] == "VALID")

    # -- tampered bytes --------------------------------------------------------------------------------------
    good = serialize(complete)
    data = good["turtle_bytes"]
    changed = data.replace(b"sh:minCount 1", b"sh:minCount 2")
    result = validate_document(rewritten(good, changed), complete)
    check("a changed triple (minCount 1 -> 2), rehashed: INVALID by roundtrip and digest, attributable",
          changed != data and result["status"] == "INVALID"
          and failed(result) == ["graph_digest_mismatch", "serialization_roundtrip_failed"])
    result = validate_document({**good, "byte_sha256": hashlib.sha256(b"other").hexdigest()}, complete)
    check("right bytes, wrong byte_sha256: INVALID, serialized_bytes_hash_mismatch only",
          result["status"] == "INVALID" and failed(result) == ["serialized_bytes_hash_mismatch"])
    result = validate_document({**good, "byte_sha256": good["byte_sha256"].upper()}, complete)
    check("an uppercase byte_sha256 is not the contract: INVALID", failed(result) == ["serialized_bytes_hash_mismatch"])
    result = validate_document(rewritten(good, data.replace(b"\n", b"\r\n")), complete)
    check("CRLF line ends: INVALID lf_line_endings only, although the RDF is the same",
          failed(result) == ["lf_line_endings"])
    result = validate_document(rewritten(good, b"\xef\xbb\xbf" + data), complete)
    check("a UTF-8 BOM: INVALID no_bom (and rdflib 7.6.0 cannot even parse it: turtle_parse_error)",
          failed(result) == ["no_bom", "turtle_parse_error"])
    result = validate_document(rewritten(good, data + b"shape:R1-C1 sh:minCount ."), complete)
    check("bytes that are not Turtle: INVALID turtle_parse_error; later layers NOT_APPLICABLE",
          failed(result) == ["turtle_parse_error"] and result["status"] == "INVALID"
          and {c["layer"] for c in result["checks"] if c["status"] == "NOT_APPLICABLE"} == set(LAYERS[2:]))
    result = validate_document({**good, "prefix_map": {**good["prefix_map"], "owl": "http://www.w3.org/2002/07/owl#"}},
                               complete)
    check("a prefix map the bytes do not declare: INVALID prefix_map", failed(result) == ["prefix_map"])
    root2 = URIRef(NS + "R1-C2")
    result = verdict(complete, lambda g: g.remove((root2, None, None)))
    issues = [i for i in result["issues"] if i["code"] == "missing_root"]
    check("an approved root removed: INVALID missing_root, attributed to C2 and its root",
          result["status"] == "INVALID" and "missing_root" in failed(result)
          and [(i["constraint_id"], i["shape_iri"]) for i in issues] == [("C2", NS + "R1-C2")])
    intruder = URIRef(NS + "unauthorized")
    result = verdict(complete, lambda g: g.add((intruder, RDF.type, SH.NodeShape)))
    check("an extra '<unauthorized> a sh:NodeShape': INVALID orphan_shape (and the roundtrip)",
          result["status"] == "INVALID" and {"orphan_shape", "serialization_roundtrip_failed"} <= set(failed(result)))
    result = verdict(complete, lambda g: g.add((intruder, SH.targetClass, URIRef(EX + "Book"))))
    check("an extra shape declaring a target: INVALID unexpected_root and orphan_shape",
          {"unexpected_root", "orphan_shape"} <= set(failed(result)))
    result = verdict(complete, lambda g: g.set((root2, SH.targetClass, URIRef(EX + "Person"))))
    issue = next(i for i in result["issues"] if i["code"] == "target_mismatch")
    check("sh:targetClass Book -> Person on C2's root: INVALID target_mismatch, attributed to C2",
          "target_mismatch" in failed(result) and issue["constraint_id"] == "C2")
    result = verdict(complete, lambda g: g.add((root2, SH.targetNode, URIRef(EX + "b1"))))
    check("a second target on a root: INVALID target_mismatch", "target_mismatch" in failed(result))

    # -- SPARQL tampering ----------------------------------------------------------------------------------------
    node3 = URIRef(NS + "R1-C3-sparql")

    def query(text):
        return lambda g: g.set((node3, SH.select, Literal(text)))

    cases = {
        "invalid syntax": (query("SELECT $this WHERE { $this ?p }"), "sparql_parse_error"),
        "forbidden form": (query("SELECT $this WHERE { SERVICE <http://example.org/s> { $this ?p ?o } }"),
                           "sparql_forbidden_form"),
        "not a SELECT of $this": (query("ASK { ?s ?p ?o }"), "sparql_select_form"),
        "prefixed name": (query("SELECT $this WHERE { $this ex:pages ?v }"), "sparql_prefixed_name"),
        "extra sh:select": (lambda g: g.add((node3, SH.select, Literal("SELECT $this WHERE { $this ?p ?o }"))),
                            "sparql_count_mismatch"),
        "missing sh:select": (lambda g: g.remove((node3, SH.select, None)), "sparql_count_mismatch"),
        "orphan SPARQL constraint": (lambda g: (g.add((URIRef(NS + "R1-C9-sparql"), RDF.type, SH.SPARQLConstraint)),
                                                g.add((URIRef(NS + "R1-C9-sparql"), SH.select,
                                                       Literal("SELECT $this WHERE { $this ?p ?o }")))),
                                     "sparql_constraint_orphan"),
        "a CORE root holding a SPARQL constraint": (lambda g: g.add((URIRef(NS + "R1-C1"), SH.sparql, node3)),
                                                    "sparql_count_mismatch"),
        "sh:select as a typed literal": (lambda g: g.set((node3, SH.select, Literal("1", datatype=XSD.integer))),
                                         "sparql_select_literal"),
    }
    outcomes = {name: verdict(complete, mutate) for name, (mutate, _) in cases.items()}
    check("SPARQL: invalid syntax, forbidden form, non-SELECT, prefixed name, extra / missing sh:select, orphan "
          "constraint, CORE root with SPARQL, typed sh:select -> INVALID, each with its own code",
          all(outcomes[name]["status"] == "INVALID" and code in failed(outcomes[name])
              for name, (_, code) in cases.items()))
    check("... and attributed to the constraint where one owns the node (C3's query)",
          any(i["constraint_id"] == "C3" for i in outcomes["invalid syntax"]["issues"]
              if i["code"] == "sparql_parse_error"))

    # -- global SHACL, ownership ---------------------------------------------------------------------------------
    prop = URIRef(NS + "R1-C1-prop")
    result = verdict(complete, lambda g: g.set((prop, SH.minCount, Literal("one"))))
    check("sh:minCount 'one' (parses as RDF, breaks SHACL-SHACL): INVALID meta_shacl in GLOBAL_SHACL_META",
          "meta_shacl" in failed(result)
          and any(c["layer"] == "GLOBAL_SHACL_META" and c["status"] == "FAIL" for c in result["checks"]))
    result = verdict(complete, lambda g: g.add((root2, SH.property, prop)))
    issue = next(i for i in result["issues"] if i["code"] == "cross_constraint_shape_reference")
    check("C2's root referencing C1's property shape: INVALID cross_constraint_shape_reference, attributed to C2",
          "cross_constraint_shape_reference" in failed(result) and issue["constraint_id"] == "C2")
    result = verdict(complete, lambda g: g.add((URIRef(NS + "R1-C9"), RDF.type, SH.NodeShape)))
    check("a root no constraint owns appearing in a complete document: INVALID orphan_shape",
          "orphan_shape" in failed(result))
    check("vocabulary triples shared by artifacts are no ownership problem (ex:Book appears under four roots)",
          not failed(validate_document(serialize(complete), complete)))

    # -- a lexical form rdflib does not keep --------------------------------------------------------------------
    s = Scenario()
    lexical = s.compiled("C1", card("author", low=1))
    value = Literal("01", datatype=XSD.integer, normalize=False)
    lexical["graph"].add((URIRef(lexical["root_shape_iri"] + "-prop"), SH.hasValue, value))
    integration = integrate(rebind(s.state))["integration_result"]
    serialization = serialize(integration)
    reparsed = Graph().parse(data=serialization["turtle_bytes"], format="turtle")
    result = validate_document(serialization, integration)
    check('"01"^^xsd:integer (normalize=False): written as the Turtle integer 01, read back by rdflib 7.6.0 as '
          '"1" — a different RDF term; the document is INVALID (roundtrip, digest), not a warning',
          b"sh:hasValue 01" in serialization["turtle_bytes"]
          and str(reparsed.value(URIRef(lexical["root_shape_iri"] + "-prop"), SH.hasValue)) == "1"
          and result["status"] == "INVALID"
          and failed(result) == ["graph_digest_mismatch", "serialization_roundtrip_failed"]
          and not can_emit(integration, serialization, result))
    s = Scenario()
    canonical = s.compiled("C1", card("author", low=1))
    canonical["graph"].add((URIRef(canonical["root_shape_iri"] + "-prop"), SH.hasValue, Literal("1", datatype=XSD.integer)))
    check('the canonical "1"^^xsd:integer round-trips: VALID',
          verdict(integrate(rebind(s.state))["integration_result"])["status"] == "VALID")

    # -- inputs ------------------------------------------------------------------------------------------------
    def error(serialization, integration):
        try:
            validate_document(serialization, integration)
        except FinalValidationFailure as exc:
            return exc.type
        return None

    check("a serialization of another integration (other digest) -> inconsistent_state",
          error(serialize(unicode), complete) == "inconsistent_state")
    check("a SERIALIZED document for an INCOMPLETE integration -> inconsistent_state",
          error({**serialize(complete), "integration_status": "INCOMPLETE", "graph_digest": incomplete["graph_digest"],
                 "document_complete": False}, incomplete) == "inconsistent_state")
    contradictory = copy.deepcopy(complete)
    contradictory["report"]["shape_iris"].pop("C4")
    check("a report whose shape map is not its included constraints -> inconsistent_state",
          error(serialize(complete), contradictory) == "inconsistent_state")

    # -- the agents, end to end ---------------------------------------------------------------------------------
    request = GenerationRequest(constraint="r", ontology="", options={"generation": {"shape_namespace": NS}})
    state = {"request": request, "integration_result": complete}
    state.update(SerializerAgent(preferences={"domain_prefixes": {"ex": EX}})(state))
    update = agent(state)
    check("Integrator -> Serializer -> FinalDocumentValidator: partial updates; VALID; can_emit",
          set(update) == {"final_document_validation"} and update["final_document_validation"]["status"] == "VALID"
          and can_emit(state["integration_result"], state["serialization_result"], update["final_document_validation"]))
    broken = {**state, "serialization_result": rewritten(state["serialization_result"],
                                                         state["serialization_result"]["turtle_bytes"] + b" junk")}
    update = agent(broken)
    check("an INVALID document is a result, not an operational error",
          set(update) == {"final_document_validation"} and update["final_document_validation"]["status"] == "INVALID")
    errors = [agent({"integration_result": complete}), agent({**state, "integration_result": incomplete})]
    check("missing serialization -> missing_input; a mismatched pair -> inconsistent_state (operational)",
          [e["final_document_validation_error"]["type"] for e in errors] == ["missing_input", "inconsistent_state"]
          and all(e["final_document_validation"] is None for e in errors))

    # -- emission gate and provenance ----------------------------------------------------------------------------
    valid = validate_document(serialize(complete), complete)
    check("can_emit: False for INVALID, for no serialization, for VALID_WITH_WARNINGS without bytes; "
          "True for VALID_WITH_WARNINGS with bytes",
          not can_emit(complete, serialize(complete), {**valid, "status": "INVALID"})
          and not can_emit(complete, None, valid)
          and not can_emit(complete, {**serialize(complete), "status": "NOT_APPLICABLE"}, valid)
          and can_emit(complete, serialize(complete), {**valid, "status": "VALID_WITH_WARNINGS"}))

    def claimed(**report):
        """``complete`` with a report that contradicts its COMPLETE status."""
        tampered = copy.deepcopy(complete)
        tampered["report"].update(report)
        return tampered

    gates = {
        "a system error": can_emit(complete, serialize(complete), valid, system_error={"type": "x"}),
        "a stopped constraint": can_emit(complete, serialize(complete), valid,
                                         execution_failures=[{"constraint_id": "C2"}]),
        "a missing constraint id": can_emit(claimed(missing_constraint_ids=["C2"]), serialize(complete), valid),
        "approved ids not the expected ones": can_emit(claimed(approved_constraint_ids=["C1", "C3", "C4"]),
                                                       serialize(complete), valid),
        "a shape map without one expected id": can_emit(claimed(shape_iris={c: i for c, i in
                                                                            complete["report"]["shape_iris"].items()
                                                                            if c != "C2"}), serialize(complete), valid),
        "no expected constraint": can_emit(claimed(expected_constraint_ids=[], approved_constraint_ids=[],
                                                   shape_iris={}), serialize(complete), valid),
        "not document_complete": can_emit({**complete, "document_complete": False}, serialize(complete), valid),
    }
    check(f"can_emit => no system error, no stopped constraint, a COMPLETE document covering every expected "
          f"constraint id (each refused: {[k for k, v in gates.items() if not v]})",
          not any(gates.values()) and can_emit(complete, serialize(complete), valid))
    serialization = serialize(complete)
    validation = validate_document(serialization, complete)
    provenance = document_provenance(complete, serialization, validation)
    check("provenance is plain JSON (no encoder) with both identities, status, completeness and the gate",
          json.loads(json.dumps(provenance)) == provenance
          and (provenance["document_graph_digest"], provenance["serialized_byte_sha256"], provenance["document_complete"],
               provenance["integration_status"], provenance["final_validation_status"], provenance["can_emit"])
          == (complete["graph_digest"], serialization["byte_sha256"], True, "COMPLETE", "VALID", True)
          and "integration_policy" not in provenance)
    blocked = document_provenance(incomplete, serialize(incomplete), validate_document(serialize(incomplete),
                                                                                       incomplete))
    check("provenance per constraint: root, target, mode, correction and query hashes; for an incomplete document "
          "C2 not approved with its reason, C1 approved and not emitted, and the gate closed",
          provenance["constraints"]["C1"]["root_shape_iri"] == NS + "R1-C1"
          and provenance["constraints"]["C3"]["generation_mode"] == "SYNTHESIZED_FROM_REQUIREMENT"
          and provenance["constraints"]["C3"]["original_query_sha256"]
          and (blocked["constraints"]["C2"]["included"], blocked["constraints"]["C2"]["reason_code"])
          == (False, "semantic_mismatch") and blocked["constraints"]["C1"]["status"] == "APPROVED_NOT_EMITTED"
          and blocked["can_emit"] is False)
    document = Graph().parse(data=serialization["turtle_bytes"], format="turtle")
    literals = {str(o) for o in document.objects() if isinstance(o, Literal)}
    check("no provenance in the RDF: no constraint id, query hash or digest as a literal; graph = integrated graph",
          not literals & {"C1", "C2", "C3", complete["graph_digest"], provenance["constraints"]["C3"][
              "original_query_sha256"]} and graph_digest(document) == complete["graph_digest"])
    traced = {cid: (root, complete["report"]["targets"][cid]["iri"], generated_iris(document, root))
              for cid, root in complete["report"]["shape_iris"].items()}
    check("traceability from report + final graph: C1 -> root -> target -> owned IRIs (disjoint per constraint)",
          set(traced) == {"C1", "C2", "C3", "C4"} and traced["C1"][2] == {NS + "R1-C1", NS + "R1-C1-prop"}
          and traced["C3"][2] == {NS + "R1-C3", NS + "R1-C3-sparql"} and not traced["C1"][2] & traced["C3"][2]
          and all((URIRef(root), SH.targetClass, URIRef(target)) in document for root, target, _ in traced.values()))

    # -- what it never does ---------------------------------------------------------------------------------------
    for module in (final_validation_module, validator_agent_module):
        source = open(module.__file__).read()
        tree = ast.parse(source)
        imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {
            a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        calls = [getattr(c.func, "id", getattr(c.func, "attr", None)) for c in ast.walk(tree) if isinstance(c, ast.Call)]
        check(f"{os.path.basename(module.__file__)}: no model, prompt, inference, LangGraph; no semantic "
              f"revalidation (semantic_validation, critic_validation); no file I/O, no serialize()",
              not any((m == "text2shacl.inference" or m.startswith(("langchain", "text2shacl.inference.prompts", "text2shacl.inference.providers", "text2shacl.inference.context", "text2shacl.inference.models", "text2shacl.inference.policy", "text2shacl.inference.rate_limit",
                                    "langgraph")) or "semantic_validation" in m or "semantic_ir_semantics" in m or "critic_validation" in m)
                      for m in imported)
              and not {"open", "write_text", "write_bytes", "serialize", "invoke"} & set(calls))

    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
