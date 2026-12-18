"""FullWorkflow: GenerationRequest -> GenerationResult, orchestrated by LangGraph.

Every agent is the real one; only the chat models are scripted (one script per
role, consumed in call order — the run is sequential, so the order is fixed).
A scripted reply may be a function of the prompt, to cite the ids (E1, C1.F3,
failing case ids) the run itself assigns. The removed structured synthesis route uses
the same test seam as the synthesizer suite: the planner's compilation-gap
check, patched for one constraint.

    python tests/end_to_end/test_full_workflow.py
"""

from tests.support.workflow import ADULT_DRAFT, AGE, AGE_IRIS, AUTHOR, BOOK, BUDGET_ONE, CHECKS, CLASS, COMPARISON_QUERY, CONSTRAINT_LOCAL_ERRORS, CONTEXT_ONTOLOGY, CORE, CORRECTOR_PAYLOADS, ConstraintValidatorAgent, DATATYPE, DIRECT, EX, EXISTS_QUERY, FullWorkflow, FullWorkflowConfig, GenerationRequest, Graph, INTERPRETATION, LITERAL, NS, OBJECT, ONTOLOGY, PAGES, RESULTS, RequestedTarget, Run, SELECTOR_ROLE, SPARQL, SRC, STILL_WRONG, SYNTH, ScriptedModel, TraceConfig, TranslationWorkflow, UNIVERSAL_QUERY, WORKFLOW_COMPONENT_PATHS, _loop_router, ast, axis, binding, cases, check, copy, correction, create_system, dataclasses, direct, forced_synthesis, graph_step_bound, grounded, grounder_input, inspect_sparql_query, json, kept_for_review, more_context, node_shapes_of, node_visits, ontology_entities, os, prompt, public_root, re, ref, retrieval, review, semantic_view, sent_payload, serializer_agent_module, statuses, step, sys, system_module, tempfile, unresolved


def supplementary_value_invariants():
    """Supplementary values reach the grounder only: a run whose grounder does
    not use them behaves exactly as a run without them."""
    from text2shacl.workflows import SupplementaryValue

    values = (SupplementaryValue("http://vocab.example.org/status/active", "IRI"),
              SupplementaryValue("42", "LITERAL", "INTEGER"), SupplementaryValue("A-17"))
    plain, supplied = Run(CORE), Run(CORE)
    supplied.request = dataclasses.replace(supplied.request, supplementary_values=values)
    plain.go(), supplied.go()

    def comparable(run):
        details = copy.deepcopy(run.result.details)
        for event in details["execution_trace"]["events"]:
            event.pop("duration_ms", None)
        return run.result.shape, run.result.valid, details

    check("a run whose grounder does not use the supplementary values: the same document, validity and details",
          comparable(plain) == comparable(supplied) and plain.calls() == supplied.calls())
    same = {role: [prompt(call) for call in plain.models[role].calls]
            == [prompt(call) for call in supplied.models[role].calls]
            for role in ("decomposer", SELECTOR_ROLE, "grounder")}
    check(f"the decomposer and the Target Selector get the same prompts; only the grounder's differ ({same})",
          same == {"decomposer": True, SELECTOR_ROLE: True, "grounder": False})
    sent, before = grounder_input(supplied.models["grounder"].calls[0]), grounder_input(
        plain.models["grounder"].calls[0])
    check("the grounder's request holds the same terms and evidence, and the values beside them",
          {k: v for k, v in sent.items() if k != "supplementary_values"} == before
          and sent["supplementary_values"][2] == {"ref": "SV3", "value": "A-17", "kind": "AMBIGUOUS", "datatype": None})
    package = os.path.join(SRC, "text2shacl")
    readers = sorted(path for path in WORKFLOW_COMPONENT_PATHS
                     if "supplementary_value" in open(os.path.join(package, path)).read())
    check(f"supplementary values are read only by their declared component owners ({readers})",
          readers == ['generation/corrector.py', 'generation/direct_sparql/synthesizer.py', 'generation/hitl_draft_fallback.py', 'generation/validation/authority.py', 'runtime/tracing/capture.py', 'understanding/grounding/factory.py', 'understanding/grounding/supplementary_values.py', 'workflows/full/workflow.py', 'workflows/state.py'])
    from text2shacl.ontology import parse_ontology_graph
    graph = parse_ontology_graph(supplied.request.ontology, supplied.request.ontology_filename)
    check("the ontology is the request's ontology alone: no supplementary value among its terms or entities",
          not any(v.value in {str(t) for triple in graph for t in triple} for v in values)
          and not any(v.value in json.dumps(ontology_entities(graph)) for v in values))


def supplementary_value_routes():
    """B and the IR route: a request's supplementary values reach every agent that interprets its text — the
    grounder and, when it answers DIRECT_SYNTHESIS_REQUIRED, the direct synthesizer — and nothing after
    interpretation."""
    from text2shacl.workflows import SupplementaryValue

    reg = "http://registry.example.org/person/42"
    values = (SupplementaryValue(reg, "IRI"), SupplementaryValue("A-17"))
    run = Run(DIRECT).script("direct_synthesizer", {**direct(EXISTS_QUERY, "C1"), "supplementary_values": []})
    run.request = dataclasses.replace(run.request, supplementary_values=values)
    run.go()
    grounder_sent = grounder_input(run.models["grounder"].calls[0])["supplementary_values"]
    direct_calls = run.models["direct_synthesizer"].calls
    direct_sent = json.loads(direct_calls[0][-1].content.split("\n", 1)[1]) if direct_calls else {}
    check("direct route: the grounder (DIRECT_SYNTHESIS_REQUIRED) and then the direct synthesizer receive the same "
          "supplementary values, "
          "exact and in request order",
          grounder_sent == [{"ref": "SV1", "value": reg, "kind": "IRI", "datatype": None},
                            {"ref": "SV2", "value": "A-17", "kind": "AMBIGUOUS", "datatype": None}]
          and len([m for m in direct_calls[0] if not m.content.startswith("ONTOLOGY CONTEXT")]) == 3
          and direct_sent["supplementary_values"]["values"] == [
              {"id": "SV1", "kind": "IRI", "datatype": None, "value": reg},
              {"id": "SV2", "kind": "AMBIGUOUS", "datatype": None, "value": "A-17"}]
          and run.entry("C1")["generation_mode"] == "SYNTHESIZED_FROM_REQUIREMENT")

    kit = {**CORE, "ground": grounded(lambda m: {"kind": "REQUIRED_VALUE", "path": [step(m, "author")],
                                                 "value": {"supplementary_value": "SV1", "language_evidence": "NONE"}})}
    run = Run(kit)
    run.request = dataclasses.replace(run.request, supplementary_values=values)
    result = run.go()
    check("IR route: a supplementary IRI normalized by the grounder is compiled (Core sh:hasValue), validated from "
          "the IR alone and emitted; no critic is called, no SV id reaches the document",
          result.valid and f"sh:hasValue <{reg}>" in result.shape and re.search(r"\bSV\d+\b", result.shape) is None
          and run.entry("C1")["generation_mode"] == "COMPILED_CORE"
          and not any(role.startswith("critic") for role in run.calls()))


# -- recovery: the Loan comparison through the direct route --------------------------------------------------------

LOAN_INTERPRETATION = {
    "semantic_summary": "Every start date of a Loan is before every withdrawal date of its copy.",
    "target_iri": EX + "Loan",
    "path_bindings": [binding("start", "startDate"), binding("withdrawal", "copy", "withdrawalDate")],
    "quantification": [{"role": "start", "kind": "FORALL", "n": None, "detail": None},
                       {"role": "withdrawal", "kind": "FORALL", "n": None, "detail": None}],
    "existence_conditions": [{"role": "start", "requirement": "MAY_BE_ABSENT", "detail": None}],
    "equality_semantics": {"kind": "IDENTITY_NOT_APPLICABLE", "detail": None},
    "vacuity_semantics": {"kind": "VACUOUSLY_SATISFIED", "detail": None}, "implementation_notes": []}


def direct_loan(cid):
    return {"status": "GENERATED", "constraint_id": cid, "select_query": COMPARISON_QUERY,
            "interpretation": LOAN_INTERPRETATION, "used_iris": inspect_sparql_query(COMPARISON_QUERY)["iris"],
            "supporting_fact_ids": [], "assumptions": []}


def recovery_budget_policy(wrong_again):
    """One recovery budget per constraint, spent only by the orchestrator: a constraint keeps its route (no
    route fallback, a GROUNDED meaning never goes to the direct synthesizer), so its corrections may spend it all.
    Never an attempt N+1; a failure no correction can repair spends nothing."""
    from tests.support.direct_route_fixture import repair_run, wrong_query

    def trail(run):
        return [(a["index"], a["mechanism"].split("_")[0], a["outcome"]) for a in run.details["recovery"]["attempts"]]

    for budget in (0, 1, 2, 5):
        run = repair_run(budget, [wrong_query(i) for i in range(budget)], draft=True)
        check(f"budget {budget}: exactly {budget} Direct corrections, no attempt {budget + 1}, then review",
              not run.result.valid and trail(run) == [(i, "CORRECT", "CORRECTED") for i in range(1, budget + 1)]
              and run.calls("corrector") == budget and run.calls("direct_synthesizer") == 1
              and run.entry("C2")["generation_mode"] == "SYNTHESIZED_FROM_REQUIREMENT" and not run.unused())
    payloads = [sent_payload(call) for call in run.models["corrector"].calls]
    check("every correction receives exactly the same decided meaning", len(payloads) == 5
          and len({json.dumps(p["decided_meaning"], sort_keys=True) for p in payloads}) == 1)
    for budget, queries in ((1, [EXISTS_QUERY]), (5, [wrong_query(0), EXISTS_QUERY])):
        run = repair_run(budget, queries)
        check(f"budget {budget}: correction repairs the implementation on the admitted route",
              run.result.valid and trail(run) == [(i, "CORRECT", "CORRECTED") for i in range(1, len(queries) + 1)]
              and run.entry("C2")["generation_mode"] == "SYNTHESIZED_FROM_REQUIREMENT" and not run.unused())
    run = repair_run(5, [wrong_query(0), EXISTS_QUERY])
    check("successful second correction preserves complete query lineage", run.entry("C2")["lineage"]["correction_count"] == 2)
    refused = {"status": "FAILED", "constraint_id": "C1", "reason_code": "cannot_satisfy_regression_cases",
               "detail": "x"}
    run = Run(DIRECT, config=FullWorkflowConfig(recovery_max_retries=3)) \
        .script("direct_synthesizer", direct(UNIVERSAL_QUERY, "C1")) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1")) \
        .script("corrector", correction(STILL_WRONG, AGE_IRIS), refused, refused) \
        .script("hitl_draft_fallback", ADULT_DRAFT)
    result = run.go()
    check("the direct route (a decided COMPLEX_CONDITION): the corrections spend the whole budget (3), "
          "refused ones included, the earlier correction stays in force; no attempt 4, terminal",
          kept_for_review(result)
          and trail(run) == [(1, "CORRECT", "CORRECTED"), (2, "CORRECT", "FAILED"), (3, "CORRECT", "FAILED")]
          and run.calls("corrector") == 3 and run.entry("C1")["corrected"] and not run.unused())
    run = Run(DIRECT).script("direct_synthesizer", direct(UNIVERSAL_QUERY, "C1")) \
        .script("critic_cases", cases("C1")).script("critic_review", review(
            "C1", QUANTIFICATION=axis("QUANTIFICATION", "UNCLEAR", detail="cannot tell from the evidence")))
    result = run.go()
    check("a failure no correction can repair (a critique with an UNCLEAR axis needs evidence, not a repair): no "
          "attempt, nothing spent, terminal",
          not result.valid and trail(run) == [] and run.calls("corrector") == 0 and not run.unused())


def recovery_scenarios():
    """Every AtomicConstraint is implemented, validated and integrated, or the run is invalid; a constraint without
    an approved artifact is recovered by its next legitimate route first."""
    from text2shacl.workflows import SupplementaryValue

    run = Run(CORE, SPARQL, CORE)
    result = run.go()
    report = run.details["integration_report"]
    check("A. three constraints, three approved artifacts: COMPLETE, document_complete, valid, a shape",
          result.valid and result.shape and run.details["document_complete"]
          and report["expected_constraint_ids"] == report["approved_constraint_ids"] == ["C1", "C2", "C3"])

    # B. A value the source does not type, used where the ontology says nothing either: a property declared
    # without kind or range. The lexical fallback decides, and the constraint is implemented.
    tagged = ONTOLOGY.replace("@prefix xsd:", "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n"
                                              "@prefix xsd:") + 'ex:tag a rdf:Property ; rdfs:label "tag" .\n'
    tag_kit = {"text": "Every Book must carry the registered tag.",
               "links": (("Book", "CLASS", BOOK, CLASS), ("tag", "PROPERTY", EX + "tag", ["rdf_property"])),
               "ground": grounded(lambda m: {
                   "kind": "REQUIRED_VALUE", "path": [step(m, "tag")],
                   "value": {"supplementary_value": "SV1", "language_evidence": "NONE"}})}
    for value, written in (("urn:example:tag:42", "sh:hasValue <urn:example:tag:42>"),
                           ("active", 'sh:hasValue "active"')):
        run = Run(CORE, SPARQL, tag_kit, ontology=tagged)
        run.request = dataclasses.replace(run.request, supplementary_values=(SupplementaryValue(value),))
        result = run.go()
        check(f"B. C3's AMBIGUOUS value {value!r}, no ontology, wording or quote evidence: the lexical fallback "
              f"resolves it ({written}), C3 is implemented and the document is complete",
              result.valid and written in result.shape and run.details["document_complete"]
              and run.entry("C3")["generation_mode"] == "COMPILED_CORE")

    from tests.support.direct_route_fixture import repair_run, wrong_query
    wrong_again = correction(wrong_query(0), AGE_IRIS)
    run = repair_run(2, [wrong_query(0), EXISTS_QUERY])
    check("E. Direct implementation repair preserves its route, fixed meaning and complete valid delivery",
          run.result.valid and run.details["document_complete"] and run.details["implementation_fallbacks"] == []
          and run.entry("C2")["generation_mode"] == "SYNTHESIZED_FROM_REQUIREMENT" and run.entry("C2")["corrected"]
          and run.entry("C2")["assurance"] == "STRUCTURALLY_VERIFIED"
          and [(a["index"], a["mechanism"], a["outcome"]) for a in run.details["recovery"]["attempts"]]
          == [(1, "CORRECT_FROM_REQUIREMENT", "CORRECTED"), (2, "CORRECT_FROM_REQUIREMENT", "CORRECTED")]
          and run.calls("direct_synthesizer") == 1 and not run.unused())
    with tempfile.TemporaryDirectory() as directory:
        repair_run(2, [wrong_query(0), EXISTS_QUERY], trace=TraceConfig(
            level="SUMMARY", run_directory=directory, layout="run"))
        with open(os.path.join(directory, "events.jsonl"), encoding="utf-8") as handle:
            steps = [json.loads(line) for line in handle if '"record": "step"' in line]
    check("E. persisted SUMMARY identifies both budget units, repair mechanism, reason and Critic origin",
          [(step["technical_node"], step["recovery"]) for step in steps if step["recovery"]]
          == [("correct", {"index": i, "max_retries": 2, "mechanism": "CORRECT_FROM_REQUIREMENT",
                           "reason_code": "implementation_defect", "originating_check": "CRITIC"}) for i in (1, 2)])

    recovery_budget_policy(wrong_again)
    CORRECTOR_PAYLOADS.clear()
    run = repair_run(1, [EXISTS_QUERY])
    sent = CORRECTOR_PAYLOADS[-1]
    check("A. a Direct implementation defect is corrected once under the same admitted contract, revalidated and emitted",
          run.result.valid and run.details["document_complete"] and run.entry("C2")["corrected"]
          and sent["semantic_authority"] == "ADMITTED_DIRECT_CONTRACT"
          and sent["generation_mode"] == "SYNTHESIZED_FROM_REQUIREMENT"
          and sent["decided_meaning"]["semantic_constraint"]["expression"]["kind"] == "COMPLEX_CONDITION"
          and [e["outcome"] for e in run.events("revalidate_corrected")] == ["VALID"]
          and run.calls("corrector") == 1 and not run.unused())
    run = repair_run(2, [wrong_query(0), wrong_query(1)], draft=True)
    check("A. a corrected Direct candidate failing frozen cases remains unapproved; budget forbids a third correction",
          not run.result.valid and run.calls("corrector") == 2 and not run.entry("C2")["approved"]
          and run.entry("C2")["corrected"] and run.entry("C2")["critique_status"] == "REJECTED" and not run.unused())
    run = repair_run(5, [wrong_query(0), EXISTS_QUERY])
    check("a later correction repairs the artifact in force; lineage and route name both attempts",
          run.result.valid and run.entry("C2")["lineage"]["correction_count"] == 2
          and [a["mechanism"] for a in run.details["recovery"]["attempts"]]
          == ["CORRECT_FROM_REQUIREMENT", "CORRECT_FROM_REQUIREMENT"] and not run.unused())


def completeness_invariants():
    """Over every run of this suite: valid only with a complete document covering every AtomicConstraint."""
    valid = [r for r in RESULTS if r.valid]
    complete = all(r.details["document_complete"] and r.details["integration_status"] == "COMPLETE"
                   and r.details["integration_report"]["expected_constraint_ids"]
                   == r.details["integration_report"]["approved_constraint_ids"]
                   == list(r.details["integration_report"]["shape_iris"])
                   and not r.details["integration_report"]["missing_constraint_ids"]
                   and r.details["system_error"] is None and not r.details["operational_failures"] for r in valid)
    missing = [r for r in RESULTS if (r.details.get("integration_report") or {}).get("missing_constraint_ids")]
    check(f"over all {len(RESULTS)} runs: valid=True => document_complete and expected == approved == emitted "
          f"constraint ids ({len(valid)} valid runs)", valid and complete)
    check(f"over all runs: a constraint missing from the automatic document => valid=False, never READY; its "
          f"result REVIEW_REQUIRED with a document or FAILED without one ({len(missing)} such runs)",
          missing and all(not r.valid and r.status in ("REVIEW_REQUIRED", "FAILED")
                          and bool(r.shape) == (r.status == "REVIEW_REQUIRED") for r in missing))
    check(f"over all {len(RESULTS)} runs, the public invariants: valid <=> READY; READY => complete, structurally "
          f"usable, no review, a document; FAILED => no document; every READY result's constraints READY",
          all(r.valid == (r.status == "READY") for r in RESULTS)
          and all(r.document_complete and r.artifact_valid and not r.review_required and r.shape
                  for r in RESULTS if r.valid)
          and all(not r.shape for r in RESULTS if r.status == "FAILED")
          # A NO_CONSTRAINT constraint (nothing to enforce, understood) contributes nothing to a READY result.
          and all(c["status"] in ("READY", "NO_CONSTRAINT") for r in RESULTS if r.valid
                  for c in r.details["contributions"]))


FALLBACK_NS = "urn:text2shacl:generated-shapes:"
STANDARD_HEAD = """@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
"""
# Ontologies made only of vocabularies Text2SHACL treats as standard: no domain namespace to derive.
SKOS_ONTOLOGY = STANDARD_HEAD + """@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
skos:Concept a owl:Class ; rdfs:label "Concept" .
skos:prefLabel a rdf:Property ; rdfs:label "preferred label" ; rdfs:domain skos:Concept .
"""
DCTERMS_ONTOLOGY = STANDARD_HEAD + """@prefix dcterms: <http://purl.org/dc/terms/> .
dcterms:LicenseDocument a rdfs:Class ; rdfs:label "License Document" .
dcterms:title a rdf:Property ; rdfs:label "Title" .
"""
DOMAIN_ONTOLOGY = STANDARD_HEAD + """<https://example.test/domain#Person> a owl:Class ; rdfs:label "Person" .
"""


def configured_targets():
    """A target and a property the run configures: checked against the ontology
    before any model call, authoritative over the text (the Target Selector takes
    the configured target without a model call), used by every meaning."""
    run = Run(CORE)
    run.request = dataclasses.replace(run.request, target=RequestedTarget(iri=EX + "Book", kind="CLASS",
                                                                          property_iri=EX + "author"))
    result = run.go()
    sent = grounder_input(run.models["grounder"].calls[0])
    check("configured CLASS target and property: valid, the root targets the configured class, the property's type "
          "derived (object_property) and recorded; the Target Selector decides by configuration (no model call)",
          result.valid and f"sh:targetClass <{EX}Book>" in result.shape.replace("ex:Book", f"<{EX}Book>")
          and run.entry("C1")["target"] == {"kind": "CLASS", "iri": EX + "Book"}
          and run.details["derived"]["target_property_type"] == {"value": "object_property", "derivation": "derived"}
          and run.details["configuration_warnings"] == [] and run.calls(SELECTOR_ROLE) == 0)
    check("... the grounder is given the configured focus and the configured property every meaning must use",
          sent["focus"] == {"ref": ref(run.models["grounder"].calls[0], BOOK), "uri": BOOK, "kind": "CLASS"}
          and sent["configured_properties"] == [ref(run.models["grounder"].calls[0], AUTHOR)])

    for label, target, why in (
            ("a configured target the ontology lacks", RequestedTarget(iri=EX + "Novel", kind="CLASS"), "target.iri"),
            ("a property as the configured class", RequestedTarget(iri=EX + "author", kind="CLASS"), "target.iri"),
            ("a configured property the ontology lacks", RequestedTarget(property_iri=EX + "editor"),
             "target.property.iri"),
            ("a configured property of another type", RequestedTarget(property_iri=EX + "pages",
                                                                       property_type="object_property"),
             "target.property.type"),
            ("a NODE target the ontology lacks", RequestedTarget(iri=EX + "b1", kind="NODE"), "target.iri"),
            ("an OBJECTS_OF target on a datatype property (its objects are literals)",
             RequestedTarget(iri=EX + "pages", kind="OBJECTS_OF"), "target.iri")):
        run = Run(CORE)
        run.request = dataclasses.replace(run.request, target=target)
        result = run.go()
        error = run.details["system_error"] or {}
        check(f"{label}: invalid_configuration ({why}) before any model call, no document",
              not result.valid and result.shape == "" and error.get("type") == "invalid_configuration"
              and error["message"].startswith(why) and run.calls() == {})

    run = Run(CORE)
    run.script("grounder", CORE["ground"]("C1"))  # the retry: the same meaning, still without ex:pages
    run.request = dataclasses.replace(run.request, target=RequestedTarget(property_iri=EX + "pages"))
    result = run.go()
    failure = (run.details["operational_failures"] or [{}])[0]
    check("a configured property no meaning uses: that constraint fails (grounding output invalid, after one "
          "retry), never the whole run; no document",
          not result.valid and run.details["system_error"] is None and run.calls("grounder") == 2
          and failure.get("constraint_id") == "C1" and failure.get("error_type") == "configured_property_missing")

    pages = {"text": "Every Book must have pages.",
             "links": (("Book", "CLASS", BOOK, CLASS), ("pages", "PROPERTY", PAGES, DATATYPE)),
             "ground": grounded(lambda m: {"kind": "CARDINALITY", "path": [step(m, "pages")], "min_count": 1})}
    run = Run(CORE, pages).script("grounder", pages["ground"]("C2"))
    run.request = dataclasses.replace(run.request, target=RequestedTarget(property_iri=EX + "author"))
    result = run.go()
    check("target.property is authoritative for EVERY AtomicConstraint: C1 uses ex:author and is approved, C2 "
          "(pages) cannot — after the grounder's one retry it fails — so the run is not valid (never C1's document "
          "alone as a valid one); kept for review: C1 READY, C2 FAILED; no recovery budget spent",
          # R4 abstains: the configured ex:author and the linked ex:pages are two properties (its bounded domain)
          kept_for_review(result, complete=False) and statuses(run) == {"C1": "READY", "C2": "FAILED"}
          and run.entry("C1")["status"] == "APPROVED_NOT_EMITTED"
          and [f["constraint_id"] for f in run.details["operational_failures"]] == ["C2"]
          and run.details["operational_failures"][0]["error_type"] == "configured_property_missing"
          and run.details["recovery"]["attempts"] == [] and run.calls("corrector") == 0
          and run.calls("grounder") == 3 and not run.unused())

    volume = {"text": "Every Volume must have an author.", "links": (("author", "PROPERTY", AUTHOR, OBJECT),),
              "ground": grounded(lambda m: {"kind": "CARDINALITY", "path": [step(m, "author")], "min_count": 1})}
    run = Run(volume, ontology=ONTOLOGY + 'ex:Volume rdfs:comment "A volume." .\n')
    run.request = dataclasses.replace(run.request, target=RequestedTarget(iri=EX + "Volume", kind="CLASS"))
    result = run.go()
    check("a configured class the ontology neither types nor uses as a class: accepted with a warning, the run "
          "targets it",
          result.valid and run.entry("C1")["target"] == {"kind": "CLASS", "iri": EX + "Volume"}
          and len(run.details["configuration_warnings"]) == 1 and "target.iri" in run.details["configuration_warnings"][0])


def target_kinds():
    """NODE, SUBJECTS_OF and OBJECTS_OF targets end to end: the configured
    entity is the focus, the root declares the kind's SHACL target, and the
    oracle's cases make their focus a focus node of it (the NODE cases share
    the node, so each runs alone)."""
    ontology = ONTOLOGY + "ex:b1 a ex:Book ; rdfs:label \"b1\" .\n"

    def kit(text, path_name, linked):
        return {"text": text, "links": linked,
                "ground": grounded(lambda m: {"kind": "CARDINALITY", "path": [step(m, path_name)], "min_count": 1})}

    author = ("author", "PROPERTY", AUTHOR, OBJECT)
    cases = (
        ("NODE", "b1", "The book b1 must have an author.", "author", (author,), "sh:targetNode"),
        ("SUBJECTS_OF", "author", "Everything that has an author must have pages.", "pages",
         (author, ("pages", "PROPERTY", PAGES, DATATYPE)), "sh:targetSubjectsOf"),
        ("OBJECTS_OF", "author", "Every author must have an age.", "age", (author, ("age", "PROPERTY", AGE, DATATYPE)),
         "sh:targetObjectsOf"))
    for kind, focus, text, path_name, linked, predicate in cases:
        run = Run(kit(text, path_name, linked), ontology=ontology)
        run.request = dataclasses.replace(run.request, target=RequestedTarget(iri=EX + focus, kind=kind))
        result = run.go()
        check(f"{kind} target: valid, the root declares {predicate} ex:{focus}, the oracle verified the artifact "
              f"(COMPILED_FROM_IR), the integration report records the kind",
              result.valid and f"{predicate} ex:{focus}" in result.shape
              and run.entry("C1")["target"] == {"kind": kind, "iri": EX + focus}
              and run.entry("C1")["assurance"] == "COMPILED_FROM_IR")
    check("the grounder is given the configured focus with its kind (the objects of author), by configuration: no "
          "Target Selector call",
          grounder_input(run.models["grounder"].calls[0])["focus"]["kind"] == "OBJECTS_OF"
          and grounder_input(run.models["grounder"].calls[0])["focus"]["uri"] == AUTHOR
          and run.calls(SELECTOR_ROLE) == 0)


def shape_namespace_policy():
    """Independent namespace/prefix overrides over a neutral default, never ontology-derived."""
    from rdflib import RDF, SH, URIRef

    from text2shacl.ontology import parse_ontology

    system = FullWorkflow(models={"default": None})

    def prepared(ontology, generation=None, full=False, **fields):
        """The prepared shape namespace and prefix (``full``: with how each was obtained)."""
        effective, _, _ = system._prepare(GenerationRequest(constraint="r", ontology=ontology,
                                                         options={"generation": generation} if generation else {},
                                                         **fields))
        prepared_generation = effective.options["generation"]
        return prepared_generation if full else {key: prepared_generation[key]
                                                 for key in ("shape_namespace", "shape_prefix")}

    check("the default is the system's own constant", system_module.DEFAULT_SHAPE_NAMESPACE == FALLBACK_NS)
    explicit = "https://example.org/my-shapes/"
    for label, ontology in (("domain", ONTOLOGY), ("other domain", DOMAIN_ONTOLOGY),
                            ("SKOS", SKOS_ONTOLOGY), ("DCTERMS", DCTERMS_ONTOLOGY)):
        full = prepared(ontology, full=True)
        check(f"{label}: default namespace and prefix, source default; never derived from ontology",
              prepared(ontology) == {"shape_namespace": FALLBACK_NS, "shape_prefix": "shape"}
              and full["shape_namespace_source"] == full["shape_prefix_source"] == "default"
              and not parse_ontology("o.ttl", ontology).get("shape_namespace"))
    for options, namespace, prefix, sources in (
            ({}, FALLBACK_NS, "shape", ("default", "default")),
            ({"shape_namespace": explicit}, explicit, "shape", ("explicit", "default")),
            ({"shape_prefix": "gen"}, FALLBACK_NS, "gen", ("default", "explicit")),
            ({"shape_namespace": explicit, "shape_prefix": "gen"}, explicit, "gen", ("explicit", "explicit"))):
        full = prepared(ONTOLOGY, options, full=True)
        result = Run(CORE, options={"generation": options}).go()
        check(f"independent overrides {options}: exact values, sources and serialized binding",
              (full["shape_namespace"], full["shape_prefix"]) == (namespace, prefix)
              and (full["shape_namespace_source"], full["shape_prefix_source"]) == sources
              and result.valid and f"@prefix {prefix}: <{namespace}>" in result.shape)
    default, configured = Run(CORE, options={}).go(), Run(
        CORE, options={"generation": {"shape_namespace": FALLBACK_NS}}).go()
    check("default and explicitly configured default serialize identical documents",
          default.valid and default.shape == configured.shape)

    graph = Graph().parse(data=f"@prefix shape: <{FALLBACK_NS}> .\n@prefix sh: <http://www.w3.org/ns/shacl#> .\n"
                               "shape:req-123 a sh:NodeShape .", format="turtle")
    check("5. RDFLib: shape:req-123 in the fallback namespace is the IRI urn:text2shacl:generated-shapes:req-123",
          set(graph) == {(URIRef(FALLBACK_NS + "req-123"), RDF.type, SH.NodeShape)})

    skos = "http://www.w3.org/2004/02/skos/core#"
    labelled = {"text": "Every Concept must have a preferred label.",
                "links": (("Concept", "CLASS", skos + "Concept", CLASS),
                          ("preferred label", "PROPERTY", skos + "prefLabel", ["rdf_property"])),
                "ground": grounded(lambda m: {"kind": "CARDINALITY", "min_count": 1,
                                              "path": [{"property": ref(m, skos + "prefLabel"), "inverse": False}]})}
    run = Run(labelled, ontology=SKOS_ONTOLOGY, options={})
    result = run.go()
    document = Graph().parse(data=result.shape, format="turtle")
    root = public_root(run, "C1")
    check("5. a request on a standard-only ontology runs to a valid document: shapes named in the fallback "
          "namespace, bound to the default prefix, parsed back by RDFLib",
          result.valid and run.details["system_error"] is None and f"@prefix shape: <{FALLBACK_NS}> ." in result.shape
          and str(root).startswith(FALLBACK_NS) and f"shape:{str(root)[len(FALLBACK_NS):]} a sh:NodeShape" in result.shape
          and (root, RDF.type, SH.NodeShape) in document
          and run.details["serialization"]["prefix_map"]["shape"] == FALLBACK_NS)
    same = Run(labelled, ontology=SKOS_ONTOLOGY, options={"generation": {"shape_namespace": FALLBACK_NS}}).go()
    check("6. the fallback is only a namespace choice: the same run configured with it gives the same bytes",
          same.shape == result.shape)

    for label, ontology in (("not RDF", "this is @@ not RDF"), ("empty", "")):
        run = Run(CORE, ontology=ontology, options={})
        result = run.go()
        check(f"7. an ontology that cannot be parsed ({label}) is still invalid_configuration, before any model; "
              f"no fallback hides it",
              (result.shape, result.valid) == ("", False) and not run.calls()
              and run.details["system_error"]["type"] == "invalid_configuration"
              and "cannot be parsed" in run.details["system_error"]["message"]
              and FALLBACK_NS not in json.dumps(run.details, default=str))
    malformed = "not a namespace"
    run = Run(CORE, options={"generation": {"shape_namespace": malformed}})
    result = run.go()
    check("8. an explicit malformed namespace is kept as given (never replaced by the fallback) and fails as before",
          prepared(ONTOLOGY, {"shape_namespace": malformed})["shape_namespace"] == malformed
          and not result.valid and result.shape == "" and FALLBACK_NS not in json.dumps(run.details, default=str))

    # The typed request fields (run configuration v1) and how each value was obtained.
    full = prepared(ONTOLOGY, full=True)
    check("9. effective values record both defaults",
          (full["shape_namespace_source"], full["shape_prefix_source"]) == ("default", "default"))
    full = prepared(ONTOLOGY, shape_namespace=explicit, shape_prefix="gen", full=True)
    check("9. typed request fields: an explicit namespace and prefix are kept (explicit)",
          (full["shape_namespace"], full["shape_prefix"], full["shape_namespace_source"], full["shape_prefix_source"])
          == (explicit, "gen", "explicit", "explicit"))
    declared = ONTOLOGY.replace("@prefix ex:", f"@prefix my-sh: <{explicit}> .\n@prefix ex:", 1)
    check("10. the prefix is derived for the effective (explicit) namespace: a prefix the ontology binds to it wins",
          prepared(declared, shape_namespace=explicit) == {"shape_namespace": explicit, "shape_prefix": "my-sh"})
    check("10. ... or one the request's own prefixes bind to it",
          prepared(ONTOLOGY, shape_namespace=explicit, prefixes={"gen-sh": explicit})["shape_prefix"] == "gen-sh")
    check("10. 'shape' taken by the request's prefixes for another namespace -> shape2",
          prepared(ONTOLOGY, prefixes={"shape": "https://other.example/"})["shape_prefix"] == "shape2")
    effective, _, _ = system._prepare(GenerationRequest(constraint="r", ontology=ONTOLOGY,
                                                     prefixes={"schema": "https://schema.org/"}))
    check("10. the request's prefixes (a mapping) reach the agents as their Turtle block",
          "@prefix schema: <https://schema.org/> ." in effective.options["generation"]["prefixes"])
    run = Run(CORE, options={})
    run.request = dataclasses.replace(run.request, shape_prefix="dup", prefixes={"dup": "https://other.example/"})
    run.go()
    check("10. an explicit shape prefix the request's prefixes bind elsewhere -> invalid configuration, no model call",
          run.details["system_error"]["type"] == "invalid_configuration" and not run.calls())
    xml = ('<?xml version="1.0"?><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
           'xmlns:owl="http://www.w3.org/2002/07/owl#"><owl:Class rdf:about="http://example.org/x#A"/></rdf:RDF>')
    run = Run(CORE, ontology=xml)
    run.request = dataclasses.replace(run.request, ontology_format="turtle")
    run.go()
    check("11. a declared ontology format is never second-guessed: RDF/XML declared as Turtle -> invalid "
          "configuration (no silent fallback)", run.details["system_error"]["type"] == "invalid_configuration"
          and "turtle" in run.details["system_error"]["message"] and not run.calls())


def main():
    # -- construction --------------------------------------------------------------------------------------
    system = FullWorkflow(models={"default": ScriptedModel()})
    check("FullWorkflow is a TranslationWorkflow named full, the registry's default",
          isinstance(system, TranslationWorkflow) and system.name == "full"
          and type(create_system()) is FullWorkflow)
    check("defaults: AUTO, rounds GROUNDING 2, DIRECT_SYNTHESIS 1, CRITIC 1; no integration "
          "policy (complete-only)",
          system.config.as_dict() == {"grounding_context_rounds": 2,
                                      "direct_context_rounds": 1, "critic_context_rounds": 1,
                                      "recovery_max_retries": 5})
    rejected = []
    for bad in ({"critic_context_rounds": 9}, {"grounding_context_rounds": -1}, {"direct_context_rounds": True}):
        try:
            FullWorkflow(FullWorkflowConfig(**bad), models={})
        except ValueError:
            rejected.append(bad)
    try:
        FullWorkflowConfig(integration_policy="PARTIAL_WITH_REPORT")
        policy_refused = False
    except TypeError:
        policy_refused = True
    try:
        FullWorkflowConfig(implementation_preference="AUTO")
        preference_refused = False
    except TypeError:
        preference_refused = True
    check("an invalid configuration is refused at construction (rounds out of range or bool); an integration "
          "policy and an implementation preference (C03) do not exist any more",
          len(rejected) == 3 and policy_refused and preference_refused)
    graph = system._graph.get_graph()
    nodes = set(graph.nodes) - {"__start__", "__end__"}
    edges = {(e.source, e.target) for e in graph.edges}
    expected_nodes = set(system_module._LINEAR) | {loop[1] for loop in system_module._LOOPS.values()}
    check(f"one global StateGraph: {len(nodes)} nodes (25 linear — the Ontology Linker and the Target Selector "
          f"among them —, fallback_routes, the profile, document and merge steps and the HITL draft fallback "
          f"included, + 4 context expansions)",
          nodes == expected_nodes and len(nodes) == 26)
    # a GROUNDED route that ended is never handed to the direct synthesizer.
    check("fallback_routes goes on to integration only, never back to the direct synthesizer; the profile check "
          "closes the recovery loop; each document check may open a document recovery round",
          {("reevaluate_corrected_critiques", "validate_profiles"), ("validate_profiles", "correct"),
           ("validate_profiles", "fallback_routes"), ("fallback_routes", "integrate"),
           ("validate_document_profiles", "correct"), ("validate_document_profiles", "hitl_draft_fallback"),
           ("hitl_draft_fallback", "finalize")} <= edges
          and ("fallback_routes", "direct_synthesis") not in edges)
    check("each context loop is a stage node and its expansion node, both routing back and forth and onward",
          all({(stage, expand), (expand, stage), (stage, after), (expand, after)} <= edges
              for stage, expand, after in system_module._LOOPS.values()))
    check("every node can stop the run at finalize; finalize ends it",
          all((node, "finalize") in edges for node in nodes - {"finalize", "resolve_semantic_gaps"})
          # A run stopped at grounding goes through the fallback node: R4 may still answer a budget stop.
          and ("resolve_semantic_gaps", "hitl_draft_fallback") in edges and ("finalize", "__end__") in edges)
    turns = 4 * 5
    # no second pass — no route is exchanged for another.
    check(f"recursion limit = node-execution bound + 2 ({graph_step_bound(system.config)} + 2: 25 linear; per loop "
          f"2 per expansion round + 3 for the final attempt; the 4-node recovery loop once per unit of the budget "
          f"(5); at most 5 document recovery rounds, each the recovery loop, fallback_routes and the 6-node "
          f"document stage; no second pass)",
          graph_step_bound(system.config) == 23 + (2 * 2 + 3) + 2 * (2 * 1 + 3) + turns
          + 5 * (4 + turns + 1 + 4) + 3 * (3 + 7) == 235  # the resolver, and 3 completion rounds
          and system.recursion_limit == 237
          and graph_step_bound(FullWorkflowConfig(recovery_max_retries=0)) == 23 + 7 + 10 + 30)

    # -- COMPILED_CORE end to end -----------------------------------------------------------------------------
    run = Run(CORE)
    result = run.go()
    entry = run.entry("C1")
    check("COMPILED_CORE: VALID / COMPILED_FROM_IR -> integrated, COMPLETE, SERIALIZED, final VALID, valid",
          result.valid and (entry["generation_mode"], entry["assurance"], entry["status"])
          == ("COMPILED_CORE", "COMPILED_FROM_IR", "INCLUDED")
          and (run.details["integration_status"], run.details["serialization"]["status"],
               run.details["final_validation"]["status"]) == ("COMPLETE", "SERIALIZED", "VALID"))
    # The root as delivered (this harness has no Document Composer model: uncomposed, its own IRI).
    local = str(public_root(run, "C1")).removeprefix(NS)
    check("the shape is the serialized Turtle (str), with the ontology's own prefix ex:",
          isinstance(result.shape, str) and f"shape:{local} a sh:NodeShape" in result.shape
          and "sh:targetClass ex:Book" in result.shape and "ns1" not in result.shape)
    check("model calls: decomposer 1, Target Selector 1, grounder 1 — and nothing else (the Linker is a fake runner)",
          run.calls() == {"decomposer": 1, SELECTOR_ROLE: 1, "grounder": 1} and not run.unused())
    trace = run.events()
    check("trace: seq 1..n with no gap, the routing of a Core constraint in order",
          [e["seq"] for e in trace] == list(range(1, len(trace) + 1))
          and [e["node"] for e in trace] == ["decompose", "link_ontology", "select_ontology_target",
                                             "initial_context", "ground", "resolve_semantic_gaps", "plan",
                                             "generate_core", "generate_compiled_sparql",
                                             "direct_synthesis", "validate", "criticise", "correct",
                                             "revalidate_corrected", "reevaluate_corrected_critiques",
                                             "validate_profiles", "fallback_routes", "integrate", "serialize",
                                             "validate_document", "validate_document_profiles",
                                             "hitl_draft_fallback"]
          and [e["outcome"] for e in run.events("hitl_draft_fallback")] == ["not_applicable"])
    check("the critic is called for the validation and answers NOT_APPLICABLE itself, without a model",
          [e["outcome"] for e in run.events("criticise")] == ["NOT_APPLICABLE"] and run.calls("critic_cases") == 0)
    details = result.details
    check("details: plain JSON (json.dumps), no Graph, no bytes (the Turtle is the shape, never repeated)",
          json.loads(json.dumps(details)) == details and "turtle_bytes" not in details["serialization"]
          and result.shape not in json.dumps(details))
    check("details carry system, completeness, integration report, coverage, serialization metadata, final "
          "validation, provenance, failures, operational failures and the trace apart",
          {"system", "configuration", "document_complete", "integration_status", "integration_report", "coverage",
           "serialization", "final_validation", "provenance", "failures", "implementation_fallbacks",
           "operational_failures", "system_error", "execution_trace", "derived", "configuration_warnings",
           "recovery", "validation_profiles", "document_profile_validation",
           # The human-in-the-loop result: status, its flags, each constraint's contribution, the drafts.
           "status", "review_required", "artifact_valid", "review_reasons", "contributions", "hitl_drafts",
           "document_sha256", "completion",
           # provenance: per-constraint finalization records, draft decisions, the run's call log.
           "constraint_outcomes", "draft_decisions", "model_call_log",
           # The model attempts the budget refused (no call made).
           "model_call_refusals",
           # the Effective Guidance and how the delivered document was organized.
           "generation_guidance", "document_composition", "phase_records",
           # (authorized, documented): the non-destructive document diagnostics (contradictions).
           "document_diagnostics"} == set(details)
          and set(details["serialization"]) == {"status", "byte_sha256", "graph_digest", "rdflib_version",
                                                "prefix_map", "reason"}
          and details["provenance"]["serialized_byte_sha256"] == details["serialization"]["byte_sha256"]
          and "run_id" not in json.dumps(details["provenance"])
          and details["execution_trace"]["run_id"] == "run-fixed")

    # -- COMPILED_SPARQL ---------------------------------------------------------------------------------------
    run = Run(SPARQL)
    result = run.go()
    check("COMPILED_SPARQL (a < over a two-step path: REQUIRES_SPARQL): integrated, final VALID, valid",
          result.valid and run.entry("C1")["generation_mode"] == "COMPILED_SPARQL"
          and run.entry("C1")["assurance"] == "COMPILED_FROM_IR" and "sh:select" in result.shape
          and run.calls() == {"decomposer": 1, SELECTOR_ROLE: 1, "grounder": 1})

    # -- SYNTHESIZED_FROM_REQUIREMENT --------------------------------------------------------------------------
    run = Run(DIRECT).script("direct_synthesizer", direct(EXISTS_QUERY, "C1")) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1"))
    result = run.go()
    entry = run.entry("C1")
    check("SYNTHESIZED_FROM_REQUIREMENT: grounder DIRECT_SYNTHESIS_REQUIRED -> direct GENERATED -> STRUCTURALLY_VERIFIED -> "
          "critic APPROVED -> emitted",
          result.valid and (entry["generation_mode"], entry["assurance"], entry["critique_status"])
          == ("SYNTHESIZED_FROM_REQUIREMENT", "STRUCTURALLY_VERIFIED", "APPROVED"))
    check("model calls: direct 1, critic 2 (cases + review), corrector 0",
          run.calls() == {"decomposer": 1, SELECTOR_ROLE: 1, "grounder": 1, "direct_synthesizer": 1,
                          "critic_cases": 1, "critic_review": 1})

    def three_routes(run_id="run-fixed"):
        again = Run(CORE, SPARQL, DIRECT, run_id=run_id).script("direct_synthesizer", direct(EXISTS_QUERY, "C3")) \
            .script("critic_cases", cases("C3")).script("critic_review", review("C3"))
        again.go()
        return again

    four = three_routes()
    result = four.result
    check("three routes in one requirement (Core, SPARQL, Direct): COMPLETE, final VALID, valid, one root each",
          result.valid and four.details["integration_status"] == "COMPLETE"
          and [four.entry(c)["generation_mode"] for c in ("C1", "C2", "C3")]
          == ["COMPILED_CORE", "COMPILED_SPARQL", "SYNTHESIZED_FROM_REQUIREMENT"]
          and all(public_root(four, f"C{n}") in node_shapes_of(result) for n in range(1, 4)))

    # -- determinism -------------------------------------------------------------------------------------------
    again = three_routes("run-fixed")
    other = three_routes("run-other")
    check("same request, same scripts, same run_id: the same Turtle, digest, byte hash, report, provenance, "
          "routing (durations aside)",
          again.result.shape == four.result.shape and semantic_view(again.details) == semantic_view(four.details))
    check("another run_id changes the telemetry only: everything semantic is equal",
          other.result.shape == four.result.shape
          and {k: v for k, v in other.details.items() if k != "execution_trace"}
          == {k: v for k, v in four.details.items() if k != "execution_trace"}
          and other.details["execution_trace"]["run_id"] == "run-other")

    # -- the grounder's context loop --------------------------------------------------------------------------
    run = Run(CORE, CORE, grounder=[more_context(["author"])("C1"), CORE["ground"]("C2"), CORE["ground"]("C1")])
    result = run.go()
    initial = next(e for e in run.events("initial_context") if e["constraint_ids"] == ["C1"])
    expansions = run.events("expand_grounding_context")
    check("Grounder RETRIEVE -> expand -> Grounder -> GROUNDED: one round, then emitted",
          result.valid and [(e["constraint_ids"], e["round"], e["outcome"]) for e in expansions]
          == [(["C1"], 1, "expanded")] and run.entry("C1")["status"] == "INCLUDED")
    grounds = [e["constraint_ids"] for e in run.events("ground")]
    check("only the pending constraint is grounded again: grounder calls C1, C2, then C1 (3), C2 never twice",
          run.calls("grounder") == 3 and grounds == [["C1"], ["C2"], ["C1"]] and initial["outcome"] == "READY")
    # Facts keep their ids: the same loop through the compiled graph, reading its final state.
    run = Run(CORE, grounder=[more_context(["author"])("C1"), CORE["ground"]("C1")])
    run.system = FullWorkflow(models=run.models, run_id_factory=lambda: "run-fixed",
                                                  ontology_linker_runner_factory=run.linker_factory)
    effective, prefixes, graph = run.system._prepare(run.request)
    state = run.system._graph.invoke(
        {"request": effective, "run_id": "r", "execution_trace": [], "domain_prefixes": prefixes,
         # The run's ontology resources, part of its initial state (no agent writes them).
         "ontology_graph": graph, "ontology_terms": ontology_entities(graph),
         "constraint_execution_failures": [], "context_rounds": {s: {} for s in system_module.CONTEXT_STAGES},
         "context_request_fingerprints": {s: {} for s in system_module.CONTEXT_STAGES}, "system_error": None,
         **{k: [] for k in system_module._KEYED if k not in ("constraints", "constraint_execution_failures")}},
        {"recursion_limit": run.system.recursion_limit, "configurable": {"agents": run.system._agents(effective)}})
    final_context = state["ontology_contexts"][0]
    expansion = final_context["expansions"][0]
    first_ids = [f["fact_id"] for f in final_context["facts"]][:len(final_context["facts"])
                                                                  - len(expansion["new_fact_ids"])]
    check("the expansion appends: earlier fact ids unchanged and first, new ids after them; one round recorded",
          state["context_rounds"]["GROUNDING"] == {"C1": 1} and expansion["round"] == 1
          and [f["fact_id"] for f in final_context["facts"]] == first_ids + expansion["new_fact_ids"]
          and all(re.fullmatch(r"C1\.F\d+", i) for i in first_ids))

    pending = {**state, "semantic_groundings": [{**state["semantic_groundings"][0], "status": "RETRIEVE_MORE_CONTEXT",
                                                 "retrieval_request": expansion["request"]}],
               "context_request_fingerprints": {s: {} for s in system_module.CONTEXT_STAGES},
               "context_rounds": {s: {} for s in system_module.CONTEXT_STAGES}}
    contexts, facts = pending["ontology_contexts"], [f["fact_id"] for f in pending["ontology_contexts"][0]["facts"]]
    trace, failures = pending["execution_trace"], pending["constraint_execution_failures"]
    update = run.system._expansion_node("GROUNDING")(pending, {})
    check("a node returns new values and mutates nothing it read (contexts, facts, trace, failures)",
          pending["ontology_contexts"] is contexts and [f["fact_id"] for f in contexts[0]["facts"]] == facts
          and update["ontology_contexts"] is not contexts and len(update["ontology_contexts"][0]["facts"]) >= len(facts)
          and pending["execution_trace"] is trace and len(trace) == len(state["execution_trace"])
          and update["execution_trace"] is not trace and pending["constraint_execution_failures"] is failures == [])

    run = Run(CORE, CORE, ontology=CONTEXT_ONTOLOGY, grounder=[more_context(["author"])("C1"), CORE["ground"]("C2"),
                                    more_context(["author"])("C1"), CORE["ground"]("C1")])
    result = run.go()
    final_prompt = run.models["grounder"].calls[3]
    check("H. the same request again after its expansion: no failure, one final attempt instead (the grounder told "
          "its context budget is spent), which grounds C1; the document is complete",
          run.details["operational_failures"] == []
          and [e["outcome"] for e in run.events("expand_grounding_context")] == ["expanded", "final_attempt"]
          and run.calls("grounder") == 4 and "Final attempt" in prompt(final_prompt)
          and "Final attempt" not in prompt(run.models["grounder"].calls[2])
          and result.valid and run.details["integration_status"] == "COMPLETE"
          and public_root(run, "C1") in node_shapes_of(result))

    run = Run(CORE, CORE, ontology=CONTEXT_ONTOLOGY, grounder=[more_context(["author"], 1)("C1"), CORE["ground"]("C2"),
                                    more_context(["author"], 2)("C1"), more_context(["author"], 3)("C1"),
                                    CORE["ground"]("C1")])
    result = run.go()
    check("H. new requests beyond the 2 grounding rounds: the final attempt (no failure) grounds C1 with the "
          "evidence it has; 4 grounder calls for C1, complete and valid",
          run.details["operational_failures"] == []
          and [e["outcome"] for e in run.events("expand_grounding_context")]
          == ["expanded", "expanded", "final_attempt"]
          and run.calls("grounder") == 5 and result.valid and run.details["document_complete"])
    run = Run(CORE, CORE, ontology=CONTEXT_ONTOLOGY, grounder=[more_context(["author"], 1)("C1"), CORE["ground"]("C2"),
                                    more_context(["author"], 2)("C1"), more_context(["author"], 3)("C1"),
                                    more_context(["author"], 1)("C1"), more_context(["author"], 1)("C1")])
    result = run.go()
    check("H. a final attempt that still asks for context (twice, with the agent's retry) is refused: C1 stops "
          "(grounding_output_invalid), so the run is not valid — C2 approved but not emitted automatically; the "
          "review document keeps C2 (READY) and reports C1 FAILED (its draft fallback found no usable proposal)",
          [(f["constraint_id"], f["reason_code"]) for f in run.details["operational_failures"]]
          == [("C1", "grounding_output_invalid")]
          and kept_for_review(result) and statuses(run) == {"C1": "REVIEW_REQUIRED", "C2": "READY"}
          and run.details["integration_status"] == "INCOMPLETE"
          and run.entry("C2")["status"] == "APPROVED_NOT_EMITTED" and run.calls("direct_synthesizer") == 0)
    retired = {"status": "NOT_GROUNDED", "reason_code": "insufficient_evidence", "detail": "still not enough"}
    run = Run(CORE, CORE, ontology=CONTEXT_ONTOLOGY, grounder=[more_context(["author"], 1)("C1"), CORE["ground"]("C2"),
                                    more_context(["author"], 2)("C1"), more_context(["author"], 3)("C1"),
                                    retired, retired])
    result = run.go()
    check("8. a final attempt answering the retired NOT_GROUNDED: no outcome (refused twice), an operational "
          "failure (grounding_output_invalid), never a terminal grounding; the run is invalid",
          [(f["constraint_id"], f["reason_code"]) for f in run.details["operational_failures"]]
          == [("C1", "grounding_output_invalid")]
          and kept_for_review(result) and statuses(run) == {"C1": "REVIEW_REQUIRED", "C2": "READY"}
          and run.calls("direct_synthesizer") == 0
          and run.details["integration_report"]["missing_constraint_ids"] == ["C1"])
    run = Run(DIRECT, CORE, ontology=CONTEXT_ONTOLOGY, grounder=[more_context(["author"], 1)("C1"), CORE["ground"]("C2"),
                                      more_context(["author"], 2)("C1"), more_context(["author"], 3)("C1"),
                                      unresolved("C1")]) \
        .script("direct_synthesizer", direct(EXISTS_QUERY, "C1")) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1"))
    result = run.go()
    final_prompt = run.models["grounder"].calls[-1]
    direct_sent = sent_payload(run.models["direct_synthesizer"].calls[0])
    check("1. context exhausted -> the final attempt -> no specific kind applies: DIRECT_SYNTHESIS_REQUIRED with a "
          "COMPLEX_CONDITION (complex-graph-condition), the decided meaning sent to the direct synthesizer, "
          "critic APPROVED, emitted; no NOT_GROUNDED anywhere",
          [e["outcome"] for e in run.events("expand_grounding_context")] == ["expanded", "expanded", "final_attempt"]
          and "Final attempt" in prompt(final_prompt)
          and direct_sent["decided_meaning"]["semantic_constraint"]["expression"]["kind"] == "COMPLEX_CONDITION"
          and set(direct_sent["decided_meaning"]["semantic_constraint"]["expression"]["mentioned_properties"])
          == {EX + "author", EX + "age"}
          and result.valid and run.entry("C1")["generation_mode"] == "SYNTHESIZED_FROM_REQUIREMENT"
          and run.entry("C1")["critique_status"] == "APPROVED" and "NOT_GROUNDED" not in json.dumps(run.details)
          and not run.unused())

    run = Run(DIRECT).script("direct_synthesizer", retrieval("C1", ["author"]), direct(EXISTS_QUERY, "C1")) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1"))
    result = run.go()
    check("DirectSynthesizer RETRIEVE -> expand (DIRECT_SYNTHESIS) -> GENERATED -> critic APPROVED -> emitted",
          result.valid and run.calls("direct_synthesizer") == 2 and run.calls("grounder") == 1
          and [e["stage"] for e in run.events("expand_direct_context")] == ["DIRECT_SYNTHESIS"])
    run = Run(DIRECT).script("direct_synthesizer", direct(EXISTS_QUERY, "C1")) \
        .script("critic_cases", retrieval("C1", ["author"]), cases("C1")).script("critic_review", review("C1"))
    result = run.go()
    check("Critic RETRIEVE -> expand (CRITIC) -> Critic again (both phases anew) -> APPROVED -> emitted",
          result.valid and run.calls("critic_cases") == 2 and run.calls("critic_review") == 1
          and run.entry("C1")["critique_status"] == "APPROVED")
    run = Run(DIRECT, CORE).script("direct_synthesizer", direct(EXISTS_QUERY, "C1")) \
        .script("critic_cases", retrieval("C1", ["author"]), retrieval("C1", ["age"], ("PATH_CONTEXT",)),
                cases("C1")).script("critic_review", review("C1"))
    result = run.go()
    check("H. C1's critic spends its round: a final attempt (both phases told so) reviews with the evidence it "
          "has, APPROVED; complete, both constraints emitted",
          result.valid and run.details["integration_status"] == "COMPLETE"
          and {public_root(run, "C1"), public_root(run, "C2")} <= node_shapes_of(result)
          and run.details["operational_failures"] == []
          and sent_payload(run.models["critic_cases"].calls[2])["final_attempt"]["no_more_context"]
          and sent_payload(run.models["critic_review"].calls[0])["final_attempt"]["no_more_context"])
    run = Run(DIRECT, CORE).script("direct_synthesizer", direct(EXISTS_QUERY, "C1")) \
        .script("critic_cases", retrieval("C1", ["author"]), retrieval("C1", ["author"]),
                retrieval("C1", ["author"]), retrieval("C1", ["author"])).script("hitl_draft_fallback", ADULT_DRAFT)
    result = run.go()
    check("H. the critic repeating its request: a final attempt, in which asking again is refused (twice): the "
          "critique is REJECTED (CRITIC_OUTPUT_INVALID), C1 has no approved artifact and the run is invalid",
          run.details["operational_failures"] == [] and run.entry("C1")["failure_category"] == "CRITIC_OUTPUT_INVALID"
          and kept_for_review(result) and statuses(run) == {"C1": "REVIEW_REQUIRED", "C2": "READY"}
          and run.entry("C2")["status"] == "APPROVED_NOT_EMITTED" and run.calls("critic_cases") == 4)

    # -- corrections -------------------------------------------------------------------------------------------
    run = Run(DIRECT).script("direct_synthesizer", direct(UNIVERSAL_QUERY, "C1")) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1")) \
        .script("corrector", correction(EXISTS_QUERY, AGE_IRIS))
    result = run.go()
    entry = run.entry("C1")
    check("Corrector FROM_REQUIREMENT: IMPLEMENTATION_DEFECT -> corrected -> revalidated -> frozen critique "
          "re-decided APPROVED -> emitted",
          result.valid and entry["corrected"] and entry["critique_status"] == "APPROVED"
          and [e["outcome"] for e in run.events("reevaluate_corrected_critiques")] == ["APPROVED"])
    check("... the document holds the corrected query, the lineage both hashes (current Direct lineage)",
          "FILTER NOT EXISTS" in result.shape and "FILTER(!(isNumeric(?g)" not in result.shape
          and entry["lineage"]["original_query_sha256"] != entry["lineage"]["corrected_query_sha256"])
    check("model calls: critic 2 (cases 1 + review 1, before the correction), corrector 1, post-correction critic 0",
          (run.calls("critic_cases"), run.calls("critic_review"), run.calls("corrector")) == (1, 1, 1)
          and not run.unused())
    run = Run(DIRECT, config=BUDGET_ONE).script("direct_synthesizer", direct(UNIVERSAL_QUERY, "C1")) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1")) \
        .script("corrector", correction(STILL_WRONG, AGE_IRIS))
    result = run.go()
    check("a correction that still fails its frozen cases, with a recovery budget of one: correction_exhausted, no "
          "second correction; the one attempt recorded",
          not result.valid and run.entry("C1")["reason_code"] == "correction_exhausted"
          and run.calls("corrector") == 1 and run.calls("critic_cases") == 1
          and [(a["index"], a["mechanism"], a["outcome"]) for a in run.details["recovery"]["attempts"]]
          == [(1, "CORRECT_FROM_REQUIREMENT", "CORRECTED")])
    run = Run(DIRECT).script("direct_synthesizer", direct(UNIVERSAL_QUERY, "C1")) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1")) \
        .script("corrector", correction(STILL_WRONG, AGE_IRIS), correction(EXISTS_QUERY, AGE_IRIS))
    result = run.go()
    payloads = [sent_payload(call) for call in run.models["corrector"].calls]
    steps = [e for e in run.events("correct") if e["constraint_ids"] == ["C1"]]
    check("the default budget (5): the still-wrong correction is corrected again — the second correction repairs the "
          "first one's query — the frozen critique re-decided, APPROVED; two corrections in the lineage, two "
          "attempts spent",
          result.valid and run.entry("C1")["critique_status"] == "APPROVED"
          and run.entry("C1")["lineage"]["correction_count"] == 2
          and [p["current_query"] for p in payloads] == [UNIVERSAL_QUERY, STILL_WRONG]
          and [e["outcome"] for e in run.events("reevaluate_corrected_critiques")] == ["REJECTED", "APPROVED"]
          and [a["outcome"] for a in run.details["recovery"]["attempts"]] == ["CORRECTED", "CORRECTED"]
          and len(steps) == 2 and run.details["recovery"]["max_retries"] == 5 and not run.unused())
    # B. A COMPLEX_CONDITION the critic finds implemented with another meaning (a universal for the decided
    # existential): one correction of the query and its interpretation, then the critic again, against the same
    # decided meaning.
    forall = {**INTERPRETATION, "quantification": [{"role": "author_age", "kind": "FORALL", "n": None,
                                                    "detail": None}],
              "semantic_summary": "A Book conforms when every author is older than 18."}
    mismatch = review("C1", QUANTIFICATION=axis("QUANTIFICATION", "MISMATCH", detail="every author, not one"))
    CORRECTOR_PAYLOADS.clear()
    run = Run(DIRECT, CORE).script("direct_synthesizer", {**direct(UNIVERSAL_QUERY, "C1"), "interpretation": forall}) \
        .script("critic_cases", cases("C1")).script("critic_review", mismatch, review("C1")) \
        .script("corrector", correction(EXISTS_QUERY, AGE_IRIS, INTERPRETATION))
    result = run.go()
    sent = CORRECTOR_PAYLOADS[-1]
    review_again = sent_payload(run.models["critic_review"].calls[1])
    check("B. / 4. / 6. Critic SEMANTIC_MISMATCH -> Corrector (decided meaning, mismatched axes, frozen cases; query "
          "and interpretation repaired) -> revalidated -> the critic re-reviews against THE SAME decided meaning -> "
          "APPROVED -> emitted, complete and valid",
          result.valid and run.details["document_complete"] and run.entry("C1")["corrected"]
          and run.entry("C1")["critique_status"] == "APPROVED"
          and sent["correction_kind"] == "SEMANTIC_MISMATCH" and sent["mismatched_axes"] == ["QUANTIFICATION"]
          and sent["decided_meaning"]["semantic_constraint"]["expression"]["kind"] == "COMPLEX_CONDITION"
          and review_again["decided_meaning"] == sent_payload(run.models["critic_review"].calls[0])["decided_meaning"]
          and review_again["interpretation_claim"]["interpretation"] == INTERPRETATION
          and (run.calls("critic_cases"), run.calls("critic_review"), run.calls("corrector")) == (1, 2, 1)
          and [e["outcome"] for e in run.events("revalidate_corrected")] == ["VALID"]
          and [e["outcome"] for e in run.events("reevaluate_corrected_critiques")] == ["APPROVED"]
          and not run.unused())
    run = Run(DIRECT, CORE, config=BUDGET_ONE) \
        .script("direct_synthesizer", {**direct(UNIVERSAL_QUERY, "C1"), "interpretation": forall}) \
        .script("critic_cases", cases("C1")).script("critic_review", mismatch, mismatch) \
        .script("corrector", correction(EXISTS_QUERY, AGE_IRIS, INTERPRETATION)).script("hitl_draft_fallback", ADULT_DRAFT)
    result = run.go()
    check("B. / 5. the corrected COMPLEX_CONDITION is structurally sound but the critic still finds a mismatch: "
          "not approved, no second correction (a recovery budget of one); C1 not accepted, the run not valid (C2 "
          "approved, not emitted automatically); both kept for review, C1's corrected artifact REVIEW_REQUIRED",
          kept_for_review(result) and statuses(run) == {"C1": "REVIEW_REQUIRED", "C2": "READY"}
          and run.details["integration_status"] == "INCOMPLETE"
          and run.entry("C1")["failure_category"] == "SEMANTIC_MISMATCH" and run.entry("C1")["corrected"]
          and run.entry("C1")["validation_status"] == "VALID"
          and run.calls("corrector") == 1 and run.calls("critic_review") == 2
          and run.entry("C2")["status"] == "APPROVED_NOT_EMITTED" and not run.unused())

    # C. A COMPLEX_CONDITION artifact the validator rejects for the decided meaning's terms (ex:age left out):
    # repaired once, revalidated in full, then critiqued — for the first time — against the same decided meaning.
    author_only = f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{EX}author> ?a . }} }}"
    author_only_meaning = {**INTERPRETATION, "semantic_summary": "A Book conforms when it has an author.",
                           "path_bindings": [binding("author", "author")],
                           "quantification": [{"role": "author", "kind": "EXISTS", "n": None, "detail": None}],
                           "existence_conditions": [{"role": "author", "requirement": "MUST_EXIST",
                                                     "detail": None}]}
    terms_direct = {**direct(author_only, "C1"), "interpretation": author_only_meaning, "used_iris": [EX + "author"]}
    CORRECTOR_PAYLOADS.clear()
    run = Run(DIRECT, CORE).script("direct_synthesizer", terms_direct) \
        .script("corrector", correction(EXISTS_QUERY, AGE_IRIS, INTERPRETATION)) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1"))
    result = run.go()
    sent = CORRECTOR_PAYLOADS[-1]
    check("C. COMPLEX_CONDITION + decided_terms_covered: Direct -> Validator INVALID -> Corrector (DECIDED_TERMS: "
          "expected, missing, foreign terms) -> Validator VALID -> Critic, both phases, against the same decided "
          "meaning -> APPROVED -> emitted, complete and valid",
          result.valid and run.details["document_complete"] and run.entry("C1")["corrected"]
          and run.entry("C1")["critique_status"] == "APPROVED"
          and sent["correction_kind"] == "DECIDED_TERMS" and sent["decided_terms"]["missing"] == [EX + "age"]
          and [e["outcome"] for e in run.events("validate")] == ["INVALID", "VALID"]
          and [e["outcome"] for e in run.events("revalidate_corrected")] == ["VALID"]
          and [e["outcome"] for e in run.events("reevaluate_corrected_critiques")] == ["APPROVED"]
          and (run.calls("corrector"), run.calls("critic_cases"), run.calls("critic_review")) == (1, 1, 1)
          and not run.unused())
    run = Run(DIRECT, CORE, config=BUDGET_ONE).script("direct_synthesizer", terms_direct) \
        .script("corrector", correction(EXISTS_QUERY, AGE_IRIS, INTERPRETATION)) \
        .script("critic_cases", cases("C1")) \
        .script("critic_review", review("C1", QUANTIFICATION=axis("QUANTIFICATION", "MISMATCH",
                                                                  detail="not the decided quantification"))) \
        .script("hitl_draft_fallback", ADULT_DRAFT)
    result = run.go()
    check("C. ... the critic finds the repaired artifact differs from the decided meaning: not approved, no second "
          "correction (a recovery budget of one); C1 not accepted, the run not valid, its artifact withheld (a marked "
          "HITL draft for review instead)",
          kept_for_review(result) and statuses(run) == {"C1": "REVIEW_REQUIRED", "C2": "READY"}
          and run.details["integration_status"] == "INCOMPLETE"
          and run.entry("C1")["failure_category"] == "SEMANTIC_MISMATCH" and run.calls("corrector") == 1
          and run.entry("C2")["status"] == "APPROVED_NOT_EMITTED" and not run.unused())
    unfixed = correction(author_only.replace("?a .", f"?a . ?a <{EX}author> ?b ."), [EX + "author"],
                         author_only_meaning)
    run = Run(DIRECT, config=BUDGET_ONE).script("direct_synthesizer", terms_direct).script("corrector", unfixed,
                                                                                           unfixed) \
        .script("hitl_draft_fallback", ADULT_DRAFT)
    result = run.go()
    check("C. ... a correction that keeps the term missing is refused by the same term checks: no corrected "
          "artifact, no critique, no second correction (a recovery budget of one); not valid, the unapproved "
          "artifact withheld (a marked HITL draft for review instead)",
          kept_for_review(result) and statuses(run) == {"C1": "REVIEW_REQUIRED"}
          and run.entry("C1")["validation_status"] == "INVALID"
          and run.calls("corrector") == 2 and not any(role.startswith("critic") for role in run.calls())
          and not run.unused())

    # -- failure isolation ---------------------------------------------------------------------------------------
    run = Run(CORE, CORE, grounder=[CORE["ground"]("C1"), CORE["ground"]("C2")]).script(SELECTOR_ROLE, ConnectionError("endpoint down"))
    result = run.go()
    # a failed selection goes to the Selector's table; the run goes on, recorded.
    check("G. C1's Target Selector model fails: the error kept, the Selector's best-effort target, C1 goes on recorded; "
          "C2 approved; the run is not valid: everything kept for review",
          run.details["operational_failures"] == []
          and kept_for_review(result) and statuses(run) == {"C1": "REVIEW_REQUIRED", "C2": "READY"}
          and run.calls("hitl_draft_fallback") == 0 and run.entry("C2")["status"] == "INCLUDED")
    check("one call for the failed constraint: no retry by the graph (2 selector calls in all, 2 grounder calls)",
          run.calls(SELECTOR_ROLE) == 2 and run.calls("grounder") == 2)
    run = Run(CORE, CORE, grounder=[CORE["ground"]("C1"), TimeoutError("slow")])
    result = run.go()
    check("G. C2's grounder backend fails: C2 stopped (grounding_backend_failure), one grounder call for it, no "
          "fallback; C1 approved, but not emitted automatically: kept for review, C2 FAILED",
          [f["reason_code"] for f in run.details["operational_failures"]] == ["grounding_backend_failure"]
          and run.calls("grounder") == 2 and kept_for_review(result)
          and statuses(run) == {"C1": "READY", "C2": "REVIEW_REQUIRED"}
          and run.entry("C1")["status"] == "APPROVED_NOT_EMITTED" and run.details["implementation_fallbacks"] == [])
    run = Run(CORE, grounder=[{"status": "GROUNDED"}, {"status": "GROUNDED"}])
    run.go()
    check("an unusable grounder reply after the agent's own retry: grounding_output_invalid (2 calls, no more)",
          [f["reason_code"] for f in run.details["operational_failures"]] == ["grounding_output_invalid"]
          and run.calls("grounder") == 2)

    original = ConstraintValidatorAgent.__call__
    ConstraintValidatorAgent.__call__ = lambda self, state: {
        "constraint_validations": [], "constraint_validation_error": {
            "type": "inconsistent_state", "message": "seam", "constraint_id": state["constraints"][0]["constraint_id"]}}
    try:
        run = Run(CORE, CORE)
        result = run.go()
    finally:
        ConstraintValidatorAgent.__call__ = original
    # A run error before validation: no artifact was ever validated, so none satisfies its route's approval and none is
    # a contribution (test_unapproved_artifact_admission); the error is on show.
    check("an inconsistent_state from an agent is a run-level system_error: never valid, no integration; the never "
          "validated artifacts are no contribution (FAILED), the error its reason",
          not result.valid and result.status == "FAILED" and any(r["code"] == "inconsistent_state" for r in result.review_reasons)
          and run.details["system_error"]["type"] == "inconsistent_state"
          and run.details["system_error"]["node"] == "validate" and run.details["integration_report"] is None
          and run.details["operational_failures"] == [] and run.events()[-1]["outcome"] == "system_error")
    run = Run(CORE)
    run.models["decomposer"].replies[0] = ConnectionError("endpoint down")
    result = run.go()
    check("Decomposer backend failure: empty shape, valid False, system_error; nothing after it runs",
          (result.shape, result.valid) == ("", False) and run.details["system_error"]["node"] == "decompose"
          and run.details["system_error"]["type"] == "backend" and run.calls() == {"decomposer": 1}
          and run.details["integration_status"] is None)
    run = Run(CORE, options={"generation": {"shape_namespace": NS, "prefixes": "@prefix broken"}})
    result = run.go()
    check("an invalid configuration (generation.prefixes not Turtle) fails before the graph: no model call",
          not result.valid and run.details["system_error"]["type"] == "invalid_configuration" and not run.calls())

    # -- complete-only -------------------------------------------------------------------------------------------
    run = Run(CORE, DIRECT, SPARQL).script("direct_synthesizer", direct(EXISTS_QUERY, "C2")) \
        .script("critic_cases", cases("C2")) \
        .script("critic_review", review("C2", QUANTIFICATION=axis("QUANTIFICATION", "MISMATCH", detail="every author"))) \
        .script("hitl_draft_fallback", {**ADULT_DRAFT, "constraint_id": "C2"})
    result = run.go()
    report = run.details["integration_report"]
    check("complete-only acceptance: C1, C3 approved, C2 rejected -> INCOMPLETE integration, Serializer and final "
          "validation NOT_APPLICABLE, valid False — never C1 + C3 as a valid document; the review document holds "
          "C1, C3 (READY) and C2's usable artifact (REVIEW_REQUIRED): complete for review",
          kept_for_review(result) and statuses(run) == {"C1": "READY", "C2": "REVIEW_REQUIRED", "C3": "READY"}
          and (run.details["integration_status"], run.details["document_complete"],
               run.details["serialization"]["status"], run.details["final_validation"]["status"])
          == ("INCOMPLETE", True, "NOT_APPLICABLE", "NOT_APPLICABLE")
          and run.details["system_error"] is None and not run.details["provenance"]["can_emit"])
    check("... the report keeps the diagnosis: expected C1..C3, approved C1 and C3 (not emitted), missing C2; "
          "failures list C2 only",
          (report["expected_constraint_ids"], report["approved_constraint_ids"], report["missing_constraint_ids"],
           report["approved_but_not_emitted_ids"]) == (["C1", "C2", "C3"], ["C1", "C3"], ["C2"], ["C1", "C3"])
          and [f["constraint_id"] for f in run.details["failures"]] == ["C2"] and report["integrated_constraints"] == 0)

    original_serialize = serializer_agent_module.serialize_document

    def tampered(*args, **kwargs):
        result_ = original_serialize(*args, **kwargs)
        data = result_["turtle_bytes"].replace(b"sh:minCount 1", b"sh:minCount 2")
        import hashlib
        return {**result_, "turtle_bytes": data, "byte_sha256": hashlib.sha256(data).hexdigest()}

    serializer_agent_module.serialize_document = tampered
    try:
        run = Run(CORE)
        result = run.go()
    finally:
        serializer_agent_module.serialize_document = original_serialize
    check("final INVALID (tampered bytes): valid False, not a system error; report, serialization metadata and the "
          "final issues preserved; the review document is composed again from the approved artifact (never the "
          "tampered bytes), REVIEW_REQUIRED for the document-level FINAL_VALIDATION reason",
          kept_for_review(result) and statuses(run) == {"C1": "READY"}
          and [r["stage"] for r in result.review_reasons] == ["FINAL_VALIDATION"]
          and run.details["system_error"] is None
          and run.details["final_validation"]["status"] == "INVALID"
          and {i["code"] for i in run.details["final_validation"]["issues"]}
          >= {"serialization_roundtrip_failed", "graph_digest_mismatch"}
          and run.details["integration_report"]["integrated_constraints"] == 1
          and run.details["serialization"]["byte_sha256"] and not run.details["provenance"]["can_emit"])
    run = Run(LITERAL)
    result = run.go()
    # HITL_DRAFT_FALLBACK R4 domain (tests/integration/workflows/test_fallback_admission.py B): "exactly 01" is outside it: R4 abstains.
    # the GROUNDED meaning never goes to the direct synthesizer nor to a HITL draft — the Core
    # route's failure is final.
    check('F. "01"^^xsd:integer is never emitted altered: the Core artifact fails its Turtle round trip and compiled '
          "artifacts are not corrected, so the Core route ends there (validation_failed, its own diagnosis — no "
          "direct synthesis of the GROUNDED meaning, no implementation fallback, no HITL draft); valid False",
          result.status == "FAILED" and not result.valid and '"01"' not in (result.shape or "")
          and not run.state.get("hitl_drafts") and run.calls(system_module.HITL_DRAFT_ROLE) == 0
          and run.details["implementation_fallbacks"] == [] and not run.state.get("recovery_attempts")
          and (run.entry("C1")["status"], run.entry("C1")["reason_code"], run.entry("C1")["generation_mode"])
          == ("NOT_APPROVED", "validation_failed", "COMPILED_CORE")
          and run.details["integration_status"] == "INCOMPLETE" and run.calls("direct_synthesizer") == 0)

    # -- domain prefixes -----------------------------------------------------------------------------------------
    run = Run(CORE, options={"generation": {"shape_namespace": NS,
                                            "prefixes": "@prefix lib: <http://example.org/lib#> ."}})
    result = run.go()
    check("generation.prefixes (the existing request option) wins over the ontology's prefix: lib:Book, no ex:",
          result.valid and "sh:targetClass lib:Book" in result.shape and "@prefix ex:" not in result.shape
          and run.details["serialization"]["prefix_map"]["lib"] == EX)
    plain = Graph().parse(data=ONTOLOGY, format="turtle").serialize(format="nt")  # no prefix declared at all
    run = Run(CORE, ontology=plain)
    result = run.go()
    check("an ontology that declares no domain prefix: domain IRIs written in full, no invented ns1, still valid",
          result.valid and f"sh:targetClass <{EX}Book>" in result.shape and "ns1" not in result.shape
          and "ex" not in run.details["serialization"]["prefix_map"])
    run = Run(CORE, options={})
    result = run.go()
    check("no shape namespace given: the neutral default, never derived from ontology",
          result.valid and run.details["serialization"]["prefix_map"].get("shape") == FALLBACK_NS)

    # -- recursion bound: every loop to its final attempt (no second pass) -------------------------------
    with forced_synthesis("C2"):
        run = Run(CORE, SYNTH, DIRECT, ontology=CONTEXT_ONTOLOGY, grounder=[
            more_context(["author"], 1)("C1"), SYNTH["ground"]("C2"), unresolved("C3"),
            more_context(["author"], 2)("C1"), more_context(["author"], 3)("C1"), CORE["ground"]("C1")]) \
            .script("direct_synthesizer", retrieval("C3", ["author"]), retrieval("C3", ["age"]),
                    direct(EXISTS_QUERY, "C3")) \
            .script("critic_cases", retrieval("C3", ["author"]), retrieval("C3", ["age"], ("PATH_CONTEXT",)),
                    cases("C3")).script("critic_review", review("C3"))
        result = run.go()
    finals = [(e["node"], e["constraint_ids"]) for e in run.events() if e["outcome"] == "final_attempt"]
    check("every current context loop reaches its final attempt (grounding, direct and critic); no context "
          "failure; every script consumed",
          finals == [("expand_grounding_context", ["C1"]),
                     ("expand_direct_context", ["C3"]), ("expand_critic_context", ["C3"])]
          and [(f["constraint_id"], f["stage"], f["error_type"]) for f in run.details["operational_failures"]]
          == [("C2", "PLANNING", "structured_lowering_unavailable")] and not run.unused())
    check("F.... C2's route spent (synthesis FAILED; a GROUNDED meaning has no direct fallback): the run "
          "is not valid, C1 and C3 approved and not emitted automatically; kept for review, C2 FAILED (no artifact, "
          "its draft unusable)",
          kept_for_review(result, complete=False)  # R4 abstains on C2's path comparison (its bounded domain)
          and statuses(run) == {"C1": "READY", "C2": "FAILED", "C3": "READY"}
          and run.details["implementation_fallbacks"] == [] and run.calls("direct_synthesizer") == 3
          and (run.entry("C2")["status"], run.entry("C2")["reason_code"])
          == ("FAILED", "planning_structured_lowering_unavailable")
          and [run.entry(c)["status"] for c in ("C1", "C3")] == ["APPROVED_NOT_EMITTED"] * 2)
    visits = node_visits(run)
    check(f"... {visits} node executions, within the computed bound {graph_step_bound(run.system.config)}, under "
          f"the recursion limit {run.system.recursion_limit}: loops stop by rounds and final attempts, not by LangGraph",
          visits <= graph_step_bound(run.system.config) < run.system.recursion_limit
          and run.details["system_error"] is None)

    # -- routers: pure functions of the state ----------------------------------------------------------------------
    route = _loop_router("GROUNDING", "expand_grounding_context", "plan")
    base = {"constraints": [{"constraint_id": "C1"}], "constraint_execution_failures": []}
    grounding = {"constraint_id": "C1", "status": "RETRIEVE_MORE_CONTEXT"}
    states = {"terminal": {**base, "semantic_groundings": [{"constraint_id": "C1", "status": "GROUNDED"}]},
              "active": {**base, "semantic_groundings": [grounding]},
              "exhausted": {**base, "semantic_groundings": [grounding], "constraint_execution_failures": [
                  {"constraint_id": "C1", "kind": "CONTEXT_ROUNDS_EXHAUSTED"}]},
              "repeated": {**base, "semantic_groundings": [grounding], "constraint_execution_failures": [
                  {"constraint_id": "C1", "kind": "CONTEXT_REQUEST_REPEATED"}]},
              "system error": {**base, "semantic_groundings": [grounding], "system_error": {"type": "x"}}}
    frozen = copy.deepcopy(states)
    check("router: terminal -> on; active retrieval -> expand; exhausted / repeated -> on; system error -> finalize; "
          "and it reads the state only",
          {name: route(s) for name, s in states.items()}
          == {"terminal": "plan", "active": "expand_grounding_context", "exhausted": "plan", "repeated": "plan",
              "system error": "finalize"} and states == frozen)
    state = {"constraints": [{"constraint_id": c} for c in ("C1", "C2", "C3")],
             "constraint_plans": [{"constraint_id": "C3", "status": "PLANNED"}, {"constraint_id": "C1", "status": "x"}]}
    before = copy.deepcopy(state)
    merged = system_module._merged(state["constraint_plans"], ["C2"], [{"constraint_id": "C2", "status": "NEW"}],
                                   ["C1", "C2", "C3"])
    check("merging orders by state.constraints and builds a new list (inputs untouched)",
          [p["constraint_id"] for p in merged] == ["C1", "C2", "C3"] and state == before
          and merged is not state["constraint_plans"])

    # -- error classification and boundaries ------------------------------------------------------------------------
    linking = {"ontology_linker", "ontology_target_selector"}
    # a Planner or generator error about one constraint's meaning is local too (route to direct, then R3/R4).
    implementers = {"constraint_planner", "core_generator", "sparql_generator"}
    check("constraint-local errors: model failures (backend, unusable replies), the Linker's and the Target Selector's "
          "runner failures and off-contract results, and the implementers' own capability errors; never a broken invariant",
          set(CONSTRAINT_LOCAL_ERRORS) == {"semantic_grounder",  "direct_sparql_synthesizer",
                                          "constraint_critic", "corrector", *linking, *implementers}
          and all(not {"missing_input", "inconsistent_state", "inconsistent_input"} & types
                  for types in CONSTRAINT_LOCAL_ERRORS.values())
          and all("backend" in types for agent, types in CONSTRAINT_LOCAL_ERRORS.items()
                  if agent not in linking | implementers)
          and all(CONSTRAINT_LOCAL_ERRORS[agent] == {"runner_failure", "inconsistent_result", "budget_exhausted"}
                  for agent in linking))
    package = os.path.join(SRC, "text2shacl")
    langgraph_users, writers = [], []
    for relative in WORKFLOW_COMPONENT_PATHS:
        path = os.path.join(package, relative)
        tree = ast.parse(open(path).read())
        imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module} | {
            a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        if any(m.split(".")[0] == "langgraph" for m in imported):
            langgraph_users.append(relative)
        calls = {getattr(c.func, "id", getattr(c.func, "attr", None)) for c in ast.walk(tree)
                 if isinstance(c, ast.Call)}
        if relative in ("workflows/full/workflow.py", "workflows/full/system_state.py") and calls & {"open", "write_text", "write_bytes"}:
            writers.append(relative)
    check(f"LangGraph only in workflows/full/workflow.py ({langgraph_users}); no agent or neutral module imports it",
          langgraph_users == ["workflows/full/workflow.py"])
    check("workflow.py and system_state.py write no file (no open, write_text, write_bytes)", not writers)
    supplementary_value_invariants()
    supplementary_value_routes()
    shape_namespace_policy()
    configured_targets()
    target_kinds()
    recovery_scenarios()
    completeness_invariants()

    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
