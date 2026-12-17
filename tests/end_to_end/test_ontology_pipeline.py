"""The ontology-grounded pipeline end to end: decompose -> link_ontology -> select_ontology_target ->
initial_context -> ground -> plan -> ... with scripted models, a fake linking runner and the real Target Selector.

Protected here:

* the topology and its records: the Ontology Linker's linking result, the Target Selector's selection, Initial
  Context's typed provenance (``retrieval_anchors``, ``anchor_sources``; never a pseudo-mention), the grounding
  input the ground phase persists and the Semantic Grounder's meaning (its focus the selection's, never inferred);
* the authority every post-grounding consumer reads (``constraint_authority``): the selection's target, the linked
  and configured terms; a context entity or fact authorizes nothing, a supplementary IRI stays a value;
* configured targets and properties (``ConfiguredTerm``, never a mention);
* the failure semantics: the Linker (LINKING), the Target Selector (TARGET_SELECTION), no target (GROUNDING
  ``grounding_no_target``, no model call), an unauthorized term (GROUNDING ``grounding_unauthorized_term``), the
  grounder's backend (GROUNDING) — no fallback; where a synthesis that answered FAILED records its cause;
* RETRIEVE_MORE_CONTEXT, the final attempt, re-execution and stale state, the coherence of the grounding input and
  the context with the current linking and selection, recovery of a run state, the graph and its description, and
  the FULL trace.

    python tests/end_to_end/test_ontology_pipeline.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import copy
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

import tests.support.workflow as scenarios  # noqa: E402
from tests.support.workflow import Linker, builds  # noqa: E402
from tests.support.target_selection import Model, linking, none, pick, term  # noqa: E402

from text2shacl.workflows.base import GenerationRequest, RequestedTarget, SupplementaryValue  # noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.generation.validation.validator import ConstraintValidatorAgent  # noqa: E402
from text2shacl.generation.validation.authority import (  # noqa: E402
    grounding_authority,
)
from text2shacl.understanding.target_selection.factory import (  # noqa: E402
    TARGET_SELECTOR_ROLE as SELECTOR_ROLE,
)
from text2shacl.runtime.tracing import TraceConfig  # noqa: E402
from text2shacl.understanding.target_selection.selector import select_target  # noqa: E402

CHECKS = []
EX, XSD = scenarios.EX, scenarios.XSD
System = system_module.FullWorkflow
CLASS, OBJECT, DATATYPE = scenarios.CLASS, scenarios.OBJECT, scenarios.DATATYPE
BOOK, AUTHOR, AGE, PAGES, PERSON, B1 = (EX + n for n in ("Book", "author", "age", "pages", "Person", "b1"))
ACTIVE = "http://vocab.example.org/status/active"
NODE_ONTOLOGY = scenarios.ONTOLOGY + 'ex:b1 a ex:Book ; rdfs:label "b1" .\n'

TMP = tempfile.mkdtemp(prefix="text2shacl-pipeline-")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


# -- the kit: the system suite's Run, the real Target Selector or a fake one, the grounder's replies -------------

class Selector:
    """A target selection runner: the real ``select_target``, its model answering ``reply`` (a ref or a reply
    dict); raises ``failing[cid]``. Records its inputs."""

    def __init__(self, reply="T1", failing=None):
        self.reply, self.failing, self.inputs = reply, dict(failing or {}), []

    def __call__(self, selection_input):
        self.inputs.append(selection_input)
        if selection_input.constraint_id in self.failing:
            raise self.failing[selection_input.constraint_id]
        return select_target(selection_input.linking_result, scope_text=selection_input.scope_text,
                             model=Model(pick(self.reply) if isinstance(self.reply, str) else self.reply))


def cardinality(ref="A2", minimum=1):
    return {"status": "GROUNDED", "expression": {"kind": "CARDINALITY", "path": [{"property": ref, "inverse": False}],
                                                 "min_count": minimum}}


def complex_condition(properties=("A2", "A3")):
    """DIRECT_SYNTHESIS_REQUIRED over Book (A1), author (A2), age (A3) — or the given refs: more than one author over 18
    (a qualified count; "at least one author whose ..." is GROUNDED)."""
    return {"status": "DIRECT_SYNTHESIS_REQUIRED", "reason_code": "unsupported_semantics",
            "detail": "an existential over qualified values is not representable",
            # The unrepresentable feature, and the constraint's own words stating it.
            "unrepresentable": {"feature": "QUALIFIED_VALUE_COUNT",
                                "phrase": "more than one author whose age is over 18"},
            "expression": {"kind": "COMPLEX_CONDITION",
                           "condition": "More than one author of the book has an age over 18; authors aged 18 or less "
                                        "are allowed.",
                           "mentioned_properties": list(properties), "values": [{"text": "18", "datatype": "INTEGER"}]}}


def retrieve(*refs, question="DOMAIN_RANGE"):
    """A structured question about authorized terms (code derives its needs, profiles and hops)."""
    return {"status": "RETRIEVE_MORE_CONTEXT", "question": question, "term_refs": list(refs),
            "detail": "more evidence"}


def go(*kits, grounder=None, links=None, linker=None, selector=None, config=None, options=None, target=None,
       values=(), trace_config=None, script=(), ontology=scenarios.ONTOLOGY):
    """A scripted run of ``kits``: the Linker a fake runner over the kits' links (or ``linker``); the Target
    Selector the production one (its model answering T1 unless scripted), or ``selector`` (a runner).
    ``grounder``: the grounder's replies. ``script``: more (role, reply) pairs."""
    run = scenarios.Run(*kits, grounder=grounder, config=config, options=options, ontology=ontology, links=links)
    if target is not None or values:
        run.request = GenerationRequest(constraint=run.text, ontology=ontology, constraint_number="R1",
                                        options=options or {"generation": {"shape_namespace": scenarios.NS}},
                                        target=target, supplementary_values=tuple(values))
    for role, reply in script:
        run.script(role, reply)
    if linker is not None:
        run.linker = linker
    run.system = System(run.config, models=run.models, run_id_factory=lambda: run.run_id, trace_config=trace_config,
                        ontology_linker_runner_factory=builds(run.linker),
                        ontology_target_selector_runner_factory=builds(selector) if selector is not None else None)
    run.result, run.state = run.system.generate_with_state(run.request)
    return run


def grounder_payload(run, call=0):
    return scenarios.grounder_input(run.models["grounder"].calls[call])


def ref_of(payload, iri):
    for item in [*payload["authorized_terms"], *payload["evidence"]["entities"]]:
        if item.get("uri", item.get("iri")) == iri:
            return item["ref"]
    raise KeyError(iri)


def by_id(run, key):
    """``key``'s records by constraint, of a run's final state (or of a state)."""
    state = run.state if hasattr(run, "state") else run
    return {item["constraint_id"]: item for item in state.get(key) or []}


def failures(run):
    return [(f["constraint_id"], f["stage"], f["reason_code"]) for f in run.state["constraint_execution_failures"]]


def nodes_of(run, cid):
    return [e["node"] for e in run.events() if cid in e["constraint_ids"] and e["node"] != "decompose"]


def authoritative_text(run):
    return json.dumps({key: run.state.get(key) for key in run.state if key not in ("ontology_graph", "request")},
                      default=str)


DIRECT_SCRIPT = (("direct_synthesizer", scenarios.direct(scenarios.EXISTS_QUERY, "C1")),
                 ("critic_cases", scenarios.cases("C1")), ("critic_review", scenarios.review("C1")))


# -- checks --------------------------------------------------------------------------------------------------

def main():
    for group in (textual_checks, direct_route_checks, configured_node_checks, configured_property_checks,
                  no_target_checks, context_only_checks, supplementary_checks, retrieval_checks, final_attempt_checks,
                  failure_checks, reexecution_checks, recover_checks, coherence_checks, graph_checks,
                  tracing_checks):
        try:
            group()
        except Exception as exc:  # a run that raises
            check(f"{group.__name__} completes (it raised {type(exc).__name__}: {str(exc)[:160]})", False)
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


def textual_checks():
    run = go(scenarios.CORE, grounder=[cardinality("A2")])
    grounding = by_id(run, "semantic_groundings")["C1"]
    meaning = grounding["semantic_constraint"]
    plan = by_id(run, "constraint_plans")["C1"]["plan"]
    check("textual (Book and author linked, target Book): READY, the grounder's meaning (focus Book CLASS "
          "EXPLICIT_MENTION from the selection's link, author's path) planned and generated, one grounder call",
          run.result.valid and run.result.status == "READY"
          and meaning["focus"] == {"entity_iri": BOOK, "mention_id": "C1.M1", "supporting_fact_ids": [],
                                   "target_kind": "CLASS", "origin": "EXPLICIT_MENTION"}
          and meaning["expression"]["path"]["steps"][0]["property_iri"] == AUTHOR
          and plan["target"] == {"kind": "CLASS", "iri": BOOK} and run.calls("grounder") == 1)
    check("the grounding holds the meaning only — no linking choice of any kind — classified by the registry",
          set(grounding) == {"constraint_id", "status", "semantic_constraint", "registry_classification",
                             "retrieval_request", "reason"}
          and grounding["registry_classification"]["type_uses"])
    grounding_input = by_id(run, "constraint_grounding_inputs")["C1"]
    check("the grounding input persisted: the current linking result's mentions and links, the selection — "
          "exactly what was built from them",
          grounding_input["links"] == run.state["ontology_linking_results"][0]["links"]
          # The grounding input keeps the selection without the Selector's candidate ledger.
          and grounding_input["target_selection"] == {k: v for k, v in run.state["ontology_target_selections"][0].items()
                                                      if k != "candidates"}
          and grounding_input["property_terms"] == [])
    context = by_id(run, "ontology_contexts")["C1"]
    check("Initial Context: its canonical retrieval anchors (Book, author, each from its link), typed provenance on "
          "every entity (anchor_sources only), no pseudo-mention",
          [a["uri"] for a in context["retrieval_anchors"]] == [BOOK, AUTHOR]
          and all(set(e) >= {"anchor_sources"} and "anchor_mention_ids" not in e for e in context["entities"])
          and not any(m in json.dumps(context) for m in ("C1.T", "C1.P", "C1.V")))
    check("the topology ran in order: Linker, Target Selector, Initial Context, the grounder, the planner",
          nodes_of(run, "C1")[:5] == ["link_ontology", "select_ontology_target", "initial_context", "ground", "plan"])
    check("model calls: decomposer, the Target Selector (one textual candidate), the grounder",
          run.calls() == {"decomposer": 1, SELECTOR_ROLE: 1, "grounder": 1})


def direct_route_checks():
    run = go(scenarios.DIRECT, grounder=[complex_condition()], script=DIRECT_SCRIPT)
    entry = run.entry("C1")
    check("direct route: DIRECT_SYNTHESIS_REQUIRED -> direct GENERATED -> STRUCTURALLY_VERIFIED -> critic APPROVED "
          "-> READY",
          run.result.valid and (entry["generation_mode"], entry["assurance"], entry["critique_status"])
          == ("SYNTHESIZED_FROM_REQUIREMENT", "STRUCTURALLY_VERIFIED", "APPROVED"))
    payload = scenarios.sent_payload(run.models["direct_synthesizer"].calls[0])
    allowed = payload["verified_evidence"]["allowed_iris"]
    check("the direct synthesizer's evidence: the target from the selection (EXPLICIT_MENTION, its mention), the "
          "linked terms; no context-fact allowance exists",
          payload["verified_evidence"]["target"]["iri"] == BOOK
          and payload["verified_evidence"]["target"]["provenance"]["mention_id"] == "C1.M1"
          and allowed["target_and_resolved_mentions"] == sorted([BOOK, AUTHOR, AGE])
          and set(allowed) == {"target_and_resolved_mentions", "from_decided_meaning", "standard_vocabulary"})
    critic = scenarios.sent_payload(run.models["critic_cases"].calls[0])
    check("the critic's evidence: the same target and linked terms; no context-fact allowance exists",
          critic["verified_evidence"]["target"]["iri"] == BOOK
          and critic["verified_evidence"]["allowed_iris"]["target_and_resolved_mentions"] == sorted([BOOK, AUTHOR,
                                                                                                    AGE])
          and "from_context_facts" not in critic["verified_evidence"]["allowed_iris"])


def configured_node_checks():
    run = go(scenarios.CORE, grounder=[cardinality("A2")], target=RequestedTarget(iri=B1, kind="NODE"),
             ontology=NODE_ONTOLOGY)
    selection = by_id(run, "ontology_target_selections")["C1"]["selection"]
    meaning = by_id(run, "semantic_groundings")["C1"]["semantic_constraint"]
    term_id = f"ev:{run.run_id}.configuration:1"
    check("configured NODE: selected from the configuration (no selector model call), its ConfiguredTerm cited — no "
          "mention, no link",
          (selection["target"], selection["source"], selection["configured_term"], selection["link_ids"])
          == ({"kind": "NODE", "uri": B1}, "configured", term_id, []) and run.calls(SELECTOR_ROLE) == 0)
    anchors = {a["uri"]: a["sources"] for a in by_id(run, "ontology_contexts")["C1"]["retrieval_anchors"]}
    check("configured NODE: it seeds Initial Context through its ConfiguredTerm (typed source, role target, no "
          "mention id)", anchors[B1] == [{"source": "configured", "configured_term_id": term_id, "role": "target"}])
    check("configured NODE: kept to the focus (NODE, CONFIGURED, no mention), the plan's target and the document's "
          "sh:targetNode; READY; no pseudo-mention in any record",
          (meaning["focus"]["entity_iri"], meaning["focus"]["target_kind"], meaning["focus"]["origin"],
           meaning["focus"]["mention_id"]) == (B1, "NODE", "CONFIGURED", None)
          and by_id(run, "constraint_plans")["C1"]["plan"]["target"] == {"kind": "NODE", "iri": B1}
          and "sh:targetNode ex:b1" in run.result.shape and run.result.status == "READY"
          and "C1.T" not in authoritative_text(run) and "C1.P" not in authoritative_text(run))
    authority = grounding_authority(by_id(run, "constraint_grounding_inputs")["C1"], by_id(run, "ontology_contexts")[
        "C1"], by_id(run, "semantic_groundings")["C1"])
    check("configured NODE: the authority's target is the focus, provenance its configured term (no mention)",
          authority.target == {"kind": "NODE", "iri": B1, "origin": "CONFIGURED", "mention_id": None,
                               "configured_term": term_id, "supporting_fact_ids": []})


def configured_property_checks():
    unlinked = {scenarios.DIRECT_TEXT: (("Book", "CLASS", BOOK, CLASS), ("author", "PROPERTY", None, None),
                                        ("age", "PROPERTY", AGE, DATATYPE))}
    run = go(scenarios.DIRECT, grounder=[complex_condition(("A3", "A2"))], links=unlinked,
             target=RequestedTarget(property_iri=AUTHOR), script=DIRECT_SCRIPT)
    grounding_input = by_id(run, "constraint_grounding_inputs")["C1"]
    term_id = grounding_input["property_terms"][0]["evidence_id"]
    anchors = {a["uri"]: a["sources"] for a in by_id(run, "ontology_contexts")["C1"]["retrieval_anchors"]}
    payload = grounder_payload(run)
    check("configured property (author, its mention unlinked): a property term in the grounding input, never a "
          "mention; it seeds Initial Context through its ConfiguredTerm (role property, no mention id)",
          [t["uri"] for t in grounding_input["property_terms"]] == [AUTHOR]
          and anchors[AUTHOR] == [{"source": "configured", "configured_term_id": term_id, "role": "property"}]
          and "C1.P" not in authoritative_text(run))
    check("configured property: authorized (A3) and required of the grounder (configured_properties), which uses it",
          ref_of(payload, AUTHOR) == "A3" and payload["configured_properties"] == ["A3"]
          and AUTHOR in by_id(run, "semantic_groundings")["C1"]["semantic_constraint"]["expression"][
              "mentioned_properties"])
    direct = scenarios.sent_payload(run.models["direct_synthesizer"].calls[0])
    check("configured property: the downstream consumers allow it (the direct synthesizer's and the critic's "
          "allowed terms), the query using it is approved: READY",
          AUTHOR in direct["verified_evidence"]["allowed_iris"]["target_and_resolved_mentions"]
          and AUTHOR in scenarios.sent_payload(run.models["critic_cases"].calls[0])["verified_evidence"][
              "allowed_iris"]["target_and_resolved_mentions"]
          and run.result.status == "READY" and run.entry("C1")["critique_status"] == "APPROVED")
    unused = go(scenarios.CORE, grounder=[cardinality("A2"), cardinality("A2")],
                target=RequestedTarget(property_iri=PAGES))
    check("configured property is mandatory: a meaning that does not use it fails after the grounder's one retry "
          "(GROUNDING, configured_property_missing)",
          [(f["constraint_id"], f["stage"], f["error_type"]) for f in unused.state["constraint_execution_failures"]]
          == [("C1", "GROUNDING", "configured_property_missing")] and unused.calls("grounder") == 2)


def no_target_checks():
    for name, links, reply in (("the model's no target (not_mentioned)", None, none("not_mentioned")),
                               ("no linked class term", {scenarios.CORE_TEXT: (("author", "PROPERTY", AUTHOR,
                                                                                OBJECT),)}, None)):
        run = go(scenarios.CORE, grounder=[], links=links,
                 script=((SELECTOR_ROLE, reply),) if reply else ())
        # no target is no stop: the Selector's table gives a real target, an assumption, and no authority.
        selection = by_id(run, "ontology_target_selections")["C1"]["selection"]
        check(f"{name}: the Selector decides a real target itself, recorded, no READY",
              selection["target"]["uri"] == BOOK and run.state["ontology_target_selection_errors"] == []
              and any(a["kind"] == "TARGET" for a in run.result.details["completion"]["assumptions"])
              and run.result.status == "REVIEW_REQUIRED" and not run.result.valid)
        check(f"{name}: no authority is inferred anywhere (no ONTOLOGY_INFERRED)",
              "ONTOLOGY_INFERRED" not in authoritative_text(run) and bool(run.result.shape))


def context_only_checks():
    def person_class(messages):
        payload = scenarios.grounder_input(messages)
        return {"status": "GROUNDED", "expression": {"kind": "VALUE_TYPE",
                                                     "path": [{"property": "A2", "inverse": False}],
                                                     "class": ref_of(payload, PERSON)}}

    run = go(scenarios.CORE, grounder=[person_class, person_class])
    context = by_id(run, "ontology_contexts")["C1"]
    check("a context-only term (Person: the range of author, a context entity and fact, never linked) is evidence "
          "only: the grounder naming it fails unauthorized_term (after its one retry) — the constraint stops at "
          "GROUNDING, no context fallback",
          PERSON in {e["iri"] for e in context["entities"]}
          and failures(run) == [("C1", "GROUNDING", "grounding_unauthorized_term")] and run.calls("grounder") == 2)
    reference = go(scenarios.DIRECT, grounder=[complex_condition()], script=DIRECT_SCRIPT)
    record = by_id(reference, "constraint_grounding_inputs")["C1"]
    context = by_id(reference, "ontology_contexts")["C1"]
    authority = grounding_authority(record, context, by_id(reference, "semantic_groundings")["C1"])
    named = {fact["object"] for fact in context["facts"] if fact.get("object")} | {e["iri"] for e in
                                                                                 context["entities"]}
    check("downstream, the context authorizes nothing: Person is a context entity and a fact's object, yet neither "
          "an ontology term nor a value of the authority",
          PERSON in named and PERSON not in authority.ontology_iris and PERSON not in authority.value_iris)
    stranger = (f"SELECT DISTINCT $this WHERE {{ $this <{AUTHOR}> ?a . ?a a <{PERSON}> . ?a <{AGE}> ?g . "
                f'FILTER NOT EXISTS {{ FILTER(?g > "18"^^{scenarios.INT}) }} }}')
    reply = {**scenarios.direct(stranger, "C1"), "used_iris": sorted({AUTHOR, PERSON, AGE, XSD + "integer",
                                                                     "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"}),
             "supporting_fact_ids": [f["fact_id"] for f in context["facts"] if f.get("object") == PERSON][:1]}
    run = go(scenarios.DIRECT, grounder=[complex_condition()], script=(("direct_synthesizer", reply),
                                                                       ("direct_synthesizer", reply)))
    result = by_id(run, "direct_sparql_synthesis_results")["C1"]
    check("the direct synthesizer never admits a context-only term, even citing the fact that names it: FAILED "
          "(invalid_synthesis_response) after the retry, Person named as not allowed",
          result["status"] == "FAILED" and result["reason_code"] == "invalid_synthesis_response"
          and PERSON in result["detail"])
    # Where the terminal cause is recorded: a synthesizer that answered (a FAILED result) is not an execution
    # failure — constraint_execution_failures holds the orchestrator's stops only (an agent's error in
    # CONSTRAINT_LOCAL_ERRORS: no record, or the context rounds spent). The FAILED result is the record the
    # integrator, the review and the HITL draft fallback read.
    entry = run.entry("C1")
    draft = {d["constraint_id"]: d for d in run.details["hitl_drafts"]}["C1"]
    check("... the cause is recorded where the contract keeps a synthesis that answered FAILED: its result "
          "(both replies refused, no artifact), the integration entry (FAILED, attempted, its reason, no execution "
          "failure), the run's failures and the HITL draft's normal-path outcome — never an execution failure",
          failures(run) == [] and run.details["operational_failures"] == [] and run.details["system_error"] is None
          and result["artifact"] is None and result["trace"]["preflight_codes"] == ["unauthorized_iri"] * 2
          and (entry["status"], entry["reason_code"], entry["attempted"], entry["execution_failure"])
          == ("FAILED", "invalid_synthesis_response", True, None)
          and run.details["failures"] == [{"constraint_id": "C1", "status": "FAILED",
                                           "reason_code": "invalid_synthesis_response", "failure_category": None}]
          and draft["normal_path_outcome"]["reason_code"] == "invalid_synthesis_response"
          and PERSON in draft["normal_path_outcome"]["detail"] and run.result.status != "READY")


def supplementary_checks():
    value = SupplementaryValue(ACTIVE, "IRI")
    reply = {"status": "GROUNDED", "expression": {"kind": "REQUIRED_VALUE", "path": [{"property": "A2"}],
                                                  "value": {"supplementary_value": "SV1", "language_evidence": "NONE"}}}
    run = go(scenarios.CORE, grounder=[reply], values=[value])
    meaning = by_id(run, "semantic_groundings")["C1"]["semantic_constraint"]
    authority = grounding_authority(by_id(run, "constraint_grounding_inputs")["C1"],
                                    by_id(run, "ontology_contexts")["C1"], by_id(run, "semantic_groundings")["C1"])
    check("a supplementary IRI stays a VALUE: the meaning's value, recorded as a supplementary use — no ontology "
          "term, no authorized term — and the document requires it as a value (READY)",
          meaning["expression"]["value"] == {"iri": ACTIVE}
          and ACTIVE not in meaning["provenance"]["entity_iris"] and run.result.status == "READY"
          and f"<{ACTIVE}>" in run.result.shape)
    ontology, values = authority.split()
    check("downstream it is never promoted to an ontology term: the authority keeps it apart (value_iris), out of "
          "the terms, the ontology IRIs and the allowed set an interpretation's paths are checked against",
          authority.value_iris == {ACTIVE} and ACTIVE not in authority.terms and ACTIVE not in ontology
          and values == {ACTIVE})
    from text2shacl.generation.critic import validation as critic_validation
    from text2shacl.generation.critic.validation import CaseEvidence
    evidence = CaseEvidence(scenarios.CORE_TEXT, by_id(run, "ontology_contexts")["C1"], ontology, meaning,
                            values=values)

    def refused(predicate):
        try:
            critic_validation._authorize(ACTIVE, [], evidence, "case", predicate=predicate, value=not predicate)
        except critic_validation.CriticInputError as exc:
            return exc.type
        return None

    check("the critic's cases: the supplementary IRI as a value is accepted, as a property refused "
          "(unauthorized_iri)", refused(False) is None and refused(True) == "unauthorized_iri")
    origin = ConstraintValidatorAgent()._direct_origin(run.state, {"constraint_id": "C1"})
    check("the validator's direct-origin allowlist (the IRIs an interpretation's paths may name): without it",
          ACTIVE not in origin["authorized_iris"] and set(origin) == {"result", "target", "authorized_iris",
                                                                       "context", "meaning"})


def retrieval_checks():
    run = go(scenarios.CORE, grounder=[retrieve("A2"), cardinality("A2")])
    first, second = grounder_payload(run, 0), grounder_payload(run, 1)
    context = by_id(run, "ontology_contexts")["C1"]
    check("RETRIEVE_MORE_CONTEXT: the orchestrator expands the context, the grounder is asked again — the same "
          "authorized terms and focus, more evidence only; READY",
          run.calls("grounder") == 2 and first["authorized_terms"] == second["authorized_terms"]
          and first["focus"] == second["focus"] and len(context.get("expansions") or []) == 1
          and run.result.status == "READY"
          and [e["outcome"] for e in run.events("expand_grounding_context")] == ["expanded"])
    check("the expansion adds evidence only: no link, no configured term, no authorized term; the grounding input "
          "is the same snapshot (one entry, the current linking and selection)",
          len(run.state["constraint_grounding_inputs"]) == 1
          and run.state["constraint_grounding_inputs"][0]["links"] == run.state["ontology_linking_results"][0]["links"]
          and [t["ref"] for t in second["authorized_terms"]] == ["A1", "A2"])
    check("after the expansion every entity of the context (initial, expanded, the small vocabulary) keeps typed "
          "provenance only (anchor_sources)",
          all(set(e) >= {"anchor_sources"} and "anchor_mention_ids" not in e for e in context["entities"]))


def final_attempt_checks():
    config = system_module.FullWorkflowConfig(grounding_context_rounds=0)
    run = go(scenarios.CORE, grounder=[retrieve("A2"), cardinality("A2")], config=config)
    sent = run.models["grounder"].calls[1]
    check("final attempt (no context rounds): the request is not expanded, the grounder decides with the evidence "
          "it has — told so — and the run is READY",
          run.result.status == "READY" and "Final attempt" in json.dumps(sent)
          and run.state["context_final_attempts"]["GROUNDING"] == ["C1"])
    stubborn = go(scenarios.CORE, grounder=[retrieve("A2"), retrieve("A2"), retrieve("A2")], config=config)
    check("a final attempt that still asks for context: refused (after the retry), the constraint stops at "
          "GROUNDING — no fallback",
          failures(stubborn) == [("C1", "GROUNDING", "grounding_output_invalid")]
          and stubborn.calls("grounder") == 3 and not stubborn.result.valid)


def failure_checks():
    linker = Linker(dict(scenarios.Run(scenarios.CORE).linker.links), failing={"C1": RuntimeError("linker down")})
    selector = Selector()
    run = go(scenarios.CORE, scenarios.CORE, grounder=[cardinality("A2"), cardinality("A2")], linker=linker, selector=selector)
    # both failures are recovered by their owners, recorded, with no READY.
    check("Linker failure on C1: the Linker's degraded record, the cause recorded; both constraints contribute; not READY",
          failures(run) == [] and [i.constraint_id for i in selector.inputs] == ["C1", "C2"]
          and by_id(run, "semantic_groundings")["C2"]["status"] == "GROUNDED"
          and any("the Linker failed" in str(a["basis"]) for a in run.result.details["completion"]["assumptions"])
          and all(c["included"] for c in run.result.details["contributions"]) and not run.result.valid)
    run = go(scenarios.CORE, scenarios.CORE, grounder=[cardinality("A2"), cardinality("A2")],
             selector=Selector(failing={"C1": RuntimeError("selector down")}))
    check("Target Selector failure on C1: its error kept, the Selector's best-effort target, recorded; both contribute",
          failures(run) == [] and [e["constraint_id"] for e in run.state["ontology_target_selection_errors"]] == ["C1"]
          and by_id(run, "ontology_target_selections")["C1"]["decision"]["decided_by"]["method"] == "automatic_best_effort"
          and all(c["included"] for c in run.result.details["contributions"]))
    malformed = go(scenarios.CORE, grounder=[],
                   selector=type("Bad", (), {"__call__": lambda self, selection_input: {"target": BOOK},
                                             "inputs": []})())
    check("an off-contract selection: inconsistent_result kept, never stored as a selection; the table decides instead",
          [e["type"] for e in malformed.state["ontology_target_selection_errors"]] == ["inconsistent_result"]
          and by_id(malformed, "ontology_target_selections")["C1"]["decision"]["decided_by"]["method"] == "automatic_best_effort")
    unavailable = scenarios.Run(scenarios.CORE, scenarios.CORE, grounder=[])

    def broken(request, run_id, models):
        raise ConnectionError("no selector endpoint")

    unavailable.system = System(models=unavailable.models, run_id_factory=lambda: unavailable.run_id,
                                ontology_linker_runner_factory=unavailable.linker_factory,
                                ontology_target_selector_runner_factory=broken)
    unavailable.result, unavailable.state = unavailable.system.generate_with_state(unavailable.request)
    check("the run's selection runner unavailable (its factory failed): every constraint keeps its error, and the table "
          "decides without a model; no system error",
          [e["constraint_id"] for e in unavailable.state["ontology_target_selection_errors"]] == ["C1", "C2"]
          and len(unavailable.state["ontology_target_selections"]) == 2 and unavailable.state.get("system_error") is None)
    run = go(scenarios.CORE, grounder=[ConnectionError("grounder down")])
    check("grounder failure (backend): the constraint stops at GROUNDING (grounding_backend_failure); the grounding "
          "input of THE attempt kept, no grounding",
          failures(run) == [("C1", "GROUNDING", "grounding_backend_failure")]
          and "C1" in by_id(run, "constraint_grounding_inputs") and run.state["semantic_groundings"] == [])


def node_run(run, method, state, linker=None, selector=None, grounder=()):
    """One node of ``run``'s system on ``state`` (the run's agents, fresh scripted models)."""
    system = run.system
    system.models["grounder"] = scenarios.ScriptedModel(*grounder)
    if linker is not None:
        system.ontology_linker_runner_factory = builds(linker)
    if selector is not None:
        system.ontology_target_selector_runner_factory = builds(selector)
    agents = system._agents(state["request"], None, state["run_id"])
    return {**state, **getattr(system, method)(state, {"configurable": {"agents": agents, "recorder": None}})}


DOWNSTREAM = ("ontology_target_selections", "ontology_contexts", "constraint_grounding_inputs", "semantic_groundings",
              "constraint_plans", "core_artifacts", "constraint_validations", "constraint_critiques",
              "artifact_versions")


def holds(state, cid, keys=DOWNSTREAM):
    return [key for key in keys if any(item["constraint_id"] == cid for item in state.get(key) or [])]


def reexecution_checks():
    run = go(scenarios.CORE, scenarios.CORE, grounder=[cardinality("A2"), cardinality("A2")])
    done = run.state
    links = dict(run.linker.links)
    check("re-execution: a complete run holds every record of both constraints",
          holds(done, "C1") == holds(done, "C2") == list(DOWNSTREAM))
    failed = node_run(run, "_link_ontology", done, linker=Linker(links, failing={"C1": RuntimeError("down")}))
    # the Linker recovers: a degraded record replaces C1's, and everything after a new linking is still dropped.
    check("Linker success -> failure: C1's result replaced by the Linker's degraded record; C1's selection, context, "
          "grounding input, grounding, plan, artifact, validation, critique and versions dropped. C2, linked anew, "
          "keeps its new result only: every record after it belonged to the earlier snapshot",
          [r["constraint_id"] for r in failed["ontology_linking_results"]] == ["C1", "C2"]
          and holds(failed, "C1") == [] and holds(failed, "C2") == [] and not failed["constraint_execution_failures"])
    # A constraint that has a selection keeps it: the node selects only those without one.
    unselected = copy.deepcopy(done)
    unselected["ontology_target_selections"] = [r for r in done["ontology_target_selections"] if r["constraint_id"] != "C2"]
    failed = node_run(run, "_select_ontology_target", unselected, selector=Selector(failing={"C2": RuntimeError("down")}))
    check("Target Selector failure on the constraint it must select: its error kept, a best-effort selection; never a stop",
          [e["constraint_id"] for e in failed["ontology_target_selection_errors"]] == ["C2"]
          and by_id(failed, "ontology_target_selections")["C2"]["decision"]["decided_by"]["method"] == "automatic_best_effort"
          and not failed["constraint_execution_failures"])
    selector = Selector()
    kept = node_run(run, "_select_ontology_target", done, selector=selector)
    check("a selection in force is kept: no second call, and nothing after it is dropped",
          selector.inputs == [] and holds(kept, "C1") == holds(done, "C1"))
    pending = copy.deepcopy(done)
    request = {"constraint_id": "C1", "additional_anchor_iris": [AUTHOR], "requested_max_hops": 1,
               "reason_code": "missing_relation_context", "context_needs": ["PROPERTY_SCHEMA"],
               "context_profiles": list(run.system.registry.context_profiles_for_needs(["PROPERTY_SCHEMA"])),
               "detail": None}
    pending["semantic_groundings"][0] = {**pending["semantic_groundings"][0], "status": "RETRIEVE_MORE_CONTEXT",
                                         "semantic_constraint": None, "registry_classification": None,
                                         "retrieval_request": request}
    stale_input = copy.deepcopy(pending["constraint_grounding_inputs"][0])
    stale_input["links"][1]["uri"] = PERSON  # an input of an earlier attempt, never the current one
    pending["constraint_grounding_inputs"][0] = stale_input
    failed = node_run(run, "_ground", pending, grounder=[ConnectionError("down")])
    current = node_run(run, "_ground", pending, grounder=[cardinality("A2")])
    check("grounding -> grounding failure: C1's earlier grounding gone (no stale grounding survives the failed "
          "attempt), its plan and what follows dropped; the input kept is THE attempt's, built from the current "
          "linking — never the stale one",
          all(g["constraint_id"] != "C1" for g in failed["semantic_groundings"])
          and holds(failed, "C1") == ["ontology_target_selections", "ontology_contexts", "constraint_grounding_inputs"]
          and failed["constraint_grounding_inputs"][0] != stale_input
          and failed["constraint_grounding_inputs"][0]["links"] == done["ontology_linking_results"][0]["links"])
    check("grounding failure -> success: the stale input replaced by the attempt's, the new grounding written",
          current["constraint_grounding_inputs"][0]["links"] == done["ontology_linking_results"][0]["links"]
          and current["semantic_groundings"][0]["status"] == "GROUNDED"
          and current["constraint_execution_failures"] == [])
    relinked = node_run(run, "_link_ontology", done, linker=Linker(
        {scenarios.CORE_TEXT: (("Book", "CLASS", BOOK, CLASS), ("author", "PROPERTY", None, None))}))
    check("a new linking result: every later record dropped (context retrieved from the old links included), "
          "nothing stopped; Initial Context then retrieves from the new anchors only",
          holds(relinked, "C1") == [] and relinked["constraint_execution_failures"] == [])
    selected = node_run(run, "_select_ontology_target", relinked, selector=Selector())
    context = node_run(run, "_initial_context", selected)
    check("... the new context's anchors are the new linking's (author no longer linked: not an anchor)",
          [a["uri"] for a in by_id(context, "ontology_contexts")["C1"]["retrieval_anchors"]] == [BOOK])


class ResumeGraph:
    """Stands in for the compiled resume graph: records the state and the agents it is given."""

    def __init__(self):
        self.state, self.agents = None, None

    def invoke(self, state, config):
        self.state, self.agents = state, config["configurable"]["agents"]
        return {"generation_result": "resumed"}


def recover_checks():
    run = go(scenarios.CORE, grounder=[cardinality("A2")])
    system, resume = run.system, ResumeGraph()
    system._resume_graph, system._recoverable = resume, (lambda state, cids: True)
    originals = system_module.profile_report, system_module.with_profile_report
    system_module.profile_report = lambda *args, **kwargs: {"profiles": []}
    system_module.with_profile_report = lambda validation, report: validation
    try:
        outcome = system.recover_document(copy.deepcopy(run.state), {"C1": []}, None, "Text2SHACL")
        foreign = {**copy.deepcopy(run.state), "target_identifications": [{"constraint_id": "C1"}]}
        try:
            system.recover_document(foreign, {"C1": []}, None, "Text2SHACL")
            refused = None
        except system_module.IncompatibleRunState as exc:
            refused = str(exc)
    finally:
        system_module.profile_report, system_module.with_profile_report = originals
    check("recover_document resumes a run state of this system: its records as they are, the run's agents",
          outcome is not None and resume.state["semantic_groundings"] == run.state["semantic_groundings"]
          and {"ontology_linker", "ontology_target_selector", "ontology_context", "semantic_grounder"}
          <= set(resume.agents))
    check("a run state with a field this system does not declare (another schema's) is refused, never rebuilt nor "
          "resumed as if current (IncompatibleRunState, naming the field)",
          refused is not None and "target_identifications" in refused)


def coherence_checks():
    run = go(scenarios.CORE, grounder=[cardinality("A2")])
    done = run.state
    pending = copy.deepcopy(done)
    pending["semantic_groundings"] = []
    stale_context = copy.deepcopy(pending)
    stale_context["ontology_linking_results"][0] = linking(scenarios.CORE_TEXT, term("Book", "CLASS", BOOK, CLASS),
                                                           term("author", "PROPERTY"), cid="C1")
    after = node_run(run, "_ground", stale_context, grounder=[cardinality("A2")])
    check("a context retrieved for another linking (author linked then, not now: its anchors are not the current "
          "ones): refused before the grounder is called — inconsistent_state, the run stops (never silently reused)",
          (after.get("system_error") or {}).get("type") == "inconsistent_state"
          and "not retrieved from the current" in after["system_error"]["message"]
          and run.system.models["grounder"].calls == [])
    foreign = copy.deepcopy(pending)
    foreign["ontology_target_selections"][0]["selection"]["link_ids"] = ["L:C1.M2#1"]
    foreign["ontology_target_selections"][0]["decision"]["from_link_ids"] = ["L:C1.M2#1"]
    after = node_run(run, "_ground", foreign, grounder=[cardinality("A2")])
    check("a target selection that is not the current linking's (it cites a link to another URI): no grounding "
          "input is built — inconsistent_state, the run stops",
          (after.get("system_error") or {}).get("type") == "inconsistent_state"
          and "current linking result" in after["system_error"]["message"])
    after = node_run(run, "_initial_context", {**foreign, "ontology_contexts": []})  # it runs only for those without one
    check("... and Initial Context refuses it too (inconsistent_input: the run stops)",
          (after.get("system_error") or {}).get("type") == "inconsistent_input")
    missing = copy.deepcopy(done)
    missing["ontology_target_selections"], missing["ontology_contexts"] = [], []
    after = node_run(run, "_initial_context", missing)
    check("an active constraint without its selection: a broken invariant (missing_input) — the run stops, the "
          "constraint never silently skipped", (after.get("system_error") or {}).get("type") == "missing_input")


def graph_checks():
    system = System(models={"default": scenarios.ScriptedModel()})
    edges = {(e.source, e.target): bool(e.conditional) for e in system._graph.get_graph().edges}
    nodes = set(system._graph.get_graph().nodes) - {"__start__", "__end__"}
    check("one topology: decompose -> link_ontology -> select_ontology_target -> initial_context -> ground -> plan "
          "— select_ontology_target's only way on is initial_context (or finalize on a system error)",
          edges.get(("decompose", "link_ontology")) is True
          and edges.get(("link_ontology", "select_ontology_target")) is True
          and edges.get(("select_ontology_target", "initial_context")) is True
          and {t for s, t in edges if s == "select_ontology_target"} == {"initial_context", "finalize"}
          and system_module._LINEAR[:7] == ("decompose", "link_ontology", "select_ontology_target", "initial_context",
                                            "ground", "resolve_semantic_gaps", "plan")
          and not {"identify_targets", "compare_ontology_linking", "compare_ontology_target_selection"} & nodes)
    check(f"the recursion limit is the node-execution bound + 2 ({system.recursion_limit})",
          system.recursion_limit == system_module.graph_step_bound(system.config) + 2)
    check("the system always installs the Ontology Linker and the Target Selector: their runner factories are set "
          "without any argument (the production ones), and every model role is the pipeline's",
          system.ontology_linker_runner_factory is not None
          and system.ontology_target_selector_runner_factory is system_module.target_selection_runner_factory
          and system.model_roles == system_module.MODEL_ROLES
          and set(system_module.MODEL_ROLES) == {"decomposer", "ontology_mention_extractor", "ontology_linker",
                                                 SELECTOR_ROLE, "grounder",
                                                 "direct_synthesizer", "critic_cases", "critic_review", "corrector"})
    described = system.describe_execution_graph()
    names = {a["agent_id"]: a["display_name"] for a in described["agents"]}
    implementations = {a["agent_id"]: a["implementation"] for a in described["agents"]}
    check("the description: Ontology Linker, Ontology Target Selector, Ontology Context, Semantic Grounder, ...; "
          "nothing named new, legacy, shadow or migration",
          names["ontology_linker"] == "Ontology Linker" and names["ontology_target_selector"]
          == "Ontology Target Selector" and names["ontology_context"] == "Ontology Context"
          and names["semantic_grounder"] == "Semantic Grounder"
          and implementations["ontology_context"] == "OntologyContextAgent"
          and implementations["semantic_grounder"] == "SemanticGrounderAgent"
          and not {"target_identifier", "ontology_linking_comparator"} & set(names)
          and not any(word in json.dumps(described).lower() for word in ("shadow", "migration", "legacy", "new path")))


def tracing_checks():
    run = go(scenarios.DIRECT, grounder=[complex_condition()], script=DIRECT_SCRIPT,
             trace_config=TraceConfig(level="FULL", output_dir=os.path.join(TMP, "ok")))
    trace = json.load(open(run.result.details["trace"]["path"], encoding="utf-8"))
    steps = {s["technical_node"]: s for s in trace["steps"]}
    check("FULL trace: Initial Context, the grounder and the direct synthesizer captured from their records "
          "(linking, selection, grounding input)",
          {"linking", "target_selection"} <= set(steps["initial_context"]["input"])
          and steps["ground"]["input"]["grounding_input"]["authorized_terms"]
          and steps["direct_synthesis"]["input"]["grounding_input"]["target_selection"]["target"]["uri"] == BOOK
          and set(steps["direct_synthesis"]["input"]["grounding"]) == {"status", "reason"})
    failed = go(scenarios.CORE, scenarios.CORE, grounder=[cardinality("A2")],
                selector=Selector(failing={"C1": RuntimeError(f"down at {BOOK}")}),
                trace_config=TraceConfig(level="FULL", output_dir=os.path.join(TMP, "failed")))
    selector_step = next(s for s in json.load(open(failed.result.details["trace"]["path"], encoding="utf-8"))["steps"]
                         if s["technical_node"] == "select_ontology_target" and s["constraint_ids"] == ["C1"])
    check("tracing: a Target Selector failure is a constraint failure (operational_failure, scope CONSTRAINT), its "
          "type only (no URI)",
          (selector_step["outcome"], selector_step["error"]) == ("operational_failure", {
              "type": "runner_failure", "message": None, "scope": "CONSTRAINT"})
          and "http" not in json.dumps(selector_step["error"]))


if __name__ == "__main__":
    sys.exit(main())
