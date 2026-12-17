"""Focused completion integration checks absent from the supplied acceptance fixtures. No services."""
import copy
import dataclasses
import sys
import tempfile
from unittest.mock import patch

from rdflib import Graph, SH, URIRef
import tests.support.workflow as s
import tests.integration.workflows.test_semantic_completion_pipeline as p
import tests.integration.workflows.test_generalized_hitl as h
from text2shacl.workflows.base import SemanticClarificationInput
from text2shacl.workflows.full.workflow import graph_step_bound, FullWorkflowConfig
from text2shacl.generation.validation.authority import grounding_authority
from text2shacl.understanding.linking.decision import degraded_linking_result
from text2shacl.understanding.linking.result import validate_constraint_linking_result
from text2shacl.understanding.target_selection.selector import assumed_target_selection
from text2shacl.understanding.grounding.semantic_completion import unrecorded_material_decisions
from text2shacl.runtime.human_interaction import InteractionRefused
from text2shacl.runtime.tracing import TraceConfig

CHECKS = []
def check(name, condition):
    CHECKS.append((name, bool(condition)))
    print(("ok   " if condition else "FAIL ") + name)

def clarified(kit, clarifications, replies, **kwargs):
    run = s.Run(kit, ontology=p.EXTRA, grounder=replies)
    run.request = dataclasses.replace(run.request, semantic_clarifications=tuple(clarifications))
    return h.hitl(run, **kwargs)

def scope_and_recovery():
    term = SemanticClarificationInput("TERM", {"mention_text": "emergency contact"},
                                     {"iri": s.EX + "contactEmail", "role": "property"})
    first = p.book("Every Book must have an emergency contact.", ("emergency contact", "PROPERTY", None, ()))
    second = p.book("Each Book needs one emergency contact.", ("emergency contact", "PROPERTY", None, ()))
    run = s.Run(first, second, ontology=p.EXTRA, grounder=[p.has_property, p.has_property])
    run.request = dataclasses.replace(run.request, semantic_clarifications=(term,))
    h.hitl(run)
    check("a requirement-wide clarification reaches every constraint it matches: no question, both through the Linker",
          run.result.status == "READY" and not run.state.get("interaction_history")
          and all(r["decisions"][-1]["decided_by"]["method"] == "human_clarification"
                  for r in run.state["ontology_linking_results"]))
    from text2shacl.workflows.base import RequestedTarget
    kit = p.book("Every Book must have an author with pages.", ("author", "PROPERTY", s.AUTHOR, s.OBJECT),
                 ("pages", "PROPERTY", s.PAGES, s.DATATYPE))
    bad = {"status": "NOT_A_STATUS"}
    run = s.Run(kit, grounder=[bad, bad])
    run.request = dataclasses.replace(run.request, target=RequestedTarget(property_iri=s.PAGES))
    p.execute(run)
    # R4's bounded domain (tests/integration/workflows/test_fallback_admission.py B): the configured ex:pages and the linked ex:author are two
    # properties — R4 never reads one of several as the whole requirement, so it abstains.
    check("R4 with a configured property beside another linked one: it abstains, never picks one of them",
          not p.paths(run) and (run.state["hitl_drafts"][0]["reason_code"] == "unsupported_fallback_semantics"))
    kit = p.book("Every Book must have pages.")
    run = s.Run(kit, grounder=[bad, bad])
    run.request = dataclasses.replace(run.request, target=RequestedTarget(property_iri=s.PAGES))
    p.execute(run)
    check("R4 honours a configured property: with nothing else linked, the existence it reads is over that property",
          p.paths(run) == {s.PAGES})
    failing = s.Run(s.CORE, grounder=[s.CORE["ground"]("C1")])
    failing.linker.failing["C1"] = RuntimeError("linker down")
    p.execute(failing)
    check("a Linker failure never ends silently READY: its degraded links are recorded assumptions",
          failing.result.status == "REVIEW_REQUIRED" and any(
              "the Linker failed" in str(a["basis"]) for a in p.assumptions(failing)))

def upfront():
    term = SemanticClarificationInput("TERM", {"mention_text": "emergency contact"},
                                     {"iri": s.EX + "contactEmail", "role": "property"})
    run = clarified(h.term_kit(), [term], [p.has_property])
    check("upfront TERM prevents a question and the Linker admits it", run.result.status == "READY"
          and not run.state.get("interaction_history") and p.paths(run) == {s.EX + "contactEmail"}
          and h.links_method(run) == "human_clarification")
    value = SemanticClarificationInput("VALUE", {"phrase": "adequate"}, {"lexical_form": "250", "datatype": "INTEGER"})
    run = clarified(h.value_kit(), [value], [lambda m: p.compared(m, "250")])
    check("upfront VALUE reaches the Reader with no assumption", run.result.status == "READY"
          and not p.assumptions(run) and "250" in run.result.shape and not run.result.details["completion"]["unused_clarifications"])
    absent = SemanticClarificationInput("DIRECTION", {"phrase": "unknown"}, {"direction": "inverse"})
    run = clarified(s.CORE, [absent], [s.CORE["ground"]("C1")])
    check("an unmatched clarification remains unused", len(run.result.details["completion"]["unused_clarifications"]) == 1)
    # A contradictory automatic proposal cannot override an explicit supplied value.
    run = clarified(h.value_kit(), [value], [p.value_gap("adequate", "100"), lambda m: p.compared(m, "250")])
    check("request VALUE takes precedence over the model proposal and prevents a question",
          run.result.status == "READY" and not p.assumptions(run) and not run.state.get("interaction_history")
          and run.state["resolved_values"]["C1"][-1]["lexical_form"] == "250")
    kit = p.book("Every Book must have a code.", ("code", "PROPERTY", s.EX + "code", s.DATATYPE))
    direction = SemanticClarificationInput("DIRECTION", {"mention_text": "code"}, {"direction": "inverse"})
    def inverse(m):
        return {"status": "GROUNDED", "expression": {"kind": "CARDINALITY", "min_count": 1,
            "path": [{"property": p.property_ref(m), "inverse": True}]}}
    run = clarified(kit, [direction], [p.has_property, inverse])
    check("Reader refuses a contradictory DIRECTION then accepts the corrected reply",
          run.result.status == "READY" and len(run.models["grounder"].calls) == 2
          and (None, SH.inversePath, None) in p.graph_of(run))
    datatype = SemanticClarificationInput("DATATYPE", {"mention_text": "code"}, {"datatype": "STRING"})
    def typed(dt):
        return lambda m: {"status": "GROUNDED", "expression": {"kind": "VALUE_TYPE",
            "path": [{"property": p.property_ref(m)}], "datatype": dt}}
    run = clarified(kit, [datatype], [typed("INTEGER"), typed("STRING")])
    check("Reader refuses a contradictory DATATYPE", run.result.status == "READY"
          and len(run.models["grounder"].calls) == 2 and (None, SH.datatype, URIRef(s.XSD + "string")) in p.graph_of(run))

def interpretations():
    kit = p.book("Every Book must have a code.", ("code", "PROPERTY", s.EX + "code", s.DATATYPE))
    run = h.hitl(s.Run(kit, ontology=p.EXTRA, grounder=[h._ambiguous]))
    check("valid mention fixtures open a choice of interpretation", h.pending(run)["request_type"] == "choose_interpretation")
    stale = copy.deepcopy(run.state)
    stale["semantic_gaps"][0]["alternatives"].reverse()
    try:
        run.system.resume_with_interaction(stale, {"interaction_id": h.pending(run)["interaction_id"],
            "action": "select", "option_id": "H1", "note": None})
        refused = False
    except InteractionRefused as exc:
        refused = exc.code == "stale_interaction"
    check("alternative reordering invalidates the bound fingerprint atomically", refused and h.pending(run) is not None)
    h.answer(run, option_id="H2")
    check("chosen interpretation becomes a READY meaning without another model", run.result.status == "READY"
          and len(run.models["grounder"].calls) == 1 and (None, SH.inversePath, None) in p.graph_of(run))
    kit = p.book("Every Book must have an author.", ("author", "PROPERTY", s.AUTHOR, s.OBJECT))
    run = h.hitl(s.Run(kit, grounder=[h._ambiguous]))
    check("explicit domain/range facts filter the alternatives before asking", run.result.status == "READY"
          and not run.state.get("pending_interaction") and len(run.models["grounder"].calls) == 1)
    run = clarified(p.book("Every Book must have a code.", ("code", "PROPERTY", s.EX+"code", s.DATATYPE)),
                    [SemanticClarificationInput("DIRECTION", {"mention_text":"code"}, {"direction":"inverse"})],
                    [h._ambiguous])
    check("upfront DIRECTION settles an alternative without a question", run.result.status == "READY"
          and not run.state.get("pending_interaction") and len(run.models["grounder"].calls) == 1)

def owners_and_bounds():
    graph = Graph().parse(data=p.EXTRA, format="turtle")
    constraint = {"constraint_id": "C1", "text": "Every Book must have an author.", "source_requirement": "x",
                  "logical_operator": None}
    linking = degraded_linking_result(constraint, graph=graph)
    validate_constraint_linking_result(linking, scope_text=constraint["text"])
    tried, selected = [], []
    previous = None
    while True:
        result, strategy, source, tried = assumed_target_selection(linking, graph=graph, scope_text=constraint["text"],
                                                                   previous=previous, strategies_tried=tried)
        if result is None:
            break
        selected.append(strategy)
        previous = result.selection
    check("T ladder consumes each strategy once in order", selected == ["T1", "T2", "T3", "T4", "GLOBAL_TYPED_NODES_FALLBACK"]
          and tried == ["T1", "T1b", "T2", "T3", "T4", "T5"])
    run = p.execute(s.Run(h.term_kit(), ontology=p.EXTRA, grounder=[p.contact_gap("C1.M2"), p.has_property]))
    authority = grounding_authority(run.state["constraint_grounding_inputs"][0], run.state["ontology_contexts"][0],
                                    run.state["semantic_groundings"][0])
    check("best-effort authority retains ontology provenance separately", bool(authority.best_effort_iris)
          and authority.best_effort_iris <= authority.ontology_iris and not authority.explicit_iris)
    decision = run.state["ontology_linking_results"][0]["decisions"][-1]
    check("unrecorded audit understands real Linker decision records", bool(unrecorded_material_decisions(
          links=[{**decision, "constraint_id":"C1"}])) and not unrecorded_material_decisions(
          links=[{**decision, "constraint_id":"C1"}], assumptions=p.assumptions(run)))
    config = FullWorkflowConfig(grounding_context_rounds=5,
        direct_context_rounds=5, critic_context_rounds=5, recovery_max_retries=0)
    # Multiple independent constraints still share at most three productive completion passes.
    kits = [h.value_kit()] * 5
    run = p.execute(s.Run(*kits, grounder=[p.value_gap("adequate") for _ in kits]
                         + [lambda m: p.compared(m, "100") for _ in kits], config=config))
    visits = s.node_visits(run)
    check("graph bound covers completion rounds at maximal context configuration", visits <= graph_step_bound(config)
          and all(n <= 3 for n in run.state["completion_rounds"].values()))
    run = p.replacing(s.Run(s.CORE), "core_generator", lambda view,calls: {"core_artifacts":[]})
    check("empty local answers are classified as a run error", run.result.details["system_error"]["type"] == "inconsistent_state")
    with tempfile.TemporaryDirectory() as directory:
        traced = p.execute(s.Run(h.term_kit(), ontology=p.EXTRA, grounder=[p.contact_gap("C1.M2"), p.has_property]),
                           trace_config=TraceConfig(level="FULL", run_directory=directory))
        events = [e["outcome"] for e in traced.state["execution_trace"]]
        check("bounded completion events reach the existing trace", "completion_gap" in events and "completion_assumption" in events
              and len([e for e in events if e == "completion_gap"]) <= 3)

def batch_containment():
    import tests.integration.batches.test_batch_runs as b
    import text2shacl.runtime.batch_runs as batch
    from text2shacl.workflows.base import GenerationResult
    config = b.load("completion-fatal", "independent", [{"id":"broken","constraint":s.CORE["text"]},
        {"id":"later","constraint":s.CORE["text"]}])
    calls = []
    class Fake:
        def preflight(self, request):
            pass
        def generate(self, request):
            calls.append(request)
            if len(calls) == 1:
                raise RuntimeError("software failure")
            return GenerationResult(shape="x", valid=True, status="READY", document_complete=True)
    with patch.object(batch, "create_system", return_value=Fake()):
        result = batch.execute_batch(config, models={}, cwd=b.TMP)
    check("independent batch contains fatal item exceptions and runs later items",
          len(calls) == 2 and result.items[0].status == "FAILED" and result.items[0].error["type"] == "RuntimeError"
          and result.items[1].status == "READY")
    config = b.load("completion-excluded", "combined", [{"id":"a","constraint":s.CORE["text"]},
        {"id":"b","constraint":s.CORE["text"],"target":{"iri":s.EX+"Missing","type":"class"}}])
    result = batch.execute_batch(config, models=b.models_for((s.CORE,), None), cwd=b.TMP)
    check("combined excluded_items includes preflight failures", result.combined["excluded_items"] == ["b"])

def main():
    for fn in (scope_and_recovery, upfront, interpretations, owners_and_bounds, batch_containment):
        fn()
    print(f"{len(CHECKS)} checks, {'all passed' if all(ok for _, ok in CHECKS) else 'FAILED'}")
    return 1 if any(not ok for _, ok in CHECKS) else 0
if __name__ == "__main__":
    sys.exit(main())
