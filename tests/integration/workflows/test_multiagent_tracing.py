"""Structured traces of multi-agent runs: the graph, the steps, the files.

The ontology-grounded system runs with its real agents and scripted models
(the system suite's kits); every trace level is compared with an untraced run.
Files go to a temporary directory.

    python tests/integration/workflows/test_multiagent_tracing.py
"""
from tests.support.paths import ROOT as TEST_ROOT

from tests.support.architecture_contracts import PHASE_COMPONENT_PATHS
import ast
import copy
import dataclasses
import json
import os
import re
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(str(TEST_ROOT), "src")

from rdflib import BNode, Graph, Literal, URIRef, XSD  # noqa: E402

import text2shacl.workflows.full.workflow as system_module  # noqa: E402
from text2shacl.workflows import FullWorkflow  # noqa: E402
from text2shacl.runtime.tracing import (  # noqa: E402
    BatchTraceSession,
    ExecutionKind,
    NodeSpec,
    TraceConfig,
    TraceLevel,
    describe_graph,
    graph_sha256,
)
from text2shacl.runtime.tracing.schema import FULL_FIELDS, SUMMARY_FIELDS  # noqa: E402
from text2shacl.runtime.tracing.serialization import filename_timestamp, json_safe, utc_now  # noqa: E402
from tests.support.workflow import (  # noqa: E402
    CORE,
    EX,
    INTERPRETATION,
    ONTOLOGY,
    DIRECT,
    EXISTS_QUERY,
    SPARQL,
    UNIVERSAL_QUERY,
    AGE_IRIS,
    SELECTOR_ROLE,
    Run,
    cases,
    correction,
    direct,
    more_context,
    review,
    axis,
)

CHECKS = []
TMP = tempfile.mkdtemp(prefix="text2shacl-tracing-")
STAMP = r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}-\d{3}Z"


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")



def trace_fields(step, required):
    """The persistence contract adds only optional decision provenance to the base trace schema."""
    return set(step) - {"decision_provenance"} == set(required)


def summary_step(step):
    return {key: value for key, value in step.items()
            if key in SUMMARY_FIELDS or key == "decision_provenance"}

def go(run, level="OFF", model_io=False, output_dir=None, run_id="run-fixed"):
    """``run`` with a trace configuration: the result, and its trace (None when nothing was written)."""
    config = TraceConfig(level=level, output_dir=output_dir or os.path.join(TMP, f"runs-{level.lower()}"),
                         capture_model_io=model_io)
    run.system = FullWorkflow(run.config, models=run.models, run_id_factory=lambda: run_id,
                                                  trace_config=config,
                                                  ontology_linker_runner_factory=run.linker_factory)
    run.result = run.system.generate(run.request)
    meta = run.result.details.get("trace")
    run.trace = json.load(open(meta["path"], encoding="utf-8")) if meta and meta["path"] else None
    run.directory = os.path.dirname(meta["path"]) if meta and meta["path"] else None
    return run


def correction_run():
    return Run(DIRECT).script("direct_synthesizer", direct(UNIVERSAL_QUERY, "C1")) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1")) \
        .script("corrector", correction(EXISTS_QUERY, AGE_IRIS))


def semantic(run):
    """What tracing must never change."""
    details = run.result.details
    return {"shape": run.result.shape, "valid": run.result.valid,
            "serialization": details["serialization"], "report": details["integration_report"],
            "provenance": details["provenance"], "final": details["final_validation"],
            "failures": details["failures"], "operational": details["operational_failures"],
            "routing": [{k: v for k, v in e.items() if k != "duration_ms"} for e in details["execution_trace"]["events"]],
            "calls": run.calls()}


def steps_of(trace, cid=None, node=None):
    return [s for s in trace["steps"] if (cid is None or s["constraint_id"] == cid)
            and (node is None or s["technical_node"] == node)]


def files_under(path):
    return sorted(os.path.relpath(os.path.join(d, f), path) for d, _, fs in os.walk(path) for f in fs)


def supplementary_tracing():
    """The request's supplementary values in a trace: their number at SUMMARY, the values at FULL, and at
    FULL the grounder's input as it was listed; nothing when the request has none."""
    import dataclasses
    from text2shacl.workflows import SupplementaryValue

    values = (SupplementaryValue("http://vocab.example.org/status/active", "IRI"), SupplementaryValue("A-17"))

    def run_with(level, supplied):
        run = Run(CORE)
        if supplied:
            run.request = dataclasses.replace(run.request, supplementary_values=values)
        return go(run, level, output_dir=os.path.join(TMP, f"supplementary-{level.lower()}-{int(supplied)}"))

    full, summary, plain = run_with("FULL", True), run_with("SUMMARY", True), run_with("FULL", False)
    grounder = steps_of(full.trace, node="ground")[0]
    check("FULL: the run input lists the supplementary values; the grounder's input lists them under their ids",
          full.trace["run"]["input"]["supplementary_values"]
          == [{"value": "http://vocab.example.org/status/active", "rdf_term_kind": "IRI", "datatype": None},
              {"value": "A-17", "rdf_term_kind": "AMBIGUOUS", "datatype": None}]
          and [v["id"] for v in grounder["input"]["supplementary_values"]] == ["SV1", "SV2"])
    check("SUMMARY: only their number in the run input, not the values",
          summary.trace["run"]["input"]["supplementary_value_count"] == 2
          and "supplementary_values" not in summary.trace["run"]["input"]
          and "A-17" not in json.dumps(summary.trace))
    check("a request without supplementary values: no such key anywhere in its trace",
          "supplementary" not in json.dumps(plain.trace))


def main():
    # -- the conceptual graph, from the compiled workflow ------------------------------------------------------
    system = FullWorkflow(models={"default": None})
    graph = system.describe_execution_graph()
    drawable = system._graph.get_graph()
    agents = [a["agent_id"] for a in graph["agents"]]
    check("the ontology-grounded graph has its 16 conceptual agents, in pipeline order (the HITL draft fallback "
          "last, outside the normal path)",
          agents == ["requirement_decomposer", "ontology_linker", "ontology_target_selector", "ontology_context",
                     "semantic_grounder",
                     "constraint_planner", "core_generator", "sparql_generator",
                     "direct_sparql_synthesizer", "constraint_validator", "constraint_critic", "corrector",
                     "integrator", "serializer", "final_document_validator", "hitl_draft_fallback"])
    check("its technical topology is the compiled graph's: the same nodes and edges, nothing added",
          {n["id"] for n in graph["technical"]["nodes"]} == set(drawable.nodes) - {"__start__", "__end__"}
          and {(e["source"], e["target"], e["conditional"]) for e in graph["technical"]["edges"]}
          == {(e.source, e.target, bool(e.conditional)) for e in drawable.edges})
    by_agent = {a["agent_id"]: a for a in graph["agents"]}
    check("validate and revalidate_corrected collapse into constraint_validator (VALIDATE, REVALIDATE_CORRECTED)",
          by_agent["constraint_validator"]["technical_nodes"] == ["validate", "revalidate_corrected"]
          and by_agent["constraint_validator"]["actions"] == ["VALIDATE", "REVALIDATE_CORRECTED"])
    check("initial context and the three expansions collapse into ontology_context",
          set(by_agent["ontology_context"]["technical_nodes"]) == {
              "initial_context", "expand_grounding_context",  "expand_direct_context",
              "expand_critic_context"} and by_agent["ontology_context"]["actions"] == ["INITIAL_CONTEXT",
                                                                                     "EXPAND_CONTEXT"])
    check("criticise and the frozen reevaluation are one agent, constraint_critic (LLM)",
          by_agent["constraint_critic"]["technical_nodes"] == ["criticise", "reevaluate_corrected_critiques"]
          and by_agent["constraint_critic"]["agent_type"] == "LLM")
    technical = {n["id"]: n for n in graph["technical"]["nodes"]}
    check("finalize is hidden: no agent, not visual, no conceptual edge through it",
          technical["finalize"]["visual"] is False and technical["finalize"]["agent_id"] is None
          and not any("finalize" in pair for e in graph["edges"] for pair in e["technical_edges"]))
    edges = {(e["source"], e["target"]): e for e in graph["edges"]}
    check("loops kept as edges both ways, never as extra nodes: grounder <-> context, critic <-> context",
          edges[("semantic_grounder", "ontology_context")]["loop"] and edges[("ontology_context",
                                                                              "semantic_grounder")]["loop"]
          and edges[("constraint_critic", "ontology_context")]["loop"] and len(agents) == 16)
    check("correction route: critic -> corrector -> validator, validator -> critic (both visits of each)",
          {("constraint_critic", "corrector"), ("corrector", "constraint_validator"),
           ("constraint_validator", "constraint_critic")} <= set(edges))
    real = {(e.source, e.target) for e in drawable.edges}
    hidden = {n["id"] for n in graph["technical"]["nodes"] if not n["visual"]}

    def through_hidden(source, target):
        """A real transition, or one through hidden (orchestration) nodes only."""
        frontier, seen = [source], set()
        while frontier:
            node = frontier.pop()
            for s_, t_ in real:
                if s_ == node and t_ == target:
                    return True
                if s_ == node and t_ in hidden and t_ not in seen:
                    seen.add(t_)
                    frontier.append(t_)
        return False

    check("no self-edge; every conceptual edge stands for real workflow transitions (direct, or through the hidden "
          "orchestration node fallback_routes)",
          all(s != t for s, t in edges)
          and all(through_hidden(*pair) for e in graph["edges"] for pair in e["technical_edges"])
          and technical["fallback_routes"]["visual"] is False and technical["fallback_routes"]["agent_id"] is None)
    check("unvisited routes stay in the graph: SPARQL generator, synthesizers and corrector are agents",
          {"sparql_generator",  "direct_sparql_synthesizer", "corrector"} <= set(agents)
          and graph["entry_agents"] == ["requirement_decomposer"])
    other = FullWorkflow(models={"default": None},
                                             trace_config=TraceConfig(level="FULL", output_dir=TMP))
    check("stable: another instance (and another trace level) gives the same description and hash",
          other.describe_execution_graph() == graph and graph_sha256(other.describe_execution_graph())
          == graph_sha256(graph) and json.loads(json.dumps(graph)) == graph)
    changed = dict(system_module.NODE_SPECS, finalize=NodeSpec("integrator", "FINALIZE", ExecutionKind.SYSTEM))
    redrawn = describe_graph("full", "x", list(drawable.nodes),
                             [(e.source, e.target, bool(e.conditional)) for e in drawable.edges], changed,
                             system_module.AGENT_SPECS)
    check("the hash identifies the architecture: other node metadata, another hash",
          graph_sha256(redrawn) != graph_sha256(graph))
    try:
        describe_graph("x", "x", ["a", "b"], [("a", "b", False)], {"a": system_module.NODE_SPECS["plan"]},
                       system_module.AGENT_SPECS)
        refused = False
    except ValueError:
        refused = True
    check("a technical node without metadata is refused, not guessed", refused)

    # -- levels -------------------------------------------------------------------------------------------------
    check("TraceConfig: OFF by default, no model IO; an unknown level is refused",
          TraceConfig().level is TraceLevel.OFF and not TraceConfig().enabled and not TraceConfig().capture_model_io)
    try:
        TraceConfig(level="VERBOSE")
        refused = False
    except ValueError:
        refused = True
    check("... TraceConfig(level='VERBOSE') -> ValueError", refused)

    off_dir = os.path.join(TMP, "off-only")
    off = go(Run(CORE), "OFF", output_dir=off_dir)
    check("OFF: no directory, no file; details unchanged (no 'trace' key), the light execution_trace kept",
          not os.path.exists(off_dir) and "trace" not in off.result.details
          and off.result.details["execution_trace"]["events"])
    summary = go(Run(CORE), "SUMMARY")
    full = go(Run(CORE), "FULL")
    full_io = go(Run(CORE), "FULL", model_io=True)
    check("SUMMARY: summary fields only, no artifacts, no model_io; a trace file and graph.json",
          all(trace_fields(s, SUMMARY_FIELDS) for s in summary.trace["steps"])
          and files_under(summary.directory) == sorted(["graph.json", os.path.basename(
              summary.result.details["trace"]["path"])]))
    strip = lambda steps: [{k: v for k, v in s.items() if k not in ("duration_ms",)} for s in steps]  # noqa: E731
    check("FULL is a superset of SUMMARY: the same steps, every summary field equal, plus input/output/...",
          all(trace_fields(s, FULL_FIELDS) for s in full.trace["steps"])
          and strip([summary_step(s) for s in full.trace["steps"]]) == strip(summary.trace["steps"]))
    check("FULL without model IO: artifacts/ and inputs/ but no model_io/; attempts carry no model_io_ref",
          os.path.isdir(os.path.join(full.directory, "artifacts")) and not os.path.exists(
              os.path.join(full.directory, "model_io"))
          and all("model_io_ref" not in a for s in full.trace["steps"] for a in s["attempts"]))
    io_files = [f for f in files_under(full_io.directory) if f.startswith("model_io")]
    record = json.load(open(os.path.join(full_io.directory, io_files[0])))
    check(f"FULL with capture_model_io: model_io/ with one file per model call ({len(io_files)}), referenced by "
          "its attempt, holding the exact messages and the raw response",
          len(io_files) == 3 and sorted(io_files) == sorted(a["model_io_ref"] for s in full_io.trace["steps"]
                                                            for a in s["attempts"])
          and record["messages"] and record["response"]["content"] and re.fullmatch(r"model_io/S\d{6}-attempt1\.json",
                                                                                     "model_io/" + io_files[0][9:]))
    check("the prompt is not duplicated: the trace holds only references to model_io",
          "messages" not in json.dumps(full_io.trace["steps"]))

    # -- semantic invariance ---------------------------------------------------------------------------------------
    runs = {level: semantic(go(Run(CORE, SPARQL, DIRECT).script("direct_synthesizer", direct(EXISTS_QUERY, "C3"))
                               .script("critic_cases", cases("C3")).script("critic_review", review("C3")),
                               level, model_io=level == "FULL"))
            for level in ("OFF", "SUMMARY", "FULL")}
    check("OFF, SUMMARY and FULL (with model IO): the same Turtle, validity, digest, byte hash, report, "
          "provenance, failures and routing",
          runs["OFF"] == runs["SUMMARY"] == runs["FULL"] and runs["OFF"]["valid"])
    check("tracing adds no model call: the same counts per role at every level",
          runs["OFF"]["calls"] == runs["FULL"]["calls"] == {"decomposer": 1, SELECTOR_ROLE: 3, "grounder": 3,
                                                             "direct_synthesizer": 1, "critic_cases": 1,
                                                             "critic_review": 1})

    # -- FULL content of a Core route --------------------------------------------------------------------------------
    trace = full.trace
    step = {s["technical_node"]: s for s in trace["steps"]}
    decomposition = step["decompose"]
    check("Decomposer: the requirement in, each constraint with its exact text and operator out",
          decomposition["input"]["requirement"] == CORE["text"]
          and decomposition["output"]["constraints"][0]["text"] == CORE["text"]
          and decomposition["output"]["constraints"][0]["logical_operator"] is None
          and decomposition["agent_id"] == "requirement_decomposer" and decomposition["llm_calls"] == 1)
    linking = step["link_ontology"]
    check("OntologyLinker: the constraint's id and text in; its mentions, link decisions and links out",
          linking["input"] == {"constraint_id": "C1", "scope_text": CORE["text"]}
          and [m["text"] for m in linking["output"]["mentions"]] == ["Book", "author"]
          and [d["uri"] for d in linking["output"]["decisions"]] == [EX + "Book", EX + "author"])
    selection = step["select_ontology_target"]
    check("OntologyTargetSelector: the selection's structure only (selected, source, kind, method), one model call",
          selection["output"]["selection"] == {"selected": True, "source": "link", "target_kind": "CLASS",
                                               "decided_by": "model_selection"}
          and selection["decision"]["type"] == "ONTOLOGY_TARGET_SELECTION" and selection["llm_calls"] == 1)
    context = step["initial_context"]
    check("OntologyContext: the linking and the target selection in, facts out with id, subject, predicate and "
          "object",
          context["output"]["status"] == "READY" and context["output"]["facts"]
          and {"fact_id", "subject", "predicate", "object", "kind"} <= set(context["output"]["facts"][0])
          and context["input"]["linking"]["mentions"][0]["uri"] == EX + "Book"
          and context["input"]["target_selection"]["target"] == {"kind": "CLASS", "uri": EX + "Book"})
    grounding = step["ground"]
    check("Grounder: constraint, target, context facts in; the complete SemanticConstraint out; GROUNDING decision",
          grounding["input"]["context"]["facts"] == context["output"]["facts"]
          and grounding["output"]["semantic_constraint"]["expression"]["kind"] == "CARDINALITY"
          and grounding["decision"] == {"type": "GROUNDING", "selected": "GROUNDED", "reason": None})
    plan = step["plan"]
    check("Planner: the SemanticConstraint in; CORE with its reasons out",
          plan["input"]["semantic_constraint"] == grounding["output"]["semantic_constraint"]
          and plan["decision"]["selected"] == "CORE" and "selected_core" in plan["decision"]["reasons"])
    generation = step["generate_core"]
    artifact_file = next(a for a in generation["artifacts"] if a["kind"] == "artifact")
    turtle = open(os.path.join(full.directory, artifact_file["path"]), encoding="utf-8").read()
    check("CoreGenerator: mode, root, shape nodes, triple count, graph digest; the artifact filed as Turtle (sha256)",
          generation["output"]["generation_mode"] == "COMPILED_CORE"
          and generation["output"]["root_shape_iri"].endswith("R1-C1") and generation["output"]["shape_nodes"]
          and generation["output"]["triple_count"] == len(Graph().parse(data=turtle, format="turtle"))
          and len(generation["output"]["graph_digest"]) == 64
          and artifact_file["sha256"] == __import__("hashlib").sha256(turtle.encode("utf-8")).hexdigest())
    validation = step["validate"]
    check("Validator: VALID, COMPILED_FROM_IR, every layer readable without re-running anything",
          validation["decision"]["selected"] == "VALID" and validation["decision"]["assurance"]
          == "COMPILED_FROM_IR"
          and validation["output"]["layers"] == {"RDF_STRUCTURE": "PASS", "SHACL_META": "PASS",
                                                 "PLAN_CONSISTENCY": "PASS", "IRI_SAFETY": "PASS",
                                                 "PROVENANCE": "PASS"})
    critique = step["criticise"]
    check("Critic on a Core artifact: NOT_APPLICABLE, llm_used false, no model call",
          critique["outcome"] == "NOT_APPLICABLE" and critique["llm_used"] is False and critique["llm_calls"] == 0
          and critique["input"]["eligibility"] == "compiled_from_ir")
    integration, serialization, final = step["integrate"], step["serialize"], step["validate_document"]
    document = next(a for a in serialization["artifacts"] if a["kind"] == "document")
    check("Integrator, Serializer, FinalValidator: global steps (no single constraint) with their results; the "
          "document filed, its sha256 the byte_sha256",
          integration["constraint_id"] is None and integration["constraint_ids"] == ["C1"]
          and integration["output"]["report"]["integrated_constraints"] == 1
          and document["sha256"] == full.result.details["serialization"]["byte_sha256"]
          and final["output"]["can_emit"] is True and final["output"]["layers"]["RDF_ROUNDTRIP"] == "PASS")
    check("deterministic steps say llm_used false; the run names the ontology by hash and keeps it once",
          all(s["llm_used"] is False for s in trace["steps"] if s["agent_id"] in (
              "ontology_context", "constraint_planner", "core_generator", "constraint_validator", "integrator"))
          and trace["run"]["input"]["ontology"]["ref"] == "inputs/ontology.ttl"
          and os.path.isfile(os.path.join(full.directory, "inputs", "ontology.ttl"))
          and "owl:Class" not in json.dumps(trace["steps"]))
    check("content, not only ids: every local step carries its constraint's id and text — but the target "
          "selection's, which records its structure only",
          all(s["references"]["constraint"]["text"] == CORE["text"] for s in trace["steps"]
              if s["constraint_id"] and s["technical_node"] != "select_ontology_target")
          and step["select_ontology_target"]["references"] == {})
    check("every trace is plain JSON, and the trace file keeps non-ASCII text as is",
          json.loads(json.dumps(trace)) == trace)

    # -- loops and corrections -----------------------------------------------------------------------------------------
    # A hierarchy deeper than the initial retrieval reaches, so the expansion brings new facts. The question
    # is about an authorized term (ex:Book, HIERARCHY); the Initial Context holds Book's direct subclass only, the
    # expansion walks two levels down.
    deep = ONTOLOGY + """ex:Novel a owl:Class ; rdfs:label "Novel" ; rdfs:subClassOf ex:Book .
ex:ShortNovel a owl:Class ; rdfs:label "Short novel" ; rdfs:subClassOf ex:Novel .
"""
    loop = go(Run(CORE, ontology=deep, grounder=[more_context(["Book"], 2)("C1"), CORE["ground"]("C1")]), "FULL")
    c1 = [(s["technical_node"], s["agent_id"], s["action"], s["outcome"], s["round"]) for s in
          steps_of(loop.trace, "C1") if s["technical_node"] in ("ground", "expand_grounding_context")]
    check("context loop: Grounder RETRIEVE -> OntologyContext EXPAND_CONTEXT (round 1) -> Grounder GROUNDED",
          c1 == [("ground", "semantic_grounder", "GROUND", "RETRIEVE_MORE_CONTEXT", 0),
                 ("expand_grounding_context", "ontology_context", "EXPAND_CONTEXT", "expanded", 1),
                 ("ground", "semantic_grounder", "GROUND", "GROUNDED", 1)])
    retrieve, expansion, regrounded = [s for s in steps_of(loop.trace, "C1")
                                       if s["technical_node"] in ("ground", "expand_grounding_context")]
    check("... causally chained (each step's parent is the one before), the expansion with its request, "
          "fingerprint, new facts and the old ones preserved",
          expansion["parent_step_ids"] == [retrieve["step_id"]] and regrounded["parent_step_ids"]
          == [expansion["step_id"]] and expansion["execution_kind"] == "CONTEXT_EXPANSION"
          and expansion["input"]["fingerprint"] and expansion["output"]["existing_facts_preserved"] is True
          and {"fact_id": expansion["output"]["new_facts"][0]["fact_id"], "subject": "http://example.org/lib#ShortNovel",
               "object": "http://example.org/lib#Novel", "kind": "SUBCLASS_OF"}.items()
          <= expansion["output"]["new_facts"][0].items())

    flow = go(correction_run(), "FULL")
    sequence = [(s["technical_node"], s["agent_id"], s["action"]) for s in steps_of(flow.trace, "C1")
                if s["technical_node"] in ("direct_synthesis", "validate", "criticise", "correct",
                                           "revalidate_corrected", "reevaluate_corrected_critiques")]
    check("correction flow: Direct, Validator VALIDATE, Critic CRITIQUE, Corrector, Validator REVALIDATE_CORRECTED, "
          "Critic FROZEN_REEVALUATION — Validator and Critic each one agent",
          sequence == [("direct_synthesis", "direct_sparql_synthesizer", "SYNTHESIZE_FROM_REQUIREMENT"),
                       ("validate", "constraint_validator", "VALIDATE"),
                       ("criticise", "constraint_critic", "CRITIQUE"), ("correct", "corrector", "CORRECT"),
                       ("revalidate_corrected", "constraint_validator", "REVALIDATE_CORRECTED"),
                       ("reevaluate_corrected_critiques", "constraint_critic", "FROZEN_REEVALUATION")])
    by_node = {s["technical_node"]: s for s in steps_of(flow.trace, "C1")}
    frozen, corrector, critic = (by_node[n] for n in ("reevaluate_corrected_critiques", "correct", "criticise"))
    check("the frozen reevaluation: DETERMINISTIC_REEVALUATION, llm_used false, 0 calls, APPROVED; "
          "the critic before it: 2 calls, REJECTED IMPLEMENTATION_DEFECT",
          (frozen["execution_kind"], frozen["llm_used"], frozen["llm_calls"], frozen["outcome"])
          == ("DETERMINISTIC_REEVALUATION", False, 0, "APPROVED")
          and (critic["llm_calls"], critic["decision"]["selected"], critic["decision"]["category"])
          == (2, "REJECTED", "IMPLEMENTATION_DEFECT"))
    check("Corrector: eligibility FROM_REQUIREMENT, original and corrected query hashes differ, addressed cases kept",
          corrector["input"]["eligibility"]["route"] == "FROM_REQUIREMENT"
          and corrector["output"]["artifact"]["query_sha256"] != corrector["input"]["original_query_sha256"]
          and corrector["output"]["trace"]["addressed_case_ids"])
    revalidation = by_node["revalidate_corrected"]
    check("FULL shows the correction's authority and cause: the corrector's input holds the decided meaning and the "
          "validation and critique that motivated it; its trace the meaning's hash and motivation; the corrected "
          "artifact was revalidated (the validator's input marks it corrected, with its query hash)",
          corrector["input"]["decided_meaning"]["expression"]["kind"] == "COMPLEX_CONDITION"
          and corrector["input"]["validation"]["status"] == "VALID"
          and corrector["input"]["critique"]["category"] == "IMPLEMENTATION_DEFECT"
          and len(corrector["output"]["trace"]["decided_meaning_sha256"]) == 64
          and corrector["output"]["trace"]["motivated_by"]["critique_category"] == "IMPLEMENTATION_DEFECT"
          and revalidation["input"]["corrected"] is True
          and revalidation["input"]["artifact"]["query_sha256"] == corrector["output"]["artifact"]["query_sha256"])
    summary = go(correction_run(), "SUMMARY")
    check("SUMMARY keeps no correction payload: no decided meaning, no input/output content",
          "condition_text" not in json.dumps(summary.trace)
          and all("input" not in s for s in summary.trace["steps"]))
    forall = {**INTERPRETATION, "quantification": [{"role": "author_age", "kind": "FORALL", "n": None,
                                                    "detail": None}]}
    mismatch = review("C1", QUANTIFICATION=axis("QUANTIFICATION", "MISMATCH", detail="every author, not one"))
    rereviewed = go(Run(DIRECT).script("direct_synthesizer", {**direct(UNIVERSAL_QUERY, "C1"), "interpretation": forall})
                    .script("critic_cases", cases("C1")).script("critic_review", mismatch, review("C1"))
                    .script("corrector", correction(EXISTS_QUERY, AGE_IRIS, INTERPRETATION)), "FULL")
    again = steps_of(rereviewed.trace, "C1", "reevaluate_corrected_critiques")[0]
    check("after a SEMANTIC_MISMATCH repair, FULL shows the critic's re-review: one model call, the corrected "
          "interpretation and the same decided meaning as input, APPROVED",
          again["llm_calls"] == 1 and again["input"]["rereview_after_correction"] is True
          and again["input"]["interpretation"] == INTERPRETATION
          and again["input"]["decided_meaning"]["expression"]["kind"] == "COMPLEX_CONDITION"
          and again["outcome"] == "APPROVED")

    # -- what ran, as it ran: a model re-review is never filed as a deterministic reevaluation ------------------
    frozen = steps_of(flow.trace, "C1", "reevaluate_corrected_critiques")[0]
    check("8. the code-only reevaluation (after an IMPLEMENTATION_DEFECT): FROZEN_REEVALUATION, "
          "DETERMINISTIC_REEVALUATION, llm_calls 0",
          (frozen["action"], frozen["execution_kind"], frozen["llm_calls"], frozen["llm_used"])
          == ("FROZEN_REEVALUATION", "DETERMINISTIC_REEVALUATION", 0, False))
    check("9.-10. the re-review with a model (after a SEMANTIC_MISMATCH repair): constraint_critic, "
          "SEMANTIC_REREVIEW, an AGENT_CALL (never DETERMINISTIC_REEVALUATION), llm_calls 1 — FULL lists the call "
          "(the review role) and why (rereview_reason)",
          (again["agent_id"], again["action"], again["execution_kind"], again["llm_calls"], again["llm_used"])
          == ("constraint_critic", "SEMANTIC_REREVIEW", "AGENT_CALL", 1, True)
          and [a["role"] for a in again["attempts"]] == ["critic_review"]
          and again["input"]["rereview_reason"] == "SEMANTIC_MISMATCH")
    author_only = f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{EX}author> ?a . }} }}"
    author_only_meaning = {**INTERPRETATION, "path_bindings": [INTERPRETATION["path_bindings"][0]],
                           "quantification": [{"role": "author", "kind": "EXISTS", "n": None, "detail": None}],
                           "existence_conditions": [{"role": "author", "requirement": "MUST_EXIST", "detail": None}]}

    def terms_run():
        return Run(DIRECT).script("direct_synthesizer", {**direct(author_only, "C1"), "used_iris": [EX + "author"],
                                                         "interpretation": author_only_meaning}) \
            .script("corrector", correction(EXISTS_QUERY, AGE_IRIS, INTERPRETATION)) \
            .script("critic_cases", cases("C1")).script("critic_review", review("C1"))

    terms = go(terms_run(), "FULL")
    first = steps_of(terms.trace, "C1", "reevaluate_corrected_critiques")[0]
    check("... after a repair of the decided terms the first critique runs there: SEMANTIC_REREVIEW, AGENT_CALL, "
          "llm_calls 2 (cases and review), rereview_reason DECIDED_TERMS, APPROVED",
          terms.result.valid and (first["action"], first["execution_kind"], first["llm_calls"])
          == ("SEMANTIC_REREVIEW", "AGENT_CALL", 2)
          and [a["role"] for a in first["attempts"]] == ["critic_cases", "critic_review"]
          and first["input"]["rereview_reason"] == "DECIDED_TERMS" and first["outcome"] == "APPROVED")
    quiet = go(Run(DIRECT).script("direct_synthesizer", {**direct(UNIVERSAL_QUERY, "C1"), "interpretation": forall})
               .script("critic_cases", cases("C1")).script("critic_review", mismatch, review("C1"))
               .script("corrector", correction(EXISTS_QUERY, AGE_IRIS, INTERPRETATION)), "SUMMARY")
    brief = steps_of(quiet.trace, "C1", "reevaluate_corrected_critiques")[0]
    check("11. SUMMARY records the re-review (SEMANTIC_REREVIEW, AGENT_CALL, llm_calls 1) with summary fields only: "
          "no input, attempts or model IO, no model_io/ files",
          (brief["action"], brief["execution_kind"], brief["llm_calls"]) == ("SEMANTIC_REREVIEW", "AGENT_CALL", 1)
          and trace_fields(brief, SUMMARY_FIELDS) and "attempts" not in brief and "input" not in brief
          and not os.path.exists(os.path.join(quiet.directory, "model_io"))
          and INTERPRETATION["semantic_summary"] not in json.dumps(quiet.trace))
    untraced = go(terms_run(), "OFF")
    check("12. OFF: the same re-review runs (the run is valid), and nothing is traced: no trace file, no model IO",
          untraced.result.valid and untraced.trace is None and untraced.directory is None
          and not (untraced.result.details.get("trace") or {}).get("path"))
    every = [s for t in (flow.trace, rereviewed.trace, terms.trace, quiet.trace) for s in t["steps"]]
    check(f"DETERMINISTIC_REEVALUATION never hides a model call: over {len(every)} steps, every step of a no-model "
          f"kind has llm_calls 0, and every step with llm_calls > 0 is an agent call",
          all(s["llm_calls"] == 0 for s in every
              if s["execution_kind"] in ("DETERMINISTIC_REEVALUATION", "CONTEXT_EXPANSION", "SYSTEM"))
          and all(s["execution_kind"] in ("AGENT_CALL", "GLOBAL_AGENT_CALL") for s in every if s["llm_calls"]))
    graph = FullWorkflow(models={"default": None}).describe_execution_graph()
    critic_agent = next(a for a in graph["agents"] if a["agent_id"] == "constraint_critic")
    node = next(n for n in graph["technical"]["nodes"] if n["id"] == "reevaluate_corrected_critiques")
    check("the graph declares it: constraint_critic's actions include SEMANTIC_REREVIEW; the node keeps its "
          "default (FROZEN_REEVALUATION, DETERMINISTIC_REEVALUATION) and lists its variant (an AGENT_CALL)",
          critic_agent["actions"] == ["CRITIQUE", "FROZEN_REEVALUATION", "SEMANTIC_REREVIEW"]
          and (node["action"], node["execution_kind"]) == ("FROZEN_REEVALUATION", "DETERMINISTIC_REEVALUATION")
          and node["variants"] == [{"action": "SEMANTIC_REREVIEW", "execution_kind": "AGENT_CALL"}])

    # -- error paths ---------------------------------------------------------------------------------------------------
    failing = Run(CORE)
    failing.models["decomposer"].replies[0] = ConnectionError("endpoint down")
    failing = go(failing, "FULL")
    last = failing.trace["steps"][-1]
    check("a system error: the trace is written, ends with a SYSTEM step naming it, run status system_error",
          failing.trace["run"]["status"] == "system_error" and last["execution_kind"] == "SYSTEM"
          and last["error"]["type"] == "backend" and last["error"]["scope"] == "RUN"
          and [s["technical_node"] for s in failing.trace["steps"]] == ["decompose", "finalize"])
    broken = go(Run(CORE, options={"generation": {"shape_namespace": "http://example.org/shapes/",
                                                  "prefixes": "@prefix broken"}}), "SUMMARY")
    check("an invalid configuration: a minimal trace with the configure step and its error",
          [(s["technical_node"], s["outcome"], s["error"]["type"]) for s in broken.trace["steps"]]
          == [("configure", "system_error", "invalid_configuration")])
    isolated = Run(CORE, CORE, grounder=[CORE["ground"]("C2")])
    isolated.models[SELECTOR_ROLE].replies.append(ConnectionError("down"))
    isolated = go(isolated, "FULL")
    stopped = steps_of(isolated.trace, "C1", "select_ontology_target")[0]
    check("an operational failure: the step's error is scoped to its constraint; the others go on",
          stopped["error"] == {"type": "runner_failure", "message": None, "scope": "CONSTRAINT"}
          and steps_of(isolated.trace, "C2", "select_ontology_target")[0]["outcome"] == "selected")
    critic_retrieve = {"status": "RETRIEVE_MORE_CONTEXT", "constraint_id": "C1",
                       "retrieval_request": {"additional_anchor_iris": ["http://example.org/lib#author"],
                                             "requested_max_hops": 1, "reason_code": "missing_relation_context",
                                             "context_needs": ["PROPERTY_SCHEMA"], "detail": None}}
    exhausted = go(Run(DIRECT).script("direct_synthesizer", direct(EXISTS_QUERY, "C1"))
                   .script("critic_cases", critic_retrieve, copy.deepcopy(critic_retrieve), copy.deepcopy(critic_retrieve),
                           copy.deepcopy(critic_retrieve)), "FULL")
    refused = steps_of(exhausted.trace, "C1", "expand_critic_context")[-1]
    final = steps_of(exhausted.trace, "C1", "criticise")[-1]
    check("a repeated context request: an EXPAND_CONTEXT step granting the final attempt, with its reason; the "
          "final critique step follows",
          refused["outcome"] == "final_attempt" and refused["error"]["message"] == "context_request_repeated"
          and refused["decision"]["selected"] == "final_attempt" and final["outcome"] == "REJECTED")

    # -- persistence and naming ------------------------------------------------------------------------------------------
    named = go(Run(CORE), "SUMMARY", run_id="8b9d1e2c-1111-4222-8333-444455556666",
               output_dir=os.path.join(TMP, "naming"))
    directory, trace_file = os.path.split(named.result.details["trace"]["path"])
    check("run directory <timestamp>__<system>__<runid8>, trace file <timestamp>__trace.json, no colon",
          re.fullmatch(STAMP + r"__full__8b9d1e2c", os.path.basename(directory))
          and re.fullmatch(STAMP + r"__trace\.json", trace_file) and ":" not in directory + trace_file
          and trace_file.split("__")[0] == os.path.basename(directory).split("__")[0])
    check("the full UUID and the ISO timestamps stay in the JSON (UTC, Z)",
          named.trace["run"]["run_id"] == "8b9d1e2c-1111-4222-8333-444455556666"
          and re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z", named.trace["run"]["started_at"])
          and named.trace["run"]["finished_at"] >= named.trace["run"]["started_at"])
    check("filename_timestamp: YYYY-MM-DD_HH-MM-SS-fffZ", re.fullmatch(STAMP, filename_timestamp(utc_now())))
    # Trace schema 1.1 (attempts[].accepted is the attempt's own disposition, never an adjacency).
    check("versions and the graph: schema 1.1 / 1.0, graph_sha256 = sha256 of the graph.json written beside it",
          named.trace["trace_schema_version"] == "1.1" and named.trace["graph_schema_version"] == "1.0"
          and named.trace["run"]["graph_sha256"] == graph_sha256(json.load(open(os.path.join(directory,
                                                                                               "graph.json")))))
    check("atomic writes leave no temporary file", not any(".tmp-" in f for f in files_under(TMP)))
    blocker = os.path.join(TMP, "a-file")
    open(blocker, "w").close()
    blocked = go(Run(CORE), "FULL", output_dir=blocker)
    check("a trace that cannot be written: the same valid result, the error reported, no exception",
          blocked.result.valid and blocked.result.details["trace"]["path"] is None
          and blocked.result.details["trace"]["persistence_error"] and blocked.result.shape == off.result.shape)

    # -- a batch of rules ------------------------------------------------------------------------------------------------
    def batch(level):
        config = TraceConfig(level=level, output_dir=os.path.join(TMP, f"batch-{level.lower()}"))
        session_system = FullWorkflow(models={"default": None})
        session = BatchTraceSession(config, system_id=session_system.name,
                                    graph=session_system.describe_execution_graph(),
                                    configuration=session_system.config.as_dict(), batch_input={"rules": 3},
                                    inputs={"ontology": ("ontology.ttl", "the ontology")})
        rules = [Run(CORE, number="R-A"), Run(CORE, SPARQL, number="R-B"), Run(SPARQL, number="R-C")]
        for index, rule in enumerate(rules, 1):
            rule.system = FullWorkflow(models=rule.models,
                                                           trace_config=session.rule_config(index))
            rule.result = rule.system.generate(rule.request)
            session.record_rule(index, number=rule.request.constraint_number, title="", text=rule.text,
                                trace=rule.result.details["trace"], status="valid" if rule.result.valid else "invalid")
        session.finish({"rules": 3})
        return session, rules

    session, rules = batch("FULL")
    manifest = json.load(open(session.path))
    tree = files_under(session.directory)
    traces = [f for f in tree if f.endswith("__trace.json")]
    check("a batch of 3 rules: 1 manifest, 1 graph.json at its root, 3 rule traces under rules/..",
          [f for f in tree if f.endswith("__batch.json")] == [os.path.basename(session.path)]
          and [f for f in tree if f.endswith("graph.json")] == ["graph.json"]
          and [t.split(os.sep)[:2] for t in traces] == [["rules", "R001"], ["rules", "R002"], ["rules", "R003"]]
          and all(re.fullmatch(STAMP + r"__R00\d__trace\.json", os.path.basename(t)) for t in traces))
    r002 = json.load(open(os.path.join(session.directory, traces[1])))
    check("(two AtomicConstraints) is one trace holding C1 and C2 — no file per constraint",
          {s["constraint_id"] for s in r002["steps"] if s["constraint_id"]} == {"C1", "C2"}
          and not any(re.search(r"C\d", os.path.basename(t)) for t in traces))
    check("rule traces point at the batch graph (../../graph.json, same hash) and the batch's single ontology file",
          r002["run"]["graph_ref"] == "../../graph.json" and r002["run"]["graph_sha256"]
          == manifest["batch"]["graph_sha256"] and r002["run"]["input"]["ontology"]["ref"] == "../../inputs/ontology.ttl"
          and not any(f.startswith(os.path.join("rules", "R002", "inputs")) for f in tree)
          and (r002["run"]["batch_id"], r002["run"]["rule_id"]) == (manifest["batch"]["batch_id"], "R002"))
    check("the manifest is light: per rule its id, text, run_id, start, status and trace_ref — no agent data",
          [r["rule_id"] for r in manifest["rules"]] == ["R001", "R002", "R003"]
          and all(set(r) == {"rule_id", "index", "number", "title", "text", "run_id", "started_at", "status",
                             "trace_ref", "trace_persistence_error"} for r in manifest["rules"])
          and manifest["rules"][1]["trace_ref"] == traces[1] and "steps" not in json.dumps(manifest)
          and re.fullmatch(STAMP + r"__batch__[0-9a-f]{8}", os.path.basename(session.directory)))
    summary_session, _ = batch("SUMMARY")
    summary_traces = [json.load(open(os.path.join(summary_session.directory, f)))
                      for f in files_under(summary_session.directory) if f.endswith("__trace.json")]
    check("batch SUMMARY: every rule trace at summary level; FULL rule traces carry input/output",
          len(summary_traces) == 3 and all(trace_fields(s, SUMMARY_FIELDS) for t in summary_traces for s in t["steps"])
          and all("input" in s for s in r002["steps"]))
    # -- JSON safety ------------------------------------------------------------------------------------------------------
    @dataclasses.dataclass
    class Holder:
        graph: object
        level: object

    values = json_safe({"iri": URIRef("http://x/a"), "bnode": BNode("b1"), "plain": Literal("t"),
                        "typed": Literal("01", datatype=XSD.integer, normalize=False), "lang": Literal("hola", lang="es"),
                        "set": {"b", "a"}, "holder": Holder(Graph(), TraceLevel.FULL), "bytes": b"\xff"})
    check("RDF terms keep their kind (IRI, blank node, plain / typed / language literal, lexical form kept); "
          "graphs, dataclasses, enums, sets and bytes become plain JSON",
          values["iri"] == {"$rdf": "iri", "value": "http://x/a"} and values["bnode"]["$rdf"] == "bnode"
          and values["typed"] == {"$rdf": "literal", "lexical": "01", "datatype": str(XSD.integer), "language": None}
          and values["lang"]["language"] == "es" and values["plain"]["datatype"] is None
          and values["set"] == ["a", "b"] and values["holder"]["graph"] == {"$rdf": "graph", "triple_count": 0}
          and values["holder"]["level"] == "FULL" and json.loads(json.dumps(values)) == values)

    # -- boundaries -------------------------------------------------------------------------------------------------------
    package = os.path.join(SRC, "text2shacl", "workflows")
    offenders = []
    for directory_, _, names in os.walk(package):
        for file in names:
            if not file.endswith(".py"):
                continue
            path = os.path.join(directory_, file)
            tree_ = ast.parse(open(path).read())
            modules = {n.module for n in ast.walk(tree_) if isinstance(n, ast.ImportFrom) and n.module} | {
                a.name for n in ast.walk(tree_) if isinstance(n, ast.Import) for a in n.names}
            if any(m.split(".")[0] == "langgraph" for m in modules) and file != "workflow.py":
                offenders.append(os.path.relpath(path, package))
    check(f"LangGraph only in the systems' system.py files; tracing/ and agents/ never import it ({offenders or 'none'})",
          not offenders)
    writers = []
    root = os.path.join(SRC, "text2shacl")
    for relative in PHASE_COMPONENT_PATHS:
        tree_ = ast.parse(open(os.path.join(root, relative)).read())
        if {getattr(c.func, "id", getattr(c.func, "attr", None)) for c in ast.walk(tree_)
                if isinstance(c, ast.Call)} & {"open", "write_text", "write_bytes", "write_json_atomic"}:
            writers.append(relative)
    check("agents write no file; persistence lives in tracing (and is called by the systems and the batch)",
          not writers)

    supplementary_tracing()
    shutil.rmtree(TMP, ignore_errors=True)
    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
