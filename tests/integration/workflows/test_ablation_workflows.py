"""The ablation workflows: each is full with one part removed, registered under its own name.

Every agent is the real one; only the chat models are scripted (tests.support.workflow). Offline: the requirement
retrieval of without_understanding runs the productive Linker's exact and lexical retrieval over the test ontology,
its stores in a temporary directory, embeddings off.

    python tests/integration/workflows/test_ablation_workflows.py
"""

import json
import os
import tempfile

_ISOLATED = tempfile.TemporaryDirectory(prefix="t2s-ablation-")
for _name in ("TEXT2SHACL_ONTOLOGY_STORE", "TEXT2SHACL_EMBEDDING_CACHE", "TEXT2SHACL_PROVIDER_STATE_DIR"):
    os.environ[_name] = os.path.join(_ISOLATED.name, _name.lower())  # never a shared store
os.environ["TEXT2SHACL_ONTOLOGY_EMBEDDINGS"] = "off"

from tests.support.workflow import (  # noqa: E402
    AGE_IRIS, BOOK, CHECKS, CORE, DIRECT, EX, EXISTS_QUERY, INTERPRETATION, LOAN, ONTOLOGY, SPARQL, UNIVERSAL_QUERY,
    Run, ScriptedModel, cases, check, review)
from text2shacl.config import RunConfigError, parse_run_config  # noqa: E402
from text2shacl.runtime.human_interaction import HITL  # noqa: E402
from text2shacl.workflows import UnknownSystemError, available_systems, create_system, default_system  # noqa: E402
from text2shacl.workflows.full.workflow import FullWorkflow  # noqa: E402
from text2shacl.workflows.ablations import WithoutCorrectionWorkflow, WithoutDecomposerWorkflow  # noqa: E402
from text2shacl.generation.ir_free import IrFreeCorrectorAgent  # noqa: E402
from text2shacl.generation.validation.validator import safety_checks  # noqa: E402
from text2shacl.composition.integrator import ADMITTED_WITHOUT_VALIDATION, IntegratorAgent  # noqa: E402

ABLATIONS = ("without_understanding", "without_decomposer", "without_semantic_ir", "without_correction")
IR_FREE_ROLES = ("ir_free_generator", "constraint_strategy_planner")
VALIDATION_NODES = {"validate", "criticise", "correct", "revalidate_corrected", "reevaluate_corrected_critiques",
                    "validate_profiles", "fallback_routes"}
IR_NODES = {"ground", "resolve_semantic_gaps", "plan", "generate_core", "generate_compiled_sparql", "direct_synthesis"}


def content(message):
    return message["content"] if isinstance(message, dict) else message.content


def sent(messages):
    """The JSON payload of an IR-free call (its "The constraint ..., as JSON:" message; a format retry follows it)."""
    message = next(m for m in messages if content(m).startswith("The constraint"))
    return json.loads(content(message).split("\n", 1)[1])


class AblationRun(Run):
    """``Run`` for a registered workflow: the IR-free roles get scripts of their own; ``linker`` False builds the
    productive Linker (the requirement retrieval of without_understanding)."""

    def __init__(self, name, *kits, linker=True, **kwargs):
        super().__init__(*kits, **kwargs)
        self.name, self.fake_linker = name, linker
        for role in IR_FREE_ROLES:
            self.models[role] = ScriptedModel()
        self.models["grounder"].replies[:] = [] if name in ("without_semantic_ir", "without_understanding") \
            else self.models["grounder"].replies
        if name in ("without_decomposer", "without_understanding"):
            self.models["decomposer"].replies[:] = []

    def go(self):
        factory = {"ontology_linker_runner_factory": self.linker_factory} if self.fake_linker else {}
        self.system = create_system(self.name, None, models=self.models, run_id_factory=lambda: self.run_id,
                                    **factory)
        self.result, self.state = self.system.generate_with_state(self.request)
        return self.result

    def nodes(self):
        return {e["node"] for e in self.events()}


def generated(query, implementation="SPARQL", target=BOOK, interpretation=INTERPRETATION, change=None):
    def reply(messages):
        answer = {"status": "GENERATED", "constraint_id": sent(messages)["constraint_id"],
                  "implementation": implementation, "target_iri": target, "artifact": query,
                  "interpretation": interpretation, "supporting_fact_ids": []}
        if change:
            answer["change_summary"] = change
        return answer
    return reply


def planned(implementation):
    return {"status": "PLANNED", "constraint_id": "C1", "implementation": implementation, "rationale": "the test's"}


# -- registration, selection, interaction mode ---------------------------------------------------------------

def registration():
    check("the six workflows are registered, full the default",
          available_systems() == ("few_shot", "full", "without_correction", "without_decomposer",
                                  "without_semantic_ir", "without_understanding") and default_system() == "full")
    systems = {name: create_system(name, models={"default": object()}) for name in ABLATIONS}
    check("each ablation is its own system: a subclass of full under its own name and label",
          all(isinstance(s, FullWorkflow) and type(s) is not FullWorkflow and s.name == name and s.label
              for name, s in systems.items()))
    try:
        create_system("without_validator")
        unknown = False
    except UnknownSystemError:
        unknown = True
    check("an unknown workflow identifier is refused", unknown)
    refusals = []
    for name in ABLATIONS:
        try:
            create_system(name, models={"default": object()}, interaction_mode=HITL)
            refusals.append(False)
        except ValueError:
            refusals.append(True)
    check("every ablation refuses an interactive (hitl) system explicitly", all(refusals))
    check("full keeps hitl", HITL in FullWorkflow.interaction_modes and create_system("full", interaction_mode=HITL))
    base = {"input": {"constraint": "Every Book must have an author.", "ontology": ONTOLOGY},
            "inference": {"backend": "databricks", "model": "gpt-oss-120b"}}  # never called: models are given
    refused = []
    for name in ABLATIONS:
        config = parse_run_config({**base, "system": {"name": name, "interaction_mode": "hitl"}}, base_dir=".")
        try:
            create_system(name, config, models={"default": object()})
            refused.append(False)
        except RunConfigError as exc:
            refused.append(exc.args and "interaction_mode" in str(exc))
    check("a run configuration asking an ablation for hitl is refused before anything runs (RunConfigError)",
          all(refused))
    config = parse_run_config({**base, "system": {"name": "without_decomposer"}}, base_dir=".")
    system = create_system(config.system.name, config, models={"default": object()})
    check("selected through the run configuration: system.name builds that workflow",
          type(system) is WithoutDecomposerWorkflow)
    import yaml
    from text2shacl.config import load_run_config
    path = os.path.join(_ISOLATED.name, "run.yaml")
    with open(path, "w") as handle:
        yaml.safe_dump(base, handle)
    config = load_run_config(path, overrides={"system.name": "without_correction"})
    check("selected from the command line: text2shacl generate --system overrides system.name",
          config.system.name == "without_correction"
          and type(create_system(config.system.name, config, models={"default": object()}))
          is WithoutCorrectionWorkflow)
    graphs = {name: {n["id"] for n in s.describe_execution_graph()["technical"]["nodes"]}
              for name, s in systems.items()}
    check("without_correction's graph has no Generation validation, critic, corrector or recovery node, and keeps "
          "Understanding, the IR, the compilers, the Direct route and Composition",
          not graphs["without_correction"] & VALIDATION_NODES and IR_NODES <= graphs["without_correction"]
          and {"integrate", "serialize", "validate_document", "decompose"} <= graphs["without_correction"])
    check("without_semantic_ir's graph has no grounder, IR, planner or compiler node; it keeps Understanding up to "
          "the Ontology Context and the validation and correction stage",
          not graphs["without_semantic_ir"] & IR_NODES
          and {"decompose", "link_ontology", "select_ontology_target", "initial_context", "plan_strategy",
               "generate_ir_free"} | (VALIDATION_NODES - {"fallback_routes"}) <= graphs["without_semantic_ir"])
    check("without_understanding's graph has no linking, target selection, context, grounding or IR node",
          not graphs["without_understanding"] & (IR_NODES | {"link_ontology", "select_ontology_target",
                                                              "initial_context", "plan_strategy"})
          and {"retrieve_requirement_context", "generate_ir_free", "validate", "criticise", "correct"}
          <= graphs["without_understanding"])


def deployment():
    """The administrator fixes the deployment's workflow; no request selects it. No HTTP server here
    (the API suites need FastAPI): the settings and the capabilities they publish."""
    from text2shacl.service.settings import DeploymentSettings
    data, shared = (os.path.join(_ISOLATED.name, name) for name in ("service-data", "service-shared"))
    os.makedirs(data, exist_ok=True), os.makedirs(shared, exist_ok=True)
    common = {"data_root": data, "preinstalled": {"store_roots": (shared,)}}
    ablated = DeploymentSettings(workflow="without_semantic_ir", **common)
    check("a deployment may fix an ablation as its workflow; its capabilities publish it, automatic only",
          ablated.capabilities()["workflow"] == "without_semantic_ir"
          and ablated.capabilities()["interaction_modes"] == ["automatic"])
    check("a default deployment runs full, with hitl", DeploymentSettings(**common).capabilities()["workflow"] == "full"
          and DeploymentSettings(**common).capabilities()["interaction_modes"] == ["automatic", "hitl"])
    refusals = []
    for settings in ({"workflow": "few_shot"}, {"demonstrations": {"file": "/admin/demos.json"}},
                     {"workflow": "without_everything"},
                     {"workflow": "few_shot", "demonstrations": {"file": "relative.json"}}):
        try:
            DeploymentSettings(**common, **settings)
            refusals.append(False)
        except ValueError:
            refusals.append(True)
    check("an unknown workflow, few_shot without (absolute, admin) demonstrations, or demonstrations elsewhere are "
          "refused at start", all(refusals))
    from typing import get_args
    from text2shacl.api.schemas import Capabilities
    from text2shacl.service.settings import WorkflowId
    published = set(get_args(Capabilities.model_fields["workflow"].annotation))
    check("the public capabilities can name each registered workflow, and only those; no request field selects one",
          published == set(get_args(WorkflowId)) == set(available_systems()))


# -- without_decomposer ---------------------------------------------------------------------------------------

def without_decomposer():
    full, ablated = Run(CORE), AblationRun("without_decomposer", CORE)
    full.go(), ablated.go()
    constraints = ablated.state["constraints"]
    check("w/o Decomposer: no decomposition call; the requirement is one unit C1 holding its whole text",
          ablated.calls("decomposer") == 0 and len(constraints) == 1 and constraints[0]["constraint_id"] == "C1"
          and constraints[0]["text"] == ablated.text and constraints[0]["origin"] == "WHOLE_REQUIREMENT")
    check("w/o Decomposer, one-constraint requirement: the same document as full (everything after the unit as full)",
          ablated.result.valid and ablated.result.shape == full.result.shape and not ablated.unused())
    identity = ablated.details["workflow"]
    check("the result records the workflow's identity and what it removed",
          identity["id"] == "without_decomposer" and identity["removed"] == ["requirement_decomposer"]
          and identity["interaction_mode"] == "automatic")
    run = AblationRun("without_decomposer", CORE, SPARQL)
    run.models["grounder"].replies[:] = []
    run.go()
    constraints = run.state["constraints"]
    check("w/o Decomposer, two-constraint requirement: still one unit with the whole text — nothing split or dropped",
          len(constraints) == 1 and constraints[0]["text"] == run.text and run.calls("decomposer") == 0)
    outcomes = {e["constraint_id"]: e for e in run.details["integration_report"]["entries"]}
    check("the unit's outcome is decided by full's own mechanisms (recorded, never silently discarded)",
          set(outcomes) == {"C1"} or run.details.get("constraint_execution_failures")
          or run.state.get("constraint_execution_failures") is not None)


# -- without_semantic_ir --------------------------------------------------------------------------------------

def without_semantic_ir():
    run = AblationRun("without_semantic_ir", DIRECT).script("constraint_strategy_planner", planned("SPARQL")) \
        .script("ir_free_generator", generated(EXISTS_QUERY)) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1"))
    result = run.go()
    entry = run.entry("C1")
    check("w/o Semantic IR: planner SPARQL -> generator -> Validator VALID -> Critic APPROVED -> emitted",
          result.valid and entry["approved"] and entry["generation_mode"] == "GENERATED_WITHOUT_IR"
          and not run.unused())
    check("no grounder, IR, compilation or IR planning ran (no grounder call, no plan)",
          run.calls("grounder") == 0 and not run.state.get("semantic_groundings")
          and not run.state.get("constraint_plans") and not run.nodes() & IR_NODES)
    planner_payload = sent(run.models["constraint_strategy_planner"].calls[0])
    check("the planner sees the requirement, its target, its authorized terms and context, the two strategies — no "
          "Semantic IR", planner_payload["requirement"]["text"] == DIRECT["text"]
          and set(planner_payload) == {"allowed_iris", "constraint_id", "context", "requirement", "strategies",
                                       "target", "terms", "user_provided_context"})
    validation = run.state["constraint_validations"][0]
    check("the Validator ran its IR-independent checks, the strategy compliance among them, and found no IR check "
          "to run", validation["status"] == "VALID"
          and "implementation_matches_strategy" in json.dumps(validation))

    run = AblationRun("without_semantic_ir", DIRECT).script("constraint_strategy_planner", planned("CORE")) \
        .script("ir_free_generator", generated(EXISTS_QUERY), generated(EXISTS_QUERY), generated(EXISTS_QUERY))
    result = run.go()
    generation = run.state["ir_free_generation_results"][0]
    check("a generator reply that departs from the planned strategy is refused (strategy_mismatch); nothing is "
          "delivered", generation["status"] == "FAILED" and "strategy_mismatch" in json.dumps(generation)
          and not result.valid and not run.entry("C1")["approved"])

    outside = EXISTS_QUERY.replace(f"<{EX}age>", f"<{EX}startDate>")
    run = AblationRun("without_semantic_ir", DIRECT).script("constraint_strategy_planner", planned("SPARQL")) \
        .script("ir_free_generator", generated(outside), generated(outside), generated(outside))
    result = run.go()
    generation = run.state["ir_free_generation_results"][0]
    check("an IRI outside the constraint's authority is refused (unauthorized_iri): authorization is not weakened",
          generation["status"] == "FAILED" and "unauthorized" in json.dumps(generation) and not result.valid)

    run = AblationRun("without_semantic_ir", DIRECT).script("constraint_strategy_planner", planned("SPARQL")) \
        .script("ir_free_generator", generated(UNIVERSAL_QUERY)) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1"), review("C1")) \
        .script("corrector", generated(EXISTS_QUERY, change="two distinct adult authors, minors allowed"))
    result = run.go()
    entry = run.entry("C1")
    check("the Critic's failing cases reach the IR-free Corrector; the corrected artifact is revalidated and its "
          "frozen cases re-run, phase B asked again; it is approved as corrected",
          result.valid and entry["approved"] and run.calls("corrector") == 1 and run.calls("critic_cases") == 1
          and run.calls("critic_review") == 2
          and entry.get("selection_reason") == "approved_corrected_generated_without_ir"
          and run.state["constraint_corrections"][0]["route"] == "WITHOUT_IR")
    corrector_payload = sent(run.models["corrector"].calls[0])
    check("the Corrector gets the requirement, the current artifact and interpretation, and the critique",
          corrector_payload["requirement"]["text"] == DIRECT["text"]
          and {"current_artifact", "critique", "validation"} <= set(corrector_payload)
          and corrector_payload["current_interpretation"]["semantic_summary"])
    corrector, state = IrFreeCorrectorAgent(None), run.state  # refused before any model call
    refusals = [(corrector({**state, key: [*state[key], state[key][0]]}).get("constraint_correction_error") or {})
                .get("type") for key in ("constraint_validations", "constraint_corrections")]
    check("the IR-free Corrector keeps the Corrector's integrity guards: two validation results or two corrections "
          "for one constraint are refused (duplicate_correction), never one silently chosen",
          refusals == ["duplicate_correction", "duplicate_correction"])


# -- without_understanding ------------------------------------------------------------------------------------

def without_understanding():
    run = AblationRun("without_understanding", DIRECT, linker=False) \
        .script("ir_free_generator", generated(EXISTS_QUERY)) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1"))
    result = run.go()
    check("w/o Understanding: no decomposer, mention extractor, linker, target selector or grounder call; the "
          "generator, Validator and Critic run",
          run.calls("decomposer") == run.calls("ontology_mention_extractor") == run.calls("ontology_linker") == 0
          and run.calls("ontology_target_selector") == run.calls("grounder") == 0
          and result.valid and run.entry("C1")["approved"] and not run.unused())
    payload = sent(run.models["ir_free_generator"].calls[0])
    check("the generator gets the whole requirement, retrieved classes as target candidates (no target decided) and "
          "the retrieved terms as its only domain IRIs",
          payload["requirement"]["text"] == DIRECT["text"] and payload["target"]["fixed"] is False
          and BOOK in {c["iri"] for c in payload["target"]["candidates"]}
          and set(AGE_IRIS[:2]) <= set(payload["allowed_iris"]))
    record = next(e for e in run.events("retrieve_requirement_context"))
    check("the deterministic retrieval is traced with its explicit limits, and its context stays within them",
          record["outcome"] == "READY" and len(run.state["ontology_contexts"][0]["entities"]) <= 100
          and len(run.state["ontology_contexts"][0]["facts"]) <= 200)
    retrieval = run.state["ir_free_authorities"][0].get("retrieval") or {}
    limits = retrieval.get("limits", {})
    check(f"the retrieval record carries its query (the whole requirement) and the decided limits (ABR05: 100 terms, "
          f"100 per channel, 2 hops, 100 entities, 200 facts): {limits}",
          retrieval.get("query") == DIRECT["text"]
          and (limits.get("max_terms"), limits.get("max_hops"), limits.get("max_entities"), limits.get("max_facts"))
          == (100, 2, 100, 200)
          and limits.get("channels", {}).get("mode") == "exact_lexical"
          and limits.get("channels", {}).get("lexical_limit") == 100)
    from text2shacl.understanding.context import initial_retrieval
    check("full's per-constraint Initial Context limits are unchanged (2 hops, 30 entities, 60 facts)",
          (initial_retrieval.CONTEXT_MAX_HOPS, initial_retrieval.CONTEXT_MAX_ENTITIES,
           initial_retrieval.CONTEXT_MAX_FACTS) == (2, 30, 60))
    import dataclasses
    from text2shacl.ontology.retrieval.hybrid import LinkerHybridPolicy
    from text2shacl.understanding.context.requirement_retrieval import requirement_runner

    def fake(lexical_limit, semantic_limit, *, vector_index=None, semantic_index=None, hybrid=None):
        """A Linker runner as requirement_runner reads it: its retrieval policy and its resources."""
        runner = type("Runner", (), {})()
        runner.retrieval = dataclasses.make_dataclass("R", [("lexical_limit", object), ("semantic_limit", object)])(
            lexical_limit, semantic_limit)
        runner.resources = dataclasses.make_dataclass(
            "S", [("vector_index", object), ("semantic_index", object), ("hybrid", object)])(
            vector_index, semantic_index, hybrid)
        return runner

    hybrid = fake(5, None, vector_index=object(), hybrid=LinkerHybridPolicy(candidate_limit=10, depth=50))
    applied = requirement_runner(hybrid)
    check(f"ABF04 hybrid (the benchmark's retrieval): every ranked channel is read to 100 (the depth of 50 raised, no "
          f"lower bound hidden) and the fusion keeps 100; the non-hybrid channel limits are not in effect ({applied})",
          hybrid.resources.hybrid.candidate_limit == 100 and hybrid.resources.hybrid.depth == 100
          and applied == {"mode": "hybrid", "lexical_limit": None, "semantic_limit": None,
                          "hybrid_candidate_limit": 100, "hybrid_depth": 100})
    unlimited = fake(None, None)
    applied = requirement_runner(unlimited)
    check(f"ABF04 exact + lexical: a lexical channel configured without a limit (None) keeps 100 too, never all; no "
          f"semantic channel, no semantic limit ({applied})",
          unlimited.retrieval.lexical_limit == 100 and unlimited.retrieval.semantic_limit is None
          and applied == {"mode": "exact_lexical", "lexical_limit": 100, "semantic_limit": None,
                          "hybrid_candidate_limit": None, "hybrid_depth": None})
    in_run = fake(5, 20, semantic_index=object())
    applied = requirement_runner(in_run)
    check(f"ABF04 exact + lexical + in-run semantic: both scored channels keep 100 ({applied})",
          in_run.retrieval.lexical_limit == 100 and in_run.retrieval.semantic_limit == 100
          and applied == {"mode": "exact_lexical_semantic", "lexical_limit": 100, "semantic_limit": 100,
                          "hybrid_candidate_limit": None, "hybrid_depth": None})

    kept = {t["uri"] for t in retrieval["kept"]}
    domain = {iri for iri in payload["allowed_iris"] if iri.startswith(EX)}
    check("the generator's domain IRIs are exactly the retrieved terms: the retrieval is the authority",
          domain == kept)

    from text2shacl.ontology import parse_ontology_graph
    from text2shacl.understanding.context.requirement_retrieval import requirement_context, requirement_mention
    from text2shacl.workflows.ablations import _RequirementRetriever
    from text2shacl.generation.ir_free import retrieval_authority
    retriever = _RequirementRetriever(run.system.ontology_linker_runner_factory, run.request, "run-limits")
    graph = parse_ontology_graph(run.request.ontology, None)
    whole = retriever({"constraint_id": "C1", "text": DIRECT["text"]}, graph)
    retrieval_run = retriever._runner.retrieve_with_order(requirement_mention("C1", DIRECT["text"]))
    capped = requirement_context("C1", *retrieval_run, graph, max_terms=3, query=DIRECT["text"])
    authority = retrieval_authority("C1", capped, capped.context)
    check("a term ranked beyond the explicit max_terms is neither kept nor authorized, and the omission is recorded",
          len(capped.terms) == 3 and capped.terms == whole.terms[:3] and capped.record["omitted_terms"] > 0
          and set(authority["terms"]) == set(capped.terms))
    check("the retrieval is deterministic: the same requirement retrieves the same ranked terms",
          retriever({"constraint_id": "C1", "text": DIRECT["text"]}, graph).terms == whole.terms)

    run = AblationRun("without_understanding", DIRECT)  # the fake Linker has no retrieval: an operational failure
    result = run.go()
    failures = run.state["constraint_execution_failures"]
    check("a retrieval that fails stops its unit, recorded as an operational failure; no model is called",
          not result.valid and failures and failures[0]["stage"] == "LINKING" and not any(run.calls().values()))

    # ABR06: the single-target contract. A requirement about instances of two classes is one unit with one target;
    # the generator is told to refuse it rather than implement one class, and the refusal stays visible.
    two = {**DIRECT, "text": "Every Book must have at least one author, and every Loan must have a start date."}
    detail = "the requirement constrains Book and Loan instances; one artifact has exactly one target"
    run = AblationRun("without_understanding", two, linker=False).script(
        "ir_free_generator", lambda m: {"status": "FAILED", "constraint_id": sent(m)["constraint_id"],
                                        "reason_code": "no_suitable_target", "detail": detail})
    result = run.go()
    payload = sent(run.models["ir_free_generator"].calls[0])
    instructions = content(run.models["ir_free_generator"].calls[0][0])
    check("several classes in one requirement: the generator gets them all as candidates (no target is chosen "
          "for it) and is told that one artifact has exactly one target and a requirement over more classes is "
          "refused, never implemented for one of them",
          payload["target"]["fixed"] is False and {BOOK, LOAN} <= {c["iri"] for c in payload["target"]["candidates"]}
          and "more than one class" in instructions and "never implement one of them" in instructions)
    generation = run.state["ir_free_generation_results"][0]
    check("the refusal is recorded with its reason and detail: no artifact, no Critic or Corrector call, the "
          "requirement not approved (no silent loss of the second class, no arbitrary target, no claim of "
          "completeness)",
          generation["status"] == "FAILED" and generation["reason_code"] == "no_suitable_target"
          and generation["detail"] == detail and generation["artifact"] is None and not result.valid
          and not run.entry("C1")["approved"] and run.calls("critic_cases") == run.calls("corrector") == 0)


# -- the IR-free output contract, end to end (IR-free contract remediation) -----------------------------------

def malformed(query, implementation="SPARQL", change=None):
    """A GENERATED reply whose interpretation has the shape of the first without_understanding campaign's replies:
    strings where lists and objects are required, a binding without meaning (synthetic values)."""
    def reply(messages):
        answer = generated(query, implementation, change=change)(messages)
        answer["interpretation"] = {**INTERPRETATION, "quantification": "AT_LEAST_N",
                                    "existence_conditions": "MUST_EXIST",
                                    "equality_semantics": "IDENTITY_NOT_APPLICABLE",
                                    "vacuity_semantics": "NO_VALUE_VIOLATES", "implementation_notes": "a note",
                                    "path_bindings": [{k: v for k, v in b.items() if k != "meaning"}
                                                      for b in INTERPRETATION["path_bindings"]]}
        return answer
    return reply


def ir_free_contract():
    from text2shacl.generation import ir_free
    form = json.dumps(getattr(ir_free, "INTERPRETATION_FORM", {"missing": "INTERPRETATION_FORM"}))
    form = form.replace("{", "").replace("}", "")
    for name, kit, scripts in (
            ("without_understanding", dict(linker=False), {}),
            ("without_semantic_ir", {}, {"constraint_strategy_planner": [planned("SPARQL")]})):
        run = AblationRun(name, DIRECT, **kit)
        for role, replies in scripts.items():
            run.script(role, *replies)
        run.script("ir_free_generator", malformed(EXISTS_QUERY), generated(EXISTS_QUERY)) \
            .script("critic_cases", cases("C1")).script("critic_review", review("C1"))
        result = run.go()
        calls = run.models["ir_free_generator"].calls
        system = content(calls[0][0])
        retry = content(calls[1][-1]) if len(calls) > 1 else ""
        check(f"{name}: the generator's system prompt writes the whole interpretation form",
              form in system.replace("{", "").replace("}", ""))
        check(f"{name}: a malformed interpretation is answered with its problems and the whole form, and the "
              f"conformant retry is approved (Validator VALID, Critic APPROVED, delivered)",
              len(calls) == 2 and "could not be used" in retry and form in retry.replace("{", "").replace("}", "")
              and result.valid and run.entry("C1")["approved"] and not run.unused())
        generation = run.state["ir_free_generation_results"][0]
        check(f"{name}: the rejected attempt stays in the trace (attempts 2, codes [invalid_interpretation])",
              generation["trace"]["attempt_count"] == 2
              and generation["trace"]["preflight_codes"] == ["invalid_interpretation"]
              and generation["trace"]["prompt_version"] == "ir-free-generator-prompt/4")
        check(f"{name}: no removed agent was called", run.calls("grounder") == 0
              and (name != "without_understanding" or run.calls("decomposer") == run.calls("ontology_linker")
                   == run.calls("ontology_target_selector") == run.calls("ontology_mention_extractor") == 0))
        run = AblationRun(name, DIRECT, **kit)
        for role, replies in scripts.items():
            run.script(role, *replies)
        run.script("ir_free_generator", malformed(EXISTS_QUERY), malformed(EXISTS_QUERY))
        result = run.go()
        generation = run.state["ir_free_generation_results"][0]
        check(f"{name}: a second malformed reply ends generation (no third call): FAILED invalid_generation_response, "
              f"nothing delivered, no Critic call",
              run.calls("ir_free_generator") == 2 and generation["status"] == "FAILED"
              and generation["reason_code"] == "invalid_generation_response"
              and generation["detail"].startswith("invalid_interpretation") and not result.valid
              and run.calls("critic_cases") == 0)

    run = AblationRun("without_semantic_ir", DIRECT).script("constraint_strategy_planner", planned("SPARQL")) \
        .script("ir_free_generator", generated(UNIVERSAL_QUERY)) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1"), review("C1")) \
        .script("corrector", malformed(EXISTS_QUERY, change="two distinct adult authors"),
                             generated(EXISTS_QUERY, change="two distinct adult authors"))
    result = run.go()
    calls = run.models["corrector"].calls
    check("the IR-free Corrector is sent the whole form and repairs a malformed interpretation in its one retry; the "
          "corrected artifact is approved",
          form in content(calls[0][0]).replace("{", "").replace("}", "") and len(calls) == 2
          and form in content(calls[1][-1]).replace("{", "").replace("}", "")
          and result.valid and run.entry("C1")["approved"]
          and "interpretation: quantification" in content(calls[1][-1])
          and run.state["constraint_corrections"][0]["trace"]["prompt_version"] == "ir-free-corrector-prompt/3")


# -- without_correction ---------------------------------------------------------------------------------------

def without_correction():
    run = AblationRun("without_correction", CORE)
    result = run.go()
    entry = run.entry("C1")
    check("w/o Validator-Corrector Loop: Understanding, the IR and the Core compiler as full; no Generation "
          "validation, critique or correction node runs",
          result.valid and not run.nodes() & VALIDATION_NODES and not run.state.get("constraint_validations")
          and not run.state.get("constraint_critiques") and not run.state.get("constraint_corrections"))
    check("the artifact is admitted by the cross-cutting safety checks alone, and says so",
          entry["approved"] and entry["selection_reason"] == ADMITTED_WITHOUT_VALIDATION
          and entry["admission"]["safe"] and run.details["workflow"]["disabled"] == ["hitl_draft_fallback"])
    check("the final document validation still runs", "validate_document" in run.nodes())

    class Unsafe(WithoutCorrectionWorkflow):
        def _integrator(self):
            return IntegratorAgent(admission=lambda state, cid, artifact: {"safe": False, "checks": [],
                                                                          "failed": ["iri_safety"]})

    run = AblationRun("without_correction", CORE)
    run.system = Unsafe(None, models=run.models, run_id_factory=lambda: run.run_id,
                        ontology_linker_runner_factory=run.linker_factory)
    run.result, run.state = run.system.generate_with_state(run.request)
    entry = run.entry("C1")
    check("an artifact the safety checks refuse is never delivered (kept in the trace, not approved)",
          not entry["approved"] and not run.result.valid and run.state["core_artifacts"])
    from rdflib import Graph
    graph = Graph().parse(data=f"<urn:s> <{EX}notAuthorized> <urn:o> .", format="turtle")
    checked = safety_checks({"graph": graph, "shape_nodes": {}, "sparql_query": None}, {EX + "author"},
                            shape_namespace="http://example.org/shapes/", requirement="Every Book must have an author.")
    check("the safety checks refuse an IRI outside the authorized ones", not checked["safe"])

    # ABR08 / defect D-ABR08-1: the final document's SHACL-for-SHACL profiles are kept; a violation a constraint owns
    # used to raise KeyError (full marks the owner's Generation validation record, which this workflow has not).
    import hashlib
    from text2shacl.shacl.profiles import effective_profiles
    rule = ("@prefix sh: <http://www.w3.org/ns/shacl#> . @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
            "<urn:rules#Labelled> a sh:NodeShape ; sh:targetClass sh:NodeShape ;\n"
            "  sh:property [ sh:path rdfs:label ; sh:minCount 1 ] .\n")
    profiles = effective_profiles(False, [("rules/labelled.ttl", rule, hashlib.sha256(rule.encode()).hexdigest())])
    run = AblationRun("without_correction", CORE)
    run.system = WithoutCorrectionWorkflow(None, models=run.models, run_id_factory=lambda: run.run_id,
                                           ontology_linker_runner_factory=run.linker_factory,
                                           validation_profiles=profiles)
    run.result, run.state = run.system.generate_with_state(run.request)
    events = run.events("validate_document_profiles")
    check("a document profile violation is terminal and visible: no crash, no recovery round, no correction, the "
          "report kept and the result not READY",
          not run.state.get("system_error") and run.result.details["status"] == "REVIEW_REQUIRED"
          and not run.result.valid and run.state["document_profile_validation"]["status"] == "FAIL"
          and run.state["document_recovery"] == {"pending": [], "scope": "DOCUMENT"}
          and [e["outcome"] for e in events] == ["terminal"] and not run.nodes() & VALIDATION_NODES)


def main():
    registration()
    deployment()
    without_decomposer()
    without_semantic_ir()
    without_understanding()
    ir_free_contract()
    without_correction()
    failed = len(CHECKS) - sum(CHECKS)
    print(f"{len(CHECKS)} checks, {'all passed' if not failed else f'{failed} FAILED'}")
    assert not failed


if __name__ == "__main__":
    main()
