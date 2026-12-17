"""SHACL Generation Guidance as a context-aware workflow.

Covered: the default used directly without user guidance; one resolver call that merges and distributes user guidance
to planning, generation and composition; the hybrid Planner; the one generation block reaching the LLM generators, the
Critic and the Corrector; and the LLM Document Composer under deterministic acceptance.

All model-free: the resolver, the Planner's model and the Composer's model are scripted. These checks establish the
deterministic contract around the models: requests, validation, state, admissibility, propagation, acceptance and
fallback. They never establish a real model's translation, distribution, route preference or composition quality.

G1-G6    configuration and the resolver's reply contract (merge + distribution)
G7-G11   the resolver agent: one call, format retry, explicit failures
A1-A5    no user guidance: no resolver, no Planner model, generators as before, the Composer reads the default
B1-B5    user guidance resolved once and distributed; stable through the run
C1-C8    the hybrid Planner
D1-D4    one generation block for DIRECT, HITL_DRAFT_FALLBACK, the Critic's review, the Corrector
E1-E12   the LLM Document Composer: organizations, annotations, partitions, batch, bounded retry, safe fallback
S1-S2    semantic preservation end to end: an incomplete shape is never repaired
R1-R4    the independent review's findings: profiles, call counts, single routes, configuration errors

    python tests/integration/workflows/test_generation_guidance.py
"""
from tests.support.private_run import private_run

import dataclasses
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))

from langchain_core.messages import SystemMessage  # noqa: E402
from pyshacl import validate  # noqa: E402
from rdflib import RDF, SH, BNode, Graph, Literal, URIRef  # noqa: E402

from text2shacl.shacl import generation_guidance as gg# noqa: E402
from text2shacl.generation.planning import planner as planner_module# noqa: E402
from text2shacl.generation.planning.guidance_resolver import (  # noqa: E402
    GUIDANCE_RESOLVER_PROMPT_FILE,
    GUIDANCE_RESOLVER_PROMPT_VERSION,
    GenerationGuidanceResolverAgent,
)
from tests.support.composer_models import PlanComposer, default_plan  # noqa: E402
from tests.support.workflow import (  # noqa: E402
    ADULT_DRAFT,
    AGE_IRIS,
    BOOK,
    CLASS,
    CORE,
    DATATYPE,
    DIRECT,
    EX,
    EXISTS_QUERY,
    LOAN,
    NS,
    PAGES,
    SPARQL,
    START,
    STILL_WRONG,
    UNIVERSAL_QUERY,
    FullWorkflowConfig,
    Run,
    ScriptedModel,
    cases,
    correction,
    direct,
    grounded,
    review,
    step,
)

CHECKS = []
RESOLVER, PLANNER, COMPOSER = "guidance_resolver", "planner", "document_composer"
BLOCK_TITLE = "## SHACL Generation Guidance for this run"


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


# -- kits: several constraints, two targets, a shared path ----------------------------------------------------------

PAGES_MAX = {"text": "Every Book has exactly one number of pages.",  # grounded incompletely, on purpose (S1)
             "links": (("Book", "CLASS", BOOK, CLASS), ("pages", "PROPERTY", PAGES, DATATYPE)),
             "ground": grounded(lambda m: {"kind": "CARDINALITY", "path": [step(m, "pages")], "max_count": 1})}
PAGES_MIN = {"text": "Every Book must state its number of pages.",
             "links": (("Book", "CLASS", BOOK, CLASS), ("pages", "PROPERTY", PAGES, DATATYPE)),
             "ground": grounded(lambda m: {"kind": "CARDINALITY", "path": [step(m, "pages")], "min_count": 1})}
LOAN_START = {"text": "Every Loan must have a start date.",
              "links": (("Loan", "CLASS", LOAN, CLASS), ("start date", "PROPERTY", START, DATATYPE)),
              "ground": grounded(lambda m: {"kind": "CARDINALITY", "path": [step(m, "startDate")], "min_count": 1})}
KITS = (CORE, PAGES_MAX, PAGES_MIN, LOAN_START)
DATA = Graph().parse(data=f"""@prefix ex: <{EX}> .
    ex:b1 a ex:Book ; ex:author ex:p1 ; ex:pages 3 . ex:b2 a ex:Book ; ex:pages 1, 2 . ex:b3 a ex:Book .
    ex:l1 a ex:Loan . ex:l2 a ex:Loan ; ex:startDate "2020-01-01" .""", format="turtle")

SPANISH = ("Prefiere SHACL-SPARQL para las restricciones. Incluye comentarios descriptivos en español en las "
           "PropertyShapes. Genera un NodeShape por entidad con PropertyShapes declaradas por separado y con nombre.")
PLANNING_TEXT = "Prefer SHACL-SPARQL constraints over SHACL Core components."
GENERATION_TEXT = "Include descriptive comments in Spanish when generating PropertyShapes."
COMPOSITION_TEXT = ("Generate one consolidated NodeShape per entity using separately declared, named PropertyShapes "
                    "with descriptive names. Ensure appropriate descriptive comments in Spanish are present.")


# SPANISH's three instructions, as the user wrote them (each instruction's verbatim ``source``).
P_SOURCE = "Prefiere SHACL-SPARQL para las restricciones."
G_SOURCE = "Incluye comentarios descriptivos en español en las PropertyShapes."
C_SOURCE = "Genera un NodeShape por entidad con PropertyShapes declaradas por separado y con nombre."


def resolution(planning="", generation="", composition=COMPOSITION_TEXT, instructions=None, overrides=(),
               user=SPANISH):
    """A resolver reply for the user text ``user``; by default the spec's example distribution of SPANISH. Its
    instructions' sources cover ``user`` (SPANISH: one entry per sentence; another text: one entry for all of it)."""
    if instructions is None and user != SPANISH:
        groups = ["PLANNING"] * bool(planning) + ["GENERATION"] * bool(generation) + ["COMPOSITION"]
        instructions = [{"instruction": user, "source": user, "responsibilities": groups}]
    if instructions is None:
        instructions = [
            {"instruction": PLANNING_TEXT, "source": P_SOURCE, "responsibilities": ["PLANNING"]} if planning else
            {"instruction": PLANNING_TEXT, "source": P_SOURCE, "responsibilities": [],
             "note": "this test's reply applies no planning preference"},
            {"instruction": "Include descriptive Spanish comments in PropertyShapes.", "source": G_SOURCE,
             "responsibilities": ["GENERATION", "COMPOSITION"] if generation else ["COMPOSITION"]},
            {"instruction": "One NodeShape per entity with separately declared, named PropertyShapes.",
             "source": C_SOURCE, "responsibilities": ["COMPOSITION"]}]
    return {"effective_guidance": " ".join(t for t in (planning, generation, composition) if t),
            "planning_guidance": planning, "generation_guidance": generation, "composition_guidance": composition,
            "user_instructions": instructions, "user_overrides": list(overrides)}


SPANISH_REPLY = resolution(PLANNING_TEXT, GENERATION_TEXT)


def run_with(*kits, guidance=None, resolver=None, composer=None, planner=None, grounder=None, config=None):
    run = Run(*kits, grounder=grounder, config=config)
    run.models[RESOLVER] = resolver if resolver is not None else ScriptedModel()
    run.models[PLANNER] = planner if planner is not None else ScriptedModel()
    run.models[COMPOSER] = composer if composer is not None else PlanComposer()
    if guidance is not None:
        run.request = dataclasses.replace(run.request, shacl_generation_guidance=guidance)
    return run


def parsed(text):
    return Graph().parse(data=text, format="turtle")


def node_shapes(graph):
    return sorted(str(s) for s in graph.subjects(RDF.type, SH.NodeShape))


def internal_of(run):
    return parsed(run.state["serialization_result"]["turtle_bytes"].decode("utf-8"))


def results(shapes, data=DATA):
    conforms, report, _ = validate(data, shacl_graph=shapes, allow_warnings=True)
    found = set()
    for result in report.subjects(RDF.type, SH.ValidationResult):
        found.add(tuple(str(report.value(result, p)) for p in (SH.focusNode, SH.resultPath, SH.value,
                                                                SH.sourceConstraintComponent, SH.resultSeverity)))
    return conforms, found


def system_text(messages):
    return next((m.content for m in messages if isinstance(m, SystemMessage)), "")


def block_of(messages):
    text = system_text(messages)
    return text[text.index(BLOCK_TITLE):] if BLOCK_TITLE in text else None


def call_log(run, component=None):
    return [c for c in run.details["model_call_log"] if component is None or c["component"] == component]


# -- G1-G6: configuration and the reply contract ---------------------------------------------------------------------

def configuration():
    default = gg.load_default_guidance()
    record = gg.default_record(default)
    check("G1. the typed default (C01) is the packaged English .txt; without user guidance the record is DEFAULT, "
          "nothing for planning or generation, the default text itself for composition",
          default.path.endswith("guidance/default_shacl_generation_guidance.txt")
          and Path(default.path) == gg.DEFAULT_GUIDANCE_FILE.resolve()
          and default.config_path == "text2shacl.shacl.generation_guidance.DEFAULT_GUIDANCE_FILE"
          and not (gg.RESOURCES_DIR.parent / "config" / "defaults.yaml").exists()
          and record["status"] == "DEFAULT" and record["user_guidance_provided"] is False
          and record["distribution"] == {"planning": None, "generation": None, "composition": default.text}
          and record["effective_guidance"] == default.text and record["resolution"] is None)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "g.txt").write_text("Some guidance.\n", encoding="utf-8")
        (root / "empty.txt").write_text("  \n", encoding="utf-8")
        (root / "g.md").write_text("x", encoding="utf-8")

        def refused(name, fragment=""):
            try:
                gg.load_default_guidance(root / name)
            except gg.GuidanceConfigurationError as exc:
                return fragment in str(exc)
            return False
        check("G2. a missing, empty or non-.txt default guidance file is refused; a usable one loads",
              refused("missing.txt") and refused("empty.txt", "empty") and refused("g.md", ".txt")
              and gg.load_default_guidance(root / "g.txt").text == "Some guidance.")

    value, error = gg.parse_resolution(json.dumps(SPANISH_REPLY), SPANISH)
    check("G3. a valid reply: the effective text, the three groups, every user instruction with its responsibilities "
          "(one instruction in two groups)",
          error is None and value["planning_guidance"] == PLANNING_TEXT
          and value["generation_guidance"] == GENERATION_TEXT and value["composition_guidance"] == COMPOSITION_TEXT
          and value["user_instructions"][1]["responsibilities"] == ["GENERATION", "COMPOSITION"])

    def rejected(reply, user=SPANISH):
        return gg.parse_resolution(json.dumps(reply), user)[1] is not None
    nice = "Be nice. One NodeShape per entity."
    no_note = resolution(instructions=[{"instruction": "Be nice.", "source": "Be nice.", "responsibilities": []},
                                       {"instruction": "One NodeShape per entity.", "source": "One NodeShape per entity.",
                                        "responsibilities": ["COMPOSITION"]}])
    noted = resolution(instructions=[{"instruction": "Be nice.", "source": "Be nice.", "responsibilities": [],
                                      "note": "not about SHACL"},
                                     {"instruction": "One NodeShape per entity.", "source": "One NodeShape per entity.",
                                      "responsibilities": ["COMPOSITION"]}])
    check("G4. a distribution that disagrees with the assignments is refused: PLANNING assigned with an empty planning "
          "group, a generation group with no instruction assigned to it",
          rejected(resolution(instructions=[{"instruction": PLANNING_TEXT, "source": SPANISH,
                                             "responsibilities": ["PLANNING"]}]))
          and rejected({**resolution(), "generation_guidance": GENERATION_TEXT}))
    noted_value, noted_error = gg.parse_resolution(json.dumps(noted), nice)
    check("G5. no instruction is lost in silence: one assigned to nothing needs a note (refused without), and is then "
          "recorded as unassigned",
          rejected(no_note, nice) and noted_error is None
          and gg.resolved_record(gg.load_default_guidance(), nice, noted_value, {})["unassigned_instructions"]
          == [{"instruction": "Be nice.", "source": "Be nice", "responsibilities": [], "note": "not about SHACL"}])
    long = "x" * (gg.MAX_EFFECTIVE_GUIDANCE_CHARS + 1)
    check("G6. refused, never repaired: a missing or unknown key, an empty effective or composition text, an "
          "overlong text (never truncated), an unknown responsibility, no instruction listed",
          rejected({k: v for k, v in SPANISH_REPLY.items() if k != "user_overrides"})
          and rejected({**SPANISH_REPLY, "document_structure": {}})
          and rejected({**SPANISH_REPLY, "effective_guidance": " "})
          and rejected({**SPANISH_REPLY, "composition_guidance": ""})
          and rejected({**SPANISH_REPLY, "composition_guidance": long})
          and rejected(resolution(instructions=[{"instruction": "x", "source": SPANISH, "responsibilities": ["ROUTING"]}]))
          and rejected({**SPANISH_REPLY, "user_instructions": []}))


# -- G7-G11: the resolver agent --------------------------------------------------------------------------------------

def resolver_agent():
    default = gg.load_default_guidance()
    model = ScriptedModel(SPANISH_REPLY)
    record = GenerationGuidanceResolverAgent(lambda: model).resolve(default, SPANISH)
    request = json.loads(model.calls[0][-1].content)
    system = model.calls[0][0].content
    check("G7. one call; the request holds the default, the user's original text and the three responsibilities; "
          "the prompt carries the merge rules and the distribution; version /2",
          len(model.calls) == 1 and request["default_guidance"] == default.text and request["user_guidance"] == SPANISH
          and set(request["responsibilities"]) == {"PLANNING", "GENERATION", "COMPOSITION"}
          and "USER guidance ALWAYS wins" in system and "Translate the user guidance into English" in system
          and "Never drop a user instruction in silence" in system and "planning_guidance" in system
          and GUIDANCE_RESOLVER_PROMPT_VERSION == "generation-guidance-resolver-prompt/5")
    check("G8. the record keeps the user's original text, the complete effective text and the distribution with "
          "digests, and the resolution's provenance",
          record["status"] == "RESOLVED" and record["user_guidance_provided"] and record["user_guidance"] == SPANISH
          and record["distribution"] == {"planning": PLANNING_TEXT, "generation": GENERATION_TEXT,
                                         "composition": COMPOSITION_TEXT}
          and record["distribution_sha256"]["generation"] == gg.sha256_text(GENERATION_TEXT)
          and record["resolution"]["prompt_sha256"] == gg.sha256_text(
              GUIDANCE_RESOLVER_PROMPT_FILE.read_text(encoding="utf-8"))
          and record["resolution"]["attempts"] == 1)
    model = ScriptedModel(resolution(instructions=[{"instruction": PLANNING_TEXT, "source": SPANISH,
                                                    "responsibilities": ["PLANNING"]}]), SPANISH_REPLY)
    record = GenerationGuidanceResolverAgent(lambda: model).resolve(default, SPANISH)
    check("G9. an inconsistent distribution is asked again once (format retry), then accepted",
          len(model.calls) == 2 and record["resolution"]["attempts"] == 2
          and record["resolution"]["retry_reason"] == "invalid_schema")

    def failure(model_factory):
        try:
            GenerationGuidanceResolverAgent(model_factory).resolve(default, SPANISH)
        except gg.GuidanceResolutionFailure as exc:
            return exc.code
        return None
    check("G10. failures are explicit: twice unusable (INVALID_OUTPUT), a backend failure (BACKEND_FAILURE), no model "
          "(NO_MODEL)",
          failure(lambda: ScriptedModel("no", "still no")) == "INVALID_OUTPUT"
          and failure(lambda: ScriptedModel(RuntimeError("down"))) == "BACKEND_FAILURE"
          and failure(lambda: None) == "NO_MODEL")
    check("G11. the shared generation block: appended to the agent's own system prompt, the same for every agent, "
          "recorded in the prompt version; nothing changes without instructions",
          gg.guided_messages([SystemMessage(content="S")], None)[0].content == "S"
          and gg.guided_messages([SystemMessage(content="S")], "Do X.")[0].content.startswith("S\n\n" + BLOCK_TITLE)
          and "Do X." in gg.guided_messages([SystemMessage(content="S")], "Do X.")[0].content
          and gg.guided_prompt_version("p/1", None) == "p/1"
          and gg.guided_prompt_version("p/1", "Do X.") == "p/1+generation-guidance-block-1")


# -- A1-A5: no user guidance -----------------------------------------------------------------------------------------

def no_user_guidance():
    run = run_with(*KITS)
    result = run.go()
    record = run.state["generation_guidance"]
    shape, internal = parsed(result.shape), internal_of(run)
    composition = result.details["document_composition"]
    plans = [r["plan"] for r in run.state["constraint_plans"]]
    default = gg.load_default_guidance()
    sent = run.models[COMPOSER].payloads()
    check("A1. no user guidance: the resolver is never called and the record is DEFAULT; no Planner model call and no "
          "route preference in any plan",
          run.calls(RESOLVER) == 0 and record["status"] == "DEFAULT" and not record["user_guidance_provided"]
          and run.calls(PLANNER) == 0 and not any("route_preference" in p for p in plans)
          and "route_preferences" not in result.details
          and not call_log(run, "generation_guidance_resolver") and not call_log(run, "constraint_planner"))
    check("A2. the LLM Document Composer reads the default guidance directly: one call, its payload's guidance is the "
          "default text, with the inventory and the internal Turtle (never a requirement text)",
          run.calls(COMPOSER) == 1 and sent[0]["composition_guidance"] == default.text
          and {c["key"] for c in sent[0]["inventory"]["constraints"]} == {"C1", "C2", "C3", "C4"}
          and all(kit["text"] not in json.dumps(sent[0]) for kit in KITS)
          and len(call_log(run, "document_composer")) == 1
          and call_log(run, "document_composer")[0]["node"] == "compose_document")
    book, loan = URIRef(NS + "BookShape"), URIRef(NS + "LoanShape")
    pages = URIRef(NS + "BookPagesPropertyShape")
    check("A3. the default structure: one NodeShape per target (Book: three constraints; Loan: one), named "
          "PropertyShapes typed sh:PropertyShape, the same-path restrictions together, no internal ids; COMPOSED",
          result.status == "READY" and node_shapes(shape) == sorted([str(book), str(loan)])
          and (book, SH.targetClass, URIRef(BOOK)) in shape and len(node_shapes(internal)) == 4
          and all((p, RDF.type, SH.PropertyShape) in shape and isinstance(p, URIRef)
                  for p in shape.objects(None, SH.property))
          and (pages, SH.minCount, None) in shape and (pages, SH.maxCount, None) in shape
          and "R1-C" not in result.shape and composition["status"] == "COMPOSED"
          and composition["composer"]["attempts"] == 1 and composition["composer"]["error"] is None)
    check("A4. the composed document validates exactly as Text2SHACL's internal one (pySHACL: conforms and every result "
          "but its source shape), and iri_map names each internal root's public NodeShape",
          results(shape) == results(internal) and not results(shape)[0]
          and all(composition["iri_map"].get(root) in (str(book), str(loan))
                  for root in result.details["integration_report"]["shape_iris"].values()))
    directed = run_with(DIRECT).script("direct_synthesizer", direct(EXISTS_QUERY, "C1")) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1"))
    directed.go()
    direct_payload = json.loads(directed.models["direct_synthesizer"].calls[0][-1].content.split("\n", 1)[1])
    unguided = [c for run_ in (directed,) for role in ("direct_synthesizer",
                                                             "critic_review", "critic_cases")
                for c in run_.models[role].calls]
    check("A5. the generators, the Critic and the Corrector as before: no guidance block in any prompt, Direct's "
          "user_provided_context.shacl_generation_guidance null, every prompt version the agent's own",
          unguided and all(block_of(c) is None for c in unguided)
          and direct_payload["user_provided_context"]["shacl_generation_guidance"] is None
          and not any("generation-guidance-block" in c["prompt_version"]
                      for run_ in (directed,) for c in call_log(run_)))


# -- B1-B5: user guidance resolved once and distributed ---------------------------------------------------------------

def distribution():
    run = run_with(*KITS, guidance=SPANISH, resolver=ScriptedModel(resolution(generation=GENERATION_TEXT)))
    result = run.go()
    record = run.state["generation_guidance"]
    resolver_calls = call_log(run, "generation_guidance_resolver")
    check("B1. user guidance: the resolver runs exactly once, first, before any pipeline call (node "
          "resolve_generation_guidance); the record is RESOLVED, with the user's original Spanish kept",
          run.calls(RESOLVER) == 1 and len(resolver_calls) == 1 and resolver_calls[0]["seq"] == 1
          and resolver_calls[0]["node"] == "resolve_generation_guidance" and record["status"] == "RESOLVED"
          and record["user_guidance"] == SPANISH and record["user_guidance_provided"])
    sent = run.models[COMPOSER].payloads()
    check("B2. the Composer reads the resolver's COMPOSITION group (default conventions kept, the user's added), never "
          "the raw text nor the default alone",
          sent and sent[0]["composition_guidance"] == COMPOSITION_TEXT)
    check("B3. guidance without planning instructions never turns the Planner's model on: no call, plans as the "
          "deterministic rules make them",
          run.calls(PLANNER) == 0 and all(r["plan"]["selection"] == "CORE" for r in run.state["constraint_plans"]))
    check("B4. one record for the whole run: the state's, the result's details, never resolved again (the run's only "
          "resolver call is the first)",
          result.details["generation_guidance"] == record and result.details["generation_guidance"] is not record
          and len(resolver_calls) == 1)
    failing = run_with(CORE, guidance=SPANISH, resolver=ScriptedModel("no", "no"))
    failed = failing.go()
    check("B5. a resolution that fails stops the run explicitly, before any pipeline call; never the default in "
          "silence, never a composition",
          failed.status == "FAILED" and failed.details["system_error"]["node"] == "resolve_generation_guidance"
          and failed.details["system_error"]["type"] == "guidance_resolution_failed"
          and failing.calls("decomposer") == 0 and failing.calls(COMPOSER) == 0)


# -- C1-C8: the hybrid Planner ----------------------------------------------------------------------------------------

def advice(route, applies=True, unsatisfied="", rationale="the guidance prefers it"):
    return {"route": route, "guidance_applies": applies, "unsatisfied_preferences": unsatisfied,
            "rationale": rationale}


def planning_reply(user):
    """A reply that makes ``user`` (all of it) one planning-and-composition instruction."""
    return resolution(planning=PLANNING_TEXT, user=user)


def hybrid_planner():
    run = run_with(CORE, guidance="Prefer SHACL-SPARQL over SHACL Core.",
                   resolver=ScriptedModel(planning_reply("Prefer SHACL-SPARQL over SHACL Core.")), planner=ScriptedModel(advice("SPARQL")))
    result = run.go()
    plan = run.state["constraint_plans"][0]["plan"]
    sent = json.loads(run.models[PLANNER].calls[0][-1].content)
    check("C1. planning guidance: the Planner consults its model once for a constraint with two admissible routes "
          "(CORE, SPARQL), sending the guidance, the IR and only the admissible routes",
          run.calls(PLANNER) == 1 and sent["planning_guidance"] == PLANNING_TEXT
          and [r["route"] for r in sent["admissible_routes"]] == ["CORE", "SPARQL"]
          and sent["deterministic_route"] == "CORE" and sent["semantic_constraint"]["constraint_id"] == "C1"
          and call_log(run, "constraint_planner")[0]["prompt_version"]
          == "constraint-planner-route-preference-prompt/2")
    check("C2. the preference applied through the deterministic planning function: SPARQL_BY_PREFERENCE, compiled "
          "SPARQL, valid; recorded in the plan and the result",
          plan["selection"] == "SPARQL_BY_PREFERENCE" and plan["route_preference"]["status"] == "APPLIED"
          and plan["route_preference"]["selected_route"] == "SPARQL" and result.valid
          and run.entry("C1")["generation_mode"] == "COMPILED_SPARQL"
          and result.details["route_preferences"][0]["constraint_id"] == "C1")
    run = run_with(CORE, guidance="Use the Direct synthesizer.", resolver=ScriptedModel(planning_reply("Use the Direct synthesizer.")),
                   planner=ScriptedModel(advice("DIRECT"), advice("DIRECT")))
    result = run.go()
    preference = run.state["constraint_plans"][0]["plan"]["route_preference"]
    check("C3. the model cannot choose an unsupported route: DIRECT is refused (asked again once), and the deterministic "
          "route is kept, the failure recorded, never pretended",
          run.calls(PLANNER) == 2 and preference["status"] == "FAILED"
          and preference["consultation"]["error"]["type"] == "invalid_schema"
          and run.state["constraint_plans"][0]["plan"]["selection"] == "CORE" and result.valid)
    run = run_with(CORE, guidance="Prefer SPARQL for comparisons.", resolver=ScriptedModel(planning_reply("Prefer SPARQL for comparisons.")),
                   planner=ScriptedModel(advice("SPARQL", applies=False), advice("CORE", applies=False)))
    run.go()
    preference = run.state["constraint_plans"][0]["plan"]["route_preference"]
    check("C4. a guidance that does not apply cannot change the route: refused once, then NOT_APPLICABLE on CORE",
          run.calls(PLANNER) == 2 and preference["status"] == "NOT_APPLICABLE"
          and preference["selected_route"] == "CORE")
    run = run_with(CORE, guidance="Prefer HITL drafts.", resolver=ScriptedModel(planning_reply("Prefer HITL drafts.")),
                   planner=ScriptedModel(advice("CORE", unsatisfied="HITL drafts are not a planning route")))
    run.go()
    preference = run.state["constraint_plans"][0]["plan"]["route_preference"]
    check("C5. a preference no admissible route satisfies is recorded as unsatisfied, never pretended",
          preference["unsatisfied_preferences"] == "HITL drafts are not a planning route"
          and preference["selected_route"] == "CORE")
    run = run_with(SPARQL, guidance="Prefer SHACL Core.", resolver=ScriptedModel(planning_reply("Prefer SHACL Core.")))
    run.go()
    preference = run.state["constraint_plans"][0]["plan"]["route_preference"]
    check("C6. one admissible route (a structured non-Core meaning, compiled SPARQL): nothing to choose, no model "
          "call, NO_ALTERNATIVE recorded",
          run.calls(PLANNER) == 0 and preference["status"] == "NO_ALTERNATIVE"
          and preference["admissible_routes"] == ["SPARQL"])
    run = run_with(CORE, guidance="Prefer SPARQL.", resolver=ScriptedModel(planning_reply("Prefer SPARQL.")))
    del run.models[PLANNER]
    result = run.go()
    preference = run.state["constraint_plans"][0]["plan"]["route_preference"]
    check("C7. no Planner model: FAILED (no_model), the deterministic route kept, the run goes on",
          preference["status"] == "FAILED" and preference["consultation"]["error"]["type"] == "no_model"
          and result.valid)
    plan = {"selection": "REQUIRES_SPARQL"}
    check("C8. the deterministic rules stay the authority on admissibility: a compiled or synthesized non-Core plan "
          "admits only its own route; a Core plan admits SPARQL only where the compiler declares it",
          planner_module.admissible_routes(plan, {}) == ["SPARQL"]
          and planner_module.parse_route_advice(json.dumps(advice("SPARQL")), ["CORE"], "CORE")[1] is not None)


# -- D1-D4: one generation block ---------------------------------------------------------------------------------------

GENERATION_REPLY = resolution(generation=GENERATION_TEXT)


def generation_block():
    expected = gg.GENERATION_BLOCK.format(instructions=GENERATION_TEXT)
    refused = {"status": "FAILED", "constraint_id": "C1", "reason_code": "cannot_satisfy_regression_cases",
               "detail": "x"}
    run = run_with(DIRECT, guidance=SPANISH, resolver=ScriptedModel(GENERATION_REPLY),
                   config=FullWorkflowConfig(recovery_max_retries=3)) \
        .script("direct_synthesizer", direct(UNIVERSAL_QUERY, "C1")) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1")) \
        .script("corrector", correction(STILL_WRONG, AGE_IRIS), refused, refused) \
        .script("hitl_draft_fallback", ADULT_DRAFT)
    run.go()
    guided = {role: [block_of(c) for c in run.models[role].calls]
              for role in ("direct_synthesizer", "critic_review", "corrector", "hitl_draft_fallback")}
    check("D2. DIRECT, the Critic's review, the Corrector and HITL_DRAFT_FALLBACK all receive the same block, "
          "word for word: one shared instruction text, no per-route version",
          all(blocks and all(b == expected for b in blocks) for blocks in guided.values()))
    check("D3. the Critic's behavioral cases test the decided meaning, which guidance never changes: no block there",
          run.models["critic_cases"].calls and all(block_of(c) is None for c in run.models["critic_cases"].calls))
    sent = json.loads(run.models["direct_synthesizer"].calls[0][-1].content.split("\n", 1)[1])
    check("D4. Direct's payload carries the same GENERATION text in user_provided_context (never the raw user text); "
          "the activation of the Critic and Corrector is unchanged by guidance (both ran as without it)",
          sent["user_provided_context"]["shacl_generation_guidance"] == GENERATION_TEXT
          and run.calls("critic_review") == 1 and run.calls("corrector") == 3)


# -- E1-E12: the LLM Document Composer ----------------------------------------------------------------------------------

def composer():
    def guided(plan, reply=None):
        run = run_with(*KITS, guidance="x", resolver=ScriptedModel(reply or resolution(user="x")),
                       composer=PlanComposer(plan))
        return run, run.go()

    run, result = guided(lambda inventory, _: default_plan(inventory, per_constraint=True))
    shape = parsed(result.shape)
    check("E1. a user override (one NodeShape per constraint): four NodeShapes, three on Book, still named "
          "PropertyShapes with descriptive names; validation unchanged",
          len(node_shapes(shape)) == 4 and len([s for s in node_shapes(shape)
                                                if (URIRef(s), SH.targetClass, URIRef(BOOK)) in shape]) == 3
          and NS + "BookPagesShape2" in node_shapes(shape) and results(shape) == results(internal_of(run))
          and all(isinstance(p, URIRef) for p in shape.objects(None, SH.property)))
    run, result = guided(lambda inventory, _: default_plan(inventory, anonymous=True))
    shape = parsed(result.shape)
    check("E2. anonymous PropertyShapes when asked for: every property shape a blank node; validation unchanged",
          result.details["document_composition"]["status"] == "COMPOSED"
          and all(isinstance(p, BNode) for p in shape.objects(None, SH.property))
          and results(shape) == results(internal_of(run)))
    run, result = guided(lambda inventory, _: default_plan(
        inventory, comment=lambda prop: f"Restricción sobre {prop['path']}.", language="es",
        sections=lambda shapes: [{"title": "Libros y préstamos", "comment": "Organizado por entidad.",
                                  "node_shapes": [s["name"] for s in reversed(shapes)]}]))
    shape = parsed(result.shape)
    comments = list(shape.objects(None, URIRef("http://www.w3.org/2000/01/rdf-schema#comment")))
    check("E3. documentation and organization: Spanish rdfs:comment on every PropertyShape, the requested section "
          "title and order; validation unchanged",
          comments and all(isinstance(c, Literal) and c.language == "es" for c in comments)
          and "Libros y préstamos" in result.shape
          and result.shape.index("LoanShape a sh:NodeShape") < result.shape.index("BookShape a sh:NodeShape")
          and results(shape) == results(internal_of(run)))

    def merge_targets(inventory, _):
        plan = default_plan(inventory)
        plan["node_shapes"][0]["constraints"] += plan["node_shapes"][1]["constraints"]
        plan["node_shapes"][0]["property_shapes"] += plan["node_shapes"][1]["property_shapes"]
        del plan["node_shapes"][1]
        return plan
    run = run_with(*KITS, composer=PlanComposer(merge_targets, default_plan))
    result = run.go()
    record = result.details["document_composition"]
    check("E4. an unsafe plan (Book and Loan merged: different targets) is rejected by the deterministic checks and "
          "asked again once with the exact problems; the corrected plan is accepted",
          run.calls(COMPOSER) == 2 and record["status"] == "COMPOSED" and record["composer"]["attempts"] == 2
          and len(record["composer"]["rejections"]) == 1
          and "the plan was rejected" in run.models[COMPOSER].calls[1][-1].content
          and node_shapes(parsed(result.shape)) == [NS + "BookShape", NS + "LoanShape"])
    run = run_with(*KITS, composer=PlanComposer(merge_targets, merge_targets, default_plan))
    result = run.go()
    record = result.details["document_composition"]
    check("E5. still unsafe after its retry: FALLBACK, bounded (two calls, never a third), the uncomposed internal "
          "document delivered unchanged, both rejections recorded",
          run.calls(COMPOSER) == 2 and record["status"] == "FALLBACK"
          and record["composer"]["error"]["type"] == "unsafe_composition"
          and len(record["composer"]["rejections"]) == 2 and len(node_shapes(parsed(result.shape))) == 4
          and results(parsed(result.shape)) == results(internal_of(run)) and result.status == "READY")
    run = run_with(*KITS, composer=PlanComposer(RuntimeError("backend down")))
    backend = run.go().details["document_composition"]
    run = run_with(*KITS, composer=PlanComposer("not json", "still not json"))
    invalid = run.go().details["document_composition"]
    run = run_with(*KITS)
    del run.models[COMPOSER]
    missing = run.go()
    check("E6. a backend failure, an unusable reply twice, no model: FALLBACK with the reason, the uncomposed document "
          "delivered, the run still READY",
          backend["status"] == "FALLBACK" and backend["composer"]["error"]["type"] == "backend"
          and invalid["status"] == "FALLBACK" and invalid["composer"]["error"]["type"] == "invalid_reply"
          and missing.details["document_composition"]["status"] == "FALLBACK"
          and missing.details["document_composition"]["composer"]["error"]["type"] == "no_model"
          and missing.status == "READY" and len(node_shapes(parsed(missing.shape))) == 4)
    run = run_with(*KITS, composer=PlanComposer(lambda inventory, _: {
        **default_plan(inventory), "node_shapes": default_plan(inventory)["node_shapes"],
        "unapplied_instructions": ["Make the pages mandatory."]}))
    record = run.go().details["document_composition"]
    check("E7. an instruction the plan cannot express (a semantic change) is reported, never attempted",
          record["status"] == "COMPOSED" and record["unapplied_instructions"] == ["Make the pages mandatory."])
    check("E8. the composer's call is traceable: model_call_log node compose_document, its record with role, prompt "
          "version and sha256, and the composition guidance's digest",
          record["composer"]["model_role"] == COMPOSER
          and record["composer"]["prompt_version"] == "document-composer-prompt/6"  # (authorized): /4 -> /5
          and record["composer"]["composition_guidance_sha256"] == gg.sha256_text(gg.load_default_guidance().text))


def drafts_and_batch():
    from tests.integration.workflows.test_hitl_result import draft
    bad = {"status": "NOT_A_STATUS"}
    run = run_with(PAGES_MIN, CORE, grounder=[PAGES_MIN["ground"]("C1"), bad, bad])
    run.script("hitl_draft_fallback", draft())
    result = run.go()
    shape = parsed(result.shape)
    groups = {g["node_shape"]: g for g in result.details["document_composition"]["groups"]}
    inventory = run.models[COMPOSER].payloads()[0]["inventory"]
    # deliberate contract change (F1):
    # a name never carries the review state, so the draft's NodeShape is told apart by the numeric suffix
    check("E9. a HITL draft never merges into an approved shape: the inventory marks its partition Draft, the READY "
          "BookShape and the draft's BookShape2 stay apart, each block marked; REVIEW_REQUIRED",
          result.status == "REVIEW_REQUIRED" and {c["key"]: c["partition"] for c in inventory["constraints"]}
          == {"C1": "", "C2": "Draft"}
          and node_shapes(shape) == sorted([NS + "BookShape2", NS + "BookShape"])
          and groups[NS + "BookShape2"]["contributions"] == ["C2"]
          and "# REVIEW_REQUIRED: HITL draft, not automatically checked" in result.shape)

    def mix(inventory, _):
        plan = default_plan(inventory)
        plan["node_shapes"][0]["constraints"] += plan["node_shapes"][1]["constraints"]
        plan["node_shapes"][0]["property_shapes"] += plan["node_shapes"][1]["property_shapes"]
        del plan["node_shapes"][1]
        return plan
    run = run_with(PAGES_MIN, CORE, grounder=[PAGES_MIN["ground"]("C1"), bad, bad],
                   composer=PlanComposer(mix, mix))
    run.script("hitl_draft_fallback", draft())
    record = run.go().details["document_composition"]
    codes = {p["code"] for r in record["composer"]["rejections"] for p in r["problems"]}
    check("E10. a plan that would put the draft into the approved NodeShape is rejected (partition), never delivered",
          record["status"] == "FALLBACK" and codes)

    from tests.integration.batches.test_batch_runs import AB, PAGES as BATCH_PAGES, TMP, load, models_for
    from text2shacl.runtime.runs import execute_run
    from tests.integration.batches.test_batch_runs import turtle
    saved = {key: os.environ.get(key) for key in ("DATABRICKS_BASE_URL", "DATABRICKS_TOKEN", "TEXT2SHACL_DEPLOYMENT_PROFILE")}
    os.environ.update({key: "" for key in saved})
    try:
        config = load("guidance-combined", "combined", AB)
        models = models_for((CORE,), (BATCH_PAGES,))
        models[COMPOSER] = PlanComposer()
        outcome = execute_run(config, models=models, cwd=TMP)
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    root = private_run(outcome.run_directory)
    shape = turtle(os.path.join(root, "shapes.ttl"))
    generated = turtle(os.path.join(root, "generated_shapes.ttl"))
    record = outcome.combined["document_composition"]
    items = [x.result.details["document_composition"]["status"] for x in outcome.items]
    book = URIRef(node_shapes(shape)[0]) if node_shapes(shape) else None
    check("E11. a combined batch: each item leaves the composition to the batch (DEFERRED); one composer call composes "
          "the one shapes.ttl (one BookShape, named PropertyShapes), under the batch's own budget, equivalent to the "
          "internal combined document",
          items == ["DEFERRED", "DEFERRED"] and record["status"] == "COMPOSED" and len(models[COMPOSER].calls) == 1
          and len(record["composer"]["model_call_log"]) == 1 and len(node_shapes(shape)) == 1
          and str(book) == "urn:text2shacl:generated-shapes:BookShape" and len(list(shape.objects(book, SH.property))) == 2
          and len(node_shapes(generated)) == 2 and results(shape, BATCH_DATA) == results(generated, BATCH_DATA))


BATCH_DATA = Graph().parse(data=f"""@prefix ex: <{EX}> .
    ex:b1 a ex:Book ; ex:author ex:p1 ; ex:pages 3 . ex:b2 a ex:Book . ex:b3 a ex:Book ; ex:pages 4 .""", format="turtle")


def tracing():
    from tests.integration.workflows.test_multiagent_tracing import go
    guided = go(run_with(CORE, guidance=SPANISH, resolver=ScriptedModel(resolution())), "FULL",
                run_id="guidance-traced")
    nodes = [s["technical_node"] for s in guided.trace["steps"]]
    composed = [s for s in guided.trace["steps"] if s["technical_node"] == "compose_document"]
    check("E12. the trace: the resolution first, the composition as its own step (one model call, composed)",
          nodes[0] == "resolve_generation_guidance" and len(composed) == 1 and composed[0]["llm_calls"] == 1
          and composed[0]["outcome"] == "composed")


# -- S1-S2: semantic preservation end to end ------------------------------------------------------------------------------

def semantic_preservation():
    run = run_with(PAGES_MAX, guidance="Make sure every book has exactly one number of pages in the final document.",
                   resolver=ScriptedModel(resolution(composition="One NodeShape per entity. Every book must have "
                                                                 "exactly one number of pages.",
                                                     user="Make sure every book has exactly one number of pages in "
                                                          "the final document.")))
    result = run.go()
    shape = parsed(result.shape)
    no_pages = Graph().parse(data=f"@prefix ex: <{EX}> . ex:b a ex:Book .", format="turtle")
    check("S1. an incompletely grounded constraint (\"exactly one\" grounded as sh:maxCount 1 only) is never repaired "
          "by the composer: no sh:minCount appears, a Book without pages still conforms, as internally",
          result.details["document_composition"]["status"] == "COMPOSED"
          and not list(shape.objects(None, SH.minCount)) and list(shape.objects(None, SH.maxCount))
          and results(shape, no_pages)[0] and results(shape) == results(internal_of(run)))
    from text2shacl.shacl.semantic_equivalence import equivalence_problems
    repaired = Graph()
    repaired += shape
    prop = next(shape.objects(None, SH.property))
    repaired.add((prop, SH.minCount, Literal(1)))
    check("S2. had a composition added that sh:minCount 1, the independent verifier refuses it",
          bool(equivalence_problems(internal_of(run), repaired)))


# -- R1-R4: the independent review's findings, as regressions -------------------------------------------------------

NAMED_PROPERTIES = """@prefix sh: <http://www.w3.org/ns/shacl#> .
<urn:profile:NamedProperties> a sh:NodeShape ; sh:targetObjectsOf sh:property ; sh:nodeKind sh:IRI ."""


def review_findings():
    import hashlib
    from text2shacl.workflows.full.workflow import FullWorkflow
    from text2shacl.shacl.profiles import effective_profiles
    profiles = effective_profiles(False, [("named.ttl", NAMED_PROPERTIES,
                                           hashlib.sha256(NAMED_PROPERTIES.encode()).hexdigest())])

    def profiled(composer):
        run = run_with(*KITS, composer=composer)
        run.system = FullWorkflow(run.config, models=run.models, run_id_factory=lambda: run.run_id,
                                                      ontology_linker_runner_factory=run.linker_factory,
                                                      validation_profiles=profiles)
        run.result, run.state = run.system.generate_with_state(run.request)
        return run, run.result
    anonymous = (lambda inventory, _: default_plan(inventory, anonymous=True))
    run, result = profiled(PlanComposer(anonymous, default_plan))
    record = result.details["document_composition"]
    check("R1. the run's configured SHACL-for-SHACL profiles are part of the composition's acceptance: a plan whose "
          "anonymous PropertyShapes a profile forbids is rejected (profile_violation) and asked again; the named one "
          "is accepted",
          result.status == "READY" and record["status"] == "COMPOSED" and run.calls(COMPOSER) == 2
          and {p["code"] for p in record["composer"]["rejections"][0]["problems"]} == {"profile_violation"}
          and all(isinstance(p, URIRef) for p in parsed(result.shape).objects(None, SH.property)))
    run, result = profiled(PlanComposer(anonymous, anonymous))
    check("    ... and twice refused: FALLBACK, the uncomposed READY document",
          result.status == "READY" and result.details["document_composition"]["status"] == "FALLBACK")

    def merge_targets(inventory, _):
        plan = default_plan(inventory)
        plan["node_shapes"][0]["constraints"] += plan["node_shapes"][1]["constraints"]
        plan["node_shapes"][0]["property_shapes"] += plan["node_shapes"][1]["property_shapes"]
        del plan["node_shapes"][1]
        return plan
    run = run_with(*KITS, composer=PlanComposer(merge_targets, RuntimeError("down")))
    record = run.go().details["document_composition"]["composer"]
    check("R2. the composer's record counts the calls actually made: a rejected plan, then a backend failure, is two "
          "calls (each in model_call_log)",
          record["attempts"] == 2 and record["refused_calls"] == 0 and record["error"]["type"] == "backend"
          and len(call_log(run, "document_composer")) == 2)
    run = run_with(SPARQL, guidance="Prefer SHACL Core.", resolver=ScriptedModel(planning_reply("Prefer SHACL Core.")))
    run.go()
    preference = run.state["constraint_plans"][0]["plan"]["route_preference"]
    check("R3. a single admissible route says so: the planning guidance was not evaluated for this constraint and a "
          "preference for another route is not satisfied (never left implicit)",
          preference["status"] == "NO_ALTERNATIVE" and "not satisfied" in (preference["note"] or ""))
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "bad.txt").write_bytes(b"\xff\xfe not utf-8")
        outcomes = []
        for name in ("bad.txt", "a\0b.txt"):
            try:
                gg.load_default_guidance(root / name)
                outcomes.append("loaded")
            except gg.GuidanceConfigurationError:
                outcomes.append("configuration_error")
            except Exception as exc:
                outcomes.append(type(exc).__name__)
    check("R4. an undecodable default file and an unusable path are configuration errors (invalid_configuration), "
          "never an uncaught exception",
          outcomes == ["configuration_error", "configuration_error"])


# -- V1-V11: every user instruction accounted for (source coverage, real-model regression 2026-11-22) -----------------

R4_USER = ("Prefer SHACL Core components. Email the final file to the data team. "
           "Every Book must also have at least two authors.")
R4_ITEMS = [{"instruction": "Prefer SHACL Core components.", "source": "Prefer SHACL Core components.",
             "responsibilities": ["PLANNING"]},
            {"instruction": "Email the final file to the data team.", "source": "Email the final file to the data team.",
             "responsibilities": [], "note": "an action outside SHACL generation"},
            {"instruction": "Every Book must also have at least two authors.",
             "source": "Every Book must also have at least two authors.", "responsibilities": [],
             "note": "it would add a constraint: guidance never states which constraints exist"}]
NAMES_ES = "Usa nombres descriptivos en español para las Shapes y añade comentarios en español."


def r4_reply(items):
    return resolution(planning="Prefer SHACL Core components.", instructions=items, user=R4_USER)


def parsed_reply(reply, user):
    return gg.parse_resolution(json.dumps(reply), user)


def source_coverage():
    value, error = parsed_reply(SPANISH_REPLY, SPANISH)
    check("V1. several independent instructions, all accounted for: accepted, each with its verbatim source",
          error is None and [i["source"] for i in value["user_instructions"]]
          == [P_SOURCE.rstrip("."), G_SOURCE.rstrip("."), C_SOURCE.rstrip(".")])
    check("V2. Spanish instructions keep the user's own words (accents included) as their source, beside the English "
          "restatement", error is None and value["user_instructions"][1]["source"].startswith("Incluye comentarios")
          and "español" in value["user_instructions"][1]["source"]
          and value["user_instructions"][1]["instruction"].startswith("Include"))
    check("V3. an instruction in several groups is one entry with one source (GENERATION and COMPOSITION)",
          error is None and value["user_instructions"][1]["responsibilities"] == ["GENERATION", "COMPOSITION"])
    value, error = parsed_reply(r4_reply(R4_ITEMS), R4_USER)
    record = gg.resolved_record(gg.load_default_guidance(), R4_USER, value, {}) if value else {}
    check("V4. an instruction outside SHACL generation (email the file) and V5. a semantic request beyond any group's "
          "authority are accepted only as unassigned, with their reasons and sources",
          error is None and [(u["source"], bool(u["note"])) for u in record["unassigned_instructions"]]
          == [("Email the final file to the data team", True),
              ("Every Book must also have at least two authors", True)])
    dropped = parsed_reply(r4_reply([R4_ITEMS[0], R4_ITEMS[2]]), R4_USER)[1]
    check("V6. the real-model defect: an instruction omitted entirely (the email) is refused as incomplete_coverage, "
          "the feedback quoting the exact uncovered text",
          dropped is not None and dropped["type"] == gg.INCOMPLETE_COVERAGE
          and "'Email the final file to the data team'" in dropped["message"])
    twice = parsed_reply(r4_reply([R4_ITEMS[0], R4_ITEMS[1], dict(R4_ITEMS[1])]), R4_USER)[1]
    translated = parsed_reply(r4_reply([{**R4_ITEMS[0], "source": "Prefiere componentes SHACL Core."},
                                        *R4_ITEMS[1:]]), R4_USER)[1]
    overlapping = parsed_reply(r4_reply([{**R4_ITEMS[0], "source": "Prefer SHACL Core components. Email the final"},
                                         *R4_ITEMS[1:]]), R4_USER)[1]
    missing_key = parsed_reply(r4_reply([{k: v for k, v in R4_ITEMS[0].items() if k != "source"}, *R4_ITEMS[1:]]),
                               R4_USER)[1]
    check("V7. duplicate, invalid (a translation instead of the user's words), overlapping or missing sources are "
          "refused, each with its exact reason",
          twice and twice["type"] == gg.INCOMPLETE_COVERAGE and "overlaps" in twice["message"]
          and translated and translated["type"] == gg.INCOMPLETE_COVERAGE and "not an exact excerpt" in translated["message"]
          and overlapping and "overlaps" in overlapping["message"]
          and missing_key and missing_key["type"] == "invalid_schema" and "source" in missing_key["message"])
    default = gg.load_default_guidance()
    model = ScriptedModel(r4_reply([R4_ITEMS[0], R4_ITEMS[2]]), r4_reply(R4_ITEMS))
    record = GenerationGuidanceResolverAgent(lambda: model).resolve(default, R4_USER)
    retry = model.calls[1][-1].content
    check("V8. the bounded repair: an omission is asked again once with the exact uncovered text, then accepted "
          "(attempts 2, retry_reason incomplete_coverage)",
          len(model.calls) == 2 and record["resolution"]["attempts"] == 2
          and record["resolution"]["retry_reason"] == gg.INCOMPLETE_COVERAGE
          and "Email the final file to the data team" in retry and len(record["unassigned_instructions"]) == 2)
    failing = run_with(CORE, guidance=R4_USER,
                       resolver=ScriptedModel(r4_reply([R4_ITEMS[0]]), r4_reply([R4_ITEMS[0]])))
    failed = failing.go()
    check("V9. an omission that persists stops the run explicitly (no default in silence, no pipeline call)",
          failed.status == "FAILED" and failed.details["system_error"]["type"] == "guidance_resolution_failed"
          and "not accounted for" in failed.details["system_error"]["message"]
          and failing.calls("decomposer") == 0 and failing.calls(COMPOSER) == 0)
    drift = [{**SPANISH_REPLY["user_instructions"][0], "instruction": "Prefer SHACL-SPARQL for complex constraints."},
             *SPANISH_REPLY["user_instructions"][1:]]
    value, error = parsed_reply({**SPANISH_REPLY, "user_instructions": drift}, SPANISH)
    check("V10. LIMIT, made explicit: a restatement that changes the meaning (\"for the constraints\" -> \"for complex "
          "constraints\") is NOT detected; coverage is structural only. The user's own words stay recorded for audit",
          error is None and value["user_instructions"][0]["instruction"] == "Prefer SHACL-SPARQL for complex constraints."
          and value["user_instructions"][0]["source"] == P_SOURCE.rstrip("."))
    joined = resolution(instructions=[
        {"instruction": "Use descriptive Shape names in Spanish.", "source": "usa nombres descriptivos en español para "
         "las  Shapes y", "responsibilities": ["COMPOSITION"]},
        {"instruction": "Add comments in Spanish.", "source": "añade comentarios en español",
         "responsibilities": ["COMPOSITION"]}], user=NAMES_ES)
    value, error = parsed_reply(joined, NAMES_ES)
    unjoined = parsed_reply(resolution(instructions=[{**joined["user_instructions"][0],
                                                      "source": "Usa nombres descriptivos en español para las Shapes"},
                                                     joined["user_instructions"][1]], user=NAMES_ES), NAMES_ES)[1]
    check("V11. whitespace, case and surrounding punctuation aside, a source is the user's text, recorded as the user "
          "wrote it; a connecting word left outside every source ('y') is refused",
          error is None and value["user_instructions"][0]["source"] == "Usa nombres descriptivos en español para las "
          "Shapes y" and unjoined is not None and "'y'" in unjoined["message"])


# -- W1-W6: the Composer receives the user's original COMPOSITION instructions ------------------------------------------

def composition_sources():
    lossy = resolution(generation=GENERATION_TEXT, composition="One NodeShape per entity.")
    run = run_with(*KITS, guidance=SPANISH, resolver=ScriptedModel(lossy))
    result = run.go()
    sent = run.models[COMPOSER].payloads()[0]
    check("W1. the real-model defect: a COMPOSITION instruction the rewritten group omits (Spanish comments) still "
          "reaches the Composer, verbatim, beside the group's text",
          sent["composition_guidance"] == "One NodeShape per entity."
          and G_SOURCE.rstrip(".") in sent["user_composition_instructions"])
    check("W2. W3. W4. every COMPOSITION instruction, in the user's order and words (the Spanish comments one once, "
          "though also GENERATION); the planning-only one is not sent",
          sent["user_composition_instructions"] == [G_SOURCE.rstrip("."), C_SOURCE.rstrip(".")]
          and P_SOURCE.rstrip(".") not in sent["user_composition_instructions"]
          and gg.composition_instructions(run.state) == (G_SOURCE.rstrip("."), C_SOURCE.rstrip(".")))
    only_generation = resolution(instructions=[
        {"instruction": PLANNING_TEXT, "source": P_SOURCE, "responsibilities": ["PLANNING"]},
        {"instruction": GENERATION_TEXT, "source": G_SOURCE, "responsibilities": ["GENERATION"]},
        {"instruction": "One NodeShape per entity.", "source": C_SOURCE, "responsibilities": ["COMPOSITION"]}],
        planning=PLANNING_TEXT, generation=GENERATION_TEXT)
    gen_run = run_with(CORE, guidance=SPANISH, resolver=ScriptedModel(only_generation),
                       planner=ScriptedModel(advice("CORE")))
    gen_run.go()
    check("W4. a generation-only instruction is not sent to the Composer",
          gen_run.models[COMPOSER].payloads()[0]["user_composition_instructions"] == [C_SOURCE.rstrip(".")])
    composer = result.details["document_composition"]["composer"]
    check("W5. provenance: the composer's record lists exactly the original instructions it was given",
          composer["user_composition_instructions"] == [G_SOURCE.rstrip("."), C_SOURCE.rstrip(".")]
          and composer["prompt_version"] == "document-composer-prompt/6")  # (authorized): /4 -> /5
    plain = run_with(*KITS)
    plain_result = plain.go()
    sent = plain.models[COMPOSER].payloads()[0]
    check("W6. without user guidance nothing changes: no resolver call, the default text, no user instruction",
          plain.calls(RESOLVER) == 0 and sent["composition_guidance"] == gg.load_default_guidance().text
          and sent["user_composition_instructions"] == []
          and plain_result.details["document_composition"]["composer"]["user_composition_instructions"] == []
          and gg.composition_instructions(plain.state) == ())
    system = system_text(run.models[COMPOSER].calls[0])
    check("W7. the Composer's prompt makes the originals authoritative: applied even when the group omits them, the "
          "user winning a conflict with a default convention, a duplicate never a conflict, never a semantic change",
          "apply every one of them even when composition_guidance omits or rephrases it" in system
          and "the user's instruction wins" in system and "is one instruction, not a conflict" in system
          and "never authorize a semantic change" in system)


# -- N1-N6: public names never expose internal identifiers by default (real-model regression 2026-11-22) -------------

def leaking(inventory, guidance=None, *, node=None, nested=None, override=None):
    """default_plan with internal-looking names forced in: the first NodeShape, and/or the first renameable nested
    shape, named as the real model did."""
    plan = default_plan(inventory)
    if node:
        plan["node_shapes"][0]["name"] = node
    if nested:
        handle = next(n["handle"] for n in inventory["nested_shapes"] if n["renameable"])
        plan["shape_names"] = {handle: nested}
    if override is not None:
        plan["internal_identifiers_requested"] = override
    return plan


def public_names():
    run = run_with(*KITS, composer=PlanComposer(lambda inv, _: leaking(inv, node="R1-C1")))
    result = run.go()
    composition = result.details["document_composition"]
    retry = run.models[COMPOSER].calls[1][-1].content if len(run.models[COMPOSER].calls) > 1 else ""
    check("N1. default guidance: a NodeShape named after an internal id ('R1-C1') is refused with feedback naming the "
          "name, the identifier and the constraint; the retry's descriptive plan is COMPOSED",
          composition["status"] == "COMPOSED" and len(run.models[COMPOSER].calls) == 2
          and "'R1-C1'" in retry and "constraint C1" in retry and "internal_identifier" in retry
          and composition["composer"]["rejections"][0]["problems"][0]["code"] == "internal_identifier"
          and not any("R1-C" in s for s in node_shapes(parsed(result.shape))))
    check("N6. no semantic change through a naming correction: the composed document validates as the internal one",
          results(parsed(result.shape)) == results(internal_of(run)))
    sparql = run_with(SPARQL, composer=PlanComposer(lambda inv, _: leaking(inv, nested="R1-C1-sparql"),
                                                    lambda inv, _: leaking(inv, nested="R1-C1-sparql")))
    sparql_result = sparql.go()
    composition = sparql_result.details["document_composition"]
    check("N2. a nested SPARQL shape named 'R1-C1-sparql' (the e2e leak) twice: FALLBACK with the reason, the "
          "uncomposed document delivered unchanged",
          composition["status"] == "FALLBACK" and "internal identifier" in composition["reason"]
          and len(sparql.models[COMPOSER].calls) == 2
          and results(parsed(sparql_result.shape)) == results(internal_of(sparql)))
    ask = "Keep Text2SHACL's internal identifiers such as R1-C1 in the shape names."
    keep = resolution(user=ask)
    allowed = run_with(*KITS, guidance=ask, resolver=ScriptedModel(keep),
                       composer=PlanComposer(lambda inv, _: leaking(inv, node="R1-C1", override=ask)))
    allowed_result = allowed.go()
    composition = allowed_result.details["document_composition"]
    check("N3. an explicit user instruction lifts the default: the plan quotes it (internal_identifiers_requested) "
          "and its internal names are COMPOSED at once, the override recorded",
          composition["status"] == "COMPOSED" and len(allowed.models[COMPOSER].calls) == 1
          and composition["composer"]["internal_identifiers_requested"] == ask
          and any(s.endswith("/R1-C1") for s in node_shapes(parsed(allowed_result.shape))))
    forged = run_with(*KITS, composer=PlanComposer(lambda inv, _: leaking(inv, node="R1-C1", override=ask)))
    forged.go()
    problems = forged.result.details["document_composition"]["composer"]["rejections"][0]["problems"]
    check("N4. without user guidance no override exists: quoting an instruction the user never gave is refused "
          "(naming_override_unsupported) with the leak itself",
          [p["code"] for p in problems] == ["naming_override_unsupported", "internal_identifier"]
          and "no user composition instructions" in problems[0]["message"])
    fine = run_with(*KITS, composer=PlanComposer(lambda inv, _: leaking(inv, node="LibroShape")))
    fine_result = fine.go()
    check("N5. any descriptive name is the model's choice: no imposed style ('LibroShape' accepted at once)",
          fine_result.details["document_composition"]["status"] == "COMPOSED" and len(fine.models[COMPOSER].calls) == 1)


def main():
    configuration()
    resolver_agent()
    no_user_guidance()
    distribution()
    hybrid_planner()
    generation_block()
    composer()
    drafts_and_batch()
    tracing()
    semantic_preservation()
    review_findings()
    source_coverage()
    composition_sources()
    public_names()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
