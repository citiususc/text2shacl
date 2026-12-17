"""RequirementDecomposerAgent with a scripted model — no network, no ontology.

Also checks that the ontology-grounded package stays independent of any other
multi-agent system.

    python tests/unit/understanding/test_requirement_decomposer.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import ast
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(str(TEST_ROOT), "src")

from langchain_core.messages import AIMessage  # noqa: E402

from text2shacl.workflows import Agent, AgentState, GenerationRequest  # noqa: E402
from text2shacl.understanding.requirement_decomposer import (  # noqa: E402
    DECOMPOSER_PROMPT_FILE as PROMPT_FILE,
    RequirementDecomposerAgent,
    parse_decomposition,
)
from text2shacl.workflows.state import WorkflowState  # noqa: E402

PACKAGES = os.path.join(SRC, "text2shacl", "workflows")
CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


class ScriptedModel:
    """Returns the scripted replies in order; an exception in the script is raised."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def invoke(self, messages):
        self.calls.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return AIMessage(content=reply)


class RecordingRequest:
    """A GenerationRequest that remembers which fields were read."""

    def __init__(self, request):
        self._request = request
        self.read = set()

    def __getattr__(self, name):
        self.read.add(name)
        return getattr(self._request, name)


ONTOLOGY_MARKER = "@prefix secret: <http://example.org/ONTOLOGY-MARKER#> ."
GUIDANCE_MARKER = "GUIDANCE-MARKER: use sh:minCount everywhere"


def request(constraint, domain_context=None):
    return GenerationRequest(
        constraint=constraint,
        ontology=ONTOLOGY_MARKER,
        domain_context=domain_context,
        shacl_generation_guidance=GUIDANCE_MARKER,
    )


def reply(*constraints):
    return json.dumps({"constraints": [{"text": t, "logical_operator": op} for t, op in constraints]})


def decompose(constraint, *replies, domain_context=None):
    model = ScriptedModel(*replies)
    update = RequirementDecomposerAgent(model)({"request": request(constraint, domain_context)})
    return update, model


def shape(update):
    return [(c["constraint_id"], c["text"], c["logical_operator"]) for c in update["constraints"]]


def text_of(messages):
    return "\n".join(m.content for m in messages)


def imports(path):
    tree = ast.parse(open(path).read())
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def package_files(name):
    """Every .py file of a package, subpackages included, relative to it."""
    root = os.path.join(PACKAGES, name)
    return sorted(os.path.relpath(os.path.join(directory, file), root)
                  for directory, _, files in os.walk(root) if "__pycache__" not in directory
                  for file in files if file.endswith(".py"))


def package_imports(name):
    return {module for file in package_files(name)
            for module in imports(os.path.join(PACKAGES, name, file))}


def main():
    # -- contract ----------------------------------------------------------
    # A TypedDict's runtime bases are (dict,) and ``__orig_bases__`` depends on the Python version (absent before
    # 3.12): the inheritance is checked where it is declared, and its effect through the documented key sets.
    state_file = sys.modules[WorkflowState.__module__].__file__
    state_tree = ast.parse(open(state_file, encoding="utf-8").read())
    declared = next(node for node in state_tree.body
                    if isinstance(node, ast.ClassDef) and node.name == "WorkflowState")
    imports_base = any(isinstance(node, ast.ImportFrom) and node.module == "text2shacl.workflows.base"
                       and any(a.name == "AgentState" and a.asname is None for a in node.names)
                       for node in state_tree.body)

    def keys(typed_dict):
        return typed_dict.__required_keys__ | typed_dict.__optional_keys__

    check("WorkflowState extends AgentState: declared `class WorkflowState(AgentState, "
          "total=False)` with the contract's AgentState, and it has every AgentState key",
          [ast.unparse(base) for base in declared.bases] == ["AgentState"]
          and [(k.arg, ast.unparse(k.value)) for k in declared.keywords] == [("total", "False")]
          and imports_base and keys(AgentState) <= keys(WorkflowState))
    check("WorkflowState declares only the fields its agents (and the orchestrator's "
          "execution failures, implementation route fallbacks and final-attempt flag) write",
          set(WorkflowState.__annotations__)
          == {"request",
              # the run's one Effective SHACL Generation Guidance (the orchestrator's).
              "generation_guidance", "constraints", "excluded_statements", "unresolved_candidates", "decomposition_error", "ontology_linking_results", "ontology_linking_errors",
              # The Linker's requirement-level records (R.M<k>, owned by the requirement).
              "requirement_linking_results", "requirement_linking_errors",
              "ontology_target_selections", "ontology_target_selection_errors",
              "ontology_graph", "ontology_terms", "constraint_grounding_inputs",
              "ontology_contexts", "ontology_context_error",
              "semantic_groundings", "semantic_grounding_error",
              "constraint_plans", "constraint_planning_error",
              "core_artifacts", "core_generation_error",
              "sparql_artifacts", "sparql_generation_error",

              "direct_sparql_synthesis_results", "direct_sparql_synthesis_error",
              # The IR-free route's records, written only by the ablations without_semantic_ir and
              # without_understanding (absent from full's state).
              "ir_free_authorities", "ir_free_authority_error", "constraint_strategies", "constraint_strategy_error",
              "ir_free_generation_results", "ir_free_generation_error",
              "constraint_validations", "constraint_validation_error",
              "constraint_critiques", "constraint_critic_error",
              "constraint_corrections", "constraint_correction_error",
              "constraint_execution_failures", "implementation_fallbacks", "final_context_attempt",
              "integration_result", "integration_error",
              "serialization_result", "serialization_error",
              "final_document_validation", "final_document_validation_error"})
    from text2shacl.workflows.full import workflow as system_module
    from text2shacl.understanding.linking.node import OntologyLinkerAgent
    from text2shacl.understanding.target_selection.node import OntologyTargetSelectorAgent

    declared = set(WorkflowState.__annotations__)
    linking = {OntologyLinkerAgent.name: ("ontology_linking_results", "ontology_linking_errors"),
               OntologyTargetSelectorAgent.name: ("ontology_target_selections", "ontology_target_selection_errors")}
    check("every per-constraint agent's output and error fields (_OUTPUTS, _SNAPSHOT_OUTPUTS) are declared state "
          "fields; the Linker's and the Target Selector's are theirs alone, under the constraint-local error policy; "
          "every list keyed by constraint",
          all({result, error} <= declared for result, error in system_module._OUTPUTS.values())
          and {"ontology_linker", "ontology_target_selector"} <= set(system_module.CONSTRAINT_LOCAL_ERRORS)
          and all(system_module._SNAPSHOT_OUTPUTS[name][:2] == fields for name, fields in linking.items())
          and all(field is None or field in declared and field in system_module._KEYED
                  for fields in system_module._SNAPSHOT_OUTPUTS.values() for field in fields)
          and all([agent for agent, fields in {**system_module._OUTPUTS, **system_module._SNAPSHOT_OUTPUTS}.items()
                   if field in fields] == [owner] for owner, owned in linking.items() for field in owned))
    writes = {agent.name: set(agent({"constraints": []}))
              for agent in (OntologyLinkerAgent(lambda linking_input: None),
                            OntologyTargetSelectorAgent(lambda selection_input: None))}
    check("the Linker and the Target Selector really write their two fields (and only them)",
          writes == {name: set(fields) for name, fields in linking.items()})
    agent = RequirementDecomposerAgent(ScriptedModel())
    check("RequirementDecomposerAgent is an Agent named requirement_decomposer",
          isinstance(agent, Agent) and agent.name == "requirement_decomposer")

    # -- decompositions ------------------------------------------------------
    simple = "Every book must have a title."
    update, _ = decompose(simple, reply((simple, None)))
    check("simple requirement -> one simple constraint C1",
          shape(update) == [("C1", simple, None)])
    check("a constraint keeps the whole source requirement and its own text",
          update["constraints"][0]["source_requirement"] == simple
          and update["constraints"][0]["text"] == simple)

    both = "Every person must have a name and a birth date."
    update, _ = decompose(both, reply(("Every person must have a name.", None),
                                      ("Every person must have a birth date.", None)))
    check("separable AND -> two simple constraints C1, C2",
          shape(update) == [("C1", "Every person must have a name.", None),
                            ("C2", "Every person must have a birth date.", None)])
    check("each split constraint keeps the full source requirement",
          {c["source_requirement"] for c in update["constraints"]} == {both})

    either = "A contact must have an email address or a phone number."
    update, _ = decompose(either, reply((either, "OR")))
    check("OR -> one composite OR constraint", shape(update) == [("C1", either, "OR")])

    exactly_one = "A payment is either by card or by transfer, but not both."
    update, _ = decompose(exactly_one, reply((exactly_one, "XOR")))
    check("XOR -> one composite XOR constraint", shape(update) == [("C1", exactly_one, "XOR")])

    not_both = "A product must not be both discontinued and on sale."
    update, _ = decompose(not_both, reply((not_both, "NOT")))
    check("essential NOT -> one composite NOT constraint", shape(update) == [("C1", not_both, "NOT")])

    conditional = "If an order has been shipped, it must have a shipping date."
    update, _ = decompose(conditional, reply((conditional, "IF_THEN")))
    check("IF/THEN -> one composite IF_THEN constraint",
          shape(update) == [("C1", conditional, "IF_THEN")])

    three = ("Every invoice must have a number, an amount greater than zero, "
             "and either a customer or a supplier.")
    three_reply = reply(("Every invoice must have a number.", None),
                        ("Every invoice must have an amount greater than zero.", None),
                        ("Every invoice must have either a customer or a supplier.", "OR"))
    update, _ = decompose(three, three_reply)
    check("IDs are C1, C2, C3 in the order the model listed the constraints",
          [c["constraint_id"] for c in update["constraints"]] == ["C1", "C2", "C3"]
          and [c["text"] for c in update["constraints"]] == [
              "Every invoice must have a number.",
              "Every invoice must have an amount greater than zero.",
              "Every invoice must have either a customer or a supplier."])
    again, _ = decompose(three, three_reply)
    check("the same ordered reply decomposed twice gives identical constraints and IDs",
          again == update)
    check("parsing the same reply twice gives the same pairs",
          parse_decomposition(three_reply) == parse_decomposition(three_reply))

    fenced = "```json\n" + reply((simple, None)) + "\n```"
    update, _ = decompose(simple, fenced)
    check("a reply wrapped in a markdown fence is accepted", shape(update) == [("C1", simple, None)])

    # -- partial update ------------------------------------------------------
    update, _ = decompose(simple, reply((simple, None)))
    check("success returns constraints and both coverage records",
          set(update) == {"constraints", "excluded_statements", "unresolved_candidates"}
          and update["excluded_statements"] == update["unresolved_candidates"] == [])

    # -- failures ------------------------------------------------------------
    update, model = decompose(simple, "Sure! The constraint is: every book has a title.",
                              reply((simple, None)))
    check("malformed JSON then valid JSON -> one format retry, then success",
          len(model.calls) == 2 and shape(update) == [("C1", simple, None)]
          and set(update) == {"constraints", "excluded_statements", "unresolved_candidates"}
          and update["excluded_statements"] == update["unresolved_candidates"] == [])
    retry_tail = model.calls[1][len(model.calls[0]):]
    check("the retry shows the model its reply and why it was rejected",
          len(retry_tail) == 2 and isinstance(retry_tail[0], AIMessage)
          and retry_tail[0].content.startswith("Sure!")
          and "not valid JSON" in retry_tail[1].content)

    update, model = decompose(simple, "not json", "{still not json")
    check("malformed JSON twice -> malformed_json error, no constraints, two calls",
          len(model.calls) == 2 and update["constraints"] == []
          and update["decomposition_error"]["type"] == "malformed_json"
          and set(update) == {"constraints", "decomposition_error", "excluded_statements", "unresolved_candidates"}
          and update["excluded_statements"] == update["unresolved_candidates"] == [])

    and_operator = reply((both, "AND"))
    update, model = decompose(both, and_operator, and_operator)
    check("an unknown logical_operator (AND) -> invalid_schema error after the retry",
          len(model.calls) == 2 and update["decomposition_error"]["type"] == "invalid_schema")

    update, model = decompose(simple, json.dumps([{"text": simple}]), json.dumps({"items": []}))
    check("a JSON reply without a constraints list -> invalid_schema error",
          update["decomposition_error"]["type"] == "invalid_schema" and update["constraints"] == [])

    update, model = decompose(simple, json.dumps({"constraints": [{"text": "  "}]}),
                              json.dumps({"constraints": [{"logical_operator": None}]}))
    check("a constraint without text -> invalid_schema error",
          update["decomposition_error"]["type"] == "invalid_schema")

    update, model = decompose(simple, json.dumps({"constraints": []}))
    check("empty decomposition -> empty error, not a silent success, no retry",
          len(model.calls) == 1 and update["constraints"] == []
          and update["decomposition_error"]["type"] == "empty")

    update, model = decompose(simple, TimeoutError("gateway timed out"))
    check("backend failure -> backend error, no retry",
          len(model.calls) == 1 and update["constraints"] == []
          and update["decomposition_error"] == {"type": "backend",
                                                "message": "TimeoutError: gateway timed out"})

    # -- what the agent reads ------------------------------------------------
    recorded = RecordingRequest(request(simple, domain_context="Library catalogue."))
    model = ScriptedModel(reply((simple, None)))
    RequirementDecomposerAgent(model)({"request": recorded})
    check("the decomposer reads only constraint and domain_context from the request",
          recorded.read == {"constraint", "domain_context"})
    prompt = text_of(model.calls[0])
    check("the prompt carries neither the ontology nor the SHACL generation guidance",
          "ONTOLOGY-MARKER" not in prompt and "GUIDANCE-MARKER" not in prompt)
    check("the prompt carries the requirement and the domain context",
          simple in prompt and "Library catalogue." in prompt)
    _, model = decompose(simple, reply((simple, None)))
    check("a missing domain context is rendered as (none)",
          "for interpreting the wording only):\n(none)" in text_of(model.calls[0]))

    # -- prompt and independence ---------------------------------------------
    check("the prompt is a resources/prompts/*.json file (packaged as data)",
          PROMPT_FILE.parent == __import__("pathlib").Path(SRC, "text2shacl", "resources", "prompts", "understanding")
          and PROMPT_FILE.suffix == ".json" and PROMPT_FILE.is_file())

    grounded = package_imports("full")
    shared = ("text2shacl.workflows.base", "text2shacl.workflows.state", "text2shacl.runtime.tracing",
              "text2shacl.workflows.full")
    check("ontology_grounded imports no other multi-agent system (only base, tracing and itself)",
          all(m.startswith(shared) or m in ("text2shacl.workflows",) for m in grounded
              if m.startswith("text2shacl.workflows")))
    check("ontology_grounded imports LangGraph only in system.py, and never text2shacl.application",
          not any(m.split(".")[0] == "langgraph" or m.startswith("text2shacl.application")
                  for file in package_files("full") if file != "workflow.py"
                  for m in imports(os.path.join(PACKAGES, "full", file)))
          and not any(m.startswith("text2shacl.application") for m in grounded))
    private = sorted(f"{node.module}.{alias.name}"
                     for file in package_files("full")
                     for node in ast.walk(ast.parse(open(os.path.join(PACKAGES, "full", file)).read()))
                     if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("text2shacl")
                     for alias in node.names if alias.name.startswith("_"))
    check(f"ontology_grounded imports no private helper from text2shacl ({private or 'none'})", not private)
    from pathlib import Path
    from tests.architecture.test_multiagent_system_structure import layout_problems, defined_agents, registered_agents
    from text2shacl.workflows.full import workflow
    current_root = Path(SRC) / "text2shacl"
    expected = {spec.implementation: getattr(workflow, spec.implementation).__module__.removeprefix("text2shacl.").replace(".", "/") + ".py"
                for spec in workflow.AGENT_SPECS}
    registered = registered_agents()  # full's agents and those its registered variants add
    check("full contains only orchestration; each conceptual agent has exactly one definition in its reusable phase",
          not layout_problems(current_root, registered)
          and set(defined_agents(current_root)) == set(registered) and set(expected) <= set(registered))
    import text2shacl.workflows as systems
    check("the registry exports FullWorkflow, the default, beside its registered variants",
          "full" in systems.available_systems() and systems.default_system() == "full"
          and "FullWorkflow" in systems.__all__
          and type(systems.create_system("full")).__name__ == "FullWorkflow")

    segmentation()

    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


def segmentation():
    """ABF06: a sentence whose full stop has no space after it ("value.If") is still its own statement for the
    coverage rule; a token whose dot belongs to it (an IRI, a prefixed name, a path, an abbreviation, a number) is never
    split. Reproduced on the reserved dcat-20 requirement, through its own demonstration of the Decomposer."""
    import re
    from text2shacl.understanding.grounding import semantic_completion as completion
    split = getattr(completion, "requirement_sentences", None)
    check("the coverage rule's segmentation is one shared function (requirement_sentences)", callable(split))
    if not callable(split):
        return
    sets = json.load(open(os.path.join(str(TEST_ROOT), "evaluation", "nl2shacl", "nl2shacl-demonstrations.json"),
                          encoding="utf-8"))["sets"]
    demonstration = next(d for d in sets["dcat"]["demonstrations"] if d["agent"] == "requirement_decomposer")
    requirement = demonstration["user"].split("Requirement:\n", 1)[1].strip()
    starts = ("When curating", "If provided, at most", "These dates", "If provided, the publisher", "Similarly",
              "If specified", "You can further", "The dataset may", "To facilitate", "Finally", "Any violation")
    sentences = split(requirement)
    check(f"dcat-20 reads as its 11 statements, each starting where the text does ({len(sentences)})",
          len(sentences) == len(starts) and all(s.startswith(w) for s, w in zip(sentences, starts)))
    positions = [requirement.find(s) for s in sentences]
    check("each statement is verbatim and in order (its offset in the requirement is unchanged)",
          all(p >= 0 for p in positions) and positions == sorted(positions)
          and "".join(re.sub(r"\s+", "", s) for s in sentences) == re.sub(r"\s+", "", requirement))
    update, model = decompose(requirement, demonstration["assistant"])
    check("dcat-20 decomposed by its demonstration: 33 constraints, no unresolved candidate, no classification call",
          len(update["constraints"]) == 33 and update["unresolved_candidates"] == [] and len(model.calls) == 1)
    for text, expected in (
            ("Every Person must have a name.If provided, the age must be an integer.",
             ["Every Person must have a name.", "If provided, the age must be an integer."]),
            ("It must be done!Then stop?Yes.", ["It must be done!", "Then stop?", "Yes."]),
            ("Each value must be an instance of http://example.org/ns.Person and of ex:Agent.Person here.",
             ["Each value must be an instance of http://example.org/ns.Person and of ex:Agent.Person here."]),
            ("Use the class dct:Frequency.If unsure, ask.", ["Use the class dct:Frequency.If unsure, ask."]),
            ("The ratio must be at most 2.5.Every item has one.",
             ["The ratio must be at most 2.5.Every item has one."]),
            ("Write to curator@example.Org today.", ["Write to curator@example.Org today."]),
            ("Use a standard, e.g.ISO dates, i.e.Dates in UTC.", ["Use a standard, e.g.ISO dates, i.e.Dates in UTC."]),
            ("Read www.example.Com first.", ["Read www.example.Com first."]),
            ("Store it in data.CSV files.", ["Store it in data.CSV files."]),
            ("People need names. Buildings need addresses.\nRooms need numbers.",
             ["People need names.", "Buildings need addresses.", "Rooms need numbers."])):
        check(f"segmentation of {text!r}", split(text) == expected)


if __name__ == "__main__":
    main()
