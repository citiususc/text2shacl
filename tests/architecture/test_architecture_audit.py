"""Text2SHACL's one architecture, audited structurally: the removed components cannot be imported, no executable code
in ``src/text2shacl`` names them (an AST walk over code and string constants, never docstrings or comments), a run builds
the model roles of the pipeline and no other, and each decision has one owner — the Ontology Linker links, the
Target Selector (or the configuration) decides the focus, Ontology Context retrieves evidence, the Semantic Grounder
interprets the condition.

No model, no provider.

    python tests/architecture/test_architecture_audit.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import ast
import importlib
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)
SRC = os.path.join(REPO, "src")

import tests.support.workflow as scenarios  # noqa: E402
from tests.unit.understanding.test_ontology_linker_config import document  # noqa: E402

import text2shacl.inference.models as inference_models  # noqa: E402
import text2shacl.understanding as understanding_agents  # noqa: E402
import text2shacl.generation as generation_agents  # noqa: E402
import text2shacl.composition as composition_agents  # noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.config import AGENT_ROLES, RunConfigError, parse_run_config  # noqa: E402

CHECKS = []
PACKAGE = "text2shacl.workflows.full"
# Where they would live in the phase layout (2026-12-03); any file of that name anywhere is refused below.
REMOVED_MODULES = (f"{PACKAGE}.understanding.agents.target_identifier",
                   f"{PACKAGE}.understanding.agents.ontology_linking_comparator",
                   f"{PACKAGE}.generation.legacy_authority", "text2shacl.ontology_linking_comparison")
REMOVED_NAMES = ("ConstraintIdentification", "target_identifications", "target_identifier", "TargetIdentifierAgent",
                 "effective_identification", "ontology_linking_comparison", "OntologyLinkingComparatorAgent",
                 "LEGACY_AUTHORITY", "legacy_authority", "GrounderResolutions", "selected_by")
PSEUDO_MENTIONS = (".T", ".P", ".V")
# Who may make each decision: the modules that link a mention to an ontology URI, and those that decide a focus.
LINKERS = ("text2shacl.understanding.linking.decision", "text2shacl.understanding.linking.agent", "text2shacl.understanding.linking.runner",
           'text2shacl.understanding.linking.factory', 'text2shacl.understanding.linking.node')
SELECTORS = ("text2shacl.understanding.target_selection.selector", "text2shacl.understanding.target_selection.runner",
             'text2shacl.understanding.target_selection.factory', 'text2shacl.understanding.target_selection.node')
# The producers of those decisions (and of their candidates): no consumer imports them.
PRODUCERS = ("text2shacl.understanding.linking.decision", "text2shacl.understanding.linking.agent", "text2shacl.understanding.linking.runner",
             "text2shacl.understanding.linking.mention_extractor", "text2shacl.ontology.retrieval.candidates",
             "text2shacl.ontology.retrieval.combination", "text2shacl.understanding.target_selection.selector",
             "text2shacl.understanding.target_selection.runner", 'text2shacl.understanding.linking.factory',
             'text2shacl.understanding.target_selection.factory')
CONSUMERS = ("text2shacl.understanding.context.seed", "text2shacl.understanding.context.retrieval", "text2shacl.understanding.grounding.grounding_input",
             "text2shacl.understanding.grounding.grounder", 'text2shacl.understanding.context.node',
             'text2shacl.understanding.grounding.node', 'text2shacl.understanding.grounding.factory',
             'text2shacl.understanding.context.initial_retrieval', 'text2shacl.understanding.context.expansion',
             'text2shacl.generation.validation.authority', 'text2shacl.generation.direct_sparql.synthesis',
             'text2shacl.generation.direct_sparql.synthesizer',
             'text2shacl.generation.critic.agent', 'text2shacl.generation.corrector',
             'text2shacl.generation.validation.validator', 'text2shacl.generation.hitl_draft_fallback')


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def modules():
    """Every module of src/text2shacl: (dotted name, parsed tree)."""
    found = []
    for directory, _, files in os.walk(os.path.join(SRC, "text2shacl")):
        for file in sorted(files):
            if file.endswith(".py"):
                path = os.path.join(directory, file)
                name = os.path.relpath(path, SRC)[:-3].replace(os.sep, ".").removesuffix(".__init__")
                with open(path, encoding="utf-8") as handle:
                    found.append((name, ast.parse(handle.read(), path)))
    return found


def docstrings(tree):
    """The docstring nodes of a module and of its classes and functions: text, never code."""
    nodes = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) \
                    and isinstance(first.value.value, str):
                nodes.add(id(first.value))
    return nodes


def code_words(tree):
    """The names, attributes, imports, keywords, definitions and string constants (docstrings apart) of a
    module's code."""
    words, skip = set(), docstrings(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            words.add(node.id)
        elif isinstance(node, ast.Attribute):
            words.add(node.attr)
        elif isinstance(node, ast.ImportFrom):
            words |= {node.module or "", *(alias.name for alias in node.names)}
        elif isinstance(node, ast.Import):
            words |= {alias.name for alias in node.names}
        elif isinstance(node, ast.keyword) and node.arg:
            words.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            words.add(node.name)
        elif isinstance(node, ast.arg):
            words.add(node.arg)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip:
            words.add(node.value)
    return words


def imported(tree, name):
    """The text2shacl modules ``tree`` (the module ``name``) imports, relative imports resolved."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parent = name.rsplit(".", node.level)[0]
                base = f"{parent}.{base}" if base else parent
            found.add(base)
            found |= {f"{base}.{alias.name}" for alias in node.names}
        elif isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
    return {module for module in found if module.startswith("text2shacl")}


def main():
    import_closure_checks()
    tree = dict(modules())
    removed_name_checks(tree)
    model_lifecycle_checks()
    ownership_checks(tree)
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


# -- 69: import closure --------------------------------------------------------------------------------------

def import_closure_checks():
    def unresolvable(module):
        try:
            return importlib.util.find_spec(module) is None
        except ModuleNotFoundError:
            return True

    check(f"the removed modules cannot be resolved by any import: {', '.join(REMOVED_MODULES)}",
          all(unresolvable(module) for module in REMOVED_MODULES))
    for module in REMOVED_MODULES:
        try:
            importlib.import_module(module)
            refused = False
        except ModuleNotFoundError:
            refused = True
        check(f"import {module}: ModuleNotFoundError (no shim, no re-export)", refused)
    check("the agents package exports no Target Identifier and no linking comparator",
          not any({"TargetIdentifierAgent", "OntologyLinkingComparatorAgent"} & set(dir(agents_package))
                  or {"target_identifier", "ontology_linking_comparator"} & set(vars(agents_package))
                  for agents_package in (understanding_agents, generation_agents, composition_agents)))
    grounder = importlib.import_module('text2shacl.understanding.grounding.node')
    context = importlib.import_module('text2shacl.understanding.context.node')
    check("agents.semantic_grounder is the Semantic Grounder over the core (ground_constraint through its runtime), "
          "agents.ontology_context the retrieval-only Ontology Context — neither keeps a removed symbol",
          grounder.SemanticGrounderAgent.__module__ == grounder.__name__
          and "text2shacl.understanding.grounding.factory" in imported(ast.parse(open(grounder.__file__).read()),
                                                                          grounder.__name__)
          and not set(REMOVED_NAMES) & set(vars(grounder)) and not set(REMOVED_NAMES) & set(vars(context)))
    files = {os.path.relpath(os.path.join(d, f), SRC) for d, _, fs in os.walk(os.path.join(SRC, "text2shacl"))
             if "__pycache__" not in d for f in fs}
    check("no source file left for them in src/text2shacl (modules or prompts)",
          not any(word in path for path in files for word in ("target_identifier", "linking_comparator",
                                                               "linking_comparison", "legacy_authority",
                                                               "ontology_grounded_semantic_grounder")))


# -- 76: no removed concept in executable code ---------------------------------------------------------------

def removed_name_checks(tree):
    hits = {name: sorted(word for word in code_words(module) if word in REMOVED_NAMES)
            for name, module in tree.items()}
    hits = {name: words for name, words in hits.items() if words}
    check(f"no module of src/text2shacl names a removed concept in its code (names, attributes, imports, keywords, "
          f"string constants): {', '.join(REMOVED_NAMES)} — found {hits or 'none'}", not hits)

    def pseudo(module):
        found = []
        for node in ast.walk(module):
            if isinstance(node, ast.JoinedStr) and node.values:
                last = node.values[-1]
                if isinstance(last, ast.Constant) and str(last.value).endswith(PSEUDO_MENTIONS):
                    found.append(ast.unparse(node))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) \
                    and node.value.endswith(PSEUDO_MENTIONS) and node.value[:1] in "C." and len(node.value) <= 6:
                found.append(node.value)
        return found

    pseudos = {name: pseudo(module) for name, module in tree.items() if pseudo(module)}
    check(f"no pseudo-mention id (<cid>.T, <cid>.P, <cid>.V) built or named anywhere — found {pseudos or 'none'}",
          not pseudos)

    def grounder_selection(module):
        for node in ast.walk(module):
            if isinstance(node, ast.keyword) and node.arg == "selected_by":
                return True
            if isinstance(node, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == "selected_by"
                                                  for k in node.keys):
                return True
        return False

    check('no selected_by="grounder" (no selected_by at all, keyword or record key)',
          not [name for name, module in tree.items() if grounder_selection(module)])
    words = set().union(*(code_words(module) for module in tree.values()))
    check("no mode, shadow or comparison machinery: no _SHADOW_OUTPUTS, _NEW_PATH_OUTPUTS, NEW_PATH_MODEL_ROLES, "
          "comparison or identification node names",
          not {"_SHADOW_OUTPUTS", "_NEW_PATH_OUTPUTS", "NEW_PATH_MODEL_ROLES", "identify_targets",
               "compare_ontology_linking", "compare_ontology_target_selection", "ontology_linking_comparisons",
               "context_authorizes", "anchor_mention_ids", "resolutions"} & words)


# -- 68: model lifecycle -------------------------------------------------------------------------------------

def model_lifecycle_checks():
    check("the pipeline's model roles are the configuration's agents, and no Target Identifier role exists",
          tuple(AGENT_ROLES) == system_module.MODEL_ROLES and "target_identifier" not in AGENT_ROLES
          and not hasattr(system_module, "TargetIdentifierAgent"))
    try:
        parse_run_config({**document(None), "inference": {"backend": "databricks", "model": "gpt-oss-120b",
                                                          "agents": {"target_identifier": {"model": "m"}}}},
                         base_dir=HERE)
        refused = None
    except RunConfigError as exc:
        refused = exc.path
    check("inference.agents.target_identifier: refused at load (no such role)", refused == "inference.agents")
    built, original = [], inference_models.build_chat_model
    inference_models.build_chat_model = lambda **kwargs: built.append(kwargs["role"]) or object()
    try:
        system = system_module.FullWorkflow.from_run_config(parse_run_config(document(None),
                                                                                                 base_dir=HERE))
        agents = system._agents(scenarios.Run(scenarios.CORE).request, None, "run-x")
    finally:
        inference_models.build_chat_model = original
    check(f"a run builds one model per role of the pipeline, and no other ({len(built)} constructions): "
          f"{', '.join(sorted(built))}", sorted(built) == sorted(AGENT_ROLES))
    check("a run's agents: no Target Identifier, no comparator, no shadow agent",
          not {"target_identifier", "ontology_linking_comparator"} & set(agents)
          and {"ontology_linker", "ontology_target_selector", "ontology_context", "semantic_grounder"}
          <= set(agents))


# -- 72-75: one owner per decision ---------------------------------------------------------------------------

def ownership_checks(tree):
    def calls(module, *functions):
        return any(isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", None))
                   in functions for node in ast.walk(module))

    linking = sorted(name for name, module in tree.items()
                     if calls(module, "finalize_link_selection", "link_mention", "build_constraint_linking_runner",
                              "linker_runner_factory"))
    check(f"72. only the Ontology Linker links a mention to an ontology URI: the link-producing calls appear in "
          f"{linking} (the system only wires the factory)",
          linking and set(linking) <= set(LINKERS) | {'text2shacl.workflows.full.workflow'})
    selecting = sorted(name for name, module in tree.items()
                       if calls(module, "select_target", "build_target_selection_runner",
                                "target_selection_runner_factory"))
    check(f"73. only the Target Selector (or the configuration it reads) decides the focus: select_target and its "
          f"runner appear in {selecting}", selecting and set(selecting) <= set(SELECTORS) | {'text2shacl.workflows.full.workflow'})
    leaks = {name: sorted(imported(tree[name], name) & set(PRODUCERS)) for name in CONSUMERS}
    # One narrow exception (per_mention linking states): the Initial Context's retrieval module reads the
    # pure kind-compatibility predicate ``kind_allows`` of the candidate retrieval — exactly
    # ``from text2shacl.ontology.retrieval.candidates import kind_allows`` (no alias, no other name, no plain import); any
    # other use of a producer still leaks. Same rule as test_ontology_candidate_retrieval.
    context = 'text2shacl.understanding.context.initial_retrieval'
    if context in tree and leaks.get(context) == ["text2shacl.ontology.retrieval.candidates"]:
        retrieval_imports = [node for node in ast.walk(tree[context])
                             if isinstance(node, ast.ImportFrom) and node.module == "text2shacl.ontology.retrieval.candidates"
                             or isinstance(node, ast.Import) and any(
                                 alias.name.startswith("text2shacl.ontology.retrieval.candidates") for alias in node.names)]
        if retrieval_imports and all(isinstance(node, ast.ImportFrom) and not node.level
                                     and [(a.name, a.asname) for a in node.names] == [("kind_allows", None)]
                                     for node in retrieval_imports):
            leaks[context] = []
    leaks = {name: found for name, found in leaks.items() if found}
    check(f"74-75. Ontology Context, the grounding input, the Semantic Grounder and every downstream consumer "
          f"import neither a linker, a candidate retrieval nor the target selector — found {leaks or 'none'}",
          not leaks and all(name in tree for name in CONSUMERS))
    authorizing = sorted(name for name, module in tree.items()
                         if name.startswith(("text2shacl.understanding.context", 'text2shacl.understanding.context.node',
                                             f"{PACKAGE}.understanding.context_"))
                         and calls(module, "grounding_authority", "authorize", "build_constraint_grounding_input"))
    check(f"74. Ontology Context authorizes nothing: no context module builds an authority or a grounding input "
          f"(found {authorizing or 'none'})", not authorizing)


if __name__ == "__main__":
    sys.exit(main())
