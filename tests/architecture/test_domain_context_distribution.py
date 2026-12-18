"""Domain Context is interpretive context for the agents that read the requirement, never a source of ontology
authority or retrieval — offline, static (no model, no network).

    python tests/architecture/test_domain_context_distribution.py

Characterization of the distribution in force (changes documentation only): the agents that read
``domain_context`` are exactly the Requirement Decomposer, the Semantic Grounder, the Direct SPARQL Synthesizer, the
Constraint Critic, the Corrector and the HITL Draft Fallback; the Mention Extractor, the Ontology Linker, the Target
Selector, Ontology Context retrieval and the ontology package never read it; the ``APPLY_DOMAIN_CONTEXT_*`` strategy
names of ``context_profiles.yaml`` have no implementation, so retrieval expansion reports them as unsupported and reads
nothing for them; the registry's description says so."""
from tests.support.paths import ROOT as TEST_ROOT
import ast
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = TEST_ROOT / "src"

from text2shacl.understanding.context import expansion  # noqa: E402

PACKAGE = SRC / "text2shacl"
CHECKS = []

# The agents that receive Domain Context as interpretive input (the distribution in force, kept).
AGENT_READERS = {
    "understanding/requirement_decomposer.py",
    "understanding/grounding/grounder.py",
    "generation/direct_sparql/synthesizer.py",
    "generation/critic/agent.py",
    "generation/corrector.py",
    "generation/hitl_draft_fallback.py",
    # The ablation workflows' IR-free planner, generator and corrector (without_semantic_ir, without_understanding):
    # they read the requirement where the grounder, the direct synthesizer and the corrector do in full.
    "generation/ir_free.py",
}
# The components that must never read it (no extension).
NEVER = ("understanding/linking/", "understanding/target_selection/", "understanding/context/", "ontology/")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def mentions_domain_context(path):
    """Whether a module names ``domain_context`` in code: an identifier, an attribute, a keyword or a string key."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Name) and node.id == "domain_context":
            return True
        if isinstance(node, ast.Attribute) and node.attr == "domain_context":
            return True
        if isinstance(node, (ast.keyword, ast.arg)) and getattr(node, "arg", None) == "domain_context":
            return True
        if isinstance(node, ast.Constant) and node.value == "domain_context":
            return True
    return False


def main():
    readers = {str(p.relative_to(PACKAGE)) for p in PACKAGE.rglob("*.py") if mentions_domain_context(p)}
    check(f"every agent of the distribution reads domain_context (missing: {sorted(AGENT_READERS - readers)})",
          AGENT_READERS <= readers)
    forbidden = sorted(r for r in readers if r.startswith(NEVER))
    check(f"no Mention Extractor / Linker / Target Selector / Ontology Context / ontology module reads it ({forbidden})",
          not forbidden)
    agent_dirs = ("understanding/", "generation/", "composition/")
    # The Semantic Grounder's own infrastructure, not other agents: its factory, its semantic completion, and its
    # few-shot demonstration contract (ABF03), which hands a demonstration's stored domain_context to the Grounder's
    # own reader and its own ground_constraint (with no model call; The Ontology Context offer) only to
    # reproduce the message that call was sent.
    other_agents = sorted(r for r in readers if r.startswith(agent_dirs) and r not in AGENT_READERS
                          and r not in {"understanding/grounding/factory.py",
                                        "understanding/grounding/semantic_completion.py",
                                        "understanding/grounding/demonstration_check.py"})
    check(f"no other component reads it ({other_agents})", not other_agents)

    names = [n for n in expansion.STRATEGIES if n.startswith("APPLY_DOMAIN_CONTEXT")]
    check(f"no APPLY_DOMAIN_CONTEXT_* strategy is implemented ({names})", not names)
    registry_text = (PACKAGE / "resources/registries/context_profiles.yaml").read_text(encoding="utf-8")
    declared = sorted({line.strip()[2:] for line in registry_text.splitlines()
                       if line.strip().startswith("- APPLY_DOMAIN_CONTEXT_")})
    check(f"the registry still declares them by name ({len(declared)} names)", len(declared) >= 1)
    check("the registry describes Domain Context as interpretive, never adding predicates or authority to retrieval",
          "interpretive context" in registry_text and "never adds predicates" in registry_text
          and "may introduce additional domain-specific predicates" not in registry_text)

    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else f'{CHECKS.count(False)} FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
