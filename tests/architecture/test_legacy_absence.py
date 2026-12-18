"""Legacy absence guard: the retired names, packages and routes are gone from the
code that runs — no compatibility alias, no import hook, no latent route, no former module name.

    python tests/architecture/test_legacy_absence.py

It reads the production package (``src/text2shacl``) by AST: imports and string constants, never comments or
docstrings (a historical mention in prose is documentation, not a functional reference). identity constants use the ``urn:text2shacl:`` scheme; no old URN is allowed.
"""
from tests.support.paths import ROOT as TEST_ROOT
import ast
import re
import importlib.machinery
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = str(TEST_ROOT)
SRC = os.path.join(ROOT, "src")
PACKAGE = os.path.join(SRC, "text2shacl")

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


# migrated identity constants, each required in its defining module.
IDENTITY_URNS = {
    "urn:text2shacl:canonical-root": "ontology/store.py",
    "urn:text2shacl:canonical-blank-node": "shacl/profiles.py",
    "urn:text2shacl:export-signature-root": "shacl/export.py",
    "urn:text2shacl:export-signature-edge": "shacl/export.py",
    "urn:text2shacl:case:": "semantic_ir/semantics.py",
    "urn:text2shacl:critic:": "generation/critic/validation.py",
}
# Identifiers of retired mechanisms: none may name a module, an import or a string the code acts on.
RETIRED_MODULE_PARTS = ("multiagent_systems", "module_aliases", "ontology_grounded", "baselines", "astrea",
                        "rule_first", "semantic_oracle", "sparql_synthesizer")
RETIRED_STRINGS = ("SYNTHESIZED_FROM_IR", "SPARQL_SYNTHESIZED", "IR_SEMANTICALLY_VERIFIED", "SparqlSynthesizerAgent",
                   "sparql_synthesizer", "semantic_oracle", "ontology_grounded", "multiagent_systems",
                   "baseline_file", "astrea", "combined_merge", "COMBINED_BASELINE",
                   # the former HTTP surface: its root and its routes
                   "/api/v1", "shapes/build", "rules/resolve-targets", "batches/generate", "models/local/downloads")
# The former HTTP package's own modules. A package named ``api`` exists again (the new service adapter), so the guarantee is that none of the old surface survives in it, not that the name is unused.
RETIRED_API_MODULES = ("contract", "docs_ui", "http", "jobs", "models", "openapi", "operational", "operations",
                       "provenance", "router", "sse")
# The explicit refusals of retired options (a retired parameter is refused by name, never silenced), and the
# recognizer of the system's own URN spaces (current identity only): the only places a retired name is a value.
ALLOWED = {
    ("config/request_sections.py", "baseline_file"), ("config/request_sections.py", "astrea"),
}
_RETIRED = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, RETIRED_STRINGS)) + r")(?![A-Za-z0-9])")


def production_files():
    for directory, dirs, files in os.walk(PACKAGE):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for name in sorted(files):
            if name.endswith(".py"):
                path = os.path.join(directory, name)
                yield os.path.relpath(path, PACKAGE).replace(os.sep, "/"), path


def docstring_nodes(tree):
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) \
                    and isinstance(first.value.value, str):
                out.add(id(first.value))
    return out


def scan():
    imports, strings = [], []
    for rel, path in production_files():
        tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
        docs = docstring_nodes(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports += [(rel, alias.name) for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                imports.append((rel, ("." * node.level) + (node.module or "")))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
                strings.append((rel, node.value))
    return imports, strings


def main():
    # -- the package and its layout --------------------------------------------------------------------------------
    check("the package is text2shacl: no 'shard' package in the source tree, none importable from it",
          not os.path.exists(os.path.join(SRC, "shard"))
          and importlib.machinery.PathFinder.find_spec("shard", [SRC]) is None)
    absent = [rel for rel in ("module_aliases.py", "multiagent_systems", "workflows/ontology_grounded", "baselines",
                              "rule_first", "workflows/rule_first")
              if os.path.exists(os.path.join(PACKAGE, rel))]
    check(f"no compatibility module, alias package or retired package in src/text2shacl ({absent})", not absent)
    old_http = [name for name in RETIRED_API_MODULES
                if os.path.exists(os.path.join(PACKAGE, "api", name + ".py"))
                or os.path.exists(os.path.join(PACKAGE, "api", name))]
    check(f"no module of the former HTTP surface survives in text2shacl.api ({old_http})", not old_http)
    app = os.path.join(PACKAGE, "api", "app.py")
    check("text2shacl.api is the new service adapter: its app module defines create_app",
          os.path.exists(app) and any(isinstance(node, ast.FunctionDef) and node.name == "create_app"
                                      for node in ast.parse(open(app, encoding="utf-8").read()).body))
    leftovers = [name for name in os.listdir(SRC) if name.endswith(".egg-info") and name != "text2shacl.egg-info"]
    check(f"no stale distribution metadata of a former package name in src/ ({leftovers})", not leftovers)
    for name in ("text2shacl.module_aliases", "text2shacl.multiagent_systems", "text2shacl.workflows.ontology_grounded",
                 "text2shacl.baselines"):
        try:
            found = importlib.util.find_spec(name) is not None
        except ModuleNotFoundError:
            found = False
        check(f"{name} is not importable (no alias, no import hook)", not found)

    # -- the code that runs ----------------------------------------------------------------------------------------
    imports, strings = scan()
    bad_imports = sorted({(rel, mod) for rel, mod in imports
                          if mod == "shard" or mod.startswith("shard.")
                          or any(part in mod.split(".") for part in RETIRED_MODULE_PARTS)})
    check(f"no production import names a former package or a retired module ({bad_imports[:6]})", not bad_imports)
    retired_urn_strings = sorted({(rel, value) for rel, value in strings
                            if "urn:shard:" in value})
    check(f'no retired urn:shard: string survives in production ({retired_urn_strings[:6]})',
          not retired_urn_strings)
    kept = {value for rel, value in strings if IDENTITY_URNS.get(value) == rel}
    check(f'every identity constant is present, by value ({sorted(set(IDENTITY_URNS) - kept)} missing)',
          kept == set(IDENTITY_URNS))
    module_strings = sorted({(rel, value) for rel, value in strings
                             if value.startswith("shard.") or value == "shard"})
    check(f"no string names a module of the former 'shard' package ({module_strings[:6]})", not module_strings)
    retired = sorted({(rel, value[:80]) for rel, value in strings
                      if _RETIRED.search(value) and (rel, value) not in ALLOWED})
    check(f"no string the code acts on names a retired route, agent, option or workflow ({retired[:8]})", not retired)

    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
