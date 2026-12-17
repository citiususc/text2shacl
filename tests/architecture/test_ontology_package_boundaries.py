"""The generic ontology package (``src/text2shacl/ontology/``): its boundaries, its compatibility aliases, no cycles.

    python tests/architecture/test_ontology_package_boundaries.py

* The package imports only the standard library, rdflib, ``text2shacl.ontology.retrieval.term_matching`` and itself (``graph_cache`` included):
  never a workflow, the benchmark harness, an agent, a model client, the CLI, the web app or an embedding library.
* No import cycle among its modules (module-level imports).
* ``text2shacl.ontology`` still serves every name of the former module ``text2shacl/ontology.py`` (the very objects of the
  submodules); ``text2shacl.ontology.catalog`` / ``text2shacl.ontology.schema_reader`` ARE ``text2shacl.ontology.catalog`` /
  ``text2shacl.ontology.schema_reader``; ``text2shacl.understanding.ontology_contracts`` re-exports every generic contract (same objects).
* Importing ``text2shacl.ontology.model`` (or ``text2shacl.understanding.ontology_contracts``) loads no rdflib, as before the move.
"""
from tests.support.paths import ROOT as TEST_ROOT

import ast
import json
import os
import subprocess
import sys

REPO = str(TEST_ROOT)
SRC = os.path.join(REPO, "src")
PACKAGE = os.path.join(SRC, "text2shacl", "ontology")

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(("ok   " if condition else "FAIL ") + name)


# text2shacl.ontology.graph_cache now lives inside the package (text2shacl.ontology.graph_cache); text2shacl.ontology.retrieval.term_matching is
# text2shacl.ontology.retrieval.term_matching (its former name, an alias, stays allowed: the same module).
ALLOWED_TEXT2SHACL = {"text2shacl.ontology.graph_cache", "text2shacl.ontology.retrieval.term_matching", "text2shacl.ontology.retrieval.term_matching"}
FORBIDDEN_ROOTS = ("torch", "sentence_transformers", "transformers", "sklearn", "numpy", "faiss", "openai",
                   "langchain", "langgraph", "flask", "fastapi", "evaluation", "experiments")
# The former text2shacl/ontology.py's top-level names (the API kept by text2shacl.ontology).
FORMER_NAMES = (
    "guess_format", "parse_ontology_graph", "SHARED_ONTOLOGIES", "shared_ontology_graph", "_ESSENTIAL_PREFIXES",
    "_KNOWN_PREFIXES", "_STANDARD_NAMESPACES", "_ONTOLOGY_TERM_TYPES", "_ontology_terms",
    "_ontology_iris", "_used_namespaces", "inferred_known_prefixes", "_namespace_matches_ontology",
    "analyze_base_namespace", "_split_namespace", "build_prefix_block", "SKOS", "DC", "DCTERMS", "SCHEMA", "qname", "label_for",
    "first_object", "comment_for", "entity_note", "add_entity", "term_index", "ontology_entities", "parse_ontology",
    "SCHEMA_HTTPS", "DOMAIN_PREDICATES", "RANGE_PREDICATES", "rdf_list_members", "hierarchy_closure")


def module_imports(path):
    """(module-level imports, every import) of one file, as absolute module names."""
    tree = ast.parse(open(path, encoding="utf-8").read())
    top, every = set(), set()
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
        every.update(names)
        if node in tree.body:
            top.update(names)
    return top, every


def main():
    files = sorted(f for f in os.listdir(PACKAGE) if f.endswith(".py"))
    modules = {f"text2shacl.ontology.{f[:-3]}" if f != "__init__.py" else "text2shacl.ontology": os.path.join(PACKAGE, f)
               for f in files}
    offenders, graph = [], {}
    for name, path in modules.items():
        top, every = module_imports(path)
        for imported in every:
            root = imported.split(".")[0]
            if root in FORBIDDEN_ROOTS:
                offenders.append(f"{name} -> {imported}")
            elif root == "text2shacl":
                inside = imported.startswith("text2shacl.ontology")
                allowed = any(imported == a or imported.startswith(a + ".") for a in ALLOWED_TEXT2SHACL)
                if not inside and not allowed:
                    offenders.append(f"{name} -> {imported}")
        graph[name] = {m for m in modules if m != name and any(i == m or i.startswith(m + ".") for i in top)
                       and m != "text2shacl.ontology"}
    check(f"the package imports only stdlib, rdflib, text2shacl.ontology.graph_cache, text2shacl.ontology.retrieval.term_matching and itself "
          f"({offenders or 'none'})", not offenders)

    cycles = []

    def visit(node, stack):
        for nxt in sorted(graph.get(node, ())):
            if nxt in stack:
                cycles.append(stack[stack.index(nxt):] + [nxt])
            elif len(stack) < len(graph):
                visit(nxt, stack + [nxt])
    for start in graph:
        visit(start, [start])
    check(f"no module-level import cycle inside the package ({cycles[:2] or 'none'})", not cycles)

    probe = subprocess.run([sys.executable, "-c", (
        "import sys, json; sys.path.insert(0, %r)\n"
        "import text2shacl.understanding.ontology_contracts, text2shacl.ontology.model\n"
        "print(json.dumps(sorted(m for m in sys.modules if m == 'rdflib' or m.startswith('rdflib.'))))") % SRC],
        capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    loaded = json.loads(probe.stdout or "null")
    check(f"importing text2shacl.understanding.ontology_contracts / text2shacl.ontology.model loads no rdflib ({loaded})", loaded == [])

    import importlib

    import text2shacl.ontology as ontology
    defined_in = {}
    for module in ("parsing", "namespaces", "vocabulary", "terms"):
        sub = importlib.import_module(f"text2shacl.ontology.{module}")
        for name in FORMER_NAMES:
            if name in vars(sub) and name not in defined_in:
                defined_in[name] = sub
    missing = [n for n in FORMER_NAMES if n not in defined_in]
    check(f"every name of the former text2shacl/ontology.py is defined in a submodule ({missing or 'all'})", not missing)
    same = [n for n in FORMER_NAMES if n in defined_in and getattr(ontology, n) is getattr(defined_in[n], n)]
    check(f"text2shacl.ontology.<name> is the submodule's very object ({len(same)}/{len(FORMER_NAMES)})",
          len(same) == len(FORMER_NAMES))
    check("ontology exposes no automatic shape-namespace/prefix derivation",
          all(not hasattr(ontology, name) for name in
              ("_SHAPES_SEGMENT", "shapes_namespace", "derive_shapes_namespace", "derive_shape_prefix")))
    check("an unknown attribute of text2shacl.ontology raises AttributeError",
          not hasattr(ontology, "no_such_name"))

    import text2shacl.ontology.catalog as catalog
    import text2shacl.ontology.model as model
    import text2shacl.ontology.schema_reader as reader
    import text2shacl.ontology.catalog as old_catalog
    import text2shacl.understanding.ontology_contracts as old_model
    import text2shacl.ontology.schema_reader as old_reader
    check("text2shacl.ontology.catalog IS text2shacl.ontology.catalog (alias module)", old_catalog is catalog)
    check("text2shacl.ontology.schema_reader IS text2shacl.ontology.schema_reader (alias module)", old_reader is reader)
    generic = [n for n, v in vars(model).items() if not n.startswith("__") and not isinstance(v, type(sys))
               and getattr(v, "__module__", "text2shacl.ontology.model") in ("text2shacl.ontology.model", "typing")]
    reexported = [n for n in generic if getattr(old_model, n, None) is getattr(model, n)]
    check(f"text2shacl.understanding.ontology_contracts re-exports every generic contract, same objects ({len(reexported)}/{len(generic)})",
          len(reexported) == len(generic) and len(generic) > 40)
    check("ContractViolation is one class (catalog, model, ontology_model)",
          catalog.ContractViolation is model.ContractViolation is old_model.ContractViolation
          if hasattr(catalog, "ContractViolation") else model.ContractViolation is old_model.ContractViolation)
    check("Text2SHACL contracts stay in text2shacl.understanding.ontology_contracts, not in the generic package",
          all(hasattr(old_model, n) and not hasattr(model, n)
              for n in ("Span", "EntityCard", "validate_evidence", "EVIDENCE_KINDS", "evidence_id")))

    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
