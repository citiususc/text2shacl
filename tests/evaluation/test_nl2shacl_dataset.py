"""The NL2SHACL-Dataset loader: the frozen commit, the 240 cases, and no reference SHACL.

Reads the external dataset (never modifies it); error cases use temporary
copies of the input files only.

    python tests/evaluation/test_nl2shacl_dataset.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import ast
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from evaluation.nl2shacl import dataset as dataset_module  # noqa: E402
from evaluation.nl2shacl.dataset import (  # noqa: E402
    DATASET_COMMIT,
    DEFAULT_DATASET_ROOT,
    BenchmarkCase,
    DuplicateRecord,
    MissingSnippet,
    UnexpectedOrphan,
    UnexpectedRecord,
    WrongDatasetCommit,
    load_dataset,
)

CHECKS = []
SUBSETS = {"chemrof": 74, "dbpedia": 10, "dcat": 20, "epo": 50, "invoice": 78, "snik": 8}
INPUTS = sorted(f"{s}-dataset/{s}-{kind}.jsonl" for s in SUBSETS for kind in ("descriptions", "ontology_snippets"))


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def raises(error, build):
    try:
        build()
    except error as exc:
        return str(exc)
    return None


def fixture(tmp, subsets=("snik", "dbpedia"), edit=None):
    """A temporary dataset holding only the input files of ``subsets`` (no shacl/, ontology/ or llm/)."""
    root = os.path.join(tmp, f"fixture-{len(os.listdir(tmp))}")
    for subset in subsets:
        os.makedirs(os.path.join(root, f"{subset}-dataset"))
        for kind in ("descriptions", "ontology_snippets"):
            relative = f"{subset}-dataset/{subset}-{kind}.jsonl"
            shutil.copyfile(os.path.join(DEFAULT_DATASET_ROOT, relative), os.path.join(root, relative))
    if edit:
        edit(root)
    return root


def code_strings(source):
    """Every string constant of a module's code, docstrings left out."""
    tree = ast.parse(source)
    docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                  if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and node.body
                  and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}
    return [node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings]


def rewrite(root, relative, change):
    path = os.path.join(root, relative)
    lines = open(path, encoding="utf-8").read().splitlines()
    open(path, "w", encoding="utf-8").write("\n".join(change(lines)) + "\n")


def main():
    git = ["git", "-C", str(DEFAULT_DATASET_ROOT)]
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    status = subprocess.run([*git, "status", "--porcelain"], capture_output=True, text=True).stdout
    check(f"the external dataset is at the frozen commit {DATASET_COMMIT[:12]} and unmodified",
          head == DATASET_COMMIT and status == "")

    # Every file the loader opens, recorded by the interpreter itself.
    opened = []
    root = os.path.realpath(DEFAULT_DATASET_ROOT)
    sys.addaudithook(lambda event, args: opened.append(os.path.realpath(args[0]))
                     if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)) else None)
    loaded = load_dataset()
    inside = sorted({os.path.relpath(p, root) for p in opened if p.startswith(root + os.sep)})
    check(f"anti-leakage: loading opens exactly the 12 description/snippet files of the dataset ({len(inside)})",
          inside == INPUTS)
    check("no reference SHACL, full ontology or llm file is opened",
          not any("/shacl/" in f or "/ontology/" in f or "/llm/" in f or f.endswith(".ttl") for f in inside))

    audit = loaded.audit
    cases = loaded.cases
    check(f"the audit: commit, 240 descriptions, 241 snippets, 240 cases ({audit.description_count}, "
          f"{audit.snippet_count}, {audit.case_count})",
          audit.commit == DATASET_COMMIT and (audit.description_count, audit.snippet_count, audit.case_count)
          == (240, 241, 240) and len(cases) == 240)
    check(f"exactly one orphan snippet, the known invoice-78, not a case ({audit.orphan_snippets})",
          audit.orphan_snippets == ("invoice-78",) and "invoice-78" not in {c.case_id for c in cases})
    check("the files read are the 12 inputs, each with its sha256 and record count",
          sorted(f.path for f in audit.files_read) == INPUTS and all(len(f.sha256) == 64 for f in audit.files_read)
          and sum(f.records for f in audit.files_read) == 240 + 241)
    per_subset = {s: sum(c.subset == s for c in cases) for s in SUBSETS}
    check(f"cases per subset as documented ({per_subset})", per_subset == SUBSETS)
    check("every case has its snippet (a non-empty object) and a non-empty description; ids are unique",
          all(isinstance(c.snippet, dict) and c.snippet and c.description.strip() for c in cases)
          and len({c.case_id for c in cases}) == 240)
    order = [c.case_id for c in cases]
    check("deterministic order: by subset name, then by case number; a second load gives the same cases",
          order == sorted(order, key=lambda i: (i.rsplit("-", 1)[0], int(i.rsplit("-", 1)[1])))
          and order[:2] == ["chemrof-1", "chemrof-2"] and load_dataset() == loaded)
    case = cases[0]
    check("a case is the description and the ontology snippet; the raw records are kept as read, for audit",
          [f.name for f in dataclasses.fields(BenchmarkCase)]
          == ["case_id", "subset", "description", "snippet", "raw_description_record", "raw_snippet_record"]
          and case.description == case.raw_description_record["description"]
          and case.snippet is case.raw_snippet_record["ontology_snippet"])
    check("no case field carries reference SHACL or the gold-derived shape label",
          not any(word in f.name for f in dataclasses.fields(BenchmarkCase)
                  for word in ("shacl", "reference", "gold", "expected", "label", "shape")))

    source = open(dataset_module.__file__).read()
    modules = {n.module for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ImportFrom) and n.module} | {
        a.name for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Import) for a in n.names}
    literals = code_strings(source)
    check(f"static: the loader imports only the standard library ({sorted(modules)}); no string in its code "
          f"names the shacl/ folder, a .ttl file, the ontology/ or llm/ folders",
          modules <= {"__future__", "hashlib", "json", "re", "subprocess", "dataclasses", "pathlib", "typing"}
          and not any(text.lower() == "shacl" or any(w in text.lower() for w in ("/shacl", "shacl/", ".ttl",
                                                                                   "ontology/", "llm/"))
                      for text in literals))

    with tempfile.TemporaryDirectory() as tmp:
        minimal = load_dataset(fixture(tmp), expected_commit=None)
        check("a temporary dataset with only description and snippet files (no gold at all) loads the same cases",
              [c.case_id for c in minimal.cases] == [c.case_id for c in cases if c.subset in ("dbpedia", "snik")]
              and minimal.cases == tuple(c for c in cases if c.subset in ("dbpedia", "snik"))
              and minimal.audit.commit is None)
        check("the frozen commit is required unless explicitly waived: a directory outside git is refused",
              raises(WrongDatasetCommit, lambda: load_dataset(fixture(tmp))) is not None
              and raises(WrongDatasetCommit, lambda: load_dataset(expected_commit="0" * 40)) is not None)
        failures = {
            "a description without its snippet": (MissingSnippet, lambda r: rewrite(
                r, "snik-dataset/snik-ontology_snippets.jsonl", lambda lines: lines[1:])),
            "two records with one id": (DuplicateRecord, lambda r: rewrite(
                r, "snik-dataset/snik-descriptions.jsonl", lambda lines: lines + lines[:1])),
            "one JSON key twice in an object": (DuplicateRecord, lambda r: rewrite(
                r, "snik-dataset/snik-descriptions.jsonl",
                lambda lines: [lines[0].replace('"id":', '"label": "x", "id":', 1), *lines[1:]])),
            "an unexpected field": (UnexpectedRecord, lambda r: rewrite(
                r, "snik-dataset/snik-descriptions.jsonl",
                lambda lines: [json.dumps({**json.loads(lines[0]), "extra": 1}), *lines[1:]])),
            "a field of the wrong type": (UnexpectedRecord, lambda r: rewrite(
                r, "snik-dataset/snik-descriptions.jsonl",
                lambda lines: [json.dumps({**json.loads(lines[0]), "description": 7}), *lines[1:]])),
            "an id of another subset": (UnexpectedRecord, lambda r: rewrite(
                r, "snik-dataset/snik-descriptions.jsonl",
                lambda lines: [json.dumps({**json.loads(lines[0]), "id": "dbpedia-1"}), *lines[1:]])),
            "an unknown orphan snippet": (UnexpectedOrphan, lambda r: rewrite(
                r, "snik-dataset/snik-descriptions.jsonl", lambda lines: lines[1:])),
        }
        for label, (error, edit) in failures.items():
            message = raises(error, lambda: load_dataset(fixture(tmp, edit=edit), expected_commit=None))
            check(f"{label} -> {error.__name__} ({message})", message is not None)

    status_after = subprocess.run([*git, "status", "--porcelain"], capture_output=True, text=True).stdout
    check("the external dataset is untouched after the tests", status_after == "" and subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() == DATASET_COMMIT)

    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
