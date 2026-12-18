"""The NL2SHACL case adapter: a BenchmarkCase as a public GenerationRequest carrying the
description, the adapted Turtle and the supplementary values — and nothing else.

    python tests/evaluation/test_nl2shacl_adapter.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import ast
import dataclasses
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from rdflib import Graph  # noqa: E402

from evaluation.nl2shacl import adapter as adapter_module  # noqa: E402
from evaluation.nl2shacl.adapter import AdaptedCase, adapt_case, adapt_cases, audit_record  # noqa: E402
from evaluation.nl2shacl.dataset import DEFAULT_DATASET_ROOT, BenchmarkCase, load_dataset  # noqa: E402
from evaluation.nl2shacl.ontology_adapter import adapt_case as adapt_ontology  # noqa: E402
from text2shacl.workflows import GenerationRequest, SupplementaryValue  # noqa: E402

CHECKS = []
OPENED = []
sys.addaudithook(lambda event, args: OPENED.append(os.path.realpath(args[0]))
                 if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)) else None)
LEAK_TOKENS = ("GOLD_DERIVED_LABEL_TOKEN", "SOURCE_METADATA_TOKEN", "DOC_METADATA_TOKEN", "CASE_ID_TOKEN",
               "SUBSET_TOKEN")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def request_contents(request: GenerationRequest) -> str:
    """Every field of the request, serialized: everything a system could read."""
    return "\n".join(f"{field.name}={getattr(request, field.name)!r}" for field in dataclasses.fields(request))


def token_case() -> BenchmarkCase:
    """A synthetic case whose every non-input string is a recognizable token."""
    snippet = {
        "http://example.org/onto#Thing": {"source": "SOURCE_METADATA_TOKEN", "types": ["owl:Class"],
                                          "label": "a thing", "description": "Something.",
                                          "doc_url": "DOC_METADATA_TOKEN"},
        "http://example.org/vocab/value": {"uri_only": True},
    }
    description = "  SAFE_CONSTRAINT_TOKEN:\tkeep\nthis  exactly. "
    return BenchmarkCase(
        case_id="CASE_ID_TOKEN", subset="SUBSET_TOKEN", description=description, snippet=snippet,
        raw_description_record={"id": "CASE_ID_TOKEN", "label": "GOLD_DERIVED_LABEL_TOKEN",
                                "description": description},
        raw_snippet_record={"id": "CASE_ID_TOKEN", "label": "GOLD_DERIVED_LABEL_TOKEN", "ontology_snippet": snippet})


def synthetic_checks():
    case = token_case()
    before = len(OPENED)
    adapted = adapt_case(case)
    opened = OPENED[before:]
    ontology = adapt_ontology(case)
    request = adapted.request
    check("A. constraint is the description exactly (whitespace, tabs, newlines, punctuation kept)",
          request.constraint == case.description and request.constraint is case.description)
    check("B. ontology is the adapted Turtle exactly (not reparsed, no prefix added)",
          request.ontology == ontology.turtle and "@prefix" not in request.ontology)
    check("C. supplementary values are the adapted ones exactly, in order, still AMBIGUOUS",
          request.supplementary_values == ontology.supplementary_values
          == (SupplementaryValue("http://example.org/vocab/value", "AMBIGUOUS"),))
    check("D-I. every other field keeps its neutral default: ontology.ttl, no number, no title, no domain context, "
          "no guidance, no options",
          (request.ontology_filename, request.constraint_number, request.constraint_title, request.domain_context,
           request.shacl_generation_guidance, dict(request.options)) == ("ontology.ttl", "", "", None, None, {})
          and request == GenerationRequest(constraint=case.description, ontology=ontology.turtle,
                                           supplementary_values=ontology.supplementary_values))
    contents = request_contents(request)
    leaked = [token for token in LEAK_TOKENS if token in contents]
    check(f"anti-leakage: no label, source, doc_url, case id or subset token in any field of the request "
          f"({leaked or 'none'}); the description's token is there", not leaked and "SAFE_CONSTRAINT_TOKEN" in contents)
    check("J. the case id and subset live in the wrapper (and its audit) only",
          (adapted.case_id, adapted.subset) == ("CASE_ID_TOKEN", "SUBSET_TOKEN")
          and adapted.audit.source_case is case and adapted.audit.ontology == ontology.audit)
    check("K, L. the gold-derived label stays in the raw records, source and doc_url in the ontology audit only",
          adapted.audit.source_case.raw_description_record["label"] == "GOLD_DERIVED_LABEL_TOKEN"
          and {(i.field, i.value) for i in adapted.audit.ontology.ignored_metadata_fields}
          == {("source", "SOURCE_METADATA_TOKEN"), ("doc_url", "DOC_METADATA_TOKEN")})
    record = audit_record(adapted)
    check("the serializable audit record is plain JSON and holds no raw record, so no label",
          json.loads(json.dumps(record)) == record and "GOLD_DERIVED_LABEL_TOKEN" not in json.dumps(record)
          and record["supplementary_values"] == [{"value": "http://example.org/vocab/value",
                                                  "rdf_term_kind": "AMBIGUOUS", "datatype": None}])
    check("M. adapting twice gives equal results", adapt_case(case) == adapted and adapt_cases([case, case])
          == (adapted, adapted))
    data_files = [p for p in opened if not p.endswith((".py", ".pyc"))]
    again = len(OPENED)
    adapt_case(case)
    check(f"N. adapting a case opens no data file (only, on first use, {len(opened)} RDFLib modules the interpreter "
          f"imports lazily); adapting again opens nothing", not data_files and len(OPENED) == again)


def real_checks():
    root = os.path.realpath(DEFAULT_DATASET_ROOT)
    before = len(OPENED)
    loaded = load_dataset()
    adapted = adapt_cases(loaded.cases)
    inside = sorted({os.path.relpath(p, root) for p in OPENED[before:] if p.startswith(root + os.sep)})
    check(f"loading and adapting the 240 cases opens only the 12 description/snippet JSONL files ({len(inside)}), "
          f"never shacl/, ontology/ or llm/",
          len(inside) == 12 and all(f.endswith(("-descriptions.jsonl", "-ontology_snippets.jsonl")) for f in inside))
    cases = loaded.cases
    check(f"240 BenchmarkCase -> {len(adapted)} AdaptedCase -> {len({id(a.request) for a in adapted})} "
          f"GenerationRequest, no exception",
          len(cases) == len(adapted) == 240 and all(isinstance(a, AdaptedCase) for a in adapted))
    check("ids and subsets preserved in the wrappers, in the dataset's order",
          [(a.case_id, a.subset) for a in adapted] == [(c.case_id, c.subset) for c in cases])
    ontologies = [adapt_ontology(c) for c in cases]
    check("every request: the description, the Turtle and the supplementary values exactly; neutral defaults",
          all(a.request.constraint == c.description and a.request.ontology == o.turtle
              and a.request.supplementary_values == o.supplementary_values
              and (a.request.ontology_filename, a.request.constraint_number, a.request.constraint_title,
                   a.request.domain_context, a.request.shacl_generation_guidance, dict(a.request.options))
              == ("ontology.ttl", "", "", None, None, {})
              for a, c, o in zip(adapted, cases, ontologies)))
    values = [v for a in adapted for v in a.request.supplementary_values]
    with_values = sum(bool(a.request.supplementary_values) for a in adapted)
    check(f"supplementary values: {len(values)} in total, in {with_values} requests, {len({v.value for v in values})} "
          f"distinct, all AMBIGUOUS (audit of the frozen commit: 43, 37, 16)",
          (len(values), with_values, len({v.value for v in values})) == (43, 37, 16)
          and all(v.rdf_term_kind == "AMBIGUOUS" and v.datatype is None for v in values))
    leaks = [(a.case_id, field) for a in adapted for field in ("label",)
             if a.audit.source_case.raw_description_record[field] in request_contents(a.request)]
    check(f"K. no case's label (the reference shape's name) appears in any field of its request ({leaks or 'none'})",
          not leaks)
    # Compared as whole RDF terms: a source such as "http" is, as a substring, in every IRI.
    metadata = []
    for a in adapted:
        terms = {str(term) for triple in Graph().parse(data=a.request.ontology, format="turtle") for term in triple}
        metadata += [(a.case_id, i.field, i.value) for i in a.audit.ontology.ignored_metadata_fields
                     if i.value in terms or any(i.value == v.value for v in a.request.supplementary_values)
                     or i.value in (a.request.constraint_title, a.request.constraint_number, a.request.domain_context,
                                    a.request.shacl_generation_guidance, a.request.ontology_filename)]
    check(f"L. no source or doc_url value is a term of a request's ontology, a supplementary value or another "
          f"request field ({len(metadata)} found)", not metadata)
    check("M. adapting the 240 cases again gives equal results", adapt_cases(cases) == adapted)


def static_checks():
    tree = ast.parse(open(adapter_module.__file__).read())
    modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module} | {
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    check(f"dependencies: the dataset, the ontology adapter, the prefix policy and Text2SHACL's public contract only "
          f"({sorted(modules)})",
          modules <= {"__future__", "hashlib", "dataclasses", "typing", "evaluation.nl2shacl.dataset",
                      "evaluation.nl2shacl.ontology_adapter", "evaluation.nl2shacl.prefixes",
                      # the frozen evaluator (evaluation/ is never edited) names the contract by its
                      # compatibility name, text2shacl.workflows (= text2shacl.workflows, 2026-12-03)
                      "text2shacl.workflows"}
          and not names & {"SemanticValue", "SemanticLiteral", "SemanticIriValue", "SemanticGrounderAgent",
                           "FullWorkflow", "create_system"})
    calls = {getattr(c.func, "id", getattr(c.func, "attr", None)) for c in ast.walk(tree) if isinstance(c, ast.Call)}
    attributes = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    check("N. no file access, no model, and no reading of the snippet or raw records (ontology_adapter does that)",
          not calls & {"open", "read_text", "read_bytes", "load_dataset", "generate", "invoke"}
          and not attributes & {"snippet", "raw_description_record", "raw_snippet_record"})


def main():
    synthetic_checks()
    real_checks()
    static_checks()
    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
