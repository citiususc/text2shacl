"""The NL2SHACL ontology adapter: explicit semantics to Turtle, standalone values to
SupplementaryValue(AMBIGUOUS), nothing invented — on synthetic snippets, then on the 240 real cases.

    python tests/evaluation/test_nl2shacl_ontology_adapter.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import ast
import collections
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from rdflib import Graph, Literal, URIRef  # noqa: E402
from rdflib.namespace import OWL, RDF, RDFS  # noqa: E402

from evaluation.nl2shacl import ontology_adapter as adapter_module  # noqa: E402
from evaluation.nl2shacl.dataset import load_dataset  # noqa: E402
from evaluation.nl2shacl.ontology_adapter import (  # noqa: E402
    InvalidIri,
    UnexpectedEntry,
    adapt_case,
    adapt_snippet,
)
from text2shacl.workflows import SupplementaryValue  # noqa: E402

CHECKS = []
EX = "http://example.org/onto#"
STANDALONE = "http://example.org/x"


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def triples(adapted):
    return set(Graph().parse(data=adapted.turtle, format="turtle"))


def raises(error, snippet):
    try:
        adapt_snippet(snippet, "case-x")
    except error as exc:
        return str(exc)
    return None


def synthetic_checks():
    book = EX + "Book"
    entry = {"source": "local", "types": [str(OWL.Class), str(RDFS.Class)], "label": "Book",
             "description": "A published book.", "doc_url": "http://docs.example.org/Book"}
    adapted = adapt_snippet({book: entry}, "case-1")
    got = triples(adapted)
    b = URIRef(book)
    check("A. every type -> one rdf:type triple", {(b, RDF.type, OWL.Class), (b, RDF.type, RDFS.Class)} <= got)
    check("B. label -> rdfs:label, the string as given", (b, RDFS.label, Literal("Book")) in got)
    check("C. description -> rdfs:comment (an adapter decision, recorded as such)",
          (b, RDFS.comment, Literal("A published book.")) in got
          and any("rdfs:comment" in d and "adapter decision" in d for d in adapted.audit.adapter_decisions))
    check("F. source and doc_url are no triples: kept in the audit as ignored metadata only",
          len(got) == 4 and "docs.example.org" not in adapted.turtle and "local" not in adapted.turtle
          and [(i.entity, i.field, i.value) for i in adapted.audit.ignored_metadata_fields]
          == [(book, "source", "local"), (book, "doc_url", "http://docs.example.org/Book")])

    author = EX + "author"
    adapted = adapt_snippet({author: {"types": [str(OWL.ObjectProperty)], "domain": book, "range": EX + "Person"}})
    got, a = triples(adapted), URIRef(author)
    check("D, E. domain -> rdfs:domain, range -> rdfs:range (IRIs), exactly as stated",
          got == {(a, RDF.type, OWL.ObjectProperty), (a, RDFS.domain, b), (a, RDFS.range, URIRef(EX + "Person"))})

    adapted = adapt_snippet({STANDALONE: {"uri_only": True}}, "case-2")
    check("G. a standalone value -> SupplementaryValue(value, AMBIGUOUS), and no triple at all",
          adapted.supplementary_values == (SupplementaryValue(STANDALONE, "AMBIGUOUS"),)
          and adapted.turtle == "" and adapted.audit.triples_emitted == 0
          and adapted.audit.supplementary_values_emitted == 1)
    odd = "not even an IRI: 42"
    check("G. its value is kept exactly, whatever it looks like (nothing is assumed from its form)",
          adapt_snippet({odd: {"uri_only": True}}).supplementary_values == (SupplementaryValue(odd, "AMBIGUOUS"),))

    mixed = {book: entry, STANDALONE: {"uri_only": True},
             author: {"types": [str(OWL.ObjectProperty)], "domain": book, "range": EX + "Person"},
             EX + "title": {"source": "local", "types": ["rdf:Property"], "label": " title ", "description": ""},
             "http://example.org/y": {"uri_only": True}}
    adapted = adapt_snippet(mixed, "case-3")
    got = triples(adapted)
    t = URIRef(EX + "title")
    check("H. a mixed snippet: RDF entries to triples, standalone values to supplementary values in snippet order",
          len(got) == 4 + 3 + 2 and (t, RDF.type, RDF.Property) in got and (t, RDFS.label, Literal(" title ")) in got
          and adapted.supplementary_values == (SupplementaryValue(STANDALONE, "AMBIGUOUS"),
                                               SupplementaryValue("http://example.org/y", "AMBIGUOUS")))
    check("H. a standalone value is never a subject or object of an invented triple",
          not any(URIRef(STANDALONE) in triple for triple in got) and STANDALONE not in adapted.turtle)
    check("H. the W3C prefixed name rdf:Property is expanded and recorded; an empty description is skipped and "
          "recorded; the label keeps its spaces",
          adapted.audit.prefixed_names_expanded == (f"{EX}title: types[0] rdf:Property -> {RDF.Property}",)
          and adapted.audit.warnings == (f"{EX}title: empty description skipped",)
          and (t, RDFS.comment, Literal("")) not in got)
    used = adapt_snippet({STANDALONE: {"uri_only": True},
                          EX + "status": {"types": [str(OWL.ObjectProperty)], "range": STANDALONE}})
    check("H. a value both standalone and used in an explicit assertion: the assertion is serialized, nothing more",
          triples(used) == {(URIRef(EX + "status"), RDF.type, OWL.ObjectProperty),
                            (URIRef(EX + "status"), RDFS.range, URIRef(STANDALONE))}
          and used.supplementary_values == (SupplementaryValue(STANDALONE, "AMBIGUOUS"),))

    failures = {
        "an unknown field": ({book: {"types": [str(OWL.Class)], "comment": "x"}}, UnexpectedEntry),
        "uri_only false": ({book: {"uri_only": False}}, UnexpectedEntry),
        "uri_only beside other fields": ({book: {"uri_only": True, "label": "x"}}, UnexpectedEntry),
        "an entry without types": ({book: {"label": "x", "source": "local"}}, UnexpectedEntry),
        "types not a list": ({book: {"types": str(OWL.Class)}}, UnexpectedEntry),
        "an empty types list": ({book: {"types": []}}, UnexpectedEntry),
        "a label that is not a string": ({book: {"types": [str(OWL.Class)], "label": ["x"]}}, UnexpectedEntry),
        "an empty label": ({book: {"types": [str(OWL.Class)], "label": ""}}, UnexpectedEntry),
        "an entry that is not an object": ({book: [str(OWL.Class)]}, UnexpectedEntry),
        "an empty snippet": ({}, UnexpectedEntry),
        "a relative IRI": ({"Book": {"types": [str(OWL.Class)]}}, InvalidIri),
        "an IRI with a space": ({book: {"types": ["http://example.org/a b"]}}, InvalidIri),
        "an unknown prefixed name": ({book: {"types": ["ex:Class"]}}, InvalidIri),
        "a domain that is not a string": ({author: {"types": [str(OWL.ObjectProperty)], "domain": [book]}},
                                          UnexpectedEntry),
    }
    messages = {label: raises(error, snippet) for label, (snippet, error) in failures.items()}
    check(f"I. unexpected structures fail explicitly ({sum(m is not None for m in messages.values())}/{len(failures)})",
          all(messages.values()))
    check("I. the error names the case, the entity and the field",
          all("case-x" in m for m in messages.values()) and book in messages["an unknown field"]
          and "types[0]" in messages["an unknown prefixed name"] and "domain" in messages["a domain that is not a string"])

    first, second = adapt_snippet(mixed, "case-3"), adapt_snippet(dict(reversed(list(mixed.items()))), "case-3")
    check("J. deterministic: the same snippet gives the same bytes and the same result; the Turtle does not depend "
          "on the snippet's order (sorted N-Triples lines, no prefix)",
          adapt_snippet(mixed, "case-3") == first and first.turtle == second.turtle
          and first.turtle.splitlines() == sorted(first.turtle.splitlines()) and "@prefix" not in first.turtle
          and all(re.fullmatch(r'<[^>]+> <[^>]+> (<[^>]+>|".*") \.', line) for line in first.turtle.splitlines()))
    escaped = adapt_snippet({book: {"types": [str(OWL.Class)], "label": 'say "hi"\\ now\nnext line'}})
    check("J. literals are escaped as N-Triples requires and round-trip exactly",
          triples(escaped) == {(b, RDF.type, OWL.Class), (b, RDFS.label, Literal('say "hi"\\ now\nnext line'))}
          and "\n" not in escaped.turtle.rstrip("\n").split(" .\n")[0])


def real_checks():
    cases = load_dataset().cases
    adapted = [adapt_case(case) for case in cases]
    check(f"the 240 real cases adapt without an exception ({len(adapted)})", len(adapted) == 240)
    parsed = [Graph().parse(data=a.turtle, format="turtle") for a in adapted]
    check("every Turtle parses with RDFLib into exactly the triples the audit counts",
          all(len(g) == a.audit.triples_emitted for g, a in zip(parsed, adapted)))
    check("adapting again gives the same bytes and the same structured result, case by case",
          [adapt_case(case) for case in cases] == adapted)

    standalone = [(c.case_id, key) for c in cases for key, e in c.snippet.items() if e.get("uri_only")]
    supplied = [(a.audit.case_id, v.value) for a in adapted for v in a.supplementary_values]
    check(f"standalone values: {len(standalone)} occurrences, {len({k for _, k in standalone})} distinct "
          f"(the previous audit: 43 and 16)", len(standalone) == 43 and len({k for _, k in standalone}) == 16)
    check("every one is preserved, exactly, as SupplementaryValue AMBIGUOUS, in snippet order",
          supplied == standalone and all(v.rdf_term_kind == "AMBIGUOUS" and v.datatype is None
                                         for a in adapted for v in a.supplementary_values))
    invented = [(a.audit.case_id, v.value) for a, g in zip(adapted, parsed) for v in a.supplementary_values
                if URIRef(v.value) in {term for triple in g for term in triple} or v.value in a.turtle]
    check(f"no standalone value appears in any Turtle (none is used by an explicit assertion): {invented or 'none'}",
          not invented)
    generic = {OWL.NamedIndividual, RDFS.Resource, OWL.Thing}
    declared = sum(t in {str(g) for g in generic} | {"owl:NamedIndividual", "owl:Thing"}
                   for c in cases for e in c.snippet.values() for t in e.get("types", ()))
    emitted = sum(p == RDF.type and o in generic for g in parsed for _, p, o in g)
    check(f"no invented typing: the NamedIndividual / Resource / Thing typings in the Turtle are exactly those the "
          f"snippets declare in types ({emitted} = {declared})", emitted == declared)

    def field_counts(snippets):
        counts = collections.Counter()
        for snippet in snippets:
            for entry in snippet.values():
                counts.update(entry.keys())
        return dict(sorted(counts.items()))

    # Counter definition: the number of snippet entries (term IRI -> entry) holding each field.
    all_snippets = [r["ontology_snippet"] for r in snippet_records()]
    expected_241 = {"description": 1119, "doc_url": 495, "domain": 11, "label": 1128, "range": 11, "source": 1152,
                    "types": 1173, "uri_only": 43}
    check(f"field statistics over the 241 snippet records (the previous audit's basis): {field_counts(all_snippets)}",
          len(all_snippets) == 241 and field_counts(all_snippets) == expected_241)
    expected_240 = {**expected_241, "description": 1114, "label": 1123, "source": 1147, "types": 1168}
    audited = collections.Counter()
    for a in adapted:
        audited.update(a.audit.field_counts)
    check(f"... and over the 240 cases (invoice-78 holds 5 of description, label, source and types), equal to "
          f"the adapter's own audit: {dict(sorted(audited.items()))}",
          field_counts([c.snippet for c in cases]) == expected_240 == dict(sorted(audited.items())))
    ignored = collections.Counter(i.field for a in adapted for i in a.audit.ignored_metadata_fields)
    expansions = sum(len(a.audit.prefixed_names_expanded) for a in adapted)
    empties = sum(len(a.audit.warnings) for a in adapted)
    check(f"audit totals: ignored source {ignored['source']}, doc_url {ignored['doc_url']}; W3C prefixed names "
          f"expanded {expansions} (CHEMROF types only); empty descriptions skipped {empties}",
          ignored == {"source": 1147, "doc_url": 495} and expansions == 495 and empties == 198
          and {a.audit.case_id.rsplit("-", 1)[0] for a in adapted if a.audit.prefixed_names_expanded} == {"chemrof"})
    triples_total = sum(a.audit.triples_emitted for a in adapted)
    expected_triples = sum(len(e.get("types", ())) + ("label" in e) + bool(e.get("description")) + ("domain" in e)
                           + ("range" in e) for c in cases for e in c.snippet.values())
    check(f"{triples_total} triples: one per type, label, non-empty description, domain and range, no more",
          triples_total == expected_triples)


def snippet_records():
    """All 241 snippet records, as the statistics' basis (the loader returns only the 240 cases)."""
    import json

    from evaluation.nl2shacl.dataset import DEFAULT_DATASET_ROOT

    records = []
    for subset in ("chemrof", "dbpedia", "dcat", "epo", "invoice", "snik"):
        path = DEFAULT_DATASET_ROOT / f"{subset}-dataset" / f"{subset}-ontology_snippets.jsonl"
        records += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return records


def static_checks():
    source = open(adapter_module.__file__).read()
    tree = ast.parse(source)
    modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module} | {
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    check(f"the adapter depends on Text2SHACL's public contract only ({sorted(m for m in modules if 'text2shacl' in m)}), "
          f"never on a system's internals",
          # the frozen evaluator names the contract by its compatibility name (= text2shacl.workflows, 2026-12-03)
          {m for m in modules if m.startswith("text2shacl")} == {"text2shacl.workflows"}
          and names & {"SemanticValue", "SemanticGrounderAgent", "FullWorkflow"} == set()
          and not any("workflows.full" in m for m in modules))
    check("the adapter opens no file (it reads the snippet it is given)",
          not {getattr(c.func, "id", getattr(c.func, "attr", None)) for c in ast.walk(tree) if isinstance(c, ast.Call)}
          & {"open", "read_text", "read_bytes", "load_dataset"})
    src = os.path.join(REPO, "src", "text2shacl")
    # The only exception (integration of the HTTP service): the format identifiers of the frozen
    # ontology manifest file, in exactly the module that reads that format (renaming them would change the frozen
    # benchmark artifact). They are removed before the search, so anything else in that module still counts.
    format_ids = {os.path.join("ontology", "manifest.py"): ('"nl2shacl-ontologies/1"', '"nl2shacl-ontologies/2"')}

    def text(d, f):
        content = open(os.path.join(d, f), encoding="utf-8", errors="ignore").read()
        for identifier in format_ids.get(os.path.relpath(os.path.join(d, f), src), ()):
            assert content.count(identifier) == 1, identifier
            content = content.replace(identifier, '""')
        return content
    tainted = sorted(os.path.relpath(os.path.join(d, f), src) for d, _, files in os.walk(src) for f in files
                     if f.endswith((".py", ".json", ".yaml")) and re.search(
                         r"nl2shacl|uri_only|invoice|buyerrole|supplierrole", text(d, f), re.I))
    check(f"src/text2shacl names neither the benchmark nor its uri_only ({tainted or 'none'})", not tainted)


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
