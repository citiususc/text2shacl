"""Exact candidate retrieval (``text2shacl.ontology.retrieval.candidates``): normalization, indexed names, kinds,
multiplicity, determinism, contracts — and that only the Linker's integration layer uses it.

Small ontologies written in the tests; no model, no external file.

    python tests/unit/ontology/test_ontology_candidate_retrieval.py
"""
from tests.support.paths import ROOT as TEST_ROOT

from tests.support.architecture_contracts import references_module, semantic_core_file
import json
import os
import random
import re
import sys
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from rdflib import Graph  # noqa: E402

from text2shacl.ontology.retrieval.candidates import (  # noqa: E402
    EXACT_NORMALIZATION_VERSION,
    KIND_COMPATIBILITY,
    ExactIndex,
    build_exact_index,
    normalize_exact,
    retrieve_exact_candidates,
)
from text2shacl.ontology.catalog import OntologyCatalog, build_ontology_catalog  # noqa: E402
from text2shacl.understanding.linking.contracts import validate_candidate_set, validate_link_candidate, validate_retrieval_signal  # noqa: E402
from text2shacl.understanding.ontology_contracts import ContractViolation, evidence_id, validate_evidence  # noqa: E402

CHECKS = []
EX = "http://example.org/"
PREFIXES = """@prefix ex: <http://example.org/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix dct: <http://purl.org/dc/terms/> .
"""
ONTOLOGY = """
ex:Person a owl:Class ; rdfs:label "Person" .
ex:Human a owl:Class ; rdfs:label "Person" .
ex:personProperty a owl:ObjectProperty ; rdfs:label "Person" .
ex:alice a ex:Person ; rdfs:label "Person" .
ex:Publication a owl:Class ; skos:prefLabel "Publication" ; skos:altLabel "paper" .
ex:Book a owl:Class ; rdfs:label "Book"@en, "Libro"@es ;
    skos:definition "A bound work that has books and pages" ; rdfs:comment "books" ; dct:description "books" ;
    ex:note "books" .
ex:note a owl:AnnotationProperty .
ex:hasAuthor a owl:ObjectProperty .
ex:publicationDate a owl:DatatypeProperty .
ex:author a owl:ObjectProperty ; rdfs:label "author" ; skos:altLabel "Author" .
ex:authorName a owl:DatatypeProperty ; rdfs:label "author name" .
ex:CV a owl:Class ; rdfs:label "résumé" .
ex:Category a owl:Class .
ex:Novel a owl:Class, ex:Category ; rdfs:label "Novel" .
ex:book1 ex:writtenBy ex:alice .
"""


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def catalog_of(text):
    return build_ontology_catalog(Graph().parse(data=PREFIXES + text, format="turtle"))


INDEX = build_exact_index(catalog_of(ONTOLOGY))


def mention(text, kind="UNKNOWN", mention_id="C1.M1"):
    return {"mention_id": mention_id, "text": text, "expected_kind": kind, "text_scope": "constraint",
            "scope_ref": "C1", "span": {"start": 0, "end": len(text)}}


def uris(text, kind="UNKNOWN", index=INDEX):
    return [c["uri"] for c in retrieve_exact_candidates(mention(text, kind), index).candidate_set["candidates"]]


def main():
    normalization_checks()
    source_checks()
    multiplicity_checks()
    kind_checks()
    empty_checks()
    evidence_checks()
    determinism_checks()
    contract_checks()
    isolation_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


def normalization_checks():
    check("normalization: casefold and trim ('AUTHOR', ' author ', 'author' are one key)",
          normalize_exact("AUTHOR") == normalize_exact(" author ") == normalize_exact("author") == "author")
    check("normalization: whitespace runs collapse ('publication   date' == 'publication date'; tabs, newlines)",
          normalize_exact("publication   date") == normalize_exact("publication\t\ndate") == "publication date")
    decomposed = unicodedata.normalize("NFD", "résumé")
    check("normalization: Unicode NFC (a decomposed é equals the composed one)",
          decomposed != "résumé" and normalize_exact(decomposed) == normalize_exact("résumé"))
    check("normalization: casefold, not lower (German ß folds to ss)", normalize_exact("STRASSE") == normalize_exact("straße"))
    check("normalization: no accent stripping ('résumé' is not 'resume')",
          normalize_exact("résumé") != normalize_exact("resume") and uris("resume") == []
          and uris("Résumé") == [EX + "CV"])
    check("normalization: no stemming ('authors' is not 'author')", uris("authors") == [])
    check("normalization: no substring ('author' does not match 'author name'; 'author name' does)",
          EX + "authorName" not in uris("author") and uris("author name") == [EX + "authorName"])
    check("normalization: no punctuation removal and no camelCase splitting inside the normalization",
          normalize_exact("has-Author") == "has-author" and normalize_exact("hasAuthor") == "hasauthor")
    check(f"normalization is versioned once ({EXACT_NORMALIZATION_VERSION})",
          EXACT_NORMALIZATION_VERSION == "exact-normalization/1" and INDEX.normalization_version
          == EXACT_NORMALIZATION_VERSION)


def source_checks():
    check("source: rdfs:label", EX + "author" in uris("author"))
    check("source: skos:prefLabel", uris("Publication") == [EX + "Publication"])
    check("source: skos:altLabel ('paper' finds ex:Publication)", uris("paper") == [EX + "Publication"])
    check("source: labels in every language, unfiltered ('Libro'@es finds ex:Book)",
          uris("Libro") == [EX + "Book"] and uris("book") == [EX + "Book"])
    check("source: derived local name without any label ('hasAuthor')", uris("hasAuthor") == [EX + "hasAuthor"])
    check("source: derived split local name ('has Author', 'publication date')",
          uris("has Author") == [EX + "hasAuthor"] and uris("publication date") == [EX + "publicationDate"])
    check("definitions are never indexed (skos:definition, rdfs:comment, dcterms:description: 'books')",
          uris("books") == [] and uris("A bound work that has books and pages") == [])
    check("generic annotations are never indexed (a declared annotation property's value 'books')",
          all(t.source in ("label", "alias", "derived_name") for targets in INDEX.entries.values() for t in targets))


def multiplicity_checks():
    check("duplicate labels: 'Person' returns every entity named so (no single winner)",
          uris("Person") == [EX + "Human", EX + "Person", EX + "alice", EX + "personProperty"])
    result = retrieve_exact_candidates(mention("author"), INDEX)
    (author,) = [c for c in result.candidate_set["candidates"] if c["uri"] == EX + "author"]
    sources = sorted((s["matched_source"], s["matched_text"]) for s in author["retrieval_evidence"])
    check("one URI found by label, alias and derived name: one candidate, one signal per (source, text)",
          sources == [("annotation", "Author"), ("annotation", "author"), ("derived_name", "author")]
          and sorted(t.source for t in result.matches if t.uri == EX + "author")
          == ["alias", "derived_name", "label"])
    check("candidate identity is (mention_id, uri): no URI twice",
          len({c["uri"] for c in result.candidate_set["candidates"]}) == len(result.candidate_set["candidates"]))
    check("every exact signal: method exact, score 1.0 (normalized equality), the normalization version",
          all(s["method"] == "exact" and s["score"] == 1.0 and s["method_version"] == EXACT_NORMALIZATION_VERSION
              for c in result.candidate_set["candidates"] for s in c["retrieval_evidence"]))
    check("candidates in URI order, never by preference", [c["uri"] for c in result.candidate_set["candidates"]]
          == sorted(c["uri"] for c in result.candidate_set["candidates"]))


def kind_checks():
    check("CLASS: only classes (not the property, not the individual named 'Person')",
          uris("Person", "CLASS") == [EX + "Human", EX + "Person"])
    check("PROPERTY: the property, not the class", uris("Person", "PROPERTY") == [EX + "personProperty"])
    check("INDIVIDUAL: only individuals", uris("Person", "INDIVIDUAL") == [EX + "alice"])
    check("UNKNOWN: no filter", len(uris("Person", "UNKNOWN")) == 4)
    check("punning (class + individual) passes CLASS and INDIVIDUAL, once each",
          uris("Novel", "CLASS") == [EX + "Novel"] and uris("Novel", "INDIVIDUAL") == [EX + "Novel"])
    check("an undeclared predicate is a PROPERTY candidate (and UNKNOWN), never a CLASS or an INDIVIDUAL",
          uris("writtenBy", "PROPERTY") == [EX + "writtenBy"] and uris("writtenBy") == [EX + "writtenBy"]
          and uris("writtenBy", "CLASS") == [] and uris("writtenBy", "INDIVIDUAL") == [])
    check("the compatibility table is explicit (undeclared only for PROPERTY)",
          "undeclared" in KIND_COMPATIBILITY["PROPERTY"] and "undeclared" not in KIND_COMPATIBILITY["CLASS"]
          and KIND_COMPATIBILITY["UNKNOWN"] is None)


def empty_checks():
    empty = retrieve_exact_candidates(mention("nothing like this"), INDEX)
    check("no match: empty candidates, exact still listed as run (not an error, no no_link)",
          empty.candidate_set == {"mention_id": "C1.M1", "methods_run": [{"method": "exact", "truncated": False}],
                                  "candidates": []} and empty.matches == () and empty.evidence == ())
    check("an empty or blank mention text matches nothing", uris("") == [] and uris("   ") == [])
    check("a malformed mention is refused, not guessed",
          isinstance(_raises(lambda: retrieve_exact_candidates(mention("x", "THING"), INDEX)), ContractViolation)
          and isinstance(_raises(lambda: retrieve_exact_candidates(mention("x", mention_id="M1"), INDEX)),
                         ContractViolation))


def evidence_checks():
    counter = iter(range(1, 100))
    result = retrieve_exact_candidates(mention("author"), INDEX, new_evidence_id=lambda: evidence_id("run-1", next(counter)),
                                       produced_by={"component": "ontology_linker", "request_id": None},
                                       ontology_ref="onto:1")
    by_source = {(e["matched_source"], e["matched_text"]): e for e in result.evidence if e["uri"] == EX + "author"}
    check("with caller-supplied ids: one lexical_match Evidence per match, all valid",
          len(result.evidence) == len(result.matches) and all(validate_evidence(e) for e in result.evidence))
    check("label / alias evidence: matched_source annotation, the annotation's fact key",
          by_source[("annotation", "author")]["annotation_fact_key"].startswith("fk:")
          and by_source[("annotation", "Author")]["annotation_fact_key"].startswith("fk:"))
    check("derived-name evidence: matched_source derived_name, no fact key invented",
          by_source[("derived_name", "author")]["annotation_fact_key"] is None)
    check("evidence: mention, URI, text, method and normalization version",
          all(e["mention_id"] == "C1.M1" and e["method"] == "exact" and e["method_version"]
              == EXACT_NORMALIZATION_VERSION for e in result.evidence))
    ids = {e["evidence_id"] for e in result.evidence}
    check("each signal cites one of its evidence ids", all(s["evidence_id"] in ids
                                                           for c in result.candidate_set["candidates"]
                                                           for s in c["retrieval_evidence"]))
    plain = retrieve_exact_candidates(mention("author"), INDEX)
    check("without ids: no evidence built, no evidence id on signals (no store owned by the retriever)",
          plain.evidence == () and all(s["evidence_id"] is None for c in plain.candidate_set["candidates"]
                                       for s in c["retrieval_evidence"]))
    check("the matches keep full provenance: label vs alias, predicate, language, derivation",
          {(t.source, t.predicate, t.derivation) for t in plain.matches if t.uri == EX + "author"}
          == {("label", "http://www.w3.org/2000/01/rdf-schema#label", None),
              ("alias", "http://www.w3.org/2004/02/skos/core#altLabel", None),
              ("derived_name", None, "local_name")})


def determinism_checks():
    base = Graph().parse(data=PREFIXES + ONTOLOGY, format="turtle")
    lines = base.serialize(format="nt").strip().splitlines()
    dumps = []
    for seed in (1, 2, 3):
        shuffled = list(lines)
        random.Random(seed).shuffle(shuffled)
        index = build_exact_index(build_ontology_catalog(Graph().parse(data="\n".join(shuffled), format="nt")))
        results = [retrieve_exact_candidates(mention(text, kind), index).candidate_set
                   for text in ("Person", "author", "has Author", "Libro") for kind in KIND_COMPATIBILITY]
        dumps.append(json.dumps({"entries": {k: [t.__dict__ for t in v] for k, v in index.entries.items()},
                                 "results": results}))
    check("determinism: catalogs from other triple orders give the same index and CandidateSets",
          len(set(dumps)) == 1)


def contract_checks():
    all_sets = [retrieve_exact_candidates(mention(text, kind), INDEX).candidate_set
                for text in ("Person", "author", "paper", "hasAuthor", "Libro", "Novel", "writtenBy", "zzz")
                for kind in KIND_COMPATIBILITY]
    check("every CandidateSet, LinkCandidate and RetrievalSignal satisfies its contract validator",
          all(validate_candidate_set(s) for s in all_sets)
          and all(validate_link_candidate(c) for s in all_sets for c in s["candidates"])
          and all(validate_retrieval_signal(r) for s in all_sets for c in s["candidates"]
                  for r in c["retrieval_evidence"]))
    check("the index is read-only and separate from the catalog",
          isinstance(INDEX, ExactIndex) and _raises(lambda: INDEX.entries.__setitem__("x", ()))
          and _raises(lambda: setattr(INDEX, "entries", {}))
          and not any(hasattr(OntologyCatalog, name) for name in ("lookup", "exact_index", "entries")))


def isolation_checks():

    text2shacl_root = os.path.join(REPO, "src", "text2shacl")
    users = []
    for root, _, files in os.walk(os.path.join(REPO, "src", "text2shacl")):
        for name in files:
            if name.endswith((".py", ".json")) and not semantic_core_file(os.path.join(root, name), text2shacl_root):
                with open(os.path.join(root, name), encoding="utf-8") as handle:
                    if re.search(r"text2shacl\.ontology_candidate_retrieval\b", (text := handle.read())) \
                            or references_module(text, "text2shacl.ontology.retrieval.candidates"):
                        users.append(os.path.relpath(os.path.join(root, name), REPO))
    context_module = "src/text2shacl/understanding/context/initial_retrieval.py"
    check(f"outside the semantic core, only the Linker's integration layer uses retrieval ({sorted(users) or 'none'})",
          sorted(users) == sorted(["src/text2shacl/workflows/full/workflow.py",
                                   "src/text2shacl/understanding/linking/factory.py", context_module]))
    import ast
    tree = ast.parse(open(os.path.join(REPO, context_module), encoding="utf-8").read())
    source = open(os.path.join(REPO, context_module), encoding="utf-8").read()
    from_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                  and n.module in ("text2shacl.ontology.retrieval.candidates", "text2shacl.ontology.retrieval.candidates")]
    imported = {(n.module, a.name) for n in from_nodes for a in n.names}
    # finding 2: every other way to reach the module is refused — ``import text2shacl.ontology.retrieval.candidates``
    # (any alias), a dotted import of a submodule, or the module name as a string (importlib): the module name may
    # occur in the source exactly as many times as there are ``from … import kind_allows`` statements.
    plain = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names
             if a.name in ("text2shacl.ontology.retrieval.candidates", "text2shacl.ontology.retrieval.candidates")
             or a.name.startswith(("text2shacl.ontology.retrieval.candidates.", "text2shacl.ontology.retrieval.candidates."))]
    mentions = len(re.findall(r"text2shacl\.ontology\.retrieval\.candidates\b", source))
    check(f"the Initial Context reaches the retrieval module only through kind_allows ({sorted(imported)}, "
          f"plain imports {plain}, name occurrences {mentions})",
          imported == {("text2shacl.ontology.retrieval.candidates", "kind_allows")} and not plain
          and mentions == len(from_nodes))
    import subprocess

    code = ("import sys, text2shacl.ontology.retrieval.candidates; print(sorted(m for m in sys.modules "
            "if m.split('.')[0] in ('langgraph', 'langchain_core') or m.startswith('text2shacl.workflows')))")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.path.join(REPO, "src"), "PYTHONDONTWRITEBYTECODE": "1"})
    check("imports no LangGraph, LangChain or multi-agent module", done.returncode == 0
          and done.stdout.strip() == "[]")


def _raises(function):
    try:
        function()
    except Exception as exc:  # the caller checks which
        return exc
    return None


if __name__ == "__main__":
    sys.exit(main())
