"""Lexical / fuzzy candidate retrieval (``text2shacl.ontology.retrieval.candidates``, 3B): the metric, the lexical
normalization, ranking, retention (min_score, limit), kinds, sources, evidence, determinism, contracts — and
that exact retrieval (3A) is unchanged.

Small ontologies written in the tests; no model, no external file.

    python tests/unit/ontology/test_ontology_lexical_retrieval.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import json
import math
import os
import random
import sys
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from rdflib import Graph  # noqa: E402

from text2shacl.ontology.retrieval.candidates import (  # noqa: E402
    EXACT_NORMALIZATION_VERSION,
    KIND_COMPATIBILITY,
    LEXICAL_METHOD_VERSION,
    LEXICAL_NORMALIZATION_VERSION,
    ExactIndex,
    LexicalIndex,
    build_exact_index,
    build_lexical_index,
    levenshtein_distance,
    lexical_similarity,
    normalize_exact,
    normalize_lexical,
    retrieve_exact_candidates,
    retrieve_lexical_candidates,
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
ex:author a owl:ObjectProperty ; rdfs:label "author" ; skos:altLabel "Author" .
ex:Authors a owl:Class ; rdfs:label "authors" .
ex:auther a owl:DatatypeProperty .
ex:Writer a owl:Class ; rdfs:label "writer" ; skos:altLabel "autor" .
ex:Scribe a owl:Class ; rdfs:label "writer" .
ex:hasAuthor a owl:ObjectProperty .
ex:publicationDate a owl:DatatypeProperty .
ex:Book a owl:Class ; rdfs:label "Book"@en ;
    skos:definition "quux definition" ; rdfs:comment "quux comment" ; dct:description "quux description" ;
    ex:note "quux note" .
ex:note a owl:AnnotationProperty .
ex:Pun a owl:Class, owl:ObjectProperty ; rdfs:label "pun" .
ex:alice a ex:Person ; rdfs:label "alicia" .
ex:Person a owl:Class ; rdfs:label "person" .
ex:CV a owl:Class ; rdfs:label "résumé" .
ex:book1 ex:writtenBy ex:alice .
"""
# Five names close to "node", nothing else: retention arithmetic without stray low scores.
NODES = """
ex:node a owl:Class .
ex:nodes a owl:Class .
ex:noda a owl:Class .
ex:nodel a owl:Class .
ex:anode a owl:Class .
"""


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def catalog_of(text):
    return build_ontology_catalog(Graph().parse(data=PREFIXES + text, format="turtle"))


CATALOG = catalog_of(ONTOLOGY)
INDEX = build_lexical_index(CATALOG)
NODE_INDEX = build_lexical_index(catalog_of(NODES))


def mention(text, kind="UNKNOWN", mention_id="C1.M1"):
    return {"mention_id": mention_id, "text": text, "expected_kind": kind, "text_scope": "constraint",
            "scope_ref": "C1", "span": {"start": 0, "end": len(text)}}


def run(text, kind="UNKNOWN", index=INDEX, **options):
    return retrieve_lexical_candidates(mention(text, kind), index, **options)


def uris(text, kind="UNKNOWN", index=INDEX, **options):
    return [c["uri"] for c in run(text, kind, index, **options).candidate_set["candidates"]]


def candidate(text, uri, kind="UNKNOWN", index=INDEX):
    return next(c for c in run(text, kind, index).candidate_set["candidates"] if c["uri"] == uri)


def main():
    similarity_checks()
    normalization_checks()
    ranking_checks()
    retention_checks()
    kind_checks()
    source_checks()
    best_match_checks()
    empty_checks()
    evidence_checks()
    determinism_checks()
    contract_checks()
    exact_unchanged_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


def similarity(a, b):
    return lexical_similarity(normalize_lexical(a), normalize_lexical(b))


def similarity_checks():
    check("similarity: author / author = 1.0", similarity("author", "author") == 1.0)
    check("similarity: author / authors = 1 - 1/7 (one insertion)",
          math.isclose(similarity("author", "authors"), 1 - 1 / 7))
    check("similarity: author / auther = 1 - 1/6 (one substitution)",
          math.isclose(similarity("author", "auther"), 1 - 1 / 6))
    check("similarity: publication date / publication dates = 1 - 1/17",
          math.isclose(similarity("publication date", "publication dates"), 1 - 1 / 17))
    check("similarity: closer spellings score higher (authors > auther > writer)",
          similarity("author", "authors") > similarity("author", "auther") > similarity("author", "writer"))
    check("similarity: symmetric, in [0, 1], 0.0 with no character in common ('abc' / 'xyz')",
          similarity("author", "auther") == similarity("auther", "author")
          and similarity("abc", "xyz") == 0.0
          and all(0.0 <= similarity(a, b) <= 1.0 for a in ("a", "author", "ab") for b in ("ba", "", "authority")))
    check("levenshtein: textbook distances (kitten/sitting 3, flaw/lawn 2, ''/abc 3, abc/abc 0)",
          levenshtein_distance("kitten", "sitting") == 3 and levenshtein_distance("flaw", "lawn") == 2
          and levenshtein_distance("", "abc") == 3 and levenshtein_distance("abc", "abc") == 0)
    check("similarity: no token-order heuristic ('date publication' is not 1.0 against 'publication date')",
          similarity("date publication", "publication date") < 1.0)
    check(f"metric and normalization are versioned once ({LEXICAL_METHOD_VERSION})",
          LEXICAL_METHOD_VERSION == "normalized-levenshtein/1+lexical-normalization/1"
          and INDEX.method_version == LEXICAL_METHOD_VERSION
          and INDEX.normalization_version == LEXICAL_NORMALIZATION_VERSION)


def normalization_checks():
    check("lexical normalization: camelCase / PascalCase split ('hasAuthor' -> 'has author', 'XMLParser' -> "
          "'xml parser')",
          normalize_lexical("hasAuthor") == "has author" and normalize_lexical("XMLParser") == "xml parser")
    check("lexical normalization: '_', '-' and Unicode hyphens are word boundaries",
          normalize_lexical("publication_date") == normalize_lexical("publication-date")
          == normalize_lexical("publication‐date") == normalize_lexical("publication  date") == "publication date")
    check("lexical normalization: NFC, casefold, trim, whitespace collapse",
          normalize_lexical(unicodedata.normalize("NFD", "  RÉSUMÉ\t ")) == "résumé"
          and normalize_lexical("STRASSE") == normalize_lexical("straße"))
    check("lexical normalization: no accent stripping, no stemming, no stopwords",
          normalize_lexical("résumé") != normalize_lexical("resume") and normalize_lexical("authors") == "authors"
          and normalize_lexical("the author of") == "the author of")
    check("normalize_exact differs from normalize_lexical (camelCase, hyphen, underscore)",
          normalize_exact("hasAuthor") == "hasauthor" != normalize_lexical("hasAuthor")
          and normalize_exact("has-Author") == "has-author" != normalize_lexical("has-Author")
          and normalize_exact("publication_date") != normalize_lexical("publication_date"))


def ranking_checks():
    found = run("author")
    scores = found.best_scores
    check("ranking: best score descending (author 1.0 > Authors 6/7 > {Writer via 'autor', auther} 5/6 > rest)",
          uris("author")[:4] == [EX + "author", EX + "Authors", EX + "Writer", EX + "auther"]
          and scores[EX + "author"] == 1.0 and math.isclose(scores[EX + "Authors"], 1 - 1 / 7)
          and scores[EX + "Writer"] == scores[EX + "auther"] and math.isclose(scores[EX + "auther"], 1 - 1 / 6)
          and list(scores.values()) == sorted(scores.values(), reverse=True))
    writers = uris("writer")[:2]
    check("ranking: equal best scores keep both URIs, ordered by URI (ex:Scribe < ex:Writer, both 1.0)",
          writers == [EX + "Scribe", EX + "Writer"]
          and run("writer").best_scores[EX + "Scribe"] == run("writer").best_scores[EX + "Writer"] == 1.0)
    check("ranking: a score tie across URIs is broken by URI only, both kept (ex:Writer < ex:auther, both 5/6)",
          uris("author").index(EX + "Writer") + 1 == uris("author").index(EX + "auther"))
    check("ranking: every candidate's signals carry its best score",
          all(r["score"] == scores[c["uri"]] for c in found.candidate_set["candidates"]
              for r in c["retrieval_evidence"]))


def retention_checks():
    every = run("node", index=NODE_INDEX)
    limited = run("node", index=NODE_INDEX, limit=2)
    check("limit=2 over 5 candidates: 2 returned, truncated, omitted 3",
          len(every.candidate_set["candidates"]) == 5 and len(limited.candidate_set["candidates"]) == 2
          # A bounded run also records its bound (limit), so a consumer can tell it from a complete one.
          and limited.candidate_set["methods_run"] == [{"method": "lexical", "truncated": True, "omitted": 3, "limit": 2}]
          and uris("node", index=NODE_INDEX, limit=2) == uris("node", index=NODE_INDEX)[:2])
    check("limit at or above the count: nothing truncated, no 'omitted'",
          run("node", index=NODE_INDEX, limit=5).candidate_set["methods_run"]
          == [{"method": "lexical", "truncated": False, "limit": 5}]
          and every.candidate_set["methods_run"] == [{"method": "lexical", "truncated": False}])
    kept = uris("author", min_score=0.84)
    check("min_score keeps best_score >= min_score (0.84: author 1.0 and Authors 0.857, not auther 0.833)",
          kept == [EX + "author", EX + "Authors"])
    check("min_score=1.0 keeps only names equal after lexical normalization",
          uris("has author", min_score=1.0) == [EX + "hasAuthor"])
    check("min_score is applied before limit (omitted counts only what passed min_score)",
          run("node", index=NODE_INDEX, min_score=0.8, limit=1).candidate_set["methods_run"]
          == [{"method": "lexical", "truncated": True, "omitted": 3, "limit": 1}]
          and len(uris("node", index=NODE_INDEX, min_score=0.8)) == 4)
    check("min_score=None and min_score=0 give the same candidates (scores of 0 are never matches)",
          uris("author") == uris("author", min_score=0) == uris("author", min_score=0.0))
    bad = [dict(limit=0), dict(limit=-1), dict(limit=1.5), dict(limit=True), dict(limit="2"),
           dict(min_score=-0.1), dict(min_score=1.1), dict(min_score="0.5"), dict(min_score=True),
           dict(min_score=float("nan"))]
    check("invalid limit / min_score are refused (ValueError), never clamped",
          all(isinstance(_raises(lambda options=options: run("author", **options)), ValueError) for options in bad))


def kind_checks():
    check("kind CLASS: classes only (ex:Authors, never the property ex:author)",
          EX + "Authors" in uris("author", "CLASS") and EX + "author" not in uris("author", "CLASS")
          and all("class" in candidate_types for candidate_types in _types("author", "CLASS")))
    check("kind PROPERTY: properties only (ex:author, ex:auther; never the class ex:Authors)",
          uris("author", "PROPERTY")[:2] == [EX + "author", EX + "auther"]
          and EX + "Authors" not in uris("author", "PROPERTY"))
    check("kind INDIVIDUAL: individuals only ('alicia' finds ex:alice, nothing else)",
          uris("alicia", "INDIVIDUAL") == [EX + "alice"])
    check("kind UNKNOWN: no filter (class, properties and individuals all candidates)",
          {EX + "author", EX + "Authors"} <= set(uris("author")) and EX + "alice" in uris("alice"))
    check("punning: a class and object property appears once, under CLASS, PROPERTY and UNKNOWN",
          all(uris("pun", kind).count(EX + "Pun") == 1 for kind in ("CLASS", "PROPERTY", "UNKNOWN"))
          and EX + "Pun" not in uris("pun", "INDIVIDUAL"))
    check("an undeclared predicate is a PROPERTY candidate ('written by' finds ex:writtenBy)",
          uris("written by", "PROPERTY")[0] == EX + "writtenBy"
          and EX + "writtenBy" not in uris("written by", "CLASS"))
    check("the kind table is the one exact retrieval uses",
          set(KIND_COMPATIBILITY) == {"CLASS", "PROPERTY", "INDIVIDUAL", "UNKNOWN"})


def _types(text, kind):
    return [c["entity_types"] for c in run(text, kind).candidate_set["candidates"]]


def source_checks():
    check("source: rdfs:label by fuzzy match ('persons' finds ex:Person through label 'person')",
          uris("persons", "CLASS")[0] == EX + "Person"
          and _signals("persons", EX + "Person", "CLASS")[0][:2] == ("annotation", "person"))
    check("source: skos:altLabel by fuzzy match ('autors' finds ex:Writer through alias 'autor')",
          ("annotation", "autor") in [s[:2] for s in _signals("autors", EX + "Writer", "CLASS")])
    check("source: derived local name by fuzzy match ('hasAuthr' finds ex:hasAuthor, a URI without label)",
          uris("hasAuthr")[0] == EX + "hasAuthor"
          and {s[1] for s in _signals("hasAuthr", EX + "hasAuthor")} == {"hasAuthor", "has Author"})
    check("source: derived split name by fuzzy match ('publication dat' finds ex:publicationDate)",
          uris("publication dat")[0] == EX + "publicationDate"
          and ("derived_name", "publication Date") in [s[:2] for s in _signals("publication dat", EX + "publicationDate")])
    texts = {t.text for targets in INDEX.entries.values() for t in targets}
    check("definitions are never indexed (skos:definition, rdfs:comment, dcterms:description)",
          not any("quux" in text for text in texts) and not any("quux" in key for key in INDEX.entries)
          and all("quux" not in m.target.text for m in run("quux definition").matches))
    check("generic annotations are never indexed (a declared annotation property's value)",
          "quux note" not in texts and all(m.target.text != "quux note" for m in run("quux note").matches))
    check("matched_source stays annotation / derived_name; matches keep label / alias / derived_name",
          {r["matched_source"] for c in run("author").candidate_set["candidates"] for r in c["retrieval_evidence"]}
          <= {"annotation", "derived_name"}
          and {m.target.source for m in run("author").matches} == {"label", "alias", "derived_name"})


def _signals(text, uri, kind="UNKNOWN"):
    return [(r["matched_source"], r["matched_text"], r["score"]) for r in candidate(text, uri, kind)["retrieval_evidence"]]


def best_match_checks():
    author = candidate("author", EX + "author")
    check("one LinkCandidate per URI, with every name tied at its best score as a signal "
          "(label 'author', alias 'Author', derived 'author')",
          [c["uri"] for c in run("author").candidate_set["candidates"]].count(EX + "author") == 1
          and sorted((r["matched_source"], r["matched_text"]) for r in author["retrieval_evidence"])
          == [("annotation", "Author"), ("annotation", "author"), ("derived_name", "author")])
    writer = candidate("autor", EX + "Writer")
    check("names below the URI's best score are not signals, but stay in matches "
          "(ex:Writer: alias 'autor' 1.0 is the signal; label 'writer' and the derived names are matches only)",
          [(r["matched_text"], r["score"]) for r in writer["retrieval_evidence"]] == [("autor", 1.0)]
          and {m.target.text for m in run("autor").matches if m.target.uri == EX + "Writer"}
          >= {"autor", "writer", "Writer"})
    check("no candidate_score field: the score lives in the signals and in best_scores",
          "candidate_score" not in author and "score" not in author
          and run("author").best_scores[EX + "author"] == 1.0)
    check("an exact match appears with lexical score 1.0, as a lexical signal only (no exact signal)",
          all(r["method"] == "lexical" and r["score"] == 1.0 for r in author["retrieval_evidence"])
          and run("author").candidate_set["methods_run"] == [{"method": "lexical", "truncated": False}])


def empty_checks():
    for text, kind, index, label in (("zzz", "UNKNOWN", INDEX, "no character in common with any name"),
                                     ("node", "INDIVIDUAL", NODE_INDEX, "no compatible entity"),
                                     ("  _-  ", "UNKNOWN", INDEX, "a mention that normalizes to nothing")):
        found = run(text, kind, index)
        check(f"empty result ({label}): no candidates, no error, lexical still listed in methods_run",
              found.candidate_set == {"mention_id": "C1.M1", "methods_run": [{"method": "lexical", "truncated": False}],
                                      "candidates": []}
              and found.matches == () and found.evidence == () and dict(found.best_scores) == {})
    check("a malformed mention is refused (ContractViolation), never guessed",
          isinstance(_raises(lambda: retrieve_lexical_candidates({**mention("author"), "expected_kind": "THING"},
                                                                   INDEX)), ContractViolation))


def evidence_checks():
    counter = iter(range(1, 1000))
    found = run("author", min_score=0.8, new_evidence_id=lambda: evidence_id("run-1", next(counter)),
                produced_by={"component": "lexical_retriever", "request_id": "r1"}, ontology_ref="onto:test")
    candidates = found.candidate_set["candidates"]
    check("evidence: one retrieval_signal per returned candidate (not lexical_match), contract-valid",
          len(found.evidence) == len(candidates) and all(e["kind"] == "retrieval_signal" for e in found.evidence)
          and all(validate_evidence(e) for e in found.evidence))
    by_id = {e["evidence_id"]: e for e in found.evidence}
    check("evidence: every signal cites its candidate's record (mention, URI, method, best score, method version)",
          all(by_id[r["evidence_id"]]["uri"] == c["uri"] and by_id[r["evidence_id"]]["mention_id"] == "C1.M1"
              and by_id[r["evidence_id"]]["method"] == "lexical"
              and by_id[r["evidence_id"]]["score"] == found.best_scores[c["uri"]]
              and by_id[r["evidence_id"]]["method_version"] == LEXICAL_METHOD_VERSION
              for c in candidates for r in c["retrieval_evidence"]))
    check("evidence carries no authorization field and no decision",
          all(not ({"authorized", "authorization", "decision", "allowed"} & set(e)) for e in found.evidence))
    check("provenance: matches keep the fact key of asserted names; derived names have none",
          all(m.target.fact_key for m in found.matches if m.target.source in ("label", "alias"))
          and all(m.target.fact_key is None and m.target.derivation for m in found.matches
                  if m.target.source == "derived_name"))
    plain = run("author")
    check("without an evidence allocator: no evidence, signals cite none",
          plain.evidence == () and all(r["evidence_id"] is None for c in plain.candidate_set["candidates"]
                                       for r in c["retrieval_evidence"]))
    check("an allocator without a producer is refused",
          isinstance(_raises(lambda: run("author", new_evidence_id=lambda: evidence_id("run-1", 1))), ValueError))


def determinism_checks():
    base = Graph().parse(data=PREFIXES + ONTOLOGY, format="turtle")
    lines = base.serialize(format="nt").strip().splitlines()
    dumps = []
    for seed in (1, 2, 3):
        shuffled = list(lines)
        random.Random(seed).shuffle(shuffled)
        index = build_lexical_index(build_ontology_catalog(Graph().parse(data="\n".join(shuffled), format="nt")))
        results = [(retrieve_lexical_candidates(mention(text, kind), index, limit=4).candidate_set,
                    [m.__dict__ for m in retrieve_lexical_candidates(mention(text, kind), index).matches])
                   for text in ("author", "writer", "hasAuthr", "pun") for kind in KIND_COMPATIBILITY]
        dumps.append(json.dumps({"entries": {k: [t.__dict__ for t in v] for k, v in index.entries.items()},
                                 "results": results}, default=str))
    check("determinism: catalogs from other triple orders give the same index, CandidateSets and matches",
          len(set(dumps)) == 1)
    check("determinism: repeated calls give equal results", run("author") == run("author"))


def contract_checks():
    sets = [run(text, kind, **options).candidate_set
            for text in ("author", "writer", "autor", "hasAuthr", "publication dat", "pun", "zzz", "alice")
            for kind in KIND_COMPATIBILITY for options in ({}, {"limit": 2}, {"min_score": 0.5})]
    check("every CandidateSet, LinkCandidate and RetrievalSignal satisfies its contract validator",
          all(validate_candidate_set(s) for s in sets)
          and all(validate_link_candidate(c) for s in sets for c in s["candidates"])
          and all(validate_retrieval_signal(r) for s in sets for c in s["candidates"] for r in c["retrieval_evidence"]))
    check("the lexical index is read-only, its own index, and separate from the catalog",
          isinstance(INDEX, LexicalIndex) and not isinstance(INDEX, ExactIndex)
          and _raises(lambda: INDEX.entries.__setitem__("x", ())) and _raises(lambda: setattr(INDEX, "entries", {}))
          and not any(hasattr(OntologyCatalog, name) for name in ("lexical_index", "exact_index", "entries")))


def exact_unchanged_checks():
    exact = build_exact_index(CATALOG)
    found = retrieve_exact_candidates(mention("author"), exact)
    check("exact retrieval unchanged: 'author' finds only ex:author, score 1.0, method exact, its own version",
          [c["uri"] for c in found.candidate_set["candidates"]] == [EX + "author"]
          and all(r["method"] == "exact" and r["score"] == 1.0
                  for c in found.candidate_set["candidates"] for r in c["retrieval_evidence"])
          and exact.normalization_version == EXACT_NORMALIZATION_VERSION)
    check("exact retrieval unchanged: no separator splitting, no fuzziness ('has-author' finds nothing exactly; "
          "lexically it is 1.0)",
          [c["uri"] for c in retrieve_exact_candidates(mention("has-author"), exact).candidate_set["candidates"]]
          == [] and run("has-author").best_scores[EX + "hasAuthor"] == 1.0 and [c["uri"] for c in retrieve_exact_candidates(mention("authors"), exact)
                     .candidate_set["candidates"]] == [EX + "Authors"])


def _raises(function):
    try:
        function()
    except Exception as exc:  # the caller checks which
        return exc
    return None


if __name__ == "__main__":
    sys.exit(main())
