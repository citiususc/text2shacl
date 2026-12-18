"""Semantic candidate retrieval (``text2shacl.ontology.retrieval.candidates``, 3C): cosine, embedding validation,
the semantic normalization, indexed sources, ranking, aggregation, retention (limit, min_score in [-1, 1]),
kinds, model identity, shared texts, evidence, determinism, contracts, import isolation — and that exact and
lexical retrieval (3A, 3B) are unchanged.

A fake embedder with an explicit table; no model, no download, no network.

    python tests/unit/ontology/test_ontology_semantic_retrieval.py
"""
from tests.support.paths import ROOT as TEST_ROOT

from tests.support.architecture_contracts import semantic_core_file
import json
import math
import os
import random
import subprocess
import sys
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from rdflib import Graph  # noqa: E402

from text2shacl.ontology.retrieval.candidates import (  # noqa: E402
    KIND_COMPATIBILITY,
    SEMANTIC_NORMALIZATION_VERSION,
    SEMANTIC_SCORING_VERSION,
    EmbeddingModelMismatch,
    InvalidEmbedding,
    SemanticIndex,
    SymmetricSemanticEmbedder,
    build_exact_index,
    build_lexical_index,
    build_semantic_index,
    cosine_similarity,
    normalize_exact,
    normalize_lexical,
    normalize_semantic,
    retrieve_exact_candidates,
    retrieve_lexical_candidates,
    retrieve_semantic_candidates,
    semantic_embedder,
    semantic_method_version,
)
from text2shacl.ontology.catalog import OntologyCatalog, build_ontology_catalog  # noqa: E402
from text2shacl.understanding.linking.contracts import validate_candidate_set, validate_link_candidate, validate_retrieval_signal  # noqa: E402
from text2shacl.understanding.ontology_contracts import ContractViolation, evidence_id, validate_evidence  # noqa: E402

CHECKS = []
EX = "http://example.org/"
MODEL = "model-A"
PREFIXES = """@prefix ex: <http://example.org/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
"""
ONTOLOGY = """
ex:Author a owl:Class ; rdfs:label "Author"@en ; skos:definition "A person who creates written works"@en .
ex:Book a owl:Class ; rdfs:label "Book"@en, "Libro"@es ; skos:altLabel "Volume" ; ex:note "writer note" .
ex:note a owl:AnnotationProperty .
ex:Person a owl:Class ; rdfs:label "Person" .
ex:Human a owl:Class ; rdfs:label "Person" .
ex:Anonymous a owl:Class .
ex:Blank a owl:Class ; rdfs:label "   " .
ex:hasAuthor a owl:ObjectProperty .
ex:publicationDate a owl:DatatypeProperty ; rdfs:comment "The date on which a work was published" .
ex:Pun a owl:Class, owl:ObjectProperty ; rdfs:label "pun" .
ex:alice a ex:Person ; rdfs:label "Alice" .
ex:book1 ex:writtenBy ex:alice .
"""
# Five classes, every text the same default vector: a five-way tie for retention arithmetic.
FIVE = """
ex:A a owl:Class .
ex:B a owl:Class .
ex:C a owl:Class .
ex:D a owl:Class .
ex:E a owl:Class .
"""

# Axes: (writing, book, date, person, other). Every text not listed is OTHER.
OTHER = (0, 0, 0, 0, 1)
VECTORS = {
    "writer": (1, 0, 0, 0, 0),
    "A person who creates written works": (0.9, 0, 0, 0.3, 0),
    "Author": (0.6, 0, 0, 0.8, 0),
    "hasAuthor": (0.8, 0, 0, 0.6, 0),
    "has Author": (0.6, 0, 0, 0.8, 0),
    "writtenBy": (0.7, 0, 0, 0.7, 0),
    "written By": (0.7, 0, 0, 0.7, 0),
    "Book": (0.2, 1, 0, 0, 0),
    "Libro": (0.2, 1, 0, 0, 0),
    "Volume": (0, 1, 0, 0, 1),
    "tome": (0, 1, 0, 0, 1),
    "The date on which a work was published": (0.1, 0.2, 1, 0, 0),
    "Anonymous": (-0.8, 0, 0, 0, 0.6),
    "Person": (0, 0, 0, 1, 0),
    "someone": (0, 0, 0, 1, 0),
    "writer note": (1, 0, 0, 0, 0),  # a generic annotation's value: would score 1.0 if it were indexed
}


class FakeEmbedder:
    """A SemanticEmbedder over explicit tables: ``table`` for documents, ``queries`` for queries (the same
    table unless given: symmetric). Records document and query calls separately."""

    def __init__(self, table=None, default=OTHER, *, queries=None, model=MODEL):
        self.embedding_model_id = model
        self.table, self.default = dict(VECTORS if table is None else table), default
        self.queries = self.table if queries is None else dict(queries)
        self.document_calls, self.query_calls = [], []

    def embed_documents(self, texts):
        self.document_calls.append(list(texts))
        return [list(self.table.get(text, self.default)) for text in texts]

    def embed_query(self, text):
        self.query_calls.append(text)
        return list(self.queries.get(text, self.default))

    def embedded(self):
        return [text for call in self.document_calls for text in call]


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def catalog_of(text):
    return build_ontology_catalog(Graph().parse(data=PREFIXES + text, format="turtle"))


CATALOG = catalog_of(ONTOLOGY)
BUILD = FakeEmbedder()
INDEX = build_semantic_index(CATALOG, BUILD)
FIVE_INDEX = build_semantic_index(catalog_of(FIVE), FakeEmbedder())


def mention(text, kind="UNKNOWN", mention_id="C1.M1"):
    return {"mention_id": mention_id, "text": text, "expected_kind": kind, "text_scope": "constraint",
            "scope_ref": "C1", "span": {"start": 0, "end": len(text)}}


def run(text, kind="UNKNOWN", index=INDEX, embedder=None, model=MODEL, **options):
    return retrieve_semantic_candidates(mention(text, kind), index, embedder or FakeEmbedder(model=model), **options)


def uris(text, kind="UNKNOWN", index=INDEX, **options):
    return [c["uri"] for c in run(text, kind, index, **options).candidate_set["candidates"]]


def candidate(text, uri, kind="UNKNOWN"):
    return next(c for c in run(text, kind).candidate_set["candidates"] if c["uri"] == uri)


def cos(a, b):
    # An independent reference for the expected scores.
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def main():
    cosine_checks()
    validation_checks()
    normalization_checks()
    source_checks()
    ranking_checks()
    aggregation_checks()
    retention_checks()
    kind_checks()
    model_checks()
    encoder_checks()
    asymmetric_checks()
    duplicate_checks()
    semantic_only_checks()
    empty_checks()
    evidence_checks()
    determinism_checks()
    contract_checks()
    adapter_checks()
    isolation_checks()
    unchanged_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


def cosine_checks():
    check("cosine: identical vectors -> 1.0 (also scaled: (1, 2) / (2, 4))",
          math.isclose(cosine_similarity((1, 2, 3), (1, 2, 3)), 1.0)
          and math.isclose(cosine_similarity((1, 2), (2, 4)), 1.0) and cosine_similarity((1, 0), (5, 0)) == 1.0)
    check("cosine: orthogonal -> 0.0", cosine_similarity((1, 0), (0, 1)) == 0.0)
    check("cosine: opposite -> -1.0, not rescaled to [0, 1]",
          math.isclose(cosine_similarity((1, 2), (-1, -2)), -1.0) and cosine_similarity((0, 3), (0, -1)) == -1.0)
    check("cosine: known intermediate values ((1,0)/(1,1) = 1/sqrt 2; (3,4)/(4,3) = 24/25)",
          math.isclose(cosine_similarity((1, 0), (1, 1)), 1 / math.sqrt(2))
          and math.isclose(cosine_similarity((3, 4), (4, 3)), 24 / 25))
    rng = random.Random(7)
    pairs = [([rng.uniform(-5, 5) for _ in range(6)], [rng.uniform(-5, 5) for _ in range(6)]) for _ in range(200)]
    check("cosine: always within [-1, 1] and equal to the textbook formula (200 random pairs)",
          all(-1.0 <= cosine_similarity(a, b) <= 1.0 and math.isclose(cosine_similarity(a, b), cos(a, b), abs_tol=1e-12)
              for a, b in pairs))


def validation_checks():
    def build(vector_for=None, vectors=None):
        def embed(texts):
            return vectors if vectors is not None else [vector_for(text) for text in texts]
        return lambda: build_semantic_index(CATALOG, SymmetricSemanticEmbedder(MODEL, embed))

    cases = {
        "dimension zero": build(lambda text: []),
        "different dimensions": build(lambda text: (1, 0) if text == "Author" else (1, 0, 0)),
        "NaN": build(lambda text: (float("nan"), 1.0) if text == "Book" else (1.0, 0.0)),
        "+infinity": build(lambda text: (float("inf"), 1.0)),
        "-infinity": build(lambda text: (1.0, float("-inf"))),
        "zero vector": build(lambda text: (0.0, 0.0) if text == "Person" else (1.0, 0.0)),
        "non-numeric value": build(lambda text: ("1", 0.0)),
        "None value": build(lambda text: (None, 1.0)),
        "bool value": build(lambda text: (True, 1.0)),
        "a string, not a vector": build(lambda text: "10"),
        "too few vectors": build(vectors=[(1.0, 0.0)]),
        "too many vectors": build(vectors=[(1.0, 0.0)] * 999),
    }
    for label, function in cases.items():
        check(f"embedding validation (index): {label} -> InvalidEmbedding",
              isinstance(_raises(function), InvalidEmbedding))
    for label, table in (("query of another dimension", {"writer": (1, 0)}),
                         ("query of dimension zero", {"writer": ()}),
                         ("query with NaN", {"writer": (float("nan"), 0, 0, 0, 0)}),
                         ("query with infinity", {"writer": (float("inf"), 0, 0, 0, 0)}),
                         ("zero query vector", {"writer": (0, 0, 0, 0, 0)}),
                         ("non-numeric query value", {"writer": ("1", 0, 0, 0, 0)}),
                         ("several vectors for one query", {"writer": ((1, 0, 0, 0, 0), (1, 0, 0, 0, 0))})):
        check(f"embedding validation (query): {label} -> InvalidEmbedding",
              isinstance(_raises(lambda table=table: run("writer", embedder=FakeEmbedder(table))), InvalidEmbedding))
    check("vectors are stored L2-normalized, with the index's dimension",
          INDEX.dimension == 5 and all(len(v) == 5 and math.isclose(math.hypot(*v), 1.0) for v in INDEX.vectors.values()))


def normalization_checks():
    check("semantic normalization: NFC, whitespace collapse, trim",
          normalize_semantic(unicodedata.normalize("NFD", "  résumé \t of\n  works ")) == "résumé of works")
    check("semantic normalization keeps case, camelCase, accents, hyphens and plurals",
          normalize_semantic("hasAuthor") == "hasAuthor" and normalize_semantic("Author") != normalize_semantic("author")
          and normalize_semantic("Résumés-X") == "Résumés-X")
    check("semantic normalization differs from the exact (casefold) and lexical (camelCase split) ones",
          normalize_semantic("Author") != normalize_exact("Author")
          and normalize_semantic("hasAuthor") != normalize_lexical("hasAuthor"))
    check(f"versions centralized: {semantic_method_version(MODEL)}",
          semantic_method_version(MODEL) == "cosine/1+semantic-text-normalization/1+model:model-A"
          and INDEX.method_version == semantic_method_version(MODEL)
          and INDEX.normalization_version == SEMANTIC_NORMALIZATION_VERSION
          and INDEX.scoring_version == SEMANTIC_SCORING_VERSION and INDEX.embedding_model_id == MODEL)


def _targets(text):
    return INDEX.entries.get(text, ())


def source_checks():
    check("source: rdfs:label is an entry ('Person': labels of ex:Human and ex:Person, and ex:Person's local name)",
          [(t.uri, t.source) for t in _targets("Person")]
          == [(EX + "Human", "label"), (EX + "Person", "derived_name"), (EX + "Person", "label")])
    check("source: skos:altLabel is an entry, and found ('tome' -> ex:Book through alias 'Volume', 1.0)",
          [(t.uri, t.source) for t in _targets("Volume")] == [(EX + "Book", "alias")]
          and uris("tome")[0] == EX + "Book" and math.isclose(run("tome").best_scores[EX + "Book"], 1.0)
          and [r["matched_text"] for r in candidate("tome", EX + "Book")["retrieval_evidence"]] == ["Volume"])
    check("source: definitions are entries (skos:definition, rdfs:comment), unlike exact and lexical",
          [(t.uri, t.source) for t in _targets("A person who creates written works")] == [(EX + "Author", "definition")]
          and [(t.uri, t.source) for t in _targets("The date on which a work was published")]
          == [(EX + "publicationDate", "definition")])
    check("source: derived local_name ('hasAuthor' -> 1.0 through the local name)",
          [(t.source, t.derivation) for t in _targets("hasAuthor")] == [("derived_name", "local_name")]
          and run("hasAuthor").best_scores[EX + "hasAuthor"] == 1.0
          and [r["matched_text"] for r in candidate("hasAuthor", EX + "hasAuthor")["retrieval_evidence"]] == ["hasAuthor"])
    check("source: derived split_local_name ('has Author' -> 1.0 through the split name)",
          [(t.source, t.derivation) for t in _targets("has Author")] == [("derived_name", "split_local_name")]
          and [r["matched_text"] for r in candidate("has Author", EX + "hasAuthor")["retrieval_evidence"]] == ["has Author"])
    texts = {t.text for targets in INDEX.entries.values() for t in targets}
    check("generic annotations are never entries (ex:note 'writer note' would score 1.0 against 'writer')",
          "writer note" not in INDEX.entries and "writer note" not in texts
          and "writer note" not in BUILD.embedded()
          and all(m.target.text != "writer note" for m in run("writer").matches))
    libro = _targets("Libro")
    check("every language indexed, untranslated, language kept ('Libro'@es, 'Book'@en: own entries)",
          [(t.uri, t.language) for t in libro] == [(EX + "Book", "es")]
          and [t.language for t in _targets("Book") if t.source == "label"] == ["en"])
    check("each text is its own entry: no concatenated entity document",
          not any("Author" in key and "written" in key for key in INDEX.entries))


def ranking_checks():
    found = run("writer")
    scores = found.best_scores
    expected = [EX + "Author", EX + "hasAuthor", EX + "writtenBy", EX + "Book", EX + "publicationDate"]
    check("ranking: Author (definition 0.949) > hasAuthor (0.8) > writtenBy (0.707) > Book (0.196) > "
          "publicationDate (0.098)",
          uris("writer")[:5] == expected
          and math.isclose(scores[EX + "Author"], cos(VECTORS["writer"], VECTORS["A person who creates written works"]))
          and math.isclose(scores[EX + "hasAuthor"], 0.8) and math.isclose(scores[EX + "writtenBy"], 1 / math.sqrt(2)))
    check("ranking: best score descending all the way down",
          list(scores.values()) == sorted(scores.values(), reverse=True))
    check("ties: equal best scores keep every URI, ordered by URI only (A..E all 1.0; Human < Person)",
          uris("anything", index=FIVE_INDEX) == [EX + c for c in "ABCDE"]
          and uris("someone")[:2] == [EX + "Human", EX + "Person"]
          and run("someone").best_scores[EX + "Human"] == run("someone").best_scores[EX + "Person"] == 1.0)


def aggregation_checks():
    author = candidate("writer", EX + "Author")
    found = run("writer")
    mine = [m for m in found.matches if m.target.uri == EX + "Author"]
    check("aggregation: one LinkCandidate per URI",
          [c["uri"] for c in found.candidate_set["candidates"]].count(EX + "Author") == 1)
    check("aggregation: best_score is the max over the URI's entries",
          found.best_scores[EX + "Author"] == max(m.score for m in mine) and len(mine) == 3)
    check("aggregation: signals only for the entries tied at the best score (the definition)",
          [(r["matched_source"], r["matched_text"]) for r in author["retrieval_evidence"]]
          == [("annotation", "A person who creates written works")])
    check("aggregation: matches keep the other entries with their scores (label and local name 'Author', 0.6)",
          sorted((m.target.source, m.target.text, round(m.score, 6)) for m in mine)
          == [("definition", "A person who creates written works", round(0.9 / math.sqrt(0.9), 6)),
              ("derived_name", "Author", 0.6), ("label", "Author", 0.6)])
    check("matched_source: definition and alias are 'annotation', derived names 'derived_name'",
          candidate("tome", EX + "Book")["retrieval_evidence"][0]["matched_source"] == "annotation"
          and candidate("hasAuthor", EX + "hasAuthor")["retrieval_evidence"][0]["matched_source"] == "derived_name")


def retention_checks():
    limited = run("anything", index=FIVE_INDEX, limit=2)
    check("limit=2 over 5 candidates: 2 returned, truncated, omitted 3",
          [c["uri"] for c in limited.candidate_set["candidates"]] == [EX + "A", EX + "B"]
          # A bounded run also records its bound (limit).
          and limited.candidate_set["methods_run"] == [{"method": "semantic", "truncated": True, "omitted": 3, "limit": 2}])
    check("no truncation: truncated false, no 'omitted'",
          run("anything", index=FIVE_INDEX, limit=5).candidate_set["methods_run"]
          == [{"method": "semantic", "truncated": False, "limit": 5}])
    everything = uris("writer")
    check("no policy (limit=None, min_score=None): every compatible entity, negative cosines included "
          "(ex:Anonymous -0.8, last)",
          len(everything) == len(CATALOG) and everything[-1] == EX + "Anonymous"
          and math.isclose(run("writer").best_scores[EX + "Anonymous"], -0.8))
    check("min_score keeps best_score >= min_score (0.75: Author, hasAuthor)",
          uris("writer", min_score=0.75) == [EX + "Author", EX + "hasAuthor"])
    check("min_score accepts the whole cosine range: -1 keeps everything, 0 drops the negative, 1 keeps cosine 1",
          uris("writer", min_score=-1) == everything and EX + "Anonymous" not in uris("writer", min_score=0.0)
          and uris("writer", min_score=1.0) == [] and uris("someone", min_score=1.0) == [EX + "Human", EX + "Person"])
    check("min_score is applied before limit (0.5 keeps 3, limit 1 omits 2)",
          run("writer", min_score=0.5, limit=1).candidate_set["methods_run"]
          == [{"method": "semantic", "truncated": True, "omitted": 2, "limit": 1}])
    bad = [dict(min_score=-1.01), dict(min_score=1.01), dict(min_score=float("nan")), dict(min_score="0.5"),
           dict(min_score=True), dict(limit=0), dict(limit=-2), dict(limit=2.0), dict(limit=True)]
    check("invalid min_score (outside [-1, 1], NaN, non-number) and limit are refused (ValueError)",
          all(isinstance(_raises(lambda options=options: run("writer", **options)), ValueError) for options in bad))


def kind_checks():
    check("kind CLASS: classes only (Author first; no property)",
          uris("writer", "CLASS")[0] == EX + "Author"
          and not {EX + "hasAuthor", EX + "writtenBy", EX + "publicationDate"} & set(uris("writer", "CLASS")))
    check("kind PROPERTY: properties only, undeclared ex:writtenBy included",
          uris("writer", "PROPERTY")[:2] == [EX + "hasAuthor", EX + "writtenBy"]
          and EX + "Author" not in uris("writer", "PROPERTY") and EX + "note" in uris("writer", "PROPERTY"))
    check("kind INDIVIDUAL: individuals only", uris("writer", "INDIVIDUAL") == [EX + "alice"])
    check("kind UNKNOWN: no filter (classes, properties, individuals)",
          {EX + "Author", EX + "hasAuthor", EX + "alice"} <= set(uris("writer")))
    check("punning: a class and object property appears once, under CLASS, PROPERTY and UNKNOWN",
          all(uris("pun", kind).count(EX + "Pun") == 1 for kind in ("CLASS", "PROPERTY", "UNKNOWN"))
          and EX + "Pun" not in uris("pun", "INDIVIDUAL"))
    check("the kind table is the one of exact and lexical retrieval",
          set(KIND_COMPATIBILITY) == {"CLASS", "PROPERTY", "INDIVIDUAL", "UNKNOWN"})


def model_checks():
    other = FakeEmbedder(model="model-B")
    check("model mismatch: index of model-A, embedder of model-B: fails, same dimension, before embed_query",
          isinstance(_raises(lambda: run("writer", embedder=other)), EmbeddingModelMismatch)
          and other.query_calls == [] and other.document_calls == [])
    check("the embedder owns the id: a stable non-empty embedding_model_id (index and query)",
          all(isinstance(_raises(lambda value=value: build_semantic_index(CATALOG, FakeEmbedder(model=value))),
                         ValueError) for value in ("", "   ", None, " model-A", 3))
          and isinstance(_raises(lambda: run("writer", model="")), ValueError)
          and INDEX.embedding_model_id == BUILD.embedding_model_id)

    class NoId:
        def embed_documents(self, texts):
            return [OTHER for _ in texts]

        def embed_query(self, text):
            return OTHER

    class DocumentsOnly:
        embedding_model_id = MODEL

        def embed_documents(self, texts):
            return [OTHER for _ in texts]

    check("an embedder without an id, or without the operation needed, is refused",
          isinstance(_raises(lambda: build_semantic_index(CATALOG, NoId())), ValueError)
          and isinstance(_raises(lambda: run("writer", embedder=DocumentsOnly())), TypeError))
    check("the model id is in every signal's method_version",
          all(r["method_version"].endswith("+model:model-A") for c in run("writer").candidate_set["candidates"]
              for r in c["retrieval_evidence"]))


def encoder_checks():
    embedder = FakeEmbedder()
    build_semantic_index(CATALOG, embedder)
    check("build_semantic_index encodes with embed_documents (one call), never embed_query",
          len(embedder.document_calls) == 1 and embedder.query_calls == [])
    query = FakeEmbedder()
    run("writer", embedder=query)
    check("retrieve_semantic_candidates encodes the mention with embed_query, exactly once, never embed_documents",
          query.query_calls == ["writer"] and query.document_calls == [])


# Documents and queries encoded differently in one space (axes: author, written work). As a document,
# "written by" lands near the text "written work"; as a query (an instruction-tuned model reads the intent:
# who wrote it) it lands near "author". The right ranking needs documents -> embed_documents and the
# mention -> embed_query.
ASYMMETRIC = """
ex:Author a owl:Class ; rdfs:label "author" .
ex:WrittenWork a owl:Class ; rdfs:label "written work" .
"""
DOCUMENTS = {"author": (1, 0), "written work": (0, 1), "Author": (1, 0), "WrittenWork": (0, 1),
             "Written Work": (0, 1), "written by": (0.1, 1)}
QUERIES = {"written by": (1, 0.1)}


def asymmetric_checks():
    embedder = FakeEmbedder(DOCUMENTS, queries=QUERIES)
    index = build_semantic_index(catalog_of(ASYMMETRIC), embedder)
    found = retrieve_semantic_candidates(mention("written by", "CLASS"), index, embedder)
    check("asymmetric backend: the query encoding ranks ex:Author first for 'written by'",
          [c["uri"] for c in found.candidate_set["candidates"]] == [EX + "Author", EX + "WrittenWork"]
          and math.isclose(found.best_scores[EX + "Author"], cos((1, 0.1), (1, 0))))
    as_document = SymmetricSemanticEmbedder(MODEL, embedder.embed_documents)
    wrong = retrieve_semantic_candidates(mention("written by", "CLASS"), index, as_document)
    check("the same mention encoded as a document would rank ex:WrittenWork first (guard against symmetry)",
          [c["uri"] for c in wrong.candidate_set["candidates"]] == [EX + "WrittenWork", EX + "Author"])
    check("the asymmetric index stores document vectors only (the query vector is never indexed)",
          "written by" not in index.entries and embedder.query_calls == ["written by"])


def duplicate_checks():
    embedder = FakeEmbedder()
    index = build_semantic_index(CATALOG, embedder)
    check("index build: one embed_documents call, each distinct text embedded once ('Person' of two URIs: once)",
          len(embedder.document_calls) == 1 and embedder.embedded().count("Person") == 1
          and len(embedder.embedded()) == len(set(embedder.embedded())) == len(index.entries))
    check("a shared text keeps every target: ex:Human and ex:Person both candidates",
          {EX + "Human", EX + "Person"} <= set(uris("someone"))
          and {t.uri for t in index.entries["Person"]} == {EX + "Human", EX + "Person"})
    query = FakeEmbedder()
    run("writer", embedder=query)
    check("a query embeds the mention once, as a query, nothing else",
          query.query_calls == ["writer"] and query.document_calls == [])


def semantic_only_checks():
    exact = retrieve_exact_candidates(mention("writer"), build_exact_index(CATALOG))
    lexical_index = build_lexical_index(CATALOG)
    definition = "A person who creates written works"
    check("semantic-only discovery: exact finds nothing for 'writer'", exact.candidate_set["candidates"] == [])
    check("semantic-only discovery: the definition exists only in the semantic index",
          not any(t.text == definition for targets in lexical_index.entries.values() for t in targets)
          and all(m.target.text != definition for m in
                  retrieve_lexical_candidates(mention("writer"), lexical_index).matches)
          and definition in INDEX.entries)
    check("semantic-only discovery: semantic ranks ex:Author first for 'writer', through its definition",
          uris("writer")[0] == EX + "Author"
          and candidate("writer", EX + "Author")["retrieval_evidence"][0]["matched_text"] == definition)


def empty_checks():
    embedder = FakeEmbedder()
    found = run("  \t ", embedder=embedder)
    check("a mention that normalizes to nothing: no candidates, semantic in methods_run, nothing embedded",
          found.candidate_set == {"mention_id": "C1.M1", "methods_run": [{"method": "semantic", "truncated": False}],
                                  "candidates": []} and embedder.query_calls == embedder.document_calls == [])
    blank = candidate("Blank", EX + "Blank")
    check("a blank label is no display label (display.label None, the candidate stays contract-valid)",
          blank["display"] == {"qname": "ex:Blank", "label": None} and validate_link_candidate(blank))
    check("a label of only whitespace is not an entry (ex:Blank keeps its derived name)",
          "" not in INDEX.entries and {t.source for targets in INDEX.entries.values() for t in targets
                                       if t.uri == EX + "Blank"} == {"derived_name"})
    builder = FakeEmbedder()
    empty = build_semantic_index(catalog_of(""), builder)
    check("an empty catalog: an empty index (dimension None), no embedding, queries return nothing",
          empty.entries == {} and empty.dimension is None and builder.document_calls == []
          and run("writer", index=empty).candidate_set["candidates"] == [])
    check("a malformed mention is refused (ContractViolation)",
          isinstance(_raises(lambda: retrieve_semantic_candidates({**mention("writer"), "mention_id": "x"}, INDEX,
                                                                  FakeEmbedder())),
                     ContractViolation))


def evidence_checks():
    counter = iter(range(1, 1000))
    found = run("writer", min_score=0.5, new_evidence_id=lambda: evidence_id("run-1", next(counter)),
                produced_by={"component": "semantic_retriever", "request_id": None}, ontology_ref="onto:test")
    candidates = found.candidate_set["candidates"]
    by_id = {e["evidence_id"]: e for e in found.evidence}
    check("evidence: one retrieval_signal per returned candidate (not lexical_match), contract-valid",
          len(found.evidence) == len(candidates) == 3 and all(e["kind"] == "retrieval_signal" for e in found.evidence)
          and all(validate_evidence(e) for e in found.evidence))
    check("evidence: method semantic, best score, method version; every signal cites its record",
          all(by_id[r["evidence_id"]]["uri"] == c["uri"] and by_id[r["evidence_id"]]["method"] == "semantic"
              and by_id[r["evidence_id"]]["score"] == found.best_scores[c["uri"]] == r["score"]
              and by_id[r["evidence_id"]]["method_version"] == semantic_method_version(MODEL)
              for c in candidates for r in c["retrieval_evidence"]))
    check("evidence carries no authorization field and no decision",
          all(not ({"authorized", "authorization", "decision", "allowed"} & set(e)) for e in found.evidence))
    plain = run("writer")
    check("without an allocator: no evidence, signals cite none",
          plain.evidence == () and all(r["evidence_id"] is None for c in plain.candidate_set["candidates"]
                                       for r in c["retrieval_evidence"]))
    check("provenance in matches: text, source, predicate, language, fact key / derivation, score",
          all(m.target.fact_key and m.target.predicate for m in plain.matches if m.target.source != "derived_name")
          and all(m.target.fact_key is None and m.target.derivation and m.target.derivation_version
                  for m in plain.matches if m.target.source == "derived_name")
          and any(m.target.source == "definition" and m.target.language == "en"
                  and m.target.predicate.endswith("skos/core#definition") for m in plain.matches)
          and all(isinstance(m.score, float) for m in plain.matches))


def determinism_checks():
    lines = Graph().parse(data=PREFIXES + ONTOLOGY, format="turtle").serialize(format="nt").strip().splitlines()
    dumps = []
    for seed in (1, 2, 3):
        shuffled = list(lines)
        random.Random(seed).shuffle(shuffled)
        index = build_semantic_index(build_ontology_catalog(Graph().parse(data="\n".join(shuffled), format="nt")),
                                     FakeEmbedder())
        results = [(retrieve_semantic_candidates(mention(text, kind), index, FakeEmbedder(), limit=4).candidate_set,
                    [(m.target.__dict__, m.text, m.score) for m in retrieve_semantic_candidates(
                        mention(text, kind), index, FakeEmbedder()).matches])
                   for text in ("writer", "someone", "tome", "pun") for kind in KIND_COMPATIBILITY]
        dumps.append(json.dumps({"entries": {k: [t.__dict__ for t in v] for k, v in index.entries.items()},
                                 "vectors": dict(index.vectors), "dimension": index.dimension, "results": results}))
    check("determinism: catalogs from other triple orders give the same index, scores and CandidateSets",
          len(set(dumps)) == 1)
    check("determinism: repeated calls give equal results", run("writer") == run("writer"))


def contract_checks():
    sets = [run(text, kind, **options).candidate_set
            for text in ("writer", "someone", "tome", "hasAuthor", "pun", "zzz", "   ")
            for kind in KIND_COMPATIBILITY for options in ({}, {"limit": 2}, {"min_score": 0.5}, {"min_score": -1})]
    check("every CandidateSet, LinkCandidate and RetrievalSignal satisfies its contract validator "
          "(negative scores included)",
          all(validate_candidate_set(s) for s in sets)
          and all(validate_link_candidate(c) for s in sets for c in s["candidates"])
          and all(validate_retrieval_signal(r) for s in sets for c in s["candidates"] for r in c["retrieval_evidence"])
          and any(r["score"] < 0 for s in sets for c in s["candidates"] for r in c["retrieval_evidence"]))
    check("the semantic index is read-only, holds no embedder, and is separate from the catalog",
          isinstance(INDEX, SemanticIndex) and _raises(lambda: INDEX.entries.__setitem__("x", ()))
          and _raises(lambda: INDEX.vectors.__setitem__("x", ())) and _raises(lambda: setattr(INDEX, "vectors", {}))
          and all(isinstance(v, tuple) for v in INDEX.vectors.values())
          and not any(callable(getattr(INDEX, f)) for f in INDEX.__dataclass_fields__)
          and not any(hasattr(OntologyCatalog, name) for name in ("semantic_index", "vectors", "entries")))


def adapter_checks():
    class Embeddings:
        """An inference-layer-like object (embed_documents / embed_query, no model id)."""

        def __init__(self, queries=None):
            self.documents, self.queries, self.query_table = [], [], queries or {}

        def embed_documents(self, texts):
            self.documents.append(texts)
            return [list(VECTORS.get(text, OTHER)) for text in texts]

        def embed_query(self, text):
            self.queries.append(text)
            return list(self.query_table.get(text, VECTORS.get(text, OTHER)))

    class DocumentsOnly:
        def embed_documents(self, texts):
            return [list(VECTORS.get(text, OTHER)) for text in texts]

    embeddings = Embeddings()
    backend = semantic_embedder(embeddings, embedding_model_id=MODEL)
    index = build_semantic_index(CATALOG, backend)
    found = retrieve_semantic_candidates(mention("writer"), index, backend)
    check("asymmetric adapter (duck-typed): documents through embed_documents, the mention through embed_query",
          len(embeddings.documents) == 1 and embeddings.queries == ["writer"]
          and backend.embedding_model_id == MODEL and found.candidate_set == run("writer").candidate_set)
    asymmetric = Embeddings(queries={"writer": VECTORS["Book"]})
    shifted = semantic_embedder(asymmetric, embedding_model_id=MODEL)
    check("asymmetric adapter: its query encoding is the one used (a query vector near 'Book' ranks ex:Book first)",
          retrieve_semantic_candidates(mention("writer"), build_semantic_index(CATALOG, shifted), shifted)
          .candidate_set["candidates"][0]["uri"] == EX + "Book")
    check("asymmetric adapter: an object without embed_query is refused, no silent symmetric fallback",
          isinstance(_raises(lambda: semantic_embedder(DocumentsOnly(), embedding_model_id=MODEL)), TypeError)
          and "SymmetricSemanticEmbedder" in str(_raises(lambda: semantic_embedder(DocumentsOnly(),
                                                                                    embedding_model_id=MODEL)))
          and isinstance(_raises(lambda: semantic_embedder(Embeddings(), embedding_model_id="")), ValueError))
    symmetric = SymmetricSemanticEmbedder(MODEL, DocumentsOnly().embed_documents)
    check("symmetric adapter (explicit): embed_query(x) == embed_documents([x])[0]",
          all(symmetric.embed_query(text) == symmetric.embed_documents([text])[0]
              for text in ("writer", "Person", "unknown text")))
    check("symmetric adapter: same scores, ranking, CandidateSet and evidence as the symmetric table embedder",
          _full(symmetric, build_semantic_index(CATALOG, symmetric)) == _full(FakeEmbedder(), INDEX))
    check("symmetric adapter: an embed_documents_fn giving other than one vector for a query is refused",
          isinstance(_raises(lambda: SymmetricSemanticEmbedder(MODEL, lambda texts: []).embed_query("x")),
                     InvalidEmbedding))


def _full(embedder, index):
    out = []
    for text in ("writer", "someone", "tome", "pun", "Anonymous"):
        for kind in KIND_COMPATIBILITY:
            counter = iter(range(1, 1000))
            found = retrieve_semantic_candidates(
                mention(text, kind), index, embedder, new_evidence_id=lambda: evidence_id("run-1", next(counter)),
                produced_by={"component": "semantic_retriever", "request_id": None})
            out.append((found.candidate_set, [(m.target, m.text, m.score) for m in found.matches],
                        dict(found.best_scores), found.evidence))
    return out


def isolation_checks():
    code = ("import sys, text2shacl.ontology.retrieval.candidates; print(sorted(m for m in sys.modules "
            "if m.split('.')[0] in ('langgraph', 'langchain_core', 'openai', 'torch', 'numpy', "
            "'sentence_transformers', 'faiss') or m.startswith(('text2shacl.workflows', 'text2shacl.inference.providers', 'text2shacl.inference.context', 'text2shacl.inference.models', 'text2shacl.inference.policy', 'text2shacl.inference.rate_limit', "
            "'text2shacl.workflows.full.workflow'))))")

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.path.join(REPO, "src"), "PYTHONDONTWRITEBYTECODE": "1"})
    check("imports no LangGraph, LangChain, LLM client, inference layer, model library or multi-agent module",
          done.returncode == 0 and done.stdout.strip() == "[]")

    text2shacl_root = os.path.join(REPO, "src", "text2shacl")
    users = []
    for root, _, files in os.walk(os.path.join(REPO, "src", "text2shacl")):
        for name in files:
            if name.endswith((".py", ".json")) and not semantic_core_file(os.path.join(root, name), text2shacl_root):
                with open(os.path.join(root, name), encoding="utf-8") as handle:
                    source = handle.read()
                if "retrieve_semantic_candidates" in source or "build_semantic_index" in source:
                    users.append(name)
    check(f"no module outside the semantic core uses semantic retrieval directly ({users or 'none'})", not users)


def unchanged_checks():
    exact = retrieve_exact_candidates(mention("Person"), build_exact_index(CATALOG))
    lexical = retrieve_lexical_candidates(mention("Person"), build_lexical_index(CATALOG), limit=3)
    check("exact retrieval unchanged: 'Person' -> ex:Human, ex:Person (URI order), method exact, score 1.0",
          [c["uri"] for c in exact.candidate_set["candidates"]] == [EX + "Human", EX + "Person"]
          and all(r["method"] == "exact" and r["score"] == 1.0 for c in exact.candidate_set["candidates"]
                  for r in c["retrieval_evidence"]))
    check("lexical retrieval unchanged: definitions still excluded, scores in [0, 1], method lexical",
          all(m.target.source != "definition" for m in lexical.matches)
          and all(0 < s <= 1 for s in lexical.best_scores.values())
          and lexical.candidate_set["methods_run"][0]["method"] == "lexical")


def _raises(function):
    try:
        function()
    except Exception as exc:  # the caller checks which
        return exc
    return None


if __name__ == "__main__":
    sys.exit(main())
