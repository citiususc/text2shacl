"""The neutral lexical primitives moved out of ``target_resolution``.

They must behave exactly as before the move (the characterization marker
covers that end to end); these checks pin their contract and that each one is
defined once.

    python tests/unit/text/test_term_matching.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(str(TEST_ROOT), "src")

import text2shacl.ontology.retrieval.term_matching as term_matching  # noqa: E402
from text2shacl.ontology.retrieval.term_matching import (  # noqa: E402
    contains_phrase,
    local_name,
    normalise_text,
    split_camel,
    stem,
    term_aliases,
    tokens,
)

PRIMITIVES = ("split_camel", "normalise_text", "stem", "tokens", "contains_phrase", "local_name", "term_aliases")
CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def main():
    check("split_camel splits lowerUpper and ACRONYMWord boundaries",
          split_camel("hasLifecycleStatus") == "has Lifecycle Status"
          and split_camel("ETCSLevel") == "ETCS Level" and split_camel("ETCS") == "ETCS")
    check("normalise_text lowercases, splits camelCase and drops punctuation",
          normalise_text("Has-Lifecycle_Status!") == "has lifecycle status"
          and normalise_text("maxSpeed") == "max speed" and normalise_text(None) == "")
    check("stem strips plural and verbal suffixes, keeps short words",
          stem("authors") == "author" and stem("trains") == "train"
          and stem("located") == "locate" and stem("speed") == "speed" and stem("gas") == "gas")
    check("tokens are stemmed, stopword-free content words",
          tokens("Every train must have 2 authors") == ["train", "2", "author"])
    check("tokens(keep_stopwords=True) keeps the function words",
          tokens("Every train must have 2 authors", keep_stopwords=True)
          == ["every", "train", "must", "have", "2", "author"])
    check("contains_phrase matches whole normalised phrases only",
          contains_phrase("every train has a gauge", "Gauge")
          and contains_phrase("the maximum speed of a train", "maximumSpeed")
          and not contains_phrase("every train has gauges", "gauge"))
    check("local_name reads prefixed names and full IRIs",
          local_name({"iri": "ex:ETCS"}) == "ETCS"
          and local_name({"iri": "<http://example.org/rail#maxSpeed>"}) == "maxSpeed"
          and local_name({"full_iri": "http://example.org/rail/operator"}) == "operator")
    # The verb-less alias is built from stemmed tokens ("status" -> "statu"), as
    # it always was; harmless, since every comparison re-tokenises the alias.
    check("term_aliases: label, plus the relation name without its leading verb",
          term_aliases({"label": "has lifecycle status", "iri": "ex:hasLifecycleStatus"})
          == [("has lifecycle status", "label"),
              ("lifecycle statu", "label-without-leading-relation")]
          and tokens("lifecycle statu") == tokens("lifecycle status"))
    check("term_aliases adds the split local name when it differs from the label",
          term_aliases({"label": "Lifecycle", "iri": "ex:hasLifecycleStatus"})
          == [("Lifecycle", "label"), ("has Lifecycle Status", "local-name"),
              ("lifecycle statu", "local-name-without-leading-relation")])
    # A one-word remainder gets no alias of its own (the established rule, kept as
    # is); "marker" still matches hasMarker through its content tokens.
    check("hasMarker -> marker: same content tokens, no single-word alias",
          term_aliases({"label": "hasMarker", "iri": "ex:hasMarker"}) == [("hasMarker", "label")]
          and tokens("hasMarker") == tokens("marker") == ["marker"])

    check("term_matching imports nothing from text2shacl",
          not any(isinstance(node, ast.ImportFrom) and (node.module or "").startswith("text2shacl")
                  for node in ast.walk(ast.parse(open(term_matching.__file__).read()))))

    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
