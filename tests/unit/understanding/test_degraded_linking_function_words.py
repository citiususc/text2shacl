"""L4: the degraded (no-model, exact-label) recovery must not link function words to codes.

Found in the campaign (dcat-13): the language authority individuals carry no label in the catalog, so the
recovery falls back to their IRI local names ("THE", "FOR", "ONE", "AND",...) and matched them ignoring case: the
words "the" and "for" of a constraint were linked to the languages THE and FOR. Offline census over the 2,841 label
matches of the campaign constraints: 145 such matches (all dcat authority codes against English words), 0 others.

Contract: a label written wholly in capitals (a code or an acronym: at least two letters, no lower-case letter) matches
only as written; every other label still matches ignoring case. Nothing else changes (DL-FIX skip, first-match order,
one link per phrase). Deterministic; no model call.
"""
import sys


from rdflib import Graph

from text2shacl.understanding.linking.decision import degraded_linking_result
from text2shacl.understanding.linking.result import validate_constraint_linking_result

CHECKS = []


def check(name, value):
    CHECKS.append(bool(value))
    print(("ok   " if value else "FAIL ") + name)


LANG = "http://publications.europa.eu/resource/authority/language/"
ONTOLOGY = f"""
@prefix ex: <http://example.org/ns#> .
@prefix lang: <{LANG}> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:Dataset a owl:Class ; rdfs:label "Dataset" .
ex:Language a owl:Class ; rdfs:label "language" .
ex:language a owl:ObjectProperty ; rdfs:label "language" ; rdfs:range ex:Language .
ex:landingPage a owl:ObjectProperty ; rdfs:label "landing page" .
ex:Resource a owl:Class ; rdfs:label "URL" .
ex:Carbon a owl:Class ; rdfs:label "C" .
lang:THE a skos:Concept, ex:Language .
lang:FOR a skos:Concept, ex:Language .
lang:ENG a skos:Concept, ex:Language .
"""


def links(text, graph):
    result = degraded_linking_result({"constraint_id": "C1", "text": text}, graph=graph)
    validate_constraint_linking_result(result, scope_text=text)
    return {(m["text"], link.get("uri")) for m, link in zip(result["mentions"], result["links"])}


def main():
    graph = Graph().parse(data=ONTOLOGY, format="turtle")
    text = "The language of the Dataset must be given for the landing page."
    got = links(text, graph)
    uris = {uri for _, uri in got}
    check("L4-1 the function words 'The'/'the' are not linked to the code THE", LANG + "THE" not in uris)
    check("L4-2 the function word 'for' is not linked to the code FOR", LANG + "FOR" not in uris)
    check("L4-3 labelled terms still match ignoring case (Dataset, language, landing page)",
          {"http://example.org/ns#Dataset", "http://example.org/ns#landingPage"} <= uris
          and any(uri.startswith("http://example.org/ns#") and phrase == "language" for phrase, uri in got))
    check("L4-4 a code written as it is written in capitals still matches (ENG)",
          (("ENG", LANG + "ENG") in links("The language must be ENG.", graph)))
    check("L4-5 an all-capital declared label matches its own spelling (URL)",
          ("URL", "http://example.org/ns#Resource") in links("The landing page must be a URL.", graph))
    check("L4-6 an all-capital label does not match another spelling (url, Url)",
          "http://example.org/ns#Resource" not in {u for _, u in links("Each url or Url must be a string.", graph)})
    check("L4-7 a lower-case word that only differs in case from a mixed-case label still matches (dataset)",
          ("dataset", "http://example.org/ns#Dataset") in links("Every dataset must have a title.", graph))
    check("L4-8 a one-letter capital label is not a code: it keeps the case-insensitive match (C, c)",
          ("c", "http://example.org/ns#Carbon") in links("Each value c must be positive.", graph))
    check("L4-9 a code matches only as a whole word, never inside a longer capital word (URL in URLENCODED)",
          "http://example.org/ns#Resource" not in {u for _, u in links("The value must be URLENCODED.", graph)})
    print(f"{len(CHECKS)} checks, " + ("all passed" if all(CHECKS) else "FAILED"))
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
