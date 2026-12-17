"""SupplementaryValue term resolution: IRI | LITERAL | AMBIGUOUS in, always IRI or LITERAL out.

The contract (``text2shacl.workflows.base``) and the ontology-grounded
system's total resolution policy (``understanding/supplementary_values``):
explicit kind > datatype > ontology > language > quotes > lexical fallback.
Pure functions, no model, no network.

    python tests/unit/understanding/test_supplementary_value_resolution.py
"""

import ast
import itertools
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from rdflib import Graph  # noqa: E402

from text2shacl.workflows import SupplementaryValue  # noqa: E402
from text2shacl.workflows.base import RDF_TERM_KINDS  # noqa: E402
from text2shacl.understanding.grounding import supplementary_values as module# noqa: E402
from text2shacl.understanding.grounding.supplementary_values import (  # noqa: E402
    TERM_RESOLUTIONS,
    SelectionError,
    combined_evidence,
    is_absolute_iri,
    ontology_term_evidence,
    placeholder_steps,
    quoted_in,
    read_selection,
    resolve_term_kind,
)

CHECKS = []
EX = "http://example.org/lib#"
XSD = "http://www.w3.org/2001/XMLSchema#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def context(*entities, ranges=()):
    """A minimal OntologyContext: (iri, kind) entities and (property, range) RANGE facts."""
    return {"entities": [{"iri": iri, "kind": kind} for iri, kind in entities],
            "facts": [{"fact_id": f"C1.F{n}", "kind": "RANGE", "subject": prop, "object": rng}
                      for n, (prop, rng) in enumerate(ranges, 1)]}


def step(prop, inverse=False):
    return [{"property_iri": prop, "inverse": inverse}]


def ambiguous(value, datatype=None):
    return SupplementaryValue(value, "AMBIGUOUS", datatype)


def main():
    # -- the contract ----------------------------------------------------------------------------------------
    check("the contract's kinds are exactly IRI, LITERAL, AMBIGUOUS; AMBIGUOUS is the default; UNKNOWN is gone",
          RDF_TERM_KINDS == ("IRI", "LITERAL", "AMBIGUOUS") and SupplementaryValue("x").rdf_term_kind == "AMBIGUOUS")
    refused = []
    for label, build in (("UNKNOWN", lambda: SupplementaryValue("x", "UNKNOWN")),
                         ("an IRI with a datatype", lambda: SupplementaryValue("http://x.org/a", "IRI", "STRING"))):
        try:
            build()
        except ValueError:
            refused.append(label)
    check(f"refused by the contract: {refused}; an AMBIGUOUS value may carry a datatype",
          len(refused) == 2 and ambiguous("2026-10-14", "DATE").datatype == "DATE")

    # -- 1..3: explicit kind and datatype --------------------------------------------------------------------------
    check("1. rdf_term_kind=IRI, value 'active' -> IRI (EXPLICIT): never reinterpreted by its look",
          resolve_term_kind(SupplementaryValue("active", "IRI"), ontology="LITERAL", language="LITERAL", quoted=True)
          == ("IRI", "EXPLICIT"))
    check("2. rdf_term_kind=LITERAL, value https://example.org/A -> LITERAL (EXPLICIT)",
          resolve_term_kind(SupplementaryValue("https://example.org/A", "LITERAL"), ontology="IRI", language="IRI")
          == ("LITERAL", "EXPLICIT"))
    check("3. AMBIGUOUS with datatype STRING -> LITERAL (DATATYPE), over any ontology or wording",
          resolve_term_kind(ambiguous("https://example.org/A", "STRING"), ontology="IRI", language="IRI")
          == ("LITERAL", "DATATYPE"))

    # -- 4..8: the ontology -----------------------------------------------------------------------------------------
    prop, cls = EX + "p", EX + "Thing"
    object_property = context((prop, "ObjectProperty"))
    datatype_property = context((prop, "DatatypeProperty"))
    check("4. AMBIGUOUS on an owl:ObjectProperty -> IRI (ONTOLOGY)",
          ontology_term_evidence(object_property, step(prop)) == ("IRI", None)
          and resolve_term_kind(ambiguous("https://example.org/A"), ontology="IRI") == ("IRI", "ONTOLOGY"))
    check("5. AMBIGUOUS on an owl:DatatypeProperty -> LITERAL (ONTOLOGY)",
          ontology_term_evidence(datatype_property, step(prop)) == ("LITERAL", None)
          and resolve_term_kind(ambiguous("https://example.org/A"), ontology="LITERAL") == ("LITERAL", "ONTOLOGY"))
    literal_ranges = {XSD + "string": "STRING", XSD + "integer": "INTEGER", XSD + "decimal": "DECIMAL",
                      XSD + "boolean": "BOOLEAN", XSD + "date": "DATE", XSD + "dateTime": "DATETIME",
                      RDFS + "Literal": None, RDF + "langString": None, XSD + "anyURI": None}
    found = {r: ontology_term_evidence(context((prop, "Property"), ranges=[(prop, r)]), step(prop))
             for r in literal_ranges}
    check(f"6. AMBIGUOUS with rdfs:range xsd:string (and every literal range: {len(found)}) -> LITERAL, with the "
          f"range's datatype when Text2SHACL names it",
          all(found[r] == ("LITERAL", d) for r, d in literal_ranges.items()))
    check("7. AMBIGUOUS with a class range (a declared class) -> IRI (ONTOLOGY)",
          ontology_term_evidence(context((prop, "Property"), (cls, "Class"), ranges=[(prop, cls)]), step(prop))
          == ("IRI", None))
    contradictory = context((prop, "ObjectProperty"), ranges=[(prop, XSD + "string")])
    evidence = ontology_term_evidence(contradictory, step(prop))
    check("8. contradictory ontology evidence (an ObjectProperty with an xsd:string range) decides nothing: no "
          "failure, the precedence goes on (here to the lexical fallback)",
          evidence == (None, None)
          and resolve_term_kind(ambiguous("active"), ontology=evidence[0]) == ("LITERAL", "LEXICAL_FALLBACK"))
    check("... insufficient evidence too: an untyped property without range, an rdfs:Resource range, nothing known",
          ontology_term_evidence(context((prop, "Property")), step(prop)) == (None, None)
          and ontology_term_evidence(context((prop, "Property"), ranges=[(prop, RDFS + "Resource")]), step(prop))
          == (None, None) and ontology_term_evidence(context(), step(prop)) == (None, None)
          and ontology_term_evidence(context(), []) == (None, None))
    check("... an inverse last step walks back to subjects, which are never literals -> IRI",
          ontology_term_evidence(context((prop, "DatatypeProperty")), step(prop, inverse=True)) == ("IRI", None))
    check("... an ontology IRI verdict cannot make an IRI of a value that is none: it decides nothing for 'A-17'",
          resolve_term_kind(ambiguous("A-17"), ontology="IRI") == ("LITERAL", "LEXICAL_FALLBACK"))
    check("... several places agreeing decide, disagreeing do not",
          combined_evidence([("IRI", None), ("IRI", None), (None, None)]) == ("IRI", None)
          and combined_evidence([("IRI", None), ("LITERAL", None)]) == (None, None)
          and combined_evidence([("LITERAL", "DATE"), ("LITERAL", None)]) == ("LITERAL", "DATE"))

    # -- 9..11: the wording and quotes -------------------------------------------------------------------------------
    check("9. clear linguistic IRI evidence -> IRI (LANGUAGE)",
          resolve_term_kind(ambiguous("urn:example:A"), language="IRI") == ("IRI", "LANGUAGE"))
    check("10. clear linguistic literal evidence -> LITERAL (LANGUAGE), even for an absolute IRI",
          resolve_term_kind(ambiguous("https://example.org/A"), language="LITERAL") == ("LITERAL", "LANGUAGE"))
    texts = ('The status must be "https://example.org/A".', "Its code must be “ABC-123”.")
    check("11. a value written between quotes -> LITERAL (QUOTED_LITERAL), unless a higher level decided",
          quoted_in(texts, "https://example.org/A") and quoted_in(texts, "ABC-123") and not quoted_in(texts, "ABC")
          and resolve_term_kind(ambiguous("https://example.org/A"), quoted=True) == ("LITERAL", "QUOTED_LITERAL")
          and resolve_term_kind(ambiguous("https://example.org/A"), ontology="IRI", quoted=True)
          == ("IRI", "ONTOLOGY")
          and resolve_term_kind(ambiguous("https://example.org/A"), language="IRI", quoted=True)
          == ("IRI", "LANGUAGE"))

    # -- 12..16: the lexical fallback --------------------------------------------------------------------------------
    lexical = {"https://example.org/A": "IRI", "http://example.org/A": "IRI", "urn:example:A": "IRI",
               "mailto:someone@example.org": "LITERAL", "active": "LITERAL", "ABC-123": "LITERAL",
               "2026-01-01": "LITERAL", "2026-10-14": "LITERAL", "example.org/A": "LITERAL",
               "arbitrary text": "LITERAL", "http:no-authority": "LITERAL", "http://": "LITERAL",
               "https://exa mple.org/A": "LITERAL", "http://example.org/%zz": "LITERAL", "12:30": "LITERAL",
               "urn:": "LITERAL", "<http://example.org/A>": "LITERAL"}
    decided = {value: resolve_term_kind(ambiguous(value)) for value in lexical}
    check("12-16. no other evidence: the conservative lexical fallback — https://, http:// and urn: IRIs are IRIs; "
          "mailto:, active, ABC-123, dates, example.org/A, text, malformed IRIs are literals",
          all(decided[v] == (kind, "LEXICAL_FALLBACK") for v, kind in lexical.items()))
    check("... is_absolute_iri is a structural check, not ':' in value nor startswith('http')",
          is_absolute_iri("urn:example:A") and not is_absolute_iri("example.org/A")
          and not is_absolute_iri("http:no-authority") and not is_absolute_iri("12:30")
          and not is_absolute_iri("a b:c") and is_absolute_iri("https://user@host.example:8080/p?q#f"))

    # -- the conservative fallback: strong IRI evidence only ---------------------------------------------------------
    def decide(value, kind="AMBIGUOUS", **evidence):
        decision = module.resolve_term(SupplementaryValue(value, kind), **evidence)
        return decision.kind, decision.resolved_by, decision.iri, decision.evidence

    # Parsed as Text2SHACL parses an ontology (parse_ontology_graph): only the document's own prefixes are bound.
    graph = Graph(bind_namespaces="none").parse(data="@prefix ex: <https://example.org/> . ex:x ex:p <did:example:123> .",
                                                format="turtle")
    known, prefixes = module.lexical_scope(graph)
    conservative = {
        "1. https://example.org/A": (decide("https://example.org/A"),
                                     ("IRI", "LEXICAL_FALLBACK", "https://example.org/A", "SAFE_SCHEME")),
        "2. http://example.org/A": (decide("http://example.org/A"),
                                    ("IRI", "LEXICAL_FALLBACK", "http://example.org/A", "SAFE_SCHEME")),
        "3. urn:isbn:123": (decide("urn:isbn:123"), ("IRI", "LEXICAL_FALLBACK", "urn:isbn:123", "SAFE_SCHEME")),
        "4. ABC:123": (decide("ABC:123"), ("LITERAL", "LEXICAL_FALLBACK", None, "DEFAULT_LITERAL")),
        "5. T12:30": (decide("T12:30"), ("LITERAL", "LEXICAL_FALLBACK", None, "DEFAULT_LITERAL")),
        "6. ex:Book, ex undeclared": (decide("ex:Book"), ("LITERAL", "LEXICAL_FALLBACK", None, "DEFAULT_LITERAL")),
        "7. ex:Book, ex declared": (decide("ex:Book", known_iri=known, prefixes=prefixes),
                                    ("IRI", "LEXICAL_FALLBACK", "https://example.org/Book", "DECLARED_PREFIX")),
        "8. did:example:123, no context": (decide("did:example:123"),
                                           ("LITERAL", "LEXICAL_FALLBACK", None, "DEFAULT_LITERAL")),
        "9. did:example:123, a URIRef of the verified graph": (
            decide("did:example:123", known_iri=known, prefixes=prefixes),
            ("IRI", "LEXICAL_FALLBACK", "did:example:123", "URIREF_IN_CONTEXT")),
        "10. explicit IRI did:example:123": (decide("did:example:123", "IRI"),
                                             ("IRI", "EXPLICIT", "did:example:123", None)),
        "11. explicit IRI ABC:123 (syntactically an IRI)": (decide("ABC:123", "IRI"),
                                                            ("IRI", "EXPLICIT", "ABC:123", None)),
        "12. ABC:123 on an owl:ObjectProperty": (decide("ABC:123", ontology="IRI"),
                                                 ("IRI", "ONTOLOGY", "ABC:123", None)),
        "13. https://example.org/A quoted": (decide("https://example.org/A", quoted=True),
                                             ("LITERAL", "QUOTED_LITERAL", None, None)),
    }
    wrong = [label for label, (got, expected) in conservative.items() if got != expected]
    check(f"6.1-13. the conservative fallback reads an IRI only on strong evidence (a safe scheme, a URIRef of the "
          f"verified graph, a declared prefix, expanded), else a literal; explicit kinds and higher levels decide "
          f"first ({len(conservative)} cases, wrong: {wrong})", not wrong)
    check("is_absolute_iri stays syntactic (any scheme): ABC:123, T12:30, did:example:123, ex:Book pass it, though "
          "the AMBIGUOUS fallback reads none of them as an IRI on that ground alone",
          all(is_absolute_iri(v) for v in ("ABC:123", "T12:30", "did:example:123", "ex:Book"))
          and all(decide(v)[0] == "LITERAL" for v in ("ABC:123", "T12:30", "did:example:123", "ex:Book")))
    check("a declared prefix used by a higher level: ex:Book on an object property is the expanded IRI",
          decide("ex:Book", ontology="IRI", prefixes=prefixes)[2] == "https://example.org/Book")
    term, use = read_selection({"supplementary_value": "SV1"}, {"SV1": ambiguous("ex:Book")}, "x",
                               known_iri=known, prefixes=prefixes)
    check("read_selection keeps the lexical value for audit and records the IRI and the evidence",
          term == {"iri": "https://example.org/Book"}
          and use == {"value": "ex:Book", "interpreted_as": "IRI", "resolved_by": "LEXICAL_FALLBACK",
                      "iri": "https://example.org/Book", "lexical_evidence": "DECLARED_PREFIX"})
    check("lexical_scope: the graph's declared prefixes and the request's generation.prefixes; nothing invented",
          module.lexical_scope(None, "@prefix q: <https://q.example/> .") [1] == {"q": "https://q.example/"}
          and module.lexical_scope(None)[0] is None and prefixes == {"ex": "https://example.org/"})

    # -- 17, 18: totality and determinism -----------------------------------------------------------------------------
    values = list(lexical) + ["", "x", "SV1", "true", "42", "ex:Book", "file:///tmp/a", "été", "a:b"]
    outcomes = set()
    for value, datatype, ontology, language, quoted in itertools.product(
            [v for v in values if v.strip()], (None, "STRING", "DATE"), (None, "IRI", "LITERAL"),
            (None, "IRI", "LITERAL"), (False, True)):
        decision = module.resolve_term(ambiguous(value, datatype), ontology=ontology, language=language,
                                       quoted=quoted, known_iri=known, prefixes=prefixes)
        kind, how = decision.kind, decision.resolved_by
        outcomes.add((kind, how))
        if kind not in ("IRI", "LITERAL") or how not in TERM_RESOLUTIONS or (kind == "IRI"
                                                                           and not is_absolute_iri(decision.iri)):
            break
    else:
        outcomes.add("total")
    check(f"17. every AMBIGUOUS value under every combination of evidence resolves to exactly IRI or LITERAL, an "
          f"IRI only when writable as one ({len(outcomes) - 1} distinct outcomes)", "total" in outcomes)
    first = [resolve_term_kind(ambiguous(v), language="IRI") for v in values if v.strip()]
    check("18. the resolution and its provenance are deterministic and follow the precedence",
          first == [resolve_term_kind(ambiguous(v), language="IRI") for v in values if v.strip()]
          and TERM_RESOLUTIONS == ("EXPLICIT", "DATATYPE", "ONTOLOGY", "LANGUAGE", "QUOTED_LITERAL",
                                   "LEXICAL_FALLBACK"))

    # -- read_selection: a selection to the exact term -----------------------------------------------------------------
    supplied = {"SV1": ambiguous("42"), "SV2": SupplementaryValue("not an iri", "IRI"),
                "SV3": SupplementaryValue("abc", "LITERAL", "INTEGER"), "SV4": ambiguous("https://example.org/A")}
    term, use = read_selection({"supplementary_value": "SV1"}, supplied, "x",
                               ontology=ontology_term_evidence(context((prop, "Property"),
                                                                       ranges=[(prop, XSD + "integer")]), step(prop)))
    check("read_selection: an AMBIGUOUS 42 on an xsd:integer range -> the literal 42 INTEGER, provenance ONTOLOGY",
          term == {"lexical_form": "42", "datatype": "INTEGER"}
          and use == {"value": "42", "interpreted_as": "LITERAL", "resolved_by": "ONTOLOGY"})
    term, use = read_selection({"supplementary_value": "SV4", "language_evidence": "NONE", "datatype": "DATE"},
                               supplied, "x")
    check("read_selection: the model's datatype only types a literal; an absolute IRI with no evidence is an IRI",
          term == {"iri": "https://example.org/A"} and use["resolved_by"] == "LEXICAL_FALLBACK")
    term, _ = read_selection({"supplementary_value": "SV1", "language_evidence": "LITERAL", "datatype": "DATE"},
                             supplied, "x")
    check("read_selection: a datatype hint the form is invalid for is skipped (42 is no DATE): STRING",
          term == {"lexical_form": "42", "datatype": "STRING"})
    errors = []
    for selection in ({"supplementary_value": "SV2"}, {"supplementary_value": "SV3"},
                      {"supplementary_value": "SV1", "interpret_as": "IRI"},
                      {"supplementary_value": "SV1", "language_evidence": "MAYBE"}, {"supplementary_value": "SV9"}):
        try:
            read_selection(selection, supplied, "x")
        except SelectionError as exc:
            errors.append(exc.type)
    check(f"read_selection fails only on the caller's malformed declarations or a malformed selection ({errors})",
          errors == ["invalid_supplementary_value", "invalid_supplementary_value", "invalid_schema", "invalid_schema",
                     "invalid_supplementary_value"])

    # -- placeholders in a direct synthesis query -------------------------------------------------------------------------
    query = (f"SELECT DISTINCT $this WHERE {{ $this <{EX}a> <SV1> . $this ^<{EX}b> <SV2> . <SV3> <{EX}c> ?x . "
             f"$this <{EX}d> ?v . FILTER(?v = <SV4>) $this <{EX}e> ?w . FILTER(?w IN (<SV5>, 1)) "
             f"VALUES ?u {{ <SV6> }} ?u <{EX}f> ?y . $this <{EX}g> ?z . FILTER(STR(?z) = <SV7>) }}")
    steps = {ref: placeholder_steps(query, ref) for ref in ("SV1", "SV2", "SV3", "SV4", "SV5", "SV6", "SV7")}
    check("the properties a placeholder's value is compared with, read from the query (evidence only)",
          steps == {"SV1": [{"property_iri": EX + "a", "inverse": False}],
                    "SV2": [{"property_iri": EX + "b", "inverse": True}],
                    "SV3": [{"property_iri": EX + "c", "inverse": True}],
                    "SV4": [{"property_iri": EX + "d", "inverse": False}],
                    "SV5": [{"property_iri": EX + "e", "inverse": False}],
                    "SV6": [{"property_iri": EX + "f", "inverse": True}], "SV7": []})

    tree = ast.parse(open(module.__file__).read())
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module} | {
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    check("the resolution makes no network call: no urllib, requests, socket, http or httpx import",
          not imported & {"urllib", "urllib.request", "requests", "socket", "http", "http.client", "httpx"})

    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
