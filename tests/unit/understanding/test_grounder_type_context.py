"""Grounder Contextual type evidence — a type word heading a linked property mention.

    python tests/unit/understanding/test_grounder_type_context.py

set aside a linked PROPERTY mention whose head (last word) is a cue word as the property's NAME ("exactly one
title" over dct:title states no STRING). sp24 showed the rule also hid explicit TYPE words that are not the property's
name: "identifier URL" linked to hasReceivedQuantity / providesEvidence / refersToNotice (object properties) stated no
IRI, so a first reply with sh:IRI was refused as unstated_semantics (4 operational failures: retries exhausted) and the
IRI was omitted (epo-32 C2/C5, epo-39 C2). Contract C4: the head NAMES the property only when it is part of the property's own name (IRI local
name or an ontology label in the evidence); an explicit type word (``_TYPE_MODIFIER``) heading the mention otherwise
states its values' type — for both readings (verification ``value_type_stated``, detection ``family_words``). A cue word
that is no type word ("title", "flag", "link", "identifier") is unchanged, and an IRI word never types a datatype
property's values. Model-free (scripted replies).
"""
from tests.support.paths import ROOT as TEST_ROOT

import json
import os
import sys
import traceback
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

import tests.unit.understanding.test_grounder_contract as c12  # noqa: E402
from tests.support.target_selection import term  # noqa: E402

import text2shacl.understanding.grounding.grounder as G  # noqa: E402

EX = c12.EX
DATATYPE, OBJECT, RDFP, CLASS = ["datatype_property"], ["object_property"], ["rdf_property"], ["class"]
CHECKS, FAILED = [], []
QUIET = [False]


def check(name, condition):
    where = None
    if callable(condition):
        try:
            condition = condition()
        except Exception as exc:  # noqa: BLE001
            frame = traceback.extract_tb(exc.__traceback__)[-1]
            where = f"{type(exc).__name__}: {exc} @ {os.path.relpath(frame.filename, REPO)}:{frame.lineno}"
            condition = False
    CHECKS.append(bool(condition))
    if not condition:
        FAILED.append((name, where))
    if not QUIET[0]:
        print(f"{'ok  ' if condition else 'FAIL'} {name}" + (f"\n     {where}" if where else ""))


class Seq:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def invoke(self, messages):
        self.calls.append(messages)
        if not self.replies:
            raise RuntimeError("script exhausted")
        return json.dumps(self.replies.pop(0))


def grounded(expression):
    return {"status": "GROUNDED", "expression": expression}


def P(a):
    return [{"property": a, "inverse": False}]


def AND(*operands):
    return {"kind": "LOGICAL", "operator": "AND", "operands": list(operands)}


def card(path, low=None, high=None):
    return {"kind": "CARDINALITY", "path": path, **({"min_count": low} if low is not None else {}),
            **({"max_count": high} if high is not None else {})}


def vt(path, **kw):
    return {"kind": "VALUE_TYPE", "path": path, **kw}


def setup(text, *terms):
    value = c12.gi(text, *terms, focus=("CLASS", EX + "Record"))
    return value, c12.refs(value)


def evidence(*entities):
    return G.grounding_evidence({"entities": [{"iri": iri, "qname": None, "kind": kind,
                                                "labels": [{"value": label} for label in labels],
                                                "comments": [], "definitions": []}
                                               for iri, kind, labels in entities], "facts": []})


def run(value, *replies, ev=None):
    model = Seq(*replies)
    return G.ground_constraint(value, model=model, evidence=ev), model


def status(execution):
    return (execution.outcome or {}).get("status") or (execution.error or {}).get("type")


def refused(value, expression, ev=None):
    """A first reply carrying ``expression``, retried once with the same: the reader's verdict."""
    return status(run(value, grounded(expression), grounded(expression), ev=ev)[0]) == "unstated_semantics"


def asked(value, expression, ev=None):
    r = G._Reader(value, ev or G.grounding_evidence(), (), None, True, G.default_constraint_registry())
    return [(m["family"], m["phrase"]) for m in r.missing_obligations(r.meaning(r.expression(expression, "e")))]


# --- fixtures (sp24 phrasings) ---------------------------------------------------------------------------------------

URL_TEXT = ("The record may optionally include up to one identifier URL for a received quantity, linking to a "
            "Quantity class.")  # epo-32 C2


def url_case(types=OBJECT, uri=EX + "hasReceivedQuantity"):
    value, refs = setup(URL_TEXT, term("identifier URL", "PROPERTY", uri, types),
                        term("Quantity class", "CLASS", EX + "Quantity", CLASS))
    return value, refs[uri], refs[EX + "Quantity"]


def group_regression():
    def r1():
        value, a, q = url_case()
        return not refused(value, AND(card(P(a), high=1), vt(P(a), **{"class": q}), vt(P(a), node_kind="IRI")))
    check("R1 epo-32 C2: 'identifier URL' over the object property hasReceivedQuantity states IRI (first reply with "
          "sh:IRI accepted; was unstated_semantics)", r1)

    def r2():
        value, a, q = url_case()
        return asked(value, AND(card(P(a), high=1), vt(P(a), **{"class": q}))) == [("IRI_NODE", "identifier URL")]
    check("R2 epo-39 C2: a meaning without the IRI is asked IRI_NODE, quoting 'identifier URL' (detection and "
          "verification read the head alike)", r2)

    def r3():
        value, refs = setup("Each salt may have at most one identifier URL for its parent class.",
                            term("identifier URL", "PROPERTY", "https://w3id.org/chemrof/subclass_of", RDFP))
        a = refs["https://w3id.org/chemrof/subclass_of"]
        return not refused(value, AND(card(P(a), high=1), vt(P(a), node_kind="IRI")))
    check("R3 an untyped rdf:Property counts as able to hold IRIs: 'identifier URL' over subclass_of states IRI", r3)

    def r4():
        text = "The offer must include a specific identifier URL that directly links to a single Evidence entity."
        value, refs = setup(text, term("specific identifier URL", "PROPERTY", EX + "providesEvidence", OBJECT),
                            term("Evidence entity", "CLASS", EX + "Evidence", CLASS))
        a, e = refs[EX + "providesEvidence"], refs[EX + "Evidence"]
        return not refused(value, AND(card(P(a), 1, 1), vt(P(a), **{"class": e}), vt(P(a), node_kind="IRI"))) \
            and asked(value, AND(card(P(a), 1, 1), vt(P(a), **{"class": e}))) == [("IRI_NODE",
                                                                                   "specific identifier URL")]
    check("R4 epo-12 C2 / epo-39 C2: 'specific identifier URL' likewise (accepted, and asked when omitted)", r4)


def group_preservation():
    def n1():
        value, refs = setup("Each salt may have at most one InChI string.",
                            term("InChI string", "PROPERTY", "https://w3id.org/chemrof/inchi_string", RDFP))
        a = refs["https://w3id.org/chemrof/inchi_string"]
        return refused(value, AND(card(P(a), high=1), vt(P(a), datatype="STRING"))) \
            and asked(value, card(P(a), high=1)) == []
    check("N1 'InChI string' over inchi_string: the head is the property's name — STRING still refused, nothing asked",
          n1)

    def n2():
        value, refs = setup("Each record must have exactly one reference URI.",
                            term("reference URI", "PROPERTY", EX + "hasReferenceURI", DATATYPE))
        a = refs[EX + "hasReferenceURI"]
        return refused(value, AND(card(P(a), 1, 1), vt(P(a), node_kind="IRI")))
    check("N2 'reference URI' over hasReferenceURI (epo-23): a name — IRI still refused", n2)

    def n2b():
        value, refs = setup("Each record must have exactly one reference URI.",
                            term("reference URI", "PROPERTY", EX + "hasReferenceURI", OBJECT))
        a = refs[EX + "hasReferenceURI"]
        return refused(value, AND(card(P(a), 1, 1), vt(P(a), node_kind="IRI")))
    check("N2b over an OBJECT property too, an IRI word that is part of the property's name stays a name", n2b)

    def n3():
        value, a, q = url_case(DATATYPE, EX + "receivedQuantityText")
        return refused(value, AND(card(P(a), high=1), vt(P(a), node_kind="IRI")))
    check("N3 an IRI word never types a DATATYPE property's values: 'identifier URL' over a datatype property states no "
          "IRI", n3)

    def n4():
        uri = EX + "page"
        value, refs = setup("Each record may have at most one landing URL.", term("landing URL", "PROPERTY", uri,
                                                                                  OBJECT))
        a = refs[uri]
        expression = AND(card(P(a), high=1), vt(P(a), node_kind="IRI"))
        return refused(value, expression, ev=evidence((uri, "ObjectProperty", ["landing page URL"]))) \
            and not refused(value, expression)
    check("N4 an ontology LABEL is part of the name ('landing URL' over ex:page labelled 'landing page URL': IRI "
          "refused); without that label the IRI word states IRI", n4)

    def n4b():
        value, refs = setup("At most one atom connections sublayer string may be present.",
                            term("atom connections sublayer string", "PROPERTY",
                                 "https://w3id.org/chemrof/inchi_atom_connections_sublayer", RDFP))
        a = refs["https://w3id.org/chemrof/inchi_atom_connections_sublayer"]
        dated, drefs = setup("Every record must have one publication date.",
                             term("publication date", "PROPERTY", EX + "title", DATATYPE))
        return refused(value, AND(card(P(a), high=1), vt(P(a), datatype="STRING"))) \
            and refused(dated, AND(card(P(drefs[EX + "title"]), 1, 1), vt(P(drefs[EX + "title"]), datatype="DATE")))
    check("N4b a DATATYPE word heading a mention stays the property's name whatever the property is called ("
          "'publication date' over ex:title states no DATE; 'sublayer string' no STRING)", n4b)

    def n5():
        value, refs = setup("Each record must specify exactly one title.", term("title", "PROPERTY", EX + "headline",
                                                                                 DATATYPE))
        a = refs[EX + "headline"]
        return refused(value, AND(card(P(a), 1, 1), vt(P(a), datatype="STRING")))
    check("N5 a cue word that is no TYPE word stays a name even when not the property's name ('title' over headline: "
          "STRING refused, C2)", n5)

    def n6():
        value, refs = setup("The record must provide exactly one direct link to a Lot.",
                            term("direct link", "PROPERTY", EX + "concernsLot", OBJECT), term("Lot", "CLASS", EX + "Lot",
                                                                                               CLASS))
        a = refs[EX + "concernsLot"]
        return not refused(value, AND(card(P(a), 1, 1), vt(P(a), node_kind="IRI"))) \
            and asked(value, card(P(a), 1, 1)) == [("IRI_NODE", "direct link")]
    check("N6 'direct link' still states IRI through its family words (accepted, asked when omitted)", n6)

    def n7():
        text = "The record may include up to one identifier URL for a received quantity and exactly one title."
        value, refs = setup(text, term("identifier URL", "PROPERTY", EX + "hasReceivedQuantity", OBJECT),
                            term("title", "PROPERTY", EX + "title", DATATYPE))
        a, t = refs[EX + "hasReceivedQuantity"], refs[EX + "title"]
        return asked(value, card(P(t), 1, 1)) == [] and asked(value, card(P(a), high=1)) == [("IRI_NODE",
                                                                                             "identifier URL")]
    check("N7 the head types its OWN property: a meaning about the title alone is asked no IRI; about "
          "hasReceivedQuantity alone it is (occurrence anchoring)", n7)

    check("N8 name words: local names split at case changes, digits and separators; labels add their words",
          lambda: G._name_words("http://x/o#hasReferenceURI") == {"has", "reference", "uri"}
          and G._name_words("https://w3id.org/chemrof/inchi_string") == {"inchi", "string"}
          and G._name_words("http://purl.org/dc/terms/modified", ["Date Modified"]) == {"modified", "date"})


def completeness(execution):
    return ((execution.outcome or {}).get("semantic_constraint") or {}).get("provenance", {}).get("completeness")


def types_of(execution):
    meaning = (execution.outcome or {}).get("semantic_constraint")
    return meaning and sorted((n["value_kind"], n.get("datatype") or n.get("node_kind") or n.get("class_iri"))
                              for n in G._nodes(meaning["expression"]) if n["kind"] == "VALUE_TYPE")


LABEL_TEXT = "The record may include at most one direct link to a Certification Label."  # epo-34 C1


def label_case():
    value, refs = setup(LABEL_TEXT, term("direct link", "PROPERTY", EX + "attestedByLabel", OBJECT),
                        term("Certification Label", "CLASS", EX + "CertificationLabel", CLASS))
    return value, refs[EX + "attestedByLabel"], refs[EX + "CertificationLabel"]


def group_class():
    def k1():
        value, a, c = label_case()
        ex, _ = run(value, grounded(card(P(a), high=1)),
                    grounded(AND(card(P(a), high=1), vt(P(a), **{"class": c}), vt(P(a), node_kind="IRI"))))
        return completeness(ex)["outcome"] == "ADOPTED" \
            and types_of(ex) == [("CLASS", EX + "CertificationLabel"), ("NODE_KIND", "IRI")]
    check("K1 epo-34 C1 (A/B /9): the stated value class beside the asked IRI is ADOPTED (contract C6)", k1)

    def k2():
        value, a, c = label_case()
        ex, _ = run(value, grounded(card(P(a), high=1)), grounded(AND(card(P(a), high=1), vt(P(a), **{"class": c}))))
        return completeness(ex)["outcome"] == "FOLLOWUP_NOT_ADOPTED" and types_of(ex) == []
    check("K2 a class ALONE (the /8 answer) is not adopted: the asked IRI is still missing", k2)

    def k3():
        text = "Each Certificate may include at most one direct link to a Certification Label."
        value = c12.gi(text, term("Certificate", "CLASS", EX + "Certificate", CLASS),
                       term("direct link", "PROPERTY", EX + "attestedByLabel", OBJECT),
                       term("Certification Label", "CLASS", EX + "CertificationLabel", CLASS),
                       focus=("CLASS", EX + "Certificate"))
        refs = c12.refs(value)
        a, focus = refs[EX + "attestedByLabel"], refs[EX + "Certificate"]
        ex, _ = run(value, grounded(card(P(a), high=1)),
                    grounded(AND(card(P(a), high=1), vt(P(a), **{"class": focus}), vt(P(a), node_kind="IRI"))))
        r = G._Reader(value, G.grounding_evidence(), (), None, True, G.default_constraint_registry())
        return completeness(ex)["outcome"] == "FOLLOWUP_NOT_ADOPTED" and types_of(ex) == [] \
            and r.stated_classes() == frozenset({EX + "CertificationLabel"})
    check("K3 the focus class is no stated value class: IRI + focus class on the path is not adopted", k3)

    def k4():
        value, a, c = label_case()
        ex, _ = run(value, grounded(AND(vt([], **{"class": c}), card(P(a), high=1))),
                    grounded(AND(vt([], **{"class": c}), card(P(a), high=1), vt(P(a), node_kind="IRI"),
                                 vt([], **{"class": c}))))
        empty = run(value, grounded(card(P(a), high=1)),
                    grounded(AND(card(P(a), high=1), vt(P(a), node_kind="IRI"), vt([], **{"class": c}))))[0]
        return completeness(empty)["outcome"] != "ADOPTED"
    check("K4 a class on the empty path (the focus itself) is never added", k4)

    def k5():
        value, a, c = label_case()
        r = G._Reader(value, G.grounding_evidence(), (), None, True, G.default_constraint_registry())
        first = r.expression(AND(card(P(a), high=1), vt(P(a), node_kind="LITERAL")), "e")
        second = r.expression(AND(card(P(a), high=1), vt(P(a), node_kind="LITERAL"), vt(P(a), **{"class": c})), "e")
        token = G._STATED_CLASSES.set(r.stated_classes())
        try:
            literal = G._addition_admissible(first, second)
        finally:
            G._STATED_CLASSES.reset(token)
        return literal is False
    check("K5 a class over a path the meaning types as LITERAL is a contradiction, never added", k5)

    def k6():
        value, a, c = label_case()
        r = G._Reader(value, G.grounding_evidence(), (), None, True, G.default_constraint_registry())
        first = r.expression(card(P(a), high=1), "e")
        second = r.expression(AND(card(P(a), high=1), vt(P(a), **{"class": c})), "e")
        token = G._STATED_CLASSES.set(r.stated_classes())
        try:
            within = G._addition_admissible(first, second)
        finally:
            G._STATED_CLASSES.reset(token)
        return within and not G._addition_admissible(first, second) \
            and r.stated_classes() == frozenset({EX + "CertificationLabel"})
    check("K6 outside a follow-up decision no class is admissible (the default is the rule); the stated "
          "classes are this constraint's linked CLASS mentions minus the focus", k6)


def _no_datatype_guard(self, mention, link):
    """MB4: the head rule without its datatype-property guard."""
    head = (mention["text"].split() or [""])[-1]
    labels = [label.get("value") for e in self.evidence["entities"] if e["iri"] == link["uri"] for label in e["labels"]]
    return bool(G._IRI_WORD.fullmatch(head)) and not {head.lower(), head.lower().rstrip("s")} & G._name_words(
        link["uri"], labels)


def group_class_review():
    """A second class on one path is an AND of alternatives, never adopted."""
    text = "The record may provide at most one direct link to a Lot or a Lot Group."
    value, refs = setup(text, term("direct link", "PROPERTY", EX + "concernsLot", OBJECT),
                        term("Lot", "CLASS", EX + "Lot", CLASS), term("Lot Group", "CLASS", EX + "LotGroup", CLASS))
    a, lot, grp = refs[EX + "concernsLot"], refs[EX + "Lot"], refs[EX + "LotGroup"]

    def k7():
        ex, _ = run(value, grounded(AND(card(P(a), high=1), vt(P(a), **{"class": lot}))),
                    grounded(AND(card(P(a), high=1), vt(P(a), **{"class": lot}), vt(P(a), **{"class": grp}),
                                 vt(P(a), node_kind="IRI"))))
        return completeness(ex)["outcome"] == "FOLLOWUP_NOT_ADOPTED" and types_of(ex) == [("CLASS", EX + "Lot")]
    check("K7 a second stated class beside the path's class is not adopted ('a Lot or a Lot Group' is no AND)", k7)

    def k8():
        ex, _ = run(value, grounded(card(P(a), high=1)),
                    grounded(AND(card(P(a), high=1), vt(P(a), **{"class": lot}), vt(P(a), **{"class": grp}),
                                 vt(P(a), node_kind="IRI"))))
        return completeness(ex)["outcome"] == "FOLLOWUP_NOT_ADOPTED"
    check("K8 two stated classes added at once on one path are not adopted", k8)

    def k9():
        ex, _ = run(value, grounded(AND(card(P(a), high=1), vt(P(a), **{"class": lot}))),
                    grounded(AND(card(P(a), high=1), vt(P(a), **{"class": lot}), vt(P(a), node_kind="IRI"))))
        return completeness(ex)["outcome"] == "ADOPTED"
    check("K9 the path's existing class kept, IRI added: adopted (the class is not an addition)", k9)


def mutations():
    return {
        "MB1 no head rule (pre-change)": (mock.patch.object(G._Reader, "head_states_type", lambda self, m, l: False),
                                          ("R1", "R2", "R3", "R4")),
        "MB5 any type word heads (datatype words too)": (
            mock.patch.object(G, "_IRI_WORD", G._TYPE_MODIFIER), ("N4b",)),
        "MB2 every type-word head states its type (no name check)": (
            mock.patch.object(G, "_name_words", lambda uri, labels=(): set()), ("N2b", "N4")),
        "MB3 labels ignored": (mock.patch.object(G, "_name_words", (lambda real: lambda uri, labels=(): real(uri))(
            G._name_words)), ("N4",)),
        "MB4 IRI words over datatype properties (no datatype guard)": (
            mock.patch.object(G._Reader, "head_states_type", _no_datatype_guard), ("N3",)),
        "MC1 no stated-class admission (Phase I rule)": (
            mock.patch.object(G, "_stated_class_addition", lambda added, paths, scope: False), ("K1",)),
        "MC2 any class admissible (no stated-class check)": (
            mock.patch.object(G._Reader, "stated_classes", lambda self: frozenset(
                t.uri for t in self.terms.values() if G._is_class(t))), ("K3",)),
        "MC3 no literal check": (mock.patch.object(G, "_compatible_types", lambda a, b: True), ("K5",)),
        "MC4 no single-class rule": (mock.patch.object(G, "_single_class_additions", lambda a, b: True), ("K7", "K8")),
    }


GROUPS = (group_regression, group_preservation, group_class, group_class_review)


def run_groups():
    for group in GROUPS:
        group()


def main():
    run_groups()
    if os.environ.get("TEXT2SHACL_NO_MUTATIONS"):
        return report()
    for name, (patch, expected) in mutations().items():
        before = len(FAILED)
        QUIET[0] = True
        saved = list(CHECKS)
        with patch:
            run_groups()
        QUIET[0] = False
        failed = {f[0].split()[0] for f in FAILED[before:]}
        del FAILED[before:]
        CHECKS[:] = saved
        check(f"{name}: killed by {sorted(failed & set(expected))}", set(expected) <= failed)
    return report()


def report():
    print(f"\n{len(CHECKS)} checks, " + ("all passed" if not FAILED else "FAILED"))
    for name, where in FAILED:
        print(f"  FAILED: {name}" + (f" ({where})" if where else ""))
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
