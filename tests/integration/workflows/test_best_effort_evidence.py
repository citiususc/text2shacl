"""(ontology linking reliability): the normal path's best-effort term needs evidence of meaning.

(section B/D) and
``text2shacl.understanding.linking.decision.BEST_EFFORT_EVIDENCE``. A best effort runs after the Linker found no suitable candidate and
LinkRevision found no new evidence; it may bind a term only when the reader nominated it or the mention names it.
Otherwise the gap stays open (R3/R4). R3 also requires evidence; the legacy ranking API remains available for display.

    python tests/integration/workflows/test_best_effort_evidence.py

``TEXT2SHACL_SRC`` (optional) points the imports at another source tree (the mutation runner uses it).
"""
from tests.support.paths import ROOT as TEST_ROOT

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("TEXT2SHACL_SRC") or os.path.join(str(TEST_ROOT), "src"))

import logging  # noqa: E402

from rdflib import Graph  # noqa: E402

from text2shacl.ontology.catalog import build_ontology_catalog  # noqa: E402
from text2shacl.understanding.linking import decision as L# noqa: E402
from text2shacl.understanding.linking.decision import LinkSelectionError, best_effort_evidence, best_effort_link  # noqa: E402
from text2shacl.understanding.linking.result import validate_constraint_linking_result  # noqa: E402

CHECKS = []
CH = "https://w3id.org/chemrof/"
EX = "http://example.org/lib#"
SHAPES = "http://example.org/shapes/"

# The chemrof-15 C2 mechanism, generalised: a name-like mention with no name property in the ontology; the Linker's
# lexical neighbours share the type word only ("string").
CHEMROF = f"""@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
<{CH}ChemicalMixture> a owl:Class .
<{CH}ChemicalSalt> a owl:Class .
<{CH}ChemicalRole> a owl:Class .
<{CH}inchi_string> a rdf:Property .
<{CH}smiles_string> a rdf:Property .
<{CH}has_chemical_role> a rdf:Property .
<{CH}id> a rdf:Property .
<{CH}type> a rdf:Property .
"""
LIB = f"""@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix ex: <{EX}> .
ex:Concept a owl:Class ; rdfs:label "Concept" .
ex:LinguisticSystem a owl:Class ; rdfs:label "Linguistic System" .
ex:FormalOrganization a owl:Class ; rdfs:label "Formal Organization" .
ex:Book a owl:Class ; rdfs:label "Book" .
ex:contactPhone a owl:DatatypeProperty ; rdfs:label "contact phone" .
ex:contactEmail a owl:DatatypeProperty ; rdfs:label "contact email" .
ex:label a owl:DatatypeProperty ; rdfs:label "label" .
ex:softwareProduct a owl:ObjectProperty ; rdfs:label "software product" .
ex:hasReceivedQuantity a owl:ObjectProperty .
ex:hasNetPriceOfItem a owl:DatatypeProperty .
ex:deliveryNoteNumber a owl:DatatypeProperty .
ex:dateOrderNumberSupplier a owl:DatatypeProperty .
ex:formalName a owl:DatatypeProperty ; rdfs:label "formal name" .
ex:Supplier a owl:Class ; rdfs:label "Supplier" .
ex:inchiChemicalSublayer a owl:DatatypeProperty ; rdfs:label "InChI chemical sublayer" .
ex:price a owl:DatatypeProperty ; rdfs:label "price" .
<{SHAPES}contactBackup> a owl:DatatypeProperty ; rdfs:label "contact backup" .
"""


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def graph(text):
    return Graph().parse(data=text, format="turtle")


def no_link_result(cid, text, phrase, kind, rejected, *linked):
    """A constraint's linking result: ``phrase`` judged no_link over ``rejected`` (the Linker's candidates), plus
    ``linked`` (phrase, uri, kind) mentions linked."""
    mentions, links, decisions = [], [], []
    for n, (words, uri, mkind, outcome, cands) in enumerate(
            [(phrase, None, kind, "no_link", list(rejected)), *[(w, u, k, "linked", [u]) for w, u, k in linked]], 1):
        start = text.index(words)
        mid = f"{cid}.M{n}"
        mentions.append({"mention_id": mid, "text": words, "expected_kind": mkind, "text_scope": "constraint",
                         "scope_ref": cid, "span": {"start": start, "end": start + len(words)}})
        did = f"D:link:{mid}#1"
        decisions.append({"decision_type": "link", "decision_id": did,
                          "decided_by": {"component": "ontology_linker", "method": "model_selection",
                                         "model_call_ref": None},
                          "evidence_ids": [], "policy_checks": [{"rule_id": "selection_shape", "passed": True}],
                          "rationale": "r", "status": "accepted", "mention_id": mid, "outcome": outcome, "uri": uri,
                          "candidate_uris": sorted(cands),
                          "no_link_reason": "no_suitable_candidate" if outcome == "no_link" else None})
        links.append({"link_id": f"L:{mid}#1", "mention_id": mid, "revision": 1, "outcome": outcome, "uri": uri,
                      "entity_types": ["class"] if uri and mkind == "CLASS" else ["datatype_property"] if uri else [],
                      "decision_id": did, "status": "active", "supersedes": None})
    pairs = sorted(zip(mentions, links, decisions), key=lambda p: p[0]["span"]["start"])
    mentions, links, decisions = map(list, zip(*pairs))
    return {"constraint_id": cid, "mentions": mentions, "links": links, "decisions": decisions, "evidence": []}


class Recorder:
    """A best-effort choice model that records what it was offered and answers with the ref of ``uri``."""

    def __init__(self, uri=None):
        self.uri, self.offered = uri, []

    def invoke(self, messages):
        import json
        data = json.loads(messages[1]["content"])
        self.offered.append([c["uri"] for c in data["candidates"]])
        ref = next((c["ref"] for c in data["candidates"] if c["uri"] == self.uri), data["candidates"][0]["ref"])
        return json.dumps({"candidate_ref": ref, "rationale": "scripted"})


def mid_of(result, phrase):
    return next(m["mention_id"] for m in result["mentions"] if m["text"] == phrase)


def link_of(revised, mention_id):
    return next(l for l in revised["links"] if l["mention_id"] == mention_id)


def decision_of(revised, mention_id):
    return next(d for d in revised["decisions"] if d["mention_id"] == mention_id)


def run(result, text, phrase, role, g, *, nominated=(), target=None, model=None, require=True, phrase_gap=False,
        shape_namespace=None):
    mention = None if phrase_gap else mid_of(result, phrase)
    return best_effort_link(result, scope_text=text, graph=g, role=role, mention_id=mention,
                            phrase=phrase, nominated=list(nominated), target=target, model=model,
                            shape_namespace=shape_namespace, require_evidence=require)


def refused(fn):
    try:
        fn()
    except LinkSelectionError:
        return True
    return False


def chemrof_cases():
    g = graph(CHEMROF)
    text = "It may include at most one standard string-based name, such as nickel or carbon-16."
    rejected = [CH + "inchi_string", CH + "smiles_string", CH + "has_chemical_role"]
    result = no_link_result("C2", text, "standard string-based name", "PROPERTY", rejected)
    model = Recorder(CH + "inchi_string")
    check("chemrof-15 C2 mechanism: a name with no name property: the Linker's rejected neighbours are not offered, "
          "the gap stays open (LinkSelectionError)",
          refused(lambda: run(result, text, "standard string-based name", "property", g, model=model,
                              target={"kind": "CLASS", "uri": CH + "ChemicalMixture"})))
    check("  ... and no model choice is asked over unsupported terms", model.offered == [])
    revised, uri, _ = run(result, text, "standard string-based name", "property", g, require=False)
    check("  ... the legacy require_evidence=False API still characterizes candidate ranking",
          uri in rejected)
    for phrase, wrong in (("name", CH + "type"), ("formal IUPAC name", CH + "smiles_string"),
                          ("string-based name", CH + "id")):
        t = f"The salt may include at most one string for its {phrase}."
        r = no_link_result("C3", t, phrase, "PROPERTY", [wrong])
        check(f"unsupported property addition rejected: {phrase!r} never becomes {wrong.rsplit('/', 1)[1]}",
              refused(lambda: run(r, t, phrase, "property", g)))
    t = "The salt may include at most one string for the name of the chemical entity."
    r = no_link_result("C3", t, "chemical entity", "CLASS", [CH + "ChemicalSalt", CH + "ChemicalRole"])
    check("unsupported class addition rejected: 'chemical entity' never becomes ChemicalSalt or ChemicalRole",
          refused(lambda: run(r, t, "chemical entity", "class", g, target={"kind": "CLASS", "uri": CH + "ChemicalSalt"})))
    t = "If detailing specific InChI components, you may provide at most one InChI chemical sublayer."
    r = no_link_result("C8", t, "InChI components", "CLASS", [CH + "ChemicalRole"])
    check("unsupported class addition rejected: 'InChI components' never becomes ChemicalRole (no focus displacement)",
          refused(lambda: run(r, t, "InChI components", "class", g)))
    g2 = graph(CHEMROF + f"<{CH}name> a <http://www.w3.org/1999/02/22-rdf-syntax-ns#Property> .\n")
    revised, uri, _ = run(result, text, "standard string-based name", "property", g2)
    check("the same mention with a name property in the ontology: it is admitted (named by the mention; qualifiers "
          "'standard string-based' do not block it)",
          uri == CH + "name" and validate_constraint_linking_result(revised, scope_text=text) is not None)


def positive_cases():
    g, cat = graph(LIB), build_ontology_catalog(graph(LIB))
    text = "The publisher must be an identifier URL pointing to a concept from the authority scheme."
    r = no_link_result("C3", text, "concept", "CLASS", [EX + "Concept"])
    revised, uri, source = run(r, text, "concept", "class", g)
    m = mid_of(r, "concept")
    check("correct explicit class mapping: 'concept' -> Concept, even though the Linker had rejected it",
          uri == EX + "Concept" and link_of(revised, m)["uri"] == EX + "Concept")
    check("  ... the decision records its evidence kind as a policy check (provenance)",
          {"rule_id": "best_effort_evidence:named_by_mention", "passed": True} in decision_of(revised, m)["policy_checks"]
          and decision_of(revised, m)["decided_by"]["method"] == "automatic_best_effort")
    text = "Any specified languages must be categorized as linguistic systems."
    r = no_link_result("C8", text, "linguistic systems", "CLASS", [EX + "LinguisticSystem"])
    _, uri, _ = run(r, text, "linguistic systems", "class", g)
    check("best-effort correction with sufficient evidence: the Linker's false NO_LINK is recovered "
          "('linguistic systems' -> LinguisticSystem)", uri == EX + "LinguisticSystem")
    text = "Every Book must have a contact email."
    r = no_link_result("C1", text, "contact email", "PROPERTY", [], ("Book", EX + "Book", "CLASS"))
    _, uri, _ = run(r, text, "contact email", "property", g, target={"kind": "CLASS", "uri": EX + "Book"})
    check("correct explicit property mapping: 'contact email' -> contactEmail", uri == EX + "contactEmail")
    text = "The price itself must be formatted as a decimal number."
    r = no_link_result("C2", text, "price", "PROPERTY", [EX + "contactPhone"])
    model = Recorder()
    revised, uri, _ = run(r, text, "price", "property", g, nominated=[EX + "hasNetPriceOfItem"], model=model)
    check("correct implicit / inherited mapping: the reader's nomination (hasNetPriceOfItem for 'price', the sibling's "
          "net price) is admitted without a shared name", uri == EX + "hasNetPriceOfItem"
          and {"rule_id": "best_effort_evidence:grounder_nomination", "passed": True}
          in decision_of(revised, mid_of(r, "price"))["policy_checks"])
    check("  ... and the rejected, unnamed neighbour (contactPhone) is never offered beside it",
          all(EX + "contactPhone" not in offered for offered in model.offered))
    text = "The record may include up to one identifier URL for a received quantity."
    r = no_link_result("C2", text, "identifier URL", "PROPERTY", [])
    _, uri, _ = run(r, text, "identifier URL", "property", g, nominated=[EX + "hasReceivedQuantity"])
    check("implicit relational mapping through the reader: 'identifier URL for a received quantity' -> the nominated "
          "hasReceivedQuantity", uri == EX + "hasReceivedQuantity")
    check("... without the nomination it is refused: a term written elsewhere in the constraint is no evidence for "
          "the mention (retrieval regression: such a rule admitted 10 wrong terms for 5 right ones in sp24)",
          refused(lambda: run(r, text, "identifier URL", "property", g)))
    text = "Every entity type must have at least one human-readable label."
    r = no_link_result("C1", text, "human-readable label", "PROPERTY", [EX + "softwareProduct"])
    model = Recorder(EX + "softwareProduct")
    _, uri, _ = run(r, text, "human-readable label", "property", g, nominated=[EX + "label"], model=model)
    check("a nomination outranks the Linker's rejected candidates (snik-1: 'label' nominated, never softwareProduct)",
          uri == EX + "label" and model.offered == [])
    text = "Every Book must have an emergency contact."
    r = no_link_result("C1", text, "emergency contact", "PROPERTY", [EX + "contactPhone", EX + "contactEmail"],
                       ("Book", EX + "Book", "CLASS"))
    model = Recorder(EX + "contactEmail")
    _, uri, source = run(r, text, "emergency contact", "property", g, model=model,
                         nominated=[EX + "contactPhone", EX + "contactEmail"], target={"kind": "CLASS", "uri": EX + "Book"})
    check("ambiguous candidates: both nominated, one model choice among them only, MODEL_INFERENCE",
          uri == EX + "contactEmail" and source == "MODEL_INFERENCE" and len(model.offered) == 1
          and set(model.offered[0]) == {EX + "contactPhone", EX + "contactEmail"})
    check("the mention must name the term by its head: 'supplier's order number' does not name Supplier (a modifier)",
          best_effort_evidence(cat, EX + "Supplier", phrase="supplier's order number") is None)
    g2 = graph(CHEMROF + f"<{CH}name> a <http://www.w3.org/1999/02/22-rdf-syntax-ns#Property> .\n")
    text = "Each record may include at most one string for the name of the chemical entity."
    r = no_link_result("C3", text, "name of the chemical entity", "PROPERTY", [CH + "id"])
    _, uri, _ = run(r, text, "name of the chemical entity", "property", g2)
    check("the head is read before a post-modifier: 'name of the chemical entity' names the name property",
          uri == CH + "name")
    text = "You may provide at most one InChI chemical sublayer."
    r = no_link_result("C7", text, "InChI chemical sublayer", "PROPERTY", [])
    _, uri, _ = run(r, text, "InChI chemical sublayer", "property", g)
    check("camelCase labels read like the mention ('InChI chemical sublayer' label -> inchiChemicalSublayer)",
          uri == EX + "inchiChemicalSublayer")
    text = "The price itself must be formatted as a decimal number."
    r = no_link_result("C2", text, "price", "PROPERTY", [EX + "price"])  # ranked first: a candidate the Linker rejected
    _, uri, _ = run(r, text, "price", "property", g, nominated=[EX + "hasNetPriceOfItem"])
    check("with no model, the reader's nomination comes before a term the mention names, even one the ranking puts "
          "first (hasNetPriceOfItem, not the rejected price)",
          uri == EX + "hasNetPriceOfItem")
    # Reopened deliberately by the overnight development: a third, weakest kind,
    # covered by tests/integration/workflows/test_sibling_mention_evidence.py.
    check("evidence kinds are a closed, ordered tuple", L.BEST_EFFORT_EVIDENCE == ("grounder_nomination", "named_by_mention",
                                                                                 "named_by_constraint_mention"))
    check("best_effort_evidence: a shared modifier is no evidence ('standard string-based name' vs inchi_string)",
          best_effort_evidence(build_ontology_catalog(graph(CHEMROF)), CH + "inchi_string",
                               phrase="standard string-based name") is None)
    check("best_effort_evidence: the head word alone in a longer name is no evidence ('supplier's order number' vs "
          "deliveryNoteNumber or dateOrderNumberSupplier)",
          best_effort_evidence(cat, EX + "deliveryNoteNumber", phrase="supplier's order number") is None
          and best_effort_evidence(cat, EX + "dateOrderNumberSupplier", phrase="supplier's order number") is None)


def negative_cases():
    g = graph(LIB)
    text = "If the organization is designated as a Buyer, it must include exactly one formal name."
    r = no_link_result("C1", text, "Buyer", "CLASS", [EX + "FormalOrganization"])
    check("a role mention never becomes the focus because the constraint writes it ('Buyer' -> FormalOrganization)",
          refused(lambda: run(r, text, "Buyer", "class", g, target={"kind": "CLASS", "uri": EX + "FormalOrganization"})))
    text = "If the organization does not act as a delivery party, the specific formal name requirement is bypassed."
    r = no_link_result("C4", text, "delivery party", "PROPERTY", [], ("formal name", EX + "formalName", "PROPERTY"))
    check("a term written elsewhere in the constraint is no evidence for the mention (formalName for 'delivery party')",
          refused(lambda: run(r, text, "delivery party", "property", g)))
    text = "Every Book must have an emergency contact."
    r = no_link_result("C1", text, "emergency contact", "PROPERTY", [EX + "contactPhone", EX + "contactEmail"],
                       ("Book", EX + "Book", "CLASS"))
    model = Recorder(EX + "contactPhone")
    check("legitimate abstention: 'emergency contact' names no term of the catalog; the gap stays open",
          refused(lambda: run(r, text, "emergency contact", "property", g, model=model,
                              target={"kind": "CLASS", "uri": EX + "Book"})) and model.offered == [])
    text = "Every Book must have a contact backup."
    r = no_link_result("C1", text, "contact backup", "PROPERTY", [], ("Book", EX + "Book", "CLASS"))
    check("a term of the run's shape namespace is never a best effort, even when named",
          refused(lambda: run(r, text, "contact backup", "property", g, shape_namespace=SHAPES)))
    _, uri, _ = run(r, text, "contact backup", "property", g, require=False, shape_namespace=SHAPES)
    check("  ... nor a draft-fallback term (require_evidence=False) when the shape namespace is passed",
          not uri.startswith(SHAPES))
    t = "No arbitrary information can be added."
    rr = {"constraint_id": "C3", "mentions": [], "links": [], "decisions": [], "evidence": []}
    check("a phrase gap over generic wording ('No arbitrary information can be added.') binds nothing",
          refused(lambda: best_effort_link(rr, scope_text=t, graph=g, role="property", phrase=t,
                                           require_evidence=True)))
    empty = graph(f"@prefix owl: <http://www.w3.org/2002/07/owl#> . <{EX}Book> a owl:Class .")
    r = no_link_result("C1", "Every Book must have a name.", "name", "PROPERTY", [])
    check("missing vocabulary: no property at all -> no rdf:value fallback in the normal path (the gap stays open)",
          refused(lambda: run(r, "Every Book must have a name.", "name", "property", empty)))
    r2 = no_link_result("C1", "Every Book must have a value.", "value", "PROPERTY", [])
    check("  ... not even when the mention is the fallback's own name ('value' never becomes rdf:value)",
          refused(lambda: run(r2, "Every Book must have a value.", "value", "property", empty)))
    _, uri, _ = run(r, "Every Book must have a name.", "name", "property", empty, require=False)
    check("  ... while the legacy ranking API retains its standard-vocabulary suggestion (rdf:value)",
          uri == "http://www.w3.org/1999/02/22-rdf-syntax-ns#value")


def default_path_unchanged():
    """Characterization: completion_candidate_set (HITL options and unselected suggestions) is the recorded ranking."""
    g = graph(LIB)
    text = "Every entity type must have at least one human-readable label."
    r = no_link_result("C1", text, "human-readable label", "PROPERTY", [EX + "softwareProduct"])
    offered, total = L.completion_candidate_set(r, graph=g, role="property", mention_id=mid_of(r, "human-readable label"),
                                                phrase="human-readable label", nominated=[EX + "label"])
    check("characterization: the default ranking still puts the Linker's rejected candidates first, then nominations",
          [c["uri"] for c in offered[:2]] == [EX + "softwareProduct", EX + "label"] and total == len(offered))


def pipeline_cases():
    """The normal path end to end (scripted models): abstention reaches R3, an evidenced term reaches Core."""
    import tests.integration.workflows.test_semantic_completion_pipeline as p
    from tests.support.workflow import Run
    text = "Every Book must have an emergency contact."
    run = p.execute(Run(p.book(text, ("emergency contact", "PROPERTY", None, ())), ontology=p.EXTRA,
                        grounder=[p.term_gap("C1.M2"), p.has_property]))
    origins = [a["basis"]["origin"] for a in p.assumptions(run, "TERM")]
    # R3 needs evidence
    check("pipeline: no evidence -> no TERM selection; unresolved gap survives R3",
          not origins and run.state["ontology_linking_results"][0]["links"][-1]["outcome"] == "no_link" and run.result.status != "READY"
          and any(e["outcome"] == "completion_gap_unresolved" for e in run.state["execution_trace"]))
    text = "Every Book must have a contact email."
    run = p.execute(Run(p.book(text, ("contact email", "PROPERTY", None, ())), ontology=p.EXTRA,
                        grounder=[p.term_gap("C1.M2"), p.has_property]))
    term = p.assumptions(run, "TERM")
    check("pipeline: a term the mention names -> BEST_EFFORT_TERM, ONTOLOGY_SUPPORTED, Core Shape over it, never READY",
          [a["basis"]["origin"] for a in term] == ["BEST_EFFORT_TERM"] and term[0]["source"] == "ONTOLOGY_SUPPORTED"
          and p.paths(run) == {p.EX + "contactEmail"} and run.result.status == "REVIEW_REQUIRED")
    shaped = p.EXTRA + f'<{p.s.NS}emergencyContact> a owl:DatatypeProperty ; rdfs:label "emergency contact" .\n'
    run = p.execute(Run(p.book("Every Book must have an emergency contact.", ("emergency contact", "PROPERTY", None, ())),
                        ontology=shaped, grounder=[p.term_gap("C1.M2"), p.has_property]))
    check("pipeline: a term of the shape namespace named by the mention is neither the best effort nor the draft "
          "fallback's term", not any(u.startswith(p.s.NS) for u in p.paths(run))
          and not any(a["decision"]["term"]["iri"].startswith(p.s.NS) for a in p.assumptions(run, "TERM")))
    run = p.execute(Run(p.book("Every Book must have a contact email.", ("contact email", "PROPERTY", None, ())),
                        ontology=p.EXTRA, grounder=[p.term_gap("C1.M2"), p.has_property]))
    decision = run.state["ontology_linking_results"][0]["decisions"][-1]
    check("  ... downstream compatibility: the grounding reads the link; its decision carries the evidence kind",
          {"rule_id": "best_effort_evidence:named_by_mention", "passed": True} in decision["policy_checks"]
          and run.state["semantic_groundings"][0]["status"] == "GROUNDED")


def main():
    logging.disable(logging.CRITICAL)
    chemrof_cases()
    positive_cases()
    negative_cases()
    default_path_unchanged()
    pipeline_cases()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
