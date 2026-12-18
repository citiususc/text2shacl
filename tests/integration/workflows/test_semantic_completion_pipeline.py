"""AUTOMATIC semantic completion, end to end with scripted models.

The contract is A detected SHACL-expressible constraint yields a real,
executable Shape whenever execution can continue: never a synthetic term, never a placeholder, and any material
best-effort decision recorded and preventing READY.

    python tests/integration/workflows/test_semantic_completion_pipeline.py
"""

import dataclasses
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from rdflib import RDF, SH, Graph, Literal, URIRef  # noqa: E402

import tests.support.workflow as s  # noqa: E402
from tests.support.workflow import EX, Run, grounder_input  # noqa: E402
from tests.support.target_selection import none  # noqa: E402

from text2shacl.runtime.execution_budget import BudgetLimits, ResourceLimits  # noqa: E402
from text2shacl.workflows.full.workflow import FullWorkflow as System  # noqa: E402

CHECKS = []
SELECTOR = "ontology_target_selector"
EXTRA = s.ONTOLOGY + """
ex:contactPhone a owl:DatatypeProperty ; rdfs:label "contact phone" .
ex:contactEmail a owl:DatatypeProperty ; rdfs:label "contact email" .
ex:code a owl:DatatypeProperty ; rdfs:label "code" .
ex:Alice a owl:NamedIndividual ; rdfs:label "Alice" .
"""
UNRELATED = s.PREFIXES + """ex:Book a owl:Class ; rdfs:label "Book" .
ex:weight a owl:DatatypeProperty ; rdfs:label "weight" .
ex:colour a owl:DatatypeProperty ; rdfs:label "colour" .
"""
MINCOUNT = 'sh:minCount'


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def kit(text, *links):
    return {"text": text, "links": links, "ground": lambda cid: _unscripted}


def _unscripted(messages):
    raise AssertionError("no grounder reply scripted")


def book(text, *links):
    return kit(text, ("Book", "CLASS", s.BOOK, s.CLASS), *links)


def property_ref(messages, *not_uris):
    """The first authorized property's ref in a grounder call, whichever real term the Linker admitted."""
    for term in grounder_input(messages)["authorized_terms"]:
        if term["uri"] not in not_uris and set(term.get("entity_types") or ()) & {"object_property", "datatype_property",
                                                                                 "annotation_property", "property"}:
            return term["ref"]
    raise AssertionError("no authorized property")


def has_property(messages):
    return {"status": "GROUNDED", "expression": {"kind": "CARDINALITY", "min_count": 1,
                                                 "path": [{"property": property_ref(messages)}]}}


def prohibited_property(messages):
    return {"status": "GROUNDED", "expression": {"kind": "CARDINALITY", "max_count": 0,
                                                 "path": [{"property": property_ref(messages)}]}}


def nominating(mention, *uris, role="property"):
    """A MISSING_TERM reply nominating ``uris`` by the refs the grounder's request gives them (X<n> evidence entities)."""
    return lambda messages: term_gap(mention, role=role, nominated=[s.ref(messages, uri) for uri in uris])


def contact_gap(mention, role="property"):
    """The "emergency contact" MISSING_TERM of the EXTRA scenarios, with the Grounder nominating the contact properties.

: the normal-path best effort binds only a
    term with evidence of meaning, and "emergency contact" names neither ex:contactEmail nor ex:contactPhone. The suites
    that exercise what comes after a best-effort decision (its Assumption, Review, HITL checkpoint, provenance) therefore
    script the Grounder's nomination, the evidence the contract requires; the binding is the same ex:contactEmail the
    lexical ranking chose before. Abstention without a nomination is pinned in test_best_effort_evidence and in this
    file's "no evidence" check."""
    if not NOMINATIONS:
        return term_gap(mention, role=role)
    return nominating(mention, EX + "contactEmail", EX + "contactPhone", role=role)


# tests/support/best_effort_neutral.py turns the scripted nominations off to reproduce runs captured before.
NOMINATIONS = True


def term_gap(mention, role="property", nominated=()):
    return {"status": "SEMANTIC_GAP", "gaps": [{"kind": "MISSING_TERM", "mention": mention, "role": role,
                                                "nominated": list(nominated), "detail": "no suitable term"}]}


def value_gap(phrase, text="100", datatype="INTEGER"):
    return {"status": "SEMANTIC_GAP", "gaps": [{
        "kind": "MISSING_VALUE", "phrase": phrase, "parameter": {"datatype": datatype},
        "proposed_value": {"text": text, "datatype": datatype, "fact_ids": [], "context_quote": None},
        "detail": "no threshold is written"}]}


def compared(messages, text="100"):
    return {"status": "GROUNDED", "expression": {"kind": "COMPARISON", "operator": ">=",
                                                 "path": [{"property": property_ref(messages)}],
                                                 "literal": {"text": text, "datatype": "INTEGER"}}}


def execute(run, **options):
    run.system = System(run.config, models=run.models, run_id_factory=lambda: run.run_id,
                        ontology_linker_runner_factory=run.linker_factory, **options)
    run.result, run.state = run.system.generate_with_state(run.request)
    return run


def graph_of(run):
    return Graph().parse(data=run.result.shape, format="turtle")


def assumptions(run, kind=None):
    found = (run.result.details.get("completion") or {}).get("assumptions") or []
    return [a for a in found if kind is None or a["kind"] == kind]


def draft_review(run, reason):
    """A fallback draft is not an Assumption; its Review is the draft's own (a Review without an Assumption)."""
    return [r for r in run.result.details.get("reviews") or [] if r["kind"] == "INTERPRETATION"
            and r["params"]["reason"] == reason and r["source_kind"] == "DRAFT" and not r["assumption_ids"]]


def coverage(run, cid="C1"):
    return ((run.result.details.get("completion") or {}).get("coverage") or {}).get(cid) or {}


def paths(run):
    return {str(o) for o in graph_of(run).objects(None, SH.path)}


def targets(run):
    graph = graph_of(run)
    return {str(p).rsplit("#", 1)[1]: str(o) for p in (SH.targetClass, SH.targetNode, SH.targetSubjectsOf, SH.targetObjectsOf)
            for o in graph.objects(None, p)}


def catalog(ontology):
    graph = Graph().parse(data=ontology, format="turtle")
    return {str(subject) for subject in graph.subjects() if isinstance(subject, URIRef)}


def real_only(run, ontology=s.ONTOLOGY):
    """Every IRI the Shape uses as a path or a target is a catalog term or standard vocabulary; nothing is a placeholder."""
    known = catalog(ontology)
    used = paths(run) | set(targets(run).values())
    return bool(used) and all(iri in known or iri == str(RDF.type) for iri in used) \
        and "urn:text2shacl" not in run.result.shape and "PENDING_BINDING" not in json.dumps(run.result.details, default=str)


def review_with_shape(run):
    return run.result.status == "REVIEW_REQUIRED" and bool(run.result.shape.strip()) and not run.result.valid


def missing_term():
    text = "Every Book must have an emergency contact."
    target_links = (("emergency contact", "PROPERTY", None, ()),)

    run = execute(Run(book(text, *target_links), ontology=EXTRA, grounder=[term_gap("C1.M2"), has_property]))
    # R3 needs evidence. Before, these five checks pinned an unsupported
    # R3 FALLBACK_TERM ("emergency contact" -> contactPhone/contactEmail) and its Shape; each is now its contrary.
    check("exact term absent, related real terms exist, none with evidence: no Shape over a guessed property, FAILED",
          run.result.status == "FAILED" and not paths(run))
    check("  ... no TERM assumption: neither R1's best effort nor R3's draft fallback selects a term",
          not assumptions(run, "TERM"))
    check("  ... no link revision: the mention stays no_link",
          run.state["ontology_linking_results"][0]["links"][-1]["outcome"] == "no_link"
          and not [r for r in run.state.get("link_revision_log") or [] if r["source"] == "best_effort"])
    check("  ... the related real terms are shown as suggestions, none selected (UNAUTHORIZED_MENTION, no selected_term)",
          [[c["iri"] for c in r["params"].get("candidates") or []] for r in run.result.details.get("reviews") or []
           if r["reason_code"] == "UNAUTHORIZED_MENTION"] == [[EX + "contactEmail", EX + "contactPhone"]]
          and not any("selected_term" in r["params"] for r in run.result.details.get("reviews") or []))
    check("  ... both rungs record that the gap stays open (R1 and R3 completion_gap_unresolved)",
          {e.get("node") for e in run.state.get("execution_trace") or []
           if e.get("outcome") == "completion_gap_unresolved"} >= {"resolve_semantic_gaps", "hitl_draft_fallback"})
    # Two candidates with evidence (the reader nominated both): one model choice among safe refs, MODEL_INFERENCE.
    run = Run(book(text, *target_links), ontology=EXTRA,
              grounder=[nominating("C1.M2", EX + "contactPhone", EX + "contactEmail"), has_property])
    run.models["ontology_linker"] = s.ScriptedModel(lambda m: {"candidate_ref": _ref_of(m, EX + "contactEmail"),
                                                               "rationale": "closest"})
    execute(run)
    check("two or more candidates: one model choice among safe refs, MODEL_INFERENCE",
          paths(run) == {EX + "contactEmail"} and assumptions(run, "TERM")[0]["source"] == "MODEL_INFERENCE"
          and assumptions(run, "TERM")[0]["basis"]["origin"] == "BEST_EFFORT_TERM")

    run = Run(book(text, *target_links), ontology=EXTRA, grounder=[term_gap("C1.M2"), has_property])
    run.models["ontology_linker"] = s.ScriptedModel({"candidate_ref": EX + "invented", "rationale": "a raw URI"})
    execute(run)
    # R3 needs evidence
    check("a raw URI from the model cannot turn an unsupported candidate into authority",
          EX + "invented" not in run.result.shape and not assumptions(run, "TERM") and not paths(run))

    run = execute(Run(book(text, *target_links), ontology=UNRELATED, grounder=[term_gap("C1.M2"), has_property]))
    # R3 needs evidence
    check("unrelated catalog cannot supply an unsupported property",
          run.result.status == "FAILED" and not paths(run) and not assumptions(run, "TERM"))

    ontology = s.PREFIXES + 'ex:Book a owl:Class ; rdfs:label "Book" .\n'
    run = execute(Run(book(text, *target_links), ontology=ontology, grounder=[term_gap("C1.M2"), has_property]))
    # R3 needs evidence
    check("an ontology with no property stays unresolved, with no rdf:value escape",
          not paths(run) and run.result.status == "FAILED" and not assumptions(run, "TERM"))

    ontology_x = EXTRA
    run = Run(book(text, *target_links), ontology=ontology_x,
              grounder=[lambda m: term_gap("C1.M2", nominated=[next(
                  (e["ref"] for e in grounder_input(m)["evidence"]["entities"] if e["ref"] == "X99"), "X99")]),
                  has_property])
    execute(run)
    # R3 needs evidence
    check("an unknown nomination supplies no evidence or fallback selection",
          not assumptions(run, "TERM") and not paths(run) and run.result.status == "FAILED")


def _ref_of(messages, uri):
    text = "\n".join(m["content"] if isinstance(m, dict) else m.content for m in messages)
    found = re.search(r'"(K\d+)"[^{}]*"' + re.escape(uri) + '"', text) or re.search(
        '"' + re.escape(uri) + r'"[^{}]*"(K\d+)"', text)
    return found.group(1)


def no_link_dismissed():
    text = "Every Book must have a verified author."
    run = execute(Run(book(text, ("author", "PROPERTY", s.AUTHOR, s.OBJECT), ("verified", "PROPERTY", None, ())),
                      grounder=[has_property]))
    check("a no_suitable_candidate mention ignored by a GROUNDED reply is a recorded assumption: never READY",
          review_with_shape(run) and bool(assumptions(run, "INTERPRETATION")))


def missing_target():
    both = kit("Every Book of a Person must have an author.", ("Book", "CLASS", s.BOOK, s.CLASS),
               ("Person", "CLASS", s.PERSON, s.CLASS), ("author", "PROPERTY", s.AUTHOR, s.OBJECT))
    run = Run(both, grounder=[has_property])
    run.script(SELECTOR, none("ambiguous_focus"))
    execute(run)
    check("T1: ambiguous candidates: first by span, real targetClass, TARGET assumption, REVIEW_REQUIRED",
          targets(run).get("targetClass") == s.BOOK and review_with_shape(run) and len(assumptions(run, "TARGET")) == 1
          and len(run.models["grounder"].calls) == 1)

    alice = kit("Alice must have a code.", ("Alice", "INDIVIDUAL", EX + "Alice", s.INDIVIDUAL),
                ("code", "PROPERTY", EX + "code", s.DATATYPE))
    run = execute(Run(alice, ontology=EXTRA, grounder=[has_property]))
    check("T1b: a linked individual: targetNode", targets(run).get("targetNode") == EX + "Alice" and review_with_shape(run))

    pages = kit("Must have pages.", ("pages", "PROPERTY", s.PAGES, s.DATATYPE))
    run = execute(Run(pages, grounder=[has_property]))
    check("T2: one rdfs:domain: its class, ONTOLOGY_SUPPORTED (no model chose it)",
          targets(run).get("targetClass") == s.BOOK and assumptions(run, "TARGET")[0]["source"] == "ONTOLOGY_SUPPORTED"
          and assumptions(run, "TARGET")[0]["decision"]["target"]["strategy"] == "T2"
          and len(run.models["grounder"].calls) == 1 and paths(run) == {s.PAGES})

    code = kit("Must not have a code.", ("code", "PROPERTY", EX + "code", s.DATATYPE))
    run = execute(Run(code, ontology=EXTRA, grounder=[prohibited_property]))
    check("T3: a property without domain and a non-existence condition: targetSubjectsOf",
          targets(run).get("targetSubjectsOf") == EX + "code" and review_with_shape(run))

    code = kit("Must have a code.", ("code", "PROPERTY", EX + "code", s.DATATYPE))
    run = execute(Run(code, ontology=EXTRA, grounder=[has_property, has_property]))
    check("VACUOUS_TARGET: subjects-of P + minCount on P moves on; the last resort is the global typed-nodes target",
          targets(run).get("targetSubjectsOf") == str(RDF.type) and EX + "code" not in targets(run).values()
          and review_with_shape(run))
    strategy = assumptions(run, "TARGET")[-1]
    check("  ... T5 says what it is: GLOBAL_TYPED_NODES_FALLBACK, AUTOMATIC_FALLBACK",
          strategy["decision"]["target"]["strategy"] == "GLOBAL_TYPED_NODES_FALLBACK"
          and strategy["source"] == "AUTOMATIC_FALLBACK")
    check("  ... only one assumption of the abandoned target remains in force",
          sum(a["decision"]["target"]["strategy"] == "T3" for a in assumptions(run, "TARGET")) == 0)

    code = kit("Every Book must have a code.", ("Book", "CLASS", None, ()), ("code", "PROPERTY", EX + "code", s.DATATYPE))
    run = execute(Run(code, ontology=EXTRA, grounder=[has_property]))
    # follow-up (deliberate change): a lexical catalog match is evidence, never URI authority. "Book" is the
    # Linker's no_link here, so T4 has no authorized class to reuse and abstains; the last resort is T5, still real.
    check("T4: an unlinked subject matched lexically to a real class is NOT made the target (no URI authority from the "
          "catalog): T4 abstains, T5 is the last resort, nothing synthetic is minted",
          targets(run).get("targetClass") is None and targets(run).get("targetSubjectsOf") == str(RDF.type)
          and [a["decision"]["target"]["strategy"] for a in assumptions(run, "TARGET")] == ["GLOBAL_TYPED_NODES_FALLBACK"]
          and real_only(run, EXTRA) and review_with_shape(run))


def missing_value():
    text = "Every Book must have an adequate number of pages."
    links = (("pages", "PROPERTY", s.PAGES, s.DATATYPE),)
    run = execute(Run(book(text, *links), grounder=[value_gap("adequate"), lambda m: compared(m, "100")]))
    check("missing value: concrete executable value from the proposal, VALUE assumption, REVIEW_REQUIRED",
          review_with_shape(run) and "100" in run.result.shape
          and assumptions(run, "VALUE")[0]["decision"]["value"] == {"lexical_form": "100", "datatype": "INTEGER"}
          and assumptions(run, "VALUE")[0]["source"] == "MODEL_INFERENCE")
    run = Run(book(text, *links), grounder=[lambda m: compared(m, "50000"), lambda m: compared(m, "50000")])
    run.script("hitl_draft_fallback", {"status": "DRAFTED", "constraint_id": "C1", "select_query":
                                       f"SELECT DISTINCT $this WHERE {{ $this <{s.PAGES}> ?v . FILTER(?v < 50000) }}",
                                       "used_iris": [s.PAGES], "summary": "x", "uncertainties": []})
    execute(run)
    check("an invented number never reaches a Shape unaccounted, in the IR or in SPARQL",
          "50000" not in run.result.shape)
    run = Run(book(text, *links), grounder=[value_gap("adequate", "100"), lambda m: compared(m, "999"),
                                            lambda m: compared(m, "999")])
    execute(run)
    check("  ... a value other than the recorded one is refused too", not re.search(r"\b999\b", run.result.shape))
    code = book("Every Book must have a code.", ("code", "PROPERTY", EX + "code", s.DATATYPE))
    run = execute(Run(code, ontology=EXTRA, grounder=[has_property]))
    check("no datatype needed, none invented: READY with minCount and no sh:datatype",
          run.result.status == "READY" and (None, SH.datatype, None) not in graph_of(run) and not assumptions(run))


def interpretation():
    text = "Every Book must be linked by a code."

    def ambiguous(messages):
        prop = property_ref(messages)
        return {"status": "SEMANTIC_GAP", "gaps": [{
            "kind": "AMBIGUOUS_INTERPRETATION", "detail": "direction", "alternatives": [
                {"summary": "forward", "expression": {"kind": "CARDINALITY", "min_count": 1,
                                                      "path": [{"property": prop, "inverse": False}]}},
                {"summary": "inverse", "expression": {"kind": "CARDINALITY", "min_count": 1,
                                                      "path": [{"property": prop, "inverse": True}]}}]}]}
    # ex:code has no domain or range: nothing settles the direction.
    run = execute(Run(book(text, ("code", "PROPERTY", EX + "code", s.DATATYPE)), ontology=EXTRA, grounder=[ambiguous]))
    check("ambiguous reading: the first alternative becomes the meaning with no further call, INTERPRETATION assumption",
          review_with_shape(run) and len(run.models["grounder"].calls) == 1 and len(assumptions(run, "INTERPRETATION")) == 1)


def unsupported_ir():
    run = execute(Run(s.DIRECT).script("direct_synthesizer", s.direct(s.EXISTS_QUERY, "C1"))
                  .script("critic_cases", s.cases("C1")).script("critic_review", s.review("C1")))
    check("unsupported by the IR: SHACL-SPARQL, still a Shape, never excluded as not expressible",
          (None, SH.sparql, None) in graph_of(run) and run.result.status in ("READY", "REVIEW_REQUIRED")
          and not (run.result.details.get("completion") or {}).get("excluded_statements"))


def fallbacks():
    text = "Every Book must have an author."
    links = (("author", "PROPERTY", s.AUTHOR, s.OBJECT),)
    bad = {"status": "GROUNDED", "expression": {"kind": "CARDINALITY", "min_count": 1, "path": [{"property": "X99"}]}}
    query = f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{s.AUTHOR}> ?a . }} }}"
    run = Run(book(text, *links), grounder=[bad, bad])
    run.script("hitl_draft_fallback", {"status": "DRAFTED", "constraint_id": "C1", "select_query": query,
                                       "used_iris": [s.AUTHOR], "summary": "x", "uncertainties": []})
    execute(run)
    check("grounding unusable: R3 gives a real SHACL-SPARQL Shape, REVIEW_REQUIRED; the draft is reviewed as a draft "
          "(no INTERPRETATION assumption, one BEST_EFFORT_DRAFT Review)",
          review_with_shape(run) and (None, SH.sparql, None) in graph_of(run) and coverage(run)["status"] == "CONTRIBUTED"
          and not assumptions(run, "INTERPRETATION") and len(draft_review(run, "BEST_EFFORT_DRAFT")) == 1)

    for name, reply in (("FILTER(false)", {"status": "DRAFTED", "constraint_id": "C1", "used_iris": [], "summary": "x",
                                           "uncertainties": [],
                                           "select_query": "SELECT DISTINCT $this WHERE { FILTER(false) }"}),
                        ("a raw invented IRI", {"status": "DRAFTED", "constraint_id": "C1", "used_iris": [EX + "invented"],
                                                "summary": "x", "uncertainties": [], "select_query":
                                                f"SELECT DISTINCT $this WHERE {{ $this <{EX}invented> ?v . }}"}),
                        ("a refusal", {"status": "FAILED", "constraint_id": "C1", "reason_code": "ambiguous_semantics",
                                       "detail": None})):
        run = Run(book(text, *links), grounder=[bad, bad]).script("hitl_draft_fallback", reply, reply)
        execute(run)
        check(f'R3 answers{name}: not accepted; R4 still gives a real Shape with no further model call (reviewed as the R4 draft, no INTERPRETATION assumption)',
              review_with_shape(run) and paths(run) == {s.AUTHOR} and "FILTER(false)" not in run.result.shape
              and EX + "invented" not in run.result.shape and not assumptions(run, "INTERPRETATION")
              and len(draft_review(run, "DETERMINISTIC_FALLBACK")) == 1)

    run = execute(Run(s.CORE, grounder=[s.CORE["ground"]("C1")]))
    check("nothing uncertain: READY, no assumption, NORMAL mode",
          run.result.status == "READY" and not assumptions(run)
          and run.result.details["contributions"][0]["completion_mode"] == "NORMAL"
          and (run.result.details.get("completion") or {}).get("outcome") == "COMPLETE")


class _Replacing:
    def __init__(self, real, name, answer):
        self.real, self.name, self.answer, self.calls = real, name, answer, 0

    def __call__(self, view):
        self.calls += 1
        answered = self.answer(view, self.calls)
        return self.real(view) if answered is None else answered

    def __getattr__(self, item):
        return getattr(self.real, item)


def replacing(run, key, answer, **options):
    run.system = System(run.config, models=run.models, run_id_factory=lambda: run.run_id,
                        ontology_linker_runner_factory=run.linker_factory, **options)
    agents = run.system._agents

    def patched(*args, **kwargs):
        built = agents(*args, **kwargs)
        built[key] = _Replacing(built[key], key, answer)
        return built
    run.system._agents = patched
    run.result, run.state = run.system.generate_with_state(run.request)
    return run


def only(cid, answer):
    return lambda view, calls: answer if view["constraints"][0]["constraint_id"] == cid else None


def operational():
    second = {**s.CORE, "text": "Each Book must have an author."}  # an existence R4 reads ("a named author": it abstains)
    grounder = [s.CORE["ground"]("C1"), s.CORE["ground"]("C2"), s.CORE["ground"]("C2")]
    error = {"semantic_groundings": [], "constraint_grounding_inputs": [],
             "semantic_grounding_error": {"type": "context_limit_exceeded", "message": "a second request",
                                          "constraint_id": "C2"}}
    run = replacing(Run(s.CORE, second, grounder=list(grounder)), "semantic_grounder",
                    lambda view, calls: error if view["constraints"][0]["constraint_id"] == "C2" and calls == 2 else None)
    by_id = {c["constraint_id"]: c for c in run.result.details["contributions"]}
    check("Grounder context failure on C2: C1 is intact, C2 is retried without context, no system_error",
          not run.result.details["system_error"] and by_id["C1"]["included"] and by_id["C2"]["included"])

    failed_plan = {"constraint_plans": [], "constraint_planning_error": {
        "type": "invalid_semantic_ir", "message": "forced", "constraint_id": "C2"}}
    run = replacing(Run(s.CORE, second, grounder=list(grounder)), "constraint_planner", only("C2", failed_plan))
    by_id = {c["constraint_id"]: c for c in run.result.details["contributions"]}
    check("Planner failure on C2: localized, C1 keeps its Shape, C2 is recovered by a fallback path",
          not run.result.details["system_error"] and by_id["C1"]["included"] and by_id["C2"]["included"]
          and review_with_shape(run))

    run = replacing(Run(s.CORE, grounder=[s.CORE["ground"]("C1")]), "core_generator", only("C1", {"core_artifacts": []}))
    check("an empty local answer is never a silent no_result: it is classified, and the constraint still contributes",
          run.result.details["contributions"][0]["included"] or (run.result.details.get("system_error") or {}).get("type"))

    import text2shacl.composition.integrator as integrator
    real = integrator._check_collisions

    def collide(artifacts):
        raise integrator.IntegrationFailure("shape_iri_collision", "forced", "C2")
    integrator._check_collisions = collide
    try:
        run = execute(Run(s.CORE, second, grounder=list(grounder)))
    finally:
        integrator._check_collisions = real
    check("Integrator failure: usable contributions kept, REVIEW_REQUIRED, the error still visible",
          review_with_shape(run) and paths(run) == {s.AUTHOR}
          and any(r["code"] == "shape_iri_collision" for r in run.result.review_reasons)
          and run.result.details["system_error"]["type"] == "shape_iri_collision")

    def explode(view, calls):
        raise RuntimeError("a real bug")
    try:
        replacing(Run(s.CORE, grounder=[s.CORE["ground"]("C1")]), "core_generator", explode)
        check("a fatal software exception still propagates", False)
    except RuntimeError:
        check("a fatal software exception still propagates", True)


def boundaries():
    run = Run(s.CORE, grounder=[])
    run.models["decomposer"].replies[:] = [{"constraints": [], "excluded_statements": [
        {"text": s.CORE["text"], "reason": "NO_CONSTRAINT"}]}]
    execute(run)
    completion = run.result.details.get("completion") or {}
    check("NO_CONSTRAINT: no SHACL, legitimately: FAILED, no system_error, the outcome says why",
          run.result.status == "FAILED" and not run.result.shape and not run.result.details["system_error"]
          and completion.get("outcome") == "NO_EXPRESSIBLE_CONSTRAINT")

    run = Run(s.CORE, grounder=[])
    run.models["decomposer"].replies[:] = [{"constraints": [], "excluded_statements": [
        {"text": s.CORE["text"], "reason": "NOT_VALIDATION"}]}]
    execute(run)
    check("NOT_VALIDATION: no SHACL, legitimately", run.result.status == "FAILED"
          and (run.result.details.get("completion") or {}).get("excluded_statements"))

    extra = "Its address must really exist."
    run = Run(s.CORE, grounder=[s.CORE["ground"]("C1")])
    run.request = dataclasses.replace(run.request, constraint=f"{s.CORE['text']} {extra}")
    run.models["decomposer"].replies[:] = [{"constraints": [{"text": s.CORE["text"], "logical_operator": None}],
                                            "excluded_statements": [{"text": extra, "reason": "NOT_SHACL_EXPRESSIBLE"}]}]
    execute(run)
    check("NOT_SHACL_EXPRESSIBLE beside a real constraint: the Shape stays, REVIEW_REQUIRED, the reason explicit",
          review_with_shape(run) and paths(run) == {s.AUTHOR}
          and (run.result.details["completion"]["excluded_statements"][0]["reason"] == "NOT_SHACL_EXPRESSIBLE"))

    run = execute(Run(s.CORE, grounder=[s.CORE["ground"]("C1")]), budgets=BudgetLimits(run=ResourceLimits(context_calls=0)))
    check("context budget at zero: completion goes on, READY", run.result.status == "READY")

    run = Run(book("Every Book must have an author.", ("author", "PROPERTY", s.AUTHOR, s.OBJECT)), grounder=[])
    execute(run, budgets=BudgetLimits(run=ResourceLimits(model_calls=2)))
    check("no model call left for the Grounder: R4, a real Shape with no call, REVIEW_REQUIRED, budget untouched",
          review_with_shape(run) and paths(run) == {s.AUTHOR} and not run.models["grounder"].calls
          and run.state["budget_usage"]["run"]["model_calls"] == 2)

    second = {**s.CORE, "text": "Each Book must have an author."}  # an existence R4 reads ("a named author": it abstains)
    run = Run(s.CORE, second, grounder=[s.CORE["ground"]("C1")])
    execute(run, budgets=BudgetLimits(run=ResourceLimits(model_calls=4)))
    by_id = {c["constraint_id"]: c for c in run.result.details["contributions"]}
    check("model budget ends after C1's grounding: C1's work kept, C2 by R4, no reset, nothing lost",
          by_id["C1"]["included"] and by_id["C2"]["included"] and run.state["budget_usage"]["run"]["model_calls"] == 4)

    run = Run(s.CORE, grounder=[])
    execute(run, budgets=BudgetLimits(run=ResourceLimits(model_calls=0)))
    check("no model call at all: nothing detected, an operational stop, not a semantic one",
          run.result.status == "FAILED" and (run.result.details.get("completion") or {}).get("outcome") == "OPERATIONAL_STOP")


# R4's bounded domain (tests/integration/workflows/test_fallback_admission.py B): "an adequate number of pages" is no existence R4 can read
# (sh:minCount 1 would drop the number), so a run that must end in a Shape gets it from R3: a draft with a declared value.
PAGES_DRAFT = {"status": "DRAFTED", "constraint_id": "C1", "summary": "fewer than 100 pages violates",
               "uncertainties": ["what an adequate number is"], "used_iris": [s.PAGES],
               "assumed_values": [{"lexical_form": "100", "datatype": "INTEGER"}],
               "select_query": f"SELECT DISTINCT $this WHERE {{ $this <{s.PAGES}> ?p . FILTER(?p < 100) }}"}


def hardening():
    text = "Every Book must have an adequate number of pages."
    links = (("pages", "PROPERTY", s.PAGES, s.DATATYPE),)
    words = ("adequate", "number", "pages", "must", "have", "Every")
    run = execute(Run(book(text, *links), grounder=[value_gap(w, str(100 + n)) for n, w in enumerate(words)])
                  .script("hitl_draft_fallback", PAGES_DRAFT))
    check("distinct gaps forever: at most 3 completion rounds, then a real Shape", len(run.models["grounder"].calls) <= 4
          and review_with_shape(run) and s.PAGES in run.result.shape)

    run = execute(Run(book(text, *links), grounder=[value_gap("adequate"), value_gap("adequate"), value_gap("adequate"),
                                                    value_gap("adequate")]).script("hitl_draft_fallback", PAGES_DRAFT))
    check("the same gap again: its fingerprint stops the loop at once, then a real Shape",
          len(run.models["grounder"].calls) == 2 and review_with_shape(run))

    term = book("Every Book must have an emergency contact.", ("emergency contact", "PROPERTY", None, ()))
    # R3 needs evidence; two nominations make the choice the budget blocks.
    run = Run(term, ontology=EXTRA, grounder=[contact_gap("C1.M2")])
    run.models["ontology_linker"] = s.ScriptedModel({"candidate_ref": "K1", "rationale": "x"})
    execute(run, budgets=BudgetLimits(run=ResourceLimits(model_calls=3)))
    check("no budget for the Linker's choice: it never reaches the model; a deterministic real term, nothing overspent",
          not run.models["ontology_linker"].calls and run.state["budget_usage"]["run"]["model_calls"] == 3
          and real_only(run, EXTRA))

    def evidence_term(messages):
        ref = next(e["ref"] for e in grounder_input(messages)["evidence"]["entities"] if e["ref"].startswith("X"))
        return {"status": "GROUNDED", "expression": {"kind": "CARDINALITY", "min_count": 1, "path": [{"property": ref}]}}
    run = execute(Run(book("Every Book must have an author.", ("author", "PROPERTY", s.AUTHOR, s.OBJECT)),
                      grounder=[evidence_term, evidence_term]))
    used = paths(run)
    check("an evidence X<n> in a condition is refused: it never reaches the Shape", used == {s.AUTHOR}
          and run.result.status == "REVIEW_REQUIRED")

    from text2shacl.composition.final_validation import can_emit
    from text2shacl.composition.review_records import contributions
    report = {"expected_constraint_ids": ["C1"], "approved_constraint_ids": ["C1"], "missing_constraint_ids": [],
              "shape_iris": {"C1": "x"}}
    integration = {"status": "COMPLETE", "document_complete": True, "report": report}
    fine = (integration, {"status": "SERIALIZED"}, {"status": "VALID"})
    check("can_emit refuses a run with an assumption, whatever else holds",
          can_emit(*fine) and not can_emit(*fine, assumptions=[{"assumption_id": "SA:C1:1"}]))

    graph = Graph()
    root = URIRef(s.NS + "R1-C1")
    graph.add((root, RDF.type, SH.NodeShape))
    graph.add((root, SH.targetClass, URIRef(s.BOOK)))
    inert = {"constraint_id": "C1", "implementation": "CORE", "generation_mode": "COMPILED_CORE", "graph": graph,
             "root_shape_iri": str(root), "shape_nodes": [{"expression_path": "$", "shape_iri": str(root), "role": "ROOT"}]}
    from text2shacl.understanding.grounding.semantic_completion import faithfulness_floor, no_synthetic_terms
    from text2shacl.generation.sparql.inspection import semantic_query_issues
    prop = URIRef(s.NS + "R1-C1-prop")

    def shape(*triples):
        built = Graph()
        built.add((root, RDF.type, SH.NodeShape))
        built.add((root, SH.targetClass, URIRef(s.BOOK)))
        for triple in triples:
            built.add(triple)
        return {"graph": built, "root_shape_iri": str(root)}
    check("no fake completion: an empty graph is no contribution", not faithfulness_floor({"graph": Graph(), "root_shape_iri": str(root)}))
    check("no fake completion: only a target is no contribution", not faithfulness_floor(shape()))
    check("no fake completion: minCount 0 alone is no contribution", not faithfulness_floor(shape(
        (root, SH.property, prop), (prop, SH.path, URIRef(s.AUTHOR)), (prop, SH.minCount, Literal(0)))))
    check("  ... while a real condition is", faithfulness_floor(shape(
        (root, SH.property, prop), (prop, SH.path, URIRef(s.AUTHOR)), (prop, SH.minCount, Literal(1)))))
    for name, term in (("a synthetic property", "urn:text2shacl:assumed:property:contact"), ("a placeholder IRI", "http://example.org/PLACEHOLDER"),
                       ("a future-binding marker", "http://example.org/PENDING_BINDING")):
        check(f"no fake completion: {name} is refused", not no_synthetic_terms(shape(
            (root, SH.property, prop), (prop, SH.path, URIRef(term)), (prop, SH.minCount, Literal(1)))["graph"]))
    check("no fake completion: a synthetic class as a target is refused", not no_synthetic_terms(shape(
        (root, SH.targetClass, URIRef("urn:text2shacl:assumed:class:x")))["graph"]))
    for query in ("SELECT DISTINCT $this WHERE { FILTER(false) }", "SELECT DISTINCT $this WHERE { FILTER(true) }",
                  "SELECT DISTINCT $this WHERE { }"):
        check(f"no fake completion: an inert query is refused: {query}", "query_inert" in semantic_query_issues(query))
    found = contributions({"constraints": [{"constraint_id": "C1"}], "core_artifacts": [inert],
                           "constraint_validations": [{"constraint_id": "C1", "status": "VALID", "checks": []}]})
    check("a target-only Shape is no contribution, even with a validation record", found[0]["artifact"] is None
          and found[0]["status"] == "FAILED")


def multi():
    resolved = {**s.CORE}
    term = book("Every Book must have an emergency contact.", ("emergency contact", "PROPERTY", None, ()))
    value = book("Every Book must have an adequate number of pages.", ("pages", "PROPERTY", s.PAGES, s.DATATYPE))
    run = execute(Run(resolved, term, value, ontology=EXTRA, grounder=[
        # R3 needs evidence; C2's gap nominates (contact_gap).
        s.CORE["ground"]("C1"), contact_gap("C2.M2"), value_gap("adequate"), has_property, lambda m: compared(m, "100")]))
    contributions = run.result.details["contributions"]
    check("C1 resolved + C2 missing term + C3 missing value: all three contribute real Shapes",
          [c["included"] for c in contributions] == [True, True, True] and review_with_shape(run)
          and real_only(run, EXTRA) and run.result.document_complete)
    check("  ... each constraint has its own coverage, and C1 stays NORMAL",
          all(coverage(run, c)["status"] == "CONTRIBUTED" for c in ("C1", "C2", "C3"))
          and contributions[0]["completion_mode"] == "NORMAL" and contributions[1]["completion_mode"] == "BEST_EFFORT")


def main():
    missing_term()
    no_link_dismissed()
    missing_target()
    missing_value()
    interpretation()
    unsupported_ir()
    fallbacks()
    operational()
    boundaries()
    multi()
    hardening()
    failed = CHECKS.count(False)
    print(f"{len(CHECKS)} checks, {'all passed' if not failed else 'FAILED'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
