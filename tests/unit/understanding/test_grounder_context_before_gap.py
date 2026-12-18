"""Ontology Context before SEMANTIC_GAP — targeted, bounded, evidence-only context retrieval.

    python tests/unit/understanding/test_grounder_context_before_gap.py

Model-free and offline: scripted Grounder replies through the real reader (``ground_constraint`` over real
``ConstraintGroundingInput``s and real Initial Contexts retrieved from a small ontology), the real context expansion,
the real orchestrator loop (scripted runs over the system suite's kits) and state-level invalidation. Groups
:

  A  useful targeted retrieval: role, domain/range and the relation of two authorized terms.
  B  authority: an X<n> / context URI / target or scope neighbour never becomes a condition term; a context fact may
     justify a SEMANTIC_GAP (LinkRevision evidence) without authorizing anything.
  C  what context cannot solve: a missing term, a missing value, unrepresentable semantics, a pure permission.
  D  loop prevention: identical / equivalent requests, no new evidence, the round limit, a second legitimate question.
  E  stale context: link revision, no_link, same URI under a new link, unrelated links, target and scope changes.
  N  no semantic invention: a range, a domain or a hierarchy adds no unstated constraint.
  P  provenance, references and the prompt.
  Q  the on-demand consultation: about authorized terms only (same questions, A refs only, no neighbourhood search).
  R  regressions of the review's findings.
  M  mutations (``grounder_context_mutations``).

Before the production change every check that needs the new contract fails (RED); an exception in a check counts
as a failure and prints where it was raised (the first responsible path).
"""
from tests.support.paths import ROOT as TEST_ROOT

import copy
import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from rdflib import Graph  # noqa: E402

import tests.support.workflow as s  # noqa: E402
from tests.support.target_selection import Model, configured, linking, pick, term  # noqa: E402

import tests.support.context_catalog_view as context_catalog_view  # noqa: E402
import text2shacl.understanding.grounding.grounder as grounder  # noqa: E402
from text2shacl.shacl.constraint_registry import default_constraint_registry  # noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.understanding.grounding.node import SemanticGrounderAgent  # noqa: E402
from text2shacl.understanding.context import expansion as context_expansion# noqa: E402
from text2shacl.understanding.context.initial_retrieval import (  # noqa: E402
    retrieve_constraint_context,
)
from text2shacl.understanding.grounding.factory import retrieval_anchors  # noqa: E402
from text2shacl.understanding.grounding.grounding_input import build_constraint_grounding_input  # noqa: E402
from text2shacl.understanding.target_selection.result import constraint_target_selection  # noqa: E402
from text2shacl.understanding.target_selection.selector import select_target  # noqa: E402

EX = "http://example.org/"
CLASS, OBJECT, DATATYPE = ["class"], ["object_property"], ["datatype_property"]
CHECKS, FAILED = [], []
QUIET = [False]  # mutation runs: count, do not print
REGISTRY = default_constraint_registry()

ONTOLOGY = """@prefix ex: <http://example.org/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
ex:Book a owl:Class ; rdfs:label "Book" ; owl:disjointWith ex:Person .
ex:Person a owl:Class ; rdfs:label "Person" ; rdfs:subClassOf ex:Agent .
ex:Agent a owl:Class ; rdfs:label "Agent" .
ex:Genre a owl:Class ; rdfs:label "Genre" .
ex:title a owl:DatatypeProperty ; rdfs:label "title" ; rdfs:domain ex:Book ; rdfs:range xsd:string .
ex:author a owl:ObjectProperty ; rdfs:label "author" ; rdfs:domain ex:Book ; rdfs:range ex:Person ;
    owl:inverseOf ex:wrote .
ex:wrote a owl:ObjectProperty ; rdfs:label "wrote" .
ex:subtitle a owl:DatatypeProperty ; rdfs:label "subtitle" ; rdfs:domain ex:Book ; rdfs:range xsd:string .
ex:genre a owl:ObjectProperty ; rdfs:label "genre" ; rdfs:domain ex:Book ; rdfs:range ex:Genre .
ex:isbn a ex:Attribute ; rdfs:label "isbn" .
ex:Attribute rdfs:subClassOf rdf:Property .
"""
GRAPH = Graph().parse(data=ONTOLOGY, format="turtle")


def check(name, condition):
    """``condition``: a value or a zero-argument callable; an exception is a failure, with where it was raised."""
    where = None
    if callable(condition):
        try:
            condition = condition()
        except Exception as exc:  # noqa: BLE001 — RED: an API the contract does not have yet
            frame = traceback.extract_tb(exc.__traceback__)[-1]
            where = f"{type(exc).__name__}: {exc} @ {os.path.relpath(frame.filename, REPO)}:{frame.lineno}"
            condition = False
    CHECKS.append(bool(condition))
    if not condition:
        FAILED.append((name, where))
    if not QUIET[0]:
        print(f"{'ok  ' if condition else 'FAIL'} {name}" + (f"\n     {where}" if where else ""))


# --- fixtures ----------------------------------------------------------------------------------------------------

class Script:
    """A scripted model: replies in order (the last one repeats); a callable gets the payload; records the calls."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def invoke(self, messages):
        self.calls.append(copy.deepcopy(messages))
        reply = self.replies[min(len(self.calls), len(self.replies)) - 1]
        if callable(reply):
            reply = reply(sent(messages))
        return reply if isinstance(reply, str) else json.dumps(reply)


def sent(messages):
    return json.loads(messages[1]["content"][len("INPUT\n"):])


class Case:
    """One constraint C1 over the context-retrieval ontology: its linking, target selection, grounding input and Initial
    Context (``budget``: the retrieval's limits, to make it truncate)."""

    def __init__(self, text, *terms, focus=None, budget=None, requirement=None, configured_terms=()):
        self.text = text
        self.linking = linking(text, *terms)
        if focus is None:
            self.selection = constraint_target_selection("C1", select_target(self.linking, scope_text=text,
                                                                             model=Model(pick("T1"))))
            self.configured = []
        else:
            kind, uri = focus
            target = configured("target", uri)
            self.selection = constraint_target_selection("C1", select_target(
                self.linking, scope_text=text, model=None, configured_terms=[target], configured_target_kind=kind))
            self.configured = [target]
        self.configured = [*self.configured, *configured_terms]
        self.constraint = {"constraint_id": "C1", "source_requirement": requirement or text, "text": text,
                           "logical_operator": None}
        self.input = build_constraint_grounding_input(constraint=self.constraint, linking_result=self.linking,
                                                      target_selection=self.selection,
                                                      configured_terms=self.configured)
        seed, seeds, _ = retrieval_anchors(self.constraint, self.linking, self.selection, self.configured)
        self.context = retrieve_constraint_context(context_seed=seed, configured_seeds=seeds, graph=GRAPH,
                                                   target_selection=self.selection, **(budget or {})).context

    def evidence(self, context=None):
        return grounder.grounding_evidence(context or self.context)

    def ground(self, *replies, context=None, final=False, **kwargs):
        model = Script(*replies)
        execution = grounder.ground_constraint(self.input, model=model, evidence=self.evidence(context),
                                               final_attempt=final, **kwargs)
        return execution, model


def ref_of(payload, iri):
    for item in [*payload["authorized_terms"], *payload["evidence"]["entities"]]:
        if item.get("uri", item.get("iri")) == iri:
            return item["ref"]
    raise KeyError(iri)


def fact_of(payload, kind, subject_iri=None):
    subject = ref_of(payload, subject_iri) if subject_iri else None
    return next(f["fact_id"] for f in payload["evidence"]["facts"]
                if f["kind"] == kind and (subject is None or f["subject"] == subject))


def ask(question, *iris, detail="what this term is decides the reading"):
    return lambda p: {"status": "RETRIEVE_MORE_CONTEXT", "question": question,
                      "term_refs": [ref_of(p, EX + i) for i in iris], "detail": detail}


def status(execution):
    return execution.outcome["status"] if execution.outcome else f"error:{execution.error['type']}"


def request(execution):
    return (execution.outcome or {}).get("retrieval_request") or {}


def expand(case, execution, context=None, round_=1):
    """The real expansion of the execution's request (none: the context unchanged, nothing new)."""
    if not request(execution):
        return context or case.context, {"new_fact_ids": [], "new_entity_iris": [], "no_new_evidence": True}
    return context_expansion.expand_context(GRAPH, context or case.context, request(execution), REGISTRY, round=round_)


def card(prop, low=None, high=None, extra=None):
    return lambda p: {"status": "GROUNDED", "expression": {
        "kind": "CARDINALITY", "path": [{"property": ref_of(p, EX + prop), "inverse": False}],
        **({"min_count": low} if low is not None else {}), **({"max_count": high} if high is not None else {}),
        **(extra or {})}}


BOOK = ("Book", "CLASS", EX + "Book", CLASS)
TITLE_TEXT = "Every Book must have exactly one title."
AUTHOR_TEXT = "Every Book must have an author."


def book_title(**kwargs):
    return Case(TITLE_TEXT, term("Book", "CLASS", EX + "Book", CLASS),
                term("title", "PROPERTY", EX + "title", DATATYPE), **kwargs)


def book_author(**kwargs):
    return Case(AUTHOR_TEXT, term("Book", "CLASS", EX + "Book", CLASS),
                term("author", "PROPERTY", EX + "author", OBJECT), **kwargs)


# --- A: useful targeted retrieval ---------------------------------------------------------------------------------

def group_a():
    # A1 role: ex:isbn is typed only by a non-standard class (ex:Attribute): the Linker's catalog says "undeclared"
    # and the evidence "Unknown" — the one case where the input does not give an authorized term's role.
    case = Case("Every Book must have an isbn.", term("Book", "CLASS", EX + "Book", CLASS),
                term("isbn", "PROPERTY", EX + "isbn", ["undeclared"]))
    execution, model = case.ground(ask("TERM_ROLE", "isbn"))
    req = request(execution)
    check("A1 TERM_ROLE about an authorized term whose role the evidence does not give: admitted as a structured "
          "RETRIEVE_MORE_CONTEXT (question, its term, code-derived needs/profiles/hops)",
          lambda: status(execution) == "RETRIEVE_MORE_CONTEXT" and req["question"] == "TERM_ROLE"
          and req["additional_anchor_iris"] == [EX + "isbn"] and req["context_needs"] == ["SCHEMA_STATUS"]
          and req["requested_max_hops"] == 1
          and tuple(req["context_profiles"]) == REGISTRY.context_profiles_for_needs(["SCHEMA_STATUS"]))
    expanded, record = expand(case, execution)
    new = [f for f in expanded["facts"] if f["fact_id"] in record["new_fact_ids"]]
    check("A1 the expansion returns the term's declared type (a TYPE fact about ex:isbn): new evidence",
          lambda: not record["no_new_evidence"] and any(f["kind"] == "TYPE" and f["subject"] == EX + "isbn"
                                                        for f in new))
    again, _ = case.ground(card("isbn", 1), context=expanded)
    check("A1 the role the context shows never overrides the Linker: ex:isbn (no property type from the Linker) is "
          "still no path property", lambda: status(again) == "error:invalid_reference")
    gap = {"status": "SEMANTIC_GAP", "gaps": [{"kind": "MISSING_TERM", "mention": "C1.M2", "phrase": None,
                                               "role": "property", "nominated": [],
                                               "detail": "the linked term has no property type"}]}
    again, _ = case.ground(gap, context=expanded)
    check("A1 the retrieved role is diagnostic: the Grounder decides SEMANTIC_GAP for the needed role (LinkRevision "
          "evidence), over old + new evidence", lambda: status(again) == "SEMANTIC_GAP")

    # A2 domain/range: a truncated Initial Context left out ex:author's range; DOMAIN_RANGE retrieves it.
    case = book_author(budget={"max_facts": 1})
    execution, _ = case.ground(ask("DOMAIN_RANGE", "author"))
    expanded, record = expand(case, execution)
    new = [f for f in expanded["facts"] if f["fact_id"] in record["new_fact_ids"]]
    check("A2 DOMAIN_RANGE about an authorized property: admitted (PROPERTY_SCHEMA, one hop), and the truncated "
          "context gains its RANGE fact",
          lambda: status(execution) == "RETRIEVE_MORE_CONTEXT" and request(execution)["context_needs"]
          == ["PROPERTY_SCHEMA"] and any(f["kind"] == "RANGE" and f["subject"] == EX + "author" for f in new))
    check("A2 the expansion appends: every earlier fact keeps its id and position",
          lambda: [f["fact_id"] for f in expanded["facts"]][:len(case.context["facts"])]
          == [f["fact_id"] for f in case.context["facts"]])

    # A3 the relation of two authorized terms: Book and Person (disjointness is not in the Initial Context).
    case = Case("No Book may be a Person.", term("Book", "CLASS", EX + "Book", CLASS),
                term("Person", "CLASS", EX + "Person", CLASS))
    execution, _ = case.ground(ask("RELATION_BETWEEN_TERMS", "Book", "Person"))
    expanded, record = expand(case, execution)
    new = [f for f in expanded["facts"] if f["fact_id"] in record["new_fact_ids"]]
    check("A3 RELATION_BETWEEN_TERMS over two authorized terms: admitted, and the expansion returns how they relate "
          "(DISJOINT_WITH)", lambda: status(execution) == "RETRIEVE_MORE_CONTEXT"
          and any(f["kind"] == "DISJOINT_WITH" for f in new))
    check("A3 HIERARCHY about an authorized class is admitted too (CLASS_HIERARCHY)",
          lambda: request(case.ground(ask("HIERARCHY", "Person"))[0])["context_needs"] == ["CLASS_HIERARCHY"])
    check("A the target is an authorized focus: a question about it is admitted (target context is evidence)",
          lambda: status(book_title().ground(ask("HIERARCHY", "Book"))[0]) == "RETRIEVE_MORE_CONTEXT")


# --- B: authority ---------------------------------------------------------------------------------------------------

def group_b():
    case = book_title()
    payload = sent(case.ground(card("title", 1, 1))[1].calls[0])
    subtitle = ref_of(payload, EX + "subtitle")
    execution, _ = case.ground({"status": "GROUNDED", "expression": {
        "kind": "CARDINALITY", "path": [{"property": subtitle, "inverse": False}], "min_count": 1}})
    check("B1 an unlinked property the context describes (X ref) never enters the condition: unauthorized_term",
          status(execution) == "error:unauthorized_term" and subtitle.startswith("X"))
    execution, _ = case.ground({"status": "GROUNDED", "expression": {
        "kind": "CARDINALITY", "path": [{"property": EX + "subtitle", "inverse": False}], "min_count": 1}})
    check("B1 nor by its URI", status(execution) == "error:unauthorized_term")
    # After an expansion: ex:wrote reached through owl:inverseOf is still evidence only.
    author = book_author()
    first, _ = author.ground(ask("DOMAIN_RANGE", "author"))
    expanded, _ = expand(author, first)
    wrote = lambda p: {"status": "GROUNDED", "expression": {  # noqa: E731
        "kind": "CARDINALITY", "path": [{"property": ref_of(p, EX + "wrote"), "inverse": True}], "min_count": 1}}
    check("B1 a property first seen in an expansion (ex:wrote, via INVERSE_OF) is evidence only: unauthorized_term",
          lambda: status(author.ground(wrote, context=expanded)[0]) == "error:unauthorized_term")
    genre = ref_of(payload, EX + "Genre")
    execution, _ = case.ground({"status": "GROUNDED", "expression": {
        "kind": "VALUE_TYPE", "path": [{"property": ref_of(payload, EX + "title"), "inverse": False}],
        "class": genre}})
    check("B2 an unlinked class the context describes never becomes a VALUE_TYPE class",
          status(execution) == "error:unauthorized_term" and genre.startswith("X"))

    # B3 a configured target's neighbour: ex:Book is the focus (configured), ex:subtitle a neighbour.
    target = Case("Every record must have exactly one title.", term("title", "PROPERTY", EX + "title", DATATYPE),
                  focus=("CLASS", EX + "Book"))
    payload = sent(target.ground(card("title", 1, 1))[1].calls[0])
    focus_ref = ref_of(payload, EX + "Book")
    check("B3 the target context names the focus's neighbours (ex:subtitle has domain Book) as evidence only",
          ref_of(payload, EX + "subtitle").startswith("X"))
    execution, _ = target.ground(lambda p: {"status": "GROUNDED", "expression": {
        "kind": "CARDINALITY", "path": [{"property": ref_of(p, EX + "subtitle"), "inverse": False}], "min_count": 1}})
    check("B3 a target-context neighbour is no condition term: unauthorized_term",
          status(execution) == "error:unauthorized_term")
    execution, _ = target.ground(lambda p: {"status": "GROUNDED", "expression": {
        "kind": "VALUE_TYPE", "path": [], "class": focus_ref}})
    check("B3 the focus itself (authorized as the focus only) is no condition class",
          status(execution) == "error:unauthorized_term")

    # B4 an inherited-scope focus (R.M1's link): its neighbours are evidence only.
    check("B4 a scope-context neighbour is no condition term (inherited-scope focus)", scope_neighbour_refused)

    # B5 a context fact justifies a gap without authorizing the replacement.
    wrong = Case("Every Book must have exactly one title.", term("Book", "CLASS", EX + "Book", CLASS),
                 term("title", "PROPERTY", EX + "Genre", CLASS))
    gap = lambda p: {"status": "SEMANTIC_GAP", "gaps": [{  # noqa: E731
        "kind": "MISSING_TERM", "mention": "C1.M2", "phrase": None, "role": "property",
        "nominated": [ref_of(p, EX + "title")] if EX + "title" in [e["iri"] for e in p["evidence"]["entities"]]
        else [], "detail": "the linked term is a class (the evidence says Class); the constraint needs a property"}]}
    execution, model = wrong.ground(gap)
    terms = sent(model.calls[0])["authorized_terms"]
    check("B5 the context shows the linked term is a Class (kind in the input): a SEMANTIC_GAP MISSING_TERM with the "
          "role the constraint needs is admitted; no meaning, no new authorized term",
          lambda: status(execution) == "SEMANTIC_GAP" and execution.outcome["semantic_constraint"] is None
          and next(t for t in terms if t["uri"] == EX + "Genre")["kind"] == "Class"
          and all(t["uri"] != EX + "title" for t in terms))


def scope_neighbour_refused():
    import tests.unit.understanding.test_target_scope_selection as ts  # the fixture: a Film requirement whose scope R.M1 is linked
    cs, state = ts.linked(ts.FILM, ts.FILM_CONSTRAINTS)
    si = ts.selection_input(cs, state, "C1")
    record = ts.record_of("C1", ts.run_select(si, model=None))
    value = build_constraint_grounding_input(constraint=cs["C1"], linking_result=si.linking_result,
                                             target_selection=record, configured_terms=[])
    focus = record["selection"]["target"]["uri"]
    neighbour = {"iri": ts.EX + "neighbour", "qname": "ex:neighbour", "kind": "DatatypeProperty", "labels": [],
                 "comments": [], "definitions": []}
    evidence = {"entities": [{"iri": focus, "qname": "ex:Film", "kind": "Class", "labels": [], "comments": [],
                              "definitions": []}, neighbour],
                "facts": [{"fact_id": "C1.F1", "kind": "DOMAIN", "subject": ts.EX + "neighbour",
                           "predicate": "http://www.w3.org/2000/01/rdf-schema#domain", "object": focus,
                           "expression": None}]}
    model = Script(lambda p: {"status": "GROUNDED", "expression": {
        "kind": "CARDINALITY", "path": [{"property": ref_of(p, ts.EX + "neighbour"), "inverse": False}],
        "min_count": 1}})
    execution = grounder.ground_constraint(value, model=model, evidence=evidence)
    origin = sent(model.calls[0])["focus"]["ref"] is None
    return origin and status(execution) == "error:unauthorized_term"


# --- C: what context cannot solve -----------------------------------------------------------------------------------

def group_c():
    missing = Case("Every Book must have exactly one publisher.", term("Book", "CLASS", EX + "Book", CLASS),
                   term("publisher", "PROPERTY", None))
    execution, model = missing.ground({"status": "RETRIEVE_MORE_CONTEXT", "question": "FIND_PROPERTY",
                                       "term_refs": ["A1"], "detail": "find the property for the publisher"},
                                      {"status": "SEMANTIC_GAP", "gaps": [{
                                          "kind": "MISSING_TERM", "mention": "C1.M2", "phrase": None,
                                          "role": "property", "nominated": [], "detail": "no authorized term"}]})
    case = book_title()
    check("C1 a missing term is no context question: a request to find a property is refused (invalid_schema) and "
          "the retry's SEMANTIC_GAP is the outcome (2 calls, no retrieval)",
          lambda: status(execution) == "SEMANTIC_GAP" and len(model.calls) == 2
          and "MISSING_TERM" in model.calls[1][-1]["content"])
    execution, _ = case.ground({"status": "RETRIEVE_MORE_CONTEXT", "anchor_refs": ["A1"], "max_hops": 2,
                                "reason_code": "missing_path_context", "context_needs": ["PATH_CONTEXT"],
                                "detail": "need a property linking the book to its publisher"})
    check("C1 the pre-free-form request (anchors, hops, needs) is no longer an outcome: invalid_schema",
          lambda: status(execution) == "error:invalid_schema")
    payload = sent(case.ground(card("title", 1, 1))[1].calls[0])
    execution, _ = case.ground({"status": "RETRIEVE_MORE_CONTEXT", "question": "DOMAIN_RANGE",
                                "term_refs": [ref_of(payload, EX + "subtitle")], "detail": "is this the publisher?"})
    check("C1 a question about an evidence-only X ref is refused: context answers questions about authorized terms",
          lambda: status(execution) == "error:invalid_reference")
    final, _ = case.ground(ask("DOMAIN_RANGE", "title"), final=True)
    check("C1 on the final attempt RETRIEVE_MORE_CONTEXT is no outcome", status(final) == "error:invalid_schema")

    values = Case("Every Book must have more pages than required.",
                  term("Book", "CLASS", EX + "Book", CLASS), term("pages", "PROPERTY", EX + "title", DATATYPE))
    execution, _ = values.ground(lambda p: {"status": "GROUNDED", "expression": {
        "kind": "COMPARISON", "path": [{"property": ref_of(p, EX + "title"), "inverse": False,
                                        "fact_ids": [p["evidence"]["facts"][0]["fact_id"]]}],
        "operator": ">", "literal": {"text": "100", "datatype": "INTEGER"}}})
    check("C2 a missing value is never taken from context: a threshold the constraint does not write is refused "
          "(invalid_literal), citing a fact or not", status(execution) == "error:invalid_literal")

    direct = Case("Every Book must have a title whose length is the sum of its pages.",
                  term("Book", "CLASS", EX + "Book", CLASS), term("title", "PROPERTY", EX + "title", DATATYPE))
    execution, model = direct.ground(lambda p: {"status": "DIRECT_SYNTHESIS_REQUIRED",
                                                "reason_code": "unsupported_semantics",
                                                "unrepresentable": {"feature": "AGGREGATE", "phrase": "the sum of"},
                                                "detail": "an aggregate", "expression": {
                                                    "kind": "COMPLEX_CONDITION", "condition": "the title length is "
                                                    "the sum of the pages", "mentioned_properties": [
                                                        ref_of(p, EX + "title")]}})
    check("C3 unrepresentable semantics is DIRECT on the first call, with no retrieval",
          status(execution) == "DIRECT_SYNTHESIS_REQUIRED" and len(model.calls) == 1)
    permission = Case("Every Book may have a title.", term("Book", "CLASS", EX + "Book", CLASS),
                      term("title", "PROPERTY", EX + "title", DATATYPE))
    execution, model = permission.ground({"status": "NO_CONSTRAINT", "reason_code": "PERMISSION_ONLY",
                                          "phrase": "may have a title", "detail": "a permission"})
    check("C4 a pure permission is NO_CONSTRAINT on the first call, with no retrieval",
          status(execution) == "NO_CONSTRAINT" and len(model.calls) == 1)


# --- D: loop prevention (the orchestrator) ------------------------------------------------------------------------

S13_TERMS = s.TERMS + """ex:author owl:inverseOf ex:wrote .
ex:wrote a owl:ObjectProperty ; rdfs:label "wrote" .
ex:Book owl:disjointWith ex:Loan .
"""
S13_ONTOLOGY = s.PREFIXES + S13_TERMS


def run_question(question, *names, detail="the reading depends on it"):
    return lambda cid: (lambda m: {"status": "RETRIEVE_MORE_CONTEXT", "question": question,
                                   "term_refs": [s.ref(m, s.EX + n) for n in names], "detail": detail})


def outcomes(run):
    return [e["outcome"] for e in run.events("expand_grounding_context")]


def group_d():
    core = s.CORE["ground"]
    run = s.Run(s.CORE, grounder=[run_question("DOMAIN_RANGE", "author")("C1"), core("C1"), core("C1")],
                ontology=S13_ONTOLOGY)
    result = run.go()
    check("D a useful request: expanded once (INVERSE_OF is new evidence), grounded on the next attempt, emitted",
          lambda: outcomes(run) == ["expanded"] and run.calls("grounder") == 2 and result.valid
          and "Final attempt" not in s.prompt(run.models["grounder"].calls[1]))

    run = s.Run(s.CORE, grounder=[run_question("DOMAIN_RANGE", "author")("C1"),
                                  run_question("DOMAIN_RANGE", "author")("C1"), core("C1")], ontology=S13_ONTOLOGY)
    run.go()
    check("D1 the identical request again: not executed twice; the next attempt is final",
          lambda: outcomes(run) == ["expanded", "final_attempt"] and run.calls("grounder") == 3
          and "Final attempt" in s.prompt(run.models["grounder"].calls[2]))

    run = s.Run(s.CORE, grounder=[run_question("RELATION_BETWEEN_TERMS", "author", "Book")("C1"),
                                  run_question("RELATION_BETWEEN_TERMS", "Book", "author", "Book",
                                               detail="worded otherwise")("C1"), core("C1")], ontology=S13_ONTOLOGY)
    run.go()
    check("D2 an equivalent request (refs reordered, repeated, other detail) is the same retrieval: not executed twice",
          lambda: outcomes(run) == ["expanded", "final_attempt"] and run.calls("grounder") == 3)

    run = s.Run(s.CORE, grounder=[run_question("HIERARCHY", "Book")("C1"), core("C1")], ontology=s.ONTOLOGY)
    run.go()
    check("D3 a request that brings no new evidence ends the expansion: one round, the next attempt is final (no "
          "second request is executed)",
          lambda: outcomes(run) == ["expanded"] and run.calls("grounder") == 2
          and "Final attempt" in s.prompt(run.models["grounder"].calls[1]))
    expansion = (run.state["ontology_contexts"][0].get("expansions") or [{"request": {}}])[0]
    check("D3 the expansion record keeps the question, its terms and that nothing new came back",
          lambda: expansion["request"]["question"] == "HIERARCHY"
          and expansion["request"]["additional_anchor_iris"] == [s.BOOK] and expansion["no_new_evidence"] is True)

    run = s.Run(s.CORE, grounder=[run_question("DOMAIN_RANGE", "author")("C1"),
                                  run_question("HIERARCHY", "Book")("C1"),
                                  run_question("RELATION_BETWEEN_TERMS", "Book", "author")("C1"), core("C1")],
                ontology=S13_ONTOLOGY + "ex:Book rdfs:subClassOf ex:Work .\nex:Work a owl:Class .\n"
                                        "ex:Work rdfs:subClassOf ex:Thing .\nex:Thing rdfs:subClassOf ex:Entity .\n")
    run.go()
    check("D4 + D5 two different legitimate questions within the 2 grounding rounds are both expanded; a third is "
          "past the limit: the next attempt is final",
          lambda: outcomes(run)[:2] == ["expanded", "expanded"] and outcomes(run)[2:] == ["final_attempt"]
          and "Final attempt" in s.prompt(run.models["grounder"].calls[-1]))

    run = s.Run(s.CORE, grounder=[run_question("HIERARCHY", "Book")("C1"),
                                  run_question("DOMAIN_RANGE", "author")("C1"),
                                  run_question("DOMAIN_RANGE", "author")("C1")], ontology=s.ONTOLOGY)
    run.go()
    check("D6 a final attempt that still asks is refused (with its one retry): the constraint stops, no loop",
          lambda: outcomes(run) == ["expanded"] and run.calls("grounder") == 3
          and [f["constraint_id"] for f in run.details["operational_failures"]] == ["C1"])


# --- E: stale context -------------------------------------------------------------------------------------------------

def _state():
    import tests.unit.understanding.test_grounder_contract_followup as f
    state = f.closed_state()
    state["ontology_contexts"] = [{"constraint_id": cid} for cid in ("C1", "C2", "C3", "C4")]
    state["context_rounds"] = {"GROUNDING": {"C1": 1, "C2": 1}}
    state["context_request_fingerprints"] = {"GROUNDING": {"C1": ["x"], "C2": ["y"]}}
    state["context_final_attempts"] = {"GROUNDING": ["C1"]}
    state["semantic_groundings"] = [{"constraint_id": cid, "status": "GROUNDED"} for cid in ("C1", "C2", "C3")]
    return f, state


def contexts(state):
    return {c["constraint_id"] for c in state.get("ontology_contexts") or []}


def group_e():
    f, state = _state()
    after = f.changed(state, "C1", "C1.M2", EX + "label")
    check("E1 a supporting local link revised to another URI: the constraint's context is dropped (rebuilt from the "
          "new link), with its loop bookkeeping (rounds, requests, final attempt)",
          lambda: "C1" not in contexts(after) and "C1" not in after["context_rounds"]["GROUNDING"]
          and "C1" not in after["context_request_fingerprints"]["GROUNDING"]
          and "C1" not in after["context_final_attempts"]["GROUNDING"])
    after = f.changed(state, "C1", "C1.M2", None)
    check("E2 link -> no_link: the context is dropped", lambda: "C1" not in contexts(after))
    after = f.changed(state, "C2", "C2.M2", f.EX + "mass")
    check("E3 the same URI under a new link: the context is dropped (its anchors cite the old link id)",
          lambda: "C2" not in contexts(after))
    check("E4 an unrelated link (another constraint, no dependency) leaves this constraint's context and rounds",
          lambda: "C3" in contexts(after) and after["context_rounds"]["GROUNDING"].get("C1") == 1)
    # The grounder refuses a context whose anchors are not the current linking's / selection's.
    case = book_title()
    other = Case(TITLE_TEXT, term("Book", "CLASS", EX + "Book", CLASS),
                 term("title", "PROPERTY", EX + "subtitle", DATATYPE))
    agent = SemanticGrounderAgent(_Runner())
    view = {"constraints": [case.constraint], "ontology_linking_results": [case.linking],
            "ontology_target_selections": [case.selection], "ontology_contexts": [other.context]}
    check("E1 backstop: a context retrieved for another link is refused by the grounder (inconsistent_state)",
          lambda: agent(view)["semantic_grounding_error"]["type"] == "inconsistent_state")
    configured_target = Case(TITLE_TEXT, term("title", "PROPERTY", EX + "title", DATATYPE),
                             focus=("CLASS", EX + "Book"))
    moved = Case(TITLE_TEXT, term("title", "PROPERTY", EX + "title", DATATYPE), focus=("CLASS", EX + "Genre"))
    agent = SemanticGrounderAgent(_Runner([configured("target", EX + "Genre")]))
    view = {"constraints": [moved.constraint], "ontology_linking_results": [moved.linking],
            "ontology_target_selections": [moved.selection], "ontology_contexts": [configured_target.context]}
    check("E5 a context anchored on another target is refused (target change)",
          lambda: agent(view)["semantic_grounding_error"]["type"] == "inconsistent_state")
    update = system_module._invalidated(state, ["C2"], system_module._PIPELINE_RECORDS.index("ontology_linking_errors"))
    check("E5 a new target selection drops the constraint's context and loop bookkeeping",
          lambda: "C2" not in contexts(update) and "C2" not in update["context_rounds"]["GROUNDING"])
    check("E6 a scope link change follows the invalidation (characterized in test_target_scope_selection): "
          "dependents re-select, followed selections rebuild their context", scope_change_drops_context)


class _Runner:
    def __init__(self, configured_terms=()):
        self.configured_terms = tuple(configured_terms)

    def __call__(self, *args, **kwargs):  # never reached: the stale context is refused first
        raise AssertionError("the grounder ran over a stale context")


def scope_change_drops_context():
    import tests.unit.understanding.test_target_scope_selection as ts
    cs, state = ts.linked(ts.FILM, ts.FILM_CONSTRAINTS)
    selections = [ts.record_of(cid, ts.run_select(ts.selection_input(cs, state, cid), model=None))
                  for cid in sorted(cs)]
    current = {**state, "ontology_target_selections": [r for r in selections if isinstance(r, dict)],
               "ontology_contexts": [{"constraint_id": cid} for cid in sorted(cs)],
               "context_rounds": {"GROUNDING": {cid: 1 for cid in cs}}}
    inheriting = [r["constraint_id"] for r in current["ontology_target_selections"]
                  if any(i.startswith("L:R.") for i in r["selection"]["link_ids"])]
    moved = {**current, **system_module._scope_link_update(current, ts._revised_scope(state, ts.EX + "Person"))}
    same = {**current, **system_module._scope_link_update(current, ts._revised_scope(state, ts.EX + "Film"))}
    return bool(inheriting) and all(cid not in contexts(moved) and cid not in contexts(same)
                                    and cid not in moved["context_rounds"]["GROUNDING"] for cid in inheriting)


# --- N: no semantic invention ---------------------------------------------------------------------------------------

def group_n():
    case = book_title()
    payload = sent(case.ground(card("title", 1, 1))[1].calls[0])
    check("N the Initial Context gives ex:title's range (xsd:string) as a RANGE fact",
          any(f["kind"] == "RANGE" and f["subject"] == ref_of(payload, EX + "title")
              for f in payload["evidence"]["facts"]))
    title = ref_of(payload, EX + "title")
    path = [{"property": title, "inverse": False}]
    execution, _ = case.ground({"status": "GROUNDED", "expression": {"kind": "LOGICAL", "operator": "AND", "operands": [
        {"kind": "CARDINALITY", "path": path, "min_count": 1, "max_count": 1},
        {"kind": "VALUE_TYPE", "path": path, "datatype": "STRING"}]}})
    check("N1 'must have exactly one title' + range xsd:string: a DATATYPE STRING the constraint does not state is "
          "refused (unstated_semantics) — the property's own name is no datatype",
          status(execution) == "error:unstated_semantics")
    execution, _ = case.ground(card("title", 1, 1))
    check("N1 the cardinality alone is the faithful reading", status(execution) == "GROUNDED")
    stated = Case("Every Book must have exactly one title, given as a string.",
                  term("Book", "CLASS", EX + "Book", CLASS), term("title", "PROPERTY", EX + "title", DATATYPE))
    execution, _ = stated.ground(lambda p: {"status": "GROUNDED", "expression": {"kind": "LOGICAL", "operator": "AND",
                                                                                 "operands": [
        {"kind": "CARDINALITY", "path": [{"property": ref_of(p, EX + "title"), "inverse": False}], "min_count": 1,
         "max_count": 1},
        {"kind": "VALUE_TYPE", "path": [{"property": ref_of(p, EX + "title"), "inverse": False}],
         "datatype": "STRING"}]}})
    check("N1 a datatype the constraint states ('given as a string') stays admissible", status(execution) == "GROUNDED")
    dated = Case("Every Book must have one publication date.", term("Book", "CLASS", EX + "Book", CLASS),
                 term("publication date", "PROPERTY", EX + "title", DATATYPE))
    execution, _ = dated.ground(lambda p: {"status": "GROUNDED", "expression": {"kind": "LOGICAL", "operator": "AND",
                                                                                "operands": [
        {"kind": "CARDINALITY", "path": [{"property": ref_of(p, EX + "title"), "inverse": False}], "min_count": 1},
        {"kind": "VALUE_TYPE", "path": [{"property": ref_of(p, EX + "title"), "inverse": False}],
         "datatype": "DATE"}]}})
    check("N1 the same for any datatype: 'one publication date' states no DATE datatype (its words name the property)",
          status(execution) == "error:unstated_semantics")
    clarified = [{"constraint_id": "C1", "kind": "DATATYPE", "selector": {"mention_text": "title"},
                  "answer": {"datatype": "STRING"}}]
    execution, _ = case.ground({"status": "GROUNDED", "expression": {"kind": "LOGICAL", "operator": "AND", "operands": [
        {"kind": "CARDINALITY", "path": path, "min_count": 1, "max_count": 1},
        {"kind": "VALUE_TYPE", "path": path, "datatype": "STRING"}]}}, clarifications=clarified)
    check("N1 a person's DATATYPE clarification states the datatype the words do not (precedence)",
          status(execution) == "GROUNDED")
    author = book_author()
    execution, _ = author.ground(lambda p: {"status": "GROUNDED", "expression": {"kind": "LOGICAL", "operator": "AND",
                                                                                 "operands": [
        {"kind": "CARDINALITY", "path": [{"property": ref_of(p, EX + "author"), "inverse": False}], "min_count": 1},
        {"kind": "VALUE_TYPE", "path": [{"property": ref_of(p, EX + "author"), "inverse": False}],
         "class": ref_of(p, EX + "Person")}]}})
    check("N2 a range class (ex:Person, evidence only) never becomes a VALUE_TYPE class constraint",
          status(execution) == "error:unauthorized_term")
    execution, _ = author.ground(lambda p: {"status": "GROUNDED", "expression": {"kind": "LOGICAL", "operator": "AND",
                                                                                 "operands": [
        {"kind": "CARDINALITY", "path": [{"property": ref_of(p, EX + "author"), "inverse": False}], "min_count": 1},
        {"kind": "VALUE_TYPE", "path": [], "class": ref_of(p, EX + "Book")}]}})
    check("N2 the domain class (the focus) never becomes a class constraint either",
          status(execution) == "error:unauthorized_term")
    hierarchy = Case("Every Person must have an author.", term("Person", "CLASS", EX + "Person", CLASS),
                     term("author", "PROPERTY", EX + "author", OBJECT))
    execution, _ = hierarchy.ground(lambda p: {"status": "GROUNDED", "expression": {
        "kind": "VALUE_TYPE", "path": [{"property": ref_of(p, EX + "author"), "inverse": False}],
        "class": ref_of(p, EX + "Agent")}})
    check("N3 a superclass from the hierarchy (ex:Agent) is evidence only: never a condition class",
          status(execution) == "error:unauthorized_term")


# --- P: provenance, references, prompt --------------------------------------------------------------------------------

def group_p():
    case = book_title()
    execution, _ = case.ground({"status": "RETRIEVE_MORE_CONTEXT", "question": "DOMAIN_RANGE", "term_refs": ["X999"],
                                "detail": "?"})
    check("P1 a ref not in the input (X999) is refused", status(execution) == "error:invalid_reference")
    execution, _ = case.ground(card("title", 1, 1, extra={"fact_ids": ["C1.F999"]}))
    check("P1 a fact id not in the input is refused (invalid_fact_reference)",
          status(execution) == "error:invalid_fact_reference")
    execution, _ = case.ground(ask("TERM_ROLE", "title"))
    check("P2 a question the input already answers (TERM_ROLE of a term whose kind is given) is refused "
          "(inadmissible_outcome)", status(execution) == "error:inadmissible_outcome")
    execution, _ = case.ground(ask("DOMAIN_RANGE", "Book"))
    check("P2 DOMAIN_RANGE about a class is refused (inadmissible_outcome)",
          status(execution) == "error:inadmissible_outcome")
    execution, _ = case.ground(ask("RELATION_BETWEEN_TERMS", "title"))
    check("P2 RELATION_BETWEEN_TERMS needs two terms (inadmissible_outcome)",
          status(execution) == "error:inadmissible_outcome")
    execution, _ = case.ground(lambda p: {"status": "RETRIEVE_MORE_CONTEXT", "question": "DOMAIN_RANGE",
                                          "term_refs": [ref_of(p, EX + "title")]})
    check("P2 a request says why it matters (detail required)", status(execution) == "error:invalid_schema")
    many = Case("Every Book must have a title, a subtitle, an author, a genre and an isbn.",
                term("Book", "CLASS", EX + "Book", CLASS), term("title", "PROPERTY", EX + "title", DATATYPE),
                term("subtitle", "PROPERTY", EX + "subtitle", DATATYPE),
                term("author", "PROPERTY", EX + "author", OBJECT), term("genre", "PROPERTY", EX + "genre", OBJECT),
                term("isbn", "PROPERTY", EX + "isbn", DATATYPE))
    execution, _ = many.ground(ask("HIERARCHY", "title", "subtitle", "author", "genre", "isbn"))
    check("P2 an unbounded request (more than four terms) is refused (inadmissible_outcome)",
          status(execution) == "error:inadmissible_outcome")

    # Provenance: which expansion facts a decision used.
    author = book_author()
    first, _ = author.ground(ask("DOMAIN_RANGE", "author"))
    expanded, record = expand(author, first)
    inverse = next(f["fact_id"] for f in expanded["facts"] if f["fact_id"] in record["new_fact_ids"]
                   and f["kind"] == "INVERSE_OF")
    again, _ = author.ground(card("author", 1, extra={"fact_ids": [inverse]}), context=expanded)
    use = context_expansion.context_use(again.outcome, expanded)
    check("P3 context use: the decision cites a fact the expansion brought; the record names the round, the question "
          "and the cited expansion facts (material), not every fact the context holds",
          lambda: use["material"] is True and use["expansions"][0]["round"] == 1
          and use["expansions"][0]["question"] == "DOMAIN_RANGE"
          and use["expansions"][0]["cited_fact_ids"] == [inverse]
          and set(use["cited_fact_ids"]) == {inverse})
    plain, _ = author.ground(card("author", 1), context=expanded)
    use = context_expansion.context_use(plain.outcome, expanded)
    check("P3 an expansion the decision does not cite is recorded as not material",
          lambda: use["material"] is False and use["expansions"][0]["cited_fact_ids"] == [])
    run = s.Run(s.CORE, grounder=[run_question("DOMAIN_RANGE", "author")("C1"), s.CORE["ground"]("C1")],
                ontology=S13_ONTOLOGY)
    run.go()
    grounding = run.state["semantic_groundings"][0]
    check("P4 the grounding records its context use (expansions seen, cited facts, material or not)",
          lambda: grounding["context_use"]["expansions"][0]["question"] == "DOMAIN_RANGE"
          and grounding["context_use"]["material"] is False)
    plain = s.Run(s.CORE, ontology=S13_ONTOLOGY)
    plain.go()
    check("P4 a grounding without expansions carries no context use", "context_use" not in plain.state[
        "semantic_groundings"][0])
    prompt = grounder.SEMANTIC_GROUNDER_INSTRUCTIONS
    check("P5 prompt /7: RETRIEVE_MORE_CONTEXT is a question about A refs, never to find a term; context is evidence "
          "only; no unstated constraint from ontology facts",
          # bumped the prompt to /8 (Direct admission), to /9 (the completeness IRI_NODE item); the
          # rules below are unchanged in both.
          grounder.SEMANTIC_GROUNDER_PROMPT_VERSION == "ontology-semantic-grounder-prompt/9"
          and '"question"' in prompt and '"term_refs"' in prompt and "anchor_refs" not in prompt
          and all(q in prompt for q in grounder.CONTEXT_QUESTIONS) and "MISSING_TERM" in prompt)
    for phrase in ("Never to find a property, class or value you do not have",
                   "Never for something the constraint cannot express", "never twice", "evidence only",
                   "states no datatype", "decide."):
        check(f'P5 the prompt states the rule:{phrase!r}',
              lambda p=phrase: p in grounder.SEMANTIC_GROUNDER_INSTRUCTIONS)
    check("P5 the reader's questions are the documented four",
          lambda: grounder.CONTEXT_QUESTIONS == ("TERM_ROLE", "DOMAIN_RANGE", "HIERARCHY", "RELATION_BETWEEN_TERMS"))


# --- Q: the on-demand consultation asks the same questions, about authorized terms only -------------------------

def port():
    from text2shacl.understanding.context.consultation import ContextPort
    return ContextPort(lambda: GRAPH, execution_id="run-q",
                       ontology_ref={"snapshot_id": "run-local:run-q", "filename": "ontology.ttl", "format": None})


def consult(request_type, **parameters):
    """A CONTEXT_REQUEST reply; a parameter value may be a function of the payload (refs as the prompt shows them)."""
    return lambda p: {"status": "CONTEXT_REQUEST", "request_type": request_type, "purpose": "to read it",
                      "parameters": {k: v(p) if callable(v) else v for k, v in parameters.items()}}


def refs_of(*names):
    return lambda p: [ref_of(p, EX + n) for n in names]


def offered(model):
    # CO-G: the Grounder's offer is the signature catalog, read back by the test helper.
    return context_catalog_view.offer_of(model.calls[0])


def group_q():
    gap = lambda mention: {"status": "SEMANTIC_GAP", "gaps": [{  # noqa: E731
        "kind": "MISSING_TERM", "mention": mention, "phrase": None, "role": "property", "nominated": [],
        "detail": "no authorized term"}]}
    case = book_title()
    q = port()
    execution, model = case.ground(consult("get_property_structure", property_uris=refs_of("title"),
                                           include=["domain", "range"]), card("title", 1, 1), context_port=q)
    check("Q-A1 DOMAIN_RANGE (get_property_structure) about an authorized property: executed, then the decision",
          lambda: status(execution) == "GROUNDED" and len(q.calls) == 1 and q.calls[0]["status"] == "success")
    check("Q-P the call record names its question and its authorized anchors (refs), never a discovered term",
          lambda: q.calls[0]["question"] == "DOMAIN_RANGE" and q.calls[0]["anchor_refs"] == [ref_of(sent(
              model.calls[0]), EX + "title")])
    check("Q the offer: only operations that ask a question (no open neighbourhood exploration)",
          lambda: {f["request_type"] for f in offered(model)["operations"]}
          == set(grounder.CONSULTATION_QUESTIONS) and "get_neighborhood" not in grounder.CONSULTATION_QUESTIONS)
    isbn = Case("Every Book must have an isbn.", term("Book", "CLASS", EX + "Book", CLASS),
                term("isbn", "PROPERTY", EX + "isbn", ["undeclared"]))
    q = port()
    execution, _ = isbn.ground(consult("describe_entities", entity_uris=refs_of("isbn")), gap("C1.M2"), context_port=q)
    check("Q-A2 TERM_ROLE (describe_entities) about an authorized term whose role the input does not give: executed",
          lambda: len(q.calls) == 1 and status(execution) == "SEMANTIC_GAP")
    q = port()
    execution, _ = case.ground(consult("describe_entities", entity_uris=refs_of("title")), card("title", 1, 1),
                               context_port=q)
    check("Q-A2 TERM_ROLE of a term whose role the input gives: refused, nothing executed, the decision follows",
          lambda: q.calls == [] and status(execution) == "GROUNDED")
    pair = Case("No Book may be a Person.", term("Book", "CLASS", EX + "Book", CLASS),
                term("Person", "CLASS", EX + "Person", CLASS))
    q = port()
    pair.ground(consult("find_connections", source_uris=refs_of("Book"), target_uris=refs_of("Person")),
                {"status": "NO_CONSTRAINT", "reason_code": "PERMISSION_ONLY", "phrase": "may be", "detail": "x"},
                context_port=q)
    check("Q-A3 RELATION_BETWEEN_TERMS (find_connections) between two authorized terms: executed",
          lambda: len(q.calls) == 1 and q.calls[0]["question"] == "RELATION_BETWEEN_TERMS")
    q = port()
    pair.ground(consult("find_connections", source_uris=refs_of("Book"), target_uris=refs_of("Book")),
                {"status": "NO_CONSTRAINT", "reason_code": "PERMISSION_ONLY", "phrase": "may be", "detail": "x"},
                context_port=q)
    check("Q-A3 a relation needs two distinct terms: refused", lambda: q.calls == [])

    missing = Case("Every Book must have exactly one manufacturer.", term("Book", "CLASS", EX + "Book", CLASS),
                   term("manufacturer", "PROPERTY", None))
    for name, parameters in (
            ("B1 the raw missing phrase", {"entity_uris": ["manufacturer"]}),
            ("B2 a raw URI", {"entity_uris": [EX + "manufacturer"]}),
            ("B3 an evidence-only X ref", {"entity_uris": lambda p: [ref_of(p, EX + "subtitle")]}),
            ("B4 a raw ontology label", {"entity_uris": ["subtitle"]})):
        q = port()
        execution, model = missing.ground(consult("describe_entities", **parameters), gap("C1.M2"), context_port=q)
        check(f"Q-{name} as a query anchor: refused, nothing executed; the decision is the SEMANTIC_GAP",
              lambda q=q, e=execution: q.calls == [] and status(e) == "SEMANTIC_GAP")
    q = port()
    execution, model = missing.ground(consult("get_neighborhood", entity_uris=refs_of("Book"), direction="both"),
                                      gap("C1.M2"), context_port=q)
    check("Q-C1 a missing term: a neighbourhood search around the authorized focus is refused (no such question), "
          "nothing executed; the outcome is SEMANTIC_GAP MISSING_TERM",
          lambda: q.calls == [] and status(execution) == "SEMANTIC_GAP"
          and "Final attempt" in model.calls[1][0]["content"])
    q = port()
    execution, _ = missing.ground(consult("get_hierarchy", entity_uris=refs_of("subtitle"), hierarchy_kind="property"),
                                  gap("C1.M2"), context_port=q)
    check("Q-C1 a search through an evidence entity (X) for the missing term: refused", lambda: q.calls == [])
    q = port()
    execution, _ = missing.ground(lambda p: {**consult("describe_entities", entity_uris=refs_of("Book"))(p),
                                             "purpose": f"find the ontology property for manufacturer {EX}maker"},
                                  gap("C1.M2"), context_port=q)
    check("Q-B7 purpose (free text) never adds an anchor or a URI: the query's scope is its validated refs only "
          "(describe_entities of an authorized term whose role is known: refused, nothing executed)",
          lambda: q.calls == [])
    q = port()
    execution, _ = case.ground(consult("get_property_structure", property_uris=refs_of("title"),
                                       include=["domain"]), card("title", 1, 1), context_port=q)
    check("Q-B7 a legitimate call's parameters are exactly its refs' URIs (purpose is not read for scope)",
          lambda: q.calls[0]["parameters"]["property_uris"] == [EX + "title"])
    q = port()
    case.ground(lambda p: {**consult("get_property_structure", property_uris=refs_of("title"), include=["domain"])(p),
                           "purpose": f"also look at {EX}subtitle and X1, the manufacturer property"},
                card("title", 1, 1), context_port=q)
    check("Q-B7 a URI, a ref or a phrase written in purpose adds no anchor: the call still names only ex:title",
          lambda: q.calls[0]["parameters"]["property_uris"] == [EX + "title"] and len(q.calls[0]["anchor_refs"]) == 1)

    hierarchy = Case("Every Person must have an author.", term("Person", "CLASS", EX + "Person", CLASS),
                     term("author", "PROPERTY", EX + "author", OBJECT))
    q = port()
    execution, model = hierarchy.ground(
        consult("get_hierarchy", entity_uris=refs_of("Person"), hierarchy_kind="class", direction="up"),
        lambda p: {"status": "GROUNDED", "expression": {
            "kind": "VALUE_TYPE", "path": [{"property": ref_of(p, EX + "author"), "inverse": False}],
            "class": EX + "Agent"}}, context_port=q)
    check("Q-B5 a legitimate query's result (ex:Agent, a superclass) stays evidence only: never a condition class",
          lambda: len(q.calls) == 1 and status(execution) == "error:unauthorized_term")
    q = port()

    def nominate_discovered(p):
        return {"status": "SEMANTIC_GAP", "gaps": [{"kind": "MISSING_TERM", "mention": None, "phrase": "Person",
                                                    "role": "class", "nominated": ["X99"], "detail": "x"}]}
    execution, _ = hierarchy.ground(consult("get_hierarchy", entity_uris=refs_of("Person"), hierarchy_kind="class",
                                            direction="up"), nominate_discovered, context_port=q)
    check("Q-B8 a term a query discovered is no nomination for the Linker (nominated keeps payload evidence only)",
          lambda: execution.outcome is None or all(g["nominated"] == [] for g in execution.outcome["gaps"]))

    wrong = Case("Every Book must have exactly one title.", term("Book", "CLASS", EX + "Book", CLASS),
                 term("title", "PROPERTY", EX + "Genre", CLASS))
    q = port()
    execution, _ = wrong.ground(consult("get_property_structure", property_uris=refs_of("Genre")), gap("C1.M2"),
                                context_port=q)
    check("Q-C2 a wrong active link (a class for a property) is no DOMAIN_RANGE subject: refused; the outcome is the "
          "gap for LinkRevision", lambda: q.calls == [] and status(execution) == "SEMANTIC_GAP")
    target = Case("Every record must have exactly one title.", term("title", "PROPERTY", EX + "title", DATATYPE),
                  focus=("CLASS", EX + "Book"))
    q = port()
    model = Script(lambda p: consult("get_property_structure", property_uris=[ref_of(p, EX + "Book")])(p),
                   card("title", 1, 1))
    grounder.ground_constraint(target.input, model=model, evidence=None, context_port=q)
    check("Q-C2 a configured CLASS target is no DOMAIN_RANGE subject even without evidence (its configured role "
          "says what it is): refused, nothing executed", lambda: q.calls == [])
    direct = Case("Every Book must have a title whose length is the sum of its pages.",
                  term("Book", "CLASS", EX + "Book", CLASS), term("title", "PROPERTY", EX + "title", DATATYPE))
    q = port()
    execution, model = direct.ground(lambda p: {"status": "DIRECT_SYNTHESIS_REQUIRED",
                                                "reason_code": "unsupported_semantics",
                                                "unrepresentable": {"feature": "AGGREGATE", "phrase": "the sum of"},
                                                "detail": "an aggregate", "expression": {
                                                    "kind": "COMPLEX_CONDITION", "condition": "the title length is "
                                                    "the sum of the pages", "mentioned_properties": [
                                                        ref_of(p, EX + "title")]}}, context_port=q)
    check("Q-C3 unsupported semantics is DIRECT with no query", status(execution) == "DIRECT_SYNTHESIS_REQUIRED"
          and q.calls == [])
    values = Case("Every Book must have more pages than required.", term("Book", "CLASS", EX + "Book", CLASS),
                  term("pages", "PROPERTY", EX + "title", DATATYPE))
    q = port()
    execution, _ = values.ground(consult("get_property_structure", property_uris=refs_of("title"), include=["range"]),
                                 lambda p: {"status": "GROUNDED", "expression": {
                                     "kind": "COMPARISON", "path": [{"property": ref_of(p, EX + "title"),
                                                                     "inverse": False}],
                                     "operator": ">", "literal": {"text": "100", "datatype": "INTEGER"}}},
                                 context_port=q)
    check("Q-C4 a missing value is not supplied by a query: the unwritten threshold is refused (invalid_literal)",
          lambda: status(execution) == "error:invalid_literal")


# --- R: the review's findings, fixed regression-first ---------------------------------------------------------

def group_r():
    author = Case("Every Book must have an even number of authors in total.", term("Book", "CLASS", EX + "Book", CLASS),
                  term("authors", "PROPERTY", EX + "author", OBJECT))
    first, _ = author.ground(ask("DOMAIN_RANGE", "author"))
    expanded, _ = expand(author, first)

    def aggregate(written):
        return lambda p: {"status": "DIRECT_SYNTHESIS_REQUIRED", "reason_code": "unsupported_semantics",
                          "unrepresentable": {"feature": "AGGREGATE", "phrase": "in total"}, "detail": "an aggregate",
                          "expression": {"kind": "COMPLEX_CONDITION", "condition": "The total number of author values "
                                         f"reached via {written(p)} must be even.",
                                         "mentioned_properties": [ref_of(p, EX + "author")]}}
    check("R1 an evidence-only X ref written inside a COMPLEX_CONDITION's text is refused (ungrounded_condition_term), "
          "as its URI is", lambda: status(author.ground(aggregate(lambda p: ref_of(p, EX + "wrote")),
                                                        context=expanded)[0]) == "error:ungrounded_condition_term")
    check("R1 a listed A ref in the text stays admissible",
          lambda: status(author.ground(aggregate(lambda p: ref_of(p, EX + "author")), context=expanded)[0])
          == "DIRECT_SYNTHESIS_REQUIRED")

    def typed(datatype):
        return lambda p: {"status": "GROUNDED", "expression": {"kind": "LOGICAL", "operator": "AND", "operands": [
            {"kind": "CARDINALITY", "path": [{"property": ref_of(p, EX + "title"), "inverse": False}], "min_count": 1,
             "max_count": 1},
            {"kind": "VALUE_TYPE", "path": [{"property": ref_of(p, EX + "title"), "inverse": False}],
             "datatype": datatype}]}}
    sub = Case("A Book has a subtitle and exactly one title.", term("Book", "CLASS", EX + "Book", CLASS),
               term("title", "PROPERTY", EX + "title", DATATYPE, occurrence=1))
    check("R2 the property's own mention is set aside by its span, not by the first matching substring ('subtitle')",
          lambda: status(sub.ground(typed("STRING"))[0]) == "error:unstated_semantics")
    spaced = Case("A Book has exactly one publication  date.", term("Book", "CLASS", EX + "Book", CLASS),
                  term("publication  date", "PROPERTY", EX + "title", DATATYPE))
    check("R2 a mention with repeated whitespace is still set aside (no DATE from the property's name)",
          lambda: status(spaced.ground(typed("DATE"))[0]) == "error:unstated_semantics")
    linked_datatype = Case("The title must be a string.", term("title", "PROPERTY", EX + "title", DATATYPE),
                           term("string", "CLASS", "http://www.w3.org/2001/XMLSchema#string", ["datatype"]),
                           focus=("CLASS", EX + "Book"))
    check("R3 a datatype the text states stays admissible when its word is a linked (datatype) mention",
          lambda: status(linked_datatype.ground(lambda p: {"status": "GROUNDED", "expression": {
              "kind": "VALUE_TYPE", "path": [{"property": ref_of(p, EX + "title"), "inverse": False}],
              "datatype": "STRING"}})[0]) == "GROUNDED")
    configured_isbn = Case("Every Book must have an isbn.", term("Book", "CLASS", EX + "Book", CLASS),
                           configured_terms=[configured("property", EX + "isbn", n=2)])
    check("R5 TERM_ROLE about a configured property (its role is the configuration's) is already answered",
          lambda: status(configured_isbn.ground(ask("TERM_ROLE", "isbn"))[0]) == "error:inadmissible_outcome")


GROUPS = {"A": group_a, "B": group_b, "C": group_c, "D": group_d, "E": group_e, "N": group_n, "P": group_p,
          "R": group_r, "Q": group_q}


def run_groups(names=None):
    for name, group in GROUPS.items():
        if names is None or name in names:
            try:
                group()
            except Exception as exc:  # noqa: BLE001 — a group that cannot even set up is one failure
                frame = traceback.extract_tb(exc.__traceback__)[-1]
                check(f"{name} (group setup)", False)
                FAILED[-1] = (FAILED[-1][0], f"{type(exc).__name__}: {exc} @ "
                                             f"{os.path.relpath(frame.filename, REPO)}:{frame.lineno}")
                if not QUIET[0]:
                    print(f"     {FAILED[-1][1]}")


def caught(groups, patch):
    """Whether ``patch`` (a context manager that mutates production) makes at least one check of ``groups`` fail."""
    before, failed_before = len(CHECKS), len(FAILED)
    QUIET[0] = True
    try:
        with patch:
            run_groups(groups)
    finally:
        QUIET[0] = False
    results = CHECKS[before:]
    del CHECKS[before:]
    del FAILED[failed_before:]
    return results.count(False) > 0


def mutation_checks():
    import tests.support.grounder_context_mutations as grounder_context_mutations
    found = []
    for name, groups, patch in grounder_context_mutations.MUTATIONS:
        found.append(caught(groups, patch()))
        check(f"M mutation caught: {name}", found[-1])
    check(f"M {sum(found)}/{len(found)} mutations caught (>= 31 required)", len(found) >= 31 and all(found))


def main(argv):
    run_groups()
    if "--no-mutations" not in argv:
        mutation_checks()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    for name, where in FAILED:
        print(f"FAILED: {name}" + (f" — {where}" if where else ""))
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
