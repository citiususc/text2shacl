"""FullWorkflow: GenerationRequest -> GenerationResult, orchestrated by LangGraph.

Every agent is the real one; only the chat models are scripted (one script per
role, consumed in call order — the run is sequential, so the order is fixed).
A scripted reply may be a function of the prompt, to cite the ids (E1, C1.F3,
failing case ids) the run itself assigns. The removed structured synthesis route uses
the same test seam as the synthesizer suite: the planner's compilation-gap
check, patched for one constraint.

    python tests/end_to_end/test_full_workflow.py
"""
from tests.support.paths import ROOT as TEST_ROOT

from tests.support.architecture_contracts import WORKFLOW_COMPONENT_PATHS
import ast
import copy
import dataclasses
import json
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(str(TEST_ROOT), "src")

from langchain_core.messages import AIMessage  # noqa: E402
from rdflib import RDF, SH, Graph, URIRef  # noqa: E402

import text2shacl.generation.planning.planner as planner_module  # noqa: E402
import text2shacl.composition.serializer as serializer_agent_module  # noqa: E402
import text2shacl.workflows.full.workflow as system_module  # noqa: E402
from text2shacl.workflows import (  # noqa: E402
    GenerationRequest,
    GenerationResult,
    TranslationWorkflow,
    FullWorkflow,
    RequestedTarget,
    create_system,
)
from text2shacl.generation.validation.validator import ConstraintValidatorAgent  # noqa: E402
from text2shacl.generation.sparql.inspection import inspect_sparql_query  # noqa: E402
from text2shacl.understanding.target_selection.factory import (  # noqa: E402
    TARGET_SELECTOR_ROLE as SELECTOR_ROLE,
)
from text2shacl.runtime.tracing import TraceConfig  # noqa: E402
from text2shacl.ontology import ontology_entities  # noqa: E402
from tests.support.target_selection import linking, pick, term  # noqa: E402
from text2shacl.workflows.full.workflow import (  # noqa: E402
    CONSTRAINT_LOCAL_ERRORS,
    FullWorkflowConfig,
    _loop_router,
    graph_step_bound,
)

CHECKS = []
# A recovery budget of one: a check about one correction (or one fallback), not about the budget.
BUDGET_ONE = FullWorkflowConfig(recovery_max_retries=1)
# Every result a Run produced, for the completeness invariants checked at the end.
RESULTS = []
EX = "http://example.org/lib#"
XSD = "http://www.w3.org/2001/XMLSchema#"
NS = "http://example.org/shapes/"
INT = f"<{XSD}integer>"
PREFIXES = """@prefix ex: <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
"""
TERMS = """ex:Book a owl:Class ; rdfs:label "Book" .
ex:Person a owl:Class ; rdfs:label "Person" .
ex:Loan a owl:Class ; rdfs:label "Loan" .
ex:author a owl:ObjectProperty ; rdfs:label "author" ; rdfs:domain ex:Book ; rdfs:range ex:Person .
ex:age a owl:DatatypeProperty ; rdfs:label "age" ; rdfs:domain ex:Person ; rdfs:range xsd:integer .
ex:pages a owl:DatatypeProperty ; rdfs:label "pages" ; rdfs:domain ex:Book ; rdfs:range xsd:integer .
ex:startDate a owl:DatatypeProperty ; rdfs:label "start date" ; rdfs:domain ex:Loan ; rdfs:range xsd:date .
ex:copy a owl:ObjectProperty ; rdfs:label "copy" ; rdfs:domain ex:Loan ; rdfs:range ex:Book .
ex:withdrawalDate a owl:DatatypeProperty ; rdfs:label "withdrawal date" ; rdfs:domain ex:Book ;
    rdfs:range xsd:date .
"""
ONTOLOGY = PREFIXES + TERMS
# An expansion that brings no new evidence ends the grounder's expansion (the next attempt is final). The
# context-loop checks that need several expanded rounds use this ontology, where each question about ex:author brings
# something the Initial Context does not hold: its inverse and direct subproperty (DOMAIN_RANGE, one hop), a
# subproperty two hops down (HIERARCHY), its domain class's disjointness (RELATION_BETWEEN_TERMS).
CONTEXT_ONTOLOGY = ONTOLOGY + """ex:author owl:inverseOf ex:wrote .
ex:wrote a owl:ObjectProperty ; rdfs:label "wrote" .
ex:mainAuthor a owl:ObjectProperty ; rdfs:subPropertyOf ex:author .
ex:coAuthor a owl:ObjectProperty ; rdfs:subPropertyOf ex:mainAuthor .
ex:Book owl:disjointWith ex:Loan .
"""


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


class ScriptedModel:
    """Replies in order; an exception is raised; a function gets the messages."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def invoke(self, messages):
        self.calls.append(list(messages))
        if not self.replies:
            raise AssertionError("an unscripted model call")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            reply = reply(messages)
        return AIMessage(content=reply if isinstance(reply, str) else json.dumps(reply))


def public_root(run, cid, number="R1"):
    """The NodeShape a constraint's internal root is in the delivered document."""
    root = run.state["integration_result"]["report"]["shape_iris"][cid]
    return URIRef((run.details["document_composition"].get("iri_map") or {}).get(root, root))


def node_shapes_of(result):
    return set(Graph().parse(data=result.shape, format="turtle").subjects(RDF.type, SH.NodeShape))


def kept_for_review(result, complete=True):
    """The human-in-the-loop contract: not accepted automatically (valid False, status REVIEW_REQUIRED), yet a
    structurally usable document of admissible contributions (approved artifacts, marked HITL drafts — never an
    unapproved artifact) is kept for a knowledge engineer to review; ``complete``: every top-level constraint has a
    contribution in it."""
    return (not result.valid and result.status == "REVIEW_REQUIRED" and result.review_required
            and bool(result.shape) and result.artifact_valid is True and result.document_complete is complete)


def statuses(run):
    """Each top-level constraint's human-review status."""
    return {c["constraint_id"]: c["status"] for c in run.details["contributions"]}


def prompt(messages):
    """Every message's text (dicts, as the grounder and the selector send them, or LangChain messages)."""
    return "\n".join(m["content"] if isinstance(m, dict) else m.content for m in messages)


def grounder_input(messages):
    """The JSON INPUT of a Semantic Grounder call: its first message that is one (the second, after the instructions;
    a retry appends after it; a few_shot demonstration, before it, is introduced by its own header)."""
    return json.loads(next(m["content"] for m in messages if m["content"].startswith("INPUT\n"))[len("INPUT\n"):])


def ref(messages, iri):
    """The ref (A<n> for an authorized term, X<n> for an evidence entity) the grounder's request gives ``iri``."""
    sent = grounder_input(messages)
    for item in [*sent["authorized_terms"], *sent["evidence"]["entities"]]:
        if item.get("uri", item.get("iri")) == iri:
            return item["ref"]
    raise KeyError(iri)


def payload(messages):
    # Its first message after the instructions, beside the offer of Ontology Context the run's agents also get.
    return json.loads(next(m for m in messages[1:] if not m.content.startswith("ONTOLOGY CONTEXT")).content.split("\n", 1)[1])


def sent_payload(messages):
    """The JSON payload of a call whose last message is "<intro>\n<payload>"."""
    return json.loads(messages[-1].content.split("\n", 1)[1])


# -- one constraint per route: its text, what the Linker links in it, what the grounder answers -------------------

CLASS, OBJECT, DATATYPE, INDIVIDUAL = ["class"], ["object_property"], ["datatype_property"], ["individual"]
BOOK, AUTHOR, AGE, PAGES, PERSON, LOAN = (EX + n for n in ("Book", "author", "age", "pages", "Person", "Loan"))
START, WITHDRAWAL, COPY = EX + "startDate", EX + "withdrawalDate", EX + "copy"


def step(messages, name, inverse=False):
    """A path step over ex:<name>, by the ref the grounder's request gives it."""
    return {"property": ref(messages, EX + name), "inverse": inverse}


def grounded(expression):
    """A GROUNDED reply: ``expression(messages)`` (the focus is the target selection's, never the reply's)."""
    return lambda cid: (lambda m: {"status": "GROUNDED", "expression": expression(m)})


# A grounder request is one structured question about authorized terms; code derives needs, profiles and hops,
# so distinct requests differ by question or terms (``hops`` picks one: 1 DOMAIN_RANGE, 2 HIERARCHY, 3 RELATION).
_QUESTIONS = {1: "DOMAIN_RANGE", 2: "HIERARCHY", 3: "RELATION_BETWEEN_TERMS"}


def more_context(anchors, hops=1):
    """A grounder question about ex:<anchor>(s) (distinct fingerprints by terms or question)."""
    def ask(m):
        question = _QUESTIONS[hops]
        terms = [ref(m, EX + a) for a in anchors]
        if question == "RELATION_BETWEEN_TERMS" and len(terms) < 2:
            terms = [*terms, grounder_input(m)["focus"]["ref"]]
        return {"status": "RETRIEVE_MORE_CONTEXT", "question": question, "term_refs": terms,
                "detail": "Need more of the path."}
    return lambda cid: ask


def complex_condition(m):
    """DIRECT_SYNTHESIS_REQUIRED, the meaning decided: a COMPLEX_CONDITION on author and age (the focus: Book)."""
    return {"status": "DIRECT_SYNTHESIS_REQUIRED", "reason_code": "unsupported_semantics",
            "detail": "a bounded count of the values that satisfy a condition is not representable",
            # The unrepresentable feature, and the constraint's own words stating it. A qualified
            # count of more than one (an existential "at least one ... whose" is GROUNDED as NOT(EVERY_VALUE(.., NOT ..))).
            "unrepresentable": {"feature": "QUALIFIED_VALUE_COUNT",
                                "phrase": "more than one author whose age is over 18"},
            "expression": {"kind": "COMPLEX_CONDITION",
                           "condition": "More than one (at least two distinct) authors of the book have an age over 18; "
                                        "authors aged 18 or less are allowed.",
                           "mentioned_properties": [ref(m, AUTHOR), ref(m, AGE)],
                           "values": [{"text": "18", "datatype": "INTEGER"}]}}


def unresolved(cid):
    return complex_condition


CORE_TEXT = "Every Book must have an author."
CORE = {"text": CORE_TEXT, "links": (("Book", "CLASS", BOOK, CLASS), ("author", "PROPERTY", AUTHOR, OBJECT)),
        "ground": grounded(lambda m: {"kind": "CARDINALITY", "path": [step(m, "author")], "min_count": 1})}
SPARQL_TEXT = "Every Loan must have a start date before the withdrawal date of its copy."
COMPARISON = grounded(lambda m: {"kind": "COMPARISON", "path": [step(m, "startDate")], "operator": "<",
                                 "right_path": [step(m, "copy"), step(m, "withdrawalDate")]})
LOAN_LINKS = (("Loan", "CLASS", LOAN, CLASS), ("start date", "PROPERTY", START, DATATYPE),
              ("withdrawal date", "PROPERTY", WITHDRAWAL, DATATYPE), ("copy", "PROPERTY", COPY, OBJECT))
SPARQL = {"text": SPARQL_TEXT, "links": LOAN_LINKS, "ground": COMPARISON}
# The same meaning, phrased apart: forced to synthesis by the test seam.
SYNTH_TEXT = "Each Loan must have a start date before the withdrawal date of its copy."
SYNTH = {"text": SYNTH_TEXT, "links": LOAN_LINKS, "ground": COMPARISON}
DIRECT_TEXT = "Every Book must have more than one author whose age is over 18; younger authors are allowed."
DIRECT = {"text": DIRECT_TEXT, "links": (("Book", "CLASS", BOOK, CLASS), ("author", "PROPERTY", AUTHOR, OBJECT),
                                          ("age", "PROPERTY", AGE, DATATYPE)),
          "ground": unresolved}
# A HITL draft DIRECT's text admits: it keeps the explicit "over 18" (tests/integration/workflows/test_fallback_admission.py A1). R4's
# sh:minCount 1 over ex:author would drop it and is refused, so a check that needs a marked draft for review scripts it.
ADULT_DRAFT = {"status": "DRAFTED", "constraint_id": "C1", "summary": "a book with at most one author over 18 violates",
               "uncertainties": [], "used_iris": [EX + "author", EX + "age"],
               "select_query": f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{EX}author> ?a . "
                               f"?a <{EX}age> ?g . FILTER(?g > 18) $this <{EX}author> ?b . ?b <{EX}age> ?h . "
                               f"FILTER(?h > 18) FILTER(?a != ?b) }} }}"}
LITERAL_TEXT = "Every Book must have exactly 01 pages."
LITERAL = {"text": LITERAL_TEXT, "links": (("Book", "CLASS", BOOK, CLASS), ("pages", "PROPERTY", PAGES, DATATYPE)),
           "ground": grounded(lambda m: {"kind": "COMPARISON", "path": [step(m, "pages")], "operator": "=",
                                         "literal": {"text": "01", "datatype": "INTEGER"}})}

# The compiled query of the comparison (what the compiler writes for it), and a wrong one.
COMPARISON_QUERY = (
    "SELECT DISTINCT $this\nWHERE {\n"
    f"  $this <{EX}startDate> ?l_root .\n"
    f"  $this <{EX}copy>/<{EX}withdrawalDate> ?r_root .\n"
    "  FILTER(!COALESCE(((isNumeric(?l_root) && isNumeric(?r_root)) || (isLiteral(?l_root) && isLiteral(?r_root) "
    "&& datatype(?l_root) = datatype(?r_root))) && ?l_root < ?r_root, false))\n}\n")
WRONG_COMPARISON_QUERY = COMPARISON_QUERY.replace("?l_root < ?r_root", "?l_root > ?r_root")


def synthesized(query, cid):
    return {"status": "GENERATED", "constraint_id": cid, "select_query": query,
            "used_iris": inspect_sparql_query(query)["iris"], "supporting_fact_ids": [], "assumptions": []}


def retrieval(cid, anchors, needs=("PROPERTY_SCHEMA",), reason="missing_relation_context"):
    return {"status": "RETRIEVE_MORE_CONTEXT", "constraint_id": cid,
            "retrieval_request": {"additional_anchor_iris": [EX + a for a in anchors], "requested_max_hops": 1,
                                  "reason_code": reason, "context_needs": list(needs), "detail": None}}


def binding(role, *steps):
    return {"role": role, "path": [{"property_iri": EX + s, "inverse": False} for s in steps], "meaning": role}


INTERPRETATION = {"semantic_summary": "A Book conforms when more than one of its authors is older than 18.",
                  "target_iri": EX + "Book",
                  "path_bindings": [binding("author", "author"), binding("author_age", "author", "age")],
                  "quantification": [{"role": "author_age", "kind": "AT_LEAST_N", "n": 2, "detail": None}],
                  "existence_conditions": [{"role": "author_age", "requirement": "MUST_EXIST", "detail": None}],
                  "equality_semantics": {"kind": "IDENTITY_NOT_APPLICABLE", "detail": None},
                  "vacuity_semantics": {"kind": "NO_VALUE_VIOLATES", "detail": None}, "implementation_notes": []}
# The decided meaning counts more than one qualifying author (two distinct witnesses), not one.
EXISTS_QUERY = (f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{EX}author> ?a . ?a <{EX}age> ?g . "
                f'FILTER(isNumeric(?g) && ?g > "18"^^{INT}) $this <{EX}author> ?b . ?b <{EX}age> ?h . '
                f'FILTER(isNumeric(?h) && ?h > "18"^^{INT}) FILTER(?a != ?b) }} }}')
UNIVERSAL_QUERY = (f"SELECT DISTINCT $this WHERE {{ $this <{EX}author> ?a . ?a <{EX}age> ?g . "
                   f'FILTER(!(isNumeric(?g) && ?g > "18"^^{INT})) }}')
# Still wrong after "correction": an adult author is required, but minors are forbidden too.
STILL_WRONG = (f"SELECT DISTINCT $this WHERE {{ {{ FILTER NOT EXISTS {{ $this <{EX}author> ?a . ?a <{EX}age> ?g . "
               f'FILTER(?g > "18"^^{INT}) }} }} UNION {{ $this <{EX}author> ?b . ?b <{EX}age> ?h . '
               f'FILTER(?h <= "18"^^{INT}) }} }}')
AGE_IRIS = [EX + "author", EX + "age", f"{XSD}integer"]


def direct(query, cid):
    return {"status": "GENERATED", "constraint_id": cid, "select_query": query, "interpretation": INTERPRETATION,
            "used_iris": AGE_IRIS, "supporting_fact_ids": [], "assumptions": []}


QUOTE, SCOPE = "more than one author whose age is over 18", "younger authors are allowed"


def lit(lexical):
    return {"literal": {"lexical_form": lexical, "datatype_iri": XSD + "integer", "language": None}}


def authors(*ages):
    triples = []
    for n, age in enumerate(ages, 1):
        triples += [{"subject": "focus", "predicate_iri": EX + "author", "object": {"node": f"a{n}"}},
                    {"subject": f"a{n}", "predicate_iri": EX + "age", "object": lit(str(age))}]
    return triples


def case(case_id, expected, roles, triples, quote=QUOTE):
    return {"case_id": case_id, "description": case_id.replace("_", " "), "expected": expected, "roles": roles,
            "triples": triples, "axes": ["QUANTIFICATION"],
            "citations": {"requirement_quotes": [quote], "fact_ids": []}}


def cases(cid):
    return {"status": "CASES", "constraint_id": cid,
            "coverage": ["ABSENCE", "SATISFYING", "VIOLATING", "DISCRIMINATING"],
            "cases": [case("no_authors", "SHOULD_VIOLATE", ["ABSENCE"], []),
                      case("adults", "SHOULD_CONFORM", ["SATISFYING"], authors(20, 30)),
                      case("minor", "SHOULD_VIOLATE", ["VIOLATING"], authors(10)),
                      case("adults_and_minor", "SHOULD_CONFORM", ["DISCRIMINATING", "MIXED"], authors(20, 30, 10),
                           quote=SCOPE),
                      # The decided meaning's count (more than one): one adult author alone violates.
                      case("one_adult", "SHOULD_VIOLATE", ["BOUNDARY"], authors(20)),
                      # The decided meaning's threshold (over 18): exactly 18 is no second witness.
                      case("exactly_18", "SHOULD_VIOLATE", ["BOUNDARY"], authors(20, 18))]}


def axis(name, verdict="MATCH", quote=QUOTE, detail=None):
    return {"axis": name, "verdict": verdict, "requirement_quotes": [quote] if verdict in ("MATCH", "MISMATCH") else [],
            "fact_ids": [], "detail": detail}


AXES = ("TARGET", "PATHS", "VALUES", "DIRECTION", "QUANTIFICATION", "EXISTENCE", "VACUITY", "EQUALITY", "NEGATION",
        "LOGICAL_SCOPE", "ADDED_CONDITIONS", "CONDITION_COVERAGE")


def review(cid, quote=QUOTE, target_quote="Every Book", **overrides):
    """The twelve axes against the decided meaning: EQUALITY and NEGATION NOT_APPLICABLE, the others MATCH."""
    axes = {name: axis(name, quote=quote) for name in AXES}
    axes.update(TARGET=axis("TARGET", quote=target_quote),
                EQUALITY=axis("EQUALITY", "NOT_APPLICABLE", detail="no equality"),
                NEGATION=axis("NEGATION", "NOT_APPLICABLE", detail="no negation"))
    if quote == QUOTE:
        axes["LOGICAL_SCOPE"] = axis("LOGICAL_SCOPE", quote=SCOPE)
    axes.update(overrides)
    return {"status": "REVIEWED", "constraint_id": cid, "axes": list(axes.values())}


def correction(query, used, interpretation=None):
    """A corrector reply addressing the failing cases and issues its payload names (with the repaired
    interpretation, after a SEMANTIC_MISMATCH). Every payload it reads is recorded in CORRECTOR_PAYLOADS."""
    def reply(messages):
        sent = payload(messages)
        CORRECTOR_PAYLOADS.append(sent)
        answer = {"status": "CORRECTED", "constraint_id": sent["constraint_id"], "select_query": query,
                  "used_iris": list(used), "supporting_fact_ids": [], "assumptions": [],
                  "addressed_issue_codes": sent["issue_codes"][:1],
                  "addressed_case_ids": sent["failing_case_ids"] or [c["case_id"] for c in sent["regression_cases"][:1]],
                  "change_summary": "fixed the implementation"}
        if interpretation is not None:
            answer["interpretation"] = interpretation
        return answer
    return reply


CORRECTOR_PAYLOADS = []


# -- a run ------------------------------------------------------------------------------------------------

class Linker:
    """A run's linking runner: each constraint's linking result from ``links`` (text -> (text, kind, URI, entity
    types) terms; a term without a URI is a no_link mention); raises ``failing[cid]`` for those constraints. Records
    its inputs."""

    def __init__(self, links, failing=None):
        self.links, self.failing, self.inputs = dict(links), dict(failing or {}), []

    def __call__(self, linking_input):
        self.inputs.append(linking_input)
        if linking_input.constraint_id in self.failing:
            raise self.failing[linking_input.constraint_id]
        terms = [term(text, kind, uri, types) for text, kind, uri, types in self.links.get(linking_input.scope_text,
                                                                                           ())]
        return linking(linking_input.scope_text, *terms, cid=linking_input.constraint_id)


class KitMentions(ScriptedModel):
    """The mention extractor's model for the productive Linker: the kits' terms of the scope text (``links``, as
    the fake Linker reads them), each at its first occurrence."""

    def __init__(self, links):
        super().__init__()
        self.links = links

    def invoke(self, messages):
        self.calls.append(list(messages))
        text = json.loads(messages[1]["content"][len("INPUT\n"):])["scope_text"]
        found = sorted((text.index(term), term, kind) for term, kind, _, _ in self.links.get(text, ()))
        return AIMessage(content=json.dumps({"mentions": [{"text": term, "start": start, "end": start + len(term),
                                                           "expected_kind": kind} for start, term, kind in found]}))


class KitLinker(ScriptedModel):
    """The linker's model for the productive Linker: the candidate the kits link the mention to (``links``), else
    no_link."""

    def __init__(self, links):
        super().__init__()
        self.links = links

    def invoke(self, messages):
        self.calls.append(list(messages))
        content = messages[-1]["content"]
        data = json.loads(content[content.rindex("INPUT\n") + len("INPUT\n"):])
        mention = data["mention"]
        uri = next((uri for term, _, uri, _ in self.links.get(mention["scope_text"], ()) if term == mention["text"]),
                   None)
        ref = next((c["candidate_ref"] for c in data["candidates"] if uri and c["uri"] == uri), None)
        return AIMessage(content=json.dumps(
            {"outcome": "linked", "candidate_ref": ref, "no_link_reason": None, "rationale": "the kit's link"}
            if ref else {"outcome": "no_link", "candidate_ref": None, "no_link_reason": "no_suitable_candidate",
                         "rationale": "no kit link"}))


def builds(runner):
    """A runner factory that gives every run ``runner``."""
    return lambda request, run_id, models: runner


class SelectorModel(ScriptedModel):
    """The Target Selector's model: its scripted replies in order, then the first candidate (T1) for every call."""

    def invoke(self, messages):
        if not self.replies:
            self.replies.append(pick("T1"))
        return super().invoke(messages)


class Run:
    """A requirement made of the given constraints; scripts per model role, extended in call order. The Ontology
    Linker is a fake runner over the kits' links; the Target Selector is the production one, its model answering
    T1 unless scripted otherwise."""

    def __init__(self, *kits, grounder=None, ontology=ONTOLOGY, options=None, config=None, number="R1",
                 run_id="run-fixed", links=None):
        self.kits = kits
        cids = [f"C{n}" for n in range(1, len(kits) + 1)]
        self.text = " ".join(kit["text"] for kit in kits)
        # The HITL draft fallback has a model of its own here, so its calls never touch another role's script.
        self.models = {role: ScriptedModel() for role in (*system_module.MODEL_ROLES, system_module.HITL_DRAFT_ROLE)}
        self.models[SELECTOR_ROLE] = SelectorModel()
        self.models["decomposer"].replies.append({"constraints": [{"text": kit["text"], "logical_operator": None}
                                                                 for kit in kits]})
        # The grounder's first pass, constraint by constraint; loops append later replies.
        self.models["grounder"].replies += (grounder if grounder is not None else
                                            [kit["ground"](cid) for kit, cid in zip(kits, cids)])
        self.linker = Linker({**{kit["text"]: kit["links"] for kit in kits}, **(links or {})})
        # The productive Linker's models (a run built from a run configuration), linking as the fake runner does.
        self.models["ontology_mention_extractor"] = KitMentions(self.linker.links)
        self.models["ontology_linker"] = KitLinker(self.linker.links)
        self.request = GenerationRequest(constraint=self.text, ontology=ontology, constraint_number=number,
                                         options=options if options is not None
                                         else {"generation": {"shape_namespace": NS}})
        self.config, self.run_id = config, run_id

    @property
    def linker_factory(self):
        return builds(self.linker)

    def script(self, role, *replies):
        self.models[role].replies += list(replies)
        return self

    def go(self) -> GenerationResult:
        self.system = FullWorkflow(self.config, models=self.models,
                                                       run_id_factory=lambda: self.run_id,
                                                       ontology_linker_runner_factory=self.linker_factory)
        self.result, self.state = self.system.generate_with_state(self.request)
        RESULTS.append(self.result)
        return self.result

    def calls(self, role=None):
        if role:
            return len(self.models[role].calls)
        return {role: len(model.calls) for role, model in self.models.items() if model.calls}

    def unused(self):
        return {role: len(model.replies) for role, model in self.models.items() if model.replies}

    @property
    def details(self):
        return self.result.details

    def entry(self, cid):
        return next(e for e in self.details["integration_report"]["entries"] if e["constraint_id"] == cid)

    def events(self, node=None):
        return [e for e in self.details["execution_trace"]["events"] if node is None or e["node"] == node]


class forced_synthesis:
    """The test seam: the planner sees no compilation for the given constraints."""

    def __init__(self, *cids):
        self.cids, self.original = set(cids), planner_module.sparql_compilation_gap

    def __enter__(self):
        planner_module.sparql_compilation_gap = (
            lambda c: "forced by the test seam" if c["constraint_id"] in self.cids else self.original(c))

    def __exit__(self, *exc):
        planner_module.sparql_compilation_gap = self.original


def semantic_view(details):
    """A run's result without telemetry (run_id, durations)."""
    view = copy.deepcopy(details)
    view["execution_trace"] = [{k: v for k, v in e.items() if k != "duration_ms"}
                               for e in view["execution_trace"]["events"]]
    return view


def node_visits(run):
    """Node executions, from the trace: each visit writes at least one event, consecutive
    events of one visit share the node, and a node never follows itself; plus finalize."""
    nodes = [e["node"] for e in run.events()]
    return sum(1 for i, node in enumerate(nodes) if i == 0 or nodes[i - 1] != node) + 1



__all__ = ['ADULT_DRAFT', 'AGE', 'AGE_IRIS', 'AIMessage', 'AUTHOR', 'AXES', 'BOOK', 'BUDGET_ONE', 'CHECKS', 'CLASS', 'COMPARISON', 'COMPARISON_QUERY', 'CONSTRAINT_LOCAL_ERRORS', 'CONTEXT_ONTOLOGY', 'COPY', 'CORE', 'CORE_TEXT', 'CORRECTOR_PAYLOADS', 'ConstraintValidatorAgent', 'DATATYPE', 'DIRECT', 'DIRECT_TEXT', 'EX', 'EXISTS_QUERY', 'FullWorkflow', 'FullWorkflowConfig', 'GenerationRequest', 'GenerationResult', 'Graph', 'HERE', 'INDIVIDUAL', 'INT', 'INTERPRETATION', 'KitLinker', 'KitMentions', 'LITERAL', 'LITERAL_TEXT', 'LOAN', 'LOAN_LINKS', 'Linker', 'NS', 'OBJECT', 'ONTOLOGY', 'PAGES', 'PERSON', 'PREFIXES', 'QUOTE', 'RDF', 'RESULTS', 'RequestedTarget', 'Run', 'SCOPE', 'SELECTOR_ROLE', 'SH', 'SPARQL', 'SPARQL_TEXT', 'SRC', 'START', 'STILL_WRONG', 'SYNTH', 'SYNTH_TEXT', 'ScriptedModel', 'SelectorModel', 'TERMS', 'TEST_ROOT', 'TraceConfig', 'TranslationWorkflow', 'UNIVERSAL_QUERY', 'URIRef', 'WITHDRAWAL', 'WORKFLOW_COMPONENT_PATHS', 'WRONG_COMPARISON_QUERY', 'XSD', '_QUESTIONS', '_loop_router', 'ast', 'authors', 'axis', 'binding', 'builds', 'case', 'cases', 'check', 'complex_condition', 'copy', 'correction', 'create_system', 'dataclasses', 'direct', 'forced_synthesis', 'graph_step_bound', 'grounded', 'grounder_input', 'inspect_sparql_query', 'json', 'kept_for_review', 'linking', 'lit', 'more_context', 'node_shapes_of', 'node_visits', 'ontology_entities', 'os', 'payload', 'pick', 'planner_module', 'prompt', 'public_root', 're', 'ref', 'retrieval', 'review', 'semantic_view', 'sent_payload', 'serializer_agent_module', 'statuses', 'step', 'synthesized', 'sys', 'system_module', 'tempfile', 'term', 'unresolved']
