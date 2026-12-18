"""The ontology-grounded pipeline's regression corpus: deterministic end-to-end scenarios, each with the outcome
the pipeline must keep (``tests/end_to_end/test_ontology_pipeline_regression.py`` runs them).

Every scenario is scripted (no provider): the Ontology Linker is a fake runner over the scenario texts (each
mention linked to the term its label names; a mention no term is labelled with is a ``no_link``), the Target
Selector is the production one (its model answering the first candidate) or, for a fault, a runner that raises,
and every other role answers the scenario's scripts. The grounder's replies name terms by the refs its request
gives them (``ref``), so a reply states the scenario's meaning whatever the numbering.

``expected``: the result's status and validity, the generation mode of each constraint's artifact in force (None:
none), the orchestrator's stops (constraint, stage, reason code) and, where it matters, a constraint's direct
synthesis outcome. ``covers``: what the scenario exercises.
"""

from __future__ import annotations

import contextlib
import dataclasses
from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple

import tests.support.workflow as scenarios
from tests.support.workflow import Linker, builds, ref

from text2shacl.workflows.base import RequestedTarget, SupplementaryValue
from text2shacl.workflows.full import workflow as system_module

EX = scenarios.EX
CLASS, OBJECT, DATATYPE = scenarios.CLASS, scenarios.OBJECT, scenarios.DATATYPE
BOOK, AUTHOR, AGE, PAGES, PERSON = scenarios.BOOK, scenarios.AUTHOR, scenarios.AGE, scenarios.PAGES, scenarios.PERSON
START, WITHDRAWAL, COPY, B1 = scenarios.START, scenarios.WITHDRAWAL, scenarios.COPY, EX + "b1"
NODE_ONTOLOGY = scenarios.ONTOLOGY + 'ex:b1 a ex:Book ; rdfs:label "b1" .\n'
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"

NODE_TEXT = "The book b1 must have an author."
SUBJECTS_TEXT = "Everything that has an author must have pages."
OBJECTS_TEXT = "Every author must have an age."
AGE_TEXT = "Age must be at least 18."
HUMAN_TEXT = "Every Book must have an author who is a human."


# -- the grounder's replies, by IRI ---------------------------------------------------------------------------

def step(messages, iri):
    return {"property": ref(messages, iri), "inverse": False}


def cardinality(iri):
    return lambda m: {"status": "GROUNDED", "expression": {"kind": "CARDINALITY", "path": [step(m, iri)],
                                                           "min_count": 1}}


def comparison(m):
    return {"status": "GROUNDED", "expression": {"kind": "COMPARISON", "path": [step(m, START)], "operator": "<",
                                                 "right_path": [step(m, COPY), step(m, WITHDRAWAL)]}}


def literal(m):
    return {"status": "GROUNDED", "expression": {"kind": "COMPARISON", "path": [step(m, PAGES)], "operator": "=",
                                                 "literal": {"text": "01", "datatype": "INTEGER"}}}


def required_supplementary(m):
    return {"status": "GROUNDED", "expression": {"kind": "REQUIRED_VALUE", "path": [step(m, AUTHOR)],
                                                 "value": {"supplementary_value": "SV1", "language_evidence": "NONE"}}}


def human(m):
    """Every author must be a Person — the term the text calls "human", which nothing linked (context only)."""
    return {"status": "GROUNDED", "expression": {"kind": "VALUE_TYPE", "path": [step(m, AUTHOR)],
                                                 "class": ref(m, PERSON)}}


def retrieve(iri):
    """A structured question (DOMAIN_RANGE) about an authorized property."""
    return lambda m: {"status": "RETRIEVE_MORE_CONTEXT", "question": "DOMAIN_RANGE", "term_refs": [ref(m, iri)],
                      "detail": "Need more of the path."}


def kit(text, links, ground=None):
    return {"text": text, "links": links, "ground": ground or (lambda cid: None)}


STRANGER_QUERY = (f"SELECT DISTINCT $this WHERE {{ $this <{AUTHOR}> ?a . ?a a <{PERSON}> . ?a <{AGE}> ?g . "
                  f'FILTER NOT EXISTS {{ FILTER(?g > "18"^^{scenarios.INT}) }} }}')


def stranger_direct(cid):
    """A direct synthesis whose query also types the authors as ex:Person — a term the decided meaning does not
    name and nothing linked, citing the context fact (author RANGE Person) that names it."""
    def reply(messages):
        payload = scenarios.payload(messages)
        facts = payload["verified_evidence"]["context"]["facts"]
        cited = [f["fact_id"] for f in facts if (f["subject"], f["kind"], f.get("object")) == (AUTHOR, "RANGE",
                                                                                              PERSON)][:1]
        return {**scenarios.direct(STRANGER_QUERY, cid), "supporting_fact_ids": cited,
                "used_iris": sorted({AUTHOR, PERSON, AGE, scenarios.XSD + "integer", RDF_TYPE})}
    return reply


# A HITL draft that types the authors as ex:Person: never usable, Person is no authorized term.
PERSON_DRAFT = {"status": "DRAFTED", "constraint_id": "C1", "select_query": STRANGER_QUERY,
                "used_iris": sorted({AUTHOR, PERSON, AGE, scenarios.XSD + "integer", RDF_TYPE}),
                "summary": "an author typed as a person", "uncertainties": []}


# -- a scenario ----------------------------------------------------------------------------------------------

@dataclass
class Scenario:
    """One end-to-end scenario: its constraints (``kits``), the grounder's replies, the replies every later role
    answers (``script``), the request's target and supplementary values, the configuration, a test seam, faults
    (a raising Linker or Target Selector) and what it must end in (``expected``)."""

    name: str
    kits: Tuple
    grounder: Tuple
    expected: dict
    script: Tuple = ()
    target: Optional[RequestedTarget] = None
    values: Tuple = ()
    ontology: str = scenarios.ONTOLOGY
    config: Optional[system_module.FullWorkflowConfig] = None
    seam: Callable = contextlib.nullcontext
    linker_failing: dict = field(default_factory=dict)
    selector_failing: dict = field(default_factory=dict)
    covers: Tuple = ()

    def run(self, **system_options):
        """The scenario's Run, executed (``run.state``, ``run.result``); ``system_options`` go to the system."""
        run = scenarios.Run(*self.kits, grounder=list(self.grounder), config=self.config, ontology=self.ontology)
        if self.target is not None or self.values:
            run.request = dataclasses.replace(run.request, target=self.target, supplementary_values=tuple(self.values))
        for role, reply in self.script:
            run.script(role, reply)
        run.linker = Linker(run.linker.links, failing=self.linker_failing)
        selector = None
        if self.selector_failing:
            from text2shacl.understanding.target_selection.factory import (
                target_selection_runner_factory,
            )

            def failing_selector(request, run_id, models):
                production = target_selection_runner_factory(request, run_id, models)

                def runner(selection_input):
                    if selection_input.constraint_id in self.selector_failing:
                        raise self.selector_failing[selection_input.constraint_id]
                    return production(selection_input)
                return runner
            selector = failing_selector
        run.system = system_module.FullWorkflow(
            run.config, models=run.models, run_id_factory=lambda: run.run_id,
            ontology_linker_runner_factory=builds(run.linker), ontology_target_selector_runner_factory=selector,
            **system_options)
        with self.seam():
            run.result, run.state = run.system.generate_with_state(run.request)
        return run


def outcome(run) -> dict:
    """What a run ended in, in ``expected``'s terms."""
    entries = run.result.details["integration_report"]["entries"] if run.result.details.get("integration_report") \
        else []
    return {"status": run.result.status, "valid": run.result.valid,
            "modes": {e["constraint_id"]: e["generation_mode"] for e in entries},
            "stops": [(f["constraint_id"], f["stage"], f["reason_code"])
                      for f in run.state.get("constraint_execution_failures") or []]}


def expect(status, valid, modes, stops=()):
    return {"status": status, "valid": valid, "modes": modes, "stops": list(stops)}



@contextlib.contextmanager
def rejected_compiled_sparql():
    """Exercise a current executed route instead of the retired IR synthesizer."""
    from unittest.mock import patch
    from text2shacl.generation.sparql import generator
    original = generator.compile_query
    def compile_query(constraint):
        query = original(constraint)
        return query.replace("$this", "?unbound") if constraint.get("constraint_id") == "C2" else query
    with patch.object(generator, "compile_query", compile_query):
        yield

def scenarios_list():
    """Every scenario of the corpus, in a fixed order."""
    s = scenarios
    direct_script = (("direct_synthesizer", s.direct(s.EXISTS_QUERY, "C1")), ("critic_cases", s.cases("C1")),
                     ("critic_review", s.review("C1")))
    c2_direct = (("direct_synthesizer", s.direct(s.EXISTS_QUERY, "C2")), ("critic_cases", s.cases("C2")),
                 ("critic_review", s.review("C2")))
    values = (SupplementaryValue("http://registry.example.org/person/42", "IRI"), SupplementaryValue("A-17"))
    no_rounds = system_module.FullWorkflowConfig(grounding_context_rounds=0)
    author = ("author", "PROPERTY", AUTHOR, OBJECT)
    core, direct_c = cardinality(AUTHOR), s.complex_condition
    return [
        Scenario("core_textual", (s.CORE,), (core,), expect("READY", True, {"C1": "COMPILED_CORE"}),
                 covers=("core",)),
        # HITL_DRAFT_FALLBACK admission: R4's sh:minCount 1 would drop "exactly 01": refused, no weaker Shape (FAILED).
        # The failed Core route stays the diagnosis — the GROUNDED meaning never goes to the direct synthesizer.
        Scenario("core_literal", (s.LITERAL,), (literal,),
                 expected=expect("FAILED", False, {"C1": "COMPILED_CORE"}), covers=("core", "literal", "route_failure")),
        Scenario("compiled_sparql_comparison", (s.SPARQL,), (comparison,),
                 expect("READY", True, {"C1": "COMPILED_SPARQL"}), covers=("compiled_sparql",)),
        
        Scenario("direct_critic_approved", (s.DIRECT,), (direct_c,),
                 expect("READY", True, {"C1": "SYNTHESIZED_FROM_REQUIREMENT"}), script=direct_script,
                 covers=("direct_synthesis", "critic")),
        Scenario("two_constraints_core_direct", (s.CORE, s.DIRECT), (core, direct_c),
                 expect("READY", True, {"C1": "COMPILED_CORE", "C2": "SYNTHESIZED_FROM_REQUIREMENT"}),
                 script=c2_direct, covers=("core", "direct_synthesis")),
        Scenario("three_constraints", (s.CORE, s.SPARQL, s.CORE), (core, comparison, core),
                 expect("READY", True, {"C1": "COMPILED_CORE", "C2": "COMPILED_SPARQL", "C3": "COMPILED_CORE"}),
                 covers=("core", "compiled_sparql")),
        Scenario("retrieve_more_context", (s.CORE,), (retrieve(AUTHOR), core),
                 expect("READY", True, {"C1": "COMPILED_CORE"}), covers=("retrieve_more_context",)),
        Scenario("final_context_attempt", (s.CORE,), (retrieve(AUTHOR), core),
                 expect("READY", True, {"C1": "COMPILED_CORE"}), config=no_rounds,
                 covers=("retrieve_more_context", "final_attempt")),
        Scenario("configured_class_and_property", (s.CORE,), (core,), expect("READY", True, {"C1": "COMPILED_CORE"}),
                 target=RequestedTarget(iri=BOOK, kind="CLASS", property_iri=AUTHOR),
                 covers=("configured_class", "configured_property")),
        Scenario("configured_node", (kit(NODE_TEXT, (author,)),), (core,),
                 expect("READY", True, {"C1": "COMPILED_CORE"}), target=RequestedTarget(iri=B1, kind="NODE"),
                 ontology=NODE_ONTOLOGY, covers=("configured_node",)),
        Scenario("configured_subjects_of", (kit(SUBJECTS_TEXT, (author, ("pages", "PROPERTY", PAGES, DATATYPE))),),
                 (cardinality(PAGES),), expect("READY", True, {"C1": "COMPILED_CORE"}),
                 target=RequestedTarget(iri=AUTHOR, kind="SUBJECTS_OF"), ontology=NODE_ONTOLOGY,
                 covers=("configured_subjects_of",)),
        Scenario("configured_objects_of", (kit(OBJECTS_TEXT, (author, ("age", "PROPERTY", AGE, DATATYPE))),),
                 (cardinality(AGE),), expect("READY", True, {"C1": "COMPILED_CORE"}),
                 target=RequestedTarget(iri=AUTHOR, kind="OBJECTS_OF"), ontology=NODE_ONTOLOGY,
                 covers=("configured_objects_of",)),
        Scenario("configured_property_direct", (s.DIRECT,), (direct_c,),
                 expect("READY", True, {"C1": "SYNTHESIZED_FROM_REQUIREMENT"}), script=direct_script,
                 target=RequestedTarget(property_iri=AUTHOR), covers=("configured_property", "direct_synthesis")),
        Scenario("supplementary_iri_ir_route", (s.CORE,), (required_supplementary,),
                 expect("READY", True, {"C1": "COMPILED_CORE"}), values=values,
                 covers=("supplementary_values", "core")),
        Scenario("supplementary_values_direct_route", (s.DIRECT,), (direct_c,),
                 expect("READY", True, {"C1": "SYNTHESIZED_FROM_REQUIREMENT"}), values=values,
                 script=(("direct_synthesizer", {**s.direct(s.EXISTS_QUERY, "C1"), "supplementary_values": []}),
                         ("critic_cases", s.cases("C1")), ("critic_review", s.review("C1"))),
                 covers=("supplementary_values", "direct_synthesis")),
        # The architecture's accepted decisions: no inferred focus, no context authorization.
        Scenario("no_target_no_inferred_focus", (kit(AGE_TEXT, (("Age", "PROPERTY", AGE, DATATYPE),)),),
                 (lambda m: {"status": "GROUNDED", "expression": {"kind": "CARDINALITY", "min_count": 1,
                                                                  "path": [s.step(m, "age")]}},),
                 expect("REVIEW_REQUIRED", False, {"C1": "COMPILED_CORE"}),
                 covers=("no_target",)),
        Scenario("context_only_class", (kit(HUMAN_TEXT, (("Book", "CLASS", BOOK, CLASS), author,
                                                         ("human", "CLASS", None, None))),), (human, human),
                 expect("REVIEW_REQUIRED", False, {"C1": None}, [("C1", "GROUNDING", "grounding_unauthorized_term")]),
                 covers=("strict_authorization",)),
        # Both R3 drafts name the context-only term (refused); R4 would drop "over 18" (refused): FAILED.
        Scenario("direct_context_only_term", (s.DIRECT,), (direct_c,),
                 expect("FAILED", False, {"C1": None}),
                 script=(("direct_synthesizer", stranger_direct("C1")), ("direct_synthesizer", stranger_direct("C1")),
                         ("hitl_draft_fallback", PERSON_DRAFT), ("hitl_draft_fallback", PERSON_DRAFT)),
                 covers=("strict_authorization", "direct_synthesis", "hitl")),
        # SO-R: retain correction/resume/budget coverage using the admitted FROM_REQUIREMENT route.
        Scenario("corrector_repairs_synthesis", (s.CORE, s.DIRECT), (core, direct_c),
                 expect("READY", True, {"C1": "COMPILED_CORE", "C2": "SYNTHESIZED_FROM_REQUIREMENT"}),
                 config=system_module.FullWorkflowConfig(recovery_max_retries=1),
                 script=(("direct_synthesizer", s.direct(s.UNIVERSAL_QUERY, "C2")),
                         ("critic_cases", s.cases("C2")), ("critic_review", s.review("C2")),
                         ("corrector", s.correction(s.EXISTS_QUERY, s.AGE_IRIS))),
                 covers=("direct_synthesis", "corrector")),
        # A structured route that keeps failing stays that route's failure (its corrections spend the budget),
        # never a direct synthesis of the GROUNDED meaning.
        Scenario("route_failure_stays_structured", (s.CORE, s.SPARQL), (core, comparison),
                 expect("REVIEW_REQUIRED", False, {"C1": "COMPILED_CORE", "C2": "COMPILED_SPARQL"}),
                 config=system_module.FullWorkflowConfig(recovery_max_retries=2),
                 seam=rejected_compiled_sparql, covers=("route_failure", "review")),
        Scenario("grounder_backend_failure", (s.CORE,), (ConnectionError("grounder down"),),
                 expect("REVIEW_REQUIRED", False, {"C1": None}, [("C1", "GROUNDING", "grounding_backend_failure")]),
                 covers=("grounder_failure",)),
        Scenario("linker_failure", (s.CORE, s.CORE), (core, core),
                 expect("REVIEW_REQUIRED", False, {"C1": "COMPILED_CORE", "C2": "COMPILED_CORE"}),
                 linker_failing={"C1": RuntimeError("linker down")}, covers=("linker_failure",)),
        Scenario("selector_failure", (s.CORE, s.CORE), (core, core),
                 expect("REVIEW_REQUIRED", False, {"C1": "COMPILED_CORE", "C2": "COMPILED_CORE"}),
                 selector_failing={"C1": RuntimeError("selector down")}, covers=("selector_failure",)),
    ]
