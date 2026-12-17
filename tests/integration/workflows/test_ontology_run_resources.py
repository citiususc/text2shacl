"""The run's ontology resources: ``ontology_graph`` and ``ontology_terms`` are installed in each run's initial
state from its preparation — the request's ontology, parsed once (the shared parse's private copy) and its catalog
(``ontology_entities``) — and no agent writes them. Ontology Context, the grounder, the direct synthesizer and the
context expansions read them; a run never shares a mutable graph with another; the ontology is parsed once per
content, the Linker's graph a private copy of the same parse.

Scripted models only.

    python tests/integration/workflows/test_ontology_run_resources.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import inspect
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

import tests.support.workflow as scenarios  # noqa: E402
import tests.unit.understanding.test_ontology_linker_config as linker_config  # noqa: E402
from tests.unit.understanding.test_ontology_linker_node import ResumeGraph  # noqa: E402

import text2shacl.ontology.parsing as ontology_module  # noqa: E402  (the parser, patched where its callers look it up)
from rdflib import OWL, RDF, BNode, Graph, URIRef  # noqa: E402
from rdflib.compare import isomorphic  # noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.understanding.context.node import OntologyContextAgent  # noqa: E402
from text2shacl.understanding.grounding.supplementary_values import lexical_scope  # noqa: E402
from text2shacl.ontology import SHARED_ONTOLOGIES, ontology_entities, shared_ontology_graph  # noqa: E402

CHECKS = []
EX = scenarios.EX
CORE, SPARQL = scenarios.CORE, scenarios.SPARQL
System = system_module.FullWorkflow
# A union domain: blank nodes in the graph, so its comparison is a real RDF comparison; and a class whose label
# sorts apart from its IRI (ex:Zine "Album"), so the terms' own order is visible.
UNION = scenarios.ONTOLOGY + ("ex:Magazine a owl:Class ; rdfs:label \"Magazine\" .\n"
                              "ex:Zine a owl:Class ; rdfs:label \"Album\" .\n"
                              "ex:issue a owl:DatatypeProperty ; rdfs:label \"issue\" ;\n"
                              "    rdfs:domain [ a owl:Class ; owl:unionOf ( ex:Book ex:Magazine ) ] .\n")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def reference(request):
    """The shared parse of the request's ontology and its catalog."""
    graph = shared_ontology_graph(request.ontology, request.ontology_filename, format_hint=request.ontology_format)
    return graph, ontology_entities(graph)


def same_graph(a, b):
    return isomorphic(a, b) and sorted(map(tuple, a.namespaces())) == sorted(map(tuple, b.namespaces()))


def go(*kits, ontology=None, prepare=None):
    """A scripted run and its final state."""
    scenario = scenarios.Run(*(kits or (CORE,)), **({"ontology": ontology} if ontology else {}))
    if prepare:
        prepare(scenario)
    scenario.system = System(scenario.config, models=scenario.models, run_id_factory=lambda: scenario.run_id,
                             ontology_linker_runner_factory=scenario.linker_factory)
    scenario.result, scenario.state = scenario.system.generate_with_state(scenario.request)
    return scenario


def main():
    equivalence_checks()
    ownership_checks()
    consumer_checks()
    parse_checks()
    isolation_checks()
    lifecycle_checks()
    error_checks()
    structural_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


# -- same data -----------------------------------------------------------------------------------------------

def equivalence_checks():
    scenario = go(CORE, SPARQL, ontology=UNION)
    graph, terms = reference(scenario.request)
    state = scenario.state
    check("ontology_graph: the shared parse's RDF graph (isomorphic, blank nodes included; the same namespace "
          "bindings)",
          isinstance(state["ontology_graph"], Graph) and same_graph(state["ontology_graph"], graph)
          and any(isinstance(node, BNode) for node in state["ontology_graph"].subjects()))
    check("ontology_terms: exactly the shared parse's catalog — the same terms, fields and order",
          state["ontology_terms"] == terms and len(terms) > 0
          and [t["full_iri"] for t in state["ontology_terms"]] == [t["full_iri"] for t in terms])
    check("ontology_terms order: by type, then case-insensitive label (ontology_entities' own order: ex:Zine "
          "'Album' first, not by IRI), deterministic from run to run",
          [(t["type"], t["label"].lower()) for t in state["ontology_terms"]]
          == sorted((t["type"], t["label"].lower()) for t in terms)
          and state["ontology_terms"][0]["full_iri"] == EX + "Zine"
          and go(CORE, SPARQL, ontology=UNION).state["ontology_terms"] == state["ontology_terms"])


def ownership_checks():
    failed = scenarios.Run(CORE)
    failed.linker.failing["C1"] = ConnectionError("endpoint down")
    failed.system = System(models=failed.models, run_id_factory=lambda: failed.run_id,
                           ontology_linker_runner_factory=failed.linker_factory)
    failed.result, failed.state = failed.system.generate_with_state(failed.request)
    # a Linker failure is recovered, and no longer a stop to observe here.
    check("the resources exist without any agent producing them: the Linker failed on every constraint, the state "
          "still holds the run's graph and terms",
          any("the Linker failed" in str(a["basis"]) for a in failed.state.get("semantic_assumptions") or [])
          and same_graph(failed.state["ontology_graph"], reference(failed.request)[0])
          and failed.state["ontology_terms"] == reference(failed.request)[1])
    no_constraints = scenarios.Run(CORE)
    no_constraints.models["decomposer"].replies[0] = ConnectionError("down")
    no_constraints.system = System(models=no_constraints.models,
                                   ontology_linker_runner_factory=no_constraints.linker_factory)
    _, state = no_constraints.system.generate_with_state(no_constraints.request)
    check("installed before any agent runs: even a run that decomposes nothing has them",
          state["system_error"] is not None and isinstance(state["ontology_graph"], Graph)
          and state["ontology_terms"])


# -- consumers -----------------------------------------------------------------------------------------------

class Recording(OntologyContextAgent):
    """Ontology Context recording the graph and terms each call reads."""

    seen = []

    def __call__(self, state):
        Recording.seen.append((state.get("ontology_graph"), state.get("ontology_terms")))
        return super().__call__(state)


def consumer_checks():
    original = system_module.OntologyContextAgent
    system_module.OntologyContextAgent, Recording.seen = Recording, []
    try:
        scenario = go(CORE, SPARQL)
    finally:
        system_module.OntologyContextAgent = original
    graph, terms = reference(scenario.request)
    check("one run, one graph: Ontology Context reads the state's graph and terms for C1 and C2 — the same objects, "
          "never copied or parsed again per constraint",
          len(Recording.seen) == 2 and all(g is scenario.state["ontology_graph"] for g, _ in Recording.seen)
          and all(t is scenario.state["ontology_terms"] for _, t in Recording.seen))
    state = scenario.state
    rebuilt = [OntologyContextAgent()({**system_module._view(state, cid), "ontology_graph": graph,
                                       "ontology_terms": terms})["ontology_contexts"][0] for cid in ("C1", "C2")]
    check("Ontology Context: its output with the run's resources is the one a fresh parse of the ontology gives",
          state["ontology_contexts"] == rebuilt)
    known, prefixes = lexical_scope(state["ontology_graph"], "")
    known_ref, prefixes_ref = lexical_scope(graph, "")
    iris = [t["full_iri"] for t in terms] + [EX + "Nothing", "http://example.org/other#x"]
    check("the grounder and the direct synthesizer (lexical_scope on the state's graph): the same prefixes and the "
          "same verdict on every IRI",
          prefixes == prefixes_ref and [known(i) for i in iris] == [known_ref(i) for i in iris])
    expanding = scenarios.Run(CORE, grounder=[scenarios.more_context(["author"])("C1"), CORE["ground"]("C1")])
    expanding.system = System(models=expanding.models, run_id_factory=lambda: "run-fixed",
                              ontology_linker_runner_factory=expanding.linker_factory)
    result, final = expanding.system.generate_with_state(expanding.request)
    expansions = [e for e in result.details["execution_trace"]["events"] if e["node"] == "expand_grounding_context"]
    check("context expansion: RETRIEVE_MORE_CONTEXT expands from the run's graph (one round, expanded), the run valid",
          result.valid and [e["outcome"] for e in expansions] == ["expanded"]
          and final["ontology_contexts"][0]["expansions"])


# -- one parse, isolated runs --------------------------------------------------------------------------------

class Parses:
    """Counts the ontology parses (the shared cache's parse function), from an empty cache."""

    def __enter__(self):
        self.count, self.original = 0, ontology_module.parse_ontology_graph
        SHARED_ONTOLOGIES.clear()

        def parse(*args, **kwargs):
            self.count += 1
            return self.original(*args, **kwargs)

        ontology_module.parse_ontology_graph = parse
        return self

    def __exit__(self, *exc):
        ontology_module.parse_ontology_graph = self.original


def parse_checks():
    with Parses() as parses:
        scripted = go(CORE, SPARQL)
    check("a scripted Linker: the ontology parsed once for the run — preparation and the run's resources share it",
          parses.count == 1)
    with Parses() as parses, linker_config.Builds() as builds:
        linked = linker_config.configured_run(linker_config.LEXICAL, CORE, SPARQL)
    linker_graph = builds.calls[0][0]
    check("the productive Linker: still one parse — the Linker's graph is a private copy of the same shared parse, "
          "isomorphic to the run's resource, never the same object",
          parses.count == 1 and same_graph(linker_graph, linked.state["ontology_graph"])
          and linker_graph is not linked.state["ontology_graph"]
          and linked.state["ontology_terms"] == reference(linked.request)[1])
    check("whichever runner links, the same resources",
          scripted.state["ontology_terms"] == linked.state["ontology_terms"]
          and same_graph(scripted.state["ontology_graph"], linked.state["ontology_graph"]))


def isolation_checks():
    run_a = go(CORE)
    run_b = go(CORE, ontology=UNION)
    names = lambda state: {t["full_iri"] for t in state["ontology_terms"]}  # noqa: E731
    check("two runs, two ontologies: their own graph and terms (Magazine and issue only in run B)",
          {EX + "Magazine", EX + "issue"} <= names(run_b.state) - names(run_a.state)
          and len(run_b.state["ontology_graph"]) > len(run_a.state["ontology_graph"]))
    first, second = go(CORE), go(CORE)
    marker = (URIRef(EX + "Marker"), RDF.type, OWL.Class)
    first.state["ontology_graph"].add(marker)
    third = go(CORE)
    check("the same ontology in two runs: never one mutable graph — a change to run A's graph reaches neither run B "
          "nor a later run",
          first.state["ontology_graph"] is not second.state["ontology_graph"]
          and marker not in second.state["ontology_graph"] and marker not in third.state["ontology_graph"]
          and first.state["ontology_terms"] is not second.state["ontology_terms"])


def lifecycle_checks():
    scenario = go(CORE)

    class Capturing(ResumeGraph):
        def invoke(self, state, config):
            self.state = state
            return super().invoke(state, config)

    resume = Capturing()
    scenario.system._resume_graph = resume
    scenario.system._recoverable = lambda state, cids: True
    originals = system_module.profile_report, system_module.with_profile_report
    system_module.profile_report = lambda *args, **kwargs: {"profiles": []}
    system_module.with_profile_report = lambda validation, report: validation
    try:
        with Parses() as parses:
            scenario.system.recover_document(scenario.state, {"C1": []}, Graph(), "Text2SHACL")
    finally:
        system_module.profile_report, system_module.with_profile_report = originals
    check("recover_document: the resumed state carries the run's own resources (the same graph object), nothing "
          "parsed or built again",
          resume.state["ontology_graph"] is scenario.state["ontology_graph"]
          and resume.state["ontology_terms"] is scenario.state["ontology_terms"] and parses.count == 0)


def error_checks():
    scenario = scenarios.Run(CORE, ontology="@prefix ex: <http://example.org/lib#> .\nex:Book a ex:Class ;;; broken")
    scenario.system = System(models=scenario.models, ontology_linker_runner_factory=scenario.linker_factory)
    result, state = scenario.system.generate_with_state(scenario.request)
    error = result.details["system_error"] or {}
    check("a malformed ontology: as before, invalid_configuration at input.ontology during preparation (node "
          "configure), before any model call, no run state",
          error.get("type") == "invalid_configuration" and error["message"].startswith("input.ontology")
          and error.get("node") == "configure" and scenario.calls() == {} and state is None)


def structural_checks():
    orchestrator = inspect.getsource(system_module.FullWorkflow._run_local)
    check("structural: the orchestrator never takes them from an agent's output",
          "ontology_graph" not in orchestrator and "ontology_terms" not in orchestrator)
    producer = inspect.getsource(System._prepare) + inspect.getsource(System._generate)
    check("structural: the producer (the run's preparation and initial state) reads no agent's output",
          not any(word in producer for word in ("target_identifier", "TargetIdentifier", "ConstraintIdentification",
                                                "target_identifications")))
    code = ("import sys, text2shacl.ontology, text2shacl.ontology.graph_cache\n"
            "print(sorted(m for m in sys.modules if m.startswith('text2shacl.workflows')))")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.path.join(REPO, "src"), "PYTHONDONTWRITEBYTECODE": "1"})
    check("the resources' helpers (text2shacl.ontology, text2shacl.ontology.graph_cache) import no agent or state",
          done.returncode == 0 and done.stdout.strip() == "[]")


if __name__ == "__main__":
    sys.exit(main())
