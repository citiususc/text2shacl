"""One constraint grounded end to end with a run's real resources (``understanding/grounder_runtime``): Linker
result -> target selection -> context retrieval (the context seed and the configured seeds, no ``.T`` / ``.P``) ->
``ConstraintGroundingInput`` -> the Semantic Grounder, through a per-run runner on the role ``grounder`` — never a
candidate or a resolution. Supplementary IRIs are values only.

Real ontology graph and retrieval, real ``select_target`` and request projections, the request's real supplementary
rules; scripted model replies. No provider.

    python tests/integration/workflows/test_ontology_grounding_slice.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import ast
import copy
import inspect
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

import tests.support.workflow as scenarios  # noqa: E402
from tests.unit.understanding.test_ontology_semantic_grounder import Script, cardinality, error_type, grounded, payload_of  # noqa: E402
from tests.support.target_selection import Model, linking, pick, term  # noqa: E402

import text2shacl.understanding.grounding.grounder as core  # noqa: E402
from text2shacl.workflows.base import GenerationRequest, RequestedTarget, SupplementaryValue  # noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.understanding.grounding import factory as runtime# noqa: E402
from text2shacl.workflows.state import WorkflowState  # noqa: E402
from text2shacl.runtime.tracing.recorder import RecordingModel  # noqa: E402
from text2shacl.ontology import ontology_entities, shared_ontology_graph  # noqa: E402
from text2shacl.understanding.grounding.grounder import unauthorized_terms  # noqa: E402
from text2shacl.understanding.target_selection.result import constraint_target_selection  # noqa: E402
from text2shacl.understanding.target_selection.selector import select_target  # noqa: E402
from text2shacl.config import AGENT_ROLES  # noqa: E402

CHECKS = []
LIB = scenarios.EX
BOOK, AUTHOR, PERSON, PAGES, B1 = (LIB + n for n in ("Book", "author", "Person", "pages", "b1"))
WRITTEN_BY, ALICE = LIB + "writtenBy", LIB + "Alice"
CLASS, OBJECT, DATATYPE = ["class"], ["object_property"], ["datatype_property"]
ONTOLOGY = scenarios.ONTOLOGY + ("ex:b1 a ex:Book ; rdfs:label \"b1\" .\n"
                                 "ex:writtenBy a owl:ObjectProperty ; rdfs:label \"written by\" ;\n"
                                 "    rdfs:domain ex:Book .\n"
                                 "ex:Alice a ex:Person ; rdfs:label \"Alice\" .\n")
GRAPH = shared_ontology_graph(ONTOLOGY)
TERMS = ontology_entities(GRAPH)
SCOPE = "Every Book must have an author."


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def constraint(text=SCOPE, cid="C1"):
    return {"constraint_id": cid, "source_requirement": text, "text": text, "logical_operator": None}


def request(target=None, values=(), domain="Library cataloguing."):
    return GenerationRequest(constraint=SCOPE, ontology=ONTOLOGY, target=target, supplementary_values=tuple(values),
                             domain_context=domain)


def runner_for(model, req=None, run_id="run-A"):
    return runtime.semantic_grounder_runner_factory(req or request(), run_id, {"grounder": model})


def textual(result, text=SCOPE, ref="T1"):
    return constraint_target_selection(result["constraint_id"], select_target(result, scope_text=text,
                                                                                model=Model(pick(ref))))


def configured_selection(result, runner, kind, text=SCOPE):
    target = [t for t in runner.configured_terms if t["role"] == "target"]
    return constraint_target_selection(result["constraint_id"], select_target(
        result, scope_text=text, model=None, configured_terms=target, configured_target_kind=kind))


def slice_(result, selection, runner, text=SCOPE, cid="C1", **kwargs):
    return runtime.ground_constraint_slice(constraint=constraint(text, cid), linking_result=result,
                                           target_selection=selection, graph=GRAPH, terms=TERMS, runner=runner,
                                           **kwargs)


def entity_iris(piece):
    return {e["iri"] for e in piece.retrieved.context["entities"]}


def sources(piece, uri):
    return next((a["sources"] for a in piece.retrieved.anchors if a["uri"] == uri), None)


LINKED = linking(SCOPE, term("Book", "CLASS", BOOK, CLASS), term("author", "PROPERTY", AUTHOR, OBJECT))


def main():
    end_to_end_checks()
    configured_checks()
    authorization_checks()
    supplementary_checks()
    retrieval_checks()
    lifecycle_checks()
    boundary_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


# -- one constraint, end to end ----------------------------------------------------------------------------

def end_to_end_checks():
    model = Script(grounded(cardinality()))
    piece = slice_(LINKED, textual(LINKED), runner_for(model))
    meaning = piece.execution.outcome["semantic_constraint"]
    check("textual, end to end: Book and author linked, the selection's Book; context retrieved around them from the "
          "real graph; the new grounder's meaning: focus Book / CLASS, author's path — one model call",
          {BOOK, AUTHOR} <= entity_iris(piece) and piece.retrieved.context["status"] == "READY"
          and meaning["focus"]["entity_iri"] == BOOK and meaning["focus"]["target_kind"] == "CLASS"
          and meaning["expression"]["path"]["steps"][0]["property_iri"] == AUTHOR
          and piece.execution.model_calls == 1)
    payload = payload_of(model)
    check("the grounder got the retrieved evidence and the request's domain context — and no candidate, "
          "identification or pseudo-mention",
          payload["evidence"]["facts"] and payload["domain_context"] == "Library cataloguing."
          and not any(word in json.dumps(payload) for word in ("candidate", "target_mention_id", "C1.T", "C1.P",
                                                                "C1.V", "unresolved")))
    check("the evidence is the retrieved context's (grounding_evidence), entities and facts alike",
          [e["iri"] for e in piece.evidence["entities"]] == [e["iri"] for e in piece.retrieved.context["entities"]]
          and [f["fact_id"] for f in piece.evidence["facts"]]
          == [f["fact_id"] for f in piece.retrieved.context["facts"]])
    check("the small ontology's vocabulary is appended as evidence (no pseudo-mention, no source), and authorizes "
          "nothing",
          {t["full_iri"] for t in TERMS} <= entity_iris(piece)
          and all(e["anchor_sources"] == [] for e in piece.retrieved.context["entities"]
                  if e["iri"] not in (BOOK, AUTHOR) and e["distance"] > 2)
          and [t["uri"] for t in payload["authorized_terms"]] == [BOOK, AUTHOR])
    context = piece.retrieved.context
    by_iri = {e["iri"]: e for e in context["entities"]}
    check("typed provenance: the record keeps its canonical retrieval anchors, and each anchor entity its link "
          "sources (mention and link id) — no anchor_mention_ids",
          context["retrieval_anchors"] == piece.retrieved.anchors
          and {"source": "link", "mention_id": "C1.M1", "link_id": "L:C1.M1#1"} in by_iri[BOOK]["anchor_sources"]
          and {"source": "link", "mention_id": "C1.M2", "link_id": "L:C1.M2#1"} in by_iri[AUTHOR]["anchor_sources"]
          and all("anchor_mention_ids" not in e for e in context["entities"]))
    zero = runner_for(Script(grounded(cardinality())))
    check("zero context: the runner grounds from the input alone", zero(piece.grounding_input).error is None)


# -- configured target and property ------------------------------------------------------------------------

def configured_checks():
    node_text = "The book b1 must have an author."
    result = linking(node_text, term("author", "PROPERTY", AUTHOR, OBJECT))
    # A1 the linked author, A2 the configured target b1 — the focus only: the path is the author.
    runner = runner_for(Script(grounded(cardinality("A1"))), request(RequestedTarget(iri=B1, kind="NODE")))
    piece = slice_(result, configured_selection(result, runner, "NODE", node_text), runner, node_text)
    focus = piece.execution.outcome["semantic_constraint"]["focus"]
    entities = {e["iri"]: e for e in piece.retrieved.context["entities"]}
    check("configured NODE ex:b1, named by no mention: its configured seed walks it (its class Book from distance 0, "
          "the instance retrieval), authorized by its ConfiguredTerm, the focus NODE b1 — no .T",
          sources(piece, B1) == [{"source": "configured", "configured_term_id": "ev:run-A.configuration:1",
                                  "role": "target"}]
          and entities[B1]["distance"] == 0 and entities[BOOK]["distance"] == 0
          and focus == {"entity_iri": B1, "mention_id": None, "supporting_fact_ids": [], "target_kind": "NODE",
                        "origin": "CONFIGURED"} and ".T" not in json.dumps(piece.retrieved.context))
    text = "Every Book must have a creator."
    result = linking(text, term("Book", "CLASS", BOOK, CLASS))
    model = Script(grounded(cardinality("A2")))
    runner = runner_for(model, request(RequestedTarget(property_iri=AUTHOR)))
    piece = slice_(result, textual(result, text), runner, text)
    check("configured property ex:author, named by no mention: seeds retrieval, authorized (role property), the "
          "grounder's configured property, used by the condition — no .P",
          sources(piece, AUTHOR) == [{"source": "configured", "configured_term_id": "ev:run-A.configuration:2",
                                      "role": "property"}]
          and payload_of(model)["configured_properties"] == ["A2"] and piece.execution.error is None
          and ".P" not in json.dumps(piece.retrieved.context))
    model = Script(grounded(cardinality("A3")))  # A1 the linked book, A2 the target b1, A3 the property author
    runner = runner_for(model, request(RequestedTarget(iri=B1, kind="NODE", property_iri=AUTHOR)))
    result = linking(node_text, term("book", "CLASS", BOOK, CLASS))
    piece = slice_(result, configured_selection(result, runner, "NODE", node_text), runner, node_text)
    terms = [t for t in core.authorized_terms(piece.grounding_input) if t["source"] == "configured"]
    check("configured target and property together: two ids (…:1 target, …:2 property), both URIs retrieved and "
          "authorized, the focus the target alone, the property obligation met",
          [(t["ref"], t["role"], t["uri"]) for t in terms]
          == [("ev:run-A.configuration:1", "target", B1), ("ev:run-A.configuration:2", "property", AUTHOR)]
          and sources(piece, B1) and sources(piece, AUTHOR)
          and piece.execution.outcome["semantic_constraint"]["focus"]["entity_iri"] == B1)
    runner = runner_for(Script(grounded(cardinality())), request(RequestedTarget(iri=BOOK, kind="CLASS")))
    piece = slice_(LINKED, configured_selection(LINKED, runner, "CLASS"), runner)
    check("textual and configured on one URI (Book linked and configured): one retrieval URI with both sources; "
          "authorized by both",
          [a["uri"] for a in piece.retrieved.anchors].count(BOOK) == 1
          and [s["source"] for s in sources(piece, BOOK)] == ["link", "configured"]
          and sorted(t["source"] for t in core.authorized_terms(piece.grounding_input) if t["uri"] == BOOK)
          == ["configured", "link"])
    unlinked = linking(SCOPE, term("Book", "CLASS", None), term("author", "PROPERTY", AUTHOR, OBJECT))
    none_selection = constraint_target_selection("C1", select_target(unlinked, scope_text=SCOPE, model=None))
    model = Script()
    piece = slice_(unlinked, none_selection, runner_for(model))
    check("no target: the context is retrieved (the slice composes), the grounding is no_target with 0 model calls",
          error_type(piece.execution) == "no_target" and model.calls == [] and piece.retrieved.context["entities"])


# -- authorization -----------------------------------------------------------------------------------------

def authorization_checks():
    model = Script(*[grounded({"kind": "CARDINALITY", "path": [{"property": "X1"}], "min_count": 1})] * 2)
    piece = slice_(LINKED, textual(LINKED), runner_for(model))
    payload = payload_of(model)
    written = next(e for e in payload["evidence"]["entities"] if e["iri"] == WRITTEN_BY)
    check("a context-only property: retrieval reached ex:writtenBy (DOMAIN Book), the grounder sees it as evidence "
          "(an X ref) — and using it is unauthorized_term",
          written["ref"].startswith("X") and error_type(piece.execution) == "unauthorized_term")
    model = Script(*[grounded({"kind": "CARDINALITY", "path": [{"property": written["ref"]}], "min_count": 1})] * 2)
    check("its X ref in the condition -> unauthorized_term",
          error_type(slice_(LINKED, textual(LINKED), runner_for(model)).execution) == "unauthorized_term")
    candidates = copy.deepcopy(LINKED)
    candidates["decisions"][1]["candidate_uris"] = [AUTHOR, WRITTEN_BY]
    model = Script(*[grounded({"kind": "CARDINALITY", "path": [{"property": WRITTEN_BY}], "min_count": 1})] * 2)
    piece = slice_(candidates, textual(candidates), runner_for(model))
    check("a candidate the Linker did not choose (writtenBy, beside the chosen author): not authorized, absent from "
          "the authorized terms even though retrieval describes it -> unauthorized_term",
          WRITTEN_BY not in [t["uri"] for t in payload_of(model)["authorized_terms"]]
          and error_type(piece.execution) == "unauthorized_term")


# -- supplementary values ----------------------------------------------------------------------------------

def supplementary_checks():
    values = [SupplementaryValue(ALICE, "IRI")]
    reply = grounded({"kind": "REQUIRED_VALUE", "path": [{"property": "A2"}],
                      "value": {"supplementary_value": "SV1", "language_evidence": "NONE"}})
    runner = runner_for(Script(reply), request(values=values))
    piece = slice_(LINKED, textual(LINKED), runner)
    meaning = piece.execution.outcome["semantic_constraint"]
    check("a supplementary IRI as a value: resolved by the request's rules (adapted in the runtime), a value of the "
          "meaning, recorded as supplementary, no EntityLink needed, never an authorized term",
          meaning["expression"]["value"] == {"iri": ALICE}
          and meaning["provenance"]["supplementary_values"] == [{"value": ALICE, "interpreted_as": "IRI",
                                                                "resolved_by": "EXPLICIT"}]
          and ALICE not in [t["uri"] for t in core.authorized_terms(piece.grounding_input)]
          and unauthorized_terms(meaning, piece.grounding_input) == [])
    attempts = {
        "a path property": {"kind": "CARDINALITY", "path": [{"property": "SV1"}], "min_count": 1},
        "a class": {"kind": "VALUE_TYPE", "path": [{"property": "A2"}], "class": "SV1"},
        "its IRI as a path property": {"kind": "CARDINALITY", "path": [{"property": ALICE}], "min_count": 1},
    }
    outcomes = {}
    for label, expression in attempts.items():
        runner = runner_for(Script(grounded(expression), grounded(expression)), request(values=values))
        outcomes[label] = error_type(slice_(LINKED, textual(LINKED), runner).execution)
    focus = {**grounded(cardinality()), "focus": {"entity": "SV1"}}
    runner = runner_for(Script(focus, focus), request(values=values))
    outcomes["the focus"] = error_type(slice_(LINKED, textual(LINKED), runner).execution)
    check(f"a supplementary IRI anywhere but a value — path property, class, its raw IRI, the focus — is refused "
          f"({outcomes})",
          outcomes == {"a path property": "invalid_reference", "a class": "invalid_reference",
                       "its IRI as a path property": "unauthorized_term", "the focus": "invalid_schema"})
    forced = copy.deepcopy(meaning)
    forced["expression"]["path"]["steps"][0]["property_iri"] = ALICE
    check("and in a meaning forced by hand: a supplied IRI is exempt only as a value — as a path property it is "
          "unauthorized", unauthorized_terms(forced, piece.grounding_input) == [ALICE])
    literal = [SupplementaryValue("A-17", "LITERAL")]
    reply = grounded({"kind": "VALUE_IN", "path": [{"property": "A2"}],
                      "values": [{"supplementary_value": "SV1", "language_evidence": "NONE"}]})
    piece = slice_(LINKED, textual(LINKED), runner_for(Script(reply), request(values=literal)))
    pages_text = "Every Book must have pages."
    pages = linking(pages_text, term("Book", "CLASS", BOOK, CLASS), term("pages", "PROPERTY", PAGES, DATATYPE))
    reply = grounded({"kind": "VALUE_IN", "path": [{"property": "A2"}],
                      "values": [{"supplementary_value": "SV1", "language_evidence": "NONE"}]})
    ambiguous = slice_(pages, textual(pages, pages_text),
                       runner_for(Script(reply), request(values=[SupplementaryValue("42", "AMBIGUOUS")])), pages_text)
    check("an AMBIGUOUS supplementary value is resolved from the retrieved evidence (pages: a datatype property "
          "ranging over integers)",
          ambiguous.execution.outcome["semantic_constraint"]["expression"]["values"]
          == [{"lexical_form": "42", "datatype": "INTEGER"}]
          and ambiguous.execution.outcome["semantic_constraint"]["provenance"]["supplementary_values"][0]["resolved_by"]
          == "ONTOLOGY")
    check("a supplementary literal stays a literal value, as before",
          piece.execution.outcome["semantic_constraint"]["expression"]["values"]
          == [{"lexical_form": "A-17", "datatype": "STRING"}])


# -- RETRIEVE_MORE_CONTEXT ---------------------------------------------------------------------------------

def retrieval_checks():
    probe = Script(grounded(cardinality()))
    slice_(LINKED, textual(LINKED), runner_for(probe))
    x_ref = next(e["ref"] for e in payload_of(probe)["evidence"]["entities"] if e["iri"] == WRITTEN_BY)
    # A structured question about authorized terms; an evidence-only X ref is no subject of one.
    ask = {"status": "RETRIEVE_MORE_CONTEXT", "question": "DOMAIN_RANGE", "term_refs": ["A2"], "detail": "more"}
    piece = slice_(LINKED, textual(LINKED), runner_for(Script(ask)))
    request_ = piece.execution.outcome["retrieval_request"]
    x_asked = slice_(LINKED, textual(LINKED), runner_for(Script({**ask, "term_refs": ["A2", x_ref]},
                                                                {**ask, "term_refs": ["A2", x_ref]})))
    check("a question naming an evidence-only entity (X) is refused (invalid_reference)",
          error_type(x_asked.execution) == "invalid_reference")
    check("RETRIEVE_MORE_CONTEXT comes back as it is, for the caller: its question about an authorized term, no "
          "meaning, no authorization added, no resolutions",
          piece.execution.outcome["status"] == "RETRIEVE_MORE_CONTEXT"
          and request_["additional_anchor_iris"] == [AUTHOR] and request_["question"] == "DOMAIN_RANGE"
          and piece.execution.outcome["semantic_constraint"] is None
          and "resolutions" not in json.dumps(piece.execution.outcome)
          and WRITTEN_BY not in [t["uri"] for t in core.authorized_terms(piece.grounding_input)])
    final = slice_(LINKED, textual(LINKED), runner_for(Script(ask, ask)), final_attempt=True)
    check("the same request on a final attempt: refused by the core (invalid_schema), given explicitly to the runner",
          error_type(final.execution) == "invalid_schema" and final.execution.model_calls == 2)


# -- lifecycle ---------------------------------------------------------------------------------------------

class Recorder:
    def __init__(self):
        self.calls = []

    def model_call(self, role, model_name, messages, reply, error, duration_ms):
        self.calls.append(role)


def lifecycle_checks():
    check("the model role is inference.agents.grounder: no other grounder role",
          runtime.GROUNDER_ROLE == "grounder" and "grounder" in system_module.MODEL_ROLES
          and "grounder" in AGENT_ROLES and not any("semantic_grounder" in role for role in AGENT_ROLES))
    recorder, model = Recorder(), Script(grounded(cardinality()))
    traced = RecordingModel(model, recorder, "grounder")
    other = Script()
    runner = runtime.semantic_grounder_runner_factory(request(), "run-A", {"grounder": traced, "decomposer": other})
    slice_(LINKED, textual(LINKED), runner)
    check("traced like every agent: the run's 'grounder' model, wrapped by its recorder, records the call under "
          "'grounder' — never another role's model",
          runner.model is traced and recorder.calls == ["grounder"] and other.calls == [])
    parses, original = [], runtime.shared_ontology_graph
    runtime.shared_ontology_graph = lambda *a, **k: parses.append(1) or original(*a, **k)
    try:
        model = Script()
        lazy = runtime.semantic_grounder_runner_factory(request(values=[SupplementaryValue(ALICE, "IRI")]), "run-L",
                                                        {"grounder": model})
        built = (list(parses), list(model.calls))
        reply = grounded({"kind": "REQUIRED_VALUE", "path": [{"property": "A2"}],
                          "value": {"supplementary_value": "SV1", "language_evidence": "NONE"}})
        model.replies += [reply, reply]
        slice_(LINKED, textual(LINKED), lazy)
        slice_(LINKED, textual(LINKED), lazy)
    finally:
        runtime.shared_ontology_graph = original
    check("lazy: the factory calls no model and parses nothing; the graph its supplementary rules read is taken on "
          "first need, once per run", built == ([], []) and len(parses) == 1)
    req_a = request(RequestedTarget(iri=BOOK, kind="CLASS"), [SupplementaryValue("A-1", "LITERAL")], "domain A")
    req_b = request(RequestedTarget(iri=BOOK, kind="CLASS"), [SupplementaryValue("B-2", "LITERAL")], "domain B")
    model_a, model_b = Script(grounded(cardinality())), Script(grounded(cardinality()))
    runner_a, runner_b = runner_for(model_a, req_a, "run-A"), runner_for(model_b, req_b, "run-B")
    piece_a = slice_(LINKED, configured_selection(LINKED, runner_a, "CLASS"), runner_a)
    piece_b = slice_(LINKED, configured_selection(LINKED, runner_b, "CLASS"), runner_b)
    check("two runs: their own models, configured-term ids (run-A / run-B), domain contexts and supplementary values",
          len(model_a.calls) == len(model_b.calls) == 1
          and piece_a.grounding_input["target_selection"]["configured_terms"][0]["evidence_id"].startswith("ev:run-A.")
          and piece_b.grounding_input["target_selection"]["configured_terms"][0]["evidence_id"].startswith("ev:run-B.")
          and payload_of(model_a)["domain_context"] == "domain A"
          and payload_of(model_b)["domain_context"] == "domain B"
          and payload_of(model_a)["supplementary_values"][0]["value"] == "A-1"
          and payload_of(model_b)["supplementary_values"][0]["value"] == "B-2")
    # C1: A1 Book, A2 the configured author; C2: A1 Book, A2 pages, A3 the configured author.
    model = Script(grounded(cardinality("A2")), grounded(cardinality("A3")))
    runner = runner_for(model, request(RequestedTarget(property_iri=AUTHOR)))
    second = "Every Book must have pages and an author."
    first_result = linking(SCOPE, term("Book", "CLASS", BOOK, CLASS))
    second_result = linking(second, term("Book", "CLASS", BOOK, CLASS), term("pages", "PROPERTY", PAGES, DATATYPE),
                            cid="C2")
    one = slice_(first_result, textual(first_result), runner)
    two = slice_(second_result, textual(second_result, second), runner, second, "C2")
    check("one run, two constraints: one runner; each its own input, target and evidence; the requirement-scoped "
          "property the same term (same id) in both",
          one.grounding_input["constraint_id"] == "C1" and two.grounding_input["constraint_id"] == "C2"
          and [p["evidence_id"] for p in one.grounding_input["property_terms"]]
          == [p["evidence_id"] for p in two.grounding_input["property_terms"]] == ["ev:run-A.configuration:2"]
          and one.execution.error is None and two.execution.error is None
          and two.execution.outcome["semantic_constraint"]["constraint_id"] == "C2")


# -- the boundary ------------------------------------------------------------------------------------------

def boundary_checks():
    used = set()
    for module in (runtime, core, sys.modules["text2shacl.understanding.context.seed"],
                   sys.modules["text2shacl.understanding.context.retrieval"], sys.modules["text2shacl.understanding.grounding.grounding_input"]):
        for node in ast.walk(ast.parse(inspect.getsource(module))):  # imports and code; never a docstring
            if isinstance(node, ast.ImportFrom):
                used |= {node.module or "", *(alias.name for alias in node.names)}
            elif isinstance(node, ast.Import):
                used |= {alias.name for alias in node.names}
            elif isinstance(node, ast.Name):
                used.add(node.id)
            elif isinstance(node, ast.Attribute):
                used.add(node.attr)
    removed = {"target_identifications", "target_entity_iri", "target_mention_id", "effective_identification",
               "selected_by", "ConstraintIdentification", "TargetIdentifierAgent", "resolutions",
               "compare_constraint_linking"}
    check("no removed symbol in the slice's modules (their imports and code): no target identification or its "
          "fields, effective_identification, resolutions, Target Identifier or comparator",
          not removed & used and not any(name.endswith(("target_identifier", "ontology_linking_comparison"))
                                        for name in used))
    names = set(WorkflowState.__annotations__)
    check("one grounding-input field (constraint_grounding_inputs, written by the ground phase): no slice, "
          "context-seed or other grounding-input field",
          [name for name in names if any(word in name for word in ("grounding_input", "slice", "context_seed"))]
          == ["constraint_grounding_inputs"])
    plain = system_module.FullWorkflow(models={"default": scenarios.ScriptedModel()})
    check("no slice node: the graph's nodes are the pipeline's and its loops'",
          set(plain._graph.get_graph().nodes) - {"__start__", "__end__"}
          == set(system_module._LINEAR) | {loop[1] for loop in system_module._LOOPS.values()})


if __name__ == "__main__":
    sys.exit(main())
