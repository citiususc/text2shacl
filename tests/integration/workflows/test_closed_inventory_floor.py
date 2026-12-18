"""CLOSED semantic grounding — the requirement-level inventory is a floor the model cannot discard.

    python tests/integration/workflows/test_closed_inventory_floor.py

The NL interpretation audit (private knowledge base, archive/evaluation_retired_R024/nl_interpretation_audit/REPORT.md, D.7 and G.1) found 24 of 48 historical
Grounder CLOSED replies that received a non-empty ``requirement_properties`` inventory declaring no property at all
(``declared_properties: []``): a closed NodeShape that rejects every property its own requirement describes. The
contract:

  K  the reader's floor: every inventory IRI a focus-level, positive-polarity CLOSED neither declares nor ignores is
     declared by code (the reply's own declared properties first), cited in the provenance, recorded
     (``closed_properties_completed``); a valid empty inventory stays empty; NOT / XOR / an IF_THEN condition /
     EVERY_VALUE are left as the reply wrote them; rdf:type stays ignored, never declared.
  S  executable SHACL (pySHACL on small conforming / non-conforming graphs): declared properties are accepted, an
     unexpected property is rejected, CLOSED next to other constraints on the same NodeShape keeps both meanings.
  G  incompleteness is reported, never silent: ``requirement_inventory_gaps`` (records only) and the document
     warning ``COMPLETION / closed_inventory_incomplete``.
  Y  the system end to end (scripted models), with and without the Document Composer (Guidance v2 default plan and a
     merge-everything plan): the closed shape's meaning survives composition.
  H  historical regressions: chemrof-69 C1 (S000070) and chemrof-41 C1 (S000024 / S000049), the replies verbatim.
  M  mutations: each must be caught by the groups above.

Model-free: scripted replies only; no production model is called.
"""

from __future__ import annotations
from tests.support.paths import ROOT as TEST_ROOT

import copy
import json
import os
import sys
import traceback
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from pyshacl import validate  # noqa: E402
from rdflib import RDF, RDFS, SH, Graph, Literal, URIRef  # noqa: E402

import tests.unit.understanding.test_grounder_contract as c12  # noqa: E402
import tests.support.workflow as s  # noqa: E402
import tests.unit.semantic_ir.test_semantic_ir_representability as ir  # noqa: E402
from tests.support.composer_models import PlanComposer, default_plan  # noqa: E402
from tests.support.target_selection import Model, linking, pick, term  # noqa: E402

import text2shacl.understanding.grounding.grounding_input as input_module  # noqa: E402
import text2shacl.understanding.grounding.grounder as grounder  # noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.generation.planning import planner# noqa: E402
from text2shacl.generation import core_generator# noqa: E402
from text2shacl.understanding.grounding.registry_classification import classify  # noqa: E402
from text2shacl.understanding.linking.result import requirement_ref  # noqa: E402
from text2shacl.understanding.target_selection.result import constraint_target_selection  # noqa: E402
from text2shacl.understanding.target_selection.selector import select_target  # noqa: E402
from text2shacl.review.semantic_reviews import classify_reason  # noqa: E402

EX = c12.EX
RDF_TYPE = str(RDF.type)
CHEM = "https://w3id.org/chemrof/"
CLASS, DATATYPE, RDF_PROPERTY = ["class"], ["datatype_property"], ["rdf_property"]
CHECKS, FAILED = [], []
QUIET = [False]


def check(name, condition):
    """``condition``: a value or a zero-argument callable; an exception is a failure, with where it was raised."""
    where = None
    if callable(condition):
        try:
            condition = condition()
        except Exception as exc:  # noqa: BLE001 — a crash is a failed check, reported
            frame = traceback.extract_tb(exc.__traceback__)[-1]
            where = f"{type(exc).__name__}: {exc} @ {os.path.relpath(frame.filename, REPO)}:{frame.lineno}"
            condition = False
    CHECKS.append(bool(condition))
    if not condition:
        FAILED.append((name, where))
    if not QUIET[0]:
        print(f"{'ok  ' if condition else 'FAIL'} {name}" + (f"\n     {where}" if where else ""))


# --- fixtures -----------------------------------------------------------------------------------------------------

def closed(declared, ignored=()):
    return {"kind": "CLOSED", "declared_properties": list(declared), "ignored_properties": list(ignored)}


def grounded_ir(execution):
    assert execution.outcome is not None and execution.outcome["status"] == "GROUNDED", (execution.error,)
    return execution.outcome["semantic_constraint"]


def material_input(text="The data model is strictly closed.", properties=None, *terms):
    """C1 on ex:Material in REQUIREMENT_F (name C2, mass C3 unless ``properties``), with the C1 link ``terms``."""
    value = c12.gi(text, *terms, focus=("CLASS", EX + "Material"), requirement=c12.REQUIREMENT_F,
                   properties=c12.inventory("name", "mass") if properties is None else properties)
    return value


def reader(value):
    return grounder._Reader(value, grounder.grounding_evidence(), (), None, True,
                            grounder.default_constraint_registry())


# A focus node and pySHACL on the compiled artifact ---------------------------------------------------------------

FOCUS = URIRef("urn:fix1:focus")


def artifact_graph(meaning):
    """The real planner, then the real Core generator: the artifact graph a CLOSED meaning compiles to."""
    plan = planner.plan_constraint(meaning, classify(meaning, ir.REGISTRY), ir.REGISTRY,
                                   {"implementation_preference": "AUTO"})
    assert plan["implementation"] == "CORE", plan
    return core_generator.generate_core_artifact(plan, "http://example.org/shapes/", "R1")["graph"]


def conforms(shapes: Graph, focus_class: str, *pairs) -> bool:
    """Whether pySHACL finds the focus (an instance of ``focus_class``) conforming, with the (property, value) pairs."""
    data = Graph()
    data.add((FOCUS, RDF.type, URIRef(focus_class)))
    for prop, value in pairs:
        data.add((FOCUS, URIRef(prop), value))
    shapes_copy = Graph()
    shapes_copy += shapes
    _, report, _ = validate(data, shacl_graph=shapes_copy)
    return FOCUS not in set(report.objects(None, SH.focusNode))


def lit(text):
    return Literal(text)


# --- K: the reader's floor -----------------------------------------------------------------------------------------

def group_k():
    def k1():
        meaning = grounded_ir(c12.ground(material_input(), c12.g(closed([], ["S1"])))[0])
        expression, provenance = meaning["expression"], meaning["provenance"]
        cited = {(e["property_iri"], e["link_id"]) for e in provenance["requirement_properties"]}
        return (c12.strip(expression) == closed([EX + "name", EX + "mass"], [RDF_TYPE])
                and provenance["closed_properties_completed"] == [EX + "name", EX + "mass"]
                and cited == {(EX + "name", "L:C2.M2#1"), (EX + "mass", "L:C3.M2#1")}
                and grounder.unauthorized_terms(meaning, material_input()) == [])
    check("K1 a complete non-empty inventory the reply ignores (declared []): both inventory properties are declared, "
          "cited by their supporting links and recorded as completed", k1)

    def k2():
        meaning = grounded_ir(c12.ground(material_input(), c12.g(closed(["R2"], ["S1"])))[0])
        return (meaning["expression"]["declared_properties"] == [EX + "mass", EX + "name"]
                and meaning["provenance"]["closed_properties_completed"] == [EX + "name"])
    check("K2 a partial selection (only R2): the reply's own order first, the missing inventory property appended", k2)

    def k3():
        meaning = grounded_ir(c12.ground(material_input(), c12.g(closed(["R1", "R2"], ["S1"])))[0])
        return (c12.strip(meaning["expression"]) == closed([EX + "name", EX + "mass"], [RDF_TYPE])
                and "closed_properties_completed" not in meaning["provenance"])
    check("K3 a reply that already declares the whole inventory is unchanged (nothing recorded as completed)", k3)

    def k4():
        value = material_input(properties=[])
        meaning = grounded_ir(c12.ground(value, c12.g(closed([], ["S1"])))[0])
        return (c12.strip(meaning["expression"]) == closed([], [RDF_TYPE])
                and "closed_properties_completed" not in meaning["provenance"]
                and "requirement_properties" not in meaning["provenance"])
    check("K4 a valid empty inventory (no sibling property): CLOSED with no declared property, rdf:type ignored", k4)

    def k5():
        text = "The data model is strictly closed: only colour is allowed."
        value = material_input(text, None, term("colour", "PROPERTY", EX + "colour", DATATYPE))
        meaning = grounded_ir(c12.ground(value, c12.g(closed(["@colour"], ["S1"])))[0])
        return (meaning["expression"]["declared_properties"] == [EX + "colour", EX + "name", EX + "mass"]
                and meaning["provenance"]["closed_properties_completed"] == [EX + "name", EX + "mass"]
                and grounder.unauthorized_terms(meaning, value) == [])
    check("K5 a property linked in the closure's own text (A ref) stays declared; the inventory is added after it", k5)

    def k6():
        meaning = grounded_ir(c12.ground(material_input(), c12.g(closed([], ["S1"])))[0])
        expression = meaning["expression"]
        return RDF_TYPE in expression["ignored_properties"] and RDF_TYPE not in expression["declared_properties"] \
            and not set(expression["declared_properties"]) & set(expression["ignored_properties"])
    check("K6 rdf:type ignored (S1) is never declared; declared and ignored stay disjoint", k6)

    def k7():
        meaning = grounded_ir(c12.ground(material_input(), c12.g(closed([], ["R1", "S1"])))[0])
        return c12.strip(meaning["expression"]) == closed([EX + "mass"], [EX + "name", RDF_TYPE])
    check("K7 an inventory property the reply ignores is allowed already: not declared again (lists stay disjoint)", k7)

    def k8():
        # IR-level positions: only the focus in positive polarity is completed.
        value = material_input()
        r = reader(value)
        inner = lambda: closed([], [RDF_TYPE])  # noqa: E731
        card = {"kind": "CARDINALITY", "path": {"steps": []}, "min_count": 1}
        cases = {
            "root": inner(),
            "AND": {"kind": "LOGICAL", "operator": "AND", "operands": [inner(), copy.deepcopy(card)]},
            "OR": {"kind": "LOGICAL", "operator": "OR", "operands": [inner(), copy.deepcopy(card)]},
            "IF_THEN consequence": {"kind": "IF_THEN", "condition": copy.deepcopy(card), "consequence": inner()},
            "NOT": {"kind": "LOGICAL", "operator": "NOT", "operands": [inner()]},
            "XOR": {"kind": "LOGICAL", "operator": "XOR", "operands": [inner(), copy.deepcopy(card)]},
            "IF_THEN condition": {"kind": "IF_THEN", "condition": inner(), "consequence": copy.deepcopy(card)},
            "EVERY_VALUE": {"kind": "EVERY_VALUE", "path": {"steps": []}, "condition": inner()},
        }
        got = {}
        for name, expression in cases.items():
            r.complete_closures(expression)
            node = next(n for n in grounder._nodes(expression) if n["kind"] == "CLOSED")
            got[name] = node["declared_properties"]
        full, none = [EX + "name", EX + "mass"], []
        expected = {"root": full, "AND": full, "OR": none, "IF_THEN consequence": full,
                    "NOT": none, "XOR": none, "IF_THEN condition": none, "EVERY_VALUE": none}
        return got == expected
    check("K8 positions: the root, AND operands and an IF_THEN consequence are completed; OR, NOT, XOR, an IF_THEN "
          "condition and EVERY_VALUE (a value's closure) are left as written", k8)

    def k9():
        value = material_input()
        r = reader(value)
        expression = closed([], [RDF_TYPE])
        r.complete_closures(expression)
        once = copy.deepcopy(expression)
        r.complete_closures(expression)
        return expression == once
    check("K9 the floor is idempotent (a meaning read twice, as alternatives are, is completed once)", k9)

    def k10():
        model = c12.ground(material_input(), c12.g(closed([], ["S1"])))[1]
        return len(model.calls) == 1
    check("K10 deterministic: completing the closure costs no retry and no further model call", k10)

    def k11():
        text = "The data model is open: other properties are allowed."
        execution = c12.ground(material_input(text), {"status": "NO_CONSTRAINT", "reason_code": "OPEN_SHAPE",
                                                      "phrase": "The data model is open", "detail": None})[0]
        cardinality = c12.ground(c12.gi("A Material must have a name.",
                                        term("name", "PROPERTY", EX + "name", DATATYPE),
                                        focus=("CLASS", EX + "Material"), requirement=c12.REQUIREMENT_F,
                                        properties=c12.inventory("mass")),
                                 c12.g(c12.CARD("name", 1)))[0]
        return c12.status(execution) == "NO_CONSTRAINT" and \
            "closed_properties_completed" not in grounded_ir(cardinality)["provenance"] and \
            grounded_ir(cardinality)["expression"]["kind"] == "CARDINALITY"
    check("K11 no CLOSED, no floor: an open shape stays NO_CONSTRAINT and a non-CLOSED reading with an inventory in "
          "its input is unchanged", k11)

    def k12():
        # No sibling at all (an empty inventory): the meaning's own focus-level properties still bound the closure —
        # the forward first step of each path read at the focus, never an inverse step, never a step read inside
        # EVERY_VALUE (a value's property).
        text = "A Material must have a name, no author of it, and the data model is strictly closed."
        value = c12.gi(text, term("name", "PROPERTY", EX + "name", DATATYPE),
                       term("author", "PROPERTY", EX + "author", ["object_property"]),
                       focus=("CLASS", EX + "Material"), requirement=text, properties=[])
        r = reader(value)
        step = lambda name, inverse=False: {"property_iri": EX + name, "inverse": inverse}  # noqa: E731
        expression = {"kind": "LOGICAL", "operator": "AND", "operands": [
            {"kind": "CARDINALITY", "path": {"steps": [step("name")]}, "min_count": 1},
            {"kind": "CARDINALITY", "path": {"steps": [step("author", True)]}, "max_count": 0},
            {"kind": "EVERY_VALUE", "path": {"steps": [step("part")]},
             "condition": {"kind": "CARDINALITY", "path": {"steps": [step("colour")]}, "min_count": 1}},
            closed([], [RDF_TYPE])]}
        r.complete_closures(expression)
        return expression["operands"][3]["declared_properties"] == [EX + "name", EX + "part"]
    check("K12 an empty inventory: the meaning's own forward focus-level properties (name; the EVERY_VALUE path part) "
          "are declared; an inverse step (author) and a value's property (colour) are not", k12)

    def k13():
        # review R1: an alternative is completed when it is read, stored, and later applied by a fresh reader
        # (chosen_alternative: a person's choice, or AUTOMATIC_ALTERNATIVE): the inventory IRIs it already declares
        # must still be cited, or they are unauthorized.
        value = material_input()
        expression = closed([], [RDF_TYPE])
        reader(value).meaning(expression)
        outcome = grounder.chosen_alternative(value, {"expression": expression})
        meaning = outcome["semantic_constraint"]
        return (c12.strip(meaning["expression"]) == closed([EX + "name", EX + "mass"], [RDF_TYPE])
                and grounder.unauthorized_terms(meaning, value) == []
                and {e["property_iri"] for e in meaning["provenance"]["requirement_properties"]} == {EX + "name",
                                                                                                    EX + "mass"})
    check("K13 a completed alternative applied later by a fresh reader (chosen_alternative) stays authorized: its "
          "inventory IRIs are cited again", k13)

    def k14():
        # review R2: a closure in one OR branch must not import the other branch's properties.
        text = "Either only name is allowed in the closed data model, or it must not have mass."
        value = c12.gi(text, term("name", "PROPERTY", EX + "name", DATATYPE),
                       term("mass", "PROPERTY", EX + "mass", DATATYPE), focus=("CLASS", EX + "Material"),
                       requirement=text, properties=[])
        step = lambda name: {"property_iri": EX + name, "inverse": False}  # noqa: E731
        expression = {"kind": "LOGICAL", "operator": "OR", "operands": [
            closed([EX + "name"], [RDF_TYPE]),
            {"kind": "CARDINALITY", "path": {"steps": [step("mass")]}, "max_count": 0}]}
        reader(value).complete_closures(expression)
        nested = {"kind": "LOGICAL", "operator": "AND", "operands": [
            {"kind": "CARDINALITY", "path": {"steps": [step("name")]}, "min_count": 1},
            {"kind": "IF_THEN", "condition": {"kind": "CARDINALITY", "path": {"steps": [step("mass")]}, "min_count": 1},
             "consequence": closed([], [RDF_TYPE])}]}
        reader(value).complete_closures(nested)
        return (expression["operands"][0]["declared_properties"] == [EX + "name"]
                and nested["operands"][1]["consequence"]["declared_properties"] == [EX + "name"])
    check("K14 own properties come from the closure's conjunctive scope only: never across an OR branch, never from "
          "an IF_THEN condition; an enclosing AND's properties do reach a consequence's closure", k14)

    def k15():
        # review R3: two alternatives that differ only in what the floor completes are one reading, not an ambiguity.
        reply = {"status": "SEMANTIC_GAP", "gaps": [{
            "kind": "AMBIGUOUS_INTERPRETATION", "detail": "closed over what?", "alternatives": [
                {"summary": "nothing declared", "expression": closed([], ["S1"])},
                {"summary": "name declared", "expression": closed(["R1"], ["S1"])}]}]}
        execution = c12.ground(material_input(), reply)[0]
        return c12.status(execution) == "GROUNDED" and \
            c12.strip(grounded_ir(execution)["expression"]) == closed([EX + "name", EX + "mass"], [RDF_TYPE])
    check("K15 alternatives the floor makes identical settle as one GROUNDED reading (no manufactured ambiguity)", k15)

    def k16():
        # review R4: rdf:type, even from the inventory, is structural: ignored, never declared.
        properties = c12.inventory("name") + [{**c12.inventory("name")[0], "property_iri": RDF_TYPE,
                                               "constraint_id": "C3", "link_id": "L:C3.M2#1", "mention_id": "C3.M2"}]
        meaning = grounded_ir(c12.ground(material_input(properties=properties), c12.g(closed([], [])))[0])
        expression = meaning["expression"]
        return RDF_TYPE not in expression["declared_properties"] and RDF_TYPE in expression["ignored_properties"] \
            and EX + "name" in expression["declared_properties"]
    check("K16 an inventory rdf:type is routed to ignored_properties, never declared", k16)


# --- S: executable SHACL ---------------------------------------------------------------------------------------------

def group_s():
    material = EX + "Material"

    def shapes_for(reply_expression, value=None):
        meaning = grounded_ir(c12.ground(value or material_input(), c12.g(reply_expression))[0])
        return artifact_graph(meaning)

    def s1():
        shapes = shapes_for(closed([], ["S1"]))
        return (conforms(shapes, material, (EX + "name", lit("steel")), (EX + "mass", lit("3")))
                and conforms(shapes, material, (EX + "name", lit("steel")))
                and conforms(shapes, material))
    check("S1 the completed closure accepts the requirement's properties (name, mass) and rdf:type", s1)

    def s2():
        shapes = shapes_for(closed([], ["S1"]))
        return not conforms(shapes, material, (EX + "name", lit("steel")), (EX + "colour", lit("red"))) \
            and not conforms(shapes, material, (str(RDFS.label), lit("steel")))
    check("S2 an unexpected property (ex:colour, rdfs:label) is still rejected by sh:closed", s2)

    def s3():
        # The historical IR (declared []) — before the floor — rejected the requirement's own properties.
        old = artifact_graph({**grounded_ir(c12.ground(material_input(), c12.g(closed(["R1", "R2"], ["S1"])))[0]),
                              "expression": closed([], [RDF_TYPE])})
        return not conforms(old, material, (EX + "name", lit("steel"))) and conforms(old, material)
    check("S3 contrast: the pre-fix IR (declared []) rejects a Material that only has its name", s3)

    def s4():
        text = "A Material must have a name and the data model is strictly closed."
        value = c12.gi(text, term("name", "PROPERTY", EX + "name", DATATYPE), focus=("CLASS", material),
                       requirement=c12.REQUIREMENT_F, properties=c12.inventory("mass", constraint_ids={"mass": "C2"}))
        expression = {"kind": "LOGICAL", "operator": "AND",
                      "operands": [c12.CARD("name", 1), closed([], ["S1"])]}
        meaning = grounded_ir(c12.ground(value, c12.g(expression))[0])
        shapes = artifact_graph(meaning)
        node = meaning["expression"]["operands"][1]
        return (node["declared_properties"] == [EX + "name", EX + "mass"]
                and conforms(shapes, material, (EX + "name", lit("steel")), (EX + "mass", lit("3")))
                and not conforms(shapes, material, (EX + "mass", lit("3")))                 # name missing
                and not conforms(shapes, material, (EX + "name", lit("s")), (EX + "colour", lit("red"))))
    check("S4 CLOSED combined with another constraint on the same NodeShape (AND with min_count 1 on name, mass from "
          "a sibling): the closure allows the meaning's own name and the inventory's mass; name required, anything "
          "else rejected", s4)

    def s5():
        shapes = shapes_for(closed([], ["S1"]))
        closed_nodes = list(shapes.subjects(SH.closed, Literal(True)))
        paths = {str(o) for n in closed_nodes for p in shapes.objects(n, SH.property) for o in shapes.objects(p, SH.path)}
        minimums = list(shapes.triples((None, SH.minCount, None)))
        return len(closed_nodes) == 1 and paths == {EX + "name", EX + "mass"} and minimums == []
    check("S5 the floor declares path-only property shapes on the closed NodeShape (allowed, never required)", s5)


# --- G: incompleteness is reported -----------------------------------------------------------------------------------

REQ_G = ("A Material must have a name. A Material may have a weight. A Tool must have a code. "
         "The Material data model is strictly closed.")
TEXTS_G = {"C1": "A Material must have a name.", "C2": "A Material may have a weight.",
           "C3": "A Tool must have a code.", "C4": "The Material data model is strictly closed."}


def gap_state(weight_link=None, weight_kind="PROPERTY", c2_target=True, drop_linking=None):
    """C1 name and C2 weight on Material, C3 code on Tool, C4 the CLOSED on Material, grounded by the real reader."""
    material = term("Material", "CLASS", EX + "Material", CLASS)
    linkings = {
        "C1": linking(TEXTS_G["C1"], material, term("name", "PROPERTY", EX + "name", DATATYPE), cid="C1"),
        "C2": linking(TEXTS_G["C2"], *([material] if c2_target else []),
                      term("weight", weight_kind, weight_link, DATATYPE if weight_link else None), cid="C2"),
        "C3": linking(TEXTS_G["C3"], term("Tool", "CLASS", EX + "Tool", CLASS),
                      term("code", "PROPERTY", None), cid="C3"),
        "C4": linking(TEXTS_G["C4"], material, cid="C4"),
    }
    constraints = [{"constraint_id": cid, "source_requirement": REQ_G, "text": TEXTS_G[cid], "logical_operator": None}
                   for cid in ("C1", "C2", "C3", "C4")]
    selections = []
    for cid in ("C1", "C2", "C3", "C4"):
        result = select_target(linkings[cid], scope_text=TEXTS_G[cid], model=Model(pick("T1")))
        selections.append(constraint_target_selection(cid, result))
    state = {"constraints": constraints,
             "ontology_linking_results": [r for cid, r in linkings.items() if cid != drop_linking],
             "ontology_target_selections": selections, "ontology_contexts": [], "constraint_grounding_inputs": [],
             "semantic_groundings": []}
    properties = system_module._requirement_properties(state, "C4")
    value = input_module.build_constraint_grounding_input(
        constraint=constraints[3], linking_result=linkings["C4"], target_selection=selections[3],
        requirement_properties=properties)

    class Script:
        def invoke(self, messages):
            return json.dumps({"status": "GROUNDED", "expression": closed([], ["S1"])})
    execution = grounder.ground_constraint(value, model=Script())
    assert execution.outcome, execution.error
    state["constraint_grounding_inputs"].append(value)
    state["semantic_groundings"].append({"constraint_id": "C4", "status": "GROUNDED",
                                         "semantic_constraint": execution.outcome["semantic_constraint"],
                                         "registry_classification": None, "retrieval_request": None, "reason": None})
    return state


def reasons_of(gaps):
    return [(g["reason"], g["constraint_id"], g.get("mention_id")) for g in gaps]


def group_g():
    def g1():
        state = gap_state(weight_link=EX + "weight")
        meaning = state["semantic_groundings"][0]["semantic_constraint"]
        return system_module.closed_inventory_gaps(state) == [] and \
            meaning["expression"]["declared_properties"] == [EX + "name", EX + "weight"]
    check("G1 every same-target sibling property linked: no gap; the CLOSED declares name and weight (the Tool's code, "
          "unlinked on another target, is never the Material's concern)", g1)

    def g2():
        state = gap_state()
        gaps = system_module.closed_inventory_gaps(state)
        meaning = state["semantic_groundings"][0]["semantic_constraint"]
        return reasons_of(gaps) == [("UNRESOLVED_SIBLING_MENTION", "C2", "C2.M2")] \
            and gaps[0]["closed_constraint_id"] == "C4" and gaps[0]["text"] == "weight" \
            and meaning["expression"]["declared_properties"] == [EX + "name"]
    check("G2 a required sibling property whose link is unresolved (weight no_link): reported as an incomplete "
          "inventory; the closure still declares what the inventory holds (name), never an unlinked term", g2)

    def g3():
        state = gap_state(weight_kind="UNKNOWN")
        return reasons_of(system_module.closed_inventory_gaps(state)) == [("UNRESOLVED_SIBLING_MENTION", "C2", "C2.M2")]
    check("G3 an unresolved sibling mention of UNKNOWN kind is reported too", g3)

    def g4():
        state = gap_state(weight_link=EX + "weight", c2_target=False)
        return reasons_of(system_module.closed_inventory_gaps(state)) == [("SIBLING_WITHOUT_TARGET", "C2", None)]
    check("G4 a sibling of the same requirement without a target (its properties may be the focus's): reported", g4)

    def g5():
        state = gap_state(weight_link=EX + "weight", drop_linking="C2")
        return reasons_of(system_module.closed_inventory_gaps(state)) == [("SIBLING_WITHOUT_LINKING", "C2", None)]
    check("G5 a sibling of the same requirement with no linking result: reported", g5)

    def g8():
        # review R5: a sibling whose target is known to be another one is never the closure's concern, linked or not.
        state = gap_state(weight_link=EX + "weight", drop_linking="C3")
        return system_module.closed_inventory_gaps(state) == []
    check("G8 a sibling known to be on another target (the Tool) is not reported, even without a linking result", g8)

    def g6():
        state = gap_state()
        with mock.patch.object(system_module, "_material_assumptions", return_value=[]):
            reasons = system_module._completion_reasons(state)
        complete = gap_state(weight_link=EX + "weight")
        with mock.patch.object(system_module, "_material_assumptions", return_value=[]):
            clean = system_module._completion_reasons(complete)
        found = [r for r in reasons if (r["stage"], r["code"]) == ("COMPLETION", "closed_inventory_incomplete")]
        return len(found) == 1 and "C2.M2" in found[0]["detail"] \
            and not any(r["code"] == "closed_inventory_incomplete" for r in clean) \
            and classify_reason("COMPLETION", "closed_inventory_incomplete") == "WARNING"
    check("G6 the document keeps the result for review (COMPLETION / closed_inventory_incomplete, a WARNING, never "
          "a Review) only when the inventory may be incomplete", g6)

    def g7():
        state = gap_state()
        state["semantic_groundings"][0]["status"] = "SEMANTIC_GAP"
        return system_module.closed_inventory_gaps(state) == []
    check("G7 only a GROUNDED CLOSED reading is checked (no closure, nothing to report)", g7)


# --- Y: the system end to end, with the Document Composer --------------------------------------------------------------

def closed_kit():
    return {"text": "The Book data model is strictly closed.", "links": (("Book", "CLASS", s.BOOK, CLASS),),
            "ground": lambda cid: (lambda m: {"status": "GROUNDED", "expression": closed([], ["S1"])})}


PAGES_KIT = {"text": "Every Book must have pages.", "links": (("Book", "CLASS", s.BOOK, CLASS),
                                                              ("pages", "PROPERTY", s.PAGES, DATATYPE)),
             "ground": s.grounded(lambda m: {"kind": "CARDINALITY", "path": [s.step(m, "pages")], "min_count": 1})}
AUTHOR_KIT = {"text": "Every Book has at most one author.",
              "links": (("Book", "CLASS", s.BOOK, CLASS), ("author", "PROPERTY", s.AUTHOR, ["object_property"])),
              "ground": s.grounded(lambda m: {"kind": "CARDINALITY", "path": [s.step(m, "author")], "max_count": 1})}


def system_run(composer=None):
    run = s.Run(PAGES_KIT, AUTHOR_KIT, closed_kit())
    if composer is not None:
        run.models["guidance_resolver"] = s.ScriptedModel()
        run.models["planner"] = s.ScriptedModel()
        run.models["document_composer"] = composer
    result = run.go()
    return run, result


def book_verdicts(shape_text):
    shapes = Graph().parse(data=shape_text, format="turtle")
    person = URIRef(s.PERSON)
    return (conforms(shapes, s.BOOK, (s.PAGES, Literal(10))),
            conforms(shapes, s.BOOK, (s.PAGES, Literal(10)), (s.AUTHOR, person)),
            conforms(shapes, s.BOOK, (s.AUTHOR, person)),
            conforms(shapes, s.BOOK, (s.PAGES, Literal(10)), (s.START, Literal("2020-01-01"))),
            conforms(shapes, s.BOOK, (s.PAGES, Literal(10)), (str(RDFS.label), Literal("x"))))


EXPECTED_BOOK = (True, True, False, False, False)


def merge_all(inventory, _):
    plan = default_plan(inventory)
    first = plan["node_shapes"][0]
    for other in plan["node_shapes"][1:]:
        first["constraints"] += other["constraints"]
        first["property_shapes"] += other["property_shapes"]
    plan["node_shapes"] = [first]
    return plan


def group_y():
    state = {}

    def y1():
        run, result = system_run()
        state["plain"] = (run, result)
        grounding = next(g for g in run.state["semantic_groundings"] if g["constraint_id"] == "C3")
        expression = grounding["semantic_constraint"]["expression"]
        return (expression["declared_properties"] == [s.PAGES, s.AUTHOR]
                and grounding["semantic_constraint"]["provenance"]["closed_properties_completed"] == [s.PAGES, s.AUTHOR]
                and book_verdicts(result.shape) == EXPECTED_BOOK
                and not any(r["code"] == "closed_inventory_incomplete" for r in result.details["review_reasons"]))
    check("Y1 the system (scripted models, the historical declared [] reply): the delivered document accepts a Book "
          "with pages and an author, rejects a missing page count and any outside property; complete inventory, "
          "no incompleteness warning", y1)

    def y2():
        run, result = system_run(PlanComposer())
        record = result.details["document_composition"]
        shapes = Graph().parse(data=result.shape, format="turtle")
        closed_nodes = list(shapes.subjects(SH.closed, Literal(True)))
        paths = {str(o) for n in closed_nodes for p in shapes.objects(n, SH.property) for o in shapes.objects(p, SH.path)}
        return (record["status"] == "COMPOSED" and book_verdicts(result.shape) == EXPECTED_BOOK
                and len(closed_nodes) == 1 and paths == {s.PAGES, s.AUTHOR})
    check("Y2 Guidance v2 default composition (Document Composer, default plan): COMPOSED, the closed NodeShape keeps "
          "exactly its declared paths, the same verdicts on every data graph", y2)

    def y3():
        run, result = system_run(PlanComposer(merge_all, merge_all))
        record = result.details["document_composition"]
        rejected = json.dumps(record["composer"].get("rejections") or [])
        return (record["status"] == "FALLBACK" and "closed" in rejected
                and book_verdicts(result.shape) == EXPECTED_BOOK)
    check("Y3 a composition that folds the closed shape into another NodeShape is rejected twice (a closed shape is "
          "never consolidated) and falls back to the uncomposed document: the same verdicts", y3)


# --- H: historical regressions ----------------------------------------------------------------------------------------

CHEMROF_69 = ("When curating a subatomic particle, defined as a chemical entity below the granularity of an atom, the "
              "data model is strictly closed, meaning no outside properties are allowed other than the explicitly "
              "ignored system type. Each record must specify exactly one identifier as a text string. Additionally, "
              "the record may optionally include a single name for the chemical entity, formatted as a text string, "
              "such as nickel or carbon-16. You may also provide at most one subatomic particle type, which must be "
              "selected from a predefined list of specific ChEBI identifiers. Finally, the structure allows for an "
              "optional single general type classification.")
CHEMROF_69_C1 = ("When curating a subatomic particle, no outside properties are allowed other than the explicitly "
                 "ignored system type.")
# the recorded regression fixture, step S000070 (and S000052), verbatim.
CHEMROF_69_REPLY = '{"status":"GROUNDED","expression":{"kind":"CLOSED","declared_properties":[],"ignored_properties":["S1"]}}'

CHEMROF_41 = ("When curating a molecular derivative grouping class, which serves to categorize derivatives of other "
              "molecules or molecular grouping classes, you must adhere to a strict data model where no outside "
              "properties are permitted aside from basic system types.")
CHEMROF_41_C1 = ("When curating a molecular derivative grouping class, no outside properties are permitted aside from "
                 "basic system types.")
# the recorded regression fixture, steps S000024 and S000049, verbatim.
CHEMROF_41_FIRST = '{"status":"GROUNDED","expression":{"kind":"CLOSED","declared_properties":[],"ignored_properties":["S1"]}}'
CHEMROF_41_LAST = ('{"status":"GROUNDED","expression":{"kind":"CLOSED","declared_properties":["R1","R2","R3"],'
                   '"ignored_properties":["S1"]}}')


def historical_inventory(requirement, entries):
    """``entries``: (local name, constraint id, mention id) — the inventory the persisted prompt shows."""
    return [{"property_iri": CHEM + name, "constraint_id": cid, "link_id": f"L:{mid}#1", "mention_id": mid,
             "requirement_ref": requirement_ref(requirement)} for name, cid, mid in entries]


def historical_input(text, requirement, terms, entries):
    value = c12.gi(text, *terms, requirement=requirement, properties=historical_inventory(requirement, entries))
    return value


class Verbatim:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def invoke(self, messages):
        self.calls.append(messages)
        return self.reply


def chemrof_69_input():
    # S000070's C1 links: "subatomic particle" and "system type" -> SubatomicParticle, "properties" -> chemrof:type
    # (A2, a link the Linker made); the inventory: id (C2), id (C3), subatomic_particle_type (C4), type (C5).
    terms = (term("subatomic particle", "CLASS", CHEM + "SubatomicParticle", CLASS),
             term("properties", "PROPERTY", CHEM + "type", RDF_PROPERTY),
             term("system type", "CLASS", CHEM + "SubatomicParticle", CLASS))
    return historical_input(CHEMROF_69_C1, CHEMROF_69, terms,
                            [("id", "C2", "C2.M2"), ("id", "C3", "C3.M1"), ("subatomic_particle_type", "C4", "C4.M1"),
                             ("type", "C5", "C5.M2")])


def group_h():
    def h1():
        value = chemrof_69_input()
        model = Verbatim(CHEMROF_69_REPLY)
        meaning = grounded_ir(grounder.ground_constraint(value, model=model))
        declared = [CHEM + "id", CHEM + "subatomic_particle_type", CHEM + "type"]
        sent = json.loads(model.calls[0][1]["content"][len("INPUT\n"):])
        return (c12.strip(meaning["expression"]) == closed(declared, [RDF_TYPE])
                and meaning["provenance"]["closed_properties_completed"] == declared
                # chemrof:type is also C1's own link (A2): authorized locally, so only id and the particle type cite
                # their inventory links.
                and {e["constraint_id"] for e in meaning["provenance"]["requirement_properties"]} == {"C2", "C3", "C4"}
                and [e["ref"] for e in sent["requirement_properties"]] == ["R1", "R1", "R2", "A2"]
                and grounder.unauthorized_terms(meaning, value) == [] and len(model.calls) == 1)
    check("H1 chemrof-69 C1 (S000070, reply verbatim: declared []): the closure declares id, subatomic_particle_type "
          "and type, each cited by its supporting link — one call, no retry", h1)

    def h2():
        meaning = grounded_ir(grounder.ground_constraint(chemrof_69_input(), model=Verbatim(CHEMROF_69_REPLY)))
        shapes = artifact_graph(meaning)
        focus = CHEM + "SubatomicParticle"
        record = ((CHEM + "id", lit("CHEBI:36342")), (CHEM + "subatomic_particle_type", URIRef("http://x/CHEBI_1")),
                  (CHEM + "type", lit("fermion")))
        return (conforms(shapes, focus, *record)
                and not conforms(shapes, focus, *record, (CHEM + "charge", lit("0")))
                # The gold's rdfs:label ("name") is in neither the case ontology nor the inventory (C3's "name" was
                # linked to chemrof:id): the fix adds no unlinked term, so a label is still rejected (documented).
                and not conforms(shapes, focus, *record, (str(RDFS.label), lit("nickel"))))
    check("H2 chemrof-69 executable: a particle with id, subatomic_particle_type and type conforms; an outside "
          "property is rejected; rdfs:label stays rejected (outside the authorized inventory: documented residual)", h2)

    def chemrof_41_input(entries):
        terms = (term("molecular derivative grouping class", "CLASS", CHEM + "MolecularDerivativeGroupingClass", CLASS),
                 term("outside properties", "PROPERTY", None), term("basic system types", "CLASS", None))
        return historical_input(CHEMROF_41_C1, CHEMROF_41, terms, entries)

    first_entries = [("id", "C2", "C2.M1"), ("owl_subclass_of", "C5", "C5.M1"), ("owl_subclass_of", "C6", "C6.M1"),
                     ("owl_subclass_of", "C7", "C7.M1")]
    last_entries = [("id", "C2", "C2.M1"), ("derivative_of", "C4", "C4.M1"), ("owl_subclass_of", "C5", "C5.M1"),
                    ("owl_subclass_of", "C6", "C6.M1"), ("owl_subclass_of", "C7", "C7.M1")]

    def h3():
        meaning = grounded_ir(grounder.ground_constraint(chemrof_41_input(first_entries),
                                                         model=Verbatim(CHEMROF_41_FIRST)))
        return c12.strip(meaning["expression"]) == closed([CHEM + "id", CHEM + "owl_subclass_of"], [RDF_TYPE]) \
            and meaning["provenance"]["closed_properties_completed"] == [CHEM + "id", CHEM + "owl_subclass_of"]
    check("H3 chemrof-41 C1 first reply (S000024, verbatim: the inventory ignored): completed to id, owl_subclass_of", h3)

    def h4():
        meaning = grounded_ir(grounder.ground_constraint(chemrof_41_input(last_entries),
                                                         model=Verbatim(CHEMROF_41_LAST)))
        return c12.strip(meaning["expression"]) == closed([CHEM + "id", CHEM + "derivative_of", CHEM + "owl_subclass_of"],
                                               [RDF_TYPE]) \
            and "closed_properties_completed" not in meaning["provenance"]
    check("H4 chemrof-41 C1 last reply (S000049, verbatim: the inventory applied): unchanged, nothing completed", h4)

    def h5():
        # The two replies of chemrof-41 now agree: the first reply, over the last inventory, means what the last one
        # means — the result no longer depends on whether the model applied the inventory.
        first = grounded_ir(grounder.ground_constraint(chemrof_41_input(last_entries),
                                                       model=Verbatim(CHEMROF_41_FIRST)))
        last = grounded_ir(grounder.ground_constraint(chemrof_41_input(last_entries),
                                                      model=Verbatim(CHEMROF_41_LAST)))
        return first["expression"] == last["expression"]
    check("H5 chemrof-41: over the same inventory, the reply that ignored it and the one that applied it give the same "
          "closure", h5)


# --- M: mutations ------------------------------------------------------------------------------------------------------

def _no_floor(self, expression):
    return None


def _floor_everywhere(self, expression):
    floor = list(dict.fromkeys(e["property_iri"] for e in self.inventory))
    for node in grounder._nodes(expression):
        if node["kind"] == "CLOSED":
            for iri in floor:
                if iri not in node["declared_properties"] and iri not in node["ignored_properties"]:
                    node["declared_properties"].append(iri)
                    self.__dict__.setdefault("inventory_completed", []).append(iri)
                    self.inventory_uses.append(iri)


def _floor_uncited(self, expression):
    original = ORIGINAL_COMPLETE[0]
    uses = list(self.inventory_uses)
    original(self, expression)
    self.inventory_uses[:] = uses


def _floor_into_ignored_too(self, expression):
    ORIGINAL_COMPLETE[0](self, expression)
    for node in grounder._nodes(expression):
        if node["kind"] == "CLOSED" and RDF_TYPE in node["ignored_properties"]:
            if RDF_TYPE not in node["declared_properties"]:
                node["declared_properties"].append(RDF_TYPE)


def _inventory_only(self, expression):
    """The floor without the meaning's own focus-level properties: the inventory alone."""
    own = self.inventory
    if not own:
        return
    probe = copy.deepcopy(expression)
    ORIGINAL_COMPLETE[0](self, probe)  # what the full floor would add, in its order
    inventory = {e["property_iri"] for e in own}

    def walk(node, mirror):
        if node["kind"] == "CLOSED":
            for iri in mirror["declared_properties"]:
                if iri in inventory and iri not in node["declared_properties"] and iri not in node["ignored_properties"]:
                    node["declared_properties"].append(iri)
        for a, b in zip(node.get("operands") or [], mirror.get("operands") or []):
            walk(a, b)
        if node["kind"] == "IF_THEN":
            walk(node["consequence"], mirror["consequence"])
    walk(expression, probe)


ORIGINAL_COMPLETE = [grounder._Reader.complete_closures]

MUTATIONS = {
    "M1 no floor (the pre-fix reader)": (mock.patch.object(grounder._Reader, "complete_closures", _no_floor),
                                        ("K1", "K2", "S1", "H1", "H3", "Y1")),
    "M2 the floor under NOT / XOR / EVERY_VALUE too (the inventory only)": (
        mock.patch.object(grounder._Reader, "complete_closures", _floor_everywhere), ("K8",)),
    "M3 completed IRIs not cited in the provenance": (
        mock.patch.object(grounder._Reader, "complete_closures", _floor_uncited), ("K1", "H1")),
    "M4 rdf:type declared as well as ignored": (
        mock.patch.object(grounder._Reader, "complete_closures", _floor_into_ignored_too), ("K6",)),
    "M7 the floor without the meaning's own properties (the inventory alone)": (
        mock.patch.object(grounder._Reader, "complete_closures", _inventory_only), ("S4", "K12")),
    "M5 incompleteness never reported": (
        mock.patch.object(system_module, "requirement_inventory_gaps", lambda *a, **k: []), ("G2", "G6")),
    "M6 the incompleteness reason dropped from the document reasons": (
        mock.patch.object(system_module, "closed_inventory_gaps", lambda state: []), ("G6",)),
}


def mutation_checks():
    """Each mutation runs the groups it must break, quietly; their checks are discarded, one check per mutation kept."""
    for name, (patch, expected) in MUTATIONS.items():
        checks, failed = len(CHECKS), len(FAILED)
        QUIET[0] = True
        try:
            with patch:
                for prefix in sorted({e[0] for e in expected}):
                    GROUPS[prefix]()
        finally:
            QUIET[0] = False
        broken = {f.split(" ")[0] for f, _ in FAILED[failed:]}
        del CHECKS[checks:], FAILED[failed:]
        caught = sorted(set(expected) & broken)
        check(f"{name}: caught by {caught or 'nothing'}", bool(caught))


GROUPS = {"K": group_k, "S": group_s, "G": group_g, "H": group_h, "Y": group_y}


def main(argv):
    for name, group in GROUPS.items():
        group()
    if "--no-mutations" not in argv:
        mutation_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    for name, where in FAILED:
        print(f"  FAILED: {name}" + (f" ({where})" if where else ""))
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
