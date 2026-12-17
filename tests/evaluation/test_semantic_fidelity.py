"""NL->IR and IR->SHACL semantic fidelity, kept apart (evaluation-only).

Three semantic objects are compared on witness graphs, never as structures or strings:

    R  reference semantics   executable reference SHACL (the gold, isolated per unit), run by pySHACL
    I  Semantic IR semantics  ``semantic_validation.holds`` on the IR the artifact was meant to implement
    A  artifact semantics     the generated SHACL (Core or SHACL-SPARQL), isolated per constraint, run by pySHACL

    NL->IR fidelity    R == I on every assessed witness (upstream: target AND condition)
    IR->SHACL fidelity I == A on every assessed witness (only for a mode that promises to implement the IR)
    end-to-end         R == A (diagnostic only; never a substitute for the two above)

The condition of each object is evaluated on a controlled focus node (the witness's), so a target difference never
hides the condition; targets are compared separately. Witnesses come from I, from R (a gold-derived structural reading,
evaluation-only, used to build witnesses and never as the reference itself), from A, and from generic boundary
witnesses, deduplicated deterministically.

Groups: P path oracle (``path_values``, the inverse-from-literal defect), A..R the decomposition contracts (
prompt sections 34-51), S the synthetic fidelity corpus by IR family (Core and SPARQL implementations, agreement with
the /16 validator), W witness methodology, U unassessable/malformed references and metrics denominators,
H no benchmark leakage / evaluation outside production, M mutations (``tests/support/semantic_fidelity_mutations.py``).

No model is called.
"""

from __future__ import annotations
from tests.support.paths import ROOT as TEST_ROOT

import ast
import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = str(TEST_ROOT)

from rdflib import RDF, BNode, Graph, Literal, URIRef  # noqa: E402

import tests.unit.semantic_ir.test_semantic_ir_representability as ir  # noqa: E402
from text2shacl.generation.planning import planner# noqa: E402
from text2shacl.generation import core_generator
from text2shacl.generation.sparql import generator as sparql_generator# noqa: E402
from text2shacl.generation.validation.validator import validate_artifact  # noqa: E402
from text2shacl.semantic_ir import semantics as semantic_validation# noqa: E402
from text2shacl.understanding.grounding.registry_classification import classify  # noqa: E402
from text2shacl.generation.sparql.compiler import build_sparql_artifact  # noqa: E402

try:  # before the evaluator does not exist: every check that needs it fails (RED), none crashes the suite
    from evaluation.metrics.semantic_fidelity import fidelity, references, semantics, witnesses  # noqa: E402
except Exception as exc:  # noqa: BLE001
    fidelity = references = semantics = witnesses = None
    IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
else:
    IMPORT_ERROR = None

CHECKS: list = []
FAILED: list = []
QUIET = [False]
REGISTRY = ir.REGISTRY
EX = ir.EX
NS = "http://example.org/shapes/"
BOOK, PERSON = EX + "Book", EX + "Person"
BOOK_TARGET = {"kind": "CLASS", "iri": BOOK}
PREFIXES = """@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/lib#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
"""


def check(name, condition):
    CHECKS.append(bool(condition))
    if not condition:
        FAILED.append(name)
    if not QUIET[0]:
        print(f"{'ok  ' if condition else 'FAIL'} {name}")


def guarded(name, probe):
    """A check whose probe may crash: a crash fails it (before the evaluator does not exist)."""
    try:
        condition = probe()
    except Exception as exc:  # noqa: BLE001 - a crash is a failed check, reported
        condition = False
        name = f"{name} [crash: {type(exc).__name__}: {str(exc)[:200]}]"
        if os.environ.get("STEP19_TRACE"):
            traceback.print_exc()
    check(name, condition)


# -- fixtures ------------------------------------------------------------------------------------------------------

def meaning(expression, cid="C1", focus=BOOK, target_kind="CLASS"):
    m = ir.meaning(expression, cid)
    m["focus"] = {**m["focus"], "entity_iri": focus, "target_kind": target_kind}
    return m


def plan_of(expression, preference="AUTO", cid="C1", focus=BOOK):
    m = meaning(expression, cid, focus)
    return planner.plan_constraint(m, classify(m, REGISTRY), REGISTRY, {"implementation_preference": preference})


def artifact_of(expression, preference="AUTO", cid="C1", focus=BOOK):
    """The real planner, then the real generator: COMPILED_CORE, or COMPILED_SPARQL (PREFER_SPARQL is the planner's
    test seam; AUTO plans a non-Core meaning as SPARQL)."""
    plan = plan_of(expression, preference, cid, focus)
    if plan["implementation"] == "CORE":
        return plan, core_generator.generate_core_artifact(plan, NS, "R1")
    return plan, sparql_generator.generate_sparql_artifact(plan, NS, "R1")


def I(expression, target=None):  # noqa: E743 - the triangle's own name
    return semantics.ir_semantics(expression, target or BOOK_TARGET, label="I")


def A(expression, preference="AUTO", focus=BOOK):
    _, artifact = artifact_of(expression, preference, focus=focus)
    return semantics.shacl_semantics(artifact["graph"], roots=[artifact["root_shape_iri"]], label="A")


def shacl(body, target="sh:targetClass ex:Book", label="R", shape="ex:RefShape", extra=""):
    text = f"{PREFIXES}\n{shape} a sh:NodeShape ; {target} ; {body} .\n{extra}"
    return semantics.shacl_semantics(text, label=label)


def R(body, **options):
    return shacl(body, label="R", **options)


def evaluate(reference, ir_semantics, artifact, mode="COMPILED_CORE", outcome="GROUNDED",
             source="HAND_AUTHORED_REFERENCE", **options):
    return fidelity.evaluate(case_id="T", constraint_id="C1", outcome=outcome, reference=reference,
                             ir=ir_semantics, artifact=artifact, artifact_mode=mode, reference_source=source,
                             **options)


def statuses(result):
    return (result["nl_to_ir"]["status"], result["ir_to_shacl"]["status"], result["end_to_end"]["status"])


def counterexample_has(result, dimension, **outcomes):
    ce = result[dimension].get("counterexample") or {}
    return bool(ce) and all(ce.get(k) == v for k, v in outcomes.items()) and bool(ce.get("triples") is not None)


def compare(left, right, roles=None):
    roles = roles or {"REFERENCE": left, "IR": right}
    return fidelity.compare(left, right, witnesses.witness_set(roles))


MIN1, MIN2 = "sh:property [ sh:path ex:author ; sh:minCount 1 ]", "sh:property [ sh:path ex:author ; sh:minCount 2 ]"
MAX2 = "sh:property [ sh:path ex:author ; sh:maxCount 2 ]"


# -- P: the path oracle ----------------------------------------------------------------------------------------------

def pstep(name, inverse=False):
    return ir.step(name, inverse)


def ppath(*pairs):
    return {"steps": [pstep(n, inv) for n, inv in pairs]}


def u(name):
    return URIRef(EX + name)


def path_checks():
    f, g, s, a, b = u("f"), u("g"), u("s"), u("a"), u("b")
    blank, x = BNode("pb"), Literal("x")
    graph = Graph()
    for triple in ((f, u("p"), a), (a, u("q"), b), (g, u("p"), a), (u("s0"), u("p"), f), (u("s0"), u("q"), u("v")),
                   (f, u("p"), blank), (g, u("q"), blank), (f, u("title"), x), (s, u("label"), x),
                   (u("s2"), u("label"), x), (f, u("r"), a), (f, u("r2"), a)):
        graph.add(triple)
    pv = semantic_validation.path_values
    check("P1 forward property path", pv(graph, f, ppath(("p", False))) == {a, blank})
    check("P2 inverse path", pv(graph, a, ppath(("p", True))) == {f, g})
    check("P3 sequence path", pv(graph, f, ppath(("p", False), ("q", False))) == {b})
    check("P4 forward -> inverse", pv(graph, f, ppath(("p", False), ("p", True))) == {f, g})
    check("P5 inverse -> forward", pv(graph, f, ppath(("p", True), ("q", False))) == {u("v")})
    check("P6 inverse starting from an IRI", pv(graph, a, ppath(("p", True))) == {f, g})
    check("P7 inverse starting from a blank node", pv(graph, f, ppath(("p", False), ("q", True))) == {g})
    check("P8 inverse starting from a literal (the /18 deferred defect): literal <- ex:label subject",
          pv(graph, f, ppath(("title", False), ("label", True))) == {s, u("s2")})
    check("P8b inverse from a literal start node", pv(graph, x, ppath(("label", True))) == {s, u("s2")})
    check("P9 multiple incoming edges", len(pv(graph, x, ppath(("label", True)))) == 2)
    check("P10 missing edge: no value", pv(graph, f, ppath(("missing", False))) == set()
          and pv(graph, f, ppath(("title", False), ("missing", True))) == set())
    check("P11 duplicate routes to one node: one value (RDF set semantics)",
          pv(graph, f, ppath(("p", False), ("p", True), ("p", False))) == {a, blank})
    check("P12 a literal has no outgoing edge: forward from a literal reaches nothing",
          pv(graph, f, ppath(("title", False), ("label", False))) == set())
    check("P13 empty path: the node itself", pv(graph, x, {"steps": []}) == {x})
    check("P14 deterministic: the same set on repeated evaluation",
          all(pv(graph, f, ppath(("title", False), ("label", True))) == {s, u("s2")} for _ in range(5)))
    # holds reads through the fixed oracle: an inverse step from a literal now reaches its subjects
    seq = ppath(("title", False), ("label", True))
    expr = ir.node("CARDINALITY", path=seq, min_count=1)
    w = Graph()
    w.add((f, u("title"), x))
    w.add((s, u("label"), x))
    check("P15 holds: minCount 1 on title/^label is satisfied through a literal", semantic_validation.holds(expr, w, f))
    # and the oracle agrees with pySHACL on the compiled Core artifact of that IR
    def agrees():
        _, artifact = artifact_of(expr)
        data = Graph()
        data += w
        data.add((f, RDF.type, URIRef(BOOK)))
        conforms, _ = semantic_validation.execute_semantic_cases(
            [{"case_id": "c", "description": "", "data_graph": data, "focus_node": f, "expected_conforms": True,
              "expression_path": "$", "traits": frozenset()}], artifact["graph"])
        return conforms["c"] is True and semantic_validation.holds(expr, data, f) is True
    guarded("P16 oracle == pySHACL Core on the literal-intermediate inverse path", agrees)


# -- A..R: the decomposition contracts ------------------------------------------------------------------------------

def decomposition_checks():
    if fidelity is None:
        check(f"evaluator importable [{IMPORT_ERROR}]", False)
    card1, card2 = ir.card(1), ir.card(2)

    def interpretation_only():
        r = evaluate(R(MIN2), I(card1), A(card1))
        return (statuses(r) == ("FAIL", "PASS", "FAIL") and r["diagnostic_class"] == "INTERPRETATION_ERROR"
                and counterexample_has(r, "nl_to_ir", R="VIOLATES", I="SATISFIES"))
    guarded("A interpretation-only: R=minCount 2, I=minCount 1, A faithful -> NL->IR FAIL, IR->SHACL PASS, "
            "INTERPRETATION_ERROR, counterexample R violates / I satisfies", interpretation_only)

    def implementation_only():
        r = evaluate(R(MIN2), I(card2), shacl(MAX2, label="A"))
        return (statuses(r) == ("PASS", "FAIL", "FAIL") and r["diagnostic_class"] == "IMPLEMENTATION_ERROR"
                and counterexample_has(r, "ir_to_shacl"))
    guarded("B implementation-only: R=I=minCount 2, A=maxCount 2 -> IMPLEMENTATION_ERROR", implementation_only)

    def both():
        r = evaluate(R(MIN2), I(card1), shacl("sh:property [ sh:path ex:author ; sh:maxCount 0 ]", label="A"))
        return statuses(r) == ("FAIL", "FAIL", "FAIL") and r["diagnostic_class"] == "CASCADED_ERROR"
    guarded("C both fail (R, I, A all different) -> CASCADED_ERROR", both)

    def accidental():
        r = evaluate(R(MIN2), I(card1), shacl(MIN2, label="A"))
        return (statuses(r) == ("FAIL", "FAIL", "PASS") and r["diagnostic_class"] == "ACCIDENTAL_END_TO_END_MATCH"
                and r["diagnostic_class"] != "FULL_MATCH")
    guarded("D accidental end-to-end match: R!=I, I!=A, R==A -> END_TO_END PASS, both dimensions FAIL, "
            "ACCIDENTAL_END_TO_END_MATCH (not success)", accidental)

    def full():
        r = evaluate(R(MIN2), I(card2), A(card2))
        return statuses(r) == ("PASS", "PASS", "PASS") and r["diagnostic_class"] == "FULL_MATCH"
    guarded("E full match R == I == A", full)

    def target_mismatch():
        person = {"kind": "CLASS", "iri": PERSON}
        r = evaluate(R(MIN1), I(card1, person), A(card1, focus=PERSON))
        return (r["target_fidelity"]["upstream"] == "TARGET_MISMATCH" and r["condition_fidelity"]["upstream"] == "MATCH"
                and r["nl_to_ir"]["status"] == "FAIL" and r["ir_to_shacl"]["status"] == "PASS"
                and r["diagnostic_class"] == "INTERPRETATION_ERROR"
                and r["upstream_owner_hint"] == "TARGET_SELECTION")
    guarded("F target mismatch: condition equivalent, target differs -> target FAIL, upstream FAIL, IR->SHACL PASS, "
            "owner hint TARGET_SELECTION (never the compiler)", target_mismatch)

    def equivalent_ir():
        person_on_value = ir.klass(PERSON, on=ir.FOCUS)
        i1 = ir.logical("AND", ir.card(1), ir.klass(PERSON))
        i2 = ir.logical("AND", ir.card(1), ir.every_value(ir.path("author"), person_on_value))
        i3 = ir.logical("NOT", ir.logical("NOT", ir.logical("AND", ir.klass(PERSON), ir.card(1))))
        ref = R("sh:property [ sh:path ex:author ; sh:minCount 1 ; sh:class ex:Person ]")
        results = [evaluate(ref, I(i), None, mode=None) for i in (i1, i2, i3)]
        return (json.dumps(i1, sort_keys=True) != json.dumps(i2, sort_keys=True)
                and all(r["nl_to_ir"]["status"] == "PASS" for r in results)
                and compare(I(i1), I(i2))["status"] == "MATCH" and compare(I(i1), I(i3))["status"] == "MATCH")
    guarded("G equivalent IR structures (class on values vs EVERY_VALUE, double negation, reordered AND) -> NL->IR PASS "
            "despite non-identical JSON", equivalent_ir)

    def equivalent_artifacts():
        expr = ir.card(1, 1)
        compiled = A(expr)
        split = shacl("sh:property [ sh:path ex:author ; sh:minCount 1 ] ; "
                      "sh:property [ sh:path ex:author ; sh:maxCount 1 ]", label="A", shape="ex:Other")
        qualified = shacl("sh:property [ sh:path ex:author ; sh:qualifiedValueShape [ ] ; "
                          "sh:qualifiedMinCount 1 ; sh:qualifiedMaxCount 1 ]", label="A", shape="ex:Q")
        sparql = A(expr, "PREFER_SPARQL")
        results = [evaluate(None, I(expr), a) for a in (compiled, split, qualified, sparql)]
        return all(r["ir_to_shacl"]["status"] == "PASS" for r in results)
    guarded("H different SHACL serializations of one meaning (compiled, split shapes, qualified, SPARQL) -> IR->SHACL "
            "PASS, no graph/string identity", equivalent_artifacts)

    def missing_feature():
        ref = R("sh:property [ sh:path ex:author ; sh:minCount 1 ] ; sh:property [ sh:path ex:title ; sh:maxCount 1 ]")
        r = evaluate(ref, I(card1), None, mode=None)
        ce = r["nl_to_ir"].get("counterexample") or {}
        only_ir = fidelity.compare(ref, I(card1), witnesses.witness_set({"IR": I(card1)}, generic=False))
        return (r["nl_to_ir"]["status"] == "FAIL" and ce.get("source") in ("REFERENCE", "GENERIC")
                and only_ir["status"] == "MATCH")
    guarded("I missing semantic feature: R=AND(A,B), I=A -> exposed by a reference-derived witness (IR-only witnesses "
            "would miss it)", missing_feature)

    def extra_feature():
        both_ir = ir.logical("AND", card1, ir.card(None, 1, at="title"))
        r = evaluate(R(MIN1), I(both_ir), None, mode=None)
        return r["nl_to_ir"]["status"] == "FAIL" and counterexample_has(r, "nl_to_ir", R="SATISFIES", I="VIOLATES")
    guarded("J extra semantic feature: R=A, I=AND(A,B) -> NL->IR FAIL", extra_feature)

    def comparators():
        ops = ("<", "<=", ">", ">=", "=", "!=")
        ten = ir.literal("10")
        pairs_ok = all((compare(I(ir.compare(a, ten)), I(ir.compare(b, ten)))["status"] == "MATCH") == (a == b)
                       for a in ops for b in ops)
        gt_vs_ge = evaluate(R("sh:property [ sh:path ex:age ; sh:minExclusive 10 ]"), I(ir.compare(">=", ten)), None,
                            mode=None)
        ce = gt_vs_ge["nl_to_ir"].get("counterexample") or {}
        boundary = any('"10"' in t for t in ce.get("triples", []))
        faithful = all(evaluate(None, I(ir.compare(op, ten)), A(ir.compare(op, ten)))["ir_to_shacl"]["status"] == "PASS"
                       for op in ops)
        return pairs_ok and gt_vs_ge["nl_to_ir"]["status"] == "FAIL" and boundary and faithful
    guarded("K comparator boundaries: every pair of > >= < <= = != distinguished, > vs >= by the bound value itself, "
            "each operator faithfully compiled", comparators)

    def logic():
        a, b = ir.card(1), ir.card(1, at="title")
        distinct = [
            (ir.logical("AND", a, b), ir.logical("OR", a, b)),
            (ir.logical("NOT", a), a),
            (ir.logical("XOR", a, b), ir.logical("OR", a, b)),
            (ir.node("IF_THEN", condition=a, consequence=b), ir.node("IF_THEN", condition=b, consequence=a)),
            (ir.every_value(ir.path("author"), ir.klass(PERSON, on=ir.FOCUS)),
             ir.logical("NOT", ir.every_value(ir.path("author"), ir.logical("NOT", ir.klass(PERSON, on=ir.FOCUS))))),
        ]
        results = [compare(I(x), I(y)) for x, y in distinct]
        return all(r["status"] == "MISMATCH" and r["counterexample"] for r in results)
    guarded("L logical polarity: AND/OR, NOT, XOR/OR, IF_THEN direction, universal/existential EVERY_VALUE are "
            "distinguished with counterexamples", logic)

    def direction():
        inverse = ir.node("CARDINALITY", path=ppath(("author", True)), min_count=1)
        forward_inverse = compare(I(card1), I(inverse))["status"] == "MISMATCH"
        seq = ppath(("title", False), ("label", True))
        through_literal = ir.node("CARDINALITY", path=seq, min_count=1)
        ref = R("sh:property [ sh:path ( ex:title [ sh:inversePath ex:label ] ) ; sh:minCount 1 ]")
        same = evaluate(ref, I(through_literal), A(through_literal))
        flipped = ir.node("CARDINALITY", path=ppath(("title", False), ("label", False)), min_count=1)
        differs = evaluate(ref, I(flipped), None, mode=None)
        return forward_inverse and statuses(same) == ("PASS", "PASS", "PASS") and differs["nl_to_ir"]["status"] == "FAIL"
    guarded("M path direction: forward vs inverse distinguished; title/^label through a literal matches the gold and "
            "its Core artifact (the fixed oracle), title/label does not", direction)

    def core_vs_sparql():
        expr = ir.logical("AND", ir.card(1, 2), ir.datatype("STRING", on=ir.path("title")))
        core, sparql = A(expr), A(expr, "PREFER_SPARQL")
        rc = evaluate(R("sh:property [ sh:path ex:author ; sh:minCount 1 ; sh:maxCount 2 ] ; "
                        "sh:property [ sh:path ex:title ; sh:datatype xsd:string ]"), I(expr), core)
        rs = evaluate(R("sh:property [ sh:path ex:author ; sh:minCount 1 ; sh:maxCount 2 ] ; "
                        "sh:property [ sh:path ex:title ; sh:datatype xsd:string ]"), I(expr), sparql,
                      mode="COMPILED_SPARQL")
        return statuses(rc) == statuses(rs) == ("PASS", "PASS", "PASS") and compare(core, sparql)["status"] == "MATCH"
    guarded("N Core and SPARQL implementations of one IR: both IR->SHACL PASS (technology is irrelevant)", core_vs_sparql)

    def sparql_polarity():
        # The query must SELECT violations (compile_violation); one that selects the conforming nodes is wrong.
        right = build_sparql_artifact("C1", BOOK_TARGET, "SELECT DISTINCT $this\nWHERE {\n  FILTER NOT EXISTS { $this "
                                      f"<{EX}author> ?v . }}\n}}\n", "COMPILED_SPARQL", [], NS, "R1")
        inverted = build_sparql_artifact("C1", BOOK_TARGET, f"SELECT DISTINCT $this\nWHERE {{\n  $this <{EX}author> ?v "
                                         ".\n}\n", "COMPILED_SPARQL", [], NS, "R1")
        good = evaluate(None, I(card1), semantics.shacl_semantics(right["graph"], roots=[right["root_shape_iri"]]),
                        mode="COMPILED_SPARQL")
        bad = evaluate(None, I(card1), semantics.shacl_semantics(inverted["graph"], roots=[inverted["root_shape_iri"]]),
                       mode="COMPILED_SPARQL")
        return good["ir_to_shacl"]["status"] == "PASS" and bad["ir_to_shacl"]["status"] == "FAIL"
    guarded("N2 SPARQL violation polarity: a SELECT of violations is faithful, a SELECT of conforming nodes is not",
            sparql_polarity)

    def no_constraint():
        noop = R("sh:closed false")
        ok = evaluate(noop, semantics.no_constraint(), None, mode=None, outcome="NO_CONSTRAINT")
        bad = evaluate(R(MIN1), semantics.no_constraint(), None, mode=None, outcome="NO_CONSTRAINT")
        return (ok["nl_to_ir"]["status"] == "PASS" and bad["nl_to_ir"]["status"] == "FAIL"
                and counterexample_has(bad, "nl_to_ir", R="VIOLATES", I="SATISFIES")
                and ok["ir_to_shacl"]["status"] == bad["ir_to_shacl"]["status"] == "NOT_APPLICABLE")
    guarded("O NO_CONSTRAINT: reference no-op -> upstream PASS; reference imposing minCount 1 -> upstream FAIL; no "
            "empty-artifact comparison", no_constraint)

    def gap():
        draft = shacl(MIN1, label="A")
        r = evaluate(R(MIN1), None, draft, mode="HITL_DRAFT_FALLBACK", outcome="SEMANTIC_GAP")
        return (r["ir_to_shacl"]["status"] == "NOT_APPLICABLE" and r["ir_to_shacl"]["reason"] == "SEMANTIC_GAP"
                and r["nl_to_ir"]["status"] == "NOT_APPLICABLE"
                and r["nl_to_ir"]["reason"] == "IR_UNAVAILABLE_DUE_TO_SEMANTIC_GAP"
                and r["diagnostic_class"] not in ("IMPLEMENTATION_ERROR", "CASCADED_ERROR"))
    guarded("P GAP: never an IR->SHACL failure; NOT_APPLICABLE / IR_UNAVAILABLE_DUE_TO_SEMANTIC_GAP", gap)

    def direct():
        r = evaluate(R(MIN1), None, shacl(MIN2, label="A"), mode="SYNTHESIZED_FROM_REQUIREMENT", outcome="DIRECT")
        summary = fidelity.summarize([r])
        return (r["nl_to_ir"]["status"] == "NOT_APPLICABLE" and r["nl_to_ir"]["reason"] == "DIRECT_NO_STRUCTURED_IR"
                and r["ir_to_shacl"]["status"] == "NOT_APPLICABLE"
                and summary["ir_to_shacl"]["denominator"] == 0 and summary["end_to_end"]["FAIL"] == 1)
    guarded("Q Direct: excluded from NL->IR and IR->SHACL denominators (end-to-end diagnostic only)", direct)

    def hitl():
        # A HITL draft written after a structured route failed is not an implementation of the IR, even if it differs.
        r = evaluate(R(MIN2), I(card2), shacl(MAX2, label="A"), mode="HITL_DRAFT_FALLBACK")
        return (r["ir_to_shacl"]["status"] == "NOT_APPLICABLE" and r["ir_to_shacl"]["reason"] ==
                "ARTIFACT_NOT_IR_IMPLEMENTATION" and r["nl_to_ir"]["status"] == "PASS"
                and r["diagnostic_class"] == "UPSTREAM_MATCH_ONLY")
    guarded("Q2 HITL_DRAFT_FALLBACK after a valid IR: not compared as an IR implementation (provenance)", hitl)

    def siblings():
        text = PREFIXES + """
        ex:C1 a sh:NodeShape ; sh:targetClass ex:Book ; sh:property ex:C1p .
        ex:C1p sh:path ex:author ; sh:minCount 1 .
        ex:C2 a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:title ; sh:minCount 1 ] .
        """
        isolated = semantics.shacl_semantics(text, roots=[EX + "C1"], label="A")
        whole = semantics.shacl_semantics(text, label="A")
        ok = evaluate(R(MIN1), I(card1), isolated)
        contaminated = evaluate(R(MIN1), I(card1), whole)
        sub = references.isolate(Graph().parse(data=text, format="turtle"), [URIRef(EX + "C1")])
        return (statuses(ok) == ("PASS", "PASS", "PASS") and contaminated["ir_to_shacl"]["status"] == "FAIL"
                and not any(str(t).endswith("title") for triple in sub for t in triple))
    guarded("R per-constraint isolation: sibling C2 (title) never affects C1; the isolated closure holds no C2 triple "
            "(the whole document would)", siblings)

    def reference_isolation():
        gold = Graph().parse(data=PREFIXES + """
        ex:G a sh:NodeShape ; sh:targetClass ex:Book ;
            sh:property [ sh:path ex:author ; sh:minCount 1 ] ;
            sh:property [ sh:path ex:title ; sh:minCount 1 ] .""", format="turtle")
        units = references.reference_units(gold)
        author = [unit for unit in units if EX + "author" in unit["vocabulary"]]
        if len(units) != 2 or len(author) != 1:
            return False
        r = evaluate(author[0]["semantics"], I(card1), A(card1), source="EXECUTABLE_GOLD_REFERENCE")
        return statuses(r) == ("PASS", "PASS", "PASS") and author[0]["targets"] == [BOOK_TARGET]
    guarded("R2 reference isolation: one gold unit is executed alone; the unrelated gold unit (title) never makes R "
            "false for the author constraint", reference_isolation)

    def value_not_followed():
        # dcat-16: a unit whose sh:class names the target shape's own IRI (a class that is also a NodeShape) must not
        # pull the whole shape (and its sibling units, here a malformed one) into its closure.
        gold = Graph().parse(data=PREFIXES + """
        ex:Book a sh:NodeShape ; sh:targetClass ex:Book ;
            sh:property [ sh:path ex:source ; sh:class ex:Book ; sh:maxCount 1 ] ;
            sh:property [ sh:path ex:modified ; sh:shape ex:Other ] .""", format="turtle")
        units = references.reference_units(gold)
        source = next((u for u in units if EX + "source" in u["vocabulary"]), None)
        return (source is not None and source["assessable"] and source["anchors"] == {EX + "source"}
                and not any(EX + "modified" in str(t) for triple in source["graph"] for t in triple))
    guarded("R2b a unit's closure follows shape references, lists and paths only, never a value (sh:class naming a "
            "shape IRI does not pull that shape in)", value_not_followed)

    # A gold unit Text2SHACL split over several atomic constraints: per constraint only soundness (R implies I) is
    # attributable; equivalence is judged jointly (R vs AND of the members' IR), never by a structural split.
    gold = Graph().parse(data=PREFIXES + """
    ex:G a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:author ; sh:minCount 1 ; sh:maxCount 1 ] .
    ex:G2 a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:isbn ; sh:minCount 1 ] .""", format="turtle")

    def shared_alignment():
        units = references.reference_units(gold)
        owners = [{"constraint_id": "C1", "anchors": {EX + "author"}}, {"constraint_id": "C2", "anchors": {EX + "author"}},
                  {"constraint_id": "C3", "anchors": {EX + "title"}}]
        groups, unclaimed = references.align(units, owners)
        by = {tuple(g["constraints"]): g for g in groups}
        return (set(by) == {("C1", "C2")} and len(by[("C1", "C2")]["units"]) == 1
                and [u["unit_id"] for u in unclaimed] == [u["unit_id"] for u in units if EX + "isbn" in u["vocabulary"]])
    guarded("R3 alignment: constraints sharing a gold unit form one group; a constraint with no unit and a unit with no "
            "constraint are reported, never forced", shared_alignment)

    def shared_verdicts():
        units = [u for u in references.reference_units(gold) if EX + "author" in u["vocabulary"]]
        ref = references.combined(units)
        good, wrong, unsound = ir.card(1), ir.card(None, 2), ir.card(None, 0)
        joint_ok = fidelity.compare_joint(ref, [I(good), I(ir.card(None, 1))])
        joint_bad = fidelity.compare_joint(ref, [I(good), I(wrong)])
        r_ok = evaluate(ref, I(good), None, mode=None, shared=True, joint=joint_ok["status"])
        r_wrong = evaluate(ref, I(wrong), None, mode=None, shared=True, joint=joint_bad["status"])
        r_unsound = evaluate(ref, I(unsound), None, mode=None, shared=True, joint=None)
        joint_artifacts = fidelity.compare_joint_artifacts(ref, [A(good), A(ir.card(None, 1))])
        r_e2e = evaluate(ref, I(good), A(good), shared=True, joint=joint_ok["status"],
                         joint_end_to_end=joint_artifacts["status"])
        return (joint_ok["status"] == "MATCH" and joint_bad["status"] == "MISMATCH"
                and joint_artifacts["status"] == "MATCH" and r_e2e["end_to_end"]["status"] == "PASS"
                and r_ok["nl_to_ir"]["status"] == "PASS" and r_ok["nl_to_ir"]["alignment"] == "SHARED_JOINT"
                and r_wrong["nl_to_ir"]["status"] == "UNASSESSABLE"
                and r_wrong["nl_to_ir"]["reason"] == "REFERENCE_ALIGNMENT_SHARED"
                and r_unsound["nl_to_ir"]["status"] == "FAIL"
                and counterexample_has(r_unsound, "nl_to_ir", R="SATISFIES", I="VIOLATES"))
    guarded("R4 shared unit: joint match -> PASS (SHARED_JOINT); joint mismatch with a sound member -> UNASSESSABLE "
            "(REFERENCE_ALIGNMENT_SHARED), an unsound member (R satisfied, I violated) -> FAIL", shared_verdicts)

    def linking_hint():
        # "the code is at most one string" linked to ex:isbn: the IR aligns (by its own vocabulary) with the isbn unit
        # and differs there; it is exactly the code unit with the property substituted -> LINKING, with evidence.
        two = Graph().parse(data=PREFIXES + """
        ex:G a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:isbn ; sh:minCount 1 ] ;
            sh:property [ sh:path ex:code ; sh:datatype xsd:string ; sh:maxCount 1 ] .""", format="turtle")
        units = references.reference_units(two)
        isbn = next(u for u in units if u["anchors"] == {EX + "isbn"})
        wrong = ir.logical("AND", ir.card(None, 1, at="isbn"), ir.datatype("STRING", on=ir.path("isbn")))
        r = evaluate(isbn["semantics"], I(wrong), None, mode=None)
        evidence = fidelity.linking_evidence(I(wrong), units, exclude=[isbn["unit_id"]])
        none = fidelity.linking_evidence(I(ir.card(2, at="isbn")), units, exclude=[isbn["unit_id"]])
        # two gold units equal up to their property: the substitution is ambiguous, so it is no evidence
        three = Graph().parse(data=PREFIXES + """
        ex:G a sh:NodeShape ; sh:targetClass ex:Book ; sh:property [ sh:path ex:isbn ; sh:minCount 1 ] ;
            sh:property [ sh:path ex:code ; sh:maxCount 1 ] ; sh:property [ sh:path ex:label ; sh:maxCount 1 ] .""",
                              format="turtle")
        units3 = references.reference_units(three)
        isbn3 = next(u for u in units3 if u["anchors"] == {EX + "isbn"})
        ambiguous = fidelity.linking_evidence(I(ir.card(None, 1, at="isbn")), units3, exclude=[isbn3["unit_id"]])
        return (r["nl_to_ir"]["status"] == "FAIL" and evidence is not None and evidence["gold_property"] == EX + "code"
                and evidence["ir_property"] == EX + "isbn" and none is None and ambiguous is None)
    guarded("R5 linking evidence: an IR equal to exactly one other gold unit up to its property is a LINKING "
            "disagreement (property substitution); no match, or several, is no evidence", linking_hint)


# -- S: the synthetic corpus by IR family ------------------------------------------------------------------------------

def corpus():
    lit = ir.literal
    seq = ppath(("copy", False), ("limit", False))
    inv = ppath(("author", True))
    every = ir.every_value(ir.path("author"), ir.logical("AND", ir.klass(PERSON, on=ir.FOCUS),
                                                         ir.node_kind("IRI", on=ir.FOCUS)))
    rows = [
        # family, faithful IR, a semantically different IR, hand-authored reference SHACL equal to the faithful IR
        ("CARDINALITY", ir.card(1, 3), ir.card(1, 2), "sh:property [ sh:path ex:author ; sh:minCount 1 ; sh:maxCount 3 ]"),
        ("DATATYPE", ir.datatype("INTEGER"), ir.datatype("DECIMAL"), "sh:property [ sh:path ex:code ; sh:datatype xsd:integer ]"),
        ("DATATYPE_FLOAT", ir.datatype("FLOAT"), ir.datatype("DOUBLE"), "sh:property [ sh:path ex:code ; sh:datatype xsd:float ]"),
        ("CLASS", ir.klass(PERSON), ir.klass(EX + "Agent"), "sh:property [ sh:path ex:author ; sh:class ex:Person ]"),
        ("NODE_KIND", ir.node_kind("IRI"), ir.node_kind("BLANK_NODE_OR_IRI"), "sh:property [ sh:path ex:author ; sh:nodeKind sh:IRI ]"),
        ("VALUE_IN", ir.node("VALUE_IN", path=ir.path("status"), values=[lit("a", "STRING"), lit("b", "STRING")]),
         ir.node("VALUE_IN", path=ir.path("status"), values=[lit("a", "STRING")]),
         'sh:property [ sh:path ex:status ; sh:in ( "a" "b" ) ]'),
        ("REQUIRED_VALUE", ir.node("REQUIRED_VALUE", path=ir.path("status"), value={"iri": EX + "Open"}),
         ir.node("VALUE_IN", path=ir.path("status"), values=[{"iri": EX + "Open"}]),
         "sh:property [ sh:path ex:status ; sh:hasValue ex:Open ]"),
        ("STRING_FORM", ir.node("STRING_FORM", path=ir.path("isbn"), pattern="^[0-9]+$", max_length=13),
         ir.node("STRING_FORM", path=ir.path("isbn"), pattern="^[0-9]+$", max_length=12),
         'sh:property [ sh:path ex:isbn ; sh:pattern "^[0-9]+$" ; sh:maxLength 13 ]'),
        ("BOUND", ir.compare(">=", lit("18")), ir.compare(">", lit("18")), "sh:property [ sh:path ex:age ; sh:minInclusive 18 ]"),
        ("LITERAL_EQUALITY", ir.compare("=", lit("18")), ir.compare("!=", lit("18")), "sh:property [ sh:path ex:age ; sh:in ( 18 ) ]"),
        ("PATH_COMPARISON", ir.compare("<", ir.path("other")), ir.compare("<=", ir.path("other")),
         "sh:property [ sh:path ex:age ; sh:lessThan ex:other ]"),
        ("PATH_DISJOINT", ir.compare("!=", ir.path("other")), ir.compare("=", ir.path("other")),
         "sh:property [ sh:path ex:age ; sh:disjoint ex:other ]"),
        ("AND", ir.logical("AND", ir.card(1), ir.card(1, at="title")), ir.logical("OR", ir.card(1), ir.card(1, at="title")),
         "sh:and ( [ sh:property [ sh:path ex:author ; sh:minCount 1 ] ] [ sh:property [ sh:path ex:title ; sh:minCount 1 ] ] )"),
        ("OR", ir.logical("OR", ir.card(1), ir.card(1, at="title")), ir.logical("XOR", ir.card(1), ir.card(1, at="title")),
         "sh:or ( [ sh:property [ sh:path ex:author ; sh:minCount 1 ] ] [ sh:property [ sh:path ex:title ; sh:minCount 1 ] ] )"),
        ("XONE", ir.logical("XOR", ir.card(1), ir.card(1, at="title")), ir.logical("AND", ir.card(1), ir.card(1, at="title")),
         "sh:xone ( [ sh:property [ sh:path ex:author ; sh:minCount 1 ] ] [ sh:property [ sh:path ex:title ; sh:minCount 1 ] ] )"),
        ("NOT", ir.logical("NOT", ir.card(1)), ir.card(1), "sh:not [ sh:property [ sh:path ex:author ; sh:minCount 1 ] ]"),
        ("IF_THEN", ir.node("IF_THEN", condition=ir.card(1), consequence=ir.card(1, at="title")),
         ir.node("IF_THEN", condition=ir.card(1, at="title"), consequence=ir.card(1)),
         "sh:or ( [ sh:not [ sh:property [ sh:path ex:author ; sh:minCount 1 ] ] ] "
         "[ sh:property [ sh:path ex:title ; sh:minCount 1 ] ] )"),
        ("EVERY_VALUE", every, ir.every_value(ir.path("author"), ir.klass(PERSON, on=ir.FOCUS)),
         "sh:property [ sh:path ex:author ; sh:node [ sh:class ex:Person ; sh:nodeKind sh:IRI ] ]"),
        ("CLOSED", ir.closed([EX + "author", EX + "title"]), ir.closed([EX + "author"]),
         "sh:closed true ; sh:ignoredProperties ( rdf:type ) ; sh:property [ sh:path ex:author ] ; "
         "sh:property [ sh:path ex:title ]"),
        ("INVERSE_PATH", ir.node("CARDINALITY", path=inv, min_count=1), ir.card(1),
         "sh:property [ sh:path [ sh:inversePath ex:author ] ; sh:minCount 1 ]"),
        ("SEQUENCE_PATH", ir.node("CARDINALITY", path=seq, max_count=1), ir.node("CARDINALITY", path=seq, max_count=2),
         "sh:property [ sh:path ( ex:copy ex:limit ) ; sh:maxCount 1 ]"),
        ("NON_CORE_COMPARISON", ir.node("COMPARISON", path=ir.path("age"), operator="<", right_path=seq),
         ir.node("COMPARISON", path=ir.path("age"), operator="<=", right_path=seq), None),
    ]
    return rows


CORPUS_COUNTS = {}


def corpus_checks():
    rows = corpus()
    CORPUS_COUNTS.update(families=len(rows), core=0, sparql=0, references=0)
    for family, faithful, different, reference in rows:
        def faithful_impl(family=family, faithful=faithful):
            plan, artifact = artifact_of(faithful)
            CORPUS_COUNTS["core" if artifact["implementation"] == "CORE" else "sparql"] += 1
            a = semantics.shacl_semantics(artifact["graph"], roots=[artifact["root_shape_iri"]], label="A")
            r = evaluate(None, I(faithful), a, mode=artifact["generation_mode"])
            # agreement with the /16 validator on the same artifact (both independent of each other)
            validation = validate_artifact(artifact, plan, meaning(faithful), shape_namespace=NS, requirement="R1")
            # SO-R: the validator no longer runs the IR's witness cases; a compiled artifact it accepts is
            # COMPILED_removed repair (exact regeneration). The offline IR->SHACL evaluation above is the behavioural check.
            old = validation["assurance"] == "COMPILED_FROM_IR"
            return r["ir_to_shacl"]["status"] == "PASS" and old
        guarded(f'S {family}: the compiled artifact implements the IR (IR->SHACL PASS), accepted by the validator', faithful_impl)

        def also_sparql(faithful=faithful):
            plan = plan_of(faithful, "PREFER_SPARQL")
            if plan["implementation"] != "SPARQL":
                return True
            artifact = sparql_generator.generate_sparql_artifact(plan, NS, "R1")
            CORPUS_COUNTS["sparql"] += 1
            a = semantics.shacl_semantics(artifact["graph"], roots=[artifact["root_shape_iri"]], label="A")
            return evaluate(None, I(faithful), a, mode="COMPILED_SPARQL")["ir_to_shacl"]["status"] == "PASS"
        guarded(f"S {family}: its SPARQL implementation (planner seam) is faithful too", also_sparql)

        def discriminates(faithful=faithful, different=different):
            c = compare(I(faithful), I(different))
            return c["status"] == "MISMATCH" and c["counterexample"] is not None
        guarded(f"S {family}: a semantically different IR is distinguished, with a counterexample", discriminates)

        if reference is not None:
            def against_reference(faithful=faithful, different=different, reference=reference):
                CORPUS_COUNTS["references"] += 1
                good = evaluate(R(reference), I(faithful), None, mode=None)
                bad = evaluate(R(reference), I(different), None, mode=None)
                return good["nl_to_ir"]["status"] == "PASS" and bad["nl_to_ir"]["status"] == "FAIL"
            guarded(f"S {family}: hand-authored reference SHACL: the faithful IR matches, the different one does not",
                    against_reference)


# -- W: witness methodology ------------------------------------------------------------------------------------------

def witness_checks():
    def symmetric():
        ref, i = R(MIN2), I(ir.card(1, at="title"))
        ws = witnesses.witness_set({"REFERENCE": ref, "IR": i})
        sources = {w["source"] for w in ws}
        return {"REFERENCE", "IR", "GENERIC"} <= sources
    guarded("W1 the witness set holds reference-derived, IR-derived and generic witnesses", symmetric)

    def deterministic():
        roles = {"REFERENCE": R(MIN2), "IR": I(ir.card(1)), "ARTIFACT": A(ir.card(1))}
        first = [(w["witness_id"], w["key"]) for w in witnesses.witness_set(roles)]
        again = [(w["witness_id"], w["key"]) for w in witnesses.witness_set(roles)]
        r1, r2 = (evaluate(R(MIN2), I(ir.card(1)), A(ir.card(1))) for _ in range(2))
        return first == again and json.dumps(fidelity.serializable(r1), sort_keys=True) == \
            json.dumps(fidelity.serializable(r2), sort_keys=True)
    guarded("W2 deterministic witnesses and results (same ids, keys and serialized result)", deterministic)

    def subjects_of_deterministic():
        # a SUBJECTS_OF focus gets a fresh blank-node value from the production target helper: its label is random,
        # the witness's serialization must not be
        target = {"kind": "SUBJECTS_OF", "iri": EX + "author"}
        expr = ir.node("CARDINALITY", path=ppath(("author", True)), max_count=1)
        runs = [[graph_text for w in witnesses.witness_set({"IR": I(expr, target)})
                 for graph_text in ["\n".join(sorted(" ".join(t.n3() for t in tr) for tr in w["graph"]))]]
                for _ in range(2)]
        return runs[0] == runs[1] and any("_:" in text for text in runs[0])
    guarded("W2b witnesses with a SUBJECTS_OF focus serialize identically across runs (blank nodes relabelled "
            "deterministically)", subjects_of_deterministic)

    def deduplicated():
        ws = witnesses.witness_set({"REFERENCE": I(ir.card(1)), "IR": I(ir.card(1))})
        return len({w["key"] for w in ws}) == len(ws)
    guarded("W3 witnesses are deduplicated by canonical content", deduplicated)

    def coverage():
        r = evaluate(R(MIN2), I(ir.card(2)), A(ir.card(2)))
        w = r["witnesses"]
        return (w["count"] > 0 and w["reference_conforming"] > 0 and w["reference_violating"] > 0
                and w["boundary"] > 0 and w["weak_coverage"] is False and sum(w["by_source"].values()) == w["count"])
    guarded("W4 coverage report: conforming and violating reference witnesses, boundary witnesses, by source", coverage)

    def weak():
        noop = R("sh:closed false")
        r = evaluate(noop, semantics.no_constraint(), None, mode=None, outcome="NO_CONSTRAINT")
        return r["witnesses"]["weak_coverage"] is True and r["nl_to_ir"]["status"] == "PASS"
    guarded("W5 all witnesses with one reference outcome: weak coverage is flagged, not failed", weak)

    def literal_intermediate():
        seq = ppath(("title", False), ("label", True))
        ws = witnesses.witness_set({"IR": I(ir.node("CARDINALITY", path=seq, min_count=1))})
        return any(isinstance(o, Literal) and (s, p, o) in w["graph"] and any(True for _ in w["graph"].subjects(p2, o))
                   for w in ws if w["source"] == "GENERIC" for s, p, o in w["graph"] for p2 in [URIRef(EX + "label")]
                   if p == URIRef(EX + "title"))
    guarded("W6 generic witnesses put a literal at a forward->inverse junction (exercises the inverse-from-literal case)",
            literal_intermediate)

    def counterexample_compact():
        r = evaluate(R(MIN2), I(ir.card(1)), A(ir.card(1)))
        ce = r["first_counterexample"]
        text = json.dumps(fidelity.serializable(r))
        return (ce and set(ce) >= {"witness_id", "source", "description", "triples", "R", "I", "A"}
                and len(text) < 20000)
    guarded("W7 counterexamples are compact and serializable (witness triples with R/I/A outcomes)",
            counterexample_compact)

    def cache():
        a = A(ir.card(1))
        ws = witnesses.witness_set({"IR": I(ir.card(1))})
        for w in ws + ws:
            a.outcome(w)
        return a.stats["executions"] == len(ws) and a.stats["cache_hits"] == len(ws)
    guarded("W8 evaluation-only cache: one pySHACL run per (shape, witness)", cache)


# -- U: unassessable / malformed references, denominators --------------------------------------------------------------

def unassessable_checks():
    def malformed():
        cases = {
            "ignoredProperties not a list (snik-1/2/7)": PREFIXES + """ex:S a sh:NodeShape ; sh:targetClass ex:Book ;
                sh:closed true ; sh:ignoredProperties rdf:type ; sh:property [ sh:path ex:author ] .""",
            "undefined shape (dcat-13)": PREFIXES + """ex:S a sh:NodeShape ; sh:targetClass ex:Book ;
                sh:property [ sh:path ex:author ; sh:node ex:Undefined ] .""",
            "sh:shape (dcat-16)": PREFIXES + """ex:S a sh:NodeShape ; sh:targetClass ex:Book ;
                sh:property [ sh:path ex:author ; sh:shape [ sh:class ex:Person ] ] .""",
        }
        defective = {"ignoredProperties not a list (snik-1/2/7)": "sh:closed", "undefined shape (dcat-13)": "sh:property",
                     "sh:shape (dcat-16)": "sh:property"}
        verdicts = []
        for name, text in cases.items():
            units = references.reference_units(Graph().parse(data=text, format="turtle"))
            # only the unit holding the defect is unassessable; a sound sibling unit stays assessable
            verdicts.append(bool(units) and all((not u["assessable"] and u["reason"] == "MALFORMED_REFERENCE")
                                                == (u["predicate"] == defective[name]) for u in units))
        return all(verdicts)
    guarded("U1 malformed gold (non-list ignoredProperties, undefined shape, sh:shape): the defective unit is "
            "MALFORMED_REFERENCE, its sound siblings stay assessable", malformed)

    def not_text2shacl_error():
        r = evaluate(None, I(ir.card(1)), A(ir.card(1)), reference_reason="MALFORMED_REFERENCE")
        return (r["nl_to_ir"]["status"] == "UNASSESSABLE" and r["nl_to_ir"]["reason"] == "MALFORMED_REFERENCE"
                and r["ir_to_shacl"]["status"] == "PASS" and r["diagnostic_class"] == "IMPLEMENTATION_MATCH_ONLY")
    guarded("U2 a malformed reference is never a Text2SHACL error; IR->SHACL stays assessable", not_text2shacl_error)

    def denominators():
        results = [evaluate(R(MIN2), I(ir.card(2)), A(ir.card(2))),
                   evaluate(R(MIN2), I(ir.card(1)), A(ir.card(1))),
                   evaluate(None, I(ir.card(1)), A(ir.card(1)), reference_reason="MALFORMED_REFERENCE"),
                   evaluate(R(MIN1), None, None, mode=None, outcome="SEMANTIC_GAP"),
                   evaluate(R(MIN1), None, None, mode=None, outcome="OPERATIONAL")]
        s = fidelity.summarize(results)
        n = s["nl_to_ir"]
        # NL->IR: malformed reference and operational stop are UNASSESSABLE, the GAP is NOT_APPLICABLE
        return (n["PASS"] == 1 and n["FAIL"] == 1 and n["denominator"] == 2 and n["UNASSESSABLE"] == 2
                and n["NOT_APPLICABLE"] == 1 and s["ir_to_shacl"]["denominator"] == 3
                and s["ir_to_shacl"]["PASS"] == 3 and s["diagnostic_classes"]["INTERPRETATION_ERROR"] == 1)
    guarded("U3 metrics expose denominators: unassessable and not-applicable never count as success or failure",
            denominators)

    def operational():
        r = evaluate(R(MIN1), None, None, mode=None, outcome="OPERATIONAL")
        return r["nl_to_ir"]["status"] == "UNASSESSABLE" and r["nl_to_ir"]["reason"] == "OPERATIONAL_FAILURE"
    guarded("U4 an operational stop is UNASSESSABLE / OPERATIONAL_FAILURE", operational)

    def engine_error():
        broken = semantics.shacl_semantics(PREFIXES + "ex:S a sh:NodeShape ; sh:targetClass ex:Book ; "
                                           "sh:property [ sh:path ex:author ; sh:minCount \"x\" ] .", label="R")
        r = evaluate(broken, I(ir.card(1)), A(ir.card(1)))
        return r["nl_to_ir"]["status"] == "UNASSESSABLE"
    guarded("U5 a reference the engine cannot run is UNASSESSABLE, not a mismatch", engine_error)


# -- H: no leakage, evaluation outside production ------------------------------------------------------------------------

def _imports(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def leakage_checks():
    src = os.path.join(ROOT, "src")
    offenders = []
    for base, _, files in os.walk(src):
        for name in files:
            if name.endswith(".py"):
                path = os.path.join(base, name)
                if any(m.split(".")[0] in ("evaluation", "tests") or "gold_ir_adapter" in m for m in _imports(path)):
                    offenders.append(os.path.relpath(path, ROOT))
    check(f"H1 no production module imports evaluation/, tests/ or the gold adapter {offenders[:3]}", not offenders)
    pkg = os.path.join(ROOT, "evaluation", "metrics", "semantic_fidelity")
    exists = os.path.isdir(pkg)
    check("H2 the evaluator lives in evaluation/metrics/semantic_fidelity (evaluation-only)", exists)
    if exists:
        texts = "".join(open(os.path.join(pkg, n), encoding="utf-8").read() for n in sorted(os.listdir(pkg))
                        if n.endswith(".py"))
        check("H3 the evaluator never calls a model, a planner, a generator or the compiler (no circular I/A)",
              not any(t in texts for t in ("llm", "ChatModel", "invoke(", "generate_core_artifact",
                                            "compile_violation", "plan_constraint", "generate_sparql_artifact")))
    oracle = os.path.join(src, "text2shacl", "semantic_ir", "semantics.py")
    check("H4 the IR oracle imports no generator or compiler (independent of the implementation)",
          not any(("core_generator" in m or "sparql_compilation" in m or "sparql_generator" in m)
                  for m in _imports(oracle)))


# -- X: the review findings, each a reproduced counterexample ----------------------------------------------------

def _witness(text, focus, wid="x"):
    graph = Graph().parse(data=PREFIXES + text, format="turtle")
    from evaluation.metrics.semantic_fidelity import graphs as g
    return {"witness_id": wid, "source": "GENERIC", "description": wid, "graph": graph, "focus": URIRef(focus),
            "traits": frozenset(), "boundary": False, "key": g.canonical(graph, URIRef(focus)) + wid}


def review_checks():
    def qualified_siblings():
        gold = Graph().parse(data=PREFIXES + """
        ex:S a sh:NodeShape ; sh:targetClass ex:Book ;
            sh:property [ sh:path ex:p ; sh:qualifiedValueShape [ sh:class ex:C ] ; sh:qualifiedMinCount 1 ;
                          sh:qualifiedValueShapesDisjoint true ] ;
            sh:property [ sh:path ex:p ; sh:qualifiedValueShape [ sh:class ex:D ] ; sh:qualifiedMinCount 0 ] .""",
                             format="turtle")
        units = references.reference_units(gold)
        w = _witness("ex:f ex:p ex:v . ex:v a ex:C, ex:D .", EX + "f")
        whole = semantics.shacl_semantics(gold, label="R").outcome(w)
        first = next(u for u in units if "qualifiedValueShapesDisjoint" in " ".join(graphs_text(u["graph"])))
        return whole == "VIOLATES" and first["semantics"].outcome(w) == "VIOLATES"
    guarded("X1 isolation keeps the sibling qualified value shapes a disjoint qualified unit depends on",
            qualified_siblings)

    def divergence_needs_operation():
        expr = ir.compare(">=", ir.literal("1"))
        ws = [w for w in witnesses.witness_set({"IR": I(expr)}, generic=False)
              if "date_value_against_numeric_bound" in w["traits"] or "no value" in w["description"]]
        empty = shacl("sh:closed false", label="A")
        faithful = A(expr)
        bad, good = fidelity.compare(I(expr), empty, ws), fidelity.compare(I(expr), faithful, ws)
        dated = next(w for w in ws if "date_value_against_numeric_bound" in w["traits"])
        return (bad["status"] == "MISMATCH" and good["status"] == "MATCH"
                and fidelity._divergence_applies(faithful, dated) and not fidelity._divergence_applies(empty, dated))
    guarded("X2 a listed engine divergence excuses a mismatch only when the SHACL side uses the operation the quirk "
            "concerns (an artifact with no bound is not excused)", divergence_needs_operation)

    def modifiers():
        flags = Graph().parse(data=PREFIXES + 'ex:S a sh:NodeShape ; sh:targetClass ex:Book ; sh:pattern "a$" ; '
                                              'sh:flags "i" .', format="turtle")
        off = Graph().parse(data=PREFIXES + "ex:S a sh:NodeShape ; sh:targetClass ex:Book ; sh:deactivated true ; "
                                            "sh:class ex:Person .", format="turtle")
        w = _witness("ex:A ex:any ex:x .", EX + "A")
        fu, du = references.reference_units(flags), references.reference_units(off)
        return ([u["predicate"] for u in fu] == ["sh:pattern"] and fu[0]["semantics"].outcome(w) == "SATISFIES"
                and [u["predicate"] for u in du] == ["sh:class"] and du[0]["semantics"].outcome(w) == "SATISFIES")
    guarded("X4 modifiers stay with their constraint (sh:flags with sh:pattern, sh:deactivated with every unit) and "
            "are never units of their own", modifiers)

    def nested_implicit_target():
        text = PREFIXES + """ex:S a sh:NodeShape ; sh:targetClass ex:Book ; sh:or ( ex:N [ ] ) .
        ex:N a rdfs:Class ; sh:property [ sh:path ex:q ; sh:minCount 1 ] ."""
        text = text.replace("@prefix rdf:", "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n@prefix rdf:")
        w = _witness("@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> . ex:f a ex:N, ex:Book .", EX + "f")
        # the condition of S (its root): N's own implicit target must not leak into it
        return semantics.shacl_semantics(text, roots=[EX + "S"], label="R").outcome(w) == "SATISFIES"
    guarded("X5 a nested shape that is also a class (not typed sh:NodeShape) loses its implicit target too",
            nested_implicit_target)

    def implicit_root_target():
        text = PREFIXES.replace("@prefix rdf:", "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n@prefix rdf:") \
            + "ex:Book a sh:NodeShape, rdfs:Class ; sh:property [ sh:path ex:author ; sh:minCount 1 ] ."
        r = semantics.shacl_semantics(text, label="R")
        units = references.reference_units(Graph().parse(data=text, format="turtle"))
        result = evaluate(r, I(ir.card(1)), None, mode=None)
        return (r.targets == [BOOK_TARGET] and units and units[0]["targets"] == [BOOK_TARGET]
                and result["nl_to_ir"]["status"] == "PASS")
    guarded("X6 an implicit class target (a shape that is also an rdfs:Class) is a target for target fidelity",
            implicit_root_target)

    def chronology():
        from evaluation.metrics.semantic_fidelity import persisted
        steps = [{"action": "GENERATE_CORE", "constraint_id": "C1", "outcome": "artifact", "seq": 2,
                  "output": {"root_shape_iri": "urn:old"}},
                 {"action": "SYNTHESIZE_FROM_IR", "constraint_id": "C1", "outcome": "artifact", "seq": 3,
                  "output": {"root_shape_iri": "urn:new"}}]
        return persisted.last_generation(steps, "C1")["output"]["root_shape_iri"] == "urn:new"
    guarded("X7 the IR's artifact is the latest generator step across GENERATE_CORE / GENERATE_SPARQL / "
            "SYNTHESIZE_FROM_IR (chronology, not action priority)", chronology)

    def literal_canonical():
        from evaluation.metrics.semantic_fidelity import graphs as g
        a = _witness('ex:f ex:p "urn:text2shacl:case:case-00/x" .', EX + "f")
        b = _witness('ex:f ex:p "urn:text2shacl:case:case-01/x" .', EX + "f")
        return g.canonical(a["graph"], a["focus"]) != g.canonical(b["graph"], b["focus"])
    guarded("X8 canonical keys never rewrite literal lexical forms (no cache collision between different literals)",
            literal_canonical)


def graphs_text(graph):
    return [" ".join(t.n3() for t in triple) for triple in graph]


# -- P12: the persisted campaign, a few hand-audited cases (read-only; skipped when the campaign is absent) -----------



GROUPS = {"P": path_checks, "DEC": decomposition_checks, "S": corpus_checks, "W": witness_checks,
          "U": unassessable_checks, "H": leakage_checks, "X": review_checks}


def main():
    for name, group in GROUPS.items():
        print(f"\n# {name}")
        try:
            group()
        except Exception as exc:  # noqa: BLE001
            check(f"group {name} ran [crash: {type(exc).__name__}: {exc}]", False)
            traceback.print_exc()
    if fidelity is not None and "--no-mutations" not in sys.argv:
        print("\n# M mutations")
        import tests.support.semantic_fidelity_mutations as semantic_fidelity_mutations
        for name, letters, caught in semantic_fidelity_mutations.run(GROUPS, CHECKS, FAILED, QUIET):
            check(f"M {name} is caught by {' '.join(letters)}", caught)
    print(f"\ncorpus: {CORPUS_COUNTS}")
    print(f"\n{sum(CHECKS)}/{len(CHECKS)} checks passed")
    if FAILED:
        print(f"{len(FAILED)} FAILED")
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")  # the run_tests.py summary line
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
