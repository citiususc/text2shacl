"""Semantic Grounder completeness — omissions are asked about, never filled in by code.

    python tests/unit/understanding/test_grounder_completeness_questions.py

The NL interpretation audit found the Grounder's dominant semantic error to be OMISSION ("string-based
identifier" without xsd:string, "direct link"/"URL" without sh:IRI, "nested record" without sh:BlankNode, an authorized
value class unused). ``_Reader.missing_obligations`` detects, deterministically and conservatively, the families a
constraint's own words state explicitly that no node of a GROUNDED meaning represents (a family is satisfied by ANY of
its representations); ``_completeness_followup`` then asks ONE question (its own operation) and adopts the answer only
if it is GROUNDED and valid in full (authorization, check_stated...), keeps every component of the first meaning and
misses fewer items. Otherwise the first meaning stands. Code never adds a component; the meaning records the outcome
(``provenance.completeness``). Model-free (scripted replies).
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
from text2shacl.runtime.execution_budget import BudgetExhausted  # noqa: E402

EX = c12.EX
DATATYPE, OBJECT, CLASS = ["datatype_property"], ["object_property"], ["class"]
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
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply)


def grounded(expression):
    return {"status": "GROUNDED", "expression": expression}


def P(a):
    return [{"property": a, "inverse": False}]


def setup(text, prop="id", mention="identifier", types=DATATYPE, extra=()):
    value = c12.gi(text, term(mention, "PROPERTY", EX + prop, types), *extra, focus=("CLASS", EX + "Thing"))
    return value, c12.refs(value)


def run(value, *replies):
    model = Seq(*replies)
    execution = G.ground_constraint(value, model=model)
    return execution, model


def kinds(execution):
    return sorted(n["kind"] + ":" + str(n.get("datatype") or n.get("node_kind") or n.get("class_iri") or "")
                  for n in G._nodes(execution.outcome["semantic_constraint"]["expression"])
                  if n["kind"] not in ("LOGICAL",))


def completeness(execution):
    return execution.outcome["semantic_constraint"]["provenance"].get("completeness")


STRING_TEXT = "Each record must specify exactly one string-based identifier."


def group_o():
    """Obligations detected (historical omissions) and their negative controls."""
    def missing(text, expression, **kw):
        value, refs = setup(text, **kw)
        reader = G._Reader(value, G.grounding_evidence(), (), None, True, G.default_constraint_registry())
        meaning = reader.meaning(reader.expression(expression(refs), "expression"))
        return [m["family"] for m in reader.missing_obligations(meaning)]
    card = lambda prop="id": lambda r: {"kind": "CARDINALITY", "path": P(r[EX + prop]), "min_count": 1, "max_count": 1}  # noqa
    check("O1 chemrof-73/15/55 'string-based identifier' + CARDINALITY only -> STRING_DATATYPE missing",
          lambda: missing(STRING_TEXT, card()) == ["STRING_DATATYPE"])
    check("O2 epo-44 'provided as a direct link' -> IRI_NODE missing",
          lambda: missing("The buyer must be provided as a direct link.",
                          lambda r: {"kind": "CARDINALITY", "path": P(r[EX + "buyer"]), "min_count": 1},
                          prop="buyer", mention="buyer", types=OBJECT) == ["IRI_NODE"])
    check("O3 chemrof-55 'formatted as an internal nested record' -> BLANK_NODE missing",
          lambda: missing("The entity can have at most one categorization, formatted as an internal nested record.",
                          lambda r: {"kind": "CARDINALITY", "path": P(r[EX + "cat"]), "max_count": 1},
                          prop="cat", mention="categorization", types=OBJECT) == ["BLANK_NODE"])
    check("O4 an unused authorized class is NOT an obligation (E2E-14 'Every Book or Magazine must have a "
          "title': Magazine is a focus alternative) -> nothing asked",
          lambda: missing("Every Book or Magazine must have a title.",
                          lambda r: {"kind": "CARDINALITY", "path": P(r[EX + "title"]), "min_count": 1},
                          prop="title", mention="title",
                          extra=(term("Magazine", "CLASS", EX + "Magazine", CLASS),)) == [])
    check("O5 negative: no type words -> nothing asked ('exactly one identifier')",
          lambda: missing("Each record must specify exactly one identifier.", card()) == [])
    check("O6 negative: a property NAME is no type ('exactly one title' over a linked 'title')",
          lambda: missing("Each record must specify exactly one title.", card("title"), prop="title",
                          mention="title") == [])
    check("O7 alternatives satisfy: LANG_STRING a string; BLANK_NODE_OR_IRI both a nested record and a link — but a "
          "value class establishes no IRI node kind, a LITERAL or STRING_FORM no STRING",
          lambda: G._FAMILY_SATISFIED["STRING_DATATYPE"]({"kind": "VALUE_TYPE", "datatype": "LANG_STRING"})
          and not G._FAMILY_SATISFIED["IRI_NODE"]({"kind": "VALUE_TYPE", "class_iri": EX + "Buyer"})
          and not G._FAMILY_SATISFIED["STRING_DATATYPE"]({"kind": "STRING_FORM"})
          and not G._FAMILY_SATISFIED["STRING_DATATYPE"]({"kind": "VALUE_TYPE", "node_kind": "LITERAL"})
          and missing("The established standard must be represented as either an internal nested record or a direct "
                      "link.", lambda r: {"kind": "VALUE_TYPE", "path": P(r[EX + "std"]),
                                          "node_kind": "BLANK_NODE_OR_IRI"},
                      prop="std", mention="established standard", types=OBJECT) == [])
    check("O10 two constrained paths: nothing asked (which value the type is stated for is not read)",
          lambda: missing("Each record must specify exactly one string-based identifier and one boolean flag.",
                          lambda r: {"kind": "LOGICAL", "operator": "AND", "operands": [
                              {"kind": "CARDINALITY", "path": P(r[EX + "id"]), "min_count": 1, "max_count": 1},
                              {"kind": "CARDINALITY", "path": P(r[EX + "flag"]), "min_count": 1, "max_count": 1}]},
                          extra=(term("boolean flag", "PROPERTY", EX + "flag", DATATYPE),)) == [])
    check("O11 a type under NOT does not satisfy: NOT(VALUE_TYPE STRING) leaves STRING_DATATYPE missing",
          lambda: [n["kind"] for n in G._positive_nodes({"kind": "LOGICAL", "operator": "NOT", "operands": [
              {"kind": "VALUE_TYPE", "datatype": "STRING"}]})] == ["LOGICAL"])
    check("O8 a meaning that reads no property (a CLOSED shape) is never asked",
          lambda: missing("The data model is strictly closed; any identifier is string-based.",
                          lambda r: {"kind": "CLOSED", "declared_properties": [], "ignored_properties": []}) == [])
    check("O9 numeric family: 'formatted as a floating-point number' is satisfied by DECIMAL (gold float vs decimal "
          "is not an omission)",
          lambda: missing("The gross price must be formatted as a floating-point number.",
                          lambda r: {"kind": "VALUE_TYPE", "path": P(r[EX + "price"]), "datatype": "DECIMAL"},
                          prop="price", mention="gross price") == [])


def group_f():
    """The follow-up: adoption only of a valid, monotone, less incomplete answer; bounded; never invents."""
    value, refs = setup(STRING_TEXT)
    a = refs[EX + "id"]
    first = grounded({"kind": "CARDINALITY", "path": P(a), "min_count": 1, "max_count": 1})
    complete = grounded({"kind": "LOGICAL", "operator": "AND", "operands": [
        first["expression"], {"kind": "VALUE_TYPE", "path": P(a), "datatype": "STRING"}]})

    def f1():
        ex, model = run(value, first, complete)
        return kinds(ex) == ["CARDINALITY:", "VALUE_TYPE:STRING"] and completeness(ex)["outcome"] == "ADOPTED" \
            and len(model.calls) == 2 and ex.model_calls == 2 \
            and "string-based" in model.calls[1][-1]["content"]
    check("F1 an omitted stated STRING is asked about once and the complete answer adopted (2 calls)", f1)

    def f2b():
        card = {"kind": "CARDINALITY", "path": {"steps": [{"property_iri": EX + "id", "inverse": False}]},
                "min_count": 1}
        vt = {"kind": "VALUE_TYPE", "path": card["path"], "value_kind": "DATATYPE", "datatype": "STRING"}
        keeps = lambda old, new: set(G._leaves(old)) <= set(G._leaves(new))  # noqa: E731 — the adoption rule
        return keeps(card, {"kind": "LOGICAL", "operator": "AND", "operands": [card, vt]}) \
            and not keeps(card, {"kind": "LOGICAL", "operator": "OR", "operands": [card, vt]}) \
            and not keeps(card, {"kind": "LOGICAL", "operator": "NOT", "operands": [card]}) \
            and not keeps(card, {"kind": "IF_THEN", "condition": vt, "consequence": card})
    check("F2b the adoption rule is 'first meaning AND additions': a restructuring with the same leaves (AND -> OR, a "
          "NOT, a move under IF_THEN) is not adopted", f2b)

    def f11():
        negated = grounded({"kind": "LOGICAL", "operator": "AND", "operands": [first["expression"], {
            "kind": "LOGICAL", "operator": "NOT", "operands": [
                {"kind": "VALUE_TYPE", "path": P(a), "datatype": "STRING"}]}]})
        return not G._addition_admissible(
            G._Reader(value, G.grounding_evidence(), (), None, True, G.default_constraint_registry()).expression(
                first["expression"], "e"),
            G._Reader(value, G.grounding_evidence(), (), None, True, G.default_constraint_registry()).expression(
                negated["expression"], "e"))
    check("F11 (review P1) an added NEGATED type test is never adopted (only positive type tests on constrained paths)",
          f11)

    def f12():
        ex, model = run(value, first, complete)
        shown = model.calls[1][-2]["content"]
        return '"property"' in shown and '"property_iri"' not in shown
    check("F12 (review P2) the question shows the model's own reply (its refs and schema), not the materialized IR", f12)

    def f13():
        ex, model = run(value, first, "null")
        return completeness(ex)["outcome"] == "FOLLOWUP_REJECTED" and kinds(ex) == ["CARDINALITY:"]
    check("F13 (review P3) an empty/None answer is read and rejected (settled), the first meaning kept", f13)

    def f2():
        ex, model = run(value, first, grounded({"kind": "VALUE_TYPE", "path": P(a), "datatype": "STRING"}))
        return kinds(ex) == ["CARDINALITY:"] and completeness(ex)["outcome"] == "FOLLOWUP_NOT_ADOPTED"
    check("F2 an answer that drops a component of the first meaning is not adopted (monotone)", f2)

    def f3():
        ex, model = run(value, first, "not json")
        return kinds(ex) == ["CARDINALITY:"] and completeness(ex)["outcome"] == "FOLLOWUP_REJECTED" \
            and completeness(ex)["still_missing"] == ["STRING_DATATYPE"]
    check("F3 an unusable answer keeps the first meaning, with the diagnostic (still_missing)", f3)

    def f4():
        hallucinated = grounded({"kind": "LOGICAL", "operator": "AND", "operands": [
            first["expression"], {"kind": "VALUE_TYPE", "path": P(a), "datatype": "STRING"},
            {"kind": "STRING_FORM", "path": P(a), "max_length": 12}]})
        ex, _ = run(value, first, hallucinated)
        return kinds(ex) == ["CARDINALITY:"] and completeness(ex)["outcome"] == "FOLLOWUP_REJECTED"
    check("F4 an answer adding an UNSTATED component (max_length 12) is refused by the reader: the first meaning "
          "stands (the follow-up cannot fabricate)", f4)

    def f5():
        ex, model = run(value, first, first)
        return kinds(ex) == ["CARDINALITY:"] and completeness(ex)["outcome"] == "FOLLOWUP_NOT_ADOPTED"
    check("F5 the model may keep its meaning (the item not required): kept, diagnostic recorded", f5)

    def f6():
        ex, model = run(value, first, RuntimeError("backend down"))
        return status_ok(ex) and completeness(ex)["outcome"] == "FOLLOWUP_FAILED" and len(model.calls) == 2
    check("F6 a backend failure of the follow-up keeps the first meaning (no failure of the grounding)", f6)

    def f7():
        ex, model = run(value, first, BudgetExhausted({"scope": "run", "resource": "model_calls", "used": 1,
                                                        "limit": 1, "requested": 1}))
        return status_ok(ex) and completeness(ex)["outcome"] == "NOT_ASKED_BUDGET" and ex.model_calls == 1
    check("F7 no budget: not asked, first meaning, the refused call not counted", f7)

    def f8():
        plain, _ = setup("Each record must specify exactly one identifier.")
        ex, model = run(plain, first)
        return len(model.calls) == 1 and completeness(ex) is None
    check("F8 no obligation: no extra call, no completeness record (previously correct outputs unchanged)", f8)

    def f9():
        ex, model = run(value, {"status": "SEMANTIC_GAP", "gaps": [{
            "kind": "MISSING_TERM", "mention": "C1.M1", "phrase": "identifier", "role": "property", "nominated": [],
            "detail": "x"}]})
        return ex.outcome["status"] == "SEMANTIC_GAP" and len(model.calls) == 1
    check("F9 a SEMANTIC_GAP (abstention) is never followed up: uncertainty semantics preserved", f9)

    def f10():
        ex, model = run(value, first, first, first)
        return len(model.calls) == 2
    check("F10 bounded: exactly one follow-up call, whatever the answer", f10)


def status_ok(execution):
    return execution.outcome is not None and execution.outcome["status"] == "GROUNDED"


MUTATIONS = {
    "M1 no follow-up (pre-fix)": (mock.patch.object(G, "_completeness_followup", lambda e, *a: e), ("F1",)),
    "M2 adoption without the superset rule": (mock.patch.object(G, "_leaves", lambda expression: []), ("F2",)),
    "M4 the superset rule over leaves only (pre-hardening)": (
        mock.patch.object(G, "_leaves", lambda e: [json.dumps(G._canonical(n), sort_keys=True) for n in G._nodes(e)
                                                   if n.get("kind") not in ("LOGICAL", "IF_THEN", "EVERY_VALUE")]),
        ("F2b",)),
    "M3 no detection": (mock.patch.object(G._Reader, "missing_obligations", lambda self, m: []), ("O1", "F1")),
}


def main(argv):
    groups = {"O": group_o, "F": group_f}
    for group in groups.values():
        group()
    if "--no-mutations" not in argv:
        for name, (patch, expected) in MUTATIONS.items():
            checks, failed = len(CHECKS), len(FAILED)
            QUIET[0] = True
            try:
                with patch:
                    for prefix in sorted({e[0] for e in expected}):
                        groups[prefix]()
            finally:
                QUIET[0] = False
            broken = {f.split(" ")[0] for f, _ in FAILED[failed:]}
            del CHECKS[checks:], FAILED[failed:]
            caught = sorted(set(expected) & broken)
            check(f"{name}: caught by {caught or 'nothing'}", bool(caught))
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    for name, where in FAILED:
        print(f"  FAILED: {name}" + (f" ({where})" if where else ""))
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
