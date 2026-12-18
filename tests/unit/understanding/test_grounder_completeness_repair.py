"""Semantic Grounder completeness repairs — one reading of "stated", monotone strengthening.

    python tests/unit/understanding/test_grounder_completeness_repair.py

The interpretation diagnostic CONFIRMED that the
completeness follow-up dropped correct repairs (IRI adopted 1/31 in sp24) because the deterministic contracts that
decide a repair disagree with each other:

* detection (``missing_obligations``) and verification (``check_stated``) read the same words with different cues, and
  ``value_type_stated`` sets a linked property mention aside only when its head word fullmatches the cue it is given —
  "direct link" (linked to concernsLot, attestedByLabel...) is a statement for the family cue and a NAME for the generic
  node-kind cue, so the model is asked for an IRI that the reader then refuses (also on a first reply: retries,
  operational failures). Same for "string-based name" and STRING;
* adoption (``_addition_admissible``) compared root-AND conjuncts only: an IRI added inside an EVERY_VALUE condition
  or an IF_THEN consequence counted as "a component changed";
* detection did not read a disjunction: OR(STRING, LANG_STRING) left STRING "missing".

The contract: the words that ASK for a family accept its base
representation; a reply is adopted only as the first meaning strengthened by compatible positive type tests at the
positions it requires, on paths its own scope constrains; detection reads OR/XOR. Everything else is unchanged: no code
adds a component, a class is no IRI, no new property, no negation, one follow-up, an abstention is never followed up.
Model-free (scripted replies).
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
from text2shacl.generation.planning import planner# noqa: E402
from text2shacl.generation import core_generator# noqa: E402
from text2shacl.understanding.grounding.registry_classification import classify  # noqa: E402
from text2shacl.semantic_ir.models import validate_semantic_constraint  # noqa: E402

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
    """Scripted replies in order; an exhausted script is a backend failure (never a made-up reply)."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def invoke(self, messages):
        self.calls.append(messages)
        if not self.replies:
            raise RuntimeError("script exhausted")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply)


def grounded(expression):
    return {"status": "GROUNDED", "expression": expression}


def P(a, inverse=False):
    return [{"property": a, "inverse": inverse}]


def AND(*operands):
    return {"kind": "LOGICAL", "operator": "AND", "operands": list(operands)}


def card(path, low=None, high=None):
    node = {"kind": "CARDINALITY", "path": path}
    if low is not None:
        node["min_count"] = low
    if high is not None:
        node["max_count"] = high
    return node


def vt(path, **kw):
    return {"kind": "VALUE_TYPE", "path": path, **kw}


def every(path, condition):
    return {"kind": "EVERY_VALUE", "path": path, "condition": condition}


def if_then(condition, consequence):
    return {"kind": "IF_THEN", "condition": condition, "consequence": consequence}


def setup(text, *terms):
    value = c12.gi(text, *terms, focus=("CLASS", EX + "Record"))
    return value, c12.refs(value)


def reader(value):
    return G._Reader(value, G.grounding_evidence(), (), None, True, G.default_constraint_registry())


def run(value, *replies):
    model = Seq(*replies)
    return G.ground_constraint(value, model=model), model


def status(execution):
    return (execution.outcome or {}).get("status") or (execution.error or {}).get("type")


def tests_of(execution):
    """The type tests of the final meaning: (kind, value) pairs, sorted."""
    meaning = (execution.outcome or {}).get("semantic_constraint")
    if not meaning:
        return None
    return sorted((n["value_kind"], n.get("datatype") or n.get("node_kind") or n.get("class_iri"))
                  for n in G._nodes(meaning["expression"]) if n["kind"] == "VALUE_TYPE")


def completeness(execution):
    return ((execution.outcome or {}).get("semantic_constraint") or {}).get("provenance", {}).get("completeness")


def outcome(execution):
    record = completeness(execution)
    return record and record["outcome"]


def admissible(value, first, second):
    r = reader(value)
    return G._addition_admissible(r.expression(first, "e"), r.expression(second, "e"))


# --- fixtures (sp24 phrasings) -----------------------------------------------------------------------------------

LINK_TEXT = "The record must provide exactly one direct link to a Lot."  # epo-8 C1, epo-32 C1, epo-44 C2...


def link_case():
    value, refs = setup(LINK_TEXT, term("direct link", "PROPERTY", EX + "concernsLot", OBJECT),
                        term("Lot", "CLASS", EX + "Lot", CLASS))
    return value, refs[EX + "concernsLot"], refs[EX + "Lot"]


NAME_TEXT = "Each chemical entity may have at most one string-based name."  # chemrof-4 C3, chemrof-64 C3


def name_case():
    value, refs = setup(NAME_TEXT, term("string-based name", "PROPERTY", EX + "name", DATATYPE))
    return value, refs[EX + "name"]


SUBTYPE_TEXT = "The entity may designate subtypes, each given as a direct link to a Grouping Class."  # chemrof-20 C6


def subtype_case():
    value, refs = setup(SUBTYPE_TEXT, term("subtypes", "PROPERTY", EX + "subtypeOf", OBJECT),
                        term("Grouping Class", "CLASS", EX + "GroupingClass", CLASS))
    return value, refs[EX + "subtypeOf"], refs[EX + "GroupingClass"]


LINE_TEXT = "If a line is specified, it must be given as a direct link to an Order Line."  # epo-19 C3, chemrof-9 C4


def line_case():
    value, refs = setup(LINE_TEXT, term("line", "PROPERTY", EX + "line", OBJECT),
                        term("Order Line", "CLASS", EX + "OrderLine", CLASS))
    return value, refs[EX + "line"], refs[EX + "OrderLine"]


ACCOUNT_TEXT = ("The payment account name must be formatted as either a standard text string or a language-specific "
                "text string.")  # epo-29 C4, epo-2 C4, epo-36 C3, epo-42 C1


def account_case():
    value, refs = setup(ACCOUNT_TEXT, term("payment account name", "PROPERTY", EX + "accountName", DATATYPE))
    return value, refs[EX + "accountName"]


# --- R: the confirmed defect (RED under the earlier implementation) ------------------------------------------------------

def group_r():
    def r1():
        value, a, lot = link_case()
        first = grounded(AND(card(P(a), 1, 1), vt(P(a), **{"class": lot})))
        repaired = grounded(AND(card(P(a), 1, 1), vt(P(a), **{"class": lot}), vt(P(a), node_kind="IRI")))
        ex, model = run(value, first, repaired)
        return outcome(ex) == "ADOPTED" and ("NODE_KIND", "IRI") in tests_of(ex) and len(model.calls) == 2 \
            and completeness(ex)["still_missing"] == []
    check("R1 'direct link' linked to a PROPERTY (concernsLot): the asked IRI repair is ADOPTED (sp24: rejected as "
          "unstated)", r1)

    def r2():
        value, a, lot = link_case()
        complete = grounded(AND(card(P(a), 1, 1), vt(P(a), **{"class": lot}), vt(P(a), node_kind="IRI")))
        ex, model = run(value, complete)
        return status(ex) == "GROUNDED" and len(model.calls) == 1 and ("NODE_KIND", "IRI") in tests_of(ex) \
            and completeness(ex) is None
    check("R2 the same words accept an IRI in a FIRST reply: GROUNDED in one call, nothing asked (sp24: refused, "
          "retried, operational failures)", r2)

    def r3():
        value, a = name_case()
        first = grounded(card(P(a), high=1))
        ex, model = run(value, first, grounded(AND(card(P(a), high=1), vt(P(a), datatype="STRING"))))
        return outcome(ex) == "ADOPTED" and ("DATATYPE", "STRING") in tests_of(ex)
    check("R3 'string-based name' linked to a PROPERTY: the asked STRING repair is ADOPTED", r3)

    def r4():
        value, s, gc = subtype_case()
        first = grounded(every(P(s), vt([], **{"class": gc})))
        repaired = grounded(every(P(s), AND(vt([], **{"class": gc}), vt([], node_kind="IRI"))))
        ex, _ = run(value, first, repaired)
        return outcome(ex) == "ADOPTED" and tests_of(ex) == [("CLASS", EX + "GroupingClass"), ("NODE_KIND", "IRI")]
    check("R4 an IRI added inside an EVERY_VALUE condition (the values' scope) is a monotone strengthening: ADOPTED", r4)

    def r5():
        value, a, ol = line_case()
        first = grounded(if_then(card(P(a), 1), vt(P(a), **{"class": ol})))
        repaired = grounded(if_then(card(P(a), 1), AND(vt(P(a), **{"class": ol}), vt(P(a), node_kind="IRI"))))
        ex, _ = run(value, first, repaired)
        return outcome(ex) == "ADOPTED" and ("NODE_KIND", "IRI") in tests_of(ex)
    check("R5 an IRI added inside an IF_THEN consequence ((A -> B) plus (A -> T)) is ADOPTED", r5)

    def r6():
        value, a = account_case()
        alternatives = every(P(a), {"kind": "LOGICAL", "operator": "OR", "operands": [
            vt([], datatype="STRING"), vt([], datatype="LANG_STRING")]})
        r = reader(value)
        missing = r.missing_obligations(r.meaning(r.expression(alternatives, "expression")))
        ex, model = run(value, grounded(alternatives))
        return missing == [] and len(model.calls) == 1 and completeness(ex) is None
    check("R6 OR(STRING, LANG_STRING) represents the string family: nothing asked, one call (sp24: 4 useless "
          "follow-ups)", r6)

    def r7():
        value, s, gc = subtype_case()
        first = every(P(s), vt([], **{"class": gc}))
        focus_iri = AND(first, vt([], node_kind="IRI"))  # the FOCUS made an IRI: [] at the root is the focus
        return not admissible(value, first, focus_iri)
    check("R7 scope: an empty path inside EVERY_VALUE is the value, at the root it is the focus — a root addition on "
          "[] is a NEW path, not admissible (previously: admitted)", r7)

    def r8():
        value, a, lot = link_case()
        first = AND(card(P(a), 1, 1), vt(P(a), node_kind="LITERAL"))
        contradictory = AND(card(P(a), 1, 1), vt(P(a), node_kind="LITERAL"), vt(P(a), node_kind="IRI"))
        return not admissible(value, first, contradictory)
    check("R8 a contradictory addition (IRI over a required LITERAL, same path) is never admissible (previously: "
          "admitted at the root)", r8)

    # --- review findings (Assignment C), each confirmed by execution before the fix -------------------------
    def refused(value, expression):
        r = reader(value)
        try:
            r.meaning(r.expression(expression, "expression"))
            return False
        except G._Invalid as exc:
            return exc.type == "unstated_semantics"

    def r9():
        value, refs = setup("The record must provide exactly one direct link to a Lot and exactly one title.",
                            term("direct link", "PROPERTY", EX + "concernsLot", OBJECT),
                            term("Lot", "CLASS", EX + "Lot", CLASS), term("title", "PROPERTY", EX + "title", DATATYPE))
        a, t = refs[EX + "concernsLot"], refs[EX + "title"]
        both = [card(P(a), 1, 1), card(P(t), 1, 1)]
        return refused(value, AND(*both, vt(P(t), node_kind="IRI"))) \
            and not refused(value, AND(*both, vt(P(a), node_kind="IRI")))
    check("R9 (review C1) the words of a linked mention state the type of ITS property only: 'direct link' types the "
          "link, never the title", r9)

    def r10():
        value, refs = setup("The record must provide exactly one title rather than a direct link.",
                            term("title", "PROPERTY", EX + "title", DATATYPE),
                            term("direct link", "PROPERTY", EX + "concernsLot", OBJECT))
        t = refs[EX + "title"]
        return refused(value, AND(card(P(t), 1, 1), vt(P(t), node_kind="IRI")))
    check("R10 (review C1) 'a title rather than a direct link': no IRI for the title", r10)

    def r11():
        def case(text):
            value, refs = setup(text, term("decimal number" if "decimal" in text else "floating-point number",
                                           "PROPERTY", EX + "value", DATATYPE))
            return value, refs[EX + "value"]
        value, a = case("The record may provide at most one value as a decimal number.")
        fvalue, f = case("The record may provide at most one value as a floating-point number.")
        return refused(value, AND(card(P(a), high=1), vt(P(a), datatype="INTEGER"))) \
            and refused(fvalue, AND(card(P(f), high=1), vt(P(f), datatype="INTEGER"))) \
            and not refused(value, AND(card(P(a), high=1), vt(P(a), datatype="DECIMAL")))
    check("R11 (review C2) 'a decimal number' / 'a floating-point number' name no INTEGER; 'decimal' names DECIMAL", r11)

    def r12():
        value, refs = setup("The record must provide exactly one literal value, formatted as a string or a boolean.",
                            term("value", "PROPERTY", EX + "value", DATATYPE))
        a = refs[EX + "value"]
        first = AND(card(P(a), 1, 1), vt(P(a), datatype="STRING"), every(P(a), vt([], node_kind="LITERAL")))
        boolean = AND(card(P(a), 1, 1), vt(P(a), datatype="STRING"),
                      every(P(a), AND(vt([], node_kind="LITERAL"), vt([], datatype="BOOLEAN"))))
        root_iri = AND(card(P(a), 1, 1), vt(P(a), datatype="STRING"), every(P(a), vt([], node_kind="LITERAL")),
                       vt(P(a), node_kind="IRI"))
        return not admissible(value, first, boolean) and not admissible(value, first, root_iri)
    check("R12 (review C3) the values' scope keeps what the enclosing scope requires of them (STRING on the path vs an "
          "added BOOLEAN per value), and a root addition meets the values' tests (IRI vs LITERAL per value)", r12)

    def r13():
        value, refs = setup("The record may include IRIs or literal values, and each value must be a string.",
                            term("value", "PROPERTY", EX + "value", DATATYPE))
        a = refs[EX + "value"]
        C, D, S = (vt([], node_kind="IRI_OR_LITERAL"), vt([], node_kind="LITERAL"), vt([], datatype="STRING"))
        first = AND(every(P(a), D), every(P(a), C))  # a greedy match gives E(D) the first candidate it fits
        one = AND(every(P(a), AND(C, D)), every(P(a), AND(D, S)))
        other = AND(every(P(a), AND(D, S)), every(P(a), AND(C, D)))
        return admissible(value, first, one) and admissible(value, first, other)
    check("R13 (review C4) adoption does not depend on the order of conjuncts (backtracking assignment)", r13)

    def r13b():
        # R13's same-path universal type groups are now compared as tests on their path (C-A)
        # and refinable (C-B), so R13 no longer needs a real assignment and no longer distinguishes a greedy matcher.
        # Here it does: the first old consequence (q IRI) fits both new consequences, the second (p IRI) only the first.
        value, refs = setup("When a trigger is given, the record must link a part and a whole, as IRIs.",
                            term("trigger", "PROPERTY", EX + "trigger", OBJECT),
                            term("part", "PROPERTY", EX + "part", OBJECT), term("whole", "PROPERTY", EX + "whole", OBJECT))
        t, p, q = (P(refs[EX + name]) for name in ("trigger", "part", "whole"))
        first = AND(if_then(card(t, 1), AND(card(p, 1), card(q, 1), vt(q, node_kind="IRI"))),
                    if_then(card(t, 1), AND(card(p, 1), card(q, 1), vt(p, node_kind="IRI"))))
        both = if_then(card(t, 1), AND(card(p, 1), card(q, 1), vt(p, node_kind="IRI"), vt(q, node_kind="IRI")))
        just_q = if_then(card(t, 1), AND(card(p, 1), card(q, 1), vt(q, node_kind="IRI"),
                                         vt(q, node_kind="BLANK_NODE_OR_IRI")))
        return admissible(value, first, AND(both, just_q)) and admissible(value, first, AND(just_q, both))
    check("R13b a consequence assignment that needs backtracking, in both conjunct orders", r13b)

    def r14():
        value, refs = setup("The record may provide at most one integer-valued measurement.",
                            term("measurement", "PROPERTY", EX + "measure", DATATYPE))
        a = refs[EX + "measure"]
        r = reader(value)
        asked = [m["family"] for m in r.missing_obligations(r.meaning(r.expression(card(P(a), high=1), "e")))]
        return asked == ["NUMERIC_DATATYPE"] and not refused(value, AND(card(P(a), high=1), vt(P(a), datatype="INTEGER")))
    check("R14 (review C5) 'integer-valued' is asked AND its INTEGER repair accepted (coherent)", r14)

    # --- review, round 2 ------------------------------------------------------------------------------------
    def r15():
        value, refs = setup("The record may provide at most one integer-valued measurement and at most one value as a "
                            "decimal number.", term("integer-valued measurement", "PROPERTY", EX + "p", DATATYPE),
                            term("value as a decimal number", "PROPERTY", EX + "q", DATATYPE))
        p, q = refs[EX + "p"], refs[EX + "q"]
        both = [card(P(p), high=1), card(P(q), high=1)]
        # Free family words the generic cue does not read (a bare "string-based" states no STRING: C5/C6).
        free, frefs = setup("Each chemical entity may have at most one integer-valued count, and each measurement must "
                            "be integer-valued.", term("integer-valued count", "PROPERTY", EX + "count", DATATYPE),
                            term("measurement", "PROPERTY", EX + "m", DATATYPE))
        m = frefs[EX + "m"]
        return refused(value, AND(*both, vt(P(q), datatype="INTEGER"))) \
            and not refused(value, AND(*both, vt(P(q), datatype="DECIMAL"))) \
            and not refused(free, AND(card(P(m), high=1), vt(P(m), datatype="INTEGER")))
    check("R15 (review C2-1) words are read occurrence by occurrence: 'integer-valued' (p) gives no INTEGER to q, "
          "q's 'decimal number' gives DECIMAL; free words still count beside an anchored mention", r15)

    def r16():
        value, refs = setup("The record must provide exactly one direct link to a Lot and each Lot must provide "
                            "exactly one title.", term("direct link", "PROPERTY", EX + "concernsLot", OBJECT),
                            term("Lot", "CLASS", EX + "Lot", CLASS), term("title", "PROPERTY", EX + "title", DATATYPE))
        a, t = refs[EX + "concernsLot"], refs[EX + "title"]
        chain = [{"property": a, "inverse": False}, {"property": t, "inverse": False}]
        lvalue, la, _ = link_case()
        return refused(value, AND(card(P(a), 1, 1), card(chain, 1, 1), vt(chain, node_kind="IRI"))) \
            and refused(lvalue, AND(card(P(la), 1, 1), vt(P(la, inverse=True), node_kind="IRI")))
    check("R16 (review C2-2) the words type the link's VALUES: not the Lot's title (p/q), not the link's subjects "
          "(inverse p)", r16)

    def r17():
        value, refs = setup("The record must provide exactly one value as a literal or a direct link. If a value is "
                            "provided, each value must be literal.", term("value", "PROPERTY", EX + "value", OBJECT))
        a = refs[EX + "value"]
        first = AND(card(P(a), 1, 1), if_then(card(P(a), 1), every(P(a), vt([], node_kind="LITERAL"))))
        return not admissible(value, first, AND(card(P(a), 1, 1), if_then(card(P(a), 1), every(P(a), vt(
            [], node_kind="LITERAL"))), vt(P(a), node_kind="IRI")))
    check("R17 (review C2-3) compatibility reads IF_THEN -> EVERY_VALUE -> LITERAL: a root IRI is a contradiction", r17)

    def r18():
        import time
        value, a, lot = link_case()
        nine = AND(*[card(P(a), 1, 1)] * 9)
        started = time.monotonic()
        refused_class = not admissible(value, nine, AND(*[card(P(a), 1, 1)] * 9, vt(P(a), **{"class": lot})))
        big = AND(*[card(P(a), 1, 1)] * 400)
        accepted_big = admissible(value, big, AND(*[card(P(a), 1, 1)] * 400, vt(P(a), node_kind="IRI")))
        return refused_class and accepted_big and time.monotonic() - started < 5
    check("R18 (review C2-4) bounded: 9 identical conjuncts + a class, 400 conjuncts + IRI — no factorial search, no "
          "RecursionError", r18)

    def r19():
        value, refs = setup("The record must be an Item and may provide at most one measurement, which must be "
                            "integer-valued.", term("Item", "CLASS", EX + "Item", CLASS),
                            term("measurement", "PROPERTY", EX + "m", DATATYPE))
        item, m = refs[EX + "Item"], refs[EX + "m"]
        first = grounded(AND(vt([], **{"class": item}), card(P(m), high=1)))
        focus = grounded(AND(vt([], **{"class": item}), card(P(m), high=1), vt([], datatype="INTEGER")))
        value_typed = grounded(AND(vt([], **{"class": item}), card(P(m), high=1), vt(P(m), datatype="INTEGER")))
        return outcome(run(value, first, focus)[0]) != "ADOPTED" and outcome(run(value, first, value_typed)[0]) == "ADOPTED"
    check("R19 (review C3-1) family words type a property's values, never the focus: INTEGER on [] is not adopted, on "
          "the measurement it is", r19)


# --- N: what must not change --------------------------------------------------------------------------------------

def group_n():
    def n1():
        value, refs = setup("The record must provide exactly one Lot.", term("Lot", "PROPERTY", EX + "lot", OBJECT))
        a = refs[EX + "lot"]
        ex, model = run(value, grounded(AND(card(P(a), 1, 1), vt(P(a), node_kind="IRI"))))
        return status(ex) != "GROUNDED" and "node kind IRI" in json.dumps(model.calls[-1][-1]["content"])
    check("N1 unsupported IRI (no word states it): still refused as unstated, with the retry feedback", n1)

    def n2():
        value, refs = setup("Each record must specify exactly one title.",
                            term("title", "PROPERTY", EX + "title", DATATYPE))
        a = refs[EX + "title"]
        ex, _ = run(value, grounded(AND(card(P(a), 1, 1), vt(P(a), datatype="STRING"))))
        return status(ex) != "GROUNDED"
    check("N2 a property NAME is still no type ('exactly one title' over a linked 'title': STRING refused)", n2)

    def n3():
        value, a, lot = link_case()
        ex, model = run(value, grounded(AND(card(P(a), 1, 1), vt(P(a), node_kind="IRI"))))
        return len(model.calls) == 1 and completeness(ex) is None and tests_of(ex) == [("NODE_KIND", "IRI")]
    check("N3 an already represented IRI is not asked again (no duplicate, no extra call)", n3)

    def n4():
        value, a, lot = link_case()
        first = grounded(AND(card(P(a), 1, 1), vt(P(a), **{"class": lot})))
        drops = grounded(AND(card(P(a), 1, 1), vt(P(a), node_kind="IRI")))
        negated = grounded(AND(card(P(a), 1, 1), vt(P(a), **{"class": lot}),
                               {"kind": "LOGICAL", "operator": "NOT", "operands": [vt(P(a), node_kind="IRI")]}))
        under_or = grounded(AND(card(P(a), 1, 1), {"kind": "LOGICAL", "operator": "OR", "operands": [
            vt(P(a), **{"class": lot}), vt(P(a), node_kind="IRI")]}))
        outcomes = [outcome(run(value, first, reply)[0]) for reply in (drops, negated, under_or)]
        return all(o in ("FOLLOWUP_NOT_ADOPTED", "FOLLOWUP_REJECTED") for o in outcomes)
    check("N4 a repair that drops the class, negates, or moves the class under OR is never adopted", n4)

    def n5():
        value, a, ol = line_case()
        first = if_then(card(P(a), 1), vt(P(a), **{"class": ol}))
        in_condition = if_then(AND(card(P(a), 1), vt(P(a), node_kind="IRI")), vt(P(a), **{"class": ol}))
        swapped = if_then(vt(P(a), **{"class": ol}), AND(card(P(a), 1), vt(P(a), node_kind="IRI")))
        return not admissible(value, first, in_condition) and not admissible(value, first, swapped)
    check("N5 an addition in an IF_THEN CONDITION, or a restructured IF_THEN, is not admissible", n5)

    def n6():
        value, s, gc = subtype_case()
        first = every(P(s), vt([], **{"class": gc}))
        value_path = every(P(s), AND(vt([], **{"class": gc}), vt(P(s), node_kind="IRI")))
        other_quantifier = every(P(s, inverse=True), AND(vt([], **{"class": gc}), vt([], node_kind="IRI")))
        return not admissible(value, first, value_path) and not admissible(value, first, other_quantifier)
    check("N6 inside EVERY_VALUE: a path the values' scope does not constrain, or another quantified path, is not "
          "admissible", n6)

    def n7():
        value, a, lot = link_case()
        first = grounded(card(P(a), 1, 1))
        with_class = grounded(AND(card(P(a), 1, 1), vt(P(a), node_kind="IRI"), vt(P(a), **{"class": lot})))
        ex, _ = run(value, first, with_class)
        # Contract reopened in
        # this test said "a CLASS addition stays inadmissible (unchanged, conservative)"; the /8 vs /9 A/B showed the
        # conservative rule refusing correct repairs (the stated value class beside the asked IRI, 4/8 under /9). A
        # class the constraint's own words name ("a direct link to a Lot") is now adopted with the IRI; an unstated
        # class, the focus, an empty path, a literal-typed path or a class alone stay refused
        # (tests/unit/understanding/test_grounder_type_context.py K2-K6).
        return outcome(ex) == "ADOPTED" and tests_of(ex) == [("CLASS", EX + "Lot"), ("NODE_KIND", "IRI")]
    check("N7 (reopened, C6) a STATED value class beside the asked IRI is adopted ('a direct link to a Lot': "
          "IRI + Lot)", n7)

    def n8():
        value, a, lot = link_case()
        first = grounded(AND(card(P(a), 1, 1), vt(P(a), **{"class": lot})))
        bad_ref = grounded(AND(card(P(a), 1, 1), vt(P(a), **{"class": lot}), vt(P("A99"), node_kind="IRI")))
        ex, _ = run(value, first, bad_ref)
        return outcome(ex) == "FOLLOWUP_REJECTED" and tests_of(ex) == [("CLASS", EX + "Lot")]
    check("N8 a repair with an unauthorized ontology ref (A99) is rejected by the reader: the first meaning stands", n8)

    def n9():
        value, a, lot = link_case()
        first = grounded(AND(card(P(a), 1, 1), vt(P(a), **{"class": lot})))
        ex, _ = run(value, first, "not json")
        record = completeness(ex)
        return record["outcome"] == "FOLLOWUP_REJECTED" and record["still_missing"] == ["IRI_NODE"] \
            and tests_of(ex) == [("CLASS", EX + "Lot")]
    check("N9 a malformed repair fails safe; the record says the IRI is still missing", n9)

    def n10():
        value, a, lot = link_case()
        first = grounded(AND(card(P(a), 1, 1), vt(P(a), **{"class": lot})))
        ex, model = run(value, first, first, first, first)
        return len(model.calls) == 2 and outcome(ex) == "FOLLOWUP_NOT_ADOPTED" \
            and completeness(ex)["still_missing"] == ["IRI_NODE"]
    check("N10 bounded: one follow-up whatever the answer; a kept meaning reports the IRI still missing", n10)

    def n11():
        value, refs = setup("The record must provide a direct link to a Lot and exactly one title.",
                            term("direct link", "PROPERTY", EX + "concernsLot", OBJECT),
                            term("Lot", "CLASS", EX + "Lot", CLASS), term("title", "PROPERTY", EX + "title", DATATYPE))
        a, t = refs[EX + "concernsLot"], refs[EX + "title"]
        ex, model = run(value, grounded(AND(card(P(a), 1), card(P(t), 1, 1))))
        return len(model.calls) == 1 and completeness(ex) is None
    check("N11 two constrained paths: nothing asked (which value the words type stays unread: uncertainty kept)", n11)

    def n12():
        value, refs = setup("The entity can have at most one categorization, formatted as an internal nested record.",
                            term("categorization", "PROPERTY", EX + "cat", OBJECT))
        a = refs[EX + "cat"]
        ex, _ = run(value, grounded(card(P(a), high=1)),
                    grounded(AND(card(P(a), high=1), vt(P(a), node_kind="BLANK_NODE"))))
        return outcome(ex) == "ADOPTED" and tests_of(ex) == [("NODE_KIND", "BLANK_NODE")]
    check("N12 unrelated family (BLANK_NODE at the root) still adopted", n12)

    def n13():
        value, a = name_case()
        lang = grounded(AND(card(P(a), high=1), vt(P(a), datatype="LANG_STRING")))
        either = grounded(AND(card(P(a), high=1), vt(P(a), node_kind="IRI_OR_LITERAL")))
        return all(status(run(value, reply)[0]) != "GROUNDED" for reply in (lang, either))
    check("N13 a family phrase authorizes its BASE representation only: 'string-based' states no LANG_STRING, no "
          "IRI_OR_LITERAL", n13)

    def n14():
        value, a, lot = link_case()
        r = reader(value)
        for kind in ("IRI_OR_LITERAL", "LITERAL"):
            try:
                r.meaning(r.expression(AND(card(P(a), 1, 1), vt(P(a), node_kind=kind)), "expression"))
                return False
            except G._Invalid as exc:
                if exc.type != "unstated_semantics":
                    return False
        return True
    check("N14 'direct link' (masked name) authorizes IRI only: IRI_OR_LITERAL / LITERAL still need their own words",
          n14)

    def n15():
        value, a, lot = link_case()
        ex, _ = run(value, {"status": "SEMANTIC_GAP", "gaps": [{
            "kind": "MISSING_TERM", "mention": "C1.M1", "phrase": "direct link", "role": "property", "nominated": [],
            "detail": "x"}]})
        return status(ex) == "SEMANTIC_GAP" and completeness(ex) is None
    check("N15 an abstention (SEMANTIC_GAP) is never repaired into a constraint", n15)


# --- I: the coherence invariant, IR validity, downstream ----------------------------------------------------------

BASE = {"STRING_DATATYPE": {"datatype": "STRING"}, "BOOLEAN_DATATYPE": {"datatype": "BOOLEAN"},
        "DATE_DATATYPE": {"datatype": "DATE"}, "NUMERIC_DATATYPE": {"datatype": "INTEGER"},
        "IRI_NODE": {"node_kind": "IRI"}, "BLANK_NODE": {"node_kind": "BLANK_NODE"}}
INVARIANT_FIXTURES = [  # (text, mention text, property types) — sp24 phrasings, masked and unmasked
    (LINK_TEXT, "direct link", OBJECT),
    ("You may provide at most one of the direct links to parent classes.", "links", OBJECT),
    ("Exactly one status must be provided as a specific identifier URL.", "status", OBJECT),
    ("Exactly one status must be provided as a specific identifier URL.", "identifier URL", OBJECT),
    (NAME_TEXT, "string-based name", DATATYPE),
    ("Each record must specify exactly one string-based identifier.", "identifier", DATATYPE),
    ("It may also specify at most one chemical role structured as an internal nested record.", "nested record", OBJECT),
    ("It may also specify at most one chemical role structured as an internal nested record.", "chemical role", OBJECT),
    ("The record must state exactly one boolean flag.", "boolean flag", DATATYPE),
    ("Exactly one issue date must be formatted as a date.", "issue date", DATATYPE),
    ("The record may provide at most one integer-valued measurement.", "measurement", DATATYPE),
    ("At most one count may be given, and the count must be an integer.", "count", DATATYPE),
]


def group_i():
    def invariant():
        broken = []
        for text, mention, types in INVARIANT_FIXTURES:
            value, refs = setup(text, term(mention, "PROPERTY", EX + "p", types))
            a = refs[EX + "p"]
            r = reader(value)
            first = r.meaning(r.expression(card(P(a), high=1), "expression"))
            for item in r.missing_obligations(first):
                expression = AND(card(P(a), high=1), vt(P(a), **BASE[item["family"]]))
                try:
                    r.meaning(r.expression(expression, "expression"))
                except G._Invalid as exc:
                    broken.append((text, mention, item["family"], exc.type))
        if broken and not QUIET[0]:
            print("     invariant broken:", broken)
        return not broken
    check("I1 coherence: whenever detection asks for a family, the reader accepts its base representation on that "
          "path (12 sp24 phrasings, masked and unmasked)", invariant)

    def adopted_meaning():
        value, a, lot = link_case()
        first = grounded(AND(card(P(a), 1, 1), vt(P(a), **{"class": lot})))
        repaired = grounded(AND(card(P(a), 1, 1), vt(P(a), **{"class": lot}), vt(P(a), node_kind="IRI")))
        return run(value, first, repaired)[0].outcome["semantic_constraint"]

    def i2():
        meaning = adopted_meaning()
        validate_semantic_constraint(meaning)
        first_parts = {json.dumps(G._canonical(n), sort_keys=True) for n in
                       (card({"steps": [{"property_iri": EX + "concernsLot", "inverse": False}]}, 1, 1),)}
        record = meaning["provenance"]["completeness"]
        return record == {"asked": ["IRI_NODE"], "outcome": "ADOPTED", "still_missing": []} \
            and first_parts <= set(G._leaves(meaning["expression"])) \
            and meaning["focus"]["entity_iri"] == EX + "Record"
    check("I2 the adopted IR is schema-valid, keeps every original component and the focus, and records its "
          "provenance (asked / ADOPTED / nothing missing)", i2)

    def i3():
        from pyshacl import validate
        from rdflib import RDF, BNode, Graph, URIRef
        meaning = adopted_meaning()
        plan = planner.plan_constraint(meaning, classify(meaning, G.default_constraint_registry()),
                                       G.default_constraint_registry(), {"implementation_preference": "AUTO"})
        shapes = core_generator.generate_core_artifact(plan, "http://example.org/shapes/", "R1")["graph"]

        def conforms(value):
            data = Graph()
            focus = URIRef("urn:s1:focus")
            data.add((focus, RDF.type, URIRef(EX + "Record")))
            data.add((focus, URIRef(EX + "concernsLot"), value))
            data.add((value, RDF.type, URIRef(EX + "Lot")))
            return validate(data, shacl_graph=shapes)[0]
        return plan["implementation"] == "CORE" and conforms(URIRef("urn:s1:lot")) and not conforms(BNode())
    check("I3 downstream: the repaired IR compiles to Core; an IRI Lot conforms, a blank-node Lot now violates", i3)


# --- mutations ----------------------------------------------------------------------------------------------------

def _root_only_admissible(first, second):
    """The development adoption rule, verbatim: root-AND conjuncts only, paths of every node of the first meaning."""
    before = set(G._leaves(first))
    if not before <= set(G._leaves(second)):
        return False
    paths = {json.dumps(G._canonical(n.get("path")), sort_keys=True) for n in G._nodes(first) if n.get("path")}
    for added in (c for c in G._conjuncts(second) if json.dumps(c, sort_keys=True) not in before):
        if added.get("kind") != "VALUE_TYPE" or added.get("value_kind") not in ("DATATYPE", "NODE_KIND") \
                or json.dumps(added.get("path"), sort_keys=True) not in paths:
            return False
    return True


def _greedy_assign(old, candidates, paths, scope):
    """The first (greedy, order-dependent) assignment — the shape review broke."""
    remaining = list(candidates)
    for part in old:
        at = next((i for i, c in enumerate(remaining) if c == part or G._strengthens(part, c, paths, scope)), None)
        if at is None:
            return False
        remaining.pop(at)
    return all(G._admissible_addition(added, paths, scope) for added in remaining)


def _flat_scope_tests(conjuncts):
    """Round-1 shape: a consequence's / condition's direct type tests only."""
    found = []
    for c in conjuncts:
        if G._type_test(c):
            found.append(c)
        elif c.get("kind") == "IF_THEN":
            found.extend(t for t in map(json.loads, G._leaves(c["consequence"])) if G._type_test(t))
        elif c.get("kind") == "EVERY_VALUE":
            found.extend(dict(t, path=c["path"]) for t in map(json.loads, G._leaves(c["condition"]))
                         if G._type_test(t) and not (t.get("path") or {}).get("steps"))
    return found


def mutations():
    """Built lazily: the APIs they patch do not exist in the earlier implementation."""
    return {
    "MU1 no family authorization in check_stated (pre-sprint reading)": (
        mock.patch.object(G._Reader, "family_stated", lambda self, node, *rest: None), ("R1", "R2", "R3", "I1")),
    "MU2 root-only adoption (pre-sprint _addition_admissible)": (
        mock.patch.object(G, "_addition_admissible", _root_only_admissible), ("R4", "R5", "R7", "R8")),
    "MU3 detection ignores OR (pre-sprint)": (
        mock.patch.object(G, "_represents", lambda expression, family: any(
            G._FAMILY_SATISFIED[family](n) for n in G._positive_nodes(expression))), ("R6",)),
    "MU4 no contradiction guard": (
        mock.patch.object(G, "_compatible_types", lambda a, b: True), ("R8",)),
    "MU5 a family phrase authorizes every representation that satisfies it": (
        mock.patch.object(G, "_FAMILY_BASE", {
            **G._FAMILY_BASE, "STRING_DATATYPE": lambda n, words: G._FAMILY_SATISFIED["STRING_DATATYPE"](n),
            "IRI_NODE": lambda n, words: G._FAMILY_SATISFIED["IRI_NODE"](n)}),
        ("N13", "N14")),
    "MU6 class additions admitted": (
        mock.patch.object(G, "_TYPE_TEST_KINDS", ("DATATYPE", "NODE_KIND", "CLASS")), ("R18",)),
    "MU7 scope-free paths (every node's path, any scope)": (
        mock.patch.object(G, "_scope_paths", lambda expression: {
            json.dumps(G._canonical(n.get("path")), sort_keys=True) for n in G._nodes(expression) if n.get("path")}),
        ("R7",)),
    "MU8 family words about any value (no anchoring to the mention's property)": (
        mock.patch.object(G._Reader, "family_words", lambda self, family, typed, single: [
            w for w in [self.value_type_stated(G._COMPLETENESS_FAMILIES[family][0])] if w]),
        ("R9", "R10", "R15", "R16")),
    "MU13 family words may type the focus (no typed-property guard)": (
        mock.patch.object(G, "_typed_property", lambda path: ((path or {}).get("steps") or [{}])[-1].get(
            "property_iri", "urn:focus")), ("R19",)),
    "MU12 compatibility reads only direct consequence tests (no recursion)": (
        mock.patch.object(G, "_scope_tests", _flat_scope_tests), ("R17",)),
    "MU9 the numeric choice read by the generic datatype cue": (
        mock.patch.object(G, "_TYPE_SELECTION", G._DATATYPE_CUES), ("R11",)),
    "MU10 the values' scope forgets the enclosing requirements": (
        mock.patch.object(G, "_into_values", lambda scope, path: []), ("R12",)),
    "MU11 greedy assignment": (
        mock.patch.object(G, "_assign", _greedy_assign), ("R13b",)),  # R13 is no longer a kill (see R13b)
    }


def main(argv):
    groups = {"R": group_r, "N": group_n, "I": group_i}
    for group in groups.values():
        group()
    if "--no-mutations" not in argv:
        for name, (patch, expected) in mutations().items():
            checks, failed = len(CHECKS), len(FAILED)
            QUIET[0] = True
            try:
                with patch:
                    for prefix in sorted({e[0] for e in expected}):
                        groups[prefix]()
            except AttributeError as exc:  # the API under mutation does not exist (development code)
                FAILED.append((f"{name}: not applicable", str(exc)))
            finally:
                QUIET[0] = False
            broken = {f.split(" ")[0] for f, _ in FAILED[failed:]}
            del CHECKS[checks:], FAILED[failed:]
            caught = sorted(set(expected) & broken)
            check(f"{name}: caught by {caught or 'nothing'}", set(expected) <= broken)
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    for name, where in FAILED:
        print(f"  FAILED: {name}" + (f" ({where})" if where else ""))
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
