"""Grounder operational failures — three narrow, evidence-based corrections.

    python tests/unit/understanding/test_grounder_operational_corrections.py

Recorded replies contained 73 terminal Grounder operational failures (``the recorded regression fixture``: invalid_schema 33,
unstated_semantics 17, invalid_literal 14, inadmissible_outcome 4, unauthorized_term 3, other 2). Classified from the
persisted replies, three causes were a reader defect rather than a wrong meaning:

  E  envelope: a SEMANTIC_GAP whose one gap is written at the top level ({"kind": "MISSING_TERM",...} with no status, or
     {"status": "MISSING_TERM",...}): read as {"status": "SEMANTIC_GAP", "gaps": [gap]}, then validated in full;
  V  EVERY_VALUE(p, STRING_FORM / VALUE_IN over the value itself) (or an AND of such tests with VALUE_TYPE): the IR lets
     only VALUE_TYPE test the node itself, so it was refused; it is the same meaning as the test over p (those tests are
     universal over a path's values and hold with none — ``semantic_validation.holds``), read as such;
  C  cues: "string-based identifier" stated no STRING (the cue's right boundary refused the hyphen), and a linked
     property mention whose head is a cue word hid its modifiers too ("boolean flag" stated no BOOLEAN).

Everything a validator rightly refuses still is: a gap phrase of another constraint, an unwritten literal, a focus-only
term in the condition, an EXISTENTIAL (REQUIRED_VALUE) under EVERY_VALUE, a property NAME standing for a type.
Model-free: the historical replies verbatim where they are short.
"""
from tests.support.paths import ROOT as TEST_ROOT

import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

import tests.unit.understanding.test_grounder_contract as c12  # noqa: E402
from tests.support.target_selection import term  # noqa: E402

import text2shacl.understanding.grounding.grounder as G  # noqa: E402

EX = c12.EX
DATATYPE = ["datatype_property"]
CHECKS, FAILED = [], []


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
    print(f"{'ok  ' if condition else 'FAIL'} {name}" + (f"\n     {where}" if where else ""))


class Seq:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def invoke(self, messages):
        self.calls.append(messages)
        reply = self.replies.pop(0)
        return reply if isinstance(reply, str) else json.dumps(reply)


def run(value, *replies):
    model = Seq(*replies)
    return G.ground_constraint(value, model=model), model


def status(execution):
    return execution.outcome["status"] if execution.outcome else f"error:{execution.error['type']}"


def ref(value, uri):
    return c12.refs(value)[uri]


# --- E: envelope ---------------------------------------------------------------------------------------------------

def group_e():
    text = "The record must include exactly one general explanatory text."
    value = c12.gi(text, term("explanatory text", "PROPERTY", None), focus=("CLASS", EX + "Thing"))
    gap = {"kind": "MISSING_TERM", "mention": "C1.M1", "phrase": "explanatory text", "role": "property",
           "nominated": [], "detail": "no authorized term for that property"}
    check("E1 epo-34 C3 shape: a top-level gap with no status is read as a SEMANTIC_GAP (one call, no retry)",
          lambda: (lambda ex, m: status(ex) == "SEMANTIC_GAP" and len(m.calls) == 1
                   and ex.outcome["gaps"][0]["kind"] == "MISSING_TERM")(*run(value, gap)))
    check("E2 epo-2 C1 shape: {\"status\": \"MISSING_TERM\", ...} is the same SEMANTIC_GAP",
          lambda: (lambda ex, m: status(ex) == "SEMANTIC_GAP" and len(m.calls) == 1)(
              *run(value, {"status": "MISSING_TERM", **gap})))
    check("E3 an enveloped gap is still validated in full: a phrase not written in the constraint is refused",
          lambda: status(run(value, {**gap, "mention": None, "phrase": "delivered quantity"},
                             {**gap, "mention": None, "phrase": "delivered quantity"})[0]) == "error:invalid_schema")
    check("E4 a status that is neither an outcome nor a gap kind is still refused",
          lambda: status(run(value, {"status": "DONE"}, {"status": "DONE"})[0]) == "error:invalid_schema")
    check("E5 a well-formed SEMANTIC_GAP reply is unchanged",
          lambda: status(run(value, {"status": "SEMANTIC_GAP", "gaps": [gap]})[0]) == "SEMANTIC_GAP")


# --- V: EVERY_VALUE over the value itself ----------------------------------------------------------------------------

def group_v():
    text = "Whenever a charge reason is provided, it must be formatted as a valid text string containing at least " \
           "one character."
    value = c12.gi(text, term("charge reason", "PROPERTY", EX + "reason", DATATYPE), focus=("CLASS", EX + "Item"))
    a = ref(value, EX + "reason")
    step = [{"property": a, "inverse": False, "fact_ids": []}]
    # invoice-70 C2, verbatim but for the ref.
    reply = {"status": "GROUNDED", "expression": {"kind": "IF_THEN", "condition": {
        "kind": "CARDINALITY", "path": step, "min_count": 1, "max_count": None}, "consequence": {
        "kind": "EVERY_VALUE", "path": step, "condition": {"kind": "STRING_FORM", "path": [], "min_length": 1,
                                                          "max_length": None, "pattern": None,
                                                          "pattern_source": None}}}}

    def v1():
        ex = run(value, reply)[0]
        consequence = c12.strip(ex.outcome["semantic_constraint"]["expression"])["consequence"]
        return status(ex) == "GROUNDED" and consequence["kind"] == "STRING_FORM" \
            and consequence["path"]["steps"][0]["property_iri"] == EX + "reason" and consequence["min_length"] == 1
    check("V1 invoice-70 C2: EVERY_VALUE(reason, STRING_FORM([], min_length 1)) is read as STRING_FORM(reason, ...)", v1)

    def v2():
        text2 = "This sublayer must be formatted as a text string starting with the letter 'c'."
        value2 = c12.gi(text2, term("sublayer", "PROPERTY", EX + "layer", DATATYPE), focus=("CLASS", EX + "Thing"))
        s2 = [{"property": ref(value2, EX + "layer"), "inverse": False}]
        ex = run(value2, {"status": "GROUNDED", "expression": {"kind": "EVERY_VALUE", "path": s2, "condition": {
            "kind": "LOGICAL", "operator": "AND", "operands": [
                {"kind": "VALUE_TYPE", "path": [], "datatype": "STRING"},
                {"kind": "STRING_FORM", "path": [], "pattern": "^c",
                 "pattern_source": {"derivation": "PREFIX", "phrase": "starting with the letter 'c'"}}]}}})[0]
        root = c12.strip(ex.outcome["semantic_constraint"]["expression"])
        return status(ex) == "GROUNDED" and root["kind"] == "LOGICAL" and \
            [o["kind"] for o in root["operands"]] == ["VALUE_TYPE", "STRING_FORM"] and \
            all(o["path"]["steps"][0]["property_iri"] == EX + "layer" for o in root["operands"])
    check("V2 chemrof-28 C2: EVERY_VALUE(p, AND(VALUE_TYPE([]) STRING, STRING_FORM([]) ^c)) -> AND over p", v2)

    def v3():
        # the lifted tests are still checked: an unwritten length is refused as before.
        bad = json.loads(json.dumps(reply))
        bad["expression"]["consequence"]["condition"]["max_length"] = 13
        return status(run(value, bad, bad)[0]) == "error:invalid_literal"
    check("V3 a lifted test is checked in full (an unwritten max_length 13 is still invalid_literal)", v3)

    def v4():
        # EVERY_VALUE over VALUE_TYPE([]) alone was accepted before and is read exactly as before (not lifted).
        text4 = "Each reason must be a string."
        value4 = c12.gi(text4, term("reason", "PROPERTY", EX + "reason", DATATYPE), focus=("CLASS", EX + "Item"))
        s4 = [{"property": ref(value4, EX + "reason"), "inverse": False}]
        ex = run(value4, {"status": "GROUNDED", "expression": {"kind": "EVERY_VALUE", "path": s4, "condition": {
            "kind": "VALUE_TYPE", "path": [], "datatype": "STRING"}}})[0]
        return status(ex) == "GROUNDED" and c12.strip(ex.outcome["semantic_constraint"]["expression"])["kind"] \
            == "EVERY_VALUE"
    check("V4 a previously valid EVERY_VALUE(p, VALUE_TYPE([])) is unchanged (no lift)", v4)
    check("V5 never lifted: a test with steps in the condition, a REQUIRED_VALUE (existential), an OR",
          lambda: G._lift_every_value({"path": [1], "condition": {"kind": "STRING_FORM", "path": [{"x": 1}]}}) is None
          and G._lift_every_value({"path": [1], "condition": {"kind": "REQUIRED_VALUE", "path": []}}) is None
          and G._lift_every_value({"path": [1], "condition": {"kind": "LOGICAL", "operator": "OR", "operands": [
              {"kind": "STRING_FORM", "path": []}, {"kind": "STRING_FORM", "path": []}]}}) is None
          and G._lift_every_value({"path": [1], "condition": {"kind": "LOGICAL", "operator": "AND", "operands": [
              {"kind": "STRING_FORM", "path": []}, {"kind": "CARDINALITY", "path": []}]}}) is None)


# --- C: cues -----------------------------------------------------------------------------------------------------------

def group_c():
    def card_string(text, mention_text, prop="id", datatype="STRING"):
        value = c12.gi(text, term(mention_text, "PROPERTY", EX + prop, DATATYPE), focus=("CLASS", EX + "Thing"))
        a = ref(value, EX + prop)
        expr = {"kind": "LOGICAL", "operator": "AND", "operands": [
            {"kind": "CARDINALITY", "path": [{"property": a}], "min_count": 1, "max_count": 1},
            {"kind": "VALUE_TYPE", "path": [{"property": a}], "datatype": datatype}]}
        return status(run(value, {"status": "GROUNDED", "expression": expr},
                          {"status": "GROUNDED", "expression": expr})[0])
    check("C1 chemrof-20/55/4/66/19 C2: 'exactly one string-based identifier' states STRING (was unstated_semantics)",
          lambda: card_string("Each record must specify exactly one string-based identifier.", "identifier")
          == "GROUNDED")
    check("C2 a property NAME is still no type: 'exactly one title' over a linked 'title' refuses STRING",
          lambda: card_string("Each record must specify exactly one title.", "title", "title") ==
          "error:unstated_semantics")
    check("C3 chemrof-58 C15: 'up to one boolean flag' (mention 'boolean flag') states BOOLEAN through its modifier",
          lambda: (lambda value: (lambda a: status(run(value, {"status": "GROUNDED", "expression": {
              "kind": "LOGICAL", "operator": "AND", "operands": [
                  {"kind": "CARDINALITY", "path": [{"property": a}], "max_count": 1},
                  {"kind": "VALUE_TYPE", "path": [{"property": a}], "datatype": "BOOLEAN"}]}})[0]))(
              ref(value, EX + "is_radical")))(
              c12.gi("The record may include up to one boolean flag indicating if it is a radical.",
                     term("boolean flag", "PROPERTY", EX + "is_radical", DATATYPE), focus=("CLASS", EX + "Thing")))
          == "GROUNDED")
    check("C4 'a flag' alone (the head names the property) still states no BOOLEAN",
          lambda: (lambda value: (lambda a: status(run(value, *[{"status": "GROUNDED", "expression": {
              "kind": "VALUE_TYPE", "path": [{"property": a}], "datatype": "BOOLEAN"}}] * 2)[0]))(
              ref(value, EX + "is_radical")))(
              c12.gi("The record may include up to one flag.",
                     term("flag", "PROPERTY", EX + "is_radical", DATATYPE), focus=("CLASS", EX + "Thing")))
          == "error:unstated_semantics")
    check("C5 the compound rule is narrow: 'string-based identifier/name/label/code/value' only; 'string-like', "
          "'x-string', 'substring' and a bare 'string-based' state no STRING",
          lambda: not any(G._DATATYPE_CUES["STRING"].search(t) for t in ("string-like", "x-string", "substring",
                                                                         "string-based"))
          and all(G._DATATYPE_CUES["STRING"].search(t) for t in ("string-based identifier", "string-valued name",
                                                                  "a string")))
    check("C6 (review P1) 'a date-based identifier' states no DATE; 'a string-based similarity score' no STRING",
          lambda: card_string("Each record must have exactly one date-based identifier.", "identifier",
                              datatype="DATE") == "error:unstated_semantics"
          and card_string("Each record must have exactly one string-based similarity score.", "similarity score",
                          "score") == "error:unstated_semantics")

    def c7():
        value = c12.gi("Each record must have a reference identifier.",
                       term("reference identifier", "PROPERTY", EX + "ref", DATATYPE), focus=("CLASS", EX + "Thing"))
        a = ref(value, EX + "ref")
        reply = {"status": "GROUNDED", "expression": {"kind": "VALUE_TYPE", "path": [{"property": a}],
                                                      "node_kind": "IRI"}}
        return status(run(value, reply, reply)[0]) == "error:unstated_semantics"
    check("C7 (review P2) a non-type modifier of a linked name ('reference' in 'reference identifier') states no IRI", c7)


def group_v2():
    text = "Whenever a charge reason is provided, it must be formatted as a valid text string containing at least " \
           "one character."
    value = c12.gi(text, term("charge reason", "PROPERTY", EX + "reason", DATATYPE), focus=("CLASS", EX + "Item"))
    step = [{"property": ref(value, EX + "reason"), "inverse": False}]
    forged = {"status": "GROUNDED", "expression": {"kind": "EVERY_VALUE", "path": step, "fact_ids": ["FAKE"],
                                                   "condition": {"kind": "STRING_FORM", "path": [], "min_length": 1}}}
    check("V6 (review P2) a lifted wrapper's fact ids are still checked: an unknown fact id is refused",
          lambda: status(run(value, forged, forged)[0]).startswith("error:"))
    check("V7 a wrapper with an unknown field is not lifted (read as written, refused)",
          lambda: G._lift_every_value({"kind": "EVERY_VALUE", "path": [1], "extra": 1,
                                       "condition": {"kind": "STRING_FORM", "path": []}}) is None)


def main(argv):
    for group in (group_e, group_v, group_c, group_v2):
        group()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    for name, where in FAILED:
        print(f"  FAILED: {name}" + (f" ({where})" if where else ""))
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
