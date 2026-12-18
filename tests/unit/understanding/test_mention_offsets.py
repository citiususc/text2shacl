"""exact mention offsets, recorded recovery and one format retry. Scripted models only."""
from __future__ import annotations

import copy
import inspect
import json
import os
import sys
from types import SimpleNamespace
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))

import text2shacl.understanding.linking.mention_extractor as E
from text2shacl.runtime.execution_budget import BudgetedModel, BudgetLedger, BudgetLimits, BudgetMeter
from text2shacl.inference.calls.lifecycle import validate_model_attempt_lifecycle
from text2shacl.understanding.linking.result import LinkingResultError, validate_constraint_linking_result

CHECKS, QUIET = [], False


def check(name, cond):
    try:
        passed = bool(cond() if callable(cond) else cond)
    except Exception:
        passed = False
    CHECKS.append(passed)
    if not QUIET:
        print(f"{'ok  ' if passed else 'FAIL'} {name}")


class Model:
    def __init__(self, *replies):
        self.replies, self.calls = replies, []

    def invoke(self, messages):
        self.calls.append(copy.deepcopy(messages))
        if len(self.calls) > 4:
            raise AssertionError("unbounded retry")
        content = self.replies[min(len(self.calls), len(self.replies)) - 1]
        return SimpleNamespace(content=content, response_metadata={"model_call_ref": f"call-{len(self.calls)}"})


def item(text="Book", start=6, end=10, kind="CLASS"):
    return dict(text=text, start=start, end=end, expected_kind=kind)


def reply(*items):
    return {"mentions": list(items)}


def run(scope, *items):
    model = Model(reply(*items))
    return E.extract_mentions(scope, constraint_id="C1", model=model)


def refused(scope, *items):
    try:
        run(scope, *items)
    except E.MentionExtractionOutputError:
        return True
    return False


def expected(original, start, end, reason):
    return {"original": original, "repaired": {"start": start, "end": end}, "reason": reason}


def offsets():
    scope = "Every Book must have an author."
    for text in (" Book", "Book ", "\tBook\n"):
        original = item(text)
        result = run(scope, original)
        check(f"W text stripped {text!r}", result.mentions[0]["text"] == "Book")
        check(f"W exact diagnostic {text!r}", result.repairs == (expected(
            {k: original[k] for k in ("text", "start", "end")}, 6, 10, "WHITESPACE"),))
    for start, end in ((5, 10), (6, 11), (5, 11)):
        check(f"W claimed whitespace {start,end}", lambda start=start, end=end:
              run(scope, item(start=start, end=end)).repairs[0]["reason"] == "WHITESPACE")
    # chemrof-20 C6: the exact phrase is at [63,88), claimed [63,89).
    chem = "x" * 62 + " Molecule Grouping Classes are required."
    check("W chemrof-20 C6 fixture verbatim span text", chem[63:89] == "Molecule Grouping Classes ")
    original = item("Molecule Grouping Classes", 63, 89)
    result = run(chem, original)
    check("W chemrof-20 C6 recovered [63,88)", result.mentions[0]["span"] == {"start": 63, "end": 88})
    check("W chemrof diagnostic exact", result.repairs == (expected(
        {"text": original["text"], "start": 63, "end": 89}, 63, 88, "WHITESPACE"),))
    for shift in (1, -2):
        check(f"R shifted {shift}", lambda shift=shift: run(scope, item(start=6+shift, end=10+shift)).repairs
              == (expected({"text": "Book", "start": 6+shift, "end": 10+shift}, 6, 10, "RELOCATED"),))
    repeated = "Book " + "x" * 20 + " Book " + "x" * 20
    check("R repeated ambiguous refused", refused(repeated, item(start=10, end=14)))
    check("R repeated single overlap chosen", lambda: run(repeated, item(start=27, end=31)).mentions[0]["span"]
          == {"start": 26, "end": 30})
    check("R repeated single touch chosen", lambda: run(repeated, item(start=30, end=34)).mentions[0]["span"]
          == {"start": 26, "end": 30})
    # A nearest-occurrence guess picked the wrong repeated phrase; a claim that touches no occurrence
    # is refused when the text repeats.
    check("R repeated, near but not touching, refused (no nearest-occurrence guess)",
          refused(repeated, item(start=24, end=25)))
    check("R 'Book or Book' with a claim overlapping both is refused", refused("Book or Book", item(start=3, end=10)))
    check("R UTF-16 offsets after emoji map to the FIRST 'Book' (exact under UTF-16), not the nearer second",
          lambda: run("\U0001F600" * 9 + "Book cites Book.", item(start=18, end=22)).mentions[0]["span"]
          == {"start": 9, "end": 13})
    check("R equidistant nearest refused", refused("AxxxxxA" + "x"*20, item("A", 3, 4)))
    for bad in ("Person", "book", "BooK", "Bookish"):
        check(f"S genuine absent/case error refused {bad}", refused(scope, item(bad)))
    # Existing valid subword spans remain legal; a shifted partial word never grows into a different text.
    check("S missing partial text refused", refused(scope, item("ooks")))
    check("S relocated word fragments refused", refused(scope, item("ook", 0, 3))
          and refused(scope, item("Boo", 0, 3)))
    check("S whitespace recovery cannot conceal a word fragment",
          refused("Every BookSeries exists.", item("Book", 5, 10)))
    check("S stripped text cannot conceal a word fragment", refused(scope, item(" ook ", 7, 10)))
    for broken in (item(start=-1), item(end=100), item(end=6), item(start=True), item(start=6.0),
                   item(kind="ENTITY"), item(text=" ")):
        check(f"S strict check retained {broken}", refused(scope, broken))
    check("S duplicates checked after repair", refused(scope, item(), item(start=7, end=11)))
    check("S overlap checked after repair", refused(scope, item(), item("Boo", 7, 10)))
    result = run("Every Book is a string.", item("string", 15, 21))
    check("S exclusion after repair", not result.mentions and result.excluded[0]["reason"] == "datatype"
          and result.repairs[0]["repaired"] == {"start": 16, "end": 22})
    valid = run(scope, item("author", 24, 30, "PROPERTY"), item())
    check("V valid mentions byte-identical", json.dumps(valid.mentions) == json.dumps((
        {"mention_id": "C1.M1", "text": "Book", "expected_kind": "CLASS", "text_scope": "constraint",
         "scope_ref": "C1", "span": {"start": 6, "end": 10}},
        {"mention_id": "C1.M2", "text": "author", "expected_kind": "PROPERTY", "text_scope": "constraint",
         "scope_ref": "C1", "span": {"start": 24, "end": 30}})))
    check("V no repair for valid output", valid.repairs == () and valid.excluded == ())
    repaired = run(scope, item("author", 25, 29, "PROPERTY"), item(start=7, end=11))
    check("V repaired ids follow span order", repaired.mentions == valid.mentions)


def unicode_offsets():
    scope = "😀 Café naïve Book " + "z" * 40
    for text in ("Café", "naïve", "Book"):
        start = scope.index(text)
        correct = run(scope, item(text, start, start+len(text)))
        check(f"U code points {text}", correct.repairs == () and correct.mentions[0]["text"] == text)
        for encoding, divisor in (("utf-8", 1), ("utf-16-le", 2)):
            a = len(scope[:start].encode(encoding)) // divisor
            b = len(scope[:start+len(text)].encode(encoding)) // divisor
            result = run(scope, item(text, a, b))
            check(f"U {encoding} relocates unique {text}", result.mentions == correct.mentions
                  and result.repairs[0]["reason"] == "RELOCATED")
    scope = "😀 Café " + "x"*30 + " Café " + "x"*30
    check("U alternate offsets still ambiguous refused", refused(scope, item("Café", 17, 21)))


def retries():
    scope = "Every Book must have an author."
    for bad in ("", "{", {"wrong": []}, reply(item("Person"))):
        meter = BudgetMeter(BudgetLedger(BudgetLimits()), execution_id="fix2")
        model = Model(bad)
        error = None
        with meter.constraint("C1"):
            try:
                E.extract_mentions(scope, constraint_id="C1", model=BudgetedModel(
                    model, meter, "ontology_linker", "ontology_mention_extractor"))
            except E.MentionExtractionOutputError as exc:
                error = exc
        log = meter.call_log()
        check(f"T {bad!r} exactly two calls then terminal", error is not None and len(model.calls) == 2)
        check(f"T {bad!r} lifecycle valid", validate_model_attempt_lifecycle(log) == [])
        check(f"T {bad!r} retry states", [r["retry_disposition"] for r in log] == ["RETRIED", "RETRY_LIMIT_REACHED"])
        check(f"T {bad!r} attempt provenance", [(r["call_kind"], r["attempt"], r["operation_attempt"]) for r in log]
              == [("INITIAL", 1, 1), ("FORMAT_RETRY", 2, 2)] and log[0]["operation_id"] == log[1]["operation_id"])
        check(f"T {bad!r} feedback", len(model.calls) >= 2 and model.calls[1][-2]["role"] == "assistant"
              and str(error) in model.calls[1][-1]["content"])
    model = Model("not JSON", reply(item()))
    meter = BudgetMeter(BudgetLedger(BudgetLimits()), execution_id="fix2-success")
    with meter.constraint("C1"):
        result = E.extract_mentions(scope, constraint_id="C1", model=BudgetedModel(
            model, meter, "ontology_linker", "ontology_mention_extractor"))
    check("T retry success keeps final call ref", len(model.calls) == 2 and result.model_call_ref == "call-2"
          and result.repairs == ())
    check("T initial system prompt and version unchanged", model.calls[0][0] == model.calls[1][0]
          == {"role": "system", "content": E.MENTION_EXTRACTOR_INSTRUCTIONS}
          and E.MENTION_EXTRACTOR_PROMPT_VERSION == "ontology-mention-extractor-prompt/3")
    check("T successful retry lifecycle valid", validate_model_attempt_lifecycle(meter.call_log()) == []
          and [r["retry_disposition"] for r in meter.call_log()] == ["RETRIED", "NOT_NEEDED"])
    model = Model(reply(item(start=7, end=11)))
    E.extract_mentions(scope, constraint_id="C1", model=model)
    check("T repair avoids retry", len(model.calls) == 1)


def records():
    import tests.unit.understanding.test_ontology_linking_runner as R
    from text2shacl.runtime.tracing.capture import capture_local
    text = "Every Book must have an author."
    result, _ = R.run(text, mention=Model(reply(item(start=7, end=11))))
    diagnostic = expected({"text": "Book", "start": 7, "end": 11}, 6, 10, "RELOCATED")
    check("O runner persists exact repair", result["extraction_repairs"] == [diagnostic])
    check("O record validator accepts diagnostics", validate_constraint_linking_result(result, scope_text=text) is result)
    capture = capture_local(SimpleNamespace(name="ontology_linker"),
                            {"constraints": [{"constraint_id": "C1", "text": text}], "request": None}, [result])
    check("O full trace output persists repair", capture["output"]["extraction_repairs"] == [diagnostic])
    clean, _ = R.run(text, mention=Model(reply(item())))
    check("O old result unchanged without diagnostics", "extraction_repairs" not in clean
          and {k: v for k, v in result.items() if k != "extraction_repairs"} == clean)
    for field, value in (("reason", "GUESS"), ("repaired", {"start": 7, "end": 11}),
                         ("original", {"text": "Book", "start": True, "end": 11})):
        broken = copy.deepcopy(result)
        broken["extraction_repairs"][0][field] = value
        try:
            validate_constraint_linking_result(broken, scope_text=text)
            rejected = False
        except LinkingResultError:
            rejected = True
        check(f"O bad diagnostic {field} rejected", rejected)


def mutations():
    global QUIET
    original_extract = E.extract_mentions
    original_parse = E._parse

    def discard_diagnostics(*args, **kwargs):
        kwargs["repairs"] = None
        return original_parse(*args, **kwargs)
    source = inspect.getsource(original_extract)
    namespace = dict(E.__dict__)
    # The bound is MENTION_EXTRACTION_ATTEMPTS (2); the mutant asks four times.
    exec(source.replace("attempts = MENTION_EXTRACTION_ATTEMPTS", "attempts = 4"), namespace)
    mutants = [
        ("disable recovery", "_repair_span", lambda *a: (_ for _ in ()).throw(E.MentionExtractionOutputError("span", "off")), offsets),
        ("accept ambiguous occurrence", "_repair_span", lambda scope, text, *a: (scope.index(text), scope.index(text)+len(text), "RELOCATED"), offsets),
        ("unbounded policy (four attempts)", "extract_mentions", namespace["extract_mentions"], retries),
        ("discard repair diagnostics", "_parse", discard_diagnostics, offsets),
    ]
    for name, unit, replacement, group in mutants:
        before = len(CHECKS)
        QUIET = True
        try:
            with mock.patch.object(E, unit, replacement):
                try:
                    group()
                except Exception:
                    CHECKS.append(False)
            caught = not all(CHECKS[before:])
        finally:
            del CHECKS[before:]
            QUIET = False
        check(f"M caught: {name}", caught)


def main():
    offsets()
    unicode_offsets()
    retries()
    records()
    mutations()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
