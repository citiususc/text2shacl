"""The Semantic Grounder contract, redesigned — one atomic constraint, faithful structured Semantic IR.

    python tests/unit/understanding/test_grounder_contract.py

Model-free and offline: scripted Grounder replies through the real reader (``ground_constraint`` over real
``ConstraintGroundingInput``s), the payload the prompt shows, and the deterministic propagation of the new outcomes.
Groups:

  A  logical roots: ``logical_operator`` None is unspecified (NOT / XOR / OR allowed when the local text states them);
     an explicit upstream operator stays binding.
  B  sibling isolation: the condition comes from the constraint's own local evidence (its text, its source span),
     never from another constraint's clause in ``source_requirement``.
  C  cardinality and vacuity: no existence presupposition, no min_count 0, an explicit NO_CONSTRAINT outcome that is
     not a failure and triggers no fallback.
  D  SUBJECTS_OF: the focus is the subject; the selector property is walked forward, never reversed.
  E  the kinds: NODE_KIND, FLOAT / DOUBLE / ANY_URI / LANG_STRING, EVERY_VALUE.
  F  CLOSED: declared properties from authorized evidence only (the requirement-level property inventory: identities,
     never conditions), rdf:type as structural vocabulary, closed false as no constraint.
  G  patterns: a derived pattern carries its local source phrase and derivation.
  H  DIRECT vs SEMANTIC_GAP: DIRECT names an unrepresentable feature the local text states; a missing term is a gap.
  I  target authority is not condition authority.
  P  prompt / reader / Semantic IR parity.
  M  mutations: each major regression is caught by the groups above.

Before the production change every check that needs the new contract fails (RED); an exception in a check
counts as a failure and prints where it was raised (the first responsible path).
"""
from tests.support.paths import ROOT as TEST_ROOT

import copy
import json
import os
import sys
import traceback
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from tests.support.target_selection import Model, configured, linking, pick, term  # noqa: E402

import text2shacl.understanding.grounding.grounding_input as input_module  # noqa: E402
import text2shacl.understanding.grounding.grounder as grounder  # noqa: E402
from text2shacl.workflows import state as state_module# noqa: E402
from text2shacl.semantic_ir import models as semantic_ir# noqa: E402
from text2shacl.understanding.grounding.grounding_input import authorized_terms, build_constraint_grounding_input  # noqa: E402
from text2shacl.understanding.target_selection.result import constraint_target_selection  # noqa: E402
from text2shacl.understanding.target_selection.selector import select_target  # noqa: E402

EX = "http://example.org/"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
CLASS, OBJECT, DATATYPE = ["class"], ["object_property"], ["datatype_property"]
CHECKS, FAILED = [], []
QUIET = [False]  # mutation runs: count, do not print


def check(name, condition):
    """``condition``: a value or a zero-argument callable; an exception is a failure, with where it was raised."""
    where = None
    if callable(condition):
        try:
            condition = condition()
        except Exception as exc:  # noqa: BLE001 — RED: an API the contract does not have yet
            frame = traceback.extract_tb(exc.__traceback__)[-1]
            where = f"{type(exc).__name__}: {exc} @ {os.path.relpath(frame.filename, REPO)}:{frame.lineno}"
            condition = False
    CHECKS.append(bool(condition))
    if not condition:
        FAILED.append((name, where))
    if not QUIET[0]:
        print(f"{'ok  ' if condition else 'FAIL'} {name}" + (f"\n     {where}" if where else ""))


# --- fixtures ----------------------------------------------------------------------------------------------------

class Script:
    """A scripted model: the same reply for every call (the retry gets it again); records the calls."""

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def invoke(self, messages):
        self.calls.append(copy.deepcopy(messages))
        return self.reply if isinstance(self.reply, str) else json.dumps(self.reply)


def gi(text, *terms, focus=None, operator=None, requirement=None, source_text=None, properties=None,
       configured_terms=()):
    """A grounding input for constraint C1. ``focus``: None (the first class mention's link, chosen by the selector),
    or (kind, uri) configured. ``properties``: the requirement-level property inventory, when given."""
    result = linking(text, *terms)
    if focus is None:
        selection = constraint_target_selection("C1", select_target(result, scope_text=text, model=Model(pick("T1"))))
        run_terms = []
    else:
        kind, uri = focus
        target = configured("target", uri)
        selection = constraint_target_selection("C1", select_target(
            result, scope_text=text, model=None, configured_terms=[target], configured_target_kind=kind))
        run_terms = [target]
    constraint = {"constraint_id": "C1", "source_requirement": requirement or text, "text": text,
                  "logical_operator": operator}
    if source_text is not None:
        constraint["source_text"] = source_text
    extra = {"requirement_properties": properties} if properties is not None else {}
    return build_constraint_grounding_input(constraint=constraint, linking_result=result, target_selection=selection,
                                            configured_terms=[*run_terms, *configured_terms], **extra)


def refs(grounding_input):
    """URI -> the A<n> ref the prompt shows (authorized_terms order, one ref per URI)."""
    return {uri: f"A{n}" for n, uri in enumerate(dict.fromkeys(t["uri"] for t in authorized_terms(grounding_input)),
                                                 start=1)}


def resolve(reply, grounding_input):
    """``@name`` -> the A<n> ref of EX+name."""
    table = refs(grounding_input)

    def walk(value):
        if isinstance(value, dict):
            return {k: walk(v) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(v) for v in value]
        if isinstance(value, str) and value.startswith("@"):
            return table[EX + value[1:]]
        return value
    return walk(reply)


def ground(grounding_input, reply, **kwargs):
    model = Script(resolve(reply, grounding_input))
    return grounder.ground_constraint(grounding_input, model=model, **kwargs), model


def status(execution):
    return execution.outcome["status"] if execution.outcome else f"error:{execution.error['type']}"


def strip(value):
    if isinstance(value, dict):
        return {k: strip(v) for k, v in value.items() if k not in ("mention_ids", "mention_id", "supporting_fact_ids")}
    if isinstance(value, list):
        return [strip(v) for v in value]
    return value


def ir(execution):
    meaning = (execution.outcome or {}).get("semantic_constraint")
    return strip(meaning["expression"]) if meaning else None


def accepted(execution, expected=None):
    if execution.outcome is None or execution.outcome["status"] != "GROUNDED":
        return False
    semantic_ir.validate_semantic_expression(execution.outcome["semantic_constraint"]["expression"])
    return expected is None or ir(execution) == expected


def refused(execution, *types):
    return execution.error is not None and (not types or execution.error["type"] in types)


def payload(model, call=0):
    return json.loads(model.calls[call][1]["content"][len("INPUT\n"):])


# The reply language (refs), and the IR it must become (URIs).
def path(*names):
    return [{"property": f"@{n.lstrip('^')}", "inverse": n.startswith("^")} for n in names]


def ipath(*names):
    return {"steps": [{"property_iri": EX + n.lstrip("^"), "inverse": n.startswith("^")} for n in names]}


def g(expression):
    return {"status": "GROUNDED", "expression": expression}


def CARD(p, low=None, high=None):
    node = {"kind": "CARDINALITY", "path": path(*p) if isinstance(p, tuple) else path(p)}
    node.update({k: v for k, v in (("min_count", low), ("max_count", high)) if v is not None})
    return node


def card(p, low=None, high=None):
    node = {"kind": "CARDINALITY", "path": ipath(*p) if isinstance(p, tuple) else ipath(p)}
    node.update({k: v for k, v in (("min_count", low), ("max_count", high)) if v is not None})
    return node


def DT(p, datatype):
    return {"kind": "VALUE_TYPE", "path": path(p) if p else [], "datatype": datatype}


def dt(p, datatype):
    return {"kind": "VALUE_TYPE", "path": ipath(p) if p else {"steps": []}, "value_kind": "DATATYPE",
            "datatype": datatype}


def NK(p, kind):
    return {"kind": "VALUE_TYPE", "path": path(p) if p else [], "node_kind": kind}


def nk(p, kind):
    return {"kind": "VALUE_TYPE", "path": ipath(p) if p else {"steps": []}, "value_kind": "NODE_KIND",
            "node_kind": kind}


def LOGICAL(operator, *operands):
    return {"kind": "LOGICAL", "operator": operator, "operands": list(operands)}


def logical(operator, *operands):
    return {"kind": "LOGICAL", "operator": operator, "operands": list(operands)}


# --- A: logical roots --------------------------------------------------------------------------------------------

def group_a():
    text = 'A Document must not have the status "draft".'
    value = gi(text, term("Document", "CLASS", EX + "Document", CLASS), term("status", "PROPERTY", EX + "status",
                                                                              DATATYPE))
    reply = g(LOGICAL("NOT", {"kind": "REQUIRED_VALUE", "path": path("status"),
                               "value": {"text": "draft", "datatype": "STRING"}}))
    check("A1 logical_operator None + an explicit negation: a NOT root is accepted (None is unspecified)",
          lambda: accepted(ground(value, reply)[0], logical("NOT", {
              "kind": "REQUIRED_VALUE", "path": ipath("status"), "value": {"lexical_form": "draft",
                                                                          "datatype": "STRING"}})))
    text = "A Person must have either a passport number or an identity number, but not both."
    value = gi(text, term("Person", "CLASS", EX + "Person", CLASS),
               term("passport number", "PROPERTY", EX + "passport", DATATYPE),
               term("identity number", "PROPERTY", EX + "identity", DATATYPE))
    check("A2 logical_operator None + an explicit exclusive alternative: a XOR root is accepted",
          lambda: accepted(ground(value, g(LOGICAL("XOR", CARD("passport", 1), CARD("identity", 1))))[0],
                           logical("XOR", card("passport", 1), card("identity", 1))))
    text = "A Person must have an email or a phone."
    value = gi(text, term("Person", "CLASS", EX + "Person", CLASS), term("email", "PROPERTY", EX + "email", DATATYPE),
               term("phone", "PROPERTY", EX + "phone", DATATYPE))
    check("A3 logical_operator None + an alternative: an OR root is accepted",
          lambda: accepted(ground(value, g(LOGICAL("OR", CARD("email", 1), CARD("phone", 1))))[0],
                           logical("OR", card("email", 1), card("phone", 1))))
    text = "A Person must have an email and a phone."
    both = gi(text, term("Person", "CLASS", EX + "Person", CLASS), term("email", "PROPERTY", EX + "email", DATATYPE),
              term("phone", "PROPERTY", EX + "phone", DATATYPE))
    check("A3b logical_operator None + an ordinary conjunction: an AND root is accepted",
          lambda: accepted(ground(both, g(LOGICAL("AND", CARD("email", 1), CARD("phone", 1))))[0]))
    explicit_if = gi("If a Person has an email, it must have a phone.", term("Person", "CLASS", EX + "Person", CLASS),
                     term("email", "PROPERTY", EX + "email", DATATYPE), term("phone", "PROPERTY", EX + "phone",
                                                                              DATATYPE), operator="IF_THEN")
    check("A4 an explicit upstream IF_THEN cannot be silently replaced with AND (invalid_logical_structure)",
          lambda: refused(ground(explicit_if, g(LOGICAL("AND", CARD("email", 1), CARD("phone", 1))))[0],
                          "invalid_logical_structure"))
    explicit_or = gi("A Person must have an email or a phone.", term("Person", "CLASS", EX + "Person", CLASS),
                     term("email", "PROPERTY", EX + "email", DATATYPE), term("phone", "PROPERTY", EX + "phone",
                                                                              DATATYPE), operator="OR")
    check("A5 an explicit upstream OR cannot be silently replaced with AND (invalid_logical_structure)",
          lambda: refused(ground(explicit_or, g(LOGICAL("AND", CARD("email", 1), CARD("phone", 1))))[0],
                          "invalid_logical_structure"))
    check("A5b an explicit upstream IF_THEN still accepts its IF_THEN root",
          lambda: accepted(ground(explicit_if, g({"kind": "IF_THEN", "condition": CARD("email", 1),
                                                   "consequence": CARD("phone", 1)}))[0]))
    plain = gi("A Person must have an email.", term("Person", "CLASS", EX + "Person", CLASS),
               term("email", "PROPERTY", EX + "email", DATATYPE))
    check("A6 an ordinary leaf with logical_operator None stays valid",
          lambda: accepted(ground(plain, g(CARD("email", 1)))[0], card("email", 1)))
    check("A7 None + a NOT the local text does not state (no negation) -> refused (unstated_semantics)",
          lambda: refused(ground(plain, g(LOGICAL("NOT", CARD("email", None, 0))))[0], "unstated_semantics"))
    check("A8 None + a XOR the local text does not state (a plain conjunction) -> refused (unstated_semantics)",
          lambda: refused(ground(both, g(LOGICAL("XOR", CARD("email", 1), CARD("phone", 1))))[0],
                          "unstated_semantics"))
    check("A9 None + an IF_THEN the local text does not state (no condition word) -> refused (unstated_semantics)",
          lambda: refused(ground(plain, g({"kind": "IF_THEN", "condition": CARD("email", 1),
                                           "consequence": CARD("email", 1)}))[0], "unstated_semantics"))
    every_or = gi("Each title must be either a string or a language-tagged string.",
                  term("title", "PROPERTY", EX + "title", DATATYPE), focus=("CLASS", EX + "Book"), operator="OR")
    check("A10 an explicit upstream OR is preserved at the value level: EVERY_VALUE(path, OR(...)) is accepted",
          lambda: accepted(ground(every_or, g({"kind": "EVERY_VALUE", "path": path("title"), "condition": LOGICAL(
              "OR", DT(None, "STRING"), DT(None, "LANG_STRING"))}))[0]))


# --- B: sibling isolation ------------------------------------------------------------------------------------------

SIBLINGS = ("A Molecule may contain at most one elemental charge. The elemental charge must be an integer greater "
            "than 3. Its symbol must match the pattern ^[A-Z][a-z]?$.")


def group_b():
    c1 = "A Molecule may contain at most one elemental charge."
    terms = (term("Molecule", "CLASS", EX + "Molecule", CLASS),
             term("elemental charge", "PROPERTY", EX + "charge", DATATYPE))
    value = gi(c1, *terms, requirement=SIBLINGS)
    check("B1 a datatype stated only by a sibling clause (INTEGER) cannot leak into C1 (unstated_semantics)",
          lambda: refused(ground(value, g(LOGICAL("AND", CARD("charge", None, 1), DT("charge", "INTEGER"))))[0],
                          "unstated_semantics"))
    check("B1b without the sibling's datatype, C1's own meaning is accepted: maxCount 1 only",
          lambda: accepted(ground(value, g(CARD("charge", None, 1)))[0], card("charge", None, 1)))
    check("B2 a threshold written only in a sibling clause (> 3) cannot leak (invalid_literal)",
          lambda: refused(ground(value, g(LOGICAL("AND", CARD("charge", None, 1), {
              "kind": "COMPARISON", "path": path("charge"), "operator": ">",
              "literal": {"text": "3", "datatype": "INTEGER"}})))[0], "invalid_literal"))
    c2 = "The elemental charge must be an integer."
    sibling = gi(c2, term("elemental charge", "PROPERTY", EX + "charge", DATATYPE), focus=("CLASS", EX + "Molecule"),
                 requirement=SIBLINGS)
    check("B3 a cardinality stated only by a sibling (at most one) cannot leak into C2 (unstated_semantics)",
          lambda: refused(ground(sibling, g(LOGICAL("AND", DT("charge", "INTEGER"), CARD("charge", None, 1))))[0],
                          "unstated_semantics"))
    check("B3b an existence the local text does not state cannot be added either (unstated_semantics)",
          lambda: refused(ground(sibling, g(LOGICAL("AND", DT("charge", "INTEGER"), CARD("charge", 1))))[0],
                          "unstated_semantics"))
    check("B3c C2's own meaning: the datatype alone",
          lambda: accepted(ground(sibling, g(DT("charge", "INTEGER")))[0], dt("charge", "INTEGER")))
    derived = {"kind": "STRING_FORM", "path": path("charge"), "pattern": "^[A-Z][a-z]?$",
               "pattern_source": {"derivation": "LITERAL", "phrase": "match the pattern ^[A-Z][a-z]?$"}}
    check("B4 a pattern (and its source phrase) written only in a sibling clause cannot justify a pattern",
          lambda: refused(ground(value, g(derived))[0], "invalid_literal", "unstated_semantics"))
    paraphrase = "The elemental charge must be valid."
    spanned = gi(paraphrase, term("elemental charge", "PROPERTY", EX + "charge", DATATYPE),
                 focus=("CLASS", EX + "Molecule"), requirement=SIBLINGS,
                 source_text="The elemental charge must be an integer greater than 3.")
    check("B5 the constraint's own source span is local evidence: its INTEGER is accepted",
          lambda: accepted(ground(spanned, g(DT("charge", "INTEGER")))[0], dt("charge", "INTEGER")))
    unspanned = gi(paraphrase, term("elemental charge", "PROPERTY", EX + "charge", DATATYPE),
                   focus=("CLASS", EX + "Molecule"), requirement=SIBLINGS)
    check("B5b without that span, the same INTEGER rests on the requirement only -> refused",
          lambda: refused(ground(unspanned, g(DT("charge", "INTEGER")))[0], "unstated_semantics"))
    check("B5c the source span is kept in the grounding input, and is a span of the requirement",
          lambda: spanned["constraint"]["source_text"] in SIBLINGS
          and input_module.local_semantic_evidence(spanned["constraint"])
          == [paraphrase, "The elemental charge must be an integer greater than 3."])
    check("B5d a source span that is not a substring of the requirement is refused by the input contract",
          lambda: _raises(lambda: gi(paraphrase, term("elemental charge", "PROPERTY", EX + "charge", DATATYPE),
                                     focus=("CLASS", EX + "Molecule"), requirement=SIBLINGS,
                                     source_text="not in the requirement"), input_module.GroundingInputError))
    model = ground(value, g(CARD("charge", None, 1)))[1]
    check("B6 the prompt presents source_requirement as context, never as semantic authority",
          lambda: "sibling" in grounder.SEMANTIC_GROUNDER_INSTRUCTIONS
          and "source_requirement" in payload(model)["constraint"])
    check("B7 chemrof-13/C1 (historical): its persisted final reply (min_count 0..1 + INTEGER from C2) is refused by "
          "the new reader", lambda: _historical_replay("chemrof-13/C1") in ("unstated_semantics",))


def _raises(function, error):
    try:
        function()
    except error:
        return True
    return False


# --- C: cardinality and vacuity --------------------------------------------------------------------------------------

def group_c():
    text = "A Book may have at most one identifier."
    value = gi(text, term("Book", "CLASS", EX + "Book", CLASS), term("identifier", "PROPERTY", EX + "identifier",
                                                                      DATATYPE))
    check("C1 'at most one' -> maxCount 1 only", lambda: accepted(ground(value, g(CARD("identifier", None, 1)))[0],
                                                                    card("identifier", None, 1)))
    check("C3 a redundant min_count 0 beside the upper bound is dropped: maxCount 1, no minCount 0",
          lambda: accepted(ground(value, g(CARD("identifier", 0, 1)))[0], card("identifier", None, 1)))
    rating = gi("The rating must be an integer.", term("rating", "PROPERTY", EX + "rating", DATATYPE),
                focus=("CLASS", EX + "Film"))
    check("C2 a datatype statement adds no existence: AND(minCount 1, INTEGER) refused (unstated_semantics)",
          lambda: refused(ground(rating, g(LOGICAL("AND", CARD("rating", 1), DT("rating", "INTEGER"))))[0],
                          "unstated_semantics"))
    check("C2b ... and the datatype alone is accepted", lambda: accepted(ground(rating, g(DT("rating", "INTEGER")))[0],
                                                                         dt("rating", "INTEGER")))
    report = gi("A Report must not include a software product.", term("Report", "CLASS", EX + "Report", CLASS),
                term("software product", "PROPERTY", EX + "software", OBJECT))
    check("C4 a prohibition spelled 0..0 canonicalizes to maxCount 0",
          lambda: accepted(ground(report, g(CARD("software", 0, 0)))[0], card("software", None, 0)))
    may = gi("A Book may have an author.", term("Book", "CLASS", EX + "Book", CLASS),
             term("author", "PROPERTY", EX + "author", OBJECT))
    permission = {"status": "NO_CONSTRAINT", "reason_code": "PERMISSION_ONLY", "phrase": "may have an author",
                  "detail": "only a permission"}
    check("C5 a pure permission -> the explicit NO_CONSTRAINT outcome (no meaning, its reason and local phrase)",
          lambda: (lambda e: e.outcome["status"] == "NO_CONSTRAINT" and e.outcome["semantic_constraint"] is None
                   and e.outcome["reason"]["reason_code"] == "PERMISSION_ONLY"
                   and e.outcome["reason"]["phrase"] == "may have an author")(ground(may, permission)[0]))
    check("C5b a lone vacuous min_count 0 is no artifact: it becomes NO_CONSTRAINT, never a minCount 0",
          lambda: status(ground(may, g(CARD("author", 0)))[0]) == "NO_CONSTRAINT")
    must = gi("A Book must have an author.", term("Book", "CLASS", EX + "Book", CLASS),
              term("author", "PROPERTY", EX + "author", OBJECT))
    check("C5c NO_CONSTRAINT for an obligation ('must have') -> refused (inadmissible_outcome)",
          lambda: refused(ground(must, {**permission, "phrase": "must have an author"})[0], "inadmissible_outcome"))
    check("C5d NO_CONSTRAINT for a bounded permission ('may have at most one') -> refused (inadmissible_outcome)",
          lambda: refused(ground(value, {**permission, "phrase": "may have at most one identifier"})[0],
                          "inadmissible_outcome"))
    check("C5e NO_CONSTRAINT's phrase must be local (a phrase the constraint does not write) -> refused",
          lambda: refused(ground(may, {**permission, "phrase": "may have a title"})[0], "inadmissible_outcome"))
    mixed = gi("A Book may have an author and must have a title.", term("Book", "CLASS", EX + "Book", CLASS),
               term("author", "PROPERTY", EX + "author", OBJECT), term("title", "PROPERTY", EX + "title", DATATYPE))
    check("C5g NO_CONSTRAINT beside an obligation in the same constraint ('may ... and must ...') -> refused",
          lambda: refused(ground(mixed, permission)[0], "inadmissible_outcome"))
    check("C5f a min_count 0 alone as an IF_THEN trigger is refused (a trigger that always holds states nothing)",
          lambda: refused(ground(gi("If a Book has an author, it must have a title.",
                                    term("Book", "CLASS", EX + "Book", CLASS),
                                    term("author", "PROPERTY", EX + "author", OBJECT),
                                    term("title", "PROPERTY", EX + "title", DATATYPE), operator="IF_THEN"),
                                 g({"kind": "IF_THEN", "condition": CARD("author", 0),
                                    "consequence": CARD("title", 1)}))[0], "invalid_logical_structure"))
    check("C6 NO_CONSTRAINT propagates as a non-error: no fallback, no failure (state level)", _c6_state)
    check("C6b NO_CONSTRAINT in a full scripted run: the other constraint READY, no HITL draft, completion COMPLETE",
          _c6_run)
    check("C7 the vacuous chemrof-73/C12 reply (min_count 0 alone) becomes NO_CONSTRAINT under the new reader",
          lambda: _historical_replay("chemrof-73/C12") == "NO_CONSTRAINT")


def _c6_state():
    from text2shacl.workflows.full import workflow as system_module
    from text2shacl.composition.integrator import integrate
    from text2shacl.composition.review_records import compose, contributions
    from text2shacl.understanding.grounding.semantic_completion import completion_audit
    constraint = {"constraint_id": "C1", "source_requirement": "A Book may have an author.",
                  "text": "A Book may have an author.", "logical_operator": None}
    grounding = {"constraint_id": "C1", "status": "NO_CONSTRAINT", "semantic_constraint": None,
                 "registry_classification": None, "retrieval_request": None,
                 "reason": {"reason_code": "PERMISSION_ONLY", "phrase": "may have an author", "detail": None}}
    state = {"constraints": [constraint], "semantic_groundings": [grounding], "constraint_validations": []}
    entry = integrate(state)["report"]["entries"][0]
    items = contributions(state)
    compose(items)
    coverage = completion_audit({**state, "contributions": items})
    return (system_module._undrafted(state) == [] and entry["status"] == "NO_CONSTRAINT"
            and items[0]["status"] == "NO_CONSTRAINT" and coverage[0]["status"] == "NO_CONSTRAINT")


def _c6_run():
    import tests.support.workflow as system_tests
    kit = {"text": "Every Book may have pages.",
           "links": (("Book", "CLASS", system_tests.BOOK, CLASS), ("pages", "PROPERTY", system_tests.PAGES, DATATYPE)),
           "ground": lambda cid: (lambda m: {"status": "NO_CONSTRAINT", "reason_code": "PERMISSION_ONLY",
                                             "phrase": "may have pages", "detail": "a permission"})}
    run = system_tests.Run(system_tests.CORE, kit)
    result = run.go()
    entries = {e["constraint_id"]: e for e in run.details["integration_report"]["entries"]}
    return (result.status == "READY" and result.valid and not run.state.get("hitl_drafts")
            and entries["C2"]["status"] == "NO_CONSTRAINT" and entries["C1"]["status"] == "INCLUDED"
            and run.details["completion"]["outcome"] == "COMPLETE"
            and run.details["completion"]["coverage"]["C2"]["status"] == "NO_CONSTRAINT"
            and not run.unused())


# --- D: SUBJECTS_OF ------------------------------------------------------------------------------------------------

def group_d():
    rated = gi("The rating must be an integer.", term("rating", "PROPERTY", EX + "rating", DATATYPE),
               focus=("SUBJECTS_OF", EX + "rating"))
    check("D1 target SUBJECTS_OF(rating), condition on its rating -> path ex:rating forward",
          lambda: accepted(ground(rated, g(DT("rating", "INTEGER")))[0], dt("rating", "INTEGER")))
    check("D3 the reversed selector property (^rating) on a SUBJECTS_OF(rating) focus -> refused (invalid_path)",
          lambda: refused(ground(rated, g(DT("^rating", "INTEGER")))[0], "invalid_path"))
    typed = gi("The label must be a string.", term("label", "PROPERTY", EX + "label", DATATYPE),
               focus=("SUBJECTS_OF", EX + "type"))
    check("D2 target SUBJECTS_OF(type), condition on label -> path ex:label",
          lambda: accepted(ground(typed, g(DT("label", "STRING")))[0], dt("label", "STRING")))
    check("D2b the selector property (configured, no mention) does not leak into the condition: path ex:type refused",
          lambda: refused(ground(typed, g(DT("type", "STRING")))[0], "unauthorized_term"))
    reviewed = gi("Every rated item must be reviewed by at least one critic.",
                  term("reviewed by", "PROPERTY", EX + "reviews", OBJECT), focus=("SUBJECTS_OF", EX + "rating"))
    check("D4 an explicit inverse relation stays possible on a SUBJECTS_OF focus (^reviews)",
          lambda: accepted(ground(reviewed, g(CARD("^reviews", 1)))[0], card("^reviews", 1)))
    check("D5 historical chemrof-58/C7 (^inchi_string on SUBJECTS_OF inchi_string) is refused by the new reader",
          lambda: _historical_replay("chemrof-58/C7") == "invalid_path")
    check("D5b historical chemrof-73/C11 (^p/p on SUBJECTS_OF p) is refused by the new reader",
          lambda: _historical_replay("chemrof-73/C11") == "invalid_path")
    check("D6 the prompt states the SUBJECTS_OF rule (the focus is the subject; the selector property is walked "
          "forward)", lambda: "SUBJECTS_OF" in grounder.SEMANTIC_GROUNDER_INSTRUCTIONS
          and "forward" in grounder.SEMANTIC_GROUNDER_INSTRUCTIONS)


# --- E: the kinds -------------------------------------------------------------------------------------------

def group_e():
    def one(text, name, reply, expected):
        value = gi(text, term(name, "PROPERTY", EX + name, DATATYPE), focus=("CLASS", EX + "Thing"))
        return accepted(ground(value, g(reply))[0], expected)

    check("E1 NODE_KIND IRI ('must be an IRI')",
          lambda: one("The publisher must be an IRI.", "publisher", NK("publisher", "IRI"), nk("publisher", "IRI")))
    check("E2 NODE_KIND LITERAL ('must be a literal')",
          lambda: one("The notation must be a literal.", "notation", NK("notation", "LITERAL"),
                      nk("notation", "LITERAL")))
    check("E3 ANY_URI datatype ('an xsd:anyURI literal')",
          lambda: one("The homepage must be an xsd:anyURI literal.", "homepage", DT("homepage", "ANY_URI"),
                      dt("homepage", "ANY_URI")))
    check("E3b an IRI requirement is a node kind, never the anyURI datatype (unstated_semantics)",
          lambda: refused(ground(gi("The publisher must be an IRI.", term("publisher", "PROPERTY", EX + "publisher",
                                                                         DATATYPE), focus=("CLASS", EX + "Thing")),
                                 g(DT("publisher", "ANY_URI")))[0], "unstated_semantics"))
    check("E4 LANG_STRING ('a language-tagged string')",
          lambda: one("The title must be a language-tagged string.", "title", DT("title", "LANG_STRING"),
                      dt("title", "LANG_STRING")))
    check("E5 FLOAT ('a float')", lambda: one("The mass must be a float.", "mass", DT("mass", "FLOAT"),
                                              dt("mass", "FLOAT")))
    check("E6 DOUBLE ('a double')", lambda: one("The mass must be a double.", "mass", DT("mass", "DOUBLE"),
                                                dt("mass", "DOUBLE")))
    expected = {"kind": "EVERY_VALUE", "path": ipath("title"),
                "condition": logical("OR", dt(None, "STRING"), dt(None, "LANG_STRING"))}
    check("E7 EVERY_VALUE with a nested OR: every value is a string or a language-tagged string (kept nested)",
          lambda: one("Each value of the title must be either a string or a language-tagged string.", "title",
                      {"kind": "EVERY_VALUE", "path": path("title"),
                       "condition": LOGICAL("OR", DT(None, "STRING"), DT(None, "LANG_STRING"))}, expected))
    check("E8 an unknown node kind or datatype is refused (no parser-only capability)",
          lambda: refused(ground(gi("The publisher must be an IRI.", term("publisher", "PROPERTY",
                                                                         EX + "publisher", DATATYPE),
                                    focus=("CLASS", EX + "Thing")), g(NK("publisher", "URL")))[0], "invalid_schema"))


# --- F: CLOSED ------------------------------------------------------------------------------------------------------

REQUIREMENT_F = "A Material must have a name. A Material may have a mass. The data model is strictly closed."


def inventory(*names, constraint_ids=None):
    from text2shacl.understanding.linking.result import requirement_ref
    # The closed constraint is C1 here; its siblings are C2, C3 (another constraint's links, never its own).
    return [{"property_iri": EX + name, "constraint_id": (constraint_ids or {}).get(name, f"C{n + 2}"),
             "link_id": f"L:C{n + 2}.M2#1", "mention_id": f"C{n + 2}.M2",
             "requirement_ref": requirement_ref(REQUIREMENT_F)} for n, name in enumerate(names)]


def closed_input(text="The data model is strictly closed.", properties=None):
    value = gi(text, focus=("CLASS", EX + "Material"), requirement=REQUIREMENT_F,
               properties=inventory("name", "mass") if properties is None else properties)
    value["constraint"]["constraint_id"] = value["constraint_id"] = "C1"
    return value


def group_f():
    value = closed_input
    reply = g({"kind": "CLOSED", "declared_properties": ["R1", "R2"], "ignored_properties": []})
    check("F1 a closed shape over the requirement's authorized properties (inventory refs R1, R2)",
          lambda: accepted(ground(value(), reply)[0], {"kind": "CLOSED", "declared_properties": [EX + "name",
                                                                                              EX + "mass"],
                                                       "ignored_properties": []}))
    def typed():
        return closed_input("The data model is strictly closed, other than the system type.")
    check("F2 rdf:type ignored as structural vocabulary (S1), without a link for the text 'rdf:type'",
          lambda: accepted(ground(typed(), g({"kind": "CLOSED", "declared_properties": ["R1", "R2"],
                                            "ignored_properties": ["S1"]}))[0],
                           {"kind": "CLOSED", "declared_properties": [EX + "name", EX + "mass"],
                            "ignored_properties": [RDF_TYPE]}))
    check("F3 a declared property that is no authorized term (a written IRI) -> refused",
          lambda: refused(ground(value(), g({"kind": "CLOSED", "declared_properties": [EX + "other"],
                                           "ignored_properties": []}))[0], "unauthorized_term"))
    check("F3b an unknown inventory ref -> refused (invalid_reference)",
          lambda: refused(ground(value(), g({"kind": "CLOSED", "declared_properties": ["R9"],
                                           "ignored_properties": []}))[0], "invalid_reference"))
    foreign = inventory("name")
    foreign[0]["requirement_ref"] = "R:0000000000000000"
    check("F4 an inventory entry of another requirement is refused by the input contract",
          lambda: _raises(lambda: closed_input(properties=foreign), input_module.GroundingInputError))
    check("F4b the inventory builder keeps the same requirement's same-focus siblings only", _f4_builder)
    open_shape = gi("The data model is open: other properties are allowed.", focus=("CLASS", EX + "Material"))
    check("F5 'closed false' / an open model -> NO_CONSTRAINT (OPEN_SHAPE), never a CLOSED constraint",
          lambda: status(ground(open_shape, {"status": "NO_CONSTRAINT", "reason_code": "OPEN_SHAPE",
                                             "phrase": "The data model is open", "detail": None})[0])
          == "NO_CONSTRAINT")
    check("F6 the inventory holds identities only: its entries and their payload view carry no datatype, count, "
          "value or comparison", _f6)
    check("F6b an inventory property cannot stand in a condition (only in CLOSED): VALUE_TYPE over R1 refused",
          lambda: refused(ground(value(), g({"kind": "VALUE_TYPE", "path": [{"property": "R1"}],
                                           "datatype": "STRING"}))[0], "invalid_reference"))
    check("F7 CLOSED IRIs are traversed: meaning_iris, provenance and unauthorized_terms", _f7)
    check("F8 CLOSED where the local text states no closure -> refused (unstated_semantics)",
          lambda: refused(ground(gi("A Material must have a name.", term("name", "PROPERTY", EX + "name", DATATYPE),
                                    focus=("CLASS", EX + "Material")),
                                 g({"kind": "CLOSED", "declared_properties": ["@name"],
                                    "ignored_properties": []}))[0], "unstated_semantics"))


def _f4_builder():
    texts = ["A Material must have a name.", "A Material may have a mass.", "The data model is strictly closed."]
    constraints = [{"constraint_id": f"C{n}", "source_requirement": REQUIREMENT_F, "text": t, "logical_operator": None}
                   for n, t in enumerate(texts, 1)]
    linkings = [linking(texts[0], term("Material", "CLASS", EX + "Material", CLASS),
                        term("name", "PROPERTY", EX + "name", DATATYPE), cid="C1"),
                linking(texts[1], term("Material", "CLASS", EX + "Material", CLASS),
                        term("mass", "PROPERTY", EX + "mass", DATATYPE), cid="C2"),
                linking(texts[2], cid="C3")]
    selections = [constraint_target_selection(f"C{n}", select_target(r, scope_text=t, model=Model(pick("T1"))))
                  for n, (r, t) in enumerate(zip(linkings[:2], texts[:2]), 1)]
    other = {"constraint_id": "C4", "source_requirement": "Another requirement.", "text": "Another requirement.",
             "logical_operator": None}
    found = input_module.requirement_property_evidence(
        "C3", constraints=[*constraints, other], linking_results=linkings,
        target_selections=selections, target={"kind": "CLASS", "uri": EX + "Material"})
    elsewhere = input_module.requirement_property_evidence(
        "C3", constraints=constraints, linking_results=linkings, target_selections=selections,
        target={"kind": "CLASS", "uri": EX + "Book"})
    return [e["property_iri"] for e in found] == [EX + "name", EX + "mass"] and elsewhere == [] \
        and all(set(e) == {"property_iri", "constraint_id", "link_id", "mention_id", "requirement_ref"} for e in found)


def _f6():
    entries = closed_input()["requirement_properties"]
    model = ground(closed_input(), g({"kind": "CLOSED", "declared_properties": ["R1", "R2"],
                                      "ignored_properties": []}))[1]
    shown = payload(model)["requirement_properties"]
    forbidden = {"datatype", "min_count", "max_count", "value", "values", "operator", "literal", "pattern", "class"}
    return all(not forbidden & set(e) for e in entries) and all(not forbidden & set(e) for e in shown) \
        and {e["ref"] for e in shown} == {"R1", "R2"}


def _f7():
    execution = ground(closed_input("The data model is strictly closed, other than the system type."),
                       g({"kind": "CLOSED", "declared_properties": ["R1", "R2"], "ignored_properties": ["S1"]}))[0]
    meaning = execution.outcome["semantic_constraint"]
    iris = grounder.meaning_iris(meaning)
    value = closed_input("The data model is strictly closed, other than the system type.")
    tampered = copy.deepcopy(meaning)
    tampered["expression"]["declared_properties"].append(EX + "foreign")
    return ({EX + "name", EX + "mass", RDF_TYPE} <= set(iris["closed"])
            and {EX + "name", EX + "mass", RDF_TYPE} <= set(meaning["provenance"]["entity_iris"])
            and grounder.unauthorized_terms(meaning, value) == []
            and grounder.unauthorized_terms(tampered, value) == [EX + "foreign"])


# --- G: patterns ----------------------------------------------------------------------------------------------------

def group_g():
    literal = gi("The code must match the pattern ^[A-Z]{2}$.", term("code", "PROPERTY", EX + "code", DATATYPE),
                 focus=("CLASS", EX + "Country"))
    check("G1 a regex written in the constraint still works",
          lambda: accepted(ground(literal, g({"kind": "STRING_FORM", "path": path("code"), "pattern": "^[A-Z]{2}$"}))[0],
                           {"kind": "STRING_FORM", "path": ipath("code"), "pattern": "^[A-Z]{2}$"}))
    described = gi("The code must consist of two uppercase letters.", term("code", "PROPERTY", EX + "code", DATATYPE),
                   focus=("CLASS", EX + "Country"))
    derived = {"kind": "STRING_FORM", "path": path("code"), "pattern": "^[A-Z]{2}$",
               "pattern_source": {"derivation": "CHARACTER_SET", "phrase": "two uppercase letters"}}

    def provenance_kept():
        execution = ground(described, g(derived))[0]
        return accepted(execution, {"kind": "STRING_FORM", "path": ipath("code"), "pattern": "^[A-Z]{2}$"}) and \
            execution.outcome["semantic_constraint"]["provenance"]["patterns"] == [
                {"pattern": "^[A-Z]{2}$", "derivation": "CHARACTER_SET", "phrase": "two uppercase letters"}]
    check("G2 a derived pattern with its local source phrase and derivation: accepted, provenance recorded",
          provenance_kept)
    prefix = gi("The sublayer must begin with 'c'.", term("sublayer", "PROPERTY", EX + "sublayer", DATATYPE),
                focus=("CLASS", EX + "Inchi"))
    check("G2b a PREFIX derivation ('begin with c' -> ^c)",
          lambda: accepted(ground(prefix, g({"kind": "STRING_FORM", "path": path("sublayer"), "pattern": "^c",
                                             "pattern_source": {"derivation": "PREFIX",
                                                                "phrase": "begin with 'c'"}}))[0]))
    check("G2c a PREFIX derivation whose regex is not the phrase's prefix ('^d' for 'begin with c') -> refused",
          lambda: refused(ground(prefix, g({"kind": "STRING_FORM", "path": path("sublayer"), "pattern": "^d",
                                            "pattern_source": {"derivation": "PREFIX",
                                                               "phrase": "begin with 'c'"}}))[0], "invalid_literal"))
    check("G3 a derived regex without provenance -> refused (invalid_literal)",
          lambda: refused(ground(described, g({"kind": "STRING_FORM", "path": path("code"),
                                               "pattern": "^[A-Z]{2}$"}))[0], "invalid_literal"))
    sibling = gi("The code is a country code.", term("code", "PROPERTY", EX + "code", DATATYPE),
                 focus=("CLASS", EX + "Country"),
                 requirement="The code is a country code. It consists of two uppercase letters.")
    check("G4 a sibling phrase cannot justify a pattern (the phrase is not in the local evidence)",
          lambda: refused(ground(sibling, g(derived))[0], "invalid_literal"))
    check("G5 an invalid regex is refused even with provenance",
          lambda: refused(ground(described, g({**derived, "pattern": "^[A-Z"}))[0], "invalid_literal"))
    check("G6 a derivation outside the closed list is refused (invalid_schema)",
          lambda: refused(ground(described, g({**derived, "pattern_source": {"derivation": "GUESS",
                                                                             "phrase": "two uppercase letters"}}))[0],
                          "invalid_schema"))


# --- H: DIRECT vs SEMANTIC_GAP --------------------------------------------------------------------------------------

def direct(condition, properties, feature, phrase, **extra):
    return {"status": "DIRECT_SYNTHESIS_REQUIRED", "reason_code": "unsupported_semantics", "detail": "x",
            "unrepresentable": {"feature": feature, "phrase": phrase},
            "expression": {"kind": "COMPLEX_CONDITION", "condition": condition, "mentioned_properties": properties},
            **extra}


def group_h():
    text = "A Book must have at least one author who is a Person."
    value = gi(text, term("Book", "CLASS", EX + "Book", CLASS), term("author", "PROPERTY", EX + "author", OBJECT),
               term("Person", "CLASS", None))
    check("H1 a needed term the input lacks (Person: no_link) cannot be DIRECT -> refused (inadmissible_outcome)",
          lambda: refused(ground(value, direct("some author is a person", ["@author"], "QUALIFIED_VALUE_COUNT",
                                               "at least one author who is a Person"))[0], "inadmissible_outcome"))
    check("H1b ... and its MISSING_TERM gap is accepted",
          lambda: status(ground(value, {"status": "SEMANTIC_GAP", "gaps": [
              {"kind": "MISSING_TERM", "mention": "C1.M3", "role": "class", "nominated": [],
               "detail": "Person is not linked"}]})[0]) == "SEMANTIC_GAP")
    # an existential ("at least one author who is a Person") is GROUNDED as
    # NOT(EVERY_VALUE(author, NOT(VALUE_TYPE [] CLASS Person))), so the covered-mention rule is shown on a qualified
    # count the IR has no construct for.
    counted = "A Book must have more than one author who is a Person."
    covered = gi(counted, term("Book", "CLASS", EX + "Book", CLASS), term("author", "PROPERTY", None),
                 term("Person", "CLASS", EX + "Person", CLASS),
                 configured_terms=[configured("property", EX + "author", 2)])
    check("H1c an unresolved PROPERTY mention covered by a configured property the meaning lists: DIRECT admitted",
          lambda: status(ground(covered, direct("more than one author qualifies", ["@author"],
                                                "QUALIFIED_VALUE_COUNT", "more than one author who is a Person"))[0])
          == "DIRECT_SYNTHESIS_REQUIRED")
    price = gi("The price must exceed the minimum price.", term("price", "PROPERTY", EX + "price", DATATYPE),
               focus=("CLASS", EX + "Offer"))
    check("H2 a missing required value is a MISSING_VALUE gap",
          lambda: status(ground(price, {"status": "SEMANTIC_GAP", "gaps": [
              {"kind": "MISSING_VALUE", "phrase": "the minimum price", "parameter": {"datatype": "DECIMAL"},
               "proposed_value": None, "detail": "no minimum given"}]})[0]) == "SEMANTIC_GAP")
    rating = gi("The rating must be an integer between 1 and 5.", term("rating", "PROPERTY", EX + "rating", DATATYPE),
                focus=("CLASS", EX + "Film"))
    check("H3 a representable datatype + range cannot be admitted as DIRECT (no unrepresentable feature stated)",
          lambda: refused(ground(rating, direct("the rating is an integer from 1 to 5", ["@rating"], "ARITHMETIC",
                                                "between 1 and 5"))[0], "inadmissible_outcome"))
    iri_value = gi("The publisher must be an IRI.", term("publisher", "PROPERTY", EX + "publisher", OBJECT),
                   focus=("CLASS", EX + "Dataset"))
    check("H4 a NODE_KIND requirement cannot be admitted as DIRECT merely because the old contract lacked it",
          lambda: refused(ground(iri_value, direct("the publisher is an IRI", ["@publisher"], "CROSS_NODE_COMPARISON",
                                                   "an IRI"))[0], "inadmissible_outcome"))
    total = gi("The total of all line amounts must equal the invoice total.",
               term("line amounts", "PROPERTY", EX + "lineAmount", DATATYPE),
               term("invoice total", "PROPERTY", EX + "invoiceTotal", DATATYPE), focus=("CLASS", EX + "Invoice"))
    check("H5 a genuinely unrepresentable meaning (an aggregate) may be DIRECT, its feature and phrase recorded",
          lambda: (lambda e: e.outcome["status"] == "DIRECT_SYNTHESIS_REQUIRED"
                   and e.outcome["reason"]["feature"] == "AGGREGATE"
                   and e.outcome["reason"]["phrase"] == "The total of all line amounts")(
              ground(total, direct("the sum of the line amounts equals the invoice total",
                                   ["@lineAmount", "@invoiceTotal"], "AGGREGATE",
                                   "The total of all line amounts"))[0]))
    bare = direct("the sum of the line amounts equals the invoice total", ["@lineAmount", "@invoiceTotal"],
                  "AGGREGATE", "x")
    del bare["unrepresentable"]
    check("H6 DIRECT without its unrepresentable feature -> refused (invalid_schema)",
          lambda: refused(ground(total, bare)[0], "invalid_schema"))
    check("H6b DIRECT with a free-form feature ('TOO_COMPLEX') -> refused (invalid_schema)",
          lambda: refused(ground(total, direct("x", ["@lineAmount"], "TOO_COMPLEX",
                                               "The total of all line amounts"))[0], "invalid_schema"))


# --- I: target authority vs condition authority ---------------------------------------------------------------------

def group_i():
    configured_film = gi("Every Film must have a director.", term("director", "PROPERTY", EX + "director", OBJECT),
                         focus=("CLASS", EX + "Film"))
    linked_film = gi("Every Film must have a director.", term("Film", "CLASS", EX + "Film", CLASS),
                     term("director", "PROPERTY", EX + "director", OBJECT))
    for name, value in (("configured", configured_film), ("linked", linked_film)):
        check(f"I1 [{name} focus] the target class alone cannot be a condition class (VALUE_TYPE CLASS) -> refused",
              lambda v=value: refused(ground(v, g(LOGICAL("AND", CARD("director", 1),
                                                          {"kind": "VALUE_TYPE", "path": [], "class": "@Film"})))[0],
                                      "unauthorized_term"))
        check(f"I2 [{name} focus] the target URI alone cannot be a hasValue -> refused",
              lambda v=value: refused(ground(v, g({"kind": "REQUIRED_VALUE", "path": path("director"),
                                                   "value": {"term": "@Film"}}))[0], "unauthorized_term"))
        check(f"I5 [{name} focus] the focus stays valid as target metadata",
              lambda v=value: (lambda e: e.outcome["semantic_constraint"]["focus"]["entity_iri"] == EX + "Film"
                               and e.outcome["semantic_constraint"]["focus"]["target_kind"] == "CLASS")(
                  ground(v, g(CARD("director", 1)))[0]))
    cites = gi("Every Film must cite at least one other Film.", term("Film", "CLASS", EX + "Film", CLASS),
               term("cite", "PROPERTY", EX + "cites", OBJECT), term("Film", "CLASS", EX + "Film", CLASS, occurrence=1))
    check("I3 the same URI with an independent local EntityLink (a second 'Film' mention) may be a condition class",
          lambda: accepted(ground(cites, g(LOGICAL("AND", CARD("cites", 1), {"kind": "VALUE_TYPE",
                                                                            "path": path("cites"),
                                                                            "class": "@Film"})))[0]))
    person = gi("Every Film must have a director.", term("director", "PROPERTY", EX + "director", OBJECT),
                focus=("CLASS", EX + "Film"), configured_terms=[configured("property", EX + "director", 2)])
    check("I4 a configured condition term (a property ConfiguredTerm) may be used",
          lambda: accepted(ground(person, g(CARD("director", 1)))[0]))
    check("I6 the grounding input separates focus authority from condition authority",
          lambda: EX + "Film" not in input_module.condition_authorized_uris(configured_film)
          and EX + "Film" not in input_module.condition_authorized_uris(linked_film)
          and EX + "Film" in input_module.condition_authorized_uris(cites)
          and EX + "director" in input_module.condition_authorized_uris(linked_film))
    check("I7 a reply cannot write or change the focus (still refused after the authority split)",
          lambda: refused(ground(linked_film, {**g(CARD("director", 1)), "focus": {"entity": "@Film"}})[0],
                          "invalid_schema"))
    def post_grounding_split():
        meaning = ground(linked_film, g(CARD("director", 1)))[0].outcome["semantic_constraint"]
        misused = copy.deepcopy(meaning)
        misused["expression"] = {"kind": "VALUE_TYPE", "path": {"steps": []}, "value_kind": "CLASS",
                                 "class_iri": EX + "Film", "mention_ids": [], "supporting_fact_ids": []}
        return grounder.unauthorized_terms(meaning, linked_film) == [] \
            and grounder.unauthorized_terms(misused, linked_film) == [EX + "Film"]
    check("I9 the post-grounding authority check (unauthorized_terms) applies the same split: the focus class as a "
          "condition class is flagged", post_grounding_split)
    scoped = gi("It must have a director.", term("director", "PROPERTY", EX + "director", OBJECT),
                focus=("CLASS", EX + "Film"), requirement="When defining a Film, it must have a director.")
    check("I8 inherited scope / context remain non-authoritative: the prompt says the focus URI is no condition term",
          lambda: "not a condition term" in " ".join(grounder.SEMANTIC_GROUNDER_INSTRUCTIONS.split())
          and accepted(ground(scoped, g(CARD("director", 1)))[0]))


# --- R: review regressions (verified) -------------------------------------------------------------------------

def group_r():
    def code(text, reply, **kwargs):
        value = gi(text, term("code", "PROPERTY", EX + "code", DATATYPE), focus=("CLASS", EX + "Thing"), **kwargs)
        return ground(value, reply)[0]
    check("R1 NO_CONSTRAINT beside a datatype declaration ('optional; its datatype is INTEGER') -> refused",
          lambda: refused(code("The code is optional; its datatype is INTEGER.",
                               {"status": "NO_CONSTRAINT", "reason_code": "PERMISSION_ONLY",
                                "phrase": "The code is optional"}), "inadmissible_outcome"))
    check("R2 a negated necessity ('is not required') is no existence: min_count 1 refused",
          lambda: refused(code("The code is not required.", g(CARD("code", 1))), "unstated_semantics"))
    check("R2b 'must exist' is an existence: min_count 1 accepted",
          lambda: accepted(code("The code must exist.", g(CARD("code", 1))), card("code", 1)))
    check("R3 an explicit upstream OR the local words do not state -> refused (the decomposition and the text "
          "disagree), never grounded to fit",
          lambda: refused(code("The code must be a string and have at most one value.",
                               g(LOGICAL("OR", DT("code", "STRING"), CARD("code", None, 1))), operator="OR",
                               requirement="The code must be a string and have at most one value. Either the owner or "
                                           "the editor signs."), "unstated_semantics"))
    check("R4 a PREFIX whose 'literal' is a regex class (^\\d for 'begin with d') -> refused",
          lambda: refused(code("The code must begin with d.", g({
              "kind": "STRING_FORM", "path": path("code"), "pattern": "^\\d",
              "pattern_source": {"derivation": "PREFIX", "phrase": "begin with d"}})), "invalid_literal"))
    check("R5 a CHARACTER_SET regex with other characters than the phrase names (digits for 'uppercase letters') -> "
          "refused", lambda: refused(code("The code must consist of two uppercase letters.", g({
              "kind": "STRING_FORM", "path": path("code"), "pattern": "^[0-9]{2}$",
              "pattern_source": {"derivation": "CHARACTER_SET", "phrase": "two uppercase letters"}})), "invalid_literal"))
    check("R6 an ordinary date comparison ('before 2026-01-01') is no ARITHMETIC: DIRECT refused",
          lambda: refused(code("The code must be before 2026-01-01.", direct(
              "code before the date", ["@code"], "ARITHMETIC", "before 2026-01-01")), "inadmissible_outcome"))
    check("R7 written cardinality intervals are bound evidence: 0..0 -> max_count 0, 0..1 -> max_count 1",
          lambda: accepted(code("The code has cardinality 0..0.", g(CARD("code", 0, 0))), card("code", None, 0))
          and accepted(code("The code has cardinality 0..1.", g(CARD("code", 0, 1))), card("code", None, 1)))


# --- P: parity --------------------------------------------------------------------------------------------------------

def group_p():
    prompt = " ".join((grounder.SEMANTIC_GROUNDER_INSTRUCTIONS + grounder.FINAL_ATTEMPT_INSTRUCTIONS).split())
    check("P1 the model-emittable kinds are exactly the Semantic IR kinds (COMPLEX_CONDITION: DIRECT root only)",
          lambda: set(grounder.MODEL_KINDS) == set(semantic_ir.IR_KINDS) - {"COMPLEX_CONDITION"}
          and set(grounder.READER_KINDS) == set(semantic_ir.IR_KINDS))
    check("P2 datatypes, node kinds, logical and comparison operators: the Grounder's tables are the IR's",
          lambda: tuple(grounder.VALUE_DATATYPE_NAMES) == tuple(state_module.VALUE_DATATYPE_NAMES)
          and tuple(grounder.DATATYPE_NAMES) == tuple(state_module.DATATYPE_NAMES)
          and tuple(grounder.NODE_KIND_NAMES) == tuple(state_module.NODE_KINDS)
          and tuple(grounder.LOGICAL_OPERATORS) == tuple(semantic_ir.LOGICAL_OPERATORS)
          and tuple(grounder.COMPARISON_OPERATORS) == tuple(semantic_ir.COMPARISON_OPERATORS))
    vocabulary = lambda: [*grounder.MODEL_KINDS, *grounder.VALUE_DATATYPE_NAMES, *grounder.NODE_KIND_NAMES,
                  *grounder.LOGICAL_OPERATORS, *grounder.OUTCOME_STATUSES, *grounder.NO_CONSTRAINT_REASONS,
                  *grounder.UNREPRESENTABLE_FEATURES, *grounder.PATTERN_DERIVATIONS, "pattern_source",
                  "unrepresentable", "declared_properties", "ignored_properties", "node_kind", "IF_THEN"]
    check("P3 the prompt names every kind, datatype, node kind, operator, status, reason code, derivation and field "
          "the reader accepts", lambda: not [w for w in vocabulary() if w not in prompt])
    check("P4 every status the reader reads has its schema, and only those",
          lambda: set(grounder._OUTCOME_KEYS) == set(grounder.OUTCOME_STATUSES))

    def each_datatype():
        cues = {"STRING": "a string", "INTEGER": "an integer", "DECIMAL": "a decimal", "BOOLEAN": "a boolean",
                "DATE": "a date", "DATETIME": "a date-time", "FLOAT": "a float", "DOUBLE": "a double",
                "ANY_URI": "an xsd:anyURI literal", "LANG_STRING": "a language-tagged string"}
        return all(accepted(ground(gi(f"The value must be {cue}.", term("value", "PROPERTY", EX + "value", DATATYPE),
                                      focus=("CLASS", EX + "Thing")), g(DT("value", name)))[0], dt("value", name))
                   for name, cue in cues.items()) and set(cues) == set(grounder.VALUE_DATATYPE_NAMES)
    check("P5 the reader accepts every datatype the prompt lists (round trip, IR-valid)", each_datatype)

    def each_node_kind():
        cues = {"IRI": "an IRI", "LITERAL": "a literal", "BLANK_NODE": "a blank node",
                "BLANK_NODE_OR_IRI": "a blank node or an IRI", "BLANK_NODE_OR_LITERAL": "a blank node or a literal",
                "IRI_OR_LITERAL": "an IRI or a literal"}
        return all(accepted(ground(gi(f"The value must be {cue}.", term("value", "PROPERTY", EX + "value", OBJECT),
                                      focus=("CLASS", EX + "Thing")), g(NK("value", name)))[0], nk("value", name))
                   for name, cue in cues.items()) and set(cues) == set(grounder.NODE_KIND_NAMES)
    check("P6 the reader accepts every node kind the prompt lists (round trip, IR-valid)", each_node_kind)
    check("P7 the outcome and error vocabularies reach the state contract and the system's local-failure policy",
          _p7)
    # supersedes the text and keeps every rule (P9): the version is /6 or later.
    check("P8 the prompt version is the one or a later one", lambda: grounder.SEMANTIC_GROUNDER_PROMPT_VERSION
          .startswith("ontology-semantic-grounder-prompt/")
          and int(grounder.SEMANTIC_GROUNDER_PROMPT_VERSION.rsplit("/", 1)[1]) >= 6)
    for phrase in ("local", "sibling", "unspecified", "min_count 0", "not a condition term", "SEMANTIC_GAP",
                   "only when", "forward"):
        check(f"P9 the prompt states the rule: '{phrase}'", lambda p=phrase: p in prompt)
    check("P10 the existence presupposition rule of prompt /5 is gone",
          lambda: "AND of CARDINALITY min_count 1 and the predicate" not in prompt)


def _p7():
    from typing import get_args, get_type_hints
    from text2shacl.workflows.full import workflow as system_module
    statuses = get_args(get_type_hints(state_module.SemanticGrounding)["status"])
    errors = get_args(get_type_hints(state_module.SemanticGroundingError)["type"])
    local = system_module.CONSTRAINT_LOCAL_ERRORS["semantic_grounder"]
    return ("NO_CONSTRAINT" in statuses and set(grounder.RETRYABLE_ERRORS) <= set(errors)
            and set(grounder.RETRYABLE_ERRORS) <= set(local))


# --- historical replay (the persisted final replies, through today's reader; no model) --------------------

def _historical_replay(key):
    """What the new reader makes of the persisted final reply of ``key``: its status, or its error type."""
    import tests.unit.understanding.test_grounder_ir_semantics as semantics_checks
    from tests.fixtures.model_responses.grounder_ir_history import HISTORY
    entry = HISTORY[key]
    value = semantics_checks.rebuild(entry["payload"])
    if value is None:
        raise AssertionError(f"{key}: payload not rebuildable")
    final = [r["reply"] for r in entry["replies"]][-1]
    execution = grounder.ground_constraint(value, model=Script(final), evidence=semantics_checks.evidence_of(entry["payload"]),
                                           final_attempt=True)
    return execution.outcome["status"] if execution.outcome else execution.error["type"]


# --- M: mutations ---------------------------------------------------------------------------------------------------

GROUPS = {"A": group_a, "B": group_b, "C": group_c, "D": group_d, "E": group_e, "F": group_f, "G": group_g,
          "H": group_h, "I": group_i, "R": group_r, "P": group_p}


def caught(groups, patch):
    """Whether ``patch`` (a context manager that mutates production) makes at least one check of ``groups`` fail."""
    before = len(CHECKS)
    QUIET[0] = True
    try:
        with patch:
            for name in groups:
                GROUPS[name]()
    finally:
        QUIET[0] = False
    results = CHECKS[before:]
    del CHECKS[before:]
    del FAILED[len(FAILED) - results.count(False):]
    return results.count(False) > 0


def mutation_checks():
    try:
        import tests.support.grounder_contract_mutations as grounder_contract_mutations
    except ImportError as exc:
        missing = str(exc)
        check(f"M mutation harness available ({missing})", False)
        return
    found = []
    for name, groups, patch in grounder_contract_mutations.MUTATIONS:
        found.append(caught(groups, patch()))
        check(f"M mutation caught: {name}", found[-1])
    check(f"M {sum(found)}/{len(found)} mutations caught (>= 23 required)", len(found) >= 23 and all(found))


def main(argv):
    for name in GROUPS:
        check(f"{name}0 group {name} fixtures build", lambda n=name: GROUPS[n]() is None)
    if "--no-mutations" not in argv:
        mutation_checks()
    by_group = Counter(name.split(" ")[0][0] for name, _ in FAILED)
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}"
          + (f" ({len(FAILED)} failing: {dict(sorted(by_group.items()))})" if FAILED else ""))
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
