"""The IR-free output contract (without_understanding, without_semantic_ir): what the IR-free prompts tell the model a
GENERATED reply is, and what the IR-free preflight (``_ArtifactPreflight``, ``check_interpretation``) accepts, are one
contract.

    python tests/unit/generation/test_ir_free_contract.py

Model-free and offline. Groups:
  A  the prompts communicate the parser's contract: the interpretation form written in the generate and correct prompts
     is the code's ``INTERPRETATION_FORM``, a filled copy of it is accepted by ``check_interpretation``, and every key,
     closed value, outcome field and reason code the parser enforces is stated (RED before the remediation: the prompts
     named the fields only).
  B  conformant replies are accepted: CORE, SPARQL, one-entry lists, empty lists where allowed, nullable fields.
  C  non-conformant replies stay rejected, with the failure shapes the first without_understanding campaign produced
     (strings for lists and objects, ``type``/``value`` keys, a binding without ``meaning``), reproduced synthetically.
  D  authority: an unauthorized artifact IRI, interpretation IRI or target, a strategy mismatch.
  E  FAILED replies: the known reasons (the corrector's without no_suitable_target), an unknown one refused.
  F  one retry can repair any interpretation problem: the rejection names the whole interpretation form; independent
     problems of the artifact and of the interpretation are reported together; through the real prompt and reply loop
     a repaired retry is accepted and a second bad reply ends the decision (no third call).
  G  the standard query vocabulary the authority grants (rdf:type, rdfs:subClassOf) may be bound in the interpretation
     when the artifact uses it; an RDF/RDFS term the authority does not grant stays refused.
  H  scope: the Direct SPARQL Synthesizer's prompt and interpretation vocabulary (full) are untouched.
"""
import copy
import hashlib
import json
import sys

from langchain_core.messages import AIMessage

from text2shacl.generation import ir_free
from text2shacl.generation.direct_sparql.synthesis import (
    COUNTED, EQUALITY, EXISTENCE, INTERPRETATION_KEYS, INTERPRETATION_VOCABULARY, QUANTIFIERS, STANDARD_QUERY_IRIS,
    VACUITY, Rejected, check_interpretation)
from text2shacl.generation.ir_free import (
    GENERATION_FAILURES, IR_FREE_PROMPT_FILE, IrFreeCorrectorAgent, IrFreeGeneratorAgent, _ArtifactPreflight, _builder)
from text2shacl.inference.agent_io import PROMPTS_DIR
from text2shacl.inference.prompts import load_prompt_from_json
from text2shacl.shacl.target_specs import target_spec

CHECKS, FAILED = [], []


def check(name, condition):
    try:
        ok = bool(condition() if callable(condition) else condition)
    except Exception as exc:  # an exception in a check is a failure, said where
        ok = False
        name = f"{name} [raised {type(exc).__name__}: {exc}]"
    CHECKS.append(ok)
    if not ok:
        FAILED.append(name)
    print(("PASS " if ok else "FAIL ") + name)


EX = "http://example.org/irfree#"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
RDFS_LABEL = "http://www.w3.org/2000/01/rdf-schema#label"
SAMPLE, OTHER, CHARGE, PART = EX + "Sample", EX + "Other", EX + "charge", EX + "part"
NS = "http://example.org/shapes/"
CONTRACT = {"namespace": NS, "prefix": None, "root": NS + "R1-C1", "requirement": "R1"}
ROOT = CONTRACT["root"]
AUTHORIZED = {SAMPLE, OTHER, CHARGE, PART} | set(STANDARD_QUERY_IRIS)
TARGETS = {SAMPLE: target_spec("CLASS", SAMPLE), OTHER: target_spec("CLASS", OTHER)}
FACTS = {"C1.F1"}

CORE_TURTLE = (f"<{ROOT}> a sh:NodeShape ; sh:targetClass <{SAMPLE}> ; sh:property <{ROOT}-charge> .\n"
               f"<{ROOT}-charge> a sh:PropertyShape ; sh:path <{CHARGE}> ; sh:datatype xsd:integer ; sh:maxCount 1 ; "
               f"sh:maxInclusive -1 .")
SPARQL_QUERY = f"SELECT $this WHERE {{ $this <{PART}> ?p . FILTER NOT EXISTS {{ ?p <{CHARGE}> ?c }} }}"
TYPE_QUERY = f"SELECT $this WHERE {{ $this <{PART}> ?p . FILTER NOT EXISTS {{ ?p <{RDF_TYPE}> <{OTHER}> }} }}"


def interpretation(**changes):
    value = {"semantic_summary": "A Sample has at most one integer charge, at most -1.",
             "target_iri": SAMPLE,
             "path_bindings": [{"role": "charge", "path": [{"property_iri": CHARGE, "inverse": False}],
                                "meaning": "the charge of the sample"}],
             "quantification": [{"role": "charge", "kind": "AT_MOST_N", "n": 1, "detail": None}],
             "existence_conditions": [{"role": "charge", "requirement": "MAY_BE_ABSENT", "detail": None}],
             "equality_semantics": {"kind": "IDENTITY_NOT_APPLICABLE", "detail": None},
             "vacuity_semantics": {"kind": "VACUOUSLY_SATISFIED", "detail": None},
             "implementation_notes": []}
    value.update(changes)
    return value


SPARQL_INTERPRETATION = interpretation(
    semantic_summary="Every part of a Sample has a charge.",
    path_bindings=[{"role": "part", "path": [{"property_iri": PART, "inverse": False}], "meaning": "its parts"},
                   {"role": "part_charge", "path": [{"property_iri": PART, "inverse": False},
                                                    {"property_iri": CHARGE, "inverse": False}],
                    "meaning": "the charge of each part"}],
    quantification=[{"role": "part", "kind": "FORALL", "n": None, "detail": None}],
    existence_conditions=[{"role": "part", "requirement": "UNCONSTRAINED", "detail": None},
                          {"role": "part_charge", "requirement": "MUST_EXIST", "detail": "for every part"}])


def reply(status="GENERATED", **fields):
    base = {"status": status, "constraint_id": "C1"}
    if status == "GENERATED":
        base.update(implementation="CORE", target_iri=SAMPLE, artifact=CORE_TURTLE, interpretation=interpretation(),
                    supporting_fact_ids=[])
    else:
        base.update(reason_code="insufficient_evidence", detail="no property for it")
    base.update(fields)
    return base


def preflight(implementation=None, failures=GENERATION_FAILURES, extra=(), targets=None):
    return _ArtifactPreflight("C1", implementation=implementation, targets=targets or TARGETS, authorized=AUTHORIZED,
                              facts=FACTS, build=_builder("C1", CONTRACT), failures=failures, extra=extra)


def parse(data, **kwargs):
    """(value, error) of the real preflight on one reply."""
    return preflight(**kwargs).parse(json.dumps(data))


def accepted(data, **kwargs):
    value, error = parse(data, **kwargs)
    return error is None and value is not None


def rejected(data, code, **kwargs):
    value, error = parse(data, **kwargs)
    return value is None and error is not None and error["type"] == code


def system_text(key):
    return load_prompt_from_json(IR_FREE_PROMPT_FILE, key).format_messages(payload="{}")[0].content


def written_form(text):
    """The interpretation form the prompt writes (the JSON object that starts at its first ``{"semantic_summary"``)."""
    start = text.index('{"semantic_summary"')
    return json.JSONDecoder().raw_decode(text[start:])[0]


def filled(form):
    """The prompt's form with its placeholders filled (closed values and IRIs this test authorizes): must parse."""
    value = copy.deepcopy(form)
    value.update(semantic_summary="s", target_iri=SAMPLE)
    value["path_bindings"][0].update(role="r", meaning="m")
    value["path_bindings"][0]["path"][0]["property_iri"] = CHARGE
    value["quantification"][0].update(role="r", kind="FORALL")
    value["existence_conditions"][0].update(role="r", requirement="UNCONSTRAINED")
    value["equality_semantics"]["kind"] = "RDF_TERM"
    value["vacuity_semantics"]["kind"] = "VACUOUSLY_SATISFIED"
    value["implementation_notes"] = ["note"]
    return value


def interp_ok(value, used=None):
    try:
        check_interpretation(value, target=SAMPLE, authorized=AUTHORIZED, used=used)
        return True
    except Rejected:
        return False


# -- A: the prompts communicate the parser's contract ------------------------------------------------------------

def group_a():
    form = getattr(ir_free, "INTERPRETATION_FORM", None)
    check("A1 ir_free exposes the interpretation form it sends (INTERPRETATION_FORM)", isinstance(form, dict))
    for key in ("generate", "correct"):
        text = system_text(key)
        check(f"A2 the {key} prompt writes the interpretation form, and it is INTERPRETATION_FORM",
              lambda: written_form(text) == form)
        check(f"A3 the {key} prompt's form, filled, is accepted by check_interpretation",
              lambda: interp_ok(filled(written_form(text))))
        check(f"A4 the {key} prompt's form has exactly the parser's keys at every level", lambda: (
            set(written_form(text)) == INTERPRETATION_KEYS
            and set(written_form(text)["path_bindings"][0]) == {"role", "path", "meaning"}
            and set(written_form(text)["path_bindings"][0]["path"][0]) == {"property_iri", "inverse"}
            and set(written_form(text)["quantification"][0]) == {"role", "kind", "n", "detail"}
            and set(written_form(text)["existence_conditions"][0]) == {"role", "requirement", "detail"}
            and set(written_form(text)["equality_semantics"]) == {"kind", "detail"}
            and set(written_form(text)["vacuity_semantics"]) == {"kind", "detail"}
            and isinstance(written_form(text)["implementation_notes"], list)))
        for name, values in (("quantification", QUANTIFIERS), ("existence", EXISTENCE), ("equality", EQUALITY),
                             ("vacuity", VACUITY), ("counted kinds", COUNTED)):
            check(f"A5 the {key} prompt lists the {name} values in the parser's order",
                  "one of " + ", ".join(values) in text)
        for phrase in ("a LIST", "\"target\"", "null", "non-negative integer", "A list with one entry is still a list"):
            check(f"A6 the {key} prompt states {phrase!r}", phrase in text)
        outcome = set(_ArtifactPreflight.outcome_keys["GENERATED"]) | (
            {"change_summary"} if key == "correct" else set())
        check(f"A7 the {key} prompt's GENERATED reply names every field the preflight requires",
              all(f'\\"{field}\\"' in json.dumps(text) for field in outcome))
        reasons = GENERATION_FAILURES if key == "generate" else tuple(r for r in GENERATION_FAILURES
                                                                       if r != "no_suitable_target")
        check(f"A8 the {key} prompt's FAILED reasons are exactly the preflight's",
              all(f'\\"{r}\\"' in json.dumps(text) for r in reasons)
              and (key == "generate" or "no_suitable_target" not in text))
    check("A9 every filled-form key removed or renamed is refused (the form is the minimum)", lambda: all(
        not interp_ok({k: v for k, v in filled(form).items() if k != key}) for key in INTERPRETATION_KEYS)
        and not interp_ok({**filled(form), "quantification": [{"role": "r", "type": "FORALL", "n": None,
                                                               "detail": None}]}))
    # Generator /4 and corrector /3 (not /3 and /2): the pilot showed the first wording of the interpretation repair
    # read as "reply with the interpretation alone"; the retry feedback the model sees changed, so did the versions.
    check("A10 the prompt file and the agents' prompt versions were bumped together", lambda: (
        json.loads(IR_FREE_PROMPT_FILE.read_text())["version"] == "ir-free-generation-prompts/3"
        and ir_free.IR_FREE_GENERATOR_PROMPT_VERSION == "ir-free-generator-prompt/4"
        and ir_free.IR_FREE_CORRECTOR_PROMPT_VERSION == "ir-free-corrector-prompt/3"
        and ir_free.STRATEGY_PLANNER_PROMPT_VERSION == "constraint-strategy-planner-prompt/1"))


# -- B: conformant replies are accepted ---------------------------------------------------------------------------

def group_b():
    check("B1 a conformant CORE reply (no strategy) is accepted", accepted(reply()))
    check("B2 a conformant CORE reply under a CORE strategy is accepted", accepted(reply(), implementation="CORE"))
    check("B3 a conformant SPARQL reply is accepted", accepted(
        reply(implementation="SPARQL", artifact=SPARQL_QUERY, interpretation=SPARQL_INTERPRETATION)))
    value, _ = parse(reply())
    check("B4 the accepted reply carries the artifact, its domain IRIs and the interpretation",
          value and value["used_iris"] == sorted({SAMPLE, CHARGE}) and value["interpretation"]["target_iri"] == SAMPLE)
    check("B5 one-entry lists are accepted", accepted(reply()))
    check("B6 empty path_bindings, existence_conditions and implementation_notes are accepted (a target-only claim)",
          accepted(reply(interpretation=interpretation(
              path_bindings=[], existence_conditions=[],
              quantification=[{"role": "target", "kind": "FORALL", "n": None, "detail": None}]))))
    check("B7 nullable detail and n accepted; detail as text accepted", accepted(reply(interpretation=interpretation(
        equality_semantics={"kind": "RDF_TERM", "detail": "sameTerm"},
        quantification=[{"role": "charge", "kind": "AT_MOST_N", "n": 1, "detail": "at most one"}]))))
    check("B8 OTHER with a detail is accepted", accepted(reply(interpretation=interpretation(
        vacuity_semantics={"kind": "OTHER", "detail": "explained"}))))
    check("B9 a target candidate other than the first is a valid choice", accepted(reply(
        target_iri=OTHER, artifact=CORE_TURTLE.replace(f"<{SAMPLE}>", f"<{OTHER}>"),
        interpretation=interpretation(target_iri=OTHER))))
    check("B10 the corrector's reply with change_summary is accepted", accepted(
        reply(change_summary="tightened the bound"), implementation="CORE", extra=("change_summary",)))


# -- C: non-conformant interpretations stay rejected ----------------------------------------------------------------

OBSERVED_FIRST = dict(  # the shape of a typical first reply of the first campaign (synthetic values)
    path_bindings=[{"role": "charge", "path": [{"property_iri": CHARGE, "inverse": False}]}],
    quantification="AT_MOST_N", existence_conditions="MAY_BE_ABSENT", equality_semantics="RDF_TERM",
    vacuity_semantics="VACUOUSLY_SATISFIED", implementation_notes="a note")
OBSERVED_RETRY = dict(  # the shape of a typical retry of the first campaign (synthetic values)
    quantification=[{"type": "AT_MOST_N", "value": 1}], existence_conditions=[{"type": "MAY_BE_ABSENT"}])


def group_c():
    bad = {
        "C1 strings where lists and objects are required (observed first-reply shape)":
            interpretation(**OBSERVED_FIRST),
        "C2 type/value instead of kind/n (observed retry shape)": interpretation(**OBSERVED_RETRY),
        "C3 a path binding without meaning": interpretation(path_bindings=[
            {"role": "charge", "path": [{"property_iri": CHARGE, "inverse": False}]}]),
        "C4 a bare object where a one-entry list is required": interpretation(
            quantification={"role": "charge", "kind": "AT_MOST_N", "n": 1, "detail": None}),
        "C5 an empty quantification": interpretation(quantification=[]),
        "C6 a role that is neither target nor a binding": interpretation(
            existence_conditions=[{"role": "the charge property", "requirement": "MAY_BE_ABSENT", "detail": None}]),
        "C7 a binding named target": interpretation(path_bindings=[
            {"role": "target", "path": [{"property_iri": CHARGE, "inverse": False}], "meaning": "m"}]),
        "C8 a count kind without n": interpretation(
            quantification=[{"role": "charge", "kind": "AT_MOST_N", "n": None, "detail": None}]),
        "C9 n on a kind that counts nothing": interpretation(
            quantification=[{"role": "charge", "kind": "FORALL", "n": 1, "detail": None}]),
        "C10 a closed value outside the vocabulary": interpretation(
            vacuity_semantics={"kind": "VACUOUS", "detail": None}),
        "C11 OTHER without a detail": interpretation(equality_semantics={"kind": "OTHER", "detail": None}),
        "C12 an extra key": interpretation(equality_semantics={"kind": "RDF_TERM", "detail": None, "note": "x"}),
        "C13 a missing field": {k: v for k, v in interpretation().items() if k != "vacuity_semantics"},
        "C14 a step whose inverse is not a boolean": interpretation(path_bindings=[
            {"role": "charge", "path": [{"property_iri": CHARGE, "inverse": "false"}], "meaning": "m"}]),
        "C16 MAY_BE_ABSENT contradicting a required witness": interpretation(
            quantification=[{"role": "charge", "kind": "EXISTS", "n": None, "detail": None}],
            vacuity_semantics={"kind": "NO_VALUE_VIOLATES", "detail": None}),
        "C17 a binding over a property the artifact does not use": interpretation(path_bindings=[
            {"role": "charge", "path": [{"property_iri": PART, "inverse": False}], "meaning": "m"}]),
    }
    for name, value in bad.items():
        check(f"{name} is rejected (invalid_interpretation)", rejected(reply(interpretation=value),
                                                                       "invalid_interpretation"))
    check("C15 implementation_notes as one string is rejected (invalid_schema, retried like every format error)",
          rejected(reply(interpretation=interpretation(implementation_notes="a note")), "invalid_schema"))
    check("C18 a target_iri in the interpretation other than the chosen one is rejected", lambda: (
        lambda v, e: v is None and e and "target" in e["message"])(*parse(reply(interpretation=interpretation(
            target_iri=OTHER)))))
    check("C19 a reply without interpretation is rejected (invalid_schema)", rejected(
        {k: v for k, v in reply().items() if k != "interpretation"}, "invalid_schema"))
    check("C20 a CORE artifact that is not Turtle is rejected (invalid_turtle)", rejected(
        reply(artifact="<not turtle"), "invalid_turtle"))
    check("C21 SHACL-SPARQL inside a CORE artifact is rejected", rejected(reply(
        artifact=CORE_TURTLE + f'\n<{ROOT}> sh:sparql [ sh:select "{SPARQL_QUERY}" ] .'), "sparql_in_core"))
    check("C22 a query that does not parse is rejected (invalid_sparql)", rejected(reply(
        implementation="SPARQL", artifact="SELECT $this WHERE {", interpretation=SPARQL_INTERPRETATION),
        "invalid_sparql"))
    check("C23 an unknown supporting fact is rejected", rejected(reply(supporting_fact_ids=["C1.F9"]),
                                                               "unknown_supporting_fact"))


# -- D: authority -------------------------------------------------------------------------------------------------

def group_d():
    stranger = EX + "stranger"
    check("D1 an artifact naming an unauthorized IRI is rejected (unauthorized_iri)", rejected(
        reply(artifact=CORE_TURTLE.replace(f"<{CHARGE}>", f"<{stranger}>"),
              interpretation=interpretation(path_bindings=[
                  {"role": "charge", "path": [{"property_iri": stranger, "inverse": False}], "meaning": "m"}])),
        "unauthorized_iri"))
    check("D2 an interpretation naming an unauthorized IRI is rejected", rejected(
        reply(interpretation=interpretation(path_bindings=[
            {"role": "charge", "path": [{"property_iri": stranger, "inverse": False}], "meaning": "m"}])),
        "invalid_interpretation"))
    check("D3 a target outside the candidates is rejected (unauthorized_target)", rejected(
        reply(target_iri=EX + "Elsewhere"), "unauthorized_target"))
    check("D4 a root declaring another target than the reply's is rejected (target_mismatch)", rejected(
        reply(target_iri=OTHER, interpretation=interpretation(target_iri=OTHER)), "target_mismatch"))
    check("D5 an implementation other than the planned one is rejected (strategy_mismatch)", rejected(
        reply(), "strategy_mismatch", implementation="SPARQL"))
    check("D6 an implementation outside CORE/SPARQL is rejected", rejected(reply(implementation="OWL"),
                                                                          "invalid_schema"))
    check("D7 the corrector's fixed target refuses another candidate", rejected(
        reply(target_iri=OTHER, artifact=CORE_TURTLE.replace(f"<{SAMPLE}>", f"<{OTHER}>"),
              interpretation=interpretation(target_iri=OTHER), change_summary="c"),
        "unauthorized_target", implementation="CORE", extra=("change_summary",), targets={SAMPLE: TARGETS[SAMPLE]}))


# -- E: FAILED ------------------------------------------------------------------------------------------------------

def group_e():
    for reason in GENERATION_FAILURES:
        value, error = parse(reply("FAILED", reason_code=reason))
        check(f"E1 FAILED {reason} is a legitimate decision", error is None and value["status"] == "FAILED"
              and value["reason_code"] == reason)
    check("E2 an unknown reason is rejected", rejected(reply("FAILED", reason_code="too_hard"), "invalid_schema"))
    check("E3 the corrector cannot answer no_suitable_target", rejected(
        reply("FAILED", reason_code="no_suitable_target"), "invalid_schema",
        failures=tuple(r for r in GENERATION_FAILURES if r != "no_suitable_target")))
    check("E4 a FAILED reply with GENERATED fields is rejected", rejected(
        {**reply("FAILED"), "artifact": CORE_TURTLE}, "invalid_schema"))


# -- F: one retry can repair it --------------------------------------------------------------------------------------

class Script:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def invoke(self, messages):
        self.calls.append(list(messages))
        if not self.replies:
            raise AssertionError("an unscripted model call")
        return AIMessage(content=json.dumps(self.replies.pop(0)))


def group_f():
    form = getattr(ir_free, "INTERPRETATION_FORM", None)
    _, error = parse(reply(interpretation=interpretation(**OBSERVED_FIRST)))
    check("F1 an interpretation rejection names the whole interpretation form", lambda: (
        error["type"] == "invalid_interpretation" and json.dumps(form) in error["message"]))
    _, error = parse(reply(interpretation=interpretation(**OBSERVED_RETRY)))
    check("F2 ... also when only the entries of a list are wrong (type/value keys)", lambda: (
        json.dumps(form) in error["message"] and "kind" in error["message"]))
    check("F3 every problem of the observed first-reply shape is reported at once", lambda: all(
        field in error["message"] for field in ("quantification", "existence_conditions")) and all(
        field in parse(reply(interpretation=interpretation(**OBSERVED_FIRST)))[1]["message"]
        for field in ("path_bindings[0]", "quantification", "existence_conditions", "equality_semantics",
                      "vacuity_semantics", "implementation_notes")))
    _, error = parse(reply(artifact="<not turtle", interpretation=interpretation(**OBSERVED_FIRST)))
    check("F4 an unreadable artifact and a malformed interpretation are reported together (one retry fixes both)",
          lambda: error["type"] == "invalid_turtle" and "not Turtle" in error["message"]
          and "quantification" in error["message"])
    _, error = parse(reply(supporting_fact_ids=["C1.F9"], interpretation=interpretation(**OBSERVED_RETRY)))
    check("F5 an unknown fact and a malformed interpretation are reported together",
          lambda: "C1.F9" in error["message"] and "quantification" in error["message"])
    check("F6 a rejection that is not about the interpretation does not carry the form", lambda: json.dumps(form)
          not in parse(reply(target_iri=EX + "Elsewhere"))[1]["message"])

    # Through the real prompt, payload rendering and reply loop (``_IrFreeModelCalls._ask`` -> ``ask``).
    model = Script(reply(interpretation=interpretation(**OBSERVED_FIRST)), reply())
    agent = IrFreeGeneratorAgent(model)
    flight = preflight()
    value, error, trace = agent._ask({"constraint_id": "C1"}, flight)
    retry = model.calls[1][-1].content if len(model.calls) > 1 else ""
    check("F7 a repaired retry is accepted: two calls, GENERATED", error is None and value["status"] == "GENERATED"
          and len(model.calls) == 2 and trace["attempt_count"] == 2
          and trace["preflight_codes"] == ["invalid_interpretation"])
    check("F8 the retry message carries the problems and the whole form", lambda: (
        "could not be used" in retry and json.dumps(form) in retry))
    check("F9 the retry keeps the original conversation (system, payload, the rejected reply)",
          len(model.calls[1]) == len(model.calls[0]) + 2)
    model = Script(reply(interpretation=interpretation(**OBSERVED_FIRST)),
                   reply(interpretation=interpretation(**OBSERVED_RETRY)))
    value, error, trace = IrFreeGeneratorAgent(model)._ask({"constraint_id": "C1"}, preflight())
    check("F10 a second malformed reply ends the decision: no third call, invalid_interpretation",
          value is None and error["type"] == "invalid_interpretation" and len(model.calls) == 2
          and trace["preflight_codes"] == ["invalid_interpretation", "invalid_interpretation"])
    model = Script(reply(interpretation=interpretation(**OBSERVED_RETRY), change_summary="c"),
                   reply(change_summary="fixed the bound"))
    corrector = IrFreeCorrectorAgent(model)
    value, error, trace = corrector._ask({"constraint_id": "C1"}, preflight(implementation="CORE",
                                                                           extra=("change_summary",)))
    check("F11 the corrector's reply loop repairs its interpretation the same way",
          error is None and value["change_summary"] == "fixed the bound" and len(model.calls) == 2
          and json.dumps(form) in model.calls[1][-1].content)
    check("F12 the corrector is sent the correct prompt with the form",
          lambda: json.dumps(form) in json.dumps(model.calls[0][0].content).replace('\\"', '"')
          or written_form(model.calls[0][0].content) == form)
    repair = ir_free.INTERPRETATION_REPAIR
    check("F13 the repair describes the reply's \"interpretation\" value and asks for the whole reply again, not the "
          "interpretation alone (pilot r1, pilot-S5: the retry answered with the interpretation object only)",
          lambda: repair.startswith('The reply\'s "interpretation" value must be')
          and "not the interpretation alone" in repair and "status" in repair)


# -- G: the standard query vocabulary in the interpretation ---------------------------------------------------------

def group_g():
    types = {"role": "part_type", "path": [{"property_iri": PART, "inverse": False},
                                           {"property_iri": RDF_TYPE, "inverse": False}], "meaning": "the part's types"}
    value = interpretation(semantic_summary="No part of a Sample is an Other.",
                           path_bindings=[{"role": "part", "path": [{"property_iri": PART, "inverse": False}],
                                           "meaning": "its parts"}, types],
                           quantification=[{"role": "part", "kind": "FORALL", "n": None, "detail": None}],
                           existence_conditions=[])
    check("G1 a binding over rdf:type (granted, written in the query) is accepted", accepted(reply(
        implementation="SPARQL", artifact=TYPE_QUERY, interpretation=value)))
    core = (f"<{ROOT}> a sh:NodeShape ; sh:targetClass <{SAMPLE}> ; sh:property <{ROOT}-t> .\n"
            f"<{ROOT}-t> a sh:PropertyShape ; sh:path <{RDF_TYPE}> ; sh:minCount 1 .")
    check("G2 ... and over rdf:type as a Core sh:path", accepted(reply(artifact=core, interpretation=interpretation(
        path_bindings=[{"role": "types", "path": [{"property_iri": RDF_TYPE, "inverse": False}], "meaning": "m"}],
        quantification=[{"role": "types", "kind": "AT_LEAST_N", "n": 1, "detail": None}],
        existence_conditions=[{"role": "types", "requirement": "MUST_EXIST", "detail": None}],
        vacuity_semantics={"kind": "NO_VALUE_VIOLATES", "detail": None}))))
    check("G3 a granted vocabulary IRI the artifact does not use is still refused", rejected(
        reply(implementation="SPARQL", artifact=SPARQL_QUERY, interpretation={**SPARQL_INTERPRETATION,
              "path_bindings": SPARQL_INTERPRETATION["path_bindings"] + [types]}), "invalid_interpretation"))
    label = (f"<{ROOT}> a sh:NodeShape ; sh:targetClass <{SAMPLE}> ; sh:property <{ROOT}-l> .\n"
             f"<{ROOT}-l> a sh:PropertyShape ; sh:path <{RDFS_LABEL}> ; sh:maxCount 1 .")
    check("G4 rdfs:label, not granted by the authority, stays refused in the interpretation", rejected(
        reply(artifact=label, interpretation=interpretation(path_bindings=[
            {"role": "charge", "path": [{"property_iri": RDFS_LABEL, "inverse": False}], "meaning": "m"}])),
        "invalid_interpretation"))
    value, _ = parse(reply(implementation="SPARQL", artifact=TYPE_QUERY, interpretation=interpretation(
        semantic_summary="s", path_bindings=[types], quantification=[{"role": "part_type", "kind": "FORALL",
                                                                       "n": None, "detail": None}],
        existence_conditions=[])))
    check("G5 used_iris stay the artifact's domain IRIs (the validator's used_iris_consistent is unchanged)",
          value and value["used_iris"] == sorted({SAMPLE, PART, OTHER}) and RDF_TYPE not in value["used_iris"])


# -- H: scope ---------------------------------------------------------------------------------------------------

# The freeze 2359073's Direct SPARQL Synthesizer prompt and interpretation vocabulary (sha256 of sorted JSON).
DIRECT_SPARQL_PROMPT_FREEZE_SHA256 = "f107afe19ec086db171db3b8394333e07f6f663ea4abaec249f318d83fc0f2d1"
FREEZE_VOCABULARY_SHA256 = "1a013acd8e2bf6d88c56dc835966b2ad875383fdd418a15e83eb5116333d92e0"


def group_h():
    direct = (PROMPTS_DIR / "generation/direct_sparql_synthesizer.json").read_bytes()
    check("H1 the Direct SPARQL Synthesizer prompt (full) is the freeze's", hashlib.sha256(direct).hexdigest()
          == DIRECT_SPARQL_PROMPT_FREEZE_SHA256)
    check("H2 the interpretation vocabulary sent to the Direct synthesizer is unchanged", hashlib.sha256(json.dumps(
        INTERPRETATION_VOCABULARY, sort_keys=True).encode()).hexdigest() == FREEZE_VOCABULARY_SHA256)

GROUPS = {"A": group_a, "B": group_b, "C": group_c, "D": group_d, "E": group_e, "F": group_f, "G": group_g,
          "H": group_h}


def main(argv):
    for name, group in GROUPS.items():
        check(f"{name}0 group {name} runs", lambda grp=group: grp() is None)
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
