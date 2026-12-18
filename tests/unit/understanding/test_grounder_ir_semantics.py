"""A semantic regression suite for Semantic Grounder -> structured Semantic IR.

    python tests/unit/understanding/test_grounder_ir_semantics.py                  # the suite
    python tests/unit/understanding/test_grounder_ir_semantics.py --census out.json  # also write the failure census (machine-readable)

Model-free and offline. Two layers, kept apart on purpose:

1. Contract (``grounder_ir_cases.SYNTHETIC``): a scripted Grounder reply goes through today's reader
   (``ground_constraint`` over a real ``ConstraintGroundingInput``); the materialized IR must be exactly the one
   expected (or the reply refused with the expected error), and valid under the IR contract. The same reply is
   then judged by the semantic oracle (``grounder_ir_oracle``) against the hand-authored meaning, with the expected
   first divergence. Contract checks must be green; a reply the oracle rejects is a *documented* divergence (N for a
   construct the Grounder contract cannot emit), never a red suite.
2. Quality (``grounder_ir_cases.HISTORICAL``): the persisted final Grounder attempt of 28 constraints
   (``grounder_ir_history``, verbatim) against the hand-authored oracle. The suite asserts the classification under
   the contract (prompt /5: what measured, kept as the "before") and under the contract
   (prompt /6: the same outputs, now judged against a contract that can emit more — "contract now capable", never a
   claim about what a model would produce). The persisted final replies are also reparsed through today's reader (no
   model): which old outputs the reader newly accepts, newly rejects or normalizes differently.

moved layer 1 deliberately: ``grounder_ir_cases.`` records, case by case, the reader behaviour
and diagnosis (and why); the oracle meanings never change.

Then: the oracle's own tables against production, normalization, mutation checks proving the oracle detects
meaningful IR mistakes, and leakage (production never reads the oracle, the history or a benchmark id).
"""
from tests.support.paths import ROOT as TEST_ROOT

import copy
import json
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

import tests.support.grounder_ir_oracle as oracle  # noqa: E402
from tests.support.grounder_ir_cases import EX, HISTORICAL, STEP12, SYNTHETIC  # noqa: E402
from tests.support.grounder_ir_cases import (  # noqa: E402
    AND, CLOSED, EVERY, IF, NOT, OR, XOR, card, cls, cmp, dt, grounded, has, iri, lit, nk, vin)
from tests.fixtures.model_responses.grounder_ir_history import HISTORY  # noqa: E402
from tests.support.target_selection import Model, configured, linking, pick, term  # noqa: E402

import text2shacl.understanding.grounding.grounder as grounder_module  # noqa: E402
from text2shacl.workflows import state# noqa: E402
from text2shacl.semantic_ir import models as semantic_ir# noqa: E402
from text2shacl.understanding.grounding.grounding_input import authorized_terms, build_constraint_grounding_input  # noqa: E402
from text2shacl.understanding.grounding.grounder import ground_constraint, grounding_evidence  # noqa: E402
from text2shacl.understanding.target_selection.result import constraint_target_selection  # noqa: E402
from text2shacl.understanding.target_selection.selector import select_target  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


class Script:
    """A model answering scripted replies in turn (a dict as JSON); never a real model."""

    def __init__(self, *replies, repeat=False):
        self.replies, self.calls, self.repeat = list(replies), 0, repeat

    def invoke(self, messages):
        self.calls += 1
        reply = self.replies.pop(0) if len(self.replies) > 1 or not self.repeat else self.replies[0]
        return reply if isinstance(reply, str) else json.dumps(reply)


def strip(value):
    """The IR without provenance annotations (exact structural comparison of what the reader materialized)."""
    if isinstance(value, dict):
        return {k: strip(v) for k, v in value.items() if k not in ("mention_ids", "mention_id", "supporting_fact_ids")}
    if isinstance(value, list):
        return [strip(v) for v in value]
    return value


# --- layer 1 fixtures --------------------------------------------------------------------------------------------

def synthetic_input(case):
    text = case["text"]
    terms = [term(t, kind, EX + local if local else None, types) for t, kind, local, types in case["terms"]]
    result = linking(text, *terms)
    requirement, scope_text = case["scope"] if case["scope"] else (text, None)
    if case["focus"] is None:
        selection = constraint_target_selection("C1", select_target(result, scope_text=text, model=Model(pick("T1"))))
        run_terms = []
    else:
        _, uri, kind = case["focus"]
        target = configured("target", uri)
        selection = constraint_target_selection("C1", select_target(
            result, scope_text=text, model=None, configured_terms=[target], configured_target_kind=kind))
        run_terms = [target]
    constraint = {"constraint_id": "C1", "source_requirement": requirement, "text": text,
                  "logical_operator": case["operator"]}
    if scope_text:
        start = requirement.index(scope_text)
        constraint["inherited_scope"] = {"text": scope_text, "span": {"start": start, "end": start + len(scope_text)}}
    return build_constraint_grounding_input(constraint=constraint, linking_result=result, target_selection=selection,
                                            configured_terms=run_terms)


def with_refs(reply, grounding_input):
    """``@name`` -> the A<n> ref the prompt shows for EX+name (authorized_terms order, one ref per URI)."""
    refs = {uri: f"A{n}" for n, uri in enumerate(dict.fromkeys(t["uri"] for t in authorized_terms(grounding_input)),
                                                 start=1)}

    def walk(value):
        if isinstance(value, dict):
            return {k: walk(v) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(v) for v in value]
        if isinstance(value, str) and value.startswith("@"):
            return refs[EX + value[1:]]
        return value
    return walk(reply)


def actual_of(execution):
    if execution.error:
        return {"status": "operational_failure", "error_type": execution.error["type"], "expression": None,
                "gaps": None}
    outcome = execution.outcome
    meaning = outcome["semantic_constraint"]
    return {"status": outcome["status"], "error_type": None,
            "expression": meaning["expression"] if meaning else None, "gaps": outcome.get("gaps")}


def case_input_of(grounding_input):
    constraint = grounding_input["constraint"]
    return {"text": constraint["text"], "source_requirement": constraint["source_requirement"],
            "logical_operator": constraint["logical_operator"],
            "authorized": sorted({t["uri"] for t in authorized_terms(grounding_input)}),
            "focus": grounding_input["target_selection"]["selection"]["target"]["uri"]}


def run_synthetic(case, reply=None):
    grounding_input = synthetic_input(case)
    model = Script(with_refs(reply or case["reply"], grounding_input), repeat=True)  # the retry gets the same reply
    execution = ground_constraint(grounding_input, model=model)
    return grounding_input, execution


# --- layer 2 fixtures (persisted payload -> an equivalent grounding input) -----------------------------------------

def _kind_of(types):
    if "class" in types:
        return "CLASS"
    return "PROPERTY" if set(types) & {"object_property", "datatype_property", "annotation_property",
                                       "rdf_property"} else "INDIVIDUAL"


def rebuild(payload):
    """A ConstraintGroundingInput whose authorized terms (URIs, order, hence A<n> refs), focus and constraint are the
    persisted payload's; None when the payload cannot be rebuilt that way (mentions and spans are re-placed)."""
    constraint = payload["constraint"]
    text = constraint["text"]
    items = [(m["mention_id"], term(m["text"], _kind_of(t.get("entity_types") or []), t["uri"],
                                    list(t.get("entity_types") or [])))
             for t in payload["authorized_terms"] for m in t.get("mentions") or []]
    items += [(u["mention_id"], term(u["text"], u["expected_kind"], None)) for u in
              payload.get("unresolved_mentions") or []]
    items.sort(key=lambda item: int(item[0].split(".M")[1]))
    seen, terms = Counter(), []
    for _, item in items:
        terms.append(dict(item, occurrence=seen[item["text"]]))
        seen[item["text"]] += 1
    try:
        result = linking(text, *terms, cid=constraint["constraint_id"])
    except ValueError:
        return None
    focus = payload["focus"]
    record = {"constraint_id": constraint["constraint_id"], "source_requirement": constraint["source_requirement"],
              "text": text, "logical_operator": constraint["logical_operator"]}
    if focus["kind"] == "CLASS":
        selection = None
        for n in range(1, 12):
            try:
                found = select_target(result, scope_text=text, model=Model(pick(f"T{n}")))
            except Exception:
                break
            if (found.selection.get("target") or {}).get("uri") == focus["uri"]:
                selection = constraint_target_selection(constraint["constraint_id"], found)
                break
        if selection is None:
            return None
        run_terms = []
    else:
        target = configured("target", focus["uri"])
        selection = constraint_target_selection(constraint["constraint_id"], select_target(
            result, scope_text=text, model=None, configured_terms=[target], configured_target_kind=focus["kind"]))
        run_terms = [target]
    grounding_input = build_constraint_grounding_input(constraint=record, linking_result=result,
                                                       target_selection=selection, configured_terms=run_terms)
    if list(dict.fromkeys(t["uri"] for t in authorized_terms(grounding_input))) != \
            [t["uri"] for t in payload["authorized_terms"]]:
        return None
    return grounding_input


def evidence_of(payload):
    evidence = payload.get("evidence") or {"entities": [], "facts": []}
    refs = {e["ref"]: e["iri"] for e in evidence["entities"]}
    entities = [{"iri": e["iri"], "qname": e["qname"], "kind": e["kind"],
                 "labels": [{"value": v, "language": None} for v in e["labels"]],
                 "comments": [{"value": v, "language": None} for v in e.get("comments") or []], "definitions": []}
                for e in evidence["entities"]]
    facts = [{"fact_id": f["fact_id"], "kind": f["kind"], "subject": refs.get(f["subject"], f["subject"]),
              "predicate": None, "object": refs.get(f["object"], f["object"]) if f.get("object") else None,
              "expression": f.get("expression"), **({"value": f["value"]} if "value" in f else {})}
             for f in evidence["facts"]]
    return grounding_evidence({"entities": entities, "facts": facts})


def historical_actual(entry):
    output = entry["output"]
    if entry["outcome"] == "operational_failure":
        return {"status": "operational_failure", "error_type": (entry["error"] or {}).get("type"), "expression": None,
                "gaps": None}
    return {"status": output["status"], "error_type": None, "expression": output["expression"],
            "gaps": output["gaps"]}


def historical_input(entry):
    payload = entry["payload"]
    constraint = payload["constraint"]
    return {"text": constraint["text"], "source_requirement": constraint["source_requirement"],
            "logical_operator": constraint["logical_operator"],
            "authorized": sorted({t["uri"] for t in payload["authorized_terms"]}), "focus": payload["focus"]["uri"]}


# --- checks ------------------------------------------------------------------------------------------------------

def contract_table_checks():
    kinds = set(grounder_module.MODEL_KINDS)
    check("oracle table: the Grounder kinds are the reader's model-emittable kinds (all IR kinds but the "
          "DIRECT-only COMPLEX_CONDITION)", kinds == set(oracle.GROUNDER_KINDS_STEP12)
          and kinds == set(grounder_module._KIND_KEYS) - {"COMPLEX_CONDITION"})
    check("oracle table: ten value datatypes (the IR's); literals keep their six",
          set(grounder_module.VALUE_DATATYPE_NAMES) == set(oracle.GROUNDER_DATATYPES_STEP12)
          == set(state.VALUE_DATATYPE_NAMES)
          and set(grounder_module.DATATYPE_NAMES) == set(oracle.GROUNDER_DATATYPES_STEP11) == set(state.DATATYPE_NAMES))
    check("oracle table: a VALUE_TYPE reply carries class, datatype or node_kind",
          grounder_module._KIND_KEYS["VALUE_TYPE"] == ({"path"}, {"class", "datatype", "node_kind"})
          and oracle.GROUNDER_VALUE_KINDS_STEP12 == {"CLASS", "DATATYPE", "NODE_KIND"})
    check("oracle table: the root an EXPLICIT operator demands is the reader's (_REQUIRED_ROOT); None demands none",
          grounder_module._REQUIRED_ROOT == oracle.REQUIRED_ROOT and not oracle.CONTRACTS["step12"]["root_lock_none"])
    step10 = set(semantic_ir.IR_KINDS) - {"COMPLEX_CONDITION"}
    check("closes the kind gap: every IR kind is model-emittable",
          step10 - oracle.GROUNDER_KINDS_STEP12 == set() and step10 - oracle.GROUNDER_KINDS_STEP11
          == {"EVERY_VALUE", "CLOSED"})
    check("closes the value gap: NODE_KIND and FLOAT/DOUBLE/ANY_URI/LANG_STRING (recorded as the "
          "gap)", set(semantic_ir.VALUE_KINDS) - oracle.GROUNDER_VALUE_KINDS_STEP12 == set()
          and set(semantic_ir.VALUE_KINDS) - oracle.GROUNDER_VALUE_KINDS_STEP11 == {"NODE_KIND"}
          and set(state.VALUE_DATATYPE_NAMES) - oracle.GROUNDER_DATATYPES_STEP11 == {"FLOAT", "DOUBLE", "ANY_URI",
                                                                                     "LANG_STRING"})
    prompt = grounder_module.SEMANTIC_GROUNDER_INSTRUCTIONS
    check("the prompt names NODE_KIND (node_kind), CLOSED, EVERY_VALUE and the new datatypes",
          all(word in prompt for word in ("node_kind", "CLOSED", "EVERY_VALUE", "LANG_STRING", "ANY_URI", "FLOAT",
                                          "DOUBLE")))
    check("the prompt no longer prescribes the existence presupposition (the source of dbpedia-6's extra min_count)",
          "AND of CARDINALITY min_count 1 and the predicate" not in " ".join(prompt.split()))


def normalization_checks():
    a, b = AND(card(EX + "p", 1, 1), dt(EX + "p", "STRING")), AND(dt(EX + "p", "STRING"), card(EX + "p", 1),
                                                                  card(EX + "p", None, 1))
    check("normalization: AND order and the split of a two-bound CARDINALITY are irrelevant",
          oracle.semantically_equal(a, b))
    check("normalization: nested ANDs flatten", oracle.semantically_equal(AND(AND(card(EX + "p", 1)), dt(EX + "p", "STRING")),
                                                                         AND(card(EX + "p", 1), dt(EX + "p", "STRING"))))
    keyed = json.loads(json.dumps(a, sort_keys=True))
    check("normalization: JSON key order is irrelevant", oracle.semantically_equal(a, keyed))
    annotated = copy.deepcopy(a)
    annotated["mention_ids"] = ["C1.M2"]
    annotated["operands"][0]["path"]["steps"][0]["mention_id"] = "C1.M9"
    check("normalization: provenance annotations are not meaning", oracle.semantically_equal(a, annotated))
    check("normalization: OR / XOR operands and VALUE_IN members are sets",
          oracle.semantically_equal(OR(card(EX + "a", 1), card(EX + "b", 1)), OR(card(EX + "b", 1), card(EX + "a", 1)))
          and oracle.semantically_equal(vin(EX + "s", lit("x", "STRING"), lit("y", "STRING")),
                                        vin(EX + "s", lit("y", "STRING"), lit("x", "STRING"))))
    check("normalization: a number compares by value within its datatype, never across datatypes",
          oracle.semantically_equal(cmp(EX + "r", ">=", "5", "DECIMAL"), cmp(EX + "r", ">=", "5.0", "DECIMAL"))
          and not oracle.semantically_equal(cmp(EX + "r", ">=", "5"), cmp(EX + "r", ">=", "5", "DECIMAL")))
    check("normalization keeps min_count 0 (vacuous, but reportable as K)",
          not oracle.semantically_equal(card(EX + "p", None, 1), card(EX + "p", 0, 1)))
    check("normalization keeps IF_THEN as such (never OR(NOT a, b))",
          not oracle.semantically_equal(IF(card(EX + "a", 1), card(EX + "b", 1)),
                                        OR(NOT(card(EX + "a", 1)), card(EX + "b", 1))))


def layer1_checks(rows):
    families = Counter()
    for case in SYNTHETIC:
        moved = STEP12.get(case["id"]) or {}
        grounding_input, execution = run_synthetic(case, moved.get("reply"))
        actual = actual_of(execution)
        reader = moved.get("reader", case["reader"])
        if reader == "oracle":
            reader = {"ir": case["oracle"]["ir"]}
        if "error" in reader:
            ok = actual["status"] == "operational_failure" and actual["error_type"] == reader["error"]
            what = f"refused ({reader['error']})"
        elif "ir" in reader:
            ok = actual["status"] == "GROUNDED" and strip(actual["expression"]) == strip(reader["ir"])
            if ok:
                semantic_ir.validate_semantic_expression(actual["expression"])
            what = "the expected IR"
        else:
            ok = actual["status"] == reader["status"]
            what = reader["status"]
        check(f"layer 1 reader [{case['family']}] {case['id']}: {what}", ok)
        for form in oracle.expected_forms(case["oracle"]):
            if form is not None:
                semantic_ir.validate_semantic_expression(form)  # every oracle IR is well-formed IR
        diagnosis = moved["diagnosis"] if moved else case["diagnosis"]
        found = oracle.first_divergence(case["oracle"], actual, case_input_of(grounding_input))
        check(f"layer 1 oracle [{case['family']}] {case['id']}: first divergence {diagnosis}" + (f" (recorded: {case['diagnosis']})" if moved else ''), found == diagnosis)
        families[case["family"]] += 1
        rows.append({**oracle.census_row(case["id"], case["oracle"], actual, case_input_of(grounding_input),
                                         ["layer1", case["family"], *case["tags"]]), "layer": 1})
    required = {"cardinality", "datatype", "class", "nodeKind", "hasValue", "in", "pattern", "length", "numeric",
                "AND", "OR", "XOR", "NOT", "closed", "EVERY_VALUE", "path", "IF_THEN", "DIRECT", "gap",
                "authorization", "target", "scope"}
    check(f"layer 1 covers every required family ({len(families)} families, {sum(families.values())} cases)",
          required <= set(families))


def reparse(entry):
    """What today's reader makes of the persisted FINAL reply of a historical step: the same reply for the
    retry (the model is not asked again; no model call). None when the payload cannot be rebuilt."""
    if any(r["retry_kind"] == "context_response" for r in entry["replies"]):
        return None
    grounding_input = rebuild(entry["payload"])
    if grounding_input is None:
        return None
    final = entry["replies"][-1]["reply"]
    execution = ground_constraint(grounding_input, model=Script(final, repeat=True),
                                  evidence=evidence_of(entry["payload"]),
                                  final_attempt=bool(entry["final_context_attempt"]))
    return actual_of(execution)


def reparse_class(recorded, now):
    """How the reader treats an old output: same, normalized (same status, another IR), newly_rejected,
    newly_accepted, or status_changed."""
    if now["status"] == "operational_failure":
        return "same" if recorded["status"] == "operational_failure" else "newly_rejected"
    if recorded["status"] == "operational_failure":
        return "newly_accepted"
    if now["status"] != recorded["status"]:
        return "status_changed"
    return "same" if strip(now["expression"]) == strip(recorded["expression"]) else "normalized"


def layer2_checks(rows):
    check("layer 2: every historical oracle has its verbatim persisted step, and no step is unjudged",
          set(HISTORICAL) == set(HISTORY))
    for key, judged in HISTORICAL.items():
        entry = HISTORY[key]
        for form in oracle.expected_forms(judged["oracle"]):
            if form is not None:
                semantic_ir.validate_semantic_expression(form)
        actual = historical_actual(entry)
        found = oracle.first_divergence(judged["oracle"], actual, historical_input(entry), "step11")
        check(f"layer 2 [{key}] persisted{entry['outcome']}: first divergence{judged['diagnosis']} (contract)",
              found == judged["diagnosis"])
        rows.append({**oracle.census_row(key, judged["oracle"], actual, historical_input(entry),
                                         ["layer2", *judged["tags"]], contract="step11"), "layer": 2,
                     "ground_steps": entry["ground_steps"], "first_outcome": entry["first_outcome"]})
        rows.append({**oracle.census_row(key, judged["oracle"], actual, historical_input(entry),
                                         ["layer2", *judged["tags"]], contract="step12"), "layer": "2-step12",
                     "ground_steps": entry["ground_steps"], "first_outcome": entry["first_outcome"]})
        now = reparse(entry)
        if now is not None:
            rows.append({**oracle.census_row(key, judged["oracle"], now, historical_input(entry),
                                             ["layer2", "reparse", *judged["tags"]], contract="step12"),
                         "layer": "2-reparse", "reparse": reparse_class(actual, now)})
    reparsed = {r["case_id"]: r for r in rows if r["layer"] == "2-reparse"}
    print("     reparse:", json.dumps({k: (r["reparse"], r["actual_status"], r["actual_error"])
                                     for k, r in sorted(reparsed.items())}))
    check(f"layer 2 reparse: the persisted final replies rebuildable through today's reader ({len(reparsed)}), each "
          f"classified (no model)", len(reparsed) >= 20)
    classes = dict(Counter(r["reparse"] for r in reparsed.values()))
    check('layer 2 reparse, pinned: how the reader treats the old final replies ' + json.dumps(dict(sorted(classes.items()))), classes == REPARSE_CLASSES)
    for key, wanted in REPARSE_EXPECTED.items():
        row = reparsed.get(key) or {}
        got = row.get("actual_error") or row.get("actual_status")
        check(f"layer 2 reparse [{key}]: {wanted}", got == wanted)


# The classification recorded (a characterization of the contract: the "before").
HISTORICAL_FIRST_DIVERGENCE = {None: 6, "N": 11, "A": 3, "O": 2, "D": 2, "K": 3, "C": 1}
# The same 28 persisted outputs judged against the contract ("contract now capable": 8 of 11 N cases are no
# longer contract gaps; their next divergence is the old output's own mistake, which no model rerun is claimed to fix).
HISTORICAL_FIRST_DIVERGENCE_STEP12 = {None: 6, "N": 3, "A": 6, "L": 2, "G": 1, "B": 1, "J": 1, "O": 2, "D": 2,
                                      "K": 3, "C": 1}
# The persisted final replies reparsed by the reader (deterministic; see reparse_class).
REPARSE_CLASSES = {"newly_rejected": 12, "normalized": 3, "same": 11, "status_changed": 1}
# Key cases: what the reader makes of the old final reply (its status, or its error type).
REPARSE_EXPECTED = {
    "dbpedia-6/C1": "unstated_semantics",     # the existence presupposition (min_count 1) is refused
    "chemrof-13/C1": "unstated_semantics",    # C2's INTEGER (a sibling's datatype) is refused
    # Its focus was dcat:Dataset (the condition's own class mention, chosen as target): the class is focus authority
    # only, so the meaning that reused it as sh:class is refused — a target-selection error now surfaced.
    "dcat-16/C2": "unauthorized_term",
    "chemrof-58/C7": "invalid_path",          # ^inchi_string on its SUBJECTS_OF focus is refused
    "chemrof-73/C11": "invalid_path",         # ^p/p on its SUBJECTS_OF focus is refused
    "chemrof-73/C12": "NO_CONSTRAINT",        # the lone min_count 0 is no artifact
    "snik-7/C9": "GROUNDED",                  # 0..0 canonicalized to max_count 0
    "chemrof-15/C13": "GROUNDED",             # 0..1 canonicalized to max_count 1
    "invoice-53/C1": "GROUNDED",              # the OR, unchanged
}


def census_checks(rows):
    layer2 = [r for r in rows if r["layer"] == 2]
    counts = Counter(r["first_divergence"] for r in layer2)
    check(f'census (contract, the before): historical first divergences{dict(sorted(counts.items(), key=str))}',
          dict(counts) == HISTORICAL_FIRST_DIVERGENCE)
    metrics = quality_metrics(layer2)
    print("     metrics (recorded contract):", json.dumps(metrics))
    check("census metrics (historical, contract): 28 cases (24 expected GROUNDED, 2 SEMANTIC_GAP, 1 DIRECT, "
          "1 NO_CONSTRAINT); 18 right status, 6 fully right, 6 partial, 3 wrong status, 8 vacuous, 11 contract-blocked",
          {k: metrics.get(k, 0) for k in ("cases", "expected_grounded", "expected_semantic_gap",
                                           "expected_direct_synthesis_required", "expected_no_constraint",
                                           "correct_status", "correct_full", "partial", "wrong_status", "vacuous",
                                           "contract_blocked")}
          == {"cases": 28, "expected_grounded": 24, "expected_semantic_gap": 2,
              "expected_direct_synthesis_required": 1, "expected_no_constraint": 1, "correct_status": 18,
              "correct_full": 6, "partial": 6, "wrong_status": 3, "vacuous": 8, "contract_blocked": 11})
    check("census: 11 of 28 historical divergences are contract gaps (N) under the contract", counts["N"] == 11)
    after = [r for r in rows if r["layer"] == "2-step12"]
    counts12 = Counter(r["first_divergence"] for r in after)
    print("     metrics (current contract, same outputs):", json.dumps(quality_metrics(after)))
    check(f'census (contract, the same outputs): first divergences{dict(sorted(counts12.items(), key=str))}',
          dict(counts12) == HISTORICAL_FIRST_DIVERGENCE_STEP12)
    check("census: contract gaps 11 -> 3 (the explicit IF_THEN roots of invoice-50/52 and dbpedia-4's unwritten 0)",
          sorted(r["case_id"] for r in after if "N" in r["divergences"])
          == ["dbpedia-4/C1", "invoice-50/C1", "invoice-52/C1"])
    reparsed = [r for r in rows if r["layer"] == "2-reparse"]
    print("     metrics (current reader, old final replies reparsed):", json.dumps(quality_metrics(reparsed)))
    check("census rows are machine-readable (case_id, contract, statuses, IRs, first divergence, tags)",
          all({"case_id", "expected_status", "actual_status", "expected_ir", "actual_ir", "first_divergence",
               "tags"} <= set(r) for r in rows) and json.loads(json.dumps(rows, default=str)))


def quality_metrics(rows):
    """Definitions: ``correct_status`` actual status == expected (NO_CONSTRAINT counts GROUNDED); ``correct_full``
    no divergence at all; ``partial`` both GROUNDED, not equal, sharing at least one expected conjunct;
    ``wrong_status`` first divergence A; ``schema_failure`` L; ``operational`` M; ``unauthorized`` F;
    ``vacuous`` the actual IR holds a min_count 0; ``contract_blocked`` the expected IR needs a construct or rule the
    Grounder contract lacks (N anywhere)."""
    out = Counter(cases=len(rows))
    for r in rows:
        expected, actual = r["expected_status"], r["actual_status"]
        out["expected_" + expected.lower()] += 1
        out["correct_status"] += actual == expected or (expected == oracle.NO_CONSTRAINT and actual == "GROUNDED")
        out["correct_full"] += r["first_divergence"] is None
        if expected == actual == "GROUNDED" and r["first_divergence"] is not None and r["expected_ir"]:
            out["partial"] += bool(oracle.nf(r["expected_ir"]) & oracle.nf(r["actual_ir"]))
        out["wrong_status"] += r["first_divergence"] == "A"
        out["schema_failure"] += "L" in r["divergences"]
        out["operational"] += "M" in r["divergences"]
        out["unauthorized"] += "F" in r["divergences"]
        out["vacuous"] += oracle.is_vacuous(r["actual_ir"])
        out["contract_blocked"] += "N" in r["divergences"]
    return dict(out)


def mutation_checks():
    P, Q, R = EX + "p", EX + "q", EX + "r"

    def diverge(expected, mutated):
        return oracle.first_divergence(grounded(expected), {"status": "GROUNDED", "expression": mutated},
                                       {"text": "", "logical_operator": None, "authorized": [], "focus": EX + "Focus"})

    def code(expected, mutated):
        found = oracle.compare_sets(oracle.nf(expected), oracle.nf(mutated), EX + "Focus")
        return min((c for c, _ in found), key=oracle.PRIORITY.index) if found else None

    mutations = [
        ("maxCount changed to minCount", card(P, None, 1), card(P, 1), "H"),
        ("inclusive bound changed to exclusive", cmp(P, ">=", "1"), cmp(P, ">", "1"), "H"),
        ("datatype changed to class", dt(P, "STRING"), cls(P, EX + "String"), "G"),
        ("nodeKind changed to datatype", nk(P, "IRI"), dt(P, "ANY_URI"), "G"),
        ("OR flattened to AND", OR(card(P, 1), card(Q, 1)), AND(card(P, 1), card(Q, 1)), "J"),
        ("NOT removed", NOT(has(P, iri(EX + "x"))), has(P, iri(EX + "x")), "J"),
        ("path order swapped", dt((P, Q), "STRING"), dt((Q, P), "STRING"), "D"),
        ("literal converted to IRI", has(P, lit("approved", "STRING")), has(P, iri(EX + "approved")), "E"),
        ("threshold changed", card(P, 100), card(P, 10), "I"),
        ("CLOSED degraded to maxCount 0", CLOSED([P, Q]), card(R, None, 0), "J"),
        ("EVERY_VALUE flattened", EVERY(P, OR(dt(None, "DATE"), dt(None, "DATETIME"))),
         OR(dt(P, "DATE"), dt(P, "DATETIME")), "J"),
        ("IF_THEN read as AND", IF(card(P, 1), card(Q, 1)), AND(card(P, 1), card(Q, 1)), "J"),
        ("XOR read as OR", XOR(card(P, 1), card(Q, 1)), OR(card(P, 1), card(Q, 1)), "J"),
        ("inverse direction lost", card("^" + P, 1), card(P, 1), "D"),
        ("integer literal typed decimal", cmp(P, "<=", "5"), cmp(P, "<=", "5", "DECIMAL"), "I"),
        ("enumeration member changed", vin(P, lit("a", "STRING"), lit("b", "STRING")),
         vin(P, lit("a", "STRING"), lit("c", "STRING")), "I"),
        ("class value changed", cls(P, EX + "Person"), cls(P, EX + "Agent"), "G"),
        ("upper bound dropped", AND(cmp(P, ">=", "1"), cmp(P, "<=", "5")), cmp(P, ">=", "1"), "B"),
        ("min_count 0 added", card(P, None, 1), card(P, 0, 1), "K"),
        ("OR operand changed", OR(card(P, 1), card(Q, 1)), OR(card(P, 1), card(R, 1)), "D"),
    ]
    for name, expected, mutated, wanted in mutations:
        found = code(expected, mutated)
        check(f"mutation detected: {name} -> {wanted}", found == wanted and diverge(expected, mutated) is not None)
    # outcome-level mutations
    focus = EX + "Focus"
    base = {"text": "", "logical_operator": None, "authorized": [], "focus": focus}
    check("mutation detected: an optional case accepting min_count 0 -> K",
          oracle.first_divergence({"status": oracle.NO_CONSTRAINT}, {"status": "GROUNDED",
                                                                       "expression": card(P, 0)}, base) == "K")
    check("mutation detected: DIRECT for a representable meaning -> A",
          oracle.first_divergence(grounded(card(P, None, 1)), {"status": "DIRECT_SYNTHESIS_REQUIRED"}, base) == "A")
    check("mutation detected: a GAP despite authorized evidence -> A",
          oracle.first_divergence(grounded(card(P, 1)), {"status": "SEMANTIC_GAP", "gaps": []}, base) == "A")
    check("mutation detected: the target URI used as a local condition term -> P",
          code(dt(P, "INTEGER"), AND(dt(P, "INTEGER"), cls(None, focus))) == "P")
    check("mutation detected: GROUNDED over a DIRECT-only meaning (over-grounding) -> A",
          oracle.first_divergence({"status": "DIRECT_SYNTHESIS_REQUIRED"}, {"status": "GROUNDED",
                                                                              "expression": card(P, 1)}, base) == "A")
    check("mutation detected: a gap on the wrong mention -> E",
          oracle.first_divergence({"status": "SEMANTIC_GAP", "gaps": [{"kind": "MISSING_TERM", "mention_id": "C1.M2",
                                                                      "role": "property"}]},
                                  {"status": "SEMANTIC_GAP", "gaps": [{"kind": "MISSING_TERM", "mention_id": "C1.M3",
                                                                       "role": "property"}]}, base) == "E")
    check("mutation detected: a sibling constraint's meaning imported -> O",
          oracle.first_divergence(grounded(cls(P, EX + "D"), sibling_meanings=[card(P, 1, 1)]),
                                  {"status": "GROUNDED", "expression": AND(card(P, 1, 1), cls(P, EX + "D"))},
                                  base) == "O")
    check("no false alarm: the unmutated IRs are equal to themselves",
          all(oracle.semantically_equal(e, copy.deepcopy(e)) for _, e, _, _ in mutations))


def leakage_checks():
    names = ("grounder_ir_cases", "grounder_ir_oracle", "grounder_ir_history", "HISTORICAL", "census_row")
    case_ids = sorted({key.split("/")[0] for key in HISTORY})
    pattern = re.compile("|".join(re.escape(c) for c in case_ids))
    leaks = []
    for root, _, files in os.walk(os.path.join(REPO, "src")):
        for name in files:
            if name.endswith((".py", ".json", ".yaml", ".yml", ".txt", ".md")):
                text = open(os.path.join(root, name), encoding="utf-8", errors="replace").read()
                if any(n in text for n in names[:3]) or pattern.search(text):
                    leaks.append(os.path.relpath(os.path.join(root, name), REPO))
    check(f"leakage: src/ never names the oracle, the history or a historical benchmark id ({len(case_ids)} ids)",
          not leaks)
    if leaks:
        print("     leaks:", leaks)


def main(argv):
    rows = []
    contract_table_checks()
    normalization_checks()
    layer1_checks(rows)
    layer2_checks(rows)
    census_checks(rows)
    mutation_checks()
    leakage_checks()
    if "--census" in argv:
        path = argv[argv.index("--census") + 1]
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"rows": rows, "historical_metrics": quality_metrics([r for r in rows if r["layer"] == 2]),
                   "historical_metrics_step12": quality_metrics([r for r in rows if r["layer"] == "2-step12"]),
                   "historical_metrics_reparse": quality_metrics([r for r in rows if r["layer"] == "2-reparse"])},
                      handle, ensure_ascii=False, indent=1, default=sorted)
        print(f"     census written to {path}")
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
