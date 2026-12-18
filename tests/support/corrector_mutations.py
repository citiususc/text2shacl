"""The mutations: each reintroduces one way the Corrector could drift from implementation repair into
semantic ownership (or one way the checks around it could weaken), and ``test_corrector_implementation_repair`` must catch it — a
check of the named groups fails (or a group cannot run) while it is applied.

    MUTATIONS = [(name, groups, patch_factory),...]   # patch_factory() -> a context manager

Test-side only: production never reads this module. Every patch is undone on exit.
"""

import contextlib
from pathlib import Path
from unittest import mock

import text2shacl.generation.corrector as corrector_module
import text2shacl.composition.integrator as integrator_module
import text2shacl.generation.critic.validation as cv
import text2shacl.generation.sparql.inspection as inspection
import text2shacl.generation.direct_sparql.synthesis as synthesis
from text2shacl.workflows.full import workflow as system_module
from text2shacl.workflows.state import DATATYPE_IRIS
import tests.unit.generation.test_core_first_routing as routing

CorrectorAgent = corrector_module.CorrectorAgent
System = system_module.FullWorkflow
ORIGINAL = {"material": CorrectorAgent._material, "call": CorrectorAgent.__call__,
            "eligibility": cv.correction_eligibility, "is_approved": cv.is_approved,
            "build": corrector_module.build_sparql_artifact, "ask": corrector_module.ask,
            "read": synthesis.Preflight.read, "critic_cases": cv.execute_critic_cases,
            "integrate": integrator_module.integrate, "evidence": corrector_module.query_evidence,
            "constants": corrector_module.implementation_constants, "read_text": Path.read_text,
            "frozen": corrector_module._frozen_cases}
SIX_STANDARD = frozenset(synthesis.STANDARD_QUERY_IRIS - {"http://www.w3.org/2001/XMLSchema#anyURI"})


def attr(target, name, value):
    return lambda: mock.patch.object(target, name, value)


def several(*patches):
    def patch():
        stack = contextlib.ExitStack()
        for factory in patches:
            stack.enter_context(factory())
        return stack
    return patch


def both(name, value):
    """A critic_validation function replaced where the tests call it AND where the Corrector / system imported it."""
    return several(*(attr(module, name, value) for module in (cv, corrector_module, system_module)
                     if hasattr(module, name)))


def material_with(change):
    """``CorrectorAgent._material`` whose result ``change(state, material, critique)`` alters."""
    def _material(self, state, route, validation, critique, in_force=None):
        material = ORIGINAL["material"](self, state, route, validation, critique, in_force)
        return change(state, material, critique) if material else material
    return attr(CorrectorAgent, "_material", _material)


def payload_plus(**extra):
    def change(state, material, critique):
        return {**material, "payload": {**material["payload"], **{k: v(state, material, critique) if callable(v)
                                                                   else v for k, v in extra.items()}}}
    return material_with(change)


def call_plus(**extra):
    def __call__(self, state):
        return {**ORIGINAL["call"](self, state), **extra}
    return attr(CorrectorAgent, "__call__", __call__)


# --- the mutations' replacements ---------------------------------------------------------------------------------

def _structured_text(state, material, critique):
    return state["constraints"][0]["text"]


def _critic_detail(state, material, critique):
    return [r.get("detail") for r in (critique or {}).get("axis_reviews") or []]


def _other_target_build(constraint_id, target, *args, **kw):
    return ORIGINAL["build"](constraint_id, {**target, "iri": target["iri"] + "Other"}, *args, **kw)


def _direct_mode_build(constraint_id, target, query, generation_mode, *args, **kw):
    return ORIGINAL["build"](constraint_id, target, query, "COMPILED_SPARQL", *args, **kw)


def _feature_changed(state, material, critique):
    return "AGGREGATE" if material["payload"].get("admitted_direct_feature") else None


def _direct_oracle_repaired(validation, critique=None):
    if validation and validation.get("generation_mode") == "SYNTHESIZED_FROM_REQUIREMENT" \
            and validation.get("semantic_case_count") and validation.get("status") == "INVALID":
        return "UNSUPPORTED_REPAIR", "semantic_behavior_mismatch"
    return ORIGINAL["eligibility"](validation, critique)


def _compiled_repaired(validation, critique=None):
    if validation and validation.get("generation_mode") in ("COMPILED_CORE", "COMPILED_SPARQL") \
            and validation.get("status") == "INVALID":
        return "UNSUPPORTED_REPAIR", "semantic_behavior_mismatch"
    return ORIGINAL["eligibility"](validation, critique)


def _context_authorizes(*args, **kw):
    material = ORIGINAL["ir_correction"](*args, **kw)
    context = args[3]
    return {**material, "authorized": material["authorized"] | {e["iri"] for e in context["entities"]}}


def _best_effort(model, messages, check, *args, **kw):
    reply, error = ORIGINAL["ask"](model, messages, check, *args, **kw)
    if error and error["type"] not in synthesis.OPERATIONAL_ERRORS:
        return {"status": "CORRECTED", "query": check.original_query, "used_iris": [], "supporting_fact_ids": [],
                "addressed_issue_codes": [], "addressed_case_ids": [], "change_summary": "best effort",
                "interpretation_only": False}, None
    return reply, error


def _foreign_id_accepted(self, data):
    if isinstance(data, dict) and "constraint_id" in data:
        data = {**data, "constraint_id": self.constraint_id}
    return ORIGINAL["read"](self, data)


def _oracle_always_expected(cases, graph):
    conforms, results = ORIGINAL["execute"](cases, graph)
    return {c["case_id"]: c["expected_conforms"] for c in cases}, results


def _oracle_cases(keep):
    def generate(meaning, target):
        generated = ORIGINAL["cases"](meaning, target)
        return {**generated, "cases": [c for c in generated["cases"] if keep(c)]}
    return generate


def _frozen_all_pass(cases, graph, target, namespace):
    return [{**r, "passed": True} for r in ORIGINAL["critic_cases"](cases, graph, target, namespace)]


def _provenance_lost(state):
    result = ORIGINAL["integrate"](state)
    for entry in result["report"]["entries"]:
        entry["corrected"] = False
        entry["lineage"] = {**entry["lineage"], "corrected": False, "correction_count": 0}
    return result


def _counted_pristine(state):
    result = ORIGINAL["integrate"](state)
    result["report"]["corrected_constraints"] = 0
    result["report"]["corrections_approved"] = 0
    return result


def _evidence_any_number(**kw):
    evidence = ORIGINAL["evidence"](**kw)
    return {**evidence, "accounted_values": list(evidence["accounted_values"]) + [str(n) for n in range(0, 401)]}


def _invented_algorithm(grounding, texts=()):
    if ((grounding or {}).get("reason") or {}).get("feature") == "CHECK_DIGIT":
        return {"algorithm": "LUHN", "numbers": list(range(20)), "strings": ["^[0-9]+$"]}
    return ORIGINAL["constants"](grounding, texts)


def _constants_for_any_feature(grounding, texts=()):
    if (grounding or {}).get("status") == "DIRECT_SYNTHESIS_REQUIRED":
        return {"algorithm": "LUHN", "numbers": list(range(20)), "strings": ["^[0-9]+$"]}
    return ORIGINAL["constants"](grounding, texts)


def _with_case_prose(critique):
    prose = {r["case_id"]: r["description"] for r in critique["case_results"]}
    return [{**case, "description": prose[case["case_id"]]} for case in ORIGINAL["frozen"](critique)]


def _whole_request_texts(state, material, critique):
    return {**material, "texts": (state["request"].constraint, state["request"].domain_context)}


def _source_with(path_part, extra):
    def read_text(self, *args, **kw):
        text = ORIGINAL["read_text"](self, *args, **kw)
        return text + extra if path_part in str(self) else text
    return attr(Path, "read_text", read_text)


def _skip_revalidation(self, state, config):
    return {}


def _prologue_and_prefixes():
    import re
    select = re.compile(r"\s*(?:(?:PREFIX\s+\w*:\s*<[^>]*>|BASE\s*<[^>]*>)\s*)*SELECT\s+DISTINCT\s+\$this\s+WHERE\s*\{",
                        re.IGNORECASE)

    def inspect(query):
        found = inspection.inspect_sparql_query(query)
        return {**found, "prefixed_names": False}
    return several(attr(synthesis, "_SELECT", select), attr(synthesis, "inspect_sparql_query", inspect))


def _no_prefixed_check():
    def inspect(query):
        return {**inspection.inspect_sparql_query(query), "prefixed_names": False}
    return attr(synthesis, "inspect_sparql_query", inspect)()


def _repairs_gaps(self, state):
    found = dict(ORIGINAL_REPAIRABLE(self, state))
    failures = {f["constraint_id"] for f in state.get("constraint_execution_failures") or []
                if f.get("stage") == "PLANNING"}
    for cid in failures:
        if self._spent(state, cid) < self.config.recovery_max_retries:
            found[cid] = ("UNSUPPORTED_REPAIR", "capability_gap")
    return found


ORIGINAL_REPAIRABLE = System._repairable


def _feature_check_off():
    return attr(corrector_module, "DIRECT_FEATURES", (*corrector_module.DIRECT_FEATURES, None))()


MUTATIONS = [
    ("2 the Corrector reads the Critic's raw detail", "E", payload_plus(critic_detail=_critic_detail)),
    ("3 the Corrector writes the structured IR (a new grounding)", "J",
     call_plus(semantic_groundings=[])),
    ("4 the Corrector changes the target", "C", attr(corrector_module, "build_sparql_artifact", _other_target_build)),
    ("5 an unauthorized domain URI is admitted", "C", attr(synthesis, "authorize", lambda iris, authorized: None)),
    ("6 the Corrector changes the route (Direct becomes synthesized IR)", "C",
     attr(corrector_module, "build_sparql_artifact", _direct_mode_build)),
    ("7 the Corrector changes the Direct feature", "D", payload_plus(admitted_direct_feature=_feature_changed)),
    ("8 the Corrector reconsiders Direct admission (repairs a Direct artifact of a specific IR)", "A",
     both("correction_eligibility", _direct_oracle_repaired)),
    ("8b a Direct correction without an admitted feature", "D", _feature_check_off),
    ("9 a Context X term authorizes a repair", "C", several(material_with(lambda state, material, critique: {**material, "authorized": set(material["authorized"]) |
          {e["iri"] for e in state["ontology_contexts"][0]["entities"]}}),
          attr(corrector_module, "decided_term_gaps", lambda *a, **k: (set(), set(), set())))),
    ("10 a foreign prefixed IRI bypasses authority (no prefixed-name check)", "C", _no_prefixed_check),
    ("11 a PREFIX prologue rebinding a namespace is accepted", "C", _prologue_and_prefixes()),
    ("12 the corrected output bypasses deterministic revalidation", "G",
     attr(System, "_revalidate_corrected", _skip_revalidation)),
    ("13 Critic PASS rescues a deterministic failure", "F",
     both("is_approved", lambda validation, critique: (critique or {}).get("status") == "APPROVED")),
    ("15 a correction fixing one witness while breaking a frozen one is accepted", "D",
     attr(cv, "execute_critic_cases", _frozen_all_pass)),
    ("18 malformed Corrector output is installed (best-effort)", "C", attr(corrector_module, "ask", _best_effort)),
    ("19 a reply for another constraint is installed", "C", attr(synthesis.Preflight, "read", _foreign_id_accepted)),
    ("20 the stale six-datatype contract", "H",
     several(attr(synthesis, "STANDARD_QUERY_IRIS", SIX_STANDARD), attr(corrector_module, "VALUE_DATATYPE_IRIS",
                                                                         DATATYPE_IRIS))),
    ("21 the obsolete existential Direct fixture remains", "I",
     _source_with("test_critic_corrector_contracts.py", '\nTEXT = "At least one author over 18"\n')),
    ("22 structured correction exhaustion reaches Direct (legacy route fallback)", "G",
     routing._mutated(System, "_fallback_routes", routing._legacy_fallback(("REQUIRES_SPARQL",)))),
    ("23 structured correction exhaustion reaches the R3/R4 HITL NL fallback", "G",
     routing._mutated(system_module, "structured_route_final", lambda original: lambda g, p, f: False)),
    ("24 a capability gap invokes the Corrector", "G", attr(System, "_repairable", _repairs_gaps)),
    ("25 a compiler bug is repaired by the model (route silently changes owner)", "A G",
     both("correction_eligibility", _compiled_repaired)),
    ("26 a corrected artifact loses its correction provenance", "G",
     attr(integrator_module, "integrate", _provenance_lost)),
    ("27 corrected artifacts counted as pristine output", "G", attr(integrator_module, "integrate", _counted_pristine)),
    ("28 the Corrector moves a semantic threshold (any number accounted)", "D",
     attr(corrector_module, "query_evidence", _evidence_any_number)),
    ("29 the Corrector invents a checksum algorithm", "D",
     attr(corrector_module, "implementation_constants", _invented_algorithm)),
    ("30 implementation constants bypass semantic-literal protection (domain comparisons exempt)", "D",
     attr(inspection, "_domain_compared", lambda algebra: set())),
    ("30b implementation constants for any Direct feature", "D",
     attr(corrector_module, "implementation_constants", _constants_for_any_feature)),
    ("31 the frozen cases can be rewritten by a reply", "F",
     attr(corrector_module._CorrectionPreflight, "optional_keys",
          {"CORRECTED": {"addressed_issue_codes", "addressed_case_ids", "cases"}})),
    ("32 the Corrector decides a product status", "J", call_plus(product_status="READY")),
    ("33 the Corrector writes a Review", "J", call_plus(semantic_reviews=[{"kind": "INTERPRETATION"}])),
    ("34 production imports evaluation code", "J",
     _source_with("generation/corrector.py", "\nfrom evaluation.metrics.semantic_fidelity import fidelity\n")),
    ("35 benchmark / gold reaches the Corrector input", "J", payload_plus(gold_shacl="ex:GoldShape a sh:NodeShape .")),
    # architecture-specific
    ("36 the Critic's case prose reaches the Corrector", "E", attr(corrector_module, "_frozen_cases", _with_case_prose)),
    ("37 the whole request (a sibling's words) is literal evidence", "D", material_with(_whole_request_texts)),
    ("38 the trace loses the semantic authority", "K",
     material_with(lambda s, m, c: {**m, "payload": {**m["payload"], "semantic_authority": "DECIDED_MEANING"}})),
    ("39 the prompt contract is not versioned", "L", attr(corrector_module, "CORRECTOR_PROMPT_VERSION", None)),
    ("40 the Direct payload's datatype list drops LANG_STRING / ANY_URI", "H",
     payload_plus(datatype_iris=lambda s, m, c: {k: v for k, v in m["payload"].get("datatype_iris", {}).items()
                                                 if k not in ("LANG_STRING", "ANY_URI")})),
]


def run(groups, checks, quiet):
    """Each mutation applied in turn: its groups run quietly; it is caught when one of their checks fails (or a group
    raises). The checks it adds are removed: only the verdict is reported."""
    for name, letters, factory in MUTATIONS:
        names = letters.split()
        start = len(checks)
        quiet[0] = True
        crashed = False
        try:
            with factory():
                for letter in names:
                    try:
                        groups[letter]()
                    except Exception:  # noqa: BLE001 — a group that cannot run under the mutation caught it
                        crashed = True
        finally:
            quiet[0] = False
        caught = crashed or not all(checks[start:])
        del checks[start:]
        yield name, names, caught

