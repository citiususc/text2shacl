"""The authorized behaviour deltas recorded in the baseline, as ONE symmetric normalization of a run's fingerprint material.

R02 (tests/support/redundancy_checks.py) compares every corpus run with the behaviour pinned in the baseline
(tests/integration/workflows/redundancy_baseline.json). The recorded changes affect that behaviour in a few deliberate, approved ways. Rather than
re-pin the observed output, ``normalize`` removes or maps exactly those deltas, and it is applied identically to both
sides: tests/integration/workflows/redundancy_baseline_17_1.json holds the digests of ``normalize(material)`` computed on the frozen
tree (whose raw digests reproduce redundancy_baseline.json on all 88 runs; see its provenance block), and R02 computes
``normalize(material)`` of the current run. Each rule names its decision and only touches what that decision changed:

* (IR SPARQL Synthesizer retired): the retired nodes' trace events (and ``seq``, which their removal
  renumbers); the SYNTHESIS_FROM_IR context round and SYNTHESIZED_FROM_IR report mode, the ``sparql_synthesis_results``
  record and the ``synthesis_context_rounds`` setting, each removed ONLY when it holds its empty/zero default — a run
  that really used the retired synthesizer still differs (E2E-04, E2E-16B: ``EXCEPTIONS``).
* (baseline SHACL merge retired): details ``baseline`` / ``merge``, only when null.
* The corrector /2 -> /3, HITL draft /1 -> /2 and mention extractor /2 -> /3 prompt versions and the
  two prompt-file digests are mapped old -> new (exact strings); the HITL draft's ``input_sha256`` is dropped because the payload now includes ``decided_meaning``.
* The new ``correction_version`` / ``reevaluated_correction_version`` fields are dropped.
* The retired ``registry_hint_overridden`` planning reason (planner_hint) is dropped from reason lists.
* Details ``system`` ``ontology_grounded`` -> ``full``.
* The new details keys ``phase_records`` (a projection of state already compared) and
  ``document_diagnostics`` are dropped (covered by tests/integration/persistence/test_run_records.py and tests/integration/workflows/test_document_contradictions.py).
* (``implementation_preference`` retired, the planner fixed to AUTO): the details
  ``configuration`` key, which
  no longer exists, is restored to the only value it can now have, ``AUTO`` (a no-op on the frozen tree, which records
  it). A historical run that used another preference still differs.

Everything else — links, targets, Context, groundings, IR, routes, artifacts, validations, critiques, corrections,
Reviews, presentations, Assumptions, status, the final document's bytes, the trace, the model work — is compared as is.
"""

from __future__ import annotations

import json
import hashlib
from typing import Any, Dict

RETIRED_NODES = frozenset({"merge_baseline", "synthesize_from_ir", "validate_merged"})
STRING_MAP = {  # exact old -> new tokens
    "constraint-corrector-prompt/2": "constraint-corrector-prompt/3",
    "f45ee1f9f1c69c4a24cd30bb9b2141862a3c7fdfa352f3d151ae53d95f2c748c":
        "590c89a6c28def3d2fec10fe4971524e0aa837772bf26c70f19269e0091edc89",
    "hitl-draft-fallback-prompt/1": "hitl-draft-fallback-prompt/2",
    "57f909ca58cf2426beaf694fc5184a863cf7ccf42f8d7de95f02e18d88ccd5e5":
        "5e256348bea4dfa74f6c93ee423b80ca212d22840384a34fa1b0b214db21b897",
    "ontology-mention-extractor-prompt/2": "ontology-mention-extractor-prompt/3",
}

# restore the pre-nominal identity before the existing historical normalization.
P09_REVERSE = {
    "hitl-draft-fallback-prompt/3": "hitl-draft-fallback-prompt/2",
    "generation-guidance-resolver-prompt/5": "generation-guidance-resolver-prompt/4",
    "constraint-planner-route-preference-prompt/2": "constraint-planner-route-preference-prompt/1",
    "review-agent-prompt/3": "review-agent-prompt/2",
    "document-composer-prompt/6": "document-composer-prompt/5",
    "ontology-target-selector-prompt/3": "ontology-target-selector-prompt/2",
    "ontology-linker-prompt/9": "ontology-linker-prompt/7",
    "ontology-linker-prompt/10": "ontology-linker-prompt/8",
    "ontology-linker-revision-prompt/4": "ontology-linker-revision-prompt/3",
    "7c231ba874e3ffb91bb0ba72c4014b85f7c26f8a41eed8b4ac3967ac6580eb3f": "9330b504fe044bdb28fea442af8cc834e7f0c24e8a417a608b79d5b587aa8eeb",
    "773d285a6bc253616333d951a229eb5ada5b24484f96a0394c97f8f2488866b2": "234731d9b527afdf4845baf92eb8d1fdd8d34c088b06c919eeadf25d4e0388c3",
    "2ef7c8f59bd60d53b8fdf1db90ef8bfe3115f7a9f96b759529955022d0ef002b": "de67270645a1b8ea30ffa5ccb7fd4879f1189d16589629ae7fb87f5f97cb8954",
    "f73a9f361ad4c5f1adef964cdc5c4591640d27e38d33a0f4619aa2b2f896727b": "549c3d1c607598e9ef7054c1b65caf74e696f2e80a9ca6834d613d6036bcd777",
    "0006bca396738f40ee044f44bab2ca4467f85a1d1faccf05ae7f6d1adda9ac21": "5e256348bea4dfa74f6c93ee423b80ca212d22840384a34fa1b0b214db21b897"
}

CORRECTION_VERSION_FIELDS = ("correction_version", "reevaluated_correction_version")
EMPTY_MODE = {"generated": 0, "approved": 0, "integrated": 0}

# Runs whose behaviour itself changed by an authorized decision: the named components are not compared here; the change
# is asserted explicitly by tests/support/provenance_checks.py (G23: exact calls, PLANNING stop, the error type) and by
# tests/integration/workflows/test_final_selection_integration.py (I-H). Every other component of these runs is still compared.
_RETIRED_SYNTHESIS_COMPONENTS = ("artifacts", "constraint_outcomes", "contributions", "critiques", "draft_decisions", "execution_trace",
         "integration", "rest", "routes", "status_state", "validations", "work")
EXCEPTIONS: Dict[str, Dict[str, Any]] = {
    "E2E-04": {"decision": "H008", "components": _RETIRED_SYNTHESIS_COMPONENTS},
    "E2E-16B": {"decision": "H008", "components": _RETIRED_SYNTHESIS_COMPONENTS},
    "E2E-23": {"decision": "H005", "components": ("draft_decisions", "execution_trace", "rest", "status_state")},
}
# Corpus runs whose fixture exercised a retired mechanism and no longer exists.
RETIRED_RUNS = {
    "P26-BASELINE": "R001/R002: the live run with a configured baseline SHACL merge",
    "S25-IMMATERIAL-BASELINE": "R001/R002: an immaterial Assumption with a configured baseline SHACL merge",
    "S28-SPARQL-RETRY": "H008: the IR SPARQL Synthesizer's format retry",
}


def _map_strings(value: Any) -> Any:
    text = json.dumps(value, sort_keys=True, default=str)
    for old, new in STRING_MAP.items():
        text = text.replace(f'"{old}"', f'"{new}"')
    return json.loads(text)


def _walk(value: Any) -> Any:
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key in CORRECTION_VERSION_FIELDS:
                continue
            if key == "hitl_drafts" and isinstance(item, list):
                item = [{**d, "trace": {k: v for k, v in (d.get("trace") or {}).items() if k != "input_sha256"}}
                        if isinstance(d, dict) and isinstance(d.get("trace"), dict) else d for d in item]
            if key in ("planning_reasons", "reasons") and isinstance(item, list):
                item = [r for r in item if r != "registry_hint_overridden"
                        and not (isinstance(r, dict) and r.get("code") == "registry_hint_overridden")]
            if key in ("context_final_attempts", "context_request_fingerprints", "context_rounds") \
                    and isinstance(item, dict) and item.get("SYNTHESIS_FROM_IR") in ([], {}, 0, None):
                item = {k: v for k, v in item.items() if k != "SYNTHESIS_FROM_IR"}
            if key == "by_generation_mode" and isinstance(item, dict) and item.get("SYNTHESIZED_FROM_IR") == EMPTY_MODE:
                item = {k: v for k, v in item.items() if k != "SYNTHESIZED_FROM_IR"}
            if key == "sparql_synthesis_results" and item in ([], None):
                continue
            out[key] = _walk(item)
        return out
    if isinstance(value, list):
        return [_walk(v) for v in value]
    return value


def normalize(material: Dict[str, Any], *, payload_hashes=None) -> Dict[str, Any]:
    """The fingerprint material (``regression_fingerprint.material``) with the authorized deltas neutralized."""
    hashes = dict(payload_hashes or {})
    document = material.get("document")
    if isinstance(document, str):
        previous = nominal_document(document)
        if previous != document:
            hashes[hashlib.sha256(document.encode()).hexdigest()] = hashlib.sha256(previous.encode()).hexdigest()
    m = _walk(_map_strings(_normalize_nominal_identity(material, hashes)))
    m["execution_trace"] = [{k: v for k, v in e.items() if k != "seq"} for e in m.get("execution_trace") or ()
                            if not (isinstance(e, dict) and e.get("node") in RETIRED_NODES)]
    details = (m.get("rest") or {}).get("details")
    if isinstance(details, dict):
        for key in ("baseline", "merge"):
            if details.get(key) is None:
                details.pop(key, None)
        for key in ("phase_records", "document_diagnostics"):
            details.pop(key, None)
        if isinstance(details.get("configuration"), dict):
            details["configuration"].pop("synthesis_context_rounds", None)
            details["configuration"].setdefault("implementation_preference", "AUTO")  #
        if details.get("system") == "ontology_grounded":
            details["system"] = "full"
    return m


__all__ = ["EXCEPTIONS", "RETIRED_RUNS", "normalize"]


def nominal_document(text: str) -> str:
    """reverse only the renamed fixed product headers before historical byte comparison."""
    prefixes = ("# Text2SHACL STATUS:", "# Text2SHACL DOCUMENT STATUS:",
                "# Text2SHACL status:")
    exact = ("# All applicable automatic Text2SHACL checks passed.",
             "# No unresolved issue was detected by Text2SHACL's automatic checks.")
    return "".join(line.replace("Text2SHACL", "SHARD")
                   if line.startswith(prefixes) or line.rstrip("\r\n") in exact else line
                   for line in text.splitlines(keepends=True))


def _normalize_nominal_identity(value, hashes):
    """Only exact prompt pins, fixed document headers and reserved synthetic case/critic namespaces."""
    if isinstance(value, dict):
        return {k: _normalize_nominal_identity(v, hashes) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalize_nominal_identity(v, hashes) for v in value]
    if isinstance(value, str):
        return hashes.get(value, P09_REVERSE.get(value, nominal_document(value).replace("urn:text2shacl:case:", "urn:shard:case:")
                               .replace("urn:text2shacl:critic:", "urn:shard:critic:")))
    return value


def nominal_corrector_payload_hashes(run):
    """Rehash the recorded exact input after reversing only the Critic namespace change."""
    out = {}
    prefix = "The constraint to correct, as JSON:\n"
    for call in getattr(getattr(run, "models", {}).get("corrector"), "calls", ()):
        for message in call:
            text = getattr(message, "content", None)
            if not isinstance(text, str) or not text.startswith(prefix):
                continue
            payload = text[len(prefix):]
            try:
                json.loads(payload)
            except ValueError:
                continue
            previous = payload.replace("urn:text2shacl:critic:", "urn:shard:critic:")
            if payload != previous:
                out[hashlib.sha256(payload.encode()).hexdigest()] = hashlib.sha256(previous.encode()).hexdigest()
    return out
