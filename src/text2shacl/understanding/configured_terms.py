"""The run's configured terms: the prepared request's RequestedTarget as ConfiguredTerms.

The RequestedTarget is the one ``_prepare`` already checked against the ontology (``_checked_target``: the
target IRI and kind, the property IRI and its derived type) before any model was built — never looked up again
here, and never turned into a pseudo-mention. A
RequestedTarget is authoritative for every constraint of the request, so each term is scoped to the requirement:
C1, C2... cite one term, under one id.

- target (``iri`` + ``kind``): role ``target``, ``uri`` the IRI exactly, ``config_path`` ``request.target`` (the
  GenerationRequest's ``target``), ``evidence_id`` ``ev:<run_id>.configuration:1``. Its kind is not a term
  field: ``configured_target_kind`` gives the RequestedTarget's own.
- property (``property_iri``): role ``property``, ``uri`` the IRI exactly, ``config_path``
  ``request.target.property_iri``, ``evidence_id`` ``ev:<run_id>.configuration:2``. Never a target candidate.

The ids: the contract's evidence-id form in a namespace of the run's own (the Linker's evidence store numbers
``ev:<run_id>:<n>``), one fixed sequence per role — distinct, deterministic for the run, whichever of the two the
request fixes; derived from no label, no RDF serialization, never a mention id. ``config_path`` names where the
system received the value (the run configuration's ``target`` block, a batch item's or an API request's alike —
this layer does not know which, and does not claim one).
"""

from __future__ import annotations

from typing import Optional, Tuple

from text2shacl.workflows.base import GenerationRequest
from text2shacl.understanding.linking.contracts import ConfiguredTerm
from text2shacl.understanding.ontology_contracts import evidence_id

# Where a run receives its configured target and property: the GenerationRequest's ``target``.
REQUESTED_TARGET_PATH = "request.target"
REQUESTED_PROPERTY_PATH = "request.target.property_iri"
# Each role's fixed sequence in the run's configuration namespace.
_SEQUENCE = {"target": 1, "property": 2}


def _term(role: str, uri: str, path: str, run_id: str) -> ConfiguredTerm:
    return {"role": role, "uri": uri, "scope": {"type": "requirement"}, "config_path": path,
            "evidence_id": evidence_id(f"{run_id}.configuration", _SEQUENCE[role])}


def configured_terms(request: GenerationRequest, run_id: str) -> Tuple[ConfiguredTerm, ...]:
    """The request's configured terms (its target, then its property; either may be absent), each scoped to
    the requirement."""
    requested = request.target
    if requested is None:
        return ()
    terms = []
    if requested.iri is not None:
        terms.append(_term("target", requested.iri, REQUESTED_TARGET_PATH, run_id))
    if requested.property_iri is not None:
        terms.append(_term("property", requested.property_iri, REQUESTED_PROPERTY_PATH, run_id))
    return tuple(terms)


def configured_target_kind(request: GenerationRequest) -> Optional[str]:
    """The configured target's SHACL kind (CLASS, NODE, SUBJECTS_OF, OBJECTS_OF), as the request fixes it; None
    without a configured target."""
    requested = request.target
    return requested.kind if requested is not None and requested.iri is not None else None
