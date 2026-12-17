"""One NL2SHACL case as Text2SHACL's public GenerationRequest.

    BenchmarkCase (dataset)  ->  AdaptedOntology (ontology_adapter)  ->  GenerationRequest

The request carries the benchmark's legitimate input and nothing else:

    constraint            the case's description, exactly
    ontology              the adapted snippet's Turtle, exactly (under the case's input protocol)
    supplementary_values  the adapted snippet's supplementary values, exactly, in order
    prefixes              under the ``paper`` input protocol only: the record's published prefix block
                          (``prefixes.paper_prefixes``), rendering only

Every other field keeps its neutral default (``ontology.ttl``, empty number and
title, no domain context, no guidance, no options). The case id and subset stay
in the ``AdaptedCase`` wrapper, for the experiment's bookkeeping; the records'
``label`` (the reference shape's name, gold-derived), ``source`` and ``doc_url``
stay in the audit. How the snippet becomes Turtle and supplementary values is
``ontology_adapter``'s alone: this module neither reads the snippet nor opens a
file, and calls no model.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Tuple, Union

from evaluation.nl2shacl.dataset import BenchmarkCase
from evaluation.nl2shacl.ontology_adapter import AdaptationAudit, adapt_case as adapt_ontology
from evaluation.nl2shacl.prefixes import PrefixPolicy
from text2shacl.workflows import GenerationRequest


@dataclass(frozen=True)
class FullOntologyAudit:
    """Full-ontology mode (``full_ontology.adapt_case_full``): which prepared ontology the request carries."""

    dataset: str
    identity: str
    status: str
    document_sha256: str
    limitations: Tuple[str, ...]


@dataclass(frozen=True)
class CaseAudit:
    """Where a request came from, never sent to a system: the case as loaded
    (raw records included) and how its snippet was adapted — or, in full-ontology mode, which ontology it carries."""

    source_case: BenchmarkCase
    ontology: Union[AdaptationAudit, FullOntologyAudit]
    prefixes: Optional[PrefixPolicy] = None


@dataclass(frozen=True)
class AdaptedCase:
    """A request ready for any TranslationWorkflow, with the experiment's metadata beside it."""

    case_id: str
    subset: str
    request: GenerationRequest
    audit: CaseAudit


def adapt_case(case: BenchmarkCase, input_protocol: str = "text2shacl-native",
               prefixes: Optional[PrefixPolicy] = None) -> AdaptedCase:
    """``case`` as a GenerationRequest: description, Turtle and supplementary values (and, with ``prefixes``, the
    exposed prefix bindings), nothing more."""
    ontology = adapt_ontology(case, input_protocol)
    request = GenerationRequest(constraint=case.description, ontology=ontology.turtle,
                                supplementary_values=ontology.supplementary_values,
                                prefixes=dict(prefixes.exposed) if prefixes is not None else {})
    return AdaptedCase(case_id=case.case_id, subset=case.subset, request=request,
                       audit=CaseAudit(source_case=case, ontology=ontology.audit, prefixes=prefixes))


def adapt_cases(cases: Iterable[BenchmarkCase]) -> Tuple[AdaptedCase, ...]:
    """``adapt_case`` on each case, in the given order."""
    return tuple(adapt_case(case) for case in cases)


def audit_record(adapted: AdaptedCase) -> Dict[str, Any]:
    """The adaptation of one case as plain JSON, for inspection: hashes of what
    the request carries and the adapter's counts and decisions (no raw record,
    so no gold-derived label)."""
    request, ontology = adapted.request, adapted.audit.ontology
    if isinstance(ontology, FullOntologyAudit):
        return {
            "case_id": adapted.case_id,
            "subset": adapted.subset,
            "constraint_sha256": _sha256(request.constraint),
            "ontology_sha256": _sha256(request.ontology),
            "ontology_source": "full",
            "ontology_identity": ontology.identity,
            "ontology_status": ontology.status,
            "ontology_limitations": list(ontology.limitations),
            "supplementary_values": [],
            "input_protocol": "text2shacl-native",
            "withheld_fields": [],
            "prefixes": None,
        }
    return {
        "case_id": adapted.case_id,
        "subset": adapted.subset,
        "constraint_sha256": _sha256(request.constraint),
        "ontology_sha256": _sha256(request.ontology),
        "triples_emitted": ontology.triples_emitted,
        "supplementary_values": [{"value": value.value, "rdf_term_kind": value.rdf_term_kind,
                                  "datatype": value.datatype} for value in request.supplementary_values],
        "ignored_metadata_fields": sorted({item.field for item in ontology.ignored_metadata_fields}),
        "ignored_metadata_count": len(ontology.ignored_metadata_fields),
        "prefixed_names_expanded": len(ontology.prefixed_names_expanded),
        "warnings": list(ontology.warnings),
        "adapter_decisions": list(ontology.adapter_decisions),
        "input_protocol": ontology.input_protocol,
        "withheld_fields": [{"entity": f.entity, "field": f.field} for f in ontology.withheld_fields],
        "prefixes": None if adapted.audit.prefixes is None else {
            "exposed": dict(adapted.audit.prefixes.exposed),
            "dropped": [{"prefix": p, "namespace": n, "reason": r} for p, n, r in adapted.audit.prefixes.dropped],
            "source": adapted.audit.prefixes.source, "source_sha256": adapted.audit.prefixes.source_sha256},
    }


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
