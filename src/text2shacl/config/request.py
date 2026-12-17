"""The semantic request of a run: what to generate, never how the run is configured.

Only the inputs and the generation naming go into ``GenerationRequest``, as
its own typed fields; ``options`` stays empty — system, inference,
validation, tracing and output settings travel in their own typed objects.
A batch item (one top-level constraint of a batch) gets its own request,
built from its effective inputs; its id names its shapes.
"""

from __future__ import annotations

from text2shacl.workflows.base import GenerationRequest, RequestedTarget
from text2shacl.config.schema import BatchItem, RunConfig, TargetSettings


def _text(document):
    return (document.content.strip() or None) if document else None


def _requested(target: TargetSettings):
    if not (target.iri or target.property_iri):
        return None
    return RequestedTarget(iri=target.iri, kind=target.kind, property_iri=target.property_iri,
                           property_type=target.property_type)


def build_generation_request(config: RunConfig) -> GenerationRequest:
    """The single run's request (``input.batch`` false)."""
    inputs, generation = config.input, config.generation
    return GenerationRequest(
        constraint=inputs.constraint.content,
        ontology=inputs.ontology.content,
        ontology_filename=inputs.ontology_filename,
        ontology_format=inputs.ontology_format,
        domain_context=_text(inputs.domain_context),
        shacl_generation_guidance=_text(inputs.shacl_generation_guidance),
        supplementary_values=inputs.supplementary_values,
        semantic_clarifications=inputs.semantic_clarifications,
        shape_namespace=generation.shape_namespace,
        shape_prefix=generation.shape_prefix,
        prefixes=dict(generation.prefixes),
        target=_requested(config.target),
        options={},
    )


def build_item_request(config: RunConfig, item: BatchItem) -> GenerationRequest:
    """One batch item's request: its effective inputs (its own, else the shared
    ones) and its id as the requirement's identity (its shapes' IRIs), so items
    never collide in a combined document."""
    generation = config.generation
    return GenerationRequest(
        constraint=item.constraint,
        ontology=item.ontology.content,
        ontology_filename=item.ontology_filename,
        ontology_format=item.ontology_format,
        constraint_number=item.id,
        domain_context=_text(item.domain_context),
        shacl_generation_guidance=_text(item.shacl_generation_guidance),
        supplementary_values=item.supplementary_values,
        semantic_clarifications=item.semantic_clarifications,
        shape_namespace=generation.shape_namespace,
        shape_prefix=generation.shape_prefix,
        prefixes=dict(generation.prefixes),
        target=_requested(item.target),
        options={},
    )
