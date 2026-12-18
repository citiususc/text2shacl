"""The run configuration as it was actually used: ``resolved_config.json`` and
the input part of ``manifest.json``.

Every effective value is written — defaults included — with where it came
from (``sources``: default / yaml / cli; ``derived``: computed from the
ontology, with how). Input contents are never copied: each input is named by
its path (or ``inline``) and its SHA-256. No secret is ever read here.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List, Mapping, Optional

from text2shacl.config.schema import InputDocument, RunConfig


def _document(doc: Optional[InputDocument]) -> Optional[Dict[str, Any]]:
    if doc is None:
        return None
    return {"source": doc.source, "path": doc.path, "sha256": doc.sha256}


def _agents(models: Mapping[str, Any]) -> Dict[str, Any]:
    """Each role's effective settings, without the global rate limit (``inference.rate_limit``, never per agent)."""
    out = {}
    for role, settings in models.items():
        entry = asdict(settings)
        entry.pop("rate_limit", None)
        out[role] = entry
    return out


def _effective_profiles(config: RunConfig) -> Dict[str, str]:
    models = {**config.agent_models, **config.on_demand_models}
    return {role: settings.effective_chat_template_profile for role, settings in models.items()}


def resolved_config(config: RunConfig, derived: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The effective configuration, JSON-ready. ``derived`` holds what the system
    computed from the inputs (e.g. the shape namespace and prefix, the target
    property type), each ``{"value": ..., "derivation": ...}``."""
    inputs = config.input
    return {
        "config_version": 1,
        "config_path": config.config_path,
        "system": {"name": config.system.name,
                   "context_rounds": asdict(config.system.context_rounds),
                   "recovery": {"max_retries": config.system.recovery_max_retries},
                   "interaction_mode": config.system.interaction_mode,
                   "review_sensitivity": config.system.review_sensitivity,
                   # Only when given (the few_shot workflow): every other configuration resolves as before.
                   **({"demonstrations": {"file": config.system.demonstrations.path,
                                          "sha256": config.system.demonstrations.sha256,
                                          "set": config.system.demonstrations.set}}
                      if config.system.demonstrations is not None else {})},
        "input": {
            # Batch mode: the items and their effective inputs are in batch_request.json.
            "batch": inputs.batch, "batch_mode": inputs.batch_mode,
            "constraints_file": _document(inputs.constraints_file),
            "items": len(inputs.items) if inputs.batch else None,
            "constraint": _document(inputs.constraint),
            "ontology": ({**_document(inputs.ontology), "format": inputs.ontology_format,
                          "filename": inputs.ontology_filename} if inputs.ontology else None),
            "domain_context": _document(inputs.domain_context),
            "shacl_generation_guidance": _document(inputs.shacl_generation_guidance),
            "supplementary_values": [asdict(v) for v in inputs.supplementary_values],
            "semantic_clarifications": [asdict(v) for v in inputs.semantic_clarifications],
            "shadowed_inputs": [asdict(s) for s in inputs.shadowed],
        },
        "target": {"iri": config.target.iri, "kind": config.target.kind,
                   "property": {"iri": config.target.property_iri, "type": config.target.property_type}},
        "generation": {"shape_namespace": config.generation.shape_namespace,
                       "shape_prefix": config.generation.shape_prefix,
                       "prefixes": dict(config.generation.prefixes)},
        "inference": {"backend": config.inference.backend, "model": config.inference.model,
                      "temperature": config.inference.temperature,
                      "max_new_tokens": config.inference.max_new_tokens,
                      # Whether max_new_tokens was given (yaml/cli): then it is every agent's budget, overriding the
                      # role defaults (critic_cases, document_composer: 5000).
                      "max_new_tokens_explicit": config.inference.max_new_tokens_set,
                      "timeouts": asdict(config.inference.timeouts), "retries": asdict(config.inference.retries),
                      # The preventive rate limiter: one global quota shared by every agent (written once here).
                      "rate_limit": asdict(config.inference.rate_limit),
                      # The global chat template profile as configured (each agent's, inherited: ``agents``), and the
                      # profile every role's requests are submitted with (``auto`` resolved for its backend and model).
                      "chat_template_profile": config.inference.chat_template_profile,
                      "effective_chat_template_profiles": _effective_profiles(config),
                      # After inheritance (the resolver the execution uses): what each agent's model is built from.
                      # ``agents``: the roles every run builds; ``on_demand_agents``: the roles built only when a run
                      # needs them (review_agent, guidance_resolver, planner, document_composer). Resolved settings,
                      # not proof that a role ran or of the model the provider served (see the run's trace/calls).
                      "agents": _agents(config.agent_models),
                      "on_demand_agents": _agents(config.on_demand_models)},
        "ontology_linker": asdict(config.ontology_linker),
        "ontology_context": asdict(config.ontology_context),
        "budgets": asdict(config.budgets),
        "validation": {"generic_shacl_for_shacl": config.validation.generic_shacl_for_shacl,
                       "custom_shacl_for_shacl": [{"path": p.path, "sha256": p.sha256}
                                                  for p in config.validation.custom_shacl_for_shacl]},
        "tracing": asdict(config.tracing),
        "output": asdict(config.output),
        "sources": dict(config.sources),
        "derived": dict(derived or {}),
    }


def input_files(config: RunConfig) -> List[Dict[str, Any]]:
    """Every external input file of the run, with its SHA-256 (shadowed ones included)."""
    files = []
    for role, doc in (("constraint", config.input.constraint), ("ontology", config.input.ontology),
                      ("domain_context", config.input.domain_context),
                      ("shacl_generation_guidance", config.input.shacl_generation_guidance)):
        if doc is not None and doc.path:
            files.append({"role": role, "path": doc.path, "sha256": doc.sha256})
    files += [{"role": "custom_shacl_for_shacl", "path": p.path, "sha256": p.sha256}
              for p in config.validation.custom_shacl_for_shacl]
    files += [{"role": f"shadowed:{s.field}", "path": s.path, "sha256": s.sha256} for s in config.input.shadowed]
    if config.input.batch:  # the JSONL, and every input file an item names itself (once per role and path)
        files.append({"role": "constraints_file", "path": config.input.constraints_file.path,
                      "sha256": config.input.constraints_file.sha256})
        seen = {(f["role"], f["path"]) for f in files}
        for item in config.input.items:
            for key in ("ontology", "domain_context", "shacl_generation_guidance"):
                doc = getattr(item, key)
                role = f"item:{key}"
                if doc is not None and doc.path and item.origins.get(key) == "item" and (role, doc.path) not in seen:
                    seen.add((role, doc.path))
                    files.append({"role": role, "path": doc.path, "sha256": doc.sha256})
            files += [{"role": f"item:shadowed:{s.field}", "path": s.path, "sha256": s.sha256} for s in item.shadowed]
    return files
