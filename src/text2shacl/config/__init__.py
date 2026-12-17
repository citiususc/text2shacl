"""Run configuration and lazy public exports."""

from importlib import import_module

_EXPORTS = {'resolve_agent_model': ('text2shacl.config.inference', 'resolve_agent_model'), 'resolve_agent_models': ('text2shacl.config.inference', 'resolve_agent_models'), 'load_run_config': ('text2shacl.config.loader', 'load_run_config'), 'parse_run_config': ('text2shacl.config.loader', 'parse_run_config'), 'build_generation_request': ('text2shacl.config.request', 'build_generation_request'), 'build_item_request': ('text2shacl.config.request', 'build_item_request'), 'input_files': ('text2shacl.config.resolved', 'input_files'), 'resolved_config': ('text2shacl.config.resolved', 'resolved_config'), 'AGENT_ROLES': ('text2shacl.config.schema', 'AGENT_ROLES'), 'ON_DEMAND_AGENT_ROLES': ('text2shacl.config.schema', 'ON_DEMAND_AGENT_ROLES'), 'INFERENCE_BACKENDS': ('text2shacl.config.schema', 'INFERENCE_BACKENDS'), 'SUPPLEMENTARY_DATATYPES': ('text2shacl.config.schema', 'SUPPLEMENTARY_DATATYPES'), 'TARGET_TYPES': ('text2shacl.config.schema', 'TARGET_TYPES'), 'BatchItem': ('text2shacl.config.schema', 'BatchItem'), 'ModelSettings': ('text2shacl.config.schema', 'ModelSettings'), 'OntologyLinkerSettings': ('text2shacl.config.schema', 'OntologyLinkerSettings'), 'RetrySettings': ('text2shacl.config.schema', 'RetrySettings'), 'RunConfig': ('text2shacl.config.schema', 'RunConfig'), 'RunConfigError': ('text2shacl.config.schema', 'RunConfigError'), 'TimeoutSettings': ('text2shacl.config.schema', 'TimeoutSettings')}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module, attribute = _EXPORTS[name]
    value = getattr(import_module(module), attribute)
    globals()[name] = value
    return value


__all__ = [
    "AGENT_ROLES",
    "ON_DEMAND_AGENT_ROLES",
    "INFERENCE_BACKENDS",
    "SUPPLEMENTARY_DATATYPES",
    "TARGET_TYPES",
    "BatchItem",
    "ModelSettings",
    "OntologyLinkerSettings",
    "RetrySettings",
    "RunConfig",
    "RunConfigError",
    "TimeoutSettings",
    "build_generation_request",
    "build_item_request",
    "input_files",
    "load_run_config",
    "parse_run_config",
    "resolve_agent_model",
    "resolve_agent_models",
    "resolved_config",
]
