"""Admin-owned settings. No credentials, environment mutation, or public request overrides."""
from __future__ import annotations

import ipaddress
import math
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml

from text2shacl.config.environment import get_deployment_policy, ensure_provider_enabled
from text2shacl.ontology.embeddings.embeddings import EmbeddingModelSpec, QWEN3_SPEC, RETRIEVAL_TASK
from text2shacl.ontology.store import default_store_root
from text2shacl.runtime.execution import OntologyStoreBinding


class AdminModel(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)


class Models(AdminModel):
    provider: Literal['databricks', 'huggingface']
    chat: tuple[str, ...] = ()
    embedding: tuple[str, ...] = ()


class EmbeddingSpec(AdminModel):
    provider: Literal['databricks', 'hugging_face']
    endpoint: str = Field(min_length=1)
    dimensions: int = Field(gt=0, le=2**31 - 1)
    revision: str | None = None
    query_instruction: str | None = RETRIEVAL_TASK
    normalization: Literal['l2-unit/1'] = 'l2-unit/1'

    def runtime(self):
        return EmbeddingModelSpec(**self.model_dump())


def source_checkout():
    """The repository root when this package runs from its source checkout (``src/text2shacl``), else None (an
    installed package: no repository files can be assumed next to it)."""
    package = Path(__file__).resolve().parents[1]
    root = package.parents[1]
    return root if (root / 'pyproject.toml').is_file() and (root / 'src' / 'text2shacl').resolve() == package else None


class Preinstalled(AdminModel):
    """Admin-declared preinstalled ontologies. ``manifest``: the
    canonical ontology manifest (``text2shacl.ontology.manifest``); its pinned paths are relative to ``base_dir``.
    ``store_roots``: shared read-only stores. No manifest is assumed: there is no preinstalled ontology unless the
    administrator declares one (the runtime package names no benchmark). An unset ``base_dir`` defaults to the source
    checkout's root when the package runs from one; an installed package needs it explicitly."""

    manifest: str | None = None
    base_dir: str | None = None
    store_roots: tuple[str, ...] | None = None

    def locations(self):
        """(manifest path, base directory), or (None, None) when no preinstalled ontology is declared."""
        checkout = source_checkout()
        manifest = self.manifest
        if manifest is None:
            return None, None
        base = self.base_dir if self.base_dir is not None else (str(checkout) if checkout is not None else None)
        if base is None:
            raise ValueError('A preinstalled manifest requires base_dir (its pinned paths are relative to it).')
        return Path(manifest).resolve(), Path(base).resolve()


class Quotas(AdminModel):
    max_active_jobs: int = 1
    max_active_jobs_per_workspace: int = 1
    max_queued_jobs: int = 32
    max_upload_bytes: int | None = None
    max_triples: int | None = None
    max_terms: int | None = None
    max_workspace_bytes: int | None = None

    @model_validator(mode='after')
    def valid(self):
        for value in self.model_dump().values():
            if value is not None and not 0 < value <= 2**63 - 1:
                raise ValueError('Quotas must be positive SQLite integers.')
        if self.max_active_jobs_per_workspace > self.max_active_jobs:
            raise ValueError('Workspace concurrency exceeds global concurrency.')
        return self


class HTTPRate(AdminModel):
    enabled: bool = False
    window_seconds: float = 60.0
    requests_per_ip: int = 120
    requests_per_workspace: int = 120
    max_streams_per_workspace: int = 2

    @model_validator(mode='after')
    def valid(self):
        if not math.isfinite(self.window_seconds) or self.window_seconds <= 0:
            raise ValueError('Rate window must be finite and positive.')
        if min(self.requests_per_ip, self.requests_per_workspace, self.max_streams_per_workspace) <= 0:
            raise ValueError('Rate limits must be positive.')
        return self


UNITS = ('chat_input_tokens', 'chat_output_tokens', 'embedding_tokens', 'physical_attempts')


class Budget(AdminModel):
    enabled: bool = False
    chat_input_tokens: int = 0
    chat_output_tokens: int = 0
    embedding_tokens: int = 0
    physical_attempts: int = 0
    reset_time: str = '00:00'
    timezone: str = 'UTC'
    reservation_ttl_seconds: float = 3600.0

    @model_validator(mode='after')
    def valid(self):
        from datetime import time
        parsed = time.fromisoformat(self.reset_time)
        if parsed.tzinfo is not None or len(self.reset_time) != 5:
            raise ValueError('Reset time must be HH:MM without a UTC offset.')
        try:
            ZoneInfo(self.timezone)
        except ZoneInfoNotFoundError as exc:
            raise ValueError('Budget timezone must be a known IANA timezone.') from exc
        if not math.isfinite(self.reservation_ttl_seconds) or self.reservation_ttl_seconds <= 0:
            raise ValueError('Reservation TTL must be finite and positive.')
        if any(not (1 if self.enabled else 0) <= getattr(self, unit) <= 2**63 - 1 for unit in UNITS):
            raise ValueError('Enabled budgets require positive limits for all units.')
        return self


class Local(AdminModel):
    allow_loopback_without_capability: bool = True


# The workflows a deployment may run (the administrator fixes one; no request selects it). ``full`` keeps its
# interaction modes; every other workflow is automatic only.
WorkflowId = Literal['full', 'without_understanding', 'without_decomposer', 'without_semantic_ir',
                     'without_correction', 'few_shot']


class Demonstrations(AdminModel):
    """The few_shot workflow's demonstrations: an admin-owned file and the set of the deployment's ontology."""
    file: str
    set: str | None = None


class DeploymentSettings(AdminModel):
    deployment_mode: Literal['local', 'remote'] = 'local'
    workflow: WorkflowId = 'full'
    demonstrations: Demonstrations | None = None
    data_root: str
    providers: tuple[Models, ...] = ()
    embedding_specs: dict[str, EmbeddingSpec] = Field(default_factory=dict)
    preinstalled: Preinstalled = Field(default_factory=Preinstalled)
    quotas: Quotas = Field(default_factory=Quotas)
    rate_limit: HTTPRate = Field(default_factory=HTTPRate)
    budget: Budget = Field(default_factory=Budget)
    local: Local = Field(default_factory=Local)
    workspace_ttl_seconds: float | None = None
    expired_tombstone_days: int = Field(default=30, gt=0, le=2**63 - 1)
    trusted_proxies: tuple[str, ...] = ()
    cors_origins: tuple[str, ...] = ()
    expose_docs: bool = False
    workers: int = 1
    persistence_level: Literal['minimal', 'standard', 'full'] = 'standard'

    @model_validator(mode='after')
    def valid(self):
        if self.workers != 1:
            raise ValueError('Only one server process is supported; workers must equal 1.')
        if not Path(self.data_root).is_absolute():
            raise ValueError('data_root must be an absolute admin-owned directory.')
        if self.workspace_ttl_seconds is not None and (
            not math.isfinite(self.workspace_ttl_seconds) or self.workspace_ttl_seconds <= 0
        ):
            raise ValueError('Workspace TTL must be finite and positive.')
        for network in self.trusted_proxies:
            ipaddress.ip_network(network)
        for origin in self.cors_origins:
            url = urlsplit(origin)
            if url.scheme not in ('http', 'https') or not url.netloc or not url.hostname or url.path or url.query or url.fragment \
                    or url.username or url.password or '*' in origin or any(c.isspace() for c in origin):
                raise ValueError('CORS requires explicit origins without paths or credentials.')
            if url.port is not None and not 1 <= url.port <= 65535:
                raise ValueError('CORS origin port must be between 1 and 65535.')
        if (self.workflow == 'few_shot') != (self.demonstrations is not None):
            raise ValueError('The few_shot workflow needs demonstrations, and only it takes them.')
        if self.demonstrations is not None and not Path(self.demonstrations.file).is_absolute():
            raise ValueError('demonstrations.file must be an absolute admin-owned file.')
        profile = 'public' if self.deployment_mode == 'remote' else 'local'
        self.preinstalled.locations()  # a declared manifest without a resolvable base_dir is a settings error
        roots = self.shared_store_roots()
        OntologyStoreBinding(Path(self.data_root), roots)
        policy = get_deployment_policy(profile)
        for provider in self.providers:
            if provider.provider in policy.providers and not policy.providers[provider.provider].enabled:
                raise ValueError('Provider disabled by deployment policy.')
            ensure_provider_enabled(provider.provider, profile)
            if provider.provider not in policy.providers:
                raise ValueError('Unknown provider.')
            if any(not model.strip() or any(c.isspace() for c in model) for model in (*provider.chat, *provider.embedding)):
                raise ValueError('Model identifiers must be nonempty without whitespace.')
            for model in provider.embedding:
                spec = self.embedding_spec(model)
                expected_provider = 'hugging_face' if provider.provider == 'huggingface' else provider.provider
                if spec.provider != expected_provider or self.deployment_mode == 'remote' and not spec.revision:
                    raise ValueError('Embedding spec provider/revision is incompatible with deployment.')
        if self.deployment_mode == 'remote':
            required = {'quotas', 'rate_limit', 'budget', 'workspace_ttl_seconds', 'trusted_proxies',
                        'cors_origins', 'expose_docs', 'providers', 'local', 'workers', 'persistence_level'}
            if not required <= self.model_fields_set:
                raise ValueError('Remote settings require every security/quota value explicitly.')
            if self.preinstalled.store_roots is None or 'preinstalled' not in self.model_fields_set:
                raise ValueError('Remote requires explicitly declared shared read-only store roots.')
            if 'manifest' not in self.preinstalled.model_fields_set or (
                    self.preinstalled.manifest is not None and self.preinstalled.base_dir is None):
                raise ValueError('Remote requires an explicit preinstalled manifest (or null) and its base_dir.')
            for section in (self.quotas, self.rate_limit, self.budget, self.local):
                if set(type(section).model_fields) != section.model_fields_set:
                    raise ValueError('Remote security/quota sections must contain every key explicitly.')
            if self.local.allow_loopback_without_capability or self.workspace_ttl_seconds is None \
                    or not self.rate_limit.enabled or not self.budget.enabled:
                raise ValueError('Remote requires capabilities, TTL, HTTP rate limits and daily budget.')
            if any(getattr(self.quotas, key) is None for key in ('max_upload_bytes', 'max_triples', 'max_terms',
                                                              'max_workspace_bytes')):
                raise ValueError('Remote ontology and storage quotas are required.')
            if not self.providers or any(p.provider != 'databricks' for p in self.providers):
                raise ValueError('Remote allows only admin-declared Databricks models.')
            if not any(p.chat for p in self.providers) or not any(p.embedding for p in self.providers):
                raise ValueError('Remote requires chat and embedding model allowlists.')
        return self

    def embedding_spec(self, identifier):
        if identifier in self.embedding_specs:
            return self.embedding_specs[identifier].runtime()
        if identifier == QWEN3_SPEC.endpoint:
            return QWEN3_SPEC
        raise ValueError('An allowlisted embedding model has no administrator-declared spec.')

    def shared_store_roots(self):
        roots = self.preinstalled.store_roots
        if roots is None:
            roots = (str(default_store_root()),)
        return tuple(Path(root).resolve() for root in roots)

    def interaction_modes(self):
        """The interaction modes the deployment's workflow takes: hitl in full only."""
        return ['automatic', 'hitl'] if self.workflow == 'full' else ['automatic']

    def capabilities(self):
        return dict(deployment_mode=self.deployment_mode, workflow=self.workflow,
                    chat_models=sorted({m for p in self.providers for m in p.chat}),
                    embedding_models=sorted({m for p in self.providers for m in p.embedding}),
                    interaction_modes=self.interaction_modes(), batch_modes=['independent', 'combined'],
                    execution_available=bool(self.providers))


def load_settings(filename):
    # YAML sequences become immutable tuples only at this admin-file boundary.
    try:
        raw = yaml.safe_load(Path(filename).read_text(encoding='utf-8'))
    except yaml.YAMLError:
        raise ValueError('Invalid service settings YAML.') from None
    if not isinstance(raw, dict):
        raise ValueError('Settings must be a mapping.')
    for key in ('trusted_proxies', 'cors_origins'):
        if isinstance(raw.get(key), list):
            raw[key] = tuple(raw[key])
    if isinstance(raw.get('preinstalled'), dict) and isinstance(raw['preinstalled'].get('store_roots'), list):
        raw['preinstalled']['store_roots'] = tuple(raw['preinstalled']['store_roots'])
    if isinstance(raw.get('providers'), list):
        providers = []
        for entry in raw['providers']:
            if not isinstance(entry, dict):
                raise ValueError('Each provider must be a mapping.')
            providers.append({k: tuple(v) if k in ('chat', 'embedding') and isinstance(v, list) else v
                              for k, v in entry.items()})
        raw['providers'] = tuple(providers)
    return DeploymentSettings.model_validate(raw)
