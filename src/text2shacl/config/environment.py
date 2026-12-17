"""Environment-driven inference defaults and provider enabling (C22: the former health-check timeouts
HTTP_CONNECT_TIMEOUT_SECONDS, HTTP_READ_TIMEOUT_SECONDS and MODEL_TIMEOUT_SECONDS, read only by the retired
``inference.facade.validate_model`` of the former UI, are gone; run timeouts live in the run configuration)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Mapping


# ---------------------------------------------------------------------------
# Inference defaults
# ---------------------------------------------------------------------------

DEFAULT_GENERATION_MODEL = "system.ai.gemma-3-12b"
DEFAULT_EMBEDDING_MODEL = "system.ai.qwen3-embedding-0-6b"


def is_local_model_id(model_id: Any) -> bool:
    """Hugging Face repository ids look like ``org/model``; remote endpoint names do not."""
    return "/" in str(model_id or "")


# ---------------------------------------------------------------------------
# Deployment profiles and inference-provider policy
# ---------------------------------------------------------------------------

DEPLOYMENT_PROFILE_ENV = "TEXT2SHACL_DEPLOYMENT_PROFILE"
LOCAL_PROFILE = "local"
PUBLIC_PROFILE = "public"
HUGGINGFACE_PUBLIC_MESSAGE = (
    "Local inference is not available in this hosted version. "
    "Clone and run the project locally to use models on your own hardware."
)


@dataclass(frozen=True)
class ProviderPolicy:
    """Execution policy for one inference provider."""

    enabled: bool
    execution: str
    message: str = ""


@dataclass(frozen=True)
class DeploymentPolicy:
    """Non-secret capabilities attached to one deployment profile."""

    name: str
    audience: str
    description: str
    providers: Mapping[str, ProviderPolicy]


DEPLOYMENT_POLICIES = {
    LOCAL_PROFILE: DeploymentPolicy(
        name=LOCAL_PROFILE,
        audience="developer",
        description=(
            "Local development profile with remote Databricks and local Hugging Face "
            "inference available."
        ),
        providers={
            "databricks": ProviderPolicy(enabled=True, execution="remote"),
            "huggingface": ProviderPolicy(enabled=True, execution="local"),
        },
    ),
    PUBLIC_PROFILE: DeploymentPolicy(
        name=PUBLIC_PROFILE,
        audience="hosted-demo",
        description=(
            "Hosted demo profile with remote inference only; server-side local model "
            "execution is disabled."
        ),
        providers={
            "databricks": ProviderPolicy(enabled=True, execution="remote"),
            "huggingface": ProviderPolicy(
                enabled=False,
                execution="local",
                message=HUGGINGFACE_PUBLIC_MESSAGE,
            ),
        },
    ),
}
SUPPORTED_PROFILES = tuple(DEPLOYMENT_POLICIES)


class ProviderDisabledError(RuntimeError):
    """Raised when a request selects a provider disabled by deployment policy."""

    code = "provider_disabled"
    status = 403

    def __init__(self, provider: str, message: str = ""):
        self.provider = str(provider or "").strip().lower()
        super().__init__(message or f"Inference provider '{self.provider}' is disabled.")

def normalize_deployment_profile(value: Any) -> str:
    """Normalize and validate a deployment profile name."""
    profile = str(value or LOCAL_PROFILE).strip().lower()
    if profile not in SUPPORTED_PROFILES:
        choices = ", ".join(SUPPORTED_PROFILES)
        raise ValueError(f"deployment profile must be one of: {choices}")
    return profile


def get_deployment_profile() -> str:
    """Return the deployment profile configured for this process."""
    return normalize_deployment_profile(os.environ.get(DEPLOYMENT_PROFILE_ENV, LOCAL_PROFILE))


def get_deployment_policy(profile: str | None = None) -> DeploymentPolicy:
    """Return the declarative policy for a normalized deployment profile."""
    return DEPLOYMENT_POLICIES[normalize_deployment_profile(profile or get_deployment_profile())]


def provider_enabled(provider: str, profile: str | None = None) -> bool:
    """Return whether a provider may execute in the selected profile."""
    policy = get_deployment_policy(profile)
    normalized_provider = str(provider or "").strip().lower()
    provider_policy = policy.providers.get(normalized_provider)
    return provider_policy.enabled if provider_policy else True


def ensure_provider_enabled(provider: str, profile: str | None = None) -> None:
    """Raise a policy error if the provider cannot execute in this deployment."""
    normalized_provider = str(provider or "").strip().lower()
    if normalized_provider and not provider_enabled(normalized_provider, profile):
        message = HUGGINGFACE_PUBLIC_MESSAGE if normalized_provider == "huggingface" else ""
        raise ProviderDisabledError(normalized_provider, message)


