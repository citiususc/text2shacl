"""Models built from an explicit backend: the run configuration's way in.

Unlike the request-scoped facade (``text2shacl.inference.facade.get_chat_llm``), nothing
here is inferred: the backend is named (``databricks`` or ``hugging_face``),
never guessed from a model id or read from a context, and no deployment
policy applies — a deployment restricts what its users may request before a
configuration is built, never inside inference.
"""

from __future__ import annotations

import importlib

from text2shacl.inference.policy import RetryPolicy, TimeoutPolicy

BACKENDS = ("databricks", "hugging_face")


class ModelUnavailable(RuntimeError):
    """A configured model cannot run here: missing credentials, a local model
    not downloaded, or missing optional dependencies. Raised before a run."""


def _check(backend: str) -> None:
    if backend not in BACKENDS:
        raise ValueError(f"unknown inference backend {backend!r}; expected one of {', '.join(BACKENDS)}")


def build_chat_model(*, backend: str, model: str, temperature: float, max_new_tokens: int, retry: RetryPolicy,
                     timeouts: TimeoutPolicy, role: str = "generator", rate_limit=None, attempt_limiter=None,
                     chat_template_profile: str = "auto"):
    """A chat model (a LangChain Runnable) for one agent role. ``rate_limit`` (a ``RateLimitPolicy``):
    preventive admission shared across processes; only the databricks backend supports it. ``attempt_limiter``: an
    execution's admission of every physical attempt, chained before the rate limiter.
    ``chat_template_profile``: how its messages are shaped for the model's chat template (auto, multi_system,
    single_system: ``text2shacl.inference.chat_template``); resolved by the adapter for this backend and model."""
    _check(backend)
    extra = {"attempt_limiter": attempt_limiter} if attempt_limiter is not None else {}
    extra["chat_template_profile"] = chat_template_profile
    if backend == "databricks":
        from text2shacl.inference.providers import databricks
        return databricks.get_chat_llm(model, role, temperature, max_new_tokens, retry=retry, timeouts=timeouts,
                                       rate_limit=rate_limit, **extra)
    if rate_limit is not None and rate_limit.enabled:
        raise ValueError("the preventive rate limit is supported only by the databricks backend")
    from text2shacl.inference.providers import huggingface
    return huggingface.get_chat_llm(model, role, temperature, max_new_tokens, retry=retry, timeouts=timeouts,
                                    **extra)


def build_embeddings(*, backend: str, model: str, retry: RetryPolicy, timeouts: TimeoutPolicy, attempt_limiter=None):
    """An embeddings object (``embed_query`` / ``embed_documents``); ``attempt_limiter``: (Databricks)."""
    _check(backend)
    if backend == "databricks":
        from text2shacl.inference.providers import databricks
        return databricks.get_embedding_function(model, retry=retry, timeouts=timeouts,
                                                 **({"attempt_limiter": attempt_limiter}
                                                    if attempt_limiter is not None else {}))
    from text2shacl.inference.providers import huggingface
    return huggingface.get_embedding_function(model)


def check_model_available(backend: str, model: str) -> None:
    """Whether ``model`` can run on ``backend`` here, without calling it and
    without downloading anything. Raises ``ModelUnavailable`` otherwise."""
    _check(backend)
    if backend == "databricks":
        from text2shacl.inference.context import get_databricks_base_url, get_databricks_token
        missing = [name for name, value in (("DATABRICKS_BASE_URL", get_databricks_base_url()),
                                            ("DATABRICKS_TOKEN", get_databricks_token())) if not value]
        if missing:
            raise ModelUnavailable(f"the databricks backend needs {' and '.join(missing)} in the environment")
        return
    try:
        from text2shacl.inference.providers.local_store import LocalModelNotDownloaded, cached_model_path
        importlib.import_module("huggingface_hub")  # the local backend's dependency
    except ImportError as exc:
        raise ModelUnavailable(f"the hugging_face backend needs Text2SHACL's optional local dependencies "
                               f"(pip install 'text2shacl-shacl[local]'): {exc}")
    try:
        cached_model_path(model)
    except LocalModelNotDownloaded:
        raise ModelUnavailable(f"the hugging_face model {model!r} is not downloaded; Text2SHACL never downloads a model "
                               f"during a run")

