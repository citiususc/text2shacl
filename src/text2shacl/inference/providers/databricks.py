"""Databricks AI Gateway adapters for chat and embedding inference.

Retries and timeouts follow ``text2shacl.inference.policy`` — the run's
``RetryPolicy`` and ``TimeoutPolicy`` — and nothing else: no environment
variable changes them, and the OpenAI SDK's own retries are disabled.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import httpx
from openai import OpenAI

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable

from text2shacl.inference.defaults import DEFAULT_TEMPERATURE
from text2shacl.runtime.log import logger, register_credential
from text2shacl.config.environment import DEFAULT_EMBEDDING_MODEL, DEFAULT_GENERATION_MODEL
from text2shacl.inference.context import get_databricks_base_url, get_databricks_token
from text2shacl.inference.chat_template import (DEFAULT_CHAT_TEMPLATE_PROFILE, attach_record, diagnose_provider_error,
                                                resolve_chat_template_profile)
from text2shacl.inference.model_ids import normalize_databricks_model_id
from text2shacl.inference.policy import (
    ProviderError,
    ProviderCooldown,
    parse_retry_after,
    RetryPolicy,
    TimeoutPolicy,
    attempt_timeouts,
    call_with_policy,
    is_transient_status,
)
from text2shacl.inference.rate_limit import (RateLimitPolicy, Reservation, chain_limiters, estimate_input_tokens,
                                          limiter_for, scope_key)

# ---------------------------------------------------------------------------
# Default endpoint names
# ---------------------------------------------------------------------------
DEFAULT_LLM_MODEL_ID = DEFAULT_GENERATION_MODEL
DEFAULT_EMBEDDING_MODEL_ID = DEFAULT_EMBEDDING_MODEL


# The one normalization (a neutral module), shared with the chat template registry.
normalize_model_id = normalize_databricks_model_id

DEFAULT_GEN_MAX_NEW_TOKENS = 3000

# Module-level caches
_CHAT_LLM_CACHE: Dict[Tuple, Any] = {}


# ---------------------------------------------------------------------------
# Credentials helpers
# ---------------------------------------------------------------------------

_OPERATION_PATHS = ("/chat/completions", "/responses", "/embeddings")


def _get_credentials() -> Tuple[str, str]:
    token = get_databricks_token()
    register_credential(token)  # never in any text this process emits (text2shacl.runtime.log)
    base_url = get_databricks_base_url()

    if not token or not base_url:
        logger.error("Remote inference is not configured.")
        raise EnvironmentError(
            "Remote inference is not configured on this deployment."
        )

    base_url = base_url.rstrip("/")
    # DATABRICKS_BASE_URL is the OpenAI-compatible API base (the AI Gateway's ``.../ai-gateway/mlflow/v1`` or a
    # workspace's ``.../serving-endpoints``); the adapters append the operation. A base that already names one would
    # be posted to a doubled path, so it is a configuration error, not something to guess around.
    for operation in _OPERATION_PATHS:
        if base_url.endswith(operation):
            raise EnvironmentError(
                f"DATABRICKS_BASE_URL must be the API base, without the operation path '{operation}' "
                "(for example https://<workspace>/ai-gateway/mlflow/v1)."
            )

    logger.debug(f"Using Databricks base URL: {base_url}")
    return token, base_url


# OpenAI client -> used only for embeddings (no field renaming issues there).
# Cache per credential/base URL pair so different browser sessions can coexist.
_OAI_CLIENTS: Dict[Tuple[str, str], OpenAI] = {}


def _http_timeout(connect: float, read: float) -> httpx.Timeout:
    """One attempt's bounds: connect (and pool), read and write."""
    return httpx.Timeout(connect=connect, read=read, write=read, pool=connect)


def _is_transient_chat_error(exc: BaseException) -> bool:
    return isinstance(exc, httpx.TransportError) or (isinstance(exc, ProviderError) and exc.transient)


def _is_transient_embedding_error(exc: BaseException) -> bool:
    from openai import APIConnectionError, APIStatusError

    if isinstance(exc, APIConnectionError):  # connection errors and timeouts
        return True
    return isinstance(exc, APIStatusError) and is_transient_status(exc.status_code)


def _oai_client() -> OpenAI:
    """The OpenAI-compatible client, without its own retries: the policy retries."""
    token, base_url = _get_credentials()
    key = (base_url, token)
    if key not in _OAI_CLIENTS:
        logger.debug("Initializing OpenAI-compatible client for Databricks embeddings.")
        _OAI_CLIENTS[key] = OpenAI(api_key=token, base_url=base_url, max_retries=0)
    return _OAI_CLIENTS[key]

# ---------------------------------------------------------------------------
# Message parsing helpers
# ---------------------------------------------------------------------------
def _extract_text_from_chat_content(content: Any) -> str:
        """
        Normalize Databricks/OpenAI chat message content to plain text.

        Some models return:
        - a plain string
        Others may return:
        - a list of structured content parts
        """
        if content is None:
            return ""

        if isinstance(content, str):
            return content.strip()

        if isinstance(content, list):
            parts: List[str] = []

            for item in content:
                if isinstance(item, str):
                    if item.strip():
                        parts.append(item.strip())
                    continue

                if isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str) and text.strip():
                        parts.append(text.strip())
                        continue

                    # Defensive fallback for typed blocks
                    if item.get("type") in {"output_text", "text"}:
                        nested_text = item.get("text", "")
                        if isinstance(nested_text, str) and nested_text.strip():
                            parts.append(nested_text.strip())

            return "\n".join(parts).strip()

        return str(content).strip()



def _read_chat_completion(response) -> Tuple[str, Dict[str, Any]]:
    """The answer and metadata of a 200 chat completion. The answer is ``message.content`` only: a reasoning
    model's ``reasoning_content`` is never the answer. A body that is not a chat completion is a provider failure
    (non-transient: asking again would not change the gateway's contract), never a ``KeyError``."""
    try:
        data = response.json()
        choice = data["choices"][0]
        message = choice["message"]
        content = message.get("content")
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ProviderError(f"Databricks API returned an unexpected chat completion body ({type(exc).__name__}): "
                            f"{response.text[:300]}", transient=False, status=response.status_code) from None
    return (_extract_text_from_chat_content(content),
            {"finish_reason": choice.get("finish_reason"), "usage": data.get("usage") or {}})


# ---------------------------------------------------------------------------
# Chat Runnable — calls Databricks via httpx, controlling payload directly
# ---------------------------------------------------------------------------

class _DatabricksChatRunnable(Runnable):
    """
    LangChain Runnable that calls Databricks AI Gateway via httpx.

    Uses httpx instead of langchain-openai to avoid the automatic renaming
    of max_tokens → max_completion_tokens introduced in recent versions of
    the openai SDK, which Databricks AI Gateway does not support.

    Compatible with LangChain's pipe operator:
        chain = prompt | model | StrOutputParser()
        result = chain.invoke({...})
        results = chain.batch([{...}, {...}])
    """

    def __init__(
        self,
        model_id: str,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_GEN_MAX_NEW_TOKENS,
        top_p: float = 1.0,
        retry: Optional[RetryPolicy] = None,
        timeouts: Optional[TimeoutPolicy] = None,
        rate_limit: Optional[RateLimitPolicy] = None,
        attempt_limiter=None,
        chat_template_profile: str = DEFAULT_CHAT_TEMPLATE_PROFILE,
    ):
        self.model_id = model_id
        # How the messages are shaped for the model's chat template (text2shacl.inference.chat_template): resolved
        # once, for this backend and model; every call (invoke, stream, batch) is adapted by it.
        self.chat_template = resolve_chat_template_profile(chat_template_profile, "databricks", model_id)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.retry = retry or RetryPolicy()
        self.timeouts = timeouts or TimeoutPolicy()
        # Preventive admission shared by every process of the quota scope (off unless enabled).
        self.rate_limit = rate_limit if rate_limit is not None and rate_limit.enabled else None
        # An execution's own admission of every physical attempt (the service's daily budget),
        # chained before the rate limiter; None (Python/CLI) leaves the call exactly as without it.
        self.attempt_limiter = attempt_limiter

    # -----------------------------------------------------------------------
    # Message conversion
    # -----------------------------------------------------------------------
    def _to_openai_messages(self, messages) -> list:
        """Convert one prompt to OpenAI-format role/content dicts.

        Accepts a LangChain prompt value (what ``prompt | model`` passes), a list
        of message objects or plain dicts. A prompt value must be expanded here:
        stringifying it would send the whole prompt, system instructions
        included, as a single user message.
        """
        if hasattr(messages, "to_messages"):
            messages = messages.to_messages()
        elif not isinstance(messages, list):
            messages = [HumanMessage(content=str(messages))]
        result = []
        for m in messages:
            if isinstance(m, dict):
                result.append(m)
            elif isinstance(m, SystemMessage):
                result.append({"role": "system", "content": m.content})
            elif isinstance(m, HumanMessage):
                result.append({"role": "user", "content": m.content})
            elif isinstance(m, AIMessage):
                result.append({"role": "assistant", "content": m.content})
            elif isinstance(m, BaseMessage):
                role = getattr(m, "type", "user")
                if role == "human":
                    role = "user"
                elif role == "ai":
                    role = "assistant"
                result.append({"role": role, "content": m.content})
            else:
                result.append({"role": "user", "content": str(m)})
        return result

    # -----------------------------------------------------------------------
    # Core API call
    # -----------------------------------------------------------------------
    def _call_api(self, messages: list, chat_template_record: Optional[Dict[str, Any]] = None
                  ) -> Tuple[str, Dict[str, Any]]:
        """One logical call: attempts under the retry policy, all within the deadline.
        Retried: connection errors, timeouts, 408/429/5xx; anything else fails at once.
        Returns (text, metadata): the finish reason and the token usage the gateway
        reports, so that a reply cut off at the output limit can be told apart.
        ``messages`` are the submitted ones (already adapted to the chat template profile)."""
        token, base_url = _get_credentials()
        payload: Dict[str, Any] = {
            "model":       self.model_id,
            "messages":    messages,
            "max_tokens":  self.max_tokens,
            "temperature": self.temperature,
        }
        if self.top_p < 1.0:
            payload["top_p"] = self.top_p

        def attempt(deadline) -> str:
            connect, read = attempt_timeouts(self.timeouts, deadline)
            response = deadline.request(httpx.post,
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                json=payload,
                timeout=_http_timeout(connect, read),
            )
            if response.status_code == 200:
                return _read_chat_completion(response)
            # A chat template failure the provider reports reliably: deterministic, never retried (non-transient),
            # with its diagnosis; the provider's own text is kept in it. Any other status is unchanged.
            incompatible = diagnose_provider_error(response.status_code, response.text, self.chat_template,
                                                   chat_template_record)
            if incompatible is not None:
                raise incompatible
            raise ProviderError(f"Databricks API error {response.status_code}: {response.text[:500]}",
                                transient=is_transient_status(response.status_code), status=response.status_code,
                                retry_after_seconds=parse_retry_after(response.headers.get("Retry-After")))

        def on_retry(number, exc, wait):
            logger.warn(f"[CHAT] transient failure on model '{self.model_id}' ({type(exc).__name__}: {exc}); "
                        f"retry {number}/{self.retry.max_retries} in {wait:.1f}s.")

        limiter = reservation = None
        if self.rate_limit is not None:
            limiter = limiter_for(self.rate_limit, scope_key(self.rate_limit, "databricks", base_url, self.model_id),
                                  logger=logger.warn)
        limiter = chain_limiters(self.attempt_limiter, limiter)
        if limiter is not None:
            reservation = Reservation(output_tokens=self.max_tokens, input_tokens=estimate_input_tokens(messages))
        telemetry = {}
        content, meta = call_with_policy(attempt, self.retry, self.timeouts, is_transient=_is_transient_chat_error,
                                        on_retry=on_retry, telemetry=telemetry,
                                        cooldown=ProviderCooldown(base_url, self.model_id),
                                        limiter=limiter, reservation=reservation,
                                        usage_of=lambda result: result[1].get("usage"))
        meta["provider"] = telemetry
        return content, meta

    # -----------------------------------------------------------------------
    # Runnable interface
    # -----------------------------------------------------------------------
    def invoke(self, input, config=None, **kwargs) -> AIMessage:
        """Run one prompt value, message list or plain text through the gateway."""
        # The submitted messages: the conversation adapted to the chat template profile (refused here, before any
        # provider call, when the profile cannot represent it). The record reaches the trace with the reply.
        submitted, record = self.chat_template.apply(self._to_openai_messages(input))
        try:
            content, meta = self._call_api(submitted, record)
        except BaseException as exc:
            attach_record(exc, record)
            raise
        usage = meta.get("usage") or {}
        message = AIMessage(content=content, response_metadata={"finish_reason": meta.get("finish_reason"),
                                                                "model_name": self.model_id,
                                                                "provider": meta["provider"],
                                                                "chat_template_profile": record})
        if all(isinstance(usage.get(key), int) for key in ("prompt_tokens", "completion_tokens", "total_tokens")):
            message.usage_metadata = {"input_tokens": usage["prompt_tokens"], "output_tokens": usage["completion_tokens"],
                                      "total_tokens": usage["total_tokens"]}
        return message

    def stream(self, input, config=None, **kwargs):
        """Minimal stream support — yields the full response as one chunk."""
        result = self.invoke(input, config, **kwargs)
        yield result

    def batch(self, inputs, config=None, **kwargs) -> list:
        """Process a list of inputs sequentially."""
        logger.debug(
            f"Processing chat batch sequentially for model '{self.model_id}' "
            f"with {len(inputs)} input(s)."
        )
        return [self.invoke(i, config, **kwargs) for i in inputs]


# ---------------------------------------------------------------------------
# CHAT LLM
# ---------------------------------------------------------------------------

def get_chat_llm(
    llm_model_id: str = DEFAULT_LLM_MODEL_ID,
    kind: str = "generator",
    temperature: float = DEFAULT_TEMPERATURE,
    max_new_tokens: int = DEFAULT_GEN_MAX_NEW_TOKENS,
    retry: Optional[RetryPolicy] = None,
    timeouts: Optional[TimeoutPolicy] = None,
    rate_limit: Optional[RateLimitPolicy] = None,
    attempt_limiter=None,
    chat_template_profile: str = DEFAULT_CHAT_TEMPLATE_PROFILE,
) -> _DatabricksChatRunnable:
    """
    Return a LangChain Runnable for the evaluator or generator role.
    Implements the provider-neutral chat interface used by Text2SHACL.
    ``attempt_limiter``: an execution's admission of every physical attempt; such a wrapper belongs to that
    execution and is never cached (a later execution never inherits another's budget).
    ``chat_template_profile``: auto, multi_system or single_system (``text2shacl.inference.chat_template``).
    """
    llm_model_id = normalize_model_id(llm_model_id)
    retry, timeouts = retry or RetryPolicy(), timeouts or TimeoutPolicy()
    if attempt_limiter is not None:
        return _DatabricksChatRunnable(model_id=llm_model_id, temperature=temperature, max_tokens=int(max_new_tokens),
                                       retry=retry, timeouts=timeouts, rate_limit=rate_limit,
                                       attempt_limiter=attempt_limiter, chat_template_profile=chat_template_profile)
    # The policies are part of the key: a wrapper never carries another run's retries or timeouts.
    key = (
        llm_model_id,
        kind,
        round(float(temperature), 4),
        int(max_new_tokens),
        retry,
        timeouts,
        rate_limit if rate_limit is not None and rate_limit.enabled else None,
        # Two agents configured with different profiles never share a wrapper.
        chat_template_profile,
    )
    if key not in _CHAT_LLM_CACHE:
        logger.info(
            f"Creating chat LLM wrapper for endpoint '{llm_model_id}' "
            f"(kind={kind}, temperature={temperature:.2f}, max_tokens={max_new_tokens})."
        )
        _CHAT_LLM_CACHE[key] = _DatabricksChatRunnable(
            model_id=llm_model_id,
            temperature=temperature,
            max_tokens=int(max_new_tokens),
            retry=retry,
            timeouts=timeouts,
            rate_limit=rate_limit,
            chat_template_profile=chat_template_profile,
        )
    else:
        logger.debug(f"Reusing cached chat LLM wrapper for endpoint '{llm_model_id}' (kind={kind}).")
    return _CHAT_LLM_CACHE[key]


# ---------------------------------------------------------------------------
# EMBEDDINGS
# ---------------------------------------------------------------------------

class _DatabricksEmbeddings:
    """
    LangChain-compatible embeddings wrapper using a Databricks endpoint.

    Applies:
    - BGE-style query prefix on embed_query()
    - Batching to avoid oversized requests
    - Fixed throttle between batches to respect workspace QPS limits
    - The retry and timeout policy on transient provider failures
    """

    _QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    # Throughput settings (not behaviour): how many texts per request, and the
    # minimum interval between requests.
    _BATCH_SIZE = 8
    _THROTTLE_SECS = 1.0

    def __init__(self, endpoint: str, retry: Optional[RetryPolicy] = None,
                 timeouts: Optional[TimeoutPolicy] = None, attempt_limiter=None):
        self.endpoint = endpoint
        # Each physical attempt (each batch request, retries included) is admitted by the
        # execution's limiter when one is given (an "embedding" reservation); None: unchanged.
        self.attempt_limiter = attempt_limiter
        self.retry = retry or RetryPolicy()
        self.timeouts = timeouts or TimeoutPolicy()
        self.provider_stats = dict(attempts=0, retries=0, retry_wait_seconds=0.0, cooldown_wait_seconds=0.0)
        self._last_call_time: float = 0.0
        self._cancel_event = None

    def set_cancel_event(self, cancel_event) -> None:
        """Allow long throttled indexing jobs to be cancelled cooperatively."""
        self._cancel_event = cancel_event

    def _raise_if_cancelled(self) -> None:
        if self._cancel_event is not None and self._cancel_event.is_set():
            raise RuntimeError("Embedding request cancelled.")

    def _throttle(self) -> None:
        """Sleep if needed to ensure minimum interval between calls."""
        self._raise_if_cancelled()
        now = time.monotonic()
        elapsed = now - self._last_call_time
        if elapsed < self._THROTTLE_SECS:
            sleep_time = self._THROTTLE_SECS - elapsed
            logger.debug(
                f"Embedding throttle active for endpoint '{self.endpoint}'. "
                f"Sleeping {sleep_time:.2f}s."
            )
            if self._cancel_event is not None:
                if self._cancel_event.wait(sleep_time):
                    self._raise_if_cancelled()
            else:
                time.sleep(sleep_time)
        self._raise_if_cancelled()
        self._last_call_time = time.monotonic()

    def _embed_batch(self, batch: List[str]) -> List[List[float]]:
        """One batch under the retry and timeout policy."""

        def attempt(deadline):
            self._raise_if_cancelled()
            connect, read = attempt_timeouts(self.timeouts, deadline)
            response = deadline.request(_oai_client().embeddings.create, model=self.endpoint, input=batch,
                                                       timeout=_http_timeout(connect, read))
            usage = getattr(response, "usage", None)
            total = getattr(usage, "total_tokens", None) if usage is not None else None
            return ([item.embedding for item in sorted(response.data, key=lambda x: x.index)],
                    {"embedding_tokens": total} if isinstance(total, int) else None)

        def on_retry(number, exc, wait):
            logger.warn(f"Embedding transient failure on endpoint '{self.endpoint}' ({type(exc).__name__}); "
                        f"retry {number}/{self.retry.max_retries} in {wait:.1f}s.")

        def sleep(wait):
            if self._cancel_event is not None:
                if self._cancel_event.wait(wait):
                    self._raise_if_cancelled()
            else:
                time.sleep(wait)

        telemetry = {}
        # Avoid resolving credentials when coordination is disabled (also useful for offline SDK doubles).
        cooldown = ProviderCooldown(get_databricks_base_url() or "", self.endpoint) if self.retry.coordinate_cooldown else None
        reservation = None
        if self.attempt_limiter is not None:
            reservation = Reservation(output_tokens=0, input_tokens=estimate_input_tokens([{"content": text}
                                                                                          for text in batch]),
                                      kind="embedding")
        try:
            vectors, _usage = call_with_policy(attempt, self.retry, self.timeouts,
                                               is_transient=_is_transient_embedding_error,
                                               sleep=sleep, on_retry=on_retry, telemetry=telemetry,
                                               before_attempt=self._throttle, cooldown=cooldown,
                                               limiter=self.attempt_limiter, reservation=reservation,
                                               usage_of=lambda result: result[1])
            return vectors
        finally:
            for key in self.provider_stats:
                self.provider_stats[key] += telemetry.get(key, 0)

    def _embed(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of texts, batching to respect workspace QPS limits."""
        if not texts:
            logger.debug("Received empty embedding request.")
            return []

        all_embeddings: List[List[float]] = []
        total_batches = (len(texts) + self._BATCH_SIZE - 1) // self._BATCH_SIZE

        logger.info(
            f"Embedding {len(texts)} text(s) with endpoint '{self.endpoint}' "
            f"in {total_batches} batch(es) of up to {self._BATCH_SIZE}."
        )

        for i in range(0, len(texts), self._BATCH_SIZE):
            self._raise_if_cancelled()
            batch = texts[i : i + self._BATCH_SIZE]
            batch_num = i // self._BATCH_SIZE + 1
            logger.debug(
                f"Embedding batch {batch_num}/{total_batches} "
                f"for endpoint '{self.endpoint}' ({len(batch)} item(s))."
            )
            embeddings = self._embed_batch(batch)
            all_embeddings.extend(embeddings)

        logger.debug(
            f"Completed embedding request for endpoint '{self.endpoint}' "
            f"({len(all_embeddings)} embedding(s) returned)."
        )
        return all_embeddings

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> List[float]:
        logger.debug(f"Embedding query text with endpoint '{self.endpoint}'.")
        return self._embed([self._QUERY_PREFIX + text])[0]


def get_embedding_function(
    embedding_model_id: str = DEFAULT_EMBEDDING_MODEL_ID,
    retry: Optional[RetryPolicy] = None,
    timeouts: Optional[TimeoutPolicy] = None,
    attempt_limiter=None,
) -> _DatabricksEmbeddings:
    """
    Return a LangChain-compatible embeddings object backed by Databricks (``attempt_limiter``:).
    """
    embedding_model_id = normalize_model_id(embedding_model_id)
    logger.info(f"Creating embeddings wrapper for endpoint '{embedding_model_id}'.")
    return _DatabricksEmbeddings(endpoint=embedding_model_id, retry=retry, timeouts=timeouts,
                                 attempt_limiter=attempt_limiter)
