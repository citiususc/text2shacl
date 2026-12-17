"""The Databricks chat adapter's request and reply contract (2026-11-27 development, Part 1).

No network: ``httpx.post`` is replaced by a recorder that returns scripted responses.

Contract:
- ``DATABRICKS_BASE_URL`` is the OpenAI-compatible API base (the AI Gateway's ``.../ai-gateway/mlflow/v1``, or a
  workspace's ``.../serving-endpoints``); the adapter appends exactly one ``/chat/completions``.
- A base URL that already names an operation (``/chat/completions``, ``/responses``, ``/embeddings``) is a
  configuration error raised before any request, never a doubled path.
- The final answer is ``message.content``; ``reasoning_content`` is never the answer.
- A 200 whose body is not a chat completion is a non-transient ``ProviderError``, not a ``KeyError``.
- No error message carries the token.

    python tests/unit/inference/test_databricks_client.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

import httpx  # noqa: E402

import text2shacl.inference.providers.databricks as databricks  # noqa: E402
from text2shacl.inference.context import inference_config  # noqa: E402
from text2shacl.inference.policy import ProviderError, RetryPolicy  # noqa: E402

CHECKS = []
TOKEN = "dapi-SECRET-never-printed"


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def completion(message, finish="stop", usage=None):
    return {"object": "chat.completion", "model": "gpt-oss-120b-080525",
            "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "choices": [{"index": 0, "finish_reason": finish, "message": message}]}


def call(base_url, responses):
    """One ``invoke`` with scripted responses; returns (reply or exception, urls posted)."""
    urls, original = [], databricks.httpx.post

    def post(url, headers=None, json=None, timeout=None):
        urls.append(url)
        status, body = responses.pop(0)
        request = httpx.Request("POST", url)
        if isinstance(body, (dict, list)):
            return httpx.Response(status, json=body, request=request)
        return httpx.Response(status, text=body, request=request)

    databricks.httpx.post = post
    try:
        with inference_config({"databricks": {"base_url": base_url, "token": TOKEN}}):
            runnable = databricks._DatabricksChatRunnable("system.ai.gpt-oss-120b", retry=RetryPolicy(max_retries=0))
            try:
                return runnable.invoke("hi"), urls
            except Exception as exc:  # the outcome under test
                return exc, urls
    finally:
        databricks.httpx.post = original


OK = (200, completion({"role": "assistant", "content": "hello"}))

# C1/C2: one /chat/completions on the documented bases, trailing slash or not.
for name, base, expected in (
        ("gateway base", "https://h.example/ai-gateway/mlflow/v1", "https://h.example/ai-gateway/mlflow/v1/chat/completions"),
        ("gateway base, trailing slash", "https://h.example/ai-gateway/mlflow/v1/",
         "https://h.example/ai-gateway/mlflow/v1/chat/completions"),
        ("gateway host base", "https://123.ai-gateway.cloud.databricks.com/mlflow/v1",
         "https://123.ai-gateway.cloud.databricks.com/mlflow/v1/chat/completions"),
        ("serving-endpoints base", "https://h.example/serving-endpoints", "https://h.example/serving-endpoints/chat/completions")):
    reply, urls = call(base, [OK])
    check(f"C1 {name}: posts exactly {expected}", urls == [expected] and getattr(reply, "content", None) == "hello")

# C3: an operation-suffixed base is rejected before any request; the message never carries the token.
for suffix in ("/chat/completions", "/responses", "/embeddings", "/chat/completions/"):
    reply, urls = call("https://h.example/ai-gateway/mlflow/v1" + suffix, [OK])
    check(f"C3 base ending in {suffix!r}: configuration error, no request",
          isinstance(reply, EnvironmentError) and urls == [] and "DATABRICKS_BASE_URL" in str(reply)
          and TOKEN not in str(reply))

# C4: reasoning_content is never the answer.
reply, _ = call("https://h.example/ai-gateway/mlflow/v1",
                [(200, completion({"role": "assistant", "content": "the answer", "reasoning_content": "thinking..."}))])
check("C4 content is the answer, reasoning_content ignored", getattr(reply, "content", None) == "the answer")

# C5: an empty answer cut at the limit stays visible as finish_reason length (characterization).
reply, _ = call("https://h.example/ai-gateway/mlflow/v1",
                [(200, completion({"role": "assistant", "content": None, "reasoning_content": "long thought"},
                                  finish="length"))])
check("C5 content None at the limit: empty text, finish_reason length",
      getattr(reply, "content", None) == "" and reply.response_metadata.get("finish_reason") == "length")

# C6: a 200 that is not a chat completion is a non-transient ProviderError.
for name, body in (("no choices", {"object": "chat.completion", "choices": []}),
                   ("no message", {"choices": [{"index": 0, "finish_reason": "stop"}]}),
                   ("not JSON", "<html>gateway</html>"),
                   ("a list", [1, 2])):
    reply, urls = call("https://h.example/ai-gateway/mlflow/v1", [(200, body)])
    check(f"C6 200 with {name}: non-transient ProviderError",
          isinstance(reply, ProviderError) and not reply.transient and len(urls) == 1 and TOKEN not in str(reply))

# C7: the original provider 400 stays a non-transient ProviderError with the provider's message.
reply, urls = call("https://h.example/ai-gateway/mlflow/v1",
                   [(400, '{"error_code":"BAD_REQUEST","message":"Cannot create or query foundation model endpoints, '
                          'please try again later."}')])
check("C7 the provider's 400: non-transient ProviderError, message kept, no token",
      isinstance(reply, ProviderError) and not reply.transient and reply.status == 400
      and "Cannot create or query" in str(reply) and TOKEN not in str(reply) and len(urls) == 1)

# C8: usage is mapped to LangChain usage metadata.
reply, _ = call("https://h.example/ai-gateway/mlflow/v1", [OK])
check("C8 usage metadata mapped", getattr(reply, "usage_metadata", None)
      == {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15})

reply, _ = call("https://h.example/ai-gateway/mlflow/v1", [OK])
provider = reply.response_metadata.get("provider", {})
check("C9 successful reply carries provider telemetry", provider.get("attempts") == 1
      and provider.get("retries") == 0 and provider.get("retry_statuses") == []
      and len(provider.get("attempt_seconds", [])) == 1 and provider.get("retry_wait_seconds") == 0.0
      and provider.get("cooldown_wait_seconds") == 0.0 and TOKEN not in str(provider))
reply, _ = call("https://h.example/ai-gateway/mlflow/v1", [(503, "unavailable")])
check("C10 final provider failure carries telemetry", isinstance(reply, ProviderError)
      and reply.provider_telemetry["attempts"] == 1 and reply.provider_telemetry["retries"] == 0)

print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
sys.exit(0 if all(CHECKS) else 1)
