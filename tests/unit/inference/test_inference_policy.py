"""Provider retries and timeouts: one policy for every backend, from the run configuration only.

No network and no model: HTTP responses and SDK errors are scripted, the
clock and sleep are fakes, and the local (hugging_face) backend runs on stub
modules.

    python tests/unit/inference/test_inference_policy.py
"""

import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))

import httpx  # noqa: E402
import openai  # noqa: E402

import text2shacl.inference.providers.databricks as databricks  # noqa: E402
import text2shacl.inference.providers.local_store as local_store  # noqa: E402
from text2shacl.inference.models import ModelUnavailable, build_chat_model, check_model_available  # noqa: E402
from text2shacl.inference.policy import (  # noqa: E402
    ModelDeadlineExceeded,
    ProviderError,
    RetryPolicy,
    TimeoutPolicy,
    call_with_policy,
)

CHECKS = []
REQUEST = httpx.Request("POST", "https://databricks.example/serving-endpoints/chat/completions")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


class Clock:
    def __init__(self):
        self.now, self.sleeps = 0.0, []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def run(outcomes, retry, timeouts=TimeoutPolicy(), transient=lambda e: getattr(e, "transient", False),
        cost=0.0):
    """call_with_policy over scripted outcomes (an exception is raised, anything else returned)."""
    clock, calls = Clock(), []

    def attempt(deadline):
        calls.append(deadline.remaining())
        clock.now += cost
        outcome = outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    try:
        result = call_with_policy(attempt, retry, timeouts, is_transient=transient, sleep=clock.sleep, clock=clock)
    except BaseException as exc:
        result = exc
    return result, calls, clock.sleeps


def transient(status=503):
    return ProviderError(f"HTTP {status}", transient=True, status=status)


def response(status, content="ok"):
    body = {"choices": [{"message": {"content": content}}]} if status == 200 else {"error": "x"}
    return httpx.Response(status, json=body, request=REQUEST)


class Credentials:
    """Fake Databricks credentials in the environment for the duration of a block."""

    def __enter__(self):
        self.saved = {k: os.environ.get(k) for k in ("DATABRICKS_BASE_URL", "DATABRICKS_TOKEN")}
        os.environ["DATABRICKS_BASE_URL"] = "https://databricks.example/serving-endpoints"
        os.environ["DATABRICKS_TOKEN"] = "fake-token"

    def __exit__(self, *exc):
        for key, value in self.saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def chat(script, retry, timeouts=TimeoutPolicy(), env=None):
    """One Databricks chat call over scripted HTTP outcomes; returns (result, the timeouts each attempt used)."""
    seen, original_post, original_sleep = [], databricks.httpx.post, databricks.time.sleep

    def post(url, headers, json, timeout):
        seen.append(timeout)
        outcome = script.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    databricks.httpx.post = post
    import text2shacl.inference.policy as policy
    original_policy_sleep = policy.time.sleep
    policy.time.sleep = lambda seconds: None
    saved_env = {k: os.environ.get(k) for k in (env or {})}
    os.environ.update(env or {})
    try:
        with Credentials():
            runnable = databricks._DatabricksChatRunnable("system.ai.m", retry=retry, timeouts=timeouts)
            try:
                result = runnable.invoke([{"role": "user", "content": "hi"}]).content
            except BaseException as exc:
                result = exc
    finally:
        databricks.httpx.post, databricks.time.sleep = original_post, original_sleep
        policy.time.sleep = original_policy_sleep
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return result, seen


def main():
    # -- the policy -------------------------------------------------------------------------------------------
    policy = RetryPolicy(max_retries=3, initial_delay_seconds=1.0, backoff_multiplier=2.0, max_delay_seconds=30.0)
    result, calls, sleeps = run([transient(), transient(429), "done"], policy)
    check("two transient failures, then success: 3 attempts, delays 1s then 2s (exponential)",
          result == "done" and len(calls) == 3 and sleeps == [1.0, 2.0])
    result, calls, sleeps = run([transient()] * 4, policy)
    check("max_retries 3: the initial call plus 3 retries, then the last error is raised",
          isinstance(result, ProviderError) and len(calls) == 4 and sleeps == [1.0, 2.0, 4.0])
    result, calls, sleeps = run([transient(), "done"], RetryPolicy(max_retries=0))
    check("max_retries 0: no retry at all", isinstance(result, ProviderError) and len(calls) == 1 and sleeps == [])
    result, calls, _ = run([ProviderError("HTTP 400", transient=False, status=400), "done"], policy)
    check("a non-transient failure is never retried", isinstance(result, ProviderError) and len(calls) == 1)
    result, calls, _ = run([ValueError("invalid model output"), "done"], policy)
    check("an error that is not a provider failure (e.g. invalid output) is never retried",
          isinstance(result, ValueError) and len(calls) == 1)
    capped = RetryPolicy(max_retries=6, initial_delay_seconds=1.0, backoff_multiplier=10.0, max_delay_seconds=30.0)
    _, _, sleeps = run([transient()] * 6 + ["done"], capped, TimeoutPolicy(model_seconds=10_000))
    check(f"backoff is capped by max_delay_seconds: {sleeps}", sleeps == [1.0, 10.0, 30.0, 30.0, 30.0, 30.0])

    # model_seconds: the deadline of the whole logical call, retries and delays included
    result, calls, sleeps = run([transient()] * 10, RetryPolicy(max_retries=10, initial_delay_seconds=4.0,
                                                                backoff_multiplier=1.0),
                                TimeoutPolicy(model_seconds=10.0), cost=1.0)
    check(f"model_seconds 10 with 10 retries allowed: the deadline stops it, never 10 retries "
          f"({len(calls)} attempts, delays {sleeps})",
          isinstance(result, ModelDeadlineExceeded) and len(calls) == 2 and sum(sleeps) + len(calls) <= 10.0)
    check("each attempt is told the time left in the call", calls[0] == 10.0 and calls[1] == 5.0)

    after = ProviderError("slow", transient=True, status=429, retry_after_seconds=3.0)
    result, calls, sleeps = run([after, "done"], RetryPolicy())
    check("provider Retry-After extends default backoff", result == "done" and sleeps == [3.0])
    result, calls, sleeps = run([after, "done"], RetryPolicy(respect_retry_after=False))
    check("Retry-After opt-out preserves default delay", result == "done" and sleeps == [1.0])

    # -- Databricks chat ----------------------------------------------------------------------------------------
    result, seen = chat([response(429), response(503), response(200, "answer")], policy)
    check("Databricks chat: 429 and 503 are transient and retried, then the answer", result == "answer"
          and len(seen) == 3)
    result, seen = chat([httpx.ConnectError("refused", request=REQUEST), response(200, "answer")], policy)
    check("Databricks chat: a connection error is retried", result == "answer" and len(seen) == 2)
    result, seen = chat([httpx.ReadTimeout("slow", request=REQUEST), response(200, "answer")], policy)
    check("Databricks chat: a read timeout is retried", result == "answer" and len(seen) == 2)
    result, seen = chat([response(400), response(200)], policy)
    check("Databricks chat: 400 fails at once (not transient)", isinstance(result, ProviderError)
          and result.status == 400 and len(seen) == 1)
    result, seen = chat([response(401), response(200)], policy)
    check("Databricks chat: 401 fails at once", isinstance(result, ProviderError) and len(seen) == 1)
    result, seen = chat([response(429)] * 5, RetryPolicy(max_retries=2))
    check("Databricks chat: max_retries 2 means 3 attempts in all (not 2)",
          isinstance(result, ProviderError) and len(seen) == 3)
    timeouts = TimeoutPolicy(connect_seconds=7.0, read_seconds=90.0, model_seconds=600.0)
    result, seen = chat([response(200)], policy, timeouts)
    check("Databricks chat: connect_seconds -> connect/pool, read_seconds -> read/write, per attempt",
          (seen[0].connect, seen[0].pool, seen[0].read, seen[0].write) == (7.0, 7.0, 90.0, 90.0))
    result, seen = chat([response(200)], policy, TimeoutPolicy(connect_seconds=60.0, read_seconds=1800.0,
                                                              model_seconds=30.0))
    check("Databricks chat: an attempt never gets more time than the call's deadline (read <= model_seconds)",
          seen[0].read <= 30.0 and seen[0].connect <= 30.0)
    env = {"DATABRICKS_CHAT_MAX_RETRIES": "0", "DATABRICKS_CHAT_RETRY_DELAY": "999",
           "HTTP_CONNECT_TIMEOUT_SECONDS": "1", "HTTP_READ_TIMEOUT_SECONDS": "1", "MODEL_TIMEOUT_SECONDS": "1"}
    result, seen = chat([response(503), response(503), response(200, "answer")], policy, timeouts, env=env)
    check("the environment no longer controls retries or timeouts: with DATABRICKS_CHAT_MAX_RETRIES=0 and 1s "
          "HTTP/MODEL timeouts set, the policy's retries and timeouts apply",
          result == "answer" and len(seen) == 3 and seen[0].connect == 7.0 and seen[0].read == 90.0)

    # -- Databricks embeddings ------------------------------------------------------------------------------------
    with Credentials():
        databricks._OAI_CLIENTS.clear()
        client = databricks._oai_client()
    check("Databricks embeddings: the OpenAI client has its own retries disabled (max_retries 0)",
          client.max_retries == 0)

    class FakeEmbeddings:
        def __init__(self, script):
            self.script, self.timeouts = script, []

        def create(self, model, input, timeout):
            self.timeouts.append(timeout)
            outcome = self.script.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return types.SimpleNamespace(data=[types.SimpleNamespace(index=0, embedding=[0.1, 0.2])])

    def embed(script, retry):
        fake = FakeEmbeddings(script)
        original = databricks._oai_client
        databricks._oai_client = lambda: types.SimpleNamespace(embeddings=fake)
        import text2shacl.inference.policy as policy_module
        original_sleep = policy_module.time.sleep
        policy_module.time.sleep = lambda seconds: None
        try:
            embedder = databricks._DatabricksEmbeddings("system.ai.e", retry=retry,
                                                        timeouts=TimeoutPolicy(connect_seconds=5, read_seconds=50))
            embedder._THROTTLE_SECS = 0
            embedder._cancel_event = types.SimpleNamespace(wait=lambda s: False, is_set=lambda: False)
            try:
                return embedder.embed_query("hello"), fake
            except BaseException as exc:
                return exc, fake
        finally:
            databricks._oai_client = original
            policy_module.time.sleep = original_sleep

    rate = openai.RateLimitError("slow down", response=httpx.Response(429, request=REQUEST), body=None)
    server = openai.InternalServerError("boom", response=httpx.Response(503, request=REQUEST), body=None)
    bad = openai.BadRequestError("bad", response=httpx.Response(400, request=REQUEST), body=None)
    connection = openai.APIConnectionError(request=REQUEST)
    result, fake = embed([rate, server, connection, "ok"], RetryPolicy(max_retries=3))
    check("Databricks embeddings: 429, 5xx and connection errors are retried under the policy",
          result == [0.1, 0.2] and len(fake.timeouts) == 4)
    result, fake = embed([bad, "ok"], RetryPolicy(max_retries=3))
    check("Databricks embeddings: 400 fails at once", isinstance(result, openai.BadRequestError)
          and len(fake.timeouts) == 1)
    result, fake = embed([rate, "ok"], RetryPolicy(max_retries=0))
    check("Databricks embeddings: semantic_ranking max_retries 0 -> no retry", isinstance(result, openai.RateLimitError))
    check("Databricks embeddings: each request gets the policy's connect/read timeouts",
          (fake.timeouts[0].connect, fake.timeouts[0].read) == (5, 50))
    check("no module of text2shacl.inference reads a retry or timeout from the environment",
          # The adapters live in text2shacl/inference/providers/, policy.py and models.py one level up.
          not any(name in open(path).read() for path in (databricks.__file__,
                                                          os.path.join(os.path.dirname(os.path.dirname(databricks.__file__)), "policy.py"),
                                                          os.path.join(os.path.dirname(os.path.dirname(databricks.__file__)), "models.py"))
                  for name in ("DATABRICKS_CHAT_MAX_RETRIES", "DATABRICKS_EMBED_MAX_RETRIES", "MODEL_TIMEOUT_SECONDS",
                               "HTTP_READ_TIMEOUT_SECONDS", "HTTP_CONNECT_TIMEOUT_SECONDS", "operational_settings")))

    # -- explicit backends, caches, availability ------------------------------------------------------------------
    with Credentials():
        a = build_chat_model(backend="databricks", model="gpt-oss-120b", temperature=0.0, max_new_tokens=100,
                             retry=RetryPolicy(max_retries=1), timeouts=TimeoutPolicy(), role="grounder")
        b = build_chat_model(backend="databricks", model="gpt-oss-120b", temperature=0.0, max_new_tokens=100,
                             retry=RetryPolicy(max_retries=5), timeouts=TimeoutPolicy(), role="grounder")
    check("the backend is explicit; a cached wrapper never carries another policy",
          a is not b and (a.retry.max_retries, b.retry.max_retries) == (1, 5) and a.model_id == "system.ai.gpt-oss-120b")
    saved = {k: os.environ.pop(k, None) for k in ("DATABRICKS_BASE_URL", "DATABRICKS_TOKEN")}
    try:
        try:
            check_model_available("databricks", "gpt-oss-120b")
            missing = None
        except ModelUnavailable as exc:
            missing = str(exc)
    finally:
        os.environ.update({k: v for k, v in saved.items() if v is not None})
    check("databricks without credentials: unavailable before the run (the names, never values)",
          missing is not None and "DATABRICKS_TOKEN" in missing)
    with Credentials():
        check_model_available("databricks", "gpt-oss-120b")
    check("databricks with credentials: available", True)

    # The local backend on stub modules (no torch or huggingface_hub needed here).
    stubs = {}
    for name in ("torch", "torch.nn", "torch.nn.functional", "huggingface_hub"):
        if name not in sys.modules:
            stubs[name] = sys.modules[name] = types.ModuleType(name)
    sys.modules["torch"].nn = sys.modules["torch.nn"]
    sys.modules["torch.nn"].functional = sys.modules["torch.nn.functional"]
    original_cached = local_store.cached_model_path
    try:
        local_store.cached_model_path = lambda model: (_ for _ in ()).throw(
            local_store.LocalModelNotDownloaded(f"Local model '{model}' has not been downloaded."))
        try:
            check_model_available("hugging_face", "openai/gpt-oss-20b")
            message = None
        except ModelUnavailable as exc:
            message = str(exc)
        check("hugging_face model not downloaded: a preflight error, never a download",
              message is not None and "not downloaded" in message)
        local_store.cached_model_path = lambda model: "/models/" + model
        os.environ["TEXT2SHACL_DEPLOYMENT_PROFILE"] = "public"
        try:
            check_model_available("hugging_face", "openai/gpt-oss-20b")
            local = build_chat_model(backend="hugging_face", model="openai/gpt-oss-20b", temperature=0.0,
                                     max_new_tokens=100, retry=RetryPolicy(),
                                     timeouts=TimeoutPolicy(model_seconds=321.0), role="grounder")
            refused = None
        except Exception as exc:
            refused, local = exc, None
        finally:
            os.environ.pop("TEXT2SHACL_DEPLOYMENT_PROFILE", None)
        check("TEXT2SHACL_DEPLOYMENT_PROFILE=public does not restrict an explicit hugging_face model (that policy belongs "
              "to the API/UI, not to inference)", refused is None and local is not None)
        check("hugging_face: model_seconds bounds the local generation (max_time)",
              local is not None and local.timeouts.model_seconds == 321.0)
    finally:
        local_store.cached_model_path = original_cached
        for name in stubs:
            sys.modules.pop(name, None)

    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
