"""An execution's attempt limiter admits every physical provider attempt — offline: fake HTTP, fake
SDK clients and fake local generation; no provider is ever reached.

    python tests/unit/inference/test_attempt_limiter.py

Contract under test:
* ``Reservation.kind`` (chat | embedding), default chat; an unknown kind is refused.
* ``chain_limiters``: None alone is None, one limiter is itself (no wrapper), several are admitted in order (the
  attempt limiter before the provider's rate limiter); a later refusal releases the earlier admissions; settlement
  and release reach every limiter.
* Databricks chat, Databricks in-run embeddings, ``DatabricksEmbeddingProvider`` (its own loop) and the local HF chat
  admit EACH physical attempt (retries included) through the attempt limiter, settle it with the reported usage, and a
  refusal (``RunInterrupted("budget")``) propagates before anything is sent — never caught as a provider error.
* A chat wrapper with an attempt limiter belongs to its execution: never taken from, nor put in, the process cache.
* Without an attempt limiter every call is exactly as before (no admission at all).
* The service's daily budget counts an embedding reservation as embedding tokens.
"""
import os
import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))

import httpx  # noqa: E402

from text2shacl.inference import models as inference_models  # noqa: E402
from text2shacl.inference.context import inference_config  # noqa: E402
from text2shacl.inference.policy import ProviderError, RetryPolicy  # noqa: E402
from text2shacl.inference.providers import databricks as db  # noqa: E402
from text2shacl.inference.rate_limit import ChainedLimiter, Reservation, chain_limiters  # noqa: E402
from text2shacl.ontology.embeddings.embeddings import DatabricksEmbeddingProvider, EmbeddingModelSpec  # noqa: E402
from text2shacl.runtime.run_control import RunInterrupted  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


class RecordingLimiter:
    """The limiter protocol, recording every admission, settlement and release in one shared journal."""

    def __init__(self, name, journal, refuse_at=None, fail_with=None):
        self.name, self.journal, self.refuse_at, self.fail_with = name, journal, refuse_at, fail_with
        self.acquired = 0

    def acquire(self, reservation, *, remaining, telemetry=None):
        self.acquired += 1
        if self.refuse_at is not None and self.acquired == self.refuse_at:
            self.journal.append((self.name, "refused", reservation.kind))
            raise (self.fail_with or RunInterrupted("budget", f"{self.name} refused (test)"))
        self.journal.append((self.name, "acquire", reservation.kind, reservation.input_tokens,
                             reservation.output_tokens))
        return SimpleNamespace(owner=self.name, n=self.acquired, settled=False)

    def settle(self, ticket, **outcome):
        ticket.settled = True
        self.journal.append((self.name, "settle", ticket.n, outcome.get("succeeded", False), outcome.get("usage"),
                             outcome.get("status")))

    def release(self, ticket, **kwargs):
        ticket.settled = True
        self.journal.append((self.name, "release", ticket.n))


def of(journal, name, what=None):
    return [entry for entry in journal if entry[0] == name and (what is None or entry[1] == what)]


# -- Reservation and the chain -------------------------------------------------------------------------------------

def reservation_checks():
    check("a Reservation's kind is chat by default", Reservation(10, 5).kind == "chat")
    check("an embedding Reservation says so", Reservation(0, 5, kind="embedding").kind == "embedding")
    try:
        Reservation(1, 1, kind="image")
        refused = False
    except ValueError:
        refused = True
    check("an unknown reservation kind is refused", refused)


def chain_checks():
    journal = []
    first, second = RecordingLimiter("budget", journal), RecordingLimiter("rate", journal)
    check("no limiter: chain_limiters gives None", chain_limiters(None, None) is None)
    check("one limiter: chain_limiters gives it unwrapped (behaviour and telemetry unchanged)",
          chain_limiters(None, second) is second and chain_limiters(first, None) is first)
    chain = chain_limiters(first, second)
    ticket = chain.acquire(Reservation(7, 3), remaining=lambda: 10.0)
    check("two limiters: admitted in order, the attempt limiter first",
          isinstance(chain, ChainedLimiter) and [e[:2] for e in journal] == [("budget", "acquire"), ("rate", "acquire")])
    chain.settle(ticket, succeeded=True, usage={"prompt_tokens": 2})
    chain.settle(ticket, succeeded=True, usage={"prompt_tokens": 2})
    check("settlement reaches every limiter, once",
          len(of(journal, "budget", "settle")) == 1 and len(of(journal, "rate", "settle")) == 1 and ticket.settled)

    journal = []
    first = RecordingLimiter("budget", journal)
    second = RecordingLimiter("rate", journal, refuse_at=1, fail_with=TimeoutError("rate wait exceeded"))
    try:
        chain_limiters(first, second).acquire(Reservation(7, 3), remaining=lambda: 10.0)
        raised = None
    except TimeoutError as exc:
        raised = exc
    check("a later limiter's refusal releases the earlier admission (never sent: nothing consumed) and propagates",
          raised is not None and of(journal, "budget", "release") == [("budget", "release", 1)]
          and not of(journal, "budget", "settle"))

    journal = []
    first = RecordingLimiter("budget", journal, refuse_at=1)
    second = RecordingLimiter("rate", journal)
    try:
        chain_limiters(first, second).acquire(Reservation(7, 3), remaining=lambda: 10.0)
        raised = None
    except RunInterrupted as exc:
        raised = exc
    check("the attempt limiter's refusal stops before the rate limiter is asked",
          raised is not None and raised.reason == "budget" and second.acquired == 0)

    class FailingSettle(RecordingLimiter):
        def settle(self, ticket, **outcome):
            raise RuntimeError("ledger down")

    journal = []
    first, second = FailingSettle("budget", journal), RecordingLimiter("rate", journal)
    chain = chain_limiters(first, second)
    ticket = chain.acquire(Reservation(1, 1), remaining=lambda: 10.0)
    try:
        chain.settle(ticket, succeeded=True)
        raised = None
    except RuntimeError as exc:
        raised = exc
    check("a settlement failure of one limiter never skips the others (the failure is re-raised after)",
          raised is not None and len(of(journal, "rate", "settle")) == 1)

    class InterruptedSettle(RecordingLimiter):  # review finding 4: a BaseException as well
        def settle(self, ticket, **outcome):
            raise KeyboardInterrupt

        def release(self, ticket, **kwargs):
            raise KeyboardInterrupt

    for method in ("settle", "release"):
        journal = []
        first, second = InterruptedSettle("budget", journal), RecordingLimiter("rate", journal)
        chain = chain_limiters(first, second)
        ticket = chain.acquire(Reservation(1, 1), remaining=lambda: 10.0)
        try:
            getattr(chain, method)(ticket, **({"succeeded": True} if method == "settle" else {}))
            raised = None
        except KeyboardInterrupt as exc:
            raised = exc
        check(f"an interrupt ({method}) in one limiter still reaches the others, then propagates (never hidden)",
              raised is not None and len(of(journal, "rate", method)) == 1)

    class CancelSettle(RecordingLimiter):  # An ordinary failure first, an interrupt later
        def settle(self, ticket, **outcome):
            super().settle(ticket, **outcome)
            raise RunInterrupted("cancel", "cancelled during settlement (test)")

    journal = []
    first, second, third = (FailingSettle("budget", journal), CancelSettle("rate", journal),
                            RecordingLimiter("third", journal))
    chain = ChainedLimiter(first, second, third)
    ticket = chain.acquire(Reservation(1, 1), remaining=lambda: 10.0)
    try:
        chain.settle(ticket, succeeded=True)
        raised = None
    except BaseException as exc:  # noqa: BLE001 - what propagates is the subject
        raised = exc
    check("an interrupt wins over an earlier ordinary failure (a caller may swallow the latter, never the former); "
          "every limiter visited", isinstance(raised, RunInterrupted) and raised.reason == "cancel"
          and len(of(journal, "rate", "settle")) == 1 and len(of(journal, "third", "settle")) == 1)


# -- Databricks chat -------------------------------------------------------------------------------------------------

REQUEST = httpx.Request("POST", "https://fake.example/chat/completions")


def response(status, usage=None):
    return httpx.Response(status, request=REQUEST, json={"choices": [{"message": {"content": "ok"},
                                                                      "finish_reason": "stop"}],
                                                         "usage": usage or {}})


def chat(script, limiter, retry=RetryPolicy(max_retries=3, initial_delay_seconds=0.0, jitter_fraction=0.0)):
    sent = []

    def post(*args, **kwargs):
        sent.append(kwargs.get("json"))
        value = script.pop(0)
        if isinstance(value, BaseException):
            raise value
        return value

    with patch.object(db.httpx, "post", post), patch("time.sleep", lambda s: None), \
            inference_config({"databricks": {"base_url": "https://fake.example", "token": "fake-secret"}}):
        runnable = db._DatabricksChatRunnable("m", max_tokens=64, retry=retry, attempt_limiter=limiter)
        try:
            reply = runnable.invoke("hello there")
        except BaseException as exc:  # noqa: BLE001 - RunInterrupted is a BaseException: reported in the checks
            reply = exc
    return reply, sent


def databricks_chat_checks():
    journal = []
    limiter = RecordingLimiter("budget", journal)
    reply, sent = chat([response(503), response(429), response(200, {"prompt_tokens": 5, "completion_tokens": 2})],
                       limiter)
    acquired = of(journal, "budget", "acquire")
    settled = of(journal, "budget", "settle")
    check(f"Databricks chat: each physical attempt (two retries included) is admitted once, a chat reservation of "
          f"max_tokens ({acquired})",
          getattr(reply, "content", None) == "ok" and len(sent) == 3 and len(acquired) == 3
          and all(a[2] == "chat" and a[4] == 64 for a in acquired))
    check("each attempt is settled: the failed ones with their status, the last with the reported usage",
          [(s[3], s[5]) for s in settled] == [(False, 503), (False, 429), (True, None)]
          and settled[-1][4] == {"prompt_tokens": 5, "completion_tokens": 2})

    journal = []
    limiter = RecordingLimiter("budget", journal, refuse_at=2)
    reply, sent = chat([response(503), response(200)], limiter)
    check(f"a refusal before the retry propagates as RunInterrupted('budget') — never caught as a provider error, "
          f"the retry never sent ({type(reply).__name__}, {len(sent)} sent)",
          isinstance(reply, RunInterrupted) and reply.reason == "budget" and len(sent) == 1
          and not isinstance(reply, ProviderError))

    journal = []
    limiter = RecordingLimiter("budget", journal, refuse_at=1)
    reply, sent = chat([response(200)], limiter)
    check("a refusal of the first attempt sends nothing", isinstance(reply, RunInterrupted) and sent == [])

    reply, sent = chat([response(503), response(200)], None)
    check("no attempt limiter: the call is exactly as before (no admission, the retry sent)",
          getattr(reply, "content", None) == "ok" and len(sent) == 2)

    with inference_config({"databricks": {"base_url": "https://fake.example", "token": "fake-secret"}}):
        cached = db.get_chat_llm("m-cache", "generator", 0.0, 32)
        again = db.get_chat_llm("m-cache", "generator", 0.0, 32)
        own = db.get_chat_llm("m-cache", "generator", 0.0, 32, attempt_limiter=RecordingLimiter("b", []))
        other = db.get_chat_llm("m-cache", "generator", 0.0, 32, attempt_limiter=RecordingLimiter("c", []))
        after = db.get_chat_llm("m-cache", "generator", 0.0, 32)
    check("a chat wrapper with an attempt limiter is its execution's own: never the cached one, never cached",
          cached is again and own is not cached and other is not own and after is cached
          and cached.attempt_limiter is None and own.attempt_limiter is not other.attempt_limiter)

    limiter = RecordingLimiter("budget", [])
    with inference_config({"databricks": {"base_url": "https://fake.example", "token": "fake-secret"}}):
        built = inference_models.build_chat_model(backend="databricks", model="m-built", temperature=0.0,
                                                  max_new_tokens=16, retry=RetryPolicy(), timeouts=db.TimeoutPolicy(),
                                                  role="generator", attempt_limiter=limiter)
        plain = inference_models.build_chat_model(backend="databricks", model="m-built", temperature=0.0,
                                                  max_new_tokens=16, retry=RetryPolicy(), timeouts=db.TimeoutPolicy(),
                                                  role="generator")
    check("build_chat_model hands the attempt limiter to the Databricks wrapper (and none without it)",
          built.attempt_limiter is limiter and plain.attempt_limiter is None)


# -- Databricks in-run embeddings ------------------------------------------------------------------------------------

def databricks_embedding_checks():
    script = []
    sent = []

    def create(**kwargs):
        sent.append(kwargs["input"])
        value = script.pop(0)
        if isinstance(value, BaseException):
            raise value
        return value

    def answer(total=None):
        return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[0.5])],
                               usage=SimpleNamespace(total_tokens=total) if total is not None else None)

    import openai
    transient = openai.InternalServerError("fake", response=httpx.Response(503, request=REQUEST), body=None)
    journal = []
    limiter = RecordingLimiter("budget", journal)
    with patch.object(db, "_oai_client", lambda: SimpleNamespace(embeddings=SimpleNamespace(create=create))), \
            patch("time.sleep", lambda s: None):
        embedder = db._DatabricksEmbeddings("e", retry=RetryPolicy(max_retries=2, initial_delay_seconds=0.0,
                                                                   jitter_fraction=0.0),
                                            attempt_limiter=limiter)
        embedder._THROTTLE_SECS = 0
        script[:] = [transient, answer(9)]
        vector = embedder.embed_query("some text")
        acquired, settled = of(journal, "budget", "acquire"), of(journal, "budget", "settle")
        check(f"Databricks in-run embeddings: each request (the retry included) admitted as an embedding reservation, "
              f"the success settled with its embedding tokens ({settled})",
              vector == [0.5] and len(sent) == 2 and [a[2] for a in acquired] == ["embedding", "embedding"]
              and settled[-1][3] is True and settled[-1][4] == {"embedding_tokens": 9})
        journal.clear()
        refusing = RecordingLimiter("budget", journal, refuse_at=1)
        embedder.attempt_limiter = refusing
        sent.clear()
        script[:] = [answer(3)]
        try:
            embedder.embed_query("more")
            raised = None
        except RunInterrupted as exc:
            raised = exc
        check("a refused embedding request propagates RunInterrupted('budget'); nothing is sent",
              raised is not None and raised.reason == "budget" and sent == [])
        plain = db._DatabricksEmbeddings("e")
        plain._THROTTLE_SECS = 0
        script[:] = [answer(3)]
        check("no attempt limiter: the embeddings call is exactly as before", plain.embed_query("x") == [0.5])
        embeddings = inference_models.build_embeddings(backend="databricks", model="e", retry=RetryPolicy(),
                                                       timeouts=db.TimeoutPolicy(), attempt_limiter=limiter)
        check("build_embeddings hands the attempt limiter to the Databricks embeddings",
              embeddings.attempt_limiter is limiter)


# -- DatabricksEmbeddingProvider (the vector index's own loop) -------------------------------------------------------

class StatusError(Exception):
    def __init__(self, status):
        super().__init__(f"status {status}")
        self.status_code = status


def provider_checks():
    spec = EmbeddingModelSpec("databricks", "fake-endpoint", 2, "")
    script, sent = [], []

    def create(**kwargs):
        sent.append(kwargs.get("input"))
        value = script.pop(0)
        if isinstance(value, BaseException):
            raise value
        return value

    client = SimpleNamespace(embeddings=SimpleNamespace(create=create))

    def answer(n, total):
        return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=[1.0, 0.0]) for i in range(n)],
                               model="fake-model", usage=SimpleNamespace(total_tokens=total))

    journal = []
    limiter = RecordingLimiter("budget", journal)
    provider = DatabricksEmbeddingProvider(spec, min_interval=0.0, max_attempts=4, client=client,
                                           attempt_limiter=limiter)
    script[:] = [StatusError(429), StatusError(503), answer(2, 11)]
    with patch("time.sleep", lambda s: None):
        batch = provider.embed(["alpha", "beta"])
    acquired, settled = of(journal, "budget", "acquire"), of(journal, "budget", "settle")
    check(f"DatabricksEmbeddingProvider: its own retry loop admits each request (three) as an embedding reservation "
          f"({[a[2] for a in acquired]})",
          len(sent) == 3 and len(acquired) == 3 and all(a[2] == "embedding" and a[3] > 0 for a in acquired)
          and batch.tokens == 11)
    check("each request is settled: 429 and 503 with their status, the success with its embedding tokens",
          [(s[3], s[5]) for s in settled] == [(False, 429), (False, 503), (True, None)]
          and settled[-1][4] == {"embedding_tokens": 11})
    journal.clear()
    provider.attempt_limiter = RecordingLimiter("budget", journal, refuse_at=2)
    sent.clear()
    script[:] = [StatusError(503), answer(1, 4)]
    with patch("time.sleep", lambda s: None):
        try:
            provider.embed(["gamma"])
            raised = None
        except RunInterrupted as exc:
            raised = exc
    check("a refusal before a retry propagates RunInterrupted('budget') (not an EmbeddingError); the retry not sent",
          raised is not None and raised.reason == "budget" and len(sent) == 1)
    plain = DatabricksEmbeddingProvider(spec, min_interval=0.0, client=client)
    script[:] = [answer(1, 2)]
    check("no attempt limiter: the provider loop is exactly as before",
          plain.attempt_limiter is None and plain.embed(["delta"]).tokens == 2)


# -- local Hugging Face chat -----------------------------------------------------------------------------------------

def huggingface_checks():
    # The local backend on stub modules (no torch or huggingface_hub needed: nothing is loaded or generated here),
    # as tests/unit/inference/test_inference_policy.py does; removed afterwards.
    stubs = {}
    for name in ("torch", "torch.nn", "torch.nn.functional", "huggingface_hub"):
        if name not in sys.modules:
            stubs[name] = sys.modules[name] = types.ModuleType(name)
    sys.modules["torch"].nn = sys.modules["torch.nn"]
    sys.modules["torch.nn"].functional = sys.modules["torch.nn.functional"]
    try:
        from text2shacl.inference.providers import huggingface as hf
        _huggingface_checks(hf)
    finally:
        for name in stubs:
            sys.modules.pop(name, None)


def _huggingface_checks(hf):
    journal = []
    limiter = RecordingLimiter("budget", journal)
    runnable = hf._LocalChatRunnable(model_id="local/m", max_tokens=48, attempt_limiter=limiter)
    generated = []
    with patch.object(runnable, "_generate", lambda messages: generated.append(messages) or "local answer"):
        reply = runnable.invoke("hi")
    check("HF local chat: each generation is admitted (a chat reservation of max_tokens) and settled",
          reply.content == "local answer" and of(journal, "budget", "acquire")[0][2:5][0] == "chat"
          and of(journal, "budget", "acquire")[0][4] == 48 and len(of(journal, "budget", "settle")) == 1)
    journal.clear()
    runnable.attempt_limiter = RecordingLimiter("budget", journal, refuse_at=1)
    generated.clear()
    with patch.object(runnable, "_generate", lambda messages: generated.append(messages) or "never"):
        try:
            runnable.invoke("hi")
            raised = None
        except RunInterrupted as exc:
            raised = exc
    check("a refused local generation propagates RunInterrupted('budget'); nothing generated",
          raised is not None and generated == [])
    plain = hf._LocalChatRunnable(model_id="local/m")
    with patch.object(plain, "_generate", lambda messages: "plain"):
        check("no attempt limiter: the local chat is exactly as before", plain.invoke("x").content == "plain")
    own = hf.get_chat_llm("local/m2", "generator", 0.0, 8, attempt_limiter=limiter)
    check("a local wrapper with an attempt limiter is never cached", own.attempt_limiter is limiter
          and hf.get_chat_llm("local/m2", "generator", 0.0, 8, attempt_limiter=limiter) is not own)


# -- the service's daily budget ---------------------------------------------------------------------------------------

def budget_checks():
    try:
        from text2shacl.service.budget import DailyBudgetLimiter
    except ImportError as exc:  # the API extra is optional: say so, never pass silently
        check(f"the service budget is importable ({exc})", False)
        return
    need = DailyBudgetLimiter._need(None, Reservation(0, 12, kind="embedding"))
    check(f"the daily budget counts an embedding reservation as embedding tokens ({need})",
          need == {"chat_input_tokens": 0, "chat_output_tokens": 0, "embedding_tokens": 12, "physical_attempts": 1}
          if set(need) == {"chat_input_tokens", "chat_output_tokens", "embedding_tokens", "physical_attempts"}
          else False)
    need = DailyBudgetLimiter._need(None, Reservation(30, 12))
    check("a chat reservation stays chat input and output tokens",
          need.get("chat_input_tokens") == 12 and need.get("chat_output_tokens") == 30
          and need.get("embedding_tokens") == 0)


def main():
    saved = {key: os.environ.get(key) for key in ("DATABRICKS_BASE_URL", "DATABRICKS_TOKEN")}
    os.environ.update({key: "" for key in saved})
    try:
        reservation_checks()
        chain_checks()
        databricks_chat_checks()
        databricks_embedding_checks()
        provider_checks()
        huggingface_checks()
        budget_checks()
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    good = bool(CHECKS) and all(CHECKS)
    print(f"{len(CHECKS)} checks, {'all passed' if good else 'FAILED'}")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
