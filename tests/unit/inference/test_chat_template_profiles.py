"""Chat template compatibility profiles (``text2shacl.inference.chat_template``) — offline, the providers faked.

    python tests/unit/inference/test_chat_template_profiles.py

Resolution (explicit > exact id > family > multi_system; aliases normalized; backends distinct), the message
adaptation (single_system merges only the leading system messages, refuses a later one, never mutates its input,
is idempotent; multi_system changes nothing), the Databricks transport (multi_system requests byte-identical to the
messages as built; single_system requests merged; a refused structure never reaches the provider; a recognized
template 400 is diagnosed and never retried, other 400s/429s/network errors exactly as before; invoke, stream and
batch adapted alike; token estimation on the submitted messages), the Hugging Face path (the tokenizer's template
receives the adapted sequence; a system-position template error is raised, never hidden by the plain-text fallback),
model caches keyed by profile, and the trace record (summary with every call, submitted messages only in model I/O
and only when transformed)."""
import copy
import json
import sys
import types
from unittest.mock import patch

import httpx
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

from text2shacl.inference import chat_template as ct
from text2shacl.inference.chat_template import (ChatTemplateCompatibilityError, FamilyRule, Registry, adapt_messages,
                                                resolve_chat_template_profile)
from text2shacl.inference.policy import ProviderError, RetryPolicy
from text2shacl.inference.providers import databricks

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def raises(kind, function):
    try:
        function()
    except kind as exc:
        return exc
    except Exception as exc:  # noqa: BLE001
        print(f"     (raised {type(exc).__name__}: {exc})")
        return None
    return None


S = [{"role": "system", "content": f"System {n}\nline two of {n}"} for n in range(1, 5)]
U = {"role": "user", "content": "the requirement"}
U2 = {"role": "user", "content": "a format retry"}
A = {"role": "assistant", "content": "{\"draft\": true}"}


# -- resolution --------------------------------------------------------------------------------------------------

def resolution_checks():
    r = resolve_chat_template_profile
    check("explicit profiles win over the registry (D04 priority 1)",
          r("multi_system", "databricks", "qwen35-122b-a10b").effective == "multi_system"
          and r("single_system", "databricks", "gpt-oss-120b").effective == "single_system"
          and r("single_system", "databricks", "gpt-oss-120b").source == "explicit")
    aliases = ("qwen35-122b-a10b", "system.ai.qwen35-122b-a10b", "databricks-qwen35-122b-a10b",
               " system.ai.qwen35-122b-a10b ")
    check("Qwen3.5-122B-A10B on Databricks: single_system for every alias the normalization accepts",
          {r("auto", "databricks", a).effective for a in aliases} == {"single_system"}
          and {r("auto", "databricks", a).source for a in aliases} == {"exact"})
    check("GPT-OSS on Databricks: multi_system by family (120b, 20b and their aliases)",
          all(r("auto", "databricks", m).effective == "multi_system" and r("auto", "databricks", m).source == "family"
              for m in ("gpt-oss-120b", "gpt-oss-20b", "system.ai.gpt-oss-120b", "databricks-gpt-oss-20b")))
    check("Llama 3.3 70B on Databricks: multi_system (exact entry, both aliases)",
          all(r("auto", "databricks", m).effective == "multi_system" and r("auto", "databricks", m).source == "exact"
              for m in ("meta-llama-3-3-70b-instruct", "databricks-meta-llama-3-3-70b-instruct")))
    check("an unknown model falls back to multi_system (D04 priority 4)",
          r("auto", "databricks", "some-new-model").effective == "multi_system"
          and r("auto", "databricks", "some-new-model").source == "default")
    check("not every Qwen is single_system: other Qwen ids fall back to multi_system",
          all(r("auto", "databricks", m).effective == "multi_system"
              for m in ("qwen3-next-80b-a3b-instruct", "qwen35-122b-a10b-fp8", "qwen35-122b", "qwen3-235b-a22b")))
    check("no naive substring match: an id that merely contains a registered one, or a family's text, is unknown",
          r("auto", "databricks", "my-qwen35-122b-a10b").source == "default"
          and r("auto", "databricks", "gpt-oss-120b-finetune").source == "default"
          and r("auto", "databricks", "system.ai.custom-gpt-oss-120b").source == "default")
    check("backends are distinct: the Databricks Qwen entry does not apply to Hugging Face (no HF entries yet)",
          r("auto", "hugging_face", "system.ai.qwen35-122b-a10b").effective == "multi_system"
          and r("auto", "hugging_face", "Qwen/Qwen3.5-122B-A10B").source == "default"
          and r("auto", "hugging_face", "openai/gpt-oss-120b").source == "default")
    registry = Registry(exact={("databricks", "system.ai.fam-1b"): "multi_system"},
                        families=(FamilyRule("databricks", "fam", r"system\.ai\.fam-[0-9]+b", "single_system"),))
    check("an exact id wins over its family (D04 priority 2 > 3)",
          r("auto", "databricks", "fam-1b", registry=registry).effective == "multi_system"
          and r("auto", "databricks", "fam-2b", registry=registry).effective == "single_system")
    ambiguous = Registry(families=(FamilyRule("databricks", "a", r"system\.ai\.x-.*", "single_system"),
                                   FamilyRule("databricks", "b", r"system\.ai\.x-1", "multi_system")))
    check("two families giving one id different profiles is a registry error, never an arbitrary pick",
          raises(ValueError, lambda: r("auto", "databricks", "x-1", registry=ambiguous)) is not None)
    check("unknown configured values are refused", raises(ValueError, lambda: r("single", "databricks", "m"))
          is not None and raises(ValueError, lambda: r(None, "databricks", "m")) is not None)
    check("resolution is deterministic", all(r("auto", "databricks", "qwen35-122b-a10b")
                                             == r("auto", "databricks", "qwen35-122b-a10b") for _ in range(5)))
    exact_profiles = set(ct._EXACT.values()) | {f.profile for f in ct._FAMILIES}
    check("the registry holds only concrete profiles and normalized, lower-case ids",
          exact_profiles <= set(ct.PROFILES) and all(m == m.lower() and m.startswith("system.ai.")
                                                     for (b, m) in ct._EXACT if b == "databricks"))


# -- adaptation --------------------------------------------------------------------------------------------------

def adaptation_checks():
    single = lambda messages: adapt_messages(messages, "single_system")  # noqa: E731
    conversation = [*S, U]
    before = copy.deepcopy(conversation)
    merged = single(conversation)
    expected = "\n\n".join(m["content"] for m in S)
    check("[S1,S2,S3,S4,U] -> [S1+'\\n\\n'+S2+'\\n\\n'+S3+'\\n\\n'+S4, U]: content and order exact",
          merged == [{"role": "system", "content": expected}, U])
    check("... the input is not mutated, and no message is duplicated or dropped",
          conversation == before and len(merged) == 2 and merged[1] is U
          and merged[0]["content"].count("System 3") == 1)
    check("... idempotent: adapting the adapted conversation changes nothing", single(merged) == merged
          and single(merged) is merged)
    check("[S, U]: unchanged (no needless transformation)", single([S[0], U]) == [S[0], U])
    check("[U]: unchanged", single([U]) == [U])
    check("[]: unchanged", single([]) == [])
    check("[S1, S2, U, A, U]: only the leading systems merged, the rest as built",
          single([S[0], S[1], U, A, U2]) == [{"role": "system", "content": S[0]["content"] + "\n\n" + S[1]["content"]},
                                             U, A, U2])
    check("[S1, S2, U, U]: consecutive user messages are never merged (D11)",
          single([S[0], S[1], U, U2]) == [{"role": "system", "content": S[0]["content"] + "\n\n" + S[1]["content"]},
                                          U, U2])
    for label, messages in (("[S, U, S]", [S[0], U, S[1]]), ("[U, S]", [U, S[0]]),
                            ("[S1, S2, U, A, S3]", [S[0], S[1], U, A, S[2]])):
        error = raises(ChatTemplateCompatibilityError, lambda: single(messages))
        check(f"{label}: an interleaved system message is refused, never moved or turned into a user message",
              error is not None and error.transient is False and error.status is None
              and "not sent" in str(error))
    check("multi_system: every structure unchanged (the very same list), interleaved systems included",
          all(adapt_messages(m, "multi_system") is m for m in ([*S, U], [S[0], U, S[1]], [U, S[0]], [])))
    blocks = [{"role": "system", "content": [{"type": "text", "text": "a"}]}, S[1], U]
    check("non-text system content cannot be merged without loss: a descriptive error, no silent conversion",
          raises(ChatTemplateCompatibilityError, lambda: single(blocks)) is not None)
    named = [{"role": "system", "content": "a", "name": "x"}, S[1], U]
    check("a system message with fields beyond role and content is not merged silently",
          raises(ChatTemplateCompatibilityError, lambda: single(named)) is not None)
    check("a single leading system message with non-text content is left as it is (nothing to merge)",
          single([blocks[0], U]) == [blocks[0], U])
    check("auto is never an adaptation profile", raises(ValueError, lambda: adapt_messages([U], "auto")) is not None)
    selection = resolve_chat_template_profile("auto", "databricks", "qwen35-122b-a10b")
    submitted, record = selection.apply([*S, U])
    check("the request record: configured, effective, transformed, counts, and the submitted messages",
          record["configured"] == "auto" and record["effective"] == "single_system" and record["transformed"] is True
          and record["original_message_count"] == 5 and record["submitted_message_count"] == 2
          and record["submitted_messages"] == submitted)
    _, plain = selection.apply([S[0], U])
    check("no transformation: no submitted messages in the record (no duplication)",
          plain["transformed"] is False and "submitted_messages" not in plain
          and plain["original_message_count"] == plain["submitted_message_count"] == 2)


# -- Databricks transport ----------------------------------------------------------------------------------------

class _Response:
    def __init__(self, status=200, body=None, text="", headers=None):
        self.status_code, self._body, self.text, self.headers = status, body, text, headers or {}

    def json(self):
        return self._body


def _ok(content="{\"ok\": true}"):
    return _Response(200, {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}})


class Transport:
    """A fake gateway: replies in order (a callable reply raises); records every post."""

    def __init__(self, *replies):
        self.replies, self.posts = list(replies), []

    def __call__(self, url, **kwargs):
        self.posts.append({"url": url, **kwargs})
        reply = self.replies.pop(0) if self.replies else _ok()
        if isinstance(reply, BaseException):
            raise reply
        return reply


def _with(transport, function):
    old_post, old_credentials = databricks.httpx.post, databricks._get_credentials
    databricks.httpx.post = transport
    databricks._get_credentials = lambda: ("fake-token", "https://fake.invalid/serving")
    databricks._CHAT_LLM_CACHE.clear()
    try:
        return function()
    finally:
        databricks.httpx.post, databricks._get_credentials = old_post, old_credentials
        databricks._CHAT_LLM_CACHE.clear()


FAST = RetryPolicy(max_retries=3, initial_delay_seconds=0.0, max_delay_seconds=0.0)
LC = [SystemMessage(content=m["content"]) for m in S] + [HumanMessage(content=U["content"])]


def databricks_checks():
    for model in ("gpt-oss-120b", "gpt-oss-20b", "meta-llama-3-3-70b-instruct"):
        transport = Transport()
        reply = _with(transport, lambda: databricks.get_chat_llm(model, "decomposer", 0.0, 3000, retry=FAST)
                      .invoke(LC))
        payload = transport.posts[0]["json"]
        check(f"{model} (auto -> multi_system): the payload is exactly as before — every message, role and order, "
              f"model, temperature, max_tokens, no extra field",
              payload == {"model": f"system.ai.{model}", "messages": [*S, U], "max_tokens": 3000, "temperature": 0.0}
              and len(transport.posts) == 1 and reply.response_metadata["chat_template_profile"]["transformed"] is False)
    transport = Transport()
    reply = _with(transport, lambda: databricks.get_chat_llm("qwen35-122b-a10b", "decomposer", 0.0, 16000,
                                                             retry=FAST).invoke(LC))
    payload = transport.posts[0]["json"]
    check("Qwen3.5 (auto -> single_system): one leading system message, then the user message; nothing else changes",
          payload == {"model": "system.ai.qwen35-122b-a10b", "max_tokens": 16000, "temperature": 0.0,
                      "messages": [{"role": "system", "content": "\n\n".join(m["content"] for m in S)}, U]})
    record = reply.response_metadata["chat_template_profile"]
    check("... the reply carries the request record (configured auto, effective single_system, 5 -> 2 messages)",
          (record["configured"], record["effective"], record["transformed"], record["original_message_count"],
           record["submitted_message_count"]) == ("auto", "single_system", True, 5, 2)
          and record["submitted_messages"] == payload["messages"])
    prompt = ChatPromptTemplate.from_messages([("system", "A {x}"), ("system", "B"), ("human", "{q}")])
    transport = Transport()
    _with(transport, lambda: databricks.get_chat_llm("qwen35-122b-a10b", "g", 0.0, 100, retry=FAST)
          .invoke(prompt.invoke({"x": "1", "q": "Q"})))
    check("a LangChain prompt value (prompt | model) is adapted the same way",
          transport.posts[0]["json"]["messages"] == [{"role": "system", "content": "A 1\n\nB"},
                                                     {"role": "user", "content": "Q"}])
    retry_conversation = [*LC, AIMessage(content="not json"), HumanMessage(content="Reply again with JSON")]
    transport = Transport()
    _with(transport, lambda: databricks.get_chat_llm("qwen35-122b-a10b", "g", 0.0, 100, retry=FAST)
          .invoke(retry_conversation))
    check("a format retry (S1..S4, U, A, U) keeps the assistant and user turns as built",
          [m["role"] for m in transport.posts[0]["json"]["messages"]] == ["system", "user", "assistant", "user"])
    transport = Transport()
    model = _with(transport, lambda: databricks.get_chat_llm("qwen35-122b-a10b", "g", 0.0, 100, retry=FAST))
    error = _with(transport, lambda: raises(ChatTemplateCompatibilityError,
                                            lambda: model.invoke([*LC, SystemMessage(content="late")])))
    check("single_system and an interleaved system message: refused locally, no provider call, record attached",
          error is not None and transport.posts == [] and error.chat_template_profile["effective"] == "single_system")
    for label, kwargs in (("stream", None), ("batch", None)):
        transport = Transport(_ok(), _ok())
        if label == "stream":
            _with(transport, lambda: list(databricks.get_chat_llm("qwen35-122b-a10b", "g", 0.0, 100, retry=FAST)
                                          .stream(LC)))
        else:
            _with(transport, lambda: databricks.get_chat_llm("qwen35-122b-a10b", "g", 0.0, 100, retry=FAST)
                  .batch([LC, LC]))
        check(f"{label}: every request adapted like invoke",
              transport.posts and all(len(p["json"]["messages"]) == 2 for p in transport.posts))
    # Template failures reported by the provider.
    body = ('{"error_code":"BAD_REQUEST","message":"Failed to render the request with the model\'s chat template: '
            'System message must be at the beginning."}')
    transport = Transport(_Response(400, text=body), _ok())
    model = _with(transport, lambda: databricks.get_chat_llm("some-unregistered-model", "g", 0.0, 100, retry=FAST))
    error = _with(transport, lambda: raises(ChatTemplateCompatibilityError, lambda: model.invoke(LC)))
    check("a recognized template 400: ChatTemplateCompatibilityError (a ProviderError), non-transient, status kept",
          error is not None and isinstance(error, ProviderError) and error.transient is False and error.status == 400)
    check("... one attempt only: no provider retry spent, no automatic profile change or second format",
          len(transport.posts) == 1)
    check("... the diagnosis names the fix and keeps the provider's text",
          "chat_template_profile: single_system" in str(error) and "System message must be at the beginning"
          in str(error) and error.body == body and "multi_system" in str(error))
    check("... and the request record (multi_system, untransformed) is attached for the trace",
          error.chat_template_profile["effective"] == "multi_system"
          and error.chat_template_profile["transformed"] is False)
    transport = Transport(_Response(400, text='{"message":"max_tokens is too large"}'), _ok())
    model = _with(transport, lambda: databricks.get_chat_llm("gpt-oss-120b", "g", 0.0, 100, retry=FAST))
    error = _with(transport, lambda: raises(ProviderError, lambda: model.invoke(LC)))
    check("any other 400 is the ProviderError it was before (not a template error), never retried",
          error is not None and not isinstance(error, ChatTemplateCompatibilityError)
          and str(error).startswith("Databricks API error 400:") and len(transport.posts) == 1)
    transport = Transport(_Response(429, text="rate limited", headers={"Retry-After": "0"}), _ok())
    reply = _with(transport, lambda: databricks.get_chat_llm("qwen35-122b-a10b", "g", 0.0, 100, retry=FAST)
                  .invoke(LC))
    check("429 is still retried (transient), and the retry submits the same adapted messages",
          len(transport.posts) == 2 and transport.posts[0]["json"] == transport.posts[1]["json"]
          and reply.response_metadata["provider"]["retries"] == 1)
    transport = Transport(httpx.ConnectError("boom"), _ok())
    _with(transport, lambda: databricks.get_chat_llm("gpt-oss-120b", "g", 0.0, 100, retry=FAST).invoke(LC))
    check("a network error is still retried as before", len(transport.posts) == 2)
    transport = Transport(_Response(503, text="Failed to render chat template (overloaded)"), _ok())
    _with(transport, lambda: databricks.get_chat_llm("gpt-oss-120b", "g", 0.0, 100, retry=FAST).invoke(LC))
    check("a 5xx is never diagnosed as a template failure: retried as before", len(transport.posts) == 2)
    # Cache: different configured profiles never share a wrapper.
    def cached():
        a = databricks.get_chat_llm("qwen35-122b-a10b", "decomposer", 0.0, 100, retry=FAST)
        b = databricks.get_chat_llm("qwen35-122b-a10b", "grounder", 0.0, 100, retry=FAST,
                                    chat_template_profile="multi_system")
        c = databricks.get_chat_llm("qwen35-122b-a10b", "decomposer", 0.0, 100, retry=FAST)
        d = databricks.get_chat_llm("qwen35-122b-a10b", "decomposer", 0.0, 100, retry=FAST,
                                    chat_template_profile="single_system")
        return a, b, c, d
    a, b, c, d = _with(Transport(), cached)
    check("model cache: one wrapper per configured profile (auto and explicit ones are distinct instances)",
          a is c and a is not b and a is not d and b.chat_template.effective == "multi_system"
          and a.chat_template.effective == d.chat_template.effective == "single_system")
    check("an unknown profile is refused when the model is built",
          raises(ValueError, lambda: databricks.get_chat_llm("m", "g", chat_template_profile="single")) is not None)
    # Token estimation and admission see the submitted messages.
    seen = []
    with patch.object(databricks, "estimate_input_tokens", lambda messages: seen.append(messages) or 1):
        class Limiter:
            def acquire(self, reservation, **kwargs):
                return types.SimpleNamespace(settled=False)

            def settle(self, ticket, **kwargs):
                ticket.settled = True
        transport = Transport()
        with patch.object(databricks, "call_with_policy", lambda attempt, *a, **k: (("x", {"usage": {}}))):
            _with(transport, lambda: databricks.get_chat_llm("qwen35-122b-a10b", "g", 0.0, 100, retry=FAST,
                                                             attempt_limiter=Limiter()).invoke(LC))
    check("the input-token estimate of an admitted request is taken on the submitted (merged) messages",
          len(seen) == 1 and len(seen[0]) == 2)


# -- Hugging Face ------------------------------------------------------------------------------------------------

class _Tokenizer:
    chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"

    def __init__(self, error=None):
        self.error, self.rendered = error, []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        self.rendered.append(copy.deepcopy(messages))
        if self.error is not None:
            raise self.error
        return "PROMPT"


def huggingface_checks():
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
    for profile, expected in (("single_system", [{"role": "system", "content": "\n\n".join(m["content"] for m in S)},
                                                  U]),
                              ("multi_system", [*S, U]), ("auto", [*S, U])):
        runnable = hf._LocalChatRunnable(model_id="Qwen/Qwen3.5-122B-A10B", chat_template_profile=profile)
        given = []
        with patch.object(runnable, "_generate", lambda messages: given.append(messages) or "answer"):
            reply = runnable.invoke(LC)
        check(f"Hugging Face {profile}: the sequence handed to generation is the adapted one",
              given == [expected] and reply.content == "answer"
              and reply.response_metadata["chat_template_profile"]["effective"]
              == ("single_system" if profile == "single_system" else "multi_system"))
    runnable = hf._LocalChatRunnable(model_id="local/m", chat_template_profile="single_system")
    given = []
    with patch.object(runnable, "_generate", lambda messages: given.append(messages) or "never"):
        error = raises(ChatTemplateCompatibilityError, lambda: runnable.invoke([*LC, SystemMessage(content="late")]))
    check("Hugging Face single_system: an interleaved system message is refused before generation",
          error is not None and given == [])
    tokenizer = _Tokenizer()
    selection = resolve_chat_template_profile("single_system", "hugging_face", "local/m")
    submitted, _ = selection.apply([*S, U])
    check("the tokenizer's chat template renders exactly the submitted sequence",
          hf._messages_to_prompt(submitted, tokenizer, selection) == "PROMPT" and tokenizer.rendered == [submitted])
    multi = resolve_chat_template_profile("auto", "hugging_face", "local/m")
    failing = _Tokenizer(error=RuntimeError("System message must be at the beginning."))
    error = raises(ChatTemplateCompatibilityError, lambda: hf._messages_to_prompt([*S, U], failing, multi))
    check("a system-position template error is a diagnosed incompatibility, never hidden by the plain-text fallback",
          error is not None and "chat_template_profile: single_system" in str(error))
    other = _Tokenizer(error=RuntimeError("some unrelated template problem"))
    check("any other template error keeps the existing plain-text fallback",
          hf._messages_to_prompt([*S, U], other, multi).endswith("<|assistant|>"))
    check("the local runnable cache keys the profile; the loaded weights stay shared by model id",
          hf.get_chat_llm("local/c", "g", 0.0, 8) is not hf.get_chat_llm("local/c", "g", 0.0, 8,
                                                                        chat_template_profile="single_system")
          and hf.get_chat_llm("local/c", "g", 0.0, 8) is hf.get_chat_llm("local/c", "g", 0.0, 8))


# -- trace -------------------------------------------------------------------------------------------------------

def trace_checks():
    from text2shacl.runtime.tracing.recorder import RecordingModel

    class Recorder:
        def __init__(self, model_io):
            self.config, self.calls = types.SimpleNamespace(model_io=model_io), []

    from text2shacl.runtime.tracing.recorder import TraceRecorder
    for model_io in (False, True):
        recorder = Recorder(model_io)
        recorder.model_call = TraceRecorder.model_call.__get__(recorder)
        recorder._calls = recorder.calls
        transport = Transport()
        model = _with(transport, lambda: databricks.get_chat_llm("qwen35-122b-a10b", "g", 0.0, 100, retry=FAST))
        _with(transport, lambda: RecordingModel(model, recorder, "decomposer").invoke(LC))
        call = recorder.calls[0]
        summary = call.get("chat_template_profile") or {}
        check(f"trace (model I/O {'on' if model_io else 'off'}): every call records configured/effective/"
              f"transformed and both counts, never the submitted messages in the summary",
              (summary.get("configured"), summary.get("effective"), summary.get("transformed"),
               summary.get("original_message_count"), summary.get("submitted_message_count"))
              == ("auto", "single_system", True, 5, 2) and "submitted_messages" not in summary)
        if model_io:
            io = call["_io"]
            check("FULL with model I/O: the original messages and, separately, exactly the submitted ones "
                  "(the request is reconstructible); the response metadata does not repeat them",
                  len(io["messages"]) == 5 and io["submitted_messages"] == transport.posts[0]["json"]["messages"]
                  and "chat_template_profile" not in io["response"]["response_metadata"])
            check("no credential reaches the trace record", "fake-token" not in json.dumps(call, default=str))
        else:
            check("without model I/O: no message content is kept", "_io" not in call)
    recorder = Recorder(True)
    recorder.model_call = TraceRecorder.model_call.__get__(recorder)
    recorder._calls = recorder.calls
    transport = Transport()
    model = _with(transport, lambda: databricks.get_chat_llm("gpt-oss-120b", "g", 0.0, 100, retry=FAST))
    _with(transport, lambda: RecordingModel(model, recorder, "decomposer").invoke(LC))
    call = recorder.calls[0]
    check("multi_system: recorded as untransformed, with no duplicate of the messages",
          call["chat_template_profile"]["transformed"] is False and "submitted_messages" not in call["_io"])
    recorder = Recorder(True)
    recorder.model_call = TraceRecorder.model_call.__get__(recorder)
    recorder._calls = recorder.calls
    model = _with(Transport(), lambda: databricks.get_chat_llm("qwen35-122b-a10b", "g", 0.0, 100, retry=FAST))
    _with(Transport(), lambda: raises(ChatTemplateCompatibilityError,
                                      lambda: RecordingModel(model, recorder, "decomposer")
                                      .invoke([*LC, SystemMessage(content="late")])))
    call = recorder.calls[0]
    check("a refused request is traced as an error with its profile record",
          call["status"] == "error" and call["error"]["type"] == "ChatTemplateCompatibilityError"
          and call["chat_template_profile"]["effective"] == "single_system")


def persisted_trace_checks():
    import tempfile
    from pathlib import Path
    from text2shacl.runtime.tracing import TraceConfig
    from text2shacl.runtime.tracing.recorder import TraceRecorder

    transport = Transport()
    model = _with(transport, lambda: databricks.get_chat_llm("qwen35-122b-a10b", "g", 0.0, 100, retry=FAST))
    reply = _with(transport, lambda: model.invoke(LC))
    for level, capture in (("FULL", True), ("FULL", False), ("SUMMARY", True)):
        with tempfile.TemporaryDirectory() as directory:
            recorder = TraceRecorder(TraceConfig(level=level, capture_model_io=capture, layout="run",
                                                 run_directory=directory),
                                     system_id="test", graph={"agents": []}, node_specs={}, run_id="test",
                                     configuration={}, run_input={})
            recorder.model_call("decomposer", "m", LC, reply, None, 1)
            step = recorder._full("S000001", recorder._calls, None)
            recorder.persist()
            io_path = Path(directory, "model_io.jsonl")
            records = [json.loads(line) for line in io_path.read_text().splitlines()] if io_path.is_file() else []
            attempt = step["attempts"][0]
            label = f"{level}{' + model I/O' if capture else ''}"
            if level == "FULL" and capture:
                check(f"persisted {label}: model_io.jsonl keeps the original messages and the submitted ones",
                      len(records) == 1 and len(records[0]["messages"]) == 5
                      and records[0]["submitted_messages"] == transport.posts[0]["json"]["messages"]
                      and "fake-token" not in io_path.read_text())
            else:
                check(f"persisted {label}: no message content on disk", records == [])
            check(f"persisted {label}: the attempt carries the profile summary",
                  attempt["chat_template_profile"]["effective"] == "single_system"
                  and attempt["chat_template_profile"]["submitted_message_count"] == 2
                  and "submitted_messages" not in attempt["chat_template_profile"])


def main():
    resolution_checks()
    adaptation_checks()
    databricks_checks()
    huggingface_checks()
    trace_checks()
    persisted_trace_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
