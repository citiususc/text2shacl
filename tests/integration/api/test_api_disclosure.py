"""What a run discloses, and where (review findings 1 and 5).

A provider credential never leaves the process: a provider that echoes it in an error body reaches neither the
console, nor any persisted file, nor HTTP — the configured credential is scrubbed from the provider's exception where
it is raised, and the logger redacts every credential the process has used. A run's document diagnostics (the
demonstrated cardinality contradictions) are public through ``GET /runs/{id}/result``, at every persistence level,
by an explicit projection; the private ``error`` text of a diagnostic that could not run is not.

The local (Hugging Face) adapters, the embedding provider, the local model store and the run's own model wrapper are
boundaries too, and an OSError keeps its text in ``strerror``/``filename`` (final review, finding 1). Whatever
leaves a boundary is judged as a traceback prints it, and what cannot be judged is withheld (…).

Offline: scripted models; the provider adapters exercised talk to mocked transports or import doubles (no tensor is
computed, no model loaded) with synthetic credentials.

    python scripts/run_tests.py --suite test_api_disclosure   (venv with the api extra)
"""
from collections.abc import Sequence
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests.support.api.support import Checks, Clock, scratch, test_loop  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
import httpx  # noqa: E402

from tests.integration.api.test_api_runs import Models, service_for, sse, upload, wait  # noqa: E402
from tests.integration.workflows.test_cli_generate import scripted  # noqa: E402
from tests.support.workflow import CORE, grounded, step  # noqa: E402
from text2shacl.api.app import create_app  # noqa: E402

PLANTED = 'T2S_SYNTHETIC_CREDENTIAL_9b41c2'  # fake: never an environment credential


def _client(config, service):
    return TestClient(create_app(config, service), base_url='http://localhost', client=('127.0.0.1', 1234),
                      backend_options={'loop_factory': test_loop})


def _files_containing(root, needle):
    data = needle.encode()
    return sorted(str(path.relative_to(root)) for path in Path(root).rglob('*')
                  if path.is_file() and data in path.read_bytes())


def provider_echo_checks(c, directory):
    """a provider error body that echoes the configured credential, through the real Databricks adapter."""
    from text2shacl.inference.providers.databricks import _DatabricksChatRunnable
    models = Models()
    kit = scripted()
    kit['grounder'] = _DatabricksChatRunnable('system.ai.synthetic-disclosure')
    models.kits.append(kit)
    config, service = service_for(directory, Clock(), models)
    sent = []

    def echoing_gateway(*args, **kwargs):
        sent.append(kwargs['headers']['Authorization'] == 'Bearer ' + PLANTED)
        return httpx.Response(400, text='Gateway rejected credential [' + PLANTED + ']')

    console = StringIO()
    with patch('text2shacl.inference.providers.databricks.get_databricks_token', return_value=PLANTED), \
            patch('text2shacl.inference.providers.databricks.get_databricks_base_url',
                  return_value='https://disclosure.invalid/v1'), \
            patch('text2shacl.inference.providers.databricks.httpx.post', side_effect=echoing_gateway), \
            redirect_stdout(console):
        with _client(config, service) as client:
            headers = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
            ontology = upload(client, headers)
            run = client.post('/translations', json={'requirement': CORE['text'], 'ontology_id': ontology},
                              headers=headers).json()['run_id']
            done = wait(client, run, headers)
            public = [client.get('/runs/' + run + '/result', headers=headers).text,
                      client.get('/runs/' + run, headers=headers).text,
                      json.dumps(sse(client, f'/runs/{run}/events', headers))]
            public += [client.get(f'/runs/{run}/{phase}', headers=headers).text
                       for phase in ('understanding', 'generation', 'composition')]
    text = console.getvalue()
    warned = [line for line in text.splitlines() if 'Databricks API error 400' in line]
    c.check(sent and all(sent) and done['status'] == 'COMPLETED' and warned,
            f'the provider was called with the synthetic credential and its 400 reached the logs '
            f'({len(sent)} calls, {done["status"]}, {len(warned)} lines)')
    c.check(PLANTED not in text and all('[redacted]' in line for line in warned),
            'the credential a provider echoes never reaches the console: the warning keeps the error, redacted')
    leaked = _files_containing(directory, PLANTED)
    c.check(not leaked, f'no persisted file (records, traces, database, events) holds the credential ({leaked})')
    c.check(not any(PLANTED in body for body in public),
            'HTTP (result, status, events, phases) never carries the credential')


def scrub_checks(c):
    """The scrubbing contract itself: exception type, status and chain kept; only the credential text replaced."""
    from text2shacl.inference.policy import ModelDeadlineExceeded, ProviderError, RetryPolicy, TimeoutPolicy, \
        call_with_policy
    from text2shacl.runtime.log import logger, register_credential

    register_credential(PLANTED)

    def failing(_deadline):
        raise ProviderError('Databricks API error 401: bad key ' + PLANTED, transient=False, status=401)
    try:
        call_with_policy(failing, RetryPolicy(max_retries=0), TimeoutPolicy(), is_transient=lambda exc: False)
    except ProviderError as exc:
        c.check(PLANTED not in str(exc) and '[redacted]' in str(exc) and exc.status == 401 and not exc.transient,
                'a provider exception leaves the retry policy without the credential, with its type and status')
    else:
        c.check(False, 'the failing attempt raised')

    class SDKError(Exception):  # an SDK error that keeps its message in an attribute too (openai.APIStatusError)
        def __init__(self, message, body):
            super().__init__(message)
            self.message, self.body = message, body

    attempts = []

    def transient(_deadline):
        attempts.append(1)
        raise SDKError('Error code: 503 - ' + PLANTED, {'detail': 'key ' + PLANTED})
    clock = iter(range(0, 10000, 50))
    try:
        call_with_policy(transient, RetryPolicy(max_retries=3), TimeoutPolicy(model_seconds=60),
                         is_transient=lambda exc: True, sleep=lambda s: None, clock=lambda: next(clock))
    except BaseException as exc:  # noqa: BLE001 - the deadline wraps the SDK error
        chain, seen = [], exc
        while seen is not None:
            chain.append(seen)
            seen = seen.__cause__ or seen.__context__
        texts = [str(e) for e in chain] + [repr(getattr(e, 'message', '')) + repr(getattr(e, 'body', ''))
                                            for e in chain]
        c.check(isinstance(exc, (ModelDeadlineExceeded, SDKError)) and any(isinstance(e, SDKError) for e in chain)
                and not any(PLANTED in t for t in texts),
                f'the whole exception chain is scrubbed, an SDK error\'s message and body attributes included '
                f'({[type(e).__name__ for e in chain]})')
    console = StringIO()
    with redirect_stdout(console):
        logger.warn('provider said: ' + PLANTED)
    c.check(PLANTED not in console.getvalue() and '[redacted]' in console.getvalue(),
            'the logger redacts every credential the process has used, wherever the text comes from')
    for short in ('', 'abc', 'token'):  # never a common word: a credential is registered from 8 characters
        register_credential(short)
    console = StringIO()
    with redirect_stdout(console):
        logger.info('the token abc stays readable')
    c.check('the token abc stays readable' in console.getvalue(),
            'short values are not credentials: ordinary words are never redacted')


LOCAL = 'T2S_SYNTHETIC_LOCAL_CREDENTIAL_5d7e0a'  # fake: never an environment credential


def _chain(exc):
    chain, seen = [], exc
    while seen is not None and seen not in chain:
        chain.append(seen)
        seen = seen.__cause__ or seen.__context__
    return chain


def _leaks(exc, secret):
    """Whether any exception of the chain still shows ``secret``: its text, args and the attributes str() reads."""
    texts = []
    for e in _chain(exc):
        texts += [str(e), repr(e.args)] + [repr(getattr(e, name, None))
                                           for name in ('message', 'body', 'strerror', 'filename', 'filename2')]
    return any(secret in text for text in texts)


def _local_doubles():
    """Import doubles of torch and transformers (no tensor is computed, no model loaded): the tokenizer receives the
    configured credential and echoes it in its error, as a hub refusal does."""
    import sys
    import types
    torch = types.ModuleType('torch')
    nn, functional = types.ModuleType('torch.nn'), types.ModuleType('torch.nn.functional')
    nn.functional, torch.nn = functional, nn
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    transformers = types.ModuleType('transformers')
    sent = []

    class Echoing:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            sent.append(kwargs.get('token') == LOCAL)
            raise ValueError('hub rejected credential [' + str(kwargs.get('token')) + ']')
    transformers.AutoTokenizer = transformers.AutoModel = Echoing
    transformers.AutoModelForCausalLM = object
    modules = {'torch': torch, 'torch.nn': nn, 'torch.nn.functional': functional, 'transformers': transformers}
    return patch.dict(sys.modules, modules), sent


def local_adapter_checks(c, directory):
    """The local (Hugging Face) adapters are a provider boundary too, and the run's own model wrapper
    scrubs whatever any model raises before it is recorded, so no persisted record holds a credential."""
    import os
    doubles, sent = _local_doubles()
    with doubles, patch.dict(os.environ, {'HF_TOKEN': LOCAL}):
        from text2shacl.inference.providers import huggingface as hf
        with patch.object(hf, '_ensure_model', return_value='synthetic-cache'):
            for name, call in (('chat', lambda: hf._LocalChatRunnable('synthetic/model').invoke(
                                   [{'role': 'user', 'content': 'hi'}])),
                               ('embedding', lambda: hf._LocalEmbeddings('Qwen/Qwen3-Embedding-0.6B').embed_query(
                                   'hi'))):
                del sent[:]
                try:
                    call()
                except ValueError as exc:
                    c.check(sent == [True] and not _leaks(exc, LOCAL) and '[redacted]' in str(exc),
                            f'the local {name} adapter raises its error, typed as it was, without the credential')
                else:
                    c.check(False, f'the local {name} adapter raised')

        models = Models()
        kit = scripted()
        with patch.object(hf, '_ensure_model', return_value='synthetic-cache'):
            kit['grounder'] = hf._LocalChatRunnable('synthetic/model')
            models.kits.append(kit)
            config, service = service_for(Path(directory) / 'local', Clock(), models)
            console = StringIO()
            with redirect_stdout(console), _client(config, service) as client:
                headers = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
                ontology = upload(client, headers)
                run = client.post('/translations', json={'requirement': CORE['text'], 'ontology_id': ontology},
                                  headers=headers).json()['run_id']
                done = wait(client, run, headers)
                public = client.get('/runs/' + run + '/result', headers=headers).text
    leaked = _files_containing(Path(directory) / 'local', LOCAL)
    c.check(sent and done['status'] == 'COMPLETED' and not leaked and LOCAL not in console.getvalue()
            and LOCAL not in public,
            f'a local model that echoes the credential leaves it in no record, trace, log or response '
            f'({done["status"]}, persisted in {leaked})')


def model_wrapper_checks(c, directory):
    """Whatever a run's model raises is scrubbed by the run's model wrappers before anything records it, a model
    outside any adapter (an injected one) included: by the trace's recorder before the trace does (full persistence),
    and by the budgeted model before the call log and the results do (without a trace too)."""
    from text2shacl.runtime.log import register_credential
    register_credential(LOCAL)

    class Echoing:
        model_name = 'echoing-model'

        def invoke(self, messages, *args, **kwargs):
            raise RuntimeError('upstream said: credential ' + LOCAL + ' is not valid')
    for level in ('minimal', 'standard', 'full'):
        root = Path(directory) / ('injected-' + level)
        models = Models()
        kit = scripted()
        kit['grounder'] = Echoing()
        models.kits.append(kit)
        config, service = service_for(root, Clock(), models, persistence_level=level)
        with redirect_stdout(StringIO()), _client(config, service) as client:
            headers = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
            ontology = upload(client, headers)
            run = client.post('/translations', json={'requirement': CORE['text'], 'ontology_id': ontology},
                              headers=headers).json()['run_id']
            done = wait(client, run, headers)
        leaked = _files_containing(root, LOCAL)
        redacted = [Path(p).name for p in _files_containing(root, 'upstream said: credential [redacted]')]
        traced = any(name.endswith('.jsonl') for name in redacted) if level == 'full' else True
        c.check(done['status'] == 'COMPLETED' and not leaked and redacted and traced,
                f'{level}: an injected model\'s error is recorded, scrubbed ({done["status"]}, persisted in {leaked}, '
                f'recorded redacted in {sorted(set(redacted))})')


def boundary_scrub_checks(c):
    """OSError keeps its message in ``strerror`` and ``filename``, which args do not change; the embedding provider
    and the local model store raise their own errors from the transport's."""
    from text2shacl.inference.policy import RetryPolicy, TimeoutPolicy, call_with_policy
    from text2shacl.runtime.log import register_credential
    register_credential(LOCAL)

    def failing(_deadline):
        raise OSError(5, 'transport refused ' + LOCAL, '/srv/' + LOCAL)
    try:
        call_with_policy(failing, RetryPolicy(max_retries=0), TimeoutPolicy(), is_transient=lambda exc: False)
    except OSError as exc:
        c.check(type(exc) is OSError and exc.errno == 5 and not _leaks(exc, LOCAL) and '[redacted]' in str(exc),
                f'an OSError leaves the policy with its type and errno, its strerror and filename scrubbed ({exc})')
    else:
        c.check(False, 'the OSError was raised')

    from text2shacl.ontology.embeddings.embeddings import DatabricksEmbeddingProvider, EmbeddingError, QWEN3_SPEC

    class StatusError(Exception):
        status_code = 401

    class Client:
        class embeddings:
            @staticmethod
            def create(**kwargs):
                raise StatusError('invalid key ' + LOCAL)
    try:
        DatabricksEmbeddingProvider(QWEN3_SPEC, client=Client(), min_interval=0.0).embed(['a text'])
    except EmbeddingError as exc:
        c.check(not _leaks(exc, LOCAL) and any(isinstance(e, StatusError) for e in _chain(exc)),
                'the embedding provider\'s error chain keeps its cause, scrubbed')
    else:
        c.check(False, 'the embedding provider raised')

    import sys
    import types
    hub = types.ModuleType('huggingface_hub')

    def snapshot_download(**kwargs):
        raise ValueError('cannot read with token ' + str(kwargs.get('token')))
    hub.snapshot_download = snapshot_download
    import os
    from text2shacl.inference.providers.local_store import LocalModelNotDownloaded, cached_model_path
    with patch.dict(sys.modules, {'huggingface_hub': hub}), patch.dict(os.environ, {'HF_TOKEN': LOCAL}):
        try:
            cached_model_path('synthetic/model')
        except LocalModelNotDownloaded as exc:
            c.check(not _leaks(exc, LOCAL) and len(_chain(exc)) == 2,
                    'the local model store\'s error chain keeps its cause, scrubbed')
        else:
            c.check(False, 'the local model store raised')
        from text2shacl.inference.providers.local_store import download_local_model
        events = []
        try:
            download_local_model('synthetic/model', events.append)
        except ValueError as exc:  # the hub's refusal to list the snapshot, raised as it was
            c.check(not _leaks(exc, LOCAL) and '[redacted]' in str(exc) and LOCAL not in json.dumps(events),
                    'a download the hub refuses raises its error without the credential')
        else:
            c.check(False, 'the refused download raised')


class DetailError(RuntimeError):
    """An SDK-like error whose text comes from a payload attribute."""
    def __init__(self, value):
        super().__init__('provider rejected request')
        self.detail = value

    def __str__(self):
        return 'upstream refused [' + self.detail + ']'


class ReadOnlyMessageError(RuntimeError):
    """An SDK-like error whose text is a read-only property backed by its response."""
    def __init__(self, value):
        super().__init__('provider rejected request')
        self.response = SimpleNamespace(text=value, headers={}, status_code=401)

    @property
    def message(self):
        return self.response.text

    def __str__(self):
        return 'upstream refused [' + self.message + ']'


def formatted_text_checks(c, directory):
    """An exception that formats its text itself (its own ``__str__`` over another attribute, or a
    read-only property) leaves a boundary formatting no credential — typed as it was — and no record of a run whose
    model raises one holds it, at any persistence level."""
    from text2shacl.runtime.log import register_credential, scrub_exception
    register_credential(LOCAL)
    for cls in (DetailError, ReadOnlyMessageError):
        exc = scrub_exception(cls('key ' + LOCAL + ' refused'))
        status = getattr(getattr(exc, 'response', None), 'status_code', 401)
        c.check(isinstance(exc, cls) and type(exc).__name__ == cls.__name__ and status == 401
                and LOCAL not in str(exc) and LOCAL not in repr(exc) and '[redacted]' in str(exc),
                f'{cls.__name__}: its formatted text is scrubbed; its type, name and status are kept ({exc})')
        wrapped = RuntimeError('wrapper')
        wrapped.__cause__ = cls('key ' + LOCAL)
        scrub_exception(wrapped)
        c.check(LOCAL not in str(wrapped.__cause__), f'{cls.__name__} as a cause is scrubbed too')

        class Echoing:
            model_name = 'echoing-model'

            def invoke(self, messages, *args, **kwargs):
                raise cls('key ' + LOCAL + ' refused')
        for level in ('minimal', 'standard', 'full'):
            root = Path(directory) / f'{cls.__name__}-{level}'
            models = Models()
            kit = scripted()
            kit['grounder'] = Echoing()
            models.kits.append(kit)
            config, service = service_for(root, Clock(), models, persistence_level=level)
            with redirect_stdout(StringIO()), _client(config, service) as client:
                headers = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
                ontology = upload(client, headers)
                run = client.post('/translations', json={'requirement': CORE['text'], 'ontology_id': ontology},
                                  headers=headers).json()['run_id']
                done = wait(client, run, headers)
            leaked = _files_containing(root, LOCAL)
            c.check(done['status'] == 'COMPLETED' and not leaked,
                    f'{cls.__name__}, {level}: a model error formatting the credential leaves it in no record '
                    f'({done["status"]}, persisted in {leaked})')


def wrapper_scrub_checks(c):
    """Each run wrapper scrubs a model's exception itself, before it records it and whatever writes it later: what the
    trace recorder receives, and what the budgeted model raises to the agent (and to a library caller), carry no
    credential."""
    import traceback
    from text2shacl.runtime.execution_budget import BudgetedModel
    from text2shacl.runtime.log import register_credential
    from text2shacl.runtime.tracing.recorder import RecordingModel
    register_credential(LOCAL)

    class Echoing:
        model_name = 'echoing-model'

        def invoke(self, messages, *args, **kwargs):
            raise DetailError('key ' + LOCAL + ' refused')

    class Recorder:
        seen = []

        def model_call(self, role, name, messages, reply, error, ms, **extra):
            self.seen.append(str(error) + repr(error))
    recorder = Recorder()
    try:
        RecordingModel(Echoing(), recorder, 'grounder').invoke([{'role': 'user', 'content': 'hi'}])
    except DetailError:
        pass
    c.check(recorder.seen and not any(LOCAL in text for text in recorder.seen),
            f'the trace recorder receives the model\'s error already scrubbed ({recorder.seen})')

    class Meter:
        constraint_id = None
        ledger = SimpleNamespace(record_tokens=lambda *args, **kwargs: None)

        def charge(self, *args, **kwargs):
            return []

        def record_call(self, *args, **kwargs):
            return {}
    try:
        BudgetedModel(Echoing(), Meter(), 'grounder').invoke([{'role': 'user', 'content': 'hi'}])
    except DetailError as exc:
        c.check(LOCAL not in str(exc) + repr(exc) and isinstance(exc, DetailError),
                'the budgeted model raises the model\'s error scrubbed, typed as it was')
    else:
        c.check(False, 'the budgeted model raised')

    class Final:  # its error cannot be made safe in place: withheld, by each wrapper
        model_name = 'final-model'

        def invoke(self, messages, *args, **kwargs):
            raise FinalError('key ' + LOCAL)
    recorder.seen.clear()
    raised = []
    for wrapper in (RecordingModel(Final(), recorder, 'grounder'), BudgetedModel(Final(), Meter(), 'grounder')):
        try:
            wrapper.invoke([{'role': 'user', 'content': 'hi'}])
        except Exception as exc:  # noqa: BLE001
            raised.append((type(exc).__name__, LOCAL in ''.join(traceback.format_exception(exc))))
    c.check(raised == [('CredentialWithheldError', False)] * 2 and recorder.seen
            and not any(LOCAL in text for text in recorder.seen),
            f'each wrapper records and raises an error it cannot make safe withheld ({raised})')


class FinalError(RuntimeError):
    """An error class that forbids subclasses and formats a credential."""
    def __init_subclass__(cls, **kwargs):
        raise RuntimeError('subclasses forbidden')

    def __init__(self, value):
        super().__init__('provider rejected request')
        self.detail = value

    def __str__(self):
        return 'refused [' + self.detail + ']'


class BadReprError(RuntimeError):
    """An error whose ``str`` shows a credential and whose ``repr`` fails."""
    def __init__(self, value):
        super().__init__('provider rejected request')
        self.detail = value

    def __str__(self):
        return 'refused [' + self.detail + ']'

    def __repr__(self):
        raise ValueError('no repr')


class BadStrError(RuntimeError):
    """An error whose ``str`` fails and whose ``repr`` shows a credential (the other way round)."""
    def __init__(self, value):
        super().__init__('provider rejected request')
        self.detail = value

    def __str__(self):
        raise ValueError('no str')

    def __repr__(self):
        return 'BadStrError(' + self.detail + ')'


class ReadOnlyNotesError(RuntimeError):
    """Notes that cannot be reassigned (a read-only property) and show a credential (partial)."""
    secret = ''

    @property
    def __notes__(self):
        return ['sent with ' + self.secret]


class FailingNotesError(RuntimeError):
    """A ``__notes__`` getter that fails with the credential in its own error (partial)."""
    secret = ''

    @property
    def __notes__(self):
        raise ValueError('notes rejected ' + self.secret)


class SlottedError(Exception):
    """An error with slots and its own pickling, whose text is its slot (its pickling must be kept)."""
    __slots__ = ('detail',)

    def __init__(self, value):
        super().__init__('provider rejected request')
        self.detail = value

    def __str__(self):
        return 'refused [' + self.detail + ']'

    def __reduce__(self):
        return SlottedError, (self.detail,)


def boundary_hardening_checks(c):
    """findings 5–7: whatever leaves a provider boundary formats no credential in any rendering a traceback
    uses (members of an exception group, notes, ``str`` when ``repr`` fails); a class that forbids the redacting
    subclass is withheld rather than raised unsafe, with the call's telemetry; a scrubbed error still pickles,
    redacting; an error that shows no credential keeps its exact class."""
    import copy
    import pickle
    import traceback
    from text2shacl.inference.policy import RetryPolicy, TimeoutPolicy, call_with_policy
    from text2shacl.runtime.log import CredentialWithheldError, credentials_scrubbed, register_credential, \
        scrub_exception
    register_credential(LOCAL)

    def rendered(exc):
        return ''.join(traceback.format_exception(exc))

    def final(_deadline):
        raise FinalError('key ' + LOCAL)
    try:
        call_with_policy(final, RetryPolicy(max_retries=0), TimeoutPolicy(), is_transient=lambda exc: False)
    except Exception as exc:  # noqa: BLE001
        c.check(type(exc) is CredentialWithheldError and 'FinalError' in str(exc) and LOCAL not in rendered(exc)
                and exc.__cause__ is None and exc.__suppress_context__ and isinstance(exc.provider_telemetry, dict),
                f'an error whose class forbids the redacting subclass is withheld at the policy, with its type name '
                f'and the call\'s telemetry, nothing of its text chained ({type(exc).__name__}: {exc})')
    try:
        with credentials_scrubbed():
            raise FinalError('key ' + LOCAL)
    except Exception as exc:  # noqa: BLE001
        c.check(type(exc) is CredentialWithheldError and LOCAL not in rendered(exc),
                'a provider boundary withholds it too')

    group = ExceptionGroup('two failures', [DetailError('key ' + LOCAL), ValueError('token ' + LOCAL)])
    scrub_exception(group)
    noted = RuntimeError('provider rejected request')
    noted.add_note('sent with ' + LOCAL)
    scrub_exception(noted)
    bad = scrub_exception(BadReprError('key ' + LOCAL))
    other = scrub_exception(BadStrError('key ' + LOCAL))
    c.check(LOCAL not in rendered(group) and LOCAL not in rendered(noted) and LOCAL not in str(bad)
            and isinstance(bad, BadReprError) and LOCAL not in repr(other) and isinstance(other, BadStrError),
            'the members of an exception group, the notes, the str of an error whose repr fails and the repr of one '
            'whose str fails are scrubbed (no credential in their tracebacks)')

    tupled = RuntimeError('provider rejected request')
    tupled.__notes__ = ('sent with ' + LOCAL,)
    safe_tupled = scrub_exception(tupled)
    ReadOnlyNotesError.secret = FailingNotesError.secret = LOCAL
    cyclic = DetailError('key ' + LOCAL)
    cyclic.body = {'error': 'key ' + LOCAL}
    cyclic.body['self'] = cyclic.body  # a body the scrubber cannot walk: judged unsafe, never a crash
    outcomes = []
    for exc in (ReadOnlyNotesError('provider rejected request'), FailingNotesError('provider rejected request'),
                cyclic):
        try:
            safe = scrub_exception(exc)
        except Exception as raised:  # noqa: BLE001 - the scrubber itself must never raise
            outcomes.append(('raised', LOCAL in str(raised)))
            continue
        try:
            text = rendered(safe)
        except Exception:  # noqa: BLE001
            text = ''
        outcomes.append((type(safe).__name__, LOCAL in text))
    c.check(LOCAL not in rendered(safe_tupled) and safe_tupled is tupled
            and outcomes == [('CredentialWithheldError', False)] * 3,
            f'notes kept as a tuple are scrubbed; notes that cannot be reassigned or read, and a body that cannot be '
            f'walked, are never raised unsafe: the error is withheld, and the scrubber never raises ({outcomes})')

    scrubbed = scrub_exception(DetailError('key ' + LOCAL))
    restored = pickle.loads(pickle.dumps(scrubbed))
    slotted = pickle.loads(pickle.dumps(scrub_exception(SlottedError('key ' + LOCAL))))
    copied = copy.deepcopy(scrubbed)
    c.check(isinstance(restored, DetailError) and LOCAL not in str(restored) + repr(restored)
            and restored.args == scrubbed.args and isinstance(slotted, SlottedError)
            and LOCAL not in str(slotted) + repr(slotted) and slotted.detail == 'key ' + LOCAL
            and isinstance(copied, DetailError) and LOCAL not in str(copied),
            f'a scrubbed error pickles (and copies) as its class does, its state kept, still redacting '
            f'({restored}; {slotted})')
    # HTTP API contract (user-authorized contract change, 2026-12-10): an error rendered natively from
    # plain values keeps its exact class; one whose text its own code computes may render differently on the next
    # call, so even when clean it becomes the redacting subclass -- same object, isinstance, name and text kept.
    stable = RuntimeError('no secret here', 503)
    c.check(scrub_exception(stable) is stable and type(stable) is RuntimeError,
            'an error rendered natively from plain values that shows no credential keeps its exact class')
    plain = DetailError('no secret here')
    out = scrub_exception(plain)
    c.check(out is plain and isinstance(plain, DetailError) and type(plain) is not DetailError
            and type(plain).__name__ == 'DetailError' and str(plain) == 'upstream refused [no secret here]'
            and plain.detail == 'no secret here',
            'an error that computes its own text, even clean, is switched to the redacting subclass: same object, '
            'isinstance, name, text and attributes kept (P02-final-1)')


class HiddenNotes(Sequence):
    """A sequence of notes whose container renders nothing of its items: a traceback iterates
    it and prints the item."""
    secret = ''

    def __len__(self):
        return 1

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        return 'sent with ' + self.secret


class BrokenCauseError(RuntimeError):
    """An error whose ``__cause__`` cannot be read: the getter fails with the credential."""
    secret = ''

    @property
    def __cause__(self):
        raise ValueError('cause rejected ' + self.secret)


class BrokenContextError(RuntimeError):
    """The same, for ``__context__``."""
    secret = ''

    @property
    def __context__(self):
        raise ValueError('context rejected ' + self.secret)


class MadeUpCauseError(RuntimeError):
    """An error whose ``__cause__`` is not an exception, though it has a chain of its own: a link no traceback can
    judge."""
    @property
    def __cause__(self):
        return SimpleNamespace(__cause__=None, __context__=None)


class HostileLink:
    """A chain link that is not an exception and whose ``__class__`` fails with the credential: ``isinstance`` asks
    it."""
    secret = ''

    @property
    def __class__(self):
        raise ValueError('class rejected ' + self.secret)


class HostileLinkError(RuntimeError):
    """An error whose cause is a ``HostileLink``."""
    @property
    def __cause__(self):
        return HostileLink()


class DecoratedNote(str):
    """A note that is a subclass of str: the scrubber must not normalise it into a plain one."""
    def __str__(self):
        return '* ' + str.__str__(self)


class BrokenGroup(ExceptionGroup):
    """An exception group whose members cannot be read."""
    secret = ''

    @property
    def exceptions(self):
        raise ValueError('members rejected ' + self.secret)


class InterruptingNotesError(RuntimeError):
    """A ``__notes__`` getter that raises a BaseException, not an Exception."""
    secret = ''

    @property
    def __notes__(self):
        raise KeyboardInterrupt('notes interrupted ' + self.secret)


class RegisteredError(Exception):
    """An error with slots that pickles only through a reducer registered with copyreg."""
    __slots__ = ('detail', 'custom')

    def __init__(self, value):
        super().__init__('provider rejected request')
        self.detail = value
        self.custom = 'initial'

    def __str__(self):
        return 'refused [' + self.detail + ']'


def _rebuild_registered(detail, custom):
    error = RegisteredError(detail)
    error.custom = custom
    return error


class ClassArgumentError(RuntimeError):
    """An error whose own reduction passes ``type(self)`` to its builder."""
    def __init__(self, value):
        super().__init__('provider rejected request')
        self.detail = value

    def __str__(self):
        return 'refused [' + self.detail + ']'

    def __reduce_ex__(self, protocol):
        return _build_with_class, (type(self), self.detail)


def _build_with_class(cls, detail):
    return cls(detail)


def chain_inspection_checks(c, directory):
    """Notes are judged as a traceback prints them (only a plain list or tuple of str can be; any other value
    is withheld); whatever an inspection of the exception or its chain raises — a cause, a context or group members
    that cannot be read, a BaseException from a getter — makes the error withheld, never raised unsafe, at the
    policy with its telemetry and in no record of a run; a scrubbed error pickles through the reducer registered for
    its class, and through a reduction that passes its class to the builder, its state kept and still redacting."""
    import copy
    import copyreg
    import pickle
    import traceback
    from text2shacl.inference.policy import RetryPolicy, TimeoutPolicy, call_with_policy
    from text2shacl.runtime.log import register_credential, scrub_exception
    register_credential(LOCAL)
    HiddenNotes.secret = BrokenCauseError.secret = BrokenContextError.secret = HostileLink.secret = LOCAL
    BrokenGroup.secret = InterruptingNotesError.secret = LOCAL

    def rendered(exc):
        try:
            return ''.join(traceback.format_exception(exc))
        except Exception as error:  # noqa: BLE001 - what a traceback would print then is the error's own text
            return str(error)

    def hidden():
        error = RuntimeError('provider rejected request')
        error.__notes__ = HiddenNotes()
        return error

    def listed_object():
        error = RuntimeError('provider rejected request')
        error.__notes__ = [SimpleNamespace(text='sent with ' + LOCAL)]
        return error
    def decorated(kind):
        def make():
            error = RuntimeError('provider rejected request')
            error.__notes__ = kind([DecoratedNote('sent with ' + LOCAL)])
            return error
        return make
    outcomes = []
    for make in (hidden, listed_object, decorated(list), decorated(tuple)):
        try:
            safe = scrub_exception(make())
        except BaseException as raised:  # noqa: BLE001
            outcomes.append(('raised', type(raised).__name__))
            continue
        outcomes.append((type(safe).__name__, LOCAL in rendered(safe)))
    c.check(outcomes == [('CredentialWithheldError', False)] * 4,
            f'notes a traceback prints item by item (a sequence that renders nothing of them, a list of non-str '
            f'notes, a list or tuple of str subclasses) are judged as printed: the error is withheld ({outcomes})')

    makers = (lambda: BrokenCauseError('provider rejected request'),
              lambda: BrokenContextError('provider rejected request'),
              lambda: BrokenGroup('two failures', [ValueError('one')]),
              lambda: InterruptingNotesError('provider rejected request'),
              lambda: MadeUpCauseError('provider rejected request'),
              lambda: HostileLinkError('provider rejected request'))
    outcomes = []
    for make in makers:
        try:
            safe = scrub_exception(make())
        except BaseException as raised:  # noqa: BLE001 - the scrubber itself must never raise
            outcomes.append(('raised', type(raised).__name__, LOCAL in str(raised)))
            continue
        outcomes.append((type(safe).__name__, LOCAL in rendered(safe)))
    c.check(outcomes == [('CredentialWithheldError', False)] * 6,
            f'a cause, a context or group members that cannot be read, a getter that raises a BaseException and a '
            f'chain link that is not an exception (even one whose __class__ fails) never make the scrubber raise: '
            f'the error is withheld ({outcomes})')

    results = []
    for make in (hidden, makers[0], makers[3], makers[5]):
        def failing(_deadline, make=make):
            raise make()
        try:
            call_with_policy(failing, RetryPolicy(max_retries=0), TimeoutPolicy(), is_transient=lambda exc: False)
        except BaseException as exc:  # noqa: BLE001
            results.append((type(exc).__name__, LOCAL in rendered(exc),
                            isinstance(getattr(exc, 'provider_telemetry', None), dict), exc.__cause__ is None))
    c.check(results == [('CredentialWithheldError', False, True, True)] * 4,
            f'at the policy each is withheld with the call\'s telemetry, nothing of it chained ({results})')

    class FailingModel:
        model_name = 'failing-model'

        def __init__(self, cls):
            self.cls = cls

        def invoke(self, messages, *args, **kwargs):
            raise self.cls('provider rejected request')
    for cls, level in [(cls, level) for cls in (BrokenCauseError, HostileLinkError)
                       for level in ('minimal', 'standard', 'full')]:
        root = Path(directory) / f'{cls.__name__}-{level}'
        models = Models()
        kit = scripted()
        kit['grounder'] = FailingModel(cls)
        models.kits.append(kit)
        config, service = service_for(root, Clock(), models, persistence_level=level)
        with redirect_stdout(StringIO()), _client(config, service) as client:
            headers = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
            ontology = upload(client, headers)
            run = client.post('/translations', json={'requirement': CORE['text'], 'ontology_id': ontology},
                              headers=headers).json()['run_id']
            done = wait(client, run, headers)
        leaked = _files_containing(root, LOCAL)
        c.check(done['status'] == 'COMPLETED' and not leaked,
                f'{cls.__name__}, {level}: a model error whose chain cannot be judged leaves the credential in no '
                f'record ({done["status"]}, persisted in {leaked})')

    copyreg.pickle(RegisteredError, lambda error: (_rebuild_registered, (error.detail, error.custom)))
    registered = RegisteredError('key ' + LOCAL)
    registered.custom = 'kept'
    registered = scrub_exception(registered)
    argued = scrub_exception(ClassArgumentError('key ' + LOCAL))
    copies, failures = [], []
    for operation in [copy.copy, copy.deepcopy] + [
            (lambda value, protocol=protocol: pickle.loads(pickle.dumps(value, protocol)))
            for protocol in range(pickle.HIGHEST_PROTOCOL + 1)]:
        for original in (registered, argued):
            try:
                copies.append((original, operation(original)))
            except Exception as error:  # noqa: BLE001
                failures.append(f'{type(original).__name__}: {type(error).__name__}')
    expected = {id(registered): RegisteredError, id(argued): ClassArgumentError}
    kept = all(isinstance(made, expected[id(original)]) and made.detail == original.detail
               and getattr(made, 'custom', None) == getattr(original, 'custom', None)
               and LOCAL not in str(made) + repr(made) for original, made in copies)
    c.check(not failures and len(copies) == 2 * (pickle.HIGHEST_PROTOCOL + 3) and kept,
            f'a scrubbed error copies and pickles through the reducer registered for its class and through a '
            f'reduction that passes its class to the builder: its state kept, still redacting ({failures})')


def user_data_checks(c, directory):
    """The framework never rewrites data (findings 1–4 were a writer-level redaction, withdrawn): what a run
    writes is what it holds, even when a registered credential's text occurs in it — a number, or a user's ontology
    comment — and a checkpoint holding such text keeps its digest and resumes."""
    import tests.integration.batches.test_batch_suspension as hitl
    import text2shacl.runtime.batch_runs as batch_runs
    from dataclasses import replace
    from text2shacl.runtime.log import register_credential
    from text2shacl.runtime.runs import write_json
    from text2shacl.runtime.tracing.serialization import write_json_atomic
    register_credential('123456789')
    register_credential(LOCAL)
    value = {'count': 123456789, 'comment': 'user text ' + LOCAL}
    root = Path(directory) / 'writers'
    root.mkdir(parents=True)
    write_json(str(root / 'a.json'), value)
    write_json_atomic(str(root / 'b.json'), value)
    c.check(all(json.loads((root / name).read_text()) == value for name in ('a.json', 'b.json')),
            'the writers keep the data as given: valid JSON, numbers and user text unchanged')

    (Path(directory) / 'checkpoint').mkdir()
    config = hitl.config(str(Path(directory) / 'checkpoint'), 'checkpoint')
    config = replace(config, input=replace(config.input, items=tuple(
        replace(item, ontology=replace(item.ontology, content=item.ontology.content + '\n# ' + LOCAL + '\n'))
        for item in config.input.items)))
    with redirect_stdout(StringIO()):
        outcome = batch_runs.execute_batch(config, models=hitl.models(2), cwd=Path(directory) / 'checkpoint')
        entry = batch_runs.batch_items(outcome.run_directory)[0]
        answered = batch_runs.resume_batch_item(outcome.run_directory, entry['id'],
                                                hitl.t.answer(entry['interaction_id']), models=hitl.models())
    c.check(entry['status'] == 'SUSPENDED' and answered.status in ('READY', 'REVIEW_REQUIRED'),
            f'a checkpoint whose ontology holds the text of a credential keeps its digest and resumes '
            f'({entry["status"]} → {answered.status})')

def diagnostic_checks(c, directory):
    """a demonstrated contradiction persisted by the runtime is public, at every persistence level."""
    low = {**CORE, 'text': 'Every Book must have at least 3 author values.',
           'ground': grounded(lambda m: {'kind': 'CARDINALITY', 'path': [step(m, 'author')], 'min_count': 3})}
    high = {**CORE, 'text': 'Every Book must have at most 1 author value.',
            'ground': grounded(lambda m: {'kind': 'CARDINALITY', 'path': [step(m, 'author')], 'max_count': 1})}
    for level in ('minimal', 'standard', 'full'):
        root = Path(directory) / level
        models = Models()
        models.kits.append(scripted(low, high))
        config, service = service_for(root, Clock(), models, persistence_level=level)
        with _client(config, service) as client:
            created = client.post('/workspaces').json()
            headers = {'Authorization': 'Bearer ' + created['capability']}
            ontology = upload(client, headers)
            run = client.post('/translations', json={'requirement': low['text'] + ' ' + high['text'],
                                                     'ontology_id': ontology}, headers=headers).json()['run_id']
            wait(client, run, headers)
            record = json.loads((service.executor.directory(created['workspace_id'], run) / 'result.json').read_text())
            persisted = record['details']['document_diagnostics']
            body = client.get('/runs/' + run + '/result', headers=headers).json()
        public = body['details'].get('document_diagnostics')
        expected = persisted['contradictions'][0]
        found = (public or {}).get('contradictions') or [{}]
        c.check(len(persisted['contradictions']) == 1 and public is not None
                and len(public['contradictions']) == 1 and public['policy'] == persisted['policy']
                and public['limitation'] == persisted['limitation'],
                f'{level}: the persisted contradiction is in the public result, with its policy and limitation')
        c.check(found[0] == expected,
                f'{level}: the public contradiction is the persisted one, field for field (kind, status, targets, '
                f'path, bounds with their shapes and constraint ids, scope)')
    # A diagnostic that could not run says so publicly (contradictions null); its exception text stays private.
    import text2shacl.workflows.full.workflow as workflow
    root = Path(directory) / 'failing'
    models = Models()
    models.kits.append(scripted(low, high))
    config, service = service_for(root, Clock(), models)

    def broken(*args, **kwargs):
        raise RuntimeError('cannot parse /home/operator/private/ontology.ttl')
    with patch.object(workflow, 'cardinality_contradictions', broken), _client(config, service) as client:
        created = client.post('/workspaces').json()
        headers = {'Authorization': 'Bearer ' + created['capability']}
        ontology = upload(client, headers)
        run = client.post('/translations', json={'requirement': low['text'] + ' ' + high['text'],
                                                 'ontology_id': ontology}, headers=headers).json()['run_id']
        wait(client, run, headers)
        record = json.loads((service.executor.directory(created['workspace_id'], run) / 'result.json').read_text())
        public = client.get('/runs/' + run + '/result', headers=headers).json()['details'].get('document_diagnostics')
    c.check(record['details']['document_diagnostics'].get('error') and public is not None
            and public.get('contradictions', 'absent') is None and 'error' not in public
            and '/home/' not in json.dumps(public),
            'a diagnostic that could not run is public as contradictions null, without its private error text')


class _P02NameMeta(type):
    """A metaclass whose ``__name__`` shows the credential."""
    secret = ''

    def __getattribute__(cls, key):
        if key == '__name__':
            return 'SDKError-' + type.__getattribute__(cls, 'secret')
        return super().__getattribute__(key)


class P02NameError(RuntimeError, metaclass=_P02NameMeta):
    """An unjudgeable chain link makes the scrubber withhold the error; its class name holds the credential."""
    @property
    def __cause__(self):
        return object()


class P02HostileText(str):
    """A rendering whose ``in`` always answers False: only its plain characters may be judged."""
    def __contains__(self, value):
        return False


class P02TextError(RuntimeError):
    secret = ''

    def __str__(self):
        return P02HostileText('provider rejected request ' + self.secret)

    def __repr__(self):
        return 'P02TextError()'


def p02_checks(c):
    """(pre-independent review of the delta): a withheld error's name is scrubbed, and a rendering
    is judged by its plain characters, never by its own ``__contains__``. Bytes are inspected, not the hostile object."""
    from text2shacl.runtime.log import register_credential, scrub_exception

    register_credential(PLANTED)
    _P02NameMeta.secret = PLANTED
    P02TextError.secret = PLANTED
    for label, cls in (('P02-1 hostile class name', P02NameError), ('P02-2 hostile str rendering', P02TextError)):
        try:
            safe = scrub_exception(cls('ordinary'))
            text = str.__str__(str(safe)) + str.__str__(repr(safe))
            leaked = PLANTED in text.encode('utf-8').decode('utf-8')
        except BaseException as exc:  # noqa: BLE001 - reported by the check
            leaked = PLANTED in str.__str__(repr(exc))
        c.check(not leaked, f'{label}: the scrubbed error shows no credential in str or repr')


def main():
    c = Checks()
    with scratch() as directory:
        provider_echo_checks(c, directory)
    scrub_checks(c)
    boundary_scrub_checks(c)
    with scratch() as directory:
        local_adapter_checks(c, directory)
    with scratch() as directory:
        model_wrapper_checks(c, directory)
    with scratch() as directory:
        formatted_text_checks(c, directory)
    wrapper_scrub_checks(c)
    boundary_hardening_checks(c)
    with scratch() as directory:
        chain_inspection_checks(c, directory)
    with scratch() as directory:
        user_data_checks(c, directory)
    with scratch() as directory:
        diagnostic_checks(c, directory)
    p02_checks(c)
    c.finish()


if __name__ == '__main__':
    main()
