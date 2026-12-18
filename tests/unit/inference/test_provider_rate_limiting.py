"""Deterministic provider rate limiting and telemetry; fake clocks/HTTP/SDK only."""
import json
import os
import random
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import openai
from text2shacl.inference.providers import databricks as db
from text2shacl.inference.context import inference_config
from text2shacl.inference.policy import (RetryPolicy, TimeoutPolicy, ProviderError, ProviderCooldown,
                                    ModelDeadlineExceeded, call_with_policy, parse_retry_after)
from text2shacl.config import parse_run_config, RunConfigError
from text2shacl.config.schema import RetrySettings
from text2shacl.runtime.tracing.recorder import TraceRecorder
from text2shacl.runtime.tracing.schema import TraceConfig

CHECKS = []

def check(name, value):
    CHECKS.append(bool(value))
    print(('ok   ' if value else 'FAIL ') + name)

class Clock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []
    def __call__(self):
        return self.now
    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

def error(status=429, after=None):
    return ProviderError('fake failure', transient=True, status=status, retry_after_seconds=after)

def run(script, retry=RetryPolicy(), *, clock=None, timeout=100, cooldown=None, rng=None, cost=0.25):
    clock = clock or Clock()
    stats = {}
    def attempt(deadline):
        clock.now += cost
        value = script.pop(0)
        if isinstance(value, BaseException):
            raise value
        return value
    try:
        value = call_with_policy(attempt, retry, TimeoutPolicy(model_seconds=timeout),
                                 is_transient=lambda e: getattr(e, 'transient', False),
                                 sleep=clock.sleep, clock=clock, telemetry=stats, cooldown=cooldown, rng=rng)
    except BaseException as exc:
        value = exc
    return value, stats, clock

def expected(attempts, statuses, waits, costs, total, cooldown=0.0):
    return dict(attempts=attempts, retries=attempts-1, retry_statuses=statuses,
                retry_wait_seconds=waits, cooldown_wait_seconds=cooldown,
                attempt_seconds=costs, total_seconds=total)

for value, want in [('7', 7.0), ('1.5', 1.5), ('-2', 0.0),
                    ('Thu, 01 Jan 1970 00:00:10 GMT', 10.0),
                    ('Wed, 31 Dec 1969 23:59:59 GMT', 0.0),
                    ('garbage', None), ('nan', None), ('inf', None), (None, None)]:
    check('Retry-After parsing ' + repr(value), parse_retry_after(value, now=0) == want)

for after, respect, cap, want in [(0.5, True, 30, 1), (7, True, 30, 7),
                                  (100, True, 3, 3), (9, False, 30, 1)]:
    value, stats, clock = run([error(after=after), 'ok'],
                             RetryPolicy(respect_retry_after=respect, max_delay_seconds=cap))
    check(f'Retry-After max/backoff/cap {after}/{respect}/{cap}', value == 'ok' and clock.sleeps == [want])

value, stats, clock = run([error(), error(503), 'ok'])
check('exact two-retry telemetry', stats == expected(3, [429,503], 3.0, [.25]*3, 3.75))
value, stats, clock = run(['ok'])
check('exact first-attempt telemetry', stats == expected(1, [], 0.0, [.25], .25))
value, stats, clock = run([error(), error(503)], RetryPolicy(max_retries=1))
check('exact final failure telemetry', isinstance(value, ProviderError) and
      value.provider_telemetry == expected(2, [429], 1.0, [.25]*2, 1.5))
value, stats, clock = run([httpx.ConnectError('fake')])
check('nontransient failure telemetry', value.provider_telemetry == expected(1, [], 0.0, [.25], .25))
value, stats, clock = run([error(after=10)], timeout=5)
check('Retry-After cannot extend deadline', isinstance(value, ModelDeadlineExceeded) and clock.sleeps == []
      and value.provider_telemetry == expected(1, [], 0.0, [.25], .25))
_, _, clock = run([error(), error(), error(), 'ok'], RetryPolicy(jitter_fraction=0))
check('zero jitter characterizes unchanged delays', clock.sleeps == [1,2,4])
seed = random.Random(42)
_, _, clock = run([error(), error(), error(), 'ok'], RetryPolicy(jitter_fraction=.5), rng=seed.random)
reference = random.Random(42)
check('seeded jitter exact sequence', clock.sleeps == [n*(1+.5*reference.random()) for n in [1,2,4]])
check('jitter bounds', all(n <= wait <= n*1.5 for n, wait in zip([1,2,4], clock.sleeps)))
_, _, clock = run([error(after=20), 'ok'], RetryPolicy(max_delay_seconds=5, jitter_fraction=1), rng=lambda: 1)
check('jitter remains capped', clock.sleeps == [5])
_, stats, _ = run([error(), 'ok'], cost=0)
check('zero request time supported', stats['attempt_seconds'] == [0,0])

with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'TEXT2SHACL_PROVIDER_STATE_DIR': directory}):
    clock = Clock()
    a = ProviderCooldown('https://host.example/path', 'm', wall_clock=clock)
    b = ProviderCooldown('https://host.example/other', 'm', wall_clock=clock)
    coordinated = RetryPolicy(max_retries=0, coordinate_cooldown=True)
    run([error(after=4)], coordinated, clock=clock, cooldown=a, cost=0)
    value, stats, _ = run(['ok'], coordinated, clock=clock, cooldown=b, cost=0)
    check('second instance waits before FIRST attempt after terminal 429', value == 'ok' and
          stats == expected(1, [], 0.0, [0.0], 4.0, cooldown=4.0))
    check('endpoint key is only a digest', len(a.key) == 64 and all(c in '0123456789abcdef' for c in a.key))
    check('same host and model share state; paths ignored', a.key == b.key)
    check('model isolation', a.key != ProviderCooldown('https://host.example', 'other').key)
    check('host isolation', a.key != ProviderCooldown('https://other.example', 'm').key)
    check('state contains timestamp only', json.loads(Path(directory, a.key+'.json').read_text()) == {'cooldown_until':4})
    Path(directory, a.key+'.json').write_text('corrupt')
    check('corrupt state tolerated', a.remaining() == 0)
    Path(directory, a.key+'.json').write_text('[]')
    check('wrong state type tolerated', a.remaining() == 0)
    a.publish(8)
    a.publish(2)
    check('shorter publish never shortens shared cooldown', a.remaining() == 8)
    value, stats, _ = run(['unused'], coordinated, clock=clock, cooldown=b, timeout=3, cost=0)
    check('cooldown bounded by own deadline', isinstance(value, ModelDeadlineExceeded) and
          stats['attempts'] == 0 and stats['cooldown_wait_seconds'] == 3)
    Path(directory, a.key+'.json').unlink()
    check('missing state tolerated', a.remaining() == 0)
with patch.dict(os.environ):
    os.environ.pop('TEXT2SHACL_PROVIDER_STATE_DIR', None)
    a = ProviderCooldown('https://host.example', 'm')
    a.publish(100)
    check('coordination inactive without explicit directory', a.remaining() == 0 and a.directory is None)

# Adapter calls: strict doubles for HTTP/SDK, and a clock advanced ONLY by requests/sleeps.
REQUEST = httpx.Request('POST', 'https://fake.example/chat/completions')
def response(status, after=None):
    return httpx.Response(status, request=REQUEST, headers={} if after is None else {'Retry-After':after},
                          json={'choices':[{'message':{'content':'ok'}, 'finish_reason':'stop'}]})

def chat(script, retry=RetryPolicy()):
    clock = Clock()
    def post(*args, **kwargs):
        clock.now += .25
        value = script.pop(0)
        if isinstance(value, BaseException):
            raise value
        return value
    with patch.object(db.httpx, 'post', post), patch('time.monotonic', clock), patch('time.sleep', clock.sleep), \
         patch('time.time', clock), inference_config({'databricks':{'base_url':'https://fake.example', 'token':'fake-secret'}}):
        try:
            reply = db._DatabricksChatRunnable('m', retry=retry).invoke('hello')
        except Exception as exc:
            reply = exc
    return reply, clock

reply, clock = chat([response(200)])
check('chat exact first success metadata', reply.response_metadata['provider'] == expected(1, [], 0.0, [.25], .25))
reply, clock = chat([response(429,'3'), response(503), response(200)])
check('chat exact retries metadata and Retry-After', reply.response_metadata['provider'] ==
      expected(3, [429,503], 5.0, [.25]*3, 5.75))
check('telemetry has values only, no secrets/URLs', 'fake-secret' not in json.dumps(reply.response_metadata['provider'])
      and 'fake.example' not in json.dumps(reply.response_metadata['provider']))
reply, clock = chat([response(503)], RetryPolicy(max_retries=0))
check('chat exact terminal telemetry', isinstance(reply, ProviderError) and
      reply.provider_telemetry == expected(1, [], 0.0, [.25], .25))
reply, clock = chat([httpx.ConnectError('fake'), response(200)])
check('transport exception class recorded', reply.response_metadata['provider']['retry_statuses'] == ['ConnectError'])
with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'TEXT2SHACL_PROVIDER_STATE_DIR':directory}):
    reply, clock = chat([response(429,'4')], RetryPolicy(max_retries=0, coordinate_cooldown=True))
    check('chat publishes 429 to shared state', len(list(Path(directory).glob('*.json'))) == 1)

clock = Clock()
rate = openai.RateLimitError('fake', response=httpx.Response(429, request=REQUEST,
                                                            headers={'Retry-After':'4'}), body=None)
script = [rate, 'ok', 'ok', rate]
def create(**kwargs):
    clock.now += .25
    result = script.pop(0)
    if isinstance(result, BaseException):
        raise result
    return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[.1])])
with patch.object(db, '_oai_client', lambda: SimpleNamespace(embeddings=SimpleNamespace(create=create))), \
     patch('time.monotonic', clock), patch('time.sleep', clock.sleep):
    embedder = db._DatabricksEmbeddings('e')
    embedder._THROTTLE_SECS = 0
    check('embedding SDK Retry-After supported', embedder.embed_query('hello') == [.1] and clock.sleeps == [4])
    embedder.embed_query('again')
    check('embedding running counters aggregate calls', embedder.provider_stats ==
          dict(attempts=3, retries=1, retry_wait_seconds=4.0, cooldown_wait_seconds=0.0))
    embedder.retry = RetryPolicy(max_retries=0)
    try:
        embedder.embed_query('failure')
    except openai.RateLimitError as exc:
        check('embedding failures increment counters and attach telemetry', embedder.provider_stats['attempts'] == 4
              and exc.provider_telemetry == expected(1, [], 0.0, [.25], .25))

# Run config includes partial agent inheritance and validation.
def config(retries=None, agents=None):
    return parse_run_config({'input':{'constraint':'A constraint', 'ontology':'@prefix ex: <http://example.org/> .'},
                             'inference':{'backend':'databricks', 'model':'m',
                                          'retries':retries or {}, 'agents':agents or {}}}, base_dir='/tmp')
check('schema/policy fields and defaults align', asdict(RetrySettings()) == asdict(RetryPolicy()))
check('config default fields accepted', config().inference.retries == RetrySettings())
settings = config(dict(respect_retry_after=False, jitter_fraction=.7, coordinate_cooldown=True)).inference.retries
check('config explicit fields accepted', settings == RetrySettings(respect_retry_after=False, jitter_fraction=.7,
                                                                coordinate_cooldown=True))
for invalid in [-.1, 1.1, float('nan'), float('inf'), True, '0.5']:
    try:
        config({'jitter_fraction':invalid})
        rejected = False
    except RunConfigError:
        rejected = True
    check('invalid jitter rejected ' + repr(invalid), rejected)
for field in ['respect_retry_after','coordinate_cooldown']:
    try:
        config({field:'yes'})
        rejected = False
    except RunConfigError:
        rejected = True
    check('nonboolean rejected ' + field, rejected)

# Exercise the recorder's existing on-disk model_io.jsonl path with real adapter metadata.
reply, _ = chat([response(429,'2'), response(200)])
with tempfile.TemporaryDirectory() as directory:
    recorder = TraceRecorder(TraceConfig(level='FULL', capture_model_io=True, layout='run', run_directory=directory),
                             system_id='test', graph={'agents':[]}, node_specs={}, run_id='test',
                             configuration={}, run_input={})
    recorder.model_call('test', 'm', [], reply, None, 1)
    recorder._full('S000001', recorder._calls, None)
    path = recorder.persist()
    records = [json.loads(line) for line in Path(directory, 'model_io.jsonl').read_text().splitlines()]
    check('provider telemetry persists unchanged in model_io.jsonl', path is not None and
          records[0]['response']['response_metadata']['provider'] == reply.response_metadata['provider'])

print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
sys.exit(0 if all(CHECKS) else 1)
