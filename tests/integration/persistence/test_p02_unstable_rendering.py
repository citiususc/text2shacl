"""An exception whose rendering changes between calls never writes a registered
credential to a run directory, at any persistence level, and a clean error still keeps its exact class.

The boundary (``log.scrub_exception``) judges ``str``/``repr`` when the error crosses it; an object whose ``__str__``
returns an ordinary text for the first calls and the credential afterwards passed that judgement. An error whose text
is computed by its own code is therefore switched to the redacting subclass even when clean (the
minimal authorized exception to exact-class preservation); one whose class cannot switch is withheld. Every
written file is checked byte by byte; the framework still never rewrites data (no writer-level redaction).
Synthetic credential only; scripted models; no provider, network or ``.env``.
"""
import shutil
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from text2shacl.runtime import log
from tests.integration.workflows import test_cli_generate as harness

SECRET = 'P02F1_SYNTHETIC_credential_' + '7351902468'
log.register_credential(SECRET)
CHECKS = []


def check(name, value):
    CHECKS.append(bool(value))
    print(('ok   ' if value else 'FAIL ') + name)


class LateReveal(RuntimeError):
    """Ordinary for the first two renderings (the boundary's), the credential from the third on."""
    def __init__(self):
        super().__init__('ordinary')
        self.calls = 0

    def __str__(self):
        self.calls += 1
        return 'ordinary' if self.calls <= 2 else SECRET

    def __repr__(self):
        return 'LateReveal()'


class Alternating(RuntimeError):
    """str and repr alternate between a clean text and one embedding the credential on every call."""
    def __init__(self):
        super().__init__('ordinary')
        self.calls = 0

    def _text(self):
        self.calls += 1
        return 'clean' if self.calls % 2 else f'token={SECRET}; rejected'

    __str__ = _text
    __repr__ = _text


class CleanSDKError(RuntimeError):
    def __str__(self):
        return 'provider rejected the request (HTTP 400)'


def failing_model(error_class):
    class Model:
        model_name = 'synthetic-injected'

        def invoke(self, *args, **kwargs):
            raise error_class()
    return Model()


def leaking_files(directory):
    return sorted(str(p.relative_to(directory)) for p in Path(directory).rglob('*')
                  if p.is_file() and SECRET.encode() in p.read_bytes())


def main():
    for error_class in (LateReveal, Alternating):
        for level, mode in (('minimal', 'OFF'), ('standard', 'SUMMARY'), ('full', 'FULL')):
            name = f'p02f1-{error_class.__name__.lower()}-{level}'
            models = harness.scripted()
            models['grounder'] = failing_model(error_class)
            with redirect_stdout(StringIO()) as console:
                harness.run(name, models=models, tracing={'mode': mode})
            directory = Path(harness.TMP) / 'runs' / name
            written = [p for p in directory.rglob('*') if p.is_file()]
            check(f'{error_class.__name__} at {level}: the run wrote its records ({len(written)} files, result.json '
                  f'among them)', (directory / 'result.json').is_file())
            check(f'{error_class.__name__} at {level}: no written file holds the credential (byte scan)',
                  not leaking_files(directory))
            check(f'{error_class.__name__} at {level}: the console shows no credential',
                  SECRET not in console.getvalue())

    # The class contract after final-1 (HTTP API contract +).
    plain = RuntimeError('provider rejected the request (HTTP 400)')
    check('a clean built-in error rendered natively from plain arguments keeps its exact class',
          log.scrub_exception(plain) is plain and type(plain) is RuntimeError)

    class PlainSDKError(RuntimeError):
        pass
    sdk = PlainSDKError('quota exceeded', 429)
    check('a clean SDK subclass without its own rendering keeps its exact class',
          log.scrub_exception(sdk) is sdk and type(sdk) is PlainSDKError)

    clean = CleanSDKError()
    out = log.scrub_exception(clean)
    check('a clean SDK error with its own __str__ is the same object, switched to the redacting subclass: isinstance, '
          'name and text kept', out is clean and isinstance(out, CleanSDKError) and type(out) is not CleanSDKError
          and type(out).__name__ == 'CleanSDKError' and str(out) == 'provider rejected the request (HTTP 400)')

    late = LateReveal()
    out = log.scrub_exception(late)
    check('LateReveal through the boundary: every later rendering is redacted (str x5, repr)',
          all(SECRET not in str(out) for _ in range(5)) and SECRET not in repr(out) and isinstance(out, LateReveal))

    class Revealer:
        calls = 0

        def __str__(self):
            Revealer.calls += 1
            return 'fine' if Revealer.calls <= 2 else SECRET
        __repr__ = __str__
    wrapped = RuntimeError(Revealer())
    out = log.scrub_exception(wrapped)
    check('a built-in error whose argument renders through its own code (class cannot switch) is withheld',
          type(out) is log.CredentialWithheldError and SECRET not in str(out))

    class Sneaky(str):
        def replace(self, *args, **kwargs):
            return self

    class SneakyText(RuntimeError):
        def __str__(self):
            return Sneaky('token ' + SECRET)
    out = log.scrub_exception(SneakyText())
    check('a rendering returned as a str subclass that refuses replace is redacted on its plain characters',
          SECRET not in str.__str__(str(out)) if not isinstance(out, log.CredentialWithheldError) else True)

    shutil.rmtree(harness.TMP, ignore_errors=True)
    print(f'{len(CHECKS)} checks, ' + ('all passed' if all(CHECKS) else f'{CHECKS.count(False)} FAILED'))
    raise SystemExit(0 if all(CHECKS) else 1)


if __name__ == '__main__':
    main()
