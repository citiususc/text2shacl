"""Command-line generation and persisted-run resumption."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv



PROJECT_ROOT = Path(__file__).resolve().parents[2]




def load_run_environment(env_file=None):
    """The environment of ``text2shacl generate``: the process environment first,
    then ``--env-file`` (when given; it must exist), then the standard .env
    (``./.env``, else the project's). No file ever overrides a variable that is
    already set. Returns the files loaded, in order."""
    loaded = []
    if env_file:
        path = Path(env_file).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"--env-file not found: {path}")
        load_dotenv(dotenv_path=path, override=False)
        loaded.append(path)
    for candidate in (Path.cwd() / ".env", PROJECT_ROOT / ".env"):
        path = candidate.resolve()
        if path.is_file():
            if path not in loaded:
                load_dotenv(dotenv_path=path, override=False)
                loaded.append(path)
            break
    return loaded


def generate_main(argv=None) -> int:
    """``text2shacl generate --config run.yaml``: one reproducible run. Exit status:
    0 valid, 1 executed but invalid (complete-only: no document; the run
    directory says why), 2 invalid configuration or failed preflight (the
    generation never started: no model called, no run directory), 3 suspended
    (``hitl``: no verdict yet, interaction_request.json says what it asks).
    At a terminal, progress is shown on standard error and a ``hitl`` run asks its questions there
    (``text2shacl.cli_terminal``); ``--verbose`` adds technical detail."""
    from text2shacl.cli_terminal import Terminal
    from text2shacl.config import RunConfigError, load_run_config
    from text2shacl.runtime.human_interaction import HITL, InteractionRefused
    from text2shacl.runtime.runs import EXIT_CONFIGURATION, execute_run

    parser = argparse.ArgumentParser(prog="text2shacl generate", description="Run one Text2SHACL generation configuration.")
    parser.add_argument("--config", required=True, help="the run configuration (YAML)")
    parser.add_argument("--env-file", help="credentials file loaded after the process environment, before .env")
    parser.add_argument("--run-id", help="overrides output.run_id")
    parser.add_argument("--output-dir", help="overrides output.output_dir (the run directory)")
    parser.add_argument("--system", help="overrides system.name: the workflow (full, an ablation, few_shot)")
    parser.add_argument("--verbose", action="store_true",
                        help="show each step with technical detail, and the run's log, on standard error")
    args = parser.parse_args(argv)
    terminal = Terminal(verbose=args.verbose)
    try:
        loaded = load_run_environment(args.env_file)
        config = load_run_config(args.config, overrides={"output.run_id": args.run_id,
                                                         "output.output_dir": args.output_dir,
                                                         "system.name": args.system})
        terminal.start(config)
        with terminal.watching():
            outcome = execute_run(config)
    except (RunConfigError, FileNotFoundError) as exc:
        print(f"invalid_configuration: {exc}", file=sys.stderr)
        return EXIT_CONFIGURATION
    for path in loaded:
        print(f"Environment: {path}")
    print(f"Run:     {outcome.run_id}")
    print(f"Output:  {outcome.run_directory}")
    if terminal.interactive and config.system.interaction_mode == HITL:
        try:
            outcome = answer_questions(terminal, outcome)
        except InteractionRefused as exc:
            print(f"{exc.code}: {exc}", file=sys.stderr)
            return EXIT_CONFIGURATION
        except (RunConfigError, OSError, ValueError) as exc:
            print(f"invalid_configuration: {exc}", file=sys.stderr)
            return EXIT_CONFIGURATION
    terminal.finished(outcome)
    for line in run_summary(outcome):
        print(line)
    if outcome.system_error:
        print(f"run stopped: {outcome.system_error['type']}: {outcome.system_error['message']}", file=sys.stderr)
    return outcome.exit_code


def answer_questions(terminal, outcome):
    """Ask a person, at the terminal, each question the run waits on, and continue it with each answer through the
    persisted resume path (``resume_run``, ``resume_batch_item`` for an independent batch's items). A refused answer is
    explained and asked again (nothing is consumed); other refusals propagate. End of input or Ctrl+C at a question
    returns the run as it waits. Returns the latest outcome."""
    if hasattr(outcome, "items"):
        return _answer_batch(terminal, outcome)
    from text2shacl.runtime import runs

    while getattr(outcome, "interaction", None):
        directory = outcome.run_directory
        response = _accepted_answer(terminal, outcome.interaction, lambda answer: runs.resume_run(directory, answer),
                                    directory)
        if response is None:
            return outcome
        outcome = response
    return outcome


def _accepted_answer(terminal, request, resume, directory, *, item=None, item_directory=None):
    """The outcome of the first answer to ``request`` that ``resume`` accepts, or None when the person gave none."""
    from text2shacl.cli_terminal import ANSWER_REFUSALS, read_answer, safe, suspended_hint
    from text2shacl.runtime.human_interaction import InteractionRefused, validate_interaction_response

    try:
        response = terminal.ask(request, item=item)
    except (EOFError, KeyboardInterrupt):
        suspended_hint(terminal.write, terminal.style, directory, item=item, item_directory=item_directory)
        return None
    while True:
        try:
            validate_interaction_response(response)
            with terminal.watching():
                return resume(response)
        except InteractionRefused as exc:
            if exc.code not in ANSWER_REFUSALS:
                raise
            terminal.write(terminal.style.warn(f"  Not accepted ({exc.code}): {safe(str(exc))}"))
        try:
            response = read_answer(request, terminal._read, terminal.write, terminal.style)
        except (EOFError, KeyboardInterrupt):
            suspended_hint(terminal.write, terminal.style, directory, item=item, item_directory=item_directory)
            return None


def _answer_batch(terminal, outcome):
    """An independent batch: each suspended item's questions, in item order, each answer for its own item only."""
    import dataclasses
    from text2shacl.runtime import batch_runs
    from text2shacl.runtime.human_interaction import SUSPENDED

    items, stopped = list(outcome.items), False
    for index, item in enumerate(items):
        while item.status == SUSPENDED and item.interaction:
            answered = _accepted_answer(
                terminal, item.interaction,
                lambda answer, item_id=item.id: batch_runs.resume_batch_item(outcome.run_directory, item_id, answer),
                outcome.run_directory, item=item.id, item_directory=item.directory)
            if answered is None:  # no answer: this item, and the later ones, keep waiting
                stopped = True
                break
            items[index] = item = answered
        if stopped or item.status in ("INTERRUPTED", "CANCELLED"):
            break
    status, valid, complete = batch_runs._parent_status([i.summary() for i in items])
    interruption = batch_runs._pending_interruption(outcome.run_directory) if status in ("INTERRUPTED", "CANCELLED") \
        else outcome.interruption
    return dataclasses.replace(outcome, items=items, status=status, valid=valid, document_complete=complete,
                               interruption=interruption)


def resume_main(argv=None) -> int:
    """Answer a persisted interaction and continue its run. Never asks a question: a run that suspends again exits 3
    with its new request (automation keeps working at a terminal too); ``--verbose`` and the terminal's progress are as
    for ``generate``."""
    from text2shacl.cli_terminal import Terminal
    from text2shacl.runtime.human_interaction import InteractionRefused
    from text2shacl.config import RunConfigError
    from text2shacl.runtime.runs import EXIT_CONFIGURATION, resume_run

    parser = argparse.ArgumentParser(prog="text2shacl resume")
    parser.add_argument("run_directory")
    parser.add_argument("--answer", required=True)
    parser.add_argument("--item", default=None,
                        help="the suspended item of an independent batch run directory to answer")
    parser.add_argument("--verbose", action="store_true",
                        help="show each step with technical detail, and the run's log, on standard error")
    args = parser.parse_args(argv)
    terminal = Terminal(verbose=args.verbose)
    try:
        load_run_environment()
        with open(args.answer, encoding="utf-8") as handle:
            response = json.load(handle)
        if args.item is not None:
            from text2shacl.runtime.batch_runs import resume_batch_item

            with terminal.watching():
                item = resume_batch_item(args.run_directory, args.item, response)
            print(f"Item:    {item.id}")
            print(f"Status:  {item.status}")
            print(f"Output:  {item.directory}")
            return 3 if item.status == "SUSPENDED" else 0 if item.status == "READY" else 1
        with terminal.watching():
            outcome = resume_run(args.run_directory, response)
    except InteractionRefused as exc:
        print(f"{exc.code}: {exc}", file=sys.stderr)
        return EXIT_CONFIGURATION
    except (RunConfigError, OSError, ValueError) as exc:
        print(f"invalid_configuration: {exc}", file=sys.stderr)
        return EXIT_CONFIGURATION
    terminal.finished(outcome)
    print(f"Run:     {outcome.run_id}")
    print(f"Output:  {outcome.run_directory}")
    for line in run_summary(outcome):
        print(line)
    if outcome.system_error:
        print(f"run stopped: {outcome.system_error['type']}: {outcome.system_error['message']}", file=sys.stderr)
    return outcome.exit_code


def run_summary(outcome) -> list:
    """What ``text2shacl generate`` prints about a finished run: its status, the
    compatibility ``valid``, the one shapes.ttl and, briefly, what needs review.
    READY means all automatic checks applicable passed and no unresolved issue
    was detected — never a claim that the SHACL is correct. A suspended run
    has no status and no document: it says what it asks a person."""
    from text2shacl.runtime.runs import INTERACTION_REQUEST_FILE

    if getattr(outcome, "interaction", None):
        request = outcome.interaction
        return ["Phase:   SUSPENDED", f"Interaction: {request['interaction_id']} ({request['request_type']}, "
                                      f"{request['constraint_id']}: {request['reason_code']})",
                f"Request: {os.path.join(outcome.run_directory, INTERACTION_REQUEST_FILE)}"]
    status = outcome.status
    lines = [f"Status:  {status}", f"Valid:   {outcome.valid}"]
    if status != "READY":
        lines.append(f"Review required: {status == 'REVIEW_REQUIRED'}")
        lines.append(f"Document complete: {bool(getattr(outcome, 'document_complete', False))}")
    if status not in ("FAILED", "SUSPENDED"):
        lines.append(f"Shapes:  {os.path.join(outcome.run_directory, 'shapes.ttl')}")
    if hasattr(outcome, "items"):  # a batch: every item's status
        statuses = [item.status for item in outcome.items]
        lines.append(f"Items:   {len(statuses)} ({', '.join(f'{statuses.count(s)} {s}' for s in sorted(set(statuses)))}) "
                     f"[{outcome.mode}]")
    review = [c for c in getattr(outcome, "constraints", []) if c.get("status") != "READY"]
    for item in review[:5]:
        reason = (item.get("review_reasons") or [{}])[0]
        lines.append(f"  {item.get('label') or item['constraint_id']}: {item['status']}"
                     + (f" ({reason.get('stage')}: {reason.get('code')})" if reason else ""))
    if len(review) > 5:
        lines.append(f"  ... {len(review) - 5} more in result.json")
    return lines


def serve_main(argv=None) -> int:
    """Start the optional single-process HTTP service without loading .env files."""
    parser = argparse.ArgumentParser(prog="text2shacl serve")
    parser.add_argument("--settings", help="administrator-owned deployment YAML")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    try:
        import importlib
        importlib.import_module('fastapi')
        importlib.import_module('python_multipart')
        import uvicorn
    except ImportError:
        print("serve requires the 'api' extra: install text2shacl[api].", file=sys.stderr)
        return 2
    from text2shacl.api.app import create_app
    from text2shacl.service.settings import DeploymentSettings, load_settings
    try:
        import ipaddress
        settings = load_settings(args.settings) if args.settings else DeploymentSettings(
            data_root=str(Path.cwd() / '.text2shacl-service'))
        if not 1 <= args.port <= 65535:
            raise ValueError('Port must be between 1 and 65535.')
        if settings.deployment_mode == 'local' and not ipaddress.ip_address(args.host).is_loopback:
            raise ValueError('Local deployment must bind to loopback.')
        if any(os.environ.get(key, '1') != '1' for key in ('WEB_CONCURRENCY', 'UVICORN_WORKERS')):
            raise ValueError('Only one server process is supported.')
        app = create_app(settings)
    except (ValueError, OSError):
        print('Invalid service configuration; check deployment settings and loopback binding.', file=sys.stderr)
        return 2
    if not settings.providers:
        print('Warning: no inference provider is configured in the deployment settings; the service starts, but '
              'it refuses translations (GET /health: execution_available false).', file=sys.stderr)
    uvicorn.run(app, host=args.host, port=args.port, workers=1, proxy_headers=False, access_log=False)
    return 0


def main(argv=None):
    """Run the selected command."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "serve":
        raise SystemExit(serve_main(argv[1:]))
    if argv[:1] == ["generate"]:
        raise SystemExit(generate_main(argv[1:]))
    if argv[:1] == ["resume"]:
        raise SystemExit(resume_main(argv[1:]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "resume", "serve"))
    parser.parse_args(argv)
