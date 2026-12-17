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
    (``hitl``: no verdict yet, interaction_request.json says what it asks)."""
    from text2shacl.config import RunConfigError, load_run_config
    from text2shacl.runtime.runs import EXIT_CONFIGURATION, execute_run

    parser = argparse.ArgumentParser(prog="text2shacl generate", description="Run one Text2SHACL generation configuration.")
    parser.add_argument("--config", required=True, help="the run configuration (YAML)")
    parser.add_argument("--env-file", help="credentials file loaded after the process environment, before .env")
    parser.add_argument("--run-id", help="overrides output.run_id")
    parser.add_argument("--output-dir", help="overrides output.output_dir (the run directory)")
    parser.add_argument("--system", help="overrides system.name: the workflow (full, an ablation, few_shot)")
    args = parser.parse_args(argv)
    try:
        loaded = load_run_environment(args.env_file)
        config = load_run_config(args.config, overrides={"output.run_id": args.run_id,
                                                         "output.output_dir": args.output_dir,
                                                         "system.name": args.system})
        outcome = execute_run(config)
    except (RunConfigError, FileNotFoundError) as exc:
        print(f"invalid_configuration: {exc}", file=sys.stderr)
        return EXIT_CONFIGURATION
    for path in loaded:
        print(f"Environment: {path}")
    print(f"Run:     {outcome.run_id}")
    print(f"Output:  {outcome.run_directory}")
    for line in run_summary(outcome):
        print(line)
    if outcome.system_error:
        print(f"run stopped: {outcome.system_error['type']}: {outcome.system_error['message']}", file=sys.stderr)
    return outcome.exit_code


def resume_main(argv=None) -> int:
    """Answer a persisted interaction and continue its run."""
    from text2shacl.runtime.human_interaction import InteractionRefused
    from text2shacl.config import RunConfigError
    from text2shacl.runtime.runs import EXIT_CONFIGURATION, resume_run

    parser = argparse.ArgumentParser(prog="text2shacl resume")
    parser.add_argument("run_directory")
    parser.add_argument("--answer", required=True)
    parser.add_argument("--item", default=None,
                        help="the suspended item of an independent batch run directory to answer")
    args = parser.parse_args(argv)
    try:
        load_run_environment()
        with open(args.answer, encoding="utf-8") as handle:
            response = json.load(handle)
        if args.item is not None:
            from text2shacl.runtime.batch_runs import resume_batch_item

            item = resume_batch_item(args.run_directory, args.item, response)
            print(f"Item:    {item.id}")
            print(f"Status:  {item.status}")
            print(f"Output:  {item.directory}")
            return 3 if item.status == "SUSPENDED" else 0 if item.status == "READY" else 1
        outcome = resume_run(args.run_directory, response)
    except InteractionRefused as exc:
        print(f"{exc.code}: {exc}", file=sys.stderr)
        return EXIT_CONFIGURATION
    except (RunConfigError, OSError, ValueError) as exc:
        print(f"invalid_configuration: {exc}", file=sys.stderr)
        return EXIT_CONFIGURATION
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
