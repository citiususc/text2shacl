"""Runs ``text2shacl`` (``text2shacl.cli.main``) in this process with scripted models, for terminal tests.

    python tests/support/cli_terminal_driver.py <scenario> <work dir> [cli arguments...]

The scenario fixes the run configuration and its scripted models (no network, no real model); the CLI arguments are
passed as given (``generate --config <work dir>/run.yaml ...`` or ``resume ...``). Every model call and the run
directories stay under <work dir>. ``resume`` reuses the scenario's models from a fresh script, as a later process
would: its replies continue where the suspension stopped only for the scenarios that script them.
"""

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [REPO, os.path.join(REPO, "src")]

import yaml  # noqa: E402

import tests.integration.workflows.test_generalized_hitl as g  # noqa: E402
import tests.integration.workflows.test_interaction_routing as routing  # noqa: E402
import tests.integration.workflows.test_semantic_completion_pipeline as p  # noqa: E402
import tests.support.workflow as s  # noqa: E402
from tests.support.target_selection import none, pick  # noqa: E402

import text2shacl.config as config_module  # noqa: E402
import text2shacl.runtime.batch_runs as batch_runs  # noqa: E402
import text2shacl.runtime.runs as runs  # noqa: E402
from text2shacl.config import parse_run_config  # noqa: E402


def scenario(name: str, work: str, trace: str):
    """(configuration document, models) of a scenario."""
    base = {"inference": {"backend": "databricks", "model": "gpt-oss-120b"}, "tracing": {"mode": trace},
            "output": {"output_dir": os.path.join(work, "out")}}
    if name == "target":  # choose_target: two linked classes could be the focus
        run = s.Run(routing.TWO_CLASSES)
        run.script(routing.SELECTOR, none("ambiguous_focus"))
        mode = os.environ.get("T2S_MODE", "hitl")  # "default": the key left out
        return {**base, "input": {"constraint": routing.TWO_TEXT, "ontology": s.ONTOLOGY},
                **({} if mode == "default" else {"system": {"interaction_mode": mode}})}, run.models
    if name == "value":  # provide_value: the requirement names no value; the answer 250 completes it
        run = s.Run(g.value_kit(), grounder=[p.value_gap("adequate"), lambda m: p.compared(m, "250")])
        return {**base, "input": {"constraint": g.VALUE_TEXT, "ontology": s.ONTOLOGY},
                "system": {"interaction_mode": "hitl"}}, run.models
    if name == "core":  # nothing to ask: a run that goes straight to its result
        run = s.Run(s.CORE)
        return {**base, "input": {"constraint": s.CORE["text"], "ontology": s.ONTOLOGY},
                "system": {"interaction_mode": os.environ.get("T2S_MODE", "automatic")}}, run.models
    if name == "batch":  # an independent batch: two items ask, one goes on
        import json
        import tests.integration.batches.test_batch_runs as batches
        lines = [{"id": "asks", "constraint": routing.TWO_TEXT}, {"id": "goes-on", "constraint": s.CORE["text"]},
                 {"id": "asks-too", "constraint": routing.TWO_TEXT}]
        os.makedirs(os.path.join(work, "batch"), exist_ok=True)
        with open(os.path.join(work, "batch", "items.jsonl"), "w", encoding="utf-8") as handle:
            handle.write("\n".join(json.dumps(line) for line in lines) + "\n")
        models = batches.models_for((routing.TWO_CLASSES,), (s.CORE,), (routing.TWO_CLASSES,))
        models[routing.SELECTOR].replies += [none("ambiguous_focus"), pick("T1"), none("not_mentioned")]
        models["grounder"].replies = [reply for reply in models["grounder"].replies if reply is not None]
        return {**base, "input": {"batch": True, "batch_mode": "independent", "constraints_file": "batch/items.jsonl",
                                  "ontology": batches.ONTOLOGY},
                "system": {"interaction_mode": "hitl"}}, models
    raise SystemExit(f"unknown scenario {name}")


def main():
    name, work, *argv = sys.argv[1:]
    document, models = scenario(name, work, os.environ.get("T2S_TRACE", "OFF"))
    path = os.path.join(work, "run.yaml")
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(document, handle)
    real_execute = runs.execute_run
    real_resume, real_item = runs.resume_run, batch_runs.resume_batch_item
    config_module.load_run_config = lambda config, overrides=None: parse_run_config(
        document, base_dir=work, config_path=path, overrides=overrides)
    runs.execute_run = lambda config: real_execute(config, models=models, cwd=work)
    runs.resume_run = lambda directory, response=None: real_resume(directory, response, models=models)
    batch_runs.resume_batch_item = lambda directory, item, response: real_item(directory, item, response, models=models)
    import text2shacl.cli as cli
    cli.main(argv)


if __name__ == "__main__":
    main()
