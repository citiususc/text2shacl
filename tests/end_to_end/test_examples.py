"""The user examples: examples/single/{minimal,advanced}.yaml and examples/batch/{independent,combined}
(examples/service/ holds the two HTTP service settings examples, validated by test_api_http)
load with the real loader and every run (each batch item) passes the workflow's preflight — offline, no model.

    python tests/end_to_end/test_examples.py
"""
from tests.support.paths import ROOT as TEST_ROOT
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = str(TEST_ROOT)

from text2shacl.config import build_generation_request, build_item_request, load_run_config  # noqa: E402
from text2shacl.workflows import create_system  # noqa: E402

CHECKS = []
EXAMPLES = os.path.join(ROOT, "examples")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def preflight(path):
    config = load_run_config(path)
    system = create_system(config.system.name, config, models={})
    if not config.input.batch:
        system.preflight(build_generation_request(config))
        return config, []
    errors = [(item.id, item.error) for item in config.input.items if item.error]
    for item in config.input.items:
        if not item.error:
            system.preflight(build_item_request(config, item))
    return config, errors


def main():
    files = sorted(os.path.relpath(os.path.join(d, f), EXAMPLES) for d, _, fs in os.walk(EXAMPLES) for f in fs
                   if f.endswith((".yaml", ".jsonl")))
    check(f"exactly the four examples, their two JSONL inputs and the two service examples ({files})", files == [
        "batch/combined.jsonl", "batch/combined.yaml", "batch/independent.jsonl", "batch/independent.yaml",
        "service/local.example.yaml", "service/remote.example.yaml", "single/advanced.yaml", "single/minimal.yaml"])
    for name, batch_mode, count in (("single/minimal.yaml", None, 0), ("single/advanced.yaml", None, 0),
                                    ("batch/independent.yaml", "independent", 5),
                                    ("batch/combined.yaml", "combined", 5)):
        try:
            config, errors = preflight(os.path.join(EXAMPLES, name))
            outcome = (config.system.name, config.input.batch_mode if config.input.batch else None,
                       len(config.input.items) if config.input.batch else 0, errors)
        except Exception as exc:  # noqa: BLE001 - reported in the check
            outcome = repr(exc)
        check(f"{name}: loads, workflow full, every run passes the preflight offline ({outcome})",
              outcome == ("full", batch_mode, count, []))
    text = "".join(open(os.path.join(EXAMPLES, f), encoding="utf-8").read() for f in files)
    check("no placeholder input, no baseline, no former package name, no credential in the examples",
          "PLACEHOLDER" not in text and "my-inputs/" not in text and "baseline" not in text
          and "SHARD" not in text and "DATABRICKS_TOKEN:" not in text and "dapi" not in text)
    advanced = load_run_config(os.path.join(EXAMPLES, "single", "advanced.yaml"))
    check("the advanced example shows a configured target, context, guidance and a custom profile",
          advanced.target.iri.endswith("#Book") and bool(advanced.input.domain_context)
          and bool(advanced.input.shacl_generation_guidance) and bool(advanced.validation.custom_shacl_for_shacl))
    mode = getattr(advanced.tracing.mode, "value", advanced.tracing.mode)
    check(f"the advanced example uses FULL tracing ({mode})", mode == "FULL")
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
