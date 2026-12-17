"""``inference.chat_template_profile`` in the run configuration, the built models and the run identity — offline.

    python tests/unit/config/test_chat_template_profile_config.py

A configuration without the key stays valid (``auto`` everywhere); ``auto`` / ``multi_system`` / ``single_system``
are accepted globally and per agent, anything else refused with its path; agents inherit the global value and may
override it; ``auto`` is resolved with the agent's own effective backend and model; every model builder receives the
agent's profile; the resolved configuration records configured and effective profiles; the NL2SHACL run identity
carries every role's effective profile, and a manifest written before profiles existed matches only an all
``multi_system`` run — every other identity key is compared exactly as before."""
from tests.support.paths import ROOT as TEST_ROOT
import sys
import tempfile

import yaml

from text2shacl.config import RunConfigError, parse_run_config, resolved_config
from text2shacl.config.schema import AGENT_ROLES, ON_DEMAND_AGENT_ROLES

CHECKS = []
TMP = tempfile.mkdtemp(prefix="text2shacl-chat-template-config-")
ONTOLOGY = """@prefix ex: <http://example.org/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
ex:Book a owl:Class .
"""
ALL_ROLES = (*AGENT_ROLES, *ON_DEMAND_AGENT_ROLES)


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def config(**inference):
    document = {"input": {"constraint": "Every Book must have an author.", "ontology": ONTOLOGY},
                "inference": {"backend": "databricks", "model": "gpt-oss-120b", **inference}}
    return parse_run_config(document, base_dir=TMP)


def error(**inference):
    try:
        config(**inference)
    except RunConfigError as exc:
        return exc.path
    return None


def effective(run_config):
    models = {**run_config.agent_models, **run_config.on_demand_models}
    return {role: settings.effective_chat_template_profile for role, settings in models.items()}


def configuration_checks():
    old = config()
    check("a configuration without the key is valid: auto globally and for every agent",
          old.inference.chat_template_profile == "auto"
          and {s.chat_template_profile for s in {**old.agent_models, **old.on_demand_models}.values()} == {"auto"}
          and old.sources.get("inference.chat_template_profile") == "default")
    check("... and GPT-OSS resolves to multi_system for every role (the behaviour before profiles)",
          set(effective(old).values()) == {"multi_system"} and set(effective(old)) == set(ALL_ROLES))
    for value in ("auto", "multi_system", "single_system"):
        run = config(chat_template_profile=value)
        check(f"explicit global {value}: accepted, inherited by every agent",
              run.inference.chat_template_profile == value
              and {s.chat_template_profile for s in run.agent_models.values()} == {value})
    check("an unknown global value is refused with its path",
          error(chat_template_profile="single") == "inference.chat_template_profile"
          and error(chat_template_profile=True) == "inference.chat_template_profile")
    check("an unknown per-agent value is refused with its path",
          error(agents={"decomposer": {"chat_template_profile": "system_merge"}})
          == "inference.agents.decomposer.chat_template_profile")
    run = config(model="qwen35-122b-a10b", chat_template_profile="auto",
                 agents={"decomposer": {"chat_template_profile": "single_system"},
                         "grounder": {"chat_template_profile": "multi_system"}})
    profiles = effective(run)
    check("global and per-agent (D07 example): decomposer single_system, grounder multi_system, others inherit auto",
          run.agent_models["decomposer"].chat_template_profile == "single_system"
          and run.agent_models["grounder"].chat_template_profile == "multi_system"
          and run.agent_models["corrector"].chat_template_profile == "auto"
          and profiles["grounder"] == "multi_system" and profiles["corrector"] == "single_system"
          and profiles["document_composer"] == "single_system")
    run = config(agents={"decomposer": {"model": "qwen35-122b-a10b"},
                         "grounder": {"backend": "hugging_face", "model": "Qwen/Qwen3.5-122B-A10B"}})
    profiles = effective(run)
    check("auto is resolved with the agent's own effective model: a Qwen decomposer under a GPT-OSS run",
          profiles["decomposer"] == "single_system" and profiles["corrector"] == "multi_system")
    check("... and with its own backend: the same Qwen family on hugging_face has no verified entry (multi_system)",
          profiles["grounder"] == "multi_system")
    resolved = resolved_config(run)
    check("resolved_config: the global configured profile, each agent's configured one and every role's effective one",
          resolved["inference"]["chat_template_profile"] == "auto"
          and resolved["inference"]["agents"]["decomposer"]["chat_template_profile"] == "auto"
          and resolved["inference"]["effective_chat_template_profiles"]["decomposer"] == "single_system"
          and resolved["inference"]["effective_chat_template_profiles"]["corrector"] == "multi_system"
          and set(resolved["inference"]["effective_chat_template_profiles"]) == set(ALL_ROLES))


def builder_checks():
    import text2shacl.inference.models as inference_models
    from text2shacl.runtime import batch_runs
    from text2shacl.workflows import create_system

    run = config(model="qwen35-122b-a10b", agents={"grounder": {"chat_template_profile": "multi_system"}})
    built, original = [], inference_models.build_chat_model
    inference_models.build_chat_model = lambda **kwargs: built.append(kwargs) or object()
    try:
        system = create_system("full", run)
        request = __import__("text2shacl.config", fromlist=["build_generation_request"]).build_generation_request(run)
        for role in AGENT_ROLES:
            system._model(role, request)
        batch_runs._shared_models(run)
    finally:
        inference_models.build_chat_model = original
    by_role = {}
    for kwargs in built:
        by_role.setdefault(kwargs["role"], []).append(kwargs.get("chat_template_profile"))
    check("every role's model (single run and batch) is built with the agent's configured profile",
          set(by_role) == set(AGENT_ROLES) and by_role["grounder"] == ["multi_system", "multi_system"]
          and all(v == ["auto", "auto"] for role, v in by_role.items() if role != "grounder"))
    from text2shacl.inference.models import build_chat_model
    from text2shacl.inference.policy import RetryPolicy, TimeoutPolicy
    a = build_chat_model(backend="databricks", model="qwen35-122b-a10b", temperature=0.0, max_new_tokens=10,
                         retry=RetryPolicy(), timeouts=TimeoutPolicy(), role="decomposer")
    b = build_chat_model(backend="databricks", model="qwen35-122b-a10b", temperature=0.0, max_new_tokens=10,
                         retry=RetryPolicy(), timeouts=TimeoutPolicy(), role="decomposer",
                         chat_template_profile="multi_system")
    check("the real builder: two agents with different profiles never share a model instance",
          a is not b and a.chat_template.effective == "single_system" and b.chat_template.effective == "multi_system")


def identity_checks():
    sys.path.insert(0, str(TEST_ROOT))
    from evaluation.nl2shacl.runner import chat_template_profiles, identity_differences

    gpt = config()
    qwen = config(model="qwen35-122b-a10b")
    base = {"config": {"file_sha256": "a", "normalized_sha256": "b"}, "protocol": "paper",
            "input_protocol": "text2shacl-native", "dataset_commit": "d", "framework_commit": "f", "system": "full",
            "system_label": "x", "selected_ids": ["snik-1"]}
    current_gpt = {**base, "chat_template_profiles": chat_template_profiles(gpt)}
    current_qwen = {**base, "chat_template_profiles": chat_template_profiles(qwen)}
    check("the identity records every role's effective profile (on-demand roles included), deterministically",
          set(chat_template_profiles(gpt)) == set(ALL_ROLES) and chat_template_profiles(gpt) == chat_template_profiles(
              config()) and set(chat_template_profiles(qwen).values()) == {"single_system"})
    check("a manifest from before profiles (no key) matches an all-multi_system run (behaviour provably identical)",
          identity_differences(base, current_gpt) == [])
    check("... but never a run with any single_system role (e.g. resuming the failed Qwen campaign)",
          identity_differences(base, current_qwen) == ["chat_template_profiles"])
    mixed = {**current_gpt, "chat_template_profiles": {**current_gpt["chat_template_profiles"],
                                                       "decomposer": "single_system"}}
    check("... nor a run where only one role is single_system", identity_differences(base, mixed)
          == ["chat_template_profiles"])
    check("the compatibility never excuses another difference: a different framework commit is still refused",
          identity_differences(base, {**current_gpt, "framework_commit": "other"}) == ["framework_commit"])
    check("... nor a different configuration, dataset or selection",
          identity_differences(base, {**current_gpt, "config": {"file_sha256": "z", "normalized_sha256": "b"},
                                      "dataset_commit": "e", "selected_ids": ["snik-2"]})
          == ["config", "dataset_commit", "selected_ids"])
    check("two manifests that both carry profiles are compared exactly",
          identity_differences(current_gpt, current_qwen) == ["chat_template_profiles"]
          and identity_differences(current_qwen, current_qwen) == [])
    check("a current run without profiles (no case) is never matched against a profiled manifest by the rule",
          identity_differences(current_gpt, {**base, "chat_template_profiles": {}}) == ["chat_template_profiles"])


def example_checks():
    benchmark = yaml.safe_load((TEST_ROOT / "evaluation" / "nl2shacl" / "nl2shacl.yaml").read_text(encoding="utf-8"))
    check("the canonical benchmark configuration is unchanged by the feature (no profile key: its hashes stay)",
          "chat_template_profile" not in yaml.safe_dump(benchmark))


def main():
    configuration_checks()
    builder_checks()
    identity_checks()
    example_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
