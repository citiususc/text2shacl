"""One default temperature, 0.0, for every interface — offline, the provider faked (no network, no credential).

    python tests/unit/config/test_temperature_default.py

The run configuration (YAML, CLI and API all resolve through it), the Python settings object and the Databricks
adapter called directly all default to the one ``text2shacl.inference.defaults.DEFAULT_TEMPERATURE`` = 0.0, and the
adapter sends that value; an explicit value still wins, globally and per agent. 0.0 does not promise determinism."""
from tests.support.paths import ROOT as TEST_ROOT
import inspect
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

from text2shacl.config.loader import load_run_config  # noqa: E402
from text2shacl.config.schema import InferenceSettings  # noqa: E402
from text2shacl.inference import defaults  # noqa: E402
from text2shacl.inference.providers import databricks  # noqa: E402

CHECKS = []
EXAMPLES = TEST_ROOT / "examples"


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


class _Response:
    status_code, headers, text = 200, {}, ""

    def json(self):
        return {"choices": [{"message": {"content": "pong"}, "finish_reason": "stop"}], "usage": {}}


def sent_payloads(**kwargs):
    sent = []
    old_post, old_credentials = databricks.httpx.post, databricks._get_credentials
    databricks.httpx.post = lambda url, **kw: sent.append(kw["json"]) or _Response()
    databricks._get_credentials = lambda: ("fake-token", "https://fake.invalid/serving")
    try:
        databricks._CHAT_LLM_CACHE.clear()
        databricks.get_chat_llm("fake-model", "gen", **kwargs).invoke("ping")
    finally:
        databricks.httpx.post, databricks._get_credentials = old_post, old_credentials
        databricks._CHAT_LLM_CACHE.clear()
    return sent


def config(inference_yaml):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "run.yaml"
        data = (EXAMPLES / "data").resolve()
        path.write_text(f"input:\n  constraint_file: {data / 'requirement.txt'}\n  ontology_file: {data / 'library.ttl'}\n"
                        f"inference:\n  backend: databricks\n  model: m\n{inference_yaml}", encoding="utf-8")
        return load_run_config(str(path))


def main():
    check("the one default is 0.0", defaults.DEFAULT_TEMPERATURE == 0.0)
    check("no other module defines its own default temperature",
          not [p for p in (TEST_ROOT / "src" / "text2shacl").rglob("*.py")
               if p.name != "defaults.py" and re.search(r"^DEFAULT_TEMPERATURE\s*=", p.read_text(encoding="utf-8"), re.M)])
    check("Python settings default to it", InferenceSettings("databricks", "m").temperature == 0.0)
    check("the Databricks adapter called directly defaults to it",
          inspect.signature(databricks.get_chat_llm).parameters["temperature"].default == 0.0)
    check("... and sends exactly 0.0 by default", [p["temperature"] for p in sent_payloads()] == [0.0])
    check("... and an explicit value when given", [p["temperature"] for p in sent_payloads(temperature=0.7)] == [0.7])
    resolved = config("")
    check("a run configuration without temperature resolves to 0.0", resolved.inference.temperature == 0.0)
    check("an explicit run temperature wins", config("  temperature: 0.3\n").inference.temperature == 0.3)
    per_agent = config("  temperature: 0.2\n  agents:\n    grounder:\n      temperature: 0.9\n")
    agents = getattr(per_agent.inference, "agents", None) or {}
    grounder = agents.get("grounder") if isinstance(agents, dict) else None
    check("a per-agent override wins for that agent only, the global value stays",
          per_agent.inference.temperature == 0.2 and grounder is not None and grounder.temperature == 0.9)
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
