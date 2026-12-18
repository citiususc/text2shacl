"""COMP-CAP: the Document Composer's own output budget is 5000 tokens.

    python -B tests/unit/composition/test_composer_output_budget.py

Contract (same mechanism as critic_cases, ``ROLE_DEFAULT_MAX_NEW_TOKENS``): without an explicit max_new_tokens the
document_composer gets 5000; an explicit global max_new_tokens is still inherited by every agent without an
override (precedence unchanged); ``inference.agents.document_composer.max_new_tokens`` always wins. The
benchmark configurations differ from the campaign configuration only by that override (and, for the
parallel profile, by ``inference.rate_limit``). Accepted after a 40-call A/B replay (truncated plans 15 -> 0,
accepted 5 -> 17 of 20; workspace the recorded regression fixture). Configuration only: nothing here calls a model.
"""
from tests.support.paths import ROOT as TEST_ROOT
import os
import sys
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

import yaml  # noqa: E402

from text2shacl.config.inference import resolve_agent_model, resolve_agent_models  # noqa: E402
from text2shacl.config.schema import (AGENT_ROLES, ON_DEMAND_AGENT_ROLES, ROLE_DEFAULT_MAX_NEW_TOKENS,  # noqa: E402
                                     InferenceSettings)
from evaluation.nl2shacl.config import (BenchmarkConfigError, case_run_config,  # noqa: E402
                                                   load_benchmark_config)

CHECKS = []
BENCH = os.path.join(REPO, 'evaluation', 'nl2shacl')
# The canonical benchmark profile. The historical campaign profiles (campaign, base and parallel)
# are archived outside the repository: the checks that only related those files to each other are retired with
# them; the budget guarantees are kept on the canonical profile and on its rate-limited variant built in memory.
CANONICAL = os.path.join(BENCH, 'nl2shacl.yaml')
ALL = (*AGENT_ROLES, *ON_DEMAND_AGENT_ROLES)


def check(name, ok):
    CHECKS.append(bool(ok))
    print(("ok   " if ok else "FAIL ") + name)


def tokens(settings):
    return {role: m.max_new_tokens for role, m in resolve_agent_models(settings, ALL).items()}


def without(data, *path):
    """``data`` with the key at ``path`` removed (a deep copy)."""
    data = yaml.safe_load(yaml.safe_dump(data))
    node = data
    for key in path[:-1]:
        node = node[key]
    node.pop(path[-1], None)
    return data


def main():
    plain = InferenceSettings(backend="databricks", model="m")
    budget = tokens(plain)
    check('1. no max_new_tokens anywhere: document_composer 5000 and critic_cases 5000 (their own defaults); every '
          'other agent the global default 3000',
          ROLE_DEFAULT_MAX_NEW_TOKENS == {"critic_cases": 5000, "document_composer": 5000}
          and budget["document_composer"] == 5000 and budget["critic_cases"] == 5000
          and all(n == 3000 for r, n in budget.items() if r not in ("document_composer", "critic_cases")))
    explicit = tokens(replace(plain, max_new_tokens=3000, max_new_tokens_set=True))
    check('2. an explicit global max_new_tokens is inherited by every agent, the composer included (precedence '
          'unchanged)', set(explicit.values()) == {3000})

    canonical = yaml.safe_load(open(CANONICAL))
    parallel = yaml.safe_load(yaml.safe_dump(canonical))
    parallel['text2shacl']['inference']['rate_limit'] = {'enabled': True, 'output_tokens_per_minute': 15000,
                                                         'safety_fraction': 1.0}
    check('3. the canonical profile overrides the composer budget explicitly (5000) and sets no limiter',
          canonical['text2shacl']['inference']['agents']['document_composer'] == {'max_new_tokens': 5000}
          and 'rate_limit' not in canonical['text2shacl']['inference'])

    import tempfile

    def load(document):
        with tempfile.NamedTemporaryFile('w', suffix='.yaml', delete=False) as handle:
            yaml.safe_dump(document, handle)
        try:
            return load_benchmark_config(handle.name)
        finally:
            os.unlink(handle.name)

    for config, name in ((load_benchmark_config(CANONICAL), 'canonical'), (load(parallel), 'rate-limited')):
        loaded = case_run_config(config, constraint='probe', ontology='<urn:probe> <urn:probe> <urn:probe> .')
        models = resolve_agent_models(loaded.inference, ALL)
        check(f'5. {name}: loads; composer 5000, critic_cases 5000, every other agent 3000; gpt-oss-120b, T=0',
              models['document_composer'].max_new_tokens == 5000 and models['critic_cases'].max_new_tokens == 5000
              and all(m.max_new_tokens == 3000 for r, m in models.items() if r not in ('document_composer',
                                                                                        'critic_cases'))
              and {(m.backend, m.model, m.temperature) for m in models.values()}
              == {('databricks', 'gpt-oss-120b', 0.0)})
    loaded = case_run_config(load(parallel), constraint='probe', ontology='<urn:probe> <urn:probe> <urn:probe> .')
    check('6. rate-limited: the limiter is enabled and its allowance admits the composer (5000 <= 15000)',
          loaded.inference.rate_limit.enabled and loaded.inference.rate_limit.output_tokens_per_minute == 15000)

    # The limiter check covers the on-demand composer: an allowance below 5000 is refused.
    tight = yaml.safe_load(yaml.safe_dump(parallel))
    tight['text2shacl']['inference']['rate_limit']['output_tokens_per_minute'] = 4000
    with tempfile.NamedTemporaryFile('w', suffix='.yaml', delete=False) as handle:
        yaml.safe_dump(tight, handle)
    try:
        load_benchmark_config(handle.name)
        refused = None
    except BenchmarkConfigError as exc:
        refused = str(exc)
    finally:
        os.unlink(handle.name)
    check('7. an OTPM allowance below the composer budget (4000 < 5000) is refused naming the largest role',
          refused is not None and 'max_new_tokens 5000' in refused)
    check('8. resolve_agent_model applies the composer default to settings built in code',
          resolve_agent_model(plain, 'document_composer').max_new_tokens == 5000
          and resolve_agent_model(plain, 'review_agent').max_new_tokens == 3000)

    failed = CHECKS.count(False)
    print(f"{len(CHECKS)} checks, {'all passed' if not failed else f'{failed} FAILED'}")
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
