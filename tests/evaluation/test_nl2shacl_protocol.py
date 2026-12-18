"""The NL2SHACL protocol: the one-shot hold-outs, the frozen configuration, the gold barrier, the prefix policy.

Reads the external dataset and framework (never modifies them); no model.

    python tests/evaluation/test_nl2shacl_protocol.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

import yaml  # noqa: E402

from evaluation.nl2shacl import barrier  # noqa: E402
from evaluation.nl2shacl.config import (  # noqa: E402
    DEFAULT_CONFIG,
    BenchmarkConfigError,
    case_run_config,
    load_benchmark_config,
)
from evaluation.nl2shacl.dataset import DEFAULT_DATASET_ROOT, load_dataset  # noqa: E402
from evaluation.nl2shacl.environment import REPOSITORY  # noqa: E402
from evaluation.nl2shacl.prefixes import official_prompt_module, paper_prefixes  # noqa: E402

# The snippet-mode profile is an offline test fixture (the canonical profile is evaluation/nl2shacl/nl2shacl.yaml).
SNIPPET_CONFIG = Path(REPO) / "tests" / "fixtures" / "configurations" / "nl2shacl-snippet.yaml"

CHECKS = []
DATASET = load_dataset()
FRAMEWORK = REPOSITORY["framework"].path
# Every role of the pipeline resolves (inherited), the Ontology Linker's two and the Target Selector's included.
ROLES = ("decomposer", "grounder",  "direct_synthesizer", "critic_cases", "critic_review",
         "corrector", "ontology_mention_extractor", "ontology_linker", "ontology_target_selector")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def raises(error, build):
    try:
        build()
    except error as exc:
        return str(exc) or type(exc).__name__
    return None


def main():
    one_shot_checks()
    domain_range_checks()
    config_checks()
    barrier_checks()
    prefix_checks()
    for name in ("dataset", "framework"):
        status = subprocess.run(["git", "-C", str(REPOSITORY[name].path), "status", "--porcelain"],
                                capture_output=True, text=True).stdout
        check(f"the external {name} checkout is untouched (no bytecode written)", status == "")
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


def one_shot_checks():
    """The hold-out is computed as the official prompt generator computes it: the last id of each subset's
    description file (generate_prompts.py: ``one_shot_id = ids[-1]``)."""
    source = (FRAMEWORK / "NL2SHACL-Translator" / "generate_prompts.py").read_text(encoding="utf-8")
    check("the official generator takes the one-shot example as the file's last id",
          "ids[-1]" in source)
    official = {}
    for subset in ("chemrof", "dbpedia", "dcat", "epo", "invoice", "snik"):
        path = DEFAULT_DATASET_ROOT / f"{subset}-dataset" / f"{subset}-descriptions.jsonl"
        ids = [json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        official[subset] = ids[-1]
    holdouts = DATASET.one_shot_ids("paper")
    check(f"one_shot_ids('paper') = the last id per subset, in file order ({list(holdouts)})",
          list(holdouts) == list(official.values()))
    check("one_shot_ids('all') is empty; evaluation_ids('all') is every raw id",
          DATASET.one_shot_ids("all") == () and DATASET.evaluation_ids("all") == DATASET.raw_ids())
    check("evaluation_ids('paper'): 234 = 240 - 6, none a hold-out",
          len(DATASET.evaluation_ids("paper")) == 234 and not set(holdouts) & set(DATASET.evaluation_ids("paper")))
    check("an unknown protocol is refused", raises(ValueError, lambda: DATASET.evaluation_ids("other")))
    check("subset_of maps every id to its subset", all(DATASET.subset_of(c.case_id) == c.subset
                                                       for c in DATASET.cases))


def domain_range_checks():
    """DBpedia's domain/range: present in the raw snippets; under the paper input protocol never visible to Text2SHACL
    as knowledge (no rdfs:domain/rdfs:range in the ontology, no supplementary value, no domain context); kept by
    text2shacl-native."""
    from rdflib import Graph, RDFS

    from evaluation.nl2shacl.adapter import adapt_case

    cases = [c for c in DATASET.cases if any(isinstance(e, dict) and ({"domain", "range"} & set(e))
                                             for e in c.snippet.values())]
    raw = [(c.case_id, e, f, v) for c in cases for e, entry in c.snippet.items() if isinstance(entry, dict)
           for f, v in entry.items() if f in ("domain", "range")]
    check(f"raw DBpedia snippets carry domain/range ({len(raw)} fields in {len(cases)} cases, all DBpedia)",
          len(cases) == 10 and {c.subset for c in cases} == {"dbpedia"} and len(raw) == 22)

    def relations(turtle):
        graph = Graph().parse(data=turtle, format="turtle")
        return len(list(graph.triples((None, RDFS.domain, None)))) + len(list(graph.triples((None, RDFS.range, None))))

    paper = {c.case_id: adapt_case(c, "paper") for c in cases}
    native = {c.case_id: adapt_case(c, "text2shacl-native") for c in cases}
    check("paper: the adapter records them as withheld (audit only), one per raw field",
          sum(len(a.audit.ontology.withheld_fields) for a in paper.values()) == len(raw)
          and all(a.audit.ontology.input_protocol == "paper" for a in paper.values()))
    check("paper: the effective ontology has no rdfs:domain / rdfs:range at all",
          all(relations(a.request.ontology) == 0 and "rdf-schema#domain" not in a.request.ontology
              and "rdf-schema#range" not in a.request.ontology for a in paper.values()))
    values = {str(v) for _, _, _, v in raw}
    check("paper: no domain/range value as a SupplementaryValue; no domain_context, no guidance, no options",
          all(not ({s.value for s in a.request.supplementary_values} & values) and a.request.domain_context is None
              and a.request.shacl_generation_guidance is None and dict(a.request.options) == {}
              for a in paper.values()))
    check("text2shacl-native keeps them: one rdfs:domain/rdfs:range triple per raw field, nothing withheld",
          sum(relations(a.request.ontology) for a in native.values()) == len(raw)
          and not any(a.audit.ontology.withheld_fields for a in native.values()))
    check("the protocols differ only in those triples (same supplementary values, same other triples)",
          all(paper[i].request.supplementary_values == native[i].request.supplementary_values
              and set(paper[i].request.ontology.splitlines()) == {
                  line for line in native[i].request.ontology.splitlines()
                  if "rdf-schema#domain" not in line and "rdf-schema#range" not in line} for i in paper))
    check("ids unchanged: 234 evaluated, the same six hold-outs",
          len(DATASET.evaluation_ids("paper")) == 234 and DATASET.one_shot_ids("paper")
          == ("chemrof-74", "dbpedia-10", "dcat-20", "epo-50", "invoice-79", "snik-8"))


def config_checks():
    # The historical snippet mode lives on as a test fixture; DEFAULT_CONFIG is the canonical full-ontology profile
    # (tests/evaluation/test_nl2shacl_full_ontology.py).
    check("the default configuration is the canonical profile; the snippet profile is a test fixture",
          DEFAULT_CONFIG.name == "nl2shacl.yaml" and DEFAULT_CONFIG.parent.parts[-2:] == ("evaluation", "nl2shacl")
          and SNIPPET_CONFIG.name == "nl2shacl-snippet.yaml")
    config = load_benchmark_config(SNIPPET_CONFIG)
    data = SNIPPET_CONFIG.read_bytes()
    import hashlib

    check("config identity: path, bytes and the SHA-256 of the file",
          config.path == "tests/fixtures/configurations/nl2shacl-snippet.yaml" and config.file_bytes == len(data)
          and config.file_sha256 == hashlib.sha256(data).hexdigest())
    document = yaml.safe_load(data)
    canonical = json.dumps(document, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    check("normalized SHA-256: the canonical JSON of the parsed document (comments do not count)",
          config.normalized_sha256 == hashlib.sha256(canonical).hexdigest())
    check("protocols, label and system", (config.protocol, config.input_protocol, config.system_label,
                                          config.system_name, config.tracing_mode)
          == ("paper", "paper", "text2shacl-snippet", "full", "SUMMARY"))
    run_config = case_run_config(config, constraint="probe", ontology="<urn:a> <urn:b> <urn:c> .")
    models = run_config.agent_models
    check(f"every agent resolves to Databricks gpt-oss-120b at temperature 0 ({sorted(models)})",
          set(models) == set(ROLES) and {(m.backend, m.model, m.temperature) for m in models.values()}
          == {("databricks", "gpt-oss-120b", 0.0)})
    check("normal token budgets: 3000 per agent, critic_cases 5000 (Text2SHACL's default for it)",
          {r: m.max_new_tokens for r, m in models.items()} == {**{r: 3000 for r in ROLES}, "critic_cases": 5000})
    # 2026-12-04 (D6, deliberate): the persistent-index semantic channel is ON by default — the protocol keeps
    # Text2SHACL's defaults, which now include it (previous assertion: no semantic channel).
    check("the Ontology Linker's retrieval at its defaults (lexical 5 / 0.0, semantic channel from the persistent "
          "vector index)",
          (run_config.ontology_linker.non_hybrid_lexical.limit, run_config.ontology_linker.non_hybrid_lexical.min_score) == (5, 0.0)
          and run_config.ontology_linker.semantic.enabled
          and run_config.ontology_linker.semantic.source == "vector_index")
    check("normal recovery and context rounds (Text2SHACL's defaults)",
          run_config.system.recovery_max_retries == 5 and (run_config.system.context_rounds.grounding,
                                                          run_config.system.context_rounds.direct,
                                                          run_config.system.context_rounds.critic) == (2, 1, 1) and not hasattr(run_config.system.context_rounds, "synthesis"))
    check("generic SHACL-for-SHACL validation only, no custom profile",
          run_config.validation.generic_shacl_for_shacl and not run_config.validation.custom_shacl_for_shacl)
    check("tracing SUMMARY without model I/O", run_config.tracing.mode == "SUMMARY"
          and not run_config.tracing.capture_model_io)
    check("benchmark settings: structural list normalization, ASER and LER",
          config.benchmark["structural"] == {"normalize_rdf_lists": True}
          and config.benchmark["aser"] == {"scale": 10, "batch_size": 100, "seed": 20261016}
          and config.benchmark["ler"] == {"prover_time_limit_seconds": 60, "process_timeout_seconds": 300})
    with tempfile.TemporaryDirectory() as tmp:
        def broken(edit):
            path = Path(tmp) / "c.yaml"
            path.write_text(edit(SNIPPET_CONFIG.read_text()))
            return raises(BenchmarkConfigError, lambda: load_benchmark_config(path))

        check("a configuration with an input section is refused",
              broken(lambda t: t.replace("  target: {}", "  input: {constraint: x}\n  target: {}")))
        check("a missing benchmark key is refused", broken(lambda t: t.replace("  system_label: text2shacl-snippet", "")))
        check("an unknown protocol is refused", broken(lambda t: t.replace("protocol: paper ", "protocol: other ")))
        check("an invalid text2shacl section is refused by Text2SHACL's own parser",
              broken(lambda t: t.replace("temperature: 0.0", "temperature: hot")))


def barrier_checks():
    llm_eval = REPOSITORY["llm-eval"].path
    blocked = [DEFAULT_DATASET_ROOT / "dcat-dataset" / "shacl" / "dcat-1.ttl",
               DEFAULT_DATASET_ROOT / "dcat-dataset" / "llm" / "example.txt",
               next((DEFAULT_DATASET_ROOT / "dcat-dataset" / "ontology").iterdir()),
               DEFAULT_DATASET_ROOT / "dcat.ttl", llm_eval / "README.md"]
    allowed = [DEFAULT_DATASET_ROOT / "dcat-dataset" / "dcat-descriptions.jsonl",
               DEFAULT_DATASET_ROOT / "dcat-dataset" / "llm" / "prefixes.json"]
    before = len(barrier.refused_opens())
    with barrier.generation_phase(DEFAULT_DATASET_ROOT, extra_roots=[llm_eval]):
        refused = [p.name for p in blocked if raises(barrier.GoldAccessError, lambda p=p: open(p).close())]
        opened = [p.name for p in allowed if not raises(OSError, lambda p=p: open(p).close())]
        active = barrier.active()
    check(f"during generation every reference path is refused ({refused})", len(refused) == len(blocked))
    check("during generation the translator's inputs open", len(opened) == len(allowed) and active)
    check("every refusal is counted", len(barrier.refused_opens()) - before == len(blocked))
    open(blocked[0]).close()
    check("outside generation (evaluation) the barrier allows everything", not barrier.active())


def prefix_checks():
    official = official_prompt_module(str(FRAMEWORK))
    case = next(c for c in DATASET.cases if c.case_id == "dcat-1")
    policy = paper_prefixes(DEFAULT_DATASET_ROOT, FRAMEWORK, case.subset, case.snippet)
    published = json.loads((DEFAULT_DATASET_ROOT / "dcat-dataset" / "llm" / "prefixes.json").read_text())
    expected = official.filter_prefixes(published, official.strip_excluded_keys(dict(case.snippet)))
    check("paper prefixes = the official filter_prefixes on the published prefixes.json, minus the empty prefix",
          dict(policy.exposed) == {k: v for k, v in expected.items() if k} and "" in expected
          and [d[0] for d in policy.dropped] == [""])
    check("the source and its SHA-256 are recorded", policy.source == "dcat-dataset/llm/prefixes.json"
          and len(policy.source_sha256) == 64)


if __name__ == "__main__":
    sys.exit(main())
