# Evaluation on NL2SHACL-Bench

`evaluation/` runs Text2SHACL on [NL2SHACL-Bench](https://github.com/DE-TUM/NL2SHACL-Dataset) and evaluates the results
with the benchmark's official evaluators, plus ASER, ASER-E2E and LER. It is used from a checkout of the repository (it is not
part of the installed package). The external repositories and tools are pinned in `evaluation/nl2shacl/dependencies.json` and
`evaluation/nl2shacl/environment.py`; they are downloaded, not distributed.

```bash
python -m evaluation.nl2shacl.setup --check      # verify the pinned dataset, evaluators, Java and SHACL2FOL
python -m evaluation.nl2shacl.setup --install    # obtain what is missing, then --check again
python -m evaluation.nl2shacl.runner --run-id <run> --dry-run   # plan the cases; no model call
python -m evaluation.nl2shacl.runner --run-id <run>             # translate (calls the configured models)
python -m evaluation.nl2shacl.evaluate --run-id <run>           # official metrics, ASER, LER; no model call
python -m evaluation.report --input <run directory>             # HTML/CSV report of a run (or --compare A B ...)
```

The benchmark configuration is frozen in `evaluation/nl2shacl/nl2shacl.yaml` (the ontology manifest and the few-shot
demonstrations are next to it). `--config` runs another benchmark configuration, such as a published campaign's
`config.yaml` (see [Published campaigns](#published-campaigns)). Runs are written to `experiments/nl2shacl/<run-id>/`
(ignored by Git) unless `--output-dir` says otherwise; `--resume` continues an interrupted run with the same identity.
The published campaigns are kept separately, in `evaluation/results/`.

## Benchmark ontologies

The benchmark uses six complete ontologies, pinned with their sources, versions and SHA-256 digests in
`evaluation/nl2shacl/ontologies/manifest.json`.

The six ontologies and their vector indexes are not distributed, neither in the repository nor in the package:
they are obtained and prepared locally, and stay out of Git. After `setup --install` (some recipes read the
NL2SHACL-Dataset checkout it installs):

```bash
python -m evaluation.nl2shacl.prepare_ontologies                      # every dataset
python -m evaluation.nl2shacl.prepare_ontologies --only invoice snik  # some of them
python -m evaluation.nl2shacl.prepare_ontologies --embeddings off     # without building the vector indexes
```

For each dataset, the command downloads the public sources its recipe reads into `external/ontology_sources/`
(`evaluation/nl2shacl/ontologies/sources.json` pins each by URL, version and SHA-256, checked on download), builds the
benchmark file `external/ontologies/<dataset>/ontology.ttl` with its recipe
(`evaluation/nl2shacl/ontologies/bundles.json`), and checks it against the digest pinned in the ontology manifest. A
file that cannot be obtained with its pinned bytes is not installed and that dataset fails: no other file is ever used
in its place. The file is then prepared in the ontology store with the generic preparation of
[Ontologies](ontologies.md#preparing-an-ontology-in-advance), and its vector index is built with the configured
embedding provider. `--embeddings off` prepares no vectors (a run builds them when it needs them), `--import-index DIR`
installs existing indexes from `DIR/<dataset>/index/` instead ([Distributed indexes](ontologies.md#distributed-indexes)),
and `--manifest FILE` records what was prepared.

Known limitations of the local preparation:

- **ChemROF.** The pinned ChemROF file is the document that Text2SHACL uses now; it differs in one triple from the
  historical snapshot used by the published campaigns.
- **Embeddings.** Building the indexes needs a compatible embedding provider with access to the embedding model, and
  rebuilt embeddings are not guaranteed to be identical to the original ones.

## What `setup --install` installs

- the NL2SHACL-Dataset, NL2SHACL-Framework and NL2SHACL-LLM-Eval repositories, and SHACL2FOL (with its Vampire 4.9
  binary), each at a pinned commit, under `external/`;
- the evaluation virtual environment `external/tools/nl2shacl-venv`, with the hash-locked packages of
  `evaluation/nl2shacl/requirements.lock` (RDFGraphGen 1.2.0 and its dependencies);
- a Temurin 21 Java runtime under `external/tools`, verified by SHA-256 (the system Java is never used).

The evaluation environment reuses Text2SHACL's own rdflib and pySHACL (the same versions on both sides): it is created
from Text2SHACL's interpreter with `--system-site-packages`.

## Requirements and known limitations

- **Platform.** Linux on x86-64: the pinned Java runtime archive and the Vampire binary bundled with SHACL2FOL are
  Linux x86-64 builds. Git and network access to GitHub and PyPI are needed for `--install`.
- **Use a conda environment for the evaluation.** `setup --install` must run from an interpreter that is not a
  virtual environment; a conda environment with Text2SHACL installed from the checkout is the supported setup (see
  [Installation](installation.md#evaluation-environment) for the commands).
  When Text2SHACL runs inside a standard `venv`, the evaluation environment inherits the *base* interpreter's
  packages instead of the venv's. It then misses rdflib, and the hash-locked installation fails (`rdflib>=7.0.0` is
  not pinned in `requirements.lock`); `setup --check` reports the missing pieces. This is a known limitation of the
  installation step only: Text2SHACL itself works in a standard `venv`, and the evaluators are not affected.
- **Not distributed.** The external repositories, SHACL2FOL, the Vampire binary, the Java runtime and the evaluation
  environment are installed locally under `external/nl2shacl/`, `external/shacl2fol/` and `external/tools/` (ignored by
  Git). They are not part of the repository or of the
  `text2shacl` package.
- **Ontologies.** See [Benchmark ontologies](#benchmark-ontologies).
- **Semantic linking.** Runs use each ontology's vector index, and the queries are embedded at run time. No index
  is distributed: `prepare_ontologies` builds them, or else the first run over each ontology does, with the
  provider.

## Metrics

| Metric | What it measures | Denominator |
|---|---|---|
| RDF-VR | outputs that are valid RDF | all requirements |
| Spec-VR | valid SHACL among the RDF-valid outputs | RDF-valid outputs |
| Vocab-VR | outputs that use only the ontology's vocabulary | SHACL-valid outputs |
| EMR, PMS | exact and partial structural match with the gold shapes | outputs whose structural evaluation succeeded (PMS: with a defined F1) |
| ASER | semantically equivalent shapes: the same focus nodes violate the generated and the gold shapes on a generated data graph | cases for which a data graph was generated |
| ASER-E2E | the same equivalent shapes | all requirements: failed and unevaluated cases count against it |
| LER | logical equivalence decided by the SHACL2FOL prover | cases the prover could decide (of those it was run on) |

The exact numerator and denominator of every value are columns of `evaluation/results/SUMMARY.csv`. A metric with a
zero denominator is reported as not available, never as zero. The structural tuple matching is described in
`evaluation/metrics/structural/tuples/README.md`.

## Published campaigns

`evaluation/results/` holds nine complete campaigns, each over the same 234 requirements of the six datasets:

| Campaign | Workflow | Model |
|---|---|---|
| `full-gpt-oss-120b` | Full | GPT-OSS-120B |
| `full-gpt-oss-20b` | Full | GPT-OSS-20B |
| `full-llama-3.3-70b` | Full | Llama 3.3 70B Instruct |
| `full-qwen3-next-80b` | Full | Qwen3-Next-80B-A3B-Instruct |
| `few-shot` | Few-shot | GPT-OSS-120B |
| `without-understanding` | Without Understanding | GPT-OSS-120B |
| `without-decomposer` | Without Decomposer | GPT-OSS-120B |
| `without-semantic-ir` | Without Semantic IR | GPT-OSS-120B |
| `without-correction` | Without Correction | GPT-OSS-120B |

The global results are summarized in the repository's README; `evaluation/results/SUMMARY.csv` holds every global
and per-dataset value and is rebuilt from the campaigns' native metrics by `evaluation/results/build_summary.py`
(`python evaluation/results/build_summary.py --check` verifies it). Each campaign directory holds:

- `config.yaml`, the campaign's configuration, and `manifest.json`: identity (configuration hashes, dataset and
  framework commits, selected cases, ontology identities and SHA-256), environment and status;
- `predictions.jsonl` (the generated SHACL document of each case, `null` for a failed one) and `results.jsonl` (each
  case's status and functional result);
- `cases/<id>/`, each case in the `FULL` layout of [Output](output.md), without the model input and output (the
  configuration is the campaign's `config.yaml`);
- `evaluation/` (the evaluator's inputs, logs and metrics) and `text2shacl_metrics/` (operational metrics, rebuilt
  from the cases);
- no ontology document: the six documents the cases read are not distributed (the campaign layout still names
  `ontologies/chemrof.ttl`, the historical ChemROF document, which is not included either). Their identity and
  SHA-256 are recorded in `manifest.json`, so a prepared ontology can be checked against them.

The campaigns were not run under identical conditions: they used different revisions of the framework and different
per-role output budgets (Full GPT-OSS-120B and Llama 3.3 70B: 3,000 tokens, 5,000 for some roles; Full GPT-OSS-20B:
16,000; Full Qwen3-Next-80B: 10,000; few-shot and ablations: 25,000), so differences between them should not be
attributed to a single factor. Each campaign's exact settings are in its `config.yaml`. Model outputs are not
deterministic, and a new run is not expected to reproduce them exactly. The comparison with the results originally
reported for NL2SHACL-Bench is not direct either: models, ontology snippets versus complete ontologies, few-shot
prompting and budgets differ.

The published SHACL documents, predictions and metrics are kept as they were produced; they are not regenerated.
Re-evaluating existing predictions calls no language model, unlike repeating the generation, which calls the
configured models and is not expected to give the same outputs.

`evaluation/results/` is a published record: new runs are written to `experiments/nl2shacl/<run-id>/` (ignored by
Git), and neither the tests nor a re-evaluation write into it. An explicit `--output-dir` is the user's choice and is
not guarded.

## Figures

`figures/` holds the two experimental figures, their input data and the script that draws them:

- `figures/results.csv`: one record per campaign and dataset, global results included (percentages on a 0–100
  scale; blank values are unavailable results).
- `figures/generated/validity_by_dataset.{pdf,png,svg}`: RDF-VR, Spec-VR and ASER-E2E of the four Full campaigns on
  each dataset.
- `figures/generated/ablation_heatmap_aser-e2e.{pdf,png,svg}`: ASER-E2E of the GPT-OSS-120B workflow variants on each
  dataset, rows ranked by the global ASER-E2E.

```bash
python -m pip install numpy==2.3.5 matplotlib==3.10.8   # the versions the published figures were drawn with
python figures/plot_figures.py                             # writes figures/generated/
```

Paths are relative to the script, so it can be run from any directory; `--help` lists the options for another CSV or
output directory. The outputs carry no creation date: the same CSV gives the same files. Do not edit the generated
graphics or round the CSV by hand.
