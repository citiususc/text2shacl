<p align="center">
  <a href="https://github.com/citiususc/text2shacl">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="logos/text2shacl_logo_negative.png">
      <img src="logos/text2shacl_logo_positive.png" alt="Text2SHACL" width="420" style="max-width: 100%; height: auto;">
    </picture>
  </a>
</p>

<p align="center">
  <img alt="Version 2.0.0" src="https://img.shields.io/badge/version-2.0.0-informational">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-informational">
  <img alt="Status: research" src="https://img.shields.io/badge/status-research-informational">
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-informational"></a>
  <a href="https://pypi.org/project/text2shacl/"><img alt="PyPI" src="https://img.shields.io/pypi/v/text2shacl?label=PyPI"></a>
  <a href="https://text2shacl.readthedocs.io/"><img alt="Documentation" src="https://readthedocs.org/projects/text2shacl/badge/?version=latest"></a>
  <img alt="DOI: pending" src="https://img.shields.io/badge/DOI-pending-lightgrey">
</p>

## 🧩 Introduction

Text2SHACL is an ontology-guided framework that translates data requirements written in natural language into
[SHACL](https://www.w3.org/TR/shacl/) shapes. Given a requirement and a domain ontology (OWL/RDFS), it decomposes the
requirement into atomic constraints, grounds each one in the ontology's vocabulary, implements it as SHACL Core or
SHACL-SPARQL, checks it, and composes a single SHACL document with an explicit status and the decisions a person
should review.

Large language models interpret the requirement within fixed bounds: structured prompts, candidate terms retrieved
from the ontology instead of free-form IRIs, code checks on every reply, and rule-based compilation wherever the
meaning allows it. A `READY` result means that every applicable automatic check passed and nothing was left for
review; it does not certify that the shapes express what the author intended.

> **Review draft.** This README and the documentation describe the intended 2.0.0 release. Passages marked
> *(final release)* describe behaviour of that release that this copy does not implement yet. Commands without that
> mark work in this copy; the PyPI, GitHub and documentation addresses are those of the release.

## ⚙️ Key features

- **Three phases.** Understanding (decomposition, ontology linking, target selection, ontology context and a semantic
  intermediate representation), Generation (SHACL Core, compiled SHACL-SPARQL or, outside the representation, direct
  SPARQL synthesis, followed by validation, critique and correction) and Composition (assembly, document validation,
  uncertainty policy and presentation).
- **Explicit outcome.** Every run ends `READY`, `REVIEW_REQUIRED` or `FAILED`, with per-constraint results, reviews
  and assumptions; a document that needs review is kept, and a failed run never publishes an empty document as a
  result.
- **Human in the loop (optional).** In `hitl` mode a run can stop with a question and continue with the answer:
  today through an answer file and `text2shacl resume`; *(final release)* in an interactive terminal, the question is
  asked directly, with its options and typed input.
- **Six workflows.** `full`, `few_shot` and four ablations (`without_understanding`, `without_decomposer`,
  `without_semantic_ir`, `without_correction`) for controlled comparisons.
- **Three interfaces.** A command-line tool, a Python library and an HTTP service.
- **Traceable runs.** Three tracing levels (`OFF`, `SUMMARY`, `FULL`) control how much of each run is written out.
  *(final release)* The command line also reports the progress of each phase as the run advances.
- **Reproducible evaluation.** The NL2SHACL-Bench protocol, the pins and installer of its external tools, and nine
  complete campaigns are included in the repository. The six benchmark ontologies and their vector
  indexes are excluded from this review snapshot. *(final release)* Scripts will download the ontologies
  from their pinned sources and build the indexes locally.

## 🚀 Getting started

Text2SHACL requires Python 3.11 or newer. It will be installable from [PyPI](https://pypi.org/project/text2shacl/)
once version 2.0.0 is published there:

```bash
pip install text2shacl             # library and command-line tool
pip install "text2shacl[api]"      # with the optional HTTP service (text2shacl serve)
```

Until then, or to work on the code, install it from GitHub:

```bash
git clone --branch review-v2.0.0 https://github.com/citiususc/text2shacl.git
cd text2shacl
python -m venv .venv && . .venv/bin/activate
pip install .             # or: pip install -e .   (".[api]" adds the HTTP service)
```

Model credentials are read from the environment or from a local `.env` file (see `.env.example`), never from a
configuration file. Every configuration names its model explicitly. From a checkout:

```bash
cp .env.example .env      # then set DATABRICKS_BASE_URL and DATABRICKS_TOKEN
text2shacl generate --config examples/single/minimal.yaml
```

The run writes `runs/<run_id>/` with `result.json` (status, constraints, reviews and assumptions) and, when a usable
document exists, `shapes.ttl`. The documentation covers configuration, ontologies, tracing levels, batches,
human-in-the-loop runs, the Python library and the HTTP service.

## 📚 Documentation

The documentation will be published at [text2shacl.readthedocs.io](https://text2shacl.readthedocs.io/). Its sources
are in [`docs/`](docs/index.md) (MkDocs); to build it locally:

```bash
pip install -r docs/requirements.txt
mkdocs build --strict     # or: mkdocs serve
```

## 📊 Experimental results

Nine campaigns on NL2SHACL-Bench (234 requirements over six ontologies, complete ontologies, zero-shot unless noted)
are published in [`evaluation/results/`](evaluation/results/). The table reports global values; per-ontology values
are in [`evaluation/results/SUMMARY.csv`](evaluation/results/SUMMARY.csv).

| Workflow | Model | RDF-VR | Spec-VR | ASER | ASER-E2E | FAILED |
|---|---|---:|---:|---:|---:|---:|
| Full | GPT-OSS-120B | 95.7% (224/234) | 99.6% (223/224) | 77.7% (150/193) | 64.1% (150/234) | 10 |
| Full | GPT-OSS-20B | 83.8% (196/234) | 100.0% (196/196) | 70.2% (120/171) | 51.3% (120/234) | 38 |
| Full | Llama 3.3 70B | 84.2% (197/234) | 94.9% (187/197) | 68.9% (115/167) | 49.1% (115/234) | 37 |
| Full | Qwen3-Next-80B | 87.2% (204/234) | 98.0% (200/204) | 64.9% (113/174) | 48.3% (113/234) | 30 |
| Few-shot | GPT-OSS-120B | 95.3% (223/234) | 99.6% (222/223) | 81.2% (155/191) | 66.2% (155/234) | 11 |
| Without Understanding | GPT-OSS-120B | 37.2% (87/234) | 100.0% (87/87) | 82.1% (64/78) | 27.4% (64/234) | 147 |
| Without Decomposer | GPT-OSS-120B | 75.2% (176/234) | 100.0% (176/176) | 75.2% (121/161) | 51.7% (121/234) | 58 |
| Without Semantic IR | GPT-OSS-120B | 70.5% (165/234) | 99.4% (164/165) | 60.3% (88/146) | 37.6% (88/234) | 69 |
| Without Correction | GPT-OSS-120B | 79.1% (185/234) | 99.5% (184/185) | 79.3% (130/164) | 55.6% (130/234) | 49 |

- **RDF-VR**: valid RDF over all 234 requirements. **Spec-VR**: valid SHACL among the RDF-valid outputs.
- **ASER**: semantically equivalent shapes among the cases the evaluator could evaluate (a data graph was generated
  for the comparison). **ASER-E2E**: the same equivalent shapes over all 234 requirements, so failed and unevaluated
  cases count against it.
- **FAILED**: runs that produced no usable document.
- The campaigns were not run under identical conditions: they used different revisions of the framework and
  different per-role output budgets (Full GPT-OSS-120B and Llama 3.3 70B: 3,000 tokens, 5,000 for some roles; Full
  GPT-OSS-20B: 16,000; Full Qwen3-Next-80B: 10,000; few-shot and ablations: 25,000). Each campaign's exact settings
  are in its `config.yaml`.
- The few-shot campaign uses 32 demonstrations drawn from six benchmark records that are held out of every campaign.
- The published campaign files keep every generated SHACL document, status and metric; only their presentation was
  simplified for publication.

The evaluation protocol, the metrics and how to reproduce the campaigns and figures are described in the
documentation ([`docs/evaluation.md`](docs/evaluation.md)).

## 👥 Authors and contact

- **Adrián Martínez Balea** ([ORCID 0009-0005-2185-400X](https://orcid.org/0009-0005-2185-400X)) — maintainer,
  CiTIUS – Universidade de Santiago de Compostela, Spain. Contact: adrianmartinez.balea@usc.es
- **David Chaves Fraga** ([ORCID 0000-0003-3236-2789](https://orcid.org/0000-0003-3236-2789)) — CiTIUS –
  Universidade de Santiago de Compostela, Spain.

## 📄 Citation

If you use Text2SHACL in your research, please cite the software (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{text2shacl,
  author  = {Mart{\'i}nez Balea, Adri{\'a}n and Chaves Fraga, David},
  title   = {Text2SHACL},
  version = {2.0.0},
  url     = {https://github.com/citiususc/text2shacl}
}
```

The DOI of version 2.0.0 will be added when the release is archived. The method is described in the article
*Ontology-Guided Translation of Natural Language into SHACL Shapes*, by Adrián Martínez-Balea
([ORCID 0009-0005-2185-400X](https://orcid.org/0009-0005-2185-400X)), Xuemin Duan
([ORCID 0000-0002-3256-8341](https://orcid.org/0000-0002-3256-8341)), Anastasia Dimou
([ORCID 0000-0003-2138-7972](https://orcid.org/0000-0003-2138-7972)) and David Chaves-Fraga
([ORCID 0000-0003-3236-2789](https://orcid.org/0000-0003-3236-2789)); its full reference will be added here once it
is published.

## ⚖️ License

The Text2SHACL source code is released under the [Apache License 2.0](LICENSE). Third-party material in the
repository, such as ontology fragments, NL2SHACL-Dataset material and the published experiment outputs that
contain them, is not covered by that licence and keeps its own. See [NOTICE](NOTICE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

<p align="center">
  <picture>
      <source media="(prefers-color-scheme: dark)" srcset="logos/citius_logo_negative.png">
      <img src="logos/citius_logo_positive.png" alt="CiTIUS" height="44">
  </picture>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="logos/usc_logo.png" alt="Universidade de Santiago de Compostela" height="52">
</p>
