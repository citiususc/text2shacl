# Installation

Text2SHACL requires Python 3.11 or newer. Runtime dependencies are pinned in `pyproject.toml`.

## From PyPI

The package is named `text2shacl` and will be available from [PyPI](https://pypi.org/project/text2shacl/) once
version 2.0.0 is published there:

```bash
pip install text2shacl             # library and command-line tool (Databricks inference)
pip install "text2shacl[api]"      # with the optional HTTP service (text2shacl serve)
```

## From a checkout

Until the package is on PyPI, or to work on the code, install it from the GitHub repository:

```bash
git clone https://github.com/citiususc/text2shacl.git
cd text2shacl
python -m venv .venv
. .venv/bin/activate
pip install .                    # library and command-line tool (Databricks inference)
```

`pip install -e .` installs it in editable mode instead. Optional extras add what some uses need:

| Extra | Adds | Needed for |
|---|---|---|
| `api` | FastAPI, Uvicorn, python-multipart | the HTTP service (`text2shacl serve`) |
| `local` | torch, transformers, sentence-transformers, accelerate, ... | local Hugging Face inference and embeddings |
| `dev` | pyflakes | the offline test runner |

```bash
pip install ".[api]"             # or ".[api,dev]", ".[local]", ...
text2shacl --help
```

A wheel or source distribution built from the checkout installs the same way (`pip install text2shacl-2.0.0-py3-none-any.whl`).

## What the package contains

The installed package contains the library, the six workflows with their prompts and resources, the command-line
tool and the optional HTTP service. The examples, the benchmark configuration, the evaluation code and the published
results are in the repository, not in the package. Neither contains the benchmark ontologies and their vector
indexes in the final release <span class="t2s-planned">final release</span>: they are prepared locally (see
[Evaluation](evaluation.md#benchmark-ontologies)).

Two differences between an installed package and a checkout, both by design:

- `text2shacl generate` and `text2shacl resume` read `./.env` from the current directory, or else the `.env` two
  directories above the `text2shacl` package: the repository root in a checkout, a directory inside the Python
  environment when installed. See [Configuration](configuration.md#credentials-and-env-files).
- The HTTP service's preinstalled ontologies (`preinstalled.manifest`) need an explicit `preinstalled.base_dir`
  when the package is installed; in a checkout it defaults to the repository root.

## Evaluation environment

The NL2SHACL-Bench evaluation runs from a checkout and has its own pinned environment and external tools. Use a
conda environment for it (Linux x86-64):

```bash
conda create -n text2shacl python=3.11
conda activate text2shacl
pip install -e ".[dev,api]"
python -m evaluation.nl2shacl.setup --install
python -m evaluation.nl2shacl.setup --check     # BENCHMARK READY
```

A standard `venv` works for Text2SHACL itself, but not for this installation step: see
[Evaluation](evaluation.md#requirements-and-known-limitations).
