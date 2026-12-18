# Development

The test suites are self-contained scripts run by one runner (`tests/README.md` explains the layout). They are
offline: credentials are removed from their environment, dotenv loading is disabled, and a guard refuses every
non-loopback connection.

```bash
pip install -e ".[dev,api]"
python scripts/run_tests.py --all --workers 2                   # complete offline validation
python scripts/run_tests.py --all --skip-external --workers 2   # without the benchmark's external checkouts
python scripts/run_tests.py --category api                      # the HTTP service suites (needs the api extra)
python scripts/run_tests.py --suite test_cli_generate           # one suite
python scripts/run_tests.py --provider --config run.yaml        # opt-in real connectivity check; may incur charges
```

`--skip-external` is an explicitly incomplete validation that names what it skips: the evaluation suites need the
external checkouts from `python -m evaluation.nl2shacl.setup --install`.

## Repository layout

| Path | Contents |
|---|---|
| `src/text2shacl/understanding/`, `generation/`, `composition/` | the components of each phase |
| `src/text2shacl/workflows/` | the six workflows that order and configure them |
| `src/text2shacl/runtime/` | runs, batches, persistence, HITL, cooperative control, budgets, traces |
| `src/text2shacl/inference/`, `ontology/`, `shacl/`, `review/`, `config/` | providers; ontology store and retrieval; SHACL profiles; review policy; configuration schema and defaults |
| `src/text2shacl/service/`, `api/` | the optional HTTP service |
| `examples/` | runnable run configurations and their inputs; HTTP service settings templates (`examples/service/`) |
| `evaluation/` | NL2SHACL-Bench adapters, metrics and reports; the benchmark configuration, ontology manifest, demonstrations and dependency pins (`evaluation/nl2shacl/`) |
| `evaluation/results/` | the published campaigns and their summary |
| `figures/` | the experimental figures and the script that draws them; the architecture diagrams (`figures/architecture/`) |
| `external/ontologies/` | the six benchmark ontologies, built locally by `python -m evaluation.nl2shacl.prepare_ontologies` (not distributed; ignored by Git) |
| `logos/` | the project and institutional logos |
| `LICENSE` | the Apache License 2.0 of the source code |
| `scripts/` | the test runner and generic ontology preparation |
| `tests/` | the offline test suites |
| `docs/` | this documentation: its configuration (`mkdocs.yml`), pages (`content/`), build hook, theme override and requirements |

## Documentation

This documentation is built with MkDocs and the Material for MkDocs theme, with the exact versions of
`docs/requirements.txt`, preferably in an environment of its own. Its configuration is `docs/mkdocs.yml`; the pages
and their stylesheet are in `docs/content/`. From the root of the repository:

```bash
python -m venv .venv-docs && . .venv-docs/bin/activate
pip install -r docs/requirements.txt
mkdocs build --strict --config-file docs/mkdocs.yml   # the build Read the Docs runs (.readthedocs.yaml); writes site/
mkdocs serve --config-file docs/mkdocs.yml            # http://127.0.0.1:8000/, rebuilt on every change
```

The logos and the architecture diagrams are not copied into `docs/`. A MkDocs hook (`docs/hooks/assets.py`) adds the
files of `logos/` and `figures/architecture/` to the site at build time, under `assets/`, with their bytes unchanged,
and renders each architecture PDF to SVG for the pages with `pdftocairo` (Poppler, which must be installed; the Read
the Docs configuration installs it). Replacing a PDF in `figures/architecture/` is therefore enough to update the
documentation; a missing file or a failed conversion stops the build. The site's palette and the few adjustments to
the theme are in `docs/content/stylesheets/extra.css`; `docs/theme/` only overrides the header logo's text
alternative.
