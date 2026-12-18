# Tests and installation

The suites are self-contained scripts, not pytest tests. Run them only through `python scripts/run_tests.py`. Each
suite must exit zero and print `N checks, all passed`.

## Layout

The directory a suite lives in says what it protects:

- `unit/{understanding,generation,composition,semantic_ir,ontology,inference,config,runtime,review,shacl,text}`:
  component contracts, regressions and semantics on controlled inputs.
- `integration/{workflows,api,persistence,batches}`: boundaries between components, orchestration, the HTTP service
  with fake models, storage, batches.
- `end_to_end`: whole-workflow corpora, determinism, the examples and the offline smoke configurations.
- `evaluation`: evaluator and reporting contracts, and the gold barrier.
- `architecture`: dependency rules, retired functionality, distribution and test infrastructure.
- `mutation/` subdirectories, next to the family they belong to: mutation suites. They run serially after the pool,
  each in a private copy of the sources.
- `support/`: fake models, harnesses, shared checks, executable corpora, mutators and resource resolvers. They are
  imported as packages (`tests.support…`, `tests.unit…`); no retired suite name is aliased.
- `fixtures/{ontologies,requirements,shacl,model_responses,configurations,smoke}`: reusable resources by kind.
  Responses and small inline data used by a single suite stay with it. Pinned reference data stays next to its
  family. Pins keep their bytes, including the historical paths they mention.

## Running

```bash
python scripts/run_tests.py --all --workers 2                 # complete offline validation, smoke preflight included
python scripts/run_tests.py --suite test_run_config           # one exact suite; repeat --suite for several
python scripts/run_tests.py --category integration            # unit, integration, end_to_end, evaluation,
                                                              # architecture, mutation; api = integration/api
python scripts/run_tests.py --smoke                           # the smoke configurations, no real model
```

- **Discovery**: `test_*.py` files are found recursively, each once. Helpers never carry that prefix.
- **Categories** come from the directory; a `mutation/` directory takes precedence over its parent. Repeating
  `--category` selects the union. The api extra's requirements are checked for every suite under `integration/api`.
- **Static checks**: `--all` also runs compileall (into temporary scratch) and pyflakes.
- **Other options**:
  - `--serial` uses one worker; exclusive suites always run serially.
  - `--skip-external` is an explicitly incomplete validation: every exclusion is reported, and without the option a
    missing requirement is a failure.
  - `--fail-fast` reports the unexecuted remainder.
- **Logs** go to `.tmp/test-logs/latest/`, which is ignored; `--logs-dir DIR` overrides it.
- **Isolation**: each suite gets temporary stores, caches and provider state. Mutation copies exclude `.env*`,
  credentials and private instructions. `external/tools` is shared and read-only.

## Offline guarantee

Offline subprocesses run with:
- provider credential variables removed and dotenv loading disabled;
- Hugging Face downloads disabled;
- a start-up guard, inherited by child processes, that denies outbound DNS, sockets and HTTP transports and allows
  loopback for local fake servers.

`test_run_tests_runner` checks the block with a synthetic `.env` in a temporary directory; it never opens a real one.
The shared simulators keep the providers' contracts: responses, tokens, errors, 429, truncation, in-flight calls and
retries.

## Installation and real connectivity

- Development installation: `pip install -e '.[dev,local,api]'`. The API suites need the `api` extra; the scientific
  evaluators keep their external requirements (`python -m evaluation.nl2shacl.setup --check`).
- `--provider --config run.yaml` is a separate diagnostic that may make real, charged calls. It is never part of
  `--all`.
