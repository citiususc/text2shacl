# HTTP API

`text2shacl serve` starts an optional single-process HTTP service. It needs the `api` extra. The administrator
configures it with a YAML file; `examples/service/local.example.yaml` and `examples/service/remote.example.yaml` are
annotated templates.

```bash
text2shacl serve --settings my-local.yaml --host 127.0.0.1 --port 8000
```

- **Workspaces.** Every user works in an anonymous workspace whose capability is a Bearer secret, returned once by
  `POST /workspaces`. A workspace holds private ontologies, runs and results; another workspace's resources answer
  404. In `local` mode with `local.allow_loopback_without_capability: true` (the local template's value), a
  loopback request without a capability uses a default local workspace.
- **Runs.**
  - `POST /translations` and `POST /batches` queue a run and answer 202 at once.
  - `GET /runs/{id}` reads its durable status.
  - `GET /runs/{id}/events` streams progress as server-sent events.
  - `/pause` stops a running run at its next safe point; `/resume` requeues a paused run; `/cancel` is
    immediate for a queued, paused or waiting run and acts at the next safe point of a running one.
  - `GET /runs/{id}/reviews` lists the questions of a `hitl` run, and `POST /runs/{id}/reviews/{interaction}/resolve`
    answers one.
  - Results are public projections of the persisted records: never prompts, raw model input or output, paths or
    credentials.
- **Endpoints.**

    | Endpoint | Purpose |
    |---|---|
    | `GET /health`, `GET /capabilities` | service status; the deployment mode, its fixed workflow, and the models, interaction and batch modes a request may choose |
    | `POST /workspaces`, `GET /workspaces/current`, `DELETE /workspaces/current` | create, read or delete the caller's workspace |
    | `GET /ontologies`, `POST /ontologies`, `GET /ontologies/{id}`, `DELETE /ontologies/{id}`, `POST /ontologies/{id}/prepare` | the workspace's ontologies (upload, inspect, delete, prepare) |
    | `POST /translations`, `POST /batches` | queue a single run or a batch |
    | `GET /runs`, `GET /runs/{id}`, `GET /runs/{id}/events` | list runs, read a run's status, stream its progress |
    | `POST /runs/{id}/pause`, `/resume`, `/cancel` | cooperative control |
    | `GET /runs/{id}/result`, `GET /runs/{id}/result/shacl` | the public result and the SHACL document |
    | `GET /runs/{id}/items`, `GET /runs/{id}/items/{item}`, `.../result`, `.../result/shacl` | a batch's items |
    | `GET /runs/{id}/reviews`, `POST /runs/{id}/reviews/{interaction}/resolve` | the questions of a `hitl` run, and their answers |

- **Deployments.**
  - `local` binds to loopback and serves one user.
  - `remote` requires explicit quotas, rate limits, a daily model budget, workspace expiry and trusted proxies. Put
    HTTPS at a reverse proxy.
- **Persistence.** The service keeps its database, workspaces, inputs, runs and their private state under its own
  data directory, `data_root` (`./.text2shacl-service/` when `text2shacl serve` runs without `--settings`). `persistence_level` sets how much of
  each run is recorded: `minimal`, `standard` or `full`, the tracing levels `OFF`, `SUMMARY` and `FULL`
  ([Output and tracing](output.md)); with `minimal`, the event stream reports the run's lifecycle only. The service
  never captures model input or output.
- **Preinstalled ontologies.** Optional and never assumed: the administrator lists a pinned manifest (for example
  `evaluation/nl2shacl/ontologies/manifest.json`), the directory its paths are relative to and the prepared stores
  under `preinstalled`; the service verifies every file's hash before offering it. Users can always upload their
  own ontologies to their workspace.
- **Templates.** `remote.example.yaml` holds illustrative values only; the administrator sets the providers,
  quotas, budget, expiry, origins and proxies for the actual deployment.
- **Documentation.** The service documents itself: with `expose_docs: true` the OpenAPI document is at
  `/openapi.json`, with interactive pages at `/docs`.
