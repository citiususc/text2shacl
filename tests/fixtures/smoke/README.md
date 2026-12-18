# Real-model smoke scenarios (prepared, not run)

The twelve smoke scenarios exercise the current workflow. Offline, these files are
checked by `tests/end_to_end/test_smoke_configs.py` (they load, validate and are self-consistent with fake models); running them
for real needs provider credentials in the environment and an explicit manual `text2shacl generate --config FILE`.

`python scripts/run_tests.py --smoke` runs the existing offline preflight and
deterministic compiler/profile behaviour checks for all twelve YAML files under
the outbound-network guard. It does not execute these prepared real-model
scenarios. Connectivity alone is available via `--provider --config FILE`,
separate from all offline selections and potentially chargeable.

> **Validation:** the semantic oracle no longer runs in `validate`. Checkpoints below that expect
> "oracle cases" or `IR_SEMANTICALLY_VERIFIED` are historical: a compiled artifact is now `COMPILED_FROM_IR`
> (five validator layers, `exact_regeneration` PASS) and the behaviours those cases describe are covered offline
> by the compiler differential tests; Direct artifacts still need the critic (`STRUCTURALLY_VERIFIED` + APPROVED).

These are diagnostic runs of the backend with a real model. They check
**behaviour** (routes, decided meanings, recovery, provenance), not quality: no
gold shapes, no benchmark, no scores. Each config is in `tests/fixtures/smoke/`. All
use Databricks `gpt-oss-120b`, `tracing: FULL` with `capture_model_io: true`,
and a small synthetic ontology (`tests/fixtures/smoke/inputs/library.ttl`, namespace
`ex: <http://example.org/smoke/library#>`). Every config passes the model-free
preflight (`tests/end_to_end/test_smoke_configs.py`), each batch item's included.

```bash
text2shacl generate --config tests/fixtures/smoke/simple-core.yaml   # needs DATABRICKS_BASE_URL / DATABRICKS_TOKEN
```

## What to read in every run

- `result.json`: `valid`, `details.integration_report.entries[*]`
  (`generation_mode`, `assurance`, `corrected`, `lineage`, `reason_code`), and
  `details.recovery.attempts`.
- `trace/events.jsonl`: one record per step, in order. FULL steps carry
  `input`, `output` and `decision`. The `ground` step's output holds the
  decided meaning (`semantic_constraint`). The `plan` step's output holds the
  route (`implementation`, `selection`, `target`). `model_io.jsonl` holds every
  prompt and reply.
- Invariants for every run:
  - `valid: true` implies `status: READY` and every AtomicConstraint is
    `INCLUDED`.
  - `status: FAILED` implies `shapes.ttl` is empty; `REVIEW_REQUIRED` keeps
    the best structurally usable document, its comments naming each
    constraint's status (comments only: the parsed graph is the SHACL).
  - No IRI in `shapes.ttl` outside the ontology, the shape namespace and the
    W3C vocabularies.
  - Every recovery attempt's index is no higher than `max_retries`.

---

## simple-core: simple Core

- **Purpose:** the deterministic happy path. Decomposer, Ontology Linker,
  Target Selector, Grounder, Core planner and generator, validation.
- **NL:** "Every book must have exactly one ISBN."
- **Ontology:** `ex:Book`, `ex:isbn` (DatatypeProperty, domain Book).
- **Config:** defaults.
- **Expected route:** one AtomicConstraint, target `ex:Book` (EXPLICIT_MENTION),
  `CARDINALITY` min = max = 1 on `ex:isbn`, `COMPILED_CORE`,
  `COMPILED_FROM_IR` (formerly `IR_SEMANTICALLY_VERIFIED`). Model calls: decomposer, mention extractor, one
  linker decision per mention, target selector, grounder only.
- **Trace checkpoints:**
  - The `link_ontology` links (`C1.M*` → `ex:Book`, `ex:isbn`) and the
    `select_ontology_target` selection (`ex:Book`, `model_selection`).
  - The `ground` output.
  - The `plan` step's `CORE`.
  - The `validate` checks (all PASS).
  - The `validate_profiles` PASS.
- **Failure conditions:**
  - Any SPARQL route.
  - Any min/max other than 1/1.
  - A target other than `ex:Book`.
  - Any recovery attempt.

## path-vs-literal: path versus literal

- **Purpose:** the mapping of a comparison with a literal, and its Core form.
- **NL:** "The number of pages of every book must be greater than 10."
- **Ontology:** `ex:pages` (xsd:integer).
- **Expected route:** `COMPARISON` with operator `>` and the literal `10`
  (INTEGER) on path `ex:pages`; Core (`sh:minExclusive 10`); `COMPILED_CORE`.
- **Trace checkpoints:** the operator and the literal's datatype in the decided
  meaning; the Core plan's component; the oracle's cases in `validate` (a
  value of 10 must violate).
- **Failure conditions:**
  - Operator `>=`.
  - A string literal.
  - A different path.
  - An invalid run.

## path-vs-path-ordered: path versus path, ordered

- **Purpose:** the property-comparison IR and its Core mapping.
- **NL:** "The first printing date of every book must be earlier than or equal
  to its publication date."
- **Ontology:** `ex:firstPrintingDate`, `ex:publicationDate` (xsd:date).
- **Expected route:** `COMPARISON` `<=` with `path = [firstPrintingDate]` and
  `right_path = [publicationDate]` (direction matters). Core
  `sh:lessThanOrEquals` or compiled SPARQL, whichever the planner selects for
  the IR.
- **Trace checkpoints:**
  - Which path is on the left.
  - The planner's `planning_reasons`.
  - The oracle cases (equal dates conform, a later first printing violates).
- **Failure conditions:**
  - A reversed direction.
  - `<` instead of `<=`.
  - Approval with `STRUCTURALLY_VERIFIED` only.

## path-equals-path: path = path (pairwise, vacuous; never `sh:equals`)

- **Purpose:** to verify that "A must equal B" between two paths is
  implemented with Text2SHACL's decided semantics:
  `∀a ∈ A, ∀b ∈ B: sameTerm(a, b)`. When A or B is empty, it holds.
- **NL:** "The title of every book must be equal to its catalogue title."
- **Ontology:** `ex:title`, `ex:catalogueTitle` (xsd:string).
- **Expected:**
  - The Grounder decides `COMPARISON` with `operator: "="`, `path`
    `ex:title` and `right_path` `ex:catalogueTitle`.
  - The plan is not Core, because Core cannot say it exactly. The
    `selection` is `REQUIRES_SPARQL` (the compiled SPARQL route), and the
    reason code `sparql_scalar_path_equality` names why.
  - `shapes.ttl` holds a SHACL-SPARQL constraint whose query reports a focus
    node with a pair of different terms (`FILTER(!sameTerm(...))`). There is
    **no `sh:equals`** anywhere.
  - The artifact is `COMPILED_FROM_IR` (the semantic oracle no longer
    runs per artifact). The behaviour below is checked offline by the compiler
    differential tests, not in the run:
    - "left only" and "right only", which must conform (vacuous);
    - "one shared node", which must conform;
    - "the same two nodes on both sides", which must violate (this case is
      what separates pairwise equality from `sh:equals`).
- **Trace checkpoints:**
  - The `ground` step: the decided meaning (kind, operator, both paths).
  - The `plan` step: the selection and reason codes.
  - The `validate` step: five layers, `exact_regeneration` PASS, assurance
    `COMPILED_FROM_IR` (no semantic cases are run per artifact; a
    compiled artifact is never corrected).
- **If the Grounder decides something else** (for example a
  `COMPLEX_CONDITION`), the smoke has not reached the path = path semantics.
  Report the decided meaning; it is not a pass.
- **Failure conditions:**
  - `sh:equals` in any artifact or in `shapes.ttl`.
  - A query that treats the two values as sets.
  - A book with a title and no catalogue title, or with neither, reported as
    a violation.
  - `valid: true` with an artifact that failed any oracle case.
  - A corrected query that changes the meaning to set equality (the frozen
    oracle cases forbid it).

## supplementary-literal: supplementary value → literal

- **Purpose:** the conservative lexical fallback.
- **NL:** "Every book must have the registered status."
- **Supplementary value:** `on-shelf`, AMBIGUOUS.
- **Ontology:** `ex:status` with no range, and no individual named "on-shelf".
- **Expected:**
  - `REQUIRED_VALUE` (or the equivalent value constraint) on `ex:status`
    with the literal `"on-shelf"`.
  - The supplementary value is interpreted as LITERAL by the lexical fallback;
    there is no IRI evidence.
- **Trace checkpoints:** the grounder's supplementary-value selection, and the
  decided meaning's value (a literal, `datatype` STRING or none).
- **Failure conditions:** an IRI value; an invented `ex:on-shelf`.

## supplementary-iri: supplementary value → IRI

- **Purpose:** IRI resolution from authorized evidence.
- **NL:** "The genre of every book must be the given genre."
- **Supplementary value:**
  `http://example.org/smoke/library#fiction`, AMBIGUOUS. It is an exact
  ontology URI (`ex:fiction` is a declared `ex:Genre`).
- **Expected:** a value constraint on `ex:genre` with the IRI `ex:fiction`
  (`sh:hasValue` or `sh:in`), never a string literal.
- **Trace checkpoints:** the evidence the grounder cites for the IRI
  interpretation, and the value's term kind in the decided meaning.
- **Failure conditions:** a literal `"http://..."`; another genre.

## complex-condition-direct: complex condition / direct synthesis

- **Purpose:** `DIRECT_SYNTHESIS_REQUIRED` / `COMPLEX_CONDITION` end to end.
- **NL:** "At least one author of every book must be older than 18; younger
  authors are also allowed."
- **Ontology:** `ex:author`, `ex:age` (xsd:integer).
- **Expected route:**
  1. The Decomposer keeps the sentence as ONE constraint. "younger authors
     are also allowed" only qualifies the quantification. A split is refused
     before acceptance (`qualifier_split`) and asked again.
  2. The Grounder decides an existential over qualified values. This is
     either a specific IR, or a `COMPLEX_CONDITION` whose `condition_text`
     states the existential with a **strict** `> 18`. A meaning with
     `>= 18` is refused before acceptance (`comparator_mismatch`) and asked
     again.
     - Its terms are `ex:author` and `ex:age`, both in
       `mentioned_properties`. `ex:Person` (only the range of `ex:author`)
       is never a condition.
     - If the initial context has no age property, the grounder first asks
       RETRIEVE_MORE_CONTEXT (around the range of `ex:author`), then decides.
     - A DIRECT reply comparing the age while listing only `ex:author` is
       refused before acceptance (`ungrounded_condition_term`), and so is
       "who is a Person" written in its text (`unstated_class_condition`);
       both come back in one repair request.
  3. Direct synthesis receives the decided meaning in its payload. Its reply
     is checked in one pass: every structural problem comes back in one
     repair request.
  4. The validator checks the decided terms (`STRUCTURALLY_VERIFIED`: a
     COMPLEX_CONDITION has no oracle).
  5. The critic runs both phases.
     - **Cases:** they include a `BOUNDARY` case at exactly 18 (one author
       aged 18: SHOULD_VIOLATE), which tells `> 18` from `>= 18`. Without it
       the cases are refused (`missing_boundary_case`).
     - **Review:** a review against the decided meaning. A MATCH needs no
       quote; a MISMATCH says what differs.
     - If a SEMANTIC_MISMATCH comes only from a mislabelled interpretation
       while every case passes, the Corrector repairs the interpretation with
       the query unchanged. Never a dummy change.
  6. A correction may follow; it is to be observed, not required.
- **Trace checkpoints:**
  - `decompose`: one constraint.
  - The `ground` step's attempts: if more than one, the repair message names
    the comparator, or the ungrounded term / class test.
  - The `ground` steps: typically RETRIEVE_MORE_CONTEXT, then
    DIRECT_SYNTHESIS_REQUIRED with `mentioned_properties` [author, age] and
    no `mentioned_entities` condition on Person.
  - The `decided_meaning` in the direct synthesizer's payload (identical to
    the grounder's; `> 18`).
  - The critic's cases: a `BOUNDARY` case at 18 and its result. Its 12 axis
    reviews (each with its recorded `evidence`): QUANTIFICATION must be
    EXISTS; VACUITY.
  - `model_io.jsonl`: `response_metadata.finish_reason` and `usage_metadata`
    for every call. A cut-off reply shows `finish_reason: length`.
  - Any `correct` step: `interpretation_only` in its trace, and whether the
    query changed.
  - The frozen cases and their results.
  - If corrected: `correction_kind`, the lineage, and the re-evaluation step
    (`FROZEN_REEVALUATION` or `SEMANTIC_REREVIEW`).
- **Failure conditions:**
  - An accepted COMPLEX_CONDITION whose text compares the age while
    `ex:age` is not among its mentioned properties.
  - A required `?author a ex:Person` in the decided meaning or the query.
  - `>= 18` anywhere in the accepted meaning or the approved query.
  - A universal ("every author older than 18").
  - Minors forbidden.
  - A second constraint for "younger authors are also allowed".
  - The decided meaning changed after grounding.
  - A recovery index above 5.

## recovery-corrector: recovery / Corrector

- **Purpose:** observe recovery accounting with a real model:
  `max_retries: 3`; routing is always Core first (C03 retired
  `implementation_preference`; Core semantics stay Core).
- **NL:** "Every book may have at most two authors who are younger than 18."
- **Expected:**
  - A qualified count with a value condition. A direct synthesis is likely.
    - The decided meaning counts authors whose age is `< 18` (strict).
    - It adds no class condition (no "author typed Person": the range of
      `ex:author` is evidence, not a condition, and data is validated
      without inference).
  - The query must satisfy:
    - it counts with `COUNT(DISTINCT ...)` — a plain `COUNT` is refused
      before acceptance (`count_without_distinct`);
    - it never tests `$this` against `ex:Book` (`target_type_test`).
  - The decided meaning is on `ex:author` and `ex:age` only. Any non-focus
    class the requirement does not express, named in the condition text in
    any wording ("Person", "Persons", "ex:Person individuals", "author
    Persons whose ...", "an ex:Person whose ...") is refused before
    acceptance (`unstated_class_condition`): `ex:Person` is only the range of
    `ex:author`. A repeated focus in `mentioned_entities` is dropped, never
    asked for evidence. The one repair lists what to remove first (Person),
    then the evidence a legitimate term lacks (age: C1.F21) — never "cite
    Person" or "cite Book". The direct query then has
    no `rdf:type ex:Person`, and the validator passes it directly (no
    correction needed).
  - The critic's cases never type a node `ex:Person`: a type test the
    decided meaning does not make is an invalid case, repaired by the model.
    `critic_cases` has its own default output budget (5000 tokens).
  - The critic's cases meet both boundary obligations of the decided
    meaning: the age value (a `BOUNDARY` case with an author aged exactly
    18) and the count (a `BOUNDARY` case with exactly two young authors).
    If the first reply meets only one, its valid cases are kept and the one
    retry adds only the missing case (`coverage_repair` in the critic's
    `case_phase` trace); the retry can never drop the first boundary. They
    also include a case where one
    young author has two qualifying ages: it must conform, and it would
    reveal a COUNT without DISTINCT.
  - The Corrector runs only on a valid semantic critique
    (IMPLEMENTATION_DEFECT or SEMANTIC_MISMATCH), never on
    `CRITIC_OUTPUT_INVALID`.
  - Recovery may not be needed. In that case, report that no attempt
    occurred: this smoke observes recovery, it cannot force it.
- **Trace checkpoints:**
  - `details.recovery.attempts`: indices 1..n ≤ 3; mechanism;
    `originating_check`.
  - Every `correct` step's `recovery` field.
  - The Corrector payloads' `decided_meaning` (identical across attempts).
  - A full revalidation (`revalidate_corrected`) after each correction.
  - No correction of a `COMPILED_*` artifact.
  - The direct synthesizer's and critic's `preflight_codes`. A rejection
    lists every problem of its reply at once.
  - The critic's `case_phase.coverage_repair`, if present: the kept case ids
    and the added ones (one `missing_boundary_case` in `preflight_codes`).
  - `result.json`: `status` READY (or REVIEW_REQUIRED with the reasons, and
    the usable query kept in `shapes.ttl`); every contribution's status.
- **Failure conditions:**
  - More than 3 attempts.
  - A Corrector payload without `decided_meaning`, or with a different one.
  - A correction of a compiled artifact.
  - An emitted document with `valid: false`.
  - An approved query with a plain `COUNT`.
  - An approved query with a required `?x rdf:type ex:Person` the decided
    meaning does not state.
  - A correction triggered only by `decided_terms_covered` for a class the
    condition does not state (no longer required). A decided meaning that
    states a Person condition the requirement does not state is refused
    before acceptance (`unstated_class_condition`).

## non-class-target: non-class target (NODE)

- **Purpose:** an explicit `node` target, locked by configuration.
- **NL:** "This book must have at least one author whose age is known."
- **Config:** `target: {iri: ex:b1, type: node}` (`ex:b1` is a declared
  `ex:Book` individual).
- **Expected:**
  - The preflight accepts `ex:b1`.
  - The target selection is the configured target (`method: configuration`),
    without a selector model call.
  - The context holds `ex:b1`'s `TYPE` fact and the properties of `ex:Book`.
  - The focus is `ex:b1` with `origin: CONFIGURED` and `target_kind: NODE`.
  - The root uses `sh:targetNode ex:b1`.
  - The oracle and critic cases use `ex:b1` itself as the focus node.
- **Trace checkpoints:**
  - The `select_ontology_target` decision (`configuration`).
  - The `initial_context` facts.
  - The grounder's target note ("kind NODE").
  - The `validate` oracle cases (one pySHACL run per case).
  - The critic payload's `case_contract.focus`, if the direct route is taken.
- **Failure conditions:**
  - `sh:targetClass` anywhere.
  - A focus other than `ex:b1`.
  - The extraction's own target answer overriding the configured one.

## shacl-profile-recovery: custom SHACL-for-SHACL driving recovery

- **Purpose:** profile-driven recovery with the same budget. The profile is
  loaded, runs on an artifact, fails, causes a recovery, runs again and
  passes.
- **NL:** the complex-condition-direct constraint (a model-written query is likely).
- **Config:** `inputs/profile-select-layout.ttl` (WHERE on its own line: a
  layout rule) and `max_retries: 3`.
- **Why the profile is reached:**
  - A profile runs on an artifact only once that artifact is otherwise
    approved. For this direct synthesis, that means after a valid critique
    APPROVED it.
  - The first real run never got there: the decomposition split off a C2
    (now refused), and the direct synthesizer spent its one repair on one
    problem at a time (now every problem is returned at once).
  - With those fixed, the route is: one constraint, a strict meaning, a
    direct query, the critic (BOUNDARY case at 18), APPROVED, then
    `validate_profiles`.
- **Second real run:** the decomposition was right (one constraint). The
  validator then forced `ex:Person` into the query (`decided_terms_covered`;
  now only required when the condition states it). The critic's case reply
  was cut off at the output limit (now a compact contract), so the profile was
  still not reached.
- **Third real run:** the grounder retrieved `ex:age`, then listed
  `ex:Person` as a condition ("an ex:Person whose ex:age ...") without
  evidence. Its one repair asked only for that evidence; the class condition
  came out after it, and grounding failed. Now the repair asks first to
  remove the class (`unstated_class_condition`), never to cite it, so the
  route reaches the critic and the profile.
- **Why it is likely to fail first:** the contract shows the query form on
  one line (`SELECT DISTINCT $this WHERE { ... }`), which model-written
  queries usually copy. The profile wants WHERE on its own line.
- **Expected:**
  - If the implementer writes a single-line query, the artifact is otherwise
    approved but `validate_profiles` reports FAIL.
  - A recovery attempt follows with `originating_check: SHACL_PROFILE`, the
    profile id `custom[0]:profile-select-layout.ttl` and the focus
    `<...-sparql>`.
  - The Corrector receives `shacl_profile_findings` with the fragment and the
    same decided meaning.
  - Full revalidation, the frozen critique re-decided, the profile again,
    then PASS.
  - If the first query already complies, report "no profile recovery
    observed". The run is then not a PASS of this smoke: it did not
    demonstrate the recovery.
- **Trace checkpoints (a PASS needs all of them; `valid: true` alone is not
  enough):**
  - `result.json.validation_profiles` lists
    `custom[0]:profile-select-layout.ttl` (loaded).
  - The first `validate_profiles` on C1 is FAIL, with that profile id
    (executed on the artifact, failed).
  - A `correct` step with `recovery.originating_check: SHACL_PROFILE` and
    `recovery.profile` (caused recovery).
  - `revalidate_corrected` and `reevaluate_corrected_critiques` after it.
  - A second `validate_profiles` PASS (re-run, conforming).
  - `details.recovery.attempts` ≤ 3.
  - The Corrector payload's `correction_kind` is `SHACL_PROFILE` on the
    direct/COMPLEX_CONDITION route (FROM_IR for a specific IR).
- **Failure conditions:**
  - A change of meaning in the corrected query (the critic's frozen cases must
    still pass).
  - More than 3 attempts.
  - `valid: true` with a profile still failing.
  - A partial document.

## batch-independent: independent batch

- **Purpose:** three top-level constraints as independent generations in one
  `text2shacl generate`.
- **Config:** `batch-independent.yaml`: `input.batch: true`, `batch_mode: independent`,
  `constraints_file: inputs/batch-independent.jsonl`, the shared ontology `library.ttl`.
- **Items:** `i01` "Every book must have exactly one ISBN."; `i02` "Every person must have at most one age.";
  `i03` "Every vehicle must have at least one manufacturer.", with its own ontology (`vehicles.ttl`).
- **Expected:**
  - `runs/smoke-batch-independent/` holds `summary.json`, `result.json`, `batch_request.json`, `manifest.json` and
    `items/<safe-id>/` per item; no root `shapes.ttl`.
  - Each item directory has its own records (`request.json`, `result.json`, `shapes.ttl` when it has a document,
    `understanding.json`/`generation.json`/`composition.json`, `trace/`), run id `smoke-batch-independent.<safe-id>`.
  - `i03` uses only `vehicles.ttl` vocabulary. Exit 0 if all three are READY, otherwise 1, the other items unaffected.
- **Failure conditions:** one item's ontology, constraints or recovery attempts appearing in another item's records; a
  library IRI in `i03`'s shapes.

## batch-combined: combined batch

- **Purpose:** three constraints generated separately and integrated into one document.
- **Config:** `batch-combined.yaml`: `batch_mode: combined`, `constraints_file: inputs/batch-combined.jsonl`, one
  shared ontology; the items carry none.
- **Items:** `c01` ISBN (Book); `c02` "Every book must have at least one author." (Book); `c03` age (Person).
- **Expected:**
  - Every item has its own directory and records; each item leaves the composition to the batch (`DEFERRED`).
  - The root `trace/events.jsonl` records `integration` (`CLASS ex:Book` with the `c01` and `c02` roots; `CLASS
    ex:Person` with `c03`), one `validation` (COMBINED) and `end`.
  - The root `shapes.ttl` is the one combined document; `result.json.combined_result.status: COMPLETE`, exit 0.
- **Failure conditions:** a composition inside an item; a root `shapes.ttl` while an item is invalid; a result that
  depends on the JSONL order (reordering the lines must give an isomorphic document).
