# Offline SHACL tuple metrics

A structural evaluator, independent of Gold Constraint Matching (`evaluation/metrics/structural/atoms/`), which it
neither imports nor modifies. For each document it computes precision, recall and F1 over three sets. It runs no
model, SPARQL query, SHACL validation or RDFS/OWL reasoning, and makes no network access. It depends only on rdflib
and the standard library, and never modifies its inputs.

## Running it

From the repository root:

```sh
python -m evaluation.metrics.structural.tuples.run --campaign <run or campaign directory> --out <output directory>
python -m evaluation.metrics.structural.tuples.run --campaign <dir> --ids-file <ids> --out <dir> --dataset-root <dataset>
python scripts/run_tests.py --suite test_tuple_metrics
```

- **`--campaign`** accepts one run (a directory with `cases/` or `evaluation/processed-output/`) or a campaign that
  holds runs under `runs/*`.
- **`--ids-file`** accepts:
  - a JSON list;
  - a plan with `chunks[].ids` (only chunks of `kind` `nl2shacl`, or without `kind`);
  - IDs separated by whitespace.

  IDs are deduplicated and sorted. Selected IDs without artifacts stay in the cohort. Without `--ids-file`, the union
  of the `cases/*` directories and the processed records is used. An ID that is duplicated in the records, or across
  runs, is an error: no repetition is chosen arbitrarily.
- **`--out`** is refused when it is inside any input run (symbolic links resolved), is a run itself, or is the
  campaign root. The four reports can be rewritten in an existing output directory. The CLI writes only under
  `--out`.

## Inputs and traceability

**Gold.** The evaluator reads `reference_shacl` from the record in `evaluation/processed-output/*_processed.jsonl`
when that field exists, even when it is an empty string. When it is missing or null, the evaluator checks that the ID
occurs exactly once in `<subset>-descriptions.jsonl` and reads `<subset>-dataset/shacl/<id>.ttl`.

- The check uses the same reader, `_read_jsonl`, as `evaluation/nl2shacl/dataset.py`.
- `load_dataset` and its Git checks are not called, and this evaluator runs no Git command.
- `--dataset-root` changes the local dataset root.
- The frozen dataset commit is not verified.

**Prediction.** `cases/<id>/prediction.json` (`output_shacl`) takes precedence over `output_shacl` in the processed
record.

- A corrupt delivery JSON counts as `unparseable_prediction`; a possibly stale copy is never recovered.
- No `shape.ttl` or intermediate artifact is used.
- The SHA-256 of the gold and prediction texts, their paths, and a flag for a mismatch with the processed record are
  kept.
- Text2SHACL's header comments are ordinary Turtle.

**Status.** `result.json` `status` is the Text2SHACL status.

- `FAILED` forces an empty effective prediction, even when there is text.
- A missing status is kept as null and treated as not `FAILED`.
- A corrupt `result.json` is diagnosed and excluded from successful-only, but the prediction is still measured in
  the full cohort.

## The three sets

1. **Target Classes.** The IRIs of every `sh:targetClass` in the document, plus the implicit targets: subjects typed
   both `sh:NodeShape` and `rdfs:Class` or `owl:Class`, whose target is the shape's own IRI.
   - Explicit targets, implicit targets, `sh:targetNode`, `sh:targetSubjectsOf` and `sh:targetObjectsOf` are recorded
     separately. Only class targets enter the nine metrics.
   - Targets that are not IRIs do not enter the class metric.
   - Anonymous `sh:targetNode` values are recorded as `blank-node`, without comparing their internal labels.
2. **Property Paths.** Pairs `(targetClass, propertyPath)`. The evaluator walks:
   - the shapes with explicit or implicit targets and their `sh:property`;
   - every level of `sh:and` lists, including a PropertyShape with `sh:path` placed directly in the list without an
     intermediate `sh:property`;
   - `sh:node` references to **named shapes with no target of their own**.

   Each target produces its own pair. A shape with `sh:targetClass` does not need an explicit
   `rdf:type sh:NodeShape` triple. A nested property's path is its parent's path concatenated with its own. Cyclic
   references are cut per branch and diagnosed; no infinite path is inferred.
3. **Value Constraints.** Tuples `(targetClass, propertyPath, constraintType, canonicalValue)`, where the type is the
   parameter's local name.
   - The parameters covered are `datatype`, `class`, `nodeKind`, `minCount`, `maxCount`, `minLength`, `maxLength`,
     `pattern`, `in`, `hasValue`, `minInclusive`, `maxInclusive`, `minExclusive`, `maxExclusive`, `languageIn`,
     `uniqueLang`, `equals`, `disjoint`, `lessThan`, `lessThanOrEquals`, `node`, `closed` and `ignoredProperties`.
   - A node shape's parameters use the path `""`, and a conjunction inherits the path context.
   - `closed` produces a tuple only when true; `closed false` is equivalent to its absence.
   - `ignoredProperties` produces a separate tuple per list, even without `closed true`.

**What is not walked.** The branches of `sh:or`, `sh:xone`, `sh:not` and `sh:qualifiedValueShape` are not walked as
simple constraints or paths. A shape with a target of its own is still measured, even when another shape references
it from such a branch.

- `unsupported_components` counts occurrences of those predicates in the **whole** document, not only in reachable
  branches. It also counts the qualified parameters, SPARQL and JavaScript constraints, and unknown SHACL predicates.
  It does not measure how many requirements are unmet.
- `sh:and` is flattened because it is conjunctive; this does not imply that alternative branches could be.
- Annotations do not affect the tuples.
- `sh:deactivated` is recorded but not applied: the declared structure is measured.

## Canonicalization and limits

**IRIs and paths.**

- rdflib expands prefixes to full IRIs.
- Relative references use the fixed base `urn:tuple-metrics:document:`, never the file's path.
- A simple path IRI is its full IRI, without delimiters.
- Complex paths are written `<iri>`, `^<iri>`, `(<a>/<b>)`, `(<a>|<b>)`, `<a>*`, `<a>+` and `<a>?`, composed
  recursively.
- Sequence order matters; alternatives are sorted and deduplicated.
- Algebraic identities are not simplified: double inverses, associative sequences, `p|p` against `p`.

**Values.**

- Numbers:
  - Integers and decimals go through `Decimal`, without rounding to a context, so `1`, `"01"^^xsd:integer` and `1.0`
    all match as `"1"`.
  - Floats and doubles are normalized from the lexical form rdflib returns; precision that rdflib has already lost is
    not recovered.
  - Negative zero is 0.
- Booleans are `true` or `false`.
- Strings use their lexical form. Language-tagged literals use the lexical form followed by `@` and the lower-case
  language tag.
- IRIs use the full string.

Datatypes of non-numeric literals are dropped: this compares lexical values, not RDF term identity. A string `"1"`
can therefore match the number 1, and a string can match an IRI with the same text. Dates and custom datatypes have
no value comparison.

**Lists and patterns.**

- `in`, `languageIn` and `ignoredProperties` are JSON strings of sorted, deduplicated lists of canonical terms.
- `pattern` is the JSON `[pattern, [flags]]`, with the list of flag strings sorted and deduplicated. Regex variants
  are not equated, and neither is the order of characters within a flag string.
- Property-pair parameters use the full IRI as their value.

**`sh:node`.**

- A named `sh:node` uses exactly `named-shape`, without comparing the shape's IRI. It is also expanded conjunctively
  when the shape has no target of its own.
- An anonymous `sh:node` uses `anonymous-shape:<isomorphic hash>`, a hash of its outgoing blank-node closure computed
  with rdflib. It is not expanded. The hash keeps the RDF terms and does not apply the numeric normalization of the
  tuples; the URI references inside it keep their names. It does not prove semantic equivalence.

**Malformed lists and paths in otherwise parseable Turtle.** They do not exclude the case. Only the unreadable
parameter or branch is skipped, and it is recorded in `malformed_components`.

- No empty list is invented and no import is resolved.
- A missing or unreadable path prevents measuring that property branch.
- A blank node where a scalar term was expected is diagnosed and skipped (`sh:pattern` is the exception: its value
  is taken as text).

There is no subclass inference, shape equivalence, coherence validation, ontology import, or translation of SPARQL
into Core constraints.

## Counts, statuses and aggregation

For each case and category the evaluator computes `TP=|gold∩pred|`, `FP=|pred−gold|` and `FN=|gold−pred|`. It keeps
`gold_count`, `pred_count`, `missing` (FN) and `extra` (FP). Then `P=TP/(TP+FP)`, `R=TP/(TP+FN)` and
`F1=2TP/(2TP+FP+FN)`.

| Situation | P | R | F1 | Policy |
|---|---:|---:|---:|---|
| Both sets empty | 1 | 1 | 1 | `vacuous=true` |
| Prediction empty, gold not empty | null | 0 | 0 | null counts as 0 in the strict macro average |
| Gold empty, prediction not empty | 0 | 1 | 0 | a vacuous recall is 1 |
| No eligible case | null | null | null | no artificial 1 is published |

**Empty and failed predictions.** The following use an empty effective prediction in **all three categories** of
the full cohort:

- a missing or blank delivery (`missing_prediction`);
- an unparseable delivery (`unparseable_prediction`);
- a `failed_case`;
- valid Turtle with zero triples (`empty_prediction`).

**Unevaluable gold.** Gold that cannot be parsed or is unavailable is `unevaluable_gold`: excluded from every
category and counted separately. The local parameter errors described above do not make the gold unparseable.

**Groups and averages.** Every view has a group `all` and one group per ID prefix (the text before the first hyphen).

- The **micro** average sums TP, FP and FN per case, without merging sets across documents.
- The **macro** average computes separate means of P, R and F1, not the F1 of the means.

The macro variants are:

- `strict`: every case with parseable gold; vacuous cases count as 1, a null P as 0.
- **`non_vacuous` (the default):** excludes the cases where both sets are empty, per category; keeps failures, and a
  null P counts as 0. It is the strict variant without the vacuous cases.
- `defined_non_vacuous`: also excludes null values, per metric, and publishes independent denominators. It shows how
  much P depends on that decision.

**`successful_only`.** This view requires a parseable prediction with at least one triple and a Text2SHACL status
other than `FAILED`. `REVIEW_REQUIRED` counts. It does not mean semantic validation or `READY`. Its metrics still
require evaluable gold. It is reported separately from the full cohort, never as a silent replacement.

**Coverage counts.** Every aggregate includes:

- `n_cases`;
- `n_eligible` (evaluable gold);
- `n_vacuous`;
- `n_missing` (an empty effective prediction from absence, error or failure, including `empty_prediction`);
- `n_unevaluable`;
- `n_source_cases`;
- `n_excluded_by_view`;
- the breakdown `n_missing_prediction`, `n_unparseable_prediction`, `n_failed_case` and `n_empty_prediction`.

The macro denominators are published for every variant; in the CSV, `n_eligible` is the denominator of that row. The
micro average includes the vacuous cases in its coverage, although they contribute zero counts.

## Reports

A CSV file is written only when it has rows.

| File | Content |
|---|---|
| `per_case.json` | diagnostics, provenance and the FN/FP lists per case |
| `per_case.csv` | one row per case and category: counts, metrics and status |
| `aggregate.json` | views, groups, variants and coverage |
| `aggregate.csv` | micro, strict macro, non-vacuous macro and defined means, with their denominators |

## Relation to earlier scripts

The scripts `evaluate_shacl_quality.py` and `shacl_consistency_validator_extended.py` are not available. **No binary
compatibility or numeric equality with them is claimed**: a differential comparison cannot be run, and their
undocumented decisions are unknown. This implementation follows the metric definitions above. These explicit
decisions may differ from those scripts:

- Implicit targets are added to the main `sh:targetClass`, and other target kinds are kept separate.
- `sh:and` and named `sh:node` references without a target are flattened. The specified logical contexts are kept or
  excluded as described, and what is unsupported is declared, SPARQL included.
- The specific rules above for paths, numeric values, lists, flags and `sh:node` are applied, without claiming
  general SHACL equivalence.
- Parseable gold with unreadable parameters is kept and those parameters are skipped and diagnosed. Only gold that
  cannot be evaluated as a document is excluded.
- A `FAILED` case is forced to an empty delivery, and the whole cohort is included. Null values, vacuous cases, the
  macro variants and the denominators are explicit. Micro aggregation is per case, and dataset groups and
  successful-only are added. No implicit historical policy is assumed.
- The final JSON delivery is chosen, mismatches are detected, and provenance and hashes are kept. Commits are not
  verified, and no consistency check is run on the data.
