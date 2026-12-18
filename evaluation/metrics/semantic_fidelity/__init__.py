"""Semantic fidelity of one atomic constraint (evaluation-only): NL->IR and IR->SHACL kept apart.

Kept from an earlier campaign evaluator: the generic witness-based mechanism, without any
campaign driver.

    semantics   the three semantic objects (R reference, I Semantic IR, A artifact), each run on a witness graph with a
                controlled focus node and normalized to SATISFIES / VIOLATES / UNASSESSABLE
    witnesses   the witness set: derived from I, from R and from A (the gold adapter reads SHACL Core into IR only to
                build witnesses), plus generic boundary witnesses; deterministic and deduplicated
    references  executable gold units isolated per constraint, malformed-reference detection, alignment of Text2SHACL
                constraints with gold units (evaluation-only)
    fidelity    comparisons, target fidelity, the per-constraint result schema, the diagnostic classification and the
                metrics with explicit denominators
    persisted   the reader of a persisted run's canonical records: a trace step's constraint, a constraint's latest
                generator step, and a contribution's delivered artifact in a composed document

Production never imports this package (``tests/evaluation/test_semantic_fidelity.py`` group H).
"""
