"""The pre-Initial Context vocabulary (``small_vocabulary``), for comparisons with trees captured before it
(test-only).

deliberately replaced ``small_vocabulary`` — every class and property
when they all fit the entity budget, else NONE — with ``adaptive_vocabulary``: the same whole vocabulary when it fits,
else the Linker's retrieval alternatives up to an explicit budget (recorded in
``truncation.omitted_vocabulary_alternatives`` when any is left out).

The invariance guard that compares a run with a tree captured before that change (R02 against
``the recorded baseline`` of the frozen tree) runs its scenarios inside ``pre_adaptive_vocabulary()``: the
former rule, which reproduces the earlier runs exactly; every other bit is still compared. The baseline file is not
changed. The change itself is covered by tests/unit/understanding/test_ontology_context_vocabulary.py and
tests/integration/workflows/test_hybrid_linker_integration.py.
"""
from __future__ import annotations

import contextlib
from unittest import mock


@contextlib.contextmanager
def pre_adaptive_vocabulary():
    from text2shacl.understanding.context import initial_retrieval as cr

    def former(terms, present, *, linking_result=None, budget=cr.CONTEXT_VOCABULARY_BUDGET, report=None):
        iris = sorted({term["full_iri"] for term in terms or [] if term.get("full_iri")})
        if report is not None:
            report["omitted"] = 0
        chosen = iris if iris and len(iris) <= budget else []
        return [(iri, "whole_vocabulary") for iri in chosen if iri not in set(present)]

    with mock.patch.object(cr, "adaptive_vocabulary", former):
        yield
