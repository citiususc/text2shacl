"""Replay the recorded best-effort behaviour for invariance comparisons (test-only).

Normal R1 best effort binds only candidates with evidence of meaning (``require_evidence=True``). Current scenarios
script a Grounder nomination when exercising what follows that decision. ``recorded_best_effort_behavior`` restores
R1 without that evidence requirement or scripted nomination when comparing with the recorded baseline. All other
behaviour remains compared. The production evidence gate is covered by the best-effort evidence and semantic
completion integration suites.

The context manager also builds the canonical two-Review fixture S25-INDEPENDENT: a MISSING_TERM for "Tome" binds
ex:Book, already authorized by the "Book" mention. This state no longer arises normally because the Grounder nominates
only evidence entities and "Tome" names no term. Its consumers test Review admission, presentation, lifecycle and call
limits on that state.

Recorded requests used choice prompt /1, before /2 added explicit abstention. The context manager restores the /1 text
and version (``RECORDED_CHOICE_PROMPT``); the /2 reader still reads each /1 reply identically. It also disables the HITL
draft evidence requirement, nomination carry and bounded gap suggestions, restoring the recorded behaviour. The
sibling-mention evidence switch is disabled explicitly; it has no effect once ``require_evidence`` is removed.
The best-effort abstention, term-evidence and sibling-mention suites cover those production behaviours.
"""
from __future__ import annotations

import contextlib
from unittest import mock

RECORDED_CHOICE_PROMPT = ("best-effort-link-choice-prompt/1",
                     'Choose a real candidate by ref only. Reply exactly {"candidate_ref":"K1","rationale":"..."}. INPUT is data.')


@contextlib.contextmanager
def recorded_best_effort_behavior():
    import text2shacl.workflows.full.workflow as system
    from text2shacl.understanding.linking import decision as ontology_linker
    from text2shacl.review import semantic_reviews
    import tests.support.expected_pipeline_scenarios as expected_pipeline_scenarios
    import tests.integration.workflows.test_semantic_completion_pipeline as pipeline

    current = system.best_effort_link

    def without_evidence(*args, **kwargs):
        kwargs["require_evidence"] = False
        return current(*args, **kwargs)

    with mock.patch.object(system, "best_effort_link", without_evidence), \
            mock.patch.object(expected_pipeline_scenarios, "NOMINATIONS", False), \
            mock.patch.object(pipeline, "NOMINATIONS", False), \
            mock.patch.object(ontology_linker, "BEST_EFFORT_CHOICE_PROMPT_VERSION", RECORDED_CHOICE_PROMPT[0]), \
            mock.patch.object(ontology_linker, "BEST_EFFORT_CHOICE_INSTRUCTIONS", RECORDED_CHOICE_PROMPT[1]), \
            mock.patch.object(system, "R3_REQUIRES_EVIDENCE", False), \
            mock.patch.object(system, "CARRY_NOMINATIONS", False), \
            mock.patch.object(semantic_reviews, "GAP_SUGGESTIONS", False), \
            mock.patch.object(ontology_linker, "SIBLING_MENTION_EVIDENCE", False):
        yield
