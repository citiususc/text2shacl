"""The behavior before SHACL Generation Guidance, for the regressions pinned to a frozen pre-change baseline.

Without user guidance, changes exactly one thing on purpose: the delivered document is
composed, by the Document Composer (an LLM plan under deterministic acceptance). Everything upstream is exactly as
before, because planning and generation receive nothing: the Planner is deterministic, and every generator, the Critic
and the Corrector get their prompts and payloads byte for byte as before. It also adds the records of the feature: the
state ``generation_guidance`` and the details ``generation_guidance`` and ``document_composition``.

``pre_guidance_behavior()`` neutralizes exactly those:
- the composition takes the code path a composition that is not applied takes, the uncomposed rendering;
- ``without_guidance_records`` leaves the records out of a projection.

A frozen baseline can then still prove that NOTHING ELSE changed. This is never a test of the guidance feature itself;
see tests/integration/workflows/test_generation_guidance.py, tests/unit/composition/test_document_composition.py and tests/unit/composition/test_composition_semantics.py.
"""

from __future__ import annotations

import contextlib

GUIDANCE_STATE_KEYS = ("generation_guidance",)
GUIDANCE_DETAIL_KEYS = ("generation_guidance", "document_composition")


@contextlib.contextmanager
def pre_guidance_behavior():
    import text2shacl.workflows.full.workflow as system

    saved = system.FullWorkflow._composition
    system.FullWorkflow._composition = lambda self, *args, **kwargs: (None, None)
    try:
        yield
    finally:
        system.FullWorkflow._composition = saved


def without_guidance_records(run):
    """``run`` with the guidance records left out of its state and details (in place; returns it)."""
    for key in GUIDANCE_STATE_KEYS:
        (getattr(run, "state", None) or {}).pop(key, None)
    result = getattr(run, "result", None)
    details = getattr(result, "details", None) if result is not None else None
    for key in GUIDANCE_DETAIL_KEYS:
        (details or {}).pop(key, None)
    return run
