"""The behaviour before the uncertainty policy, for the regressions pinned to a frozen pre-change baseline.

changes, at ``review_sensitivity`` 1.0 (the default) and in an AUTOMATIC
run, exactly two things on purpose:
- presentation: the templated kinds (``TERM_MAPPING``, ``TARGET_SELECTION``, ``VALUE_ASSUMPTION``,
  ``UNREPRESENTED_MENTION``) are presented by code instead of the ReviewAgent (template-first);
- records: it ADDS its own records, and nothing else changes in them:
  - the state's ``uncertainty_decisions`` and ``accepted_assumption_ids``;
  - the details' ``uncertainty_policy`` (``provisional_decisions`` is absent at 1.0: nothing is accepted);
  - ``review_audit.assumed`` (absent at 1.0);
  - each presentation's ``presenter``, and ``review_audit.presentation.deterministic``.
Admission is unchanged at 1.0: every admitted issue is still a Review. So are the status, the artifacts, the document,
the Review identities, kinds, params and anchors, and the Assumptions.

``pre_policy_behavior()`` neutralizes the presentation change: every system built inside presents every Review through
the ReviewAgent (``review_presentation="MODEL"``, the configuration the baseline was captured with), the
``Run`` harness included (S25-UNLINKED). ``without_policy_records`` leaves out of a projection exactly the added records
listed above. A frozen baseline can then still prove that NOTHING ELSE changed. This is never a test of the policy;
see tests/unit/review/test_uncertainty_policy.py and tests/integration/workflows/test_review_sensitivity.py.
"""

from __future__ import annotations

import contextlib

POLICY_STATE_KEYS = ("uncertainty_decisions", "accepted_assumption_ids")
POLICY_DETAIL_KEYS = ("uncertainty_policy", "provisional_decisions")
POLICY_AUDIT_KEYS = ("assumed",)
POLICY_PRESENTATION_KEYS = ("presenter",)
POLICY_PRESENTATION_AUDIT_KEYS = ("deterministic",)


@contextlib.contextmanager
def pre_policy_behavior():
    import text2shacl.workflows.full.workflow as system

    cls = system.FullWorkflow
    saved = cls.__init__

    def init(self, *args, **kwargs):
        kwargs.setdefault("review_presentation", "MODEL")
        saved(self, *args, **kwargs)
    cls.__init__ = init
    try:
        yield
    finally:
        cls.__init__ = saved


def without_policy_records(run):
    """``run`` with the uncertainty policy's added records left out of its state and details (in place; returns it)."""
    state = getattr(run, "state", None) or {}
    for key in POLICY_STATE_KEYS:
        state.pop(key, None)
    result = getattr(run, "result", None)
    details = (getattr(result, "details", None) if result is not None else None) or {}
    for key in POLICY_DETAIL_KEYS:
        details.pop(key, None)
    audit = details.get("review_audit") or {}
    for key in POLICY_AUDIT_KEYS:
        audit.pop(key, None)
    for key in POLICY_PRESENTATION_AUDIT_KEYS:
        (audit.get("presentation") or {}).pop(key, None)
    for presentation in details.get("review_presentations") or ():
        for key in POLICY_PRESENTATION_KEYS:
            presentation.pop(key, None)
    return run


# (2026-11-27): two later deliberate contract changes, projected
# out of a frozen pre-change baseline the same way; each is tested by its own suite:
#   F3 (tests/integration/workflows/test_review_fragments_f3.py): each presentation fragment gains ``artifact`` and ``localization``. In an
#      uncomposed run, which is every R02 corpus run, its text and shape are the internal ones, as before.
#   F4 (tests/integration/workflows/test_naming_diagnostics.py): an omitted mention's review reason is ``unrepresented_mention`` where every
#      pending Assumption used to give ``semantic_assumption``. Mapped back to the old code, both codes collapse into
#      the one reason they used to be.
# (2026-11-27): a HITL run's state ADDS
#   ``composition_plans`` (the accepted Composer plans, reused exactly for a later checkpoint question over the same
#   document; tests/integration/workflows/test_hitl_final_review.py). It is a record only: the document, the status and the model work are
#   unchanged, and R02 still compares them.
RELIABILITY_FRAGMENT_KEYS = ("artifact", "localization")
RELIABILITY_STATE_KEYS = ("composition_plans",)
OLD_REASON, NEW_REASON = "semantic_assumption", "unrepresented_mention"


def _old_reasons(reasons):
    out = []
    for reason in reasons or ():
        if isinstance(reason, dict) and reason.get("stage") == "COMPLETION" and reason.get("code") == NEW_REASON:
            reason = {**reason, "code": OLD_REASON}
        if reason not in out:
            out.append(reason)
    return out


def _old_text(text):
    if not isinstance(text, str):
        return text
    for old, new in ((f"COMPLETION/{OLD_REASON}", f"COMPLETION/{NEW_REASON}"),
                     (f"COMPLETION / {OLD_REASON}", f"COMPLETION / {NEW_REASON}")):
        text = text.replace(f"{old}, {new}", old).replace(new, old)
    return text.replace(f"# Document review: COMPLETION / {OLD_REASON}\n# Document review: COMPLETION / {OLD_REASON}\n",
                        f"# Document review: COMPLETION / {OLD_REASON}\n").replace(
        f"# Review code: {NEW_REASON}", f"# Review code: {OLD_REASON}")


def without_reliability_changes(run):
    """``run`` with F3's added fragment fields left out, F4's reason code mapped back and the HITL plan record left out
    (in place; returns it)."""
    for key in RELIABILITY_STATE_KEYS:
        (getattr(run, "state", None) or {}).pop(key, None)
    result = getattr(run, "result", None)
    details = (getattr(result, "details", None) if result is not None else None) or {}
    for presentation in details.get("review_presentations") or ():
        for fragment in presentation.get("fragments") or ():
            for key in RELIABILITY_FRAGMENT_KEYS:
                fragment.pop(key, None)
    if "review_reasons" in details:  # the document-level reasons, as details holds them
        details["review_reasons"] = _old_reasons(details["review_reasons"])
    for contribution in details.get("contributions") or ():
        if "review_reasons" in contribution:
            contribution["review_reasons"] = _old_reasons(contribution["review_reasons"])
    for review in list(details.get("reviews") or ()) + list((getattr(run, "state", None) or {}).get(
            "semantic_reviews") or ()):
        for source in review.get("sources") or ():
            if source.get("type") == "review_reason":
                source["ref"] = _old_text(source["ref"])
    if result is not None:
        if getattr(result, "review_reasons", None) is not None:
            object.__setattr__(result, "review_reasons", _old_reasons(result.review_reasons))
        object.__setattr__(result, "shape", _old_text(result.shape))
        if details.get("document_sha256") and result.shape:  # the digest of the document as projected
            from text2shacl.composition.review_records import document_sha256
            details["document_sha256"] = document_sha256(result.shape)
    return run

