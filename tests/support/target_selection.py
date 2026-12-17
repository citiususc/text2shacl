"""The Target Selector (``text2shacl.understanding.target_selection.selector``): the target of a constraint among its already
accepted terms — a configured target (deterministic, no model call) or one of its active links to a class (one
model call, ``T<n>`` refs, a strict parser) — or no target, never a URI of its own. TargetDecision and
TargetSelection are the contract's (``text2shacl.understanding.linking.contracts``), validated against the links and configured
terms they cite.

Linking results are built to their contract and checked by its own validator. Fake models only.

    python tests/unit/understanding/test_ontology_target_selector.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import copy
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from text2shacl.understanding.linking.contracts import validate_target_decision, validate_target_selection  # noqa: E402
from text2shacl.understanding.linking.result import validate_constraint_linking_result  # noqa: E402
from text2shacl.understanding.target_selection.selector import (  # noqa: E402
    TARGET_SELECTOR_INSTRUCTIONS,
    TARGET_SELECTOR_PROMPT_VERSION,
    TargetSelectorInputError,
    TargetSelectorOutputError,
    select_target,
    target_candidates,
)

CHECKS = []
EX = "http://example.org/"
BOOK, AUTHOR, LOAN, PERSON, TITLE = (EX + name for name in ("Book", "author", "Loan", "Person", "title"))
SCOPE = "Every Book must have an author."
CLASS, PROPERTY = ["class"], ["object_property"]


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


# -- fixtures ----------------------------------------------------------------------------------------------

def term(text, kind, uri=None, types=None, occurrence=0):
    """A mention of the ``occurrence``-th ``text``, linked to ``uri`` with ``types`` (None: no_link)."""
    return {"text": text, "kind": kind, "uri": uri, "types": types if uri else [], "occurrence": occurrence}


def linking(scope, *terms, cid="C1"):
    placed = []
    for item in terms:
        start = -1
        for _ in range(item["occurrence"] + 1):
            start = scope.index(item["text"], start + 1)
        placed.append((start, start + len(item["text"]), item))
    placed.sort(key=lambda p: (p[0], p[1]))
    result = {"constraint_id": cid, "mentions": [], "decisions": [], "links": [], "evidence": []}
    for k, (start, end, item) in enumerate(placed, start=1):
        mid, linked = f"{cid}.M{k}", item["uri"] is not None
        result["mentions"].append({"mention_id": mid, "text": item["text"], "expected_kind": item["kind"],
                                   "text_scope": "constraint", "scope_ref": cid, "span": {"start": start, "end": end}})
        result["decisions"].append({
            "decision_id": f"D:link:{mid}#1", "decision_type": "link", "status": "accepted",
            "decided_by": {"component": "ontology_linker", "method": "model_selection", "model_call_ref": None},
            "evidence_ids": [], "policy_checks": [], "rationale": "the linker's text", "mention_id": mid,
            "outcome": "linked" if linked else "no_link", "uri": item["uri"],
            "candidate_uris": [item["uri"]] if linked else [],
            "no_link_reason": None if linked else "no_suitable_candidate"})
        result["links"].append({"link_id": f"L:{mid}#1", "mention_id": mid, "revision": 1,
                                "outcome": "linked" if linked else "no_link", "uri": item["uri"],
                                "entity_types": item["types"], "decision_id": f"D:link:{mid}#1", "status": "active",
                                "supersedes": None})
    return validate_constraint_linking_result(result, scope_text=scope)


def configured(role, uri, n=1, scope=None):
    return {"role": role, "uri": uri, "scope": scope or {"type": "requirement"},
            "config_path": f"input.target.{'iri' if role == 'target' else 'property_iri'}",
            "evidence_id": f"ev:run-1:{n}"}


class Reply:
    def __init__(self, content, call_ref=None):
        self.content = content
        self.response_metadata = {"model_call_ref": call_ref} if call_ref else {}


class Model:
    """Answers ``reply`` (a dict is sent as JSON); records each call's messages."""

    def __init__(self, reply, call_ref=None):
        self.reply, self.call_ref, self.calls = reply, call_ref, []

    def invoke(self, messages):
        self.calls.append(copy.deepcopy(messages))
        content = self.reply if isinstance(self.reply, str) else json.dumps(self.reply)
        return Reply(content, self.call_ref)


class Refusing:
    def __init__(self):
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        raise AssertionError("the model must not be called")


def pick(ref, rationale="the focus"):
    return {"target_ref": ref, "no_target_reason": None, "rationale": rationale}


def none(reason, rationale="no focus"):
    return {"target_ref": None, "no_target_reason": reason, "rationale": rationale}


def seen(model):
    """The target candidates the model was shown: (ref, mention id, uri)."""
    payload = json.loads(model.calls[0][1]["content"][len("INPUT\n"):])
    return [(c["target_ref"], c["mention_id"], c["uri"]) for c in payload["target_candidates"]]


def refused(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except (TargetSelectorInputError, TargetSelectorOutputError) as exc:
        return type(exc).__name__, exc.field
    return None


def valid(result, linking_result, terms=()):
    validate_target_decision(result.decision)
    validate_target_selection(result.selection, links={l["link_id"]: l for l in linking_result["links"]},
                              configured={t["evidence_id"]: t for t in terms})
    return True


# -- checks ------------------------------------------------------------------------------------------------


__all__ = ['AUTHOR', 'BOOK', 'CHECKS', 'CLASS', 'EX', 'HERE', 'LOAN', 'Model', 'PERSON', 'PROPERTY', 'REPO', 'Refusing', 'Reply', 'SCOPE', 'TARGET_SELECTOR_INSTRUCTIONS', 'TARGET_SELECTOR_PROMPT_VERSION', 'TEST_ROOT', 'TITLE', 'TargetSelectorInputError', 'TargetSelectorOutputError', 'check', 'configured', 'copy', 'json', 'linking', 'none', 'os', 'pick', 'refused', 'seen', 'select_target', 'subprocess', 'sys', 'target_candidates', 'term', 'valid', 'validate_constraint_linking_result', 'validate_target_decision', 'validate_target_selection']
