"""The productive ConstraintLinkingRunner: the core pieces composed, once per run, for every constraint.

    runner = build_constraint_linking_runner(ontology_graph, execution_id=run_id, ontology_ref=ref,
                                             mention_model=m1, linker_model=m2, retrieval=policy,
                                             semantic_embedder=embedder)
    result = runner(constraint_linking_input(constraint))        # a ConstraintLinkingResult

Per constraint: mention extraction -> per mention (in span order): exact + lexical (+ semantic) retrieval,
combined -> ``execute_link_mention`` (the Linker, at most one Ontology Context request, 4A as the final
boundary) -> ``build_constraint_linking_result`` (5A). Nothing here decides anything itself: it only feeds
each piece what the previous one produced, and keeps what they produced.

Built once per run (the runner closes over them): the OntologyCatalog of the given graph, the exact and
lexical indexes, the semantic index (embedding every distinct entry once, as documents), the operation
registry, and the run's id counters. Per constraint: the extraction, a read-only mention store of that
constraint's mentions (what ``compare_entities`` reads), one CombinedRetrieval and one Linker execution per
mention. Nothing is cached across runs or persisted.

The semantic channel is explicit: with a ``semantic_embedder`` the runner retrieves through exact, lexical
and semantic; without one (``None``), through exact and lexical only — a choice of the caller, never a silent
failure. How many candidates a scored channel hands to the Linker is the caller's ``RetrievalPolicy``.

Evidence: one run-scoped allocator (``ev:<execution_id>:<n>``) serves retrieval and Ontology Context, so ids
never collide across mentions or constraints of the run. A constraint's result keeps every retrieval record
of its mentions and every record their Linker executions produced (``LinkMentionExecution
.additional_evidence``), so each id a decision cites resolves in the result — the builder refuses otherwise.
Decision ids are deterministic (``D:link:<mention_id>#1``); context request ids run-scoped
(``Q:<execution_id>:<n>``). ``_run_local`` links constraints one after another and a runner handles its
mentions in turn: the counters need no lock.

Requirement-level mentions (``R.M<k>``, the inherited scope) are linked by ``link_requirement``: once per requirement,
through the same retrieval and Linker execution, read in the requirement text, into a ``RequirementLinkingResult``.

Revisions use a fresh allocator for ``<execution_id>.<constraint_id>.r<attempt>`` instead, so rebuilding
the runner on resume cannot reuse the initial run's evidence or context request ids.

Errors of the pieces propagate as they are (extraction, retrieval, Linker, context, builder): turning a
failure into an agent error is the integration layer's job. Nothing here imports LangGraph, the multi-agent
system or the inference layer: models and embedders come in already built.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Optional, Tuple

from rdflib import Graph

from text2shacl.ontology.retrieval.combination import (
    CONTEXT_OPERATION_METHOD,
    CombinedRetrieval,
    ContextOperationRetrieval,
    combine_candidate_retrievals,
)
from text2shacl.ontology.retrieval.candidates import (
    ExactIndex,
    LexicalIndex,
    SemanticEmbedder,
    SemanticIndex,
    build_exact_index,
    build_lexical_index,
    build_semantic_index,
    kind_allows,
    retrieve_exact_candidates,
    retrieve_lexical_candidates,
    retrieve_semantic_candidates,
)
from text2shacl.ontology.catalog import OntologyCatalog, build_ontology_catalog
from text2shacl.ontology.resources import shared_resource
from text2shacl.understanding.context.registry import OperationRegistry, default_operation_registry
from text2shacl.ontology.schema_reader import OntologySchemaReader
from text2shacl.understanding.linking.decision import LINKER_COMPONENT, LinkSelectionError
from text2shacl.inference.calls.output import decode_model_json
from text2shacl.understanding.linking.agent import LinkerContextRuntime, LinkerModel, LinkerRevisionContext, execute_link_mention
from text2shacl.understanding.linking.agent import (
    LINKER_CONTEXT_PROMPT_VERSION,
    LinkerCandidateView,
    LinkerMentionView,
    LinkerModelRequest,
    LinkerSignalView,
    parse_linker_response,
)
from text2shacl.understanding.linking.contracts import LinkRevisionRequest, validate_link_revision_request
from text2shacl.understanding.linking.result import (
    ConstraintLinkingInput,
    ConstraintLinkingResult,
    RequirementLinkingInput,
    RequirementLinkingResult,
    build_constraint_linking_result,
    build_requirement_linking_result,
    retrieval_order_record,
    validate_constraint_linking_result,
)
from text2shacl.understanding.linking.mention_extractor import (
    MENTION_EXTRACTOR_PROMPT_VERSION,
    MentionExtractorModel,
    extract_mentions,
    mention_extraction_messages,
    parse_mention_extraction,
)
from text2shacl.understanding.ontology_contracts import evidence_id
from text2shacl.understanding.grounding.semantic_completion import _reserved

# The extractor's prompt version, as callers outside the semantic core name it (the few_shot demonstrations' contract).
EXTRACTOR_PROMPT_VERSION = MENTION_EXTRACTOR_PROMPT_VERSION


# -- the extractor's and the Linker's contracts applied to a few-shot demonstration (text2shacl.workflows.few_shot) ---
# Callers outside the semantic core reach both agents only through this module: these checks raise for a demonstration
# whose user message is not what the agent's own message builder renders, or whose reply its own reader refuses.

def _demonstration_input(user: str) -> dict:
    value, error = decode_model_json(user[user.index("INPUT\n") + len("INPUT\n"):])
    if error is not None or not isinstance(value, dict):
        raise ValueError("the user message carries no JSON INPUT")
    return value


def mention_extractor_demonstration_check(user: str, assistant: str) -> None:
    payload = _demonstration_input(user)
    scope, constraint_id = payload["scope_text"], payload["constraint_id"]
    if mention_extraction_messages(scope, constraint_id=constraint_id)[-1]["content"] != user:
        raise ValueError("the user message is not the Mention Extractor's own rendering of its scope")
    parse_mention_extraction(assistant, scope, constraint_id=constraint_id)


def linker_demonstration_check(user: str, assistant: str) -> None:
    """A first linking request with the ontology context prompt (the benchmark's), never a revision; its reply a
    decision the Linker's reader accepts (a demonstration never shows a context request)."""
    payload = _demonstration_input(user)
    mention = payload["mention"]
    candidates = tuple(LinkerCandidateView(
        c["candidate_ref"], c["uri"], c["qname"], c["label"], tuple(c["entity_types"]),
        tuple(LinkerSignalView(g["method"], g.get("matched_text"), g.get("matched_source"), g.get("score"))
              for g in c["retrieval_signals"])) for c in payload["candidates"])
    request = LinkerModelRequest(
        LinkerMentionView(mention["mention_id"], mention["text"], mention["expected_kind"], mention["span"]["start"],
                          mention["span"]["end"], mention["scope_text"]),
        candidates, {c.candidate_ref: c.uri for c in candidates}, prompt_version=LINKER_CONTEXT_PROMPT_VERSION,
        candidate_search=tuple(payload["candidate_search"]))
    if not user.endswith(request.messages()[-1]["content"]) or "revision" in payload:
        raise ValueError("the user message is not the Ontology Linker's own rendering of a first linking request")
    parse_linker_response(assistant, request)

# The budget a Linker context request carries: its first and, by the Linker's own limit of one request per
# decision, last call. A view: no other can follow it, whatever the run's execution budget has left.
CONTEXT_BUDGET = MappingProxyType({"call_index": 1, "remaining_calls": 0})

_EXECUTION_ID = re.compile(r"[^:\s]+")


@dataclass(frozen=True)
class LinkRevisionOutcome:
    """One re-decision. Only REVISED carries a new snapshot; the previous records are independent copies."""

    status: str
    result: Optional[ConstraintLinkingResult]
    mention_id: Optional[str]
    previous_link: Optional[dict]
    previous_decision: Optional[dict]
    new_link_id: Optional[str]
    nomination_driven: bool
    rationale: Optional[str]
    # Why the Linker decided again, or declined to (``revision_eligibility``): None for a request that never reached the gate.
    eligibility: Optional[dict] = None


# The decisions that are already the Linker's own judgement of the candidates it was shown. A best effort, a person's
# term or a configured term is not: the Linker may decide such a link for the first time.
LINKER_JUDGEMENTS = frozenset({"model_selection", "deterministic_no_candidates", "linker_revision"})
# What may justify deciding a mention again (link_revision.md section 13). Nothing else does: a downstream reader that
# repeats "no term fits" over the candidates the Linker already judged in the same role is asking the same question again.
ELIGIBILITY_REASONS = ("new_mention", "not_a_linker_decision", "role_incompatible_link", "new_candidates", "new_role")


def revision_eligibility(previous_link, previous_decision, mention, view, needed_role, candidate_uris) -> dict:
    """Why a revision may run: ``{"reasons", "candidate_uris", "new_candidate_uris"}``, deterministic, no model.

    ``mention`` is the occurrence as linked, ``view`` the same occurrence in the revision's role, ``candidate_uris`` what
    the revision's retrieval offers. No reason: the active decision already judged every offered candidate, in the same
    role, and the active link (if any) has that role — re-asking would only repeat the reader's dissatisfaction."""
    offered = sorted(set(candidate_uris))
    if previous_link is None:
        return {"reasons": ["new_mention"], "candidate_uris": offered, "new_candidate_uris": offered}
    judged = set((previous_decision or {}).get("candidate_uris") or ())
    new = [uri for uri in offered if uri not in judged]
    reasons = []
    if ((previous_decision or {}).get("decided_by") or {}).get("method") not in LINKER_JUDGEMENTS:
        reasons.append("not_a_linker_decision")
    role = needed_role.upper() if needed_role in ("class", "property", "individual") else None
    if previous_link["outcome"] == "linked" and role and not kind_allows(role, previous_link["entity_types"]):
        reasons.append("role_incompatible_link")
    if new:
        reasons.append("new_candidates")
    if previous_link["outcome"] == "no_link" and view["expected_kind"] != mention["expected_kind"]:
        reasons.append("new_role")
    return {"reasons": reasons, "candidate_uris": offered, "new_candidate_uris": new}

class StaleLinkRevision(LinkSelectionError):
    """The requested base is no longer the mention's active revision. No model was called."""


@dataclass(frozen=True)
class RetrievalPolicy:
    """How many candidates each scored channel hands to the Linker, and from which score: the caller's
    retention policy (the retrieval functions fix none). ``None``: no limit / no threshold for that channel."""

    lexical_limit: Optional[int]
    lexical_min_score: Optional[float]
    semantic_limit: Optional[int]
    semantic_min_score: Optional[float]
    # How many cut lexical candidates the mention's head noun may keep beyond lexical_limit (0: none).
    lexical_head_rescue: int = 0


@dataclass(frozen=True)
class LinkingRunResources:
    """What a run builds once and every constraint reuses. ``semantic_index`` and ``semantic_embedder`` are
    both None when the run retrieves through exact and lexical only."""

    catalog: OntologyCatalog
    exact_index: ExactIndex
    lexical_index: LexicalIndex
    semantic_index: Optional[SemanticIndex]
    semantic_embedder: Optional[SemanticEmbedder]
    registry: OperationRegistry
    schema_reader: OntologySchemaReader
    # The persistent vector index of the ontology and the query embedder (both None: no semantic channel
    # from embeddings); with them, ``hybrid`` decides the channels' membership by RRF (ontology_hybrid_retrieval).
    vector_index: Optional[Any] = None
    query_embedder: Optional[Any] = None
    hybrid: Optional[Any] = None


class _RunIds:
    """The run's evidence and context request ids. Sequential use only (see the module docstring)."""

    def __init__(self, execution_id: str):
        self.execution_id = execution_id
        self._evidence, self._requests = itertools.count(1), itertools.count(1)

    def evidence(self) -> str:
        return evidence_id(self.execution_id, next(self._evidence))

    def request(self) -> str:
        return f"Q:{self.execution_id}:{next(self._requests)}"


class OntologyLinkingRunner:
    """A ConstraintLinkingRunner (``ConstraintLinkingInput -> ConstraintLinkingResult``) over one run's
    resources. Build it with ``build_constraint_linking_runner``."""

    def __init__(self, resources: LinkingRunResources, *, execution_id: str, ontology_ref: Mapping[str, Any],
                 mention_model: MentionExtractorModel, linker_model: LinkerModel, retrieval: RetrievalPolicy,
                 ontology_context: bool, context_evidence: bool):
        self.resources, self.execution_id = resources, execution_id
        self.ontology_ref = MappingProxyType(dict(ontology_ref))
        self.mention_model, self.linker_model, self.retrieval = mention_model, linker_model, retrieval
        self.ontology_context, self.context_evidence = ontology_context, context_evidence
        self._ids = _RunIds(execution_id)
        # One record per hybrid retrieval (fused ranks / scores / channel ranks of the kept candidates).
        self.fusion_log: list = []
        self._producer = MappingProxyType({"component": LINKER_COMPONENT, "request_id": None})

    def __call__(self, linking_input: ConstraintLinkingInput) -> ConstraintLinkingResult:
        extraction = extract_mentions(linking_input.scope_text, constraint_id=linking_input.constraint_id,
                                      model=self.mention_model)
        if not extraction.mentions:
            return build_constraint_linking_result(linking_input, extraction, [], [])
        mentions = sorted(extraction.mentions, key=lambda m: (m["span"]["start"], m["span"]["end"]))
        # The constraint's mentions, read-only: what compare_entities reads (never another constraint's).
        store = MappingProxyType({mention["mention_id"]: mention for mention in mentions})
        selections, evidence, orders = [], [], []
        for mention in mentions:
            combined, fusion = self.retrieve_with_order(mention)
            execution = execute_link_mention(
                mention, combined, scope_text=linking_input.scope_text, model=self.linker_model,
                decision_id=f"D:link:{mention['mention_id']}#1",
                context_runtime=self._context_runtime(linking_input, store) if self.ontology_context else None)
            selections.append(execution.selection)
            evidence += [*combined.evidence, *execution.additional_evidence]
            if fusion is not None:
                orders.append(retrieval_order_record(mention["mention_id"], fusion))
        # A hybrid retrieval records its real order for EVERY mention it ranked (``retrieval-order/1``), so
        # the Initial Context never reconstructs the order of a hybrid run (``approximated_from_evidence`` remains
        # for results without hybrid retrieval: embeddings off, the in-run index, older results without recorded order).
        if self.resources.vector_index is not None and len(orders) != len(mentions):
            raise RuntimeError(f"hybrid retrieval recorded {len(orders)} retrieval orders for {len(mentions)} "
                               f"mentions of {linking_input.constraint_id}")
        return build_constraint_linking_result(linking_input, extraction, selections, evidence, orders)

    def link_requirement(self, linking_input: RequirementLinkingInput) -> RequirementLinkingResult:
        """One requirement's requirement-level mentions (``R.M<k>``, given: they come from the Decomposer's inherited
        scope, never from a model), each through the same retrieval and the same Linker execution as a local mention,
        read in its own scope — the requirement text. One decision per mention for the whole requirement, whatever
        the number of constraints that inherit it. The Ontology Context the Linker may ask is requirement-scoped
        (no constraint id) and sees only the requirement's mentions."""
        mentions = sorted(linking_input.mentions, key=lambda m: (m["span"]["start"], m["span"]["end"]))
        store = MappingProxyType({mention["mention_id"]: mention for mention in mentions})
        selections, evidence = [], []
        for mention in mentions:
            combined = self.retrieve(mention)
            execution = execute_link_mention(
                mention, combined, scope_text=linking_input.scope_text, model=self.linker_model,
                decision_id=f"D:link:{mention['mention_id']}#1",
                context_runtime=self._context_runtime(None, store) if self.ontology_context else None)
            selections.append(execution.selection)
            evidence += [*combined.evidence, *execution.additional_evidence]
        return build_requirement_linking_result(linking_input, selections, evidence)

    def revise(self, request: LinkRevisionRequest, linking_result: ConstraintLinkingResult, *,
               scope_text: str, attempt: int, shape_namespace: Optional[str] = None) -> LinkRevisionOutcome:
        """Re-decide one real occurrence through retrieval and the Linker's usual decision boundary.

        Pure on both inputs, including on failure. Attempt-local allocators also survive a runner rebuild:
        the orchestrator supplies the constraint's lifetime attempt number, never a runner-local count.
        Unchanged decisions discard all execution artifacts; only an effective change has a snapshot. Before the model,
        ``revision_eligibility`` gates it: no new evidence is ``NO_NEW_EVIDENCE``, with no model call and no snapshot.
        """
        validate_link_revision_request(request)
        validate_constraint_linking_result(linking_result, scope_text=scope_text)
        cid = linking_result["constraint_id"]
        if request["constraint_id"] != cid:
            raise LinkSelectionError("constraint_id", "request and linking result name different constraints")
        mention_id = request["mention_id"]
        mention = next((m for m in linking_result["mentions"] if m["mention_id"] == mention_id), None)
        if mention_id is not None and mention is None:
            raise LinkSelectionError("mention_id", f"{mention_id} is not a mention of {cid}")
        if mention_id is None:
            phrase = request.get("phrase")
            if not phrase or phrase not in scope_text:
                raise LinkSelectionError("phrase", "revision needs a mention or a written phrase")
            start = scope_text.index(phrase)
            span = {"start": start, "end": start + len(phrase)}
            mention = next((m for m in linking_result["mentions"] if m["span"] == span), None)
            if mention is None:
                number = max((int(m["mention_id"].rsplit("M", 1)[1])
                              for m in linking_result["mentions"]), default=0) + 1
                mention = {"mention_id": f"{cid}.M{number}", "text": phrase, "span": span,
                           "expected_kind": "UNKNOWN", "text_scope": "constraint", "scope_ref": cid}
            mention_id = mention["mention_id"]
        previous = next((link for link in linking_result["links"] if link["mention_id"] == mention_id), None)
        base = previous["revision"] if previous is not None else None
        if request.get("base_revision") != base:
            raise StaleLinkRevision("base_revision", f"expected active revision {base}")
        if request["link_id"] is not None and (previous is None or request["link_id"] != previous["link_id"]):
            raise LinkSelectionError("link_id", "request does not name the active link")
        previous_decision = next((d for d in linking_result["decisions"] if d["mention_id"] == mention_id), None)
        previous, previous_decision = copy.deepcopy(previous), copy.deepcopy(previous_decision)
        view = copy.deepcopy(mention)
        if request["needed_role"] in ("class", "property", "individual"):
            view["expected_kind"] = request["needed_role"].upper()
        ids = _RunIds(f"{self.execution_id}.{cid}.r{attempt}")
        nominated = request.get("nominated", [])
        context_uris = [*nominated, *([previous["uri"]] if previous and previous["uri"] else [])]
        # A revision's kind may be the reader's explicit needed_role, not the wording's guess: its exact channel stays
        # Kind-filtered; LinkRevision applies its own retrieval policy.
        combined, fusion = self.retrieve_with_order(view, ids=ids, context_uris=context_uris, across_kinds=False)
        # No channel offers a reserved term: the shape namespace is no vocabulary, whatever the ontology declares in it.
        combined = dataclasses.replace(combined, candidate_set={**combined.candidate_set, "candidates": [
            c for c in combined.candidate_set["candidates"] if not _reserved(c["uri"], shape_namespace)]})
        if fusion is not None:  # the revision's own retrieval order, without the reserved terms it did not offer
            fusion = {**fusion, "kept": [e for e in fusion["kept"] if not _reserved(e["uri"], shape_namespace)]}
        # The gate, before the model: a revision needs something the active decision did not have (section 13).
        eligibility = revision_eligibility(previous, previous_decision, mention, view, request["needed_role"],
                                           [c["uri"] for c in combined.candidate_set["candidates"]])
        if not eligibility["reasons"]:
            return LinkRevisionOutcome("NO_NEW_EVIDENCE", None, mention_id, previous, previous_decision, None, False,
                                       None, eligibility)
        store = {m["mention_id"]: copy.deepcopy(m) for m in linking_result["mentions"]}
        store[mention_id] = view
        revision = base + 1 if base is not None else 1
        execution = execute_link_mention(
            view, combined, scope_text=scope_text, model=self.linker_model,
            decision_id=f"D:link:{mention_id}#{revision}", revision=revision,
            supersedes=previous["link_id"] if previous else None, decision_method="linker_revision",
            revision_context=LinkerRevisionContext(
                previous["outcome"] if previous else None, previous["uri"] if previous else None,
                previous_decision["no_link_reason"] if previous_decision else None,
                request["needed_role"], request["detail"]),
            context_runtime=self._context_runtime(ConstraintLinkingInput(cid, scope_text),
                                                  MappingProxyType(store), ids=ids) if self.ontology_context else None)
        selection = execution.selection
        link, decision = selection.link, selection.decision
        if link["uri"] == (previous["uri"] if previous else None):
            return LinkRevisionOutcome("UNCHANGED", None, mention_id if previous else None, previous,
                                       previous_decision, None, False, decision["rationale"], eligibility)
        revised = copy.deepcopy(linking_result)
        persisted_mention = view if link["outcome"] == "linked" else mention
        mentions = {m["mention_id"]: m for m in revised["mentions"]}
        mentions[mention_id] = copy.deepcopy(persisted_mention)
        revised["mentions"] = sorted(mentions.values(), key=lambda m: (m["span"]["start"], m["span"]["end"]))
        for field, record in (("links", link), ("decisions", decision)):
            records = {r["mention_id"]: r for r in revised[field]}
            records[mention_id] = copy.deepcopy(record)
            revised[field] = [records[m["mention_id"]] for m in revised["mentions"]]
        # The revised mention's retrieval order is the revision's retrieval (it replaces the first pass's record; a
        # revision without hybrid retrieval drops it: no stale order is kept for a re-decided mention).
        orders = [r for r in revised.get("retrieval_order", []) if r["mention_id"] != mention_id]
        if fusion is not None:
            orders.append(retrieval_order_record(mention_id, fusion))
        position = {m["mention_id"]: n for n, m in enumerate(revised["mentions"])}
        revised.pop("retrieval_order", None)
        if orders:
            revised["retrieval_order"] = sorted(orders, key=lambda r: position[r["mention_id"]])
        evidence = {e["evidence_id"]: e for e in revised["evidence"]}
        for record in (*combined.evidence, *execution.additional_evidence):
            eid = record["evidence_id"]
            if eid in evidence and evidence[eid] != record:
                raise LinkSelectionError("evidence", f"{eid} names different evidence records")
            evidence[eid] = copy.deepcopy(record)
        revised["evidence"] = [evidence[eid] for eid in sorted(
            evidence, key=lambda eid: (eid.rsplit(":", 1)[0], int(eid.rsplit(":", 1)[1])))]
        validate_constraint_linking_result(revised, scope_text=scope_text)
        chosen = next((c for c in combined.candidate_set["candidates"] if c["uri"] == link["uri"]), None)
        # An exact name match is support of its own. A weak lexical signal is not: with no threshold (the default), the
        # top scores of any mention are candidates, so the choice still rests on the reader's nomination.
        nomination_driven = bool(chosen and link["uri"] in nominated and not any(
            s["method"] == "exact" for s in chosen["retrieval_evidence"]))
        return LinkRevisionOutcome("REVISED", revised, mention_id, previous, previous_decision,
                                   link["link_id"], nomination_driven, decision["rationale"], eligibility)

    def retrieve(self, mention, *, ids: Optional[_RunIds] = None, context_uris=(), across_kinds: bool = True
                 ) -> CombinedRetrieval:
        """``retrieve_with_order`` without the order (the candidates only)."""
        return self.retrieve_with_order(mention, ids=ids, context_uris=context_uris, across_kinds=across_kinds)[0]

    def retrieve_with_order(self, mention, *, ids: Optional[_RunIds] = None, context_uris=(),
                            across_kinds: bool = True) -> Tuple[CombinedRetrieval, Optional[Mapping]]:
        """One mention's candidates: exact, lexical and — when the run has an embedder — semantic retrieval,
        combined with any checked ``context_uris``. ``ids`` overrides the shared run allocator for revisions.
        ``across_kinds``: the exact channel offers exact names of any entity type (first-pass linking: the expected kind
        is the wording's guess); False keeps it kind-filtered (a revision, whose kind may be a requested role)."""
        resources, policy = self.resources, self.retrieval
        ids = ids if ids is not None else self._ids
        common = dict(new_evidence_id=ids.evidence, produced_by=dict(self._producer),
                      ontology_ref=self.ontology_ref["snapshot_id"])
        if resources.vector_index is not None:
            return self._retrieve_hybrid(mention, ids, common, context_uris, across_kinds)
        # no hybrid retrieval: no fused order (the CandidateSet is a set; the context approximates from evidence)
        # An exact name is offered whatever its type: the expected kind filters the lexical and semantic neighbours only.
        channels = [retrieve_exact_candidates(mention, resources.exact_index, across_kinds=across_kinds, **common),
                    retrieve_lexical_candidates(mention, resources.lexical_index, limit=policy.lexical_limit,
                                                min_score=policy.lexical_min_score,
                                                head_rescue=policy.lexical_head_rescue, **common)]
        if resources.semantic_index is not None:
            channels.append(retrieve_semantic_candidates(mention, resources.semantic_index,
                                                         resources.semantic_embedder, limit=policy.semantic_limit,
                                                         min_score=policy.semantic_min_score, **common))
        if context_uris:
            channels.append(self._context_candidates(mention, context_uris, ids))
        return combine_candidate_retrievals(channels), None

    def _retrieve_hybrid(self, mention, ids, common, context_uris, across_kinds) -> CombinedRetrieval:
        """exact (pinned), lexical and the three-representation semantic channel, membership by RRF
        (``retrieve_linker_candidates``); a failed query embedding raises (never a silent lexical-only run)."""
        from text2shacl.ontology.retrieval.hybrid import retrieve_linker_candidates
        resources = self.resources
        text = mention["text"]
        vector = resources.query_embedder.embed_queries([text])[0] if text.strip() else None
        found = retrieve_linker_candidates(
            mention, exact_index=resources.exact_index, lexical_index=resources.lexical_index,
            vector_index=resources.vector_index, query_vector=vector, policy=resources.hybrid,
            lexical_head_rescue=self.retrieval.lexical_head_rescue, across_kinds=across_kinds, **common)
        channels = [found.exact, found.lexical, found.semantic]
        if context_uris:
            channels.append(self._context_candidates(mention, context_uris, ids))
        self.fusion_log.append({"mention_id": mention["mention_id"], **found.fusion})
        return combine_candidate_retrievals(channels), found.fusion

    def _context_candidates(self, mention, uris, ids: _RunIds) -> ContextOperationRetrieval:
        candidates, evidence = [], []
        for uri in sorted(set(uris)):
            if uri not in self.resources.catalog or _reserved(uri):
                continue
            summary = self.resources.exact_index.entities[uri]
            if not kind_allows(mention["expected_kind"], summary.entity_types):
                continue
            eid = ids.evidence()
            evidence.append({
                "evidence_id": eid, "kind": "retrieval_signal", "dedupe_key": None, "fact_key": None,
                "ontology_ref": self.ontology_ref["snapshot_id"], "produced_by": dict(self._producer),
                "mention_id": mention["mention_id"], "uri": uri, "method": CONTEXT_OPERATION_METHOD,
                "method_version": "1", "score": None})
            candidates.append({
                "mention_id": mention["mention_id"], "uri": uri, "entity_types": list(summary.entity_types),
                "display": {"qname": summary.qname, "label": summary.label},
                "retrieval_evidence": [{"method": CONTEXT_OPERATION_METHOD, "method_version": "1", "score": None,
                                        "matched_text": None, "matched_source": None, "evidence_id": eid}]})
        return ContextOperationRetrieval(
            {"mention_id": mention["mention_id"], "methods_run": [{"method": CONTEXT_OPERATION_METHOD,
                                                                  "truncated": False}], "candidates": candidates},
            tuple(c["uri"] for c in candidates), tuple(evidence))

    def _context_runtime(self, linking_input: Optional[ConstraintLinkingInput],
                         store: Mapping[str, Any], *, ids: Optional[_RunIds] = None) -> LinkerContextRuntime:
        # None: a requirement-scoped decision (R.M<k>), whose context request names no constraint.
        resources = self.resources
        ids = ids if ids is not None else self._ids
        return LinkerContextRuntime(
            catalog=resources.catalog, registry=resources.registry, mentions=store,
            execution_id=ids.execution_id,
            constraint_id=linking_input.constraint_id if linking_input is not None else None,
            ontology_ref=dict(self.ontology_ref), budget=dict(CONTEXT_BUDGET), new_request_id=ids.request,
            new_evidence_id=ids.evidence if self.context_evidence else None,
            schema_reader=resources.schema_reader)


def build_constraint_linking_runner(ontology_graph: Graph, *, execution_id: str, ontology_ref: Mapping[str, Any],
                                    mention_model: MentionExtractorModel, linker_model: LinkerModel,
                                    retrieval: RetrievalPolicy, semantic_embedder: Optional[SemanticEmbedder] = None,
                                    ontology_context: bool = True, context_evidence: bool = True,
                                    registry: Optional[OperationRegistry] = None,
                                    vector_embedder: Optional[Any] = None,
                                    hybrid: Optional[Any] = None,
                                    ontology_store: Optional[Any] = None) -> OntologyLinkingRunner:
    """The run's runner: the catalog of ``ontology_graph`` (read, never changed), its exact and lexical
    indexes and, with ``semantic_embedder``, its semantic index — each built once, here.

    ``execution_id``: the run's id (no ``:`` or whitespace; it scopes evidence and context request ids).
    ``ontology_ref``: the ontology's reference ``{snapshot_id, filename, format}`` — given by the caller (no
    canonical ontology identity exists yet; lifecycle and caching will define one). ``mention_model`` and
    ``linker_model``: the two model roles, possibly one backend. ``retrieval``: the retention policy.
    ``semantic_embedder``: None for exact and lexical only. ``ontology_context``: whether the Linker may ask
    Ontology Context; ``context_evidence``: whether the context service records evidence (the run's
    allocator) — off, no id is invented. ``registry``: the operation registry (the packaged one by default).
    ``vector_embedder`` (``text2shacl.ontology.embeddings.embeddings.Embedder``): the semantic channel from the ontology's
    persistent vector index (``text2shacl.ontology.embeddings.vector_resources.shared_vector_index``: reused, or built on first use),
    with ``hybrid`` (``LinkerHybridPolicy``) deciding membership by RRF; not with ``semantic_embedder`` (the
    earlier in-run semantic index): one semantic channel per run."""
    if not isinstance(execution_id, str) or not _EXECUTION_ID.fullmatch(execution_id):
        raise ValueError(f"execution_id {execution_id!r} must be a non-empty string without ':' or whitespace")
    if not isinstance(ontology_ref, Mapping) or set(ontology_ref) != {"snapshot_id", "filename", "format"} \
            or not isinstance(ontology_ref["snapshot_id"], str) or not ontology_ref["snapshot_id"].strip():
        raise ValueError("ontology_ref must be {snapshot_id, filename, format} with a non-empty snapshot_id")
    if not isinstance(retrieval, RetrievalPolicy):
        raise TypeError("retrieval must be a RetrievalPolicy")
    # The catalog and its exact / lexical indexes are shared, read-only, per ontology content
    # (``text2shacl.ontology.resources``); built here only the first time (or for an untagged graph).
    if vector_embedder is not None and semantic_embedder is not None:
        raise ValueError("give vector_embedder or semantic_embedder, not both (one semantic channel per run)")
    vector_index = None
    if vector_embedder is not None:
        from text2shacl.ontology.embeddings.vector_resources import shared_vector_index
        from text2shacl.ontology.retrieval.hybrid import LinkerHybridPolicy
        # ontology_store: an execution's store binding; None keeps the default store.
        vector_index = shared_vector_index(ontology_graph, vector_embedder,
                                           **({"binding": ontology_store} if ontology_store is not None else {}))
        hybrid = hybrid if hybrid is not None else LinkerHybridPolicy()
    # (module-level builders, looked up at call time: a test may count them)
    catalog = shared_resource(ontology_graph, "catalog", lambda: build_ontology_catalog(ontology_graph))
    resources = LinkingRunResources(
        catalog=catalog, exact_index=shared_resource(ontology_graph, "exact_index", lambda: build_exact_index(catalog)),
        lexical_index=shared_resource(ontology_graph, "lexical_index", lambda: build_lexical_index(catalog)),
        semantic_index=build_semantic_index(catalog, semantic_embedder) if semantic_embedder is not None else None,
        semantic_embedder=semantic_embedder, registry=registry or default_operation_registry(),
        schema_reader=OntologySchemaReader(ontology_graph, catalog), vector_index=vector_index,
        query_embedder=vector_embedder if vector_index is not None else None,
        hybrid=hybrid if vector_index is not None else None)
    return OntologyLinkingRunner(resources, execution_id=execution_id, ontology_ref=ontology_ref,
                                 mention_model=mention_model, linker_model=linker_model, retrieval=retrieval,
                                 ontology_context=ontology_context, context_evidence=context_evidence)

