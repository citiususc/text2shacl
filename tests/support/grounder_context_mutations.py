"""The mutations: each one reintroduces a context-authority, looping or staleness regression at one production
point, and ``test_grounder_context_before_gap`` must catch it (a check of the named groups fails while it is applied).

    MUTATIONS = [(name, groups, patch_factory),...]   # patch_factory() -> a context manager

Test-side only: production never reads this module. Every patch is undone on exit.
"""

import contextlib
import re
from unittest import mock

import text2shacl.understanding.grounding.grounder as grounder
from text2shacl.workflows.full import workflow as system_module
from text2shacl.understanding.grounding import node as agent_module
from text2shacl.understanding.context import expansion as context_expansion
from text2shacl.workflows.full.workflow import FullWorkflowConfig

G = grounder._Reader
ORIGINAL_TERM = G.term
ORIGINAL_RETRIEVAL = G.retrieval
ORIGINAL_FACT_IDS = G.fact_ids
ORIGINAL_EXPAND = system_module.expand_context
ORIGINAL_INVALIDATED = system_module._invalidated
ORIGINAL_CALL = agent_module.SemanticGrounderAgent.__call__
ORIGINAL_CONTEXT_USE = context_expansion.context_use
ORIGINAL_LINK_CHANGED = system_module.FullWorkflow._link_changed
ORIGINAL_ROUNDS = FullWorkflowConfig.rounds


def attr(target, name, value):
    return lambda: mock.patch.object(target, name, value)


def several(*factories):
    @contextlib.contextmanager
    def patch():
        with contextlib.ExitStack() as stack:
            for factory in factories:
                stack.enter_context(factory())
            yield
    return patch


# 1. context URI -> condition term: an evidence ref (X<n>) or URI read as an authorized term.
def _term_accepting_evidence(self, ref, where):
    if isinstance(ref, str) and ref in self.evidence_refs:
        entity = self.evidence_refs[ref]
        return grounder._Term(ref, entity["iri"], (), (), (), (), entity["kind"])
    return ORIGINAL_TERM(self, ref, where)


# 3. the domain class (the focus, authorized as the focus only) accepted as a condition class.
def _term_focus_as_condition(self, ref, where):
    if isinstance(ref, str) and ref in self.terms and not self.terms[ref].condition:
        return self.terms[ref]
    return ORIGINAL_TERM(self, ref, where)


# 7. a search for a term the Grounder lacks becomes a retrieval (the pre-free search): any question accepted.
def _retrieval_any_question(self, data):
    if data.get("question") not in grounder.CONTEXT_QUESTIONS:
        data = {**data, "question": "RELATION_BETWEEN_TERMS" if len(data.get("term_refs") or []) > 1 else "HIERARCHY"}
    return ORIGINAL_RETRIEVAL(self, data)


# 16. an evidence-only X ref may be the subject of a question (a search around a neighbour).
def _retrieval_x_refs(self, data):
    refs = data.get("term_refs") or []
    if any(r in self.evidence_refs for r in refs) and data.get("question") in grounder.CONTEXT_QUESTIONS:
        iris = [self.terms[r].uri if r in self.terms else self.evidence_refs[r]["iri"] for r in refs]
        needs = ["PROPERTY_SCHEMA"]
        return self.outcome("RETRIEVE_MORE_CONTEXT", retrieval={
            "constraint_id": self.constraint["constraint_id"], "additional_anchor_iris": iris,
            "requested_max_hops": 1, "reason_code": "missing_type_context", "context_needs": needs,
            "context_profiles": list(self.registry.context_profiles_for_needs(needs)), "detail": data.get("detail"),
            "question": data["question"]})
    return ORIGINAL_RETRIEVAL(self, data)


# 12. a fact id not in the input accepted.
def _fact_ids_any(self, data, where):
    value = data.get("fact_ids")
    return list(dict.fromkeys(value)) if isinstance(value, list) else []


# 5. no new evidence never reported: the loop keeps asking.
def _expand_always_new(*args, **kwargs):
    context, expansion = ORIGINAL_EXPAND(*args, **kwargs)
    context["expansions"][-1]["no_new_evidence"] = False
    return context, {**expansion, "no_new_evidence": False}


# 4. a repeated request is never noticed (every fingerprint unique).
_COUNTER = [0]


def _fingerprint_unique(request):
    _COUNTER[0] += 1
    return f"unique-{_COUNTER[0]}"


# 6. the configured round budget ignored.
def _rounds_unbounded(self):
    return {stage: 5 for stage in ORIGINAL_ROUNDS(self)}


# 9 / 10. invalidation keeps the constraint's context (and its loop bookkeeping).
def _invalidated_keeps_context(state, cids, last):
    update = ORIGINAL_INVALIDATED(state, cids, last)
    for key in ("ontology_contexts", "context_rounds", "context_request_fingerprints", "context_final_attempts"):
        if key in update and state.get(key) is not None:
            update[key] = state[key]
    return update


# 9b / 10b. the grounder's backstop: a context retrieved from other anchors accepted.
def _call_accepting_stale(self, state):
    contexts = state.get("ontology_contexts") or []
    if contexts and state.get("ontology_linking_results") and state.get("ontology_target_selections"):
        from text2shacl.understanding.grounding.factory import retrieval_anchors
        try:
            _, _, anchors = retrieval_anchors(state["constraints"][0], state["ontology_linking_results"][0],
                                              state["ontology_target_selections"][0], self.runner.configured_terms)
            state = {**state, "ontology_contexts": [{**contexts[0], "retrieval_anchors": anchors}]}
        except Exception:  # noqa: BLE001 — the original call reports it
            pass
    return ORIGINAL_CALL(self, state)


# 11. a link change invalidates every constraint's context, not only the one that rests on it.
def _link_changed_everywhere(self, state, cid, revised, **kwargs):
    update = ORIGINAL_LINK_CHANGED(self, state, cid, revised, **kwargs)
    others = [c["constraint_id"] for c in state.get("ontology_contexts") or [] if c["constraint_id"] != cid]
    update.update(ORIGINAL_INVALIDATED({**state, **update}, others,
                                       system_module._PIPELINE_RECORDS.index("ontology_target_selection_errors")))
    return update


# 13. the decision's use of expansion facts not recorded.
def _context_use_blind(outcome, context):
    use = ORIGINAL_CONTEXT_USE(outcome, context)
    if use is None:
        return None
    return {**use, "cited_fact_ids": [], "material": False,
            "expansions": [{**e, "cited_fact_ids": []} for e in use["expansions"]]}


# 15. a useful targeted request blocked (TERM_ROLE / DOMAIN_RANGE always refused).
def _retrieval_blocking(self, data):
    if data.get("question") in ("TERM_ROLE", "DOMAIN_RANGE"):
        raise grounder._Invalid("inadmissible_outcome", "blocked")
    return ORIGINAL_RETRIEVAL(self, data)


# --- the on-demand consultation -----------------------------------------------------------------

from text2shacl.understanding.context import consultation as consultation_module# noqa: E402

ORIGINAL_REF = consultation_module.Consultation._ref
ORIGINAL_READ_REQUEST = consultation_module.Consultation.read_request
ORIGINAL_PROBLEM = grounder.consultation_problem
ORIGINAL_QUESTION_PROBLEM = grounder.question_problem
ORIGINAL_ADMIT = G.admit_consultation
ORIGINAL_ADMIT_DIRECT = G.admit_direct
ORIGINAL_INIT = G.__init__


def _ref_any_text(self, value, key, used):
    return value if isinstance(value, str) and value not in self.refs else ORIGINAL_REF(self, value, key, used)


def _ref_any_iri(self, value, key, used):
    return value if isinstance(value, str) and value.startswith("http") else ORIGINAL_REF(self, value, key, used)


def _problem_ignoring_evidence(request_type, refs, terms):
    return ORIGINAL_PROBLEM(request_type, [r for r in refs if r in terms], terms)


def _read_request_with_purpose(self, value, **kwargs):
    call = ORIGINAL_READ_REQUEST(self, value, **kwargs)
    found = re.findall(r"https?://\S+", str(value.get("purpose") or ""))
    for name, parameter in call.parameters.items():
        if isinstance(parameter, list) and found:
            call.parameters[name] = [*parameter, *found]
            break
    return call


class _Permissive(dict):
    def __contains__(self, key):
        return True

    def __getitem__(self, key):
        return dict.get(self, key) or {"iri": f"http://example.org/discovered/{key}"}


def _init_permissive(self, *args, **kwargs):
    ORIGINAL_INIT(self, *args, **kwargs)
    self.evidence_refs = _Permissive(self.evidence_refs)


def _direct_needs_a_query(self, *args, **kwargs):
    raise grounder._Invalid("inadmissible_outcome", "consult the ontology first")


def _question_relation_broken(question, terms):
    return "broken" if question == "RELATION_BETWEEN_TERMS" else ORIGINAL_QUESTION_PROBLEM(question, terms)


def _admit_rejects_all(self, call):
    raise grounder.ContextRequestRejected("rejected")


def _without(text, *fragments):
    for fragment in fragments:
        text = re.sub(re.escape(fragment), "", text)
    return text


MUTATIONS = [
    # 1 and 3 need both authority layers broken: the reader's ref resolution (``term``) and the final check of every
    # URI of the materialized meaning (``unauthorized_terms``). Either layer alone still refuses (defence in depth:
    # the single-layer mutants are equivalent, listed below as such and required to be caught by the other layer).
    ("1 an evidence ref (X<n>) becomes an authorized condition term", "BN", several(
        attr(G, "term", _term_accepting_evidence), attr(grounder, "unauthorized_terms", lambda *a, **k: []))),
    ("2 a range adds a datatype the text does not state (the property's own name counts as one)", "N",
     attr(G, "value_type_stated", G.locally)),
    ("3 the domain class (the focus) becomes a condition class", "BN", several(
        attr(G, "term", _term_focus_as_condition), attr(grounder, "unauthorized_terms", lambda *a, **k: []))),
    ("4 the same retrieval request loops (repeats never noticed)", "D", attr(system_module, "_fingerprint",
                                                                           _fingerprint_unique)),
    ("5 no new evidence still lets the Grounder ask again", "D", attr(system_module, "expand_context",
                                                                     _expand_always_new)),
    ("6 the context round budget ignored", "D", attr(FullWorkflowConfig, "rounds", _rounds_unbounded)),
    ("7 a missing term becomes a retrieval instead of a GAP (any question accepted)", "C",
     attr(G, "retrieval", _retrieval_any_question)),
    ("8 the prompt no longer reserves retrieval for answerable questions (DIRECT / NO_CONSTRAINT / missing terms)",
     "P", attr(grounder, "SEMANTIC_GROUNDER_INSTRUCTIONS", _without(
         grounder.SEMANTIC_GROUNDER_INSTRUCTIONS, "Never for something the constraint cannot express "
         "(DIRECT_SYNTHESIS_REQUIRED) or a\n  pure permission (NO_CONSTRAINT), "))),
    ("9 stale context survives a local link revision (invalidation)", "E", attr(system_module, "_invalidated",
                                                                               _invalidated_keeps_context)),
    ("9b stale context accepted by the grounder (backstop)", "E", attr(agent_module.SemanticGrounderAgent, "__call__",
                                                                      _call_accepting_stale)),
    ("10 stale target / scope context survives (invalidation and backstop)", "E", several(
        attr(system_module, "_invalidated", _invalidated_keeps_context),
        attr(agent_module.SemanticGrounderAgent, "__call__", _call_accepting_stale))),
    ("11 an unrelated link invalidates this constraint's context", "E", attr(
        system_module.FullWorkflow, "_link_changed", _link_changed_everywhere)),
    ("12 a fact id not in the input is accepted", "P", attr(G, "fact_ids", _fact_ids_any)),
    ("13 expansion evidence used, provenance omitted", "P", several(
        attr(context_expansion, "context_use", _context_use_blind),
        attr(agent_module, "context_use", _context_use_blind))),
    ("14 a generic unbounded request accepted (no term limit)", "P", attr(grounder, "MAX_QUESTION_TERMS", 100)),
    ("15 a useful targeted request blocked", "A", attr(G, "retrieval", _retrieval_blocking)),
    ("16 an evidence-only X ref as the subject of a question", "CP", attr(G, "retrieval", _retrieval_x_refs)),
    ("17 a TERM_ROLE the input already answers is asked anyway", "P", attr(grounder, "_role_known",
                                                                           lambda term: False)),
    # The on-demand consultation (the follow-up's).
    ("Q1 a raw phrase accepted as a query anchor", "Q", attr(consultation_module.Consultation, "_ref",
                                                             _ref_any_text)),
    ("Q2 a raw URI accepted as a query anchor", "Q", attr(consultation_module.Consultation, "_ref", _ref_any_iri)),
    ("Q3 an evidence-only X ref accepted as a query anchor", "Q", attr(grounder, "consultation_problem",
                                                                       _problem_ignoring_evidence)),
    ("Q4 a missing-term lookup (an open neighbourhood search) succeeds", "Q", attr(
        grounder, "CONSULTATION_QUESTIONS", {**grounder.CONSULTATION_QUESTIONS, "get_neighborhood": "HIERARCHY"})),
    ("Q5 a query's result URI becomes condition-authorized (both authority layers)", "Q", several(
        attr(G, "term", lambda self, ref, where: grounder._Term(ref, ref, (), (), ("class",), (), "Class")
             if isinstance(ref, str) and ref.startswith("http") else ORIGINAL_TERM(self, ref, where)),
        attr(grounder, "unauthorized_terms", lambda *a, **k: []))),
    ("Q6 purpose silently creates an anchor", "Q", attr(consultation_module.Consultation, "read_request",
                                                        _read_request_with_purpose)),
    ("Q7 a query's result reaches the Linker as a nomination", "Q", attr(G, "__init__", _init_permissive)),
    ("Q8 a wrong active link is queried as the property it is not (role check gone)", "Q", attr(
        grounder, "question_problem", lambda question, terms: None if question == "DOMAIN_RANGE"
        else ORIGINAL_QUESTION_PROBLEM(question, terms))),
    ("Q9 a missing literal is taken from elsewhere than the constraint's words", "Q", attr(
        grounder, "_value_written", lambda *a, **k: True)),
    ("Q10 unsupported semantics made to depend on a query (DIRECT refused without one)", "Q", attr(
        G, "admit_direct", _direct_needs_a_query)),
    ("Q11 an authorized bounded query rejected", "Q", attr(G, "admit_consultation", _admit_rejects_all)),
    ("Q12 the relation query between two authorized terms broken", "Q", attr(grounder, "question_problem",
                                                                            _question_relation_broken)),
    ("Q13 the call record loses its question and anchors", "Q", attr(G, "admit_consultation",
                                                                     lambda self, call: (ORIGINAL_ADMIT(self, call),
                                                                                         {})[1])),
]
