"""The mutations: each reintroduces one way the Critic could drift from implementation review into upstream
interpretation (or one way deterministic precedence could weaken), and ``test_critic_implementation_fidelity`` must catch it — a check of
the named groups fails (or a group cannot run) while it is applied.

    MUTATIONS = [(name, groups, patch_factory),...]   # patch_factory() -> a context manager

Test-side only: production never reads this module. Every patch is undone on exit.
"""

import contextlib
import re
from unittest import mock

import text2shacl.generation.critic.agent as critic_module
import text2shacl.generation.validation.validator as validator_module
import text2shacl.generation.critic.validation as cv
import text2shacl.understanding.grounding.grounder as grounder
from text2shacl.generation.direct_sparql.synthesis import Preflight
from text2shacl.workflows.state import DATATYPE_IRIS

ConstraintCriticAgent = critic_module.ConstraintCriticAgent
ORIGINAL = {name: getattr(cv, name) for name in ("is_approved", "not_applicable_reason", "correction_eligibility",
                                                 "finding_scope_problems")}
ORIGINAL_CALL, ORIGINAL_INPUTS = ConstraintCriticAgent.__call__, ConstraintCriticAgent._inputs
ORIGINAL_READ = Preflight.read
IR_MODES = ("COMPILED_CORE", "COMPILED_SPARQL")


def attr(target, name, value):
    return lambda: mock.patch.object(target, name, value)


def both(name, value):
    """A critic_validation function replaced where the tests call it AND where the critic agent imported it."""
    def patch():
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(cv, name, value))
        if hasattr(critic_module, name):
            stack.enter_context(mock.patch.object(critic_module, name, value))
        return stack
    return patch


def several(*factories):
    @contextlib.contextmanager
    def patch():
        with contextlib.ExitStack() as stack:
            for factory in factories:
                stack.enter_context(factory())
            yield
    return patch


# --- the mutated behaviours ---------------------------------------------------------------------------------------------

def nl_over_ir(validation, critique=None):  # 1: a Critic's NL complaint withdraws a structured approval
    if (validation or {}).get("generation_mode") in IR_MODES and (critique or {}).get("status") == "REJECTED":
        return False
    return ORIGINAL["is_approved"](validation, critique)


def scope_without(*drop, everything_mismatch=False, allow_context=False):
    def mutated(item, evidence, target, implemented_target):
        if allow_context:
            evidence = type("E", (), {**vars(evidence), "authorized": evidence.authorized | set(evidence.kinds)})()
        problems = ORIGINAL["finding_scope_problems"](item, evidence, target, implemented_target)
        problems = [p for p in problems if not any(word in p[1] for word in drop)]
        if everything_mismatch and item["verdict"] == "MISMATCH":
            problems.append((cv.OUT_OF_SCOPE, "every mismatch is out of scope"))
        return problems
    return mutated


def critic_runs_for(mode):
    def mutated(validation):
        if validation.get("generation_mode") == mode and validation.get("status") in ("VALID", "VALID_WITH_WARNINGS"):
            return None
        return ORIGINAL["not_applicable_reason"](validation)
    return mutated


def approval_overrides_validation(validation, critique=None):  # 9
    return (critique or {}).get("status") == "APPROVED" or ORIGINAL["is_approved"](validation, critique)


def direct_ignores_validation(validation, critique=None):  # 23
    if (validation or {}).get("generation_mode") == "SYNTHESIZED_FROM_REQUIREMENT":
        return (critique or {}).get("status") == "APPROVED"
    return ORIGINAL["is_approved"](validation, critique)


def structured_corrected_by_critic(validation, critique=None):  # 10
    if (validation or {}).get("generation_mode") in IR_MODES and (critique or {}).get("status") == "REJECTED":
        return "FROM_REQUIREMENT", "semantic_mismatch"
    return ORIGINAL["correction_eligibility"](validation, critique)


def invalid_output_correctable(validation, critique=None):  # 18
    if (critique or {}).get("category") == "CRITIC_OUTPUT_INVALID" and validation.get("status") != "INVALID":
        return "FROM_REQUIREMENT", "semantic_mismatch"
    return ORIGINAL["correction_eligibility"](validation, critique)


def foreign_reply_accepted(self, data):  # 19
    if isinstance(data, dict) and data.get("constraint_id") != self.constraint_id:
        data = {**data, "constraint_id": self.constraint_id}
    return ORIGINAL_READ(self, data)


def siblings_as_authority(self, state, constraint_id):  # 21
    found = ORIGINAL_INPUTS(self, state, constraint_id)
    if found is None:
        return None
    texts = " ".join(c["text"] for c in state.get("constraints") or [])
    return [found[0], {**found[1], "text": texts}, *found[2:]]


def writes_review(self, state):  # 24
    update = ORIGINAL_CALL(self, state)
    rejected = [c for c in update.get("constraint_critiques") or [] if c["status"] == "REJECTED"]
    return {**update, "semantic_reviews": [{"kind": "INTERPRETATION", "constraint_id": c["constraint_id"]}
                                           for c in rejected]} if rejected else update


def writes_status(self, state):  # 25
    update = ORIGINAL_CALL(self, state)
    return {**update, "product_status": "REVIEW_REQUIRED"} if update.get("constraint_critiques") else update


def stale_six(prompt_too=False):  # 14
    six = frozenset(DATATYPE_IRIS.values())
    return several(attr(cv, "CASE_DATATYPES", six), attr(critic_module, "CASE_DATATYPES", six),
                   attr(cv, "_CASE_DATATYPE_NAMES", dict(DATATYPE_IRIS)))


def never_matches():
    return re.compile(r"(?!x)x")


MUTATIONS = [
    ("1 NL complaint withdraws a structured approval (NL over IR)", "B", both("is_approved", nl_over_ir)),
    ("2 the Critic can ask for another target", "G", attr(cv, "finding_scope_problems",
                                                          scope_without("re-select the target"))),
    ("3 a finding may propose an unauthorized domain IRI", "G", attr(cv, "finding_scope_problems",
                                                                    scope_without("no authorized term"))),
    ("4 a finding may relink a property (any IRI in PATHS)", "G", attr(cv, "detail_iris", lambda text: [])),
    ("5 a finding may reconsider the route", "G", attr(cv, "_ROUTE_DECISION", never_matches())),
    ("6 a model Critic runs on COMPILED_CORE", "A", both("not_applicable_reason", critic_runs_for("COMPILED_CORE"))),
    ("7 a model Critic runs on COMPILED_SPARQL", "A",
     both("not_applicable_reason", critic_runs_for("COMPILED_SPARQL"))),
    ("9 a Critic PASS overrides a deterministic failure", "B J", both("is_approved", approval_overrides_validation)),
    ("10 a Critic complaint re-routes a structured artifact to correction", "B",
     both("correction_eligibility", structured_corrected_by_critic)),
    # SO-R: 11 was the Oracle made blind (its cases all agreeing); the accidental R=A artifact is now caught
    # by exact regeneration from I, so 11 makes that comparison blind. 12/13 (the runtime divergence gate) were
    # Oracle-only and are retired with it.
    ("11 the compiled artifact not compared with I's regeneration (accidental R=A accepted)", "B",
     attr(validator_module, "isomorphic", lambda first, second: True)),
    ("14 the Critic's cases know only the six historical datatypes", "D", stale_six()),
    ("15 the existential case admitted as Direct", "H",
     attr(grounder, "direct_admission_problem", lambda *args, **kwargs: None)),
    ("16 a valid Direct PASS is rejected", "I",
     attr(critic_module, "decide_critique", lambda reviews, cases, results: ("REJECTED", "SEMANTIC_MISMATCH",
                                                                             "mismatching_axes", "mutated"))),
    ("17 a valid Direct defect finding is rejected", "G I",
     attr(cv, "finding_scope_problems", scope_without(everything_mismatch=True))),
    ("18 malformed Critic output reaches the Corrector", "L", both("correction_eligibility",
                                                                   invalid_output_correctable)),
    ("19 a Critic reply about another constraint is accepted", "L", attr(Preflight, "read", foreign_reply_accepted)),
    ("20 a finding may carry a replacement artifact", "G", attr(cv, "_REPLACEMENT", never_matches())),
    ("21 unrelated sibling text becomes the Critic's requirement", "E",
     attr(ConstraintCriticAgent, "_inputs", siblings_as_authority)),
    ("22 a context entity becomes an admissible term in a finding", "G",
     attr(cv, "finding_scope_problems", scope_without(allow_context=True))),
    ("23 Critic approval alone approves a Direct artifact (no deterministic validation)", "J",
     both("is_approved", direct_ignores_validation)),
    ("24 a Critic rejection writes a REVIEW", "J", attr(ConstraintCriticAgent, "__call__", writes_review)),
    ("25 a Critic outcome sets a product status", "J", attr(ConstraintCriticAgent, "__call__", writes_status)),
    # architecture-specific
    ("26 the Critic's admission gate ignored", "H", attr(ConstraintCriticAgent, "_unadmitted", lambda self, i: None)),
    ("27 the admitted Direct contract left out of the payload", "E",
     attr(critic_module, "admitted_direct_contract", lambda grounding: None)),
    ("28 no review scope in the critique's provenance", "K",
     attr(critic_module, "review_scope", lambda validation, direct, grounding: {})),
    ("29 the Critic's case execution excuses a mismatch", "I",
     attr(critic_module, "execute_critic_cases",
          lambda cases, graph, target, ns: [{**r, "passed": True} for r in cv.execute_critic_cases(cases, graph,
                                                                                                     target, ns)])),
]


def run(groups, checks, quiet):
    """Each mutation applied in turn: its groups run quietly; it is caught when one of their checks fails (or a group
    raises). The checks it adds are removed: only the verdict is reported."""
    for name, letters, factory in MUTATIONS:
        names = letters.split()
        start = len(checks)
        quiet[0] = True
        crashed = False
        try:
            with factory():
                for letter in names:
                    try:
                        groups[letter]()
                    except Exception:  # noqa: BLE001 — a group that cannot run under the mutation caught it
                        crashed = True
        finally:
            quiet[0] = False
        caught = crashed or not all(checks[start:])
        del checks[start:]
        yield name, names, caught
