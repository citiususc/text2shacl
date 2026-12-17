"""the best-effort choice may abstain (prompt /2).

(section G) and
``text2shacl.understanding.linking.decision.best_effort_link``. With two or more offered candidates and a model, the model chooses one by ref
or abstains (``{"candidate_ref": null, "rationale":...}``). An abstention binds nothing: ``LinkSelectionError``, the
gap stays open (R1 -> R3/R4), and it is never retried nor replaced by the ranking. An unusable reply (bad JSON, unknown
ref, a null ref without a rationale, extra keys) or a failed call is an operational outcome, not a judgment: the
deterministic order stands, as before (on the normal path every offered candidate has evidence of meaning). A single
offered candidate is bound without a choice call.

    python tests/integration/workflows/test_best_effort_abstention.py

``TEXT2SHACL_SRC`` (optional) points the imports at another source tree (the mutation runner uses it).
"""
from tests.support.paths import ROOT as TEST_ROOT

import json
import logging
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("TEXT2SHACL_SRC") or os.path.join(str(TEST_ROOT), "src"))

from text2shacl.understanding.linking import decision as L# noqa: E402
from text2shacl.understanding.linking.decision import LinkSelectionError  # noqa: E402
from tests.integration.workflows.test_best_effort_evidence import EX, LIB, graph, link_of, mid_of, no_link_result, run  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


class Scripted:
    """A choice model: ``reply`` is a callable of the offered candidates (``[{ref, uri, label}]``) -> raw text, or an
    exception to raise. Records every request."""

    def __init__(self, reply):
        self.reply, self.requests = reply, []

    def invoke(self, messages):
        self.requests.append(messages)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply(json.loads(messages[1]["content"])["candidates"])


def ref_of(uri):
    return lambda cands: json.dumps({"candidate_ref": next(c["ref"] for c in cands if c["uri"] == uri),
                                     "rationale": "scripted"})


ABSTAIN = lambda cands: json.dumps({"candidate_ref": None, "rationale": "none of them means a contact"})  # noqa: E731
TEXT = "Every Book must have an emergency contact."
TWO = [EX + "contactEmail", EX + "contactPhone"]  # both nominated: two candidates with evidence of meaning


def fixture():
    return no_link_result("C1", TEXT, "emergency contact", "PROPERTY", [], ("Book", EX + "Book", "CLASS"))


def attempt(model, nominated=TWO, require=True):
    r = fixture()
    return r, run(r, TEXT, "emergency contact", "property", graph(LIB), nominated=nominated,
                  target={"kind": "CLASS", "uri": EX + "Book"}, model=model, require=require)


def refusal(fn):
    try:
        fn()
    except LinkSelectionError as exc:
        return str(exc)
    return None


def contract_cases():
    check("prompt /2 is the choice prompt's identity", L.BEST_EFFORT_CHOICE_PROMPT_VERSION
          == "best-effort-link-choice-prompt/2")
    model = Scripted(ref_of(EX + "contactPhone"))
    r, (revised, uri, source) = attempt(model)
    system = model.requests[0][0]["content"]
    check("the model is offered abstention explicitly ('candidate_ref':null) and told what is no match",
          system == L.BEST_EFFORT_CHOICE_INSTRUCTIONS and '{"candidate_ref":null' in system
          and "no match" in system)
    check("valid selection: the chosen evidenced candidate is bound, source MODEL_INFERENCE",
          uri == EX + "contactPhone" and source == "MODEL_INFERENCE"
          and link_of(revised, mid_of(r, "emergency contact"))["uri"] == EX + "contactPhone")
    model = Scripted(ABSTAIN)
    message = refusal(lambda: attempt(model))
    check("valid abstention: LinkSelectionError, nothing bound, the gap stays open",
          message is not None and "abstained" in message and "gap stays open" in message)
    check("  ... asked once: an abstention is never retried until something is selected", len(model.requests) == 1)
    r = fixture()
    before = json.dumps(r, sort_keys=True)
    try:
        run(r, TEXT, "emergency contact", "property", graph(LIB), nominated=TWO, model=Scripted(ABSTAIN),
            target={"kind": "CLASS", "uri": EX + "Book"})
    except LinkSelectionError:
        pass
    check("  ... the linking result is untouched (the mention stays no_link)", json.dumps(r, sort_keys=True) == before
          and link_of(r, mid_of(r, "emergency contact"))["outcome"] == "no_link")
    check("abstention also holds without require_evidence (a model never forces a ranked term)",
          refusal(lambda: attempt(Scripted(ABSTAIN), nominated=(), require=False)) is not None)


def operational_cases():
    for name, reply in [("bad JSON", lambda c: "no idea"),
                        ("unknown ref", lambda c: json.dumps({"candidate_ref": "K9", "rationale": "x"})),
                        ("null ref without a rationale", lambda c: json.dumps({"candidate_ref": None, "rationale": ""})),
                        ("null ref with extra keys", lambda c: json.dumps({"candidate_ref": None, "rationale": "x",
                                                                          "confidence": 0.1})),
                        ("provider failure", RuntimeError("503"))]:
        _, (_, uri, source) = attempt(Scripted(reply))
        check(f"{name}: an operational outcome, not an abstention -> the deterministic order stands "
              "(the first evidenced candidate, nominated first)", uri == EX + "contactEmail"
              and source != "MODEL_INFERENCE")
    model = Scripted(ABSTAIN)
    _, (_, uri, _) = attempt(model, nominated=[EX + "contactEmail"])
    check("a single evidenced candidate is bound without a choice call (abstention is not asked)",
          uri == EX + "contactEmail" and model.requests == [])
    check("no candidate with evidence: refused before any call (unchanged)",
          refusal(lambda: attempt(Scripted(ref_of(EX + "contactEmail")), nominated=())) is not None)


def pipeline_cases():
    """R1 end to end (scripted models): an abstention leaves the gap open (no BEST_EFFORT_TERM), a selection binds."""
    import tests.integration.workflows.test_semantic_completion_pipeline as p
    from tests.support.workflow import Run

    def execute(model):
        r = Run(p.book(TEXT, ("emergency contact", "PROPERTY", None, ())), ontology=p.EXTRA,
                grounder=[p.nominating("C1.M2", p.EX + "contactEmail", p.EX + "contactPhone"), p.has_property])
        linker = r.models["ontology_linker"]

        class Linker:  # the run's Linker model answers the Linker; the choice prompt goes to ``model``
            calls = linker.calls
            replies = linker.replies

            def invoke(self, messages):
                if messages[0]["content"] == L.BEST_EFFORT_CHOICE_INSTRUCTIONS:
                    return model.invoke(messages)
                return linker.invoke(messages)

        r.models["ontology_linker"] = Linker()
        return p.execute(r)

    try:
        abstainer = Scripted(ABSTAIN)
        run_abstain = execute(abstainer)
    except Exception as exc:  # noqa: BLE001 - the harness shape is reported, never swallowed silently
        check(f"pipeline harness accepts a completion choice model ({type(exc).__name__}: {exc})", False)
        return
    origins = [a["basis"]["origin"] for a in p.assumptions(run_abstain, "TERM")]
    check("pipeline: abstention -> no BEST_EFFORT_TERM; completion_gap_unresolved on the trace; result not READY",
          "BEST_EFFORT_TERM" not in origins and run_abstain.result.status != "READY"
          and any(e["outcome"] == "completion_gap_unresolved" for e in run_abstain.state["execution_trace"]))
    check("  ... the choice model was asked once and abstained", len(abstainer.requests) == 1)
    run_select = execute(Scripted(ref_of(p.EX + "contactPhone")))
    term = p.assumptions(run_select, "TERM")
    check("pipeline: a selection among nominated terms -> BEST_EFFORT_TERM MODEL_INFERENCE on that term",
          [a["basis"]["origin"] for a in term][:1] == ["BEST_EFFORT_TERM"]
          and term[0]["decision"]["term"]["iri"] == p.EX + "contactPhone" and term[0]["source"] == "MODEL_INFERENCE")


def main():
    logging.disable(logging.CRITICAL)
    contract_cases()
    operational_cases()
    pipeline_cases()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
