"""Maintained behaviour (/documented decisions of class A: keep the behaviour, characterize it).

Each decision is pinned here where the existing suites left a gap. The suites that already characterize it are
listed in ``EXISTING_COVERAGE``, and this file checks that those checks still exist.
Offline: fake models, fake embeddings, a temporary store and cache. No provider, no network.

    python tests/architecture/test_maintained_decisions.py
"""
from tests.support.paths import ROOT as TEST_ROOT
import ast
import hashlib
import inspect
import os
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = TEST_ROOT
sys.dont_write_bytecode = True
_SANDBOX = tempfile.TemporaryDirectory(prefix="text2shacl-maintained-")
BASE = Path(_SANDBOX.name)
os.environ["TEXT2SHACL_ONTOLOGY_STORE"] = str(BASE / "store")
os.environ["TEXT2SHACL_EMBEDDING_CACHE"] = str(BASE / "cache")
os.environ["TEXT2SHACL_PROVIDER_STATE_DIR"] = str(BASE / "provider_state")
os.environ["TEXT2SHACL_ONTOLOGY_EMBEDDINGS"] = "off"

import numpy as np  # noqa: E402

CHECKS = []


def check(name, condition):
    good = bool(condition)
    CHECKS.append(good)
    print(("ok   " if good else "FAIL ") + name, flush=True)
    return good


def raises(error, operation):
    try:
        operation()
    except error as exc:
        return exc
    return None


# The existing checks each decision rests on (file, a substring of the check's name).
EXISTING_COVERAGE = {
    'hybrid retrieval': [('tests/unit/understanding/test_linker_first_pass.py', "B2 the exact retriever's own default is unchanged"),
             ('tests/unit/understanding/test_linker_first_pass.py', "B3 'dataset' (CLASS): both exact names are offered"),
             ('tests/unit/ontology/test_rank_fusion_core.py', "recorded order: exact matches first")],
    'unused link provenance': [('tests/integration/workflows/test_link_revision_orchestration.py', "rule 2: a property a revision linked and the next reading "
                                                    "leaves out is recorded by name")],
    'target authority': [('tests/unit/understanding/test_ontology_target_selector.py', "one candidate still goes to the model"),
             ('tests/unit/understanding/test_ontology_target_selector.py', "configured target: selected with 0 model calls"),
             ('tests/unit/understanding/test_ontology_target_selector.py', "textual candidates without a model are refused"),
             ('tests/unit/understanding/test_target_scope_selection.py', "A1 a linked inherited scope with no competing local focus"),
             ('tests/unit/understanding/test_target_scope_selection.py', "A2 a linked local class in the subject position overrides"),
             ('tests/unit/understanding/test_target_scope_selection.py', "A3 an unlinked scope is no candidate"),
             ('tests/unit/understanding/test_target_scope_selection.py', "C1 a local class (person) and the linked scope (film) both go")],
    'local grounding evidence': [('tests/unit/understanding/test_grounder_contract.py', "B1 a datatype stated only by a sibling clause"),
             ('tests/unit/understanding/test_grounder_contract.py', "B2 a threshold written only in a sibling clause"),
             ('tests/unit/understanding/test_grounder_contract.py', "B3 a cardinality stated only by a sibling"),
             ('tests/unit/understanding/test_grounder_contract.py', "B5 the constraint's own source span is local evidence"),
             ('tests/unit/understanding/test_grounder_contract.py', "B6 the prompt presents source_requirement as context"),
             ('tests/unit/understanding/test_inherited_scope.py', "S4 pronoun constraints under a frame both inherit it")],
    'corrector retry budget': [('tests/unit/generation/test_corrector_implementation_repair.py', "C12 malformed output twice"),
             ('tests/unit/generation/test_corrector_implementation_repair.py', "C13 a malformed reply, then a valid one"),
             ('tests/unit/generation/test_corrector_implementation_repair.py', "G4 exhausted Direct corrections spend exactly five units"),
             ('tests/unit/generation/test_corrector_implementation_repair.py', "G5 malformed output retries once per correction")],
}


def coverage_checks():
    for decision, items in EXISTING_COVERAGE.items():
        for name, phrase in items:
            text = (TEST_ROOT / name).read_text(encoding="utf-8")
            check(f"{decision}: the existing check is still there ({name}: {phrase[:60]!r})", phrase in text)


# -- No deterministic shortcut for a single local class -------------------------------------------------------

def single_target_model_checks():
    import tests.support.target_selection as t
    from text2shacl.understanding.target_selection.selector import TargetSelectorInputError, select_target

    single = t.linking(t.SCOPE, t.term("Book", "CLASS", t.BOOK, t.CLASS))
    refused = raises(TargetSelectorInputError, lambda: select_target(single, scope_text=t.SCOPE, model=None))
    check("one local class candidate and no model: refused (the code never selects it on its own)",
          refused is not None and refused.field == "model")
    model = t.Model(t.pick("T1"))
    chosen = select_target(single, scope_text=t.SCOPE, model=model)
    check("one local class candidate: exactly one model call, decided by model_selection",
          len(model.calls) == 1 and chosen.decision["decided_by"]["method"] == "model_selection"
          and chosen.selection["target"]["uri"] == t.BOOK)
    two = t.linking("Every Loan of a Book must have a start date.", t.term("Loan", "CLASS", t.LOAN, t.CLASS),
                    t.term("Book", "CLASS", t.BOOK, t.CLASS))
    model = t.Model(t.pick("T2"))
    chosen = select_target(two, scope_text="Every Loan of a Book must have a start date.", model=model)
    check("several local classes: one model call, its choice kept (not the first candidate)",
          len(model.calls) == 1 and chosen.selection["target"]["uri"] == t.BOOK)
    empty = t.linking(t.SCOPE, t.term("author", "PROPERTY", t.AUTHOR, t.PROPERTY))
    refusing = t.Refusing()
    nothing = select_target(empty, scope_text=t.SCOPE, model=refusing)
    check("no class candidate: no target, deterministic_no_candidates, no model call",
          refusing.calls == [] and nothing.selection["target"] is None
          and nothing.decision["decided_by"]["method"] == "deterministic_no_candidates")
    refusing = t.Refusing()
    fixed = select_target(single, scope_text=t.SCOPE, model=refusing,
                          configured_terms=[t.configured("target", t.PERSON)], configured_target_kind="CLASS")
    check("a configured target: selected without a model call", refusing.calls == []
          and fixed.selection["target"]["uri"] == t.PERSON)


# -- Retrieval -----------------------------------------------------------------------------------------

TTL = """@prefix ex: <https://maintained.invalid/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:CatalogRecord a owl:Class; rdfs:label "catalog record"; rdfs:comment "a record describing a catalog entry" .
ex:Catalogue a owl:Class; rdfs:label "Catalogue"; rdfs:comment "a curated catalog of datasets" .
ex:Dataset a owl:Class; rdfs:label "Dataset" .
ex:catalog a owl:ObjectProperty; rdfs:label "catalog"; rdfs:domain ex:Catalogue; rdfs:range ex:Catalogue .
ex:title a owl:DatatypeProperty; rdfs:label "title" .
"""
EXM = "https://maintained.invalid/"


class FakeProvider:
    """SHA256 bag-of-words unit vectors; logs every text it is asked to embed. No model client exists."""

    def __init__(self, instruction=""):
        from text2shacl.ontology.embeddings.embeddings import EmbeddingModelSpec
        self.spec = EmbeddingModelSpec("fake", "maintained-hashed-bow", 256, instruction)
        self.batch_size = 8
        self.texts = []

    def vector(self, text):
        row = np.zeros(self.spec.dimensions, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()) or [text]:
            row[int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big") % len(row)] += 1
        return row / np.linalg.norm(row)

    def embed(self, texts):
        from text2shacl.ontology.embeddings.embeddings import ProviderBatch
        self.texts.extend(texts)
        return ProviderBatch(np.array([self.vector(t) for t in texts]), "maintained-v1", len(texts))


class NoModel:
    def invoke(self, *args, **kwargs):
        raise AssertionError("model call forbidden")


def mention(text, kind="CLASS", mid="C1.M1", start=0):
    return {"mention_id": mid, "text": text, "expected_kind": kind, "span": {"start": start, "end": start + len(text)},
            "text_scope": "constraint", "scope_ref": "C1"}


def make_runner(provider):
    from text2shacl.ontology.embeddings.embeddings import Embedder, EmbeddingCache
    from text2shacl.ontology.parsing import shared_ontology_graph
    from text2shacl.ontology.retrieval import hybrid as H
    from text2shacl.understanding.linking.runner import RetrievalPolicy, build_constraint_linking_runner
    graph = shared_ontology_graph(TTL, "maintained.ttl", format_hint="turtle", read_only=True)
    embedder = Embedder(provider, EmbeddingCache(BASE / f"{id(provider)}.sqlite", provider.spec))
    return build_constraint_linking_runner(
        graph, execution_id="maintained",
        ontology_ref={"snapshot_id": "maintained", "filename": "maintained.ttl", "format": "turtle"},
        mention_model=NoModel(), linker_model=NoModel(),
        retrieval=RetrievalPolicy(lexical_limit=50, lexical_min_score=0.8, semantic_limit=None,
                                  semantic_min_score=None),
        vector_embedder=embedder, hybrid=H.LinkerHybridPolicy())


def hybrid_retrieval_checks():
    from text2shacl.ontology.retrieval import rank_fusion as F
    from text2shacl.ontology.retrieval.hybrid import HybridConfig

    run = make_runner(FakeProvider())
    combined, fusion = run.retrieve_with_order(mention("catalog"))
    kept = [(e["uri"], e["exact"]) for e in fusion["kept"]]
    offered = {c["uri"]: c for c in combined.candidate_set["candidates"]}
    check("a CLASS mention 'catalog': the exact-name PROPERTY ex:catalog is offered across kinds, pinned first",
          kept and kept[0] == (EXM + "catalog", True))
    check("the classes found by the other channels are still offered after it (no filter by predicted kind)",
          any(u in offered for u in (EXM + "Catalogue", EXM + "CatalogRecord"))
          and all(not exact for _, exact in kept[1:]))
    check("the exact candidate keeps its exact signal and its real entity type (object property)",
          any(s["method"] == "exact" for s in offered[EXM + "catalog"]["retrieval_evidence"])
          and "object_property" in offered[EXM + "catalog"]["entity_types"])
    order, kept_uris = F.select(["ex:Class", "ex:Other", "ex:prop"], {"ex:prop"}, limit=1)
    check("rank_fusion.select: an exact match is first and never cut, whatever its fused score; the limit "
          "bounds only the others", order[0] == "ex:prop" and kept_uris == ["ex:prop", "ex:Class"])
    config = HybridConfig()
    check("the hybrid defaults keep pin_exact and across_kinds on", config.pin_exact and config.across_kinds)


def query_embedding_checks():
    provider = FakeProvider()
    run = make_runner(provider)
    before = len(provider.texts)
    run.retrieve_with_order(mention("catalog", start=6))
    queries = provider.texts[before:]
    check("one query embedding per mention, of the mention text alone (no constraint text, no context)",
          queries == ["catalog"])
    before = len(provider.texts)
    run.retrieve_with_order(mention("catalog", mid="C1.M2", start=20))
    check("the same mention text again: served by the embedding cache (no new provider text)",
          provider.texts[before:] == [])
    instructed = FakeProvider(instruction="Retrieve the ontology term the phrase names")
    check("an instructed model embeds the query in its own query format (instruction + mention text)",
          instructed.spec.format_query("catalog") ==
          "Instruct: Retrieve the ontology term the phrase names\nQuery:catalog")
    from text2shacl.understanding.linking import runner as runner_module
    source = inspect.getsource(runner_module)
    check("the hybrid Linker queries the vector channel with mention['text'] (one vector, embed_queries([text]))",
          'text = mention["text"]' in source and "embed_queries([text])[0]" in source)


# -- An authorized link the reading does not use -------------------------------------------------------------

def unused_link_checks():
    import tests.support.workflow as s

    def unused(run):
        return [a for a in (run.state or {}).get("semantic_assumptions") or []
                if (a.get("basis") or {}).get("origin") == "UNUSED_LINKED_PROPERTY"]

    run = s.Run(s.CORE)
    run.go()
    check("a reading that uses its linked property (author): no UNUSED_LINKED_PROPERTY assumption",
          unused(run) == [] and run.result.valid)
    text = "Every Book must have an author, whatever its age."
    kit = {"text": text, "links": (("Book", "CLASS", s.BOOK, s.CLASS), ("author", "PROPERTY", s.AUTHOR, s.OBJECT),
                                   ("age", "PROPERTY", s.AGE, s.DATATYPE)), "ground": s.CORE["ground"]}
    run = s.Run(kit)
    run.go()
    found = unused(run)
    check("a linked property the reading leaves out (age): one UNUSED_LINKED_PROPERTY assumption, by name",
          len(found) == 1 and found[0]["decision"]["detail"] == 'The reading does not use the linked mention "age".')
    linking = {r["constraint_id"]: r for r in run.state.get("ontology_linking_results") or []}.get("C1") or {}
    age = [l for m, l in zip(linking.get("mentions", []), linking.get("links", [])) if m["text"] == "age"]
    check("the link itself is kept as the Linker decided it (linked, active): never discarded by code",
          len(age) == 1 and age[0]["outcome"] == "linked" and age[0]["status"] == "active")
    from rdflib import Graph
    iris = {str(term) for triple in Graph().parse(data=run.result.shape, format="turtle") for term in triple}
    check("the artifact implements the reading (author), which does not use the unused term (age); the "
          "assumption asks for review, it does not discard the artifact", s.AUTHOR in iris and s.AGE not in iris
          and run.result.status == "REVIEW_REQUIRED")


# -- Source_requirement stays the Grounder's context ---------------------------------------------------------

def local_evidence_checks():
    from text2shacl.understanding.grounding import grounder
    from text2shacl.understanding.grounding.grounding_input import CONSTRAINT_KEYS
    check("the grounding input's constraint carries source_requirement (not a summary)",
          "source_requirement" in CONSTRAINT_KEYS and "text" in CONSTRAINT_KEYS)
    instructions = grounder.SEMANTIC_GROUNDER_INSTRUCTIONS
    check("the Grounder's instructions present it as context only and forbid importing a sibling's semantics",
          '"constraint.source_requirement" is context only' in instructions
          and "never import a sibling's datatype, threshold, cardinality, value, pattern" in instructions)


# -- The Corrector's budget --------------------------------------------------------------------------------

def corrector_budget_checks():
    import tests.support.workflow as s
    from tests.support.direct_route_fixture import repair_run
    from text2shacl.config.schema import SystemSettings
    from text2shacl.inference.agent_io import FORMAT_RETRIES
    from text2shacl.workflows.full.workflow import FullWorkflowConfig

    check("the recovery budget's default is 5 (workflow and system configuration), one format retry per call",
          FullWorkflowConfig().recovery_max_retries == 5 and SystemSettings().recovery_max_retries == 5
          and FORMAT_RETRIES == 1)
    run = repair_run(2, [s.EXISTS_QUERY], malformed=["not json", "{still not json"])
    attempts = [(a["index"], a["outcome"]) for a in run.details["recovery"]["attempts"]]
    check("a format failure not recovered by its format retry consumes one attempt; the next attempt corrects",
          attempts == [(1, "FAILED"), (2, "CORRECTED")] and run.calls("corrector") == 3
          and run.entry("C2")["approved"])
    run = repair_run(1, [], malformed=["not json", "{still not json"], draft=True)
    attempts = [(a["index"], a["outcome"]) for a in run.details["recovery"]["attempts"]]
    check("budget 1 spent by that format failure: no attempt 2, nothing installed (no auto-completed used_iris)",
          attempts == [(1, "FAILED")] and run.calls("corrector") == 2 and not run.entry("C2")["corrected"])


# -- The uncertainty policy, unchanged -----------------------------------------------------------------------

# Docstring-free AST digest of uncertainty_policy.py's functions, classes and module assignments. Verified on
# the recorded policy, excluding the package rename of one import. A deliberate policy change updates it.
POLICY_AST_SHA256 = "ab2a3e5405481ee5220596eaf06be1c2772bf7aad5b395febca96abaf3947190"


def policy_digest(path):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    out = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            for inner in ast.walk(node):
                if isinstance(inner, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and inner.body \
                        and isinstance(inner.body[0], ast.Expr) and isinstance(inner.body[0].value, ast.Constant) \
                        and isinstance(inner.body[0].value.value, str):
                    inner.body = inner.body[1:] or [ast.Pass()]
            out.append(ast.dump(node))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            out.append(ast.dump(node))
    return hashlib.sha256("\n".join(out).encode()).hexdigest()


def uncertainty_policy_checks():
    from text2shacl.review import uncertainty_policy as P

    check("the policy code (scores, factors, weights, threshold rule) is the frozen one (AST digest)",
          policy_digest(P.__file__) == POLICY_AST_SHA256)
    check("version, default sensitivity 1.0, risk = (points + 1) / 7, levels and non-assumable kinds unchanged",
          P.POLICY_VERSION == "uncertainty-policy/3" and P.DEFAULT_REVIEW_SENSITIVITY == 1.0
          and P.RISK_DENOMINATOR == 7 and P.EVIDENCE_LEVELS == ("STRONG", "MODERATE", "WEAK")
          and P.AMBIGUITY_LEVELS == ("NONE", "LOW", "HIGH") and P.IMPACT_LEVELS == ("LOW", "MEDIUM", "HIGH")
          and P.NOT_ASSUMABLE == ("NOT_A_DECISION", "MISSING_SEMANTICS", "UNSETTLED_GAP", "UNVERIFIED_DRAFT",
                                  "NO_EVIDENCE", "CONTRADICTED_BY_ONTOLOGY", "UNCLASSIFIED", "VACUOUS_TARGET"))
    risks = [{"assumable": True, "risk": f"{k}/7"} for k in range(1, 8)]
    check("sensitivity 1.0: every assumable provisional decision is a REVIEW (risk > 0)",
          all(P.outcome(a, 1.0) == {"outcome": "REVIEW", "reason": "ABOVE_SENSITIVITY", "review_sensitivity": 1.0,
                                    "threshold": "0/1"} for a in risks))
    check("sensitivity 0.0: every assumable supported decision may be assumed (risk <= 1)",
          all(P.outcome(a, 0.0)["outcome"] == "ASSUMPTION" and P.outcome(a, 0.0)["reason"] == "WITHIN_SENSITIVITY"
              for a in risks))
    blocked = {"assumable": False, "risk": None}
    check("a non-admissible decision stays a REVIEW at sensitivity 0.0 (lowering it never makes it acceptable)",
          P.outcome(blocked, 0.0)["outcome"] == "REVIEW" and P.outcome(blocked, 0.0)["reason"] == "NOT_ASSUMABLE"
          and P.outcome(blocked, 0.0, delegated=True)["outcome"] == "REVIEW")
    check("the threshold is exactly 1 - sensitivity: at 0.5, 3/7 is assumed and 4/7 is a REVIEW",
          P.outcome(risks[2], 0.5)["outcome"] == "ASSUMPTION" and P.outcome(risks[3], 0.5)["outcome"] == "REVIEW")
    check("the policy reads no interaction_mode (sensitivity is independent of it)",
          "interaction_mode" not in Path(P.__file__).read_text(encoding="utf-8"))


def main():
    coverage_checks()
    single_target_model_checks()
    hybrid_retrieval_checks()
    query_embedding_checks()
    unused_link_checks()
    local_evidence_checks()
    corrector_budget_checks()
    uncertainty_policy_checks()
    failed = CHECKS.count(False)
    print(f"{len(CHECKS)} checks, " + ("all passed" if not failed else f"{failed} FAILED"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
