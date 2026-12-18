"""on Document Composer output: a contribution's delivered artifact is found without guessing, no model.

A COMPOSED ``shapes.ttl`` renames every root and may consolidate several constraints into one NodeShape, so the
pre-composition root is absent and a composed root's closure may carry other constraints' triples. The evaluator uses
(1) the persisted artifact whose graph digest equals the selection's ``artifact_digest``, else (2) the renamed root
only when its NodeShape and PropertyShapes are its own, else (3) nothing -- UNASSESSABLE, never the whole document.

    python tests/evaluation/test_semantic_fidelity_composition.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import sys
import tempfile
from pathlib import Path

ROOT = str(TEST_ROOT)

from rdflib import Graph, URIRef  # noqa: E402

from evaluation.metrics.semantic_fidelity import persisted  # noqa: E402
from text2shacl.generation.artifact_lineage import graph_digest  # noqa: E402

CHECKS = []
P = "@prefix sh: <http://www.w3.org/ns/shacl#> . @prefix ex: <http://ex.org/> . @prefix s: <http://ex.org/shapes/> .\n"
C1_PRE = P + "s:req-C1 a sh:NodeShape ; sh:targetClass ex:Book ; sh:property s:req-C1-p . " \
             "s:req-C1-p sh:path ex:title ; sh:minCount 1 ."
COMPOSED = P + """
s:BookShape1 a sh:NodeShape ; sh:targetClass ex:Book ; sh:property s:BookShape1PropTitle .
s:BookShape1PropTitle a sh:PropertyShape ; sh:path ex:title ; sh:minCount 1 .
s:BookShape2 a sh:NodeShape ; sh:targetClass ex:Book ; sh:property s:BookShape2PropIsbn .
s:BookShape2PropIsbn a sh:PropertyShape ; sh:path ex:isbn ; sh:maxCount 1 .
s:AuthorShape a sh:NodeShape ; sh:targetClass ex:Author ; sh:property s:AuthorShapePropName, s:AuthorShapePropAge .
s:AuthorShapePropName a sh:PropertyShape ; sh:path ex:name ; sh:minCount 1 .
s:AuthorShapePropAge a sh:PropertyShape ; sh:path ex:age ; sh:maxCount 1 .
"""
S = "http://ex.org/shapes/"


# Synthetic records use the canonical persistence writer/loader.
from tests.support.record_support import write_details
from text2shacl.runtime.persistence.records import load_case_details

def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def case(directory: Path, status="COMPOSED", c1_digest=None):
    (directory / "trace" / "artifacts").mkdir(parents=True)
    (directory / "trace" / "artifacts" / "S000010-C1-artifact.ttl").write_text(C1_PRE, encoding="utf-8")
    (directory / "shapes.ttl").write_text(COMPOSED, encoding="utf-8")
    digest = c1_digest or graph_digest(Graph().parse(data=C1_PRE, format="turtle"))
    contribution = lambda cid, mode, d=None: {"constraint_id": cid, "generation_mode": mode,  # noqa: E731
                                              "root_shape_iri": f"{S}req-{cid}", "selection": {"artifact_digest": d}}
    details = {"contributions": [contribution("C1", "COMPILED_CORE", digest),
                                 contribution("C2", "HITL_DRAFT_FALLBACK", "f" * 64),
                                 contribution("C3", "HITL_DRAFT_FALLBACK", "e" * 64),
                                 contribution("C4", "COMPILED_CORE", "d" * 64),
                                 {"constraint_id": "C5", "root_shape_iri": None}],
               "document_composition": {
                   "status": status,
                   "iri_map": {f"{S}req-C1": f"{S}BookShape1", f"{S}req-C1-p": f"{S}BookShape1PropTitle",
                               f"{S}req-C2": f"{S}BookShape2", f"{S}req-C3": f"{S}AuthorShape",
                               f"{S}req-C4": f"{S}AuthorShape"},
                   "groups": [{"node_shape": f"{S}BookShape1", "contributions": ["C1"], "consolidated": False},
                              {"node_shape": f"{S}BookShape2", "contributions": ["C2"], "consolidated": False},
                              {"node_shape": f"{S}AuthorShape", "contributions": ["C3", "C4"], "consolidated": True}],
                   "property_shapes": [{"property_shape": f"{S}BookShape2PropIsbn", "contributions": ["C2"]}]}}
    write_details(directory, details)
    return persisted.composed_contributions(directory, persisted._load_graph(directory / "shapes.ttl"))


with tempfile.TemporaryDirectory() as tmp:
    out = case(Path(tmp) / "a")
    c1, c2, c3, c4 = (out[c] for c in ("C1", "C2", "C3", "C4"))
    check("digest-matched contribution: the persisted pre-composition graph, rooted at its own root",
          c1["source"] == "DIGEST_MATCHED" and c1["root"] == f"{S}req-C1"
          and graph_digest(c1["graph"]) == graph_digest(Graph().parse(data=C1_PRE, format="turtle")))
    check("unpersisted contribution in its own NodeShape: the renamed root, present in shapes.ttl",
          c2["source"] == "COMPOSED_ROOT" and c2["root"] == f"{S}BookShape2"
          and (URIRef(c2["root"]), None, None) in c2["graph"])
    check("consolidated NodeShape without a persisted contribution: UNASSESSABLE, never the shared root",
          c3["graph"] is None and c3["root"] is None and c3["reason"] == "CONTRIBUTION_NOT_PERSISTED_AND_CONSOLIDATED")
    check("same for a second member of the consolidated NodeShape (no interference from C3)",
          c4["graph"] is None and c4["reason"] == "CONTRIBUTION_NOT_PERSISTED_AND_CONSOLIDATED")
    check("a contribution without a delivered root is not listed", "C5" not in out)
    out = case(Path(tmp) / "b", c1_digest="0" * 64)
    check("digest mismatch falls back only to the contribution's own, unconsolidated root",
          out["C1"]["source"] == "COMPOSED_ROOT" and out["C1"]["root"] == f"{S}BookShape1")
    check("not composed (FALLBACK): no composition-aware resolution (pre-Composer behavior kept)",
          case(Path(tmp) / "c", status="FALLBACK") is None)
    d = Path(tmp) / "d"
    case(d)
    details = load_case_details(d)
    details["document_composition"]["iri_map"][f"{S}req-C2"] = f"{S}Missing"
    write_details(d, details)
    out = persisted.composed_contributions(d, persisted._load_graph(d / "shapes.ttl"))
    check("a mapped root absent from shapes.ttl is UNASSESSABLE", out["C2"]["reason"] == "COMPOSED_ROOT_ABSENT")
    # mutation: treating the consolidated group as unconsolidated must change the outcome (the guard is load-bearing)
    details["document_composition"]["groups"][2]["consolidated"] = False
    details["document_composition"]["iri_map"][f"{S}req-C2"] = f"{S}BookShape2"
    write_details(d, details)
    out = persisted.composed_contributions(d, persisted._load_graph(d / "shapes.ttl"))
    check("mutation (consolidation ignored) is observable: C3 would get the shared root",
          out["C3"]["source"] == "COMPOSED_ROOT")

# review (F2): the persisted-trace reader stays strict. A trace whose last append was interrupted
# raises instead of being read as a shorter complete trace.
with tempfile.TemporaryDirectory() as tmp:
    trace = Path(tmp) / "trace"
    trace.mkdir()
    (trace / "events.jsonl").write_text('{"record": "step", "seq": 1}\n{"record": "step", "seq": 2', encoding="utf-8")
    try:
        persisted.steps(Path(tmp))
        truncated_raises = False
    except ValueError:
        truncated_raises = True
    (trace / "events.jsonl").write_text('{"record": "step", "seq": 2}\n{"record": "step", "seq": 1}', encoding="utf-8")
    check("a truncated trace tail raises; a complete trace (no final newline) reads in sequence order",
          truncated_raises and [e["seq"] for e in persisted.steps(Path(tmp))] == [1, 2])

print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else f'{CHECKS.count(False)} FAILED'}")
sys.exit(0 if all(CHECKS) else 1)
