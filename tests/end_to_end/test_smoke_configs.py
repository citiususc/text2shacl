"""The prepared real-model smoke configurations (tests/fixtures/smoke/, Unnumbered names, run ids
smoke-<name>, inputs under inputs/): each loads and passes every check that runs before a model is called.
Nothing is run.

    python tests/end_to_end/test_smoke_configs.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import glob
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from rdflib import Graph, Literal, URIRef  # noqa: E402
from rdflib.namespace import RDF, SH  # noqa: E402

from text2shacl.workflows import create_system  # noqa: E402
from text2shacl.shacl.profiles import (  # noqa: E402
    effective_profiles,
    run_profiles,
)
from text2shacl.config import build_generation_request, build_item_request, load_run_config  # noqa: E402

CHECKS = []
SMOKE = os.path.join(REPO, "tests", "fixtures", "smoke")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def main():
    paths = sorted(glob.glob(os.path.join(SMOKE, "*.yaml")))
    check(f"twelve smoke configurations ({len(paths)})", len(paths) == 12)
    run_ids = set()
    for path in paths:
        name = os.path.basename(path)
        text = open(path, encoding="utf-8").read()
        config = load_run_config(path)
        if config.input.batch:
            for item in config.input.items:
                create_system(config.system.name, config).preflight(build_item_request(config, item))
        else:
            create_system(config.system.name, config).preflight(build_generation_request(config))
        run_ids.add(config.output.run_id)
        check(f"{name}: loads, passes the preflight (each item's, for a batch) against its ontology, Databricks "
              f"gpt-oss-120b, FULL tracing "
              f"with model I/O, no secret in the file",
              (config.inference.backend, config.inference.model) == ("databricks", "gpt-oss-120b")
              and (config.tracing.mode, config.tracing.capture_model_io) == ("FULL", True)
              and "TOKEN=" not in text and "dapi" not in text and "Bearer" not in text)
    check("one distinct run id per smoke test, smoke-<file name>", len(run_ids) == len(paths)
          and run_ids == {"smoke-" + os.path.basename(p)[:-len(".yaml")] for p in paths})
    node = load_run_config(os.path.join(SMOKE, "non-class-target.yaml"))
    profile = load_run_config(os.path.join(SMOKE, "shacl-profile-recovery.yaml"))
    check("09 targets a node; 10B adds the layout profile",
          node.target.kind == "NODE"
          and len(profile.validation.custom_shacl_for_shacl) == 1)

    independent = load_run_config(os.path.join(SMOKE, "batch-independent.yaml"))
    combined = load_run_config(os.path.join(SMOKE, "batch-combined.yaml"))
    i03 = independent.input.items[2]
    check("11 is an independent batch of three items, i03 with its own ontology; 12 a combined "
          "batch of three items sharing the ontology — no item error in either",
          (independent.input.batch_mode, combined.input.batch_mode) == ("independent", "combined")
          and len(independent.input.items) == len(combined.input.items) == 3
          and i03.origins["ontology"] == "item"
          and i03.ontology.path.endswith("vehicles.ttl")
          and not any(i.error for i in independent.input.items + combined.input.items)
          and all(set(i.origins.values()) <= {"shared", "none"} for i in combined.input.items))

    lib = "http://example.org/smoke/library#"

    # 04's expected decided meaning (title = catalogueTitle), compiled model-free: pairwise sameTerm with
    # vacuous truth, never sh:equals.
    from pyshacl import validate as shacl_validate

    from text2shacl.shacl.constraint_registry import default_constraint_registry
    from text2shacl.generation.planning.planner import plan_constraint
    from text2shacl.generation.sparql.generator import generate_sparql_artifact
    from text2shacl.understanding.grounding.registry_classification import classify

    registry = default_constraint_registry()

    def steps(name):
        return {"steps": [{"property_iri": lib + name, "inverse": False, "mention_id": None,
                           "supporting_fact_ids": []}]}

    meaning = {"constraint_id": "C1",
               "focus": {"entity_iri": lib + "Book", "mention_id": "C1.M1", "supporting_fact_ids": [],
                         "target_kind": "CLASS"},
               "expression": {"kind": "COMPARISON", "path": steps("title"), "operator": "=",
                              "right_path": steps("catalogueTitle"), "mention_ids": [], "supporting_fact_ids": []},
               "provenance": {"entity_iris": [], "mention_ids": [], "fact_ids": []}}
    plan = plan_constraint(meaning, classify(meaning, registry), registry, {"implementation_preference": "AUTO"})
    shapes = generate_sparql_artifact(plan, "http://example.org/smoke/library/shapes/", "R1")["graph"]

    def conforms(data):
        graph = Graph().parse(data=f"@prefix ex: <{lib}> . ex:b a ex:Book . {data}", format="turtle")
        return shacl_validate(graph, shacl_graph=shapes)[0]

    check("04's decided meaning, compiled: REQUIRES_SPARQL (sparql_scalar_path_equality), no sh:equals; a book "
          "with neither title, or only one side, conforms; one equal title conforms; {a, b} = {a, b} violates",
          plan["selection"] == "REQUIRES_SPARQL" and (None, SH.equals, None) not in shapes
          and any(r["code"] == "sparql_scalar_path_equality" for r in plan["planning_reasons"])
          and [conforms(d) for d in ("", 'ex:b ex:title "a" .', 'ex:b ex:catalogueTitle "a" .',
                                     'ex:b ex:title "a" ; ex:catalogueTitle "a" .',
                                     'ex:b ex:title "a" , "b" ; ex:catalogueTitle "a" , "b" .')]
          == [True, True, True, True, False])

    layout = profile.validation.custom_shacl_for_shacl[0]
    profiles = effective_profiles(False, [(layout.path, layout.content,
                                           hashlib.sha256(layout.content.encode()).hexdigest())])

    def violations(query):
        graph = Graph()
        node_ = URIRef("urn:shape:R1-C1-sparql")
        graph.add((node_, RDF.type, SH.SPARQLConstraint))
        graph.add((node_, SH.select, Literal(query)))
        return [r for r in run_profiles(graph, profiles) if r["severity"] == "Violation"]

    check("the 10B layout profile: a query with WHERE on its own line conforms (as Text2SHACL compiles them), a "
          "single-line one violates it",
          not violations("SELECT DISTINCT $this\nWHERE { $this ?p ?o . }")
          and len(violations("SELECT DISTINCT $this WHERE { $this ?p ?o . }")) == 1)

    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
