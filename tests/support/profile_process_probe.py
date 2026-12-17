"""Cross-process profile-recovery evidence (evaluation only; scripted models, no network).

Runs the same fixtures in fresh Python interpreters (``--seeds``; each seed may repeat) and compares, as they are
(never masked or normalized):

* the profile-driven document recovery of ``focused_regression_checks.build_recover`` (S30-RECOVER-MULTI-REVIEW): the SHACL
  profile verdict and owners, the structured profile finding the Corrector receives (``shacl_profile_findings``), the
  Corrector's model-facing messages and its ``trace.input_sha256``;
* a unit fixture with two anonymous property shapes violating a profile through an anonymous profile shape:
  ``run_profiles`` / ``profile_report`` results (focus nodes, source shapes, values, fragments).

    python tests/support/profile_process_probe.py OUT.json [--seeds 0,0,1337,4242]
"""

from __future__ import annotations
from tests.support.paths import ROOT as TEST_ROOT

import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

UNIT_DATA = """@prefix sh: <http://www.w3.org/ns/shacl#> . @prefix ex: <http://example.org/e2e#> .
<http://example.org/e2e-shapes/R1-C1> a sh:NodeShape ; sh:targetClass ex:Book ;
  sh:property [ sh:path ex:author ; sh:minCount 50 ] , [ sh:path ex:title ; sh:minCount 60 ] .
"""
UNIT_PROFILE = """@prefix sh: <http://www.w3.org/ns/shacl#> .
<urn:rules#SmallMin> a sh:NodeShape ; sh:targetSubjectsOf sh:minCount ;
  sh:property [ sh:path sh:minCount ; sh:maxInclusive 10 ] .
"""


def child() -> dict:
    import contextlib
    import io
    from rdflib import Graph
    from text2shacl.shacl.profiles import effective_profiles, profile_report, public, run_profiles
    import tests.support.focused_regression_checks as focused_regression_checks_module
    from tests.support.expected_pipeline_harness import payload_of

    active = os.environ.get("S30_ACTIVE_MUTATION")  # the mutation suite's mutation, applied here too
    stack = contextlib.ExitStack()
    if active:
        with contextlib.redirect_stdout(io.StringIO()):
            import tests.support.focused_regression_mutation_set as M
        stack.enter_context(M.MUTATIONS[active][0]())
    with stack:
        return _measure(focused_regression_checks_module, payload_of, Graph, effective_profiles, profile_report, public, run_profiles)


def _measure(focused_regression_checks_module, payload_of, Graph, effective_profiles, profile_report, public, run_profiles) -> dict:
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        run = focused_regression_checks_module.build_recover()
    call = run.models["corrector"].calls[0]
    payload = payload_of(call)
    texts = [m.content if hasattr(m, "content") else m["content"] for m in call]
    correction = run.correction("C1") or {}
    profile = effective_profiles(False, [("rules/p.ttl", UNIT_PROFILE, hashlib.sha256(UNIT_PROFILE.encode()).hexdigest())])
    graph = Graph().parse(data=UNIT_DATA, format="turtle")
    results = [public(r) for r in run_profiles(graph, profile)]
    report = profile_report(graph, "http://example.org/e2e-shapes/R1-C1", profile, results=run_profiles(graph, profile),
                            implementation="CORE")
    return {
        "recover": {
            "owners": sorted(run.findings), "orphans": len(run.orphans), "recovered": run.recovered,
            "verdict": [(v["profile_id"], v["severity"], v["component"], v["result_path"])
                        for v in run.findings.get("C1", ())],
            "status": run.status, "selected_digest": focused_regression_checks_module.entry_digest(run, "C1"),
            "corrector_calls": len(run.models["corrector"].calls),
            "profile_finding": payload.get("shacl_profile_findings"),
            "corrector_input_sha256": hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest(),
            "trace_input_sha256": (correction.get("trace") or {}).get("input_sha256"),
        },
        "unit": {"results": results, "report_status": report["status"], "violations": report["violations"]},
    }


def main(argv) -> int:
    if argv and argv[0] == "--child":
        print(json.dumps(child(), sort_keys=True, default=str))
        return 0
    out = argv[0]
    seeds = argv[argv.index("--seeds") + 1].split(",") if "--seeds" in argv else ["0", "0", "1337", "4242"]
    runs = []
    for seed in seeds:
        env = {**os.environ, "PYTHONHASHSEED": seed, "DATABRICKS_BASE_URL": "", "DATABRICKS_TOKEN": "", "HF_TOKEN": "",
               "HUGGINGFACEHUB_API_TOKEN": "", "HF_HUB_OFFLINE": "1"}
        done = subprocess.run([sys.executable, "-B", os.path.abspath(__file__), "--child"], cwd=REPO, env=env,
                              capture_output=True, text=True)
        if done.returncode != 0:
            print(done.stderr[-3000:])
            return 2
        runs.append({"seed": seed, **json.loads(done.stdout.strip().splitlines()[-1])})
    first = runs[0]

    def same(path):
        def get(run):
            value = run
            for key in path:
                value = value[key]
            return value
        return all(get(r) == get(first) for r in runs[1:])
    summary = {
        "seeds": seeds,
        "same_profile_verdict": same(("recover", "verdict")) and same(("recover", "owners")),
        "same_status_and_digest": same(("recover", "status")) and same(("recover", "selected_digest")),
        "same_corrector_calls": same(("recover", "corrector_calls")),
        "same_profile_finding": same(("recover", "profile_finding")),
        "same_corrector_input": same(("recover", "corrector_input_sha256")),
        "same_trace_input_sha256": same(("recover", "trace_input_sha256")),
        "same_unit_results": same(("unit", "results")),
        "same_unit_report": same(("unit", "violations")),
        "source_shapes": [[v.get("source_shape") for v in (r["recover"]["profile_finding"] or {}).get("violations", [])]
                          for r in runs],
        "unit_focus_nodes": [[v.get("focus_node") for v in r["unit"]["results"]] for r in runs],
        "trace_input_sha256": [r["recover"]["trace_input_sha256"] for r in runs],
    }
    with open(out, "w", encoding="utf-8") as handle:
        json.dump({"summary": summary, "runs": runs}, handle, indent=2, sort_keys=True, default=str)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
