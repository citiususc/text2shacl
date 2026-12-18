"""The ASER steps that need RDFGraphGen, run by ``aser`` in the evaluation venv (``environment.EVAL_PYTHON``).

    python -B -m evaluation.nl2shacl.aser_worker generate <shape_file> <out_file> <scale> <batch_size> <seed>
    python -B -m evaluation.nl2shacl.aser_worker compare <graph_file> <reference_file> <candidate_file>

``generate``: RDFGraphGen draws from Python's ``random`` (and ``exrex``, which
uses it) and numbers nodes with a module-level counter: a fresh process with
``random.seed(seed)`` and ``PYTHONHASHSEED=0`` (set by the caller) generates the
same graph for the same shapes. The library is called exactly as the official
evaluator calls it: ``generate_rdf(shape_file, out_file, scale, batch_size)``.

``compare``: the official validation and extraction — pySHACL's
``validate(G, shacl_graph=<file>)`` (defaults) for each shapes file, then the
official ``_extract_focus_nodes`` on each report — printed as one JSON object
(the focus nodes sorted; an error leaves that set empty, as the official code
does, and is reported).
"""

import contextlib
import io
import json
import random
import sys


def generate(shape_file, out_file, scale, batch_size, seed) -> int:
    random.seed(int(seed))
    from rdf_graph_gen.rdf_graph_generator import generate_rdf

    generate_rdf(shape_file, out_file, int(scale), int(batch_size))
    return 0


def _focus_nodes(data, shapes_file):
    from pyshacl import validate

    from evaluation.nl2shacl.official import evaluators

    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            _, report, _ = validate(data, shacl_graph=shapes_file)
        nodes, _ = evaluators()._extract_focus_nodes(report)
        return sorted(str(n) for n in nodes), None
    except Exception as exc:
        return [], f"{type(exc).__name__}: {str(exc)[:500]}"


def compare(graph_file, reference_file, candidate_file) -> int:
    from rdflib import Graph

    data = Graph().parse(graph_file, format="turtle")
    reference, reference_error = _focus_nodes(data, reference_file)
    candidate, candidate_error = _focus_nodes(data, candidate_file)
    print(json.dumps({"data_triples": len(data), "reference": reference, "candidate": candidate,
                      "reference_error": reference_error, "candidate_error": candidate_error}))
    return 0


def main(argv) -> int:
    mode, *args = argv
    return {"generate": generate, "compare": compare}[mode](*args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
