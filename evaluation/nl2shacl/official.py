"""The framework's own evaluation code, used as published — never copied, never modified.

``run_script`` runs an official script (``attach_reference.py``,
``run_evaluation.py``, ``compute_metrics.py``) as a subprocess of the
evaluation venv's interpreter (``environment.EVAL_PYTHON``) with the working
directory and arguments the caller gives, without writing bytecode into the
checkout. ``evaluators()`` imports ``Shapes-Evaluation/evaluators.py``
in-process (for its helper ``_extract_focus_nodes``), also without writing
bytecode, its module-level prints silenced: it needs RDFGraphGen, so only the
evaluation venv calls it (the ASER worker).

``STANDARD_PREFIXES`` is the one string the official semantic evaluator
prepends to both shapes (``evaluate_semantic_graph_equivalence``): it is a
local variable there, so it is reproduced here verbatim and checked against
the official source text by the tests.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from textwrap import dedent
from typing import List, Sequence

from evaluation.nl2shacl.environment import EVAL_PYTHON, REPOSITORY

FRAMEWORK = REPOSITORY["framework"].path
SHAPES_EVALUATION = FRAMEWORK / "Shapes-Evaluation"
TRANSLATOR = FRAMEWORK / "NL2SHACL-Translator"
SCRIPTS = {"attach_reference": TRANSLATOR / "attach_reference.py",
           "run_evaluation": SHAPES_EVALUATION / "run_evaluation.py",
           "compute_metrics": SHAPES_EVALUATION / "compute_metrics.py"}

# evaluators.evaluate_semantic_graph_equivalence: the prefixes prepended to both shapes, verbatim.
STANDARD_PREFIXES = dedent("""
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
        @prefix ex: <http://example.org/ns#> .
        @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    """).strip()
STANDARD_PREFIXES_SOURCE = '''    standard_prefixes = dedent("""
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
        @prefix ex: <http://example.org/ns#> .
        @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    """).strip()'''


def full_document(shapes: str) -> str:
    """A shapes text as the official semantic evaluator reads it: the standard prefixes, a blank line, the text."""
    return f"{STANDARD_PREFIXES}\n\n{shapes}"


def _environment() -> dict:
    return {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}


def run_script(name: str, args: Sequence[str], cwd: Path, log: Path) -> subprocess.CompletedProcess:
    """An official script, as a subprocess of the evaluation venv (``python -B``), its output kept in ``log``."""
    command: List[str] = [str(EVAL_PYTHON), "-B", str(SCRIPTS[name]), *map(str, args)]
    done = subprocess.run(command, cwd=str(cwd), env=_environment(), capture_output=True, text=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(f"$ {' '.join(command)}\n(cwd {cwd})\nexit {done.returncode}\n\n--- stdout ---\n{done.stdout}"
                   f"\n--- stderr ---\n{done.stderr}", encoding="utf-8")
    return done


@lru_cache(maxsize=1)
def evaluators():
    """``Shapes-Evaluation/evaluators.py`` as a module (needs rdf-graph-gen installed: it exits otherwise)."""
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(SHAPES_EVALUATION))
    try:
        spec = importlib.util.spec_from_file_location("nl2shacl_official_evaluators", SHAPES_EVALUATION / "evaluators.py")
        module = importlib.util.module_from_spec(spec)
        with contextlib.redirect_stdout(io.StringIO()):
            spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(SHAPES_EVALUATION))
        sys.dont_write_bytecode = previous
