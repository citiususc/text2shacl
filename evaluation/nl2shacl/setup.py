"""Check (and install) everything NL2SHACL-Bench needs — before a single model call.

    python -m evaluation.nl2shacl.setup --check
    python -m evaluation.nl2shacl.setup --install     # then --check again

``--check`` verifies, and ends with ``BENCHMARK READY`` or the exact blockers:

* the four pinned repositories (dataset, framework, the published LLM
  evaluation, SHACL2FOL): present, at their commits, clean;
* the dataset protocol: 240 records, 6 one-shot hold-outs, 234 evaluated ids;
* rdflib and pySHACL; the evaluation venv with RDFGraphGen (pinned, with
  ``pkg_resources``, the same rdflib/pySHACL as Text2SHACL), generating a data
  graph from a small fixture shape;
* the local Java 21 runtime, SHACL2FOL's jar and its Vampire 4.9 (by SHA-256),
  with one containment proved end to end;
* the frozen benchmark configuration and a writable output directory.

``--install`` makes what can be installed present, and only that: clones the
pinned repositories that are missing (never touching an existing checkout),
creates the evaluation venv ``external/tools/nl2shacl-venv`` from the running
interpreter (``--system-site-packages``) and installs the hash-locked Python
packages there (``pip --require-hashes``; Text2SHACL's own environment is never
changed) and downloads the pinned Temurin JRE into
``external/tools`` (SHA-256 verified). The system Java is never changed.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from evaluation.nl2shacl import environment as env  # noqa: E402

DEFAULT_OUTPUT_DIR = REPO_ROOT / "experiments" / "nl2shacl"
FIXTURE_SHAPE = """@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/ns#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
ex:PersonShape a sh:NodeShape ; sh:targetClass ex:Person ;
  sh:property [ sh:path ex:name ; sh:minCount 1 ; sh:maxCount 1 ; sh:datatype xsd:string ] .
"""
CONTAINED = """ex:S a sh:NodeShape ; sh:targetClass ex:Person ; sh:property [ sh:path ex:knows ; sh:minCount 2 ] .
"""
CONTAINER = """ex:S a sh:NodeShape ; sh:targetClass ex:Person ; sh:property [ sh:path ex:knows ; sh:minCount 1 ] .
"""


def check(output_dir: Path = DEFAULT_OUTPUT_DIR, functional: bool = True) -> Tuple[List[Tuple[str, bool, str]], bool]:
    """(the checks as (name, ok, detail), whether every one passed)."""
    results: List[Tuple[str, bool, str]] = []

    def record(name, ok, detail=""):
        results.append((name, bool(ok), detail))

    found = env.probe()
    for name, state in found["repositories"].items():
        record(f"repository {name}", state["present"] and state["commit_ok"] and state["clean"],
               f"{state['path']} @ {state['commit']} (expected {state['expected_commit']}"
               f"{', ' + state['ref'] if state['ref'] else ''}; clean: {state['clean']})")
    try:
        from evaluation.nl2shacl.dataset import load_dataset
        dataset = load_dataset()
        holdouts = dataset.one_shot_ids("paper")
        record("dataset protocol", len(dataset.raw_ids()) == 240 and len(holdouts) == 6
               and len(dataset.evaluation_ids("paper")) == 234,
               f"{len(dataset.raw_ids())} raw, hold-outs {list(holdouts)}, "
               f"{len(dataset.evaluation_ids('paper'))} evaluated")
    except Exception as exc:
        record("dataset protocol", False, f"{type(exc).__name__}: {exc}")
    for package in ("rdflib", "pyshacl"):
        record(f"python package {package}", found["packages"][package] is not None, str(found["packages"][package]))
    rgg = found["rdf_graph_gen"]
    record("rdf-graph-gen (evaluation venv)", rgg["ok"],
           f"{rgg['venv']}: version {rgg['version']} (expected {rgg['expected_version']}); pkg_resources "
           f"{rgg['pkg_resources']}; rdflib/pyshacl as Text2SHACL's {rgg['rdflib_pyshacl_as_text2shacl']}")
    java = found["java"]
    record("java (local, pinned)", java["ok"], f"{java['path']}: {java['version']} (needs >= {java['minimum']}; "
                                               f"system java: {java['system_java']['version']})")
    vampire = found["vampire"]
    record("vampire", vampire["ok"], f"{vampire['path']}: {vampire['version']} (sha256 ok: "
                                     f"{vampire['sha256'] == vampire['expected_sha256']})")
    s2f = found["shacl2fol"]
    record("shacl2fol", s2f["ok"], f"{s2f['jar']} (jar sha256 ok: {s2f['jar_sha256'] == s2f['expected_jar_sha256']})")
    try:
        from evaluation.nl2shacl.config import load_benchmark_config
        config = load_benchmark_config()
        record("benchmark configuration", True, f"{config.path} sha256 {config.file_sha256}")
    except Exception as exc:
        record("benchmark configuration", False, f"{type(exc).__name__}: {exc}")
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output_dir):
            pass
        record("output directory writable", True, str(output_dir))
    except OSError as exc:
        record("output directory writable", False, f"{output_dir}: {exc}")
    if functional:
        if rgg["ok"]:
            record(*_rdf_graph_gen_works())
        if java["ok"] and vampire["ok"] and s2f["ok"]:
            record(*_containment_works())
    return results, all(ok for _, ok, _ in results)


def _rdf_graph_gen_works():
    from evaluation.nl2shacl.aser import generate_graph
    with tempfile.TemporaryDirectory(prefix="nl2shacl-setup-") as tmp:
        out = Path(tmp) / "graph.ttl"
        status = generate_graph(FIXTURE_SHAPE, out, scale=3, batch_size=100, seed=1)
        ok = status["status"] == "generated" and out.stat().st_size > 0
        return "rdf-graph-gen generates a fixture graph", ok, str(status)


def _containment_works():
    """minCount 2 is contained in minCount 1 and not the reverse — the two shapes share the IRI ``ex:S``, as a
    candidate and its reference often do, so the shape-name separation is exercised too."""
    from evaluation.nl2shacl.ler import containment, prepare
    contained, container = prepare(CONTAINED, "first")["document"], prepare(CONTAINER, "second")["document"]
    with tempfile.TemporaryDirectory(prefix="nl2shacl-setup-") as tmp:
        yes = containment(contained, container, Path(tmp) / "a", time_limit=60, timeout=300)
        no = containment(container, contained, Path(tmp) / "b", time_limit=60, timeout=300)
        ok = yes["outcome"] == "CONTAINED" and no["outcome"] == "NOT_CONTAINED"
        return "shacl2fol + vampire decide a containment", ok, f"{yes['outcome']} / {no['outcome']}"


def install() -> int:
    """Install what is missing (see the module docstring); returns 0 when every step succeeded."""
    status = 0
    for repository in env.REPOSITORIES:
        if repository.path.exists():
            print(f"repository {repository.name}: present at {repository.path} (left as it is)")
            continue
        repository.path.parent.mkdir(parents=True, exist_ok=True)
        done = subprocess.run(["git", "clone", "--quiet", repository.remote, str(repository.path)])
        done = done if done.returncode else subprocess.run(
            ["git", "-C", str(repository.path), "checkout", "--quiet", repository.commit])
        print(f"repository {repository.name}: cloned at {repository.commit}" if not done.returncode
              else f"repository {repository.name}: FAILED")
        status |= done.returncode
    if not env.EVAL_PYTHON.is_file():
        made = subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(env.EVAL_VENV)])
        print(f"evaluation venv: created at {env.EVAL_VENV}" if not made.returncode else "evaluation venv: FAILED")
        status |= made.returncode
    pip = subprocess.run([str(env.EVAL_PYTHON), "-m", "pip", "install", "--quiet", "--require-hashes", "-r",
                          str(env.REQUIREMENTS_LOCK)])
    print("python packages: installed in the evaluation venv (hash-locked)" if not pip.returncode
          else "python packages: FAILED")
    status |= pip.returncode
    if env.java_info()["ok"]:
        print(f"java: present at {env.JRE_HOME}")
    else:
        status |= _install_jre()
    return status


def _install_jre() -> int:
    env.TOOLS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="nl2shacl-jre-", dir=env.TOOLS) as tmp:
        archive = Path(tmp) / env.JRE_ARCHIVE
        print(f"java: downloading {env.JRE_URL}")
        with urllib.request.urlopen(env.JRE_URL) as response, open(archive, "wb") as handle:
            shutil.copyfileobj(response, handle)
        digest = env.sha256_file(archive)
        if digest != env.JRE_SHA256:
            print(f"java: FAILED — SHA-256 {digest}, expected {env.JRE_SHA256}")
            return 1
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
        extracted = [p for p in Path(tmp).iterdir() if p.is_dir()]
        if len(extracted) != 1 or not (extracted[0] / "bin" / "java").is_file():
            print("java: FAILED — unexpected archive layout")
            return 1
        if env.JRE_HOME.exists():
            shutil.rmtree(env.JRE_HOME)
        os.replace(extracted[0], env.JRE_HOME)
    print(f"java: installed {env.JRE_RELEASE} at {env.JRE_HOME} (SHA-256 verified)")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation.nl2shacl.setup",
                                     description="Check or install NL2SHACL-Bench's dependencies (no model call).")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="verify everything; READY or the exact blockers")
    group.add_argument("--install", action="store_true", help="install what is missing (pinned, verified)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    if args.install:
        return install()
    results, ok = check(args.output_dir)
    width = max(len(name) for name, _, _ in results)
    for name, passed, detail in results:
        print(f"{'PASS' if passed else 'FAIL'}  {name:<{width}}  {detail}")
    if ok:
        print("\nBENCHMARK READY")
        return 0
    print("\nBLOCKERS:")
    for name, passed, detail in results:
        if not passed:
            print(f"  - {name}: {detail}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
