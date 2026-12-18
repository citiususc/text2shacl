"""What the benchmark depends on, pinned, and how to read what is actually present.

Every external artifact is pinned here, once: the official repositories (by
commit), SHACL2FOL (by commit; it vendors its Vampire binary, pinned by
SHA-256), the Java runtime SHACL2FOL needs (Temurin 21, installed locally under
``external/tools`` — never the system Java) and RDFGraphGen (by version and
hash, ``requirements.lock``). ``probe()`` reports what is present; nothing here
installs, fetches or modifies anything (``setup.py --install`` does).

The evaluation toolchain runs in its own virtual environment,
``external/tools/nl2shacl-venv`` (``EVAL_PYTHON``), never in Text2SHACL's: RDFGraphGen
1.2.0 imports ``pkg_resources``, which setuptools removed in 81, and Text2SHACL's
environment is not downgraded for it. The venv is made from Text2SHACL's own
interpreter with ``--system-site-packages`` — rdflib and pySHACL are Text2SHACL's,
the same versions on both sides — and holds only the hash-locked packages
(RDFGraphGen, its dependencies and ``setuptools==80.9.0``), which shadow the
inherited ones. The official scripts and the ASER worker run there.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL = REPO_ROOT / "external"
TOOLS = EXTERNAL / "tools"


@dataclass(frozen=True)
class Repository:
    name: str
    path: Path
    remote: str
    commit: str
    ref: Optional[str] = None  # a tag, when the pin is a tag


REPOSITORIES = (
    Repository("dataset", EXTERNAL / "nl2shacl" / "dataset", "https://github.com/DE-TUM/NL2SHACL-Dataset.git",
               "1115fea06a9d2a148a89571fedb9858ec3e01b41"),
    Repository("framework", EXTERNAL / "nl2shacl" / "framework", "https://github.com/DE-TUM/NL2SHACL-Framework.git",
               "328bc5071c9c6ca00c707db99e416762f1e2eb90"),
    # The published experiment's prompts, outputs and per-record evaluations (the paper's artifact).
    Repository("llm-eval", EXTERNAL / "nl2shacl" / "llm-eval", "https://github.com/DE-TUM/NL2SHACL-LLM-Eval.git",
               "50caee211f66ae672a34810db5252aa84e7f7f94"),
    Repository("shacl2fol", EXTERNAL / "shacl2fol", "https://github.com/paolo7/SHACL2FOL.git",
               "ab2c7e801cd0df07d753cb6a5685bceffeb1e8fc", "paper_v2"),
)
REPOSITORY = {r.name: r for r in REPOSITORIES}

SHACL2FOL_JAR = REPOSITORY["shacl2fol"].path / "runnable" / "SHACL2FOL.jar"
SHACL2FOL_JAR_SHA256 = "2fcb6f01dcf96a2db7fe000c2aaf523ee3fb5800c5daf119faa3ac70627f218f"
# SHACL2FOL's README: "tested on Vampire 4.9"; its repository ships that binary.
VAMPIRE = REPOSITORY["shacl2fol"].path / "runnable" / "vampire"
VAMPIRE_SHA256 = "ce3b39047565a3980e3d490315ff129f0eca5f8fbd40eeb0d6850122eb295b54"
VAMPIRE_VERSION = "Vampire 4.9 (commit 5ad494e78"
# SHACL2FOL's main class is Java 21 bytecode (class file major version 65): its README asks for Java 21+.
JAVA_MINIMUM = 21
JRE_RELEASE = "jdk-21.0.9+10"
JRE_ARCHIVE = "OpenJDK21U-jre_x64_linux_hotspot_21.0.9_10.tar.gz"
JRE_URL = ("https://github.com/adoptium/temurin21-binaries/releases/download/jdk-21.0.9%2B10/"
           "OpenJDK21U-jre_x64_linux_hotspot_21.0.9_10.tar.gz")
JRE_SHA256 = "aeab55d064a1a27a3744b0880b9b414077b4ed2b1790817eea3df60aec946431"
JRE_HOME = TOOLS / "jdk-21.0.9+10-jre"
RDF_GRAPH_GEN = ("rdf-graph-gen", "1.2.0")
EVAL_VENV = TOOLS / "nl2shacl-venv"
EVAL_PYTHON = EVAL_VENV / "bin" / "python"
REQUIREMENTS_LOCK = Path(__file__).resolve().parent / "requirements.lock"


def sha256_file(path: Path) -> Optional[str]:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def _git(path: Path, *args: str) -> Optional[str]:
    try:
        done = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, check=False)
    except OSError:
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def repository_state(repository: Repository) -> Dict[str, Any]:
    """Where a pinned repository is, at which commit, whether its tree is clean."""
    head = _git(repository.path, "rev-parse", "HEAD")
    status = _git(repository.path, "status", "--porcelain", "--untracked-files=normal")
    return {"name": repository.name, "path": _display(repository.path), "present": head is not None,
            "remote": _git(repository.path, "remote", "get-url", "origin"), "expected_remote": repository.remote,
            "commit": head, "expected_commit": repository.commit, "ref": repository.ref,
            "commit_ok": head == repository.commit, "clean": status == "" if status is not None else None}


def java_executable() -> Path:
    return JRE_HOME / "bin" / "java"


def java_info(java: Optional[Path] = None) -> Dict[str, Any]:
    """The pinned local Java runtime (and the system one, for information only)."""
    java = Path(java or java_executable())
    found = {"path": _display(java), "present": java.is_file(), "version": None, "major": None,
             "minimum": JAVA_MINIMUM, "release": JRE_RELEASE}
    if java.is_file():
        found["version"], found["major"] = _java_version(str(java))
    system = _which("java")
    found["system_java"] = {"path": system, "version": _java_version(system)[0] if system else None}
    found["ok"] = bool(found["major"] and found["major"] >= JAVA_MINIMUM)
    return found


def _java_version(java: Optional[str]):
    if not java:
        return None, None
    try:
        done = subprocess.run([java, "-version"], capture_output=True, text=True, check=False, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None, None
    text = (done.stderr or done.stdout).strip()
    match = re.search(r'version "(\d+)(?:\.(\d+))?', text)
    major = int(match.group(1)) if match else None
    return (text.splitlines()[0] if text else None), major


def _which(name: str) -> Optional[str]:
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        candidate = Path(directory) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def vampire_info() -> Dict[str, Any]:
    found = {"path": _display(VAMPIRE), "present": VAMPIRE.is_file(), "sha256": sha256_file(VAMPIRE),
             "expected_sha256": VAMPIRE_SHA256, "version": None,
             "executable": VAMPIRE.is_file() and os.access(VAMPIRE, os.X_OK)}
    if found["executable"]:
        try:
            done = subprocess.run([str(VAMPIRE), "--version"], capture_output=True, text=True, timeout=60)
            found["version"] = (done.stdout or done.stderr).strip().splitlines()[0]
        except (OSError, subprocess.TimeoutExpired, IndexError):
            pass
    found["ok"] = bool(found["sha256"] == VAMPIRE_SHA256 and found["version"]
                       and found["version"].startswith(VAMPIRE_VERSION))
    return found


def shacl2fol_info() -> Dict[str, Any]:
    state = repository_state(REPOSITORY["shacl2fol"])
    jar = sha256_file(SHACL2FOL_JAR)
    return {**state, "jar": _display(SHACL2FOL_JAR), "jar_sha256": jar, "expected_jar_sha256": SHACL2FOL_JAR_SHA256,
            "ok": bool(state["commit_ok"] and state["clean"] and jar == SHACL2FOL_JAR_SHA256)}


def package_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


_EVAL_PROBE = """import importlib.metadata as m, json, platform, sys
def v(n):
    try:
        return m.version(n)
    except m.PackageNotFoundError:
        return None
try:
    import pkg_resources  # noqa: F401  (RDFGraphGen needs it)
    pkg = True
except ImportError:
    pkg = False
print(json.dumps({"python": platform.python_version(), "pkg_resources": pkg,
                  "packages": {n: v(n) for n in ("rdf-graph-gen", "exrex", "setuptools", "rdflib", "pyshacl")}}))
"""


def eval_environment() -> Dict[str, Any]:
    """The evaluation venv as present: its interpreter and package versions (``present`` False when absent)."""
    if not EVAL_PYTHON.is_file():
        return {"path": _display(EVAL_VENV), "present": False}
    try:
        done = subprocess.run([str(EVAL_PYTHON), "-I", "-B", "-c", _EVAL_PROBE], capture_output=True, text=True,
                              timeout=60)
        found = json.loads(done.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"path": _display(EVAL_VENV), "present": True, "error": f"{type(exc).__name__}: {exc}"}
    return {"path": _display(EVAL_VENV), "present": True, **found}


def rdf_graph_gen_info(found: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    found = found if found is not None else eval_environment()
    version = (found.get("packages") or {}).get(RDF_GRAPH_GEN[0])
    same = all((found.get("packages") or {}).get(n) == package_version(n) for n in ("rdflib", "pyshacl"))
    return {"package": RDF_GRAPH_GEN[0], "venv": found.get("path"), "version": version,
            "expected_version": RDF_GRAPH_GEN[1], "pkg_resources": found.get("pkg_resources"),
            "rdflib_pyshacl_as_text2shacl": same,
            "ok": bool(version == RDF_GRAPH_GEN[1] and found.get("pkg_resources") and same)}


def probe() -> Dict[str, Any]:
    """Everything the benchmark depends on, as present now (no change made)."""
    evaluation = eval_environment()
    return {
        "repositories": {r.name: repository_state(r) for r in REPOSITORIES},
        "python": {"version": platform.python_version(), "executable": sys.executable},
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "packages": {name: package_version(name) for name in ("rdflib", "pyshacl", "PyYAML")},
        "evaluation_environment": evaluation,
        "rdf_graph_gen": rdf_graph_gen_info(evaluation),
        "java": java_info(),
        "vampire": vampire_info(),
        "shacl2fol": shacl2fol_info(),
    }


def text2shacl_state(paths=("src", "evaluation", "scripts")) -> Dict[str, Any]:
    """Text2SHACL's source as it runs: HEAD and branch, and — a dirty checkout is not reproducible from its commit —
    the exact snapshot by hashes: the tracked diff, and every untracked file under ``paths`` (path + SHA-256)."""
    head = _git(REPO_ROOT, "rev-parse", "HEAD")
    status = _git(REPO_ROOT, "status", "--porcelain", "--untracked-files=normal") or ""
    try:
        diff = subprocess.run(["git", "-C", str(REPO_ROOT), "diff", "HEAD", "--binary"], capture_output=True,
                              check=False).stdout
    except OSError:
        diff = b""
    untracked = (_git(REPO_ROOT, "ls-files", "--others", "--exclude-standard", "--", *paths) or "").splitlines()
    files: List[Dict[str, str]] = []
    for name in sorted(n for n in untracked if n and not n.endswith(".pyc") and "__pycache__" not in n):
        files.append({"path": name, "sha256": sha256_file(REPO_ROOT / name)})
    snapshot = hashlib.sha256("".join(f"{f['path']}\0{f['sha256']}\n" for f in files).encode()).hexdigest()
    return {"git_head": head, "branch": _git(REPO_ROOT, "rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(status.strip()), "reproducible_from_commit": not status.strip(),
            "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(), "status_lines": len(status.splitlines()),
            "untracked_paths": list(paths), "untracked_files": len(files), "untracked_sha256": snapshot,
            "untracked_manifest": files}


def display_path(path: Path) -> str:
    """``path`` relative to Text2SHACL's root when inside it (no home directory in a manifest)."""
    return _display(path)


def _display(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)
