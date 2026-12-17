"""No credential can reach a Text2SHACL distribution (security regression, 2026-12-05).

    python tests/architecture/test_distribution_no_secrets.py

A Databricks-token-shaped value once sat in ``.env.example``, which ``pyproject.toml`` installs under
``share/doc/text2shacl``: any wheel would have shipped it. This suite pins the fix:

* ``pyproject.toml`` never distributes ``.env`` (or any ``.env.*`` other than ``.env.example``) nor a private config;
* every file the wheel would carry (``data-files`` globs, ``package-data`` globs, every file under ``src/text2shacl``)
  holds no credential-shaped string (Databricks ``dapi…``, Hugging Face ``hf_…``, OpenAI ``sk-…``, GitHub ``ghp_…``,
  AWS ``AKIA…``, private-key blocks);
* every secret-bearing key of ``.env.example`` (``*TOKEN*``, ``*SECRET*``, ``*PASSWORD*``, ``*API_KEY*``) is empty or an
  unmistakable placeholder.

The detector itself is checked on synthetic positives so a broken pattern cannot pass silently. No value is ever
printed: a hit is reported by file and pattern name only.
"""
from tests.support.paths import ROOT as TEST_ROOT

import glob
import os
import re
import sys
import tomllib

REPO = str(TEST_ROOT)
CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(("ok   " if condition else "FAIL ") + name)


PATTERNS = {
    "databricks": re.compile(r"dapi[0-9a-f]{20,}"),
    "huggingface": re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
    "openai": re.compile(r"\bsk-[A-Za-z0-9_-]{32,}"),
    "github": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),
    "aws": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}
SECRET_KEY = re.compile(r"(TOKEN|SECRET|PASSWORD|API_KEY)", re.I)
PLACEHOLDER = re.compile(r"^(|your[_-][a-z0-9_-]*|<[^>]+>|changeme|xxx+|\.\.\.)$", re.I)


def hits(text):
    return sorted(name for name, pattern in PATTERNS.items() if pattern.search(text))


def distributed_files(pyproject):
    files = set()
    setuptools = pyproject.get("tool", {}).get("setuptools", {})
    for patterns in setuptools.get("data-files", {}).values():
        for pattern in patterns:
            files.update(glob.glob(os.path.join(REPO, pattern)))
    src = os.path.join(REPO, "src")
    for package, patterns in setuptools.get("package-data", {}).items():
        base = os.path.join(src, *package.split("."))
        for pattern in patterns:
            files.update(glob.glob(os.path.join(base, pattern)))
    for root, dirs, names in os.walk(os.path.join(src, "text2shacl")):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        files.update(os.path.join(root, n) for n in names if not n.endswith((".pyc", ".pyo")))
    return sorted(f for f in files if os.path.isfile(f))


def main():
    # The detector catches synthetic, obviously fake credentials (built at run time, never stored whole).
    fake = {"databricks": "dapi" + "0" * 32, "huggingface": "hf_" + "A" * 34, "openai": "sk-" + "a" * 40,
            "github": "ghp_" + "b" * 36, "aws": "AKIA" + "C" * 16,
            "private_key": "-----BEGIN RSA " + "PRIVATE KEY-----"}
    for name, value in fake.items():
        check(f"detector catches a synthetic {name} credential", name in hits(f"X={value}\n"))
    check("detector ignores placeholders", hits("DATABRICKS_TOKEN=your_databricks_token_here\nHF_TOKEN=\n") == [])

    with open(os.path.join(REPO, "pyproject.toml"), "rb") as handle:
        pyproject = tomllib.load(handle)
    data_patterns = [p for ps in pyproject["tool"]["setuptools"].get("data-files", {}).values() for p in ps]
    check("data-files never ships .env", not any(os.path.basename(p) == ".env" for p in data_patterns))
    check("data-files ships no .env.* except .env.example",
          all(not os.path.basename(p).startswith(".env") or os.path.basename(p) == ".env.example"
              for p in data_patterns))
    check("data-files ships no private config (*.local.*, secrets*, credentials*)",
          not any(re.search(r"(\.local\.|secret|credential)", p, re.I) for p in data_patterns))

    files = distributed_files(pyproject)
    check("distribution file set is non-trivial", len(files) > 100)
    check("no distributed file is a .env", not any(os.path.basename(f) == ".env" for f in files))
    dirty = []
    for path in files:
        try:
            with open(path, encoding="utf-8", errors="ignore") as handle:
                found = hits(handle.read())
        except OSError:
            continue
        if found:
            dirty.append((os.path.relpath(path, REPO), found))
    for rel, found in dirty:
        print(f"     credential-shaped string in {rel}: {', '.join(found)} (value not shown)")
    check(f"no credential-shaped string in the {len(files)} distributed files", not dirty)

    example = os.path.join(REPO, ".env.example")
    check(".env.example exists (documented configuration)", os.path.isfile(example))
    bad_keys = []
    with open(example, encoding="utf-8") as handle:
        for line in handle:
            match = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$", line)
            if match and SECRET_KEY.search(match.group(1)):
                value = match.group(2).strip().strip("'\"")
                if not PLACEHOLDER.match(value):
                    bad_keys.append(match.group(1))
    for key in bad_keys:
        print(f"     .env.example key {key} holds a non-placeholder value (value not shown)")
    check(".env.example secret keys are empty or placeholders", not bad_keys)

    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
