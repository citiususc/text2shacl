"""The static truncation audit of production code (test-only; never imported by production).

Every construct in ``src/text2shacl`` that can bound or drop information is
found by an AST scan and must be classified in ``truncation_allowlist.json`` (location-independent key: module,
enclosing function, the construct's source text). A new unclassified construct, or an allowlisted one that no longer
exists, fails the guard: a silent truncation cannot be introduced unnoticed.

What the scan reports (``scan``):

- SLICE: a subscript ``x[:N]`` / ``x[:LIMIT]`` / ``x[:MAX - 3]`` (an upper bound that is an int constant or names a
  limit) or ``x[-N:]`` (a tail);
- CALL: ``itertools.islice``, ``textwrap.shorten``, ``heapq.nsmallest`` / ``nlargest``, ``Counter.most_common``;
- BREAK: a loop that stops on ``len(...) >= <limit>`` / ``count >= <limit>`` (a first-N loop);
- CONST: a module-level UPPER_CASE constant whose name says it bounds something (``MAX_`` / ``_LIMIT`` / ``TOP_K``...).

It does not report a slice whose bounds are positions computed by the code (``text[start:end]``, ``x[1:]``,
``x[:len(y)]``): those select a part by structure, not by size.
"""

from __future__ import annotations
from tests.support.paths import ROOT as TEST_ROOT

import ast
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
REPO = TEST_ROOT
SRC = REPO / "src" / "text2shacl"
ALLOWLIST = TEST_ROOT / 'tests/unit/runtime/truncation_allowlist.json'

CLASSIFICATIONS = ("SAFE_PRESENTATION_LIMIT", "SAFE_SEARCH_BOUND", "SAFE_CANONICAL_SELECTION", "UNSAFE_TRUNCATION",
                   "UNKNOWN")
UNITS = ("chars", "bytes", "items", "calls", "rounds", "lines", "depth", "seconds", "tokens", "digits", "none")
_LIMIT_NAME = re.compile(r"(MAX|LIMIT|CAP|TOP|limit|top_k|max_|_max|BUDGET)", re.IGNORECASE)
_BOUND_TOKENS = {"MAX", "MAXSIZE", "MAXIMUM", "LIMIT", "CAP", "BUDGET"}


def _bounding_name(name: str) -> bool:
    """An UPPER_CASE name whose words say it bounds something: MAX / LIMIT / CAP / BUDGET, or TOP followed by K."""
    words = [w for w in name.split("_") if w]
    return bool(_BOUND_TOKENS & set(words)) or any(a == "TOP" and b == "K" for a, b in zip(words, words[1:]))
_CALLS = ("islice", "shorten", "nsmallest", "nlargest", "most_common")


def _bound(node) -> str:
    """'const', 'negconst', 'name' or 'expr' when ``node`` is a size bound, else ''."""
    if node is None:
        return ""
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return "const"
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        return "negconst"
    if isinstance(node, ast.Name) and _LIMIT_NAME.search(node.id):
        return "name"
    if isinstance(node, ast.Attribute) and _LIMIT_NAME.search(node.attr):
        return "name"
    if isinstance(node, ast.BinOp) and _bound(node.left) in ("name", "const") and isinstance(node.right, ast.Constant):
        return "expr"
    return ""


def _limit_compare(test) -> bool:
    """``len(x) >= LIMIT`` / ``n >= LIMIT`` (or >): the condition of a first-N loop's break."""
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or not isinstance(test.ops[0], (ast.GtE, ast.Gt)):
        return False
    return bool(_bound(test.comparators[0])) and _bound(test.comparators[0]) != "negconst"


class _Visitor(ast.NodeVisitor):
    def __init__(self, module: str):
        self.module, self.stack, self.found = module, [], []

    def _where(self) -> str:
        return ".".join(self.stack) or "<module>"

    def _add(self, kind: str, node, code: str) -> None:
        self.found.append({"kind": kind, "module": self.module, "function": self._where(), "code": code,
                           "line": node.lineno})

    def visit_FunctionDef(self, node):
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    def visit_Subscript(self, node):
        part = node.slice
        if isinstance(part, ast.Slice) and part.step is None:
            upper = _bound(part.upper)
            if (upper and upper != "negconst" and part.lower is None) or \
                    (part.upper is None and _bound(part.lower) == "negconst") or \
                    (upper == "negconst" and part.lower is None):
                self._add("SLICE", node, ast.unparse(node))
        self.generic_visit(node)

    def visit_Call(self, node):
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if name in _CALLS:
            self._add("CALL", node, ast.unparse(node.func) + "(...)")
        self.generic_visit(node)

    def _loop(self, node):
        for inner in ast.walk(node):
            if isinstance(inner, ast.If) and _limit_compare(inner.test) and any(
                    isinstance(s, ast.Break) for s in inner.body):
                self._add("BREAK", inner, ast.unparse(inner.test))
        self.generic_visit(node)

    visit_For = _loop
    visit_While = _loop

    def visit_Assign(self, node):
        if not self.stack:
            for target in node.targets:
                names = [target] if isinstance(target, ast.Name) else \
                    [e for e in target.elts if isinstance(e, ast.Name)] if isinstance(target, ast.Tuple) else []
                for name in names:
                    if name.id.isupper() and _bounding_name(name.id):
                        self._add("CONST", node, name.id)
        self.generic_visit(node)


def _module(path: Path, root: Path) -> str:
    return path.relative_to(root.parent).with_suffix("").as_posix().replace("/", ".")


def scan(root: Path = SRC) -> List[dict]:
    """Every bounding construct of production code, in file and line order (BREAK entries may repeat when loops nest:
    deduplicated by key and line)."""
    found, seen = [], set()
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        visitor = _Visitor(_module(path, root))
        visitor.visit(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        for entry in visitor.found:
            mark = (entry["kind"], entry["module"], entry["function"], entry["code"], entry["line"])
            if mark not in seen:
                seen.add(mark)
                found.append(entry)
    return found


def key(entry) -> str:
    return f"{entry['kind']}|{entry['module']}|{entry['function']}|{entry['code']}"


def counted(entries) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for entry in entries:
        out[key(entry)] = out.get(key(entry), 0) + 1
    return out


def load_allowlist(path: Path = ALLOWLIST) -> List[dict]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)["entries"]


_REQUIRED = ("key", "count", "classification", "data", "limited", "unit", "owner", "reason", "when_exceeded")


def allowlist_problems(entries) -> List[str]:
    """What makes the allowlist itself unusable: a missing field, an unknown classification or unit, UNKNOWN or
    UNSAFE_TRUNCATION left in it (resolves both), a duplicate key."""
    problems, keys = [], set()
    for n, entry in enumerate(entries):
        missing = [f for f in _REQUIRED if not entry.get(f) and entry.get(f) != 0]
        if missing:
            problems.append(f"entry {n} ({entry.get('key')}): missing {', '.join(missing)}")
        if entry.get("classification") not in CLASSIFICATIONS[:3]:
            problems.append(f"entry {n} ({entry.get('key')}): classification {entry.get('classification')!r} is not "
                            f"one of the three safe classes")
        if entry.get("unit") not in UNITS:
            problems.append(f"entry {n} ({entry.get('key')}): unit {entry.get('unit')!r}")
        if entry.get("key") in keys:
            problems.append(f"entry {n}: duplicate key {entry.get('key')}")
        keys.add(entry.get("key"))
    return problems


def guard(found=None, entries=None) -> Tuple[List[str], List[str]]:
    """(unclassified constructs, allowlist entries that no longer match production) — both must be empty."""
    found = scan() if found is None else found
    entries = load_allowlist() if entries is None else entries
    have = counted(found)
    allowed = {e["key"]: e["count"] for e in entries}
    unclassified = [f"{k} (x{n}, allowlisted x{allowed.get(k, 0)})" for k, n in sorted(have.items())
                    if n > allowed.get(k, 0)]
    stale = [f"{k} (allowlisted x{n}, found x{have.get(k, 0)})" for k, n in sorted(allowed.items())
             if have.get(k, 0) < n]
    return unclassified, stale


if __name__ == "__main__":  # print the scan, one key per line (to review a new construct)
    for entry in scan():
        print(f"{entry['module']}:{entry['line']}  {key(entry)}")
    print(os.linesep + f"{len(scan())} constructs")
