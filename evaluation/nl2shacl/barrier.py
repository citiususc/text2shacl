"""The gold barrier: during GENERATION no reference information can be opened.

``generation_phase(roots)`` installs (once per process) a ``sys.addaudithook``
hook and, while the phase is active, refuses every ``open`` — by any code in
the process: the runner, the adapters, Text2SHACL, rdflib, pySHACL — of a path that
holds reference (gold) information:

    <dataset>/<subset>-dataset/shacl/...          the reference SHACL
    <dataset>/<subset>-dataset/llm/example.txt    the baselines' one-shot example (a reference shape)
    <dataset>/<subset>-dataset/ontology/...       the full ontologies (never a translator input)
    <dataset>/dcat.ttl
    <llm-eval>/...                                the published experiment's outputs (reference SHACL included)

A refused open raises ``GoldAccessError`` (a ``PermissionError``) and is
counted. Outside the phase — during EVALUATION — the hook allows everything.
The phase is process-wide: generation and evaluation are never interleaved.
"""

from __future__ import annotations

import os
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, List, Optional, Tuple


class GoldAccessError(PermissionError):
    """An attempt to open reference (gold) information during generation."""


_lock = threading.Lock()
_installed = False
_active: Optional[Tuple[str, ...]] = None  # forbidden prefixes while generating
_refused: List[str] = []


def forbidden_prefixes(dataset_root: Path, extra_roots: Iterable[Path] = ()) -> Tuple[str, ...]:
    """The absolute path prefixes generation may never open."""
    root = Path(dataset_root).resolve()
    found = [str(root / "dcat.ttl")]
    for subset_dir in sorted(root.glob("*-dataset")):
        found += [str(subset_dir / "shacl") + os.sep, str(subset_dir / "ontology") + os.sep,
                  str(subset_dir / "llm" / "example.txt")]
    found += [str(Path(r).resolve()) + os.sep for r in extra_roots]
    return tuple(found)


def _hook(event: str, args) -> None:
    if event != "open" or _active is None or not args:
        return
    target = args[0]
    if not isinstance(target, (str, bytes, os.PathLike)):
        return  # a file descriptor
    try:
        path = os.path.abspath(os.fsdecode(target))
    except Exception:
        return
    for prefix in _active:
        if path == prefix.rstrip(os.sep) or path.startswith(prefix):
            _refused.append(path)
            raise GoldAccessError(f"gold barrier: {path} holds reference information and cannot be opened "
                                  f"during generation")


@contextmanager
def generation_phase(dataset_root: Path, extra_roots: Iterable[Path] = ()):
    """Refuse every open of reference information while the block runs."""
    global _installed, _active
    with _lock:
        if not _installed:
            sys.addaudithook(_hook)
            _installed = True
        previous, _active = _active, forbidden_prefixes(dataset_root, extra_roots)
    try:
        yield
    finally:
        _active = previous


def refused_opens() -> Tuple[str, ...]:
    """Every open the barrier refused in this process (for the manifest and the tests)."""
    return tuple(_refused)


def active() -> bool:
    return _active is not None
