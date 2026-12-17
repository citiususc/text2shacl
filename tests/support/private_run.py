"""Locate authoritative files in layout-sensitive runtime regression checks.

These checks retain their original continuity/semantic assertions. The public
allowlist is checked separately by the public output contract suites.
"""
from pathlib import Path
from text2shacl.runtime.persistence.state_store import paths_for_state, resolve_run
from text2shacl.runtime.persistence.records import PersistenceError


def private_run(directory):
    path = Path(directory).absolute()
    if paths_for_state(path):
        return str(path)
    for parent in (path, *path.parents):
        if not parent.is_dir():
            continue
        try:
            paths = resolve_run(parent)
        except (PersistenceError, OSError):
            continue
        return str(paths.state_dir / path.relative_to(parent))
    return str(path)
