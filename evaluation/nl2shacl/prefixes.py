"""The prefixes the published translator input shows, as Text2SHACL request prefixes.

The baseline prompts (``generate_prompts.py`` of the framework) print a prefix
block per record: the subset's ``llm/prefixes.json`` filtered by the official
``filter_prefixes`` — the fixed prefixes (``""``, ``sh``, ``rdf``, ``xsd``,
``owl``, ``rdfs``) plus every prefix whose namespace starts one of the record's
snippet URIs. Under the ``paper`` input protocol Text2SHACL receives the same
bindings as ``GenerationRequest.prefixes``.

In Text2SHACL request prefixes only ever render names (QNames when the document is
serialized; which prefix names the shape namespace): they add no ontology fact,
no target, no restriction and are never evidence. A binding Text2SHACL's prefix
policy cannot represent — the empty prefix ``""``, or a namespace that is not a
single absolute IRI (the DCAT file maps ``""`` to a JSON list) — is left out
and recorded (``dropped``): it could only have changed how a name is written.

The official filter is used as published (imported from the pinned framework
checkout, never copied); this module never opens the dataset's reference
SHACL, its one-shot example (``llm/example.txt``) or its full ontologies.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Tuple

_PREFIX_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*$")
_IRI = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:[^\s<>\"{}|\\^`]*$")


@dataclass(frozen=True)
class PrefixPolicy:
    """What one record's paper prefixes are: the bindings exposed to Text2SHACL, the
    ones left out (prefix, namespace as given, why) and the file they came from."""

    exposed: Mapping[str, str]
    dropped: Tuple[Tuple[str, str, str], ...]
    source: str
    source_sha256: str


@lru_cache(maxsize=4)
def official_prompt_module(framework_root: str):
    """The framework's ``generate_prompts.py`` as a module (its functions only; nothing runs at import),
    loaded without writing bytecode into the external checkout."""
    path = Path(framework_root) / "NL2SHACL-Translator" / "generate_prompts.py"
    spec = importlib.util.spec_from_file_location("nl2shacl_official_generate_prompts", path)
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def prefixes_path(dataset_root: Path, subset: str) -> Path:
    return Path(dataset_root) / f"{subset}-dataset" / "llm" / "prefixes.json"


def paper_prefixes(dataset_root: Path, framework_root: Path, subset: str,
                   snippet: Mapping[str, object]) -> PrefixPolicy:
    """One record's prefixes under the paper input protocol (see the module docstring)."""
    path = prefixes_path(dataset_root, subset)
    data = path.read_bytes()
    official = official_prompt_module(str(framework_root))
    all_prefixes = json.loads(data.decode("utf-8"))
    clean = official.strip_excluded_keys(dict(snippet))
    filtered = official.filter_prefixes(all_prefixes, clean)
    exposed, dropped = {}, []
    for prefix, namespace in sorted(filtered.items(), key=lambda item: item[0]):
        if not _PREFIX_NAME.match(prefix):
            dropped.append((prefix, json.dumps(namespace), "the empty prefix is not part of Text2SHACL's prefix policy"))
        elif not isinstance(namespace, str) or not _IRI.match(namespace):
            dropped.append((prefix, json.dumps(namespace), "the namespace is not one absolute IRI"))
        elif namespace in exposed.values():
            dropped.append((prefix, namespace, "the namespace is already bound to another exposed prefix"))
        else:
            exposed[prefix] = namespace
    relative = f"{subset}-dataset/llm/prefixes.json"
    return PrefixPolicy(exposed=exposed, dropped=tuple(dropped), source=relative,
                        source_sha256=hashlib.sha256(data).hexdigest())
