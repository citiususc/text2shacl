"""NL2SHACL-Dataset as generation inputs: descriptions and ontology snippets only.

The dataset is used frozen at ``DATASET_COMMIT`` (``external/nl2shacl/dataset``).
Per subset ``<s>``, this loader opens exactly two files:

    <s>-dataset/<s>-descriptions.jsonl         {"id", "label", "description"}
    <s>-dataset/<s>-ontology_snippets.jsonl    {"id", "label", "ontology_snippet"}

and nothing else: never ``<s>-dataset/shacl/`` (the reference SHACL), nor the
full ontologies (``ontology/``) or the framework's prompt files (``llm/``).

A case is a record that has a description, joined by ``id`` to its snippet.
Snippets without a description are not cases: the dataset has one, expected
(``KNOWN_ORPHAN_SNIPPETS``), recorded in the audit; any other is an error.

Both records also carry ``label``: the name of the reference node shape (for
instance ``snik:EntityTypeShape``), which comes from the reference SHACL. It is
kept only in the raw records, for audit, and is never a case input.

Evaluation protocols (``PROTOCOLS``):

    paper   the published experiment: per subset, the LAST description record in
            the file's own order is the one-shot example of the baseline prompts
            (``generate_prompts.py``: ``ids[-1]``) and is held out; the other
            records are evaluated (234 of 240)
    all     every case (240), for diagnosis only — never a published comparison
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

DATASET_COMMIT = "1115fea06a9d2a148a89571fedb9858ec3e01b41"
DEFAULT_DATASET_ROOT = Path(__file__).resolve().parents[2] / "external" / "nl2shacl" / "dataset"
KNOWN_ORPHAN_SNIPPETS = frozenset({"invoice-78"})
PROTOCOLS = ("paper", "all")
DESCRIPTION_KEYS = frozenset({"id", "label", "description"})
SNIPPET_KEYS = frozenset({"id", "label", "ontology_snippet"})


class DatasetError(Exception):
    """The dataset cannot be loaded as the frozen benchmark."""


class WrongDatasetCommit(DatasetError):
    """The dataset is not at ``DATASET_COMMIT``, or its input files are modified."""


class UnexpectedRecord(DatasetError):
    """A record, field or line of an unexpected structure or type."""


class DuplicateRecord(DatasetError):
    """Two records with one id in a file, or one JSON key twice in an object."""


class MissingSnippet(DatasetError):
    """A description without its ontology snippet."""


class UnexpectedOrphan(DatasetError):
    """A snippet without a description that is not a known orphan."""


@dataclass(frozen=True)
class BenchmarkCase:
    """One executable case: what a system is given (``description``) and the
    ontology snippet to adapt (``snippet``, the record's ``ontology_snippet``).
    ``raw_description_record`` and ``raw_snippet_record`` are the records as
    read, for audit only (they hold the gold-derived ``label``)."""

    case_id: str
    subset: str
    description: str
    snippet: Mapping[str, Any]
    raw_description_record: Mapping[str, Any]
    raw_snippet_record: Mapping[str, Any]


@dataclass(frozen=True)
class InputFile:
    path: str  # relative to the dataset root
    sha256: str
    records: int


@dataclass(frozen=True)
class DatasetAudit:
    commit: Optional[str]  # None only when verification was explicitly disabled
    subsets: Tuple[str, ...]
    files_read: Tuple[InputFile, ...]
    description_count: int
    snippet_count: int
    case_count: int
    orphan_snippets: Tuple[str, ...]


@dataclass(frozen=True)
class BenchmarkDataset:
    cases: Tuple[BenchmarkCase, ...]
    audit: DatasetAudit
    # Per subset, the description ids in the file's own order (the official scripts' order).
    description_order: Mapping[str, Tuple[str, ...]] = None

    def raw_ids(self) -> Tuple[str, ...]:
        """Every case id, in the dataset's order (subset, then number)."""
        return tuple(case.case_id for case in self.cases)

    def one_shot_ids(self, protocol: str = "paper") -> Tuple[str, ...]:
        """The held-out ids: under ``paper``, each subset's last description record in its file's order (the
        baseline prompts' one-shot example, never evaluated); none under ``all``."""
        _check_protocol(protocol)
        if protocol == "all":
            return ()
        return tuple(self.description_order[subset][-1] for subset in self.audit.subsets)

    def evaluation_ids(self, protocol: str = "paper") -> Tuple[str, ...]:
        """The evaluated ids, in the dataset's order: every case but the held-out ones."""
        held_out = set(self.one_shot_ids(protocol))
        return tuple(case_id for case_id in self.raw_ids() if case_id not in held_out)

    def subset_of(self, case_id: str) -> str:
        return case_id.rsplit("-", 1)[0]


def _check_protocol(protocol: str) -> None:
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {', '.join(PROTOCOLS)}, not {protocol!r}")


def dataset_commit(root: Path) -> str:
    """The HEAD commit of the dataset repository at ``root``."""
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True, capture_output=True,
                              text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise WrongDatasetCommit(f"cannot read the commit of {root}: {exc}") from exc


def _verify(root: Path, expected_commit: str, relative_paths: List[str]) -> str:
    commit = dataset_commit(root)
    if commit != expected_commit:
        raise WrongDatasetCommit(f"{root} is at {commit}, not at the frozen {expected_commit}")
    status = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", *relative_paths],
                            check=True, capture_output=True, text=True).stdout.strip()
    if status:
        raise WrongDatasetCommit(f"input files differ from commit {expected_commit}: {status}")
    return commit


def _no_duplicate_keys(where: str):
    def hook(pairs):
        keys = [key for key, _ in pairs]
        duplicated = sorted({key for key in keys if keys.count(key) > 1})
        if duplicated:
            raise DuplicateRecord(f"{where}: JSON key(s) {duplicated} appear twice in one object")
        return dict(pairs)
    return hook


def _read_jsonl(root: Path, relative: str) -> Tuple[List[dict], InputFile]:
    data = (root / relative).read_bytes()
    records = []
    for number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        where = f"{relative}:{number}"
        if not line.strip():
            raise UnexpectedRecord(f"{where}: an empty line")
        record = json.loads(line, object_pairs_hook=_no_duplicate_keys(where))
        if not isinstance(record, dict):
            raise UnexpectedRecord(f"{where}: a record is a JSON object, not {type(record).__name__}")
        records.append(record)
    return records, InputFile(relative, hashlib.sha256(data).hexdigest(), len(records))


def _check_record(record: dict, keys, where: str, subset: str) -> str:
    if set(record) != keys:
        raise UnexpectedRecord(f"{where}: fields {sorted(record)}, expected {sorted(keys)}")
    case_id = record["id"]
    if not isinstance(case_id, str) or not re.fullmatch(rf"{re.escape(subset)}-\d+", case_id):
        raise UnexpectedRecord(f"{where}: id {case_id!r} is not '{subset}-<n>'")
    for field in sorted(keys - {"id"}):
        expected = dict if field == "ontology_snippet" else str
        if not isinstance(record[field], expected):
            raise UnexpectedRecord(f"{where} ({case_id}): field {field!r} is a {type(record[field]).__name__}, "
                                   f"not a {expected.__name__}")
    return case_id


def _by_id(records: List[dict], keys, relative: str, subset: str) -> Dict[str, dict]:
    by_id: Dict[str, dict] = {}
    for number, record in enumerate(records, start=1):
        case_id = _check_record(record, keys, f"{relative}:{number}", subset)
        if case_id in by_id:
            raise DuplicateRecord(f"{relative}: id {case_id} appears twice")
        by_id[case_id] = record
    return by_id


def _order(case_id: str) -> Tuple[str, int]:
    subset, number = case_id.rsplit("-", 1)
    return subset, int(number)


def load_dataset(root: Path = DEFAULT_DATASET_ROOT, *,
                 expected_commit: Optional[str] = DATASET_COMMIT) -> BenchmarkDataset:
    """The executable cases, ordered by subset name and then by case number.

    ``expected_commit=None`` disables the commit check; it is meant for test
    fixtures only (a temporary directory holding the input files)."""
    root = Path(root)
    subsets = sorted(p.name[:-len("-dataset")] for p in root.iterdir()
                     if p.is_dir() and p.name.endswith("-dataset"))
    if not subsets:
        raise UnexpectedRecord(f"{root}: no <subset>-dataset directory")
    relative_paths = [f"{s}-dataset/{s}-{kind}.jsonl" for s in subsets for kind in ("descriptions",
                                                                                     "ontology_snippets")]
    commit = _verify(root, expected_commit, relative_paths) if expected_commit is not None else None

    cases: List[BenchmarkCase] = []
    files: List[InputFile] = []
    orphans: List[str] = []
    order: Dict[str, Tuple[str, ...]] = {}
    descriptions = snippets = 0
    for subset in subsets:
        description_path = f"{subset}-dataset/{subset}-descriptions.jsonl"
        snippet_path = f"{subset}-dataset/{subset}-ontology_snippets.jsonl"
        description_records, description_file = _read_jsonl(root, description_path)
        snippet_records, snippet_file = _read_jsonl(root, snippet_path)
        files += [description_file, snippet_file]
        by_description = _by_id(description_records, DESCRIPTION_KEYS, description_path, subset)
        by_snippet = _by_id(snippet_records, SNIPPET_KEYS, snippet_path, subset)
        descriptions += len(by_description)
        snippets += len(by_snippet)
        order[subset] = tuple(record["id"] for record in description_records)
        for case_id, record in by_description.items():
            if case_id not in by_snippet:
                raise MissingSnippet(f"{description_path}: {case_id} has no record in {snippet_path}")
            snippet_record = by_snippet[case_id]
            cases.append(BenchmarkCase(case_id=case_id, subset=subset, description=record["description"],
                                       snippet=snippet_record["ontology_snippet"],
                                       raw_description_record=record, raw_snippet_record=snippet_record))
        for case_id in sorted(set(by_snippet) - set(by_description), key=_order):
            if case_id not in KNOWN_ORPHAN_SNIPPETS:
                raise UnexpectedOrphan(f"{snippet_path}: {case_id} has no description and is not a known orphan")
            orphans.append(case_id)

    cases.sort(key=lambda case: _order(case.case_id))
    audit = DatasetAudit(commit=commit, subsets=tuple(subsets), files_read=tuple(files),
                         description_count=descriptions, snippet_count=snippets, case_count=len(cases),
                         orphan_snippets=tuple(sorted(orphans, key=_order)))
    return BenchmarkDataset(cases=tuple(cases), audit=audit, description_order=order)
