#!/usr/bin/env python3
"""
run_evaluation.py

Batch-evaluate all SHACL shape files against the gold standard and export
results to a CSV.

Scans:
  out/generated_shapes/rinf-application-guide-v3-2-1/          → Generated Shapes (LLM), v3.2.1
  out/generated_shapes/rinf-application-guide-v1-6-1-from-pdf/ → Generated Shapes (LLM), v1.6.1
  out/integrations/priority-llm/                                → Integrated Shapes (priority on LLM)
  out/integrations/restrictive/                                  → Integrated Shapes (more restrictive)

Gold standards:
  v3.2.1 → resources/knowledge/era-shapes.ttl
  v1.6.1 → resources/knowledge/previous_version/era-shapes.ttl

Usage:
    python3 src/scripts/run_evaluation.py
    python3 src/scripts/run_evaluation.py --output out/results.csv
    python3 src/scripts/run_evaluation.py \
        --gold_v321 resources/knowledge/era-shapes.ttl \
        --gold_v161 resources/knowledge/previous_version/era-shapes.ttl
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Optional, Union


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

SCRIPT_DIR   = Path(__file__).resolve().parent          # src/scripts/
PROJECT_ROOT = SCRIPT_DIR.parent.parent                 # project root (two levels up)

# Allow imports from src/ (where evaluate_shacl_quality.py etc. live)
_SRC_DIR = PROJECT_ROOT / "src"
for _p in (str(_SRC_DIR), str(PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


from evaluate_shacl_quality import evaluate_shapes
from evaluate_sparql_constraints import evaluate as evaluate_sparql


PathLike = Union[str, Path]


def _resolve_input_path(path: PathLike) -> Path:
    """
    Resolve input paths robustly.

    Supports:
    - absolute paths
    - paths relative to the current working directory
    - paths relative to the project root

    This lets the script work both from:
      python3 src/scripts/run_evaluation.py
    and:
      cd src/scripts && python3 run_evaluation.py
    """
    p = Path(path)

    if p.is_absolute():
        return p

    cwd_candidate = (Path.cwd() / p).resolve()
    if cwd_candidate.exists():
        return cwd_candidate

    return (PROJECT_ROOT / p).resolve()


def _resolve_output_path(path: PathLike) -> Path:
    """
    Resolve output paths relative to the project root.
    The default results.csv is written at <project-root>/out/results.csv.
    """
    p = Path(path)

    if p.is_absolute():
        return p

    return (PROJECT_ROOT / p).resolve()


def _as_project_relative(path: Path) -> str:
    """
    Serialize paths as relative to the project root when possible.
    Used in the CSV so that gold_standard_file is written as
    'resources/knowledge/era-shapes.ttl' rather than an absolute path.
    """
    resolved = path.resolve()

    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


# ---------------------------------------------------------------------------
# Gold standard paths
# ---------------------------------------------------------------------------

DEFAULT_GOLD_V321 = "resources/knowledge/era-shapes.ttl"
DEFAULT_GOLD_V161 = "resources/knowledge/previous_version/era-shapes.ttl"


# ---------------------------------------------------------------------------
# Filename → metadata parsing
# ---------------------------------------------------------------------------

_MODEL_DISPLAY = {
    "gemma-3-12b":                 "Gemma 3 12B",
    "gpt-oss-120b":                "GPT-OSS 120B",
    "meta-llama-3-3-70b-instruct": "Llama 3.3 70B Instruct",
    "meta-llama3-3-70b-instruct":  "Llama 3.3 70B Instruct",
    "mixtral-8x7b":                "Mixtral 8x7B",
    "qwen3-next80b-a3b-instruct":  "Qwen3-Next 80B-A3B",
    "qwen3-next-80b-a3b-instruct": "Qwen3-Next 80B-A3B",
}

_ASTREA_RE = re.compile(r"_without_astrea")
_MERGE_RE  = re.compile(r"_(priority-llm|restrictive)$")


def _parse_filename(stem: str) -> Optional[dict]:
    """Parse a TTL filename stem into metadata fields."""
    if "v3-2-1" in stem or "v3.2.1" in stem:
        version = "3.2.1"
    elif "v1-6-1" in stem or "v1.6.1" in stem:
        version = "1.6.1"
    else:
        return None

    merge_m = _MERGE_RE.search(stem)
    if merge_m:
        raw_merge = merge_m.group(1)
        merge_label = {
            "priority-llm": "Integrated Shapes (with priority on LLM)",
            "restrictive":  "Integrated Shapes (with more restrictive constraint)",
        }[raw_merge]
        core = stem[: merge_m.start()]
    else:
        merge_label = "Generated Shapes (LLM)"
        core = stem

    without_astrea = bool(_ASTREA_RE.search(core))
    if without_astrea:
        core = _ASTREA_RE.sub("", core)

    temp_match = re.search(r"_t([\d.]+)$", core)
    if not temp_match:
        return None

    temperature = temp_match.group(1)
    before_temp = core[: temp_match.start()]

    prefix_re = re.compile(r"^rinf-application-guide-v[\d-]+-?(?:from-pdf)?_")
    m = prefix_re.match(before_temp)
    if not m:
        return None

    model_slug    = before_temp[m.end():]
    model_display = _MODEL_DISPLAY.get(model_slug, model_slug)

    return {
        "model":          model_display,
        "model_slug":     model_slug,
        "temperature":    temperature,
        "merge":          merge_label,
        "guide_version":  version,
        "without_astrea": without_astrea,
    }


# ---------------------------------------------------------------------------
# Scan directories
# ---------------------------------------------------------------------------

def _collect_files(
    output_v321: Path,
    output_v161: Path,
    priority_dir: Path,
    restrictive_dir: Path,
) -> list[dict]:
    entries = []

    for directory in (output_v321, output_v161, priority_dir, restrictive_dir):
        if not directory.exists():
            print(f"[WARN] Directory not found, skipping: {_as_project_relative(directory)}")
            continue

        for ttl in sorted(directory.glob("*.ttl")):
            meta = _parse_filename(ttl.stem)
            if meta:
                entries.append({"path": ttl, **meta})

    return entries


# ---------------------------------------------------------------------------
# CSV columns
# ---------------------------------------------------------------------------

CSV_COLUMNS = [
    "file",
    "model",
    "temperature",
    "without_astrea",
    "merge",
    "guide_version",
    "Target_classes_precision",
    "Target_classes_recall",
    "Target_classes_f1",
    "Property_paths_precision",
    "Property_paths_recall",
    "Property_paths_f1",
    "Value_constraints_precision",
    "Value_constraints_recall",
    "Value_constraints_f1",
    "SPARQLConstraint_affectedClass_precision",
    "SPARQLConstraint_affectedClass_recall",
    "SPARQLConstraint_affectedClass_f1",
    "SPARQLConstraint_affectedProperty_precision",
    "SPARQLConstraint_affectedProperty_recall",
    "SPARQLConstraint_affectedProperty_f1",
    "SPARQLConstraint_affectedClass_and_affectedProperty_precision",
    "SPARQLConstraint_affectedClass_and_affectedProperty_recall",
    "SPARQLConstraint_affectedClass_and_affectedProperty_f1",
    "gold_standard_file",
]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch-evaluate SHACL shapes and export metrics to CSV."
    )
    parser.add_argument(
        "--output",
        default="out/results.csv",
        help="Output CSV path relative to project root (default: out/results.csv)",
    )
    parser.add_argument(
        "--gold_v321",
        default=DEFAULT_GOLD_V321,
        help=f"Gold standard for v3.2.1 (default: {DEFAULT_GOLD_V321})",
    )
    parser.add_argument(
        "--gold_v161",
        default=DEFAULT_GOLD_V161,
        help=f"Gold standard for v1.6.1 (default: {DEFAULT_GOLD_V161})",
    )
    parser.add_argument(
        "--output_v321",
        default="out/generated_shapes/rinf-application-guide-v3-2-1",
        help="Directory with raw v3.2.1 outputs",
    )
    parser.add_argument(
        "--output_v161",
        default="out/generated_shapes/rinf-application-guide-v1-6-1-from-pdf",
        help="Directory with raw v1.6.1 outputs",
    )
    parser.add_argument(
        "--priority_dir",
        default="out/integrations/priority-llm",
        help="Directory with priority-llm merged outputs",
    )
    parser.add_argument(
        "--restrictive_dir",
        default="out/integrations/restrictive",
        help="Directory with restrictive merged outputs",
    )

    args = parser.parse_args()

    output_path = _resolve_output_path(args.output)

    gold_map = {
        "3.2.1": _resolve_input_path(args.gold_v321),
        "1.6.1": _resolve_input_path(args.gold_v161),
    }

    for version, gold_path in gold_map.items():
        if not gold_path.exists():
            print(
                f"[ERROR] Gold standard not found for v{version}: "
                f"{_as_project_relative(gold_path)}",
                file=sys.stderr,
            )
            sys.exit(1)

    entries = _collect_files(
        _resolve_input_path(args.output_v321),
        _resolve_input_path(args.output_v161),
        _resolve_input_path(args.priority_dir),
        _resolve_input_path(args.restrictive_dir),
    )

    if not entries:
        print("[ERROR] No TTL files found. Check the directory paths.", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(entries)} file(s) to evaluate.\n")

    rows   = []
    errors = []

    for i, entry in enumerate(entries, 1):
        pred_path = entry["path"]
        gold_path = gold_map[entry["guide_version"]]

        print(f"[{i:>3}/{len(entries)}] {pred_path.name}")

        # ── SHACL quality evaluation ─────────────────────────────────────
        try:
            result = evaluate_shapes(str(gold_path), str(pred_path))
            m  = result["metrics"]
            tc = m["target_classes"]
            pp = m["property_paths"]
            vc = m["value_constraints"]
        except Exception as e:
            print(f"         [FAILED — evaluate_shapes] {e}", file=sys.stderr)
            errors.append({
                "file":  _as_project_relative(pred_path),
                "error": f"evaluate_shapes: {e}",
            })
            continue

        # ── SPARQL constraint evaluation ─────────────────────────────────
        try:
            sparql_result = evaluate_sparql(str(gold_path), str(pred_path))
            sc_cls  = sparql_result["affected_class"]
            sc_prop = sparql_result["affected_property"]
            sc_pair = sparql_result["pair_class_property"]
        except Exception as e:
            print(f"         [WARN — evaluate_sparql] {e} — filling with 0", file=sys.stderr)
            zero    = {"precision": 0.0, "recall": 0.0, "f1": 0.0}
            sc_cls  = zero
            sc_prop = zero
            sc_pair = zero

        row = {
            "file":            pred_path.name,
            "model":           entry["model"],
            "temperature":     entry["temperature"],
            "without_astrea":  entry["without_astrea"],
            "merge":           entry["merge"],
            "guide_version":   f'"{entry["guide_version"]}"',

            # SHACL quality
            "Target_classes_precision":    tc["precision"],
            "Target_classes_recall":       tc["recall"],
            "Target_classes_f1":           tc["f1"],
            "Property_paths_precision":    pp["precision"],
            "Property_paths_recall":       pp["recall"],
            "Property_paths_f1":           pp["f1"],
            "Value_constraints_precision": vc["precision"],
            "Value_constraints_recall":    vc["recall"],
            "Value_constraints_f1":        vc["f1"],

            # SPARQL constraints
            "SPARQLConstraint_affectedClass_precision":                         sc_cls["precision"],
            "SPARQLConstraint_affectedClass_recall":                            sc_cls["recall"],
            "SPARQLConstraint_affectedClass_f1":                                sc_cls["f1"],
            "SPARQLConstraint_affectedProperty_precision":                      sc_prop["precision"],
            "SPARQLConstraint_affectedProperty_recall":                         sc_prop["recall"],
            "SPARQLConstraint_affectedProperty_f1":                             sc_prop["f1"],
            "SPARQLConstraint_affectedClass_and_affectedProperty_precision":    sc_pair["precision"],
            "SPARQLConstraint_affectedClass_and_affectedProperty_recall":       sc_pair["recall"],
            "SPARQLConstraint_affectedClass_and_affectedProperty_f1":           sc_pair["f1"],

            "gold_standard_file": _as_project_relative(gold_path),
        }

        rows.append(row)

        print(
            f"         TC_F1={tc['f1']:.4f}  "
            f"PP_F1={pp['f1']:.4f}  "
            f"VC_F1={vc['f1']:.4f}  "
            f"SPARQL_prop_F1={sc_prop['f1']:.4f}"
        )

    # ── Write CSV ────────────────────────────────────────────────────────────
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=CSV_COLUMNS, delimiter=";", quoting=csv.QUOTE_ALL
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'=' * 60}")
    print(f"  Evaluated : {len(rows)} file(s)")
    print(f"  Failed    : {len(errors)} file(s)")
    print(f"  CSV       : {_as_project_relative(output_path)}")
    print(f"{'=' * 60}")

    if errors:
        print("\nFailed files:")
        for e in errors:
            print(f"  {e['file']}: {e['error']}")


if __name__ == "__main__":
    main()