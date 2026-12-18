"""Build SUMMARY.csv for the published NL2SHACL campaigns.

    python evaluation/results/build_summary.py            # writes next to this script
    python evaluation/results/build_summary.py --check    # exit 1 if SUMMARY.csv is out of date

Every number is copied from a campaign's native evaluation outputs
(``evaluation/metrics/overall.json`` and ``evaluation/metrics/by_subset.json``) or
counted from its ``results.jsonl`` (generation status). Nothing is recomputed,
re-evaluated, inferred or averaged: a dataset average is never used as a global
value, and a metric whose denominator is zero is left blank (not zero).
Standard library only; deterministic output (no timestamps).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ["full-gpt-oss-120b", "full-gpt-oss-20b", "full-llama-3.3-70b", "full-qwen3-next-80b", "few-shot",
         "without-understanding", "without-decomposer", "without-semantic-ir", "without-correction"]
DATASETS = ["chemrof", "dbpedia", "dcat", "epo", "invoice", "snik"]
WORKFLOW_LABELS = {"full": "Full", "few_shot": "Few-shot", "without_understanding": "Without Understanding",
                   "without_decomposer": "Without Decomposer", "without_semantic_ir": "Without Semantic IR",
                   "without_correction": "Without Correction"}
COLUMNS = ["campaign", "run_id", "workflow", "model", "max_new_tokens", "scope", "N",
           "ready", "review_required", "failed",
           "rdf_valid", "rdf_vr_den", "rdf_vr",
           "spec_valid", "spec_vr_den", "spec_vr",
           "vocab_valid", "vocab_vr_den", "vocab_vr",
           "emr_num", "emr_den", "emr",
           "pms_sum", "pms_den", "pms",
           "aser_equivalent", "aser_determined", "aser",
           "aser_e2e_den", "aser_e2e",
           "aser_non_equivalent", "aser_undetermined", "aser_failed_evaluation", "aser_not_evaluated",
           "ler_equivalent", "ler_determined", "ler", "ler_run",
           "ler_non_equivalent", "ler_undetermined", "ler_failed_evaluation", "ler_not_evaluated",
           "source"]


def _campaigns(root: Path):
    found = [p.name for p in root.iterdir() if (p / "manifest.json").is_file()
             and (p / "evaluation/metrics/overall.json").is_file()]
    unknown = sorted(set(found) - set(ORDER))
    return [n for n in ORDER if n in found] + unknown


def _value(v):
    return "" if v is None else repr(v) if isinstance(v, float) else str(v)


def _rows_for(root: Path, name: str):
    run = root / name
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    overall = json.loads((run / "evaluation/metrics/overall.json").read_text(encoding="utf-8"))
    by_subset = json.loads((run / "evaluation/metrics/by_subset.json").read_text(encoding="utf-8"))["metrics"]
    t2s = manifest["config"]["normalized"]["text2shacl"]
    model = t2s["inference"]["model"]
    budget = t2s["inference"]["max_new_tokens"]
    overrides = sorted({v["max_new_tokens"] for v in (t2s["inference"].get("agents") or {}).values()
                        if isinstance(v, dict) and "max_new_tokens" in v})
    budget_text = str(budget) + ("" if not overrides or overrides == [budget] else
                                 " (" + "/".join(str(o) for o in overrides) + " for some roles)")
    status = {}
    for line in (run / "results.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            for scope in ("Global", rec["subset"]):
                counts = status.setdefault(scope, {"READY": 0, "REVIEW_REQUIRED": 0, "FAILED": 0})
                counts[rec["status"]] = counts.get(rec["status"], 0) + 1
    rows = []
    for scope, metrics, source in [("Global", overall["metrics"], "evaluation/metrics/overall.json")] + \
            [(d, by_subset[d], "evaluation/metrics/by_subset.json") for d in DATASETS]:
        m = metrics
        c = lambda key, view="canonical": m[key][view]
        counts = status.get(scope, {"READY": 0, "REVIEW_REQUIRED": 0, "FAILED": 0})
        aser_counts, ler_counts = m["ASER_counts"], m["LER_counts"]
        rows.append({
            "campaign": name, "run_id": manifest["run_id"], "workflow": WORKFLOW_LABELS.get(manifest["system"]["name"], manifest["system"]["name"]),
            "model": model, "max_new_tokens": budget_text, "scope": scope, "N": m["N"],
            "ready": counts["READY"], "review_required": counts["REVIEW_REQUIRED"], "failed": counts["FAILED"],
            "rdf_valid": c("RDF_VR")["numerator"], "rdf_vr_den": c("RDF_VR")["denominator"], "rdf_vr": c("RDF_VR")["value"],
            "spec_valid": c("Spec_VR")["numerator"], "spec_vr_den": c("Spec_VR")["denominator"], "spec_vr": c("Spec_VR")["value"],
            "vocab_valid": c("Vocab_VR")["numerator"], "vocab_vr_den": c("Vocab_VR")["denominator"], "vocab_vr": c("Vocab_VR")["value"],
            "emr_num": c("EMR")["numerator"], "emr_den": c("EMR")["denominator"], "emr": c("EMR")["value"],
            "pms_sum": c("PMS")["sum"], "pms_den": c("PMS")["denominator"], "pms": c("PMS")["value"],
            "aser_equivalent": c("ASER")["numerator"], "aser_determined": c("ASER")["denominator"], "aser": c("ASER")["value"],
            "aser_e2e_den": c("ASER", "figure_caption_and_site")["denominator"], "aser_e2e": c("ASER", "figure_caption_and_site")["value"],
            "aser_non_equivalent": aser_counts["non_equivalent"], "aser_undetermined": aser_counts["undetermined_paper"],
            "aser_failed_evaluation": aser_counts["failed_evaluation"], "aser_not_evaluated": aser_counts["not_evaluated"],
            "ler_equivalent": c("LER")["numerator"], "ler_determined": c("LER")["denominator"], "ler": c("LER")["value"],
            "ler_run": m["LER"]["coverage"]["run"],
            "ler_non_equivalent": ler_counts["non_equivalent"], "ler_undetermined": ler_counts["undetermined"],
            "ler_failed_evaluation": ler_counts["failed_evaluation"], "ler_not_evaluated": ler_counts["not_evaluated"],
            "source": f"{name}/{source}",
        })
        if c("ASER", "figure_caption_and_site")["numerator"] != c("ASER")["numerator"]:
            raise ValueError(f"{name}/{scope}: ASER end-to-end numerator differs from the canonical one")
    return rows


def build(root: Path):
    rows = [r for name in _campaigns(root) for r in _rows_for(root, name)]
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: _value(r[k]) for k in COLUMNS})
    return out.getvalue()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=HERE, help="directory holding the campaign folders")
    parser.add_argument("--check", action="store_true", help="only verify that SUMMARY.csv is up to date")
    args = parser.parse_args(argv)
    csv_text = build(args.root)
    targets = {args.root / "SUMMARY.csv": csv_text}
    if args.check:
        stale = [p.name for p, text in targets.items() if not p.is_file() or p.read_text(encoding="utf-8") != text]
        print("up to date" if not stale else "out of date: " + ", ".join(stale))
        return 1 if stale else 0
    for path, text in targets.items():
        path.write_text(text, encoding="utf-8")
    print(f"wrote {', '.join(p.name for p in targets)} ({csv_text.count(chr(10)) - 1} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
