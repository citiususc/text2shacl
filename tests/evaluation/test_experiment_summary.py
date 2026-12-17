"""evaluation/results/build_summary.py: copied values, blanks for zero denominators, deterministic output and the
published SUMMARY files. Synthetic campaigns plus the stored native metrics; no model, network or evaluation."""
import csv
import importlib.util
import io
import json
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXPERIMENTS = REPO / "evaluation" / "results"
_spec = importlib.util.spec_from_file_location("build_summary", EXPERIMENTS / "build_summary.py")
summary = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(summary)

CHECKS = 0


def check(condition, message):
    global CHECKS
    CHECKS += 1
    if not condition:
        raise AssertionError(message)


def ratio(num, den):
    return {"numerator": num, "denominator": den, "value": None if not den else num / den}


def metrics(n, valid, aser_eq, aser_det, ler_eq=0, ler_det=0):
    view = lambda r: {"canonical": r, "figure_caption_and_site": r}
    return {
        "N": n,
        "RDF_VR": view(ratio(valid, n)), "Spec_VR": view(ratio(valid, valid)), "Vocab_VR": view(ratio(valid, valid)),
        "EMR": view(ratio(0, valid)), "PMS": view({"sum": 0.5, "denominator": valid, "value": 0.5 / valid if valid else None}),
        "ASER": {"canonical": ratio(aser_eq, aser_det), "figure_caption_and_site": ratio(aser_eq, n)},
        "ASER_counts": {"non_equivalent": aser_det - aser_eq, "undetermined_paper": 0, "failed_evaluation": 0,
                        "not_evaluated": n - aser_det},
        "LER": {"canonical": ratio(ler_eq, ler_det), "coverage": {"run": valid}},
        "LER_counts": {"non_equivalent": ler_det - ler_eq, "undetermined": valid - ler_det, "failed_evaluation": 0,
                       "not_evaluated": n - valid},
    }


def write_campaign(root, name, statuses):
    run = root / name
    (run / "evaluation" / "metrics").mkdir(parents=True)
    manifest = {"run_id": "synthetic-" + name, "system": {"name": "full"},
                "config": {"normalized": {"text2shacl": {"inference": {"model": "m", "max_new_tokens": 100}}}}}
    (run / "manifest.json").write_text(json.dumps(manifest))
    results = [{"subset": d, "status": s} for d, s in statuses]
    (run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    n = len(results)
    valid = sum(s != "FAILED" for _, s in statuses)
    (run / "evaluation" / "metrics" / "overall.json").write_text(json.dumps({"metrics": metrics(n, valid, 1, valid)}))
    by_subset = {}
    for d in summary.DATASETS:
        rows = [s for sd, s in statuses if sd == d]
        v = sum(s != "FAILED" for s in rows)
        by_subset[d] = metrics(len(rows), v, min(1, v), v)
    (run / "evaluation" / "metrics" / "by_subset.json").write_text(json.dumps({"metrics": by_subset}))


def synthetic():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        statuses = [("chemrof", "READY"), ("chemrof", "FAILED"), ("dcat", "REVIEW_REQUIRED")]
        write_campaign(root, "zz-extra", statuses)
        write_campaign(root, "few-shot", statuses)
        csv_text = summary.build(root)
        again = summary.build(root)
        check(csv_text == again, "the output is deterministic")
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        check(len(rows) == 2 * 7, "one global row and six dataset rows per campaign")
        check([r["campaign"] for r in rows[::7]] == ["few-shot", "zz-extra"], "known order first, then unknown names")
        g = rows[0]
        check(g["scope"] == "Global" and g["N"] == "3", "global row comes from overall.json")
        check((g["ready"], g["review_required"], g["failed"]) == ("1", "1", "1"), "status counted from results.jsonl")
        check(g["rdf_valid"] == "2" and g["rdf_vr_den"] == "3" and g["rdf_vr"] == repr(2 / 3), "values copied with full precision")
        check(g["aser_e2e_den"] == "3", "end-to-end ASER keeps N as denominator")
        snik = next(r for r in rows[:7] if r["scope"] == "snik")
        check(snik["N"] == "0" and snik["rdf_vr"] == "" and snik["aser"] == "", "a zero denominator is left blank")
        check(snik["ready"] == "0", "datasets without records report zero counts")
        check(summary.main(["--root", str(root), "--check"]) == 1, "--check reports missing files")
        check(summary.main(["--root", str(root)]) == 0, "writing succeeds")
        check(summary.main(["--root", str(root), "--check"]) == 0, "--check accepts what it wrote")
        (root / "SUMMARY.csv").write_text(csv_text.replace("few-shot", "edited", 1))
        check(summary.main(["--root", str(root), "--check"]) == 1, "--check detects an edited file")


# Global canonical RDF/Spec numerators and ASER equivalent/determined of the published campaigns.
PUBLISHED = {
    "full-gpt-oss-120b": (224, 223, 150, 193), "full-gpt-oss-20b": (196, 196, 120, 171),
    "full-llama-3.3-70b": (197, 187, 115, 167), "full-qwen3-next-80b": (204, 200, 113, 174),
    "few-shot": (223, 222, 155, 191), "without-understanding": (87, 87, 64, 78),
    "without-decomposer": (176, 176, 121, 161), "without-semantic-ir": (165, 164, 88, 146),
    "without-correction": (185, 184, 130, 164),
}


def published():
    check(summary.main(["--root", str(EXPERIMENTS), "--check"]) == 0, "SUMMARY.csv matches the native metrics")
    rows = list(csv.DictReader(io.StringIO((EXPERIMENTS / "SUMMARY.csv").read_text(encoding="utf-8"))))
    check([r["campaign"] for r in rows[::7]] == summary.ORDER, "the nine campaigns in the documented order")
    for r in rows:
        if r["scope"] == "Global":
            got = tuple(int(r[k]) for k in ("rdf_valid", "spec_valid", "aser_equivalent", "aser_determined"))
            check(r["N"] == "234" and got == PUBLISHED[r["campaign"]], f"{r['campaign']}: published global values")


synthetic()
published()
print(f"{CHECKS} checks, all passed")
