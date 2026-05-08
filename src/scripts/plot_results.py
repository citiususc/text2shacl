#!/usr/bin/env python3
"""
plot_results.py

Generates 6 figures (3 SHACL quality + 3 SPARQL constraint metrics),
each showing a grouped bar chart (Precision / Recall) with a superimposed
line plot (F1) per model.

Only rows with merge == "Generated Shapes (LLM)" are used.
Values are averaged across all executions per model.

Usage:
    python3 src/scripts/plot_results.py
    python3 src/scripts/plot_results.py --csv out/results.csv --out out/figures
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Paths — anchored to project root so the module works regardless of the
# working directory from which the process is launched.
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
C_PRECISION = "#3D405B"
C_RECALL    = "#81B29A"
C_F1        = "#cd7962"
C_GRID      = "#FFFFFF"


# ---------------------------------------------------------------------------
# Metrics to plot
# ---------------------------------------------------------------------------
METRICS = [
    {
        "title":     "Target Classes / LLM",
        "precision": "Target_classes_precision",
        "recall":    "Target_classes_recall",
        "f1":        "Target_classes_f1",
        "filename":  "target_classes.pdf",
    },
    {
        "title":     "Property Paths / LLM",
        "precision": "Property_paths_precision",
        "recall":    "Property_paths_recall",
        "f1":        "Property_paths_f1",
        "filename":  "property_paths.pdf",
    },
    {
        "title":     "Value Constraints / LLM",
        "precision": "Value_constraints_precision",
        "recall":    "Value_constraints_recall",
        "f1":        "Value_constraints_f1",
        "filename":  "value_constraints.pdf",
    },
    {
        "title":     "Affected Class / LLM (SPARQL Constraints)",
        "precision": "SPARQLConstraint_affectedClass_precision",
        "recall":    "SPARQLConstraint_affectedClass_recall",
        "f1":        "SPARQLConstraint_affectedClass_f1",
        "filename":  "sparql_affectedClass.pdf",
    },
    {
        "title":     "Affected Property / LLM (SPARQL Constraints)",
        "precision": "SPARQLConstraint_affectedProperty_precision",
        "recall":    "SPARQLConstraint_affectedProperty_recall",
        "f1":        "SPARQLConstraint_affectedProperty_f1",
        "filename":  "sparql_affectedProperty.pdf",
    },
    {
        "title":     "Affected Class & Affected Property / LLM (SPARQL Constraints)",
        "precision": "SPARQLConstraint_affectedClass_and_affectedProperty_precision",
        "recall":    "SPARQLConstraint_affectedClass_and_affectedProperty_recall",
        "f1":        "SPARQLConstraint_affectedClass_and_affectedProperty_f1",
        "filename":  "sparql_affectedClass_and_affectedProperty.pdf",
    },
]

MODEL_ORDER = [
    "Gemma 3 12B",
    "GPT-OSS 120B",
    "Llama 3.3 70B Instruct",
    "Mixtral 8x7B",
    "Qwen3-Next 80B-A3B",
]

MODEL_LABELS = {
    "Gemma 3 12B":            "Gemma 3\n12B",
    "GPT-OSS 120B":           "GPT-OSS\n120B",
    "Llama 3.3 70B Instruct": "Llama 3.3\n70B",
    "Mixtral 8x7B":           "Mixtral\n8x7B",
    "Qwen3-Next 80B-A3B":     "Qwen3-Next\n80B-A3B",
}


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_metric(ax: plt.Axes, data: pd.DataFrame, metric: dict) -> None:
    models = [m for m in MODEL_ORDER if m in data.index]
    x      = np.arange(len(models)) * 0.65
    bar_w  = 0.25
    offset = bar_w / 2

    precision = data.loc[models, metric["precision"]].values
    recall    = data.loc[models, metric["recall"]].values
    f1        = data.loc[models, metric["f1"]].values

    # Bars
    bars_p = ax.bar(
        x - offset, precision, bar_w,
        color=C_PRECISION, alpha=0.88, zorder=3, label="Precision",
    )
    bars_r = ax.bar(
        x + offset, recall, bar_w,
        color=C_RECALL, alpha=0.88, zorder=3, label="Recall",
    )

    # F1 line
    ax.plot(
        x, f1,
        color=C_F1, linewidth=2.2, marker="o",
        markersize=7, markerfacecolor="white",
        markeredgecolor=C_F1, markeredgewidth=2,
        zorder=4, label="F1",
    )

    # Bar value annotations (centred inside bar)
    for bar, val in zip(bars_p, precision):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() / 2,
            f"{val:.2f}",
            ha="center", va="center",
            fontsize=11, color="white", fontweight="bold",
        )
    for bar, val in zip(bars_r, recall):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() / 2,
            f"{val:.2f}",
            ha="center", va="center",
            fontsize=11, color="white", fontweight="bold",
        )

    # F1 annotations above marker
    for xi, val in zip(x, f1):
        ax.text(
            xi, val + 0.07,
            f"{val:.2f}",
            ha="center", va="bottom",
            fontsize=14, color=C_F1, fontweight="bold",
        )

    # Styling
    ax.set_xticks(x)
    ax.set_xticklabels(
        [MODEL_LABELS.get(m, m) for m in models],
        fontsize=14,
    )
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score", fontsize=15)
    ax.set_title(metric["title"], fontsize=17, fontweight="bold", pad=10)

    ax.yaxis.grid(True, color=C_GRID, linewidth=0.8, alpha=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#cccccc")
    ax.tick_params(axis="both", which="both", length=0, labelsize=14)

    legend_handles = [
        mpatches.Patch(facecolor=C_PRECISION, alpha=0.88, label="Precision"),
        mpatches.Patch(facecolor=C_RECALL,    alpha=0.88, label="Recall"),
        plt.Line2D(
            [0], [0], color=C_F1, linewidth=2.2,
            marker="o", markersize=7,
            markerfacecolor="white", markeredgecolor=C_F1,
            markeredgewidth=2, label="F1",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower right", fontsize=10,
        framealpha=0.9, edgecolor="#dddddd",
    )


def generate_figures(csv_path: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path, sep=";")

    if "guide_version" in df.columns:
        df["guide_version"] = df["guide_version"].astype(str).str.strip('"')

    df_gen = df[df["merge"] == "Generated Shapes (LLM)"].copy()

    numeric_cols = [m[k] for m in METRICS for k in ("precision", "recall", "f1")]
    for col in numeric_cols:
        df_gen[col] = pd.to_numeric(df_gen[col], errors="coerce")

    agg = df_gen.groupby("model")[numeric_cols].mean()

    for metric in METRICS:
        fig, ax = plt.subplots(figsize=(9, 5))
        fig.patch.set_facecolor("white")
        ax.set_facecolor("#ffffff")

        plot_metric(ax, agg, metric)

        fig.tight_layout()
        out_path = out_dir / metric["filename"]
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Precision/Recall bar + F1 line charts from evaluation CSV."
    )
    parser.add_argument(
        "--csv",
        default=str(_PROJECT_ROOT / "out" / "results.csv"),
    )
    parser.add_argument(
        "--out",
        default=str(_PROJECT_ROOT / "out" / "figures"),
    )
    args = parser.parse_args()
    generate_figures(args.csv, Path(args.out))


if __name__ == "__main__":
    main()