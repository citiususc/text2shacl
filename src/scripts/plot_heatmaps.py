#!/usr/bin/env python3
"""
plot_heatmaps.py

Generates 3 combined figures (one per group), each with 3 heatmaps
side by side: Target Classes | Property Paths | Value Constraints.

Groups:
  astrea.pdf       — LLMs vs Astrea (With/Without), Generated Shapes only
  integration.pdf  — LLMs vs Integration strategy
  version.pdf      — LLMs vs Guide Version (HTML v3.2.1 / PDF v1.6.1)

Rules:
  - Mixtral 8x7B excluded
  - Row (model) labels only in Target Classes (leftmost panel)
  - Colorbar only in Value Constraints (rightmost panel)
  - No group-level title annotations

Usage:
    python3 src/scripts/plot_heatmaps.py
    python3 src/scripts/plot_heatmaps.py --csv out/results.csv --out out/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Paths — anchored to project root so the module works regardless of the
# working directory from which the process is launched.
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


# ---------------------------------------------------------------------------
# Palette & colormap
# ---------------------------------------------------------------------------
C2   = "#3D405B"
C3   = "#81B29A"

CMAP = mcolors.LinearSegmentedColormap.from_list(
    "custom", ["#ffffff", C3, C2], N=256
)

# ---------------------------------------------------------------------------
# Model order (Mixtral excluded)
# ---------------------------------------------------------------------------
MODEL_ORDER = [
    "Gemma 3 12B",
    "GPT-OSS 120B",
    "Llama 3.3 70B Instruct",
    "Qwen3-Next 80B-A3B",
]

MODEL_LABELS = {
    "Gemma 3 12B":            "Gemma 3\n12B",
    "GPT-OSS 120B":           "GPT-OSS\n120B",
    "Llama 3.3 70B Instruct": "Llama 3.3\n70B Instruct",
    "Qwen3-Next 80B-A3B":     "Qwen3-Next\n80B-A3B",
}

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
METRICS = [
    ("target_classes",    "Target Classes (F1-Score)",    "Target_classes_f1"),
    ("property_paths",    "Property Paths (F1-Score)",    "Property_paths_f1"),
    ("value_constraints", "Value Constraints (F1-Score)", "Value_constraints_f1"),
]


# ---------------------------------------------------------------------------
# Pivot helper
# ---------------------------------------------------------------------------

def _pivot(df, row_col, col_col, val_col):
    pt    = df.groupby([row_col, col_col])[val_col].mean().unstack(col_col)
    order = [m for m in MODEL_ORDER if m in pt.index]
    return pt.loc[order]


# ---------------------------------------------------------------------------
# Build all matrices
# ---------------------------------------------------------------------------

def build_matrices(df):
    m = {}

    # Astrea
    gen = df[df["merge"] == "Generated Shapes (LLM)"].copy()
    gen["Astrea"] = gen["without_astrea"].map(
        {False: "With Astrea", True: "Without Astrea"}
    )
    m["astrea"] = {
        key: _pivot(gen, "model", "Astrea", col)
        for key, _, col in METRICS
    }

    # Integration
    merge_map = {
        "Generated Shapes (LLM)":                               "Generated\nonly",
        "Integrated Shapes (with priority on LLM)":            "Priority-LLM",
        "Integrated Shapes (with more restrictive constraint)": "Restrictive",
    }
    int_df = df.copy()
    int_df["Integration"] = int_df["merge"].map(merge_map)
    col_order = ["Generated\nonly", "Priority-LLM", "Restrictive"]
    m["integration"] = {}
    for key, _, col in METRICS:
        pt   = _pivot(int_df, "model", "Integration", col)
        cols = [c for c in col_order if c in pt.columns]
        m["integration"][key] = pt[cols]

    # Guide Version
    version_map = {"3.2.1": "HTML (v3.2.1)", "1.6.1": "PDF (v1.6.1)"}
    ver_df = df.copy()
    ver_df["Version"] = ver_df["guide_version"].map(version_map)
    m["version"] = {
        key: _pivot(ver_df, "model", "Version", col)
        for key, _, col in METRICS
    }

    return m


# ---------------------------------------------------------------------------
# Draw one heatmap onto an existing Axes
# ---------------------------------------------------------------------------

def _draw_heatmap_on_ax(ax, matrix, title, show_ylabels, show_cbar, fmt=".3f"):
    n_rows = len(matrix.index)
    n_cols = len(matrix.columns)

    data = matrix.values.astype(float)
    im   = ax.imshow(data, cmap=CMAP, vmin=0.0, vmax=1.0, aspect="auto")

    # Cell annotations
    for r in range(n_rows):
        for c in range(n_cols):
            val       = data[r, c]
            txt_color = "white" if val > 0.55 else "#2b2b2b"
            ax.text(
                c, r, f"{val:{fmt}}",
                ha="center", va="center",
                fontsize=14, fontweight="bold", color=txt_color,
            )

    # X-axis — always shown
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(matrix.columns, fontsize=12)
    ax.xaxis.set_ticks_position("bottom")

    # Y-axis — row labels only for Target Classes (leftmost panel)
    ax.set_yticks(range(n_rows))
    if show_ylabels:
        ax.set_yticklabels(
            [MODEL_LABELS.get(m, m) for m in matrix.index],
            fontsize=11,
        )
    else:
        ax.set_yticklabels([""] * n_rows)

    # Panel title
    ax.set_title(title, fontsize=15, fontweight="bold", pad=8, color=C2)

    # Colorbar — only for Value Constraints (rightmost panel)
    if show_cbar:
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=13)
        cbar.set_label("F1", fontsize=13)

    # Minor-grid cell separators
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(which="major", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def generate_heatmaps(csv_path, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path, sep=";")
    df["guide_version"] = df["guide_version"].astype(str).str.strip('"')

    # Exclude Mixtral
    df = df[df["model"] != "Mixtral 8x7B"].copy()

    for _, _, col in METRICS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    matrices = build_matrices(df)

    groups = [
        ("astrea",      "astrea"),
        ("integration", "integration"),
        ("version",     "version"),
    ]

    for group_key, filename_prefix in groups:
        group_mats = matrices[group_key]

        fig, axes = plt.subplots(
            1, 3,
            figsize=(14, 4),
            facecolor="white",
        )
        fig.subplots_adjust(wspace=0.08)

        for col_idx, (metric_key, metric_label, _) in enumerate(METRICS):
            ax           = axes[col_idx]
            matrix       = group_mats[metric_key]
            show_ylabels = (metric_key == "target_classes")
            show_cbar    = (metric_key == "value_constraints")

            _draw_heatmap_on_ax(
                ax           = ax,
                matrix       = matrix,
                title        = metric_label,
                show_ylabels = show_ylabels,
                show_cbar    = show_cbar,
            )

        out_path = out_dir / f"{filename_prefix}.pdf"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate 3 combined heatmap figures (one per group)."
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
    generate_heatmaps(args.csv, args.out)


if __name__ == "__main__":
    main()