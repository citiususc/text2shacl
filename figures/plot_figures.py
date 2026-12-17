#!/usr/bin/env python3
"""Generate the two Text2SHACL evaluation figures from results.csv.

Usage (from any working directory):
    python figures/plot_figures.py

Optional: supply a different CSV, output directory or Full campaign ID.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent

DATASETS = ['CHEMROF', 'DBpedia', 'DCAT', 'EPO', 'Invoice', 'SNIK']
DISPLAY_DATASETS = ['CHEMROF', 'DBpedia', 'DCAT', 'ePO', 'Invoice', 'SNIK']
MODEL_CAMPAIGNS = ['full-gpt-oss-120b', 'full-gpt-oss-20b', 'full-llama-3.3-70b', 'full-qwen3-next-80b']
ABLATION_CAMPAIGNS = ['full-gpt-oss-120b', 'few-shot', 'without-understanding', 'without-decomposer', 'without-semantic-ir', 'without-correction']
MODEL_LABELS = ['GPT-OSS\n120B', 'GPT-OSS\n20B', 'Llama 3.3\n70B', 'Qwen3\nNext-80B']
WORKFLOWS = ['Full', 'Few-shot', 'Without Understanding', 'Without Decomposer', 'Without Semantic IR', 'Without Correction']

# The paper's three tones: RDF-VR blue, Spec-VR green, ASER-E2E orange.
RDF_COLOR = '#5B8CC0'
SPEC_COLOR = '#28754A'
ASER_E2E_COLOR = '#DF8E3B'
BLACK = '#000000'
LIGHT_GRID = '#D6D6D6'
LIGHT_PANEL = '#F8F9FB'

def load(path: Path):
    """Index the master CSV by (campaign_id, dataset). Blank scores remain NaN."""
    metric_columns = ('rdf_vr_pct', 'spec_vr_pct', 'aser_pct', 'aser_e2e_pct')
    required = {'campaign_id', 'system', 'model', 'workflow', 'dataset',
                *metric_columns, 'failed'}
    result = {}
    with path.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'Missing CSV columns: {sorted(missing)}')
        for row in reader:
            key = (row['campaign_id'], row['dataset'])
            if key in result:
                raise ValueError(f'Duplicate campaign/dataset: {key}')
            for col in metric_columns:
                raw = row[col].strip()
                if not raw:
                    row[col] = np.nan
                else:
                    val = float(raw)
                    if not np.isfinite(val) or not 0 <= val <= 100:
                        raise ValueError(f'Invalid percentage in {key}, {col}: {raw}')
                    row[col] = val
            result[key] = row
    return result


def score(data, campaign_id, dataset, metric):
    key = (campaign_id, dataset)
    if key not in data:
        raise ValueError(f'Missing campaign/dataset: {key}')
    if data[key]['system'] != 'Text2SHACL':
        raise ValueError(f'Expected a Text2SHACL campaign: {key}')
    return data[key][metric]


# No creation dates: the same input always gives the same files.
METADATA = {"png": None, "pdf": {"CreationDate": None}, "svg": {"Date": None}}


def save_all(fig, out_dir: Path, stem: str):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=450, bbox_inches="tight", facecolor="white", pad_inches=0.06,
                    metadata=METADATA[ext])
    plt.close(fig)

def set_rcparams():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 8.6,
        'axes.labelsize': 8.5,
        'axes.titlesize': 9.4,
        'axes.titleweight': 'bold',
        'xtick.labelsize': 7.2,
        'ytick.labelsize': 7.6,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': BLACK,
        'axes.linewidth': 0.8,
        'text.color': BLACK,
        'axes.labelcolor': BLACK,
        'xtick.color': BLACK,
        'ytick.color': BLACK,
        'pdf.fonttype': 42,
        'svg.hashsalt': 'text2shacl-figures',  # stable SVG element ids
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
    })

def plot_validity(data, out_dir: Path):
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.4), sharey=True)
    x = np.arange(len(MODEL_CAMPAIGNS))
    width = 0.26
    legend_handles = None
    for i, ax in enumerate(axes.flat):
        rdf = [score(data, c, DATASETS[i], 'rdf_vr_pct') for c in MODEL_CAMPAIGNS]
        spec = [score(data, c, DATASETS[i], 'spec_vr_pct') for c in MODEL_CAMPAIGNS]
        # Semantic equivalence is always the end-to-end ASER (aser_e2e_pct): failed cases stay in the denominator.
        aser_e2e = [score(data, c, DATASETS[i], 'aser_e2e_pct') for c in MODEL_CAMPAIGNS]
        bars1 = ax.bar(x - width, rdf, width=width, color=RDF_COLOR,
                       edgecolor='none', linewidth=0, label='RDF-VR')
        bars2 = ax.bar(x, spec, width=width, color=SPEC_COLOR,
                       edgecolor='none', linewidth=0, label='Spec-VR')
        bars3 = ax.bar(x + width, aser_e2e, width=width, color=ASER_E2E_COLOR,
                       edgecolor='none', linewidth=0, label='ASER-E2E')
        if legend_handles is None:
            legend_handles = [bars1[0], bars2[0], bars3[0]]
        ax.set_title(DISPLAY_DATASETS[i], fontsize=18, fontweight='bold', color=BLACK, pad=8)
        ax.set_xticks(x, MODEL_LABELS, fontsize=12.5, fontweight='bold', fontstretch='condensed', color=BLACK)
        ax.set_ylim(0, 105)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.tick_params(axis='x', labelsize=12.5, colors=BLACK, pad=4)
        ax.tick_params(axis='y', labelsize=12, colors=BLACK)
        ax.grid(axis='y', linestyle='--', linewidth=1, color='#B0B0B0', alpha=0.35)
        ax.set_axisbelow(True)
        for name in ['left', 'bottom']:
            ax.spines[name].set_color(BLACK)
            ax.spines[name].set_linewidth(1.0)
        if i % 3 == 0:
            ax.set_ylabel('Score (%)', fontsize=15, color=BLACK)
    legend = fig.legend(legend_handles, ['RDF-VR', 'Spec-VR', 'ASER-E2E'],
                        loc='lower center', bbox_to_anchor=(0.5, 0.025),
                        ncol=3, frameon=True, fancybox=False, framealpha=1,
                        facecolor='white', edgecolor=BLACK, fontsize=16,
                        handlelength=1.4, handletextpad=0.6, columnspacing=1.8,
                        borderpad=0.55)
    legend.get_frame().set_linewidth(0.8)
    fig.subplots_adjust(top=0.94, wspace=0.24, hspace=0.55,
                        left=0.075, right=0.985, bottom=0.25)
    save_all(fig, out_dir, 'validity_by_dataset')

def plot_heatmap(data, out_dir: Path, full_campaign=ABLATION_CAMPAIGNS[0]):
    campaigns = [full_campaign, *ABLATION_CAMPAIGNS[1:]]
    # Display ASER-E2E: the end-to-end denominator keeps every selected case.
    z = np.array([[score(data, c, d, 'aser_e2e_pct') for d in DATASETS] for c in campaigns], dtype=float)
    # Rank by global ASER-E2E (all selected requirements), not the
    # unweighted mean of the six dataset percentages. Pending rows go last.
    overall = np.array([score(data, c, 'Global', 'aser_e2e_pct') for c in campaigns])
    order = sorted(range(len(campaigns)), key=lambda i: (not np.isfinite(overall[i]), -overall[i] if np.isfinite(overall[i]) else 0))
    z = z[order]
    labels = [WORKFLOWS[i] for i in order]
    fig, ax = plt.subplots(figsize=(10.0, 4.65), facecolor="white")
    # Match the reference plot: DejaVu Sans, 12.5 pt semibold annotations.
    cmap = LinearSegmentedColormap.from_list('paper_green', ['#F6FAF7', '#D2E5D8', '#95BEA3', '#497E60', '#244D38'])
    cmap.set_bad('#EEEEEE')
    im = ax.imshow(np.ma.masked_invalid(z), cmap=cmap, norm=Normalize(0, 100), aspect='auto', interpolation='none')

    ax.set_xticks(np.arange(6), DISPLAY_DATASETS, fontsize=12, fontweight='normal', color=BLACK)
    ax.set_yticks(np.arange(6), labels, fontsize=11, fontweight='normal', color=BLACK)
    ax.xaxis.tick_top()
    ax.tick_params(axis='both', length=0, pad=5, colors=BLACK)
    for s in ax.spines.values():
        s.set_visible(False)

    ax.set_xticks(np.arange(-.5, 6, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 6, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=1.8)
    ax.tick_params(which='minor', bottom=False, left=False, top=False)

    for r in range(6):
        for c in range(6):
            v = z[r, c]
            if np.isnan(v):
                ax.add_patch(Rectangle((c-.49, r-.49), .98, .98, facecolor='none', edgecolor='#C9CED3', hatch='///', linewidth=0))
                txt, color = '—', BLACK
            else:
                txt = f'{v:.1f}'
                rgba = cmap(v / 100)
                rgb = np.array(rgba[:3])
                lin = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
                lum = np.dot(lin, [.2126, .7152, .0722])
                color = 'white' if lum < .179 else BLACK
            ax.text(c, r, txt, ha='center', va='center', fontsize=12.5, fontweight='semibold', color=color)


    cb = fig.colorbar(im, ax=ax, orientation='vertical', fraction=.032, pad=.020, ticks=[0, 25, 50, 75, 100])
    cb.ax.tick_params(length=2.0, width=.8, labelsize=13, colors=BLACK)
    cb.outline.set_linewidth(.6)
    cb.outline.set_edgecolor(BLACK)
    cb.set_label('ASER-E2E (%)', labelpad=6, fontsize=13, fontweight='normal', color=BLACK)

    if np.isnan(z).any():
        fig.text(.26, .025, '—  Results not yet available', fontsize=9, color=BLACK)

    fig.suptitle('ASER-E2E across Workflow Variants and Datasets',
                 x=0.5, y=0.97, fontsize=15, fontweight='bold', color=BLACK)
    fig.subplots_adjust(left=0.26, right=0.96, top=0.84, bottom=0.105 if np.isnan(z).any() else 0.05)
    save_all(fig, out_dir, "ablation_heatmap_aser-e2e")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", type=Path, default=HERE / "results.csv",
                    help="Input CSV (default: results.csv next to this script)")
    ap.add_argument("--out-dir", type=Path, default=HERE / "generated",
                    help="Output directory (default: generated/ next to this script)")
    ap.add_argument("--ablation-full", default=ABLATION_CAMPAIGNS[0],
                    help="Campaign ID for the Full row of the ablation heatmap")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    set_rcparams()
    data = load(args.csv)
    plot_validity(data, args.out_dir)
    plot_heatmap(data, args.out_dir, args.ablation_full)
