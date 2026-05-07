"""Generate the data-driven figures for the paper.

Reads from ``paper/runs_local/<run>/summary.json`` (populated by
``paper/fetch_runs.sh``) and emits four PDFs into ``paper/figures/``:

  - F2 ``F2_benchmark.pdf``        per-target benchmark heatmap
  - F3 ``F3_ceiling.pdf``          model r vs inter-rater ceiling per source
  - F6 ``F6_crossmodal.pdf``       cross-modal correspondence curves
  - F7 ``F7_psychoacoustic.pdf``   per-encoder psychoacoustic R^2 heatmap

Also assumes ``cka_heatmap.png`` is already in ``paper/figures/`` (copied by
``fetch_runs.sh``); the paper section uses that PNG directly.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches as mpatches
from matplotlib.colors import TwoSlopeNorm

# Editable PDF text in Adobe Illustrator / Inkscape:
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.size": 9,
})

TASTES: tuple[str, ...] = ("sweet", "bitter", "salty", "sour", "spicy")

# Encoder display order for tables/figures (top-of-table at the top).
ENCODER_ORDER: tuple[str, ...] = (
    "ast", "vggish", "panns", "hubert", "encodec", "mert", "clap", "omar-rq", "mfcc",
)

# Inter-rater ceilings (valentina leave-one-out) per taste, copied from
# src/sonic_taste_regressor/inter_rater.py for plot self-containment.
VALENTINA_CEILING: dict[str, float] = {
    "sweet": 0.653, "bitter": 0.556, "salty": 0.487, "sour": 0.708, "spicy": 0.611,
}
MUSICGEN_CEILING: dict[str, float | None] = {
    "sweet": 0.391, "bitter": 0.188, "salty": 0.118, "sour": 0.309, "spicy": None,
}

HEAD_VARIANTS: tuple[str, ...] = ("linear", "mlp", "heteroscedastic", "knn", "gp")
HEAD_PRETTY = {"linear": "Linear", "mlp": "MLP", "heteroscedastic": "Heter.",
               "knn": "kNN", "gp": "GP"}

# Pretty model labels for figures.
PRETTY = {
    "ast": "AST",
    "vggish": "VGGish",
    "panns": "PANNs",
    "hubert": "HuBERT",
    "encodec": "EnCodec",
    "mert": "MERT",
    "clap": "CLAP",
    "omar-rq": "Omar-RQ",
    "mfcc": "MFCC",
    "sota": "5-head AST ref.",
    "fusion": "Fusion (AST+VGGish)",
    "fusion_ast_vggish": "Fusion (AST+VGGish)",
}


# ---------- helpers ----------------------------------------------------------

def _load(run: str, runs_dir: Path) -> dict:
    return json.loads((runs_dir / run / "summary.json").read_text())


# ---------- F2 benchmark heatmap ---------------------------------------------

def make_benchmark_heatmap(runs_dir: Path, out_path: Path) -> None:
    """10-method × 5-taste heatmap of test Pearson r."""
    rows: list[tuple[str, list[float]]] = []
    for enc in (*ENCODER_ORDER, "sota"):
        s = _load(enc, runs_dir)
        per = s["test_metrics"]
        rows.append((enc, [float(per[t]["pearson_r"]) for t in TASTES]))
    matrix = np.array([r[1] for r in rows])
    labels = [PRETTY[r[0]] for r in rows]

    fig, ax = plt.subplots(figsize=(6.3, 4.6))
    im = ax.imshow(matrix, vmin=-0.6, vmax=0.9, cmap="RdYlBu_r", aspect="auto")

    ax.set_xticks(range(len(TASTES)))
    ax.set_xticklabels(TASTES)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Taste target")
    ax.set_title("Test Pearson $r$ per (encoder, taste)")

    # Cell text + best-per-column highlight.
    for j in range(matrix.shape[1]):
        col = matrix[:, j]
        best_i = int(np.argmax(col))
        for i in range(matrix.shape[0]):
            v = matrix[i, j]
            color = "white" if abs(v) > 0.5 else "black"
            text = f"{v:+.2f}"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=8)
        # Outline best cell.
        rect = mpatches.Rectangle(
            (j - 0.48, best_i - 0.48), 0.96, 0.96, fill=False, lw=1.6, edgecolor="black",
        )
        ax.add_patch(rect)

    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("Pearson $r$", rotation=270, labelpad=12)

    # Bottom annotation: inter-rater ceiling on valentina (a separate row).
    ceil = [VALENTINA_CEILING[t] for t in TASTES]
    ceil_txt = "valentina inter-rater $r$:  " + "   ".join(
        f"{t}={c:.2f}" for t, c in zip(TASTES, ceil)
    )
    fig.text(0.5, 0.02, ceil_txt, ha="center", va="bottom", fontsize=8, style="italic")
    fig.subplots_adjust(bottom=0.13)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


# ---------- F3 ceiling-adjusted bars per source -----------------------------

def make_ceiling_bars(runs_dir: Path, out_path: Path) -> None:
    """Two-panel grouped bars: model r per source per taste, with ceiling lines."""
    s = _load("human_ceiling", runs_dir)
    rows = s["rows"]
    labels = ["ast", "vggish", "sota", "fusion"]

    # row index by (label, source, taste)
    idx: dict[tuple[str, str, str], float] = {
        (r["label"], r["source"], r["taste"]): float(r["model_r"]) for r in rows
        if r.get("model_r") is not None
    }

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
    sources = ["valentina", "tasty-musicgen"]
    ceiling_dicts = {"valentina": VALENTINA_CEILING, "tasty-musicgen": MUSICGEN_CEILING}
    bar_w = 0.18
    x = np.arange(len(TASTES))
    colors = {"ast": "#1f77b4", "vggish": "#2ca02c", "sota": "#888888", "fusion": "#d62728"}

    for ax, src in zip(axes, sources):
        for k, lbl in enumerate(labels):
            heights = [idx.get((lbl, src, t), np.nan) for t in TASTES]
            offset = (k - (len(labels) - 1) / 2) * bar_w
            ax.bar(x + offset, heights, bar_w, label=PRETTY[lbl], color=colors[lbl])
        # Ceiling lines per taste.
        ceiling = ceiling_dicts[src]
        for j, t in enumerate(TASTES):
            c = ceiling.get(t)
            if c is None:
                continue
            ax.hlines(c, j - 0.5, j + 0.5, linestyles="--", colors="black", linewidth=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels(TASTES)
        ax.set_title(f"{src} (n={20})")
        ax.set_ylim(-0.05, 1.0)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.grid(axis="y", linestyle=":", alpha=0.4)
    axes[0].set_ylabel("Pearson $r$ (test, per source per taste)")

    # Single legend.
    handles, lbls = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([0], [0], color="black", linestyle="--", lw=1.2))
    lbls.append("inter-rater $r$ ceiling")
    fig.legend(handles, lbls, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.18, wspace=0.06)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


# ---------- F6 crossmodal curves --------------------------------------------

def make_crossmodal_curves(runs_dir: Path, out_path: Path) -> None:
    """5 stimulus families × 2 encoders. Each panel: stimulus param vs predicted taste."""
    encs = ["ast", "vggish"]
    s_per = {e: _load(f"crossmodal_{e}", runs_dir) for e in encs}

    families = list(s_per[encs[0]]["results"].keys())  # preserves insertion order
    n_fam = len(families)
    fig, axes = plt.subplots(2, n_fam, figsize=(2.4 * n_fam, 4.8), sharey=False)
    if axes.ndim == 1:
        axes = axes.reshape(2, n_fam)
    taste_colors = {
        "sweet":  "#d62728", "bitter": "#7f7f7f", "salty": "#1f77b4",
        "sour":   "#2ca02c", "spicy":  "#ff7f0e",
    }

    for row, enc in enumerate(encs):
        for col, fam in enumerate(families):
            ax = axes[row, col]
            param_block = s_per[enc]["results"][fam]
            param_name = next(iter(param_block.keys()))
            payload = param_block[param_name]
            xs = np.asarray(payload["param_values"])
            preds = payload["predictions_by_taste"]
            agreement = payload["agreement_score"]

            # log scale for pitch sweep, otherwise linear
            if fam == "pitch_sweep":
                xs_plot = xs
                ax.set_xscale("log")
            else:
                xs_plot = xs

            for taste in TASTES:
                ys = np.asarray(preds[taste])
                ax.plot(xs_plot, ys, marker="o", markersize=3.5, linewidth=1.2,
                        color=taste_colors[taste], label=taste if (row == 0 and col == 0) else None)

            ax.set_title(f"{fam.replace('_', ' ')}\nagreement={agreement:.2f}", fontsize=8)
            if row == 1:
                ax.set_xlabel(param_name.replace("_", " "), fontsize=8)
            if col == 0:
                ax.set_ylabel(f"{PRETTY[enc]}\npredicted taste", fontsize=8)
            ax.grid(linestyle=":", alpha=0.4)
            ax.tick_params(axis="both", labelsize=7)
            ax.set_ylim(0, 1.05)

            # Highlight panels where agreement is at extremes
            if math.isfinite(agreement):
                if agreement >= 0.99:
                    for spine in ax.spines.values():
                        spine.set_edgecolor("#2ca02c")
                        spine.set_linewidth(2)
                elif agreement <= 0.01:
                    for spine in ax.spines.values():
                        spine.set_edgecolor("#d62728")
                        spine.set_linewidth(2)

    handles = [plt.Line2D([0], [0], color=taste_colors[t], marker="o", lw=1.2, markersize=4)
               for t in TASTES]
    fig.legend(handles, list(TASTES), loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Predicted taste responses to synthetic stimuli "
                 "(green border = perfect literature agreement; red border = total miss)",
                 fontsize=9, y=0.99)
    fig.subplots_adjust(top=0.88, bottom=0.16, hspace=0.45, wspace=0.32)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


# ---------- F7 psychoacoustic R^2 heatmap -----------------------------------

def make_psychoacoustic_heatmap(runs_dir: Path, out_path: Path) -> None:
    s = _load("psychoacoustic_probe", runs_dir)
    encs = list(ENCODER_ORDER)
    feats = list(s["feature_names"])
    matrix = np.array([
        [s["results"][e][f]["r2_mean"] for f in feats] for e in encs
    ])

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    norm = TwoSlopeNorm(vmin=-2.0, vcenter=0.0, vmax=1.0)
    im = ax.imshow(matrix, cmap="RdBu_r", norm=norm, aspect="auto")

    feat_labels = [f.replace("_", "\n").replace("harmonic\nto\nnoise\nratio", "harmonic-\nto-noise\nratio")
                   .replace("spectral\ncontrast\nmean", "spectral\ncontrast")
                   for f in feats]

    ax.set_xticks(range(len(feats)))
    ax.set_xticklabels(feat_labels, fontsize=8)
    ax.set_yticks(range(len(encs)))
    ax.set_yticklabels([PRETTY[e] for e in encs])
    ax.set_title("Held-out $R^2$: Ridge probe from frozen embedding to psychoacoustic feature")

    # Cell text + per-column max in bold.
    for j in range(matrix.shape[1]):
        best_i = int(np.argmax(matrix[:, j]))
        for i in range(matrix.shape[0]):
            v = matrix[i, j]
            color = "white" if (v > 0.7 or v < -0.5) else "black"
            text = f"{v:+.2f}"
            weight = "bold" if i == best_i else "normal"
            ax.text(j, i, text, ha="center", va="center", color=color,
                    fontsize=7, fontweight=weight)

    cbar = fig.colorbar(im, ax=ax, fraction=0.022, pad=0.02, extend="min")
    cbar.set_label("Held-out $R^2$  (negative = worse than predicting the mean)",
                   rotation=270, labelpad=14, fontsize=9)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


# ---------- F8 head ablation across encoders --------------------------------

def make_head_ablation_heatmap(runs_dir: Path, out_path: Path) -> None:
    """9 encoders × 5 head variants — heatmap of test macro Pearson r."""
    encs = list(ENCODER_ORDER)
    matrix = np.zeros((len(encs), len(HEAD_VARIANTS)))
    matrix[:] = np.nan
    stds = np.zeros_like(matrix)
    for i, enc in enumerate(encs):
        path = runs_dir / f"{enc}_head_ablation" / "summary.json"
        if not path.exists():
            continue
        s = json.loads(path.read_text())
        for j, variant in enumerate(HEAD_VARIANTS):
            stats = s["summary_per_variant"].get(variant, {}).get("test_macro_stats", {}).get("pearson_r")
            if stats is None:
                continue
            matrix[i, j] = float(stats["mean"])
            stds[i, j] = float(stats["std"])

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    im = ax.imshow(matrix, vmin=0.0, vmax=0.75, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(HEAD_VARIANTS)))
    ax.set_xticklabels([HEAD_PRETTY[v] for v in HEAD_VARIANTS])
    ax.set_yticks(range(len(encs)))
    ax.set_yticklabels([PRETTY[e] for e in encs])
    ax.set_xlabel("Head variant")
    ax.set_title("Test macro Pearson $r$ per (encoder, head)")

    # Per-encoder best cell outlined; cell text shows mean ± std.
    for i in range(len(encs)):
        row = matrix[i]
        if np.all(np.isnan(row)):
            continue
        best_j = int(np.nanargmax(row))
        for j in range(len(HEAD_VARIANTS)):
            v = matrix[i, j]
            sd = stds[i, j]
            if math.isnan(v):
                continue
            color = "white" if v > 0.55 else "black"
            ax.text(j, i, f"{v:+.2f}\n±{sd:.2f}", ha="center", va="center",
                    color=color, fontsize=7)
        rect = mpatches.Rectangle((best_j - 0.48, i - 0.48), 0.96, 0.96,
                                  fill=False, lw=1.6, edgecolor="black")
        ax.add_patch(rect)

    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("Pearson $r$ (mean over 5 seeds)", rotation=270, labelpad=12)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


# ---------- F5 saliency figure ----------------------------------------------

def make_saliency_figure(runs_dir: Path, out_path: Path) -> None:
    """Per-taste integrated-gradients heatmap on AST mel-spec inputs."""
    npz_path = runs_dir / "saliency_ast" / "saliency_maps.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"saliency npz missing at {npz_path}; run study_saliency.sh first.")
    data = np.load(npz_path)
    n = len(TASTES)
    fig, axes = plt.subplots(1, n, figsize=(2.4 * n, 3.2), sharey=True)
    for ax, taste in zip(axes, TASTES):
        m = data[taste]
        # AST input shape: (time, mel) where time has more bins than mel.
        # Display as time on x, mel on y (transpose if needed).
        if m.shape[0] > m.shape[1]:
            m = m.T
        # Symmetric percentile clip so the divergent colormap contrasts
        # positive vs. negative attribution rather than being dominated by
        # outliers.
        vmax = float(np.percentile(np.abs(m), 99))
        if vmax < 1e-9:
            vmax = float(np.abs(m).max() + 1e-9)
        ax.imshow(m, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                  aspect="auto", origin="lower",
                  extent=(0, m.shape[1], 0, m.shape[0]))
        ax.set_title(taste, fontsize=10)
        ax.set_xlabel("time (frames)", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("mel bin", fontsize=9)
    fig.suptitle("Mean integrated-gradients attribution on AST mel-spec input "
                 "(per taste, 99th-percentile clipped, red = positive, blue = negative)",
                 fontsize=8.5, y=0.995)
    fig.subplots_adjust(top=0.88, wspace=0.06)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


# ---------- F9 layer ablation ----------------------------------------------

LAYERED_ENCODERS: tuple[str, ...] = ("ast", "hubert", "mert", "clap", "omar-rq")


def make_layer_ablation_lines(runs_dir: Path, out_path: Path) -> None:
    """Per-encoder line plot of macro/per-target Pearson r vs. layer index.

    One panel per transformer encoder (5 panels). x-axis = layer index;
    y-axis = test Pearson r. Lines: one per taste plus the macro average.
    Bold black line is the macro; coloured thin lines are per-target.
    """
    panels: list[tuple[str, dict]] = []
    for enc in LAYERED_ENCODERS:
        path = runs_dir / f"{enc}_layer_ablation" / "summary.json"
        if not path.exists():
            continue
        panels.append((enc, json.loads(path.read_text())))
    if not panels:
        raise FileNotFoundError(
            f"no *_layer_ablation/summary.json files under {runs_dir}; "
            "run study_layer_ablation.sh on the cluster first.",
        )

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 3.4), sharey=True)
    if n == 1:
        axes = [axes]
    taste_colors = {
        "sweet":  "#d62728", "bitter": "#7f7f7f", "salty": "#1f77b4",
        "sour":   "#2ca02c", "spicy":  "#ff7f0e",
    }

    for ax, (enc, summary) in zip(axes, panels):
        n_layers = int(summary["n_layers"])
        target_names = summary["target_names"]
        # Use first variant in summary for the line plot (typically "mlp").
        variant = summary["variants"][0]
        per_target_curves: dict[str, list[float]] = {t: [] for t in target_names}
        macro_curve: list[float] = []
        for layer_idx in range(n_layers):
            layer_block = summary["summary_per_layer"][str(layer_idx)][variant]
            for t in target_names:
                per_target_curves[t].append(layer_block["test_metric_stats"][t]["pearson_r"]["mean"])
            macro_curve.append(layer_block["test_macro_stats"]["pearson_r"]["mean"])

        xs = list(range(n_layers))
        for t in target_names:
            ax.plot(xs, per_target_curves[t], color=taste_colors[t], alpha=0.55,
                    linewidth=1.0, marker="", label=t)
        ax.plot(xs, macro_curve, color="black", linewidth=2.0, marker="o",
                markersize=3, label="macro")
        # Annotate the layer that wins macro r.
        best = int(np.argmax(macro_curve))
        ax.axvline(best, color="black", linestyle=":", linewidth=0.8, alpha=0.5)
        ax.set_title(f"{PRETTY[enc]}\n(best macro: layer {best}, "
                     f"$r{{=}}{macro_curve[best]:+.2f}$)", fontsize=8.5)
        ax.set_xlabel("layer index")
        ax.set_ylim(-0.2, 0.85)
        ax.grid(linestyle=":", alpha=0.4)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Test Pearson $r$ (mean over seeds)")

    handles = [plt.Line2D([0], [0], color="black", linewidth=2.0)] + \
              [plt.Line2D([0], [0], color=taste_colors[t], linewidth=1.5) for t in TASTES]
    labels = ["macro"] + list(TASTES)
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, -0.05))
    fig.subplots_adjust(bottom=0.22, wspace=0.08)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


# ---------- main -------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", type=Path, default=Path(__file__).parent / "runs_local")
    p.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "figures")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    make_benchmark_heatmap(args.runs_dir, args.out_dir / "F2_benchmark.pdf")
    make_ceiling_bars(args.runs_dir, args.out_dir / "F3_ceiling.pdf")
    make_crossmodal_curves(args.runs_dir, args.out_dir / "F6_crossmodal.pdf")
    make_psychoacoustic_heatmap(args.runs_dir, args.out_dir / "F7_psychoacoustic.pdf")
    make_head_ablation_heatmap(args.runs_dir, args.out_dir / "F8_head_ablation.pdf")
    try:
        make_saliency_figure(args.runs_dir, args.out_dir / "F5_saliency.pdf")
    except FileNotFoundError as exc:
        print(f"skip F5_saliency.pdf — {exc}")
    try:
        make_layer_ablation_lines(args.runs_dir, args.out_dir / "F9_layer_ablation.pdf")
    except FileNotFoundError as exc:
        print(f"skip F9_layer_ablation.pdf — {exc}")
    print("done")


if __name__ == "__main__":
    main()
