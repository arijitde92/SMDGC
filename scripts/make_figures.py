"""Generate the README figures from the prepared data and the evaluation outputs.

Outputs (assets/):
    pipeline.png            method overview drawn on a real case
    training_curves.png     training loss / validation Dice (per subfield and mean) vs epoch of the trained folds
    qualitative_<case>.png  axial / coronal / sagittal views: manual labels, UNet and every graph cut variant

A figure is skipped when its inputs do not exist yet. The overview needs only one prepared case; until
graph cut outputs exist, its last panel shows the manual labels and says so.

Usage:
    python scripts/make_figures.py [--case s01_R] [--n-cases 2]
"""
import argparse
import os
import sys
from glob import glob

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smdgc import config as C  # noqa: E402
from smdgc.data import processed_path  # noqa: E402

# Categorical slots 1-3 of the reference palette (dark steps, for dark MRI backgrounds): one fixed colour
# per subfield. They pass the colour-vision checks for every pair.
LABEL_COLORS = {1: "#338ced", 3: "#e76624", 2: "#00a888"}        # CA1-3, CA4/DG, SUB
COL_TRAIN = "#257de0"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
METHOD_TITLES = {"gt": "Manual labels", "unet": "UNet", "dgc-swap": "DGC, α-β swap",
                 "dgc-dlswap": "DGC, deep learned α-β swap", "smdgc": "SMDGC"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titleweight": "bold", "savefig.dpi": 160,
})


def read(path):
    return np.asarray(nib.load(path).dataobj)


def view(vol, axis, k):
    """Display-oriented 2D slice of an (x, y, z) volume."""
    return np.rot90(np.take(vol, k, axis=axis))


def best_slice(labels, axis):
    """Slice that shows all three subfields best: the one whose smallest subfield area is largest."""
    other = tuple(a for a in range(3) if a != axis)
    areas = np.stack([(labels == label).sum(axis=other) for label in C.REPORT_LABELS])
    smallest = areas.min(axis=0)
    return int(np.argmax(smallest if smallest.any() else areas.sum(axis=0)))


def crop_box(mask2d, pad=12):
    if not mask2d.any():
        return slice(None), slice(None)
    r, c = np.where(mask2d)
    h, w = mask2d.shape
    return slice(max(r.min() - pad, 0), min(r.max() + pad, h)), slice(max(c.min() - pad, 0), min(c.max() + pad, w))


def overlay(ax, img2d, labels2d=None, title=None, fill=0.45):
    ax.imshow(img2d, cmap="gray", interpolation="bilinear")
    if labels2d is not None:
        rgba = np.zeros(labels2d.shape + (4,))
        for label, color in LABEL_COLORS.items():
            rgba[labels2d == label] = matplotlib.colors.to_rgba(color, fill)
        ax.imshow(rgba, interpolation="nearest")
        for label, color in LABEL_COLORS.items():
            if (labels2d == label).any():
                ax.contour((labels2d == label).astype(float), levels=[0.5], colors=[color], linewidths=1.0)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=10, color=INK)


def subfield_legend(fig, y=0.0):
    handles = [Patch(facecolor=LABEL_COLORS[label], label=C.CLASS_NAMES[label]) for label in C.REPORT_LABELS]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, y),
               labelcolor=INK2)


def available_methods(case):
    """Segmentations that exist for a case, in display order: {method: path}."""
    paths = {"gt": processed_path("label", case), "unet": os.path.join(C.UNET_OUTPUT_DIR, f"{case}_pred.nii.gz")}
    paths.update({v: os.path.join(C.graphcut_output_dir(v), f"{case}.nii.gz")
                  for v in ("dgc-swap", "dgc-dlswap", "smdgc")})
    return {m: p for m, p in paths.items() if os.path.exists(p)}


def prepared_cases():
    return sorted(os.path.basename(p)[:-len(".nii.gz")] for p in glob(processed_path("label", "*")))


# ---------------------------------------------------------------- figures
def fig_pipeline(case):
    image = read(processed_path(C.GC_INTENSITY_MODALITY, case))
    methods = available_methods(case)
    labels = read(methods.get("smdgc", methods["gt"]))
    shown = "SMDGC output" if "smdgc" in methods else "manual labels shown (no model output yet)"
    k = best_slice(read(methods["gt"]), 1)
    img, lab = view(image, 1, k), view(labels, 1, k)
    rs, cs = crop_box(view(read(methods["gt"]), 1, k) > 0, pad=28)
    img, lab = img[rs, cs], lab[rs, cs]
    prob_path = os.path.join(C.UNET_OUTPUT_DIR, f"{case}_prob.nii.gz")

    fig = plt.figure(figsize=(13, 3.7))
    xs = [0.01, 0.215, 0.42, 0.625, 0.83]
    w, y0, hgt = 0.16, 0.2, 0.62

    def panel(x, draw, title, sub):
        ax = fig.add_axes([x, y0, w, hgt])
        draw(ax)
        ax.set_axis_off()
        fig.text(x + w / 2, 0.9, title, ha="center", fontsize=11, weight="bold", color=INK)
        fig.text(x + w / 2, 0.12, sub, ha="center", fontsize=8.5, color=INK2)

    def box(ax, lines, size=9.5):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.add_patch(FancyBboxPatch((0.02, 0.04), 0.96, 0.92, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc="#f6f6f6", ec="#d0d0d0"))
        step = 0.84 / len(lines)
        for j, t in enumerate(lines):
            ax.text(0.5, 0.9 - (j + 0.5) * step, t, ha="center", va="center", fontsize=size, color=INK)

    panel(xs[0], lambda ax: ax.imshow(img, cmap="gray"), f"{C.GC_INTENSITY_MODALITY.upper()} MRI",
          "hippocampus crop, 0.4 mm")

    def unet_glyph(ax):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        for d, height in enumerate([0.9, 0.7, 0.5, 0.3, 0.18]):
            for side, xx in ((0, 0.04 + d * 0.085), (1, 0.96 - d * 0.085 - 0.06)):
                if d == 4 and side == 1:
                    continue
                ax.add_patch(FancyBboxPatch((xx, 0.5 - height / 2), 0.06, height,
                                            boxstyle="round,pad=0,rounding_size=0.01",
                                            fc="#338ced" if side == 0 else "#9dc8f7", ec="none"))
    panel(xs[1], unet_glyph, "3D UNet", "multi-class, Dice loss")

    def prob_panel(ax):
        if os.path.exists(prob_path):
            foreground = 1.0 - read(prob_path)[..., 0]
            ax.imshow(img, cmap="gray")
            ax.imshow(np.ma.masked_less(view(foreground, 1, k)[rs, cs], 0.05), cmap="Blues_r", alpha=0.65,
                      vmin=0, vmax=1)
        else:
            box(ax, [f"Pr({name})" for name in C.CLASS_NAMES])
    panel(xs[2], prob_panel, "Class probabilities", "softmax output Pr(l) of every voxel")

    panel(xs[3], lambda ax: box(ax, [
        r"$R=-\ln Pr(f_x)$",
        r"$B=K\,e^{-\frac{(I_x-I_y)^2}{2\sigma^2}}\frac{1}{d\,\delta}$",
        r"$\eta\,S$:  shape from $Pr > \kappa$",
        r"$\min\ \sum (B+\eta S)+\lambda\sum R$",
        r"deep learned $\alpha$-$\beta$ swap"], size=9),
          "SMDGC", "probability-driven energy + max-flow")

    panel(xs[4], lambda ax: overlay(ax, img, lab), "Subfields", shown)

    for a, b in zip(xs[:-1], xs[1:]):
        fig.add_artist(FancyArrowPatch((a + w + 0.006, y0 + hgt / 2), (b - 0.006, y0 + hgt / 2),
                                       transform=fig.transFigure, arrowstyle="-|>", mutation_scale=16,
                                       color="#888888", lw=1.5))
    subfield_legend(fig, y=-0.03)
    fig.savefig(os.path.join(C.ASSETS_DIR, "pipeline.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"pipeline.png ({case}, last panel: {shown})")


def fig_training_curves():
    paths = sorted(glob(C.train_history_csv("*")))
    if not paths:
        print("training_curves.png skipped: no results/fold*/log_fold*.csv")
        return
    runs = [pd.read_csv(p) for p in paths]
    columns = {1: "val_CA1-3", 3: "val_CA4-DG", 2: "val_Subiculum"}      # columns written by scripts/train.py
    for h in runs:
        h["val_mean"] = h[list(columns.values())].mean(axis=1)          # mean Dice of the three subfields
    names = {1: "CA1-3", 3: "CA4/DG", 2: "Subiculum"}
    panels = ((0, "Training loss", "Dice loss", [("train_loss", COL_TRAIN, "Training loss", "-")]),
              (1, "Validation Dice", "Dice score",
               [(columns[label], LABEL_COLORS[label], names[label], "-") for label in C.REPORT_LABELS]
               + [("val_mean", INK, "Mean Dice", "--")]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for i, title, ylabel, curves in panels:
        ax = axes[i]
        handles = []
        for column, color, name, style in curves:
            for h in runs:                                             # one thin line per fold
                ax.plot(h.epoch, h[column], color=color, lw=0.8, alpha=0.3)
            mean = pd.concat(runs).groupby("epoch")[column].mean()
            handles += ax.plot(mean.index, mean.values, color=color, lw=2, ls=style, label=name)
        handles.append(Line2D([], [], color=INK2, lw=0.8, alpha=0.5,
                              label=f"Individual folds (n={len(runs)})"))
        ax.legend(handles=handles, loc="lower right" if i else "upper right", fontsize=9, frameon=False)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.5, 0.01, "Thick lines: mean over folds; thin lines: individual folds", ha="center", fontsize=9,
             color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(C.ASSETS_DIR, "training_curves.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"training_curves.png ({len(runs)} fold(s))")


def fig_qualitative(case, dice=None):
    """Rows: manual labels and every available method. Columns: axial, coronal, sagittal."""
    image = read(processed_path(C.GC_INTENSITY_MODALITY, case))
    methods = available_methods(case)
    gt = read(methods["gt"])
    views = ((2, "Axial"), (1, "Coronal"), (0, "Sagittal"))
    fig, axes = plt.subplots(len(methods), 3, figsize=(9.5, 2.6 * len(methods)), squeeze=False)
    for r, (method, path) in enumerate(methods.items()):
        labels = read(path)
        name = METHOD_TITLES[method]
        if dice and method in dice:
            name += f"\nDice {dice[method]:.3f}"
        for c, (axis, title) in enumerate(views):
            k = best_slice(gt, axis)
            rs, cs = crop_box(view(gt, axis, k) > 0)
            overlay(axes[r, c], view(image, axis, k)[rs, cs], view(labels, axis, k)[rs, cs],
                    title if r == 0 else None)
        axes[r, 0].text(-0.05, 0.5, name, transform=axes[r, 0].transAxes, rotation=90, ha="right", va="center",
                        fontsize=9, color=INK)
    fig.suptitle(case, fontsize=10, color=INK2)
    subfield_legend(fig)
    fig.tight_layout(rect=(0.02, 0.04, 1, 0.98))
    fig.savefig(os.path.join(C.ASSETS_DIR, f"qualitative_{case}.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"qualitative_{case}.png ({', '.join(methods)})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", help="case drawn in the overview (default: the best SMDGC case, else the first one)")
    ap.add_argument("--n-cases", type=int, default=2, help="number of cases with a qualitative figure")
    ap.add_argument("--out-dir", default=C.ASSETS_DIR)
    args = ap.parse_args()
    C.ASSETS_DIR = args.out_dir
    os.makedirs(C.ASSETS_DIR, exist_ok=True)
    fig_training_curves()

    cases = prepared_cases()
    if not cases:
        print("pipeline.png and qualitative figures skipped: no prepared cases (run scripts/prepare_data.py)")
        return
    metrics_path = os.path.join(C.RESULTS_DIR, "metrics_per_case.csv")
    dice_of, ranked = {}, []
    if os.path.exists(metrics_path):
        df = pd.read_csv(metrics_path)
        dice_of = {case: dict(zip(sub.method, sub.dice_mean)) for case, sub in df.groupby("case")}
        best = df[df.method == ("smdgc" if "smdgc" in set(df.method) else "unet")]
        ranked = best.sort_values("dice_mean", ascending=False).case.tolist()
    fig_pipeline(args.case or (ranked[0] if ranked else cases[0]))
    if not ranked:
        print("qualitative figures skipped: no results/metrics_per_case.csv (run scripts/compute_metrics.py)")
    for case in ranked[:args.n_cases]:
        fig_qualitative(case, dice_of.get(case))


if __name__ == "__main__":
    main()
