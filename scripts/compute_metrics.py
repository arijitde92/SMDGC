"""Compute per-case and summary Dice scores for the UNet and every graph cut variant that was run.

Inputs : results/unet_outputs/{index.csv, <case>_pred.nii.gz}, results/<variant>_outputs/<case>.nii.gz
         and the manual labels in data/processed/label/
Outputs: results/metrics_per_case.csv, results/summary.json, results/results.md

Usage:
    python scripts/compute_metrics.py [--update-readme]
"""
import argparse
import json
import os
import re
import sys

import nibabel as nib
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smdgc import config as C  # noqa: E402
from smdgc.data import processed_path  # noqa: E402
from smdgc.metrics import subfield_dice  # noqa: E402

METHOD_NAMES = {"unet": "Multi-class UNet", "dgc-swap": "DGC with α-β swap",
                "dgc-dlswap": "DGC with deep learned α-β swap", "smdgc": "SMDGC"}
DICE_KEYS = [f"dice_{C.CLASS_KEYS[label]}" for label in C.REPORT_LABELS] + ["dice_mean"]
README_BLOCK = ("<!-- REPRODUCTION:START -->", "<!-- REPRODUCTION:END -->")


def read(path):
    return np.asarray(nib.load(path).dataobj)


def collect(index):
    """One row per (case, method) with the Dice scores, and the run time for graph cut variants."""
    variants = [v for v in C.GRAPHCUT_VARIANTS if os.path.isdir(C.graphcut_output_dir(v))]
    timing = {}
    for v in variants:
        path = os.path.join(C.graphcut_output_dir(v), "timing.csv")
        if os.path.exists(path):
            timing[v] = pd.read_csv(path).set_index("case")["seconds"]
    rows = []
    for r in tqdm(index.itertuples(), total=len(index)):
        gt = read(processed_path("label", r.case))
        outputs = {"unet": os.path.join(C.UNET_OUTPUT_DIR, f"{r.case}_pred.nii.gz")}
        outputs.update({v: os.path.join(C.graphcut_output_dir(v), f"{r.case}.nii.gz") for v in variants})
        for method, path in outputs.items():
            if not os.path.exists(path):
                continue
            row = {"case": r.case, "subject": r.subject, "side": r.side, "fold": r.fold, "method": method}
            row.update(subfield_dice(read(path), gt))
            if method in timing and r.case in timing[method].index:
                row["seconds"] = float(timing[method][r.case])
            rows.append(row)
    return pd.DataFrame(rows)


def summarise(df):
    out = {}
    for method in [m for m in METHOD_NAMES if m in set(df.method)]:
        sub = df[df.method == method]
        d = out[method] = {"n": int(len(sub))}
        for key in DICE_KEYS:
            d[key] = {"mean": float(sub[key].mean()), "std": float(sub[key].std(ddof=0))}
        if "seconds" in sub and sub["seconds"].notna().any():
            d["seconds"] = float(sub["seconds"].mean())
    return out


def to_markdown(summary):
    names = [C.CLASS_NAMES[label] for label in C.REPORT_LABELS] + ["Mean"]
    lines = ["| Method | N | " + " | ".join(names) + " | Time (s) |", "|" + " --- |" * (len(names) + 3)]
    for method, d in summary.items():
        cells = [f"{d[k]['mean']:.4f} ± {d[k]['std']:.4f}" for k in DICE_KEYS]
        seconds = f"{d['seconds']:.1f}" if "seconds" in d else "-"
        lines.append(f"| {METHOD_NAMES[method]} | {d['n']} | " + " | ".join(cells) + f" | {seconds} |")
    return "\n".join(lines) + "\n"


def update_readme(table):
    path = os.path.join(C.ROOT_DIR, "README.md")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    start, end = README_BLOCK
    if start not in text or end not in text:
        sys.exit(f"README.md has no {start} ... {end} block")
    block = f"{start}\n\n{table}\n{end}"
    with open(path, "w", encoding="utf-8") as f:
        f.write(re.sub(re.escape(start) + ".*?" + re.escape(end), lambda _: block, text, flags=re.S))
    print("Updated the reproduction table in README.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--update-readme", action="store_true", help="write the summary table into README.md")
    args = ap.parse_args()

    index = pd.read_csv(os.path.join(C.UNET_OUTPUT_DIR, "index.csv"))
    df = collect(index)
    df.to_csv(os.path.join(C.RESULTS_DIR, "metrics_per_case.csv"), index=False, float_format="%.6f")
    summary = summarise(df)
    with open(os.path.join(C.RESULTS_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    table = to_markdown(summary)
    with open(os.path.join(C.RESULTS_DIR, "results.md"), "w", encoding="utf-8") as f:
        f.write(f"# Cross-validation results (Dice, mean ± std over {index.case.nunique()} cases)\n\n" + table)
    print(table)
    if args.update_readme:
        update_readme(table)


if __name__ == "__main__":
    main()
