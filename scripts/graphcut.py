"""Shape induced Multi-class Deep Graph Cut: refine the UNet segmentations.

Reads the UNet outputs written by scripts/eval.py (results/unet_outputs/) and the cropped intensity
images, and writes one label map per case to results/<variant>_outputs/<case>.nii.gz together with
timing.csv (run time, cycles, energies, graph size).

Variants:
    smdgc        proposed method: DGC energy + shape term, deep-learned alpha-beta swap   (Eq. 14, Eq. 11)
    dgc-dlswap   ablation: multi-class DGC energy, deep-learned alpha-beta swap           (Table 2)
    dgc-swap     ablation: multi-class DGC energy, standard alpha-beta swap               (Table 2)

Usage:
    python scripts/graphcut.py [--variant smdgc] [--cases s01_L s01_R ...]
"""
import argparse
import csv
import os
import sys
import warnings

import nibabel as nib
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smdgc import config as C  # noqa: E402
from smdgc.data import processed_path  # noqa: E402
from smdgc.graphcut import smdgc_segment  # noqa: E402
from smdgc.metrics import subfield_dice  # noqa: E402

TIMING_FIELDS = ["case", "seconds", "cycles", "moves", "graph_nodes", "graph_edges", "changed_voxels",
                 "energy_initial", "energy_final"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="smdgc", choices=list(C.GRAPHCUT_VARIANTS))
    ap.add_argument("--swap", choices=["deep", "standard"], help="override the swap move of the variant")
    ap.add_argument("--no-shape", action="store_true", help="drop the shape term eta * S_DGC")
    ap.add_argument("--tau", type=float, default=C.TAU, help="UNet confidence threshold of the deep-learned swap")
    ap.add_argument("--kappa", type=float, default=C.KAPPA, help="probability threshold of the shape template")
    ap.add_argument("--connectivity", type=int, default=C.CONNECTIVITY, choices=[6, 18, 26])
    ap.add_argument("--lambda-mode", default=C.LAMBDA_MODE, choices=["voxel", "mean", "none"])
    ap.add_argument("--cases", nargs="*", help="only these cases (default: every case in --in-dir)")
    ap.add_argument("--in-dir", default=C.UNET_OUTPUT_DIR)
    ap.add_argument("--out-dir", help="default: results/<variant>_outputs")
    args = ap.parse_args()

    settings = dict(C.GRAPHCUT_VARIANTS[args.variant])
    if args.swap:
        settings["swap"] = args.swap
    if args.no_shape:
        settings["use_shape"] = False
    out_dir = args.out_dir or C.graphcut_output_dir(args.variant)
    os.makedirs(out_dir, exist_ok=True)

    cases = args.cases or sorted(f[:-len("_prob.nii.gz")] for f in os.listdir(args.in_dir)
                                 if f.endswith("_prob.nii.gz"))
    if not cases:
        sys.exit(f"No <case>_prob.nii.gz files in {args.in_dir}; run scripts/eval.py first")
    print(f"{args.variant}: {len(cases)} cases, shape term {'on' if settings['use_shape'] else 'off'}, "
          f"{settings['swap']} alpha-beta swap, {args.connectivity}-neighbourhood")

    rows, unet_dice, gc_dice = [], [], []
    for case in tqdm(cases):
        prob_img = nib.load(os.path.join(args.in_dir, f"{case}_prob.nii.gz"))
        prob = np.moveaxis(np.asarray(prob_img.dataobj, dtype=np.float32), -1, 0)        # (C, X, Y, Z)
        image = np.asarray(nib.load(processed_path(C.GC_INTENSITY_MODALITY, case)).dataobj, dtype=np.float32)
        labels, info = smdgc_segment(image, prob, tau=args.tau, kappa=args.kappa, connectivity=args.connectivity,
                                     lambda_mode=args.lambda_mode, return_info=True, **settings)
        nib.save(nib.Nifti1Image(labels, prob_img.affine), os.path.join(out_dir, f"{case}.nii.gz"))
        rows.append({"case": case, **{k: info[k] for k in TIMING_FIELDS[1:]}})
        gt_path = processed_path("label", case)
        if os.path.exists(gt_path):
            gt = np.asarray(nib.load(gt_path).dataobj)
            unet_dice.append(subfield_dice(prob.argmax(axis=0), gt)["dice_mean"])
            gc_dice.append(subfield_dice(labels, gt)["dice_mean"])

    with open(os.path.join(out_dir, "timing.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TIMING_FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} segmentations to {out_dir}")
    print(f"Mean time per volume: {np.mean([r['seconds'] for r in rows]):.2f} s")
    if gc_dice:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            print(f"Mean subfield Dice: UNet {np.nanmean(unet_dice):.4f} -> {args.variant} {np.nanmean(gc_dice):.4f}")


if __name__ == "__main__":
    main()
