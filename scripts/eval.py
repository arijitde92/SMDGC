"""Run the trained 3D UNet on the held-out cases of each fold and export its outputs.

Writes, for every test case, to results/unet_outputs/:
    <case>_prob.nii.gz   softmax probabilities, 4D (X, Y, Z, class)
    <case>_pred.nii.gz   UNet segmentation (argmax)
plus index.csv (case, subject, side, fold). These files are the input of scripts/graphcut.py.

Usage:
    python scripts/eval.py [--fold all] [--model checkpoints/fold0/best_model.pth]
"""
import argparse
import csv
import logging
import os
import sys
from time import time

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import monai
from monai.data import list_data_collate

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smdgc import config as C  # noqa: E402
from smdgc.data import case_files, processed_path, read_folds, split_cases, transforms  # noqa: E402
from smdgc.metrics import subfield_dice  # noqa: E402
from smdgc.model import build_unet  # noqa: E402

INDEX_FIELDS = ["case", "subject", "side", "fold"]


def evaluate_fold(fold, rows, model_path, out_dir, device):
    """Predict the test cases of one fold. Returns their index rows and mean subfield Dice scores."""
    cases = split_cases(rows, fold)["test"]
    loader = DataLoader(monai.data.Dataset(data=case_files(cases), transform=transforms()), batch_size=1,
                        num_workers=C.NUM_WORKERS, collate_fn=list_data_collate)
    model = build_unet()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device).eval()
    dices = []
    for batch in tqdm(loader, desc=f"fold {fold}"):
        case = batch["case"][0]
        with torch.no_grad():
            prob = torch.softmax(model(batch["img"].to(device)), dim=1)[0].cpu().numpy()   # (C, X, Y, Z)
        pred = prob.argmax(axis=0).astype(np.uint8)
        affine = nib.load(processed_path("label", case)).affine
        nib.save(nib.Nifti1Image(np.moveaxis(prob, 0, -1).astype(np.float32), affine),
                 os.path.join(out_dir, f"{case}_prob.nii.gz"))
        nib.save(nib.Nifti1Image(pred, affine), os.path.join(out_dir, f"{case}_pred.nii.gz"))
        dices.append(subfield_dice(pred, batch["seg"][0, 0].numpy())["dice_mean"])
    by_case = {r["case"]: r for r in rows}
    return [{k: by_case[c][k] for k in INDEX_FIELDS} for c in cases], dices


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", default="all", help=f"fold index 0..{C.N_FOLDS - 1}, or 'all'")
    ap.add_argument("--model", help="weights to use instead of checkpoints/fold<k>/best_model.pth (single fold)")
    ap.add_argument("--out-dir", default=C.UNET_OUTPUT_DIR)
    args = ap.parse_args()
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)

    rows = read_folds()
    folds = sorted({r["fold"] for r in rows}) if args.fold == "all" else [int(args.fold)]
    if args.model and len(folds) != 1:
        sys.exit("--model needs a single --fold")
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Keep the index rows of folds evaluated earlier, replace those of the folds evaluated now.
    index_path = os.path.join(args.out_dir, "index.csv")
    index = []
    if os.path.exists(index_path):
        with open(index_path, newline="") as f:
            index = [r for r in csv.DictReader(f) if int(r["fold"]) not in folds]

    start_time = time()
    for fold in folds:
        new_rows, dices = evaluate_fold(fold, rows, args.model or C.best_model_path(fold), args.out_dir, device)
        index += new_rows
        print(f"Fold {fold}: {len(dices)} test cases, UNet mean subfield Dice {np.mean(dices):.4f}")
    with open(index_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        w.writeheader()
        w.writerows(sorted(index, key=lambda r: r["case"]))
    print(f"Wrote the UNet outputs of {len(index)} cases to {args.out_dir} "
          f"in {(time() - start_time) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
