"""Prepare the Kulaga-Yoskovitz (MNI-HISUB25) dataset for SMDGC.

For every subject and both hemispheres, the 0.4 mm MNI-space T1 and T2 images and the subfield labels
are cropped to a fixed box around the hippocampus. Left crops are mirrored, so all 2 x 25 = 50 samples
share one orientation (preprocessing of Manjon et al., Scientific Reports 2022). The subjects are then
split into folds for cross validation; both hemispheres of a subject always stay in the same fold.

Writes:
    data/processed/{t1,t2,label}/<subject>_<side>.nii.gz
    data/splits/folds.csv                                   (case, subject, side, fold)

Usage:
    python scripts/prepare_data.py [--raw-dir .../mri_dataset] [--out-dir data] [--subjects s01 s02 ...]
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smdgc import config as C  # noqa: E402
from smdgc.data import case_name, crop_and_flip, make_folds, write_folds  # noqa: E402


def find_subjects(raw_dir):
    return sorted(d for d in os.listdir(raw_dir)
                  if os.path.isfile(os.path.join(raw_dir, d, C.RAW_LABEL_PATTERN.format(subject=d, side="L"))))


def convert_subject(args):
    raw_dir, subject, processed_dir = args
    folder = os.path.join(raw_dir, subject)
    images = {m: nib.load(os.path.join(folder, p.format(subject=subject))) for m, p in C.RAW_IMAGE_PATTERN.items()}
    report = []
    for side in C.SIDES:
        label = nib.load(os.path.join(folder, C.RAW_LABEL_PATTERN.format(subject=subject, side=side)))
        for m, img in images.items():
            if img.shape != label.shape or not np.allclose(img.affine, label.affine, atol=1e-3):
                raise ValueError(f"{subject}: {m} image and {side} labels are not on the same grid")
        flip = side == C.FLIP_SIDE
        case = case_name(subject, side)
        crop = crop_and_flip(label, C.CROP_CENTER[side], C.CROP_SIZE, flip)
        seg = np.rint(np.asanyarray(crop.dataobj)).astype(np.uint8)
        unknown = set(np.unique(seg).tolist()) - set(range(C.N_CLASSES))
        if unknown:
            raise ValueError(f"{case}: unexpected label values {sorted(unknown)}")
        # Labelled voxels in the whole volume, counted on the stored integers (no full float copy).
        proxy = label.dataobj
        n_total = int((np.asanyarray(proxy.get_unscaled()) > (0.5 - proxy.inter) / proxy.slope).sum())
        nib.save(nib.Nifti1Image(seg, crop.affine), os.path.join(processed_dir, "label", f"{case}.nii.gz"))
        for m, img in images.items():
            crop = crop_and_flip(img, C.CROP_CENTER[side], C.CROP_SIZE, flip)
            data = np.asanyarray(crop.dataobj).astype(np.float32)
            nib.save(nib.Nifti1Image(data, crop.affine), os.path.join(processed_dir, m, f"{case}.nii.gz"))
        report.append((case, [int((seg == k).sum()) for k in range(1, C.N_CLASSES)], n_total - int((seg > 0).sum())))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=C.RAW_DIR, help="folder that contains s01 ... s25")
    ap.add_argument("--out-dir", default=C.DATA_DIR)
    ap.add_argument("--subjects", nargs="*", help="only these subjects (default: all found)")
    ap.add_argument("--folds", type=int, default=C.N_FOLDS)
    ap.add_argument("--seed", type=int, default=C.SPLIT_SEED)
    ap.add_argument("--workers", type=int, default=2, help="subjects converted in parallel (about 2 GB RAM each)")
    args = ap.parse_args()

    subjects = args.subjects or find_subjects(args.raw_dir)
    if not subjects:
        sys.exit(f"No subjects found in {args.raw_dir}")
    processed_dir = os.path.join(args.out_dir, "processed")
    for kind in list(C.RAW_IMAGE_PATTERN) + ["label"]:
        os.makedirs(os.path.join(processed_dir, kind), exist_ok=True)

    fold_of = make_folds(subjects, args.folds, args.seed)
    folds_csv = os.path.join(args.out_dir, "splits", "folds.csv")
    write_folds(folds_csv, fold_of)
    for k in sorted(set(fold_of.values())):
        print(f"fold {k}: {' '.join(s for s in sorted(fold_of) if fold_of[s] == k)}")

    names = [C.CLASS_NAMES[k] for k in range(1, C.N_CLASSES)]
    jobs = [(args.raw_dir, s, processed_dir) for s in subjects]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for report in ex.map(convert_subject, jobs):
            for case, voxels, outside in report:
                print(f"  {case}: " + ", ".join(f"{n} {v}" for n, v in zip(names, voxels)), flush=True)
                if outside:
                    print(f"  WARNING: {case} has {outside} labelled voxels outside the crop box")
    print(f"Wrote {2 * len(subjects)} cases of size {C.CROP_SIZE} to {processed_dir} and the folds to {folds_csv}")


if __name__ == "__main__":
    main()
