"""Cases, cropping, cross-validation folds and MONAI transforms."""
import csv
import os
import random

import torch
from monai.transforms import Compose, EnsureChannelFirstd, EnsureTyped, Lambda, LoadImaged, NormalizeIntensityd

from . import config as C


# ---------------------------------------------------------------- cropping (used by scripts/prepare_data.py)
def crop_and_flip(img, center, size, flip):
    """Crop a nibabel image to ``size`` voxels around ``center`` and optionally mirror it along x.

    The affine of the result still maps every voxel to its original world position.
    """
    start = [c - s // 2 for c, s in zip(center, size)]
    stop = [a + s for a, s in zip(start, size)]
    if min(start) < 0 or any(b > n for b, n in zip(stop, img.shape[:3])):
        raise ValueError(f"crop {start}..{stop} does not fit in an image of shape {img.shape[:3]}")
    sub = img.slicer[start[0]:stop[0], start[1]:stop[1], start[2]:stop[2]]
    return sub.slicer[::-1] if flip else sub


# ---------------------------------------------------------------- folds
def case_name(subject, side):
    return f"{subject}_{side}"


def make_folds(subjects, n_folds=C.N_FOLDS, seed=C.SPLIT_SEED):
    """Assign every subject to one fold (shuffle once, then deal round-robin). Returns {subject: fold}."""
    order = sorted(subjects)
    random.Random(seed).shuffle(order)
    return {subject: i % n_folds for i, subject in enumerate(order)}


def write_folds(path, fold_of, sides=C.SIDES):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "subject", "side", "fold"])
        for subject in sorted(fold_of):
            for side in sides:
                w.writerow([case_name(subject, side), subject, side, fold_of[subject]])


def read_folds(path=None):
    """Rows of the fold table: dicts with case, subject, side and (int) fold."""
    with open(path or C.FOLDS_CSV, newline="") as f:
        return [{**row, "fold": int(row["fold"])} for row in csv.DictReader(f)]


def split_cases(rows, fold, val_subjects=C.VAL_SUBJECTS):
    """Case names of one cross-validation fold: {"train": [...], "val": [...], "test": [...]}.

    The test set is the fold itself. The validation set, used only to select the checkpoint, is the first
    ``val_subjects`` subjects of the next fold; all remaining subjects are used for training.
    """
    n_folds = max(r["fold"] for r in rows) + 1
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold must be in 0..{n_folds - 1}, got {fold}")
    test = {r["subject"] for r in rows if r["fold"] == fold}
    val = set(sorted({r["subject"] for r in rows if r["fold"] == (fold + 1) % n_folds} - test)[:val_subjects])
    split = {"train": [], "val": [], "test": []}
    for r in rows:
        name = "test" if r["subject"] in test else "val" if r["subject"] in val else "train"
        split[name].append(r["case"])
    return split


# ---------------------------------------------------------------- files and transforms
def processed_path(kind, case, processed_dir=None):
    """Path of a cropped volume; ``kind`` is "t1", "t2" or "label"."""
    return os.path.join(processed_dir or C.PROCESSED_DIR, kind, f"{case}.nii.gz")


def case_files(cases, processed_dir=None):
    """MONAI data dicts for a list of case names."""
    return [{"case": case, "seg": processed_path("label", case, processed_dir),
             **{m: processed_path(m, case, processed_dir) for m in C.MODALITIES}} for case in cases]


def _stack_modalities(d):
    return {"case": d["case"], "seg": d["seg"], "img": torch.cat([d[m] for m in C.MODALITIES], dim=0)}


def transforms():
    """Load a case, z-score every modality (as Manjon et al.) and stack the modalities as channels.

    There is no random flip: the crops are already brought to one orientation by prepare_data.py.
    """
    keys = list(C.MODALITIES)
    return Compose([
        LoadImaged(keys=keys + ["seg"], image_only=True),
        EnsureChannelFirstd(keys=keys + ["seg"]),
        NormalizeIntensityd(keys=keys),
        Lambda(func=_stack_modalities),
        EnsureTyped(keys=["img", "seg"], dtype=torch.float32, track_meta=False),
    ])
