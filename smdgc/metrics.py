"""Dice score of the hippocampus subfields."""
import numpy as np

from . import config as C


def dice(pred, gt):
    """Dice score of two binary masks; NaN when both are empty."""
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)
    total = int(pred.sum()) + int(gt.sum())
    if total == 0:
        return float("nan")
    return 2.0 * int(np.logical_and(pred, gt).sum()) / total


def subfield_dice(pred, gt):
    """Dice of every subfield and their mean for two label maps.

    Returns {"dice_ca13": ..., "dice_ca4dg": ..., "dice_sub": ..., "dice_mean": ...}.
    """
    pred = np.asarray(pred)
    gt = np.asarray(gt)
    out = {f"dice_{C.CLASS_KEYS[label]}": dice(pred == label, gt == label) for label in C.REPORT_LABELS}
    out["dice_mean"] = float(np.nanmean(list(out.values())))
    return out
