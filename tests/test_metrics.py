import math

import numpy as np
import pytest

from smdgc.metrics import dice, subfield_dice


def test_dice_of_binary_masks():
    a = np.array([1, 1, 0, 0], dtype=bool)
    assert dice(a, a) == 1.0
    assert dice(a, ~a) == 0.0
    assert dice(a, np.array([1, 0, 0, 0], dtype=bool)) == pytest.approx(2 / 3)
    assert math.isnan(dice(np.zeros(4, dtype=bool), np.zeros(4, dtype=bool)))


def test_subfield_dice_reports_the_three_subfields_and_their_mean():
    gt = np.array([0, 1, 1, 2, 2, 3, 3, 0])
    pred = np.array([0, 1, 1, 2, 3, 3, 3, 0])
    d = subfield_dice(pred, gt)
    assert d["dice_ca13"] == 1.0                       # label 1
    assert d["dice_sub"] == pytest.approx(2 / 3)       # label 2: 1 of 2 voxels found
    assert d["dice_ca4dg"] == pytest.approx(4 / 5)     # label 3: 2 true, 3 predicted
    assert d["dice_mean"] == pytest.approx((1 + 2 / 3 + 4 / 5) / 3)
    assert list(d) == ["dice_ca13", "dice_ca4dg", "dice_sub", "dice_mean"]      # order of the paper's tables
