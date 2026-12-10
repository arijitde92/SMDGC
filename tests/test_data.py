import importlib.util
import os

import nibabel as nib
import numpy as np
import pytest
import torch

from smdgc import config as C
from smdgc.data import (case_files, crop_and_flip, make_folds, read_folds, split_cases, transforms,
                        write_folds)

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPTS, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_folds_keep_both_sides_of_a_subject_together(tmp_path):
    subjects = [f"s{i:02d}" for i in range(1, 26)]
    fold_of = make_folds(subjects)
    assert sorted(fold_of) == subjects
    assert [list(fold_of.values()).count(k) for k in range(5)] == [5] * 5
    assert fold_of == make_folds(reversed(subjects))              # depends only on the seed

    path = tmp_path / "splits" / "folds.csv"
    write_folds(str(path), fold_of)
    rows = read_folds(str(path))
    assert len(rows) == 50
    seen_as_test = []
    for fold in range(5):
        split = split_cases(rows, fold)
        assert (len(split["train"]), len(split["val"]), len(split["test"])) == (36, 4, 10)
        subject_sets = [{c.split("_")[0] for c in split[name]} for name in ("train", "val", "test")]
        assert not (subject_sets[0] & subject_sets[1] or subject_sets[0] & subject_sets[2]
                    or subject_sets[1] & subject_sets[2])
        seen_as_test += split["test"]
    assert sorted(seen_as_test) == sorted(r["case"] for r in rows)    # every case is tested exactly once


def test_crop_and_flip_keeps_world_coordinates():
    data = np.arange(10 * 12 * 8, dtype=np.float32).reshape(10, 12, 8)
    affine = np.diag([0.4, 0.4, 0.4, 1.0])
    affine[:3, 3] = [-90, -126, -72]
    img = nib.Nifti1Image(data, affine)

    crop = crop_and_flip(img, center=(5, 6, 4), size=(4, 6, 4), flip=False)
    np.testing.assert_array_equal(np.asarray(crop.dataobj), data[3:7, 3:9, 2:6])
    np.testing.assert_allclose(crop.affine @ [0, 0, 0, 1], affine @ [3, 3, 2, 1])

    flipped = crop_and_flip(img, center=(5, 6, 4), size=(4, 6, 4), flip=True)
    np.testing.assert_array_equal(np.asarray(flipped.dataobj), data[3:7, 3:9, 2:6][::-1])
    np.testing.assert_allclose(flipped.affine @ [0, 0, 0, 1], affine @ [6, 3, 2, 1])   # first voxel was x = 6

    with pytest.raises(ValueError):
        crop_and_flip(img, center=(1, 6, 4), size=(4, 6, 4), flip=False)


@pytest.fixture
def tiny_dataset(tmp_path, monkeypatch):
    """A raw dataset with the file layout of MNI-HISUB25 (two subjects, 24 x 20 x 16 voxels), prepared."""
    monkeypatch.setattr(C, "CROP_SIZE", (8, 16, 16))
    monkeypatch.setattr(C, "CROP_CENTER", {"L": (6, 10, 8), "R": (18, 10, 8)})
    monkeypatch.setattr(C, "PROCESSED_DIR", str(tmp_path / "data" / "processed"))
    rng = np.random.default_rng(0)
    affine = np.diag([0.4, 0.4, 0.4, 1.0])
    raw = tmp_path / "raw"
    labels = {}
    for subject in ("s01", "s02"):
        (raw / subject).mkdir(parents=True)
        for pattern in C.RAW_IMAGE_PATTERN.values():
            image = rng.random((24, 20, 16)).astype(np.float32)
            nib.save(nib.Nifti1Image(image, affine), str(raw / subject / pattern.format(subject=subject)))
        for side, x0 in (("L", 3), ("R", 15)):
            lab = np.zeros((24, 20, 16), dtype=np.int16)
            lab[x0:x0 + 3, 5:15, 4:12] = 1
            lab[x0 + 3:x0 + 5, 5:15, 4:12] = 2
            lab[x0 + 5, 5:15, 4:12] = 3
            labels[subject, side] = lab
            nib.save(nib.Nifti1Image(lab, affine),
                     str(raw / subject / C.RAW_LABEL_PATTERN.format(subject=subject, side=side)))
    prepare = load_script("prepare_data")
    for kind in ("t1", "t2", "label"):
        os.makedirs(os.path.join(C.PROCESSED_DIR, kind))
    reports = [prepare.convert_subject((str(raw), s, C.PROCESSED_DIR)) for s in ("s01", "s02")]
    return raw, labels, reports


def test_prepare_data_crops_both_sides_and_mirrors_the_left_one(tiny_dataset):
    raw, labels, reports = tiny_dataset
    assert [case for report in reports for case, _, _ in report] == ["s01_L", "s01_R", "s02_L", "s02_R"]
    for report in reports:
        for _, voxels, outside in report:
            assert voxels == [240, 160, 80] and outside == 0
    right = nib.load(os.path.join(C.PROCESSED_DIR, "label", "s01_R.nii.gz"))
    left = nib.load(os.path.join(C.PROCESSED_DIR, "label", "s01_L.nii.gz"))
    assert right.shape == left.shape == (8, 16, 16) and right.get_data_dtype() == np.uint8
    np.testing.assert_array_equal(np.asarray(right.dataobj), labels["s01", "R"][14:22, 2:18, 0:16])
    np.testing.assert_array_equal(np.asarray(left.dataobj), labels["s01", "L"][2:10, 2:18, 0:16][::-1])
    t2 = nib.load(os.path.join(C.PROCESSED_DIR, "t2", "s01_L.nii.gz"))
    source = nib.load(str(raw / "s01" / C.RAW_IMAGE_PATTERN["t2"].format(subject="s01")))
    np.testing.assert_allclose(np.asarray(t2.dataobj), np.asarray(source.dataobj)[2:10, 2:18, 0:16][::-1])
    np.testing.assert_allclose(t2.affine, left.affine)


@pytest.mark.parametrize("modalities", [("t2",), ("t1", "t2")])
def test_transforms_model_and_loss_shapes(tiny_dataset, monkeypatch, modalities):
    """Loader output, one forward pass and the loss value. No optimisation step is taken."""
    import monai
    from smdgc.model import build_unet

    monkeypatch.setattr(C, "MODALITIES", modalities)
    sample = transforms()(case_files(["s01_L"])[0])
    assert sample["case"] == "s01_L"
    assert sample["img"].shape == (len(modalities), 8, 16, 16) and sample["img"].dtype == torch.float32
    assert sample["seg"].shape == (1, 8, 16, 16)
    assert sample["img"][0].mean().abs() < 1e-4 and sample["img"][0].std() == pytest.approx(1, abs=1e-3)
    assert set(sample["seg"].unique().tolist()) == {0.0, 1.0, 2.0, 3.0}

    model = build_unet().eval()
    x = torch.zeros(1, len(modalities), 32, 32, 32)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (1, C.N_CLASSES, 32, 32, 32)
    loss = monai.losses.DiceLoss(softmax=True, to_onehot_y=True)(logits, torch.zeros(1, 1, 32, 32, 32))
    assert torch.isfinite(loss)
