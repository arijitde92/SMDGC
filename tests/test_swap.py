import itertools

import numpy as np
import pytest

from smdgc.graphcut import Energy, smdgc_segment, swap_move
from smdgc.metrics import subfield_dice
from phantom import make_phantom, random_problem


def brute_force_minimum(energy, labels, free, alpha, beta):
    """Lowest energy over all alpha / beta assignments of the voxels ``free`` (flat indices)."""
    f = labels.ravel().copy()
    best = np.inf
    for assignment in itertools.product((alpha, beta), repeat=len(free)):
        f[free] = assignment
        best = min(best, energy.total(f))
    return best


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("connectivity", [6, 26])
@pytest.mark.parametrize("use_shape", [False, True])
def test_standard_swap_finds_the_optimal_move(seed, connectivity, use_shape):
    image, prob, labels = random_problem(seed=seed)
    energy = Energy(image, prob, connectivity=connectivity, use_shape=use_shape)
    for alpha, beta in itertools.combinations(range(3), 2):
        before = energy.total(labels)
        new, stats = swap_move(energy, labels, alpha, beta, deep=False)
        free = np.flatnonzero(np.isin(labels.ravel(), (alpha, beta)))
        assert stats.n_nodes == len(free) and stats.n_clamped == 0
        assert energy.total(new) == pytest.approx(brute_force_minimum(energy, labels, free, alpha, beta), rel=1e-6)
        assert energy.total(new) - before == pytest.approx(stats.delta_energy, abs=1e-6 * max(before, 1))
        assert stats.delta_energy <= 1e-9
        untouched = ~np.isin(labels.ravel(), (alpha, beta))
        assert (new[untouched] == labels.ravel()[untouched]).all()      # other labels never change in a swap


@pytest.mark.parametrize("seed", range(4))
def test_deep_swap_follows_the_unet_where_it_is_confident_and_cuts_the_rest(seed):
    tau = 0.5
    image, prob, labels = random_problem(seed=seed, concentration=0.3)
    energy = Energy(image, prob)
    flat = labels.ravel()
    for alpha, beta in itertools.combinations(range(3), 2):
        confidence = prob[alpha].ravel() - prob[beta].ravel()
        active = np.isin(flat, (alpha, beta))
        new, stats = swap_move(energy, labels, alpha, beta, deep=True, tau=tau)
        assert (new[active & (confidence > tau)] == alpha).all()
        assert (new[active & (confidence < -tau)] == beta).all()
        free = np.flatnonzero(active & (np.abs(confidence) <= tau))
        assert stats.n_nodes == len(free)
        clamped = flat.copy()
        clamped[active & (confidence > tau)] = alpha
        clamped[active & (confidence < -tau)] = beta
        assert energy.total(new) == pytest.approx(brute_force_minimum(energy, clamped, free, alpha, beta), rel=1e-6)


def test_deep_swap_without_confident_voxels_is_the_standard_swap():
    image, prob, labels = random_problem((3, 3, 3), 4, seed=5)
    energy = Energy(image, prob)
    standard, _ = swap_move(energy, labels, 0, 2, deep=False)
    deep, stats = swap_move(energy, labels, 0, 2, deep=True, tau=1.0)   # a probability gap never exceeds 1
    assert stats.n_clamped == 0
    assert energy.total(deep) == pytest.approx(energy.total(standard), rel=1e-9)


def test_swap_with_absent_labels_changes_nothing():
    image, prob, _ = random_problem((2, 2, 2), 3, seed=6)
    labels = np.zeros((2, 2, 2), dtype=int)
    new, stats = swap_move(Energy(image, prob), labels, 1, 2)
    assert stats.n_active == 0 and (new == 0).all()


@pytest.mark.parametrize("variant", [dict(swap="standard", use_shape=False), dict(swap="deep", use_shape=False),
                                     dict(swap="deep", use_shape=True)])
def test_segmentation_never_raises_the_energy(variant):
    image, prob, _ = make_phantom()
    labels, info = smdgc_segment(image, prob, return_info=True, **variant)
    assert labels.shape == image.shape and labels.dtype == np.uint8
    assert set(np.unique(labels)) <= {0, 1, 2, 3}
    assert info["energy_final"] <= info["energy_initial"] + 1e-6
    assert 1 <= info["cycles"] <= 10


def test_deep_swap_builds_smaller_graphs_than_the_standard_swap():
    image, prob, _ = make_phantom()
    _, standard = smdgc_segment(image, prob, swap="standard", use_shape=False, return_info=True, max_cycles=1)
    _, deep = smdgc_segment(image, prob, swap="deep", use_shape=False, return_info=True, max_cycles=1)
    assert 0 < deep["graph_nodes"] < standard["graph_nodes"]
    assert deep["graph_edges"] < standard["graph_edges"]


def test_voxels_outside_the_region_of_interest_stay_background():
    image, prob, _ = make_phantom(shape=(24, 32, 28))
    prob = np.pad(prob, ((0, 0), (10, 10), (10, 10), (10, 10)))
    prob[0][prob.sum(axis=0) == 0] = 1.0                       # padding: certain background
    image = np.pad(image, 10)
    labels, info = smdgc_segment(image, prob, return_info=True)
    assert info["roi_shape"] < image.shape
    assert not labels[:4].any() and not labels[-4:].any()


def test_background_only_volume_is_returned_unchanged():
    prob = np.zeros((4, 8, 8, 8), dtype=np.float32)
    prob[0] = 1.0
    labels, info = smdgc_segment(np.zeros((8, 8, 8)), prob, return_info=True)
    assert not labels.any() and info["cycles"] == 0


def test_graph_cut_does_not_hurt_dice_on_the_phantom():
    image, prob, gt = make_phantom(seed=1)
    before = subfield_dice(prob.argmax(axis=0), gt)["dice_mean"]
    after = subfield_dice(smdgc_segment(image, prob), gt)["dice_mean"]
    assert after >= before - 0.01
