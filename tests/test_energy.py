import itertools

import numpy as np
import pytest

from smdgc.graphcut import Energy, neighbourhood_offsets, signed_distance
from phantom import random_problem


@pytest.mark.parametrize("connectivity, n", [(6, 3), (18, 9), (26, 13)])
def test_neighbourhood_is_half_of_the_full_one(connectivity, n):
    offsets = neighbourhood_offsets(connectivity)
    assert len(offsets) == n
    assert len({tuple(-c for c in o) for o in offsets} | set(offsets)) == 2 * n      # no pair listed twice


def test_two_label_terms_equal_the_binary_deep_graph_cut():
    """With Pr(bkg) = 1 - Pr(obj): K = 1 - |dP|, delta = 2 |dP| (Eq. 7-8 of DGC) and eta = exp(-dP^2)."""
    rng = np.random.default_rng(0)
    p = rng.random((3, 4, 5)).astype(np.float32)
    energy = Energy(rng.random(p.shape), np.stack([1 - p, p]), connectivity=26, kappa=0.5, delta_eps=0.0)
    flat = p.ravel()
    for k, (ix, iy, _) in enumerate(energy.edges):
        dp = np.abs(flat[ix] - flat[iy])
        k_xy, delta, _, eta, _ = energy.pair_terms(k, 0, 1)
        np.testing.assert_allclose(k_xy, 1 - dp, atol=1e-6)
        np.testing.assert_allclose(delta, 2 * dp, atol=1e-6)
        np.testing.assert_allclose(eta, np.exp(-dp ** 2), atol=1e-6)


def test_pair_cost_is_symmetric_in_the_two_labels():
    image, prob, _ = random_problem((3, 3, 3), 4, seed=1)
    energy = Energy(image, prob)
    for k in range(len(energy.edges)):
        np.testing.assert_allclose(energy.pair_cost(k, 1, 3), energy.pair_cost(k, 3, 1), rtol=1e-6)
        assert (energy.pair_cost(k, 1, 3) >= 0).all()


def test_lambda_modes():
    image, prob, _ = random_problem((3, 3, 3), 4, seed=2)
    nll = -np.log(np.clip(prob.reshape(4, -1), 1e-6, 1))
    top = np.sort(prob.reshape(4, -1), axis=0)
    psi = top[-1] - top[-2]
    np.testing.assert_allclose(Energy(image, prob, lambda_mode="none").unary, nll, rtol=1e-5)
    np.testing.assert_allclose(Energy(image, prob, lambda_mode="voxel").unary, psi * nll, rtol=1e-5)
    np.testing.assert_allclose(Energy(image, prob, lambda_mode="mean").unary, psi.mean() * nll, rtol=1e-5)
    np.testing.assert_allclose(Energy(image, prob, lambda_mode="voxel", lambda_scale=3.0).unary, 3 * psi * nll,
                               rtol=1e-5)


@pytest.mark.parametrize("connectivity", [6, 26])
@pytest.mark.parametrize("use_shape", [False, True])
def test_total_energy_matches_a_direct_evaluation_of_eq_14(connectivity, use_shape):
    shape, n_classes, kappa, eps = (3, 3, 4), 3, 0.4, 1e-2
    image, prob, labels = random_problem(shape, n_classes, seed=3)
    energy = Energy(image, prob, connectivity=connectivity, use_shape=use_shape, kappa=kappa, delta_eps=eps)

    sigma = image.std()
    top = np.sort(prob, axis=0)
    lam = top[-1] - top[-2]
    sdf = [signed_distance(p > kappa) for p in prob]
    max_steps = {6: 1, 26: 3}[connectivity]
    voxels = list(itertools.product(*[range(s) for s in shape]))
    expected = sum(lam[v] * -np.log(max(prob[(labels[v],) + v], 1e-6)) for v in voxels)
    for x, y in itertools.combinations(voxels, 2):
        step = np.subtract(y, x)
        if np.abs(step).max() > 1 or np.abs(step).sum() > max_steps or labels[x] == labels[y]:
            continue
        l, m = labels[x], labels[y]
        dl, dm = abs(prob[(l,) + x] - prob[(l,) + y]), abs(prob[(m,) + x] - prob[(m,) + y])
        b = ((1 - 0.5 * (dl + dm)) * np.exp(-(image[x] - image[y]) ** 2 / (2 * sigma ** 2))
             / np.linalg.norm(step) / max(dl + dm, eps))
        if use_shape:
            dist = [abs(0.5 * (sdf[lab][x] + sdf[lab][y])) for lab in (l, m) if sdf[lab] is not None]
            if dist:
                b += np.exp(-0.5 * (dl ** 2 + dm ** 2)) * np.mean(dist)
        expected += b

    total, data, pairwise = energy.total(labels, return_parts=True)
    assert total == pytest.approx(expected, rel=1e-5)
    assert total == pytest.approx(data + pairwise)
    assert energy.total(np.zeros(shape, dtype=int), return_parts=True)[2] == 0      # one label: nothing is cut
