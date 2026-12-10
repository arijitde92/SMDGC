import numpy as np

from smdgc.graphcut import Energy, signed_distance
from smdgc.graphcut.shape import midpoint_distance


def test_signed_distance_of_a_half_space():
    mask = np.zeros((8, 4, 4), dtype=bool)
    mask[:3] = True                                   # the boundary lies between x = 2 and x = 3
    sdf = signed_distance(mask)
    np.testing.assert_allclose(sdf[:, 0, 0], [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5])


def test_midpoint_distance_is_zero_on_the_boundary_and_grows_away_from_it():
    mask = np.zeros((8, 1, 1), dtype=bool)
    mask[:3] = True
    sdf = signed_distance(mask).ravel()
    ix, iy = np.arange(7), np.arange(1, 8)            # neighbours along x
    np.testing.assert_allclose(midpoint_distance(sdf, ix, iy), [2, 1, 0, 1, 2, 3, 4])


def test_no_boundary_gives_no_template():
    assert signed_distance(np.zeros((3, 3, 3), dtype=bool)) is None
    assert signed_distance(np.ones((3, 3, 3), dtype=bool)) is None


def test_signed_distance_of_a_ball():
    x, y, z = np.meshgrid(*[np.arange(-12, 13)] * 3, indexing="ij")
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    sdf = signed_distance(r <= 8)
    assert np.abs(sdf - (r - 8)).max() < 1.0
    assert (sdf[r <= 8] < 0).all() and (sdf[r > 8] > 0).all()


def test_shape_term_is_cheapest_where_the_cut_follows_the_template():
    """Two labels separated at x = 4: cutting there costs no shape energy, cutting elsewhere does."""
    prob = np.zeros((2, 8, 3, 3), dtype=np.float32)
    prob[0, :4] = prob[1, 4:] = 0.9
    prob[0, 4:] = prob[1, :4] = 0.1
    energy = Energy(np.zeros((8, 3, 3)), prob, connectivity=6, kappa=0.5)
    k = energy.offsets.index((1, 0, 0))
    _, _, _, eta, s = energy.pair_terms(k, 0, 1)
    s = s.reshape(7, 3, 3)[:, 0, 0]                    # pairs (x, x + 1) for x = 0..6
    np.testing.assert_allclose(s, [3, 2, 1, 0, 1, 2, 3])
    assert eta.max() <= 1.0 and eta.min() > 0.0
    without = Energy(np.zeros((8, 3, 3)), prob, connectivity=6, use_shape=False)
    assert (energy.pair_cost(k, 0, 1) >= without.pair_cost(k, 0, 1)).all()
