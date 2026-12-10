"""Energy function of the Shape induced Multi-class Deep Graph Cut (Eq. 14 of the paper).

    zeta(f) = sum_{x, y in Ne(x), f_x != f_y} [ B_DGC(f_x, f_y) + eta * S_DGC ]  +  sum_x lambda_DGC(x) * R_DGC(f_x)

Every term is computed from the UNet class probabilities Pr(l)(x):

    R_DGC(x, l)     = -ln Pr(l)(x)                                                     (Eq. 9)
    lambda_DGC(x)   = P * psi(x), psi = gap between the two most probable labels       (DGC, EMBC 2022)
    B_DGC(x, y)     = K * exp(-(I_x - I_y)^2 / (2 sigma^2)) * 1 / d(x, y) * 1 / delta  (Eq. 6)
    delta(x, y)     = |Pr(l)(x) - Pr(l)(y)| + |Pr(m)(x) - Pr(m)(y)|                    (Eq. 8)
    K(x, y)         = 1 - delta(x, y) / 2                                              (Eq. 7)
    eta(x, y)       = exp(-(dPr(l)^2 + dPr(m)^2) / 2)                                  (Eq. 12)
    S_DGC(x, y)     = distance of (x + y) / 2 to the template boundaries of l and m    (Eq. 13)

for a pair of neighbours x, y that take the two different labels l and m. K, delta, eta and S are written
symmetrically in l and m, so the cost of a cut is defined for every pair of labels. With two labels and
Pr(m) = 1 - Pr(l) they are exactly the expressions of the binary Deep Graph Cut and of the adaptive shape
prior of Wang et al.
"""
from itertools import product

import numpy as np

from .. import config as C
from .shape import midpoint_distance, shape_templates


def neighbourhood_offsets(connectivity):
    """Half of the 6-, 18- or 26-neighbourhood, so that every unordered voxel pair appears once."""
    if connectivity not in (6, 18, 26):
        raise ValueError(f"connectivity must be 6, 18 or 26, got {connectivity}")
    max_steps = {6: 1, 18: 2, 26: 3}[connectivity]
    return [o for o in product((-1, 0, 1), repeat=3) if o > (0, 0, 0) and sum(map(abs, o)) <= max_steps]


def _pair_slices(offset):
    """Slices that select the voxels x and their neighbours y = x + offset inside the volume."""
    src, dst = [], []
    for o in offset:
        if o > 0:
            src.append(slice(0, -o))
            dst.append(slice(o, None))
        elif o < 0:
            src.append(slice(-o, None))
            dst.append(slice(0, o))
        else:
            src.append(slice(None))
            dst.append(slice(None))
    return tuple(src), tuple(dst)


class Energy:
    """SMDGC energy of one volume.

    Args:
        image: (X, Y, Z) intensities I.
        prob: (C, X, Y, Z) UNet class probabilities, channel 0 is the background.
        use_shape: add the shape term eta * S_DGC (False gives the multi-class DGC energy, Eq. 5).
        sigma: standard deviation of the image intensities; computed from ``image`` when None.
    """

    def __init__(self, image, prob, *, connectivity=C.CONNECTIVITY, use_shape=True, kappa=C.KAPPA,
                 shape_weight=C.SHAPE_WEIGHT, lambda_mode=C.LAMBDA_MODE, lambda_scale=C.LAMBDA_SCALE,
                 delta_eps=C.DELTA_EPS, prob_eps=C.PROB_EPS, sigma=None):
        prob = np.asarray(prob, dtype=np.float32)
        image = np.asarray(image, dtype=np.float64)
        if prob.ndim != 4 or prob.shape[1:] != image.shape:
            raise ValueError(f"prob {prob.shape} must be (C,) + image shape {image.shape}")
        self.n_labels = prob.shape[0]
        self.shape = image.shape
        self.n_voxels = image.size
        self.delta_eps = float(delta_eps)
        self.use_shape = bool(use_shape)
        self.shape_weight = float(shape_weight)
        self.prob = prob.reshape(self.n_labels, -1)

        # Data term weighted by lambda: unary[l, x] = lambda(x) * R(x, l).
        self.lam = self._lambda(self.prob, lambda_mode, lambda_scale)
        self.unary = self.lam * -np.log(np.clip(self.prob, prob_eps, 1.0))

        # Label-independent part of the smoothness term: exp(-(I_x - I_y)^2 / (2 sigma^2)) / d(x, y).
        if sigma is None:
            sigma = float(image.std())
        self.sigma = sigma if sigma > 0 else 1.0
        index = np.arange(self.n_voxels, dtype=np.int32).reshape(self.shape)
        self.offsets = neighbourhood_offsets(connectivity)
        self.edges = []          # one (ix, iy, g) per offset: flat indices of x and y, and the factor above
        for offset in self.offsets:
            src, dst = _pair_slices(offset)
            diff = image[src] - image[dst]
            g = np.exp(-(diff * diff) / (2.0 * self.sigma ** 2)) / np.linalg.norm(offset)
            self.edges.append((index[src].ravel(), index[dst].ravel(), g.ravel().astype(np.float32)))

        # Shape templates: signed distance to the boundary of G_l = {Pr(l) > kappa}, None if G_l has none.
        self.sdf = [None] * self.n_labels
        if self.use_shape:
            self.sdf = [None if s is None else s.ravel() for s in shape_templates(prob, kappa)]

    @staticmethod
    def _lambda(prob, mode, scale):
        if mode == "none":
            return np.float32(1.0)
        top2 = np.partition(prob, prob.shape[0] - 2, axis=0)[-2:]
        psi = top2[1] - top2[0]
        if mode == "voxel":
            return (scale * psi).astype(np.float32)
        if mode == "mean":
            return np.float32(scale * psi.mean())
        raise ValueError(f"lambda_mode must be 'voxel', 'mean' or 'none', got {mode!r}")

    # ------------------------------------------------------------------ pairwise terms
    def pair_terms(self, k, l, m, sel=None):
        """K, delta, g, eta, S for the voxel pairs of offset ``k`` cut between the labels ``l`` and ``m``.

        ``sel`` restricts the computation to a subset of the pairs. ``eta`` and ``S`` are None when the
        shape term is switched off or neither label has a template boundary.
        """
        ix, iy, g = self.edges[k]
        if sel is not None:
            ix, iy, g = ix[sel], iy[sel], g[sel]
        pl, pm = self.prob[l], self.prob[m]
        dl = np.abs(pl[ix] - pl[iy])
        dm = np.abs(pm[ix] - pm[iy])
        delta = dl + dm
        k_xy = 1.0 - 0.5 * delta
        eta = s = None
        templates = [self.sdf[lab] for lab in (l, m) if self.sdf[lab] is not None]
        if templates:
            eta = np.exp(-0.5 * (dl * dl + dm * dm))
            s = sum(midpoint_distance(t, ix, iy) for t in templates) / len(templates)
        return k_xy, np.maximum(delta, self.delta_eps), g, eta, s

    def pair_cost(self, k, l, m, sel=None):
        """V_xy(l, m) = B_DGC + eta * S_DGC: cost of giving the labels l != m to the two voxels of a pair."""
        k_xy, delta, g, eta, s = self.pair_terms(k, l, m, sel)
        cost = k_xy * g / delta
        if eta is not None:
            cost = cost + self.shape_weight * eta * s
        return cost

    # ------------------------------------------------------------------ total energy
    def total(self, labels, return_parts=False):
        """Energy of a labelling. ``labels`` holds one integer label per voxel (any shape)."""
        f = np.asarray(labels).ravel()
        data = float(self.unary[f, np.arange(self.n_voxels)].sum(dtype=np.float64))
        pairwise = 0.0
        for k, (ix, iy, _) in enumerate(self.edges):
            fx, fy = f[ix], f[iy]
            cut = np.flatnonzero(fx != fy)
            if cut.size == 0:
                continue
            code = np.minimum(fx[cut], fy[cut]) * self.n_labels + np.maximum(fx[cut], fy[cut])
            for c in np.unique(code):
                l, m = divmod(int(c), self.n_labels)
                pairwise += float(self.pair_cost(k, l, m, cut[code == c]).sum(dtype=np.float64))
        if return_parts:
            return data + pairwise, data, pairwise
        return data + pairwise
