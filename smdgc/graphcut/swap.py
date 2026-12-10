"""alpha-beta swap moves (Sec. 2.2 of the paper), each solved exactly as one s-t minimum cut.

Standard swap (Eq. 10): every voxel currently labelled alpha or beta gets a binary variable t
(0 -> alpha, 1 -> beta) and the cut chooses all of them.

Deep-learned swap (Eq. 11): the UNet decides the voxels it is confident about. A voxel labelled alpha or
beta takes alpha if Pr(alpha) - Pr(beta) > tau and beta if Pr(beta) - Pr(alpha) > tau. These voxels are
not graph nodes any more; only the voxels in between are cut. The graphs are smaller, hence the shorter
run time reported in Table 2.
"""
from dataclasses import dataclass

import maxflow
import numpy as np

from .. import config as C


@dataclass
class MoveStats:
    alpha: int
    beta: int
    n_active: int = 0        # voxels labelled alpha or beta before the move
    n_clamped: int = 0       # voxels relabelled by the UNet confidence rule
    n_nodes: int = 0         # binary variables in the min-cut graph
    n_edges: int = 0         # n-links in the min-cut graph
    n_changed: int = 0       # voxels whose label differs after the move
    delta_energy: float = 0.0   # energy change produced by the cut (never positive)


def swap_move(energy, labels, alpha, beta, *, deep=True, tau=C.TAU):
    """One alpha-beta swap move.

    Args:
        energy: :class:`smdgc.graphcut.energy.Energy` of the volume.
        labels: current labelling, one integer per voxel (any shape).
        deep: True for the deep-learned swap (Eq. 11), False for the standard swap (Eq. 10).

    Returns:
        (new flat labelling, MoveStats)
    """
    before = np.asarray(labels).ravel()
    f = before.astype(np.int32, copy=True)
    stats = MoveStats(alpha, beta)
    active = (f == alpha) | (f == beta)
    stats.n_active = int(active.sum())
    if stats.n_active == 0:
        return f, stats

    free = active
    if deep:
        confidence = energy.prob[alpha] - energy.prob[beta]
        to_alpha = active & (confidence > tau)
        to_beta = active & (confidence < -tau)
        f[to_alpha] = alpha
        f[to_beta] = beta
        free = active & ~(to_alpha | to_beta)
        stats.n_clamped = int((f != before).sum())

    free_idx = np.flatnonzero(free)
    n_free = stats.n_nodes = int(free_idx.size)
    if n_free:
        node = np.full(energy.n_voxels, -1, dtype=np.int64)
        node[free_idx] = np.arange(n_free)
        cost_alpha = energy.unary[alpha, free_idx].astype(np.float64)   # cost of t = 0 (alpha)
        cost_beta = energy.unary[beta, free_idx].astype(np.float64)     # cost of t = 1 (beta)
        ei, ej, ew = [], [], []
        for k, (ix, iy, _) in enumerate(energy.edges):
            nx, ny = node[ix], node[iy]
            x_free, y_free = nx >= 0, ny >= 0
            # Both voxels are variables: an n-link that is paid when they take different labels.
            both = np.flatnonzero(x_free & y_free)
            if both.size:
                ei.append(nx[both])
                ej.append(ny[both])
                ew.append(energy.pair_cost(k, alpha, beta, both).astype(np.float64))
            # One voxel is a variable, its neighbour keeps a fixed label: the cost goes to the t-links.
            for var_nodes, var_free, other_idx, other_free in ((nx, x_free, iy, y_free), (ny, y_free, ix, x_free)):
                sel = np.flatnonzero(var_free & ~other_free)
                if sel.size == 0:
                    continue
                fixed = f[other_idx[sel]]
                for gamma in np.unique(fixed):
                    sub = sel[fixed == gamma]
                    if gamma != alpha:
                        cost_alpha += np.bincount(var_nodes[sub], energy.pair_cost(k, alpha, int(gamma), sub),
                                                  minlength=n_free)
                    if gamma != beta:
                        cost_beta += np.bincount(var_nodes[sub], energy.pair_cost(k, beta, int(gamma), sub),
                                                 minlength=n_free)

        stats.n_edges = int(sum(len(e) for e in ei))
        graph = maxflow.Graph[float](n_free, max(stats.n_edges, 1))
        nodes = graph.add_nodes(n_free)
        if stats.n_edges:
            ei, ej, ew = np.concatenate(ei), np.concatenate(ej), np.concatenate(ew)
            graph.add_edges(ei, ej, ew, ew)
        # A node in the sink segment takes beta and pays the source capacity; in the source segment, alpha.
        graph.add_grid_tedges(nodes, cost_beta, cost_alpha)
        graph.maxflow()
        is_beta = graph.get_grid_segments(nodes)

        def move_energy(t):
            e = cost_alpha[~t].sum() + cost_beta[t].sum()
            if stats.n_edges:
                e += ew[t[ei] != t[ej]].sum()
            return float(e)

        stats.delta_energy = move_energy(is_beta) - move_energy(f[free_idx] == beta)
        f[free_idx] = np.where(is_beta, beta, alpha)

    stats.n_changed = int((f != before).sum())
    return f, stats
