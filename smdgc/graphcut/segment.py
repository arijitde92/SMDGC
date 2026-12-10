"""SMDGC segmentation of one volume (Algorithm 1 of the paper)."""
from itertools import combinations
from time import perf_counter

import numpy as np

from .. import config as C
from .energy import Energy
from .swap import swap_move


def foreground_roi(prob, margin=C.ROI_MARGIN, threshold=C.ROI_THRESHOLD):
    """Box around the voxels that may be foreground (1 - Pr(background) > threshold), plus a margin.

    Voxels outside the box stay background, which keeps the graph small. Returns None if no voxel qualifies.
    """
    candidate = (1.0 - prob[0]) > threshold
    if not candidate.any():
        return None
    roi = []
    for axis, size in enumerate(candidate.shape):
        hits = np.flatnonzero(candidate.any(axis=tuple(a for a in range(candidate.ndim) if a != axis)))
        roi.append(slice(max(int(hits[0]) - margin, 0), min(int(hits[-1]) + margin + 1, size)))
    return tuple(roi)


def smdgc_segment(image, prob, *, swap="deep", use_shape=True, tau=C.TAU, kappa=C.KAPPA,
                  connectivity=C.CONNECTIVITY, lambda_mode=C.LAMBDA_MODE, lambda_scale=C.LAMBDA_SCALE,
                  shape_weight=C.SHAPE_WEIGHT, max_cycles=C.MAX_CYCLES, roi_margin=C.ROI_MARGIN,
                  return_info=False):
    """Refine a UNet prediction with the shape induced multi-class deep graph cut.

    Args:
        image: (X, Y, Z) intensity image I.
        prob: (C, X, Y, Z) UNet class probabilities (softmax), channel 0 is the background.
        swap: "deep" for the deep-learned alpha-beta swap (Eq. 11), "standard" for the plain swap (Eq. 10).
        use_shape: include the shape term eta * S_DGC (Eq. 12-13). False gives the multi-class DGC (Eq. 5).

    Returns:
        (X, Y, Z) uint8 label map, and a dict with energies, cycles, graph sizes and run time if
        ``return_info`` is True.
    """
    if swap not in ("deep", "standard"):
        raise ValueError(f"swap must be 'deep' or 'standard', got {swap!r}")
    start = perf_counter()
    prob = np.asarray(prob, dtype=np.float32)
    image = np.asarray(image, dtype=np.float64)
    labels = prob.argmax(axis=0).astype(np.uint8)      # the UNet segmentation is the automatic seed
    info = {"cycles": 0, "moves": 0, "graph_nodes": 0, "graph_edges": 0, "changed_voxels": 0,
            "energy_initial": 0.0, "energy_final": 0.0, "roi_shape": (0, 0, 0)}

    roi = foreground_roi(prob, roi_margin)
    if roi is not None:
        energy = Energy(image[roi], prob[(slice(None),) + roi], connectivity=connectivity, use_shape=use_shape,
                        kappa=kappa, shape_weight=shape_weight, lambda_mode=lambda_mode,
                        lambda_scale=lambda_scale, sigma=float(image.std()))
        f = labels[roi].ravel().astype(np.int32)
        best, best_energy = f, energy.total(f)
        info.update(energy_initial=best_energy, roi_shape=energy.shape)
        pairs = list(combinations(range(energy.n_labels), 2))
        for _ in range(max_cycles):
            info["cycles"] += 1
            changed = 0
            for alpha, beta in pairs:
                f, stats = swap_move(energy, f, alpha, beta, deep=(swap == "deep"), tau=tau)
                changed += stats.n_changed
                info["moves"] += 1
                info["graph_nodes"] += stats.n_nodes
                info["graph_edges"] += stats.n_edges
            if changed == 0:
                break
            current = energy.total(f)
            if current >= best_energy - 1e-9 * max(abs(best_energy), 1.0):
                break                                   # no pair of labels lowers the energy any more
            best, best_energy = f, current
        info["energy_final"] = best_energy
        refined = best.reshape(energy.shape).astype(np.uint8)
        info["changed_voxels"] = int((refined != labels[roi]).sum())
        labels[roi] = refined

    info["seconds"] = perf_counter() - start
    return (labels, info) if return_info else labels
