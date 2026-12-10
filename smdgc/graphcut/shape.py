"""Deep learned shape information (Sec. 2.3 of the paper).

The shape template of a label is the segmentation G obtained by thresholding its UNet probability map at
kappa. The shape term S_DGC (Eq. 13) is the unsigned distance function of G evaluated at the midpoint of
two neighbouring voxels, as in Freedman and Zhang (CVPR 2005).
"""
import numpy as np
from scipy.ndimage import distance_transform_edt


def signed_distance(mask):
    """Signed distance, in voxels, to the boundary surface of a binary mask.

    Negative inside the mask and positive outside. The surface lies half-way between an inside voxel and
    its outside neighbour, so those two voxels get -0.5 and +0.5 and their midpoint is at distance 0.
    Returns ``None`` when the mask is empty or full (there is no boundary).
    """
    mask = np.asarray(mask, dtype=bool)
    if not mask.any() or mask.all():
        return None
    inside = distance_transform_edt(mask)        # inside voxels: distance to the nearest outside voxel
    outside = distance_transform_edt(~mask)      # outside voxels: distance to the nearest inside voxel
    return np.where(mask, 0.5 - inside, outside - 0.5).astype(np.float32)


def shape_templates(prob, kappa):
    """Signed distance of the template G_l = {Pr(l) > kappa} of every label; ``prob`` is (C, X, Y, Z)."""
    return [signed_distance(p > kappa) for p in prob]


def midpoint_distance(sdf, ix, iy):
    """Unsigned distance to the template boundary at the midpoint (x + y) / 2 of voxel pairs.

    ``sdf`` is a flattened signed distance map, ``ix`` and ``iy`` are the flat indices of the two voxels.
    The midpoint value is the mean of the two signed distances (linear interpolation).
    """
    return np.abs(0.5 * (sdf[ix] + sdf[iy]))
