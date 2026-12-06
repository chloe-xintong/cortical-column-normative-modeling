"""Wagstyl surface_tools equivolumetric depth and independent frustum check.

beta copied verbatim from
https://github.com/kwagstyl/surface_tools/blob/master/surface_tools/equivolumetric_surfaces/generate_equivolumetric_surfaces.py
surface_tools is MIT licensed (https://github.com/kwagstyl/surface_tools/blob/master/LICENSE).
"""
import numpy as np


def beta(alpha, aw, ap):
    """Compute euclidean distance fraction, beta, that will yield the desired volume fraction, alpha."""
    if alpha == 0:
        return np.zeros_like(aw)
    elif alpha == 1:
        return np.ones_like(aw)
    else:
        return 1 - (1 / (ap - aw) * (-aw + np.sqrt((1-alpha)*ap**2 + alpha*aw**2)))


def beta_equal_area_safe(alpha, aw, ap):
    """Call the source function; handle its removable equal-area singularity."""
    aw = np.asarray(aw, float)
    ap = np.asarray(ap, float)
    assert aw.shape == ap.shape and (aw > 0).all() and (ap > 0).all()
    equal = aw == ap
    out = np.empty_like(aw)
    out[equal] = alpha
    if (~equal).any():
        out[~equal] = beta(alpha, aw[~equal], ap[~equal])
    return out


def frustum_volume_fraction(depth, white_area, pial_area):
    """Independent truncated-cone calculation with radius linear in depth."""
    rp = np.sqrt(pial_area)
    rw = np.sqrt(white_area)
    dr = rw-rp
    def integral(x):
        return rp**2*x + rp*dr*x**2 + dr**2*x**3/3
    return integral(depth)/integral(1.)


def linear_area_volume_fraction(depth, white_area, pial_area):
    """Volume fraction for the area law assumed by surface_tools beta."""
    delta = white_area-pial_area
    return (pial_area*depth + .5*delta*depth**2)/(.5*(pial_area+white_area))
