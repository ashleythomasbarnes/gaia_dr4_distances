"""Near/far kinematic distances for a flat rotation curve (inner Galaxy, |l| < 90)."""
from __future__ import annotations

import numpy as np


def kinematic_distances(glon_deg: float, v_lsr: float, R0: float = 8.15, Theta0: float = 236.0):
    """Return (d_near, d_far, d_tangent) in kpc for a flat rotation curve.

    v_lsr = Theta0 * (R0/R - 1) * sin(l). Returns NaN for near/far if v exceeds the
    tangent velocity. No peculiar-motion / solar-motion corrections: good to ~10-20%,
    enough to mark near vs far on plots.
    """
    l = np.radians(glon_deg)
    sl, cl = np.sin(l), np.cos(l)
    R = R0 * Theta0 * sl / (v_lsr + Theta0 * sl)
    d_tan = R0 * cl
    disc = R**2 - (R0 * sl) ** 2
    if disc < 0:
        return np.nan, np.nan, d_tan
    root = np.sqrt(disc)
    return d_tan - root, d_tan + root, d_tan
