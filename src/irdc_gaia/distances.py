"""Per-star distances and extinctions with quality cuts.

Two distance estimators:
  'gspphot' : GSP-Phot distance (BP/RP + parallax), with 16/84 bounds from gaiadr4.ap_xp
  'plx'     : 1 / (parallax - tentative_parallax_bias), only for parallax S/N >= min_plx_snr
Extinction tracers (all GSP-Phot): 'ag' (A_G), 'ebpminrp' (E(BP-RP)), 'aks' (A_Ks).
"""
from __future__ import annotations

import numpy as np
from astropy.table import Table

TRACERS = {
    "ag": ("ag", "ag_gspphot_lower", "ag_gspphot_upper", r"$A_G$ [mag]"),
    "ebpminrp": ("ebpminrp", "ebpminrp_gspphot_lower", "ebpminrp_gspphot_upper", r"$E(BP-RP)$ [mag]"),
    "aks": ("aks_gspphot", "aks_gspphot_lower", "aks_gspphot_upper", r"$A_{K_s}$ [mag]"),
}


def f(t: Table, col: str) -> np.ndarray:
    return np.asarray(t[col], float)


def add_distances(t: Table, ruwe_max: float = 1.4, min_plx_snr: float = 5.0,
                  apply_parallax_bias: bool = True) -> Table:
    """Add d_gsp, d_gsp_lo/hi, d_plx, d_plx_lo/hi [kpc] and boolean 'good' (astrometric quality)."""
    plx = f(t, "parallax")
    bias = np.nan_to_num(f(t, "tentative_parallax_bias")) if apply_parallax_bias else 0.0
    plx_c = plx - bias
    eplx = f(t, "parallax_error")
    snr = plx_c / eplx
    ruwe = f(t, "ruwe")
    unrel = np.asarray(t["unreliable_astrometry"]).astype(str)
    good = np.isfinite(ruwe) & (ruwe < ruwe_max) & ~np.isin(np.char.lower(unrel), ["true", "1", "t"])

    t["parallax_corr"] = plx_c
    t["plx_snr"] = snr
    t["good"] = good

    with np.errstate(divide="ignore", invalid="ignore"):
        ok = snr >= min_plx_snr
        t["d_plx"] = np.where(ok, 1.0 / plx_c, np.nan)
        t["d_plx_lo"] = np.where(ok, 1.0 / (plx_c + eplx), np.nan)
        t["d_plx_hi"] = np.where(ok, 1.0 / np.clip(plx_c - eplx, 1e-3, None), np.nan)

    t["d_gsp"] = f(t, "distance_gspphot") / 1e3
    t["d_gsp_lo"] = f(t, "distance_gspphot_lower") / 1e3
    t["d_gsp_hi"] = f(t, "distance_gspphot_upper") / 1e3
    return t


def get_sample(t: Table, region: str, dist: str = "gspphot", tracer: str = "ag",
               require_good: bool = True, gsp_min_plx_snr: float | None = None) -> dict:
    """Arrays (d, d_lo, d_hi, A, A_lo, A_hi, mask_val, idx) for one region with finite values.

    gsp_min_plx_snr: for dist='gspphot', also require parallax S/N >= this, so the GSP-Phot
    distance is not purely prior-driven (beyond ~3 kpc at G~19.5 the parallax S/N is ~1).
    """
    dcol = {"gspphot": "d_gsp", "plx": "d_plx"}[dist]
    acol, alo, ahi, _ = TRACERS[tracer]
    d, dlo, dhi = f(t, dcol), f(t, dcol + "_lo"), f(t, dcol + "_hi")
    A, Alo, Ahi = f(t, acol), f(t, alo), f(t, ahi)
    sel = (np.asarray(t["region"]) == region) & np.isfinite(d) & np.isfinite(A) & (d > 0)
    if require_good:
        sel &= np.asarray(t["good"], bool)
    if dist == "gspphot" and gsp_min_plx_snr is not None:
        sel &= f(t, "plx_snr") >= gsp_min_plx_snr
    # missing bounds -> 10% / 0.1 mag fallbacks
    dlo = np.where(np.isfinite(dlo), dlo, 0.9 * d)
    dhi = np.where(np.isfinite(dhi), dhi, 1.1 * d)
    Alo = np.where(np.isfinite(Alo), Alo, A - 0.1)
    Ahi = np.where(np.isfinite(Ahi), Ahi, A + 0.1)
    return dict(d=d[sel], d_lo=dlo[sel], d_hi=dhi[sel], A=A[sel], A_lo=Alo[sel], A_hi=Ahi[sel],
                mask_val=f(t, "mask_val")[sel] if "mask_val" in t.colnames else None,
                idx=np.where(sel)[0])


def running_median(x, y, bins, min_n: int = 5, n_boot: int = 0, rng=None):
    """Median of y in x-bins. Returns (centres, median, lo, hi, n); lo/hi = bootstrap 16/84 if n_boot."""
    rng = rng or np.random.default_rng(0)
    cen = 0.5 * (bins[1:] + bins[:-1])
    med = np.full(len(cen), np.nan)
    lo, hi = med.copy(), med.copy()
    n = np.zeros(len(cen), int)
    for i in range(len(cen)):
        m = (x >= bins[i]) & (x < bins[i + 1])
        n[i] = m.sum()
        if n[i] < min_n:
            continue
        med[i] = np.median(y[m])
        if n_boot:
            bs = np.median(rng.choice(y[m], size=(n_boot, n[i])), axis=1)
            lo[i], hi[i] = np.percentile(bs, [16, 84])
    return cen, med, lo, hi, n
