"""Extinction-jump fit.

Model for on-cloud stars:  A_i = A_off(d_i) + dA * H(d_i - d_c) + noise
  A_off(d)  : off-cloud foreground extinction curve (running median of off-cloud stars, interpolated)
  dA, d_c   : jump amplitude and cloud distance
  noise     : sqrt(sigma_A,i^2 + sigma_int^2)
Per-star distance uncertainty is marginalised with Monte Carlo samples from a split-normal
built from the 16/84 bounds. Grid posterior over (d_c, dA, sigma_int) with flat priors.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from .distances import running_median


def foreground_curve(off: dict, bins: np.ndarray, min_n: int = 5):
    """Interpolating function A_off(d) from off-cloud stars (flat extrapolation)."""
    cen, med, _, _, n = running_median(off["d"], off["A"], bins, min_n=min_n)
    ok = np.isfinite(med)
    if ok.sum() < 2:
        raise RuntimeError("Too few off-cloud stars to build a foreground curve")
    # enforce non-decreasing extinction with distance
    medm = np.maximum.accumulate(med[ok])
    xc = cen[ok]
    return lambda d: np.interp(d, xc, medm)


def _split_normal(rng, mu, lo, hi, n):
    s_lo = np.clip(mu - lo, 1e-3, None)
    s_hi = np.clip(hi - mu, 1e-3, None)
    z = rng.standard_normal((len(mu), n))
    return np.where(z < 0, mu[:, None] + z * s_lo[:, None], mu[:, None] + z * s_hi[:, None])


def fit_jump(on: dict, A_off, dc_grid=None, dA_grid=None, sint_grid=None, n_mc: int = 64, seed: int = 1):
    rng = np.random.default_rng(seed)
    dc_grid = np.arange(0.2, 12.01, 0.05) if dc_grid is None else dc_grid
    dA_grid = np.arange(0.0, 6.01, 0.05) if dA_grid is None else dA_grid
    sint_grid = np.array([0.1, 0.2, 0.35, 0.5, 0.75, 1.0]) if sint_grid is None else sint_grid

    dsamp = np.clip(_split_normal(rng, on["d"], on["d_lo"], on["d_hi"], n_mc), 0.01, None)  # (N, K)
    resid = on["A"][:, None] - A_off(dsamp)                                                 # (N, K)
    sigA = 0.5 * (on["A_hi"] - on["A_lo"])
    sigA = np.clip(np.where(np.isfinite(sigA), sigA, 0.2), 0.02, None)

    logL = np.empty((len(dc_grid), len(dA_grid), len(sint_grid)))
    for k, si in enumerate(sint_grid):
        s2 = sigA**2 + si**2                                       # (N,)
        norm = -0.5 * np.log(2 * np.pi * s2)
        for i, dc in enumerate(dc_grid):
            behind = (dsamp > dc).astype(float)                     # (N, K)
            # (N, K, J)
            model = behind[:, :, None] * dA_grid[None, None, :]
            chi = (resid[:, :, None] - model) ** 2 / s2[:, None, None]
            lpk = norm[:, None, None] - 0.5 * chi
            lp_star = logsumexp(lpk, axis=1) - np.log(n_mc)         # (N, J)
            logL[i, :, k] = lp_star.sum(axis=0)

    lpost = logL - logsumexp(logL)
    p = np.exp(lpost)
    p_dc = p.sum(axis=(1, 2))
    p_dA = p.sum(axis=(0, 2))
    i_best = np.unravel_index(np.argmax(logL), logL.shape)
    # no-jump model: dA = 0 (index 0), marginalised over sigma_int only
    logL_null = logsumexp(logL[0, 0, :]) - np.log(len(sint_grid))
    logL_jump = logsumexp(logL) - np.log(logL.size)
    return dict(dc_grid=dc_grid, dA_grid=dA_grid, sint_grid=sint_grid, logL=logL,
                p_dc=p_dc, p_dA=p_dA,
                best=dict(d_c=float(dc_grid[i_best[0]]), dA=float(dA_grid[i_best[1]]),
                          sigma_int=float(sint_grid[i_best[2]])),
                ln_bayes_jump_vs_null=float(logL_jump - logL_null),
                n_on=int(len(on["d"])))


def fit_jump_predicted(on: dict, A_off, dA_pred: np.ndarray, dc_grid=None, f_grid=None,
                       sigma_int: float = 0.35, f_out_grid=(0.02, 0.05, 0.1, 0.2, 0.3),
                       n_mc: int = 64, seed: int = 3):
    """Map-informed step model: A_i = A_off(d_i) + f * dA_pred,i * H(d_i - d_c).

    dA_pred,i is the extra extinction the cloud *should* imprint on star i if it lies behind it
    (from the Sigma/N(H2) map at the star's position). f is a calibration nuisance (log-flat).
    An outlier mixture (fraction f_out, uniform over the observed A range; f_out marginalised over
    f_out_grid) protects against stars seen through holes / beam dilution / bad GSP-Phot distances. With Gaia this mainly yields a *lower limit* on d_c:
    on-cloud stars with foreground-like A must lie in front of the cloud.
    """
    rng = np.random.default_rng(seed)
    dc_grid = np.arange(0.2, 12.01, 0.05) if dc_grid is None else dc_grid
    f_grid = np.geomspace(0.25, 2.0, 13) if f_grid is None else f_grid
    dsamp = np.clip(_split_normal(rng, on["d"], on["d_lo"], on["d_hi"], n_mc), 0.01, None)
    resid = on["A"][:, None] - A_off(dsamp)
    sigA = np.clip(np.nan_to_num(0.5 * (on["A_hi"] - on["A_lo"]), nan=0.2), 0.02, None)
    s2 = (sigA**2 + sigma_int**2)[:, None]
    span = max(np.ptp(on["A"]), 1.0)
    f_out_grid = np.asarray(f_out_grid, float)
    logL = np.empty((len(dc_grid), len(f_grid), len(f_out_grid)))
    for j, fc in enumerate(f_grid):
        for i, dc in enumerate(dc_grid):
            model = fc * dA_pred[:, None] * (dsamp > dc)
            lg = -0.5 * (resid - model) ** 2 / s2 - 0.5 * np.log(2 * np.pi * s2)   # (N, K)
            lg_star = logsumexp(lg, axis=1) - np.log(n_mc)                         # (N,)
            for k, fo in enumerate(f_out_grid):
                logL[i, j, k] = np.logaddexp(lg_star + np.log(1 - fo), np.log(fo / span)).sum()
    p = np.exp(logL - logsumexp(logL))
    return dict(dc_grid=dc_grid, f_grid=f_grid, f_out_grid=f_out_grid, logL=logL,
                p_dc=p.sum(axis=(1, 2)), p_f=p.sum(axis=(0, 2)), p_fout=p.sum(axis=(0, 1)),
                n_on=int(len(on["d"])), median_dA_pred=float(np.median(dA_pred)))


def summarise_posterior(grid, p):
    c = np.cumsum(p) / p.sum()
    q = np.interp([0.16, 0.5, 0.84], c, grid)
    return dict(p16=float(q[0]), p50=float(q[1]), p84=float(q[2]), mode=float(grid[np.argmax(p)]))


def delta_curve(on: dict, off: dict, bins, n_boot: int = 200, seed: int = 2):
    """On-minus-off running-median extinction with bootstrap band."""
    rng = np.random.default_rng(seed)
    cen, m_on, _, _, n_on = running_median(on["d"], on["A"], bins)
    _, m_off, _, _, n_off = running_median(off["d"], off["A"], bins)
    boots = np.full((n_boot, len(cen)), np.nan)
    for b in range(n_boot):
        io = rng.integers(0, len(on["d"]), len(on["d"]))
        jo = rng.integers(0, len(off["d"]), len(off["d"]))
        _, a, _, _, _ = running_median(on["d"][io], on["A"][io], bins)
        _, c, _, _, _ = running_median(off["d"][jo], off["A"][jo], bins)
        boots[b] = a - c
    with np.errstate(all="ignore"):
        lo, hi = np.nanpercentile(boots, [16, 84], axis=0)
    return cen, m_on - m_off, lo, hi, n_on, n_off
