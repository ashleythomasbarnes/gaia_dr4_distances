"""Diagnostic figures. Each function saves PNG + PDF into outdir and returns the path stem."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.visualization import simple_norm
from astropy.visualization.wcsaxes import SphericalCircle

from .distances import TRACERS, f, running_median

C_ON, C_OFF = "#d1495b", "#2e86ab"
plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "legend.fontsize": 8,
                     "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight"})


def _save(fig, outdir: Path, name: str):
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{name}.{ext}")
    plt.close(fig)
    return outdir / name


def _markers(ax, marks: list[dict], ymax_frac=0.97):
    """Vertical lines for reference distances. marks: [{d, label, color, ls, err?}]."""
    x0, x1 = ax.get_xlim()
    for m in marks:
        if not (x0 <= m["d"] <= x1):
            continue
        ax.axvline(m["d"], color=m.get("color", "k"), ls=m.get("ls", "--"), lw=1, alpha=0.8)
        if m.get("err") is not None:
            lo, hi = m["err"]
            ax.axvspan(m["d"] - lo, m["d"] + hi, color=m.get("color", "k"), alpha=0.08, lw=0)
        ax.text(m["d"], ax.get_ylim()[1], " " + m["label"], rotation=90, va="top", ha="right",
                fontsize=7, color=m.get("color", "k"))


def field_map(t, cloud, mask, outdir):
    w, data = mask["wcs"], mask["data"]
    fig = plt.figure(figsize=(7.5, 6.5))
    ax = fig.add_subplot(projection=w)
    finite = data[np.isfinite(data)]
    norm = simple_norm(finite, "asinh", percent=99.5)
    im = ax.imshow(data, origin="lower", cmap="Greys", norm=norm)
    ax.contour(data, levels=[mask["on"]], colors=[C_ON], linewidths=0.8)
    tr = ax.get_transform("icrs")
    reg = np.asarray(t["region"])
    good = np.asarray(t["good"], bool) & np.isfinite(f(t, "d_gsp"))
    for r, c, lab in (("off", C_OFF, "off-cloud"), ("on", C_ON, "on-cloud"), ("", "0.6", "unused")):
        s = (reg == r) & good
        ax.scatter(f(t, "ra")[s], f(t, "dec")[s], s=4 if r else 1.5, c=c, transform=tr,
                   label=f"{lab} (N={s.sum()})", alpha=0.8 if r else 0.4, lw=0)
    c0 = SkyCoord(l=cloud.glon * u.deg, b=cloud.glat * u.deg, frame="galactic").icrs
    for k, ls in ((1, "-"), (2, ":"), (4, "--")):
        ax.add_patch(SphericalCircle((c0.ra, c0.dec), k * cloud.reff_deg * u.deg, edgecolor="orange",
                                     facecolor="none", ls=ls, lw=1, transform=tr))
    xs, ys = w.world_to_pixel(SkyCoord(f(t, "ra"), f(t, "dec"), unit="deg"))
    ax.set_xlim(np.nanmin(xs), np.nanmax(xs)); ax.set_ylim(np.nanmin(ys), np.nanmax(ys))
    ax.set_xlabel("RA"); ax.set_ylabel("Dec")
    ax.set_title(f"Cloud {cloud.name} {cloud.id}: Gaia DR4 stars with GSP-Phot, RUWE<1.4\n"
                 f"on: {mask['label']} $\\geq$ {mask['on']:.3g}, off: $\\leq$ {mask['off']:.3g} {mask['unit']} "
                 "(red contour = on threshold); "
                 "orange: 1, 2, 4 $R_{\\rm eff}$", fontsize=8)
    ax.legend(loc="lower left", markerscale=3)
    fig.colorbar(im, ax=ax, label=f"{mask['label']} [{mask['unit']}]", shrink=0.8)
    return _save(fig, outdir, "01_field_map")


def data_quality(t, cloud, outdir, min_plx_snr=5.0):
    G = f(t, "phot_g_mean_mag"); snr = f(t, "plx_snr"); eplx = f(t, "parallax_error")
    reg = np.asarray(t["region"]); good = np.asarray(t["good"], bool)
    dg = f(t, "d_gsp"); dp = f(t, "d_plx")
    fig, axs = plt.subplots(2, 2, figsize=(9, 7))
    bins = np.arange(8, 21.6, 0.25)
    for r, c in (("off", C_OFF), ("on", C_ON)):
        s = reg == r
        axs[0, 0].hist(G[s], bins, histtype="step", color=c, label=f"{r} (all)")
        axs[0, 0].hist(G[s & np.isfinite(dg)], bins, histtype="stepfilled", alpha=0.3, color=c,
                       label=f"{r} w/ GSP-Phot")
    axs[0, 0].set_xlabel("G [mag]"); axs[0, 0].set_ylabel("N"); axs[0, 0].legend()

    axs[0, 1].hist(np.clip(snr[np.isfinite(snr)], -5, 50), np.linspace(-5, 50, 56), color="0.5")
    axs[0, 1].axvline(min_plx_snr, color="k", ls="--")
    axs[0, 1].set_yscale("log"); axs[0, 1].set_xlabel(r"$\varpi/\sigma_\varpi$ (bias-corrected; clipped)")

    axs[1, 0].scatter(G, eplx, s=1, c="0.4", alpha=0.4, lw=0)
    for d, ls in ((1.5, ":"), (3.0, "--"), (cloud.D, "-")):
        axs[1, 0].axhline(1 / d / min_plx_snr, color="k", ls=ls, lw=0.8)
        axs[1, 0].text(8.2, 1 / d / min_plx_snr, f"S/N={min_plx_snr:g} at {d:g} kpc", fontsize=7, va="bottom")
    axs[1, 0].set_yscale("log"); axs[1, 0].set_xlabel("G [mag]"); axs[1, 0].set_ylabel(r"$\sigma_\varpi$ [mas]")

    ax = axs[1, 1]
    rows = []
    for r in ("on", "off"):
        s = (reg == r) & good
        rows.append([r, s.sum(), (s & np.isfinite(dg)).sum(), (s & (dg > 1.5)).sum(), (s & (dg > 3)).sum(),
                     (s & (dp > 1.5)).sum(), (s & (dp > 3)).sum()])
    ax.axis("off")
    cols = ["region", "N good", "GSP-Phot", "GSP\n>1.5kpc", "GSP\n>3kpc", "plx\n>1.5kpc", "plx\n>3kpc"]
    tab = ax.table(cellText=[[str(x) for x in row] for row in rows], colLabels=cols, loc="center")
    tab.auto_set_font_size(False); tab.set_fontsize(8); tab.scale(1, 2.4)
    ax.text(0.5, 0.15, f"plx = 1/(parallax - bias), S/N > {min_plx_snr:g}", transform=ax.transAxes,
            ha="center", fontsize=8)
    ax.set_title("Feasibility: usable stars (RUWE<1.4)", fontsize=9)
    fig.suptitle(f"Cloud {cloud.name}: Gaia DR4 data quality ({len(t)} sources in cone)")
    fig.tight_layout()
    return _save(fig, outdir, "02_data_quality")


def extinction_vs_distance(samples: dict, marks, cloud, outdir, name="03_extinction_vs_distance",
                           extra=None, dmax=8.0):
    """samples: {(dist, tracer): {'on': dict, 'off': dict}} -> grid of panels."""
    keys = list(samples)
    fig, axs = plt.subplots(len(keys), 1, figsize=(8, 3.2 * len(keys)), sharex=True, squeeze=False)
    bins = np.arange(0, dmax + 0.01, 0.25)
    for ax, key in zip(axs[:, 0], keys):
        dist, tracer = key
        for r, c in (("off", C_OFF), ("on", C_ON)):
            s = samples[key][r]
            ax.scatter(s["d"], s["A"], s=4 if r == "on" else 2, c=c, alpha=0.6 if r == "on" else 0.25, lw=0)
            cen, med, lo, hi, n = running_median(s["d"], s["A"], bins, n_boot=100)
            ax.plot(cen, med, color=c, lw=2, label=f"{r} median (N={len(s['d'])})")
            ax.fill_between(cen, lo, hi, color=c, alpha=0.25, lw=0)
        if extra and key in extra:
            extra[key](ax)
        ax.set_ylabel(TRACERS[tracer][3])
        ax.set_title(f"distance: {dist}, tracer: {tracer}", fontsize=9, loc="left")
        ax.set_xlim(0, dmax)
        ax.set_ylim(*np.nanpercentile(np.concatenate([samples[key]["on"]["A"], samples[key]["off"]["A"]]), [0.5, 99.5]))
        _markers(ax, marks)
        ax.legend(loc="lower right")
    axs[-1, 0].set_xlabel("distance [kpc]")
    fig.suptitle(f"Cloud {cloud.name} {cloud.id}: extinction vs distance", y=1.0)
    fig.tight_layout()
    return _save(fig, outdir, name)


def delta_extinction(curves: dict, marks, cloud, outdir, dmax=8.0):
    """curves: {label: (cen, delta, lo, hi, n_on, n_off)}"""
    fig, ax = plt.subplots(figsize=(8, 4))
    cols = ["#d1495b", "#edae49", "#66a182", "#8d6a9f"]
    for (lab, (cen, dl, lo, hi, n_on, n_off)), c in zip(curves.items(), cols):
        ax.plot(cen, dl, color=c, lw=2, label=lab, drawstyle="steps-mid")
        ax.fill_between(cen, lo, hi, color=c, alpha=0.2, step="mid", lw=0)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlim(0, dmax)
    ax.set_xlabel("distance [kpc]"); ax.set_ylabel(r"$\Delta A$ (on $-$ off) [mag]")
    ax.set_title(f"Cloud {cloud.name}: on-minus-off running median (bootstrap 16-84%)", fontsize=9)
    _markers(ax, marks)
    ax.legend(loc="upper left")
    return _save(fig, outdir, "04_delta_extinction")


def jump_posterior(fits_: dict, marks, cloud, outdir, dmax=12.0):
    """fits_: {label: fit_jump result}"""
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw=dict(width_ratios=[2, 1]))
    cols = ["#d1495b", "#edae49", "#66a182", "#8d6a9f"]
    for (lab, r), c in zip(fits_.items(), cols):
        dc = r["dc_grid"]; p = r["p_dc"] / np.trapezoid(r["p_dc"], dc)
        axs[0].plot(dc, p, color=c, lw=2,
                    label=f"{lab}: N_on={r['n_on']}, lnB(jump/none)={r['ln_bayes_jump_vs_null']:.1f}")
        dA = r["dA_grid"]; pa = r["p_dA"] / np.trapezoid(r["p_dA"], dA)
        axs[1].plot(dA, pa, color=c, lw=2)
    axs[0].set_xlim(0, dmax); axs[0].set_xlabel(r"$d_c$ [kpc]"); axs[0].set_ylabel("posterior density")
    _markers(axs[0], marks)
    axs[0].legend(loc="upper left", fontsize=7)
    axs[1].set_xlabel(r"$\Delta A$ [mag]"); axs[1].set_ylabel("posterior density")
    fig.suptitle(f"Cloud {cloud.name}: step-model posterior (flat priors; flat tail = no constraint)")
    fig.tight_layout()
    return _save(fig, outdir, "05_jump_posterior")


def jump_posterior_predicted(fits_: dict, marks, cloud, outdir, dmax=12.0):
    """Posterior of the map-informed fit; the CDF shows P(d_c < d) directly (lower limits)."""
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw=dict(width_ratios=[2, 2, 1]))
    cols = ["#d1495b", "#edae49", "#66a182", "#8d6a9f"]
    for (lab, r), c in zip(fits_.items(), cols):
        dc = r["dc_grid"]; p = r["p_dc"] / r["p_dc"].sum()
        axs[0].plot(dc, p / np.gradient(dc), color=c, lw=2,
                    label=f"{lab}: N={r['n_on']}, med pred. $\\Delta A$={r['median_dA_pred']:.1f}")
        axs[1].plot(dc, np.cumsum(p), color=c, lw=2)
        axs[2].plot(r["f_grid"], r["p_f"] / r["p_f"].sum(), color=c, lw=2, marker="o", ms=3)
    for ax in axs[:2]:
        ax.set_xlim(0, dmax); ax.set_xlabel(r"$d_c$ [kpc]")
    axs[1].set_ylim(0, 1.02)
    axs[0].set_ylabel("posterior density"); axs[1].set_ylabel(r"$P(<d_c)$")
    for ax in axs[:2]:
        _markers(ax, marks)
    axs[0].legend(loc="upper left", fontsize=7)
    axs[2].set_xscale("log"); axs[2].set_xlabel("calibration factor f")
    axs[2].set_xticks([0.25, 0.5, 1, 2], ["0.25", "0.5", "1", "2"]); axs[2].minorticks_off(); axs[2].set_ylabel("P(f)")
    fig.suptitle(f"Cloud {cloud.name}: map-informed step fit "
                 r"($A = A_{\rm off}(d) + f\,\Delta A_{\rm pred}\,H(d-d_c)$ + outlier mixture, $f_{\rm out}$ marginalised)")
    fig.tight_layout()
    return _save(fig, outdir, "05b_jump_posterior_predicted")


def cmd(t, cloud, outdir):
    reg = np.asarray(t["region"]); good = np.asarray(t["good"], bool)
    fig, axs = plt.subplots(1, 2, figsize=(9, 5), sharey=True)
    for ax, r, c in ((axs[0], "off", C_OFF), (axs[1], "on", C_ON)):
        s = (reg == r) & good
        ax.scatter(f(t, "bp_rp")[~s & good], f(t, "phot_g_mean_mag")[~s & good], s=1, c="0.85", lw=0)
        sc = ax.scatter(f(t, "bp_rp")[s], f(t, "phot_g_mean_mag")[s], s=4, c=f(t, "d_gsp")[s],
                        cmap="viridis", vmin=0, vmax=5, lw=0)
        ax.set_title(f"{r}-cloud (N={s.sum()}), colour = GSP-Phot d [kpc]", fontsize=9)
        ax.set_xlabel("BP $-$ RP")
        # reddening vector A_G = 2 mag, E(BP-RP) ~ A_G / 1.89
        ax.annotate("", xy=(0.8 + 2 / 1.89, 13 + 2), xytext=(0.8, 13), arrowprops=dict(arrowstyle="->"))
        ax.text(0.8, 12.8, r"$A_G=2$", fontsize=7)
    axs[0].invert_yaxis(); axs[0].set_ylabel("G")
    for ax in axs:
        ax.set_xlim(0, 5)
    fig.colorbar(sc, ax=axs, shrink=0.8)
    fig.suptitle(f"Cloud {cloud.name}: colour-magnitude diagrams")
    return _save(fig, outdir, "06_cmd")


def dr2_vs_dr4(t, old, cloud, outdir):
    from astropy.coordinates import SkyCoord
    c4 = SkyCoord(f(t, "ra"), f(t, "dec"), unit="deg")
    c2 = SkyCoord(np.asarray(old["ra"], float), np.asarray(old["dec"], float), unit="deg")
    idx, sep, _ = c2.match_to_catalog_sky(c4)
    ok = sep.arcsec < 0.5
    snr2 = np.asarray(old["parallax"], float) / np.asarray(old["parallax_error"], float)
    snr4 = f(t, "parallax") / f(t, "parallax_error")
    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    axs[0].scatter(snr2[ok], snr4[idx[ok]], s=6, c=np.asarray(old["phot_g_mean_mag"], float)[ok], cmap="plasma")
    lim = [min(-2, np.nanmin(snr2[ok])), max(10, np.nanmax(snr4[idx[ok]]))]
    axs[0].plot(lim, lim, "k:"); axs[0].plot(lim, np.array(lim) * np.sqrt(66 / 22), "k--", lw=0.7)
    axs[0].text(0.03, 0.95, r"dashed: $\sigma_\varpi \propto T^{-1/2}$ (66 vs 22 months)",
                transform=axs[0].transAxes, fontsize=7, va="top")
    axs[0].set_xlabel(r"DR2 $\varpi/\sigma_\varpi$"); axs[0].set_ylabel(r"DR4 $\varpi/\sigma_\varpi$")
    axs[0].set_title(f"{ok.sum()}/{len(old)} old DR2 stars matched", fontsize=9)
    e2 = np.asarray(old["parallax_error"], float)[ok]; e4 = f(t, "parallax_error")[idx[ok]]
    G = np.asarray(old["phot_g_mean_mag"], float)[ok]
    axs[1].scatter(G, e2 / e4, s=6, c="k")
    axs[1].set_xlabel("G (DR2)"); axs[1].set_ylabel(r"$\sigma_\varpi$(DR2) / $\sigma_\varpi$(DR4)")
    axs[1].axhline(1, color="k", lw=0.7); axs[1].axhline(np.sqrt(3), color="k", ls="--", lw=0.7)
    fig.suptitle(f"Cloud {cloud.name}: DR2 (2020 extraction) vs DR4 parallaxes")
    fig.tight_layout()
    return _save(fig, outdir, "07_dr2_vs_dr4")


def nir_vs_distance(t, marks, cloud, outdir, dmax=8.0):
    """UKIDSS colours of Gaia-matched stars vs GSP-Phot distance."""
    reg = np.asarray(t["region"]); good = np.asarray(t["good"], bool)
    d = f(t, "d_gsp")
    fig, axs = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True)
    bins = np.arange(0, dmax + 0.01, 0.25)
    for ax, (a, b) in zip(axs, (("H", "K"), ("J", "K"))):
        col = f(t, a) - f(t, b)
        for r, c in (("off", C_OFF), ("on", C_ON)):
            s = (reg == r) & good & np.isfinite(col) & np.isfinite(d)
            ax.scatter(d[s], col[s], s=3, c=c, alpha=0.4, lw=0)
            cen, med, lo, hi, n = running_median(d[s], col[s], bins, n_boot=100)
            ax.plot(cen, med, color=c, lw=2, label=f"{r} (N={s.sum()})")
            ax.fill_between(cen, lo, hi, color=c, alpha=0.25, lw=0)
        ax.set_ylabel(f"{a} $-$ {b} (UKIDSS)")
        ax.set_ylim(*np.nanpercentile(col[np.isfinite(col) & (reg != "")], [0.5, 99.5]))
        _markers(ax, marks); ax.legend(loc="lower right")
    axs[-1].set_xlim(0, dmax); axs[-1].set_xlabel("GSP-Phot distance [kpc]")
    fig.suptitle(f"Cloud {cloud.name}: near-IR colour excess vs distance (UKIDSS GPS x Gaia DR4)")
    fig.tight_layout()
    return _save(fig, outdir, "08_nir_vs_distance")


def star_count_ratio(on_d, off_d, marks, cloud, outdir, dmax=8.0):
    """Normalised distance distributions and on/off ratio; a deficit behind the cloud marks d_c."""
    bins = np.arange(0, dmax + 0.01, 0.25)
    h_on, _ = np.histogram(on_d, bins); h_off, _ = np.histogram(off_d, bins)
    cen = 0.5 * (bins[1:] + bins[:-1])
    # normalise to the foreground (d < 1 kpc) counts
    near = cen < 1.0
    k = h_on[near].sum() / max(h_off[near].sum(), 1)
    with np.errstate(all="ignore"):
        ratio = h_on / (k * h_off)
        err = ratio * np.sqrt(1 / np.maximum(h_on, 1) + 1 / np.maximum(h_off, 1))
    fig, axs = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axs[0].step(cen, h_off * k, where="mid", color=C_OFF, label="off (scaled to on at d<1 kpc)")
    axs[0].step(cen, h_on, where="mid", color=C_ON, label="on")
    axs[0].set_ylabel("N stars / 0.25 kpc"); axs[0].legend()
    axs[1].errorbar(cen, ratio, err, fmt="o", ms=3, color="k")
    axs[1].axhline(1, color="k", lw=0.7)
    axs[1].set_ylim(0, 2); axs[1].set_ylabel("on / off (normalised)")
    axs[1].set_xlim(0, dmax); axs[1].set_xlabel("GSP-Phot distance [kpc]")
    for ax in axs:
        _markers(ax, marks)
    fig.suptitle(f"Cloud {cloud.name}: star-count deficit behind the cloud")
    fig.tight_layout()
    return _save(fig, outdir, "09_star_count_ratio")
