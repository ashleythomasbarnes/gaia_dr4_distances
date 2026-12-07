#!/usr/bin/env python
"""Run the Gaia DR4 extinction-jump pipeline for one ALMA-IRDC cloud.

    python scripts/run_cloud.py --cloud F
    python scripts/run_cloud.py --cloud F --ukidss --mask higal --refresh
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore", module="astropy")

from astropy.table import Table  # noqa: E402

from irdc_gaia import plots  # noqa: E402
from irdc_gaia.config import get_cloud, load_config  # noqa: E402
from irdc_gaia.distances import add_distances, get_sample  # noqa: E402
from irdc_gaia.jumpfit import (  # noqa: E402
    delta_curve, fit_jump, fit_jump_predicted, foreground_curve, summarise_posterior)
from irdc_gaia.kinematic import kinematic_distances  # noqa: E402
from irdc_gaia.masks import build_mask, classify, predicted_av  # noqa: E402
from irdc_gaia.query import query_gaia_dr4, query_ukidss_gps, xmatch_ukidss  # noqa: E402

# (distance estimator, extinction tracer, on-region) combinations to fit
FITS = [("gspphot", "ag", "on"), ("gspphot", "aks", "on"), ("gspphot", "ag", "env"), ("plx", "ag", "on")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cloud", default="F")
    ap.add_argument("--radius", type=float, default=None, help="cone radius [deg]")
    ap.add_argument("--mask", choices=["msd", "higal"], default=None, help="override config mask.source")
    ap.add_argument("--ukidss", action="store_true", help="cross-match UKIDSS GPS and plot near-IR colours")
    ap.add_argument("--refresh", action="store_true", help="re-run catalogue queries")
    ap.add_argument("--no-fit", action="store_true", help="skip the (slow-ish) grid fit")
    args = ap.parse_args()

    cfg = load_config()
    D, M = cfg["defaults"], cfg["mask"]
    if args.mask:
        M["source"] = args.mask
    cloud = get_cloud(cfg, args.cloud)
    radius = args.radius or D["radius_deg"]
    outdir = cfg["paths"]["figures"] / f"cloud{cloud.name}"
    print(f"Cloud {cloud.name} {cloud.id}: l={cloud.glon} b={cloud.glat} v={cloud.v} D={cloud.D} kpc "
          f"R_eff={cloud.Reff} pc ({cloud.reff_deg * 60:.2f} arcmin)")

    # ---- reference distances ---------------------------------------------------------------
    g = cfg["galaxy"]
    d_near, d_far, d_tan = kinematic_distances(cloud.glon, cloud.vsys, g["R0_kpc"], g["Theta0_kms"])
    print(f"kinematic (flat curve, v={cloud.vsys}): near={d_near:.2f} far={d_far:.2f} tangent={d_tan:.2f} kpc")
    marks = [dict(d=d_near, label="kin. near", color="k", ls="--"),
             dict(d=d_far, label="kin. far", color="k", ls="--"),
             dict(d=cloud.D, label="Barnes+23", color="purple", ls="-")]
    for i, lit in enumerate(cloud.literature):
        marks.append(dict(d=lit["d"], label=lit["label"], err=lit.get("err"),
                          color=["#e07a1f", "#3a7d44", "#555"][i % 3], ls=":"))

    # ---- data -------------------------------------------------------------------------------
    t = query_gaia_dr4(cloud, radius, cfg["paths"]["cache"], refresh=args.refresh)
    t = add_distances(t, D["ruwe_max"], D["min_plx_snr"], D["apply_parallax_bias"])
    mask = build_mask(cloud, cfg, t)
    t = classify(t, cloud, mask, M["on_max_reff"], M["off_min_reff"], M.get("off_min_deg_cap"))
    print(f"{len(t)} Gaia DR4 sources; mask={M['source']} on>={mask['on']:.3g} off<={mask['off']:.3g}; "
          + ", ".join(f"{r}={int(np.sum(np.asarray(t['region']) == r))}" for r in ("on", "env", "off")))

    if args.ukidss:
        uk = query_ukidss_gps(cloud, radius, cfg["paths"]["cache"], refresh=args.refresh)
        t = xmatch_ukidss(t, uk)
        print(f"UKIDSS GPS: {len(uk)} sources, {np.isfinite(np.asarray(t['K'], float)).sum()} matched to Gaia")

    # ---- plots that need no fit -------------------------------------------------------------
    plots.field_map(t, cloud, mask, outdir)
    plots.data_quality(t, cloud, outdir, D["min_plx_snr"])
    plots.cmd(t, cloud, outdir)
    old = cfg["paths"]["old_gaia"] / f"cloud{cloud.name}.fits"
    if old.exists():
        plots.dr2_vs_dr4(t, Table.read(old), cloud, outdir)
    if args.ukidss:
        plots.nir_vs_distance(t, marks, cloud, outdir)

    samples = {}
    for dist, tracer in (("gspphot", "ag"), ("gspphot", "aks"), ("plx", "ag")):
        samples[(dist, tracer)] = {r: get_sample(t, r, dist, tracer, gsp_min_plx_snr=D.get("gsp_min_plx_snr"))
                                   for r in ("on", "env", "off")}
    plots.extinction_vs_distance({k: {"on": v["on"], "off": v["off"]} for k, v in samples.items()},
                                 marks, cloud, outdir)
    plots.extinction_vs_distance({k: {"on": v["env"], "off": v["off"]} for k, v in samples.items()},
                                 marks, cloud, outdir, name="03b_extinction_vs_distance_envelope")
    plots.star_count_ratio(samples[("gspphot", "ag")]["on"]["d"], samples[("gspphot", "ag")]["off"]["d"],
                           marks, cloud, outdir)

    bins = np.arange(0, 8.01, 0.25)
    curves = {}
    for dist, tracer, reg in FITS:
        s = samples[(dist, tracer)]
        if len(s[reg]["d"]) >= 10 and len(s["off"]["d"]) >= 10:
            curves[f"{dist}/{tracer}/{reg}"] = delta_curve(s[reg], s["off"], bins)
    plots.delta_extinction(curves, marks, cloud, outdir)

    # ---- jump fit ---------------------------------------------------------------------------
    summary = dict(cloud=cloud.name, id=cloud.id, n_sources=len(t), mask=M["source"],
                   mask_on=mask["on"], mask_off=mask["off"],
                   kinematic=dict(near=d_near, far=d_far, tangent=d_tan), adopted_D=cloud.D,
                   literature=cloud.literature, counts={}, fits={})
    for (dist, tracer), s in samples.items():
        for reg in ("on", "env", "off"):
            d = s[reg]["d"]
            summary["counts"][f"{dist}/{tracer}/{reg}"] = dict(
                n=int(len(d)), n_gt_1p5=int((d > 1.5).sum()), n_gt_3=int((d > 3).sum()))

    if not args.no_fit:
        fits_ = {}
        for dist, tracer, reg in FITS:
            s = samples[(dist, tracer)]
            if len(s[reg]["d"]) < 10:
                continue
            A_off = foreground_curve(s["off"], bins)
            r = fit_jump(s[reg], A_off, dc_grid=np.arange(0.2, D["dmax_kpc"] + 0.01, 0.05))
            lab = f"{dist}/{tracer}/{reg}"
            fits_[lab] = r
            post = summarise_posterior(r["dc_grid"], r["p_dc"])
            pmass = lambda lo, hi: float(r["p_dc"][(r["dc_grid"] >= lo) & (r["dc_grid"] < hi)].sum())
            summary["fits"][lab] = dict(**post, best=r["best"], n_on=r["n_on"],
                                        ln_bayes_jump_vs_null=r["ln_bayes_jump_vs_null"],
                                        P_dc_lt_tangent=pmass(0, d_tan), P_dc_gt_tangent=pmass(d_tan, 1e9),
                                        max_on_star_distance=float(np.max(s[reg]["d"])))
            print(f"fit {lab:22s} N={r['n_on']:4d} d_c={post['p50']:.2f} (+{post['p84'] - post['p50']:.2f}"
                  f" -{post['p50'] - post['p16']:.2f}) mode={post['mode']:.2f} best={r['best']} "
                  f"lnB={r['ln_bayes_jump_vs_null']:.1f}")
        plots.jump_posterior(fits_, marks, cloud, outdir, dmax=D["dmax_kpc"])

        # map-informed fit: the cloud must add f * dA_pred to stars behind it
        ext = cfg["extinction"]
        fits_p = {}
        summary["fits_predicted"] = {}
        for dist, tracer, reg in FITS:
            s = samples[(dist, tracer)]
            if len(s[reg]["d"]) < 10:
                continue
            dA_pred = predicted_av(mask, s[reg]["mask_val"], ext) * float(ext["over_av"][tracer])
            A_off = foreground_curve(s["off"], bins)
            r = fit_jump_predicted(s[reg], A_off, dA_pred, dc_grid=np.arange(0.2, D["dmax_kpc"] + 0.01, 0.05))
            lab = f"{dist}/{tracer}/{reg}"
            fits_p[lab] = r
            cdf = np.cumsum(r["p_dc"]) / r["p_dc"].sum()
            lo95, lo68 = (float(np.interp(q, cdf, r["dc_grid"])) for q in (0.05, 0.32))
            post = summarise_posterior(r["dc_grid"], r["p_dc"])
            summary["fits_predicted"][lab] = dict(**post, d_c_lower_95=lo95, d_c_lower_68=lo68, n_on=r["n_on"],
                                                  median_dA_pred=r["median_dA_pred"],
                                                  P_dc_lt_2kpc=float(np.interp(2.0, r["dc_grid"], cdf)),
                                                  P_dc_lt_tangent=float(np.interp(d_tan, r["dc_grid"], cdf)))
            print(f"map-informed {lab:22s} N={r['n_on']:4d} dA_pred~{r['median_dA_pred']:.1f}  "
                  f"d_c > {lo95:.2f} (95%), > {lo68:.2f} (68%); median {post['p50']:.2f}; "
                  f"P(d_c<2 kpc)={summary['fits_predicted'][lab]['P_dc_lt_2kpc']:.3f}")
        plots.jump_posterior_predicted(fits_p, marks, cloud, outdir, dmax=D["dmax_kpc"])

    res = cfg["paths"]["results"]
    res.mkdir(parents=True, exist_ok=True)
    with open(res / f"cloud{cloud.name}_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    print(f"figures -> {outdir}\nsummary -> {res / f'cloud{cloud.name}_summary.json'}")


if __name__ == "__main__":
    main()
