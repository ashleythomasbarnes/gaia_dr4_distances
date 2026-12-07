#!/usr/bin/env python
"""All-cloud summary: kinematic near/far, Barnes+23 adopted, literature, and Gaia DR4 estimates.

Reads results/cloud*_summary.json (written by run_cloud.py) and writes
figures/summary_all_clouds.{png,pdf} and results/all_clouds_summary.csv.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

VARIANTS = {  # label in json -> (colour, short name)
    "gspphot/ag/on": ("#d1495b", r"GSP-Phot $A_G$, on"),
    "gspphot/aks/on": ("#edae49", r"GSP-Phot $A_{K_s}$, on"),
    "gspphot/ag/env": ("#66a182", r"GSP-Phot $A_G$, envelope"),
    "plx/ag/on": ("#8d6a9f", r"parallax + $A_G$, on"),
}
LNB_DETECT = 1.0   # free-fit ln Bayes factor above which a jump is shown as a detection


def main():
    files = sorted((REPO / "results").glob("cloud?_summary.json"))
    S = [json.load(open(f)) for f in files]
    if not S:
        sys.exit("no results/cloud?_summary.json found")
    S.sort(key=lambda s: s["cloud"])
    n = len(S)
    dmax = 14.0

    fig, ax = plt.subplots(figsize=(10, 0.75 * n + 1.8))
    off = np.linspace(-0.27, 0.27, len(VARIANTS))
    rows = []
    for i, s in enumerate(S):
        y = n - 1 - i
        kin = s["kinematic"]
        ax.plot([kin["near"], kin["far"]], [y, y], color="0.8", lw=6, solid_capstyle="round", zorder=0)
        ax.plot([kin["near"], kin["far"]], [y, y], "o", mfc="white", mec="k", ms=7, zorder=3)
        ax.plot(kin["tangent"], y, "|", color="0.5", ms=12, zorder=1)
        ax.plot(s["adopted_D"], y, "*", color="purple", ms=13, zorder=4)
        for j, lit in enumerate(s.get("literature") or []):
            err = np.array(lit.get("err") or [0, 0])[:, None]
            ax.errorbar(lit["d"], y + 0.33, xerr=err, fmt="D", color="#e07a1f", ms=5, capsize=2, zorder=4)
            ax.text(lit["d"] + (-0.15 if j % 2 == 0 else 0.15), y + 0.33, lit["label"], fontsize=6,
                    ha="right" if j % 2 == 0 else "left", va="center", color="#e07a1f")
        row = dict(cloud=s["cloud"], id=s["id"], D_adopted=s["adopted_D"], kin_near=round(kin["near"], 2),
                   kin_far=round(kin["far"], 2))
        for (lab, (col, _)), dy in zip(VARIANTS.items(), off):
            fp = (s.get("fits_predicted") or {}).get(lab)
            ff = (s.get("fits") or {}).get(lab)
            if fp:
                lo95, lo68 = fp["d_c_lower_95"], fp["d_c_lower_68"]
                ax.annotate("", xy=(min(lo68 + 1.0, dmax), y + dy), xytext=(lo68, y + dy),
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.5, mutation_scale=9))
                ax.plot([lo95, lo68], [y + dy, y + dy], color=col, lw=3.5, alpha=0.6, solid_capstyle="butt")
                ax.plot(lo95, y + dy, "|", color=col, ms=8, mew=2)
                row[f"{lab} lower95"] = round(lo95, 2)
                row[f"{lab} lower68"] = round(lo68, 2)
                row[f"{lab} N"] = fp["n_on"]
            if ff and ff["ln_bayes_jump_vs_null"] > LNB_DETECT:
                ax.errorbar(ff["p50"], y + dy, xerr=[[ff["p50"] - ff["p16"]], [ff["p84"] - ff["p50"]]],
                            fmt="s", mfc="white", mec=col, ecolor=col, ms=5, capsize=2, zorder=5)
                row[f"{lab} free p50"] = round(ff["p50"], 2)
                row[f"{lab} free lnB"] = round(ff["ln_bayes_jump_vs_null"], 2)
        n_on = (s.get("counts") or {}).get("gspphot/ag/on", {}).get("n", 0)
        n_off = (s.get("counts") or {}).get("gspphot/ag/off", {}).get("n", 0)
        ax.text(dmax + 0.15, y, f"on {n_on} / off {n_off}", fontsize=7, va="center")
        rows.append(row)

    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{s['cloud']}  {s['id']}" for s in reversed(S)])
    ax.set_xlim(0, dmax); ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlabel("distance [kpc]")
    ax.grid(axis="x", color="0.92")
    handles = [Line2D([], [], marker="o", mfc="white", mec="k", ls="", label="kinematic near / far (flat RC)"),
               Line2D([], [], marker="|", color="0.5", ls="", ms=10, label="tangent point"),
               Line2D([], [], marker="*", color="purple", ls="", ms=11, label="Barnes+23 adopted"),
               Line2D([], [], marker="D", color="#e07a1f", ls="", label="literature")]
    handles += [Line2D([], [], color=c, lw=2, marker=">", label=f"Gaia DR4 $d_c$ lower limit: {nm}")
                for c, nm in VARIANTS.values()]
    handles += [Line2D([], [], marker="s", mfc="white", mec="k", ls="",
                       label=f"free step fit (only if lnB > {LNB_DETECT:g})")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.04 - 0.9 / n), ncol=3, fontsize=7, frameon=False)
    ax.set_title("ALMA-IRDC sample: Gaia DR4 extinction distances vs kinematic estimates\n"
                 "arrows: map-informed fit, tick = 95% lower limit, thick bar = 95%→68%; "
                 "counts = GSP-Phot stars (ϖ/σ≥2, RUWE<1.4)", fontsize=9)
    fig.tight_layout()
    out = REPO / "figures" / "summary_all_clouds"
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=150, bbox_inches="tight")
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("cloud", "id"), k))
    with open(REPO / "results" / "all_clouds_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    print(f"wrote {out}.png and results/all_clouds_summary.csv ({n} clouds)")


if __name__ == "__main__":
    main()
