# CLAUDE.md: gaia_dr4_distances

Extinction-jump distances to the ALMA-IRDC clouds (Barnes+23, Clouds A–J) with Gaia DR4.
Read README.md for the method, the output figures, and the current Cloud F result.

## Environment
- Run everything with `conda run -n astro python ...`. Do not install into `base` (it has no matplotlib).
- `dustmaps` is not installed. Bayestar is a planned optional step; ask before installing.
- Main entry point: `scripts/run_cloud.py --cloud F [--ukidss]`. A run takes about 3 min. Run long jobs in the background.

## Data
- Input maps are read-only, in the Dropbox IRDC data folder (`paths.data_root` in config). Never write there.
- Catalogue queries are cached in `data/cache/` (gitignored). Use `--refresh` only when the query itself changes.
- Gaia DR4 tables: `gaiadr4.gaia_source` (it has distance_gspphot, ag, ebpminrp, tentative_parallax_bias)
  and `gaiadr4.ap_xp` (GSP-Phot lower/upper bounds, aks_gspphot). Do not guess column names: inspect
  them with `Gaia.load_table(...)`.
- Parallax correction: `parallax_corr = parallax - tentative_parallax_bias`. The bias is about −0.03 mas
  here, so the correction increases the parallax.

## Gotchas found so far
- PyYAML parses `1.0e22` as a **string**. Write `1.0e+22`.
- `ext/cloudX.msd.fits` says BUNIT MJy/sr, but the values are Σ in g cm⁻². Its WCS is RA/Dec SFL.
- Hi-GAL N(H2) traces the whole sightline (median about 1e22 at l=34), so use contrast thresholds.
- astroquery Vizier and the CDS votable endpoint failed (Dec 2026). `query_ukidss_gps` builds the
  CfA ASU-TSV URL by hand: it needs a bare `-out.all` and an unencoded `/`. UKIDSS position columns are
  `RAICRS`/`DEICRS`, and the magnitudes come back as blank-padded strings (`_tofloat`).
- Gaia string columns arrive with mixed dtypes. `_clean()` normalises them before the FITS write.
- GSP-Phot distances beyond about 3 kpc are prior-driven. Keep `gsp_min_plx_snr` unless you are testing that.

## Conventions
- Distances in kpc, N(H2) in cm⁻², Σ in g cm⁻², extinctions in mag.
- Plots: one function per figure in `plots.py`, saved as PNG and PDF, numbered `NN_name`.
  Reference distances come from the `marks` list (kinematic near/far, Barnes+23, `literature:` in config).
- Add per-cloud literature distances under `clouds.<X>.literature` in the config, not in code.
- After changing the pipeline, rerun Cloud F and *look at the PNGs* before reporting results.
- Report non-detections honestly: a flat posterior tail means no constraint, not a measurement.
