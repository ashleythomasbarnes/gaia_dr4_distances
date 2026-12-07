# Gaia DR4 extinction distances for the ALMA-IRDC sample

Independent distances, or at least near/far kinematic-ambiguity resolution, for the ten
ALMA-IRDC clouds of Barnes et al. (2023), using the **extinction-jump** method with Gaia DR4
(released Dec 2026, 66 months of data). Prototype target: **Cloud F, G034.43+00.24**.
Its distance is disputed: kinematic near ≈ 3.4–3.7 kpc, VERA maser parallax 1.56 kpc
(Kurayama+11), VLBA/BeSSeL maser parallax 3.03 kpc (arXiv:2303.09129).

## Method (one paragraph)
Query Gaia DR4 in a cone around the cloud (`gaiadr4.gaia_source` ⨝ `gaiadr4.ap_xp`). Each star
gets a distance (GSP-Phot, or 1/parallax with the DR4 `tentative_parallax_bias` correction) and an
extinction (GSP-Phot A_G, E(BP−RP) or A_Ks). A cloud-specific column map splits stars into
**on-cloud**, **envelope** and **off-cloud** samples. The off-cloud running median gives the
foreground extinction curve A_off(d). Stars behind the cloud should sit above it. Two fits:

1. **Free step fit**: A = A_off(d) + ΔA·H(d − d_c), with flat priors on (d_c, ΔA, σ_int).
2. **Map-informed step fit** (more useful): A = A_off(d) + f·ΔA_pred,i·H(d − d_c). Here
   ΔA_pred,i is the extinction the cloud *must* add to star i if it lies behind it, taken from the
   Σ map at the star's position (Σ → A_V → A_tracer). f ∈ [0.25, 2] is a calibration nuisance.
   An outlier mixture handles holes, beam dilution and bad distances, and its fraction is marginalised.
   On-cloud stars with foreground-like A must then be *in front* of the cloud, which yields
   lower limits on d_c.

Distance uncertainties are marginalised by Monte Carlo (split-normal from the 16/84 bounds).

## Install / run
Uses the existing conda env `astro` (no install needed); `environment.yml` lists the deps.
```bash
conda run -n astro python scripts/run_cloud.py --cloud F --ukidss
```
Options: `--radius 0.25` (deg), `--mask msd|higal`, `--ukidss` (UKIDSS GPS cross-match),
`--refresh` (re-query catalogues), `--no-fit`. A full run takes about 3 min, mostly the grid fits.
Queries are cached in `data/cache/` (gitignored).

Input maps are read from the shared IRDC data folder (`paths.data_root` in
`config/clouds.yaml`, or env `IRDC_DATA_ROOT`):
- `ext/cloudX.msd.fits`: MIR+NIR extinction Σ map (g cm⁻²; header BUNIT is wrong). **Default mask.**
- `herschel/rawcutouts/cdense_raw/l0XX_cdens.fits`: Hi-GAL N(H2) (1e20 cm⁻²). This is the
  whole line of sight, with a field median of about 1e22 at l=34, so on/off use *contrast above the field median*.
- `gaia/cloudX.fits`: old 2020 DR2 extraction, used only for the DR2-vs-DR4 plot.

## Outputs (`figures/cloudF/`, `results/cloudF_summary.json`)
| file | what to look for |
|---|---|
| `01_field_map` | Σ map, on-threshold contour, on/off stars, 1/2/4 R_eff circles |
| `02_data_quality` | G and parallax S/N distributions, σ_ϖ vs G, **feasibility table** (stars beyond 1.5 / 3 kpc) |
| `03_extinction_vs_distance` | A vs d for on (Σ ≥ 0.03) and off, for GSP-Phot A_G, A_Ks and parallax distances |
| `03b_..._envelope` | same for the envelope (0.01 < Σ < 0.03), which more background stars shine through |
| `04_delta_extinction` | on − off running median with bootstrap band: the "is there a jump" plot |
| `05_jump_posterior` | free step fit; a flat posterior means no constraint |
| `05b_jump_posterior_predicted` | map-informed fit: posterior, CDF (read lower limits off it), P(f) |
| `06_cmd` | CMDs on/off coloured by distance |
| `07_dr2_vs_dr4` | parallax precision gain over DR2 (expected √3 from the baseline alone) |
| `08_nir_vs_distance` | UKIDSS H−K, J−K vs GSP-Phot d (`--ukidss`) |
| `09_star_count_ratio` | on/off star counts vs d; a deficit beyond d_c is a second signature |

## Cloud F prototype result (Dec 2026)
- 8,661 DR4 sources within 0.25°; 4,548 with GSP-Phot; 1,908 with ϖ/σ > 5.
  On-cloud: 283 good GSP-Phot stars, 35 of them beyond 3 kpc. No usable parallax distances beyond 3 kpc.
- **No extinction jump is seen**. The on-cloud and off-cloud A(d) curves coincide out to about 3 kpc.
  At Σ ≥ 0.03 g cm⁻² a background star would carry ΔA_G ≳ 5 mag and fall below Gaia's limit,
  so the stars we see on-cloud are foreground.
- The map-informed fit therefore gives a **lower limit**: d_c > 3.2–3.9 kpc (95%, across the four
  variants) and P(d_c < 2 kpc) ≈ 0. This **disfavours the 1.56 kpc VERA parallax** and agrees with the
  near kinematic distance and the 3.03 kpc VLBA parallax, within GSP-Phot distance systematics
  at about 3 kpc. Gaia alone cannot separate near (≈3.4–3.7) from far (≈10 kpc). The posterior is flat beyond
  the last usable star.
- DR4 parallax errors are 2–3× smaller than DR2 for the same stars.

## All ten clouds (Dec 2026, `scripts/run_all.sh`)
`figures/summary_all_clouds.png` (table: `results/all_clouds_summary.csv`) shows, per cloud, the kinematic
near/far distances, the Barnes+23 adopted distance, literature values, and the map-informed 95% / 68% lower limits
from the four fit variants.

| cloud | kin. near / far | Barnes+23 | d_c 95% lower limits (4 variants) [kpc] |
|---|---|---|---|
| A | 4.15 / 11.28 | 4.8 | 4.4–6.2 |
| B | 2.27 / 13.11 | 2.4 | 4.9–6.4 |
| C | 4.32 / 10.02 | 5.0 | 5.7–7.4 |
| D | 4.67 / 9.65 | 5.7 | 5.7–7.4 |
| E | 4.41 / 9.89 | 5.1 | 5.9–7.2 |
| F | 3.35 / 10.10 | 3.7 | 3.3–3.8 |
| G | 2.47 / 10.92 | 2.9 | 3.4–4.8 |
| H | 2.62 / 10.66 | 2.9 | 3.0–4.2 |
| I | 2.64 / 10.04 | 2.7 | 2.4–3.7 |
| J | 1.61 / 8.18 | 1.8 | 1.2–1.9 |

**Do not read these as near/far determinations yet.** No cloud shows a jump at the IRDC.
- **The limits for A–E (and B) exceed the near distance, but this is very likely a mask systematic, not evidence
  for the far distance.** For large clouds, Σ ≥ 0.03 within 4 R_eff covers a large, patchy area: 1,700–4,500 GSP-Phot
  stars, many in diffuse outlying Σ patches. Stars at 4–5 kpc with foreground-like A there push the limit out.
  Next step: tighten the on-region (r ≤ 1–2 R_eff, higher Σ threshold, connected component only) and check
  that the limits are stable.
- **The free-fit "detections" at ≈ 0.3–1.3 kpc (C, E, H, A, J; lnB up to 74) are not the IRDCs.** They come from a
  ~0.1–0.3 mag on − off offset from ~1 kpc onward, i.e. different foreground extinction along the on and off
  sightlines. Thousands of stars make even small offsets highly "significant".
- The small/compact clouds (F, G, H, I, J) give limits close to the near distance, consistent with it.
  The Cloud F conclusion above stands.

## Caveats / known systematics
- **Opaque cores**: essentially no Gaia stars lie behind Σ ≳ 0.03. The information comes from the
  envelope and from *absence* (lower limits), not from a detected jump.
- **GSP-Phot distances beyond about 3 kpc are prior-driven** (ϖ/σ ≈ 1 at G ≈ 19.5). We require
  ϖ/σ ≥ 2 for the GSP-Phot sample (`gsp_min_plx_snr`). Without this cut, a few stars at 5–8 kpc
  push the lower limit to an implausible ~9 kpc.
- **Multiple clouds along the sightline**: the foreground curve already contains other clouds.
  The step model fits only the *excess* over the off-cloud sightlines.
- **Selection**: the on-cloud A(d) can sit *below* off-cloud at large d, because the most-extinguished
  background stars drop out. The outlier mixture and the lower-limit interpretation absorb this.
- The kinematic distances here come from a flat rotation curve (R0 = 8.15, Θ0 = 236) with no peculiar
  motions. Near = 3.35 kpc, vs 3.7 adopted in Barnes+23.
- The Σ → A conversions (`extinction:` in config) are approximate. The free factor f absorbs this.
- Cross-matching UKIDSS GPS goes through the CfA VizieR mirror with a hand-built URL (see `query.py` for the quirks).

## Next steps
- Use the near-IR to push behind the envelope: model UKIDSS JHK (or VVV for southern clouds)
  with a giant-branch prior (a Marshall et al.-style or Zucker et al.-style per-star fit), instead of
  only the Gaia GSP-Phot extinctions.
- Add the Bayestar19 cross-check (`pip install dustmaps`, web query; covers l = 34).
- Make the on-cloud mask robust for large clouds (see the all-cloud section) and rerun A–E.
- Consider StarHorse-style DR4 distances once they are released.

## Layout
```
config/clouds.yaml      sample table (Barnes+23) + mask/extinction/pipeline settings
src/irdc_gaia/          config, query, masks, distances, kinematic, jumpfit, plots
scripts/run_cloud.py    end-to-end pipeline for one cloud
scripts/run_all.sh      all clouds (3 in parallel, ~70 min) + summary plot
scripts/summary_plot.py all-cloud summary figure + CSV
figures/cloudX/         PNG + PDF diagnostics
results/                JSON summaries (+ run log)
```
