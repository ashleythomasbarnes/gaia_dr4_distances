"""Catalogue queries (Gaia DR4 via the ESA archive TAP; UKIDSS GPS via VizieR), cached to disk."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table

from .config import Cloud

# gaiadr4.gaia_source already carries the GSP-Phot best values (distance_gspphot, ag, ebpminrp);
# gaiadr4.ap_xp adds their lower/upper bounds and the near-IR extinction (aks_gspphot).
GAIA_COLS = """
 g.source_id, g.ra, g.dec, g.l, g.b,
 g.parallax, g.parallax_error, g.parallax_over_error, g.tentative_parallax_bias,
 g.pmra, g.pmdec, g.ruwe, g.unreliable_astrometry, g.astrometric_params,
 g.phot_g_mean_mag, g.phot_bp_mean_mag, g.phot_rp_mean_mag, g.bp_rp,
 g.distance_gspphot, g.ag, g.ebpminrp, g.teff, g.logg, g.extinction_origin,
 x.distance_gspphot_lower, x.distance_gspphot_upper,
 x.ag_gspphot_lower, x.ag_gspphot_upper,
 x.ebpminrp_gspphot_lower, x.ebpminrp_gspphot_upper,
 x.aks_gspphot, x.aks_gspphot_lower, x.aks_gspphot_upper,
 x.logg_gspphot, x.teff_gspphot
"""


def _clean(t: Table) -> Table:
    """Plain (unmasked) table: masked floats -> NaN, masked ints -> -1, object/str -> fixed-width str."""
    from astropy.table import Column
    out = Table(meta=t.meta)
    for col in t.colnames:
        c = t[col]
        kind = c.dtype.kind
        mask = np.asarray(getattr(c, "mask", np.zeros(len(c), bool)), bool)
        if kind in "OUS":
            vals = ["" if (m or v is None) else (v.decode() if isinstance(v, bytes) else str(v))
                    for v, m in zip(np.asarray(c, dtype=object), mask)]
            out[col] = Column(np.array(vals, dtype=str), unit=c.unit)
        elif kind == "f":
            out[col] = Column(np.where(mask, np.nan, np.asarray(c, float)), unit=c.unit)
        elif kind in "iu" and mask.any():
            out[col] = Column(np.where(mask, -1, np.asarray(c)), unit=c.unit)
        else:
            out[col] = Column(np.asarray(c), unit=c.unit)
    return out


def _tofloat(col) -> np.ndarray:
    """Float array from a column that may hold blank-padded strings (VizieR TSV)."""
    a = np.asarray(col)
    if a.dtype.kind in "fiu":
        return a.astype(float)
    out = np.full(len(a), np.nan)
    for i, v in enumerate(a):
        try:
            out[i] = float(v)
        except (TypeError, ValueError):
            pass
    return out


def _cache(cache_dir: Path, name: str) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / name


def query_gaia_dr4(cloud: Cloud, radius_deg: float, cache_dir: Path, refresh: bool = False) -> Table:
    """Cone query of gaiadr4.gaia_source LEFT JOIN gaiadr4.ap_xp around the cloud centre."""
    out = _cache(cache_dir, f"cloud{cloud.name}_gaiadr4_r{radius_deg:.2f}.fits")
    if out.exists() and not refresh:
        return Table.read(out)

    from astroquery.gaia import Gaia
    Gaia.ROW_LIMIT = -1
    c = SkyCoord(l=cloud.glon * u.deg, b=cloud.glat * u.deg, frame="galactic").icrs
    adql = f"""
    SELECT {GAIA_COLS}
    FROM gaiadr4.gaia_source AS g
    LEFT OUTER JOIN gaiadr4.ap_xp AS x ON g.source_id = x.source_id
    WHERE 1 = CONTAINS(POINT('ICRS', g.ra, g.dec),
                       CIRCLE('ICRS', {c.ra.deg:.6f}, {c.dec.deg:.6f}, {radius_deg}))
    """
    job = Gaia.launch_job_async(adql)
    t = _clean(job.get_results())
    t.meta["QUERY"] = " ".join(adql.split())[:2000]
    t.meta["CLOUD"] = cloud.name
    t.write(out, overwrite=True)
    return t


def query_ukidss_gps(cloud: Cloud, radius_deg: float, cache_dir: Path, refresh: bool = False) -> Table:
    """UKIDSS GPS DR6 (VizieR II/316/gps6) cone, JHK. Only covers the northern plane (l<~107)."""
    out = _cache(cache_dir, f"cloud{cloud.name}_ukidssgps_r{radius_deg:.2f}.fits")
    if out.exists() and not refresh:
        return Table.read(out)
    # Raw VizieR ASU-TSV query with mirror fallback. Quirks found Dec 2026: the CDS endpoint returned
    # 404 and astroquery.vizier failed; the CfA mirror only returns rows with a *bare* `-out.all` flag
    # (no '='), unencoded '/' in -source, and an explicit -out.max. Hence the hand-built URL.
    import requests
    from astropy.io import ascii
    c = SkyCoord(l=cloud.glon * u.deg, b=cloud.glat * u.deg, frame="galactic").icrs
    dec = f"{c.dec.deg:.6f}".replace("+", "")
    dec = dec if dec.startswith("-") else dec  # '+' in a URL means space
    q = (f"?-source=II/316/gps6&-c={c.ra.deg:.6f}%20{dec}&-c.rd={radius_deg}"
         f"&-out.max=9999999&-out.all")
    keep = ["RAICRS", "DEICRS", "Jmag", "e_Jmag", "Hmag", "e_Hmag", "Kmag1", "e_Kmag1", "cl", "mStat"]
    last = None
    for server in ("vizier.cds.unistra.fr", "vizier.cfa.harvard.edu"):
        try:
            r = requests.get(f"https://{server}/viz-bin/asu-tsv{q}", timeout=600)
            r.raise_for_status()
            lines = [ln for ln in r.text.splitlines() if ln and not ln.startswith("#")]
            if len(lines) < 4:
                raise RuntimeError("empty result")
            # lines: header, units, dashes, data...
            t = ascii.read([lines[0]] + lines[3:], format="tab", fill_values=[("", "nan")])
            t = t[[k for k in keep if k in t.colnames]]
            break
        except Exception as e:  # noqa: BLE001
            last = e
    else:
        raise RuntimeError(f"VizieR query failed on all mirrors: {last}")
    t = _clean(t)
    t.write(out, overwrite=True)
    return t


def xmatch_ukidss(gaia: Table, ukidss: Table, max_sep_arcsec: float = 1.0) -> Table:
    """Add J, H, K (UKIDSS) columns to the Gaia table by nearest-neighbour match."""
    cg = SkyCoord(gaia["ra"], gaia["dec"], unit="deg")
    cu = SkyCoord(_tofloat(ukidss["RAICRS"]), _tofloat(ukidss["DEICRS"]), unit="deg")
    idx, sep, _ = cg.match_to_catalog_sky(cu)
    ok = sep.arcsec < max_sep_arcsec
    for src, dst in (("Jmag", "J"), ("Hmag", "H"), ("Kmag1", "K")):
        col = np.full(len(gaia), np.nan)
        col[ok] = _tofloat(ukidss[src])[idx[ok]]
        gaia[dst] = col
    return gaia
