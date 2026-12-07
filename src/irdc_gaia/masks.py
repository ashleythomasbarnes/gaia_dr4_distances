"""On-cloud / off-cloud star classification.

Two mask sources:
  'msd'   : cloud-specific MIR+NIR extinction mass surface density map (ext/cloudX.msd.fits,
            Sigma in g cm^-2; header BUNIT is wrong). Default. Only traces material in front of
            the 8 um background, so it isolates the IRDC rather than the whole sightline.
  'higal' : Hi-GAL N(H2) tile (whole line of sight). The Galactic-plane background is >1e22 cm^-2
            at l~34, so thresholds are *contrasts above the field median* within the cone.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from .config import Cloud

NH2_UNIT = 1e20  # Hi-GAL tiles are in 1e20 cm^-2


def find_higal_tile(cloud: Cloud, tile_dir: Path) -> Path:
    """Pick the l0XX_cdens.fits tile whose centre is nearest the cloud in longitude."""
    tiles = sorted(tile_dir.glob("l*_cdens.fits"))
    if not tiles:
        raise FileNotFoundError(f"No Hi-GAL tiles in {tile_dir}")
    return min(tiles, key=lambda t: abs(fits.getheader(t)["CRVAL1"] - cloud.glon))


def load_higal(cloud: Cloud, tile_dir: Path):
    path = find_higal_tile(cloud, tile_dir)
    with fits.open(path) as hdul:
        return hdul[0].data.astype(float) * NH2_UNIT, WCS(hdul[0].header).celestial, path


def load_msd(cloud: Cloud, msd_dir: Path):
    path = msd_dir / f"cloud{cloud.name}.msd.fits"
    with fits.open(path) as hdul:
        return hdul[0].data.astype(float), WCS(hdul[0].header).celestial, path


def sample_map(data: np.ndarray, w: WCS, coords: SkyCoord) -> np.ndarray:
    """Nearest-pixel sample of a map at sky positions (any frame); NaN outside."""
    x, y = w.world_to_pixel(coords)
    xi, yi = np.round(x).astype(int), np.round(y).astype(int)
    ok = (xi >= 0) & (yi >= 0) & (xi < data.shape[1]) & (yi < data.shape[0])
    out = np.full(len(xi), np.nan)
    out[ok] = data[yi[ok], xi[ok]]
    return out


def build_mask(cloud: Cloud, cfg: dict, stars: Table) -> dict:
    """Load the mask map and return dict(data, wcs, path, label, unit, on, off, values)."""
    m = cfg["mask"]
    coords = SkyCoord(np.asarray(stars["ra"], float) * u.deg, np.asarray(stars["dec"], float) * u.deg)
    if m["source"] == "msd":
        data, w, path = load_msd(cloud, cfg["paths"]["msd_maps"])
        vals = sample_map(data, w, coords)
        on, off = float(m["msd_on"]), float(m["msd_off"])
        label, unit = r"$\Sigma_{\rm MIR}$", r"g cm$^{-2}$"
    elif m["source"] == "higal":
        data, w, path = load_higal(cloud, cfg["paths"]["higal_tiles"])
        vals = sample_map(data, w, coords)
        bg = float(np.nanmedian(vals))
        on = bg + float(m["higal_on_contrast"])
        off = bg + float(m["higal_off_contrast"])
        label, unit = r"$N({\rm H_2})$", r"cm$^{-2}$"
    else:
        raise ValueError(f"unknown mask source {m['source']}")
    return dict(data=data, wcs=w, path=path, label=label, unit=unit, on=on, off=off, values=vals,
                source=m["source"], bg=bg if m["source"] == "higal" else 0.0)


def predicted_av(mask: dict, vals: np.ndarray, ext: dict) -> np.ndarray:
    """A_V the cloud would add to a star behind it, from the mask-map value at the star.

    msd   : A_V = av_per_sigma * Sigma            (Sigma in g cm^-2)
    higal : A_V = 2 (N(H2) - field median) / nh_per_av
    """
    vals = np.clip(np.nan_to_num(vals - mask["bg"]), 0, None)
    if mask["source"] == "msd":
        return float(ext["av_per_sigma"]) * vals
    return 2.0 * vals / float(ext["nh_per_av"])


def classify(stars: Table, cloud: Cloud, mask: dict, on_max_reff: float, off_min_reff: float,
             off_min_deg_cap: float | None = None) -> Table:
    """Add columns mask_val, r_reff (angular distance / R_eff) and region in {'on','env','off',''}.

    off_min_deg_cap: cap (deg) on the off-cloud exclusion radius, so large clouds (R_eff ~0.2 deg)
    still have off-cloud stars inside the ~0.5 deg extinction maps.
    """
    vals = mask["values"]
    c0 = SkyCoord(l=cloud.glon * u.deg, b=cloud.glat * u.deg, frame="galactic")
    cs = SkyCoord(l=np.asarray(stars["l"], float) * u.deg, b=np.asarray(stars["b"], float) * u.deg,
                  frame="galactic")
    r_reff = cs.separation(c0).deg / cloud.reff_deg
    region = np.full(len(stars), "", dtype="<U3")
    # 'env': cloud envelope between the off and on thresholds (lower column, more background stars)
    region[(vals > mask["off"]) & (vals < mask["on"]) & (r_reff <= on_max_reff)] = "env"
    region[(vals >= mask["on"]) & (r_reff <= on_max_reff)] = "on"
    off_min = off_min_reff
    if off_min_deg_cap is not None:
        off_min = min(off_min_reff, off_min_deg_cap / cloud.reff_deg)
    region[(vals <= mask["off"]) & (r_reff >= off_min)] = "off"
    stars["mask_val"] = vals
    stars["r_reff"] = r_reff
    stars["region"] = region
    return stars
