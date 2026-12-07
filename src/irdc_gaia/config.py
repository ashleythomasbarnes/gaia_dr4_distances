"""Load config/clouds.yaml and resolve paths."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG_FILE = REPO / "config" / "clouds.yaml"


@dataclass
class Cloud:
    name: str                 # "F"
    id: str                   # "G034.43+00.24"
    glon: float
    glat: float
    v: tuple[float, float]
    D: float                  # adopted (Barnes+23) distance, kpc
    Reff: float               # pc
    M: float
    literature: list[dict] = field(default_factory=list)

    @property
    def vsys(self) -> float:
        return 0.5 * (self.v[0] + self.v[1])

    @property
    def reff_deg(self) -> float:
        """Angular R_eff at the adopted distance."""
        import numpy as np
        return float(np.degrees(self.Reff / (self.D * 1e3)))


def load_config(path: Path = CONFIG_FILE) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    root = os.environ.get("IRDC_DATA_ROOT", cfg["paths"]["data_root"])
    root = Path(root).expanduser()
    cfg["paths"]["data_root"] = root
    for k in ("higal_tiles", "msd_maps", "old_gaia"):
        cfg["paths"][k] = root / cfg["paths"][k]
    cfg["paths"]["cache"] = REPO / "data" / "cache"
    cfg["paths"]["figures"] = REPO / "figures"
    cfg["paths"]["results"] = REPO / "results"
    return cfg


def get_cloud(cfg: dict, name: str) -> Cloud:
    c = dict(cfg["clouds"][name])
    return Cloud(name=name, id=c["id"], glon=c["glon"], glat=c["glat"], v=tuple(c["v"]),
                 D=c["D"], Reff=c["Reff"], M=c["M"], literature=c.get("literature", []))
