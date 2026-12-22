"""Independent tSZ config: four-parameter model (tsz_independent_v1) ported from CMBLensForge 42d0a4a.

Painting is in maps.paint_tsz; halo loading and FoF->M200c conversion use halos.load_halo_catalog
and halos.build_fof_to_m200c_interpolator; parameter sampling uses maps.draw_params_from_specs.
This module only holds the config (fixed + free parameter definitions) and build_params.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CONFIG = Path(__file__).parent.parent / "Data" / "tsz_independent_v1.json"
FREE = ("log10_M_c", "theta_ej", "mu_theta_ej", "log10_eta")


def load_config(path=CONFIG) -> dict:
    return json.loads(Path(path).read_text())


def build_params(theta, cfg=None) -> dict:
    """Full BaryonForge parameter dict: fixed legacy values overwritten by the four free tSZ values."""
    cfg = cfg or load_config()
    b = dict(cfg["fixed_parameters"])
    for name, x in zip(FREE, theta):
        spec = cfg["free_parameters"][name]
        b[spec["bf_key"]] = 10.0 ** x if spec["transform"] == "10**x" else float(x)
    return b
