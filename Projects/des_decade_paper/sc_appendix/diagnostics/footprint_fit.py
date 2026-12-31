#!/usr/bin/env python3
"""Survey-matched MTNG (2026-12-31): place each production footprint on the MTNG full-sky shells.
The des1024_shared shells are full sky but mirror the single MTNG740 hydro octant (symmetric under theta -> pi - theta,
phi -> phi + pi and phi -> pi - phi; checked on shell 060, correlation 1.0), so the unique domain is the octant
theta < pi/2, 0 <= phi < pi/2 (5157 deg^2).  For each sample: random-rotation search (NSIDE 64 footprint) maximising the fraction of the rotated
footprint inside the unique domain; the remainder falls on mirrored copies (non-independent area).
Footprints: production sc_removal_<S>[_fd03].npz idx_t (union over bins), NSIDE 1024 RING.
usage: footprint_fit.py -> ../footprint_fit.json"""
import json
from pathlib import Path

import healpy as hp
import numpy as np
from scipy.spatial.transform import Rotation

PROD = Path('/global/cfs/cdirs/m5099/des_decade_run_outputs/sc_noise_unified/v2/production')
out = {}
rng = np.random.default_rng(1)
for S in ('DESY6', 'BFD', 'NGC', 'SGC'):
    Q = np.load(PROD/f'sc_removal_{S}{"_fd03" if S in ("NGC", "SGC") else ""}.npz', allow_pickle=True)
    idx = np.unique(np.concatenate([Q[f'idx_{t}'] for t in range(4)]))
    th, ph = hp.pix2ang(1024, idx)
    p64 = np.unique(hp.ang2pix(64, th, ph))
    v = np.array(hp.pix2vec(64, p64)).T
    best = (-1, None)
    rots = Rotation.random(4000, random_state=1)
    for k in range(len(rots)):
        w = rots[k].apply(v)
        t, p = hp.vec2ang(w)
        inside = np.mean((t < np.pi/2) & (np.mod(p, 2*np.pi) < np.pi/2))
        if inside > best[0]:
            best = (inside, k)
    w = rots[best[1]].apply(v)
    t, p = hp.vec2ang(w)
    out[S] = dict(area_deg2=float(len(idx)*hp.nside2pixarea(1024, degrees=True)), best_inside_fraction=float(best[0]),
                  rotvec=rots[best[1]].as_rotvec().tolist())
    print(S, out[S], flush=True)
(Path(__file__).resolve().parent.parent/'footprint_fit.json').write_text(json.dumps(out, indent=1))
