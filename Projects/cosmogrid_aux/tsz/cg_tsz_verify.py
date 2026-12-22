#!/usr/bin/env python3
"""Content verifier of one CosmoGrid tSZ product (cg_tsz_v1); a run is marked DONE only if this passes.

Checks (map ROOT/tsz_maps/<rel>/y_tsz_2048.npy + tsz_meta.json):
  map    loads as .npy, shape (12*2048^2,), float32, all finite, min >= 0 (y is non-negative), max < MAX_Y,
         fraction of non-zero pixels >= MIN_NONZERO, sha256 equal to tsz_meta.json map_sha256
  stats  mean y in MEAN_Y; D_l^yy = l(l+1)C_l/2pi averaged over l 200-600 (map averaged to NSIDE 512) in DL_BAND
  lightcone  tsz_meta halo_lightcone.z_max == config TSZ_LC_ZMAX, catalogue z_max consistent with it, rebuilt z < 1
         rows recorded identical to the campaign file, hash and n_rows present, no .lc_tmp scratch left;
         halo-model completeness factors present (24 values in (0, 1.05])
  meta   version, sim_id, nside 2048, painter commit, theta in the approved prior and equal to the deterministic draw
         of the seed (unless dev overrides are allowed), drawn seed equal to the recorded one
Ranges are sanity bounds, not science cuts: they span the prior x CosmoGrid cosmology range with margin (set from the
16-pilot validation and the halo-model grid study, constants below).

usage: cg_tsz_verify.py DIR [DIR ...]   (exit 1 if any fails)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cg_tsz_core as core                                                        # noqa: E402

NPIX = 12*core.NSIDE**2
# 16 pilots: <y> 3.7e-7-1.05e-6, D_l(200-600) 8e-14-1.2e-12, max y 6e-5-4.5e-4, all pixels non-zero.  Grid x prior
# (halo model over 416 grid cosmologies, sigma_8 0.40-1.40, x painter-emulator amplitude 0.09-4.2): D_l 1.4e-16-1.7e-10.
# Bounds below = that range with ~10x margin (garbage detection, not a science cut).
MEAN_Y = (1e-10, 3e-5)
DL_BAND = (1e-18, 3e-9)
MAX_Y = 1e-2
MIN_NONZERO = 0.5


def dl_band(y, lo=200, hi=600, nside=512):
    import healpy as hp
    ylo = hp.ud_grade(y.astype(np.float64), nside)
    cl = hp.anafast(ylo, lmax=2*nside, use_pixel_weights=False, iter=1)
    ell = np.arange(len(cl))
    m = (ell >= lo) & (ell < hi)
    return float(np.mean(ell[m]*(ell[m] + 1)*cl[m]/(2*np.pi)))


def verify(out_dir, run=None, allow_overrides=False):
    out_dir = Path(out_dir)
    bad, st = [], {}
    try:
        meta = json.loads((out_dir/core.META_NAME).read_text())
    except Exception as e:
        return False, [f'meta unreadable: {e}'], st
    mp = out_dir/core.MAP_NAME
    try:
        y = np.load(mp, mmap_mode='r')
    except Exception as e:
        return False, [f'map unreadable: {e}'], st
    if y.shape != (NPIX,) or y.dtype != np.float32:
        return False, [f'map shape {y.shape} dtype {y.dtype}'], st
    y = np.asarray(y)
    if not np.all(np.isfinite(y)):
        bad.append('non-finite pixels')
    st.update(mean=float(y.mean(dtype=np.float64)), min=float(y.min()), max=float(y.max()),
              frac_nonzero=float(np.mean(y > 0)))
    if st['min'] < 0:
        bad.append(f'negative y (min {st["min"]:.3e})')
    if not st['max'] < MAX_Y:
        bad.append(f'max y {st["max"]:.3e} >= {MAX_Y}')
    if st['frac_nonzero'] < MIN_NONZERO:
        bad.append(f'only {st["frac_nonzero"]:.3f} of pixels non-zero')
    if not MEAN_Y[0] <= st['mean'] <= MEAN_Y[1]:
        bad.append(f'mean y {st["mean"]:.3e} outside {MEAN_Y}')
    if not bad:
        st['Dl_yy_200_600'] = dl_band(y)
        if not DL_BAND[0] <= st['Dl_yy_200_600'] <= DL_BAND[1]:
            bad.append(f'D_l^yy(200-600) {st["Dl_yy_200_600"]:.3e} outside {DL_BAND}')
    del y
    if core.file_sha256(mp) != meta.get('map_sha256'):
        bad.append('map sha256 != tsz_meta.json map_sha256')
    if meta.get('version') != core.VERSION:
        bad.append(f'version {meta.get("version")}')
    if meta.get('map', {}).get('nside') != core.NSIDE:
        bad.append('nside')
    if meta.get('painter', {}).get('commit') != core.PAINTER_COMMIT:
        bad.append(f'painter commit {meta.get("painter", {}).get("commit")}')
    lc, hs = meta.get('halo_lightcone') or {}, meta.get('halos') or {}
    if lc.get('z_max') != core.LC_ZMAX:
        bad.append(f'halo lightcone z_max {lc.get("z_max")} != config TSZ_LC_ZMAX {core.LC_ZMAX}')
    if not (hs.get('z_max_catalogue') is not None and hs['z_max_catalogue'] < core.LC_ZMAX
            and (core.LC_ZMAX == 1.0 or hs['z_max_catalogue'] >= 1.0)):
        bad.append(f'catalogue z_max {hs.get("z_max_catalogue")} inconsistent with lightcone z_max {core.LC_ZMAX}')
    if core.LC_ZMAX > 1.0 and lc.get('z_lt_1_identical') is not True:
        bad.append('rebuilt lightcone: z < 1 rows not recorded identical to the campaign file')
    if not lc.get('sha256_z_lt_1_rows') or not lc.get('n_rows'):
        bad.append('halo_lightcone hash / n_rows missing')
    cm = meta.get('completeness_halo_model') or {}
    try:
        vals = [v for st in ('yy', 'yk') for k in ('floor_vs_1e13', 'zcut_vs_1p5', 'lightcone_vs_painter')
                for v in cm[st][k].values()]
        if not (len(vals) == 24 and all(0.0 < v <= 1.05 for v in vals)):
            bad.append(f'completeness factors out of (0, 1.05]: {vals}')
    except Exception as e:
        bad.append(f'completeness_halo_model missing/invalid: {e}')
    if (out_dir/core.LC_TMP).exists():
        bad.append(f'scratch {core.LC_TMP} left in the product directory')
    sim_id = meta.get('sim_id')
    if run is not None and sim_id != core.sim_id_of(run):
        bad.append(f'sim_id {sim_id} != {core.sim_id_of(run)}')
    th = meta.get('tsz_parameters', {})
    for k in core.FREE:
        lo, hi = core.PRIOR[k]
        if not (k in th and lo <= th[k] <= hi):
            bad.append(f'{k} = {th.get(k)} outside prior {core.PRIOR[k]}')
    d, seed = core.draw_theta(sim_id)
    if meta.get('seed', {}).get('seed') != seed:
        bad.append('seed != stable_seed(sim_id, tsz stream)')
    if not (allow_overrides and meta.get('dev_overrides')):
        if meta.get('dev_overrides'):
            bad.append(f'dev overrides present: {meta["dev_overrides"]}')
        if any(abs(th.get(k, np.nan) - d[k]) > 0 for k in core.FREE):
            bad.append('theta != deterministic draw')
    return not bad, bad, st


def main():
    rc = 0
    for d in [a for a in sys.argv[1:] if not a.startswith('--')]:
        ok, reasons, st = verify(d, allow_overrides='--allow-overrides' in sys.argv)
        print(('OK  ' if ok else 'BAD ') + d, reasons, json.dumps(st))
        rc |= not ok
    sys.exit(rc)


if __name__ == '__main__':
    main()
