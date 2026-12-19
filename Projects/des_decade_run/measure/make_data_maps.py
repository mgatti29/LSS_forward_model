#!/usr/bin/env python3
"""Observed DES Y6 / DECADE shear maps in the sparse mock format, for measure_data.py.

Writes OUT/data_<SAMPLE>.npy = {bin: {e1, e2, idx_, n_source, w_sum, var_e}, 'data_provenance': {...}} with exactly the
mock keys the measurement reads (e1, e2, idx_; NSIDE 1024 RING, catalogue = data frame), (var_e: shape-noise variance per component of
each pixel value) and OUT/pixel_weights_<SAMPLE>.npz (didx_<bin> = pixel index differences, w_<bin>: sum w, BFD N; the weights of the
catalogue-level mean shear, for maps.mean_subtraction of measure_mocks.py), from the catalogues the mock
makers use (config/large_inputs.json, staged in $DES_DECADE_INPUTS; sha256 recorded):

  DESY6, SGC, NGC  weighted pixel mean  e_p = sum_i w_i e_i / sum_i w_i  on the pixels with sum w > 0, the mock
                   estimator without the simulated signal (make_WL_sample: same catalogues, weights and pixelisation;
                   mock mask n_map_sc != 0).  Catalogue e1, e2: DES Y6 mdet gauss_g / <R> (per bin) and DECADE DR3
                   g1, g2, both weighted-mean subtracted (Examples/Prepare_DES_DECADE.ipynb).
  BFD              count estimator  g_p = -(1/N_p) Rbar_code^-1 Q_p  on N_p >= 3 (bfd_utils.make_bfd_map_count, the
                   mock estimator without rotation), Rbar_code = global full-catalogue response (BFD_light_N3_meta.json),
                   N3 catalogue; the historical ML estimator (make_bfd_map) is not used.

Shear convention: the mocks put g = -gamma(GLASS) on the sky; the catalogue (RA/Dec) shears enter as (-e1, +e2)
(DATA_SIGN), the convention of the historical DES/DECADE data vectors, for every sample (BFD library-sign g has the
catalogue convention of mdet).  Verified by validate_data.py (historical data vectors reproduced, positive
lens-density x kappa_E, positive mdet x BFD).

usage: make_data_maps.py OUT [--samples DESY6 BFD SGC NGC] [--compare-mock SIM_DIR] [--no-decade-fd-mask]
  --compare-mock: check that the data pixels equal the idx_ of SIM_DIR/mock_halo_b0_r0_<SAMPLE>.npy (rotation 0:
  simulation frame = data frame; BFD maps are in the catalogue frame at every rotation).
  DECADE footprint: the permanent low-coverage cut C0.3 (../footprint_cut.py, ../config/decade_fd_mask.json; production
  default since 2026-12-18): NGC/SGC galaxies in data-frame pixels with DR3 fracdet < 0.3 are removed before the maps
  are made, exactly as make_mocks.py does for the production mocks.  --no-decade-fd-mask: historical uncut footprint
  (des_decade_v0.3 data maps; compare with historical mocks only).  The mask (path, sha256, per-bin galaxy counts) is
  recorded in data_provenance['decade_fd_mask']; use a separate OUT per footprint.
Needs the forward-model environment (bfd_utils imports pyccl); ~60 GB memory for BFD.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import healpy as hp
import numpy as np

from LSS_forward_model.maps import convert_to_pix_coord

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parent/'config'
sys.path.insert(0, str(HERE.parent))
import footprint_cut  # noqa: E402
STAGE = Path(os.environ.get('DES_DECADE_INPUTS', '/global/cfs/cdirs/m5099/des_decade_run_inputs'))
NSIDE, NMIN = 1024, 3
DATA_SIGN = (-1.0, 1.0)          # (e1, e2) catalogue -> map convention of the mocks
SAMPLES = ('DESY6', 'BFD', 'SGC', 'NGC')


def large_input(key):
    return STAGE/json.loads((CONFIG/'large_inputs.json').read_text())['files'][key]['file']


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def shear_bin(cat):
    """Weighted pixel mean of the catalogue shears (mdet, DECADE)."""
    npix = hp.nside2npix(NSIDE)
    pix = convert_to_pix_coord(cat['ra'], cat['dec'], nside=NSIDE)
    w = np.asarray(cat['w'], float)
    wsum = np.bincount(pix, weights=w, minlength=npix)
    idx = np.flatnonzero(wsum != 0)
    out = dict(idx_=idx, w_sum=wsum[idx], n_source=np.bincount(pix, minlength=npix)[idx].astype(float))
    for k, s in zip(('e1', 'e2'), DATA_SIGN):
        out[k] = s*np.bincount(pix, weights=w*cat[k], minlength=npix)[idx]/wsum[idx]
    # shape-noise variance per component of the pixel mean: 0.5 sum w^2 |e|^2 / (sum w)^2
    out['var_e'] = 0.5*np.bincount(pix, weights=w**2*(cat['e1']**2 + cat['e2']**2), minlength=npix)[idx]/wsum[idx]**2
    return out


def bfd_bins(cats):
    from LSS_forward_model.bfd_utils import make_bfd_map_count
    meta = json.loads(large_input('meta_BFD_N3').read_text())
    masks = np.load(large_input('mask_BFD_N3'))
    assert int(meta['nmin']) == NMIN and int(masks['nmin']) == NMIN and int(masks['nside']) == NSIDE
    out = {}
    for t in sorted(cats):
        Rbar = np.array(meta['bins'][str(t)]['Rbar_code_sign'])
        cR = 0.5*np.sum(np.linalg.inv(-Rbar)**2)
        e1, e2, n_gal, mask, V = make_bfd_map_count(cats[t], np.array(meta['bins'][str(t)]['Rbar_code_sign']),
                                                    nside=NSIDE, random_rotate=False, rotate_selection=False, nmin=NMIN)
        idx = np.flatnonzero(mask)
        if not np.array_equal(idx, np.sort(masks[f'pix_{t}'])):
            raise RuntimeError(f'BFD bin {t}: N >= {NMIN} pixels differ from the mock mask file')
        out[t] = dict(idx_=idx, n_source=n_gal[idx], e1=DATA_SIGN[0]*e1[idx], e2=DATA_SIGN[1]*e2[idx],
                      var_e=V[idx]*cR/n_gal[idx]**2)      # exact noise variance per component (mock definition)
    return out, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--samples', nargs='+', default=list(SAMPLES), choices=SAMPLES)
    ap.add_argument('--compare-mock')
    ap.add_argument('--decade-fd-mask', action=argparse.BooleanOptionalAction, default=True,
                    help='remove the DECADE NGC/SGC pixels with DR3 fracdet < 0.3 (C0.3, default on; '
                         '--no-decade-fd-mask: historical uncut footprint)')
    args = ap.parse_args()
    fd_masks = footprint_cut.mask_paths() if args.decade_fd_mask else {}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    samples = json.loads((CONFIG/'samples.json').read_text())['samples']
    try:
        code = subprocess.run(['git', '-C', str(HERE), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    except OSError:
        code = None
    report = {}
    for s in args.samples:
        t0 = time.time()
        key = samples[s]['catalogue']['large_inputs']
        path = large_input(key)
        cats = np.load(path, allow_pickle=True).item()
        prov = dict(sample=s, catalogue=str(path), catalogue_key=key, catalogue_sha256=sha256(path),
                    catalogue_source=json.loads((CONFIG/'large_inputs.json').read_text())['files'][key].get('source'),
                    nside=NSIDE, nest=False, frame='catalogue', sign=DATA_SIGN, code=code, script=Path(__file__).name,
                    date=time.strftime('%Y-%m-%d %H:%M:%S'))
        if s in fd_masks:                       # optional footprint cut (C0.3): same galaxies as the mock maker
            cats, cut = footprint_cut.cut_catalogue(cats, fd_masks[s])
            prov['decade_fd_mask'] = cut
        if s == 'BFD':
            d, meta = bfd_bins(cats)
            prov.update(estimator='count: g = -(1/N) Rbar_code^-1 Q, N >= 3, global full-catalogue Rbar', nmin=NMIN,
                        meta=str(large_input('meta_BFD_N3')), mask=str(large_input('mask_BFD_N3')),
                        meta_source_sha256=meta.get('source_sha256'))
        else:
            d = {t: shear_bin(cats[t]) for t in sorted(cats)}
            prov.update(estimator='weighted pixel mean sum(w e)/sum(w), mask sum(w) > 0')
        del cats
        prov['bins'] = {t: dict(npix=int(d[t]['idx_'].size), n_source=float(d[t]['n_source'].sum()),
                                area_deg2=float(d[t]['idx_'].size*hp.nside2pixarea(NSIDE, degrees=True))) for t in d}
        if args.compare_mock:
            mock = np.load(Path(args.compare_mock)/f'mock_halo_b0_r0_{s}.npy', allow_pickle=True).item()
            prov['mask_vs_mock'] = {t: dict(equal=bool(np.array_equal(np.sort(mock[t]['idx_']), d[t]['idx_'])),
                                            mock_only=int(np.setdiff1d(mock[t]['idx_'], d[t]['idx_']).size),
                                            data_only=int(np.setdiff1d(d[t]['idx_'], mock[t]['idx_']).size))
                                    for t in d}
            prov['mock_compared'] = str(Path(args.compare_mock)/f'mock_halo_b0_r0_{s}.npy')
            del mock
        d['data_provenance'] = prov
        np.save(out/f'data_{s}.npy', d, allow_pickle=True)
        # per-pixel weights of the catalogue-level mean (sum w; BFD: N), data frame: mean-subtraction product
        # compact (as committed in config/weights/<version>): idx = cumsum(didx), float32 weights (rel. rounding <= 6e-8)
        np.savez_compressed(out/f'pixel_weights_{s}.npz', nside=np.int64(NSIDE),
                            **{f'didx_{t}': np.diff(d[t]['idx_'], prepend=0).astype(np.int32) for t in prov['bins']},
                            **{f'w_{t}': d[t]['n_source' if s == 'BFD' else 'w_sum'].astype(np.float32) for t in prov['bins']})
        report[s] = {k: prov[k] for k in ('bins', 'mask_vs_mock') if k in prov}
        print(s, f'{time.time() - t0:.0f} s', json.dumps(report[s], default=str), flush=True)
    (out/'data_maps.json').write_text(json.dumps(report, indent=1, default=str) + '\n')


if __name__ == '__main__':
    main()
