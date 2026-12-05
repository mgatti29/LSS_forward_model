#!/usr/bin/env python3
"""Regression of LSS_forward_model.summary_statistics against the DES Y6 / DECADE production measurement scripts.

On one historical NERSC mock set (maps_Gower_baryonified_<rot>_0_<noise>_<survey>.h5) compare, in the same environment:
  (a) the E maps and smoothed maps of the production pre_process_maps (run_measurements_DES_DECADE_peaks.py, its
      functions imported with pywph / mpi4py stubbed) with ks_E_map + to_data_frame + smoothed_maps;
  (b) moments, peaks/minima, fast Minkowski functionals computed by the production functions on the production maps,
      by the new functions on the new maps, and the stored production outputs (computed in 2026-04/05 with the py38
      environment, healpy 1.16.5);
  (c) float32 storage of the smoothed maps.
usage: regression_production.py H5 STATS_DIR OUT_JSON [--full-production]
"""
import json
import sys
import time
import types
import tempfile
import importlib.util
from pathlib import Path

import numpy as np
import h5py
import healpy as hp

from LSS_forward_model import summary_statistics as ss

import os
RR2 = Path(os.environ.get('LFM_RR2_DIR', Path(__file__).resolve().parents[3]/'RR2'))   # production scripts (NERSC working copy)
NSIDE, LMAX, LMIN, SCALES, BINS = 1024, 2000, 50, [3, 6, 12, 24, 48, 96, 192], [0, 1, 2, 3]
DESY3 = os.environ.get('LFM_DESY3_DIR', '/global/cfs/cdirs/m5099/DESY3')   # historical production inputs
EDGES = f'{DESY3}/bin_edges.npy'
NEIGHBOURS = f'{DESY3}/neighbour_pixels_1024.npy'


def production(name):
    for mod in ('pywph', 'frogress'):
        sys.modules.setdefault(mod, types.ModuleType(mod))
    mpi = types.ModuleType('mpi4py')
    mpi.MPI = None
    sys.modules.setdefault('mpi4py', mpi)
    np.int = int                                   # production almxfl uses np.int (removed in numpy 1.24)
    spec = importlib.util.spec_from_file_location(name, RR2/f'{name}.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_h5(path):
    with h5py.File(path, 'r') as f:
        return {int(k): {s: f[k][s][()] for s in f[k]} for k in f if k.isdigit()}


def new_maps(mock, rot, tmp, dtype):
    """New pipeline: per bin E map + smoothed maps in the data frame, saved per (bin, scale)."""
    npix = hp.nside2npix(NSIDE)
    src = ss.frame_pixels(NSIDE, rot) if rot else None
    for b in BINS:
        e1 = ss.sparse_to_map(mock[b]['idx_'], mock[b]['e1'], npix)
        e2 = ss.sparse_to_map(mock[b]['idx_'], mock[b]['e2'], npix)
        idx_mask = np.zeros(npix, bool)
        idx_mask[mock[b]['idx_']] = True
        assert np.array_equal(idx_mask, e2 != 0), f'bin {b}: stored idx_ differs from the production mask e2 != 0'
        if b == BINS[0]:
            mask = idx_mask[src] if rot else idx_mask     # driver mask (idx_), = production e2 != 0 (asserted)
        E, alm = ss.to_data_frame(*ss.ks_E_map(e1, e2, NSIDE, LMAX, LMIN), src, LMAX)
        np.save(tmp/f'E_{b}.npy', E)
        for j, m in enumerate(ss.smoothed_maps(alm, NSIDE, LMAX, SCALES)):
            np.save(tmp/f'{b}_{j}.npy', m.astype(dtype))
    return mask


def new_stats(tmp, mask, edges):
    """moments, peaks/minima, MF of the new pipeline in production order."""
    nb = len(BINS)
    combos = ss.combinations(nb)
    pix = np.flatnonzero(mask)
    nbr = ss.neighbour_table(NSIDE, pix)
    geom = ss.minkowski_geometry(mask)
    m2, m3 = {}, {}
    pk, mn, mf = {}, {}, {}
    for j in range(len(SCALES)):
        maps = [np.load(tmp/f'{b}_{j}.npy') for b in BINS]
        mom = ss.moments(maps)
        m2[j], m3[j] = mom[2], mom[3]
        for c in combos:
            f = ss.combined_field(maps, c)
            p, t = ss.local_extrema(f, pix, nbr)
            k = ss.combo_key(c)
            pk[c, j] = np.histogram(p, edges[f'peaks_{k}_{j}'])[0]
            mn[c, j] = np.histogram(t, edges[f'minima_{k}_{j}'])[0]
            _, V0, V1, V2 = ss.minkowski_fast(f, mask, geometry=geom)
            mf[c, j] = np.concatenate([V0, V1, V2])
    S = range(len(SCALES))
    mom2 = np.array([m2[j][i] for i in range(len(m2[0])) for j in S])
    mom3 = np.array([m3[j][i] for i in range(len(m3[0])) for j in S])
    peaks = np.concatenate([pk[c, j] for c in combos for j in S] + [mn[c, j] for c in combos for j in S])
    mink = np.concatenate([mf[c, j] for c in combos for j in S])
    return dict(mom_2=mom2, mom_3=mom3, peaks_minima=peaks, minkowski=mink)


def compare(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = np.abs(a - b)
    rel = d/np.maximum(np.abs(b), 1e-300)
    return dict(n=int(a.size), max_abs=float(d.max()), max_rel=float(rel[np.abs(b) > 0].max()) if np.any(b) else 0.0,
                n_differ=int(np.sum(a != b)), sum_abs_diff=float(d.sum()), sum_ref=float(np.abs(b).sum()))


def main(h5, stats_dir, out_json, full):
    rot = int(Path(h5).name.split('_')[3])
    stem = Path(h5).name.replace('maps_Gower_', '').replace('.h5', '.npy')
    stored = {'moments': np.load(Path(stats_dir)/f'statistics_{stem}', allow_pickle=True).item(),
              'peaks': np.load(Path(stats_dir)/f'statistics_peaks_{stem}', allow_pickle=True).item(),
              'mink': np.load(Path(stats_dir)/f'statistics_minkowski_{stem}', allow_pickle=True).item()}
    edges = np.load(EDGES, allow_pickle=True).item()
    mock = load_h5(h5)
    res, timing = {'h5': h5, 'rot': rot}, {}
    with tempfile.TemporaryDirectory(dir=os.environ.get('LFM_SCRATCH')) as d:
        tmp = Path(d)
        (tmp/'prod').mkdir(); (tmp/'f64').mkdir(); (tmp/'f32').mkdir()
        t0 = time.time()
        P = production('run_measurements_DES_DECADE_peaks')
        _, sm, pmask = P.pre_process_maps(mock, NSIDE, LMIN, LMAX, BINS, SCALES, rot, 0, str(tmp/'prod'))
        timing['production_preprocess'] = time.time() - t0
        t0 = time.time()
        mask = new_maps(mock, rot, tmp/'f64', np.float64)
        timing['new_preprocess'] = time.time() - t0
        new_maps(mock, rot, tmp/'f32', np.float32)
        res['mask_equal'] = bool(np.array_equal(mask, pmask))
        res['E_maps'] = {b: compare(np.load(tmp/'f64'/f'E_{b}.npy')*mask, np.load(tmp/'prod'/f'{b}_E.npy')) for b in BINS}
        res['smoothed'] = {b: compare(np.array([np.load(tmp/'f64'/f'{b}_{j}.npy') for j in range(len(SCALES))]),
                                      np.load(tmp/'prod'/f'{b}_Esm.npy')) for b in BINS}
        t0 = time.time()
        new64 = new_stats(tmp/'f64', mask, edges)
        timing['new_stats_f64'] = time.time() - t0
        new32 = new_stats(tmp/'f32', mask, edges)
        ref = dict(mom_2=stored['moments']['mom_2'], mom_3=stored['moments']['mom_3'],
                   peaks_minima=stored['peaks']['peaks_minima'], minkowski=stored['mink']['minkowski'])
        res['new_vs_stored'] = {k: compare(new64[k], ref[k]) for k in ref}
        res['f32_vs_f64'] = {k: compare(new32[k], new64[k]) for k in ref}
        t0 = time.time()
        pm2, pm3 = P.compute_moments(sm)
        res['production_vs_stored'] = {'mom_2': compare(pm2, ref['mom_2']), 'mom_3': compare(pm3, ref['mom_3'])}
        res['new_vs_production'] = {'mom_2': compare(new64['mom_2'], pm2), 'mom_3': compare(new64['mom_3'], pm3)}
        if full:                              # production extrema / MF functions on the production maps (slow loops)
            nbr = np.load(NEIGHBOURS, allow_pickle=True)
            pk, mn, _, _ = P.compute_peak_minima_histograms(sm, 'E', nbr, edges, mask=pmask)
            pp = np.concatenate([pk[k] for k in pk] + [mn[k] for k in pk])
            M = production('run_measurements_DES_DECADE_minkowski')
            mk = M.compute_minkowski(sm, 'E', n_bins=14, mask=pmask, nu_min=-3.5, nu_max=3.5, fast=True)
            pmf = np.concatenate([mk[k]['DV'] for k in mk])
            res['production_vs_stored'].update(peaks_minima=compare(pp, ref['peaks_minima']),
                                               minkowski=compare(pmf, ref['minkowski']))
            res['new_vs_production'].update(peaks_minima=compare(new64['peaks_minima'], pp),
                                            minkowski=compare(new64['minkowski'], pmf))
        timing['production_stats'] = time.time() - t0
    res['timing_s'] = timing
    Path(out_json).write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], '--full-production' in sys.argv)
