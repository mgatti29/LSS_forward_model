#!/usr/bin/env python3
"""Build the fixed configuration products of the measurement from a calibration pass (measure_mocks.py --stats
reference) on near-fiducial simulations:

  <OUT>/<SET>_pdf_norm.npz        mean_<combo>_<j>, rms_<combo>_<j>: fiducial normalisation of the PDF,
                                  x = (kappa - mean)/rms, per sample, tomographic combination and smoothing scale
  <OUT>/<SET>_extrema_edges.npz   peaks_<combo>_<j>, minima_<combo>_<j>: fixed bin edges (historical algorithm and
                                  number of bins), separately for peaks and minima, per combination and scale
  <OUT>/provenance.json           calibration tasks, their cosmologies, algorithm settings, code version, and the
                                  fraction of calibration extrema / pixels outside the frozen ranges

Fiducial normalisation: mean = average over the calibration maps of the mask-pixel mean, rms = sqrt(average of the
mask-pixel variance) (pooled over simulations, IA models, baryon draws and rotations).  Extrema edges:
LSS_forward_model.summary_statistics.pooled_extrema_edges, i.e. the production widest-equal-width-window algorithm on
the pooled heights with >= MIN_PER_MAP extrema per bin per map on average.  The window search grid is finer than
the historical one (fine_factor 50 instead of 5): with many maps the pooled [min, max] is set by rare extreme
extrema and a 70-cell grid snaps the window edges so coarsely that 1-2% (up to 12%) of the calibration extrema
fall outside; with 50 it is 0.2-0.3% (max 0.5%) on runsW/run050 (16 maps), the irreducible tail of bins with
fewer than 100 extrema per map.  The same files are then applied
unchanged to every simulation and to the data (config/measure.json: sets.<SET>.pdf_norm / peak_edges).

usage: build_reference.py OUT_DIR ROOT [ROOT ...] [--sets DESY6 BFD SGC NGC] [--nbins 14] [--min-per-map 100]
  ROOT: measure_mocks.py --out directory of the calibration pass (<ROOT>/<suite>/<run>/reference_*.npz).
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from LSS_forward_model import summary_statistics as ss

HERE = Path(__file__).resolve().parent
KEY = re.compile(r'^(?P<set>[^/]+)/(?P<kind>mean|var|npix|qstep|peaks|minima)_(?P<combo>[\d_]+)_(?P<j>\d+)$')


def reference_files(root):
    root = Path(root)
    files = sorted(root.glob('reference_*.npz')) or sorted(root.glob('*/*/reference_*.npz'))
    if not files:
        sys.exit(f'no reference_*.npz in {root} or {root}/<suite>/<run>/')
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('roots', nargs='+')
    ap.add_argument('--sets', nargs='+', default=['DESY6', 'BFD', 'SGC', 'NGC'])
    ap.add_argument('--nbins', type=int, default=14, help='extrema bins (historical: 14)')
    ap.add_argument('--min-per-map', type=int, default=100, help='extrema per bin per map on average (historical: 100 on one map)')
    ap.add_argument('--fine-factor', type=int, default=50,
                    help='search-grid sub-bins per bin (historical single map: 5; pooled maps: 50, see module doc)')
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f'{out} exists and is not empty: products are frozen, write a new version directory')

    files = [f for r in args.roots for f in reference_files(r)]
    nfine = args.nbins*args.fine_factor

    def extrema(z, k):
        q = float(z[k.replace(f"/{KEY.match(k)['kind']}_", '/qstep_')])
        return z[k].astype(np.float64)*q

    # pass 1: normalisation inputs, extrema ranges, task list
    mean, var, lo, hi, qhash, mhash, tasks, used = defaultdict(list), defaultdict(list), {}, {}, {}, {}, [], []
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            meta = json.loads(str(z['meta/json']))
            have = {s for s in args.sets if f'{s}/reference/config_hash' in z.files}
            if have != set(args.sets):
                print(f'skip {f}: sets {sorted(set(args.sets) - have)} missing')
                continue
            for s in args.sets:                     # one measurement definition (maps, fields) for all tasks
                h = str(z[f'{s}/reference/config_hash'])
                if qhash.setdefault(s, h) != h:
                    sys.exit(f'{f}: {s} calibration measured with another configuration')
                m_ = str(z[f'{s}/reference/maps_hash']) if f'{s}/reference/maps_hash' in z.files else None
                if mhash.setdefault(s, m_) != m_:
                    sys.exit(f'{f}: {s} calibration maps made with another map definition')
            for k in z.files:
                m = KEY.match(k)
                if not m or m['set'] not in args.sets:
                    continue
                key = (m['set'], m['combo'], int(m['j']))
                if m['kind'] == 'mean':
                    mean[key].append(float(z[k]))
                elif m['kind'] == 'var':
                    var[key].append(float(z[k]))
                elif m['kind'] in ('peaks', 'minima'):
                    h = extrema(z, k)
                    kk = key + (m['kind'],)
                    lo[kk] = min(lo.get(kk, np.inf), h.min())
                    hi[kk] = max(hi.get(kk, -np.inf), h.max())
            cosmo = {p: float(z[f'params/{args.sets[0]}/{p}']) for p in ('Omega_m', 'sigma_8', 'w0', 'wa', 'h', 'n_s')
                     if f'params/{args.sets[0]}/{p}' in z.files}
            tasks.append(dict(file=str(f), sim_id=meta['sim_id'], model=meta['model'], baryon=meta['baryon'],
                              rotation=meta['rotation'], cosmology=cosmo))
            used.append(f)
    if not tasks:
        sys.exit('no complete calibration task')
    if len({(t['sim_id'], t['model'], t['baryon'], t['rotation']) for t in tasks}) != len(tasks):
        sys.exit('duplicate calibration tasks among the roots')
    n_maps = len(tasks)
    sims = sorted({t['sim_id'] for t in tasks})
    print(f'{n_maps} calibration maps from {len(sims)} simulations')

    # pass 2: fine histograms on the pooled [min, max] of every (set, combination, scale, kind)
    fine = {k: np.linspace(lo[k], hi[k], nfine + 1) for k in lo}
    counts = {k: np.zeros(nfine, np.int64) for k in lo}
    for f in used:
        with np.load(f, allow_pickle=False) as z:
            for k in z.files:
                m = KEY.match(k)
                if m and m['set'] in args.sets and m['kind'] in ('peaks', 'minima'):
                    kk = (m['set'], m['combo'], int(m['j']), m['kind'])
                    counts[kk] += np.histogram(extrema(z, k), bins=fine[kk])[0]

    out.mkdir(parents=True, exist_ok=True)
    diag = {}
    for s in args.sets:
        norm, edges, d = {}, {}, {}
        for (_, c, j) in sorted(k for k in mean if k[0] == s):
            if len(mean[s, c, j]) != n_maps or len(var[s, c, j]) != n_maps:
                sys.exit(f'{s} combo {c} scale {j}: present in {len(mean[s, c, j])} of {n_maps} maps')
            norm[f'mean_{c}_{j}'] = np.float64(np.mean(mean[s, c, j]))
            norm[f'rms_{c}_{j}'] = np.float64(np.sqrt(np.mean(var[s, c, j])))
            d[f'rms_scatter_{c}_{j}'] = float(np.std(np.sqrt(var[s, c, j]))/norm[f'rms_{c}_{j}'])
            for kind in ('peaks', 'minima'):
                kk = (s, c, j, kind)
                e = ss.edges_from_fine_counts(fine[kk], counts[kk], args.nbins, args.min_per_map*n_maps, args.fine_factor)
                edges[f'{kind}_{c}_{j}'] = e
                centre = 0.5*(fine[kk][1:] + fine[kk][:-1])
                d[f'{kind}_outside_{c}_{j}'] = float(1 - counts[kk][(centre > e[0]) & (centre < e[-1])].sum()/counts[kk].sum())
        np.savez(out/f'{s}_pdf_norm.npz', **norm)
        np.savez(out/f'{s}_extrema_edges.npz', **edges)
        outside = [v for k, v in d.items() if '_outside_' in k]
        diag[s] = dict(n_keys_pdf=len(norm)//2, n_keys_edges=len(edges), extrema_outside_mean=float(np.mean(outside)),
                       extrema_outside_max=float(np.max(outside)), detail=d)
        print(f'{s}: {len(norm)//2} normalisations, {len(edges)} edge arrays; calibration extrema outside the '
              f'edges: mean {np.mean(outside):.4f}, max {np.max(outside):.4f}')

    try:
        git = subprocess.run(['git', '-C', str(HERE), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    except OSError:
        git = None
    prov = dict(date=time.strftime('%Y-%m-%d %H:%M:%S'), code_git=git, sets=args.sets, n_maps=n_maps,
                simulations=sims, measurement_config_hash=qhash,
                maps_hash=mhash, maps_definition=meta['config']['maps'],
                algorithm=dict(pdf_norm='mean = average mask mean, rms = sqrt(average mask variance) over the maps',
                               extrema='summary_statistics.pooled_extrema_edges', nbins=args.nbins,
                               min_per_map=args.min_per_map, fine_factor=args.fine_factor,
                               height_quantisation='int16 x 1e-3 map rms'),
                files={p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(out.glob('*.npz'))},
                diagnostics=diag, tasks=tasks)
    (out/'provenance.json').write_text(json.dumps(prov, indent=1) + '\n')
    print(f'products in {out}')


if __name__ == '__main__':
    main()
