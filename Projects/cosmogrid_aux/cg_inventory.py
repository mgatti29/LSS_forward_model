#!/usr/bin/env python3
"""Inventory of the NERSC CosmoGridV1 copy (/global/cfs/cdirs/des/cosmogrid), read-only.

For every simulation listed in CosmoGridV1_metainfo.h5 (simulations/all: grid, fiducial + finite-difference
perturbations, benchmarks) the expected run directory is stat-ed (no recursive search): presence, size and
readability of compressed_shells.npz, baryonified_shells.npz, pkd_halos.tar.gz, param_files.tar.gz, params.yml,
Halofile_MinParts=100.npz, shells_nside=512.npz, pkd_spectra.tar.gz.  Also sizes of the processed/ v11 trees
(top-level only, du -s of a few directories) are NOT computed here (too large); see the report.

usage: python cg_inventory.py [--out reports/inventory]
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np

ROOT = Path('/global/cfs/cdirs/des/cosmogrid')
META = ROOT/'CosmoGridV1_metainfo.h5'
FILES = ['compressed_shells.npz', 'baryonified_shells.npz', 'pkd_halos.tar.gz', 'param_files.tar.gz', 'params.yml',
         'Halofile_MinParts=100.npz', 'shells_nside=512.npz', 'pkd_spectra.tar.gz']


def stat_dir(path):
    row = {}
    try:
        names = {e.name: e for e in os.scandir(path)}
    except OSError as e:
        return {'error': str(e)}
    for f in FILES:
        e = names.get(f)
        if e is None:
            row[f] = None
        else:
            st = e.stat()
            row[f] = [st.st_size, os.access(e.path, os.R_OK)]
    row['n_other'] = len([n for n in names if n not in FILES])
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parent/'reports'/'inventory')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with h5py.File(META, 'r') as h:
        sims = h['simulations/all'][:]
        params = {k: h[f'parameters/{k}'][:] for k in ('grid', 'fiducial', 'benchmark', 'all')}
    paths = [ROOT.parent/p.decode() if not p.decode().startswith('/') else Path(p.decode()) for p in sims['path_sim']]
    # path_sim is 'CosmoGrid/raw/...': the NERSC copy drops the leading 'CosmoGrid/'
    paths = [ROOT/str(p.decode()).split('CosmoGrid/', 1)[1] for p in sims['path_sim']]
    t0 = time.time()
    with ThreadPoolExecutor(32) as ex:
        rows = list(ex.map(stat_dir, paths))
    print(f'stat of {len(paths)} run directories in {time.time() - t0:.0f} s')
    kinds = []
    for s in sims:
        p = s['path_sim'].decode()
        kinds.append('grid' if '/grid/' in p else 'fiducial' if '/fiducial/' in p else 'benchmark')
    summary = {}
    for kind in ('grid', 'fiducial', 'benchmark'):
        idx = [i for i, k in enumerate(kinds) if k == kind]
        d = {'n_runs_metainfo': len(idx), 'n_dirs_missing': sum('error' in rows[i] for i in idx)}
        for f in FILES:
            present = [rows[i][f] for i in idx if 'error' not in rows[i] and rows[i][f] is not None]
            d[f] = dict(n_present=len(present), n_readable=sum(r[1] for r in present),
                        total_TB=float(sum(r[0] for r in present))/1e12,
                        mean_GB=float(np.mean([r[0] for r in present]))/1e9 if present else 0.0,
                        min_GB=float(min([r[0] for r in present]))/1e9 if present else 0.0)
        d['total_TB'] = sum(d[f]['total_TB'] for f in FILES)
        summary[kind] = d
    # per cosmology completeness of the grid (7 runs, all four core files)
    core = ['compressed_shells.npz', 'pkd_halos.tar.gz', 'params.yml', 'param_files.tar.gz']
    by_cosmo = {}
    for i, k in enumerate(kinds):
        if k != 'grid':
            continue
        cosmo = paths[i].parent.name
        ok = 'error' not in rows[i] and all(rows[i][f] is not None and rows[i][f][1] for f in core)
        by_cosmo.setdefault(cosmo, []).append(ok)
    n_complete = {n: sum(sum(v) >= n for v in by_cosmo.values()) for n in range(1, 8)}
    summary['grid_cosmologies'] = dict(n=len(by_cosmo), n_with_at_least_k_complete_runs=n_complete,
                                       n_with_run0_complete=sum(v[0] for v in by_cosmo.values()))
    summary['fiducial_perturbations'] = sorted({paths[i].parent.name for i, k in enumerate(kinds) if k == 'fiducial'})
    summary['benchmarks'] = sorted({paths[i].parent.name for i, k in enumerate(kinds) if k == 'benchmark'})
    summary['params_counts'] = {k: int(len(v)) for k, v in params.items()}
    summary['runtime_s'] = time.time() - t0
    (args.out/'inventory_summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    np.save(Path('/pscratch/sd/m/mgatti/cosmogrid_aux/reports_data/inventory')/'inventory_rows.npy', dict(paths=[str(p) for p in paths], kinds=kinds, rows=rows),
            allow_pickle=True)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
