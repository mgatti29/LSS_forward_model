#!/usr/bin/env python3
"""Gower St cosmologies used/designed for the DES/DECADE campaign, collected read-only:

* lcdm_production: the 800 LCDM simulations of the measured CESGA archive (runsW + runsX; the actual production
  manifest of the des_decade_lcdm_cpu campaign, manifest.json 'simulations'), parameters from params/DESY6/* of
  stats_halo_b0_r0.npz (cosmology as read by the package: CLASS background + CAMB sigma8 from A_s).
* wcdm_design_proxy: GowerSt2 runsU + runsV nbodykit_cosmology.txt on NERSC (small-box copies of the Gower wCDM
  design; the Hypatia wCDM production manifests are not at NERSC).
* w0wa_design: Projects/RR2_hypatia/runs3A_cosmology_comparison.csv (runs3A).

Output: reports/coverage/gower_params.npz (one structured table per set).
"""
import csv
import glob
import json
import re
from pathlib import Path

import numpy as np

ARCH = Path('/global/cfs/cdirs/m5099/des_decade_run_outputs/measurements/lcdm/cpu/extracted')
OUT = Path(__file__).resolve().parent/'reports'/'coverage'
DATA = Path('/pscratch/sd/m/mgatti/cosmogrid_aux/reports_data/coverage')   # binary products off the home quota
KEYS = ['Omega_m', 'sigma_8', 'h', 'n_s', 'Omega_b', 'w0', 'wa', 'm_nu']


def lcdm_production():
    man = json.loads((ARCH/'manifest.json').read_text())
    rows, names = [], []
    for s in man['simulations']:
        f = ARCH/s/'stats_halo_b0_r0.npz'
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        rows.append([float(z[f'params/DESY6/{k}']) for k in KEYS])
        names.append(s)
    return np.array(rows), names


def nbodykit(path):
    txt = Path(path).read_text()
    v = dict(re.findall(r'^\s*([A-Za-z0-9_]+)\s*=\s*(.+?)\s*$', txt, re.M))
    mnu = float(v['m_ncdm'].strip('[]').split(',')[0]) if 'm_ncdm' in v else 0.0
    return [float(v['Omega0_m']), float(v['sigma8']), float(v['h']), float(v['n_s']), float(v['Omega_b']),
            float(v.get('w0_fld', -1)), float(v.get('wa_fld', 0)), mnu]


def wcdm_proxy():
    rows, names = [], []
    for suite in ('runsU', 'runsV'):
        for d in sorted(glob.glob(f'/global/cfs/cdirs/m5099/GowerSt2/{suite}/run[0-9]*')):
            f = Path(d)/'nbodykit_cosmology.txt'
            if f.exists():
                try:
                    rows.append(nbodykit(f))
                    names.append(f'{suite}/{Path(d).name}')
                except Exception:
                    pass
    return np.array(rows), names


def runs3a():
    rows, names = [], []
    with open('/global/u2/m/mgatti/LSS_forward_model/Projects/RR2_hypatia/runs3A_cosmology_comparison.csv') as fh:
        for r in csv.DictReader(fh):
            rows.append([float(r['Omega0_m']), float(r['sigma8']), float(r['h']), float(r['n_s']), float(r['Omega_b']),
                         float(r['w0_fld']), float(r['wa_fld']), float(r['mnu'].strip('[]').split(',')[0])])
            names.append('runs3A/' + r['run'])
    return np.array(rows), names


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, fn in (('lcdm_production', lcdm_production), ('wcdm_design_proxy', wcdm_proxy), ('w0wa_design', runs3a)):
        a, n = fn()
        out[name] = a
        out[name + '_names'] = np.array(n)
        print(name, a.shape, {k: (round(float(a[:, i].min()), 4), round(float(a[:, i].max()), 4))
                              for i, k in enumerate(KEYS)})
    out['keys'] = np.array(KEYS)
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez(DATA/'gower_params.npz', **out)


if __name__ == '__main__':
    main()
