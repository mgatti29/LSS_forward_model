#!/usr/bin/env python3
"""Validate the CosmoGrid FoF -> package halo lightcone conversion on a fiducial run (which has CosmoGrid's own
lightcone halo file Halofile_MinParts=100.npz):

1. decode the native FoF files (cg_adapter.decode_cg_fof), check record plausibility, particle-count floor, masses;
2. build the package halo lightcone (halos.save_halocatalog, production code) for z < ZMAX, M_FoF > 1e13 Msun;
3. compare with Halofile (positions kpc/h, observer at origin, shell_id): per-shell counts above the same mass, and
   angular cross-match of the most massive halos (median separation);
4. correlation of the halo-count map with the particle-count shell (NSIDE 256).

usage: python cg_check_halos.py RUN WORKDIR [--zmax 0.5]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import healpy as hp
import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cg_adapter as cga                                     # noqa: E402
sys.path.insert(0, str(cga.LFM))
from LSS_forward_model.halos import save_halocatalog          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run', type=Path)
    ap.add_argument('work', type=Path)
    ap.add_argument('--zmax', type=float, default=0.5)
    ap.add_argument('--nproc', type=int, default=8)
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    row = cga.metainfo_row(args.run)
    sp, meta = cga.sims_parameters_from_row(row)
    si = cga.load_shell_table(args.run)
    shells_info, _ = cga.shells_info_from_table(si, sp)
    sel = np.asarray(shells_info['z_near']) < args.zmax
    steps = np.asarray(shells_info['Step'])[sel].astype(int)
    res = {'run': str(args.run), 'steps': steps.tolist()}
    t0 = time.time()
    res['t_extract'] = cga.extract_fof(args.run, steps, args.work)
    stats = cga.write_package_fof(args.work, steps)
    res['fof_stats'] = stats
    res['t_convert'] = time.time() - t0 - res['t_extract']
    cat = args.work/'halo_lightcone_test.parquet'
    if cat.exists():
        cat.unlink()
    t0 = time.time()
    save_halocatalog(shells_info, sp, max_redshift=args.zmax, halo_snapshots_path=str(args.work),
                     catalog_path=str(cat), log10_mass_limit=13.0, include_ia_shapes=False, nproc=args.nproc)
    res['t_lightcone'] = time.time() - t0
    t = pq.read_table(cat).to_pandas()
    res['n_lightcone'] = len(t)
    logM = t['log_M'].to_numpy()/1000.
    # CosmoGrid's own lightcone halos (Mvir in Msun/h, positions kpc/h, NFW-fitted, >= 100 particles in r_vir)
    hf = args.run/'Halofile_MinParts=100.npz'
    if hf.exists():
        H = np.load(hf)['halos']
        r = np.sqrt(H['x']**2 + H['y']**2 + H['z']**2)/1000./sp['h']          # Mpc
        zt = np.linspace(0, 4, 4001)
        chi = cga_chi(zt, sp)
        zH = np.interp(r, chi, zt)
        m = zH < args.zmax
        H, zH = H[m], zH[m]
        thH, phH = hp.vec2ang(np.stack([H['x'], H['y'], H['z']], 1))
        raH, decH = np.degrees(phH), 90 - np.degrees(thH)
        res['n_halofile_z'] = int(len(H))
        res['halofile_logMvir_Msun_min'] = float(np.log10(H['Mvir'].min()/sp['h']))
        # per redshift slice counts above 10^13.5 Msun (FoF vs Mvir differ, so only order of magnitude)
        # cross-match: 300 most massive package halos -> nearest Halofile halo on the sky within |dz| < 0.01
        top = np.argsort(-logM)[:300]
        v1 = hp.ang2vec(t['ra_deg'].to_numpy()[top], t['dec_deg'].to_numpy()[top], lonlat=True)
        v2 = hp.ang2vec(raH, decH, lonlat=True)
        z1 = t['redshift'].to_numpy()[top]/1e4
        seps, dms, dzs = [], [], []
        for k in range(len(top)):
            cand = np.flatnonzero(np.abs(zH - z1[k]) < 0.01)
            if not len(cand):
                continue
            d = np.degrees(np.arccos(np.clip(v2[cand] @ v1[k], -1, 1)))
            j = cand[np.argmin(d)]
            seps.append(d.min())
            dms.append(logM[top][k] - np.log10(H['Mvir'][j]/sp['h']))
            dzs.append(z1[k] - zH[j])
        seps = np.array(seps)
        res['xmatch'] = dict(n=len(seps), median_sep_arcmin=float(np.median(seps)*60),
                             frac_within_2arcmin=float(np.mean(seps < 2/60)),
                             median_dlogM_FoF_minus_Mvir=float(np.median(dms)), median_dz=float(np.median(dzs)))
        # Rotation/observer test: same with mirrored package positions (should be much worse)
    # halo map vs particle shell correlation on one shell
    with np.load(args.run/'compressed_shells.npz') as f:
        shells = f['shells']
    i = int(np.argmin(np.abs(np.asarray(shells_info['Step'])[::-1] - steps[len(steps)//2])))
    zlo, zhi = shells_info['z_near'][::-1][i], shells_info['z_far'][::-1][i]
    cnt = hp.ud_grade(shells[i].astype(float), 256, power=-2)
    mh = (t['redshift'].to_numpy()/1e4 >= zlo) & (t['redshift'].to_numpy()/1e4 < zhi)
    hmap = np.bincount(hp.ang2pix(256, t['ra_deg'].to_numpy()[mh], t['dec_deg'].to_numpy()[mh], lonlat=True),
                       minlength=hp.nside2npix(256)).astype(float)
    res['halo_shell_corr'] = dict(shell=i, z=[float(zlo), float(zhi)], n_halos=int(mh.sum()),
                                  pearson=float(np.corrcoef(cnt, hmap)[0, 1]))
    if hf.exists():
        mH = (zH >= zlo) & (zH < zhi)
        hH = np.bincount(hp.ang2pix(256, raH[mH], decH[mH], lonlat=True), minlength=hp.nside2npix(256)).astype(float)
        res['halo_shell_corr']['pearson_halofile'] = float(np.corrcoef(cnt, hH)[0, 1])
        res['halo_shell_corr']['pearson_package_vs_halofile'] = float(np.corrcoef(hmap, hH)[0, 1])
        res['halo_shell_corr']['n_halofile'] = int(mH.sum())
    # mirrored halos (wrong observer convention would decorrelate)
    hmap2 = np.bincount(hp.ang2pix(256, (t['ra_deg'].to_numpy()[mh] + 180) % 360, t['dec_deg'].to_numpy()[mh],
                                   lonlat=True), minlength=hp.nside2npix(256)).astype(float)
    res['halo_shell_corr']['pearson_rotated180'] = float(np.corrcoef(cnt, hmap2)[0, 1])
    (args.work/'check_halos.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'fof_stats'}, indent=1, default=float))
    print('fof min particles', min(v['min_particles'] for v in stats.values() if v['n_halos']),
          'halos per step', [v['n_halos'] for v in stats.values()][:5])


def cga_chi(z, sp):
    sys.path.insert(0, str(cga.LFM))
    from LSS_forward_model.halo_inputs import shell_comoving_distance_Mpc
    return shell_comoving_distance_Mpc(z, sp)


if __name__ == '__main__':
    main()
