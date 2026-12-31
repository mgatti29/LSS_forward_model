#!/usr/bin/env python3
"""Convert Hypatia production DMO kappa spectra (out/<suite>/<run>/dmo_cls_nside1024.npz + _meta.json, written by the
production lensing chain at Hypatia) into nbval_compare inputs out/hyp_<suite>_<run>.npz.  Idempotent: only new or
changed Hypatia files are (re)converted, so new arrivals are picked up by rerunning this script.

What the Hypatia files carry: kappa auto/cross C_l (NSIDE 1024, l <= 3071) of the production lensing source (TF:
'omega_m' total matter; CLASS: 'cb_recnu'), cosmology (production read_sims_params), the 100-shell layout to z = 49,
the n(z) and the per-shell tomographic weights ngal of each survey sample.  What this script adds, reproducing the
production / nbval_measure definitions:
  A        Born coefficients ngal @ unit, unit = maps.compute_lensing_fields(eye(nshell)) with the production CAMB
           geometry of the run (cosmology.read_sims_params: 3 degenerate massive species), all 100 shells
  ngal     checked against glass partition('restrict') of the file's own n(z) on the file's shells
  theory   cosmology: CLASS runs (1 ncdm, deg 3, N_ur 0): masses [m/3]*3, A_s as run;  TF runs (1 massive + N_ur 2.0328,
           catalogue): masses [m], n_ur 2.0328, A_s rescaled so that CAMB sigma8 (this neutrino set-up) equals the run's
           dSigma8 (the TF normalisation); the rescale factor is recorded (sensitivity: A_s as given in the meta)
  nbar     (nGrid / dBoxSize)^3 from the label catalogue (gowerstreet_params.csv)
  noise    Poisson particle noise of the lensing source: TF omega_m x1; CLASS cb_recnu x f_cb^2 (cb particles)
Measurement conventions differ from nbval_measure (production n(z) of the run instead of the frozen nz_nbval_v1;
no z_cut: all 100 shells; l_max of the alm 3071): the output is flagged import='hypatia_production' and
nbval_compare accepts it without the conventions-sha check, using the file's own n(z).
"""
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nbval_config as C                 # noqa: E402
from nbval_conventions import LMAX, ZCUT  # noqa: E402

N_UR_TF = 2.0328
IMPORT_VERSION = 2          # bump when the conversion changes: existing outputs are then regenerated


def camb_prod(c):
    """Production CAMB geometry (cosmology.read_sims_params)."""
    import camb
    p = camb.CAMBparams()
    p.set_cosmology(H0=c['h']*100, ombh2=c['Omega_b']*c['h']**2, omch2=c['Omega_cdm']*c['h']**2, mnu=c['m_nu'],
                    tau=0.06, num_massive_neutrinos=3)
    p.InitPower.set_params(As=c['As'], ns=c['n_s'])
    p.set_dark_energy(w=c['w0'], wa=c['wa'], dark_energy_model='ppf')
    p.WantTransfer = True
    return p


def theory_cosmo(meta, row, relabel=None):
    import camb
    import nbval_theory as T
    c = meta['cosmology']
    conv = meta['nu_lensing_resolution']['convention']
    m = float(c['m_nu'])
    if conv == 'CLASS':
        assert int(row['N_ncdm']) == 1 and float(row['N_ur']) == 0.0, row
        nu = dict(masses=[m/3]*3)
    else:
        assert int(row['N_ncdm']) == 1 and abs(float(row['N_ur']) - N_UR_TF) < 1e-6, row
        nu = dict(masses=[m], n_ur=N_UR_TF)
    Onu = float(c['Omega_nu'])
    tc = dict(h=c['h'], Omega_b=c['Omega_b'], Omega_cb=c['Omega_m'] - Onu, Omega_nu=Onu, Omega_m=c['Omega_m'],
              As=c['As'], n_s=c['n_s'], w0=c['w0'], wa=c['wa'], m_nu=m, nu=nu, convention=conv)
    s8 = camb.get_results(T.camb_params(tc, kmax=10.)).get_sigma8_0()
    tc['sigma8_theory_at_meta_As'] = float(s8)
    if conv == 'TF' and relabel == 'cb':
        # HYPOTHESIS TEST ONLY (not an adopted label): the TF run was normalised so that the linear z=0 sigma_8 of
        # cold matter (cdm+b, CAMB delta_nonu) equals dSigma8; the total-matter sigma_8 is then lower.
        r = camb.get_results(T.camb_params(tc, kmax=10.))
        s8cb = float(r.get_sigmaR(8., hubble_units=True, var1='delta_nonu', var2='delta_nonu')[-1])
        f = (float(c['sigma_8'])/s8cb)**2
        tc['As_meta'] = c['As']
        tc['As'] = c['As']*f
        tc['As_rescale'] = f
        tc['sigma8_label'] = float(c['sigma_8'])
        tc['sigma8_cb_over_tot'] = s8cb/float(s8)
        tc['sigma8_sim'] = float(s8)*np.sqrt(f)        # implied total-matter sigma_8 under the hypothesis
        tc['relabel'] = 'sigma8_cb_hypothesis'
    elif conv == 'TF':
        f = (float(c['sigma_8'])/s8)**2
        tc['As_meta'] = c['As']
        tc['As'] = c['As']*f
        tc['As_rescale'] = f
        tc['sigma8_sim'] = float(c['sigma_8'])
    return tc


def born_A(meta, s, d):
    from LSS_forward_model.maps import build_shell_windows_and_partitions, compute_lensing_fields
    zn, zf = np.asarray(meta['shell_z_near']), np.asarray(meta['shell_z_far'])      # low -> high
    info = dict(Step=np.arange(len(zn))[::-1], z_near=zn[::-1], z_far=zf[::-1])       # recover_shell_info order
    z, nz = d[f'{s}_z'], d[f'{s}_nz']
    shells, _, _, ngal = build_shell_windows_and_partitions(info, z, nz, partition_method=meta['partition_method'])
    ngal_file = d[f'{s}_ngal']
    dev = float(np.max(np.abs(ngal - ngal_file)))
    if dev > 1e-6:
        raise SystemExit(f'{meta["suite"]}/{meta["run"]} {s}: ngal differs from partition of the file n(z) by {dev}')
    unit = compute_lensing_fields(np.eye(len(shells)), shells, camb_prod(meta['cosmology']), 1024,
                                  do_kappa=True, do_shear=False)['kappa']
    return ngal_file @ np.asarray(unit), dev


def convert(npz, cat, outdir, relabel=None):
    mfile = npz.with_name('dmo_cls_nside1024_meta.json')
    meta = json.loads(mfile.read_text())
    if relabel and meta['nu_lensing_resolution']['convention'] != 'TF':
        return None
    name = f'{"hyprl" if relabel else "hyp"}_{meta["suite"]}_{meta["run"]}'
    dst = outdir/f'{name}.npz'
    if dst.exists() and dst.stat().st_mtime > max(npz.stat().st_mtime, mfile.stat().st_mtime):
        try:
            if json.loads(str(np.load(dst)['meta'])).get('import_version') == IMPORT_VERSION:
                return None
        except Exception:
            pass
    d = np.load(npz)
    row = cat[(meta['suite'], meta['run'])]
    tc = theory_cosmo(meta, row, relabel)
    nbar = (float(row['nGrid'])/float(row['dBoxSize']))**3
    assert abs(float(row['dBoxSize']) - meta['cosmology']['dBoxSize Mpc/h']) < 1e-6
    mode = meta['nu_lensing_mode']
    f_cb = float(meta['nu_f_cb']) if mode == 'cb_recnu' else 1.0
    samples = sorted({k.split('_')[0] for k in d.files if k.endswith('_ngal')})
    out_meta = dict(kind='gower', import_='hypatia_production', import_version=IMPORT_VERSION, sim=meta['sim_dir'], nu_mode=mode,
                    nu_resolution=meta['nu_lensing_resolution'], nu=dict(f_cb=f_cb, mode=mode),
                    density_source=dict(layout='pkdgrav', chain='ngp4096', note='Hypatia production delta_1024'),
                    theory_cosmo=tc, nbar=nbar,
                    z_near=[z for z in meta['shell_z_near'] if z < ZCUT],
                    z_far=[zf for zn, zf in zip(meta['shell_z_near'], meta['shell_z_far']) if zn < ZCUT],
                    provenance=dict(site='hypatia', lfm_commit=meta.get('git_hash'), timestamp=meta.get('timestamp'),
                                    source=str(npz)),
                    lfm_release=meta.get('git_hash'), suite=meta['suite'], run=meta['run'],
                    catalogue=dict(cosmo_model=row['cosmo_model'], prescription=row['neutrino_prescription'],
                                   nGrid=row['nGrid'], iSeed=row['iSeed']),
                    conventions_note='Hypatia production C_l: run n(z) (not frozen nz_nbval_v1), all 100 shells to '
                                     'z=49 in the measured C_l (theory: shells z_near < z_cut, dropped weight recorded), alm l_max 3071, '
                                     'NSIDE 1024; A recomputed at NERSC')
    flat = {}
    for s in samples:
        nb = d[f'{s}_ngal'].shape[0]
        cl = np.zeros((nb, nb, LMAX + 1))
        for i in range(nb):
            for j in range(i, nb):
                cl[i, j] = cl[j, i] = d[f'{s}_{i}x{j}'][:LMAX + 1]
        A, dev = born_A(meta, s, d)
        out_meta.setdefault('ngal_check', {})[s] = dev
        # theory grid ends near z = 3.5: drop density shells with z_near >= ZCUT (as nbval_measure); they lens only
        # sources beyond z_cut.  Record the dropped share of sum_j A_aj^2 (upper bound on the C_l fraction).
        keep = np.asarray(meta['shell_z_near']) < ZCUT
        out_meta.setdefault('dropped_A2_fraction', {})[s] = (np.sum(A[:, ~keep]**2, 1)/np.sum(A**2, 1)).tolist()
        A = A[:, keep]
        flat.update({f'{s}__cl_tot': cl, f'{s}__A': A, f'{s}__ngal': d[f'{s}_ngal'], f'{s}__nz_z': d[f'{s}_z'],
                     f'{s}__nz': d[f'{s}_nz']})
    flat['meta'] = json.dumps(out_meta, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    tmp = dst.with_suffix('.tmp.npz')
    np.savez(tmp, **flat)
    tmp.replace(dst)
    return name, tc.get('As_rescale'), out_meta['ngal_check']


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--relabel', choices=['cb'], default=None,
                    help='hypothesis test: TF theory at sigma8_cb = dSigma8, written as out/hyprl_<suite>_<run>.npz')
    a = ap.parse_args()
    cfg = C.load()
    C.setup_paths(cfg)
    od = Path(C.need(cfg, 'workdir'))/'out'
    cat = {(r['suite'], r['run']): r for r in csv.DictReader(open(C.need(cfg, 'params_csv')))}
    files = sorted(Path(p) for p in glob.glob(str(od/'runs*'/'run*'/'dmo_cls_nside1024.npz')))
    print(len(files), 'Hypatia files')
    for f in files:
        r = convert(f, cat, od, a.relabel)
        if r:
            print('converted', *r, flush=True)


if __name__ == '__main__':
    main()
