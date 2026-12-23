"""Small deterministic case of the shell partition and the GLASS lensing fields, run by any package version.

    PYTHONPATH=<checkout> python legacy_case.py OUT.json [--partition-method nnls]

With the des_decade_v0.4 checkout (0b34a7a: partition nnls, total-matter lensing, no options) it wrote
legacy_v0.4.json, with the LPoR production head 9084e43 (sc-lpor-batched) legacy_9084e43.json; tests/test_nu_partition_baseline.py reruns it with the current package and the explicit legacy
options (partition_method='nnls', nu_lensing None / omega_m) and requires the same md5 checksums (bit identity).
BLAS runs single-threaded (the nnls weights change in the last bits with the BLAS thread count).
The checksums are specific to the numerical environment (/global/cfs/cdirs/m5099/env/pyccl_env at NERSC); the test
skips the comparison in another environment unless LFM_LEGACY_FIXTURE_STRICT=1.
"""
import hashlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NSIDE = 32


def md5(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def nz_case():
    z = np.linspace(0.0, 3.0, 301)
    nz = np.array([z**2*np.exp(-(z/z0)**1.5) for z0 in (0.3, 0.5, 0.7, 0.9)])
    return z, nz


def camb_pars():
    import camb
    return camb.set_params(H0=67.0, ombh2=0.049*0.67**2, omch2=0.2686*0.67**2, mnu=0.06, num_massive_neutrinos=1,
                           ns=0.96, As=2.1e-9, WantTransfer=True)


def run(partition_method=None, nu_lensing=None):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):        # the nnls partition (scipy/BLAS) rounds differently with the thread count
        return _run(partition_method, nu_lensing)


def _run(partition_method, nu_lensing):
    import healpy as hp
    from LSS_forward_model.cosmology import recover_shell_info
    from LSS_forward_model import maps
    info = recover_shell_info(str(HERE/'z_values_Fiducial_100_big.txt'), max_z=49)
    z, nz = nz_case()
    kw = {} if partition_method is None else dict(partition_method=partition_method)
    nz_shifted, shells, steps, zeff, ngal = maps.apply_nz_shifts_and_build_shells(
        z_rebinned=z, nz_all=nz, dz_values=[0.0]*4, shells_info=info, **kw)
    rng = np.random.default_rng(1234)
    npix = hp.nside2npix(NSIDE)
    density = np.exp(rng.normal(0, 0.3, (len(shells), npix)))
    density = density/density.mean(axis=1, keepdims=True) - 1
    kw = {} if nu_lensing is None else dict(nu_lensing=nu_lensing)
    f = maps.compute_lensing_fields(density, shells, camb_pars(), NSIDE, do_kappa=True, do_shear=True, do_IA=False,
                                    **kw)
    out = dict(ngal=md5(np.asarray(ngal, dtype=np.float64)), zeff=md5(np.asarray(zeff, dtype=np.float64)),
               ngal_sum=float(np.sum(ngal)), n_shells=len(shells))
    for k in sorted(f):
        out[f'fields_{k}'] = md5(np.asarray(f[k]))
    out['kappa_cmb_dmo'] = md5(kappa_cmb_case(maps, info, shells)['dmo'])
    out['default_partition'] = inspect.signature(maps.apply_nz_shifts_and_build_shells).parameters[
        'partition_method'].default if 'partition_method' in inspect.signature(
        maps.apply_nz_shifts_and_build_shells).parameters else 'nnls (no option)'
    return out


def kappa_cmb_case(maps, info, shells, nu_lensing=None):
    """make_kappa_cmb (native z <= 2 Born part + ladder) with synthetic counts per step and a fixed fake ladder, so
    only the package's native-shell selection, Born weights and summation are compared."""
    import healpy as hp
    from LSS_forward_model import coshirex
    steps = np.asarray(info['Step'])[::-1]
    nside = 16
    rng = np.random.default_rng(7)
    counts = {int(s): rng.poisson(50, hp.nside2npix(nside)).astype(np.float64) for s in steps}
    ladder = rng.normal(size=hp.nside2npix(nside))*1e-3
    old_read, old_ladder = maps._read_counts, coshirex.ladder_kappa
    maps._read_counts = lambda path, step: counts[int(step)]
    coshirex.ladder_kappa = lambda *a, **k: ladder.copy()
    try:
        kw = {} if nu_lensing is None else dict(nu_lensing=nu_lensing)
        k, _ = maps.make_kappa_cmb('unused', shells, steps, dict(pars_camb=camb_pars()), nside=nside, seed=1, nproc=2,
                                   **kw)
    finally:
        maps._read_counts, coshirex.ladder_kappa = old_read, old_ladder
    return k


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--partition-method')
    a = ap.parse_args()
    res = run(a.partition_method)
    res['python'] = sys.executable
    Path(a.out).write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1))
