"""Validation ensembles of the directional cross ST on the GPU (one persistent process).

Realisations:
  mocks     historical Gower St DES Y6 mocks maps_Gower_baryonified_0_0_0_DESY6.h5 (rotation 0 = data frame,
            independent simulations, varying cosmology): production mass map on the CPU (mean shear removed with
            uniform weights, KS E mode 50 <= l <= 2000, healpy iter 3) -> alm zero padded to lmax 2047
  gauss     correlated Gaussian tomographic fields with the mean auto/cross spectra of the E alms of the first
            mock realisations (sign-symmetric: D01, C01 and every imaginary part vanish in expectation)
For every realisation and every estimator variant (wavelet real/complex x refine), the reduced coefficients
(iso_parity), the rotation-only imaginary parts and S1 are stored, one npz per realisation:
OUT/<kind>_<i>.npz with keys <variant>/<FAM>.  Mask: intersection of the four bin footprints of the first mock.

usage: python ensemble_dst.py OUT --kind mocks|gauss --n 100 [--variants complex:1 real:1 complex:4 real:4]
                              [--cut 1] [--pad 0] [--start 0] [--mocks GLOB]
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DEFAULT_GLOB = '/global/cfs/cdirs/m5099/DESY6_mocks/runs[TUVW]/run*/maps_Gower_baryonified_0_0_0_DESY6.h5'
NSIDE, LMAX_KS, LMIN, LMAX = 1024, 2000, 50, 2047


def load_h5(path):
    import h5py
    with h5py.File(path, 'r') as f:
        return {int(k): {s: f[k][s][()] for s in f[k]} for k in f if k.isdigit()}


def pad(alm, lin, lout):
    import healpy as hp
    out = np.zeros(hp.Alm.getsize(lout), complex)
    l, m = hp.Alm.getlm(lin)
    out[hp.Alm.getidx(lout, l, m)] = alm
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('--kind', default='mocks')
    p.add_argument('--n', type=int, default=100)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--variants', nargs='+', default=['complex:1', 'real:1', 'complex:4', 'real:4'])
    p.add_argument('--cut', type=int, default=1)
    p.add_argument('--pad', type=float, default=0.0, help='row padding of the cut geometries [deg]')
    p.add_argument('--mocks', default=DEFAULT_GLOB)
    p.add_argument('--ncl', type=int, default=20, help='mock realisations averaged for the Gaussian spectra')
    a = p.parse_args()
    import jax
    jax.config.update('jax_enable_x64', True)
    import healpy as hp
    from LSS_forward_model import summary_statistics_gpu as D
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(a.mocks))
    t0 = time.time()
    ell = np.arange(LMAX_KS + 1.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        fl = ((ell * (ell + 1.)) / ((ell + 2.) * (ell - 1))) ** 0.5
    fl[:LMIN] = 0.0

    def ks(e1, e2):        # = summary_statistics.ks_E_map (healpy iter 3); rotation 0 files are in the data frame
        return hp.almxfl(hp.map2alm([e1, e1, e2], lmax=LMAX_KS, pol=True)[1], fl)
    npix = 12 * NSIDE ** 2

    def mock_alms(path):
        d = load_h5(path)
        alms, masks = [], []
        for b in range(4):
            x = d[b]
            good = np.isfinite(x['e1']) & np.isfinite(x['e2'])   # production: non-finite pixels zeroed, unmasked
            idx = x['idx_'][good]
            m = np.zeros(npix, bool)
            m[idx] = True
            e = []
            for k in ('e1', 'e2'):
                v = np.zeros(npix)
                v[idx] = x[k][good] - np.mean(x[k][good])
                e.append(v)
            alms.append(pad(ks(e[0], e[1]), LMAX_KS, LMAX))
            masks.append(m)
        return np.array(alms), np.logical_and.reduce(masks)

    alm0, mask = mock_alms(files[0])
    rec = dict(files=files[:a.n], mask_pixels=int(mask.sum()), t_first_mass_map=time.time() - t0)
    if a.kind == 'gauss':
        cl = np.zeros((4, 4, LMAX + 1))
        for f in files[:a.ncl]:
            al = mock_alms(f)[0]
            for i in range(4):
                for j in range(i, 4):
                    cl[i, j] += hp.alm2cl(al[i], al[j]) / a.ncl
        cls = [cl[i, j] for k in range(4) for i, j in zip(range(4 - k), range(k, 4))]   # healpy new=True order
        rec['gauss_spectra_from'] = files[:a.ncl]
        np.save(out / 'gauss_cls.npy', cl)
    ests = {}
    for v in a.variants:
        wav, r = v.split(':')
        t1 = time.time()
        ests[v] = D.DirectionalCrossST(mask, lmax=LMAX, J_min=6, wavelet=wav, cut=bool(a.cut), refine=int(r),
                                         pad=a.pad)
        rec[f'init_{v}'] = time.time() - t1
    (out / f'{a.kind}_meta_{a.start}.json').write_text(json.dumps(rec, indent=1))
    times = {v: [] for v in a.variants}
    for i in range(a.start, a.start + a.n):
        fn = out / f'{a.kind}_{i:04d}.npz'
        if fn.exists():
            continue
        if a.kind == 'gauss':
            np.random.seed(i)                     # synalm uses the global numpy state
            alms = np.array(hp.synalm(cls, lmax=LMAX, new=True))
        else:
            alms = mock_alms(files[i])[0]
        res = {}
        for v, e in ests.items():
            t1 = time.time()
            raw = e.raw(alms)
            times[v].append(time.time() - t1)
            red = D.reduce(raw, level='iso_parity')
            im = D.reduce_imag(raw) if e.complex else {}
            for f in D.FAMILIES:
                res[f'{v}/{f}'] = red[f]
                if f in im:
                    res[f'{v}/{f}_imag'] = im[f]
            res[f'{v}/S1_raw'] = raw['S1']
        np.savez(fn, **res)
        print(i, {v: round(t[-1], 2) for v, t in times.items()}, flush=True)
    for v in a.variants:
        e = ests[v]
        red = D.reduce(e.raw(alms), level='iso_parity')
        np.savez(out / f'labels_{v.replace(":", "_r")}.npz', **{f: red[f + '_labels'] for f in D.FAMILIES})
    rec['times'] = times
    rec['gpu_peak_GiB'] = jax.devices()[0].memory_stats()['peak_bytes_in_use'] / 2**30
    (out / f'{a.kind}_meta_{a.start}.json').write_text(json.dumps(rec, indent=1))


if __name__ == '__main__':
    main()
