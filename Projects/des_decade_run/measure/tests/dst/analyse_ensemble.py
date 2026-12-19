"""Analysis of the validation ensembles of ensemble_dst.py.

1. Gaussian (correlated tomographic) fields: D01 and C01 (and every rotation-averaged imaginary part) must vanish in
   expectation: z = mean / (std / sqrt(N)) per coefficient, compared with N(0, 1).  The other families (nonzero in
   expectation) are shown as a control.
2. Non-Gaussian mocks: detection of D01 / C01 (z of the ensemble mean, includes cosmology variation of the Gower St
   suite), and the variant comparisons in units of the across-simulation scatter sigma (std over the ensemble):
   refine 4 vs 1, full sphere vs row cut (same files), real vs complex (matched labels; different statistics:
   shift / sigma and the across-realisation correlation of matched coefficients).
Writes a JSON summary and prints it.

usage: python analyse_ensemble.py ENSEMBLE_DIR OUT_JSON
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

FAMS = ('P00', 'S1', 'D01', 'D11', 'C01', 'C11')


def load(d, kind, variant, key):
    files = sorted(glob.glob(f'{d}/{kind}_[0-9]*.npz'))
    out, idx = [], []
    for f in files:
        with np.load(f) as z:
            k = f'{variant}/{key}'
            if k in z.files:
                out.append(z[k])
                idx.append(int(Path(f).stem.split('_')[-1]))
    return np.array(out), np.array(idx)


def zstats(x):
    n = x.shape[0]
    sd = x.std(axis=0, ddof=1)
    ok = sd > 0
    if not ok.any():                                   # identically constant (e.g. exactly zero imaginary parts)
        return dict(n_real=int(n), n_coef=0, max_abs_value=float(np.abs(x).max()))
    z = np.zeros(x.shape[1])
    z[ok] = x.mean(axis=0)[ok] / (sd[ok] / np.sqrt(n))
    return dict(n_real=int(n), n_coef=int(ok.sum()), mean_z=float(z[ok].mean()), std_z=float(z[ok].std()),
                frac_abs_z_gt3=float(np.mean(np.abs(z[ok]) > 3)), max_abs_z=float(np.abs(z[ok]).max()),
                chi2_per_dof=float(np.mean(z[ok] ** 2)))


def compare(a, b):
    """a, b: (n, ncoef) matched realisations; shift and noise of a - b in units of the ensemble scatter of b."""
    sig = b.std(axis=0, ddof=1)
    ok = sig > 0
    d = a - b
    shift = np.abs(d.mean(axis=0)[ok]) / sig[ok]
    noise = d.std(axis=0, ddof=1)[ok] / sig[ok]
    ac, bc = a[:, ok] - a[:, ok].mean(0), b[:, ok] - b[:, ok].mean(0)
    corr = (ac * bc).sum(0) / np.sqrt((ac ** 2).sum(0) * (bc ** 2).sum(0))
    q = lambda v: {p: float(np.percentile(v, p)) for p in (50, 90, 99, 100)}
    return dict(n_real=int(a.shape[0]), n_coef=int(ok.sum()), shift_over_sigma=q(shift),
                diff_scatter_over_sigma=q(noise), corr_median=float(np.median(corr)), corr_p10=float(np.percentile(corr, 10)))


def matched(d1, k1, v1, d2, k2, v2, fam):
    a, ia = load(d1, k1, v1, fam)
    b, ib = load(d2, k2, v2, fam)
    common = np.intersect1d(ia, ib)
    if common.size < 5:
        return None
    return a[np.searchsorted(ia, common)], b[np.searchsorted(ib, common)]


def main():
    E, out = sys.argv[1], sys.argv[2]
    R = {}
    # 1. Gaussian
    for grp, variants in (('gauss_r1', ('complex:1', 'real:1')), ('gauss_r4', ('complex:4', 'real:4'))):
        d = f'{E}/{grp}'
        if not Path(d).exists():
            continue
        for v in variants:
            for f in FAMS + ('P00_imag', 'D01_imag', 'C01_imag', 'C11_imag'):
                x, _ = load(d, 'gauss', v, f)
                if x.size:
                    R[f'gauss/{v}/{f}'] = zstats(x)
    # 2. mocks: detection
    for grp, variants in (('mocks_r1', ('complex:1', 'real:1')), ('mocks_r4', ('complex:4', 'real:4'))):
        d = f'{E}/{grp}'
        for v in variants:
            for f in ('D01', 'C01', 'D01_imag', 'C01_imag', 'C11_imag'):
                x, _ = load(d, 'mocks', v, f)
                if x.size:
                    R[f'mocks/{v}/{f}'] = zstats(x)
    # refine 4 vs 1, full vs cut, real vs complex
    for f in FAMS:
        for w in ('complex', 'real'):
            m = matched(f'{E}/mocks_r4', 'mocks', f'{w}:4', f'{E}/mocks_r1', 'mocks', f'{w}:1', f)
            if m:
                R[f'compare/refine4_vs_1/{w}/{f}'] = compare(*m)
            m = matched(f'{E}/mocks_full_{w[0]}', 'mocks', f'{w}:1', f'{E}/mocks_r1', 'mocks', f'{w}:1', f)
            if m:
                R[f'compare/full_vs_cut/{w}/{f}'] = compare(*m)
        m = matched(f'{E}/mocks_r1', 'mocks', 'complex:1', f'{E}/mocks_r1', 'mocks', 'real:1', f)
        if m:
            R[f'compare/complex_vs_real/r1/{f}'] = compare(*m)
    Path(out).write_text(json.dumps(R, indent=1))
    for k, v in R.items():
        print(k, json.dumps(v))


if __name__ == '__main__':
    main()
