"""Validation of directional_st.DirectionalCrossST.

usage: python validate_dst.py small [--backend numpy|jax] [--refine 1]
         low resolution (NSIDE 128, lmax 255, J_min 3): (1) P00, S1, C01, C11 against Megan's two-field
         ScatterTransform.from_alm for every ordered bin pair, (2) raw-moment identity of the D11 diagonal,
         (3) reduced coefficient counts, (4) exactness of the exchange identities.
       python validate_dst.py compare <a.npz> <b.npz>
         maximum relative differences of the raw families of two saved runs (GPU vs CPU).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from LSS_forward_model import summary_statistics_gpu as D  # noqa: E402


def small(args):
    import healpy as hp
    if args.backend == 'jax':
        import jax
        jax.config.update('jax_enable_x64', True)
    nside, lmax, jmin, nf = 128, 255, 3, 4
    rng = np.random.default_rng(1)
    ell = np.arange(lmax + 1)
    cl = np.zeros(lmax + 1)
    cl[2:] = 1.0 / (ell[2:] * (ell[2:] + 1.0))
    # correlated, mildly non-Gaussian fields (lognormal-like), zero outside a cap mask
    g = [hp.synfast(cl, nside, lmax=lmax) for _ in range(2)]
    th, ph = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    mask = (th > np.radians(60)) & (th < np.radians(140))
    maps = []
    for a in range(nf):
        x = (1 - 0.25 * a) * g[0] + 0.25 * a * g[1]
        x = np.exp(x / x.std()) - np.exp(0.5)
        maps.append(np.where(mask, x, 0.0))
    alms = np.array([hp.map2alm(m, lmax=lmax, iter=3) for m in maps])
    ok = True

    def rel(x, y):
        x, y = np.asarray(x), np.asarray(y)
        return float(np.max(np.abs(x - y)) / max(np.max(np.abs(y)), 1e-300))

    # Megan's transform (with her refined modulus when refine > 1), independent of DirectionalCrossST
    H = D._import_somapy()
    ref = H.ScatterTransform(lmax, N=3, J_min=jmin, mask=mask, cut=True, backend=args.backend, jit=False)
    if args.refine > 1:
        import run_st_DES_crossbin_ducc_refined as R
        R.attach_refinement(ref, args.refine, H)
    raws = {}
    for wav in ('real', 'complex'):
        est = D.DirectionalCrossST(mask, lmax=lmax, J_min=jmin, wavelet=wav, cut=True, refine=args.refine,
                                   backend=args.backend)
        raw = raws[wav] = est.raw(alms)
        nj, nd = est.nj, est.ndir
        print(f'--- {wav} wavelets')
        unb = est._raw_unbatched(est.xp.asarray(alms, dtype=est.xp.complex128))
        eb = max(rel(raw[f], np.asarray(unb[f])) for f in D.FAMILIES)
        print(f'batched vs unbatched (one synthesis per map) raw, max rel over families: {eb:.1e}')
        ok &= eb < 1e-12
        if wav == 'real':
            worst = dict(P00=0, S1=0, C01=0, C11=0)
            for a in range(nf):
                for b in range(nf):
                    mean, var, S1, P00, C01, C11 = [np.asarray(v) for v in ref._stats(
                        ref.xp.asarray(alms[a]), ref.xp.asarray(alms[b]))]
                    worst['P00'] = max(worst['P00'], rel(raw['P00'][a, b].reshape(-1), P00))
                    if a != b:
                        worst['S1'] = max(worst['S1'], rel(raw['S1'][a].reshape(-1), S1[0]),
                                          rel(raw['S1'][b].reshape(-1), S1[1]))
                    c01, c11 = [], []
                    for i1 in range(nj - 1):
                        c01.append(np.transpose(raw['C01'][a, b, i1, i1 + 1:], (0, 2, 1)).reshape(-1))
                        c11.append(np.transpose(raw['C11'][a, b, i1, i1 + 1:, i1 + 1:, :, :, :],
                                                (0, 1, 3, 4, 2)).reshape(-1))
                    worst['C01'] = max(worst['C01'], rel(np.concatenate(c01), C01))
                    worst['C11'] = max(worst['C11'], rel(np.concatenate(c11), C11))
            print('max rel. difference to Megan from_alm(a, b):', {k: f'{v:.1e}' for k, v in worst.items()})
            ok &= all(v < 1e-10 for v in worst.values())
        else:
            for j in est.scales:
                e = rel(np.real(est.wavelet(alms[0], lmax, j)), D.DirectionalCrossST.wavelet(
                    est_real, alms[0], lmax, j))
                ok &= e < 1e-13
            print(f'Re(complex W) = real W (rel.): {e:.1e}')
        if wav == 'real':
            est_real = est
        # D11 diagonal: raw moment <|W|^2> = Re P00 exactly
        d = np.array([[[raw['D11'][a, j, g, a, j, g] + raw['S1'][a, j, g] ** 2 - np.real(raw['P00'][a, a, j, g])
                        for g in range(nd)] for j in range(nj)] for a in range(nf)])
        e = np.max(np.abs(d)) / np.max(np.abs(raw['P00']))
        print(f'D11 diagonal + S1^2 - P00 (rel.): {e:.2e}')
        ok &= e < 1e-12
        var_g = raw['S1'].var(axis=2)
        print('orientation scatter var_g(S1_g) / S1bar^2 (median over a, j):',
              f"{np.median(var_g / raw['S1'].mean(axis=2) ** 2):.2e}")
        # exchange identities (conjugate for complex)
        e11 = rel(raw['D11'], np.transpose(raw['D11'], (3, 4, 5, 0, 1, 2)))
        c = raw['C11']
        eC = rel(c, np.conj(np.transpose(c, (1, 0, 2, 4, 3, 5, 7, 6))))
        eP = rel(raw['P00'], np.conj(np.transpose(raw['P00'], (1, 0, 2, 3))))
        print(f'exchange identities (rel.): P00 {eP:.1e}  D11 {e11:.1e}  C11 {eC:.1e}')
        ok &= max(e11, eC, eP) < 1e-12
        if wav == 'complex':
            im = D.reduce_imag(raw)
            re = D.reduce(raw, level='iso')
            print('|Im| / |Re| of rotation-averaged coefficients (max over each family; one realisation):',
                  {f: f'{np.abs(im[f]).max() / np.abs(re[f]).max():.1e}' for f in D.COMPLEX_FAMILIES})
    raw = raws['complex']
    for level in ('iso_parity', 'iso', 'none'):
        red = D.reduce(raw, level=level)
        n = {f: red[f].size for f in D.FAMILIES}
        print(level, n, 'total', sum(n.values()))
    # production counts (nf 4, nj 6, nd 5)
    n6 = {f: D.reduction_table(f, 4, 6, 5, 'iso_parity')[3] for f in D.FAMILIES}
    print('production (4 bins, 6 scales, iso_parity):', n6, 'total', sum(n6.values()))
    print('PASS' if ok else 'FAIL')
    return ok


def compare(args):
    a, b = np.load(args.a), np.load(args.b)
    for f in D.FAMILIES:
        x, y = a[f], b[f]
        print(f'{f}: max |a-b| / max|b| = {np.max(np.abs(x - y)) / np.max(np.abs(y)):.2e}   '
              f'median elementwise rel = {np.median(np.abs(x - y) / (np.abs(y) + 1e-300)):.2e}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('small')
    s.add_argument('--backend', default='numpy')
    s.add_argument('--refine', type=int, default=1)
    c = sub.add_parser('compare')
    c.add_argument('a')
    c.add_argument('b')
    args = p.parse_args()
    sys.exit(0 if (small(args) if args.mode == 'small' else compare(args) or True) else 1)
