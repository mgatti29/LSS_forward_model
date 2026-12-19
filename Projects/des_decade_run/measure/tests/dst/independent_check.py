"""Independent CPU check of directional_st (real and complex wavelets) with ducc0.totalconvolve.

The directional convolutions are recomputed with ducc0.totalconvolve.Interpolator (sky alm x beam alm evaluated at
(theta, phi, psi) = pixel centres and wavelet directions), which shares no code with somapy or directional_st:
  1. W_e and W_o of every scale at the pixel centres of the native and finer grids, compared with
     DirectionalCrossST.wavelet after fitting one global scale per kernel and the sign of psi (conventions);
  2. the second layer V = Psi_{j1} * |W_{j2}| from the moduli (pixell analysis, then totalconvolve);
  3. all six families by explicit loops over (a, b, j, g, ...) from these maps, compared with .raw().
usage: python independent_check.py [--lmax 127] [--jmin 3] [--mask 1]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from LSS_forward_model import summary_statistics_gpu as D  # noqa: E402


def nalm(lmax, mmax):
    return sum(lmax + 1 - m for m in range(mmax + 1))


def idx(lmax, l, m):
    return m * (2 * lmax + 1 - m) // 2 + l


def main():
    import ducc0
    import healpy as hp
    from pixell import enmap
    p = argparse.ArgumentParser()
    p.add_argument('--lmax', type=int, default=127)
    p.add_argument('--jmin', type=int, default=3)
    p.add_argument('--mask', type=int, default=1)
    a = p.parse_args()
    lmax, L, nf = a.lmax, a.lmax + 1, 3
    rng = np.random.default_rng(3)
    nside = 64
    ell = np.arange(L)
    cl = np.zeros(L)
    cl[2:] = 1.0 / ell[2:] ** 1.5
    th, ph = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    mask = (th > 0.6) & (th < 2.3) if a.mask else np.ones(th.size, bool)
    g = [hp.synfast(cl, nside, lmax=lmax) for _ in range(2)]
    maps = [np.where(mask, np.exp((1 - .4 * k) * g[0] + .4 * k * g[1]) - 1, 0.) for k in range(nf)]
    alms = np.array([hp.map2alm(m, lmax=lmax, iter=3) for m in maps])

    worst = {}
    for wav in ('real', 'complex'):
        est = D.DirectionalCrossST(mask, lmax=lmax, J_min=a.jmin, wavelet=wav, cut=False, backend='numpy')
        st, S, nd = est.st, est.scales, est.ndir
        H = est.H
        psi_e = H._directional_filters(L, 3)                     # (J+1, L, 3)
        kk = H._k_lam(L)
        kap = np.sqrt(np.clip(kk[1:] - kk[:-1], 0, None)) * np.sqrt((2 * ell + 1) / 8.0) / np.pi
        so = D.odd_profile(L)
        gam = 2 * np.pi * np.arange(nd) / nd

        def beam(j, part, conv, phase=1.0):
            kmax = 2 if part == 'e' else 3
            b = np.zeros(nalm(lmax, kmax), complex)
            for n in ((0, 2) if part == 'e' else (1, 3)):
                prof = psi_e[j, :, n] if part == 'e' else kap[j] * so[:, n]
                fac = np.sqrt(4 * np.pi / (2 * ell + 1)) if conv else 1.0
                for l in range(n, L):
                    b[idx(lmax, l, n)] = prof[l] * (fac[l] if conv else 1.0) * (phase if part == 'o' else 1.0)
            return b, kmax

        def tc(alm_sky, j, part, ptg, conv, phase=1.0):
            b, kmax = beam(j, part, conv, phase)
            I = ducc0.totalconvolve.Interpolator(alm_sky[None], b[None], False, lmax, kmax, epsilon=3e-11,
                                                 ofactor=2.0, nthreads=8)
            return I.interpol(ptg)[0]

        def ptgs(Lt, sgn):
            shape, wcs = st.geoms[Lt]
            dec, ra = enmap.posmap(shape, wcs)
            t, f = (np.pi / 2 - dec).ravel(), np.mod(ra.ravel(), 2 * np.pi)
            return [np.stack([t, f, np.full(t.size, np.mod(sgn * gg, 2 * np.pi))], 1) for gg in gam]

        # 1. fit conventions on field 0, scale S[2], then check every scale/field/grid with them fixed
        jt = S[2]
        Wm = est.wavelet(alms[0], lmax, jt)
        best = None
        for conv in (0, 1):
            for sgn in (1, -1):
                P = ptgs(st.Lj[jt], sgn)
                te = np.array([tc(alms[0], jt, 'e', P[k], conv) for k in range(nd)])
                ce = np.vdot(te.ravel(), np.real(Wm).ravel()) / np.vdot(te.ravel(), te.ravel())
                r = np.abs(ce * te - np.real(Wm).reshape(nd, -1)).max() / np.abs(np.real(Wm)).max()
                if best is None or r < best[0]:
                    best = (r, conv, sgn, ce)
        _, conv, sgn, ce = best
        co, ph = None, 1.0
        if wav == 'complex':
            P = ptgs(st.Lj[jt], sgn)
            fits = []
            for ph_ in (1.0, 1j):
                to = np.array([tc(alms[0], jt, 'o', P[k], conv, ph_) for k in range(nd)])
                c_ = np.vdot(to.ravel(), np.imag(Wm).ravel()) / np.vdot(to.ravel(), to.ravel())
                r_ = np.abs(c_.real * to - np.imag(Wm).reshape(nd, -1)).max() / np.abs(np.imag(Wm)).max()
                fits.append((r_, ph_, c_))
                print(f'[complex] odd beam coefficients x {ph_}: scale {c_.real:+.6f}, max rel. residual {r_:.1e}')
            _, ph, co = min(fits, key=lambda x: x[0])
        print(f'[{wav}] conventions: beam x sqrt(4pi/(2l+1)): {bool(conv)}, psi = {sgn:+d} gamma, '
              f'even scale {ce.real:+.6f}' + (f', odd scale {co.real:+.6f} (ratio {co.real / ce.real:+.6f})'
                                                if co is not None else ''))

        def W_tc(alm_sky, lmax_sky, j, Lt):
            if lmax_sky != lmax:                                 # modulus alm of a lower lmax: zero-pad
                full = np.zeros(nalm(lmax, lmax), complex)
                for m in range(lmax_sky + 1):
                    full[idx(lmax, m, m):idx(lmax, lmax_sky, m) + 1] = alm_sky[idx(lmax_sky, m, m):idx(lmax_sky, lmax_sky, m) + 1]
                alm_sky = full
            P = ptgs(Lt, sgn)
            shape = st.geoms[Lt][0]
            out = np.array([ce.real * tc(alm_sky, j, 'e', P[k], conv) for k in range(nd)])
            if wav == 'complex':
                out = out + 1j * np.array([co.real * tc(alm_sky, j, 'o', P[k], conv, ph) for k in range(nd)])
            return out.reshape((nd,) + tuple(shape))

        # first layer, native and finer grids
        Wt = [{j: W_tc(alms[x], lmax, j, st.Lj[j]) for j in S} for x in range(nf)]
        e1 = max(np.abs(Wt[x][j] - est.wavelet(alms[x], lmax, j)).max() / np.abs(Wt[x][j]).max()
                 for x in range(nf) for j in S)
        e1b = max(np.abs(W_tc(alms[x], lmax, j, Lt) - est.wavelet(alms[x], lmax, j, Lt)).max()
                  / np.abs(Wt[x][j]).max() for x in range(nf) for j in S for Lt in est.grids if Lt > st.Lj[j])
        # second layer from the moduli
        M = [{j2: [st.analysis(np.abs(Wt[x][j2][gg]), j2) for gg in range(nd)] for j2 in S[1:]} for x in range(nf)]
        Vt = [{(j1, j2): np.array([W_tc(M[x][j2][g2], st.binfos[j2].lmax, j1, st.Lj[j1]) for g2 in range(nd)])
               for j2 in S[1:] for j1 in S if j1 < j2} for x in range(nf)]      # [g2, g1, ny, nx]
        # 3. families by explicit loops
        nj = len(S)
        cdt = complex if wav == 'complex' else float
        R = dict(P00=np.zeros((nf, nf, nj, nd), cdt), S1=np.zeros((nf, nj, nd)),
                 D01=np.zeros((nf, nj, nd, nf, nj, nd), cdt), D11=np.zeros((nf, nj, nd, nf, nj, nd)),
                 C01=np.zeros((nf, nf, nj, nj, nd, nd), cdt), C11=np.zeros((nf, nf, nj, nj, nj, nd, nd, nd), cdt))
        mean = lambda x, Lt: np.sum(st.w[Lt] * x) / st.norm[Lt]
        for x in range(nf):
            for i, j in enumerate(S):
                for gg in range(nd):
                    R['S1'][x, i, gg] = mean(np.abs(Wt[x][j][gg]), st.Lj[j])
                    for y in range(nf):
                        R['P00'][x, y, i, gg] = mean(Wt[x][j][gg] * np.conj(Wt[y][j][gg]), st.Lj[j])
        for x in range(nf):
            for y in range(nf):
                for i, j in enumerate(S):
                    for k, jp in enumerate(S):
                        Lt = max(st.Lj[j], st.Lj[jp])
                        Xa = W_tc(alms[x], lmax, j, Lt)
                        Ub = np.abs(W_tc(alms[y], lmax, jp, Lt))
                        for g1 in range(nd):
                            for g2 in range(nd):
                                if j <= jp:
                                    R['D01'][x, i, g1, y, k, g2] = mean(Xa[g1] * Ub[g2], Lt) - mean(Xa[g1], Lt) * mean(Ub[g2], Lt)
                                R['D11'][x, i, g1, y, k, g2] = mean(np.abs(Xa[g1]) * Ub[g2], Lt) - mean(np.abs(Xa[g1]), Lt) * mean(Ub[g2], Lt)
                for i1, j1 in enumerate(S):
                    Lt = st.Lj[j1]
                    fac = 4 * np.pi / st.norm[Lt]
                    for i2, j2 in enumerate(S):
                        if j2 <= j1:
                            continue
                        for g1 in range(nd):
                            for g2 in range(nd):
                                R['C01'][x, y, i1, i2, g1, g2] = fac * np.sum(st.w[Lt] * Wt[x][j1][g1] * np.conj(Vt[y][j1, j2][g2, g1]))
                                for i3, j3 in enumerate(S):
                                    if j3 <= j1:
                                        continue
                                    for g3 in range(nd):
                                        R['C11'][x, y, i1, i2, i3, g1, g2, g3] = fac * np.sum(
                                            st.w[Lt] * Vt[x][j1, j2][g2, g1] * np.conj(Vt[y][j1, j3][g3, g1]))
        raw = est.raw(alms)
        print(f'[{wav}] first layer max rel. diff: native {e1:.1e}, finer grids {e1b:.1e}')
        if wav == 'complex':   # analyticity of the independently computed wavelet: plane wave Re Y_{l,l}
            jp_ = S[-2]
            l0 = int(0.6 * st.Lj[jp_])
            apw = np.zeros(nalm(lmax, lmax), complex)
            apw[idx(lmax, l0, l0)] = 1.0
            Wp = W_tc(apw, lmax, jp_, st.Lj[jp_])
            ny = Wp.shape[1]
            env = np.abs(Wp[:, ny // 2 - 1:ny // 2 + 1])
            k0 = int(np.argmax(env.mean(axis=(1, 2))))
            print(f'[complex] independent wavelet, plane wave l={l0} along the equator: envelope modulation '
                  f'std/mean = {env[k0].std() / env[k0].mean():.3f} (strongest direction g={k0}; a real wavelet: ~0.48)')
        for f in D.FAMILIES:
            e = np.abs(raw[f] - R[f]).max() / np.abs(R[f]).max()
            worst[wav, f] = e
            print(f'[{wav}] {f}: max |impl - independent| / max|independent| = {e:.1e}')
    ok = all(v < 1e-7 for v in worst.values())
    print('PASS' if ok else 'FAIL')
    return ok


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
