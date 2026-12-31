#!/usr/bin/env python3
"""High-l (128-512) correlation of the observed source-density reconstruction with survey-property (SP) maps:
noise-matched null, mask/apodisation checks, per-map/per-bin breakdown, and the DES Y6 bin-4 Gaia-star correlation
(2026-12-31, cheap diagnostics; read-only inputs as recon_fig_data.py).

Fields (NSIDE 256, zero-filled, mean-subtracted on the footprint): aft = N/mu - 1 (after NN selection) and dhat (LPO-r).
Normalised cross-spectra r_l = C_l(X,SP)/sqrt(C_l(X,X) C_l(SP,SP)) in the bands 128-192-256-384-512.
Null (noise-matched, replaces the noiseless Gower 'dtrue' null of recon_fig_data.py): NSIM Poisson realisations
  N_sim ~ Poisson(mu (1 + delta_g)) on the same NSIDE-1024 pixels, delta_g = Gower fid1_r0 density at these pixels where
  stored (NGC/SGC), else 0 (DES Y6: shot-noise-only null); aft_sim = N_sim/mu - 1 through the identical pipeline.
  SP maps are fixed, so the null carries the actual mask, SP spectra and shot-noise level.
Mask variants: base (all NSIDE-256 pixels with coverage), full (only pixels fully covered at NSIDE 1024: 16 children),
  apod (base x taper: Gaussian-smoothed (FWHM 2 deg) binary mask mapped linearly from 0.5..1 to 0..1).
Gaia (DES Y6, NSIDE 128 pixel level): r(aft_t, Gaia) raw; partial r after regressing aft on the other 16 SP maps;
  restricted to fully covered NSIDE-128 pixels; r(coverage fraction, Gaia); r with the Poisson null.
Null 'gauss' (cosmic variance included): Gaussian random fields drawn with the pseudo-C_l of the observed dhat map
  (divided by the mean squared weight) on the same footprint; this is the appropriate null at l 128-512, where the
  source density is clustering-dominated (shot noise ~4e-8 vs C_l^gg >~1e-5), so a Poisson-only null underestimates the
  scatter of r_l.  The 'poisson' null keeps one Gower density field fixed: it measures shot noise only.
usage: recon_highl_diag.py S [NSIM] [poisson|gauss] -> recon/highl_<S>[_gauss].json"""
import json
import sys
from pathlib import Path

import healpy as hp
import numpy as np

S = sys.argv[1]
NSIM = int(sys.argv[2]) if len(sys.argv) > 2 else 60
NULL = sys.argv[3] if len(sys.argv) > 3 else 'poisson'   # poisson | gauss
OSR = Path('/pscratch/sd/m/mgatti/sc_noise_unified/exp/osr')
CF = Path('/pscratch/sd/m/mgatti/sc_noise_unified/exp/cf')
PROD = Path('/global/cfs/cdirs/m5099/des_decade_run_outputs/sc_noise_unified/v2/production')
OUT = Path('/pscratch/sd/m/mgatti/sc_appendix_tmp/plan31/recon')
A = 'dr3' if S in ('NGC', 'SGC') else 'geo'
REF = {'DESY6': 'rhat_LPOrW28', 'BFD': 'rhat_LPOrW28', 'NGC': 'rhat_LPOr-WSiLPOrC03W28', 'SGC': 'rhat_LPOr-WSiLPOrC03W28'}[S]
PF = PROD/f'sc_removal_{S}{"_fd03" if S in ("NGC", "SGC") else ""}.npz'
P = np.load(OSR/f'prep_{S}.npz', allow_pickle=True)
R = np.load(CF/S/f'{REF}.npz')
Q = np.load(PF, allow_pickle=True)
if S in ('NGC', 'SGC'):
    F = np.load(OSR/f'dr3_feat_{S}.npz', allow_pickle=True)
    SP, NAMES, IDXU = F['sp'].astype(float), [str(x) for x in F['sp_names']], F['idx_u']
else:
    SP, NAMES, IDXU = P['sp'].astype(float), [str(x).replace('y6_', '').replace('_4096_RING.fits.gz', '')
                                              .replace('_RING_old.fits.gz', '') for x in P['sp_names']], P['idx_u']
N1024, N256, N128 = 1024, 256, 128
BANDS = np.array([128, 192, 256, 384, 512])
ell = np.arange(BANDS[-1] + 1)
rng = np.random.default_rng(20261231)


def parent(idx, nside):
    th, ph = hp.pix2ang(N1024, idx)
    return hp.ang2pix(nside, th, ph)


def band(cl):
    return np.array([cl[(ell >= lo) & (ell < hi)].mean() for lo, hi in zip(BANDS[:-1], BANDS[1:])])


def taper(mask):
    sm = hp.smoothing(mask.astype(float), fwhm=np.radians(2.0), iter=0)
    return np.clip((sm - 0.5)/0.5, 0, 1)*mask


res = {'names': NAMES, 'bands': BANDS.tolist(), 'nsim': NSIM, 'bins': {}}
for t in range(4):
    idx = P[f'idx_{t}']
    N = P[f'N_{t}'].astype(float)
    z = np.load(OSR/f'sel_uni_{S}_{t}_{A}.npz')
    lam = z['lam'].astype(float)
    s = np.exp(z['logs|data|nn|8'].astype(float))
    d = R[f'd_LPOr_0_{t}'].astype(float)
    keep = np.isin(idx, Q[f'idx_{t}'])
    nk = f'dtrue|fid1_r0|{t}'
    dg = P[nk].astype(float)[keep] if nk in P.files else np.zeros(keep.sum())
    idx, N, lam, s, d = idx[keep], N[keep], lam[keep], s[keep], d[keep]
    mu = lam*s
    sp = SP[:, np.searchsorted(IDXU, idx)]
    p256 = parent(idx, N256)
    npix = hp.nside2npix(N256)

    def agg(w):
        return np.bincount(p256, weights=w, minlength=npix)
    c2 = agg(np.ones_like(N))
    g2 = c2 > 0
    m2 = agg(mu)
    masks = {'base': g2.astype(float), 'full': (c2 == 16).astype(float)}
    masks['apod'] = taper(g2)
    spmaps = []
    for v in sp:
        a = np.where(g2, agg(v)/np.where(g2, c2, 1), 0.0)
        spmaps.append(a)

    def prep(field, w):
        """weight w (0..1), mean subtracted with the weight."""
        mm = field*w
        sel = w > 0
        mm[sel] -= np.sum(field[sel]*w[sel]**2)/np.sum(w[sel]**2)*w[sel]
        return mm
    out_t = {}
    for mname, w in masks.items():
        sel = w > 0
        asp, csp = [], []
        for a in spmaps:
            b = np.where(sel, a, 0.0)
            b[sel] = (b[sel] - b[sel].mean())/b[sel].std()
            al = hp.map2alm(b*w, lmax=BANDS[-1], iter=0)
            asp.append(al)
            csp.append(band(hp.alm2cl(al)))

        def rl(field):
            al = hp.map2alm(prep(field, w), lmax=BANDS[-1], iter=0)
            cxx = band(hp.alm2cl(al))
            return np.array([band(hp.alm2cl(al, b))/np.sqrt(cxx*cs) for b, cs in zip(asp, csp)])
        aft = np.where(g2, agg(N)/np.where(g2, m2, 1) - 1, 0.0)
        dh = np.where(g2, agg(mu*d)/np.where(g2, m2, 1), 0.0)
        r_aft, r_dh = rl(aft), rl(dh)
        nsim = NSIM if mname == 'base' else max(20, NSIM//3)
        if NULL == 'poisson':
            nulls = []
            for _ in range(nsim):
                Ns = rng.poisson(mu*np.clip(1 + dg, 0, None)).astype(float)
                nulls.append(rl(np.where(g2, agg(Ns)/np.where(g2, m2, 1) - 1, 0.0)))
        else:                                                       # Gaussian fields with the observed spectrum
            lmx = 3*N256 - 1
            cl = hp.anafast(prep(dh, w), lmax=lmx, iter=0)/np.mean(w**2)
            nulls = []
            for _ in range(nsim):
                gm = hp.synfast(cl, N256, lmax=lmx, pixwin=False)
                nulls.append(rl(np.where(g2, gm, 0.0)))
        nulls = np.array(nulls)                                     # (nsim, maps, bands)
        nm, ns = nulls.mean(0), nulls.std(0, ddof=1)
        rms = lambda x: float(np.sqrt(np.mean(x**2)))
        null_rms = np.array([rms(x) for x in nulls])
        chi = lambda x: float(np.sum(((x - nm)/ns)**2))
        null_chi = np.array([chi(x) for x in nulls])
        out_t[mname] = dict(
            rms_aft=rms(r_aft), rms_dhat=rms(r_dh), null_rms_mean=float(null_rms.mean()), null_rms_std=float(null_rms.std(ddof=1)),
            p_rms_aft=float((np.sum(null_rms >= rms(r_aft)) + 1)/(len(null_rms) + 1)),
            p_rms_dhat=float((np.sum(null_rms >= rms(r_dh)) + 1)/(len(null_rms) + 1)),
            chi2_aft=chi(r_aft), chi2_dhat=chi(r_dh), ndof=int(r_aft.size), null_chi2_mean=float(null_chi.mean()),
            null_chi2_std=float(null_chi.std(ddof=1)),
            p_chi2_aft=float((np.sum(null_chi >= chi(r_aft)) + 1)/(len(null_chi) + 1)),
            p_chi2_dhat=float((np.sum(null_chi >= chi(r_dh)) + 1)/(len(null_chi) + 1)),
            per_map_z_dhat={NAMES[i]: np.round((r_dh[i] - nm[i])/ns[i], 2).tolist() for i in range(len(NAMES))},
            per_map_rms_dhat={NAMES[i]: rms(r_dh[i]) for i in range(len(NAMES))},
            null_std_per_band=np.round(ns.mean(0), 4).tolist(), fsky_weight=float(np.mean(w**2)))
        print(S, t, mname, f"rms aft {out_t[mname]['rms_aft']:.4f} dhat {out_t[mname]['rms_dhat']:.4f} null "
              f"{out_t[mname]['null_rms_mean']:.4f}±{out_t[mname]['null_rms_std']:.4f} chi2 dhat {out_t[mname]['chi2_dhat']:.1f}"
              f"/{r_aft.size} (null {out_t[mname]['null_chi2_mean']:.1f}±{out_t[mname]['null_chi2_std']:.1f}) p {out_t[mname]['p_chi2_dhat']:.3f}",
              flush=True)
    # Gaia (pixel level NSIDE 128), DES Y6 only
    if 'GAIA' in ' '.join(NAMES):
        gi = [i for i, n in enumerate(NAMES) if 'GAIA' in n][0]
        p128 = parent(idx, N128)
        n128 = hp.nside2npix(N128)
        cnt = np.bincount(p128, minlength=n128)
        good = cnt >= 0.5*64
        full = cnt == 64

        def a128(w):
            return np.bincount(p128, weights=w, minlength=n128)
        nn, mm = a128(N), a128(mu)
        aft128 = nn[good]/mm[good] - 1
        sp128 = np.array([a128(v)[good]/cnt[good] for v in sp])
        wts = a128(lam)[good]

        def wcorr(x, y, w):
            mx, my = np.average(x, weights=w), np.average(y, weights=w)
            return np.average((x - mx)*(y - my), weights=w)/np.sqrt(np.average((x - mx)**2, weights=w)*np.average((y - my)**2, weights=w))
        others = np.delete(sp128, gi, 0)
        Xd = np.c_[np.ones(good.sum()), ((others.T - others.mean(1))/others.std(1))]
        W = np.sqrt(wts)
        beta = np.linalg.lstsq(Xd*W[:, None], aft128*W, rcond=None)[0]
        resid = aft128 - Xd @ beta
        bg = np.linalg.lstsq(Xd*W[:, None], sp128[gi]*W, rcond=None)[0]
        gres = sp128[gi] - Xd @ bg
        fsel = full[good]
        nulls = []
        for _ in range(100):
            Ns = rng.poisson(mu*np.clip(1 + dg, 0, None)).astype(float)
            nulls.append(wcorr(a128(Ns)[good]/mm[good] - 1, sp128[gi], wts))
        dh128 = a128(mu*d)[good]/mm[good]
        res.setdefault('gaia', {})[f'bin{t}'] = dict(
            r_aft=wcorr(aft128, sp128[gi], wts), r_dhat=wcorr(dh128, sp128[gi], wts),
            r_partial_aft=wcorr(resid, gres, wts),
            r_aft_fullpix=wcorr(aft128[fsel], sp128[gi][fsel], wts[fsel]),
            r_coverage_gaia=wcorr(cnt[good].astype(float), sp128[gi], np.ones(good.sum())),
            frac_full=float(fsel.mean()),
            null_mean=float(np.mean(nulls)), null_std=float(np.std(nulls, ddof=1)),
            r_gaia_with={NAMES[i]: round(wcorr(sp128[i], sp128[gi], wts), 3) for i in range(len(NAMES)) if i != gi})
        print(S, t, 'gaia', {k: (round(v, 4) if isinstance(v, float) else '') for k, v in res['gaia'][f'bin{t}'].items()
                             if k != 'r_gaia_with'}, flush=True)
    res['bins'][str(t)] = out_t
(OUT/f'highl_{S}{"" if NULL == "poisson" else "_" + NULL}.json').write_text(json.dumps(res, indent=1))
print('saved', OUT/f'highl_{S}.json')
