#!/usr/bin/env python3
"""Section 5: robustness of the compressed-Fisher S8/Omega_m-shift diagnostic (2026-12-31).

Inputs (all built without the held-out 'test'/'fid' simulations): tpl_<S>_<variant>.npz (sec5_build.py) and the
residual sets resid_<S>.npz (collect_residuals.py: Test 2 'T2|m', real-catalogue noise-only 'RC|m') plus the MTNG
mapped residuals map_<S>.npz (sec45/map_mtng.py: 'T1|...', 'T3|...', 'FL|...'), if present.
Estimator (shift_lib.shifts generalised): t = W D, F = Jt' Ct^-1 Jt + prior, dtheta = -F^-1 Jt' Ct^-1 W D, Om/s8 flat,
every nuisance Gaussian with its archive spread; dS8 = g.dtheta.  Rows: mean over the realisations of a set, the error
of the mean (realisation scatter / sqrt n) and sigma (marginalised Fisher error); reported in units of sigma.
Items
  0 template rows: historical shiftin (801 sims incl. test/fid) vs clean (707 sims)
  1 covariance: Ledoit-Wolf (baseline), fixed shrinkage lam = 0 (sample) / 0.01 / 0.1 / 0.5, factor model PCA k = 50 /
    200 / 500 (+ diagonal remainder), sample covariance of the compressed residuals with the Hartlap factor
  2 compression: diagonal weights (baseline), optimal Fisher (MOPED-equivalent J C^-1) after PCA to k = 100 / 300 /
    1000 whitened modes, per-family compression + optimal combination (h2); numerical injection test: D = mu(theta0 +
    dtheta) - mu(theta0) with the quadratic emulator (known dS8), alone and added to the measured residuals
  3 template validation by simulation: J, C from comp_train + npe_train; prediction of the held-out comp_val rows
    (compressed chi2 per dof of out-of-sample vs in-sample residuals, per-feature variance ratio); template-error
    contribution: dS8(train template) - dS8(clean) and the bootstrap spread over simulations
  4 expansion point / weights / priors: w05, w2, mtng templates; nuisance prior widths x0.5 / x2; SC nuisances fixed
    (x0.01) or free (x100)
  6 chains: emcee on the quadratic emulator in the compressed space, same covariance and priors; posterior-mean shift
    (chain with D minus chain with D = 0, same seed) vs the linear Fisher prediction
usage: sec5_analysis.py SAMPLE [nochains] -> /pscratch/sd/m/mgatti/sc_appendix_tmp/plan31/sec5/sec5_<S>.json"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/global/u2/m/mgatti/LSS_forward_model/Projects/sc_noise_unified/exp')
from cons_archive import lw_cov  # noqa: E402

S = sys.argv[1]
CHAINS = not (len(sys.argv) > 2 and sys.argv[2] == 'nochains')
B = Path('/pscratch/sd/m/mgatti/sc_appendix_tmp/plan31')
OUT = B/'sec5'
OUT.mkdir(parents=True, exist_ok=True)
OSRV = Path('/pscratch/sd/m/mgatti/sc_noise_unified/exp/osr/val')
DROP = ('c', 'Om2', 's82', 'Oms8', 'task_halo', 'task_b1')
SINGLE = ['mom2', 'k2', 'mom3', 'k3', 'k4', 'pdf', 'peaks', 'minima', 'V0', 'V1', 'V2']
T0 = time.time()


def tpl(v):
    z = np.load(B/'template'/f'tpl_{S}_{v}.npz', allow_pickle=True)
    return {k: z[k] for k in z.files}


TC = tpl('clean')
LAB = TC['labels']
HEAD = np.array([l.split('|')[0] for l in LAB])
NAMES = [str(n) for n in TC['names']]
USE = [i for i, n in enumerate(NAMES) if n not in DROP]
NM = [NAMES[i] for i in USE]
OM0, S80 = float(TC['om0']), float(TC['s80'])


def align(lab_src, M):
    """columns of M (on labels lab_src) reordered to LAB (NaN where absent)."""
    ix = {l: i for i, l in enumerate(lab_src)}
    p = np.array([ix.get(l, -1) for l in LAB])
    out = np.full(M.shape[:-1] + (len(LAB),), np.nan)
    out[..., p >= 0] = M[..., p[p >= 0]]
    return out


# residual sets
SETS = {}
z = np.load(B/'resid'/f'resid_{S}.npz', allow_pickle=True)
for k in z.files:
    if k != 'labels':
        SETS[k] = align(z['labels'], z[k])
if (B/'map'/f'map_{S}.npz').exists():
    z = np.load(B/'map'/f'map_{S}.npz', allow_pickle=True)
    for k in z.files:
        if k != 'labels' and z[k].ndim == 2:
            SETS[k] = align(z['labels'], z[k])
FIN = np.all([np.all(np.isfinite(v), 0) for v in SETS.values()], 0) & np.isfinite(np.diag(TC['cov']))
print(S, 'sets', {k: v.shape[0] for k, v in SETS.items()}, 'finite', FIN.sum(), '/', len(FIN), flush=True)


def gvec(nm):
    g = np.zeros(len(nm))
    g[nm.index('s8')] = np.sqrt(OM0/0.3)
    g[nm.index('Om')] = S80/(2*np.sqrt(0.3*OM0))
    return g


def prior_vec(psd, fac=None):
    fac = fac or {}
    out = []
    for n, i in zip(NM, USE):
        if n in ('Om', 's8'):
            out.append(0.0)
            continue
        f = fac.get('all', 1.0)
        for key, v in fac.items():
            if key != 'all' and n.startswith(key):
                f = v
        out.append(1/(psd[i]*f)**2)
    return np.array(out)


def solve(Jt, Ct, prior, hart=1.0):
    """A such that dtheta = A t;  also Fisher inverse."""
    Cti = np.linalg.inv(Ct)*hart
    F = Jt.T @ Cti @ Jt + np.diag(prior)
    Fi = np.linalg.inv(F)
    return -Fi @ Jt.T @ Cti, Fi


def report(A, Fi, W, Ds, sel):
    """shifts of Om, s8, S8 (sigma units) for every set: mean over realisations, error of the mean, sigma."""
    g = gvec(NM)
    rows = {'S8': g, 'Om': np.eye(len(NM))[NM.index('Om')], 's8': np.eye(len(NM))[NM.index('s8')]}
    out = {}
    for name, D in Ds.items():
        t = (W @ D[:, sel].T).T                            # (n, p)
        dth = t @ A.T
        o = {}
        for k, r in rows.items():
            per = dth @ r
            sig = float(np.sqrt(r @ Fi @ r))
            o[k] = dict(shift=float(per.mean())/sig, err=float(per.std(ddof=1)/np.sqrt(len(per)))/sig if len(per) > 1 else 0.0,
                        sig=sig, scatter=float(per.std(ddof=1))/sig if len(per) > 1 else 0.0)
        out[name] = o
    return out


def diag_est(J, C, psd, sel, fac=None, Ct=None, hart=1.0):
    Ju = J[USE][:, sel]
    W = Ju/np.diag(C)[sel][None]
    Jt = W @ Ju.T
    if Ct is None:
        Ct = W @ C[np.ix_(sel, sel)] @ W.T
    A, Fi = solve(Jt, Ct, prior_vec(psd, fac), hart)
    return A, Fi, W


def groups():
    g = {s: [s] for s in SINGLE}
    g.update({'MF': ['V0', 'V1', 'V2'], 'all': SINGLE, 'nocum': [x for x in SINGLE if x not in ('k2', 'k3', 'k4')]})
    return g


GR = groups()
RES = {'sample': S, 'sets': {k: int(v.shape[0]) for k, v in SETS.items()}, 'n_features_finite': int(FIN.sum())}
J, C, psd = TC['J'], TC['cov'].astype(np.float64), TC['psd']

# ---- item 0 / Section 4 baseline: per statistic, clean template, + historical template
base = {}
for g, fams in GR.items():
    sel = np.isin(HEAD, fams) & FIN
    A, Fi, W = diag_est(J, C, psd, sel)
    base[g] = report(A, Fi, W, SETS, sel)
RES['clean'] = base
H = np.load(OSRV/'retired_801sim_template'/f'shiftin_{S}.npz')  # retired 801-sim template: comparison only
Hh = {}
hl = {l: i for i, l in enumerate(H['labels'])}
hp_ = np.array([hl.get(l, -1) for l in LAB])
assert np.all(hp_ >= 0)
JH, CH = H['J'][:, hp_], H['cov'].astype(np.float64)[np.ix_(hp_, hp_)]
assert list(H['names']) == NAMES
for g in ('all', 'V0', 'k2'):
    sel = np.isin(HEAD, GR[g]) & FIN
    A, Fi, W = diag_est(JH, CH, H['psd'], sel)
    Hh[g] = report(A, Fi, W, SETS, sel)
RES['historical_template'] = Hh
print(S, 'base done', f'{time.time() - T0:.0f}s', flush=True)

sel_all = np.isin(HEAD, SINGLE) & FIN
KEY = ['T2|LPOr', 'T2|HIST', 'RC|LPOr', 'RC|HIST'] + [k for k in SETS if k.startswith(('T1|', 'T3|', 'FL|'))]
KS = {k: SETS[k] for k in KEY if k in SETS}

# ---- item 1: covariance regularisation (all statistics, diagonal compression)
R = TC['R'].astype(np.float64)[:, sel_all]
n = R.shape[0]
Ssm = R.T @ R/n
cov_rows = {}
Csel = C[np.ix_(sel_all, sel_all)]
Jsel = J[:, sel_all]


def est_C(Cx):
    Ju = Jsel[USE]
    W = Ju/np.diag(Cx)[None]
    Jt = W @ Ju.T
    Ct = W @ Cx @ W.T
    A, Fi = solve(Jt, Ct, prior_vec(psd))
    return A, Fi, W


def rep_sel(A, Fi, W, Ds, sel=sel_all):
    return report(A, Fi, W, {k: v for k, v in Ds.items()}, sel)


cov_rows['LW'] = rep_sel(*est_C(Csel), KS)
d = np.diag(Ssm)
for lam in (0.0, 0.01, 0.1, 0.5):
    cov_rows[f'shrink{lam}'] = rep_sel(*est_C((1 - lam)*Ssm + lam*np.diag(d)), KS)
ev, evec = np.linalg.eigh(Ssm)
ev, evec = ev[::-1], evec[:, ::-1]
for k in (50, 200, 500):
    L = (evec[:, :k]*ev[:k]) @ evec[:, :k].T
    cov_rows[f'pca{k}'] = rep_sel(*est_C(L + np.diag(np.maximum(d - np.diag(L), 1e-3*d))), KS)
Ju = Jsel[USE]
W = Ju/np.diag(Csel)[None]
tR = R @ W.T
p = tR.shape[1]
Ct = tR.T @ tR/(n - 1)
A, Fi = solve(W @ Ju.T, Ct, prior_vec(psd), hart=(n - p - 2)/(n - 1))
cov_rows['hartlap_compressed'] = rep_sel(A, Fi, W, KS)
RES['item1_covariance'] = cov_rows
RES['item1_meta'] = dict(n_rows=n, n_features=int(sel_all.sum()), lw=float(TC['lw']), p=p, hartlap=(n - p - 2)/(n - 1))
print(S, 'item1 done', f'{time.time() - T0:.0f}s', flush=True)

# ---- item 2: compression
comp = {'diag': cov_rows['LW']}
sdC = np.sqrt(np.diag(Csel))
Cn = Csel/np.outer(sdC, sdC)
ev2, U = np.linalg.eigh(Cn)
U = U[:, ::-1]
ev2 = ev2[::-1]
ESTS = {'diag': est_C(Csel)}
for k in (100, 300, 1000):
    Z = (U[:, :k]/sdC[:, None]).T                      # (k, F) whitened PCA projection
    Ck = Z @ Csel @ Z.T
    Jk = Z @ Ju.T                                      # (k, p)
    Cki = np.linalg.inv(Ck)
    Wopt = Jk.T @ Cki @ Z                              # optimal (MOPED-equivalent) summaries
    Jt = Wopt @ Ju.T
    Ctt = Wopt @ Csel @ Wopt.T
    A, Fi = solve(Jt, Ctt, prior_vec(psd))
    ESTS[f'opt_pca{k}'] = (A, Fi, Wopt)
    comp[f'opt_pca{k}'] = rep_sel(A, Fi, Wopt, KS)
# h2: per-family diagonal compression, optimal combination of the stacked summaries
blocks = []
hs = HEAD[sel_all]
for f in SINGLE:
    m = hs == f
    Wf = np.zeros((len(USE), sel_all.sum()))
    Wf[:, m] = Ju[:, m]/np.diag(Csel)[m][None]
    blocks.append(Wf)
Wst = np.concatenate(blocks)
Jst = Wst @ Ju.T
Cst = Wst @ Csel @ Wst.T
ev3, U3 = np.linalg.eigh(Cst)
keep = ev3 > ev3.max()*1e-10
Csti = (U3[:, keep]/ev3[keep]) @ U3[:, keep].T
Wh2 = Jst.T @ Csti @ Wst
A, Fi = solve(Wh2 @ Ju.T, Wh2 @ Csel @ Wh2.T, prior_vec(psd))
ESTS['h2'] = (A, Fi, Wh2)
comp['h2'] = rep_sel(A, Fi, Wh2, KS)
# injection test with the quadratic emulator
ci = {n_: NAMES.index(n_) for n_ in ('Om', 's8', 'Om2', 's82', 'Oms8')}


def mu_shift(dOm, ds8):
    x = np.zeros(len(NAMES))
    x[ci['Om']], x[ci['s8']], x[ci['Om2']], x[ci['s82']], x[ci['Oms8']] = dOm, ds8, dOm**2, ds8**2, dOm*ds8
    return (x @ Jsel)


def S8(dOm, ds8):
    return (S80 + ds8)*np.sqrt((OM0 + dOm)/0.3)


inj = {}
for lab_, (dO, ds) in {'s8+0.01': (0.0, 0.01), 'Om+0.01': (0.01, 0.0), 'Om-0.01_s8+0.01': (-0.01, 0.01),
                       's8+0.03': (0.0, 0.03)}.items():
    Dinj = mu_shift(dO, ds)
    true = S8(dO, ds) - S8(0, 0)
    row = {}
    for e, (A, Fi, W) in ESTS.items():
        g = gvec(NM)
        sig = float(np.sqrt(g @ Fi @ g))
        rec = float(g @ A @ (W @ Dinj))
        base_r = float(g @ A @ (W @ np.nanmean(SETS['RC|LPOr'][:, sel_all], 0)))
        both = float(g @ A @ (W @ (Dinj + np.nanmean(SETS['RC|LPOr'][:, sel_all], 0))))
        # sign convention of shift_lib: D = model - data, fitted shift = -A D; a model displaced by dtheta (D = mu(theta0
        # + dtheta) - mu(theta0)) is therefore recovered as -dtheta: expected = -true
        row[e] = dict(true_dS8=true, expected=-true, recovered=rec, bias_over_sigma=(rec + true)/sig,
                      nonlinear_fraction=(rec + true)/true, sigma_S8=sig,
                      with_RC_LPOr_minus_RC_alone_bias_over_sigma=(both - base_r + true)/sig)
    inj[lab_] = row
RES['item2_compression'] = comp
RES['item2_injection'] = inj
print(S, 'item2 done', f'{time.time() - T0:.0f}s', flush=True)

# ---- item 3: template validation by simulation
TT = tpl('train')
Jtr, Ctr = TT['J'][:, sel_all], TT['cov'].astype(np.float64)[np.ix_(sel_all, sel_all)]
Rin = TT['Rin'].astype(np.float64)[:, sel_all]
Rv = TT['Rval_raw'].astype(np.float64)[:, sel_all][TT['wval'] > 0.3]
Rv = Rv - np.median(Rin, 0)                           # same centring convention as the in-sample residuals
Juu = Jtr[USE]
Wt = Juu/np.diag(Ctr)[None]
Ctt = Wt @ Ctr @ Wt.T
Ctti = np.linalg.inv(Ctt)
tin, tv = Rin @ Wt.T, Rv @ Wt.T
chi_in = np.einsum('ij,jk,ik->i', tin, Ctti, tin)/Wt.shape[0]
chi_v = np.einsum('ij,jk,ik->i', tv, Ctti, tv)/Wt.shape[0]
mean_v = tv.mean(0)
se = np.sqrt(np.diag(Ctt)/len(tv))
item3 = dict(n_in=int(len(Rin)), n_val=int(len(Rv)), n_val_sims=39,
             chi2dof_in=float(chi_in.mean()), chi2dof_val=float(chi_v.mean()),
             feature_var_ratio_val_over_in=float(np.median(Rv.var(0)/np.maximum(Rin.var(0), 1e-300))),
             compressed_mean_bias_over_se_rms=float(np.sqrt(np.mean((mean_v/se)**2))))
A, Fi = solve(Wt @ Juu.T, Ctt, prior_vec(TT['psd']))
item3['train_template'] = rep_sel(A, Fi, Wt, KS)
# bootstrap spread of dS8 over simulation resamplings (clean covariance)
Bt = np.load(B/'template'/f'tpl_{S}_boot.npz', allow_pickle=True)
bl = {l: i for i, l in enumerate(Bt['labels'])}
bp = np.array([bl[l] for l in LAB[sel_all]])
bs = {k: [] for k in KS}
for Jb in list(Bt['Jb']) + [Bt['J0_norefit']]:
    Jbs = Jb[:, bp].astype(np.float64)[USE]
    Wb = Jbs/np.diag(Csel)[None]
    A, Fi = solve(Wb @ Jbs.T, Wb @ Csel @ Wb.T, prior_vec(psd))
    g = gvec(NM)
    sig = np.sqrt(g @ Fi @ g)
    for k, D in KS.items():
        bs[k].append(float(g @ A @ (Wb @ np.nanmean(D[:, sel_all], 0)))/sig)
item3['bootstrap'] = {k: dict(norefit_full=v[-1], boot_mean=float(np.mean(v[:-1])), boot_std=float(np.std(v[:-1], ddof=1)))
                      for k, v in bs.items()}
RES['item3_template_validation'] = item3
print(S, 'item3 done', f'{time.time() - T0:.0f}s', flush=True)

# ---- item 4: expansion point, weights, priors
it4 = {}
for v in ('w05', 'w2', 'mtng'):
    Tv = tpl(v)
    vl = {l: i for i, l in enumerate(Tv['labels'])}
    vp = np.array([vl.get(l, -1) for l in LAB[sel_all]])
    if np.any(vp < 0):
        it4[v] = 'label mismatch'
        continue
    Jv, Cv = Tv['J'][:, vp], Tv['cov'].astype(np.float64)[np.ix_(vp, vp)]
    Juv = Jv[USE]
    Wv = Juv/np.diag(Cv)[None]
    A, Fi = solve(Wv @ Juv.T, Wv @ Cv @ Wv.T, prior_vec(Tv['psd']))
    it4[v] = rep_sel(A, Fi, Wv, KS)
for lab_, fac in {'prior_x0.5': {'all': 0.5}, 'prior_x2': {'all': 2.0}, 'sc_fixed': {'bias_sc': 0.01},
                  'sc_free': {'bias_sc': 100.0}}.items():
    Wd = Ju/np.diag(Csel)[None]
    A, Fi = solve(Wd @ Ju.T, Wd @ Csel @ Wd.T, prior_vec(psd, fac))
    it4[lab_] = rep_sel(A, Fi, Wd, KS)
RES['item4_expansion_priors'] = it4
print(S, 'item4 done', f'{time.time() - T0:.0f}s', flush=True)

# ---- item 6: chains on the quadratic emulator (compressed space, diagonal weights, LW covariance)
if CHAINS:
    import emcee
    Wd = Ju/np.diag(Csel)[None]
    Ctc = Wd @ Csel @ Wd.T
    Ctci = np.linalg.inv(Ctc)
    Jfull = Wd @ Jsel.T                                    # (p summaries, all design columns)
    G = np.load('/global/cfs/cdirs/m5099/des_decade_run_outputs/sbi_methods/v1/features/params.npz')['G']
    gn = ['Omega_m', 'sigma_8', 'h', 'n_s', 'Omega_b']
    Om_rng = (G[..., 0].min() - OM0, G[..., 0].max() - OM0)
    s8_rng = (G[..., 1].min() - S80, G[..., 1].max() - S80)
    pv = prior_vec(psd)
    iOm, is8 = NM.index('Om'), NM.index('s8')
    col = np.array(USE)

    def model(th):                                     # th (nw, p) in NM order
        x = np.zeros((th.shape[0], len(NAMES)))
        x[:, 0] = 1.0
        x[:, col] = th
        dO, ds = th[:, iOm], th[:, is8]
        x[:, ci['Om2']], x[:, ci['s82']], x[:, ci['Oms8']] = dO**2, ds**2, dO*ds
        return x @ Jfull.T

    def make_lnp(td):
        def lnp(th):
            r = td[None] - model(th)
            lp = -0.5*np.einsum('ij,jk,ik->i', r, Ctci, r) - 0.5*(th**2 @ pv)
            bad = (th[:, iOm] < Om_rng[0]) | (th[:, iOm] > Om_rng[1]) | (th[:, is8] < s8_rng[0]) | (th[:, is8] > s8_rng[1])
            return np.where(bad, -np.inf, lp)
        return lnp
    t0 = model(np.zeros((1, len(NM))))[0]
    A0, Fi0 = solve(Wd @ Ju.T, Ctc, pv)
    sd0 = np.sqrt(np.diag(Fi0))
    nw, nst, burn = 96, 12000, 2000
    chains = {}
    targets = {'zero': np.zeros(int(sel_all.sum()))}
    for k in KEY:
        if k in SETS:
            targets[k] = np.nanmean(SETS[k][:, sel_all], 0)
    targets['inj_s8+0.02'] = mu_shift(0.0, 0.02)
    for k, D in targets.items():
        rng = np.random.default_rng(7)
        p0 = rng.normal(size=(nw, len(NM)))*sd0*0.1
        # shift_lib convention D = model - data: the data summary is t0 - W D (then the posterior shift matches the
        # Fisher -A D in sign)
        sm = emcee.EnsembleSampler(nw, len(NM), make_lnp(t0 - Wd @ D), vectorize=True)
        sm.run_mcmc(p0, nst, progress=False)
        ch = sm.get_chain(discard=burn, flat=True)
        s8c = S8(ch[:, iOm], ch[:, is8])
        g = gvec(NM)
        chains[k] = dict(S8_mean=float(s8c.mean()), S8_std=float(s8c.std()), Om_mean=float(ch[:, iOm].mean() + OM0),
                         Om_std=float(ch[:, iOm].std()), acc=float(np.mean(sm.acceptance_fraction)),
                         fisher_dS8=float(g @ A0 @ (Wd @ D)), fisher_sigS8=float(np.sqrt(g @ Fi0 @ g)),
                         fisher_dOm=float((A0 @ (Wd @ D))[iOm]), fisher_sigOm=float(np.sqrt(Fi0[iOm, iOm])))
        try:
            chains[k]['tau_max'] = float(np.max(sm.get_autocorr_time(discard=burn, quiet=True)))
        except Exception:
            chains[k]['tau_max'] = None
        print(S, 'chain', k, f"{chains[k]['S8_mean']:.5f}", f'{time.time() - T0:.0f}s', flush=True)
    z0 = chains['zero']
    for k, c in chains.items():
        c['post_dS8_over_sigma'] = (c['S8_mean'] - z0['S8_mean'])/z0['S8_std']
        c['post_dOm_over_sigma'] = (c['Om_mean'] - z0['Om_mean'])/z0['Om_std']
        c['fisher_dS8_over_sigma'] = c['fisher_dS8']/c['fisher_sigS8']
        c['fisher_dOm_over_sigma'] = c['fisher_dOm']/c['fisher_sigOm']
    RES['item6_chains'] = dict(settings=dict(nwalkers=nw, steps=nst, burn=burn, Om_range=[float(x + OM0) for x in Om_rng],
                                             s8_range=[float(x + S80) for x in s8_rng]), chains=chains)
(OUT/f'sec5_{S}.json').write_text(json.dumps(RES, indent=1))
print(S, 'saved', f'{time.time() - T0:.0f}s', flush=True)
