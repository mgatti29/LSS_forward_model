#!/usr/bin/env python3
"""Expected TF-vs-CLASS difference from the growth history (2026-12-31).

Physics.  Transfer-function (TF) runs (runsW/X/3A): PKDGRAV reads the z = 0 total-matter transfer function, scales it
back with its own scale-independent growth D_B of an all-cold background (ic.cxx PowerTransfer: dSigma8 * D1(a)/D1(1);
cosmo.c RK4_g1: source 1.5 dOmega0 a^-3, dOmega0 = total Omega_m incl. nu, dOmegaRad = 0) and evolves every particle as
cold matter.  In linear theory the simulated total-matter spectrum is therefore
    P_B(k, z) = P_tot(k, 0) [D_B(z)/D_B(0)]^2,          sigma_8,tot(z=0) = dSigma8.
CLASS runs (cdm+b particles + linear nu, cb_recnu lensing source) follow the massive-neutrino growth, and so does the
validation theory used for BOTH groups (CAMB with the run's neutrino set-up, A_s rescaled for TF so that
sigma_8,tot(0) = dSigma8):
    P_A(k, z) = CAMB delta_tot(k, z).
The predicted TF residual against that theory is rho_l = C_l[P_B]/C_l[P_A] (< 1: neutrino free-streaming makes the
small-scale total-matter growth slower, so at fixed z = 0 amplitude the past was more clustered in A than in B).

Nonlinear (CCL Takahashi halofit HF0 of an all-cold background, Omega_c = Omega_m - Omega_b, m_nu = 0, no Bird
neutrino term):
  TF   P_B,NL = HF0(P_B,lin)                              (every particle cold: collapse driven by the total amplitude)
  A    P_A,NL = (1-f_nu)^2 HF0(P_cb,lin) + 2 f_nu (1-f_nu) P_cbnu,lin + f_nu^2 P_nu,lin   (cb collapses, nu linear)
  'hf'  = full prediction (growth history + cold-neutrino nonlinear clustering amplitude);
  'hfg' = growth history only (HF0 applied to P_A,lin and P_B,lin);
  'lin' = linear only.  The correction applied in results_hypgr is 'hf'.  The C_l are continuous Limber integrals with the run's own
n(z) (nbval_theory.Limber), per tomographic pair, binned like nbval_compare (21 bands; broad bins via nbval_figures).

Outputs (workdir): tf_growth/<run>.json (growth tables + per-pair rho) and tf_growth/summary.json;
results_hypgr/ = results_hyp with the TF rows' theory multiplied by the halofit rho (CLASS rows unchanged), names
hypgr_<suite>_<run>, read by nbval_cosmo_figures.py --growth.  The cosmological labels are not modified.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nbval_config as C                    # noqa: E402
import nbval_theory as T                    # noqa: E402
from nbval_compare import binned            # noqa: E402
from nbval_conventions import LMAX          # noqa: E402

ZTAB = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
KTAB = (0.01, 0.1, 0.3, 1.0, 3.0)


def growth_cold(Om, w0, wa, a):
    """Scale-independent linear growth of an all-cold flat background without radiation (PKDGRAV TF mode)."""
    from scipy.integrate import solve_ivp
    Ode = 1. - Om

    def E2(a):
        return Om*a**-3 + Ode*a**(-3*(1 + w0 + wa))*np.exp(-3*wa*(1 - a))

    def dlnE_dlna(a, h=1e-5):
        return 0.5*(np.log(E2(a*np.exp(h))) - np.log(E2(a*np.exp(-h))))/(2*h)

    def rhs(lna, y):
        a = np.exp(lna)
        D, Dp = y
        return [Dp, -(2 + dlnE_dlna(a))*Dp + 1.5*Om*a**-3/E2(a)*D]
    a0 = 1e-3
    s = solve_ivp(rhs, (np.log(a0), 0.), [a0, a0], t_eval=np.sort(np.log(a)), rtol=1e-10, atol=1e-14)
    D = np.interp(np.log(a), s.t, s.y[0])
    return D


def halofit(tc, grid, P):
    """CCL Takahashi halofit of a linear P(z, k) [(Mpc/h)^3, k in h/Mpc] on grid (z ascending), all-cold background."""
    import pyccl as ccl
    h = tc['h']
    cos = ccl.Cosmology(Omega_c=tc['Omega_m'] - tc['Omega_b'], Omega_b=tc['Omega_b'], h=h, n_s=tc['n_s'],
                        A_s=tc['As'], m_nu=0., w0=tc['w0'], wa=tc['wa'], transfer_function='eisenstein_hu')
    a = 1./(1. + grid.z[::-1])
    pk = ccl.Pk2D(a_arr=a, lk_arr=np.log(grid.k*h), pk_arr=np.log(P[::-1]/h**3), is_logp=True,
                  extrap_order_lok=1, extrap_order_hik=2)
    nl = pk.apply_halofit(cos)
    out = np.array([nl(grid.k*h, 1./(1. + z), cos) for z in grid.z])*h**3
    return out


def run_one(name, meta, S, workdir):
    tc = meta['theory_cosmo']
    grid = T.PowerGrid(tc)
    PA = grid.lin['tot']
    a = 1./(1. + grid.z)
    DB = growth_cold(float(tc['Omega_m']), float(tc['w0']), float(tc['wa']), a)
    gB = DB/DB[0]
    PB = PA[0][None, :]*gB[:, None]**2
    gA = np.sqrt(PA/PA[0][None, :])
    gcb = np.sqrt(grid.lin['cb']/grid.lin['cb'][0][None, :])
    tab = {}
    for z in ZTAB:
        iz = int(np.argmin(abs(grid.z - z)))
        tab[f'z{z:g}'] = dict(z=float(grid.z[iz]), gB=float(gB[iz]),
                              **{f'k{k:g}': dict(gA_over_gB=float(np.interp(np.log(k), np.log(grid.k), gA[iz]))/gB[iz],
                                                 gcb_over_gB=float(np.interp(np.log(k), np.log(grid.k), gcb[iz]))/gB[iz])
                                 for k in KTAB})
    HA, HB = halofit(tc, grid, PA), halofit(tc, grid, PB)
    fn = grid.f_nu
    HAcb = (1 - fn)**2*halofit(tc, grid, grid.lin['cb']) + 2*fn*(1 - fn)*grid.lin['cbnu'] + fn**2*grid.lin['nu']
    ells = np.arange(LMAX + 1)
    L = T.Limber(grid, np.maximum(ells, 1))
    Pm = {k: L._P_on(P, L.chic, L.zc) for k, P in dict(linA=PA, linB=PB, hfgA=HA, hfB=HB, hfA=HAcb).items()}
    for z in ZTAB:
        iz = int(np.argmin(abs(grid.z - z)))
        tab[f'z{z:g}']['PNL_B_over_A'] = {f'k{k:g}': float(np.interp(np.log(k), np.log(grid.k), HB[iz]/HAcb[iz]))
                                          for k in KTAB}
    res = dict(name=name, convention=tc.get('convention'), m_nu=tc['m_nu'],
               f_nu=float(tc['Omega_nu']/tc['Omega_m']), Omega_m=tc['Omega_m'], sigma8=tc.get('sigma8_sim'),
               w0=tc['w0'], wa=tc['wa'], growth=tab, samples={})
    for s, r in S.items():
        nb = r['A'].shape[0]
        W = [L.kernel(np.asarray(r['nz_z']), np.asarray(r['nz'])[i]) for i in range(nb)]
        dd = {}
        for i in range(nb):
            for j in range(i, nb):
                w = (W[i]*W[j]*L.dchi/L.chic**2)[None, :]
                cl = {k: (v*w).sum(1) for k, v in Pm.items()}
                rho_lin = cl['linB']/np.where(cl['linA'] > 0, cl['linA'], 1)
                rho_hf = cl['hfB']/np.where(cl['hfA'] > 0, cl['hfA'], 1)
                rho_hfg = cl['hfB']/np.where(cl['hfgA'] > 0, cl['hfgA'], 1)
                rho_lin[:2] = rho_hf[:2] = rho_hfg[:2] = 1.
                dd[f'{i}{j}'] = dict(lin=binned(rho_lin[None])[0].tolist(), hf=binned(rho_hf[None])[0].tolist(),
                                     hfg=binned(rho_hfg[None])[0].tolist())
        # kernel-weighted effective growth (bin 3 auto, l = 1000): weight of chi in the Limber integrand
        res['samples'][s] = dd
    (workdir/'tf_growth'/f'{name}.json').write_text(json.dumps(res, indent=1))
    return res


def load_hyp(p):
    d = np.load(p, allow_pickle=False)
    meta = json.loads(str(d['meta']))
    S = {}
    for k in d.files:
        if k.endswith('__A'):
            s = k.split('__')[0]
            S[s] = dict(A=d[f'{s}__A'], nz_z=d[f'{s}__nz_z'], nz=d[f'{s}__nz'])
    return meta, S


def write_results_hypgr(workdir, preds):
    src, dst = workdir/'results_hyp', workdir/'results_hypgr'
    dst.mkdir(exist_ok=True)
    d = np.load(src/'bandpowers.npz')
    idx = json.loads((src/'index.json').read_text())
    arr = {'ell': d['ell'], 'edges': d['edges']}
    rows = []
    for r in idx['rows']:
        if not r['name'].startswith('hyp_'):
            continue
        run = r['name'][4:]
        new = 'hypgr_' + run
        pre, npre = f"{r['name']}|{r['sample']}", f"{new}|{r['sample']}"
        tf = r['cosmo'].get('convention') == 'TF'
        for k in d.files:
            if not k.startswith(pre + '|'):
                continue
            v = d[k]
            if tf and ('|th|' in k or '|cont|' in k):
                rho = np.array([preds[run]['samples'][r['sample']][f'{a}{b}']['hf'] for a, b in r['pairs']])
                v = v*rho
            arr[npre + k[len(pre):]] = v
        rows.append(dict(r, name=new, growth_corrected=bool(tf)))
    np.savez(dst/'bandpowers.npz', **arr)
    idx['rows'] = rows
    idx['note'] = ('results_hyp with TF theory x rho_l (expected all-cold growth of the TF runs vs massive-nu growth, '
                   'nbval_tf_growth.py, halofit ratio); CLASS rows unchanged')
    (dst/'index.json').write_text(json.dumps(idx, indent=1, default=str))
    try:
        shutil.copy(src/'..'/'results_v2'/'sigma8_cache.json', dst/'sigma8_cache.json')
    except Exception:
        pass


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser()
    ap.add_argument('--nproc', type=int, default=20)
    a = ap.parse_args()
    cfg = C.load()
    C.setup_paths(cfg)
    workdir = Path(C.need(cfg, 'workdir'))
    (workdir/'tf_growth').mkdir(exist_ok=True)
    files = sorted((workdir/'out').glob('hyp_*.npz'))
    jobs = []
    with ProcessPoolExecutor(a.nproc) as ex:
        for p in files:
            name = p.stem[4:]
            meta, S = load_hyp(p)
            jobs.append((name, ex.submit(run_one, name, meta, S, workdir)))
        preds = {n: f.result() for n, f in jobs}
    summ = {}
    for n, r in preds.items():
        bb = {}
        for s, dd in r['samples'].items():
            au = np.mean([dd[f'{i}{i}']['hf'] for i in range(4)], 0)
            al = np.mean([dd[f'{i}{i}']['lin'] for i in range(4)], 0)
            ag = np.mean([dd[f'{i}{i}']['hfg'] for i in range(4)], 0)
            bb[s] = dict(autoavg_hf_21=au.tolist(), autoavg_lin_21=al.tolist(), autoavg_hfg_21=ag.tolist())
        summ[n] = dict(convention=r['convention'], m_nu=r['m_nu'], f_nu=r['f_nu'], growth=r['growth'], bands=bb)
    (workdir/'tf_growth'/'summary.json').write_text(json.dumps(summ, indent=1))
    write_results_hypgr(workdir, preds)
    print('done', len(preds))


if __name__ == '__main__':
    main()
