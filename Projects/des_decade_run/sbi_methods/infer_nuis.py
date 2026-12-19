#!/usr/bin/env python3
"""Nuisance-parameter inference: summaries of nuisance-retaining compressions (targets 'nuis') -> NPE ensembles on
parameter GROUPS (each the marginal posterior of (Omega_m, sigma_8) + one nuisance family) -> held-out evaluation and
the observed-data posterior.

Groups (per IA model; the IA groups only for nla/halo training):
  cos            Omega_m, sigma_8
  ia             + IA parameters of the model (nla: A_IA, eta_IA; halo: a_c, eta_c, A_s, eta_s, f_c)
  bar            + log10 M_c, theta_ej, eta
  sc:<S>         + bias_sc_0..3 of sample S          slope:<S>  + bias_sc_slope_0..3
  cal:<S>        + m_0..3 (+ dz_0..3 for DECADE)    scia:<S>   + bias_sc_0..3 + the two leading IA parameters
Training rows: npe_train simulations of the IA model (validation npe_val); evaluation: test simulations, tasks of the
same IA model.  Per group: NLL of the truth, joint HPD coverage, marginal 68% coverage, posterior/prior std ratio per
parameter, and for the data: posterior samples, mean/std/quantiles, and the prior-edge mass (fraction of the marginal
posterior in the outer 5% of the prior range on each side) with its percentile among the held-out test rows (an
edge pile-up on the data is significant only if it exceeds what simulations with known truth produce).
Output: ROOT/stats_v1/nuis/<name>/{config.json, results.json, data_samples_<group>.npz, test_<group>.npz, nets/}

usage: infer_nuis.py --comp NAME [NAME ...] --ia {nla,halo,mixed} --name NAME [--K 2] [--groups g1 g2 ...]
"""
import argparse

import numpy as np
import torch

import sbim

OUT = sbim.ROOT / 'stats_v1' / 'nuis'


def groups_for(samples, ia):
    g = {'cos': list(sbim.COSMO), 'bar': sbim.COSMO + sbim.BARYON_NAMES}
    if ia != 'mixed':
        g['ia'] = sbim.COSMO + sbim.IA_NAMES[ia]
    for s in samples:
        g[f'sc:{s}'] = sbim.COSMO + [f'{s}:bias_sc_{b}' for b in range(4)]
        g[f'slope:{s}'] = sbim.COSMO + [f'{s}:bias_sc_slope_{b}' for b in range(4)]
        g[f'cal:{s}'] = sbim.COSMO + [f'{s}:m_{b}' for b in range(4)] + \
            ([f'{s}:dz_{b}' for b in range(4)] if s in ('SGC', 'NGC') else [])
        if ia != 'mixed':
            g[f'scia:{s}'] = sbim.COSMO + [f'{s}:bias_sc_{b}' for b in range(4)] + sbim.IA_NAMES[ia][:2]
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--comp', nargs='+', required=True)
    ap.add_argument('--ia', choices=['nla', 'halo', 'mixed'], required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--K', type=int, default=2)
    ap.add_argument('--groups', nargs='*')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--n-data', type=int, default=10000)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = OUT / a.name
    (out / 'nets').mkdir(parents=True, exist_ok=True)
    if (out / 'results.json').exists():
        print('exists', out)
        return
    P, ia_nla, sims, tasks = sbim.params()
    sp = sbim.splits()
    flg = sbim.flagged_mask()
    samples = []
    for c in a.comp:
        for s in c.split('__')[0].split('+'):
            if s not in samples:
                samples.append(s)
    C = np.concatenate([np.load(sbim.ROOT / 'compress' / c / 'summaries.npy') for c in a.comp], -1).astype(np.float64)
    cd = np.concatenate([np.load(sbim.ROOT / 'compress' / c / 'summaries_data.npy') for c in a.comp])
    rows = sbim.ia_mask(ia_nla, a.ia)

    def sel(idx):
        m = np.zeros(rows.shape, bool)
        m[idx] = True
        return m & rows

    tr, va, te = sel(sp['npe_train']), sel(sp['npe_val']), sel(sp['test'])
    cn = sbim.Norm(C[tr])
    cn.save(out / 'context_norm.npz')
    G = groups_for(samples, a.ia)
    if a.groups:
        G = {k: v for k, v in G.items() if k in a.groups}
    res = dict(name=a.name, comp=a.comp, ia=a.ia, samples=samples, K=a.K, code=sbim.code_version(), date=sbim.stamp(),
               groups={})
    I, J = np.nonzero(te)
    for gname, names in G.items():
        T = sbim.theta(P, names)
        tn = sbim.Norm(T[tr])
        lo, hi = np.nanmin(T[rows], 0), np.nanmax(T[rows], 0)
        flows, vals = [], []
        nll = lambda m, t, c: -m(c).log_prob(t).mean()
        for k in range(a.K):
            f = sbim.nsf(len(names), C.shape[-1])
            best, ep = sbim.fit(f, nll, (sbim.t32(tn(T[tr])), sbim.t32(cn(C[tr]))),
                                (sbim.t32(tn(T[va])), sbim.t32(cn(C[va]))), lr=5e-4, wd=0., seed=2000 + k)
            f.eval()
            flows.append(f)
            vals.append(dict(val_nll=best, epochs=ep))
            torch.save(f.state_dict(), out / 'nets' / f'{gname.replace(":", "_")}_k{k}.pt')
        np.savez(out / 'nets' / f'{gname.replace(":", "_")}_theta_norm.npz', mean=tn.m, std=tn.s, names=names)
        log_jac = float(np.sum(np.log(tn.s)))

        def post(c, n):
            with torch.no_grad():
                ds = [f(c) for f in flows]
                s = torch.cat([d.sample((n,)) for d in ds], 0)
                lq = torch.logsumexp(torch.stack([d.log_prob(s) for d in ds]), 0) - np.log(len(ds))
            return s.numpy(), lq.numpy(), ds

        def edge_mass(x):
            w = .05 * (hi - lo)
            return np.mean(x < lo + w, 0), np.mean(x > hi - w, 0)

        rec = {k: [] for k in ('mean', 'std', 'logq', 'hpd', 'rank', 'elo', 'ehi')}
        for b0 in range(0, len(I), 128):
            ii, jj = I[b0:b0 + 128], J[b0:b0 + 128]
            c = sbim.t32(cn(C[ii, jj]))
            tt = T[ii, jj]
            s, lq, ds = post(c, 500)
            with torch.no_grad():
                lt = (torch.logsumexp(torch.stack([d.log_prob(sbim.t32(tn(tt))) for d in ds]), 0) - np.log(len(ds))).numpy()
            x = tn.inv(s)
            for r in range(len(ii)):
                ok = np.all((x[:, r] >= lo) & (x[:, r] <= hi), -1)
                xr = x[ok, r]
                rec['mean'].append(xr.mean(0)); rec['std'].append(xr.std(0))
                rec['logq'].append(lt[r] - log_jac)
                rec['hpd'].append(float((lq[ok, r] > lt[r]).mean()))
                rec['rank'].append((xr < tt[r]).mean(0))
                el, eh = edge_mass(xr)
                rec['elo'].append(el); rec['ehi'].append(eh)
        R = {k: np.array(v) for k, v in rec.items()}
        Tt = T[I, J]
        np.savez(out / f'test_{gname.replace(":", "_")}.npz', sim=I, task=J, flagged=flg[I, J], truth=Tt, **R)
        s, _, _ = post(sbim.t32(cn(cd[None])), a.n_data // a.K)
        x = tn.inv(s[:, 0])
        x = x[np.all((x >= lo) & (x <= hi), 1)]
        np.savez(out / f'data_samples_{gname.replace(":", "_")}.npz', samples=x.astype(np.float32), names=names,
                 lo=lo, hi=hi)
        el, eh = edge_mass(x)
        prior_std = T[tr].std(0)
        g = dict(names=names, npe=vals, n_test=int(len(I)),
                 nll=float(-R['logq'].mean()), nll_se=float(R['logq'].std() / np.sqrt(len(I))),
                 cov68=float((R['hpd'] < .68).mean()), cov95=float((R['hpd'] < .95).mean()),
                 marg68=(np.abs(R['rank'] - .5) < .34).mean(0).tolist(),
                 marg95=(np.abs(R['rank'] - .5) < .475).mean(0).tolist(),
                 std_ratio=(R['std'].mean(0) / prior_std).tolist(), prior_std=prior_std.tolist(),
                 bias_over_std=((R['mean'] - Tt) / R['std']).mean(0).tolist(),
                 data=dict(mean=x.mean(0).tolist(), std=x.std(0).tolist(),
                           q=np.quantile(x, [.025, .16, .5, .84, .975], 0).T.tolist(),
                           std_ratio=(x.std(0) / prior_std).tolist(),
                           edge_lo=el.tolist(), edge_hi=eh.tolist(),
                           edge_lo_pct=[float((R['elo'][:, j] < el[j]).mean()) for j in range(len(names))],
                           edge_hi_pct=[float((R['ehi'][:, j] < eh[j]).mean()) for j in range(len(names))],
                           corr=np.corrcoef(x.T).tolist()),
                 lo=lo.tolist(), hi=hi.tolist())
        res['groups'][gname] = g
        print(f"{a.name} {gname}: NLL {g['nll']:.3f} cov68 {g['cov68']:.2f} cov95 {g['cov95']:.2f} "
              f"std_ratio {np.round(g['std_ratio'], 2)}", flush=True)
    sbim.save_json(res, out / 'results.json')
    sbim.save_json(vars(a), out / 'config.json')


if __name__ == '__main__':
    main()
