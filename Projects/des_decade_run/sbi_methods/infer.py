#!/usr/bin/env python3
"""Inference stage: summaries of one or more compressions -> NPE ensemble on (Omega_m, sigma_8) -> held-out evaluation.

Context = concatenation of the compressions' summaries of the SAME task (separate compression + joint NPE when several
single-sample compressions are given; direct joint compression when one multi-sample compression is given).
NPE: K zuko NSFs (5 transforms, hidden 128-128), AdamW 5e-4, batch 256, early stopping on npe_val simulations;
posterior = equal-weight mixture of the K members, truncated to the simulated parameter box.
Training rows: npe_train simulations, IA model(s) --ia.  Evaluation: every task of the test simulations (both IA models,
so cross-model behaviour is measured) and of the 16 near-fiducial simulations; observed data (stored, not used for any
methodological choice).
Metrics (physical units): NLL = -log q(theta_true) (lower is better; the primary comparison metric), posterior sigma
of Omega_m, sigma_8, S_8, marginal 68/95% coverage, 2D HPD coverage, mean/std of pulls; per IA model, all rows and
one task per simulation, flagged tasks separately.
Output: ROOT/infer/<name>/{config.json, results.json, rows.npz, npe_k*.pt, context_norm.npz, theta_norm.npz, data_samples.npy}

usage: infer.py --comp NAME [NAME ...] --ia {nla,halo,mixed} [--K 3] [--name NAME] [--threads 8]
"""
import argparse
import json

import numpy as np
import torch

import sbim

N_SAMP = 1000


def mixture_eval(flows, c, theta_t, n=N_SAMP, box=None):
    """For a batch of contexts c (B x k): samples (n*K x B x 2), log q of samples and of theta_t (B x 2) under the
    equal-weight mixture (standardised space)."""
    K = len(flows)
    with torch.no_grad():
        ds = [f(c) for f in flows]
        s = torch.cat([d.sample((n,)) for d in ds], 0)                      # nK x B x 2
        lq = torch.logsumexp(torch.stack([d.log_prob(s) for d in ds]), 0) - np.log(K)
        lt = torch.logsumexp(torch.stack([d.log_prob(theta_t) for d in ds]), 0) - np.log(K)
    return s.numpy(), lq.numpy(), lt.numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--comp', nargs='+', required=True)
    ap.add_argument('--ia', choices=['nla', 'halo', 'mixed'], required=True)
    ap.add_argument('--K', type=int, default=3)
    ap.add_argument('--name')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--drop-flagged', action='store_true', help='DIAGNOSTIC: exclude flagged tasks from NPE training')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    name = a.name or f'{"|".join(a.comp)}__npe_{a.ia}_K{a.K}' + ('__DIAG_noflag' if a.drop_flagged else '')
    out = sbim.ROOT / 'infer' / name.replace('|', '++')
    if (out / 'results.json').exists():
        print('exists', out)
        return
    out.mkdir(parents=True, exist_ok=True)
    P, ia_nla, sims, tasks = sbim.params()
    sp = sbim.splits()
    flg = sbim.flagged_mask()
    C = np.concatenate([np.load(sbim.ROOT / 'compress' / c / 'summaries.npy') for c in a.comp], -1).astype(np.float64)
    cd = np.concatenate([np.load(sbim.ROOT / 'compress' / c / 'summaries_data.npy') for c in a.comp])
    T = sbim.theta(P, sbim.COSMO)
    rows = sbim.ia_mask(ia_nla, a.ia)
    if a.drop_flagged:
        rows = rows & ~flg

    def sel(idx, use_rows=True):
        m = np.zeros(rows.shape, bool)
        m[idx] = True
        return m & rows if use_rows else m

    tr, va = sel(sp['npe_train']), sel(sp['npe_val'])
    cn = sbim.Norm(C[tr])
    tn = sbim.Norm(T[tr])
    cn.save(out / 'context_norm.npz')
    tn.save(out / 'theta_norm.npz')
    lo, hi = T.reshape(-1, 2).min(0), T.reshape(-1, 2).max(0)
    flows, vals = [], []
    nll = lambda m, t, c: -m(c).log_prob(t).mean()
    for k in range(a.K):
        f = sbim.nsf(2, C.shape[-1])
        best, ep = sbim.fit(f, nll, (sbim.t32(tn(T[tr])), sbim.t32(cn(C[tr]))), (sbim.t32(tn(T[va])), sbim.t32(cn(C[va]))),
                            lr=5e-4, wd=0., seed=1000 + k)
        f.eval()
        flows.append(f)
        vals.append(dict(val_nll=best, epochs=ep))
        torch.save(f.state_dict(), out / f'npe_k{k}.pt')
    log_jac = float(np.sum(np.log(tn.s)))                                    # physical log q = std log q - log_jac

    def evaluate(mask):
        I, J = np.nonzero(mask)
        rec = {k: [] for k in ('sim', 'task', 'nla', 'flagged', 'truth', 'mean', 'std', 'logq', 'hpd', 'rank')}
        for b0 in range(0, len(I), 128):
            ii, jj = I[b0:b0 + 128], J[b0:b0 + 128]
            c = sbim.t32(cn(C[ii, jj]))
            tt = T[ii, jj]
            s, lq, lt = mixture_eval(flows, c, sbim.t32(tn(tt)))
            sp_ = tn.inv(s)                                                      # nK x B x 2 physical
            ok = np.all((sp_ >= lo) & (sp_ <= hi), -1)
            for r in range(len(ii)):
                x = sp_[ok[:, r], r]
                S = np.c_[x, x[:, 1] * np.sqrt(x[:, 0] / .3)]
                tr3 = np.r_[tt[r], tt[r, 1] * np.sqrt(tt[r, 0] / .3)]
                rec['sim'].append(ii[r]); rec['task'].append(jj[r]); rec['nla'].append(ia_nla[ii[r], jj[r]])
                rec['flagged'].append(flg[ii[r], jj[r]]); rec['truth'].append(tr3)
                rec['mean'].append(S.mean(0)); rec['std'].append(S.std(0))
                rec['logq'].append(lt[r] - log_jac)
                rec['hpd'].append(float((lq[ok[:, r], r] > lt[r]).mean()))
                rec['rank'].append((S < tr3).mean(0))
        return {k: np.array(v) for k, v in rec.items()}

    def metrics(R, m):
        if m.sum() == 0:
            return None
        pull = (R['mean'][m] - R['truth'][m]) / R['std'][m]
        return dict(n=int(m.sum()), nll=float(-R['logq'][m].mean()), nll_se=float(R['logq'][m].std() / np.sqrt(m.sum())),
                    sigma=R['std'][m].mean(0).tolist(), cov68=float((R['hpd'][m] < .68).mean()),
                    cov95=float((R['hpd'][m] < .95).mean()),
                    marg68=(np.abs(R['rank'][m] - .5) < .34).mean(0).tolist(),
                    pull_mean=pull.mean(0).tolist(), pull_std=pull.std(0).tolist())

    test = evaluate(sel(sp['test'], False))
    fid = evaluate(sel(sp['fid'], False))
    one = np.zeros(len(test['sim']), bool)
    r = np.random.default_rng(7)
    for ia in (True, False):                                                  # one task per simulation and IA model
        for s in np.unique(test['sim']):
            c = np.flatnonzero((test['sim'] == s) & (test['nla'] == ia))
            one[r.choice(c)] = True
    res = dict(name=name, comp=a.comp, ia_train=a.ia, K=a.K, n_context=int(C.shape[-1]), npe=vals,
               n_train_rows=int(tr.sum()), code=sbim.code_version(), date=sbim.stamp(), test={}, fid={})
    for lab, m in (('nla', test['nla']), ('halo', ~test['nla']), ('all', np.ones_like(test['nla']))):
        res['test'][lab] = metrics(test, m)
        res['test'][lab + '_one_per_sim'] = metrics(test, m & one)
        res['test'][lab + '_unflagged'] = metrics(test, m & ~test['flagged'])
        res['fid'][lab] = metrics(fid, {'nla': fid['nla'], 'halo': ~fid['nla'], 'all': np.ones_like(fid['nla'])}[lab])
    res['test']['flagged'] = metrics(test, test['flagged'])
    # observed data (stored only)
    s, _, _ = mixture_eval(flows, sbim.t32(cn(cd[None])), sbim.t32(np.zeros((1, 2))), n=7000)
    x = tn.inv(s[:, 0])
    x = x[np.all((x >= lo) & (x <= hi), 1)]
    np.save(out / 'data_samples.npy', x.astype(np.float32))
    np.savez(out / 'rows.npz', **{f'test_{k}': v for k, v in test.items()}, **{f'fid_{k}': v for k, v in fid.items()})
    sbim.save_json(res, out / 'results.json')
    sbim.save_json(vars(a), out / 'config.json')
    t = res['test'][a.ia if a.ia != 'mixed' else 'all']
    print(f"done {name}: NLL {t['nll']:.3f}+-{t['nll_se']:.3f} sigma {np.round(t['sigma'], 4)} cov68 {t['cov68']:.2f} "
          f"cov95 {t['cov95']:.2f}", flush=True)


if __name__ == '__main__':
    main()
