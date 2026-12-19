#!/usr/bin/env python3
"""Posterior-predictive consistency between statistics, calibrated on held-out simulations.

For compressions A (e.g. second moments) and B (a non-Gaussian statistic) of the same sample(s), an NSF ensemble
learns the predictive density q(t_B | t_A) of B's summaries given A's summaries over the simulation prior (training:
npe_train rows, all IA models and nuisances; validation: npe_val).  This is the posterior predictive of B under A's
posterior, marginalised over every parameter and nuisance the simulations vary.  Score s = -log q(t_B | t_A);
p = fraction of held-out test rows with s >= s_data (small p: the data's B summaries are unusual given its A summaries,
compared with simulations where both come from the same model).

usage: ppc.py --a COMP [COMP ...] --b COMP [COMP ...] --label LABEL [--K 3]
Output: ROOT/stats_v1/ppc/<label>.json
"""
import argparse

import numpy as np
import torch

import sbim


def load(comps):
    C = np.concatenate([np.load(sbim.ROOT / 'compress' / c / 'summaries.npy') for c in comps], -1).astype(np.float64)
    d = np.concatenate([np.load(sbim.ROOT / 'compress' / c / 'summaries_data.npy') for c in comps])
    return C, d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--a', nargs='+', required=True)
    ap.add_argument('--b', nargs='+', required=True)
    ap.add_argument('--label', required=True)
    ap.add_argument('--K', type=int, default=3)
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = sbim.ROOT / 'stats_v1' / 'ppc'
    out.mkdir(parents=True, exist_ok=True)
    sp = sbim.splits()
    flg = sbim.flagged_mask()
    CA, dA = load(a.a)
    CB, dB = load(a.b)
    n = CA.shape[0]

    def sel(idx):
        m = np.zeros(CA.shape[:2], bool)
        m[idx] = True
        return m

    tr, va, te = sel(sp['npe_train']), sel(sp['npe_val']), sel(sp['test'])
    na, nb = sbim.Norm(CA[tr]), sbim.Norm(CB[tr])
    flows = []
    nll = lambda m, t, c: -m(c).log_prob(t).mean()
    vals = []
    for k in range(a.K):
        f = sbim.nsf(CB.shape[-1], CA.shape[-1])
        best, ep = sbim.fit(f, nll, (sbim.t32(nb(CB[tr])), sbim.t32(na(CA[tr]))),
                            (sbim.t32(nb(CB[va])), sbim.t32(na(CA[va]))), lr=5e-4, wd=0., seed=3000 + k)
        f.eval()
        flows.append(f)
        vals.append(dict(val_nll=best, epochs=ep))

    def score(cb, ca):
        with torch.no_grad():
            lq = torch.logsumexp(torch.stack([f(sbim.t32(na(ca))).log_prob(sbim.t32(nb(cb))) for f in flows]), 0) - np.log(len(flows))
        return -lq.numpy()

    st = score(CB[te], CA[te])
    sd = float(score(dB[None], dA[None])[0])
    ft = flg[te]
    res = dict(label=a.label, a=a.a, b=a.b, npe=vals, s_data=sd, p=float(np.mean(st >= sd)),
               p_unflagged=float(np.mean(st[~ft] >= sd)), s_test_q=np.quantile(st, [.05, .5, .95, .99]).tolist(),
               n_test=int(len(st)), code=sbim.code_version(), date=sbim.stamp())
    sbim.save_json(res, out / f'{a.label}.json')
    print(f"{a.label}: s_data {sd:.2f}  test median {res['s_test_q'][1]:.2f} 95% {res['s_test_q'][2]:.2f}  p={res['p']:.3f}", flush=True)


if __name__ == '__main__':
    main()
