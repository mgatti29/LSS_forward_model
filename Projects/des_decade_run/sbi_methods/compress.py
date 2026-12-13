#!/usr/bin/env python3
"""Compression stage: features -> summaries for every task (both IA models) and the observed data.

Methods
  mse_pp    historical per-parameter MSE (wl_dr1_sbi compress.py, KB sbi/des-y6-gower-st/mse-compressor): one SkipMLP
            (LeakyReLU trunk + linear skip) per target, AdamW lr 5e-4 wd 1e-2, OneCycle, batch 32, early stopping
            (patience 50) on the grouped-validation RMSE in physical units after clipping, model selection over
            widths x seeds by rmse_val (1 + |rmse_val/rmse_train - 1|), outputs clipped to the training range +-5%.
            Deviations from the historical recipe: grouped (by simulation) validation, reduced grid (--grid), at most
            --epochs epochs (historical 1000).
  mse_joint one SiLU MLP (256-256) with all standardised targets as outputs (the 2026-12-12 sanity-chain compressor).
  vmim      SiLU MLP (256-256) -> k summaries, trained jointly with an NSF q(theta | t) on the NLL of the standardised
            targets (variational mutual-information maximisation); the summaries are the MLP outputs.
Training rows: comp_train simulations (grouped validation: comp_val) of the chosen IA model(s).
Output: ROOT/compress/<name>/{config.json, report.json, input_norm.npz, target_norm.npz, nets/*.pt,
        summaries.npy (sims x 16 x k), summaries_data.npy (k), summary_names.json}

usage: compress.py --samples DESY6 [BFD SGC NGC] --stats mom2 [mom3] --ia {nla,halo,mixed} --method {mse_pp,mse_joint,vmim}
                   --targets {cos,cosS8,shared,hist} [--k 4] [--grid reduced|full|quick] [--epochs 300] [--procs 32]
"""
import argparse
import itertools
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import sbim

GRIDS = {'full': ([(64,), (128, 64), (256, 128, 64), (512, 256, 128, 64), (512, 256, 256, 128, 64), (32, 16), (32,) * 5],
                  [0, 1, 2, 3, 4]),
         'reduced': ([(64,), (256, 128, 64), (512, 256, 128, 64), (32, 16)], [0, 1]),
         'quick': ([(256, 128, 64)], [0])}
_G = {}


def _pp_worker(job):
    j, w, seed = job
    torch.set_num_threads(1)
    X, T, tr, va, lo, hi, epochs = (_G[k] for k in ('X', 'T', 'tr', 'va', 'lo', 'hi', 'epochs'))
    tn = sbim.Norm(T[tr][:, j:j + 1])
    xt, xv = sbim.t32(X[tr]), sbim.t32(X[va])
    yt = sbim.t32(tn(T[tr][:, j:j + 1]))
    model = sbim.SkipMLP(X.shape[1], w)

    def pred(xx):
        return np.clip(tn.inv(model(xx).detach().numpy()), lo[j], hi[j])[:, 0]

    def rmse_val(m):
        return float(np.sqrt(np.mean((pred(xv) - T[va][:, j]) ** 2)))

    mse = lambda m, x, y: ((m(x) - y) ** 2).mean()
    best, ep = sbim.fit(model, mse, (xt, yt), None, lr=5e-4, wd=1e-2, bs=32, max_epochs=epochs, patience=50,
                        seed=seed, onecycle=True, val_metric=rmse_val, clip=1.0)
    rt = float(np.sqrt(np.mean((pred(xt) - T[tr][:, j]) ** 2)))
    return dict(j=j, width=list(w), seed=seed, rmse_val=best, rmse_train=rt, epochs=ep,
                score=best * (1 + abs(best / rt - 1)), state=model.state_dict(), tnorm=(tn.m, tn.s))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--samples', nargs='+', required=True)
    ap.add_argument('--stats', nargs='+', default=['mom2'])
    ap.add_argument('--ia', choices=['nla', 'halo', 'mixed'], required=True)
    ap.add_argument('--method', choices=['mse_pp', 'mse_joint', 'vmim'], required=True)
    ap.add_argument('--targets', default='hist')
    ap.add_argument('--k', type=int, default=4, help='vmim summary dimension')
    ap.add_argument('--grid', default='reduced')
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--procs', type=int, default=32)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--name')
    ap.add_argument('--pca', type=int, default=0, help='block PCA: per (statistic, sample) block with more than '
                    '--pca-min features, keep the leading K whitened components of the standardised training rows')
    ap.add_argument('--pca-min', type=int, default=256)
    ap.add_argument('--drop-bin0', action='store_true', help='DIAGNOSTIC: drop features involving tomographic bin 0')
    ap.add_argument('--drop-scales', nargs='*', type=int, default=[], help='DIAGNOSTIC: drop smoothing scales (arcmin)')
    ap.add_argument('--drop-flagged', action='store_true', help='DIAGNOSTIC: exclude flagged (spike) tasks from training')
    a = ap.parse_args()
    name = a.name or f'{"+".join(a.samples)}__{"+".join(a.stats)}__{a.ia}__{a.method}__{a.targets}' + \
        (f'_k{a.k}' if a.method == 'vmim' else '') + (f'__pca{a.pca}' if a.pca else '') + \
        ('__DIAG_nob0' if a.drop_bin0 else '') + (f'__DIAG_no{"-".join(map(str, a.drop_scales))}' if a.drop_scales else '') + \
        ('__DIAG_noflag' if a.drop_flagged else '')
    out = sbim.ROOT / 'compress' / name
    if (out / 'summaries.npy').exists():
        print('exists', out)
        return
    (out / 'nets').mkdir(parents=True, exist_ok=True)
    P, ia_nla, sims, tasks = sbim.params()
    sp = sbim.splits()
    X, xd, labels, blocks = sbim.features(a.stats, a.samples, a.drop_bin0, a.drop_scales, with_blocks=True)
    names = sbim.target_names(a.targets, a.samples, a.ia)
    T = sbim.theta(P, names)
    rows = sbim.ia_mask(ia_nla, a.ia)
    if a.drop_flagged:
        rows = rows & ~sbim.flagged_mask()

    def sel(idx):
        m = np.zeros(rows.shape, bool)
        m[idx] = True
        return (m & rows).reshape(-1)

    Xf, Tf = X.reshape(-1, X.shape[-1]), T.reshape(-1, T.shape[-1])
    tr, va = sel(sp['comp_train']), sel(sp['comp_val'])
    assert np.all(np.isfinite(Tf[tr | va])), 'non-finite targets in the training rows'
    xn = sbim.Norm(Xf[tr])
    xn.save(out / 'input_norm.npz')
    Xs = xn(Xf)
    xdn = xn(xd[None])
    pca_info = {}
    if a.pca:
        cols, cold = [], []
        for b in np.unique(blocks):
            m = blocks == b
            if m.sum() <= a.pca_min:
                cols.append(Xs[:, m]); cold.append(xdn[:, m])
                continue
            Z = Xs[tr][:, m]
            mu = Z.mean(0)
            U, sv, Vt = np.linalg.svd(Z - mu, full_matrices=False)
            V = Vt[:a.pca].T
            sd_ = (Z - mu) @ V
            sd_ = sd_.std(0)
            np.savez(out / f'pca_block{int(b)}.npz', mean=mu, V=V, std=sd_, cols=np.flatnonzero(m))
            cols.append(((Xs[:, m] - mu) @ V) / sd_); cold.append(((xdn[:, m] - mu) @ V) / sd_)
            pca_info[int(b)] = dict(n_in=int(m.sum()), k=a.pca, var_frac=float((sv[:a.pca] ** 2).sum() / (sv ** 2).sum()))
        Xs, xdn = np.concatenate(cols, 1), np.concatenate(cold, 1)
    rng = Tf[tr].max(0) - Tf[tr].min(0)
    lo, hi = Tf[tr].min(0) - .05 * rng, Tf[tr].max(0) + .05 * rng
    report = dict(name=name, method=a.method, samples=a.samples, stats=a.stats, ia=a.ia, targets=names,
                  n_features=int(X.shape[-1]), n_inputs=int(Xs.shape[1]), pca=pca_info, n_train_rows=int(tr.sum()), n_val_rows=int(va.sum()),
                  code=sbim.code_version(), date=sbim.stamp(), args=vars(a))
    torch.manual_seed(a.seed)

    if a.method == 'mse_pp':
        widths, seeds = GRIDS[a.grid]
        _G.update(X=Xs, T=Tf, tr=tr, va=va, lo=lo, hi=hi, epochs=a.epochs)
        jobs = list(itertools.product(range(len(names)), widths, seeds))
        with get_context('fork').Pool(a.procs) as pool:
            res = pool.map(_pp_worker, jobs, chunksize=1)
        S = np.zeros((Xs.shape[0], len(names)))
        sd = np.zeros(len(names))
        sel_info = {}
        for j, n in enumerate(names):
            cand = [r for r in res if r['j'] == j]
            best = min(cand, key=lambda r: r['score'])
            m = sbim.SkipMLP(Xs.shape[1], best['width'])
            m.load_state_dict(best['state'])
            m.eval()
            tm, ts = best['tnorm']
            with torch.no_grad():
                S[:, j] = np.clip(m(sbim.t32(Xs)).numpy()[:, 0] * ts[0] + tm[0], lo[j], hi[j])
                sd[j] = np.clip(m(sbim.t32(xdn)).numpy()[0, 0] * ts[0] + tm[0], lo[j], hi[j])
            torch.save(dict(state=best['state'], width=best['width'], tnorm=[tm, ts], clip=[lo[j], hi[j]]),
                       out / 'nets' / f'{j:02d}_{n.replace(":", "_")}.pt')
            sel_info[n] = dict(width=best['width'], seed=best['seed'], rmse_val=best['rmse_val'],
                               rmse_train=best['rmse_train'], epochs=best['epochs'], prior_std=float(Tf[tr][:, j].std()),
                               all=[dict(width=r['width'], seed=r['seed'], rmse_val=r['rmse_val'], rmse_train=r['rmse_train'])
                                    for r in cand])
        report['selection'] = sel_info
        snames = names
    else:
        tn = sbim.Norm(Tf[tr])
        tn.save(out / 'target_norm.npz')
        xt, xv = sbim.t32(Xs[tr]), sbim.t32(Xs[va])
        yt, yv = sbim.t32(tn(Tf[tr])), sbim.t32(tn(Tf[va]))
        if a.method == 'mse_joint':
            model = sbim.mlp(Xs.shape[1], len(names))
            loss = lambda m, x, y: ((m(x) - y) ** 2).mean()
            best, ep = sbim.fit(model, loss, (xt, yt), (xv, yv), seed=a.seed)
            model.eval()
            with torch.no_grad():
                S = tn.inv(model(sbim.t32(Xs)).numpy())
                sd = tn.inv(model(sbim.t32(xdn)).numpy())[0]
            snames = names
            report['val_mse_std'] = best
            report['val_rmse'] = dict(zip(names, np.sqrt(np.mean((S[va] - Tf[va]) ** 2, 0)).tolist()))
            torch.save(model.state_dict(), out / 'nets' / 'mse_joint.pt')
        else:
            class VM(nn.Module):
                def __init__(s):
                    super().__init__()
                    s.c = sbim.mlp(Xs.shape[1], a.k)
                    s.f = sbim.nsf(len(names), a.k)

            model = VM()
            loss = lambda m, x, y: -m.f(m.c(x)).log_prob(y).mean()
            best, ep = sbim.fit(model, loss, (xt, yt), (xv, yv), lr=5e-4, seed=a.seed)
            model.eval()
            with torch.no_grad():
                S = model.c(sbim.t32(Xs)).numpy()
                sd = model.c(sbim.t32(xdn)).numpy()[0]
            snames = [f'vmim_t{i}' for i in range(a.k)]
            report['val_nll_std'] = best
            torch.save(model.state_dict(), out / 'nets' / 'vmim.pt')
        report['epochs'] = ep
    np.save(out / 'summaries.npy', S.reshape(X.shape[0], X.shape[1], -1).astype(np.float32))
    np.save(out / 'summaries_data.npy', np.asarray(sd, np.float64))
    sbim.save_json(snames, out / 'summary_names.json')
    sbim.save_json(report, out / 'report.json')
    sbim.save_json(vars(a), out / 'config.json')
    print('done', name, flush=True)


if __name__ == '__main__':
    main()
