#!/usr/bin/env python3
"""Paired held-out NLL differences between inference runs (same test rows), with s.e. from per-simulation means
(rows of one simulation are correlated). Output ROOT/infer_paired.json/.txt. Positive delta = B better than A."""
import json
import numpy as np
import sbim

R = sbim.ROOT / 'infer'


def load(n):
    d = np.load(R / n.replace('|', '++') / 'rows.npz')
    return d['test_logq'], d['test_sim'], d['test_nla']


def comp(a, b, ev):
    la, s, nla = load(a)
    lb, s2, _ = load(b)
    assert np.array_equal(s, s2)
    m = nla if ev == 'nla' else ~nla
    d = (lb - la)[m]
    per = np.array([d[s[m] == k].mean() for k in np.unique(s[m])])
    return float(d.mean()), float(per.std(ddof=1) / np.sqrt(len(per)))


def nm(samples, ia, meth, tia=None):
    return f'{samples}__mom2__{ia}__{meth}__npe_{tia or ia}_K3'


def sep(samples, ia, meth):
    return '|'.join(f'{s}__mom2__{ia}__{meth}' for s in samples.split('+')) + f'__npe_{ia}_K3'


C = []
for S in ['DESY6', 'BFD', 'SGC', 'NGC', 'SGC+NGC', 'DESY6+BFD+SGC+NGC']:
    for m in ['mse_pp__hist', 'vmim__cos_k4']:
        for ev in ('nla', 'halo'):
            C.append((f'IA {S} {m} eval {ev}: matched-model vs mixed training', nm(S, ev, m), nm(S, 'mixed', m), ev))
            other = 'halo' if ev == 'nla' else 'nla'
            C.append((f'IA {S} {m} eval {ev}: wrong-model vs matched training', nm(S, other, m), nm(S, ev, m), ev))
    for ev in ('nla', 'halo'):
        C.append((f'COMP {S} eval {ev}: mse_pp_hist -> mse_joint_hist', nm(S, 'mixed', 'mse_pp__hist'), nm(S, 'mixed', 'mse_joint__hist'), ev))
        C.append((f'COMP {S} eval {ev}: mse_joint_hist -> mse_joint_cos', nm(S, 'mixed', 'mse_joint__hist'), nm(S, 'mixed', 'mse_joint__cos'), ev))
        C.append((f'COMP {S} eval {ev}: mse_joint_cos -> vmim', nm(S, 'mixed', 'mse_joint__cos'), nm(S, 'mixed', 'vmim__cos_k4'), ev))
for S in ['SGC+NGC', 'DESY6+BFD+SGC+NGC']:
    for m in ['mse_pp__hist', 'mse_joint__hist', 'vmim__cos_k4']:
        for ev in ('nla', 'halo'):
            C.append((f'JOINT {S} {m} eval {ev}: separate -> direct', sep(S, 'mixed', m), nm(S, 'mixed', m), ev))
for m in ['vmim__cos_k4', 'mse_pp__hist']:
    for ev in ('nla', 'halo'):
        C.append((f'COMBO {m} eval {ev}: NGC -> SGC+NGC (direct)', nm('NGC', 'mixed', m), nm('SGC+NGC', 'mixed', m), ev))
        C.append((f'COMBO {m} eval {ev}: DESY6 -> all four (direct)', nm('DESY6', 'mixed', m), nm('DESY6+BFD+SGC+NGC', 'mixed', m), ev))
        C.append((f'COMBO {m} eval {ev}: DESY6 vs BFD', nm('BFD', 'mixed', m), nm('DESY6', 'mixed', m), ev))
out, lines = [], []
for lab, a, b, ev in C:
    try:
        d, se = comp(a, b, ev)
    except FileNotFoundError as e:
        lines.append(f'{lab}: missing {e}')
        continue
    out.append(dict(label=lab, A=a, B=b, eval=ev, delta=d, se=se))
    lines.append(f'{lab:80s} dlogq {d:+.3f} +- {se:.3f}')
open(sbim.ROOT / 'infer_paired.txt', 'w').write('\n'.join(lines) + '\n')
sbim.save_json(out, sbim.ROOT / 'infer_paired.json')
print('\n'.join(lines))
