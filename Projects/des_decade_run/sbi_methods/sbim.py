"""Shared library of the DES/DECADE SBI methodology study (exploratory; LCDM CPU archive, mock SC issue open).

Two decoupled stages, both written to permanent storage (ROOT):
  compress : features of one or more samples -> summaries for every task and the observed data
             (mse_pp: historical per-parameter MSE; mse_joint: one multi-output MSE MLP; vmim: compressor + NSF on NLL)
  infer    : one or more compressions (concatenated) -> NPE ensemble -> held-out evaluation
Every split comes from one manifest grouped by N-body simulation (splits.json), shared by all experiments:
  fid (16 reference simulations of config/reference/v1, never trained on), test, comp_train, comp_val, npe_train, npe_val.
Nothing is clipped or discarded: flagged (kurtosis-spike) tasks stay in, and are reported separately.
"""
import hashlib
import json
import math
import re
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(os.environ.get('SBIM_ROOT', '/global/cfs/cdirs/m5099/des_decade_run_outputs/sbi_methods/v1'))
FEAT = ROOT / 'features'
REF = Path('/pscratch/sd/m/mgatti/lfm_push_20261205/Projects/des_decade_run/measure/config/reference/v1/provenance.json')
SPIKES = Path('/pscratch/sd/m/mgatti/lfm_push_20261205/Projects/des_decade_run/measure/validation/lcdm_cpu_20261212/spikes.json')
SETS = ['DESY6', 'BFD', 'SGC', 'NGC']
COSMO = ['Omega_m', 'sigma_8']


def code_version():
    here = Path(__file__).resolve().parent
    g = subprocess.run(['git', '-C', str(here), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    files = {p.name: hashlib.sha1(p.read_bytes()).hexdigest()[:12] for p in sorted(here.glob('*.py'))}
    return dict(git=g, files=files)


# ------------------------------------------------------------------ data
def params():
    z = np.load(FEAT / 'params.npz')
    G, gn = z['G'], list(z['global_names'])
    S, sn = z['S'], list(z['per_sample_names'])
    P = {n: G[..., i] for i, n in enumerate(gn)}
    P['S_8'] = P['sigma_8'] * np.sqrt(P['Omega_m'] / .3)
    P['log10_M_c'] = np.log10(P['M_c'])                       # historical compressor target (prior 12.5-15.5)
    for j, s in enumerate(SETS):
        for k, n in enumerate(sn):
            for b in range(4):
                v = S[:, :, j, k, b]
                P[f'{s}:{"m" if n == "dm" else n}_{b}'] = v - 1 if n == 'dm' else v
    return P, z['ia_nla'], list(z['sims']), list(z['tasks'])


def feature_keep(labels, drop_bin0=False, drop_scales=()):
    """Diagnostic feature cuts by label (never the baseline): drop every feature involving tomographic bin 0
    (auto, cross or merged-bin combinations) and/or the given smoothing scales (arcmin)."""
    keep = np.ones(len(labels), bool)
    for i, l in enumerate(labels):
        parts = l.split('|')
        if drop_bin0 and re.search(r':0(\*|\+|$)', parts[1]):
            keep[i] = False
        if drop_scales and parts[2] in {str(x) for x in drop_scales}:
            keep[i] = False
    return keep


def features(stats, samples, drop_bin0=False, drop_scales=(), with_blocks=False):
    """sims x 16 x F for the samples (concatenated in order) and statistic families; data vector; labels
    (+ block id per feature: one block per (statistic family, sample))."""
    Xs, xd, lab, blk = [], [], [], []
    nb = 0
    for st in stats:
        z = np.load(FEAT / f'features_{st}.npz')
        sets = list(z['sets'])
        for s in samples:
            j = sets.index(s)
            l = z['labels'][j].astype(str)
            k = feature_keep(l, drop_bin0, drop_scales)
            Xs.append(z['X'][:, :, j][..., k])
            xd.append(z['x_data'][j][k])
            lab.append(l[k])
            blk.append(np.full(k.sum(), nb))
            nb += 1
    out = (np.concatenate(Xs, -1), np.concatenate(xd), np.concatenate(lab))
    return out + (np.concatenate(blk),) if with_blocks else out


def splits():
    """Grouped by simulation; identical to the 2026-12-12 sanity chain (seed 1234). Saved once in ROOT/splits.json."""
    f = ROOT / 'splits.json'
    if f.exists():
        return {k: np.array(v) for k, v in json.load(open(f))['index'].items()}
    _, _, sims, _ = params()
    fid = np.array([sims.index(s) for s in json.load(open(REF))['simulations']])
    rest = np.random.default_rng(1234).permutation(np.setdiff1d(np.arange(len(sims)), fid))
    n = len(rest)
    te, co, ne = rest[:int(.1 * n)], rest[int(.1 * n):int(.6 * n)], rest[int(.6 * n):]
    sp = dict(fid=fid, test=te, comp_val=co[:len(co) // 10], comp_train=co[len(co) // 10:],
              npe_val=ne[:len(ne) // 10], npe_train=ne[len(ne) // 10:])
    json.dump(dict(note='indices into the archive manifest order; grouped by N-body simulation; seed 1234',
                   index={k: v.tolist() for k, v in sp.items()},
                   sims={k: [sims[i] for i in v] for k, v in sp.items()}), open(f, 'w'), indent=1)
    return sp


def flagged_mask():
    _, _, sims, tasks = params()
    m = np.zeros((len(sims), len(tasks)), bool)
    for f in json.load(open(SPIKES))['flags']:
        m[sims.index(f['sim']), tasks.index(f['task'])] = True
    return m


def ia_mask(ia_nla, mode):
    return {'nla': ia_nla, 'halo': ~ia_nla, 'mixed': np.ones_like(ia_nla)}[mode]


def target_names(spec, samples, ia):
    """cos: Omega_m, sigma_8.  hist: the historical 19-target set adapted to LCDM: Omega_m, S_8, IA (model-specific:
    nla A_IA, eta_IA; halo a_c, eta_c; mixed none), log10 M_c, Omega_b, h, n_s, theta_ej, eta, and per sample source-clustering
    bias_sc_1-4 and m_1-4 (+ dz_1-4 for DECADE samples)."""
    if spec == 'cos':
        return list(COSMO)
    if spec == 'cosS8':
        return ['Omega_m', 'S_8']
    if spec == 'nuis':
        return nuisance_names(samples, ia)
    names = ['Omega_m', 'S_8'] + {'nla': ['A_IA', 'eta_IA'], 'halo': ['IA_a_c', 'IA_eta_c'], 'mixed': []}[ia]
    names += ['log10_M_c', 'Omega_b', 'h', 'n_s', 'theta_ej', 'eta']
    if spec == 'hist':
        for s in samples:
            names += [f'{s}:bias_sc_{b}' for b in range(4)] + [f'{s}:m_{b}' for b in range(4)]
            if s in ('SGC', 'NGC'):
                names += [f'{s}:dz_{b}' for b in range(4)]
    return names


IA_NAMES = {'nla': ['A_IA', 'eta_IA'], 'halo': ['IA_a_c', 'IA_eta_c', 'IA_A_s', 'IA_eta_s', 'IA_f_c'], 'mixed': []}
BARYON_NAMES = ['log10_M_c', 'theta_ej', 'eta']


def nuisance_names(samples, ia):
    """Nuisance-retaining targets: Omega_m, sigma_8, the IA parameters of the model (none for mixed), baryons, and per
    sample the source-clustering bias and slope per bin, m per bin and (DECADE only; DESY6/BFD use paired n(z)
    realisations with dz = 0) dz per bin."""
    names = ['Omega_m', 'sigma_8'] + IA_NAMES[ia] + BARYON_NAMES
    for s in samples:
        names += [f'{s}:bias_sc_{b}' for b in range(4)] + [f'{s}:bias_sc_slope_{b}' for b in range(4)]
        names += [f'{s}:m_{b}' for b in range(4)]
        if s in ('SGC', 'NGC'):
            names += [f'{s}:dz_{b}' for b in range(4)]
    return names


def theta(P, names):
    return np.stack([P[n] for n in names], -1)


# ------------------------------------------------------------------ networks
class SkipMLP(nn.Module):
    """Historical compress.py MLP: LeakyReLU(0.1) trunk + linear skip from input, scalar output."""

    def __init__(self, din, hidden, dout=1):
        super().__init__()
        layers, d = [], din
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LeakyReLU(0.1)]
            d = h
        self.trunk = nn.Sequential(*layers, nn.Linear(d, dout))
        self.skip = nn.Linear(din, dout)

    def forward(self, x):
        return self.trunk(x) + self.skip(x)


def mlp(din, dout, h=256, depth=2):
    layers, d = [], din
    for _ in range(depth):
        layers += [nn.Linear(d, h), nn.SiLU()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, dout))


def nsf(dim, ctx, transforms=5, hidden=(128, 128)):
    import zuko
    return zuko.flows.NSF(features=dim, context=ctx, transforms=transforms, hidden_features=hidden)


def t32(a):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32)


def fit(model, loss_fn, tr, va, lr=1e-3, wd=1e-4, bs=256, max_epochs=400, patience=25, seed=0, onecycle=False,
        val_metric=None, clip=5.0):
    """Generic trainer with early stopping on the validation metric (default: the loss) of grouped validation rows."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n = len(tr[0])
    steps = math.ceil(n / bs)
    if onecycle:
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max_epochs * steps, pct_start=.1,
                                                    div_factor=10, final_div_factor=100)
    else:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.5, patience=8)
    best, state, bad, ep = np.inf, None, 0, 0
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(model, *[t[b] for t in tr])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            if onecycle:
                sched.step()
        model.eval()
        with torch.no_grad():
            v = float(val_metric(model) if val_metric else loss_fn(model, *va))
        if not onecycle:
            sched.step(v)
        if v < best - 1e-6:
            best, bad = v, 0
            state = {k: x.detach().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad > patience:
                break
    model.load_state_dict(state)
    return best, ep


class Norm:
    def __init__(self, x):
        self.m, self.s = x.mean(0), x.std(0)
        self.s = np.where(self.s > 0, self.s, 1.0)

    def __call__(self, x):
        return (x - self.m) / self.s

    def inv(self, y):
        return y * self.s + self.m

    def save(self, path):
        np.savez(path, mean=self.m, std=self.s)


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


def stamp():
    return time.strftime('%Y-%m-%d %H:%M:%S')
