#!/usr/bin/env python3
"""SC residual-injection test for the FINAL production SBI networks (prepared 2026-12-31; config-driven).

Question: how far does the trained production posterior move when the measured SC residual D of each validation test
is applied to otherwise correct held-out mocks?  The end-to-end counterpart of the compressed-Fisher diagnostic.

Configuration: production_injection_config.json (one entry per run; see 'status' there).  For each sample S and each
compression c listed (compress.py format: vmim or mse_joint head, optional block PCA pca_block*.npz) with its NPE
ensemble (<c><infer_suffix>: npe_k*.pt, context_norm.npz, theta_norm.npz):
  rows    every task of the 'npe_val' simulations of splits.json, ONLY.  'test' and 'fid' are never read: X.npy inside the
          uncompressed features npz is memory-mapped and sliced to npe_val; asserted.
  D_r     residual realisations on the archive feature labels; sources (each optional, skipped when the file is absent):
            resid   <plan31>/resid/resid_<S>.npz      T2|m (Test 2, Wiener replacement), RC|m (real catalogues, noise only)
            map     <plan31>/map/map_<S>.npz          T1|*, T3|*, FL|* (MTNG, mapped to the production vector: approximate)
            survey  <survey_mtng>/resid_<S>.npz        T1s|*, T3s|*, FLs|* (survey-matched MTNG; no mapping; future)
  x'_r    = x - D_r (D = model - reference, so x - D is the reference-like vector; the shift then has the sign of the
          Fisher diagnostic).  Non-finite / unmatched elements are left unchanged (matched fraction reported).
  shift   dS8_r = <mean S8(x'_r) - mean S8(x)>_rows / <sigma S8(x)>_rows (equal-weight mixture of the K flows, truncated
          to the prior box, NS samples per flow, fixed torch seed shared by x and x'); likewise Omega_m.
  report  mean over r, single-realisation scatter, error of the mean; the compressed-Fisher prediction for the same D_r
          (707-simulation template tpl_<S>_clean.npz, families of the compression; sec_ab_707.Est) for comparison.
  check   base summaries vs the stored summaries.npy of the same rows (max abs difference; must be ~0).
  caveats the prior box uses the (Om, s8) labels of all archive rows incl. test/fid (labels only); npe_val was used for
          early stopping of the NPE, so its rows are not strictly out-of-sample.
Results are labelled with the run's 'status' from the config; only a run with status 'production' and frozen=true is
a production validation.  Anything else is a network-response diagnostic.
usage: production_injection.py RUN SAMPLE [--ns 400] -> <out_dir>/inject_<RUN>_<S>.json"""
import argparse
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/'production_injection_config.json').read_text())


def npz_member(path, name):
    zf = zipfile.ZipFile(path)
    info = zf.getinfo(name)
    assert info.compress_type == 0, f'{path}:{name} is compressed; memory-mapped slicing impossible'
    with open(path, 'rb') as fh:
        fh.seek(info.header_offset)
        h = fh.read(30)
        off = info.header_offset + 30 + int.from_bytes(h[26:28], 'little') + int.from_bytes(h[28:30], 'little')
        fh.seek(off)
        ver = np.lib.format.read_magic(fh)
        shape, fortran, dtype = np.lib.format._read_array_header(fh, ver)
        data = fh.tell()
    return np.memmap(path, dtype=dtype, mode='r', offset=data, shape=shape, order='F' if fortran else 'C')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('sample')
    ap.add_argument('--ns', type=int, default=400)
    a = ap.parse_args()
    run = CFG['runs'][a.run]
    S = a.sample
    os.environ['SBIM_ROOT'] = run['sbim_root']
    sys.path.insert(0, run['sbim_code'])
    import torch
    import sbim
    sys.path.insert(0, str(HERE.parent))
    from sec_ab_707 import Est
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 16)))
    ROOT = Path(run['sbim_root'])
    assert Path(sbim.ROOT) == ROOT
    sp = json.loads((ROOT/'splits.json').read_text())
    VAL = sorted(sp['index']['npe_val'])
    assert not (set(VAL) & (set(sp['index']['test']) | set(sp['index']['fid']))), 'only npe_val rows may be used'
    out_dir = Path(CFG['out_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    plan31 = Path(CFG['plan31'])

    def features(stats, samples):
        Xs, lab, blk, nb = [], [], [], 0
        for st in stats:
            f = ROOT/'features'/f'features_{st}.npz'
            z = np.load(f, allow_pickle=True)
            sets = list(z['sets'])
            X = npz_member(f, 'X.npy')
            for s in samples:
                j = sets.index(s)
                l = z['labels'][j].astype(str)
                k = sbim.feature_keep(l)
                Xs.append(np.stack([np.asarray(X[i][:, j][..., k], dtype=np.float64) for i in VAL]))
                lab.append(l[k])
                blk.append(np.full(k.sum(), nb))
                nb += 1
        return np.concatenate(Xs, -1), np.concatenate(lab), np.concatenate(blk)

    def compressor(name):
        d = ROOT/'compress'/name
        cfg = json.loads((d/'config.json').read_text())
        rep = json.loads((d/'report.json').read_text())
        xn = np.load(d/'input_norm.npz')
        sd = np.where(xn['std'] > 0, xn['std'], 1.0)
        pcas = {int(p.stem.replace('pca_block', '')): np.load(p) for p in d.glob('pca_block*.npz')}
        nin = rep.get('n_inputs', rep['n_features'])
        import torch.nn as nn
        if cfg['method'] == 'vmim':
            class VM(nn.Module):
                def __init__(s):
                    super().__init__()
                    s.c = sbim.mlp(nin, cfg['k'])
                    s.f = sbim.nsf(len(rep['targets']), cfg['k'])
            net = VM()
            net.load_state_dict(torch.load(d/'nets'/'vmim.pt'))
            head = lambda z: net.c(z)
        elif cfg['method'] == 'mse_joint':
            net = sbim.mlp(nin, len(rep['targets']))
            net.load_state_dict(torch.load(d/'nets'/'mse_joint.pt'))
            tn = np.load(d/'target_norm.npz')
            head = lambda z: net(z)*torch.as_tensor(tn['std'], dtype=torch.float32) + torch.as_tensor(tn['mean'], dtype=torch.float32)
        else:
            raise NotImplementedError(cfg['method'])
        net.eval()

        def apply(X, blocks):
            Xs = (X - xn['mean'])/sd
            if pcas:
                cols = []
                for b in np.unique(blocks):
                    m = blocks == b
                    if b in pcas:
                        p = pcas[b]
                        assert np.array_equal(p['cols'], np.flatnonzero(m))
                        cols.append(((Xs[:, m] - p['mean']) @ p['V'])/p['std'])
                    else:
                        cols.append(Xs[:, m])
                Xs = np.concatenate(cols, 1)
            with torch.no_grad():
                return head(sbim.t32(Xs)).numpy().astype(np.float64)
        return apply, cfg

    P = np.load(ROOT/'features'/'params.npz', allow_pickle=True)
    # prior box: min/max of the (Om, s8) LABELS over ALL archive rows, test and fid included (labels only; no test/fid
    # feature is read).  Same disclosure as template/sec5_build.py.
    T = P['G'][..., :2].reshape(-1, 2)
    lo, hi = T.min(0), T.max(0)

    def posterior(inf, C):
        d = ROOT/'infer'/inf
        cn, tn = np.load(d/'context_norm.npz'), np.load(d/'theta_norm.npz')
        flows = []
        for p in sorted(d.glob('npe_k*.pt')):
            f = sbim.nsf(2, len(cn['mean']))
            f.load_state_dict(torch.load(p))
            f.eval()
            flows.append(f)
        torch.manual_seed(0)
        c = sbim.t32((C - cn['mean'])/np.where(cn['std'] > 0, cn['std'], 1))
        with torch.no_grad():
            s = torch.cat([fl(c).sample((a.ns,)) for fl in flows], 0).numpy()*tn['std'] + tn['mean']
        w = np.all((s >= lo) & (s <= hi), -1).astype(float)
        s8 = s[..., 1]*np.sqrt(s[..., 0]/0.3)
        m = lambda x: (x*w).sum(0)/w.sum(0)
        return m(s8), np.sqrt(m(s8**2) - m(s8)**2), m(s[..., 0]), np.sqrt(m(s[..., 0]**2) - m(s[..., 0])**2)

    R = {}
    srcs = {'resid': plan31/'resid'/f'resid_{S}.npz', 'map': plan31/'map'/f'map_{S}.npz',
            'survey': Path(CFG['survey_mtng'])/f'resid_{S}.npz'}
    for src, f in srcs.items():
        if src not in run['residual_sources'] or not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        labs = [str(l) for l in z['labels']]
        for k in z.files:
            if k != 'labels' and z[k].ndim == 2 and any(k.startswith(p) for p in run['residual_sets']):
                R[k] = (labs, z[k])
    E = Est(plan31/'template'/f'tpl_{S}_clean.npz')
    res = {'run': a.run, 'status': run['status'], 'frozen': run['frozen'], 'sample': S, 'rows': len(VAL)*16,
           'ns_per_flow': a.ns, 'residual_sets': sorted(R)}
    for comp in run['compressions']:
        name = comp.format(S=S)
        apply, cfg = compressor(name)
        X, lab, blocks = features(cfg['stats'], cfg['samples'])
        Xv = X.reshape(-1, X.shape[-1])
        base = apply(Xv, blocks)
        stored = np.load(ROOT/'compress'/name/'summaries.npy', mmap_mode='r')
        chk = float(np.max(np.abs(np.stack([stored[i] for i in VAL]).reshape(-1, base.shape[1]) - base)))
        inf = name + run['infer_suffix']
        m0, sd0, o0, osd0 = posterior(inf, base)
        heads = sorted({l.split('|')[0] for l in lab})
        fam = np.array([l.split('|')[0] for l in E.lab])
        fsel = np.isin(fam, heads) & np.isfinite(np.diag(E.C))
        out = {'base_vs_stored_maxabs': chk, 'sigma_S8_mean': float(sd0.mean()), 'sigma_Om_mean': float(osd0.mean()),
               'families': heads}
        for key, (labs, D) in R.items():
            pos = {l: i for i, l in enumerate(labs)}
            cols = np.array([pos.get(l, -1) for l in lab])
            zs, zo = [], []
            for d in D:
                Xp = Xv.copy()
                dd = np.where(cols >= 0, d[np.maximum(cols, 0)], np.nan)
                ok = np.isfinite(dd)
                Xp[:, ok] -= dd[ok]
                m1, _, o1, _ = posterior(inf, apply(Xp, blocks))
                zs.append(np.mean(m1 - m0)/np.mean(sd0))
                zo.append(np.mean(o1 - o0)/np.mean(osd0))
            zs, zo = np.array(zs), np.array(zo)
            n = len(zs)
            tix = {l: i for i, l in enumerate(labs)}
            Dt = np.array([[d[tix[l]] if l in tix else np.nan for l in E.lab] for d in D])
            sel = fsel & np.all(np.isfinite(Dt), 0)
            fz = E.shifts(sel, np.nan_to_num(Dt))
            out[key] = dict(dS8=float(zs.mean()), dS8_scatter=float(zs.std(ddof=1)), dS8_err=float(zs.std(ddof=1)/np.sqrt(n)),
                            dOm=float(zo.mean()), dOm_scatter=float(zo.std(ddof=1)), dOm_err=float(zo.std(ddof=1)/np.sqrt(n)),
                            n=n, matched_fraction=float(np.mean(cols >= 0)),
                            fisher_dS8=float(fz['S8'][0].mean()), fisher_dOm=float(fz['Om'][0].mean()))
            print(a.run, S, name.split('__')[1], key, f"dS8 {zs.mean():+.3f}±{zs.std(ddof=1)/np.sqrt(n):.3f} "
                  f"(Fisher {fz['S8'][0].mean():+.3f}) dOm {zo.mean():+.3f}±{zo.std(ddof=1)/np.sqrt(n):.3f} "
                  f"(Fisher {fz['Om'][0].mean():+.3f})", flush=True)
        res[name] = out
    f = out_dir/f'inject_{a.run}_{S}.json'
    f.write_text(json.dumps(res, indent=1))
    print('saved', f)


if __name__ == '__main__':
    main()
