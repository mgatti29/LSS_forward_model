#!/usr/bin/env python3
"""i3PCF with and without the harmonic band limit of the shear (statistics.i3pcf.bandlimit, 50 <= l <= 2000, E and B),
in units of the mock scatter.

measure (one sample per process, one A100-80GB):
  --hist FILE...  historical Gower St maps (maps_Gower_baryonified_<rot>_<b>_<noise>_<S>.h5, simulation frame, many
                  cosmologies): production per-bin weighted mean subtraction, then unfiltered (historical estimator)
                  and band-limited inputs (summary_statistics.bandlimit_sparse), same footprint, weights, pair files
                  and engine (summary_statistics_gpu.I3PCFGPU).
  --sim DIR       production-format mocks of one simulation through measure_mocks.i3pcf_inputs with the band limit off
                  and on (exactly the drivers' input path; BFD included), and a check that the GPU driver's prefetch
                  path (measure_gpu.prepare, E/B analysis shared with the dST mass maps) gives the same band-limited
                  bins bit for bit.
analyse OUT...  per sample: shift mean(F - U)/sigma, rms(F - U)/sigma per realisation, corr(F, U), sigma_F/sigma_U per
                feature and per scale; sigma = scatter of the unfiltered features over the mocks (all mocks; also the
                robust 1.4826 MAD) and, for the historical set, the within-simulation scatter (two realisations per
                simulation).  --max-e JSON --max-e-cut X drops realisations with a stored pixel |e| > X (historical
                Gower St maps contain unphysical pixels up to |e| ~ 200 from the old source-clustering weight).

usage: compare_i3pcf_bandlimit.py measure OUT --sample S (--hist FILE... | --sim DIR [--models ..])
       compare_i3pcf_bandlimit.py analyse REPORT_DIR OUT1 [OUT2 ...]
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[3]))
import measure_mocks as mm   # noqa: E402
from LSS_forward_model import summary_statistics as ss   # noqa: E402

BAND = (50, 2000)


def load_bins(path):
    import h5py
    with h5py.File(path, 'r') as f:
        return [{k: f[str(b)][k][()] for k in ('idx_', 'e1', 'e2')} for b in range(4)]


def subtract_mean(bins, fp, W, src):
    """Production per-bin weighted mean (weights of the i3PCF footprint, pulled to the stored frame), valid pixels."""
    store = fp if src is None else src[fp]
    lut = np.full(12 * 1024 ** 2, -1, np.int64)
    lut[store] = np.arange(fp.size)
    out = []
    for b, m in enumerate(bins):
        mu = ss.weighted_mean_shear(m['e1'], m['e2'], W[b, lut[m['idx_']]].astype(np.float64))
        out.append(dict(m, e1=m['e1'] - mu[0], e2=m['e2'] - mu[1]))
    return out


def measure(a):
    import cupy as cp
    from LSS_forward_model import summary_statistics_gpu as G
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path(a.config).read_text())
    S = a.sample
    names = cfg['sets'][S]['fields']
    fp, W, pairs = mm.i3pcf_footprint(cfg, S, len(names))
    t0 = time.time()
    est = G.I3PCFGPU(fp, W, pairs=pairs)
    rec = dict(sample=S, init_s=time.time() - t0, band=BAND, pairs=pairs)
    U, F, ids, t_meas, t_band = [], [], [], [], []
    src_cache = {}

    def run(bins, r, mirror):
        key = ('sim', r) if r is not None else 'data'
        src = None
        if r is not None and key not in est.maps._lut:
            src = src_cache.setdefault(r, ss.frame_pixels(1024, r))
        cp.cuda.Device().synchronize()
        t = time.time()
        v = est(bins, key=key, src=src, mirror=mirror)
        cp.cuda.Device().synchronize()
        t_meas.append(time.time() - t)
        return v

    if a.hist:
        for path in a.hist:
            p = Path(path)
            r = int(p.name.split('_')[3])
            src = src_cache.setdefault(r, ss.frame_pixels(1024, r)) if r else None
            bins = subtract_mean(load_bins(p), fp, W, src)
            t = time.time()
            band = [ss.bandlimit_sparse(x, 1024, *BAND) for x in bins]
            t_band.append(time.time() - t)
            U.append(run(bins, r if r else None, bool(ss.MIRROR[r])))
            F.append(run(band, r if r else None, bool(ss.MIRROR[r])))
            ids.append(f'{p.parent.name}/{p.name}')
            print(len(ids), ids[-1], f'band {t_band[-1]:.1f} s, i3pcf {t_meas[-2]:.1f}+{t_meas[-1]:.1f} s', flush=True)
    else:
        cfg_u, cfg_f = copy.deepcopy(cfg), copy.deepcopy(cfg)
        cfg_u['statistics']['i3pcf']['bandlimit'] = None
        cfg_f['statistics']['i3pcf']['bandlimit'] = dict(lmin=BAND[0], lmax=BAND[1])
        tasks = [(m, b, r) for m in a.models for b in a.baryons for r in a.rots]
        for m, b, r in tasks:
            mock_u, mock_f = mm.Mock(a.sim, m, b, r, cfg_u), mm.Mock(a.sim, m, b, r, cfg_f)
            obs, bins_u, src, mirror = mm.i3pcf_inputs(mock_u, cfg_u, names)
            t = time.time()
            _, bins_f, _, _ = mm.i3pcf_inputs(mock_f, cfg_f, names)
            t_band.append(time.time() - t)
            rot = r if src is not None else None
            U.append(run(bins_u, rot, mirror))
            F.append(run(bins_f, rot, mirror))
            ids.append(f'{Path(a.sim).name}/{m}_b{b}_r{r}')
            print(len(ids), ids[-1], f'inputs+band {t_band[-1]:.1f} s, i3pcf {t_meas[-2]:.1f}+{t_meas[-1]:.1f} s', flush=True)
        # GPU driver prefetch path: band limit sharing the mass maps' E/B analysis == own analysis, bit for bit
        import measure_gpu as mg
        m, b, r = tasks[-1]
        todo = {S: [('dst_complex_P00', 'x'), ('i3pcf', 'y')]}
        prep, _, tim = mg.prepare((a.sim, m, b, r), cfg_f, todo)
        _, ref, _, _ = mm.i3pcf_inputs(mm.Mock(a.sim, m, b, r, cfg_f), cfg_f, names)
        got = prep[('i3pcf', S)][1]
        rec['driver_shared_EB_bitwise'] = bool(mg.i3pcf_shares_EB(cfg_f)) and all(
            np.array_equal(x['e1'], y['e1'], equal_nan=True) and np.array_equal(x['e2'], y['e2'], equal_nan=True)
            and np.array_equal(x['idx_'], y['idx_']) for x, y in zip(got, ref))
        rec['driver_prepare_timings'] = tim
        print('driver shared E/B == own analysis:', rec['driver_shared_EB_bitwise'], tim, flush=True)
    rec.update(n=len(ids), ids=ids, s_per_i3pcf=float(np.median(t_meas)), s_per_bandlimit_set=float(np.median(t_band)),
               pool_peak_GB=cp.get_default_memory_pool().total_bytes() / 1e9)
    np.savez(out / 'features.npz', U=np.array(U), F=np.array(F), ids=np.array(ids))
    (out / 'meta.json').write_text(json.dumps(rec, indent=1))


def pct(x, ps=(50, 90, 99, 100)):
    return {p: float(np.percentile(x, p)) for p in ps}


def analyse(a):
    from LSS_forward_model.summary_statistics_gpu import n_features
    rep_dir = Path(a.report)
    rep_dir.mkdir(parents=True, exist_ok=True)
    R, plots = {}, []
    for d in map(Path, a.outs):
        meta = json.loads((d / 'meta.json').read_text())
        z = np.load(d / 'features.npz')
        U, F, ids = z['U'], z['F'], [str(x) for x in z['ids']]
        n_all, dropped = len(ids), []
        if a.max_e and meta['sample'] in a.max_e_data:
            me = a.max_e_data[meta['sample']]
            bad = {i for i, m in zip(me['ids'], me['max']) if max(m) > a.max_e_cut}
            keep = np.array([i not in bad for i in ids])
            dropped = [i for i in ids if i in bad]
            U, F, ids = U[keep], F[keep], [i for i, k in zip(ids, keep) if k]
        sU, sF = U.std(0, ddof=1), F.std(0, ddof=1)
        D = F - U
        sig = {'all mocks': sU, 'robust (MAD)': 1.4826 * np.median(np.abs(U - np.median(U, 0)), 0)}
        if any(i.endswith('.h5') for i in ids):              # within-simulation scatter (2 realisations per sim)
            sims = np.array([i.split('/')[0] for i in ids])
            groups = [np.flatnonzero(sims == s) for s in np.unique(sims)]
            groups = [g for g in groups if g.size >= 2]
            var = np.mean([U[g].var(0, ddof=1) for g in groups], 0)
            sig['within simulation'] = np.sqrt(var)
        nf = n_features(4)
        edges = np.cumsum([0] + list(nf.values()))
        rec = dict(n=len(ids), n_measured=n_all, dropped=dropped, max_e_cut=a.max_e_cut if dropped else None,
                   meta={k: meta[k] for k in meta if k not in ('ids',)})
        for name, s in sig.items():
            shift = np.abs(D.mean(0)) / s
            rms = np.sqrt((D ** 2).mean(0)) / s
            rec[name] = dict(
                shift_over_sigma=pct(shift), rms_diff_over_sigma=pct(rms),
                per_scale={str(t): dict(shift_median=float(np.median(shift[edges[i]:edges[i + 1]])),
                                        shift_max=float(shift[edges[i]:edges[i + 1]].max()),
                                        rms_median=float(np.median(rms[edges[i]:edges[i + 1]])))
                           for i, t in enumerate(nf)})
        cc = ((U - U.mean(0)) * (F - F.mean(0))).sum(0) / np.sqrt(((U - U.mean(0)) ** 2).sum(0) * ((F - F.mean(0)) ** 2).sum(0))
        rec['corr_F_U'] = pct(cc, (0, 1, 10, 50, 90))
        rec['sigmaF_over_sigmaU'] = pct(sF / sU, (1, 10, 50, 90, 99))
        rec['corr_per_scale'] = {str(t): float(np.median(cc[edges[i]:edges[i + 1]])) for i, t in enumerate(nf)}
        rec['ratio_per_scale'] = {str(t): float(np.median((sF / sU)[edges[i]:edges[i + 1]])) for i, t in enumerate(nf)}
        key = f'{meta["sample"]} ({"historical" if "within simulation" in sig else ids[0].split("/")[0]})'
        R[key] = rec
        plots.append((key, D, sig, edges, list(nf), sF / sU, cc))
    (rep_dir / 'report.json').write_text(json.dumps(R, indent=1))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(plots), 1, figsize=(12, 2.6 * len(plots)), sharex=True, squeeze=False)
    for k, (key, D, sig, edges, scales, ratio, cc) in enumerate(plots):
        x = np.arange(D.shape[1])
        s = sig.get('within simulation', sig['all mocks'])
        ax[k, 0].plot(x, D.mean(0) / s, '.', ms=3, label='mean(F - U) / sigma')
        ax[k, 0].plot(x, np.sqrt((D ** 2).mean(0)) / s, '.', ms=3, label='rms(F - U) / sigma')
        ax[k, 0].plot(x, ratio - 1, '.', ms=3, label='sigma_F / sigma_U - 1')
        for e in edges[1:-1]:
            ax[k, 0].axvline(e - 0.5, color='k', lw=0.5)
        for i, t in enumerate(scales):
            ax[k, 0].text((edges[i] + edges[i + 1]) / 2, 0.92, f"{t}'", transform=ax[k, 0].get_xaxis_transform(), ha='center')
        ax[k, 0].axhline(0, color='k', lw=0.5)
        ax[k, 0].set_ylabel(key + ('\n(within-sim sigma)' if 'within simulation' in sig else '\n(mock sigma)'), fontsize=8)
    ax[0, 0].legend(fontsize=7, ncol=3, loc='lower left')
    ax[-1, 0].set_xlabel('i3PCF feature (historical order: 70\', 50\', 30\' tomographic zeta_- + merged zeta_+; 110\' merged zeta_+/-)')
    fig.suptitle('i3PCF: band-limited (50 <= l <= 2000, E and B) F vs unfiltered U')
    fig.tight_layout()
    fig.savefig(rep_dir / 'i3pcf_bandlimit_shift.png', dpi=130)
    print(json.dumps({k: {n: v[n] for n in ('corr_F_U', 'sigmaF_over_sigmaU')} | {s: v[s]['shift_over_sigma'] for s in v if isinstance(v[s], dict) and 'shift_over_sigma' in v[s]} for k, v in R.items()}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('measure')
    m.add_argument('out')
    m.add_argument('--sample', required=True)
    m.add_argument('--hist', nargs='+')
    m.add_argument('--sim')
    m.add_argument('--models', nargs='+', default=['halo', 'nla'])
    m.add_argument('--baryons', nargs='+', type=int, default=[0, 1])
    m.add_argument('--rots', nargs='+', type=int, default=[0, 1, 2, 3])
    m.add_argument('--config', default=str(HERE.parent / 'config/measure.json'))
    s = sub.add_parser('analyse')
    s.add_argument('report')
    s.add_argument('outs', nargs='+')
    s.add_argument('--max-e', help='JSON {sample: {ids, max (per bin)}} of the largest stored |e| per realisation')
    s.add_argument('--max-e-cut', type=float, default=3.0)
    a = ap.parse_args()
    if a.cmd == 'measure':
        if bool(a.hist) == bool(a.sim):
            sys.exit('give --hist or --sim')
        measure(a)
    else:
        a.max_e_data = json.loads(Path(a.max_e).read_text()) if a.max_e else {}
        analyse(a)


if __name__ == '__main__':
    main()
