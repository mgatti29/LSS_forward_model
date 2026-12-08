#!/usr/bin/env python3
"""i3PCF validation on production-format mocks (mock_<model>_b<b>_r<r>_<SAMPLE>.npy) through the drivers' own input path.

For each sample: footprint, weights and pair files of measure_mocks.i3pcf_footprint (BFD: N3 footprint, weights N),
inputs of measure_mocks.i3pcf_inputs (frames, mirror, per-bin weighted mean subtraction OFF and ON, non-finite
pixels -> weight 0 on the fixed pair geometry), measured with
  wrapper  LSS_forward_model.i3pcf.I3PCF (the historical estimator's code path) and
  gpu      summary_statistics_gpu.I3PCFGPU (the GPU driver's engine).
Reports max relative difference wrapper-gpu, timings, the shift ON-OFF in units of the realisation scatter, and
(--pair-with DESY6) the across-realisation correlation of matched features between samples (same lensing field,
independent shape noise and n(z): a signal check of the new BFD estimator).
A synthetic test injects non-finite values into one realisation and checks that the result equals the same
realisation with those pixels removed (weight 0), for both engines.

usage: validate_i3pcf_mocks.py OUT_DIR SIM --samples BFD DESY6 [--models halo nla] [--baryons 0 1] [--rots 0 1 2 3]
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
from LSS_forward_model import i3pcf   # noqa: E402


def maxrel(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('sim')
    ap.add_argument('--samples', nargs='+', default=['BFD', 'DESY6'])
    ap.add_argument('--models', nargs='+', default=['halo', 'nla'])
    ap.add_argument('--baryons', nargs='+', type=int, default=[0, 1])
    ap.add_argument('--rots', nargs='+', type=int, default=[0, 1, 2, 3])
    ap.add_argument('--config', default=str(HERE.parent / 'config/measure.json'))
    a = ap.parse_args()
    import cupy as cp
    from LSS_forward_model import summary_statistics_gpu as G
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path(a.config).read_text())
    cfg_off = copy.deepcopy(cfg)
    cfg_off['statistics']['i3pcf']['mean_subtraction'] = False
    cfg_on = copy.deepcopy(cfg)
    cfg_on['statistics']['i3pcf']['mean_subtraction'] = True
    tasks = [(m, b, r) for m in a.models for b in a.baryons for r in a.rots]
    R, feats = {}, {}
    for S in a.samples:
        names = cfg['sets'][S]['fields']
        fp, W, pairs = mm.i3pcf_footprint(cfg, S, len(names))
        rec = dict(footprint_pixels=int(fp.size), pairs=pairs, weights_sum=[float(w.sum()) for w in W])
        inputs = {}
        for mode, c in (('off', cfg_off), ('on', cfg_on)):
            inputs[mode] = [mm.i3pcf_inputs(mm.Mock(a.sim, m, b, r, c), c, names) + (r,) for m, b, r in tasks]
        # synthetic non-finite pixels in the first realisation (bin 0: 200 stored pixels)
        obs, bins, src, mirror, rot0 = inputs['off'][0]
        rng = np.random.default_rng(0)
        kill = rng.choice(bins[0]['idx_'].size, 200, replace=False)
        nan_bins = [dict(x) for x in bins]
        nan_bins[0] = dict(bins[0], e1=np.array(bins[0]['e1'], np.float64))
        nan_bins[0]['e1'][kill] = np.nan
        keep = np.ones(bins[0]['idx_'].size, bool)
        keep[kill] = False
        cut_bins = [dict(x) for x in bins]
        cut_bins[0] = {k: np.asarray(v)[keep] for k, v in bins[0].items() if k in ('idx_', 'e1', 'e2')}
        for engine in ('wrapper', 'gpu'):
            pool = cp.get_default_memory_pool()
            t0 = time.time()
            obj = i3pcf.I3PCF(fp, len(names), pairs=pairs) if engine == 'wrapper' else G.I3PCFGPU(fp, W, pairs=pairs)
            rec[f'{engine}_init_s'] = time.time() - t0

            def run(x):
                o_, bins_, src_, mir_, r_ = x
                cp.cuda.Device().synchronize()
                t = time.time()
                if engine == 'wrapper':
                    g, w = i3pcf.footprint_shear(bins_, fp, W, src=src_, mirror=mir_)
                    v = obj(g, w)
                else:
                    v = obj(bins_, key='data' if src_ is None else ('sim', r_), src=src_, mirror=mir_)
                cp.cuda.Device().synchronize()
                return v, time.time() - t
            for mode in ('off', 'on'):
                res = [run(x) for x in inputs[mode]]
                feats[f'{S}/{engine}_{mode}'] = np.array([v for v, _ in res])
                rec[f'{engine}_{mode}_s_per_real'] = [t for _, t in res]
            v_nan, _ = run((obs, nan_bins, src, mirror, rot0))
            v_cut, _ = run((obs, cut_bins, src, mirror, rot0))
            rec[f'{engine}_nonfinite_equals_removed_maxrel'] = maxrel(v_nan, v_cut)
            rec[f'{engine}_pool_peak_GB'] = pool.total_bytes() / 1e9
            del obj
            pool.free_all_blocks()
        rec['maxrel_wrapper_vs_gpu_off'] = maxrel(feats[f'{S}/gpu_off'], feats[f'{S}/wrapper_off'])
        rec['maxrel_wrapper_vs_gpu_on'] = maxrel(feats[f'{S}/gpu_on'], feats[f'{S}/wrapper_on'])
        off, on = feats[f'{S}/gpu_off'], feats[f'{S}/gpu_on']
        sig = off.std(0, ddof=1)
        rec['mean_subtraction_shift_over_sigma'] = {p: float(np.percentile(np.abs((on - off).mean(0)) / sig, p))
                                                    for p in (50, 90, 99, 100)}
        rec['snr_mean_over_sigma'] = {p: float(np.percentile(np.abs(on.mean(0)) / (sig / np.sqrt(len(tasks))), p))
                                      for p in (10, 50, 90)}
        R[S] = rec
        print(S, json.dumps({k: v for k, v in rec.items() if not k.endswith('per_real')}), flush=True)
    if len(a.samples) > 1:
        x, y = feats[f'{a.samples[0]}/gpu_on'], feats[f'{a.samples[1]}/gpu_on']
        xc, yc = x - x.mean(0), y - y.mean(0)
        corr = (xc * yc).sum(0) / np.sqrt((xc ** 2).sum(0) * (yc ** 2).sum(0))
        R['cross_sample_feature_corr'] = {p: float(np.percentile(corr, p)) for p in (10, 50, 90)}
        print('corr', R['cross_sample_feature_corr'])
    np.savez(out / 'features.npz', **feats)
    (out / 'report.json').write_text(json.dumps(R, indent=1))


if __name__ == '__main__':
    main()
