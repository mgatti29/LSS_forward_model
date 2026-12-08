#!/usr/bin/env python3
"""End-to-end validation and timing of the i3PCF (EXPERIMENTAL in the production drivers).

For one sample (DESY6, SGC or NGC) and N historical Gower St mock files (maps_Gower_baryonified_<rot>_0_<noise>_<S>.h5,
all four rotations: frames, e2 mirror, files with non-finite pixels included):
  A. the historical script Projects/RR2/run_i3pcf.py, run verbatim in a subprocess (PixPoint 8.1.0, pair files of
     the production run): reference features and wall time;
  B. LSS_forward_model.i3pcf.I3PCF (CPU-side wrapper, pixpoint GPU kernels), mean subtraction OFF and ON;
  C. LSS_forward_model.summary_statistics_gpu.I3PCFGPU (device-resident preprocessing), mean subtraction OFF and ON;
  D. (--cpu-scale THETA) pixpoint on the CPU backend (numba) for one realisation and one theta_Q: time only.
Mean subtraction = production: per-bin weighted mean shear over the valid stored pixels, weights = summed catalogue
weights per pixel (= config/weights/v1 products), ss.weighted_mean_shear.
Reports max relative differences A-B, A-C, B-C (OFF), B-C (ON), the shift ON-OFF in units of the scatter across
the realisations, timings (median per realisation after the first) and peak GPU memory.

usage: validate_i3pcf_e2e.py OUT_DIR --sample S --files H5 [H5 ...] [--pairs PATTERN] [--cpu-scale 110]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LFM = HERE.parents[3]
sys.path.insert(0, str(LFM))
from LSS_forward_model import i3pcf, summary_statistics as ss   # noqa: E402

CATALOGUE = {'DESY6': 'DESY6', 'NGC': 'DECADE_NGC', 'SGC': 'DECADE_SGC'}
HIST = Path(os.environ.get('I3PCF_HISTORICAL_SCRIPT', LFM / 'Projects/RR2/run_i3pcf.py'))   # historical production script


def load_bins(path):
    import h5py
    with h5py.File(path, 'r') as f:
        return [{k: f[str(b)][k][()] for k in ('idx_', 'e1', 'e2')} for b in range(4)]


def rot_of(path):
    return int(Path(path).name.split('_')[3])


def subtract_mean(bins, fp, W, src):
    """Production per-bin weighted mean (weights = summed catalogue weight of the pixel) over the valid pixels."""
    store = fp if src is None else src[fp]
    lut = np.full(12 * 1024 ** 2, -1, np.int64)
    lut[store] = np.arange(fp.size)
    out = []
    for b, m in enumerate(bins):
        w = W[b, lut[m['idx_']]].astype(np.float64)
        mu = ss.weighted_mean_shear(m['e1'], m['e2'], w)
        out.append(dict(m, e1=m['e1'] - mu[0], e2=m['e2'] - mu[1]))
    return out


def maxrel(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


def gpu_sync():
    import cupy as cp
    cp.cuda.Device().synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--sample', required=True)
    ap.add_argument('--files', nargs='+', required=True)
    ap.add_argument('--pairs', default='/pscratch/sd/d/dgebauer/DESY6/i3pcf/pairs/B/{sample}_r{{theta_Q}}.h5')
    ap.add_argument('--cpu-scale', type=int, default=0)
    ap.add_argument('--skip-historical', action='store_true')
    ap.add_argument('--cpu-only', action='store_true', help='only D (CPU node, no GPU)')
    a = ap.parse_args()
    import pixpoint
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    S, pairs = a.sample, a.pairs.format(sample=a.sample)
    R = dict(sample=S, files=a.files, pairs=pairs, pixpoint=pixpoint.__version__)
    feats = {}
    if a.cpu_only:
        a.skip_historical = True
    else:
        import cupy as cp
        from LSS_forward_model import summary_statistics_gpu as G
    # A. historical script, verbatim, in its own process (reads dgebauer's pair files by its hard-coded path)
    hist_npy = out / f'i3pcf_{S}.npy'
    if not a.skip_historical and not hist_npy.exists():
        t0 = time.time()
        p = subprocess.run([sys.executable, str(HIST), S] + a.files, cwd=out, capture_output=True, text=True)
        R['historical_wall_s'] = time.time() - t0
        (out / f'historical_{S}.log').write_text(p.stdout + p.stderr)
        if p.returncode:
            raise SystemExit(f'historical script failed, see {out}/historical_{S}.log')
    if hist_npy.exists():
        feats['historical'] = np.load(hist_npy)
    # footprint and weights as the drivers build them
    cat = np.load(f'/global/cfs/cdirs/m5099/DESY3/{CATALOGUE[S]}.npy', allow_pickle=True).item()
    fp, W = i3pcf.footprint_weights(cat, 4)
    del cat
    inputs = []
    for f in a.files:
        r = rot_of(f)
        src = ss.frame_pixels(1024, r) if r else None
        bins = load_bins(f)
        R.setdefault('nonfinite_pixels', {})[Path(f).name] = [int((~(np.isfinite(m['e1']) & np.isfinite(m['e2']))).sum())
                                                              for m in bins]
        inputs.append((r, src, bool(ss.MIRROR[r]), bins, subtract_mean(bins, fp, W, src)))
    # B. CPU-side wrapper, C. GPU driver
    for engine in (() if a.cpu_only else ('wrapper', 'gpu')):
        pool = cp.get_default_memory_pool()
        pool.free_all_blocks()
        t0 = time.time()
        obj = i3pcf.I3PCF(fp, 4, pairs=pairs) if engine == 'wrapper' else G.I3PCFGPU(fp, W, pairs=pairs)
        R[f'{engine}_init_s'] = time.time() - t0
        for mode in ('off', 'on'):
            vals, ts = [], []
            for r, src, mirror, raw, sub in inputs:
                bins = raw if mode == 'off' else sub
                gpu_sync()
                t0 = time.time()
                if engine == 'wrapper':
                    g, w = i3pcf.footprint_shear(bins, fp, W, src=src, mirror=mirror)
                    v = obj(g, w)
                else:
                    v = obj(bins, key=('sim', r) if r else 'data', src=src, mirror=mirror)
                gpu_sync()
                ts.append(time.time() - t0)
                vals.append(v)
            feats[f'{engine}_{mode}'] = np.array(vals)
            R[f'{engine}_{mode}_s_per_real'] = ts
        R[f'{engine}_pool_peak_GB'] = pool.total_bytes() / 1e9
        R[f'{engine}_device_used_GB'] = (cp.cuda.Device().mem_info[1] - cp.cuda.Device().mem_info[0]) / 1e9
        del obj
        pool.free_all_blocks()
    if not a.cpu_only:
        np.savez(out / f'features_{S}.npz', **feats)
    if a.cpu_only:
        pass
    elif 'historical' in feats:
        R['maxrel_historical_vs_wrapper_off'] = maxrel(feats['wrapper_off'], feats['historical'])
        R['maxrel_historical_vs_gpu_off'] = maxrel(feats['gpu_off'], feats['historical'])
    if not a.cpu_only:
        R['maxrel_wrapper_vs_gpu_off'] = maxrel(feats['gpu_off'], feats['wrapper_off'])
        R['maxrel_wrapper_vs_gpu_on'] = maxrel(feats['gpu_on'], feats['wrapper_on'])
        off, on = feats['gpu_off'], feats['gpu_on']
        sig = off.std(axis=0, ddof=1)
        shift = np.abs((on - off).mean(0)) / sig
        R['mean_subtraction_shift_over_sigma'] = {p: float(np.percentile(shift, p)) for p in (50, 90, 99, 100)}
        R['mean_subtraction_diff_scatter_over_sigma'] = {
            p: float(np.percentile((on - off).std(0, ddof=1) / sig, p)) for p in (50, 90, 99, 100)}
        R['mean_subtraction_n_real'] = int(off.shape[0])
    # D. CPU backend timing (one realisation, one scale)
    if a.cpu_scale:
        t0 = time.time()
        corr = i3pcf.integrated3pcf(fp, a.cpu_scale, device='cpu')
        corr.load_pairs(pairs.format(theta_Q=a.cpu_scale), release_host_pairs=False)
        R['cpu_init_s'] = time.time() - t0
        r, src, mirror, raw, _ = inputs[0]
        g, w = i3pcf.footprint_shear(raw, fp, W, src=src, mirror=mirror)
        if a.cpu_scale == 110:
            fp512, parent = i3pcf.footprint_512(fp)
            wm = w.sum(0)
            gm = np.einsum('zcp,zp->cp', g, w)
            np.divide(gm, wm, out=gm, where=wm != 0)
            w5 = np.bincount(parent, weights=wm)
            g5 = np.array([np.bincount(parent, weights=wm * gm[c]) for c in range(2)])
            np.divide(g5, w5, out=g5, where=w5 != 0)
            gin, win = g5[None].astype(np.float32), w5[None].astype(np.float32)
        else:
            gin, win = g, w
        t0 = time.time()
        corr.gg(gin, win, flip_g1=True, return_device=False)
        R['cpu_gg_s'] = time.time() - t0
        R['cpu_threads'] = os.environ.get('NUMBA_NUM_THREADS') or os.cpu_count()
        R['cpu_scale'] = a.cpu_scale
    (out / f'report_{S}{"_cpu" if a.cpu_only else ""}.json').write_text(json.dumps(R, indent=1))
    print(json.dumps({k: v for k, v in R.items() if not isinstance(v, (list, dict)) or k.startswith('mean_')}, indent=1))


if __name__ == '__main__':
    main()
