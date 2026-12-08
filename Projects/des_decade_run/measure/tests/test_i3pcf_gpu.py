"""Validation of the i3PCF part of LSS_forward_model.summary_statistics_gpu against the historical i3PCF (LSS_forward_model.i3pcf = run_i3pcf.py).

  python test_i3pcf_gpu.py OUT_JSON [--samples DESY6 SGC NGC BFD] [--sim DIR] [--n-real 20] [--pixpoint]

Parts (each reported per sample, rotation and realisation):
 1. preprocessing: FootprintMaps (CuPy) shear pull-back + merge + NSIDE-512 average vs i3pcf.footprint_shear and
    the merge of i3pcf.I3PCF.__call__ (NumPy), on run050 mocks (halo/nla, b0/b1, rot 0-3: frames and e2 flips);
 2. feature assembly: scale_features/zeta on the device vs the historical NumPy zeta and index logic, on random
    per-patch arrays with the production shapes (218 features for 4 bins);
 3. (--pixpoint) end to end: I3PCFGPU vs i3pcf.I3PCF on identical inputs (pair files of the production run),
    maximum relative difference per feature, runtime and peak GPU memory per realisation.
Footprint and weights come from config/weights/v1/pixel_weights_<SAMPLE>.npz (validated equal to the catalogue
sums of run_i3pcf.py and to the pair-file footprints); BFD (data frame) uses its mock pixels and n_source.
Exit code 1 on failure.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from LSS_forward_model import i3pcf, summary_statistics as ss, summary_statistics_gpu as i3pcf_gpu   # noqa: E402

SIM = '/global/cfs/cdirs/m5099/DESY6_mocks_new/runsW/run050'
WEIGHTS = HERE.parent/'config/weights/v1/pixel_weights_{}.npz'
PAIRS = '/pscratch/sd/d/dgebauer/DESY6/i3pcf/pairs/B/{sample}_r{{theta_Q}}.h5'


def footprint(sample, sim):
    """(fp, W) as run_i3pcf.py builds them: union of the bins' catalogue pixels, summed catalogue weights."""
    if sample == 'BFD':               # no catalogue weights defined for the i3PCF: n_source of the r0 mock
        d = np.load(f'{sim}/mock_halo_b0_r0_BFD.npy', allow_pickle=True).item()
        idx = [d[b]['idx_'].astype(np.int64) for b in range(4)]
        val = [d[b]['n_source'].astype(np.float64) for b in range(4)]
    else:
        z = np.load(str(WEIGHTS).format(sample))
        idx = [np.cumsum(z[f'didx_{b}'].astype(np.int64)) for b in range(4)]
        val = [z[f'w_{b}'].astype(np.float64) for b in range(4)]
    fp = np.unique(np.concatenate(idx))
    W = np.zeros((4, fp.size), np.float64)
    for b in range(4):
        W[b, np.searchsorted(fp, idx[b])] = val[b]
    return fp, W.astype(np.float32)


def realisations(sample, sim, n):
    out = [(m, b, r) for m in ('halo', 'nla') for b in (0, 1) for r in range(4)]
    return [out[i % len(out)] for i in range(n)]


_SRC = {}


def frame(sample, rot):
    """(lookup key, data -> stored-frame permutation or None, e2 flip) of a sample at a rotation."""
    if rot and rot not in _SRC:
        _SRC[rot] = ss.frame_pixels(1024, rot)
    sim_frame = sample != 'BFD'
    src = _SRC[rot] if sim_frame and rot else None
    return (('sim', rot) if src is not None else 'data'), src, bool(sim_frame and ss.MIRROR[rot])


def numpy_merge(g, w, parent):
    """Merge of i3pcf.I3PCF.__call__ (verbatim)."""
    wm = w.sum(0)
    gm = np.einsum("zcp,zp->cp", g, w)
    np.divide(gm, wm, out=gm, where=wm != 0)
    w5 = np.bincount(parent, weights=wm)
    g5 = np.array([np.bincount(parent, weights=wm*gm[c]) for c in range(2)])
    np.divide(g5, w5, out=g5, where=w5 != 0)
    return gm, wm, g5.astype(np.float32), w5.astype(np.float32)


def maxrel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = np.abs(a - b)
    s = np.maximum(np.abs(b), 1e-300)
    return float(np.max(d/s)) if d.size else 0.0


def test_preprocessing(sample, sim, n, xp):
    fp, W = footprint(sample, sim)
    fm = i3pcf_gpu.FootprintMaps(fp, W, device='gpu' if xp.__name__ == 'cupy' else 'cpu')
    parent = np.unique(__import__('healpy').nest2ring(512, __import__('healpy').ring2nest(1024, fp)//4),
                       return_inverse=True)[1].ravel()
    res = []
    for m, b, r in realisations(sample, sim, n):
        d = np.load(f'{sim}/mock_{m}_b{b}_r{r}_{sample}.npy', allow_pickle=True).item()
        bins = [d[k] for k in range(4)]
        key, src, mirror = frame(sample, r)
        g0, w0 = i3pcf.footprint_shear(bins, fp, W, src=src, mirror=mirror)
        ref = numpy_merge(g0, w0, parent)
        g, w = fm.shear(bins, key=key, src=src, mirror=mirror)
        new = fm.merged(g, w)
        get = (lambda a: a.get()) if xp.__name__ == 'cupy' else np.asarray
        out = {'real': f'{m}_b{b}_r{r}', 'g_equal': bool(np.array_equal(get(g), g0)),
               'w_equal': bool(np.array_equal(get(w), w0))}
        for name, x, y in zip(('gm', 'wm', 'g5', 'w5'), new, ref):
            out[f'{name}_equal'] = bool(np.array_equal(get(x), y))
            out[f'{name}_maxrel'] = maxrel(get(x), y)
        res.append(out)
    ok = all(o['g_equal'] and o['w_equal'] and all(o[f'{k}_maxrel'] <= 1.2e-7 for k in ('gm', 'wm', 'g5', 'w5'))
             for o in res)
    return ok, res


class _R:
    def __init__(self, **k):
        self.__dict__.update(k)


def test_assembly(xp, seed=0):
    """scale_features (device) vs the historical NumPy zeta/index logic of run_i3pcf.py lines 86-96."""
    from itertools import combinations_with_replacement
    rng = np.random.default_rng(seed)
    trip = list(combinations_with_replacement(range(4), 3))
    combos = [(i, j) for i in range(4) for j in range(i, 4)]
    nf = i3pcf_gpu.n_features(4)
    v_new, v_old = [], []
    for t, (nside, tmin, _) in i3pcf.SCALES.items():
        nb = int(np.ceil(np.log2(1.6*t/tmin) - 1e-9))
        P = 997
        tomo = _R(M_a=rng.normal(size=(4, P)), xi_m=rng.normal(size=(10, P, nb)), xi_p=rng.normal(size=(10, P, nb)),
                  gg_combinations=tuple(combos))
        mer = _R(M_a=rng.normal(size=(1, P)), xi_m=rng.normal(size=(1, P, nb)), xi_p=rng.normal(size=(1, P, nb)),
                 gg_combinations=((0, 0),))
        dt = _R(**{k: (xp.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in tomo.__dict__.items()})
        dm = _R(**{k: (xp.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in mer.__dict__.items()})
        v = i3pcf_gpu.scale_features(xp, t, dt, dm, trip)
        v_new.append(v.get() if hasattr(v, 'get') else v)
        if t != 110:
            pairs = [tuple(c) for c in tomo.gg_combinations]
            x = [i3pcf.zeta(tomo.M_a[[a for a, _, _ in trip]], tomo.xi_m[[pairs.index((b, c)) for _, b, c in trip]]),
                 i3pcf.zeta(mer.M_a, mer.xi_p)]
        else:
            x = [i3pcf.zeta(mer.M_a, mer.xi_p), i3pcf.zeta(mer.M_a, mer.xi_m)]
        v_old.append(np.concatenate([z.ravel() for z in x]))
        assert v_old[-1].size == nf[t]
    a, b = np.concatenate(v_new), np.concatenate(v_old)
    r = {'n_features': int(b.size), 'per_scale': nf, 'max_abs_diff': float(np.max(np.abs(a - b))),
         'max_abs_value': float(np.max(np.abs(b)))}
    return b.size == 218 and r['max_abs_diff'] <= 1e-12*r['max_abs_value'], r


def test_end_to_end(sample, sim, n):
    """I3PCFGPU vs the wrapper i3pcf.I3PCF on identical inputs (pixpoint, pair files of the production run)."""
    import cupy as cp
    fp, W = footprint(sample, sim)
    pairs = PAIRS.format(sample=sample) if sample != 'BFD' else None
    t0 = time.time()
    ref = i3pcf.I3PCF(fp, 4, pairs=pairs)
    t_init_ref = time.time() - t0
    t0 = time.time()
    new = i3pcf_gpu.I3PCFGPU(fp, W, pairs=pairs)
    t_init = time.time() - t0
    pool = cp.get_default_memory_pool()
    rows, t_ref, t_new, peak = [], [], [], []
    for m, b, r in realisations(sample, sim, n):
        d = np.load(f'{sim}/mock_{m}_b{b}_r{r}_{sample}.npy', allow_pickle=True).item()
        bins = [d[k] for k in range(4)]
        key, src, mirror = frame(sample, r)
        cp.cuda.Device().synchronize()
        t0 = time.time()
        g, w = i3pcf.footprint_shear(bins, fp, W, src=src, mirror=mirror)
        v0 = ref(g, w)
        t_ref.append(time.time() - t0)
        cp.cuda.Device().synchronize()
        t0 = time.time()
        v1 = new(bins, key=key, src=src, mirror=mirror)
        cp.cuda.Device().synchronize()
        t_new.append(time.time() - t0)
        peak.append(pool.total_bytes()/1e9)
        rows.append(np.abs(v1 - v0)/np.maximum(np.abs(v0), 1e-300))
    rel = np.max(rows, axis=0)
    r = {'t_init_ref_s': t_init_ref, 't_init_new_s': t_init, 't_ref_median_s': float(np.median(t_ref[1:])),
         't_new_median_s': float(np.median(t_new[1:])), 'pool_GB_max': float(max(peak)),
         'max_rel_per_feature': rel.tolist(), 'max_rel': float(rel.max())}
    return r['max_rel'] < 1e-6, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--samples', nargs='+', default=['DESY6', 'SGC', 'NGC', 'BFD'])
    ap.add_argument('--sim', default=SIM)
    ap.add_argument('--n-real', type=int, default=16)
    ap.add_argument('--pixpoint', action='store_true')
    a = ap.parse_args()
    import cupy as xp
    out, ok = {}, True
    good, r = test_assembly(xp)
    out['assembly'] = r
    ok &= good
    print('assembly', good, {k: v for k, v in r.items() if k != 'per_scale'}, flush=True)
    for s in a.samples:
        good, r = test_preprocessing(s, a.sim, a.n_real, xp)
        out[f'preprocessing_{s}'] = r
        ok &= good
        print('preprocessing', s, good, 'worst gm/wm/g5/w5 maxrel',
              [max(o[f'{k}_maxrel'] for o in r) for k in ('gm', 'wm', 'g5', 'w5')],
              'all g,w equal', all(o['g_equal'] and o['w_equal'] for o in r),
              'all bitwise', all(o[f'{k}_equal'] for o in r for k in ('gm', 'wm', 'g5', 'w5')), flush=True)
        if a.pixpoint:
            good, r = test_end_to_end(s, a.sim, a.n_real)
            out[f'end_to_end_{s}'] = r
            ok &= good
            print('end_to_end', s, good, {k: v for k, v in r.items() if k != 'max_rel_per_feature'}, flush=True)
    out['passed'] = bool(ok)
    Path(a.out).write_text(json.dumps(out, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
