"""Refine convergence and row-padding tests of the directional cross ST (complex wavelets), on matched mocks.

Differences are in units of sigma = the across-simulation scatter of the production variant (complex refine 4, row
cut) over the 100-mock ensemble (mocks_r4), per coefficient:
  refine:  r8 - r4 and r4 - r1 (matched mocks of mocks_r8 / mocks_r4 / mocks_r1), all families, and the C11
           coefficients flagged by r4 - r1 (|shift| > 1 sigma) separately;
  padding: (cut + pad P) - full sphere, at refine 1 (mocks_pad<P>_c vs mocks_full_c, 30 mocks) and refine 4
           (mocks_pad<P>_c4 vs mocks_full_c4, 20 mocks); pad 0 = the plain row cut (mocks_r1 / mocks_r4).
Per comparison: |mean difference| / sigma and rms difference / sigma (percentiles 50, 99, max), and the coefficient
of the maximum.  usage: python analyse_convergence.py ENSEMBLE_DIR OUT_JSON
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse_ensemble import FAMS, load  # noqa: E402


def matched(d1, v1, d2, v2, fam):
    a, ia = load(d1, 'mocks', v1, fam)
    b, ib = load(d2, 'mocks', v2, fam)
    if a.size == 0 or b.size == 0:
        return None
    c = np.intersect1d(ia, ib)
    if c.size < 3:
        return None
    return a[np.searchsorted(ia, c)], b[np.searchsorted(ib, c)], c.size


def stats(d, sig, labels=None):
    ok = sig > 0
    mean = np.abs(d.mean(0))[ok] / sig[ok]
    rms = np.sqrt((d ** 2).mean(0))[ok] / sig[ok]
    q = lambda v: {p: float(np.percentile(v, p)) for p in (50, 99, 100)}
    out = dict(n_coef=int(ok.sum()), mean_over_sigma=q(mean), rms_over_sigma=q(rms),
               n_rms_gt_0p1=int((rms > 0.1).sum()), n_rms_gt_0p3=int((rms > 0.3).sum()), n_rms_gt_1=int((rms > 1).sum()))
    if labels is not None:
        out['worst'] = str(np.asarray(labels)[ok][np.argmax(rms)])
    return out


def main():
    E, out = Path(sys.argv[1]), sys.argv[2]
    R = {}
    labels = {}
    lf = E / 'mocks_r4' / 'labels_complex_r4.npz'
    if lf.exists():
        with np.load(lf) as z:
            labels = {f: z[f] for f in z.files}
    sig = {}
    for f in FAMS:
        x, _ = load(E / 'mocks_r4', 'mocks', 'complex:4', f)
        sig[f] = x.std(0, ddof=1)
    # refine
    flagged = None
    for f in FAMS:
        m = matched(E / 'mocks_r4', 'complex:4', E / 'mocks_r1', 'complex:1', f)
        if m:
            R[f'refine/r4-r1/{f}'] = dict(n_real=m[2], **stats(m[0] - m[1], sig[f], labels.get(f)))
            if f == 'C11':
                d = m[0] - m[1]
                flagged = np.sqrt((d ** 2).mean(0)) / np.where(sig[f] > 0, sig[f], np.inf) > 1
                R['refine/flagged_C11_count'] = int(flagged.sum())
        m = matched(E / 'mocks_r8', 'complex:8', E / 'mocks_r4', 'complex:4', f)
        if m:
            R[f'refine/r8-r4/{f}'] = dict(n_real=m[2], **stats(m[0] - m[1], sig[f], labels.get(f)))
            if f == 'C11' and flagged is not None and flagged.any():
                d = (m[0] - m[1])[:, flagged]
                R['refine/r8-r4/C11_flagged'] = dict(
                    n_coef=int(flagged.sum()),
                    rms_over_sigma_max=float((np.sqrt((d ** 2).mean(0)) / sig[f][flagged]).max()),
                    mean_over_sigma_max=float((np.abs(d.mean(0)) / sig[f][flagged]).max()))
                m1 = matched(E / 'mocks_r8', 'complex:8', E / 'mocks_r1', 'complex:1', f)
                if m1:
                    d1 = (m1[0] - m1[1])[:, flagged]
                    R['refine/r8-r1/C11_flagged_rms_over_sigma_max'] = float(
                        (np.sqrt((d1 ** 2).mean(0)) / sig[f][flagged]).max())
    # padding
    for r, full, cut, tag in ((1, 'mocks_full_c', 'mocks_r1', 'c'), (4, 'mocks_full_c4', 'mocks_r4', 'c4')):
        v = f'complex:{r}'
        for pad, d in [(0, cut)] + [(p, f'mocks_pad{p}_{tag}') for p in (1, 3, 8)]:
            for f in ('C01', 'C11'):
                m = matched(E / d, v, E / full, v, f)
                if m:
                    R[f'pad/r{r}/pad{pad}/{f}'] = dict(n_real=m[2], **stats(m[0] - m[1], sig[f], labels.get(f)))
            for f in ('P00', 'S1', 'D01', 'D11'):
                m = matched(E / d, v, E / full, v, f)
                if m:
                    R[f'pad/r{r}/pad{pad}/{f}_max_rms_over_sigma'] = stats(m[0] - m[1], sig[f])['rms_over_sigma'][100]
    # memory / time of the padded production variant (40 GB)
    for p in (1, 3, 8):
        for meta in sorted((E / f'mocks_pad{p}_c4').glob('mocks_meta_*.json')):
            j = json.loads(meta.read_text())
            if 'times' in j:
                t = j['times'].get('complex:4', [])
                R[f'pad/r4/pad{p}/gpu'] = dict(jax_peak_GiB=j.get('gpu_peak_GiB'), s_per_map_median=float(np.median(t[1:])) if len(t) > 1 else None)
    for meta in sorted((E / 'mocks_r4').glob('mocks_meta_*.json')):
        j = json.loads(meta.read_text())
        if 'times' in j:
            R['pad/r4/pad0/gpu'] = dict(jax_peak_GiB=j.get('gpu_peak_GiB'),
                                       s_per_map_median=float(np.median(j['times']['complex:4'][1:])))
    Path(out).write_text(json.dumps(R, indent=1))
    for k, v in R.items():
        print(k, json.dumps(v))


if __name__ == '__main__':
    main()
