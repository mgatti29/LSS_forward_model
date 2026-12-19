#!/usr/bin/env python3
"""Pixel-level diagnosis of the bin-0 kurtosis spikes (weak-lensing/open-questions/lcdm-bin0-kurtosis-spikes).

Run where the mocks are (the CESGA/Hypatia store): read-only, it reproduces the production convergence maps with
measure_mocks.Fields (same mean subtraction, KS, frame, tophat smoothing as config/measure.json) and reports, for every
requested task x field:
  stored shear pixels:  max |e|, top-N |e| with their pixel indices, |e| quantiles, non-finite count, fraction of
                        sum |e|^4 from the top 1/10/100/1000 pixels, extra per-pixel arrays (n_source, ...) at the
                        top pixels when stored
  smoothed kappa:       per scale (default 3, 6, 12 arcmin) max |kappa - mean| on the mask, its position, k2, k3, k4
                        recomputed (compare with the archive's cumulants), and the fraction of sum (kappa - mean)^4
                        from the top 1/10/100/1000 pixels; k4 again with the top-1000 pixels (and their 3' disc)
                        removed, i.e. whether a handful of pixels carry the fourth moment
Compare a spiked task with its unaffected siblings (other rotations / baryon draws of the same simulation).

usage: diagnose_spike_maps.py SIM_DIR --tasks halo_b1_r3 halo_b0_r3 ... --fields SGC:0 NGC:0 [--scales 3 6 12]
                              [--top 20] [--out report.json] [--config config/measure.json]
  e.g. diagnose_spike_maps.py $MOCKS/runsX/run575 --tasks halo_b1_r3 nla_b1_r3 halo_b1_r2 halo_b0_r3 --fields SGC:0
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import healpy as hp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure_mocks as mm  # noqa: E402

TOPS = (1, 10, 100, 1000)


def top_fraction(x4):
    s = np.sort(x4)[::-1]
    tot = s.sum()
    return {str(n): float(s[:n].sum() / tot) for n in TOPS}


def shear_block(mock, name, ntop):
    obs, b = mm.parse_field(name)
    d = mock.data(obs[0])[b]
    e1, e2 = np.asarray(d['e1'], np.float64), np.asarray(d['e2'], np.float64)
    good = np.isfinite(e1) & np.isfinite(e2)
    e = np.hypot(e1, e2)
    eg = np.where(good, e, 0.0)
    order = np.argsort(eg)[::-1][:ntop]
    out = dict(n_pixels=int(e.size), n_nonfinite=int((~good).sum()), max_abs_e=float(eg.max()),
               quantiles={q: float(np.quantile(eg[good], q)) for q in (0.5, 0.99, 0.9999, 0.999999)},
               e4_top_fraction=top_fraction(eg[good] ** 4),
               top=[dict(pix=int(d['idx_'][k]), e=float(eg[k]), e1=float(e1[k]), e2=float(e2[k])) for k in order])
    extra = [k for k in d if k not in ('e1', 'e2', 'idx_') and np.ndim(d[k]) == 1 and len(d[k]) == e.size]
    for k in extra:                                    # e.g. n_source (BFD), weights
        a = np.asarray(d[k], np.float64)
        out[f'{k}_at_top'] = [float(a[i]) for i in order]
        out[f'{k}_quantiles'] = {q: float(np.quantile(a, q)) for q in (0.0, 0.001, 0.5, 0.999, 1.0)}
    return out


def kappa_block(fields, name, cfg, scales, ntop):
    m = cfg['maps']
    fields.prepare(name)
    mask = fields.mask(name)
    nside = m['nside']
    out = {}
    for sc in scales:
        j = m['scales'].index(sc)
        k = fields.load([name], j)[0].astype(np.float64)
        v = k[mask]
        dv = v - v.mean()
        k2, k3, m4 = np.mean(dv ** 2), np.mean(dv ** 3), np.mean(dv ** 4)
        k4 = m4 - 3 * k2 ** 2
        pix = np.flatnonzero(mask)
        order = np.argsort(np.abs(dv))[::-1]
        # remove the top 1000 pixels and their discs of radius = scale, recompute k4
        cut = np.zeros(hp.nside2npix(nside), bool)
        for p in pix[order[:min(1000, len(order))]][:200]:   # discs around the 200 most extreme pixels
            cut[hp.query_disc(nside, hp.pix2vec(nside, p), np.radians(sc / 60.))] = True
        keep = ~cut[pix]
        w = dv[keep] - dv[keep].mean()
        k4_cut = np.mean(w ** 4) - 3 * np.mean(w ** 2) ** 2
        th, ph = hp.pix2ang(nside, pix[order[0]], lonlat=True)
        out[str(sc)] = dict(k2=float(k2), k3=float(k3), k4=float(k4), k4_without_top200_discs=float(k4_cut),
                            k2_without_top200_discs=float(np.mean(w ** 2)), n_removed=int((~keep).sum()),
                            max_abs=float(np.abs(dv[order[0]])), max_pix=int(pix[order[0]]),
                            max_lonlat=[float(th), float(ph)], sigma=float(np.sqrt(k2)),
                            k4_top_fraction=top_fraction(dv ** 4),
                            top=[dict(pix=int(pix[i]), dk=float(dv[i])) for i in order[:ntop]])
    fields.drop(name)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sim')
    ap.add_argument('--tasks', nargs='+', required=True, help='<model>_b<b>_r<r>')
    ap.add_argument('--fields', nargs='+', required=True, help='e.g. SGC:0 NGC:0')
    ap.add_argument('--scales', nargs='+', type=int, default=[3, 6, 12])
    ap.add_argument('--top', type=int, default=20)
    ap.add_argument('--config', default=str(HERE / 'config/measure.json'))
    ap.add_argument('--out')
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    rep = dict(sim=args.sim, config=args.config, code=mm.code_version(), tasks={})
    for t in args.tasks:
        model, b, r = t.split('_')
        mock = mm.Mock(args.sim, model, int(b[1:]), int(r[1:]), cfg)
        rep['tasks'][t] = {}
        with tempfile.TemporaryDirectory(dir=mm.scratch_root(None)) as tmp:
            fields = mm.Fields(mock, cfg, tmp, {})
            for f in args.fields:
                rep['tasks'][t][f] = dict(shear=shear_block(mock, f, args.top),
                                          kappa=kappa_block(fields, f, cfg, args.scales, args.top),
                                          subtracted_mean=[float(x) for x in fields.means.get(f, [])])
                s, k = rep['tasks'][t][f]['shear'], rep['tasks'][t][f]['kappa'][str(args.scales[0])]
                print(f'{t} {f}: max|e| {s["max_abs_e"]:.3g} (top1 e^4 frac {s["e4_top_fraction"]["1"]:.2f}); '
                      f'{args.scales[0]}\' k4 {k["k4"]:.3g}, top-10 pixel frac {k["k4_top_fraction"]["10"]:.2f}, '
                      f'k4 w/o top discs {k["k4_without_top200_discs"]:.3g}, max|dk| {k["max_abs"]:.3g} '
                      f'({k["max_abs"] / k["sigma"]:.1f} sigma)', flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
