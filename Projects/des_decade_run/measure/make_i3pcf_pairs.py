#!/usr/bin/env python3
"""Pair files of the i3PCF (PixPoint 8.1.0 format) for one sample footprint.

PRODUCTION DOES NOT REBUILD PAIR FILES: the production files are copied and checksummed (config/I3PCF_PAIRS.md,
slurm/verify_i3pcf_pairs.sh). Rebuilding the DESY6/SGC/NGC files with this script selects different patch centres
than the historical files (SGC 110': 4723 vs 3940 patches), i.e. a different estimator; use it for new footprints.

The pair file fixes the patch centres, the radial binning, the treecode levels and the footprint of the measurement;
it is built by pixpoint.Integrated3PCF.preprocess() on the object LSS_forward_model.i3pcf.integrated3pcf creates
(the parameters of the production run, run_i3pcf.py), and read back by i3pcf.I3PCF / summary_statistics_gpu.I3PCFGPU
with load_pairs.  The footprint is the union over bins of the NSIDE-1024 pixels with a catalogue weight
(i3pcf.footprint_weights), taken from the pixel-weight product of the sample (config/weights/v1/pixel_weights_<S>.npz:
didx_<b>, w_<b>; validated equal to the catalogue sums) or from the catalogue itself; BFD (production, 2026-12-08):
the union of the N >= 3 pixels of the N3 mask product (BFD_light_N3_mask.npz, pix_<b>).

PixPoint must be 8.1.0: 8.2.x moves the patch / aperture centring, i.e. defines a different estimator.

usage: make_i3pcf_pairs.py OUT_DIR --sample S (--weights NPZ | --catalogue NPY | --bfd-mask NPZ) [--scales 70 50 30 110]
                           [--device gpu] [--compare REF_PATTERN]
  writes OUT_DIR/<S>_r<theta_Q>.h5 and OUT_DIR/<S>_pairs_meta.json (footprint hash, pixpoint version, timings);
  --compare REF_PATTERN ('.../{sample}_r{theta_Q}.h5'): compare every dataset and attribute with a reference file
  (e.g. the files of the 2026-11 production run) and record the result.
Memory: ~30 GB host RSS, 40 GB GPUs are enough (the 2026-11 run: 7-42 min per scale on one A100).
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from LSS_forward_model import i3pcf   # noqa: E402

PIXPOINT_VERSION = '8.1.0'


def footprint_from_weights(path, nbins=4):
    z = np.load(path)
    idx = [np.cumsum(z[f'didx_{b}'].astype(np.int64)) for b in range(nbins)]
    return np.unique(np.concatenate(idx))


def footprint_from_catalogue(path, nbins=4):
    cat = np.load(path, allow_pickle=True).item()
    return i3pcf.footprint_weights(cat, nbins)[0]


def compare_files(new, ref, chunk=1 << 26):
    """{dataset: 'equal' | max abs difference | shape mismatch} and attribute differences."""
    import h5py
    out = {'datasets': {}, 'attrs': {}}
    with h5py.File(new, 'r') as a, h5py.File(ref, 'r') as b:
        for k in sorted(set(a.attrs) | set(b.attrs)):
            va, vb = a.attrs.get(k), b.attrs.get(k)
            if not (va is not None and vb is not None and np.array_equal(np.asarray(va), np.asarray(vb))):
                out['attrs'][k] = [str(va), str(vb)]
        names = []
        a.visititems(lambda n, o: names.append(n) if isinstance(o, h5py.Dataset) else None)
        refnames = []
        b.visititems(lambda n, o: refnames.append(n) if isinstance(o, h5py.Dataset) else None)
        for n in sorted(set(names) | set(refnames)):
            if n not in a or n not in b:
                out['datasets'][n] = 'missing in ' + ('new' if n not in a else 'reference')
                continue
            da, db = a[n], b[n]
            if da.shape != db.shape:
                out['datasets'][n] = f'shape {da.shape} vs {db.shape}'
                continue
            n0 = da.shape[0] if da.ndim else 1
            step = max(1, chunk // max(1, int(np.prod(da.shape[1:]))))
            diff, equal = 0.0, True
            for i in range(0, n0, step):
                xa, xb = (da[i:i + step], db[i:i + step]) if da.ndim else (da[()], db[()])
                if not np.array_equal(xa, xb):
                    equal = False
                    if xa.dtype.kind in 'fiu':
                        diff = max(diff, float(np.max(np.abs(xa.astype(np.float64) - xb.astype(np.float64)))))
            out['datasets'][n] = 'equal' if equal else diff
    out['identical'] = not out['attrs'] and all(v == 'equal' for v in out['datasets'].values())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--sample', required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--weights')
    src.add_argument('--catalogue')
    src.add_argument('--bfd-mask', help='BFD N3 mask product (pix_<b>: pixels with N >= 3 per bin)')
    ap.add_argument('--scales', nargs='+', type=int, default=list(i3pcf.SCALES))
    ap.add_argument('--device', default='gpu')
    ap.add_argument('--compare')
    ap.add_argument('--allow-version', action='store_true', help='run with a pixpoint other than 8.1.0')
    a = ap.parse_args()
    import pixpoint
    if pixpoint.__version__ != PIXPOINT_VERSION and not a.allow_version:
        raise SystemExit(f'pixpoint {pixpoint.__version__} installed; the i3PCF definition needs {PIXPOINT_VERSION}')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.bfd_mask:
        z = np.load(a.bfd_mask)
        fp = np.unique(np.concatenate([z[f'pix_{b}'].astype(np.int64) for b in range(4)]))
    else:
        fp = footprint_from_weights(a.weights) if a.weights else footprint_from_catalogue(a.catalogue)
    meta_path = out / f'{a.sample}_pairs_meta.json'
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update(sample=a.sample, footprint_source=a.weights or a.catalogue or a.bfd_mask, footprint_pixels=int(fp.size),
                footprint_sha256=hashlib.sha256(np.ascontiguousarray(fp, np.int64).tobytes()).hexdigest(),
                pixpoint_version=pixpoint.__version__, scales=meta.get('scales', {}))
    fp512 = i3pcf.footprint_512(fp)[0]
    for theta_Q in a.scales:
        path = out / f'{a.sample}_r{theta_Q}.h5'
        rec = {}
        if not path.exists():
            t0 = time.time()
            corr = i3pcf.integrated3pcf(fp, theta_Q, device=a.device, fp512=fp512)
            corr.preprocess(release_host_pairs=False)
            rec['preprocess_s'] = time.time() - t0
            corr.save_pairs(str(path) + '.tmp')
            Path(str(path) + '.tmp').rename(path)
            rec['total_s'] = time.time() - t0
            del corr
        rec['file_bytes'] = path.stat().st_size
        if a.compare:
            ref = a.compare.format(sample=a.sample, theta_Q=theta_Q)
            t0 = time.time()
            rec['compare'] = dict(reference=ref, **compare_files(path, ref))
            rec['compare_s'] = time.time() - t0
        meta['scales'][str(theta_Q)] = {**meta['scales'].get(str(theta_Q), {}), **rec}
        meta_path.write_text(json.dumps(meta, indent=1))
        print(theta_Q, json.dumps({k: v for k, v in rec.items() if k != 'compare'}),
              'identical' if rec.get('compare', {}).get('identical') else rec.get('compare', {}), flush=True)


if __name__ == '__main__':
    main()
