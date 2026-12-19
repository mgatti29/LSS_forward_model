#!/usr/bin/env python3
"""DECADE NGC/SGC i3PCF pair files on the C0.3 footprint (version fd03_v1): the production pair geometry with the
aperture-area normalisation of the cut footprint.  The historical files are copied, never rebuilt (a rebuild selects
other patch centres, config/I3PCF_PAIRS.md), and are not modified.

What the C0.3 cut changes in a pair file (PixPoint 8.1.0 audit, see config/I3PCF_PAIRS.md):
  * Q_patch_area (n_patches, float32) = (number of footprint pixels in the aperture disc of radius 5 theta_Q, centre
    pixel excluded) x pixel area, fixed at build time (pair_geometry.get_pairs_M_a_helper); M_a = Q_patch_area *
    sum(w Q g_t) / sum(w).  With the cut the removed pixels already get w = 0 at run time (i3pcf.footprint_shear),
    so the weighted mean runs over the kept pixels while the old file still multiplies by the UNCUT aperture area.
    -> replaced by (kept aperture pixels) x pixel area, computed exactly as PixPoint does (float64 product cast to
    float32); kept = footprint pixel not in removed_pix (NSIDE 1024 scales); for 110' (NSIDE-512 maps, weighted mean
    of the 4 children) a parent is kept if any of its footprint children is kept (w5 > 0), PixPoint's own rule for a
    degraded pixel.
  * everything else is left unchanged (removed pixels carry w = 0, so they drop out of every runtime sum exactly):
    map_inds (row space; must equal the catalogue footprint, summary_statistics_gpu.I3PCFGPU check), patch centres,
    tc_Q_inds/Q_cos/Q_sin/Q_val (per-pixel geometry), packed pairs, bins, treecode cells (binary-mask centroids of
    the uncut footprint; their moments M, D, Q are weighted sums at run time), xi normalisation (sum w w at run time).

usage (CPU node, pyccl_env):
  make_i3pcf_pairs_fd03.py audit  [--workers 128]        new areas + f_mask diagnostics -> <out>/AUDIT.json (no h5)
                                                          (f_mask: pixpoint.utils.select_patch_centers criteria at
                                                          0.5, patch disc pixel fraction and |Q|-weighted filter disc,
                                                          evaluated at the FIXED historical centres, old vs new mask)
  make_i3pcf_pairs_fd03.py build  [--workers 8]          copy (sha256 of the source checked while copying), replace
                                                          Q_patch_area, provenance attributes, SHA256SUMS, SIZES
"""
import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import h5py
import healpy as hp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import footprint_cut  # noqa: E402

VERSION = 'fd03_v1'
SRC = Path('/global/cfs/cdirs/des/mgatti/i3pcf_pairs/pixpoint_8.1.0_planB')
OUT = Path(f'/global/cfs/cdirs/des/mgatti/i3pcf_pairs/pixpoint_8.1.0_planB_{VERSION}')
SAMPLES = ('NGC', 'SGC')
THETAS = (30, 50, 70, 110)
F_MASK = 0.5


def out_name(s, t):
    return f'{s}_{VERSION}_r{t}.h5'


def src_sha():
    return dict(l.split()[::-1] for l in (SRC/'SHA256SUMS').read_text().splitlines() if l.strip())


def kept_maps(sample):
    """{nside: bool full-sky map of the kept footprint pixels} for NSIDE 1024 and 512, from the pair files' row space."""
    keep, info = footprint_cut.load_mask(footprint_cut.mask_paths()[sample])
    with h5py.File(SRC/f'{sample}_r30.h5', 'r') as f:
        fp = f['map_inds'][:].astype(np.int64)
    with h5py.File(SRC/f'{sample}_r110.h5', 'r') as f:
        fp512 = f['map_inds'][:].astype(np.int64)
    par = hp.nest2ring(512, hp.ring2nest(1024, fp)//4)
    assert np.array_equal(np.unique(par), np.sort(fp512)), 'NSIDE-512 rows != parents of the NSIDE-1024 rows'
    k1024 = np.zeros(12*1024**2, bool)
    k1024[fp[keep[fp]]] = True
    k512 = np.zeros(12*512**2, bool)
    k512[par[keep[fp]]] = True
    old = {1024: np.zeros(12*1024**2, bool), 512: np.zeros(12*512**2, bool)}
    old[1024][fp] = True
    old[512][fp512] = True
    rem = np.flatnonzero(~keep)
    stats = dict(n_fp=int(fp.size), n_fp_removed=int(np.sum(~keep[fp])), n_removed_pix=int(rem.size),
                 n_removed_outside_fp=int(np.sum(~old[1024][rem])), n_fp512=int(fp512.size),
                 n_fp512_removed=int(fp512.size - k512.sum()), mask=info['path'], mask_sha256=info['sha256'])
    return {1024: k1024, 512: k512}, old, stats


def new_area(path, kept):
    """(old Q_patch_area, new Q_patch_area, kept counts, all counts) of one pair file."""
    with h5py.File(path, 'r') as f:
        nside, ap = int(f.attrs['nside']), int(f.attrs['aperture_nside'])
        assert ap == nside and bool(f.attrs['virtual_rows']), 'coarse aperture level not handled'
        qo = f['q_offsets'][:]
        qi = f['tc_Q_inds'][:]
        A = f['Q_patch_area'][:]
        rows = np.zeros(12*nside**2, bool)
        rows[f['map_inds'][:]] = True
    assert qi.min() >= 0 and qi.max() < 12*nside**2, 'aperture ids outside the base resolution'
    assert rows[qi].all(), 'aperture pixel outside the row space'
    pa = hp.nside2pixarea(nside)
    n_all = np.diff(qo)
    if not np.array_equal(A, (n_all*pa).astype(np.float32)):
        raise ValueError(f'{path}: Q_patch_area != (aperture pixels) x pixel area')
    c = np.concatenate([[0], np.cumsum(kept[nside][qi], dtype=np.int64)])
    n_kept = c[qo[1:]] - c[qo[:-1]]
    return A, (n_kept*pa).astype(np.float32), n_kept, n_all


# ------------------------------------------------------------------ f_mask diagnostics of the fixed patch centres
_G = {}


def _q(theta, theta_q):
    return theta**2/(4*np.pi*theta_q**4)*np.exp(-theta**2/(2*theta_q**2))


def _fmask(i):
    nside, tq, vec, old, new = _G['nside'], _G['tq'], _G['vec'], _G['old'], _G['new']
    v = vec[i]
    disc = hp.query_disc(nside, v, 5*tq)
    q = np.abs(_q(np.arccos(np.clip(v @ np.asarray(hp.pix2vec(nside, disc)), -1, 1)), tq))
    tot = q.sum()
    pd = hp.query_disc(nside, v, tq)                          # patch disc (patch_size = theta_Q)
    return (q[~old[disc]].sum()/tot, q[~new[disc]].sum()/tot,
            1 - old[pd].sum()/pd.size, 1 - new[pd].sum()/pd.size)


def fmask_stats(path, old, new, workers):
    with h5py.File(path, 'r') as f:
        nside, tq = int(f.attrs['nside']), np.radians(float(f.attrs['theta_Q'])/60)
        vec = hp.ang2vec(f['theta_center'][:], f['phi_center'][:])
    _G.update(nside=nside, tq=tq, vec=vec, old=old[nside], new=new[nside])
    with Pool(workers) as p:
        r = np.array(p.map(_fmask, range(len(vec)), chunksize=64))
    fo, fn, po, pn = r.T
    fail = lambda filt, patch: int(np.sum((filt > F_MASK) | (patch > F_MASK)))
    return dict(n_fail_fmask05_old_footprint=fail(fo, po), n_fail_fmask05_new_footprint=fail(fn, pn),
                n_fail_patch_disc_only_old=int(np.sum(po > F_MASK)), n_fail_patch_disc_only_new=int(np.sum(pn > F_MASK)),
                n_fail_filter_disc_only_old=int(np.sum(fo > F_MASK)), n_fail_filter_disc_only_new=int(np.sum(fn > F_MASK)),
                filter_masked_frac_old=dict(mean=float(fo.mean()), max=float(fo.max())),
                filter_masked_frac_new=dict(mean=float(fn.mean()), max=float(fn.max())),
                patch_masked_frac_old=dict(mean=float(po.mean()), max=float(po.max())),
                patch_masked_frac_new=dict(mean=float(pn.mean()), max=float(pn.max())))


def audit(args):
    res = {}
    for s in SAMPLES:
        kept, old, st = kept_maps(s)
        res[s] = dict(footprint=st)
        for t in THETAS:
            A, An, nk, na = new_area(SRC/f'{s}_r{t}.h5', kept)
            lost = 1 - An.astype(np.float64)/A
            d = dict(n_patches=int(A.size), area_old_check='exact (float32)',
                     frac_patches_changed=float(np.mean(nk < na)), mean_area_lost=float(lost.mean()),
                     median_area_lost=float(np.median(lost)), max_area_lost=float(lost.max()),
                     n_lost_gt10=int(np.sum(lost > .1)), n_lost_gt50=int(np.sum(lost > .5)))
            d.update(fmask_stats(SRC/f'{s}_r{t}.h5', old, kept, args.workers))
            res[s][f'r{t}'] = d
            print(s, t, json.dumps(d), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'AUDIT.json').write_text(json.dumps(res, indent=1) + '\n')


# ------------------------------------------------------------------ build
def copy_hash(job):
    src, dst = job
    h = hashlib.sha256()
    tmp = dst.with_suffix('.h5.part')
    with open(src, 'rb') as fi, open(tmp, 'wb') as fo:
        for b in iter(lambda: fi.read(1 << 26), b''):
            h.update(b)
            fo.write(b)
    tmp.rename(dst)
    return h.hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 26), b''):
            h.update(b)
    return h.hexdigest()


def build(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    ref = src_sha()
    jobs = [(SRC/f'{s}_r{t}.h5', out/out_name(s, t)) for s in SAMPLES for t in THETAS]
    for _, d in jobs:
        if d.exists():
            sys.exit(f'{d} exists: a versioned product is never overwritten')
    t0 = time.time()
    with Pool(min(args.workers, len(jobs))) as p:
        shas = p.map(copy_hash, jobs)
    for (src, _), h in zip(jobs, shas):
        if h != ref[src.name]:
            sys.exit(f'{src}: sha256 {h} != SHA256SUMS {ref[src.name]} (copy kept as .h5 for inspection)')
    print(f'copied {len(jobs)} files, source sha256 verified ({time.time() - t0:.0f} s)', flush=True)
    prov = dict(version=VERSION, built=time.strftime('%Y-%m-%d %H:%M:%S %Z'), builder=str(Path(__file__).resolve()),
                source_dir=str(SRC), pixpoint_format_version=5, files={})
    for s in SAMPLES:
        kept, _, st = kept_maps(s)
        for t in THETAS:
            src, dst = SRC/f'{s}_r{t}.h5', out/out_name(s, t)
            A, An, nk, na = new_area(src, kept)
            os.chmod(dst, 0o660)
            with h5py.File(dst, 'r+') as f:
                assert f['Q_patch_area'].shape == An.shape and f['Q_patch_area'].dtype == np.float32
                f['Q_patch_area'][...] = An
                f.attrs['lfm_version'] = VERSION
                f.attrs['lfm_source_file'] = src.name
                f.attrs['lfm_source_sha256'] = ref[src.name]
                f.attrs['lfm_footprint_cut'] = (f'DECADE C0.3 (fracdet < 0.3 removed), {Path(st["mask"]).name} '
                                                f'sha256 {st["mask_sha256"]}')
                f.attrs['lfm_modified'] = ('Q_patch_area = kept aperture pixels x pixel area (all other datasets '
                                           'byte-identical to the source file)')
            with h5py.File(dst, 'r') as f:
                assert np.array_equal(f['Q_patch_area'][:], An)
            os.chmod(dst, 0o440)
            lost = 1 - An.astype(np.float64)/A
            prov['files'][dst.name] = dict(source=src.name, source_sha256=ref[src.name], sample=s, theta_Q=t,
                                           n_patches=int(A.size), mean_area_lost=float(lost.mean()),
                                           max_area_lost=float(lost.max()), footprint=st)
    t0 = time.time()
    with Pool(min(args.workers, len(jobs))) as p:
        shas = p.map(sha_file, [d for _, d in jobs])
    lines, sizes = [], []
    for (_, d), h in zip(jobs, shas):
        prov['files'][d.name].update(sha256=h, size=d.stat().st_size)
        lines.append(f'{h}  {d.name}')
        sizes.append(f'{d.stat().st_size}  {d.name}')
    (out/'SHA256SUMS').write_text('\n'.join(lines) + '\n')
    (out/'SIZES').write_text('\n'.join(sizes) + '\n')
    (out/'PROVENANCE.json').write_text(json.dumps(prov, indent=1) + '\n')
    print(f'sha256 of the products ({time.time() - t0:.0f} s); wrote SHA256SUMS, SIZES, PROVENANCE.json in {out}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=('audit', 'build'))
    ap.add_argument('--out', type=Path, default=OUT)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    {'audit': audit, 'build': build}[args.step](args)


if __name__ == '__main__':
    main()
