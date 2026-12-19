#!/usr/bin/env python3
"""Production observed-SC removal products, version v2 (frozen SC prescription 'lpor', user decision 2026-12-18).

One file per sample, built ONCE from the data and read by the mock makers (source_clustering.load_sc_removal); nothing
data-derived is recomputed per mock.  Format (unchanged from v1): nside, ntomo, c (Poisson truncation: 3 BFD count
estimator, 1 otherwise), meta, and per bin t
  idx_t   sorted data-frame RING pixels (NSIDE 1024; mdet/DECADE: rotate_and_rebin(.., rot=0) of the NSIDE-2048 pixel,
          as make_WL_sample; BFD: catalogue-frame NSIDE-1024 pixel, as make_bfd_map_count)
  mu_t    selection-aware expected count mu = lambda_A s_nn (A = geo for DES Y6/BFD, dr3 for DECADE NGC/SGC)
  rhat_t  observed-SC modulation h_c(mu max(1 + delta^, 0.05)) / h_c(mu), delta^ = LPO-r reconstruction of the data
          counts (joint 4x4 empirical-noise Wiener filter, own-pixel weight removed and rescaled by 1/(1 - w_aa))
+ (v2) b_fit, b_used (fitted / bounded reconstruction SC bias per bin), b_bounds, version, check (JSON comparison with
  the research reconstruction).

Changes from v1: the reconstruction bound of the fitted observed SC bias is [0.8, 2.8] for ALL samples (v1: DES Y6
and BFD [0.8, 1.7]; BFD bin 4 was clipped from 1.76 to 1.70); DECADE NGC/SGC exclude the C0.3 low-coverage pixels
(decade_fd03_mask_<S>.npz, DR3 fracdet < 0.3) from the reconstruction input and the product footprint (research
configuration C03, label LPOrC03W28).  The lower bound 0.8 is the research-code default (val_lib.recon_ws bmin) and is
kept so that the products equal the validated reconstructions; no fitted bias is near it (smallest 0.96).

The reconstruction is recomputed here with the research implementation (val_lib.recon_lpo(rescale=True), env
CF_BMAX = 2.8 set before import) and compared with the research output of exp/cf_mult.py:
  DESY6, BFD   SCR/<S>/rhat_LPOrW28.npz            (CF_BMAX=2.8 cf_mult.py <S> LPOr)
  NGC, SGC     SCR/<S>/rhat_LPOr-WSiLPOrC03W28.npz (CF_AREA=dr3 CF_FIX=C03 CF_BMAX=2.8 cf_mult.py <S> LPOr,WSiLPOr)
(key d_LPOr_0_<t>); the build fails if they differ by more than float32 storage precision.

Research code location: env SC_EXP_DIR (default: the NERSC home clone Projects/sc_noise_unified/exp, not in git).
usage: make_sc_removal_v2.py SAMPLE OUTDIR [--mask-dir DIR]   (NGC/SGC: DIR/decade_fd03_mask_<S>.npz, default OUTDIR)"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ['CF_BMAX'] = '2.8'                 # before val_lib is imported (val_lib.BMAX)
import numpy as np                            # noqa: E402

EXP = Path(os.environ.get('SC_EXP_DIR', '/global/u2/m/mgatti/LSS_forward_model/Projects/sc_noise_unified/exp'))
sys.path.insert(0, str(EXP))
import val_lib                                               # noqa: E402
from cf_lib import SCR                                       # noqa: E402
from val_lib import Sample, modH, recon_lpo, fix_inputs      # noqa: E402

VERSION = 'v2'
BOUNDS = (0.8, 2.8)
TOL_D = 1e-5                                  # |delta^ - research| (research stores float32; |delta^| <~ 3)


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sample', choices=['DESY6', 'BFD', 'NGC', 'SGC'])
    ap.add_argument('outdir', type=Path)
    ap.add_argument('--mask-dir', type=Path)
    a = ap.parse_args()
    S, OUTD = a.sample, a.outdir
    assert val_lib.BMAX == BOUNDS[1]
    decade = S in ('NGC', 'SGC')
    A = 'dr3' if decade else 'geo'
    X = Sample(S)
    MU = [X.mu(A, 'nn', t) for t in range(4)]
    keep, mask_path = None, None
    if decade:
        mask_path = (a.mask_dir or OUTD)/f'decade_fd03_mask_{S}.npz'
        M = np.load(mask_path)
        assert float(M['threshold']) == 0.3 and int(M['nside']) == 1024 and not bool(M['nest'])
        keep = [M['keep'][X.idx[t]] for t in range(4)]
        _, _, K2, _ = fix_inputs('C03', S, X.idx, X.N, MU, MU)        # research definition of the kept pixels
        assert all(np.array_equal(keep[t], K2[t]) for t in range(4)), 'mask file != val_lib.fix_inputs C03'
        ref = SCR/S/'rhat_LPOr-WSiLPOrC03W28.npz'
    else:
        ref = SCR/S/'rhat_LPOrW28.npz'
    d, (W, bt0, bt, wd) = recon_lpo(X.N, MU, X.idx, X.Cth, rescale=True, keep=keep)
    assert np.allclose(bt, np.clip(bt0, *BOUNDS))
    R = np.load(ref)
    out = {'nside': 1024, 'ntomo': 4, 'c': X.c}
    cmp = {}
    for t in range(4):
        k = np.ones(len(X.idx[t]), bool) if keep is None else keep[t]
        dr = R[f'd_LPOr_0_{t}'].astype(float)
        rh = modH(1 + d[t], MU[t], X.c)
        rr = modH(1 + dr, MU[t], X.c)
        cmp[t] = dict(n_pix=int(k.sum()), n_removed=int((~k).sum()), max_abs_d=float(np.max(np.abs(d[t] - dr)[k])),
                      rms_d=float(np.std(dr[k])), max_rel_rhat=float(np.max(np.abs(rh/rr - 1)[k])),
                      rms_log_rhat=float(np.std(np.log(rh[k]))), mean_mu=float(np.mean(MU[t][k])))
        print(S, t, json.dumps(cmp[t]), flush=True)
        if not cmp[t]['max_abs_d'] < TOL_D:
            raise SystemExit(f'{S} bin {t}: reconstruction differs from the research output {ref}: {cmp[t]}')
        idx, mu, r = X.idx[t][k], MU[t][k], rh[k]
        assert np.all(np.diff(idx) > 0) and np.all(np.isfinite(r)) and np.all(r > 0) and np.all(mu > 0)
        out[f'idx_{t}'] = idx.astype(np.int64)
        out[f'mu_{t}'] = mu.astype(np.float32)
        out[f'rhat_{t}'] = r.astype(np.float32)
    print(S, 'b_t fit', np.round(bt0, 4).tolist(), '-> used', np.round(bt, 4).tolist(), flush=True)
    git = subprocess.run(['git', '-C', str(Path(__file__).parent), 'rev-parse', '--short', 'HEAD'],
                         capture_output=True, text=True).stdout.strip()
    out['b_fit'] = np.asarray(bt0, float)
    out['b_used'] = np.asarray(bt, float)
    out['b_bounds'] = np.asarray(BOUNDS, float)
    out['version'] = VERSION
    out['check'] = json.dumps(dict(reference=str(ref), reference_sha256=sha256(ref), bins=cmp))
    if mask_path is not None:
        out['mask'] = str(mask_path)
        out['mask_sha256'] = sha256(mask_path)
    out['meta'] = (f'version={VERSION}; sample={S}; selection={A}-nn-mu; reconstruction=LPOr (val_lib.recon_lpo '
                   f'rescale=True, joint WS, b in [{BOUNDS[0]},{BOUNDS[1]}], fitted b_t {np.round(bt0, 3).tolist()}, '
                   f'used {np.round(bt, 3).tolist()}); '
                   + (f'C0.3 mask {mask_path} (reconstruction input and product footprint: kept pixels only); '
                      if decade else '')
                   + f'c={X.c}; research check {ref} (d_LPOr_0_t); builder={Path(__file__).resolve()} (git {git}); '
                   f'research code {EXP}; status: production (frozen prescription 2026-12-18)')
    OUTD.mkdir(parents=True, exist_ok=True)
    dst = OUTD/(f'sc_removal_{S}_fd03.npz' if decade else f'sc_removal_{S}.npz')
    if dst.exists():
        raise SystemExit(f'{dst} exists: products are never overwritten')
    np.savez(dst, **out)
    print('wrote', dst, os.path.getsize(dst)/1e6, 'MB', sha256(dst), flush=True)


if __name__ == '__main__':
    main()
