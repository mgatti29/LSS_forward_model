#!/usr/bin/env python3
"""Frames, mirror signs and galaxy x CMB-lensing consistency of the new Hypatia mocks (one simulation, rot 0-3).

For every rotation, smoothed (top hat, 24') convergence maps in the data frame:
  * DESY6 mdet (stored in the simulation frame, moved by the rotation permutation) vs BFD (count estimator, stored in
    the catalogue = data frame): correlation coefficient per bin on the common footprint. Same sky, same LSS:
    positive and rotation independent if both frames are right. Nulls: BFD permuted as if it were in the simulation
    frame; DESY6 left in the simulation frame.
  * Shear-first rotation (permute e1, e2 and flip e2 for the mirrored rot 2, 3, then KS) vs the production order
    (KS in the simulation frame, permute the E map): identical up to SHT accuracy; without the e2 flip, E is mixed
    with B (rot 2, 3).
  * kappa_CMB (simulation frame, NSIDE 2048) moved to the data frame, ACT mask: correlation with DESY6 / BFD bin 3 on
    the overlap; null: kappa_CMB not rotated.
usage: validate_frames.py SIM_DIR OUT_JSON [model] [b]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import healpy as hp

from LSS_forward_model import summary_statistics as ss

NSIDE, LMAX, LMIN, SCALE = 1024, 2000, 50, 24.0
ACT = os.environ.get('LFM_ACT_MASK', '/global/cfs/cdirs/m5099/misc/mgatti/gower_street_1p0_sbi_nside1024/statistics_inputs_v1/act_mask.npy')


def smooth(alm):
    return hp.alm2map(hp.almxfl(alm, ss.window(LMAX, SCALE)), NSIDE, lmax=LMAX)


def kappa_from_shear(d, src_E=None, src_shear=None, flip=False):
    """Smoothed data-frame map. src_E: production (KS, then permute the E map); src_shear: permute the shear first."""
    npix = hp.nside2npix(NSIDE)
    e1 = ss.sparse_to_map(d['idx_'], d['e1'], npix)
    e2 = ss.sparse_to_map(d['idx_'], d['e2'], npix)
    mask = e2 != 0
    if src_shear is not None:
        e1, e2, mask = e1[src_shear], e2[src_shear]*(-1 if flip else 1), mask[src_shear]
    E, alm = ss.ks_E_map(e1, e2, NSIDE, LMAX, LMIN)
    if src_E is not None:
        E, alm = ss.to_data_frame(E, alm, src_E, LMAX)
        mask = mask[src_E]
    return smooth(alm), mask


def corr(a, b, m):
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float(np.sum(a*b)/np.sqrt(np.sum(a*a)*np.sum(b*b)))


def main(sim, out_json, model='halo', b=0):
    sim = Path(sim)
    act = np.load(ACT).astype(bool)
    res = {}
    for r in range(4):
        src, src2 = ss.frame_pixels(NSIDE, r), ss.frame_pixels(2048, r)
        des = np.load(sim/f'mock_{model}_b{b}_r{r}_DESY6.npy', allow_pickle=True).item()
        bfd = np.load(sim/f'mock_{model}_b{b}_r{r}_BFD.npy', allow_pickle=True).item()
        R = res[f'rot{r}'] = {'des_x_bfd': [], 'des_x_bfd_null_bfd_permuted': [], 'des_x_bfd_null_des_unrotated': [],
                              'shear_first_vs_production': [], 'shear_first_no_flip_vs_production': []}
        for t in range(4):
            kd, md = kappa_from_shear(des[t], src_E=src if r else None)
            kb, mb = kappa_from_shear(bfd[t])
            m = md & mb
            R['des_x_bfd'].append(corr(kd, kb, m))
            if r:
                kbw, mbw = kappa_from_shear(bfd[t], src_E=src)
                R['des_x_bfd_null_bfd_permuted'].append(corr(kd, kbw, md & mbw))
                kdu, mdu = kappa_from_shear(des[t])
                R['des_x_bfd_null_des_unrotated'].append(corr(kdu, kb, mdu & mb))
                kf, mf = kappa_from_shear(des[t], src_shear=src, flip=ss.MIRROR[r])
                R['shear_first_vs_production'].append(
                    dict(corr=corr(kf, kd, md), rel_rms=float(np.std((kf - kd)[md])/np.std(kd[md])), same_mask=bool(np.array_equal(mf, md))))
                if ss.MIRROR[r]:
                    kn, _ = kappa_from_shear(des[t], src_shear=src, flip=False)
                    R['shear_first_no_flip_vs_production'].append(
                        dict(corr=corr(kn, kd, md), rms_ratio=float(np.std(kn[md])/np.std(kd[md]))))
            if t == 3:
                kc = np.load(sim/f'kappa_cmb_2048_b{b}.npy').astype(np.float64)
                ka = smooth(ss.scalar_alm(kc[src2], LMAX, LMIN))
                kn = smooth(ss.scalar_alm(kc, LMAX, LMIN))
                R['kcmb_x_des_bin3'] = corr(kd, ka, md & act)
                R['kcmb_x_bfd_bin3'] = corr(kb, ka, mb & act)
                R['kcmb_x_des_bin3_null_unrotated'] = corr(kd, kn, md & act) if r else None
                R['act_overlap_deg2'] = float(np.sum(md & act)*hp.nside2pixarea(NSIDE, degrees=True))
        print(f'rot {r}:', json.dumps(R), flush=True)
    Path(out_json).write_text(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], *(sys.argv[3:4] or ['halo']), *(map(int, sys.argv[4:5]) or [0]))
