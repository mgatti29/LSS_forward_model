#!/usr/bin/env python3
"""DECADE footprint cut C0.3 (footprint_cut.py; production default) applied identically to data and mocks (2026-12-18).

For one DECADE sample:
  1. data maps with (default) and without (--no-decade-fd-mask) the cut (make_data_maps.py, subprocess): the cut map
     = the uncut map restricted to the kept pixels (same e1, e2, w_sum, n_source there), no removed pixel left;
  2. mocks with the cut (make_mocks.Sample(S, fd_mask) + make_mocks.make_mock, NLA, one noise seed) on the fiducial
     test simulation: historical SC noise path ('calibrated', sc_priors_historical.json) at rotation 0, and the
     production prescription (sc_priors.json, lpor, C0.3 product attached by Sample.setup_sc) at rotations 0 and 2:
     stored pixels at rotation 0 == cut data pixels per bin; rotation 2 pulled back to the data frame
     (summary_statistics.frame_pixels) has no pixel outside the kept area;
  3. the C0.3 'lpor' product refuses an uncut sample (Sample.setup_sc guard).
usage: validate_decade_fd_mask.py SAMPLE OUT_DIR   (NERSC inputs; ~100 GB memory, ~15 min)"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1]
sys.path.insert(0, str(RUN.parents[1]))
sys.path.insert(0, str(RUN))
import make_mocks as mk                                       # noqa: E402
import footprint_cut                                          # noqa: E402
from LSS_forward_model.cosmology import read_sims_params, recover_shell_info   # noqa: E402
from LSS_forward_model.summary_statistics import frame_pixels  # noqa: E402

S, OUT = sys.argv[1], Path(sys.argv[2])
SIM = Path(os.environ.get('LFM_FD_TEST_SIM', '/global/cfs/cdirs/m5099/GowerSt2/Fiducial/1_big'))
FIELDS = Path(os.environ.get('LFM_FD_TEST_FIELDS', '/pscratch/sd/m/mgatti/sc_noise_unified/exp/fields'))
OUT.mkdir(parents=True, exist_ok=True)
MASK = footprint_cut.mask_paths()[S]
keep, info = footprint_cut.load_mask(MASK)
res, ok = {'sample': S, 'mask': info['path'], 'mask_sha256': info['sha256']}, True

# 1. data -------------------------------------------------------------------------------------------------------
for tag, extra in (('full', ['--no-decade-fd-mask']), ('cut', [])):
    if not (OUT/f'data_{tag}'/f'data_{S}.npy').exists():
        subprocess.run([sys.executable, str(RUN/'measure/make_data_maps.py'), str(OUT/f'data_{tag}'), '--samples', S]
                       + extra, check=True)
full = np.load(OUT/'data_full'/f'data_{S}.npy', allow_pickle=True).item()
cut = np.load(OUT/'data_cut'/f'data_{S}.npy', allow_pickle=True).item()
res['data'] = {}
for t in range(4):
    f, c = full[t], cut[t]
    k = keep[f['idx_']]
    same = bool(np.array_equal(c['idx_'], f['idx_'][k]) and
                all(np.array_equal(c[q], f[q][k]) for q in ('e1', 'e2', 'w_sum', 'n_source', 'var_e')))
    res['data'][t] = dict(npix_full=int(f['idx_'].size), npix_cut=int(c['idx_'].size),
                          area_frac_removed=float(1 - k.mean()), removed_left=int(np.sum(~keep[c['idx_']])),
                          cut_equals_full_on_kept=same)
    ok &= same and res['data'][t]['removed_left'] == 0
res['data_provenance_mask'] = cut['data_provenance'].get('decade_fd_mask', {}).get('path')
ok &= res['data_provenance_mask'] == str(MASK)
print(json.dumps(res['data'], indent=1), flush=True)

# 2. mocks ------------------------------------------------------------------------------------------------------
sp, cb = read_sims_params(str(SIM) + '/')
si = recover_shell_info(str(SIM/'z_values.txt'), max_z=49)
fields = {'gamma': np.load(FIELDS/'gamma.npy', mmap_mode='r'), 'density': np.load(SIM/'delta_1024.npy', mmap_mode='r'),
          'IA_shear': np.load(FIELDS/'IA_shear.npy', mmap_mode='r')}
sample = mk.Sample(S, fd_mask=MASK)
prod_cfg = json.loads((RUN/'config/sc_priors.json').read_text())
hist_cfg = json.loads((RUN/'config/sc_priors_historical.json').read_text())
mk.SC_CFG = prod_cfg
sample.setup_sc('lpor')
nuis = {'dz': np.zeros(4), 'dm': np.ones(4), 'bias_sc': np.array([1.2, 1.4, 1.6, 2.2]),
        'bias_sc_slope': np.full(4, 0.55), 'noise_seed': 4242}
_, _, zeff, ngal = mk.shells_for(sample, nuis, si)
ia = {'A_IA': 0.3, 'eta_IA': 0.0}
res['mock'] = {}
for label, norm, rot in (('calibrated_r0', None, 0), ('lpor_r0', 'lpor', 0), ('lpor_r2', 'lpor', 2)):
    mk.SC_CFG = prod_cfg if norm == 'lpor' else hist_cfg
    mock, _ = mk.make_mock(sample, 'nla', ia, None, sp, nuis, zeff, ngal, cb, fields, rot, sc_noise_norm=norm)
    assert mock['sims_parameters']['decade_fd_mask'] == MASK
    r = {}
    if rot == 0:
        for t in range(4):
            idx = np.sort(mock[t]['idx_'].astype(np.int64))
            r[t] = dict(npix=int(idx.size), equal_to_cut_data=bool(np.array_equal(idx, cut[t]['idx_'])),
                        removed_left=int(np.sum(~keep[idx])),
                        finite=bool(np.all(np.isfinite(mock[t]['e1'])) and np.all(np.isfinite(mock[t]['e2']))))
            ok &= r[t]['equal_to_cut_data'] and r[t]['removed_left'] == 0 and r[t]['finite']
    else:
        src = frame_pixels(1024, rot)                       # data-frame pixel p sees simulation pixel src[p]
        for t in range(4):
            sim_obs = np.zeros(src.size, bool)
            sim_obs[mock[t]['idx_']] = True
            pdat = np.flatnonzero(sim_obs[src])
            r[t] = dict(npix=int(mock[t]['idx_'].size), pulled_back=int(pdat.size),
                        removed_left=int(np.sum(~keep[pdat])),
                        frac_cut_data_covered=float(np.isin(cut[t]['idx_'], pdat).mean()),
                        frac_outside_cut_data=float(1 - np.isin(pdat, cut[t]['idx_']).mean()))
            ok &= r[t]['removed_left'] == 0
    res['mock'][label] = r
    print(label, json.dumps(r), flush=True)
    del mock

# 3. guard: the C0.3 'lpor' product needs the cut ------------------------------------------------------------------
sample.fd_mask = None
mk.SC_CFG = prod_cfg
try:
    sample.setup_sc('lpor')
    res['guard'] = 'NOT raised'
    ok = False
except ValueError as e:
    res['guard'] = f'raised: {e}'
print(res['guard'])
res['passed'] = bool(ok)
(OUT/f'validate_decade_fd_mask_{S}.json').write_text(json.dumps(res, indent=1, default=str) + '\n')
print('PASSED' if ok else 'FAILED', OUT/f'validate_decade_fd_mask_{S}.json')
sys.exit(0 if ok else 1)
