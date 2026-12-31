#!/usr/bin/env python3
"""Section 4/5 inputs (2026-12-31): every SC residual already measured in the production data-vector space, collected on
the archive feature labels (shiftin_<S>.npz order).  Nothing is re-measured.
  T2|<m>   Test 2 (Wiener-filter replacement accuracy, cf_e2e.py): D = stats(method m) - stats(ideal) of the same target
           mock B (Gower signal + its own SC) and observed universe A; production configuration of the S8 figure row (a):
           DES Y6 / BFD universes J = 0-3, NGC / SGC 's4C03j0-3' (data-selection residual, C0.3, labels _fd3); targets
           fid1_r0 and fid105_r0 at the mid biases -> 8 realisations; m = LPOr (production), HIST, oracle, WS.
  RC|<m>   real-catalogue identical inputs (identical_inputs.py set 'bpref'): D = stats(cf-<P>_<m>_fXX) - stats(cf-<P>_N0x)
           per noise seed k = 0, 1, averaged over k; 14 realisations; m = LPOr (LPOr[C03]W28), HIST.
           A noise-only consistency test against the real (unknown) SC: not an accuracy test.
usage: collect_residuals.py -> /pscratch/sd/m/mgatti/sc_appendix_tmp/plan31/resid/resid_<S>.npz"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '/global/u2/m/mgatti/LSS_forward_model/Projects/sc_noise_unified/exp')
from cons_stats_lib import load as load_stats  # noqa: E402
from osr_lib import OSR  # noqa: E402

OUT = Path('/pscratch/sd/m/mgatti/sc_appendix_tmp/plan31/resid')
OUT.mkdir(parents=True, exist_ok=True)
PFX = {'DESY6': 'D', 'BFD': 'B', 'NGC': 'N', 'SGC': 'S'}
F14 = [f'f{i:02d}' for i in range(14)]
for S, P in PFX.items():
    lab = np.load(OSR/'val'/'retired_801sim_template'/f'shiftin_{S}.npz')['labels']  # label order only (template retired)
    dec = S in ('NGC', 'SGC')

    def vec(label, k=0):
        r = load_stats(k, label, S)
        if r is None:
            return None
        d = dict(zip(*r))
        return np.array([d.get(l, np.nan) for l in lab])
    out = {'labels': lab}
    js = [f's4C03j{j}' for j in range(4)] if dec else [str(j) for j in range(4)]
    fs = '_fd3' if dec else ''
    for m in ('LPOr', 'HIST', 'oracle', 'WS'):
        D = []
        for tg, fid in (('f1mid', 'fid1_r0'), ('f5mid', 'fid105_r0')):
            for j in js:
                base = f'sig-e2e_{fid}pnoi-e2e_{P}{j}_{tg}_'
                a, b = vec(base + m + fs), vec(base + 'ideal' + fs)
                if a is not None and b is not None:
                    D.append(a - b)
        if D:
            out[f'T2|{m}'] = np.array(D)
        print(S, 'T2', m, len(D), flush=True)
    c = 'C03' if dec else ''
    ref = [vec(f'cf-{P}_N0x{fs}', k) for k in range(2)]
    for m, pre in (('LPOr', f'LPOr{c}W28'), ('HIST', 'HIST')):
        D = []
        for d in F14:
            v = [vec(f'cf-{P}_{pre}_{d}{fs}', k) for k in range(2)]
            if all(x is not None for x in v) and all(r is not None for r in ref):
                D.append(np.mean([v[k] - ref[k] for k in range(2)], 0))
        out[f'RC|{m}'] = np.array(D)
        print(S, 'RC', m, len(D), flush=True)
    np.savez(OUT/f'resid_{S}.npz', **out)
