#!/usr/bin/env python3
"""Map-level angular transfer function of the density chains (FLAMINGO / Gower NGP-4096, Flagship 2 NGP-8192).

For a linear map operation the expected output C_l depends only on the input C_l (Gaussianity is irrelevant for the
mean), so a Gaussian field with the measured high-l spectrum of a real shell gives the chain transfer, including the
anisotropic part of the HEALPix pixel window (aliasing), exactly up to the resolution of the high-resolution parent.

Per shell (FLAMINGO L1_m9_DMO lc0 native NSIDE-4096 TotalMass maps, NGP deposit at NSIDE 16384 then downsampled
(Schaye+23 App. A2, Table A2: total mass not SPH-smoothed)):
  1. C_l^4096(map) up to l = 8191, input spectrum C_in = C_l^4096 / pixwin(4096)^2, extended as a power law to 16383,
  2. Gaussian alm (lmax 16383) -> map at NSIDE 8192 with pixwin(8192) (pixel-area average = NGP-8192 parent),
  3. chain A 'ngp4096'  (FLAMINGO native, Gower): ud_grade 8192 -> 4096 (pixel average = NGP-4096 of the parent),
         map2alm(lmax 2048) / pixwin(4096), alm2map(1024, pixwin=True)            [production maps.make_density_maps]
     chain B 'fs2'      (Flagship 2): NGP-8192 parent -> map2alm(lmax 8192) -> alm2map(4096, pixwin=True), then chain A's
         harmonic downgrade (/ pixwin(4096) etc.)                                  [Examples/FS.ipynb cell 17]
  4. T(l) = C_l^1024(out) / [C_l(realised input alm) x pixwin(1024)^2 x W_model(l)], W_model = 1 (A) or
     pixwin(8192)^2 (B, the window now modelled in nbval_compare.chain_windows).  T - 1 = unmodelled window + aliasing.
The NSIDE-8192 parent misses sub-8192 structure, so the NGP-4096 aliasing is a lower bound from power at l > 16383
(suppressed by pixwin(8192) ~ the same factor that suppresses it in the real maps).
Output: <workdir>/chain_transfer/transfer.npz + transfer.json
"""
import json
import sys
import time
from pathlib import Path

import healpy as hp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nbval_config as C   # noqa: E402

SHELLS = (0, 6, 20)        # z ~ 0-0.05 (thick low-z), ~0.30-0.35, ~1.0-1.05
LMAX_OUT = 2048


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def chain_ngp4096(m4096):
    alm = hp.map2alm(m4096, lmax=LMAX_OUT)
    alm = hp.almxfl(alm, 1/hp.pixwin(4096)[:LMAX_OUT + 1])
    return hp.alm2map(alm, nside=1024, pixwin=True)


def main():
    cfg = C.load(None)
    C.setup_paths(cfg)
    sys.path.insert(0, C.need(cfg, 'hw_dir'))
    import hw_adapter as hw
    od = Path(C.need(cfg, 'workdir'))/'chain_transfer'
    od.mkdir(exist_ok=True)
    pw1024 = hp.pixwin(1024)[:LMAX_OUT + 1]**2
    pw8192 = hp.pixwin(8192)[:LMAX_OUT + 1]**2
    out, js = {}, {}
    for i in SHELLS:
        t0 = time.time()
        r = hw.read_native_shell('L1000N1800', 'L1_m9_DMO', i, lc=0)
        d = r['delta']
        cl4096 = hp.anafast(d, lmax=8191)
        log(f'shell {i}: native C_l in {time.time() - t0:.0f} s, chi {r["comoving_inner_radius"]:.0f}-'
            f'{r["comoving_outer_radius"]:.0f} Mpc')
        l = np.arange(16384)
        cin = np.zeros(16384)
        cin[:8192] = cl4096/hp.pixwin(4096)[:8192]**2
        # power-law extension from l 6000-8000 (log-log fit); C_in(0,1) = 0
        sl = slice(6000, 8000)
        p = np.polyfit(np.log(l[sl]), np.log(cin[sl]), 1)
        cin[8192:] = np.exp(np.polyval(p, np.log(l[8192:])))
        cin[:2] = 0.
        np.random.seed(1000 + i)
        alm = hp.synalm(cin, lmax=16383)
        creal = hp.alm2cl(alm)[:LMAX_OUT + 1]
        m8192 = hp.alm2map(alm, nside=8192, lmax=16383, pixwin=True)     # area average over 8192 pixels (NGP-8192)
        del alm
        log(f'shell {i}: parent at 8192 ({time.time() - t0:.0f} s); slope {p[0]:.2f}')
        mA = chain_ngp4096(hp.ud_grade(m8192, 4096))
        clA = hp.anafast(mA, lmax=LMAX_OUT)
        alm8 = hp.map2alm(m8192, lmax=8192)
        del m8192
        m4096_fs2 = hp.alm2map(alm8, nside=4096, lmax=8192, pixwin=True)
        del alm8
        alm4 = hp.map2alm(m4096_fs2, lmax=LMAX_OUT)
        alm4 = hp.almxfl(alm4, 1/hp.pixwin(4096)[:LMAX_OUT + 1])
        mB = hp.alm2map(alm4, nside=1024, pixwin=True)
        clB = hp.anafast(mB, lmax=LMAX_OUT)
        TA = clA/(creal*pw1024)
        TB = clB/(creal*pw1024*pw8192)
        TB_unmodelled = clB/(creal*pw1024)
        out[f's{i}|TA'], out[f's{i}|TB'], out[f's{i}|TB_nowin'] = TA, TB, TB_unmodelled
        out[f's{i}|cin'] = cin
        lb = [(30, 300), (300, 1000), (1000, 1500), (1500, 2000), (2000, 2048)]
        js[f'shell{i}'] = dict(
            chi=[r['comoving_inner_radius'], r['comoving_outer_radius']], highl_slope=float(p[0]),
            ngp4096_TminusOne_pct={f'{a}-{b}': float(100*(TA[a:b].mean() - 1)) for a, b in lb},
            fs2_with_pw8192_TminusOne_pct={f'{a}-{b}': float(100*(TB[a:b].mean() - 1)) for a, b in lb},
            fs2_without_pw8192_TminusOne_pct={f'{a}-{b}': float(100*(TB_unmodelled[a:b].mean() - 1)) for a, b in lb})
        log(f'shell {i}: done ({time.time() - t0:.0f} s)', json.dumps(js[f'shell{i}']))
    np.savez(od/'transfer.npz', **out)
    (od/'transfer.json').write_text(json.dumps(js, indent=1))
    log('saved', od)


if __name__ == '__main__':
    main()
