"""Hypatia tests for the independent tSZ painter, one simulation.

1. smoke   : full-sky NSIDE 2048 map with production settings (M_FoF > 1e13, z < 1.5). Records wall time, halo
             count, <y>, finiteness/positivity, and compares C_yy / pixwin^2 with an NSIDE 1024 paint of the same
             halos (expected agreement ~1 % for l < 2000).
2. threshold : paints disjoint FoF-mass slices and reports, for each lower threshold, C_yy relative to the lowest
             threshold, in l bands.

Adapted from CMBLensForge scripts/tsz/hypatia/tsz_smoke_and_mass_threshold.py (commit 42d0a4a).

python tsz_smoke_and_mass_threshold.py --halos H.parquet --sim-dir SIM --outdir OUT [--kappa kappa_cmb.npy] \\
    [--stage smoke threshold] [--njobs 128]
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

LFM = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, LFM)
from LSS_forward_model.tsz import load_config, build_params, FREE  # noqa: E402
from LSS_forward_model.maps import paint_tsz, baryonforge_cosmology  # noqa: E402
from LSS_forward_model.halos import load_halo_catalog, build_fof_to_m200c_interpolator  # noqa: E402
from LSS_forward_model.cosmology import read_sims_params  # noqa: E402

THETAS = {
    "fiducial": [14.129, 2.5, 0.727, -0.173],
    "lowMc":    [12.5, 5.0, 0.65, -0.173],
    "highMc":   [14.8, 2.5, 1.0, -1.5],
}
BANDS = [(30, 300), (300, 1000), (1000, 2000), (2000, 3000)]


def cl(m, nside, lmax, other=None):
    import healpy as hp
    pw = hp.pixwin(nside, lmax=lmax)
    a = hp.map2alm(m - m.mean(), lmax=lmax, iter=1)
    b = a if other is None else hp.map2alm(other - other.mean(), lmax=lmax, iter=1)
    return hp.alm2cl(a, b) / (pw**2 if other is None else pw)


def band(c):
    return [float(c[a:b].mean()) if b <= len(c) else None for a, b in BANDS]


def rss_gb():
    return (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss +
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) / 1e6


def load_and_convert(halo_path, sim_dir, z_max=1.5, log10_m_min=13.0):
    """Load halos from parquet, apply cuts, convert FoF -> M200c."""
    import pyccl as ccl
    from colossus.cosmology import cosmology as cc
    sp, extra = read_sims_params(str(sim_dir) + '/')
    colp = extra['colossus_params']
    cosmo_ccl = ccl.Cosmology(Omega_c=sp["Omega_cdm"], Omega_b=sp["Omega_b"], h=sp["h"], sigma8=sp["sigma_8"],
                              n_s=sp["n_s"], w0=sp["w0"], wa=sp["wa"], m_nu=[sp["m_nu"] / 3.0] * 3,
                              mass_split="equal", matter_power_spectrum="linear")
    halos = load_halo_catalog(str(halo_path), colp, sp, log10_m_min, no_calib=True)
    sel = halos['z'] < z_max
    halos = {k: v[sel] for k, v in halos.items()}
    cc.addCosmology('tsz_smoke', colp); cc.setCosmology('tsz_smoke')
    interp = build_fof_to_m200c_interpolator(sp, cc)
    M200c = interp(np.column_stack([np.log10(halos['M']), halos['z']]))
    cosmo_ccl, cdict = baryonforge_cosmology(cosmo_ccl, sp)
    return halos, M200c, cosmo_ccl, cdict


def paint_one(halos, M200c, theta, cosmo_ccl, cdict, nside, njobs):
    bpar = build_params(theta)
    return paint_tsz(halos['ra'], halos['dec'], M200c, halos['z'], bpar, cosmo_ccl, cdict, nside, njobs=njobs)


def smoke(halos, M200c, cosmo_ccl, cdict, a, out, S):
    sel = halos['M'] > 1e13
    h = {k: v[sel] for k, v in halos.items()}
    m2 = M200c[sel]
    res = {}
    for ns in (2048, 1024):
        t = time.time()
        y, n = paint_one(h, m2, THETAS["fiducial"], cosmo_ccl, cdict, ns, a.njobs)
        dt = time.time() - t
        np.save(out / f"y_fiducial_nside{ns}.npy", y.astype(np.float32))
        c = cl(y, ns, min(3 * ns - 1, 6000)); S[f"smoke_cyy_{ns}"] = c
        res[ns] = dict(seconds=round(dt), n_halos=n, mean_y=float(y.mean()), max_y=float(y.max()),
                       finite=bool(np.isfinite(y).all()), nonneg=bool((y >= 0).all()), peak_rss_gb=round(rss_gb(), 1))
        print(f"[smoke] NSIDE {ns}: {dt:.0f}s, {n} halos, <y> {y.mean():.3e}, finite {res[ns]['finite']}, "
              f"nonneg {res[ns]['nonneg']}", flush=True)
    r = S["smoke_cyy_2048"][:2000] / S["smoke_cyy_1024"][:2000]
    res["cyy_2048_over_1024"] = {f"{x}-{y}": float(r[x:y].mean()) for x, y in BANDS[:3]}
    print("[smoke] C_yy(2048)/C_yy(1024), pixel-window corrected:", res["cyy_2048_over_1024"], flush=True)
    return res


def threshold(halos, M200c, cosmo_ccl, cdict, a, out, S):
    import healpy as hp
    edges = [float(x) for x in a.edges]; ns = a.slice_nside; lmax = min(3 * ns - 1, 4000)
    kap = None
    if a.kappa:
        kap = hp.ud_grade(np.load(a.kappa) if a.kappa.endswith('.npy') else hp.read_map(a.kappa), ns)
    res = {}
    for name in a.thetas:
        th = THETAS[name]; slices = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            f = out / f"y_{name}_slice{lo:.1f}-{hi:.1f}_nside{ns}.npy"
            t = time.time()
            if f.exists():
                y = np.load(f).astype(np.float64); n = -1
            else:
                sel = halos['M'] > 10**lo
                if not np.isinf(hi):
                    sel &= halos['M'] <= 10**hi
                bpar = build_params(th)
                y, n = paint_tsz(halos['ra'][sel], halos['dec'][sel], M200c[sel], halos['z'][sel],
                                 bpar, cosmo_ccl, cdict, ns, njobs=a.njobs)
                np.save(f, y.astype(np.float32))
            slices.append(y)
            print(f"[threshold] {name} slice {lo}-{hi}: {n} halos {time.time() - t:.0f}s", flush=True)
        ref = sum(slices); c_ref = cl(ref, ns, lmax)
        k_ref = cl(ref, ns, lmax, kap) if kap is not None else None
        rows = {}
        for i, lo in enumerate(edges[:-1]):
            m = sum(slices[i:]); c = cl(m, ns, lmax); S[f"cyy_{name}_ge{lo}"] = c
            row = {"yy_ratio_bands": [x / y for x, y in zip(band(c), band(c_ref)) if y],
                   "mean_y_ratio": float(m.mean() / ref.mean())}
            if kap is not None:
                k = cl(m, ns, lmax, kap); S[f"cyk_{name}_ge{lo}"] = k
                row["ykappa_ratio_bands"] = [x / y for x, y in zip(band(k), band(k_ref)) if y]
            rows[f"M_FoF>=1e{lo}"] = row
            print(f"[threshold] {name} M_FoF >= 1e{lo}: <y> {row['mean_y_ratio']:.3f}, C_yy/ref per band "
                  f"{np.round(row['yy_ratio_bands'], 3).tolist()}"
                  + (f", C_yk/ref {np.round(row['ykappa_ratio_bands'], 3).tolist()}" if kap is not None else ""),
                  flush=True)
        res[name] = rows
    res["reference"] = f"all halos with M_FoF >= 1e{edges[0]}"; res["bands"] = BANDS
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--halos", required=True); ap.add_argument("--sim-dir", required=True)
    ap.add_argument("--outdir", required=True); ap.add_argument("--kappa", default=None)
    ap.add_argument("--stage", nargs="+", default=["smoke", "threshold"])
    ap.add_argument("--thetas", nargs="+", default=["fiducial", "lowMc", "highMc"])
    ap.add_argument("--edges", nargs="+", default=["12.0", "12.5", "13.0", "13.5", "14.0", "inf"])
    ap.add_argument("--slice-nside", type=int, default=1024); ap.add_argument("--njobs", type=int, default=128)
    a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    m_min = 12.0 if "threshold" in a.stage else 13.0
    halos, M200c, cosmo_ccl, cdict = load_and_convert(a.halos, a.sim_dir, z_max=1.5, log10_m_min=m_min)
    print(f"[halos] {len(halos['M'])} rows, z {halos['z'].min():.3f}-{halos['z'].max():.3f}, log10 M_FoF "
          f"{np.log10(halos['M'].min()):.2f}-{np.log10(halos['M'].max()):.2f}", flush=True)
    summ, S = {"theta": THETAS}, {}
    if "smoke" in a.stage:
        summ["smoke"] = smoke(halos, M200c, cosmo_ccl, cdict, a, out, S)
    if "threshold" in a.stage:
        summ["threshold"] = threshold(halos, M200c, cosmo_ccl, cdict, a, out, S)
    np.savez(out / "spectra.npz", **S)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print("[done]", out / "summary.json")


if __name__ == "__main__":
    main()
