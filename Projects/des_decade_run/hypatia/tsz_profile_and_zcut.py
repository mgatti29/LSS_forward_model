"""Extended tSZ profiling and mass+redshift threshold benchmark.

1. profile : Detailed runtime breakdown of paint_tsz stages, per mass decade.
2. redshift: Paint disjoint redshift slices, combine with mass slices to find optimal cuts.
3. reuse   : Measure what fraction of a two-draw pipeline can share work.

Designed to reuse y-maps from the existing mass-threshold benchmark where available.

Usage:
    python tsz_profile_and_zcut.py --halos H.parquet --sim-dir SIM --outdir OUT \
        [--stage profile redshift reuse] [--njobs 128] \
        [--kappa kappa_dmo.npy] [--mass-outdir /tmp/tsz_threshold_run889]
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
from LSS_forward_model.maps import baryonforge_cosmology  # noqa: E402
from LSS_forward_model.halos import load_halo_catalog, build_fof_to_m200c_interpolator  # noqa: E402
from LSS_forward_model.cosmology import read_sims_params  # noqa: E402

THETAS = {
    "fiducial": [14.129, 2.5, 0.727, -0.173],
    "lowMc":    [12.5, 5.0, 0.65, -0.173],
    "highMc":   [14.8, 2.5, 1.0, -1.5],
}
BANDS = [(30, 300), (300, 1000), (1000, 2000), (2000, 3000)]
MASS_EDGES = [12.0, 12.5, 13.0, 13.5, 14.0, float('inf')]
Z_EDGES = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]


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


def load_and_convert(halo_path, sim_dir, z_max=1.5, log10_m_min=12.0):
    import pyccl as ccl
    from colossus.cosmology import cosmology as cc
    sp, extra = read_sims_params(str(sim_dir) + '/')
    colp = extra['colossus_params']
    cosmo_ccl = ccl.Cosmology(Omega_c=sp["Omega_cdm"], Omega_b=sp["Omega_b"], h=sp["h"], sigma8=sp["sigma_8"],
                              n_s=sp["n_s"], w0=sp["w0"], wa=sp["wa"], m_nu=[sp["m_nu"] / 3.0] * 3,
                              mass_split="equal", matter_power_spectrum="linear")
    t0 = time.time()
    halos = load_halo_catalog(str(halo_path), colp, sp, log10_m_min, no_calib=True)
    t_load = time.time() - t0
    sel = halos['z'] < z_max
    halos = {k: v[sel] for k, v in halos.items()}
    t0 = time.time()
    cc.addCosmology('tsz_profiling', colp); cc.setCosmology('tsz_profiling')
    interp = build_fof_to_m200c_interpolator(sp, cc)
    M200c = interp(np.column_stack([np.log10(halos['M']), halos['z']]))
    t_conv = time.time() - t0
    cosmo_ccl, cdict = baryonforge_cosmology(cosmo_ccl, sp)
    return halos, M200c, cosmo_ccl, cdict, t_load, t_conv


def paint_profiled(ra, dec, M, z, bpar, cosmo_ccl, cdict, nside, njobs=16):
    """paint_tsz with timing breakdown: chain_build, tabulate, paint, total."""
    import healpy as hp
    import BaryonForge as bfn

    t = {}
    mask = np.isfinite(M) & (M > 0)
    ra, dec, M, z = ra[mask], dec[mask], M[mask], z[mask]

    t0 = time.time()
    halos_ = bfn.utils.HaloLightConeCatalog(ra, dec, M, z, cosmo=cdict)
    Gas = bfn.Profiles.Gas(**bpar)
    DMB = bfn.Profiles.DarkMatterBaryon(**bpar, twohalo=0 * bfn.Profiles.TwoHalo(**bpar))
    PRS = bfn.Profiles.Pressure(gas=Gas, darkmatterbaryon=DMB)
    PRS = PRS * (1 - bfn.Profiles.Thermodynamic.NonThermalFrac(**bpar))
    PRS = bfn.Profiles.ThermalSZ(PRS)
    PRS = bfn.Profiles.misc.ComovingToPhysical(PRS, factor=-3)
    PRS = bfn.utils.ConvolvedProfile(PRS, bfn.utils.HealPixel(NSIDE=nside))
    PRS = bfn.utils.TabulatedProfile(PRS, cosmo_ccl)
    t['chain_build'] = time.time() - t0

    t0 = time.time()
    zmin, zmax = float(z.min()), float(z.max())
    PRS.setup_interpolator(z_min=max(1e-4, zmin), z_max=zmax + 0.01, N_samples_z=10, z_linear_sampling=True,
                           R_min=1e-4, R_max=300, N_samples_R=2000, verbose=False)
    t['tabulate'] = time.time() - t0

    shell = bfn.utils.LightconeShell(np.zeros(hp.nside2npix(nside), dtype=np.float64), cosmo=cdict)
    runner = bfn.Runners.PaintProfilesShell(halos_, shell, epsilon_max=bpar["epsilon_max"], model=PRS, verbose=False)
    jobs = min(njobs, max(1, len(M) // 5000))

    t0 = time.time()
    if jobs <= 1:
        y = np.asarray(runner.process(), dtype=np.float64)
    else:
        import joblib
        with joblib.parallel_backend("loky"):
            y = np.asarray(bfn.utils.SplitJoinParallel(runner, njobs=jobs).process(), dtype=np.float64)
    t['paint'] = time.time() - t0
    t['n_halos'] = int(mask.sum())
    t['total'] = t['chain_build'] + t['tabulate'] + t['paint']
    return y, t


def profile_stage(halos, M200c, cosmo_ccl, cdict, a, out):
    """Profile: detailed runtime per mass decade, with chain/tabulate/paint split."""
    nside = 1024
    bpar = build_params(THETAS["fiducial"])
    log10M = np.log10(halos['M'])
    res = {}

    for lo, hi in zip(MASS_EDGES[:-1], MASS_EDGES[1:]):
        label = f"{lo:.1f}-{'inf' if np.isinf(hi) else f'{hi:.1f}'}"
        sel = log10M >= lo
        if not np.isinf(hi):
            sel &= log10M < hi
        n = sel.sum()
        print(f"[profile] mass {label}: {n:,} halos", flush=True)

        y, t = paint_profiled(halos['ra'][sel], halos['dec'][sel], M200c[sel], halos['z'][sel],
                              bpar, cosmo_ccl, cdict, nside, a.njobs)
        res[label] = {**t, 'halos': n, 'mean_y': float(y.mean()), 'max_y': float(y.max())}
        print(f"  chain_build={t['chain_build']:.1f}s  tabulate={t['tabulate']:.1f}s  "
              f"paint={t['paint']:.1f}s  total={t['total']:.1f}s  <y>={y.mean():.3e}", flush=True)
        del y

    # Also profile the full catalogue at production cut (M >= 1e13)
    sel = log10M >= 13.0
    n = sel.sum()
    print(f"[profile] full (>= 13.0): {n:,} halos", flush=True)
    y, t = paint_profiled(halos['ra'][sel], halos['dec'][sel], M200c[sel], halos['z'][sel],
                          bpar, cosmo_ccl, cdict, nside, a.njobs)
    res['production_ge13'] = {**t, 'halos': n, 'mean_y': float(y.mean())}
    print(f"  chain_build={t['chain_build']:.1f}s  tabulate={t['tabulate']:.1f}s  "
          f"paint={t['paint']:.1f}s  total={t['total']:.1f}s", flush=True)
    del y

    return res


def redshift_stage(halos, M200c, cosmo_ccl, cdict, a, out, S, mass_outdir=None):
    """Paint disjoint redshift slices at mass >= 13 and mass >= 12, NSIDE 1024.

    For mass >= 13 also cross with kappa if available.
    Combines with mass slices from mass_outdir if present.
    """
    import healpy as hp
    nside = a.slice_nside; lmax = min(3 * nside - 1, 4000)
    log10M = np.log10(halos['M'])

    kap = None
    if a.kappa:
        kap = hp.ud_grade(np.load(a.kappa) if a.kappa.endswith('.npy') else hp.read_map(a.kappa), nside)

    res = {}

    for name in a.thetas:
        th = THETAS[name]
        bpar = build_params(th)

        # Paint disjoint (mass, z) tiles for this theta
        # mass bins: [13, 13.5), [13.5, 14), [14, inf) — only M >= 13 for z-cut analysis
        mass_bins = [(13.0, 13.5), (13.5, 14.0), (14.0, float('inf'))]
        z_bins = list(zip(Z_EDGES[:-1], Z_EDGES[1:]))

        tiles = {}
        for mlo, mhi in mass_bins:
            for zlo, zhi in z_bins:
                label = f"m{mlo:.1f}-{'inf' if np.isinf(mhi) else f'{mhi:.1f}'}_z{zlo:.2f}-{zhi:.2f}"
                f = out / f"y_{name}_{label}_nside{nside}.npy"

                if f.exists():
                    y = np.load(f).astype(np.float64)
                    n = -1
                else:
                    sel = (log10M >= mlo) & (halos['z'] >= zlo) & (halos['z'] < zhi)
                    if not np.isinf(mhi):
                        sel &= log10M < mhi
                    n = sel.sum()
                    if n == 0:
                        y = np.zeros(hp.nside2npix(nside))
                    else:
                        y, _ = paint_profiled(halos['ra'][sel], halos['dec'][sel], M200c[sel], halos['z'][sel],
                                              bpar, cosmo_ccl, cdict, nside, a.njobs)
                    np.save(f, y.astype(np.float32))
                tiles[label] = y
                print(f"[redshift] {name} {label}: {n} halos", flush=True)

        # Reference: all halos M >= 13, z < 1.5
        ref = sum(tiles.values())
        c_ref = cl(ref, nside, lmax)
        S[f"cyy_{name}_ref_ge13"] = c_ref
        k_ref = cl(ref, nside, lmax, kap) if kap is not None else None

        rows = {}
        # Evaluate different z_max cuts
        for z_cut_idx in range(1, len(Z_EDGES)):
            z_max = Z_EDGES[z_cut_idx]
            m_tot = np.zeros(hp.nside2npix(nside))
            for mlo, mhi in mass_bins:
                for zlo, zhi in z_bins[:z_cut_idx]:
                    label = f"m{mlo:.1f}-{'inf' if np.isinf(mhi) else f'{mhi:.1f}'}_z{zlo:.2f}-{zhi:.2f}"
                    m_tot += tiles[label]
            c = cl(m_tot, nside, lmax)
            S[f"cyy_{name}_ge13_zmax{z_max:.2f}"] = c
            row = {"yy_ratio_bands": [x / y if y else 0 for x, y in zip(band(c), band(c_ref))],
                   "mean_y_ratio": float(m_tot.mean() / ref.mean()) if ref.mean() != 0 else 0}
            if kap is not None:
                k = cl(m_tot, nside, lmax, kap)
                S[f"cyk_{name}_ge13_zmax{z_max:.2f}"] = k
                row["ykappa_ratio_bands"] = [x / y if y else 0 for x, y in zip(band(k), band(k_ref))]
            rows[f"z_max={z_max:.2f}"] = row
            yy_str = np.round(row['yy_ratio_bands'], 4).tolist()
            yk_str = np.round(row.get('ykappa_ratio_bands', []), 4).tolist()
            print(f"[redshift] {name} M>=13 z_max={z_max:.2f}: <y> {row['mean_y_ratio']:.4f}, "
                  f"C_yy/ref {yy_str}"
                  + (f", C_yk/ref {yk_str}" if kap is not None else ""),
                  flush=True)

        # Evaluate combined mass+z cuts
        for m_cut in [13.0, 13.5, 14.0]:
            for z_max in [0.75, 1.0, 1.25, 1.5]:
                m_tot = np.zeros(hp.nside2npix(nside))
                for mlo, mhi in mass_bins:
                    if mlo < m_cut:
                        continue
                    for zlo, zhi in z_bins:
                        if zhi > z_max:
                            break
                        label = f"m{mlo:.1f}-{'inf' if np.isinf(mhi) else f'{mhi:.1f}'}_z{zlo:.2f}-{zhi:.2f}"
                        m_tot += tiles[label]
                c = cl(m_tot, nside, lmax)
                key = f"M>={m_cut:.1f}_z<{z_max:.2f}"
                row_key = f"{key}"
                r = [x / y if y else 0 for x, y in zip(band(c), band(c_ref))]
                row = {"yy_ratio_bands": r, "mean_y_ratio": float(m_tot.mean() / ref.mean()) if ref.mean() else 0}
                if kap is not None:
                    k = cl(m_tot, nside, lmax, kap)
                    row["ykappa_ratio_bands"] = [x / y if y else 0 for x, y in zip(band(k), band(k_ref))]
                rows[row_key] = row

                # Count halos for this cut to estimate speedup
                n_cut = sum(1 for mlo, mhi in mass_bins if mlo >= m_cut
                            for zlo, zhi in z_bins if zhi <= z_max
                            for _ in [1])
                print(f"[combined] {name} {key}: C_yy/ref {np.round(r, 4).tolist()}, "
                      f"<y> ratio {row['mean_y_ratio']:.4f}", flush=True)

        res[name] = rows
    res["bands"] = BANDS
    res["z_edges"] = Z_EDGES
    res["mass_edges_for_tiles"] = [(13.0, 13.5), (13.5, 14.0), (14.0, "inf")]
    return res


def reuse_stage(halos, M200c, cosmo_ccl, cdict, a, out):
    """Measure how much of the two-draw pipeline can share work: loading, conversion,
    chain build, tabulation, painting."""
    nside = 1024
    log10M = np.log10(halos['M'])
    sel = log10M >= 13.0
    h = {k: v[sel] for k, v in halos.items()}
    m2 = M200c[sel]
    n = sel.sum()
    print(f"[reuse] {n:,} halos (M >= 1e13)", flush=True)

    res = {'n_halos': n}

    # Draw 1
    t0 = time.time()
    y1, t1 = paint_profiled(h['ra'], h['dec'], m2, h['z'],
                            build_params(THETAS["fiducial"]), cosmo_ccl, cdict, nside, a.njobs)
    res['draw1'] = t1
    print(f"[reuse] draw 1 (fiducial): chain={t1['chain_build']:.1f}s tab={t1['tabulate']:.1f}s "
          f"paint={t1['paint']:.1f}s total={t1['total']:.1f}s", flush=True)

    # Draw 2 — different parameters
    y2, t2 = paint_profiled(h['ra'], h['dec'], m2, h['z'],
                            build_params(THETAS["lowMc"]), cosmo_ccl, cdict, nside, a.njobs)
    res['draw2'] = t2
    print(f"[reuse] draw 2 (lowMc):    chain={t2['chain_build']:.1f}s tab={t2['tabulate']:.1f}s "
          f"paint={t2['paint']:.1f}s total={t2['total']:.1f}s", flush=True)

    shared = 0  # loading + FoF-to-M200c already shared in make_tsz
    per_draw = t1['total'] + t2['total']
    res['shared_fraction_of_total'] = "loading and FoF-to-M200c conversion (measured in profile stage)"
    res['per_draw_total'] = per_draw
    res['conclusion'] = ("chain_build and tabulate depend on bpar (pressure parameters) and cannot be shared. "
                         "The expensive part (paint) also depends on the tabulated profile. "
                         "Only catalogue loading and FoF-to-M200c are shared (already the case).")
    del y1, y2
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--halos", required=True)
    ap.add_argument("--sim-dir", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--kappa", default=None)
    ap.add_argument("--mass-outdir", default=None, help="Directory with mass-only threshold maps to reuse")
    ap.add_argument("--stage", nargs="+", default=["profile", "redshift", "reuse"])
    ap.add_argument("--thetas", nargs="+", default=["fiducial", "lowMc", "highMc"])
    ap.add_argument("--slice-nside", type=int, default=1024)
    ap.add_argument("--njobs", type=int, default=128)
    a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)

    print(f"[init] loading halos from {a.halos}, z_max=1.5, log10_m_min=12.0", flush=True)
    halos, M200c, cosmo_ccl, cdict, t_load, t_conv = load_and_convert(a.halos, a.sim_dir)
    n_total = len(halos['M'])
    print(f"[init] {n_total:,} halos loaded in {t_load:.0f}s, FoF-to-M200c in {t_conv:.0f}s", flush=True)

    # Halo count summary
    log10M = np.log10(halos['M'])
    z = halos['z']
    print("[init] mass distribution:", flush=True)
    for lo in [12.0, 12.5, 13.0, 13.5, 14.0, 14.5, 15.0]:
        n = (log10M >= lo).sum()
        print(f"  log10 M >= {lo:.1f}: {n:>12,} ({100*n/n_total:.1f}%)", flush=True)
    print("[init] z distribution (M >= 13):", flush=True)
    sel_m = log10M >= 13.0
    for zlo, zhi in zip(Z_EDGES[:-1], Z_EDGES[1:]):
        n = (sel_m & (z >= zlo) & (z < zhi)).sum()
        print(f"  {zlo:.2f} <= z < {zhi:.2f}: {n:>10,}", flush=True)

    summ = {"load_time_s": round(t_load, 1), "fof_to_m200c_time_s": round(t_conv, 1),
            "n_halos_total": n_total, "theta": THETAS}
    S = {}

    if "profile" in a.stage:
        print("\n=== PROFILE ===", flush=True)
        summ["profile"] = profile_stage(halos, M200c, cosmo_ccl, cdict, a, out)

    if "redshift" in a.stage:
        print("\n=== REDSHIFT THRESHOLD ===", flush=True)
        summ["redshift"] = redshift_stage(halos, M200c, cosmo_ccl, cdict, a, out, S)

    if "reuse" in a.stage:
        print("\n=== TWO-DRAW REUSE ===", flush=True)
        summ["reuse"] = reuse_stage(halos, M200c, cosmo_ccl, cdict, a, out)

    if S:
        np.savez(out / "spectra_extended.npz", **S)
    (out / "summary_extended.json").write_text(json.dumps(summ, indent=1, default=str))
    print(f"\n[done] {out / 'summary_extended.json'}", flush=True)


if __name__ == "__main__":
    main()
