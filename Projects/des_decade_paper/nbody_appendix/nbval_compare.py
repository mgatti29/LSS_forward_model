#!/usr/bin/env python3
"""N-body accuracy appendix, stage 2: theory for every measured simulation and bandpower comparison.

For each nbval_measure.py output (out/*.npz):
  measured  C_ab(l) of the production lensing source (omega_m: C_cb; cb_recnu / Flagship linear-response:
            f_cb^2 C_cb + 2 f_cb C_cb,nu + C_nu)
  theory    own-shell-layout Limber with the GLASS Born coefficients A of that run (nbval_theory.Limber.shell_terms),
            x pixwin(1024)^2, band-limited at l = 2048, + particle shot noise (x pixwin(1024)^2/pixwin(4096)^2 for the
            NGP-4096 chains), for every backend x k-extrapolation of nbval_theory; plus continuous Limber (n(z) kernel)
            with the HMcode-2020 and EE2 P(k) to quantify the shell-layout effect alone.
  fractions of the theory C_l from k above the emulator k_max and from z > 3 (EE2, Goku-W)
Theory is computed once per unique (cosmology, layout, n(z)) and reused (e.g. the 200 Fiducial runs).
Output: results/bandpowers.npz (per run x sample x bin: measured, theory variants) + results/index.json.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nbval_config as C       # noqa: E402
import nbval_nz                # noqa: E402
import nbval_theory as T       # noqa: E402
from nbval_conventions import (LMAX, EDGES, NBAR, BACKENDS, CONVENTIONS, conventions_sha, measure_sha,  # noqa: E402
                               measure_conventions)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def binned(cl):
    """Uniform-weight bandpower average over the last axis (l = 0..LMAX); bands [EDGES[i], EDGES[i+1])."""
    l = np.arange(cl.shape[-1])
    out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = (l >= lo) & (l < hi)
        out.append(cl[..., m].mean(-1))
    return np.stack(out, -1)


def ell_eff():
    l = np.arange(LMAX + 1)
    return np.array([l[(l >= lo) & (l < hi)].mean() for lo, hi in zip(EDGES[:-1], EDGES[1:])])


OUTDIR = None
LEGACY_NERSC = 'pre-portable NERSC run (2026-12-29, nbval_measure before nbval_conventions; same numerics)'


def load(p):
    d = np.load(p, allow_pickle=False)
    meta = json.loads(str(d['meta']))
    if meta.get('import_') == 'hypatia_production':  # nbval_import_hypatia.py: production C_l, own n(z), no z_cut
        assert meta.get('conventions_note'), p
    elif 'conventions_sha' not in meta:               # first NERSC outputs: identical settings, not yet stamped
        assert (meta['nside'], meta['lmax'], meta['zcut'], meta['partition']) == (1024, 2048, 3.05, 'restrict'), p
        meta['conventions_sha'] = measure_sha(); meta['conventions_note'] = LEGACY_NERSC
    if meta.get('import_') != 'hypatia_production' and meta['conventions_sha'] != measure_sha():
        raise SystemExit(f'{p}: measured with conventions {meta.get("conventions")} (sha {meta["conventions_sha"]}), '
                         f'this code has {measure_conventions()} (sha {measure_sha()})')
    samples = sorted({k.split('__')[0] for k in d.files if '__' in k})
    S = {s: {k.split('__')[1]: d[k] for k in d.files if k.startswith(s + '__')} for s in samples}
    return meta, S


def measured(meta, r):
    f = meta['nu']['f_cb']
    if 'cl_tot' in r:                                 # Hypatia production C_l of the lensing source as used
        return r['cl_tot'], (f*f if meta['nu_mode'] == 'cb_recnu' else 1.0)
    if 'cl_nu' in r:
        return f*f*r['cl_cb'] + f*(r['cl_cbnu'] + np.swapaxes(r['cl_cbnu'], 0, 1)) + r['cl_nu'], f*f
    return r['cl_cb'], 1.0


def sidecar(name):
    """out/<name>.cosmo.json written by nbval_cosmo_export.py at the measuring site (outputs without theory_cosmo)."""
    return OUTDIR/'out'/f'{name}.cosmo.json'


def cosmo_of(meta, name):
    if meta['kind'] == 'flagship':
        return T.flagship_cosmo()
    if meta['kind'] == 'flamingo':
        return T.flamingo_cosmo()
    if 'theory_cosmo' in meta:
        return meta['theory_cosmo']
    if (Path(meta['sim'])/'control.par').exists():
        return T.cosmo_from_sim(meta['sim'])
    if sidecar(name).exists():
        return json.loads(sidecar(name).read_text())['theory_cosmo']
    raise SystemExit(f'{name}: no theory_cosmo in meta, {meta["sim"]} not readable here and no {sidecar(name)}; '
                     'run nbval_cosmo_export.py at the measuring site')


def run_key(name, meta):
    if meta['kind'] == 'flamingo':
        return name.split('flam_')[1].rsplit('_lc', 1)[0]
    return meta['kind']


def chain_windows(kind):
    """(signal window, noise window) of the density chain beyond the common pixwin(1024)^2 band limit, per l <= LMAX.
    Gower / FLAMINGO-native: NGP counts at NSIDE 4096 / pixwin(4096) -> signal 1, Poisson noise 1/pixwin(4096)^2.
    Flagship 2: counts_<step>_4096 = alm2map(map2alm(NGP_8192, lmax 8192), 4096, pixwin=True) (Examples/FS.ipynb cell
    17; maps are non-integer, found by the 2026-12-30 audit), then / pixwin(4096) -> signal pixwin(8192)^2, noise 1.
    FLAMINGO overdensity2048 resampled chain: true noise window lies between 1 and 1/pixwin(2048)^2; the native one is
    used, an error of about 0.05-0.1 % at l = 1861 for m10 (noise share 1.7 %), <= 0.01 % for m9/m8 (2026-12-30 audit)."""
    import healpy as hp
    pw4096 = hp.sphtfunc.pixwin(4096)[:LMAX + 1]**2
    if kind == 'flagship':
        return hp.sphtfunc.pixwin(8192)[:LMAX + 1]**2, np.ones(LMAX + 1)
    return np.ones(LMAX + 1), 1./np.where(pw4096 > 0, pw4096, 1)


def theory_for(grid, cache_P, meta, A, z_near, z_far, nbar, noise_fac, nz=None):
    """Own-layout theory (and flags) for every backend; continuous Limber if nz given."""
    ells = np.arange(LMAX + 1)
    L = T.Limber(grid, np.maximum(ells, 1))
    edges = T.shell_chi_edges(grid, z_near, z_far)
    pw = T.pixwin_band(ells, 1024, LMAX)
    wsig, wnoise = chain_windows(meta['kind'])
    pw_sig = pw*wsig
    Nj = T.expected_particles(nbar, edges)
    out, frac = {}, {}
    nb = A.shape[0]
    for (b, ke) in BACKENDS:
        key = f'{b}:{ke}'
        if key not in cache_P:
            try:
                cache_P[key] = grid.power(b, ke)
            except T.DomainError as e:
                cache_P[key] = (None, dict(error=str(e)))
        P, m = cache_P[key]
        if P is None:
            out[key] = None; frac[key] = m['error']; continue
        I = L.shell_terms(P, edges)                                  # (l, shell)
        cl = np.einsum('aj,bj,lj->abl', A, A, I)*pw_sig[None, None, :]
        out[key] = cl
        if b != 'hm2020' and ke == 'const':
            frac[key] = {f'b{a}': dict(kmax=T_fraction(L, P, m['flags'], edges, A[a], 1).tolist(),
                                       z3=T_fraction(L, P, m['flags'], edges, A[a], 2).tolist()) for a in range(nb)}
    noise = np.einsum('aj,bj,j->ab', A, A, 4*np.pi/Nj)[:, :, None]*noise_fac*pw*wnoise
    cont = {}
    if nz is not None:
        for key in ('hm2020:const', 'ee2:const', 'goku-W:const'):
            if cache_P[key][0] is None:
                continue
            W = [L.kernel(*nz[a]) for a in range(nb)]
            cont[key] = np.array([[L.cl_continuous(cache_P[key][0], W[a], W[b]) for b in range(nb)]
                                  for a in range(nb)])*pw_sig[None, None, :]
    return out, noise, frac, cont


def shot_noise(grid, A, z_near, z_far, nbar, noise_fac, kind='gower'):
    """Poisson particle noise of the kappa maps: sum_j A_aj A_bj 4 pi / N_j x pixwin(1024)^2 x chain noise window."""
    ells = np.arange(LMAX + 1)
    pw = T.pixwin_band(ells, 1024, LMAX)
    Nj = T.expected_particles(nbar, T.shell_chi_edges(grid, z_near, z_far))
    return np.einsum('aj,bj,j->ab', A, A, 4*np.pi/Nj)[:, :, None]*noise_fac*pw*chain_windows(kind)[1]


def gower_nbar(sim, meta=None, name=None):
    """(nGrid/dBoxSize)^3: meta['nbar'], else the run's control.par, else the export sidecar, else the Gower Street
    large box 1350^3 / 1250^3."""
    import re
    if meta is not None and 'nbar' in meta:
        return float(meta['nbar'])
    if name is not None and not (Path(sim)/'control.par').exists() and sidecar(name).exists():
        return float(json.loads(sidecar(name).read_text())['nbar'])
    try:
        cp = (Path(sim)/'control.par').read_text()
        ng = float(re.search(r'^\s*nGrid\s*=\s*([0-9.eE+]+)', cp, re.M).group(1))
        L = float(re.search(r'^\s*dBoxSize\s*=\s*([0-9.eE+]+)', cp, re.M).group(1))
        return (ng/L)**3
    except Exception:
        return NBAR['gower']


def T_fraction(L, P, flags, edges, Aa, code):
    f = L.flag_fraction_shell(P, flags, edges, Aa, Aa, code)
    return binned(f[None])[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=None, help='site config (default $NBVAL_CONFIG or config/nersc.json)')
    ap.add_argument('--outdir', default=None, help='default: config workdir (reads <outdir>/out/*.npz)')
    ap.add_argument('--pattern', default='*.npz')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    cfg = C.load(a.config)
    C.setup_paths(cfg)
    global OUTDIR
    od = Path(a.outdir or C.need(cfg, 'workdir'))
    OUTDIR = od
    files = sorted(f for f in (od/'out').glob(a.pattern) if not f.name.endswith('.tmp.npz'))
    log(len(files), 'measurements')
    grids, Pcache, thcache = {}, {}, {}
    rows, arrays = [], {}
    for p in files:
        name = p.stem
        meta, S = load(p)
        c = cosmo_of(meta, name)
        ckey = json.dumps({k: (round(v, 10) if isinstance(v, float) else v) for k, v in c.items()}, sort_keys=True)
        if ckey not in grids:
            log('PowerGrid for', name)
            grids[ckey] = T.PowerGrid(c); Pcache[ckey] = {}
        g = grids[ckey]
        rk = run_key(name, meta)
        nbar = gower_nbar(meta['sim'], meta, name) if meta['kind'] == 'gower' else NBAR[rk if meta['kind'] == 'flamingo' else 'flagship']
        for s, r in S.items():
            cl_meas, noise_fac = measured(meta, r)
            A = r['A']
            lkey = hashlib.md5(np.round(A, 12).tobytes() + ckey.encode() + np.asarray(meta['z_near']).tobytes()
                               + (np.asarray(r['nz']).tobytes() if 'nz' in r else b'')
                               + s.encode() + meta['kind'].encode()).hexdigest()
            if lkey not in thcache:
                nz = None
                if 'nz' in r:                             # the run's own n(z) (Hypatia production imports)
                    nz = [(np.asarray(r['nz_z']), np.asarray(r['nz'])[a]) for a in range(A.shape[0])]
                elif s in ('DESY6', 'NGC'):
                    (z, n), = nbval_nz.load(cfg, [s])[0].values()
                    nz = [(np.asarray(z), np.asarray(n)[a]) for a in range(A.shape[0])]
                t0 = time.time()
                thcache[lkey] = theory_for(g, Pcache[ckey], meta, A, meta['z_near'], meta['z_far'], nbar, noise_fac, nz)
                log(f'theory {name} {s} ({time.time() - t0:.0f} s)')
            th, _, frac, cont = thcache[lkey]
            noise = shot_noise(g, A, meta['z_near'], meta['z_far'], nbar, noise_fac, meta['kind'])   # per run: n_bar differs
            nb = A.shape[0]
            iu = [(i, j) for i in range(nb) for j in range(i, nb)]
            pre = f'{name}|{s}'
            arrays[pre + '|meas'] = np.array([binned(cl_meas[i, j]) for i, j in iu])
            arrays[pre + '|noise'] = np.array([binned(noise[i, j]) for i, j in iu])
            for k, v in th.items():
                if v is not None:
                    arrays[pre + f'|th|{k}'] = np.array([binned(v[i, j]) for i, j in iu])
            for k, v in cont.items():
                arrays[pre + f'|cont|{k}'] = np.array([binned(v[i, j]) for i, j in iu])
            rows.append(dict(name=name, sample=s, kind=meta['kind'], run=rk, nu_mode=meta['nu_mode'],
                             f_cb=meta['nu']['f_cb'], pairs=iu, lkey=lkey, sim=meta['sim'],
                             layout=meta['density_source'].get('layout', 'pkdgrav'),
                             chain=meta['density_source'].get('chain', 'ngp4096'),
                             cosmo=c, frac=frac, errors={k: v for k, v in frac.items() if isinstance(v, str)},
                             site=meta.get('provenance', {}).get('site', 'nersc'),
                             lfm_commit=meta.get('lfm_release'), conventions_note=meta.get('conventions_note')))
    res = od/('results' + a.tag)
    res.mkdir(exist_ok=True)
    np.savez(res/'bandpowers.npz', ell=ell_eff(), edges=EDGES, **arrays)
    (res/'index.json').write_text(json.dumps(dict(rows=rows, backends=BACKENDS, edges=EDGES.tolist(), nbar=NBAR,
                                                  conventions=CONVENTIONS, conventions_sha=conventions_sha(),
                                                  provenance=C.provenance(cfg)), indent=1, default=str))
    log('saved', res)


if __name__ == '__main__':
    main()
