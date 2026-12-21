"""CosmoGridV1 -> LSS_forward_model adapter (read-only on the CosmoGrid tree; production code imported, not edited).

The production DES/DECADE driver (Projects/des_decade_run/make_mocks.py at tag des_decade_v0.4) reads Gower St /
Hypatia simulation directories.  CosmoGridV1 raw runs differ in format only; this module turns one CosmoGrid run into
exactly the inputs the production functions take:

* sims_parameters / cosmo_bundle: from CosmoGridV1_metainfo.h5 (simulations/all row of the run).  Conventions
  (checked in cg_checks.py): Om includes neutrinos (O_cdm + Ob + O_nu), s8 is the total-matter sigma8 (CAMB total
  agrees with s8 to < 3e-4; the package's As_to_sigma8_CAMB to < 2.5e-3), 3 degenerate neutrinos of 0.02 eV
  (sum 0.06 eV), wa = 0.  As is PKDGRAV's dNormalization (cosmology.par).
* shells_info: the 69 lightcone shells of compressed_shells.npz (shell_info: lower_z/upper_z), ordered far -> near as
  in z_values.txt, 'Step' = PKDGRAV step that produced the shell: shell i (low -> high z) = step 140 - i (verified
  against CosmoML.log step redshifts), cmd_* = chi(z) in comoving Mpc for the run cosmology (package dialect,
  halo_inputs.shell_comoving_distance_Mpc).  Shells stop at z = 3.5 (no shells above: the DES/DECADE n(z) end below).
* particle counts: compressed_shells.npz 'shells' (69, 12*2048^2) uint16 particle counts, HEALPix RING (checked),
  downgraded to NSIDE 1024 with the production operation of maps._baryonify_density_shell (map2alm lmax 2*1024,
  divide by the native pixel window, alm2map(pixwin=True), x (2048/1024)^2).
* halos: pkd_halos.tar.gz CosmoML.SSSSS.fofstats.0 (PKDGRAV 3 "develop" Sep 2020, 276-byte records: int32 rPot
  positions in 2^-31 box units (verified vs Halofile), 25 float32 fields in the legacy order + 1 extra float + 40 int32 profile counts;
  nMinMembers 150, linking length 0.2; fMass in rho_crit,0 L^3 units like Gower).  They are rewritten as the
  package's legacy 112-byte records (fof/run.SSSSS.fofstats.0 in a scratch directory), which
  halos.save_halocatalog reads natively (halo_inputs.read_fof_binary), so the lightcone assembly, units, replication
  and mass encoding are the production ones.
"""
import os
import subprocess
import tarfile
import time
from pathlib import Path

import healpy as hp
import h5py
import numpy as np

LFM = Path(os.environ.get('LFM_PRODUCTION', '/pscratch/sd/m/mgatti/lfm_sc_lpor_batched'))
CG_ROOT = Path('/global/cfs/cdirs/des/cosmogrid')
META = CG_ROOT/'CosmoGridV1_metainfo.h5'
N_STEPS = 140
CG_RECORD = 276


def run_dir(path_sim):
    """'CosmoGrid/raw/grid/cosmo_000001/run_0' (metainfo) -> NERSC path."""
    p = str(path_sim)
    return CG_ROOT/p.split('CosmoGrid/', 1)[1] if 'CosmoGrid/' in p else Path(p)


def metainfo_row(run):
    """simulations/all row of a run directory (Path or 'raw/grid/cosmo_000001/run_0')."""
    run = str(Path(run)).split('cosmogrid/', 1)[-1].strip('/')
    with h5py.File(META, 'r') as h:
        sims = h['simulations/all'][:]
    paths = np.array([s.decode().split('CosmoGrid/', 1)[1].strip('/') for s in sims['path_sim']])
    k = np.flatnonzero(paths == run)
    if len(k) != 1:
        raise KeyError(f'{run}: {len(k)} matches in {META}')
    return sims[k[0]]


def sims_parameters_from_row(row):
    h = float(row['H0'])/100.
    p = {
        'Omega_b': float(row['Ob']), 'Omega_nu': float(row['O_nu']), 'Omega_r': 2.47e-5/h**2,
        'Omega_m': float(row['Om']), 'Omega_cdm': float(row['O_cdm']), 'h': h,
        'w0': float(row['w0']), 'wa': float(row['wa']), 'As': float(row['As']), 'n_s': float(row['ns']),
        'sigma_8': float(row['s8']), 'm_nu': 3*float(row['m_nu']), 'dBoxSize Mpc/h': float(row['box_size_Mpc_over_h']),
        'max_z': 99.0, 'nSideHealpix': 2048, 'n_nu': 3,
    }
    meta = {'suite': 'CosmoGridV1', 'path_sim': row['path_sim'].decode(), 'path_par': row['path_par'].decode(),
            'id_sim': int(row['id_sim']), 'id_param': int(row['id_param']), 'seed_index': int(row['seed_index']),
            'pkd_seed': float(row['pkd_seed']), 'sobol_index': int(row['sobol_index']),
            'delta': row['delta'].decode(), 'benchmark_type': row['benchmark_type'].decode(),
            'n_particles': int(row['n_particles']), 'n_steps': int(row['n_steps']), 'n_shells': int(row['n_shells']),
            'cg_bary_Mc': float(row['bary_Mc']), 'cg_bary_nu': float(row['bary_nu']),
            'm_nu_per_species': float(row['m_nu'])}
    return p, meta


def load_shell_table(run):
    """shell_info of compressed_shells.npz (small member, read without the maps)."""
    with np.load(Path(run)/'compressed_shells.npz') as f:
        return f['shell_info']


def shells_info_from_table(si, sims_parameters, n_steps=N_STEPS):
    """Package shells_info dict (far -> near) for the CosmoGrid shells."""
    import sys
    sys.path.insert(0, str(LFM))
    from LSS_forward_model.halo_inputs import shell_comoving_distance_Mpc
    lo = np.asarray(si['lower_z'], float)
    hi = np.asarray(si['upper_z'], float)
    order = np.argsort(lo)
    lo, hi = lo[order], hi[order]
    assert np.allclose(lo[1:], hi[:-1], rtol=1e-6), 'CosmoGrid shells are not contiguous'
    n = len(lo)
    steps = n_steps - np.arange(n)                       # shell i (low -> high z) = PKDGRAV step 140 - i
    near = np.round(shell_comoving_distance_Mpc(lo, sims_parameters), 6)
    far = np.round(shell_comoving_distance_Mpc(hi, sims_parameters), 6)
    rev = slice(None, None, -1)
    info = {'Step': steps[rev].astype(float), 'z_far': hi[rev], 'z_near': lo[rev], 'delta_z': (hi - lo)[rev],
            'cmd_far': far[rev], 'cmd_near': near[rev], 'delta_cmd': (far - near)[rev]}
    info['z_edges'] = np.hstack([info['z_far'][0], info['z_near']])
    info['mean_z'] = 0.5*(info['z_edges'][1:] + info['z_edges'][:-1])
    info['cg_lower_com'] = np.asarray(si['lower_com'], float)[order][rev]      # CosmoGrid's own distance column
    info['cg_upper_com'] = np.asarray(si['upper_com'], float)[order][rev]
    return info, order


def read_counts(run, member='compressed_shells.npz'):
    """(69, npix) uint16 particle counts, low -> high redshift, and the read time."""
    t0 = time.time()
    with np.load(Path(run)/member) as f:
        shells = f['shells']
        si = f['shell_info']
    order = np.argsort(si['lower_z'])
    if not np.all(order == np.arange(len(order))):
        shells = shells[order]
    return shells, time.time() - t0


_DOWN = {}


def _downgrade_one(i):
    counts = _DOWN['shells'][i].astype(np.float64)
    nside_in = hp.npix2nside(counts.size)
    nside = _DOWN['nside']
    if counts.sum() == 0:
        return i, np.zeros(hp.nside2npix(nside), np.float64)
    p = hp.sphtfunc.pixwin(nside_in)
    alm = hp.map2alm(counts, lmax=nside*2)
    alm = hp.almxfl(alm, 1/p[: nside*2])
    return i, hp.alm2map(alm, nside=nside, pixwin=True)*(nside_in/nside)**2


def downgrade_counts(shells, nside=1024, nproc=32):
    """Production harmonic downgrade (maps._baryonify_density_shell, step 4) of every shell; float64 counts."""
    import sys
    sys.path.insert(0, str(LFM))
    from LSS_forward_model.maps import fork_pool
    _DOWN.clear()
    _DOWN.update(shells=shells, nside=nside)
    out = np.empty((len(shells), hp.nside2npix(nside)), np.float64)
    pool = fork_pool(nproc) if nproc > 1 else None
    try:
        it = map(_downgrade_one, range(len(shells))) if pool is None else pool.imap_unordered(_downgrade_one,
                                                                                               range(len(shells)))
        for i, m in it:
            out[i] = m
    finally:
        if pool is not None:
            pool.terminate()
    _DOWN.clear()
    return out


# ------------------------------------------------------------------------------------------------------------------
# FoF halos
# ------------------------------------------------------------------------------------------------------------------

def decode_cg_fof(path):
    """CosmoGrid PKDGRAV FoF file -> package legacy (112-byte) structured records (+ particle counts)."""
    import sys
    sys.path.insert(0, str(LFM))
    from LSS_forward_model.halo_inputs import FOF_DTYPE_LEGACY
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size % CG_RECORD:
        raise ValueError(f'{path}: size {raw.size} is not a multiple of {CG_RECORD}')
    raw = raw.reshape(-1, CG_RECORD)
    w = raw.view('<f4').reshape(-1, CG_RECORD//4)
    wi = raw.view('<i4').reshape(-1, CG_RECORD//4)
    rec = np.zeros(len(raw), FOF_DTYPE_LEGACY)
    rec['rPot'] = wi[:, 0:3].astype(np.float64)/2.0**31
    rec['minPot'] = w[:, 3]
    rec['rcen'] = w[:, 4:7]
    rec['rcom'] = w[:, 7:10]
    rec['cvom'] = w[:, 10:13]
    rec['angular'] = w[:, 13:16]
    rec['inertia'] = w[:, 16:22]
    rec['sigma'] = w[:, 22]
    rec['rMax'] = w[:, 23]
    rec['fMAss'] = w[:, 24]
    rec['fEnvironDensity0'] = w[:, 25]
    rec['fEnvironDensity1'] = w[:, 26]
    rec['rHalf'] = w[:, 27]
    return rec, wi[:, 29:].sum(1)


def extract_fof(run, steps, dest):
    """Extract CosmoML.SSSSS.fofstats.0 of STEPS from pkd_halos.tar.gz into DEST/raw (python tarfile, streamed)."""
    dest = Path(dest)
    (dest/'raw').mkdir(parents=True, exist_ok=True)
    want = {f'CosmoML.{int(s):05d}.fofstats.0' for s in steps}
    have = {p.name for p in (dest/'raw').iterdir()}
    todo = want - have
    t0 = time.time()
    if todo:
        names = '\n'.join(f'./pkd_halos/{n}' for n in sorted(todo)) + '\n'
        lst = dest/'raw'/'.members'
        lst.write_text(names)
        gz = ['--use-compress-program=pigz'] if subprocess.run(['which', 'pigz'], capture_output=True).returncode == 0 \
            else ['-z']
        subprocess.run(['tar', '-x', *gz, '-f', str(Path(run)/'pkd_halos.tar.gz'), '-C', str(dest/'raw'),
                        '--strip-components=2', '-T', str(lst)], check=True)
    return time.time() - t0


def write_package_fof(dest, steps):
    """DEST/fof/run.SSSSS.fofstats.0 (legacy 112-byte layout) from DEST/raw CosmoGrid files.  Returns stats."""
    dest = Path(dest)
    (dest/'fof').mkdir(parents=True, exist_ok=True)
    stats = {}
    for s in steps:
        src = dest/'raw'/f'CosmoML.{int(s):05d}.fofstats.0'
        rec, npart = decode_cg_fof(src)
        rec.tofile(dest/'fof'/f'run.{int(s):05d}.fofstats.0')
        stats[int(s)] = dict(n_halos=int(len(rec)), min_particles=int(npart.min()) if len(rec) else 0)
    return stats
