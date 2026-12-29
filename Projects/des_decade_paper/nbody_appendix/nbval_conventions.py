"""Numerical conventions of the N-body accuracy appendix, shared by every stage and by every cluster.

Everything that changes a number lives here (and nowhere else); everything that is only a location lives in the
site configuration (nbval_config.py, config/<site>.json).  Each measurement and comparison output records
CONVENTIONS and its sha256 (`conventions_sha()`); nbval_compare.py refuses to combine outputs with different hashes,
so spectra measured at NERSC and on Hypatia are only ever compared under identical conventions.
"""
import hashlib
import json

import numpy as np

CONVENTIONS_VERSION = 'nbval-v1'

# ---- measurement (production chain of Projects/des_decade_run/make_mocks.py, LSS_forward_model release eb03190)
NSIDE = 1024                  # lensing maps; density harmonically downgraded from the native NSIDE-4096 counts
LMAX = 2048                   # = 2 NSIDE: band limit of the downgrade and of every spectrum
ZCUT = 3.05                   # shells with z_near >= ZCUT carry no weight for the samples used (restrict partition)
PARTITION = 'restrict'        # maps.build_shell_windows_and_partitions(partition_method=...)
NU_LENSING = 'auto'           # nu_reconstruction.resolve_nu_lensing(sim, 'auto'): TF -> omega_m, CLASS -> cb_recnu
NU_GRID, NU_NSIDE, NU_DR = 256, 256, 4.0    # cb_recnu reconstruction grid (production defaults)
SAMPLES = ('DESY6', 'NGC')    # fiducial (mean) n(z), no shifts; file and checksum in the site config (nz_file)
GOWER_DENSITY = ('delta_1024.npy', 'particles_{step}_4096.parquet', 'run.{step:05d}.lightcone.npy')
# delta_1024.npy rows: low -> high z over all shells of recover_shell_info (production make_density_maps output)

# ---- comparison
ELL_MIN = 30
N_BANDS = 21
# log bandpowers between ELL_MIN and LMAX; l = LMAX itself is excluded: the production downgrade
# (maps.make_density_maps) multiplies by 1/pixwin[:2 NSIDE], which zeroes the l = 2 NSIDE mode, while the
# parquet / FS2 / FLAMINGO chains keep it, so a band containing l = 2048 would not be chain-independent.
EDGES = np.unique(np.round(np.geomspace(ELL_MIN, LMAX, N_BANDS + 1)).astype(int))
BACKENDS = (('hm2020', 'const'), ('ee2', 'const'), ('ee2', 'hm'), ('ee2', 'zero'),
            ('goku-W', 'const'), ('goku-W', 'hm'), ('goku-W', 'zero'))
REFERENCE_BACKEND = 'ee2:const'          # Fig. A1 reference (Fiducial, FLAMINGO, Flagship are all inside the EE2 box)
# PowerGrid (nbval_theory): z and k sampling of every P(k, z)
PGRID = dict(zmax=3.6, nz=73, kmin=1e-4, kmax=60., nk=700)
LIMBER_NSUB = 24                         # sub-steps per shell of the own-layout Limber integral
# EuclidEmulator2: calibrated range (Knabenhans+21) and parameter box (Table 2; wa only < 0.5 in the training set)
EE2_K = (8.73e-3, 9.41)
EE2_BOX = dict(Omega_b=(0.04, 0.06), Omega_m=(0.24, 0.40), m_nu=(0.0, 0.15), n_s=(0.92, 1.00), h=(0.61, 0.73),
               w0=(-1.3, -0.7), wa=(-0.7, 0.5), As=(1.7e-9, 2.5e-9))
GOKU_VARIANT = 'W'                       # GokuNEmu 0.3.0 Goku-W (wide box); domain read from the package itself
GOKU_NEFF = 3.046
EMU_ZMAX = 3.0
# mean particle number density [(h/Mpc)^3] of the run that produced counts / mass maps (Poisson shot-noise model)
NBAR = {'gower': (1350/1250.)**3, 'flagship': (16000/3600.)**3,
        'L1_m9_DMO': (1800/(1000*0.681))**3, 'L1_m9_ip_DMO': (1800/(1000*0.681))**3,
        'L2p8_m9_DMO': (5040/(2800*0.681))**3, 'L1_m8_DMO': (3600/(1000*0.681))**3,
        'L1_m10_DMO': (900/(1000*0.681))**3}       # FLAMINGO boxes are in comoving Mpc (no h)

CONVENTIONS = dict(version=CONVENTIONS_VERSION, nside=NSIDE, lmax=LMAX, zcut=ZCUT, partition=PARTITION,
                   nu_lensing=NU_LENSING, nu_grid=NU_GRID, nu_nside=NU_NSIDE, nu_dr=NU_DR, samples=list(SAMPLES),
                   gower_density=list(GOWER_DENSITY), edges=EDGES.tolist(), backends=[list(b) for b in BACKENDS],
                   pgrid=PGRID, limber_nsub=LIMBER_NSUB, ee2_k=list(EE2_K), ee2_box={k: list(v) for k, v in EE2_BOX.items()},
                   goku_variant=GOKU_VARIANT, goku_neff=GOKU_NEFF, emu_zmax=EMU_ZMAX)
# measurement-only subset: changing comparison settings does not invalidate measured spectra
MEASURE_KEYS = ('version', 'nside', 'lmax', 'zcut', 'partition', 'nu_lensing', 'nu_grid', 'nu_nside', 'nu_dr',
                'gower_density')


def _sha(d):
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def conventions_sha():
    return _sha(CONVENTIONS)


def measure_conventions():
    return {k: CONVENTIONS[k] for k in MEASURE_KEYS}


def measure_sha():
    return _sha(measure_conventions())
