#!/usr/bin/env python3
"""Per-simulation driver of the DES Y6 (mdet, BFD) / DECADE (NGC, SGC) mocks with halo IA (+ NLA), SC v2, CMB lensing.

One call processes one simulation directory:

Four stages (--stage prep | baryons | tsz | mocks, or all), each restartable (STAGE_done.json):

1. prep: IA halo lightcone halo_catalog_ia.parquet (z < 2, M > 1e12 Msun, halo shapes).  On Hypatia the FoF files
   are first extracted from the run's FoF tarball (only the steps with z < 2) and deleted afterwards (--fof-tar,
   --cleanup).
2. baryons: lightcone shells z <= 2 (extracted from the run tarball, --lightcone-tar), baryonified density of both
   draws (delta_b_1024_{b}.npy; halos M_FoF > 1e13 Msun, z < 1 of the IA halo lightcone; shells without particle
   files are one seeded lognormal realisation per simulation, shared by the draws), then kappa_CMB (NSIDE 2048,
   ell <= 4096, noiseless, full sky, simulation frame -- apply the mock rotation when cutting a footprint):
   kappa_cmb_2048_{dmo,b0,b1}.npy (maps.make_kappa_cmb).
3. tsz: two independent full-sky Compton-y maps (tsz_y_2048_{b}.npy, float32) per baryon draw, with four
   independently sampled pressure parameters (sys_baryo_tsz_{b}.npy). Halos FoF > 1e13 Msun, z < 1.5,
   converted FoF -> M200c. Independent of delta_b and WL mocks.
4. mocks: for every baryon realisation b, lensing fields; for every rotation r:
     * nuisance draws, shared by the IA models (nuisance_b{b}_r{r}.npy): per sample n(z)/m (row of the paired
       realisations for mdet and BFD, Gaussian dz/m for DECADE), SC v2 bias per bin + slope, noise seeds;
     * IA draw per model (IA_params_{model}_b{b}_r{r}.npy), shared by the four samples.  Halo model: population
       (f_c, f_sat) and marks (A_c, eta_c, A_s, eta_s).  The halo IA is capped locally on the noise budget
       (config ia_cap, default alpha = 1); the earlier rejection rule (marks redrawn on the same populations if, for
       any sample and bin, more than max_fraction of the footprint pixels have var_IA > var_noise (the mock
       noise is zero there, ia_noise_factor == 0) is disabled by default (ia_priors.json max_fraction = 1); the
       fraction of capped pixels per bin is stored as ia_noise_fraction.  NLA: A_IA, eta_IA (IA_model 'NLA').
     * mocks mock_{model}_b{b}_r{r}_{sample}.npy (observed pixels only, float32): per bin e1, e2 (signal + noise),
       idx_ (int32 pixel index) and, for BFD, n_source; --save-extra adds g1_map/g2_map (noiseless) and/or
       e1n/e2n (an independent noise-only realisation) for validation subsets.
   The parameter files are written once and re-used on re-runs, like sys_baryo_{b}.npy for the baryons.
   DONE marker mocks_done.json with timings and the package git hash.

Halo-lightcone provenance: an existing halo catalogue (IA or baryonification) is reused only if it carries the
lss_forward_model.halo_lightcone.* metadata of the fixed save_halocatalog (main 4d63ea9); older ones are refused.
An existing delta_b_1024_{b}.npy baryonified from a pre-fix catalogue is used only with --legacy-delta-b, and its
status ('current'/'legacy') is recorded in every mock, in kappa_cmb_2048_meta.json and in mocks_done.json.

Seeds are stable hashes of (simulation id, purpose, b, r, sample), so a re-run reproduces every draw.

usage: make_mocks.py SIM [--out DIR | --out-root DIR] [--models halo nla] [--samples DESY6 BFD NGC SGC]
                         [--baryons 0 1] [--rots 0 1 2 3] [--stage all|prep|baryons|tsz|mocks] [--halo-catalog PATH]
                         [--fof-tar PATH] [--lightcone-tar PATH] [--no-kappa-cmb] [--cleanup]
                         [--sc-prescription production|historical] [--[no-]decade-fd-mask] [--sc-noise-norm ...]
                         [--sc-priors ...]

Source clustering (SC): the production prescription (default, config/sc_priors.json, 'lpor_v2', user decision
2026-12-18) removes the observed SC from the rotated-noise maps with the precomputed LPO-r products, injects the
simulated SC of this simulation's density field and normalises the noise variance analytically per realisation and
bin (sc_noise_norm 'lpor', no kurtosis matching); SC bias drawn from the per-bin box of the config; DECADE NGC/SGC on
the permanent C0.3 footprint (config/decade_fd_mask.json).  --sc-prescription historical reproduces des_decade_v0.3
(config/sc_priors_historical.json: U[0.8, 1.7], calibrated SC noise for mdet/DECADE, analytic for BFD count, uncut
footprint) bit for bit.  An output directory holds one prescription only (sc_prescription.json, written by the mocks
stage; directories with mocks written before this file existed are historical): use a separate --out / --out-root
for each.  The SC products (sc_removal_*.npz, decade_fd03_mask_*.npz) are read from $DES_DECADE_SC_PRODUCTS (default
the NERSC v2/production directory) and checked against their sha256.

Output directories: --out DIR (one SIM), or --out-root ROOT: ROOT/<parent>/<name> of every SIM (e.g.
ROOT/runsX/run00012; the regeneration of a campaign with another SC prescription, Hypatia campaign_lpor_v2.conf).
Inputs already in the simulation directory are used from there: delta_b_1024_{b}.npy and sys_baryo_{b}.npy (never
rebaryonified), and an IA halo lightcone halo_catalog_ia.parquet still present there (hard-linked by the prep stage
instead of rebuilt).
"""
import argparse
import copy
import gc
import hashlib
import json
import multiprocessing
import os
import resource
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import healpy as hp
import numpy as np

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]
sys.path.insert(0, str(PACKAGE))
from LSS_forward_model.bfd_utils import bfd_expected_counts, make_BFD_sample           # noqa: E402
from LSS_forward_model.cosmology import read_sims_params, recover_shell_info           # noqa: E402
from LSS_forward_model.halo_ia import make_halo_IA_numerators                          # noqa: E402
from LSS_forward_model.halos import load_halo_catalog, save_halocatalog                # noqa: E402
from LSS_forward_model.lensing import make_WL_sample                                   # noqa: E402
from LSS_forward_model.maps import (apply_nz_shifts_and_build_shells, build_shells,    # noqa: E402
                                    compute_lensing_fields, convert_to_pix_coord, draw_params_from_specs,
                                    NeutrinoLensingSource,
                                    rotate_and_rebin, fork_pool, baryonify_density_shells, load_or_save_updated_params,
                                    make_kappa_cmb, paint_tsz, baryonforge_cosmology)
from LSS_forward_model.halos import build_fof_to_m200c_interpolator                    # noqa: E402
import LSS_forward_model.maps as _maps_module                                          # noqa: E402
from LSS_forward_model.nu_reconstruction import (NU_LENSING_REQUESTS, resolve_nu_lensing,  # noqa: E402
                                                simulation_convention)
from LSS_forward_model.source_clustering import (fracdet_map, load_SC_calibration, load_sc_removal,  # noqa: E402
                                                sc_removal_attach)
import footprint_cut                                                                    # noqa: E402

NSIDE = 1024
Z_MAX_IA = 2.0
LOG10_MASS_IA = 12.0
CONFIG = HERE/'config'
SAMPLES_CFG = json.loads((CONFIG/'samples.json').read_text())
IA_CFG = json.loads((CONFIG/'ia_priors.json').read_text())
SC_CONFIGS = {'production': 'sc_priors.json', 'historical': 'sc_priors_historical.json'}
SC_CFG = json.loads((CONFIG/SC_CONFIGS['production']).read_text())        # set in main (--sc-prescription)
INPUTS_CFG = json.loads((CONFIG/'large_inputs.json').read_text())
STAGE = Path(os.environ.get('DES_DECADE_INPUTS', '/global/cfs/cdirs/m5099/des_decade_run_inputs'))
# baryonification (stage baryons): halos with z < 1 and FoF M > 10^13 Msun (physical Msun: the FoF masses are
# fof_mass_unit_Msun = rho_crit,0 L^3, no h; no_calib = FoF mass used as M).  The existing (legacy) Hypatia
# delta_b_1024_{b}.npy used mass_cut 13.2 (~10^13 Msun/h) with the pre-fix halo lightcone.
BARYONS = {'enabled': True, 'max_z_halo_catalog': 1, 'mass_cut': 13.0, 'do_tSZ': False,
           'base_params_path': str(PACKAGE/'Data'/'Baryonification_default_parameters.npy')}
BARYON_PRIORS = {'M_c': (12.5, 15.5, 'log10'), 'theta_ej': (3.0, 10.0, 'lin'), 'eta': (-2.0, -0.1, 'log10')}
TSZ = {'z_max': 1.5, 'log10_M_fof_min': 13.0, 'nside': 2048,
       'base_params_path': str(PACKAGE/'Data'/'tsz_independent_v1_base.npy')}
TSZ_PRIORS = {'M_c': (12.5, 14.8, 'log10'), 'theta_ej': (2.5, 8.0, 'lin'), 'mu_theta_ej': (0.3, 1.0, 'lin'), 'eta': (-1.5, -0.1, 'log10')}
MAX_REJECTIONS = 50
FOOTPRINT_NSIDE, FOOTPRINT_RINGS = 32, 2        # IA hosts populated in the rotated footprint + ~3.7 deg margin
NPROC = len(os.sched_getaffinity(0))           # cores of this task (set by --nproc)
BARYON_PROCS = 32                               # baryonification processes per simulation (~5 GB each)
FLOAT32 = {'outputs'}                           # --float32: arrays stored in single precision (precision study)
SAVE_EXTRA = set()                              # --save-extra: noiseless (g1_map, g2_map), noise (e1n, e2n)
PARTITION_METHOD = 'restrict'                   # --partition-method: glass.shells.partition (nnls: legacy <= v0.4)
NU_LENSING = 'auto'                             # --nu-lensing: lensing source (auto: TF omega_m, CLASS cb_recnu)
NU_RECON = dict(nu_grid=256, nu_nside=256, nu_dr=4.0)   # --nu-grid/--nu-nside/--nu-dr: cb_recnu reconstruction
LEGACY_CONFIG = dict(partition_method='nnls', nu_lensing='omega_m')   # des_decade_v0.4 and earlier productions


LOG_TAG = ['']                                  # simulation being processed (several per process with --workers)


def log(*args):
    print(time.strftime('%H:%M:%S'), f'[{LOG_TAG[0]}]' if LOG_TAG[0] else '', *args, flush=True)


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, parts)).encode()).digest()[:8], 'big') % (2**32 - 1)


def large_input(key):
    return STAGE/INPUTS_CFG['files'][key]['file']


HALO_LC_KEY = 'lss_forward_model.halo_lightcone.'


def halo_lightcone_provenance(path):
    """The lss_forward_model.halo_lightcone.* key-value metadata written by save_halocatalog since the
    halo-lightcone units fix (main 4d63ea9).  Empty for catalogues built before it: on Gower St / Hypatia
    shell tables (cmd_* in Mpc/h) those took halos from the wrong snapshots and stop at z ~ 0.6-1.2."""
    import pyarrow.parquet as pq
    meta = pq.ParquetFile(str(path)).metadata.metadata or {}        # file footer key-value metadata
    return {k.decode()[len(HALO_LC_KEY):]: v.decode() for k, v in meta.items() if k.decode().startswith(HALO_LC_KEY)}


def require_current_halo_catalog(path, what):
    prov = halo_lightcone_provenance(path)
    if 'distance_convention' not in prov:
        raise RuntimeError(f'{path} ({what}) was built before the halo-lightcone units fix (no '
                           f'{HALO_LC_KEY}* metadata): its halos may come from the wrong snapshots. Move it aside '
                           f'and rebuild it; it is not reused.')
    log(f'{what}: {path.name} built with the fixed lightcone code', prov)
    return prov


def delta_b_status(dens_path, halo_catalog):
    """'current' if a halo catalogue it may come from (halo_catalog.parquet next to delta_b, or the IA halo
    lightcone HALO_CATALOG used by the baryon stage) has the fixed-code provenance and is not newer than it;
    otherwise 'legacy' (baryonified from a pre-fix halo lightcone, e.g. the March 2026 runsW fields)."""
    for cat in (dens_path.parent/'halo_catalog.parquet', halo_catalog):
        if (cat.exists() and 'distance_convention' in halo_lightcone_provenance(cat)
                and cat.stat().st_mtime <= dens_path.stat().st_mtime):
            return 'current'
    return recorded_delta_b_status(dens_path)


def recorded_delta_b_status(dens_path):
    """'current' if the stage that used DENS_PATH next to it recorded it as such (kappa_cmb_2048_meta.json of the
    baryon stage, mocks_done.json of the mocks stage: delta_b_halo_lightcone) after it was written, else 'legacy'.
    The IA halo lightcone it was checked against is deleted after the mocks (--cleanup): a regeneration of the mocks
    in another output directory rebuilds it, newer than the density, and relies on this record."""
    b = dens_path.stem.rsplit('_', 1)[-1]
    for rec in (dens_path.parent/'kappa_cmb_2048_meta.json', dens_path.parent/'mocks_done.json'):
        try:
            status = json.loads(rec.read_text()).get('delta_b_halo_lightcone', {}).get(b)
            if status == 'current' and rec.stat().st_mtime >= dens_path.stat().st_mtime:
                return 'current'
        except (OSError, ValueError, AttributeError):
            continue
    return 'legacy'


def check_delta_b(dens_path, args, halo_catalog):
    status = delta_b_status(dens_path, halo_catalog)
    if status == 'legacy' and not args.legacy_delta_b:
        raise RuntimeError(f'{dens_path} was baryonified from a halo lightcone built before the units fix (wrong '
                           f'snapshots, z_max ~ 0.65 on Hypatia). Pass --legacy-delta-b to use it anyway (recorded '
                           f'in the outputs), or rebaryonify.')
    if status == 'legacy':
        log(f'WARNING: using legacy baryonified density {dens_path.name} (--legacy-delta-b)')
    return status


def load_or_draw(path, draw):
    """Parameters stored once per (model, b, r): re-runs use the same values."""
    if path.exists():
        return np.load(path, allow_pickle=True).item(), True
    return draw(), False


# ------------------------------------------------------------------------------------------------------------
# samples: catalogues, n(z)/m, source clustering
# ------------------------------------------------------------------------------------------------------------

class Sample:
    def __init__(self, name, fd_mask=None):
        self.name = name
        self.cfg = SAMPLES_CFG['samples'][name]
        self.is_bfd = name == 'BFD'
        self.cats = np.load(large_input(self.cfg['catalogue']['large_inputs']), allow_pickle=True).item()
        self.fd_mask = fd_mask           # optional permanent footprint cut (DECADE C0.3, footprint_cut.py; default None)
        if fd_mask is not None:
            self.cats, cut = footprint_cut.cut_catalogue(self.cats, fd_mask)
            log(f'{name}: footprint cut {fd_mask}: removed ' +
                ', '.join(f"{v['n_removed']:,}/{v['n_before']:,}" for v in cut['bins'].values()) + ' objects per bin')
        self.ntomo = len(self.cats)
        self._footprints = {}
        self.sc = load_SC_calibration(HERE/self.cfg['sc_calibration'])
        self.estimator = self.cfg.get('estimator', {'type': 'ml'})
        if self.is_bfd:
            real = {t: {'ra': c['ra'][c['selection_term'] == 0], 'dec': c['dec'][c['selection_term'] == 0]}
                    for t, c in self.cats.items()}
            self.bin_counts = np.array([len(real[t]['ra']) for t in range(self.ntomo)])
            self.fsky = fracdet_map(real, NSIDE).mean()
            if self.estimator['type'] == 'count':
                # global full-catalogue response (never recomputed from the cut catalogue) and full-catalogue
                # expected counts on the retained pixels
                meta = json.loads(large_input(self.estimator['meta']).read_text())
                self.Rbar = [np.array(meta['bins'][str(t)]['Rbar_code_sign']) for t in range(self.ntomo)]
                masks = np.load(large_input(self.estimator['mask']))
                assert int(masks['nside']) == NSIDE and int(masks['nmin']) == self.estimator['nmin']
                self.lam_maps = []
                for t in range(self.ntomo):
                    lam = np.zeros(hp.nside2npix(NSIDE))
                    lam[masks[f'pix_{t}']] = masks[f'lam_{t}']
                    self.lam_maps.append(lam)
            else:
                self.lam_maps = bfd_expected_counts(self.cats, NSIDE)
            del real
        else:
            self.bin_counts = np.array([len(self.cats[t]['e1']) for t in range(self.ntomo)])
            self.fsky = fracdet_map(self.cats, NSIDE).mean()
            self.lam_maps = None
        nzm = self.cfg['nz_m']
        if nzm['model'] == 'paired_realisations':
            self.nzm = dict(np.load(large_input(nzm['large_inputs'])))
        else:
            mean = np.load(HERE/nzm['nz'], allow_pickle=True).item()
            self.nzm = {'z_rebinned': np.asarray(mean['z_rebinned']), 'nz_rebinned': np.asarray(mean['nz_rebinned'])}
        log(f'{name}: {self.bin_counts.sum():,} objects in {self.ntomo} bins, fsky {self.fsky:.4f}')

    def setup_sc(self, sc_noise_norm):
        """Data-derived SC products of the 'lpor' prescription, loaded (sha256-checked) and attached to the catalogue
        ONCE per run (before the workers are forked: shared copy-on-write): per mock only the simulation-dependent
        modulation and the analytic normalisation are computed."""
        self.sc_removal, self.sc_removal_info = None, None
        if sc_noise_norm != 'lpor':
            return
        spec = SC_CFG.get('sc_removal', {}).get(self.name)
        if spec is None:
            raise ValueError(f"sc_noise_norm='lpor' is not validated for {self.name} (no sc_removal product)")
        if spec.get('footprint_cut') and self.fd_mask is None:
            raise ValueError(f'{self.name}: the sc_removal product {spec["file"]} is built on the DECADE C0.3 footprint: '
                             'run with the footprint cut (default; not --no-decade-fd-mask)')
        if self.fd_mask is not None and not spec.get('footprint_cut'):
            raise ValueError(f'{self.name}: the sc_removal product {spec["file"]} is built on the uncut footprint')
        t0 = time.time()
        path = footprint_cut.resolve_product(SC_CFG['products_dir'], spec['file'], spec['sha256'])
        prod = load_sc_removal(path)
        self.sc_removal = prod if self.is_bfd else sc_removal_attach(prod, self.cats, NSIDE)
        self.sc_removal_info = dict(file=spec['file'], sha256=spec['sha256'], version=prod['version'])
        log(f'{self.name}: SC removal product {path} ({prod["version"]}) attached in {time.time() - t0:.1f} s')

    def footprint(self, rot):
        """Boolean NSIDE-32 map (simulation frame) of the rotated footprint, dilated by FOOTPRINT_RINGS rings."""
        if rot not in self._footprints:
            mask = np.zeros(hp.nside2npix(NSIDE), bool)
            for t, c in self.cats.items():
                if self.is_bfd:
                    c = {'ra': c['ra'][c['selection_term'] == 0], 'dec': c['dec'][c['selection_term'] == 0]}
                mask[rotate_and_rebin(convert_to_pix_coord(c['ra'], c['dec'], nside=2*NSIDE), NSIDE, rot)] = True
            low = hp.ud_grade(mask.astype(float), FOOTPRINT_NSIDE) > 0
            for _ in range(FOOTPRINT_RINGS):
                neighbours = hp.get_all_neighbours(FOOTPRINT_NSIDE, np.flatnonzero(low)).ravel()
                low[neighbours[neighbours >= 0]] = True
            self._footprints[rot] = low
        return self._footprints[rot]

    def ia_noise_precheck(self, halo_IA, rot, ia_noise_nside=64):
        """Cheap estimate of the worst-bin fraction of pixels with var_IA > var_noise, before the map makers.

        var_noise = 0.5 sum w^2 e^2 / (sum w)^2 of the data shapes (no source-clustering modulation, no SC noise
        rescaling); var_IA = 0.5 <numerator_sq> on NSIDE-64 superpixels, as make_WL_sample.  BFD: 0 (its q noise
        is far above the IA white term; the exact check after the map maker still applies).
        """
        if self.is_bfd:
            return 0.0
        if getattr(self, '_noise_rot', None) != rot:
            self._noise = []
            npix = hp.nside2npix(NSIDE)
            for t in range(self.ntomo):
                c = self.cats[t]
                pix = rotate_and_rebin(convert_to_pix_coord(c['ra'], c['dec'], nside=2*NSIDE), NSIDE, rot)
                n_map = np.bincount(pix, weights=c['w'], minlength=npix)
                obs = np.flatnonzero(n_map)
                var = 0.5*np.bincount(pix, weights=c['w']**2*(c['e1']**2 + c['e2']**2), minlength=npix)[obs]/n_map[obs]**2
                self._noise.append((obs, var))
            self._noise_rot = rot
        worst = 0.0
        for t, (obs, var) in enumerate(self._noise):
            nsq = halo_IA['numerator_sq'][t]
            expected = hp.ud_grade(hp.ud_grade(nsq, ia_noise_nside), NSIDE)[obs]
            if expected.sum() > 0:
                expected *= nsq[obs].sum()/expected.sum()
            worst = max(worst, float(np.mean(0.5*expected > var)))
        return worst

    def draw_nuisance(self, rng):
        nzm, out = self.cfg['nz_m'], {}
        if nzm['model'] == 'paired_realisations':
            k = int(rng.integers(len(self.nzm['nzs'])))
            out.update(nz_row=k, dz=np.zeros(self.ntomo), dm=1. + self.nzm['ms'][:, k])
        else:
            out.update(dz=rng.normal(nzm['dz_mean'], nzm['dz_sigma']),
                       dm=1. + rng.normal(nzm['m_mean'], nzm['m_sigma']))
        lo, hi = bias_sc_box(self.name, self.ntomo).T
        out['bias_sc'] = rng.uniform(lo, hi, self.ntomo)
        lo, hi = SC_CFG['bias_sc_slope']['range']
        out['bias_sc_slope'] = rng.uniform(lo, hi, self.ntomo)
        out['noise_seed'] = int(rng.integers(2**32 - 1))
        out['population_seed'] = int(rng.integers(2**32 - 1))
        out['bin_seed'] = int(rng.integers(2**32 - 1))
        return out

    def nz(self, nuisance):
        """(z grid, n(z) per bin) of this realisation, before the dz shifts."""
        if 'nz_row' in nuisance:
            z = self.nzm['z_rebinned'] if 'z_rebinned' in self.nzm else np.arange(0, 3, 0.01)
            nz = np.array(self.nzm['nzs'][nuisance['nz_row']], dtype=float)
            if 'z_rebinned' not in self.nzm:      # mdet file: grid np.arange(0, 3, 0.01), last node zeroed
                nz[:, -1] = 0.
            return np.asarray(z), nz
        return self.nzm['z_rebinned'], self.nzm['nz_rebinned']


def bias_sc_box(name, ntomo):
    """(ntomo, 2) SC bias prior box: config bias_sc.range_per_bin (list per bin, or {sample: list}) or the common
    bias_sc.range of every bin (historical)."""
    b = SC_CFG['bias_sc']
    if 'range_per_bin' in b:
        r = b['range_per_bin'][name] if isinstance(b['range_per_bin'], dict) else b['range_per_bin']
        box = np.asarray(r, dtype=float)
    else:
        box = np.tile(np.asarray(b['range'], dtype=float), (ntomo, 1))
    if box.shape != (ntomo, 2) or np.any(box[:, 0] >= box[:, 1]):
        raise ValueError(f'invalid SC bias box for {name}: {box.tolist()}')
    return box


def class_mode_run(sim):
    """True if the PKDGRAV run read a CLASS/CONCEPT HDF5 file (bClass = 1: cdm+b particles, linear neutrinos), False
    for transfer-function runs (achTfFile: total-matter particles, dOmega0 = Omega_m)."""
    return simulation_convention(sim)[0] == 'CLASS'


def delta_b_shells_path(sim, out):
    """Side-car of the baryonified density: which lightcone steps were particle-based and which lognormal."""
    name = f'delta_b_{NSIDE}_shells.json'
    return out/name if (out/name).exists() else sim/name if (sim/name).exists() else out/name


def particle_shells(sim, out, shells, steps):
    """Shell indices that get the exact (phase-matched) reconstructed nu field; the others (synthetic, lognormal)
    get the linear response.  The exact field is right only where delta_b was built from the simulation particles:
      1. delta_b_{NSIDE}_shells.json (written by the baryons stage since 2026-12-23) records it: used as is; a
         disagreement with the particle files present now is logged as a WARNING (files deleted or extracted later);
      2. otherwise (delta_b of earlier releases, legacy catalogue delta_b): the shells whose particle file
         (particles_{s}_4096.parquet or run.NNNNN.lightcone.npy) exists now in the simulation directory or
         out/_lightcone, i.e. the files that delta_b was built from if they have not changed since (WARNING);
      3. no particle files at all (Hypatia mocks stage after --cleanup): the native z <= 2 shells that the baryons
         stage extracts (kappa_steps); delta_b z > 2 was lognormal there (only those steps are extracted).
    Returns (indices, how, warning or None).  Empty (all-zero) shells are excluded later, per map."""
    have = [i for i, s in enumerate(steps)
            if any((d/f'particles_{int(s)}_4096.parquet').exists() or (d/f'run.{int(s):05d}.lightcone.npy').exists()
                   for d in (sim, out/'_lightcone'))]
    side = delta_b_shells_path(sim, out)
    if side.exists():
        rec = json.loads(side.read_text())
        logn = {int(s) for s in rec['lognormal_steps']}
        idx = [i for i, s in enumerate(steps) if int(s) not in logn]
        warn = None
        if have and set(have) != set(idx):
            extra = sorted(int(steps[i]) for i in set(have) - set(idx))
            gone = sorted(int(steps[i]) for i in set(idx) - set(have))
            warn = (f'delta_b shells ({side.name}) differ from the particle files present now: lognormal in delta_b '
                    f'but particle file present {extra}; particle-based in delta_b but no file now {gone}; '
                    f'using {side.name}')
        return idx, f'{side.name}', warn
    if have:
        return have, 'particle files present now', ('delta_b origin per shell not recorded (no ' + side.name + '): '
                                                    'exact nu assumed on the shells with particle files now; valid '
                                                    'only if the lightcone files are unchanged since baryonification')
    native = set(kappa_steps(shells, steps))
    return [i for i, s in enumerate(steps) if int(s) in native], 'kappa_steps (z <= 2): no particle files found', None


def make_nu_source(sim, out, cosmo_bundle, shells, steps, timings, mode, resolution):
    """NeutrinoLensingSource of the resolved mode (once per simulation, reused by every baryon draw, sample and
    rotation and by kappa_CMB); timing and RSS of its construction recorded, the resolution in its meta."""
    kw = {}
    if mode == 'cb_recnu':
        nu_shells, how, warn = particle_shells(sim, out, shells, steps)
        if warn:
            log('WARNING: cb_recnu: ' + warn)
        synthetic = [i for i in range(len(shells)) if i not in set(nu_shells)]
        kw = dict(sim=sim, shell_steps=[int(s) for s in steps], nu_shells=nu_shells, nu_synthetic=synthetic,
                  **NU_RECON)
        log(f'cb_recnu: linear nu reconstructed on {len(nu_shells)} shells ({how}), {NU_RECON}; linear response '
            f'on the synthetic shells with z_eff <= 4')
    rss0 = _rss_gb()
    t0 = time.time()
    source = NeutrinoLensingSource(cosmo_bundle['pars_camb'], shells, mode=mode, nside=NSIDE, **kw)
    source.meta['resolution'] = resolution
    if mode == 'cb_recnu':
        source.meta['nu_shell_basis'] = dict(how=how, warning=warn)
    timings['nu_source_init'] = time.time() - t0
    timings['nu_source_rss_gb'] = dict(before=rss0, after=_rss_gb(), maxrss_self=maxrss_gb()['self'])
    if source.recon is not None:
        timings['nu_reconstruction'] = source.recon.timing
        log(f'cb_recnu: reconstruction {json.dumps({k: round(v, 2) for k, v in source.recon.timing.items()})} s, '
            f'f_cb {source.f_cb:.6f}, RSS {rss0:.1f} -> {_rss_gb():.1f} GB')
    return source


def _rss_gb():
    """Current resident set size of this process, GB."""
    with open('/proc/self/statm') as f:
        return int(f.read().split()[1])*os.sysconf('SC_PAGE_SIZE')/2**30


def shells_for(sample, nuisance, shells_info):
    z, nz = sample.nz(nuisance)
    nz_shifted, shells, steps, zeff, ngal = apply_nz_shifts_and_build_shells(
        z_rebinned=z, nz_all=nz, dz_values=nuisance['dz'], shells_info=shells_info,
        partition_method=PARTITION_METHOD)
    return z, np.asarray(nz_shifted), np.asarray(zeff), np.asarray(ngal)


# ------------------------------------------------------------------------------------------------------------
# IA draws
# ------------------------------------------------------------------------------------------------------------

def draw_uniform(rng, parameters):
    return {k: float(rng.uniform(*v['range'])) for k, v in parameters.items()}


def halo_marks(rng, f_c):
    """Mark parameters; the prior is on a_c = f_c A_c (GI amplitude), A_c = a_c / f_c (2026-11-20)."""
    p = IA_CFG['halo']['parameters']
    m = draw_uniform(rng, {k: p[k] for k in ('a_c', 'eta_c', 'A_s', 'eta_s')})
    m['A_c'] = m['a_c'] / f_c
    return m


def halo_draw(rng):
    pop = halo_population(rng)
    return dict(pop, **halo_marks(rng, pop['f_c']))


def halo_population(rng):
    p = IA_CFG['halo']['parameters']
    return draw_uniform(rng, {k: p[k] for k in ('f_c', 'f_sat')})


def ia_block(ia):
    fixed = IA_CFG['halo']['fixed']
    return {'ia': dict(A_c=ia['A_c'], eta_c=ia['eta_c'], A_s=ia['A_s'], eta_s=ia['eta_s'],
                       b_c=fixed['b_c'], b_s=fixed['b_s'])}


# ------------------------------------------------------------------------------------------------------------
# mock makers
# ------------------------------------------------------------------------------------------------------------

def base_parameters(sims_parameters, sample, nuisance, rot):
    p = copy.deepcopy(sims_parameters)
    p.update(rot=rot, delta_rot=0, dz=np.asarray(nuisance['dz']), dm=np.asarray(nuisance['dm']),
             bias_sc=np.asarray(nuisance['bias_sc']), bias_sc_slope=np.asarray(nuisance['bias_sc_slope']),
             A_IA=0., eta_IA=0., A_IA2=0., bias_TA=np.zeros(sample.ntomo))
    if 'nz_row' in nuisance:
        p['idx_rel_nz'] = nuisance['nz_row']
    return p


def make_mock(sample, model, ia, halo_IA, sims_parameters, nuisance, zeff, ngal, cosmo_bundle, fields, rot,
              sc_noise_norm=None):
    """Full-sky mock maps of one sample + the fraction of pixels with var_IA > var_noise per bin."""
    p = base_parameters(sims_parameters, sample, nuisance, rot)
    if model == 'nla':
        p.update(A_IA=ia['A_IA'], eta_IA=ia['eta_IA'])
    kwargs = dict(noise_model='poisson', IA_model='halo' if model == 'halo' else 'NLA',
                  halo_IA=halo_IA if model == 'halo' else None)
    if sample.is_bfd and sc_noise_norm == 'calibrated':  # the BFD count path has no calibrated option (= default)
        sc_noise_norm = None
    if sc_noise_norm is not None:                        # optional SC noise normalisation (default: unchanged)
        kwargs['sc_noise_norm'] = sc_noise_norm
        p['sc_noise_norm'] = sc_noise_norm
    if sc_noise_norm == 'lpor':                          # precomputed observed-SC removal product (Sample.setup_sc)
        if sample.sc_removal is None:
            raise ValueError(f'{sample.name}: sc_removal product not loaded (Sample.setup_sc)')
        kwargs['sc_removal'] = sample.sc_removal
        p['sc_removal'] = dict(sample.sc_removal_info)
    if 'prescription' in SC_CFG and SC_CFG['prescription'] != 'historical':   # provenance (historical: unchanged)
        p['sc_prescription'] = SC_CFG['prescription']
        p['bias_sc_prior'] = bias_sc_box(sample.name, sample.ntomo).tolist()
    if sample.fd_mask is not None:                       # footprint cut (historical uncut footprint: no key)
        p['decade_fd_mask'] = str(sample.fd_mask)
        p['decade_fd_mask_sha256'] = footprint_cut.load_mask(sample.fd_mask)[1]['sha256']
    if model == 'halo':                                  # local IA cap, per-pixel self term (config ia_cap)
        cap = IA_CFG['halo']['ia_cap']
        kwargs.update(ia_cap_alpha=cap['alpha'])
        kwargs.update({'ia_self_nside' if sample.is_bfd else 'ia_noise_nside': cap['ia_self_nside']})
    if sample.is_bfd:
        if sample.estimator['type'] == 'count':
            kwargs.update(estimator='count', Rbar=sample.Rbar, nmin=sample.estimator['nmin'])
        maps, _ = make_BFD_sample(ngal, zeff, cosmo_bundle, p, NSIDE, fields, sample.cats, SC_corrections=sample.sc,
                                  include_SC=True, do_noise=True, compact_savings=False, minimal_output=False,
                                  rng=np.random.default_rng(nuisance['noise_seed']), lam_maps=sample.lam_maps,
                                  **kwargs)
        mask_key = 'mask'
    else:
        np.random.seed(nuisance['noise_seed'])         # make_WL_sample rotates the shapes with np.random
        maps, _ = make_WL_sample(ngal, zeff, cosmo_bundle, p, NSIDE, fields, sample.cats, SC_corrections=sample.sc,
                                 include_SC=True, compact_savings=False, **kwargs)
        mask_key = None
    out, frac = {}, []
    if sc_noise_norm == 'lpor':                          # analytic per-realisation variance factor c_t per bin
        p['sc_norm_c'] = [float(1.0/maps[t]['sc_cv']) if sample.is_bfd else float(maps[t]['sc_noise_norm']['c'])
                          for t in range(sample.ntomo)]
    for t in range(sample.ntomo):
        m = maps[t]
        observed = (m[mask_key] > 0) if mask_key else (m['var_'] > 0)
        idx = np.flatnonzero(observed)
        if model == 'halo':
            frac.append(float(np.mean(m['ia_noise_factor'][idx] == 0)))
        keys = ('e1', 'e2') + ('g1_map', 'g2_map')*('noiseless' in SAVE_EXTRA) + ('e1n', 'e2n')*('noise' in SAVE_EXTRA)
        dt = np.float32 if 'outputs' in FLOAT32 else np.float64
        out[t] = {k: m[k][idx].astype(dt) for k in keys}
        out[t]['idx_'] = idx.astype(np.int32)
        if sample.is_bfd:
            out[t]['n_source'] = m['n_source'][idx].astype(dt)
    del maps
    out['sims_parameters'] = p
    return out, frac


_FORKED = {}


def _forked_call(job):
    key, k = job
    return _FORKED[key](k)


class ForkedMap:
    """[fn(k) for k in range(n)] computed in PROCS forked, OpenMP-single-threaded workers (maps.fork_pool), started at
    construction (the workers see the parent's memory at that moment); .get() returns the results in order.  The
    mock makers seed their own generators (make_mock), so the results do not depend on PROCS.  PROCS <= 1: serial,
    computed in .get()."""

    def __init__(self, fn, n, procs):
        self.fn, self.n, self.pool = fn, n, None
        if procs > 1 and n > 1:
            key = id(self)
            _FORKED[key] = fn
            self.pool = fork_pool(min(procs, n))
            del _FORKED[key]
            self.res = self.pool.map_async(_forked_call, [(key, k) for k in range(n)], chunksize=1)

    def get(self):
        if self.pool is None:
            return [self.fn(k) for k in range(self.n)]
        try:
            return self.res.get()
        finally:
            self.pool.close()
            self.pool.join()


def bfd_first(samples, names):
    """Longest mocks (BFD) first, so they do not finish last in a pool."""
    return sorted(names, key=lambda s: not samples[s].is_bfd)


def nuisance_for(out, samples, names, sim_id, b, r):
    """Nuisance draws of (draw, rotation) for samples NAMES, stored in nuisance_b{b}_r{r}.npy."""
    nuis_path = out/f'nuisance_b{b}_r{r}.npy'

    def draw_nuisance():
        return {s: samples[s].draw_nuisance(np.random.default_rng(stable_seed(sim_id, 'nuisance', b, r, s)))
                for s in names}
    nuisance, existed = load_or_draw(nuis_path, draw_nuisance)
    for s in names:          # samples added after the first run
        if s not in nuisance:
            nuisance[s] = samples[s].draw_nuisance(np.random.default_rng(stable_seed(sim_id, 'nuisance', b, r, s)))
            existed = False
    if not existed:
        np.save(nuis_path, nuisance)
    return nuisance


def halo_target(sample, nuisance, geometry, ia, rot):
    """make_halo_IA_numerators target of one sample: its n(z) draw, footprint, IA parameters and seeds."""
    z, nz_shifted, _, ngal = geometry
    fixed = IA_CFG['halo']['fixed']
    pop = dict(f_c=ia['f_c'], f_sat=ia['f_sat'], sigma_logM=fixed['sigma_logM'], alpha=fixed['alpha'])
    # 6.9% of the DES Y6 n(z) realisations have small negative high-z tails (|neg| <= 0.5% of the bin's positive
    # mass, z > 1); halo counts cannot be negative, so the halo-IA population uses the clipped n(z) (the lensing
    # n(z) keeps the realisation as is)
    return dict(total_number_counts=sample.bin_counts.sum()/sample.fsky, nz_redshift=z,
                nz=np.sum(sample.bin_counts[:, None]*np.clip(nz_shifted, 0, None), axis=0),
                model_parameters={'population': pop, 'ia': {}},
                ia_parameters=ia_block(ia), ngal_glass=ngal, seed=nuisance['population_seed'],
                bin_counts=sample.bin_counts, bin_seed=nuisance['bin_seed'], footprint=sample.footprint(rot))


def halo_numerators(keys, targets, halo_catalog, sims_parameters, cosmo_bundle, shells_info):
    """{key: halo-IA numerator}, keys (draw, rotation, sample): the samples of a copy are made together (one
    catalogue read), the copies in parallel."""
    groups = {}
    for k, key in enumerate(keys):
        groups.setdefault(key[:2], []).append(k)
    out = {keys[k]: hia for k, hia in make_halo_IA_numerators(
        targets, str(halo_catalog), sims_parameters, LOG10_MASS_IA, shells_info, cosmo_bundle, NSIDE,
        virtual_halos=IA_CFG['halo']['fixed']['virtual_halos'], groups=list(groups.values()),
        nproc=max(1, min(len(groups), NPROC)))}
    if 'numerators' in FLOAT32:
        for hia in out.values():
            for k, v in hia.items():
                if isinstance(v, np.ndarray) and v.dtype.kind in 'fc':
                    hia[k] = v.astype(np.complex64 if v.dtype.kind == 'c' else np.float32)
    return out


# ------------------------------------------------------------------------------------------------------------
# per simulation
# ------------------------------------------------------------------------------------------------------------

def nla_params(out, sim_id, b, r):
    """NLA amplitudes of (b, r): drawn once from the (sim, b, r) seed and stored in IA_params_nla_b{b}_r{r}.npy."""
    rng = np.random.default_rng(stable_seed(sim_id, 'IA', 'nla', b, r))
    ia, existed = load_or_draw(out/f'IA_params_nla_b{b}_r{r}.npy', lambda: dict(
        draw_uniform(rng, IA_CFG['nla_comparison']['parameters']), IA_model='NLA',
        redshift_pivot=IA_CFG['nla_comparison']['fixed']['redshift_pivot']))
    if not existed:
        np.save(out/f'IA_params_nla_b{b}_r{r}.npy', ia)
    return ia


def check_prescription(out, signature):
    """One SC prescription per output directory: out/sc_prescription.json records it; a directory with mocks or
    nuisance draws but no such file was written before it existed, i.e. by the historical prescription."""
    f = out/'sc_prescription.json'
    if f.exists():
        old = json.loads(f.read_text())
        if old != json.loads(json.dumps(signature)):
            raise SystemExit(f'{out} holds mocks of another SC prescription ({old.get("prescription")}, '
                             f'sc_noise_norm {old.get("sc_noise_norm")}, decade_fd_mask {old.get("decade_fd_mask")}): '
                             'use a separate --out')
        return
    historical = dict(prescription='historical', sc_noise_norm=None, decade_fd_mask=False)
    if any(out.glob('mock_*.npy')) or any(out.glob('nuisance_b*_r*.npy')):
        if {k: signature[k] for k in historical} != historical:
            raise SystemExit(f'{out} holds historical mocks / nuisance draws (no sc_prescription.json): '
                             f'use a separate --out for the {signature["prescription"]} prescription')
        return                                           # historical directory: left as it is
    f.write_text(json.dumps(signature, indent=1) + '\n')


def out_dir(sim, args, out=None):
    """Output directory of simulation SIM: OUT (--out, one SIM), --out-root ROOT/<parent>/<name>, or SIM itself."""
    sim = Path(sim).resolve()
    if out is not None:
        return Path(out).resolve()
    if getattr(args, 'out_root', None) is not None:
        return (args.out_root/sim.parent.name/sim.name).resolve()
    return sim


_GIT = []


def git_hash():
    """Commit of the package (+dirty), taken once per driver: the code that runs, even if HEAD moves later."""
    if not _GIT:
        _GIT.append(_git_hash())
    return _GIT[0]


def check_allocation(workers, nproc):
    """Fail fast when a Slurm job would use a fraction of the cores it holds.

    The per-worker pool size (--nproc) and OpenMP/BLAS threads (OMP_NUM_THREADS) times the configured workers must
    cover at least 3/4 of the cores Slurm allocated on this node, and the process must be allowed to run on them.
    Environment inherited from a small submitting job once gave whole-node jobs 1 process and 1 thread per
    simulation (2026-12-03/04: CORES40 baryonification ~10x slower).  Outside Slurm, or with
    LFM_ALLOW_UNDERSUBSCRIBED=1 (benchmarks), nothing is checked.
    """
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('LFM_ALLOW_UNDERSUBSCRIBED') == '1':
        return
    alloc = int(os.environ.get('SLURM_CPUS_ON_NODE') or 0) or len(os.sched_getaffinity(0))
    usable = len(os.sched_getaffinity(0))
    threads = int(os.environ.get('OMP_NUM_THREADS') or 0)
    need = 0.75 * alloc
    problems = [f'{what} = {n} < 3/4 of the {alloc} allocated cores' for what, n in (
        (f'workers x processes ({workers} x {nproc})', workers * nproc),
        (f'workers x OMP_NUM_THREADS ({workers} x {threads})', workers * threads),
        ('cores this process may run on', usable)) if n < need]
    log(f'allocation check: {alloc} cores allocated, {usable} usable, {workers} workers x {nproc} processes x '
        f'{threads} threads: {"FAILED" if problems else "ok"}')
    if problems:
        raise SystemExit('under-subscribed job (inherited SLURM_CPUS_PER_TASK / OMP_NUM_THREADS?): '
                         + '; '.join(problems))


GIT_SOURCE_GLOBS = ('*.py', '*.c', '*.cpp', '*.h', '*.conf', '*.json', '*.sh')   # not tracked __pycache__/*.pyc


def _git_hash():
    try:                                   # '+dirty': uncommitted changes to tracked sources/configurations
        head = subprocess.check_output(['git', '-C', str(PACKAGE), 'rev-parse', 'HEAD'], text=True).strip()
        clean = subprocess.run(['git', '-C', str(PACKAGE), 'diff', '--quiet', 'HEAD', '--', *GIT_SOURCE_GLOBS]
                               ).returncode == 0
        return head + ('' if clean else '+dirty')
    except Exception:
        return 'unknown'


def extract_members(tar_path, names, dest):
    """Extract the members of TAR_PATH whose file name is in NAMES into DEST (flat), with GNU tar (+ pigz if
    available).  Files are extracted into DEST/_extracting and moved into DEST only once tar has finished, so an
    interrupted extraction never leaves truncated files behind.  Returns a handle; .wait() -> list of paths."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    todo = sorted(n for n in set(names) if not (dest/n).exists())
    have = [dest/n for n in sorted(set(names)) if (dest/n).exists()]

    class Handle:
        def __init__(self, proc, tmp):
            self.proc, self.tmp = proc, tmp

        def wait(self):
            if self.proc is None:
                return have
            rc = self.proc.wait()
            found = {f.name: f for f in self.tmp.rglob('*') if f.is_file() and f.name in todo}
            missing = [n for n in todo if n not in found]
            if missing:
                raise RuntimeError(f'{tar_path}: tar exit {rc}, {len(missing)} members not extracted, '
                                   f'e.g. {missing[:3]}')
            for n, f in found.items():
                os.replace(f, dest/n)
            subprocess.run(['rm', '-rf', str(self.tmp)], check=False)
            return have + [dest/n for n in todo]

    if not todo:
        return Handle(None, None)
    tmp = dest/'_extracting'
    subprocess.run(['rm', '-rf', str(tmp)], check=False)          # leftovers of an interrupted run
    tmp.mkdir()
    (tmp/'.members').write_text('\n'.join(todo) + '\n')
    # --no-anchored: a name matches the last components of the member path (./runNNN/..., ./fof/...)
    gz = ['--use-compress-program=pigz'] if shutil.which('pigz') else ['-z']
    cmd = ['tar', '-x', *gz, '-f', str(tar_path), '-C', str(tmp), '--no-anchored', '-T', str(tmp/'.members')]
    return Handle(subprocess.Popen(cmd, stderr=subprocess.DEVNULL), tmp)


def kappa_steps(shells, steps, z_born=2.0):
    """Lightcone steps read by maps.make_kappa_cmb (native shells with upper edge <= z_born)."""
    return [int(steps[i]) for i in range(len(shells)) if np.max(shells[i].za) <= z_born + 1e-6]


def prepare(sim, out, args, sims_parameters, shells_info, timings):
    """Prep stage: the IA halo lightcone (z < 2, M > 1e12 Msun), also used by the baryon stage.  The FoF files are
    extracted from the FoF tarball if needed and deleted after use (--cleanup).  Returns its path."""
    halo_catalog = args.halo_catalog or out/'halo_catalog_ia.parquet'
    if halo_catalog.exists():
        require_current_halo_catalog(halo_catalog, 'IA halo lightcone')
        return halo_catalog
    own = sim/'halo_catalog_ia.parquet'     # output elsewhere (--out-root): the simulation's own one, if still there
    if args.halo_catalog is None and out != sim and own.exists():
        try:
            if 'distance_convention' in halo_lightcone_provenance(own):
                os.link(own, halo_catalog)   # hard link: survives the deletion of the original after its mocks
                timings['halo_lightcone_linked'] = str(own)
                log(f'IA halo lightcone: hard link to {own}')
                return halo_catalog
        except Exception as e:               # deleted meanwhile, other filesystem: build it
            log(f'IA halo lightcone: no link to {own} ({e}); building it')
    t0 = time.time()
    fof_job = None
    ia_steps = np.asarray(shells_info['Step'])[np.asarray(shells_info['z_near']) < Z_MAX_IA]
    has_parquet = any((sim/f'run.{int(s):05d}.fofstats.parquet').exists() for s in ia_steps)
    names = [f'run.{int(s):05d}.fofstats.0' for s in ia_steps]
    if not has_parquet and not all((sim/'fof'/n).exists() for n in names):
        if args.fof_tar is None:
            raise FileNotFoundError('no FoF catalogues: pass --fof-tar or --tar-root')
        fof_sem = getattr(args, '_fof_sem', None)
        if fof_sem is not None:
            fof_sem.acquire()
        try:
            log('extracting FoF from', args.fof_tar)
            fof_job = extract_members(args.fof_tar, names, sim/'fof')
            extracted = fof_job.wait() if fof_job else []
        finally:
            if fof_sem is not None:
                fof_sem.release()
    else:
        extracted = fof_job.wait() if fof_job else []
    timings['extract_fof'] = time.time() - t0
    t1 = time.time()
    log('building the IA halo lightcone', halo_catalog)
    tmp_cat = halo_catalog.with_name(halo_catalog.stem + '.partial.parquet')
    Path(f'{tmp_cat}.partial').unlink(missing_ok=True)      # left by an interrupted run (save_halocatalog refuses it)
    save_halocatalog(shells_info, sims_parameters, max_redshift=Z_MAX_IA, halo_snapshots_path=str(sim),
                     catalog_path=str(tmp_cat), log10_mass_limit=LOG10_MASS_IA, include_ia_shapes=True,
                     nproc=min(32, NPROC))
    os.replace(tmp_cat, halo_catalog)
    timings['halo_lightcone'] = time.time() - t1
    log(f'IA halo lightcone in {time.time() - t1:.0f} s, {halo_catalog.stat().st_size/1e9:.1f} GB')
    if args.cleanup and fof_job:
        for f in extracted:
            f.unlink()
        if not any((sim/'fof').iterdir()):
            (sim/'fof').rmdir()
    return halo_catalog


def delta_b_paths(sim, out, baryons):
    return {b: out/f'delta_b_{NSIDE}_{b}.npy' if (out/f'delta_b_{NSIDE}_{b}.npy').exists()
            else sim/f'delta_b_{NSIDE}_{b}.npy' if (sim/f'delta_b_{NSIDE}_{b}.npy').exists()
            else out/f'delta_b_{NSIDE}_{b}.npy' for b in baryons}


def make_baryons(sim, out, args, sims_parameters, cosmo_bundle, shells_info, shells, steps, sim_id, halo_catalog,
                 timings, nu_source=None):
    """Baryon stage: the lightcone shells z <= 2 (extracted from the run tarball if needed, deleted after use with
    --cleanup), the baryonified density of every missing draw (one pass over the shells for all draws; halos
    M_FoF > 10^13 Msun, z < 1 from the IA halo lightcone), then kappa_CMB, which uses them."""
    dens_paths = delta_b_paths(sim, out, args.baryons)
    missing = [b for b in args.baryons if not dens_paths[b].exists()]
    for b in args.baryons:                # an existing pre-fix field is never taken as done (remove it to redo it)
        if b not in missing and halo_catalog.exists():
            check_delta_b(dens_paths[b], args, halo_catalog)
    need_kappa = not args.no_kappa_cmb and not (out/'kappa_cmb_2048_dmo.npy').exists()
    if not missing and not need_kappa:
        return
    t0 = time.time()
    names = [f'run.{s:05d}.lightcone.npy' for s in kappa_steps(shells, steps)]
    lc_dir, lc_job = sim, None
    # Gower St NERSC layout: particles_{step}_4096.parquet (read by the same readers as run.NNNNN.lightcone.npy)
    if not all((sim/n).exists() or (sim/f'particles_{s}_4096.parquet').exists()
               for n, s in zip(names, kappa_steps(shells, steps))):
        if args.lightcone_tar is None:
            raise FileNotFoundError('no lightcone shells: pass --lightcone-tar or --tar-root')
        lc_dir = out/'_lightcone'
        log(f'extracting {len(names)} lightcone shells from', args.lightcone_tar)
        lc_job = extract_members(args.lightcone_tar, names, lc_dir)
        lc_job.wait()
    timings['extract_lightcone'] = time.time() - t0

    if missing:
        require_current_halo_catalog(halo_catalog, 'IA halo lightcone')
        t0 = time.time()
        bpars = []
        for b in missing:
            np.random.seed(stable_seed(sim_id, 'baryons', b))       # draw_params_from_specs uses np.random
            values = draw_params_from_specs(BARYON_PRIORS)
            bpars.append(load_or_save_updated_params(str(out) + '/', BARYONS['base_params_path'], f'sys_baryo_{b}.npy',
                                                     values, overwrite=True)[0])   # the seeded draw, never an old file
            log(f'baryonifying draw {b}:', {k: float(v) for k, v in values.items()})
        halos = load_halo_catalog(str(halo_catalog), cosmo_bundle['colossus_params'], sims_parameters,
                                  BARYONS['mass_cut'], no_calib=True)
        halos = {k: v[halos['z'] < BARYONS['max_z_halo_catalog']] for k, v in halos.items()}
        for b, density in zip(missing, baryonify_density_shells(str(lc_dir) + '/', sims_parameters,
                                                                cosmo_bundle['cosmo_pyccl'], halos, bpars, NSIDE,
                                                                shells_info, shells, cosmo_bundle['pars_camb'],
                                                                nproc=min(NPROC, BARYON_PROCS),
                                                                # lognormal shells (z > 2, no particle files): one
                                                                # realisation per simulation, shared by the draws
                                                                seed=stable_seed(sim_id, 'lognormal shells'))):
            np.save(dens_paths[b], density)
        logn = [int(steps[i]) for i in _maps_module._BARYON_STATE.get('lognormal_shells', [])]
        (out/f'delta_b_{NSIDE}_shells.json').write_text(json.dumps(dict(
            lognormal_steps=logn, particle_steps=[int(s) for s in steps if int(s) not in set(logn)],
            lightcone_dir=str(lc_dir), draws=missing, git=git_hash()), indent=1) + '\n')
        del halos, density
        timings['baryonify'] = time.time() - t0
        log(f'baryonified draws {missing} in {time.time() - t0:.0f} s')

    if need_kappa:
        t0 = time.time()
        delta_b, delta_b_used = {}, {}
        for b in args.baryons:
            delta_b_used[b] = check_delta_b(dens_paths[b], args, halo_catalog)
            delta_b[b] = np.load(dens_paths[b], mmap_mode='r')
        kw = {} if nu_source is None else dict(nu_lensing=nu_source)     # None: total-matter (omega_m) call
        kappa, meta = make_kappa_cmb(str(lc_dir), shells, steps, cosmo_bundle, delta_b=delta_b or None,
                                     seed=stable_seed(sim_id, 'kappa_cmb'), nproc=min(16, NPROC), **kw)
        meta['delta_b_halo_lightcone'] = {str(b): s for b, s in delta_b_used.items()}
        meta['nu_lensing_resolution'] = args.nu_resolution
        meta['git'] = git_hash()
        meta['git_dirty'] = git_hash().endswith('+dirty')
        for k, m in kappa.items():
            np.save(out/f'kappa_cmb_2048_{"dmo" if k == "dmo" else f"b{k}"}.npy', m)
        meta = {k: (np.asarray(v).tolist() if isinstance(v, (list, np.ndarray)) else v) for k, v in meta.items()}
        (out/'kappa_cmb_2048_meta.json').write_text(json.dumps(meta, indent=1, default=float) + '\n')
        del kappa, delta_b
        timings['kappa_cmb'] = time.time() - t0
        log(f'kappa_CMB in {time.time() - t0:.0f} s', meta.get('transfer'))
    if args.cleanup and lc_job:
        subprocess.run(['rm', '-rf', str(lc_dir)], check=False)


def make_tsz(sim, out, args, sims_parameters, cosmo_bundle, sim_id, halo_catalog, timings):
    """tSZ stage: paint two independent Compton-y maps (one per baryon draw) using the IA halo catalogue."""
    nside = TSZ['nside']
    maps_done = all((out / f'tsz_y_{nside}_{b}.npy').exists() for b in args.baryons)
    if maps_done:
        return
    t0 = time.time()
    require_current_halo_catalog(halo_catalog, 'IA halo lightcone')
    halos = load_halo_catalog(str(halo_catalog), cosmo_bundle['colossus_params'], sims_parameters,
                              TSZ['log10_M_fof_min'], no_calib=True)
    halos = {k: v[halos['z'] < TSZ['z_max']] for k, v in halos.items()}
    from colossus.cosmology import cosmology as cc
    cc.addCosmology('tsz_sim', cosmo_bundle['colossus_params'])
    cc.setCosmology('tsz_sim')
    interp = build_fof_to_m200c_interpolator(sims_parameters, cc)
    M200c = interp(np.column_stack([np.log10(halos['M']), halos['z']]))
    cosmo_ccl, cdict = baryonforge_cosmology(cosmo_bundle['cosmo_pyccl'], sims_parameters)
    timings['fof_to_m200c'] = time.time() - t0
    for b in args.baryons:
        f = out / f'tsz_y_{nside}_{b}.npy'
        if f.exists():
            continue
        np.random.seed(stable_seed(sim_id, 'tsz', b))
        values = draw_params_from_specs(TSZ_PRIORS)
        bpar = load_or_save_updated_params(str(out) + '/', TSZ['base_params_path'], f'sys_baryo_tsz_{b}.npy',
                                           values, overwrite=True)[0]
        log(f'tSZ draw {b}:', {k: float(v) for k, v in values.items()})
        t1 = time.time()
        y_map, n_halos = paint_tsz(halos['ra'], halos['dec'], M200c, halos['z'],
                                   bpar, cosmo_ccl, cdict, nside, njobs=min(NPROC, 128))
        np.save(f, y_map.astype(np.float32))
        timings[f'paint_b{b}'] = time.time() - t1
        log(f'tSZ draw {b}: {n_halos} halos, <y> = {y_map.mean():.3e}, {time.time() - t1:.0f} s')
    del halos, M200c
    timings['total'] = time.time() - t0
    log(f'tSZ done in {time.time() - t0:.0f} s')


def stage_done(out, name, sim, sim_id, timings, config=None):
    (out/f'{name}_done.json').write_text(json.dumps(dict(sim=str(sim), sim_id=sim_id, timings=timings,
                                                          maxrss_gb=maxrss_gb(), git=git_hash(),
                                                          finished=time.strftime('%Y-%m-%d %H:%M:%S'),
                                                          **({} if config is None else dict(config=config))),
                                                     indent=1, default=str) + '\n')
    log(f'{name} done', json.dumps(timings, default=str))


def check_mocks_config(out, config):
    """Refuse to mix mocks of different partition / nu-lensing configurations in one output directory.  The
    configuration is kept in OUT/mocks_config.json; a directory with mocks but no such file holds legacy
    (des_decade_v0.4 and earlier: nnls + omega_m) mocks."""
    key = dict(partition_method=config['partition_method'], nu_lensing=config['nu_lensing'])
    path = out/'mocks_config.json'
    if path.exists():
        old = json.loads(path.read_text())
        have = dict(partition_method=old.get('partition_method'), nu_lensing=old.get('nu_lensing'))
    elif any(out.glob('mock_*.npy')):
        have = dict(LEGACY_CONFIG)
    else:
        path.write_text(json.dumps(config, indent=1, default=str) + '\n')
        return
    if have != key:
        raise SystemExit(f'{out} holds mocks made with {have}; this run uses {key}: use a new output directory '
                         '(--out/--out-root) or, to complete legacy mocks, --partition-method nnls --nu-lensing omega_m')
    if not path.exists():
        path.write_text(json.dumps(dict(config, note='directory started with legacy mocks'), indent=1, default=str)
                        + '\n')


def process_sim(sim, args, samples, out=None, sim_id=None):
    """Stages of one simulation, according to args.stage: prep (IA halo lightcone), baryons (baryonified density
    of both draws, kappa_CMB), mocks; 'all' runs the three in turn.  Finished stages (STAGE_done.json) are skipped."""
    sim = sim.resolve()
    out = out_dir(sim, args, out)
    out.mkdir(parents=True, exist_ok=True)
    sim_id = sim_id or f'{sim.parent.name}/{sim.name}'
    LOG_TAG[0] = sim_id
    stages = ['prep', 'baryons', 'tsz', 'mocks'] if args.stage == 'all' else [args.stage]
    stages = [s for s in stages if not (out/f'{s}_done.json').exists()]
    if not stages:
        log(f'{args.stage} already done')
        return
    log('simulation', sim, 'id', sim_id, 'output', out, 'stages', stages)
    if 'mocks' in stages:                  # one SC prescription per output directory (before any work)
        check_prescription(out, args.sc_signature)

    sims_parameters, cosmo_bundle = read_sims_params(str(sim) + '/')
    lcdm = abs(sims_parameters['w0'] + 1) < 1e-4 and abs(sims_parameters['wa']) < 1e-4
    args = copy.copy(args)
    if args.models == ['auto']:            # NLA mocks only for LCDM simulations (w0 = -1, wa = 0)
        args.models = ['halo', 'nla'] if lcdm else ['halo']
        # production layout: 2 draws x 4 rotations x 4 samples = 32 mocks per model, i.e. 64 for LCDM (halo + NLA)
        # and 32 for wCDM / w0waCDM (halo); checked before the IA halo lightcone is deleted
        if sorted(args.baryons) == [0, 1] and sorted(args.rots) == [0, 1, 2, 3] and len(args.samples) == 4:
            args.expected_mocks = 64 if lcdm else 32
        log('models', *args.models, f"(w0 {sims_parameters['w0']:.4f}, wa {sims_parameters['wa']:.4f})")
    shells_info = recover_shell_info(str(sim/'z_values.txt'), max_z=49)
    shells, _, _ = build_shells(shells_info)
    steps = np.asarray(shells_info['Step'])[::-1]
    nu_mode, nu_resolution = resolve_nu_lensing(sim, NU_LENSING)     # TF -> omega_m, CLASS -> cb_recnu (or fallback)
    log(f"nu lensing: {nu_mode} ({nu_resolution['convention']} run; {nu_resolution['reason']})")
    if nu_resolution['fallback']:
        log(f"WARNING: nu lensing falls back to Omega_cb-only 'cb' (no linear-nu term): {nu_resolution['reason']}")
    if nu_mode == 'cb_linnu':
        log("WARNING: nu lensing 'cb_linnu' is deprecated (diagnostic only; CAMB 3-degenerate nu)")
        if 'baryons' in stages and not args.no_kappa_cmb:
            raise RuntimeError("--nu-lensing cb_linnu is not implemented for kappa_CMB: add --no-kappa-cmb")
    run_config = dict(partition_method=PARTITION_METHOD, nu_lensing=nu_mode, nu_lensing_resolution=nu_resolution,
                      nu_reconstruction=dict(NU_RECON, species='ncdm') if nu_mode == 'cb_recnu' else None,
                      git=git_hash(), git_dirty=git_hash().endswith('+dirty'))
    nu_cache = {}

    def nu_source_for(timings):           # built once per simulation (omega_m: no cost)
        if 'source' not in nu_cache:
            nu_cache['source'] = make_nu_source(sim, out, cosmo_bundle, shells, steps, timings, nu_mode,
                                                nu_resolution)
        return nu_cache['source']
    sim_args = copy.copy(args)
    sim_args.nu_resolution = nu_resolution
    if args.tar_root is not None:          # per-simulation tarballs: TAR_ROOT/runNNN{.fof,}.tar.gz
        sim_args.fof_tar = args.fof_tar or args.tar_root/f'{sim.name}.fof.tar.gz'
        sim_args.lightcone_tar = args.lightcone_tar or args.tar_root/f'{sim.name}.tar.gz'

    halo_catalog = args.halo_catalog or out/'halo_catalog_ia.parquet'
    if 'prep' in stages:
        timings = {}
        halo_catalog = prepare(sim, out, sim_args, sims_parameters, shells_info, timings)
        stage_done(out, 'prep', sim, sim_id, timings)
    elif not halo_catalog.exists() and ('baryons' in stages or 'halo' in args.models):
        raise FileNotFoundError(f'{halo_catalog} missing: run --stage prep first')
    if 'baryons' in stages:
        timings = {}
        make_baryons(sim, out, sim_args, sims_parameters, cosmo_bundle, shells_info, shells, steps, sim_id,
                     halo_catalog, timings,
                     nu_source=None if nu_mode == 'omega_m' or args.no_kappa_cmb else nu_source_for(timings))
        stage_done(out, 'baryons', sim, sim_id, timings, run_config)
    if 'tsz' in stages:
        if not halo_catalog.exists():
            raise FileNotFoundError(f'{halo_catalog} missing: run --stage prep first')
        timings = {}
        make_tsz(sim, out, sim_args, sims_parameters, cosmo_bundle, sim_id, halo_catalog, timings)
        stage_done(out, 'tsz', sim, sim_id, timings, run_config)
    if 'mocks' not in stages:
        return
    if 'halo' in args.models:
        require_current_halo_catalog(halo_catalog, 'IA halo lightcone')
    timings, delta_b_used = {}, {}
    dens_paths = delta_b_paths(sim, out, args.baryons)
    missing = [b for b in args.baryons if not dens_paths[b].exists()]
    if missing:
        raise FileNotFoundError(f'{dens_paths[missing[0]]} missing: run --stage baryons first')
    t_mocks = time.time()
    scn = args.sc_signature['sc_noise_norm']             # SC noise normalisation of the prescription (None: historical)
    check_mocks_config(out, run_config)
    provenance = dict(sim_id=sim_id, git=git_hash(), float32=sorted(FLOAT32), save_extra=sorted(SAVE_EXTRA))
    nu_source = nu_source_for(timings)
    provenance.update(partition_method=PARTITION_METHOD, nu_lensing=nu_source.meta, git_dirty=run_config['git_dirty'],
                      simulation_convention=nu_resolution['convention'])

    halo_ia, halo_params, rejections = {}, {}, {}
    for b in args.baryons:
        todo = [(model, r, s) for model in args.models for r in args.rots for s in args.samples
                if not (out/f'mock_{model}_b{b}_r{r}_{s}.npy').exists()]
        if not todo:
            continue

        # halo-IA numerators of every pending (rotation, sample) of the draw, with the first IA draw of each copy:
        # the copies in parallel, one draw at a time (all draws at once: +40 GB per simulation)
        if 'halo' in args.models:
            t0 = time.time()
            keys, targets = [], []
            for r in args.rots:
                pending = [s for s in args.samples if not (out/f'mock_halo_b{b}_r{r}_{s}.npy').exists()]
                if not pending:
                    continue
                nuisance = nuisance_for(out, samples, args.samples, sim_id, b, r)
                rng = np.random.default_rng(stable_seed(sim_id, 'IA', 'halo', b, r))
                stored, existed = load_or_draw(out/f'IA_params_halo_b{b}_r{r}.npy', lambda: halo_draw(rng))
                halo_params[(b, r)] = stored, existed, rng
                for s in (pending if existed else args.samples):
                    keys.append((b, r, s))
                    targets.append(halo_target(samples[s], nuisance[s], shells_for(samples[s], nuisance[s], shells_info),
                                               stored, r))
            halo_ia = halo_numerators(keys, targets, halo_catalog, sims_parameters, cosmo_bundle, shells_info)
            timings[f'halo_numerators_b{b}'] = time.time() - t0
            log(f'baryon draw {b}: {len(keys)} halo-IA numerators in {time.time() - t0:.0f} s')

        dens_path = dens_paths[b]
        p_b = copy.deepcopy(sims_parameters)
        for path in (out/f'sys_baryo_{b}.npy', sim/f'sys_baryo_{b}.npy'):
            if path.exists():                     # [bpar, sys]: record the baryon draw in the mock parameters
                p_b.update(np.load(path, allow_pickle=True)[1])
                break
        t0 = time.time()
        delta_b_used[b] = check_delta_b(dens_path, args, halo_catalog)
        density = np.load(dens_path, mmap_mode='r')   # read-only, page cache (not private)
        need_ia_shear = 'nla' in args.models
        fields = compute_lensing_fields(density, shells, cosmo_bundle['pars_camb'], NSIDE,
                                        do_kappa=False, do_shear=True, do_IA=need_ia_shear,
                                        dtype=np.float32 if 'fields' in FLOAT32 else None, nu_lensing=nu_source)
        fields['density'] = density
        timings[f'lensing_fields_b{b}'] = time.time() - t0
        log(f'baryon draw {b}: lensing fields in {time.time() - t0:.0f} s')

        for r in args.rots:
            if not any(t[1] == r for t in todo):
                continue
            nuisance = nuisance_for(out, samples, args.samples, sim_id, b, r)
            geometry = {s: shells_for(samples[s], nuisance[s], shells_info) for s in args.samples}

            # --mock-procs > 1: the NLA mocks of (b, r) start now in forked workers and run during the halo model
            nla_job, nla_order = None, []
            if getattr(args, 'mock_procs', 1) > 1 and 'nla' in args.models:
                nla_order = bfd_first(samples, [s for s in args.samples
                                                if not (out/f'mock_nla_b{b}_r{r}_{s}.npy').exists()])
                if nla_order:
                    ia_nla = nla_params(out, sim_id, b, r)
                    nla_job = ForkedMap(lambda k: make_mock(samples[nla_order[k]], 'nla', ia_nla, None, p_b,
                                                            nuisance[nla_order[k]], *geometry[nla_order[k]][2:],
                                                            cosmo_bundle, fields, r, sc_noise_norm=scn)[0],
                                        len(nla_order), args.mock_procs)

            for model in args.models:
                pending = [s for s in args.samples if not (out/f'mock_{model}_b{b}_r{r}_{s}.npy').exists()]
                if not pending:
                    continue
                t0 = time.time()
                ia_path = out/f'IA_params_{model}_b{b}_r{r}.npy'
                if model == 'nla':
                    ia = nla_params(out, sim_id, b, r)
                    done_nla = dict(zip(nla_order, nla_job.get())) if nla_job else {}
                    for s in pending:
                        _, _, zeff, ngal = geometry[s]
                        mock = done_nla.get(s)
                        if mock is None:
                            mock, _ = make_mock(samples[s], model, ia, None, p_b, nuisance[s], zeff, ngal,
                                                cosmo_bundle, fields, r, sc_noise_norm=scn)
                        mock['IA_params'] = ia
                        mock['delta_b_halo_lightcone'] = delta_b_used[b]
                        mock['provenance'] = provenance
                        np.save(out/f'mock_{model}_b{b}_r{r}_{s}.npy', mock)
                        log(f'saved mock_{model}_b{b}_r{r}_{s}  A_IA {ia["A_IA"]:.3f} eta_IA {ia["eta_IA"]:.3f}')
                    timings[f'nla_b{b}_r{r}'] = time.time() - t0
                    continue

                # halo model: populations (f_c, f_sat) fixed, marks redrawn until the noise budget is respected
                stored, existed, rng = halo_params[(b, r)]
                max_fraction = IA_CFG['halo']['noise_budget_rejection']['max_fraction']
                attempts = stored.get('n_attempts', 1)
                targets = args.samples if not existed else pending
                while True:
                    ia = stored
                    # IA numerators of all samples (made above for the first draw; redrawn marks: made again,
                    # same populations), then a cheap noise-budget pre-check before the map makers
                    if any((b, r, s) not in halo_ia for s in targets):
                        halo_ia.update(halo_numerators(
                            [(b, r, s) for s in targets],
                            [halo_target(samples[s], nuisance[s], geometry[s], ia, r) for s in targets],
                            halo_catalog, sims_parameters, cosmo_bundle, shells_info))
                    halo, pre = {}, {}
                    for s in targets:
                        halo[s] = halo_ia.pop((b, r, s))
                        if not existed and max_fraction < 1:   # rejection disabled when superseded by the cap
                            pre[s] = samples[s].ia_noise_precheck(halo[s], r)
                            if pre[s] > max_fraction:
                                break
                    if not existed and pre and max(pre.values()) > max_fraction:
                        log(f'halo IA b{b} r{r} attempt {attempts} rejected by the pre-check: '
                            + ', '.join(f'{k} {v:.4f}' for k, v in pre.items())
                            + '  ' + json.dumps({k: round(v, 4) for k, v in ia.items() if isinstance(v, float)}))
                    else:
                        mocks, worst = {}, {}
                        done_halo = {}
                        if getattr(args, 'mock_procs', 1) > 1:     # all targets at once; same decisions as serial
                            order = bfd_first(samples, targets)
                            done_halo = dict(zip(order, ForkedMap(
                                lambda k: make_mock(samples[order[k]], model, ia, halo[order[k]], p_b,
                                                    nuisance[order[k]], *geometry[order[k]][2:], cosmo_bundle,
                                                    fields, r, sc_noise_norm=scn), len(order),
                                 args.mock_procs).get()))
                        for s in targets:
                            _, _, zeff, ngal = geometry[s]
                            if s in done_halo:
                                mocks[s], frac = done_halo.pop(s)
                            else:
                                mocks[s], frac = make_mock(samples[s], model, ia, halo[s], p_b, nuisance[s], zeff,
                                                           ngal, cosmo_bundle, fields, r, sc_noise_norm=scn)
                            mocks[s]['ia_noise_fraction'] = frac
                            worst[s] = max(frac)
                            halo[s] = None
                            if not existed and worst[s] > max_fraction:
                                break
                        log(f'halo IA b{b} r{r} attempt {attempts}: ' + ', '.join(f'{k} {v:.4f}' for k, v in worst.items())
                            + '  (pre-check ' + ', '.join(f'{k} {v:.4f}' for k, v in pre.items()) + ')  '
                            + json.dumps({k: round(v, 4) for k, v in ia.items() if isinstance(v, float)}))
                        if existed or max(worst.values()) <= max_fraction:
                            break
                    del halo
                    if attempts >= MAX_REJECTIONS:
                        raise RuntimeError(f'halo IA b{b} r{r}: noise budget violated after {attempts} draws')
                    attempts += 1
                    stored = dict(stored, **halo_marks(rng, stored['f_c']))
                    gc.collect()
                rejections[f'b{b}_r{r}'] = attempts - 1
                if not existed:
                    stored.update(n_attempts=attempts, max_fraction=max_fraction, fixed=IA_CFG['halo']['fixed'],
                                  worst_fraction=worst)
                    np.save(ia_path, stored)
                for s, mock in mocks.items():
                    mock['IA_params'] = stored
                    mock['delta_b_halo_lightcone'] = delta_b_used[b]
                    mock['provenance'] = provenance
                    np.save(out/f'mock_{model}_b{b}_r{r}_{s}.npy', mock)
                    log(f'saved mock_{model}_b{b}_r{r}_{s}')
                del mocks
                gc.collect()
                timings[f'halo_b{b}_r{r}'] = time.time() - t0
        del fields, density
        gc.collect()

    # 3. check every mock, then cleanup + DONE -----------------------------------------------------------------
    # The IA halo lightcone is deleted only once every expected mock exists, loads and carries its labels; a failed
    # check fails the simulation with the lightcone kept, so a resubmission redoes only the bad mocks (deleted here).
    bad = []
    for model in args.models:
        for b in args.baryons:
            for r in args.rots:
                for s in args.samples:
                    f = out/f'mock_{model}_b{b}_r{r}_{s}.npy'
                    try:
                        m = np.load(f, allow_pickle=True).item()
                        if not all(k in m for k in ('sims_parameters', 'provenance')):
                            raise KeyError('missing sims_parameters / provenance')
                    except Exception as e:
                        bad.append(f'{f.name} ({type(e).__name__}: {e})')
                        f.unlink(missing_ok=True)
    n_checked = len(args.models) * len(args.baryons) * len(args.rots) * len(args.samples)
    expected = getattr(args, 'expected_mocks', None)
    if expected is not None and n_checked != expected:
        bad.append(f'{n_checked} mocks for models {args.models}, expected {expected} for this cosmology')
    if bad:
        raise RuntimeError(f'{len(bad)} mocks failed the final check (removed, rerun to redo them): ' + '; '.join(bad[:4]))
    log(f'checked {n_checked} mocks' + (f' (expected {expected})' if expected is not None else ''))
    if args.cleanup and args.halo_catalog is None and halo_catalog.exists() and (out/'tsz_done.json').exists():
        halo_catalog.unlink()
    timings['total'] = time.time() - t_mocks
    done = dict(sim=str(sim), sim_id=sim_id, models=args.models, samples=args.samples, baryons=args.baryons,
                rots=args.rots, delta_b_halo_lightcone={str(k): v for k, v in delta_b_used.items()},
                rejections=rejections, float32=sorted(FLOAT32), save_extra=sorted(SAVE_EXTRA), timings=timings,
                maxrss_gb=maxrss_gb(), git=git_hash(),
                finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    fd_masks = {s: str(samples[s].fd_mask) for s in args.samples if samples[s].fd_mask is not None}
    if fd_masks:
        done['decade_fd_mask'] = fd_masks
    sig = args.sc_signature
    if sig['prescription'] != 'historical' or args.sc_noise_norm or args.sc_priors:
        done['sc_prescription'] = {k: v for k, v in sig.items() if k != 'sc_config'}
    done['config'] = run_config
    (out/'mocks_done.json').write_text(json.dumps(done, indent=1, default=str) + '\n')
    log('done', json.dumps(timings, default=str))


def maxrss_gb():
    """Peak RSS of this process and of its largest finished child (pools), GB."""
    return {'self': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
            'children': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/2**20}


def worker(queue, args, samples):
    # the parent stayed single-threaded (see main): this fresh child may start its own OpenMP/BLAS threads
    from threadpoolctl import threadpool_limits
    threadpool_limits(int(os.environ.get('OMP_NUM_THREADS', '1')))
    while True:
        sim = queue.get()
        if sim is None:
            return
        try:
            process_sim(sim, args, samples)
        except Exception:
            LOG_TAG[0] = str(sim)
            log('FAILED\n' + traceback.format_exc())
        gc.collect()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sims', type=Path, nargs='*', help='simulation directories')
    ap.add_argument('--manifest', type=Path, help='file with one simulation directory per line (added to SIMS)')
    ap.add_argument('--workers', type=int, default=1,
                    help='simulations processed concurrently (forked workers sharing the catalogues)')
    ap.add_argument('--stage', choices=['all', 'prep', 'baryons', 'tsz', 'mocks'], default='all',
                    help='prep: IA halo lightcone; baryons: baryonified density (both draws) + kappa_CMB; '
                         'mocks: shear mocks; all: the three in turn')
    ap.add_argument('--out', type=Path, help='output directory (default: the simulation directory; one SIM only)')
    ap.add_argument('--out-root', type=Path,
                    help='outputs in OUT_ROOT/<parent>/<name> of every SIM instead of the simulation directory '
                         '(e.g. a regeneration with another SC prescription; inputs of the simulation directory -- '
                         'delta_b, sys_baryo, an existing IA halo lightcone -- are used from there)')
    ap.add_argument('--sim-id', help='identifier for the seeds (default: <parent>/<name> of SIM; one SIM only)')
    ap.add_argument('--models', nargs='+', default=['halo'], choices=['halo', 'nla', 'auto'],
                    help="IA models; 'auto' (alone): halo and NLA for LCDM simulations, halo only otherwise")
    ap.add_argument('--samples', nargs='+', default=['DESY6', 'BFD', 'NGC', 'SGC'])
    ap.add_argument('--baryons', nargs='+', type=int, default=[0, 1])
    ap.add_argument('--rots', nargs='+', type=int, default=[0, 1, 2, 3])
    ap.add_argument('--halo-catalog', type=Path, help='IA halo lightcone (default OUT/halo_catalog_ia.parquet)')
    ap.add_argument('--fof-tar', type=Path, help='FoF tarball to extract if SIM/fof is missing (one SIM only)')
    ap.add_argument('--lightcone-tar', type=Path,
                    help='tarball with run.NNNNN.lightcone.npy, for kappa_CMB if SIM has no shells (one SIM only)')
    ap.add_argument('--tar-root', type=Path,
                    help='directory with runNNN.tar.gz and runNNN.fof.tar.gz (Hypatia: .../runs<SUITE>)')
    ap.add_argument('--no-kappa-cmb', action='store_true')
    ap.add_argument('--legacy-delta-b', action='store_true',
                    help='allow delta_b_1024_{b}.npy baryonified from a pre-fix halo lightcone (recorded in outputs)')
    ap.add_argument('--cleanup', action='store_true',
                    help='delete extracted FoF / lightcone files after use and the IA halo lightcone after the mocks')
    ap.add_argument('--fof-concurrency', type=int, default=0,
                    help='max concurrent FoF extractions per node (0 = unlimited, i.e. all workers extract in parallel)')
    ap.add_argument('--mock-procs', type=int, default=1,
                    help='forked processes for the mock makers of one (draw, rotation): NLA and halo mocks run '
                         'concurrently, results identical to 1 (default 1 = serial)')
    ap.add_argument('--nproc', type=int, help='processes for the forked pools, per worker (default: cores / workers)')
    ap.add_argument('--float32', nargs='*', default=['outputs'], choices=['outputs', 'fields', 'numerators'],
                    help='arrays stored in single precision (default: outputs only; none: all double; fields = '
                         'lensing fields, numerators = halo-IA numerators; computation in double either way)')
    ap.add_argument('--save-extra', nargs='*', default=[], choices=['noiseless', 'noise'],
                    help='also save g1_map/g2_map (noiseless) and/or e1n/e2n (noise only); default: e1, e2 only')
    ap.add_argument('--sc-prescription', choices=sorted(SC_CONFIGS), default='production',
                    help='production (default): config/sc_priors.json (lpor_v2, DECADE C0.3 footprint); historical: '
                         'config/sc_priors_historical.json (des_decade_v0.3, uncut footprint), for comparisons and '
                         'the campaign started before 2026-12-18 (Hypatia campaign.conf SC_PRESCRIPTION)')
    ap.add_argument('--decade-fd-mask', action=argparse.BooleanOptionalAction, default=None,
                    help='DECADE NGC/SGC footprint cut C0.3 (config/decade_fd_mask.json, footprint_cut.py): default on '
                         'for the production prescription, off for the historical one; the data maps must use the '
                         'same footprint (measure/make_data_maps.py)')
    ap.add_argument('--sc-noise-norm', choices=['calibrated', 'analytic', 'analytic_m4', 'lpor'],
                    help='research override of the SC noise normalisation of the prescription (calibrated is invalid '
                         'for BFD count).  Use a separate --out.')
    ap.add_argument('--sc-priors', type=Path, help='research override of the SC prior / product config')
    ap.add_argument('--partition-method', choices=['restrict', 'nnls'], default='restrict',
                    help='glass.shells.partition method of the shell weights (lensing, SC, IA).  Default restrict '
                         '(production baseline 2026-12-23); nnls = legacy (des_decade_v0.4 and earlier mocks).')
    ap.add_argument('--nu-lensing', choices=list(NU_LENSING_REQUESTS), default='auto',
                    help='lensing source of the density shells (maps.NeutrinoLensingSource), also on the native z <= 2 '
                         'part of kappa_CMB.  auto (default): transfer-function runs omega_m (total matter), CLASS-mode '
                         'runs cb_recnu (f_cb delta_cb + exact phase-matched linear nu, reconstructed once per '
                         'simulation), falling back to cb (Omega_cb only, WARNING + metadata) without the '
                         'reconstruction inputs.  Explicit: omega_m (legacy), cb, cb_recnu, cb_linnu (deprecated).')
    ap.add_argument('--nu-grid', type=int, default=256, help='cb_recnu: FFT grid of the nu reconstruction')
    ap.add_argument('--nu-nside', type=int, default=256, help='cb_recnu: NSIDE of the ray-traced nu maps')
    ap.add_argument('--nu-dr', type=float, default=4.0, help='cb_recnu: radial ray step [Mpc/h]')
    args = ap.parse_args()
    global SC_CFG
    SC_CFG = json.loads((args.sc_priors or CONFIG/SC_CONFIGS[args.sc_prescription]).read_text())
    sc_noise_norm = args.sc_noise_norm or SC_CFG.get('sc_noise_norm')
    use_fd_mask = args.decade_fd_mask if args.decade_fd_mask is not None else args.sc_prescription == 'production'
    args.sc_signature = dict(prescription=SC_CFG.get('prescription', 'custom'), sc_noise_norm=sc_noise_norm,
                             decade_fd_mask=bool(use_fd_mask), sc_config=SC_CFG)

    global NPROC, FLOAT32, SAVE_EXTRA, PARTITION_METHOD, NU_LENSING, NU_RECON
    FLOAT32, SAVE_EXTRA = set(args.float32), set(args.save_extra)
    PARTITION_METHOD, NU_LENSING = args.partition_method, args.nu_lensing
    NU_RECON = dict(nu_grid=args.nu_grid, nu_nside=args.nu_nside, nu_dr=args.nu_dr)
    if NU_LENSING == 'cb_linnu' and not args.no_kappa_cmb:
        ap.error('--nu-lensing cb_linnu is not implemented for kappa_CMB: add --no-kappa-cmb (cb, cb_recnu are)')
    log('configuration: partition', PARTITION_METHOD, 'nu lensing', NU_LENSING,
        *(['(legacy des_decade_v0.4 configuration)'] if (PARTITION_METHOD, NU_LENSING) == ('nnls', 'omega_m') else []))
    log('package', git_hash())          # fixed at start (forked workers inherit it)
    sims = list(args.sims)
    if args.manifest:
        sims += [Path(line.strip()) for line in args.manifest.read_text().splitlines() if line.strip()]
    if not sims:
        ap.error('no simulation given')
    if len(sims) > 1 and (args.out or args.sim_id or args.fof_tar or args.lightcone_tar or args.halo_catalog):
        ap.error('--out, --sim-id, --fof-tar, --lightcone-tar, --halo-catalog need a single SIM (use --tar-root)')
    if args.out and args.out_root:
        ap.error('--out and --out-root are exclusive')
    log('SC prescription', args.sc_signature['prescription'], 'sc_noise_norm', sc_noise_norm,
        'DECADE footprint cut', bool(use_fd_mask), *(['output root', args.out_root] if args.out_root else []))
    requested_workers = max(1, args.workers)
    args.workers = max(1, min(args.workers, len(sims)))
    NPROC = args.nproc or max(1, NPROC//args.workers)
    log(f'{len(sims)} simulations, stage {args.stage}, {args.workers} workers x {NPROC} processes')
    check_allocation(requested_workers, NPROC)
    if args.fof_concurrency > 0 and args.workers > 1:
        ctx = multiprocessing.get_context('fork')
        args._fof_sem = ctx.Semaphore(args.fof_concurrency)
        log(f'FoF extraction concurrency limited to {args.fof_concurrency} of {args.workers} workers')
    else:
        args._fof_sem = None

    if args.workers > 1:
        # libgomp is not fork-safe: a child forked after the parent ran an OpenMP region with >1 threads deadlocks
        # in its own first one.  The parent therefore runs OpenMP/BLAS single-threaded until the workers are forked.
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    samples = {}
    if args.stage in ('all', 'mocks'):
        t0 = time.time()
        fd_masks = footprint_cut.mask_paths() if use_fd_mask else {}
        samples = {name: Sample(name, fd_mask=fd_masks.get(name)) for name in args.samples}
        for s in samples.values():     # SC products loaded once, shared copy-on-write by the forked workers
            s.setup_sc(sc_noise_norm)
        log(f'samples loaded in {time.time() - t0:.0f} s')
        gc.collect()
        # the catalogues live until exit: exclude them from later collections (whose full passes
        # otherwise traverse them; in forked workers that also dirties copy-on-write pages)
        gc.freeze()

    if args.workers == 1:
        for sim in sims:
            try:
                process_sim(sim, args, samples, out=args.out, sim_id=args.sim_id)
            except Exception:
                if len(sims) == 1:
                    raise
                LOG_TAG[0] = str(sim)
                log('FAILED\n' + traceback.format_exc())
    else:
        ctx = multiprocessing.get_context('fork')
        queue = ctx.Queue()
        for sim in sims:
            queue.put(sim)
        for _ in range(args.workers):
            queue.put(None)
        procs = [ctx.Process(target=worker, args=(queue, args, samples)) for _ in range(args.workers)]
        for p in procs:
            p.start()
        while procs:
            # a worker killed by a signal (OOM killer, illegal instruction) loses its simulation and never takes
            # its end-of-queue marker: replace it so that the queue still drains
            time.sleep(10)
            for p in [p for p in procs if not p.is_alive()]:
                procs.remove(p)
                p.join()
                if p.exitcode != 0:
                    LOG_TAG[0] = ''
                    log(f'worker {p.pid} died (exit code {p.exitcode}); its simulation is incomplete; new worker')
                    q = ctx.Process(target=worker, args=(queue, args, samples))
                    q.start()
                    procs.append(q)
    # simulations without the done marker of the requested stage(s): failed, or lost with a killed worker
    last = 'mocks' if args.stage == 'all' else args.stage
    outs = [out_dir(sim, args, args.out) for sim in sims]
    incomplete = [str(o) for o in outs if not (Path(o)/f'{last}_done.json').exists()]
    LOG_TAG[0] = ''
    if incomplete:
        log(f'INCOMPLETE {len(incomplete)} of {len(sims)} simulations (stage {last}): ' + ' '.join(incomplete))
        sys.exit(3)
    log(f'all {len(sims)} simulations done (stage {last})')


if __name__ == '__main__':
    main()
