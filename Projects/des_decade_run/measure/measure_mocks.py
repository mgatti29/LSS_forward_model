#!/usr/bin/env python3
"""Summary statistics of the DES Y6 (mdet, BFD) / DECADE (NGC, SGC) mocks and kappa_CMB: thin driver around
LSS_forward_model.summary_statistics (CPU) and LSS_forward_model.i3pcf (optional, GPU).

A task is one mock (simulation, IA model, baryon draw b, rotation r).  Per task and measurement set (config 'sets':
a list of fields, e.g. the four DESY6 bins, merged footprints 'DESY6+SGC:0', or 'KCMB'):
  1. read the sparse mocks (mock_{model}_b{b}_r{r}_{sample}.npy: per bin e1, e2, idx_; BFD also n_source);
  2. per field: zero-filled shear maps -> KS E map (l in [lmin, lmax]) -> data frame (exact pixel permutation of the
     rotation for simulation-frame samples; BFD maps are made in the catalogue = data frame) -> smoothed maps at all
     scales, written to a per-task scratch directory (float32 by default) and released;
  3. statistics load the maps of one scale at a time (float64 reductions); fields shared by several sets are prepared
     once and deleted after the last set that needs them;
  4. results are added to stats_{model}_b{b}_r{r}.npz (in the simulation directory or --out/<sim_id>/), entries
     <set>/<stat>/{values, labels, config_hash}, plus meta/json and params/<observable>/<key>; written atomically after
     every set.  A (set, stat) already present with the same config hash is skipped; a different hash is an error
     unless --rerun.  Scratch is removed at the end of every task, also on failure.

usage: measure_mocks.py SIM_DIR [SIM_DIR ...] [--config measure.json] [--models halo nla] [--baryons 0 1]
       [--rots 0 1 2 3] [--sets DESY6 BFD ...] [--stats moments peaks ...] [--out DIR] [--scratch DIR] [--rerun]
       [--worker I/N]   (default: SLURM_PROCID/SLURM_NTASKS; tasks are dealt round robin)
"""
import argparse
import gc
import hashlib
import itertools
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import healpy as hp

from LSS_forward_model import summary_statistics as ss

HERE = Path(__file__).resolve().parent
CPU_STATS = ('moments', 'peaks', 'minkowski', 'pdf', 'cumulants', 'minkowski_corrected')
# Minkowski statistics and their label suffix: 'minkowski' = the historical estimator (labels V0|, V1|, V2|; hash
# unchanged), 'minkowski_corrected' = the preferred corrected estimator measured alongside it (2026-12-19; labels
# V0c|, V1c|, V2c|; its pixels / normalisation are always explicit in the configuration and hashed)
MF_STATS = {'minkowski': '', 'minkowski_corrected': 'c'}
REFERENCE = 'reference'     # calibration pass for the fixed PDF normalisation and extrema edges (build_reference.py)
Q_STEP = 1e-3               # reference extrema heights are stored as int16 in units of Q_STEP x map rms


def resolve(path):
    """Input path from the configuration: $VARS and ~ expanded, relative paths relative to this directory."""
    path = Path(os.path.expanduser(os.path.expandvars(str(path))))
    return path if path.is_absolute() else HERE/path


product_path = resolve      # configuration products (extrema edges, PDF normalisation)


def stat_products(cfg, set_name, stat):
    """{role: path} of the configuration products a statistic of a set uses."""
    S, scfg = cfg['statistics'], cfg['sets'][set_name]
    if stat == 'peaks':
        return {'peak_edges': product_path(scfg.get('peak_edges', S['peaks'].get('edges')))}
    if stat == 'pdf' and pdf_mode(S['pdf']) == 'fiducial':
        if 'pdf_norm' not in scfg:
            raise KeyError(f'set {set_name}: pdf normalisation "fiducial" needs a pdf_norm product (build_reference.py)')
        return {'pdf_norm': product_path(scfg['pdf_norm'])}
    return {}


def pdf_mode(s):
    """PDF normalisation: 'fiducial' (fixed mean and rms per set, combination and scale), 'map' (each map's own;
    legacy 'standardize': true) or 'none' (raw convergence)."""
    return s.get('normalisation', 'map' if s.get('standardize') else 'none')


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


FILE_SHA = {}


def file_sha(path):
    """Content hash of a configuration product or mask (a changed file at the same path changes the measurement
    hash; the same file elsewhere does not).  Cached per process."""
    path = Path(path)
    key = (str(path), path.stat().st_mtime_ns, path.stat().st_size)
    if key not in FILE_SHA:
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 24), b''):
                h.update(chunk)
        FILE_SHA[key] = h.hexdigest()[:16]
    return FILE_SHA[key]


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def code_version():
    pkg = Path(ss.__file__)
    try:
        git = subprocess.run(['git', '-C', str(pkg.parent), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    except OSError:
        git = ''
    files = {p.name: sha(p.read_text()) for p in (pkg, pkg.with_name('i3pcf.py'), Path(__file__)) if p.exists()}
    return dict(git=git, files=files)


def scratch_root(arg):
    """First usable of --scratch, $LFM_SCRATCH, $SLURM_TMPDIR, $TMPDIR, $PSCRATCH, $SCRATCH, cwd; RAM-backed (tmpfs)
    filesystems are skipped (on Perlmutter /tmp is tmpfs: it would cost the memory we want to save)."""
    mounts = [l.split() for l in Path('/proc/mounts').read_text().splitlines()] if Path('/proc/mounts').exists() else []
    for c in (arg, os.environ.get('LFM_SCRATCH'), os.environ.get('SLURM_TMPDIR'), os.environ.get('TMPDIR'),
              os.environ.get('PSCRATCH'), os.environ.get('SCRATCH'), os.getcwd()):
        if not c or not os.path.isdir(c) or not os.access(c, os.W_OK):
            continue
        real = os.path.realpath(c)
        fs = max((m for m in mounts if real.startswith(m[1])), key=lambda m: len(m[1]), default=[0, 0, ''])[2]
        if fs not in ('tmpfs', 'ramfs') or c == arg:
            return c
    raise RuntimeError('no scratch directory')


# ---------------------------------------------------------------- inputs
class Mock:
    """Inputs of one task: sparse mocks per observable (loaded once), parameters."""

    def __init__(self, sim, model, b, r, cfg):
        self.sim, self.model, self.b, self.r, self.cfg = Path(sim), model, b, r, cfg
        self.sim_id = '/'.join(self.sim.resolve().parts[-2:])
        self._data = {}

    def path(self, obs):
        return self.sim/self.cfg['observables'][obs]['file'].format(model=self.model, b=self.b, r=self.r)

    def data(self, obs):
        if obs not in self._data:
            p = self.path(obs)
            if p.suffix == '.h5':                          # RR2-era maps_Gower_baryonified_*.h5 (regression tests)
                import h5py
                with h5py.File(p, 'r') as f:
                    self._data[obs] = {int(k): {x: f[k][x][()] for x in f[k]} for k in f if k.isdigit()}
            elif self.cfg['observables'][obs]['kind'] == 'shear':
                self._data[obs] = np.load(p, allow_pickle=True).item()
            else:
                self._data[obs] = np.load(p, mmap_mode='r')
        return self._data[obs]

    def params(self, observables):
        out = {}
        for obs in observables:
            if self.cfg['observables'][obs]['kind'] == 'shear':
                d = self.data(obs)
                out[obs] = dict(d.get('sims_parameters', {}), ia_noise_fraction=d.get('ia_noise_fraction'),
                                **{f'IA_{k}': v for k, v in (d.get('IA_params') or {}).items()})
        for name, f in (('nuisance', f'nuisance_b{self.b}_r{self.r}.npy'),
                        ('IA', f'IA_params_{self.model}_b{self.b}_r{self.r}.npy')):
            if (self.sim/f).exists():
                out[name] = flat(np.load(self.sim/f, allow_pickle=True).item())
        return out


    def provenance(self, observables):
        """Generation configuration of the inputs (recorded in meta/json): per shear observable the mock's partition
        method, nu lensing mode (+ resolution / fallback, reconstruction settings) and package commit; for kappa_CMB the
        nu lensing entry of kappa_cmb_2048_meta.json.  Mocks without these keys predate them (legacy: nnls, omega_m)."""
        out = {}
        for obs in observables:
            if self.cfg['observables'][obs]['kind'] == 'shear':
                pv = self.data(obs).get('provenance') or {}
                nu = pv.get('nu_lensing') or {}
                rec = nu.get('reconstruction') or {}
                out[obs] = dict(git=pv.get('git'), git_dirty=pv.get('git_dirty'),
                                partition_method=pv.get('partition_method', 'nnls (legacy, unrecorded)'),
                                nu_lensing=nu.get('mode', 'omega_m (legacy, unrecorded)'),
                                nu_resolution=nu.get('resolution'), simulation_convention=pv.get('simulation_convention'),
                                nu_reconstruction={k: rec.get(k) for k in ('seed', 'grid', 'nside', 'dr', 'species',
                                                                           'class_file')} if rec else None)
        km = self.sim/'kappa_cmb_2048_meta.json'
        if km.exists() and any('kappa_cmb' in str(self.cfg['observables'][o].get('file', '')) for o in observables):
            m = json.loads(km.read_text())
            out['kappa_cmb'] = dict(nu_lensing=m.get('nu_lensing', 'omega_m (legacy, unrecorded)'),
                                    nu_lensing_resolution=m.get('nu_lensing_resolution'), git=m.get('git'))
        return out


def flat(d, prefix=''):
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(flat(v, f'{prefix}{k}.'))
        else:
            out[f'{prefix}{k}'] = v
    return out


# ---------------------------------------------------------------- fields
def parse_field(name):
    """'DESY6:2' -> (['DESY6'], 2); 'DESY6+SGC:0' -> (['DESY6', 'SGC'], 0); 'KCMB' -> (['KCMB'], None)."""
    obs, _, b = name.partition(':')
    return obs.split('+'), (int(b) if b else None)


class Fields:
    """Smoothed maps of the fields of one task on scratch: prepare once, load per scale, delete when unused."""

    def __init__(self, mock, cfg, tmp, timings):
        self.mock, self.cfg, self.m, self.tmp, self.t = mock, cfg, cfg['maps'], Path(tmp), timings
        self.npix = hp.nside2npix(self.m['nside'])
        self.ready, self.src, self.means = {}, {}, {}

    def mean_weights(self, obs, b, d, frame):
        """Pixel weights of the mean shear of one sample and bin (maps.mean_subtraction.weights[obs]): 'uniform',
        'n_source' (stored per pixel, BFD: N, the count estimator's catalogue-level mean) or a product
        (pixel_weights_<SAMPLE>.npz of make_data_maps.py: idx_<b>, w_<b> in the data frame, moved to the frame of
        the stored map).  The rotations are azimuthal (+ theta mirror), so a component mean in the simulation frame
        equals the data-frame one (the mirror only flips the sign of e2 and of its mean)."""
        spec = self.m['mean_subtraction']['weights'].get(obs, 'uniform')
        if spec == 'uniform':
            return np.ones(d['idx_'].size)
        if spec == 'n_source':
            return np.asarray(d['n_source'], np.float64)
        with np.load(resolve(spec)) as z:
            W = np.zeros(self.npix)
            idx = z[f'idx_{b}'] if f'idx_{b}' in z.files else np.cumsum(z[f'didx_{b}'], dtype=np.int64)
            W[idx] = z[f'w_{b}']
        src = self.frame(self.m['nside']) if frame == 'simulation' else None
        if src is not None:                            # data[q] = sim[src[q]]
            Ws = np.zeros(self.npix)
            Ws[src] = W
            W = Ws
        w = W[d['idx_']]
        if not np.sum(w) > 0:
            raise ValueError(f'{obs}:{b}: zero mean-subtraction weights on the stored pixels')
        return w

    def frame(self, nside):
        if (nside, self.mock.r) not in self.src:
            self.src[nside, self.mock.r] = ss.frame_pixels(nside, self.mock.r) if self.mock.r else None
        return self.src[nside, self.mock.r]

    def clock(self, key, t0):
        self.t[key] = self.t.get(key, 0.0) + time.time() - t0
        return time.time()

    def shear_input(self, name):
        """Full-sky e1, e2 (simulation or catalogue frame), the data-frame mask and the frame permutation of a shear
        field: ss.sparse_shear_input per sample (non-finite stored pixels zeroed and masked, per-bin weighted mean
        removed if maps.mean_subtraction); also the input step of measure_gpu.py."""
        obs, b = parse_field(name)
        o = [self.cfg['observables'][x] for x in obs]
        m = self.m
        if len({x['frame'] for x in o}) != 1:
            raise ValueError(f'{name}: merged observables must share a frame')
        e1 = e2 = mask = None
        for x in obs:                                      # later surveys overwrite earlier ones (production merge)
            d = self.mock.data(x)[b]
            w = self.mean_weights(x, b, d, o[0]['frame']) if m.get('mean_subtraction') else None
            e1, e2, mask, info = ss.sparse_shear_input(d, self.npix, w, e1, e2, mask, label=f'{name} ({x})',
                                                       max_bad_frac=m.get('max_nonfinite_fraction', 1e-3))
            if info['mean'] is not None:
                self.means[f'{x}:{b}'] = info['mean']
            if info['n_nonfinite']:
                self.t['nonfinite_pixels'] = self.t.get('nonfinite_pixels', 0) + info['n_nonfinite']
                log(f'{name} ({x}): {info["n_nonfinite"]} stored pixels with non-finite shear zeroed and masked')
        src = self.frame(m['nside']) if o[0]['frame'] == 'simulation' else None
        return e1, e2, (mask[src] if src is not None else mask), src

    def prepare(self, name):
        if name in self.ready:
            return
        obs, b = parse_field(name)
        o = [self.cfg['observables'][x] for x in obs]
        m, t0 = self.m, time.time()
        if o[0]['kind'] == 'shear':
            if len({x['frame'] for x in o}) != 1:
                raise ValueError(f'{name}: merged observables must share a frame')
            e1, e2, mask, src = self.shear_input(name)
            t0 = self.clock('read', t0)
            E, alm = ss.ks_E_map(e1, e2, m['nside'], m['lmax'], m['lmin'], iter=m.get('ks_iter', 0))
            del e1, e2
            t0 = self.clock('mass_map', t0)
            E, alm = ss.to_data_frame(E, alm, src, m['lmax'])
            del E
            t0 = self.clock('rotate', t0)
        else:                                              # scalar convergence map (kappa_CMB), any NSIDE
            kappa = np.array(self.mock.data(obs[0]), dtype=np.float64)
            nside_in = hp.npix2nside(kappa.size)
            src = self.frame(nside_in) if o[0]['frame'] == 'simulation' else None
            kappa = kappa[src] if src is not None else kappa
            mask = np.ones(self.npix, bool)
            if o[0].get('mask'):
                mp = resolve(o[0]['mask'])
                mk = hp.read_map(str(mp)) if mp.suffix == '.fits' else np.load(mp)
                mask = hp.ud_grade(mk.astype(float), m['nside']) > 0.5
                kappa *= hp.ud_grade(mask.astype(float), nside_in) > 0.5
            t0 = self.clock('read', t0)
            alm = ss.scalar_alm(kappa, m['lmax'], m['lmin'])
            del kappa
            t0 = self.clock('mass_map', t0)
        np.save(self.tmp/f'{name}.mask.npy', mask)
        for j, sc in enumerate(m['scales']):
            t0 = time.time()
            smap = hp.alm2map(hp.almxfl(alm, ss.window(m['lmax'], sc, m['kernel'])), nside=m['nside'], lmax=m['lmax'],
                              pol=False)
            t0 = self.clock('smooth', t0)
            np.save(self.tmp/f'{name}.{j}.npy', smap.astype(m['dtype']))
            del smap
            self.clock('write', t0)
        self.ready[name] = True
        self.t['scratch_peak_GB'] = max(self.t.get('scratch_peak_GB', 0.0),
                                        sum(f.stat().st_size for f in self.tmp.iterdir())/1e9)
        gc.collect()

    def load(self, names, j):
        t0 = time.time()
        out = [np.load(self.tmp/f'{n}.{j}.npy') for n in names]
        self.clock('read_scratch', t0)
        return out

    def mask(self, name):
        return np.load(self.tmp/f'{name}.mask.npy')

    def drop(self, name):
        for f in self.tmp.glob(f'{name}.*'):
            f.unlink()
        self.ready.pop(name, None)


# ---------------------------------------------------------------- statistics of one set
def measure_set(fields, names, stats, set_name, cfg, timings):
    """{stat: (values, labels)} for the fields `names` (production orders); 'reference': {key: array} (calibration
    inputs: mask mean / variance / pixel count and int16-quantised extrema heights per combination and scale)."""
    scfg = cfg['sets'][set_name]
    scales = cfg['maps']['scales']
    mask = fields.mask(names[scfg.get('mask_field', 0)])
    pix = np.flatnonzero(mask)
    nbr = ss.neighbour_table(cfg['maps']['nside'], pix) if {'peaks', REFERENCE} & set(stats) else None
    S = cfg['statistics']
    mf = {s: mf_pixel_set(S.get(s, {}), s) for s in stats if s in MF_STATS}      # (pixels, normalisation)
    geom = {}                                                                     # one geometry per pixel set
    for s, (px, _) in mf.items():
        geom.setdefault(px, ss.minkowski_geometry(mask, px))
    res, totals = {s: {} for s in stats}, {}
    combos = {s: ss.combinations(len(names), scfg.get('combos', {}).get(s, S.get(s, {}).get('combos', 'production')))
              for s in stats if s != 'moments'}
    edges = ss.load_product(stat_products(cfg, set_name, 'peaks')['peak_edges']) if 'peaks' in stats else None
    norm = (ss.load_product(stat_products(cfg, set_name, 'pdf')['pdf_norm'])
            if 'pdf' in stats and pdf_mode(S['pdf']) == 'fiducial' else None)
    ref = {}
    for j, sc in enumerate(scales):
        maps = fields.load(names, j)
        for s in stats:
            t0 = time.time()
            if s == 'moments':
                mom = ss.moments(maps, S[s]['orders'])
                for o in S[s]['orders']:
                    for c, v in zip(itertools.combinations_with_replacement(range(len(names)), o), mom[o]):
                        res[s][(o, c, j)] = ([v], [f'mom{o}|{"*".join(names[i] for i in c)}|{sc}'])
            else:
                for c in combos[s]:
                    f = ss.combined_field(maps, c)
                    lab = f'{"+".join(names[i] for i in c)}|{sc}'
                    if s == 'peaks':
                        p, t = ss.local_extrema(f, pix, nbr)
                        totals[(c, j)] = ([p.size, t.size], [f'n_peaks|{lab}', f'n_minima|{lab}'])
                        k = ss.combo_key(c)
                        hp_, hm = (np.histogram(v, edges[f'{n}_{k}_{j}'])[0] for v, n in ((p, 'peaks'), (t, 'minima')))
                        res[s][(c, j)] = (np.concatenate([hp_, hm]),
                                          [f'peaks|{lab}|{i}' for i in range(hp_.size)] +
                                          [f'minima|{lab}|{i}' for i in range(hm.size)])
                    elif s in MF_STATS:
                        px, nm = mf[s]
                        nu, V0, V1, V2 = ss.minkowski_fast(f, mask, *S[s]['nu'], geometry=geom[px], pixels=px,
                                                           normalisation=nm)
                        res[s][(c, j)] = (np.concatenate([V0, V1, V2]),
                                          [f'V{k}{MF_STATS[s]}|{lab}|{n:.4f}' for k in range(3) for n in nu])
                    elif s == REFERENCE:
                        k = ss.combo_key(c)
                        v = f[pix]
                        mu, var = v.mean(), v.var()
                        p, t = ss.local_extrema(f, pix, nbr)
                        q = Q_STEP*np.sqrt(var)
                        ref.update({f'mean_{k}_{j}': np.float64(mu), f'var_{k}_{j}': np.float64(var),
                                    f'npix_{k}_{j}': np.int64(v.size), f'qstep_{k}_{j}': np.float64(q)})
                        for n, h in (('peaks', p), ('minima', t)):
                            ref[f'{n}_{k}_{j}'] = np.clip(np.rint(h/q), -32767, 32767).astype(np.int16)
                    elif s == 'pdf':
                        ed = np.linspace(*S[s]['edges'][:2], S[s]['edges'][2] + 1)
                        k = ss.combo_key(c)
                        nm = (norm[f'mean_{k}_{j}'], norm[f'rms_{k}_{j}']) if norm is not None else None
                        fr, uo, mu, sd = ss.pdf(f[pix], ed, pdf_mode(S[s]) == 'map', norm=nm)
                        res[s][(c, j)] = (np.concatenate([fr, uo, [mu, sd]]),
                                          [f'pdf|{lab}|{i}' for i in range(fr.size)] +
                                          [f'pdf_under|{lab}', f'pdf_over|{lab}', f'mean|{lab}', f'std|{lab}'])
                    elif s == 'cumulants':
                        k = ss.cumulants(f[pix], S[s]['orders'])
                        res[s][(c, j)] = (k, [f'k{o}|{lab}' for o in S[s]['orders']])
            timings[f'stat_{s}'] = timings.get(f'stat_{s}', 0.0) + time.time() - t0
        del maps
        gc.collect()
    out = {}
    if REFERENCE in stats:
        out[REFERENCE] = ref
    for s in (x for x in stats if x != REFERENCE):   # production order: combination-major, scale-minor (peaks: all maxima first)
        keys = sorted(res[s], key=lambda k: (k[:-1] if s == 'moments' else (combos[s].index(k[0]),), k[-1]))
        vals = np.concatenate([np.asarray(res[s][k][0], np.float64) for k in keys])
        labs = sum((list(res[s][k][1]) for k in keys), [])
        if s == 'peaks':
            n = [len(res[s][k][0])//2 for k in keys]
            first = np.concatenate([np.arange(sum(n[:i])*2, sum(n[:i])*2 + n[i]) for i in range(len(keys))])
            order = np.concatenate([first, first + np.repeat(n, n)])
            vals, labs = vals[order], [labs[i] for i in order]
        out[s] = (vals, np.array(labs))
    if totals:                         # all extrema, also outside the frozen edges (fraction lost = 1 - in range / total)
        keys = sorted(totals, key=lambda k: (combos['peaks'].index(k[0]), k[1]))
        out['peaks_totals'] = (np.concatenate([np.asarray(totals[k][0], np.float64) for k in keys]),
                               np.array(sum((totals[k][1] for k in keys), [])))
    return out




def mf_pixel_set(mcfg, stat='minkowski'):
    """(pixels, normalisation) of a Minkowski estimator.  pixels: 'historical' (production
    minkowski_healpy_estats_fast, masked centre pixels with 4 mask neighbours included), 'interior' (centre and 4
    neighbours in the mask) or 'interior2' (also every first derivative used by V2 from mask values only); see
    ss.minkowski_geometry.  normalisation: 'mask' (mean / std of all mask pixels) or 'pixels' (mean / std of the
    counted pixels).  statistics.minkowski (historical estimator): defaults 'historical' / 'mask' when absent, not
    hashed.  statistics.minkowski_corrected: both keys required (no defaults; always hashed)."""
    if stat == 'minkowski':
        return mcfg.get('pixels', 'historical'), mcfg.get('normalisation', 'mask')
    missing = [k for k in ('pixels', 'normalisation') if k not in mcfg]
    if missing:
        raise KeyError(f'statistics.{stat}: {missing} must be given explicitly')
    return mcfg['pixels'], mcfg['normalisation']


def i3pcf_pairs(S, obs):
    """Pair-file pattern of an observable: statistics.i3pcf.pairs_cut[obs] (pair files of a cut footprint, e.g. the
    DECADE C0.3 files fd03_v1, config/I3PCF_PAIRS.md) if set, else statistics.i3pcf.pairs[obs]."""
    return S.get('pairs_cut', {}).get(obs) or S['pairs'][obs]


def i3pcf_hash_settings(S, obs):
    """statistics.i3pcf as hashed for a set of observables obs: pairs_cut replaces the pairs entries only in the
    configuration of sets that use one of its observables, so the hashes of the other samples (DESY6, BFD) stay those
    of the historical configuration, and removing pairs_cut restores the historical hash of every sample."""
    cut = S.get('pairs_cut') or {}
    if 'pairs_cut' not in S:
        return S
    S = {k: v for k, v in S.items() if k != 'pairs_cut'}
    if set(cut) & set(obs):
        S['pairs'] = {**S['pairs'], **cut}
    return S


def stat_config(cfg, set_name, names, stat):
    """Measurement definition of one (set, statistic), hashed into config_hash.  Machine independent: file locations
    are not part of it (the same definition gives the same hash at NERSC, Hypatia, LADON): configuration products and
    masks enter by content hash, catalogues and i3PCF pair files by file name.  'default' only selects which sets run
    without --sets and is not part of it either."""
    products = {r: file_sha(p) for r, p in stat_products(cfg, set_name, stat).items()} if stat in ('peaks', 'pdf') else {}

    def portable(d):
        out = {}
        for k, v in d.items():
            if k in ('default', 'gpu_scale_groups') or k in ('peak_edges', 'pdf_norm'):   # layout only; products: content
                continue
            if k == 'pixels' and stat in MF_STATS and v not in ss.MF_PIXELS:
                raise ValueError(f'statistics.{stat}.pixels: {v!r} not in {ss.MF_PIXELS}')
            if k == 'normalisation' and stat in MF_STATS and v not in ss.MF_NORMALISATION:
                raise ValueError(f'statistics.{stat}.normalisation: {v!r} not in {ss.MF_NORMALISATION}')
            if stat == 'minkowski' and (k, v) in (('pixels', 'historical'), ('normalisation', 'mask')):
                continue           # the historical defaults: hash of the historical measurements unchanged
            if k == 'mask' and v:
                out[k] = file_sha(resolve(v))
            elif k in ('catalogue',) and v:
                out[k] = Path(str(v)).name
            elif k == 'pairs' and isinstance(v, dict):
                out[k] = {o: Path(str(x)).name for o, x in v.items()}
            elif k == 'footprint' and isinstance(v, dict):         # i3PCF footprint products by file name
                out[k] = {o: {a: Path(str(x)).name for a, x in d.items()} for o, d in v.items()}
            else:
                out[k] = v
        return out
    maps = dict(cfg['maps'])
    maps.pop('max_nonfinite_fraction', None)          # a rejection threshold, not part of the map definition
    if maps.get('mean_subtraction'):                  # weight products by content
        ms = dict(maps['mean_subtraction'])
        ms['weights'] = {o: (w if w in ('uniform', 'n_source') else file_sha(resolve(w))) for o, w in ms['weights'].items()}
        maps['mean_subtraction'] = ms
    settings = cfg['statistics'].get(stat, {})
    if stat == 'i3pcf':
        settings = i3pcf_hash_settings(settings, {o for n in names for o in parse_field(n)[0]})
    return dict(maps=maps, fields=names, stat=stat, settings=portable(settings),
                products=products, set=portable(cfg['sets'][set_name]),
                observables={o: portable(cfg['observables'][o]) for n in names for o in parse_field(n)[0]})


def maps_hash(cfg):
    """Hash of the map definition (KS band, NSIDE, smoothing, dtype, mean subtraction with its weights by content):
    calibration products must come from maps made the same way (build_reference.py records it)."""
    return sha(json.dumps(stat_config(cfg, next(iter(cfg['sets'])), [], 'moments')['maps'], sort_keys=True))


def check_products(cfg, sets, stats):
    """Missing products, and products built from maps made differently (provenance.json maps_hash per set)."""
    errors, mh = [], maps_hash(cfg)
    for s in sets:
        for x in stats:
            if x not in ('peaks', 'pdf'):
                continue
            for p in stat_products(cfg, s, x).values():
                if not p.exists():
                    errors.append(f'missing {p}')
                    continue
                prov = p.parent/'provenance.json'
                ph = json.loads(prov.read_text()).get('maps_hash', {}).get(s) if prov.exists() else None
                if ph is None:
                    log(f'warning: {p} has no maps_hash provenance (not a production product); map definition unchecked')
                elif ph != mh:
                    errors.append(f'{p}: built from maps {ph}, current maps definition {mh} (mean subtraction, '
                                  f'weights, smoothing or band differ): rebuild the products')
    return sorted(set(errors))


# ---------------------------------------------------------------- output
def output_path(mock, out, kind='stats'):
    """stats_*.npz (data vectors) or reference_*.npz (calibration inputs of build_reference.py)."""
    d = Path(out)/mock.sim_id if out else mock.sim
    return d/f'{kind}_{mock.model}_b{mock.b}_r{mock.r}.npz'


def read_existing(path):
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def write_atomic(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name, suffix='.tmp.npz', dir=path.parent)
    os.close(fd)
    np.savez_compressed(tmp, **entries)               # labels are repetitive strings: ~20x smaller
    umask = os.umask(0)
    os.umask(umask)
    os.chmod(tmp, 0o666 & ~umask)                     # mkstemp creates 0600
    os.replace(tmp, path)


def param_entries(params):
    out = {}
    for obs, d in params.items():
        for k, v in d.items():
            a = np.asarray(v) if v is not None else np.asarray(np.nan)
            out[f'params/{obs}/{k}'] = a if a.dtype.kind in 'biufU' else np.asarray(json.dumps(v, default=str))
    return out


# ---------------------------------------------------------------- one task
def run_task(mock, cfg, sets, stats, args, version):
    path, rpath = output_path(mock, args.out), output_path(mock, args.out, REFERENCE)
    entries, rentries = read_existing(path), read_existing(rpath)
    todo = {}
    for s in sets:
        names = cfg['sets'][s]['fields']
        want = [x for x in stats if x in cfg['sets'][s].get('stats', CPU_STATS + ('i3pcf',)) + (REFERENCE,)]
        for x in want:
            h = sha(json.dumps(stat_config(cfg, s, names, x), sort_keys=True))
            old = (rentries if x == REFERENCE else entries).get(f'{s}/{x}/config_hash')
            if old is not None and str(old) == h and not args.rerun:
                continue
            if old is not None and str(old) != h and not args.rerun:
                raise RuntimeError(f'{path}: {s}/{x} measured with another configuration (use --rerun or another --out)')
            todo.setdefault(s, []).append((x, h))
    if not todo:
        log(f'{mock.sim_id} {mock.model} b{mock.b} r{mock.r}: complete')
        return 'skipped'
    missing = [mock.path(o) for s in todo for n in cfg['sets'][s]['fields'] for o in parse_field(n)[0]
               if not mock.path(o).exists()]
    if missing:
        raise FileNotFoundError(f'missing inputs {sorted(set(map(str, missing)))}')
    timings, t_start = {}, time.time()
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    tmp = Path(tempfile.mkdtemp(prefix=f'measure_{os.environ.get("SLURM_JOB_ID", "x")}_{os.getpid()}_',
                                dir=scratch_root(args.scratch)))
    try:
        fields = Fields(mock, cfg, tmp, timings)
        remaining = [n for s in todo for n in cfg['sets'][s]['fields']]
        obs_used = sorted({o for s in todo for n in cfg['sets'][s]['fields'] for o in parse_field(n)[0]})
        pe = param_entries(mock.params(obs_used))
        entries.update(pe)
        if any(x == REFERENCE for s in todo for x, _ in todo[s]):
            rentries.update(pe)
        for s, items in todo.items():
            names = cfg['sets'][s]['fields']
            for n in names:
                fields.prepare(n)
            cpu = [x for x, _ in items if x in CPU_STATS + (REFERENCE,)]
            res = measure_set(fields, names, cpu, s, cfg, timings) if cpu else {}
            if any(x == 'i3pcf' for x, _ in items):
                t0 = time.time()
                res['i3pcf'] = measure_i3pcf(mock, cfg, names)
                timings['stat_i3pcf'] = timings.get('stat_i3pcf', 0.0) + time.time() - t0
            entries.update({f'mean_shear/{k}': v for k, v in fields.means.items()})
            for x, h in items:
                if x == REFERENCE:
                    rentries.update({f'{s}/{k}': v for k, v in res[x].items()})
                    rentries[f'{s}/{x}/config_hash'] = np.asarray(h)
                    rentries[f'{s}/{x}/maps_hash'] = np.asarray(maps_hash(cfg))
                    continue
                v, l = res[x]
                entries.update({f'{s}/{x}/values': v, f'{s}/{x}/labels': l, f'{s}/{x}/config_hash': np.asarray(h)})
                if x == 'peaks':
                    entries.update({f'{s}/peaks/totals': res['peaks_totals'][0], f'{s}/peaks/totals_labels': res['peaks_totals'][1]})
            for n in names:
                remaining.remove(n)
                if n not in remaining:
                    fields.drop(n)
            timings['total'] = time.time() - t_start
            ru = resource.getrusage(resource.RUSAGE_SELF)
            timings['maxrss_GB'] = ru.ru_maxrss/1e6
            timings['cpu_s'] = ru.ru_utime + ru.ru_stime - ru0.ru_utime - ru0.ru_stime
            ms = cfg['maps'].get('mean_subtraction') or {}
            meta = dict(sim=str(mock.sim), sim_id=mock.sim_id, model=mock.model, baryon=mock.b, rotation=mock.r,
                        config=cfg, code=version, maps_hash=maps_hash(cfg),
                        mean_subtraction_weights={o: (w if w in ('uniform', 'n_source') else file_sha(resolve(w)))
                                                  for o, w in ms.get('weights', {}).items()}, timings=timings, host=os.uname().nodename,
                        omp_threads=os.environ.get('OMP_NUM_THREADS'), date=time.strftime('%Y-%m-%d %H:%M:%S'),
                        mock_provenance=mock.provenance(obs_used))
            entries['meta/json'] = np.asarray(json.dumps(meta, default=str))
            if any(x != REFERENCE for x, _ in items):
                write_atomic(path, entries)
            if any(x == REFERENCE for x, _ in items):
                rentries['meta/json'] = entries['meta/json']
                write_atomic(rpath, rentries)
            log(f'{mock.sim_id} {mock.model} b{mock.b} r{mock.r} {s}: {[x for x, _ in items]} saved '
                f'({time.time() - t_start:.0f} s, maxrss {timings["maxrss_GB"]:.1f} GB)')
        return timings
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


I3PCF_CACHE = {}


def i3pcf_mean_subtraction(cfg):
    """statistics.i3pcf.mean_subtraction (bool) if given, else whether maps.mean_subtraction is on (production)."""
    v = cfg['statistics'].get('i3pcf', {}).get('mean_subtraction')
    return bool(cfg['maps'].get('mean_subtraction')) if v is None else bool(v)


def i3pcf_bandlimit(cfg):
    """(lmin, lmax) of statistics.i3pcf.bandlimit (production: the mass-map cuts 50 <= l <= 2000, E and B), or None:
    the historical unfiltered estimator (shear of the stored pixels as measured; kept for regression tests)."""
    v = cfg['statistics'].get('i3pcf', {}).get('bandlimit')
    return None if not v else (int(v['lmin']), int(v['lmax']))


def i3pcf_footprint(cfg, obs, nbins):
    """(fp, W, pair-file pattern) of the i3PCF of a shear observable: the fixed data-frame footprint and pixel weights
    of its pair geometry.  Weighted catalogues (DESY6, SGC, NGC; run_i3pcf.py): footprint = pixels with catalogue
    weight, W = summed catalogue weights.  statistics.i3pcf.footprint[obs] = {'n3_mask': NPZ} (BFD, user decision
    2026-12-08): footprint = union of the N >= 3 pixels (pix_<b>), W = galaxy counts N (n_gal_<b>), the weights of
    the count estimator's catalogue-level mean.  Per realisation, stored pixels with non-finite shear get weight 0."""
    from LSS_forward_model import i3pcf
    o, S = cfg['observables'][obs], cfg['statistics']['i3pcf']
    if obs not in S.get('pairs', {}):
        raise ValueError(f'i3pcf: no pair files configured for {obs} (statistics.i3pcf.pairs)')
    spec = S.get('footprint', {}).get(obs)
    if spec:
        z = np.load(resolve(spec['n3_mask']))
        pix = [z[f'pix_{b}'].astype(np.int64) for b in range(nbins)]
        fp = np.unique(np.concatenate(pix))
        W = np.zeros((nbins, fp.size), np.float32)
        for b in range(nbins):
            W[b, np.searchsorted(fp, pix[b])] = z[f'n_gal_{b}']
    elif o.get('catalogue'):
        cat = np.load(resolve(o['catalogue']), allow_pickle=True).item()
        fp, W = i3pcf.footprint_weights(cat, nbins)
    else:
        raise ValueError(f'i3pcf: no footprint for {obs} (catalogue or statistics.i3pcf.footprint)')
    return fp, W, str(resolve(i3pcf_pairs(S, obs)))


def i3pcf_inputs(mock, cfg, names, EB=None, frames=None):
    """Inputs of the i3PCF of one shear set, shared by the CPU wrapper and the GPU driver (mocks and observed data):
    observable, sparse bins (per-bin weighted mean removed if i3pcf_mean_subtraction; band-limited to
    i3pcf_bandlimit with ss.bandlimit_sparse, in the stored frame, then read back on the stored pixels; non-finite
    pixels keep weight 0 downstream), frame permutation src (None: stored in the data frame) and the e2 mirror flag.
    EB: per bin, the (E, B) alm of the same full-sky input map already computed for the mass maps (measure_gpu.py;
    only valid when the mass maps and the i3PCF remove the same mean), so the analysis is not repeated.  frames:
    a cache of frame permutations {(nside, rot): src} shared across calls (Fields.src)."""
    obs = {o for n in names for o in parse_field(n)[0]}
    if len(obs) != 1:
        raise ValueError('i3pcf: one shear observable per set')
    obs = obs.pop()
    o = cfg['observables'][obs]
    d = mock.data(obs)
    bins = [d[parse_field(n)[1]] for n in names]
    lim = cfg['maps'].get('max_nonfinite_fraction', 1e-3)
    for n, x in zip(names, bins):                     # same rejection rule as the mass maps (sparse_shear_input)
        bad = int(np.sum(~(np.isfinite(x['e1']) & np.isfinite(x['e2']))))
        if bad > lim * x['idx_'].size:
            raise ValueError(f'{n}: {bad} of {x["idx_"].size} stored pixels have non-finite shear (> {lim:g})')
    F = Fields(mock, cfg, '.', {})
    if frames is not None:
        F.src = frames
    if i3pcf_mean_subtraction(cfg):                   # same per-bin weighted mean removal as the mass maps
        bins = [dict(x) for x in bins]
        for n, x in zip(names, bins):
            mu = ss.weighted_mean_shear(x['e1'], x['e2'], F.mean_weights(obs, parse_field(n)[1], x, o['frame']))
            x['e1'], x['e2'] = x['e1'] - mu[0], x['e2'] - mu[1]     # non-finite pixels stay non-finite: weight 0
    band = i3pcf_bandlimit(cfg)
    if band:                                          # harmonic band limit of the spin-2 field (E and B), stored frame
        if cfg['maps']['nside'] != 1024:
            raise ValueError('i3pcf: band limit implemented for the NSIDE-1024 stored maps')
        bins = [ss.bandlimit_sparse(x, 1024, *band, EB=None if EB is None else EB[i]) for i, x in enumerate(bins)]
    elif EB is not None:
        raise ValueError('i3pcf_inputs: EB given but statistics.i3pcf.bandlimit is off')
    sim_frame = o['frame'] == 'simulation'
    src = F.frame(1024) if sim_frame else None
    return obs, bins, src, bool(sim_frame and ss.MIRROR[mock.r])


def measure_i3pcf(mock, cfg, names):
    """i3PCF of one shear set with the CPU-side wrapper i3pcf.I3PCF (pixpoint kernels; the historical estimator)."""
    from LSS_forward_model import i3pcf
    obs, bins, src, mirror = i3pcf_inputs(mock, cfg, names)
    if obs not in I3PCF_CACHE:
        fp, W, pairs = i3pcf_footprint(cfg, obs, len(names))
        I3PCF_CACHE[obs] = (fp, W, i3pcf.I3PCF(fp, len(names), pairs=pairs))
    fp, W, measure = I3PCF_CACHE[obs]
    g, w = i3pcf.footprint_shear(bins, fp, W, src=src, mirror=mirror)
    v = measure(g, w)
    return v, np.array([f'i3pcf|{obs}|{i}' for i in range(v.size)])


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sims', nargs='+')
    ap.add_argument('--config', default=str(HERE/'config/measure.json'))
    ap.add_argument('--models', nargs='+', default=['halo', 'nla'])
    ap.add_argument('--baryons', nargs='+', type=int, default=[0, 1])
    ap.add_argument('--rots', nargs='+', type=int, default=[0, 1, 2, 3])
    ap.add_argument('--sets', nargs='+')
    ap.add_argument('--stats', nargs='+', default=list(CPU_STATS),
                    help=f'{" ".join(CPU_STATS)}, i3pcf (GPU), {REFERENCE} (calibration pass, see build_reference.py)')
    ap.add_argument('--out')
    ap.add_argument('--scratch')
    ap.add_argument('--rerun', action='store_true')
    ap.add_argument('--worker', default=f'{os.environ.get("SLURM_PROCID", 0)}/{os.environ.get("SLURM_NTASKS", 1)}')
    ap.add_argument('--maps-dtype', help='override config maps.dtype (validation)')
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if args.maps_dtype:
        cfg['maps']['dtype'] = args.maps_dtype
    sets = args.sets or [k for k, v in cfg['sets'].items() if v.get('default', True)]   # opt-in sets need --sets
    bad = check_products(cfg, sets, args.stats)
    if bad:                            # fail fast instead of in every task
        sys.exit('configuration products (build them with build_reference.py from a --stats reference pass):\n  '
                 + '\n  '.join(bad))
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))    # Slurm time limit: run the finally clauses
    i, n = map(int, args.worker.split('/'))
    tasks = [(s, m, b, r) for s in args.sims for m in args.models for b in args.baryons for r in args.rots][i::n]
    version = code_version()
    log(f'worker {i}/{n}: {len(tasks)} tasks, sets {sets}, stats {args.stats}, scratch {scratch_root(args.scratch)}')
    failed = 0
    for s, m, b, r in tasks:
        try:
            run_task(Mock(s, m, b, r, cfg), cfg, sets, args.stats, args, version)
        except Exception:
            failed += 1
            log(f'FAILED {s} {m} b{b} r{r}\n{traceback.format_exc()}')
    log(f'worker {i}/{n} done, {failed} failed')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
