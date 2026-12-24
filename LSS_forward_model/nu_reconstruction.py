"""Phase-matched linear massive-neutrino lightcone of a CLASS-mode PKDGRAV3 (Gower St) run, rebuilt on the fly.

PKDGRAV3 in CLASS mode (bClass = 1) evolves cdm+b particles and treats the massive neutrinos as a linear species
realised with the SAME white noise as the initial conditions.  The noise depends only on iSeed (and bFixedAmpIC /
dFixedAmpPhasePI), not on the grid size, so the linear delta_nu lightcone of the run is reconstructed exactly (to
linear order, in the run's own N-body gauge) from control.par + the CLASS HDF5 file, without the N-body outputs:

    delta_X(k, a) = W(k) zeta(k) T_X(k, a)          W: PKDGRAV white noise of iSeed, zeta: primordial amplitude,
                                                     T_X: CLASS transfer function (N-body gauge)
    delta_nu      = sum_i rho_ncdm[i](a) T_ncdm[i] / sum_i rho_ncdm[i](a)  (all massive species, rho-weighted)

projected on the lightcone with the run's geometry (observer at a box corner, periodic replication, shell edges
and r^2 dr weighting of z_values.txt, field linear in a between the two shell-boundary epochs).

Validated pilot: /pscratch/sd/m/mgatti/nu_glass_corrections/nu_lightcone (README; KB fiber
weak-lensing/pipeline/linear-nu-lightcone-reconstruction).  The C sources in nu_reconstruction_src/ are the pilot's
compiled extract of PKDGRAV3 whitenoise.cxx (pkdnoise.cpp, line-by-line logic) + the unchanged RngStream.c, and the
trilinear ray projection (project.c).  They are compiled on first use (gcc/g++ -O3 -fopenmp) into
$LFM_NU_LIBDIR or nu_reconstruction_src/build.

Source references (PKDGRAV3 2025 copy /global/homes/m/mgatti/PKDGRAV3plus/pkdgrav3):
  noise whitenoise.cxx:22-130; IC field ic.cxx:411-428 (noise * csmDelta_m), lattice ic.cxx:860-866;
  zeta cosmo.c:1002-1014 (k in h/Mpc, pivot 0.05/Mpc); lightcone pkd.c:346-363, vec2pix_ring64 (pkd.c:2559).

Not applicable to transfer-function-mode runs (achTfFile: total-matter particles): simulation_convention() and
resolve_nu_lensing() decide the lensing source per run (production default 'auto').
"""
import ctypes
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent/'nu_reconstruction_src'
C_MPC_GYR = 306.6013937855506          # c in Mpc/Gyr (CONCEPT units of /background/H: 1/Gyr)
_LIBS = {}


def _libdir():
    d = Path(os.environ.get('LFM_NU_LIBDIR', SRC/'build'))
    d.mkdir(parents=True, exist_ok=True)
    return d


def build_libraries(force=False):
    """Compile libpkdnoise.so and libproject.so (idempotent; atomic rename so concurrent builders are safe)."""
    d = _libdir()
    out = {}
    extra_cflags = os.environ.get('LFM_CFLAGS', '').split()
    extra_cxxflags = os.environ.get('LFM_CXXFLAGS', os.environ.get('LFM_CFLAGS', '')).split()
    jobs = {'pkdnoise': (['g++', '-O3', '-fopenmp', '-fPIC', '-shared'] + extra_cxxflags +
                         ['-x', 'c++', str(SRC/'pkdnoise.cpp'),
                          '-x', 'c', str(SRC/'RngStream.c')], 'libpkdnoise.so'),
            'project': (['gcc', '-O3', '-fopenmp', '-fPIC', '-shared', '-std=gnu99'] + extra_cflags +
                        [str(SRC/'project.c')], 'libproject.so')}
    for name, (cmd, lib) in jobs.items():
        target = d/lib
        if force or not target.exists():
            tmp = d/f'.{lib}.{os.getpid()}'
            subprocess.run(cmd + ['-lm', '-o', str(tmp)], check=True)
            os.replace(tmp, target)
        out[name] = target
    return out


def _lib(name):
    if name not in _LIBS:
        lib = ctypes.CDLL(str(build_libraries()[name]))
        if name == 'pkdnoise':
            lib.fill_noise.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_int, ctypes.c_float, ctypes.c_int,
                                       ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        else:
            lib.project_shell.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_double,
                                          ctypes.c_long, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                          ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        _LIBS[name] = lib
    return _LIBS[name]


def read_control(path):
    """PKDGRAV control.par as a dict (python expressions evaluated with `math`)."""
    import math
    out = {}
    for line in open(path):
        line = line.split('#')[0].strip()
        m = re.match(r'(\w+)\s*=\s*(.+)', line)
        if m:
            k, v = m.group(1), m.group(2).strip()
            try:
                out[k] = eval(v, {'math': math})
            except Exception:
                out[k] = v.strip('"')
    return out


def white_noise(N, seed, bFixed=0, fPhase=0.0, incprec=0):
    """PKDGRAV3 white noise on an N^3 grid, numpy shape (N, N, N//2+1) indexed [z, y, x] (x half-complex)."""
    W = np.empty((N, N, N//2 + 1), dtype=np.complex64)
    _lib('pkdnoise').fill_noise(N, int(seed), int(bFixed), float(fPhase), int(incprec), W.ctypes.data, 0, N)
    return W


class ClassFile:
    """CLASS/CONCEPT HDF5 file of a PKDGRAV run: N-body-gauge transfer functions and background densities."""

    def __init__(self, path, As, ns, pivot=0.05):
        import h5py
        from scipy.integrate import cumulative_trapezoid
        with h5py.File(path, 'r') as f:
            self.attrs = dict(f['background'].attrs)
            self.h = float(self.attrs['h'])
            self.a = f['perturbations/a'][:]
            self.k = f['perturbations/k'][:]/self.h                        # h/Mpc
            self.delta = {n[6:]: f['perturbations/' + n][:] for n in f['perturbations'] if n.startswith('delta_')}
            bg = f['background']
            self.bg_a = bg['a'][:]
            self.rho = {n[4:]: bg[n][:] for n in bg if n.startswith('rho_')}
            self.H = bg['H'][:]
        self.As, self.ns, self.kp = As, ns, pivot/self.h
        la = np.log(self.bg_a)
        self.bg_chi = cumulative_trapezoid((C_MPC_GYR/(self.bg_a*self.H))[::-1], -la[::-1], initial=0)[::-1]  # Mpc
        self.ncdm = sorted(n for n in self.delta if n.startswith('ncdm['))
        self._spl = {}

    def zeta(self, k):
        return np.pi*np.sqrt(2*self.As)*k**-1.5*(k/self.kp)**(0.5*(self.ns - 1))

    def rho_of_a(self, sp, a):
        if sp == 'ncdm':
            return sum(self.rho_of_a(n, a) for n in self.ncdm)
        return np.exp(np.interp(np.log(a), np.log(self.bg_a), np.log(self.rho[sp])))

    def transfer(self, species, a, k):
        """T_X(k [h/Mpc], a); 'ncdm' = rho-weighted sum over every massive species ncdm[i]."""
        from scipy.interpolate import RectBivariateSpline
        if species == 'ncdm':
            rhos = np.array([self.rho_of_a(n, a) for n in self.ncdm])
            return sum(r*self.transfer(n, a, k) for r, n in zip(rhos, self.ncdm))/rhos.sum()
        if species not in self._spl:
            self._spl[species] = RectBivariateSpline(np.log(self.a), np.log(self.k), self.delta[species], kx=3, ky=3)
        lk = np.clip(np.log(k), np.log(self.k[0]), np.log(self.k[-1]))
        return self._spl[species](np.log(a), lk, grid=True)[0]

    def a_of_chi(self, chi_mpc):
        return np.interp(chi_mpc, self.bg_chi[::-1], self.bg_a[::-1])

    def chi_of_a(self, a):
        """comoving distance [Mpc] of the CLASS background."""
        return np.interp(np.log(a), np.log(self.bg_a), self.bg_chi)

    def nu_over_cb(self, a, k):
        """Linear delta_nu / delta_cb = T_ncdm(k, a) / T_cdm+b(k, a) (all massive species, rho-weighted), k in h/Mpc."""
        return self.transfer('ncdm', a, k)/self.transfer('cdm+b', a, k)


# ---------------------------------------------------------------------------------------------------------------------
# Simulation convention and the neutrino lensing source of a run (production default: 'auto')

def simulation_convention(sim):
    """('CLASS' | 'TF', reason) of a PKDGRAV run from its control.par.
    CLASS: bClass = 1 with achClassFilename (CLASS/CONCEPT HDF5; cdm+b particles, massive nu linear, N-body gauge).
    TF   : a transfer-function file (achTfFile) and no bClass = 1 (total-matter particles, dOmega0 = Omega_m).
    Raises FileNotFoundError without control.par and ValueError if neither convention is recognised."""
    par = Path(sim)/'control.par'
    if not par.exists():
        raise FileNotFoundError(f'{par} needed to decide the simulation convention (neutrino lensing source)')
    txt = par.read_text()
    code = '\n'.join(line.split('#')[0] for line in txt.splitlines())
    if re.search(r'^\s*bClass\s*=\s*1\b', code, re.M) and re.search(r'^\s*achClassFilename\s*=', code, re.M):
        return 'CLASS', 'control.par: bClass = 1 + achClassFilename'
    if re.search(r'^\s*achTfFile\s*=', code, re.M):
        return 'TF', 'control.par: achTfFile (transfer-function run, total-matter particles)'
    raise ValueError(f'{par}: neither bClass = 1 + achClassFilename nor achTfFile; convention unknown')


def reconstruction_inputs(sim):
    """(ok, reason): can the linear-nu lightcone of this CLASS-mode run be reconstructed (cheap checks, no FFT)?"""
    import h5py
    sim = Path(sim)
    try:
        cp = read_control(sim/'control.par')
    except OSError as e:
        return False, f'control.par unreadable ({e})'
    for k in ('iSeed', 'dBoxSize', 'nGrid', 'dNormalization', 'dSpectral', 'achClassFilename'):
        if k not in cp:
            return False, f'control.par lacks {k}'
    if int(cp.get('bFixedAmpIC', 0)):
        return False, 'bFixedAmpIC = 1 (fixed-amplitude ICs: not validated for the reconstruction)'
    if float(cp.get('dRunning', 0.0)) != 0.0:
        return False, 'dRunning != 0 (not implemented)'
    if not (sim/'z_values.txt').exists():
        return False, 'z_values.txt missing'
    cf = sim/str(cp['achClassFilename'])
    if not cf.exists():
        return False, f'CLASS file {cf} missing'
    try:
        with h5py.File(cf, 'r') as f:
            pert, bg = f['perturbations'], f['background']
            ncdm = [n for n in pert if n.startswith('delta_ncdm[')]
            if not ncdm:
                return False, f'{cf.name}: no perturbations/delta_ncdm[i]'
            miss = [f'perturbations/{n}' for n in ('delta_cdm+b', 'a', 'k') if n not in pert]
            miss += [f'background/{n}' for n in ['a', 'H', 'rho_crit'] + [f'rho_{n[6:]}' for n in ncdm] if n not in bg]
            if miss:
                return False, f'{cf.name}: missing {miss}'
            if not all(f'Omega_{n[6:]}' in bg.attrs for n in ncdm) or 'Omega_cdm+b' not in bg.attrs:
                return False, f'{cf.name}: background attrs lack Omega_cdm+b / Omega_ncdm[i]'
    except OSError as e:
        return False, f'{cf.name} unreadable ({e})'
    return True, f'iSeed {int(cp["iSeed"])}, {cf.name}, {len(ncdm)} ncdm species'


NU_LENSING_REQUESTS = ('auto', 'omega_m', 'cb', 'cb_recnu', 'cb_linnu')


def resolve_nu_lensing(sim, requested='auto'):
    """Lensing-source mode actually used for SIM and why.

    auto (production default): TF runs -> 'omega_m' (the total-matter particles are the full source; never the CLASS
    correction); CLASS runs -> 'cb_recnu' when reconstruction_inputs() passes, else 'cb' (Omega_cb-only fallback,
    flagged).  Explicit requests are honoured, except that a CLASS-type request on a TF run is an error.
    Returns (mode, info) with info = dict(requested, mode, convention, convention_reason, fallback, reason)."""
    if requested not in NU_LENSING_REQUESTS:
        raise ValueError(f'nu lensing request must be one of {NU_LENSING_REQUESTS}, not {requested!r}')
    conv, why = simulation_convention(sim)
    info = dict(requested=requested, convention=conv, convention_reason=why, fallback=False)
    if conv == 'TF':
        if requested not in ('auto', 'omega_m'):
            raise RuntimeError(f'{sim}: --nu-lensing {requested} applies only to CLASS-mode (cdm+b particle) runs; this '
                               'run uses a transfer-function file (total-matter particles), for which omega_m is the '
                               'consistent source')
        return 'omega_m', dict(info, mode='omega_m', reason='TF run: total-matter source')
    if requested != 'auto':
        return requested, dict(info, mode=requested, reason='explicit request')
    ok, rwhy = reconstruction_inputs(sim)
    if ok:
        return 'cb_recnu', dict(info, mode='cb_recnu', reason=f'CLASS run, reconstruction inputs present ({rwhy})')
    return 'cb', dict(info, mode='cb', fallback=True,
                      reason=f'CLASS run without reconstruction inputs ({rwhy}): Omega_cb-only fallback (no nu term)')


def _kgrid(N):
    i = np.fft.fftfreq(N, 1.0/N)
    i[N//2] = N//2                     # PKDGRAV fwrap: (-Nyq, Nyq]
    return i, i, np.arange(N//2 + 1, dtype=np.float64)


try:
    import numba as _nb

    @_nb.njit(parallel=True, cache=False)
    def _fill(C, W, pre, idx, w, T):
        for i in _nb.prange(C.shape[0]):
            for j in range(C.shape[1]):
                for k in range(C.shape[2]):
                    ii = idx[i, j, k]
                    t = T[ii]*(1.0 - w[i, j, k]) + T[ii + 1]*w[i, j, k]
                    C[i, j, k] = W[i, j, k]*np.float32(pre[i, j, k]*t)
except ImportError:                    # pragma: no cover
    _fill = None


class FieldMaker:
    """Linear fields with the PKDGRAV phases of iSeed on an N^3 grid (box L Mpc/h), trilinear window deconvolved.
    Same mathematics as the pilot's nulc.FieldMakerFast (numba kernel; numpy fallback)."""

    def __init__(self, cls, L, N, seed, bFixed=0, fPhase=0.0, incprec=0, ntab=4000):
        self.cls, self.L, self.N = cls, L, N
        t0 = time.time()
        self.W = white_noise(N, seed, bFixed, fPhase, incprec)
        self.t_noise = time.time() - t0
        iz, iy, ix = _kgrid(N)
        nyq = N//2
        kmag = np.sqrt(iz[:, None, None]**2 + iy[None, :, None]**2 + ix[None, None, :]**2)
        # the Nyquist planes are not shared with the IC grid (zeroed), DC = 0
        mask = (np.abs(iz)[:, None, None] < nyq) & (np.abs(iy)[None, :, None] < nyq) & (ix[None, None, :] < nyq)
        mask &= kmag > 0
        kmag *= 2*np.pi/L
        kmag[~mask] = 2*np.pi/L
        pre = cls.zeta(kmag)/L**1.5
        s = lambda v: np.sinc(v/N)
        pre /= (s(iz)[:, None, None]*s(iy)[None, :, None]*s(ix)[None, None, :])**2
        pre[~mask] = 0.0
        self.pre = pre.astype(np.float32)
        del pre
        kmin, kmax = 2*np.pi/L*0.999, 2*np.pi/L*np.sqrt(3)*nyq*1.001
        self.lk_tab = np.linspace(np.log(kmin), np.log(kmax), ntab)
        u = (np.log(kmag) - self.lk_tab[0])/(self.lk_tab[1] - self.lk_tab[0])
        del kmag
        idx = np.clip(np.floor(u), 0, ntab - 2)
        self.w = (u - idx).astype(np.float32)
        self.idx = idx.astype(np.int32)
        del u, idx, mask
        self.C = np.empty_like(self.W)

    def field(self, species, a):
        import scipy.fft
        T = np.ascontiguousarray(self.cls.transfer(species, a, np.exp(self.lk_tab)), dtype=np.float64)
        if _fill is not None:
            _fill(self.C, self.W, self.pre, self.idx, self.w, T)
        else:
            t = T[self.idx]*(1.0 - self.w) + T[self.idx + 1]*self.w
            self.C[...] = self.W*(self.pre*t).astype(np.float32)
        F = scipy.fft.irfftn(self.C, s=(self.N,)*3, axes=(0, 1, 2), workers=int(os.environ.get('OMP_NUM_THREADS', '2')))
        F *= float(self.N)**3
        return np.ascontiguousarray(F, dtype=np.float32)


def shells_from_zvalues(path):
    """z_values.txt columns: step, z_far, z_near, ..., cmd_far, cmd_near [Mpc/h], ..., rb_far, rb_near [box units]."""
    d = np.genfromtxt(path, delimiter=',', skip_header=1)
    return dict(step=d[:, 0].astype(int), z_far=d[:, 1], z_near=d[:, 2], cmd_far=d[:, 4], cmd_near=d[:, 5],
                rb_far=d[:, 7], rb_near=d[:, 8])


def _project(F0, F1, N, shift, vec, r_box, w, t):
    out = np.empty(vec.shape[0], dtype=np.float64)
    r_box, w, t = (np.ascontiguousarray(x, dtype=np.float64) for x in (r_box, w, t))
    _lib('project').project_shell(F0.ctypes.data, F1.ctypes.data, N, shift, vec.shape[0], vec.ctypes.data,
                                  len(r_box), r_box.ctypes.data, w.ctypes.data, t.ctypes.data, out.ctypes.data)
    return out


def lightcone(fm, species, zshells, steps, nside, ic_ngrid, dr_box):
    """r^2-weighted shell averages of the linear field SPECIES for each lightcone step in STEPS (HEALPix RING pixel
    centres at NSIDE, simulation frame).  Returns (array (len(steps), npix) float32, timing dict)."""
    import healpy as hp
    npix = hp.nside2npix(nside)
    vec = np.ascontiguousarray(np.array(hp.pix2vec(nside, np.arange(npix))).T, dtype=np.float64)
    shift = 0.5/ic_ngrid
    out = np.zeros((len(steps), npix), dtype=np.float32)
    cache, tim = {}, dict(field=0.0, proj=0.0)
    Lmpc = fm.L/fm.cls.h
    for j, st in enumerate(steps):
        i = int(np.where(zshells['step'] == st)[0][0])
        rn, rf = zshells['rb_near'][i], zshells['rb_far'][i]
        an, af = 1/(1 + zshells['z_near'][i]), 1/(1 + zshells['z_far'][i])
        ns = max(2, int(np.ceil((rf - rn)/dr_box)))
        edges = np.linspace(rn, rf, ns + 1)
        r = 0.5*(edges[1:] + edges[:-1])
        w = (edges[1:]**3 - edges[:-1]**3)/3.0
        t = (fm.cls.a_of_chi(r*Lmpc) - an)/(af - an)
        for key in list(cache):
            if key not in (round(an, 12), round(af, 12)):
                del cache[key]
        for a in (an, af):
            if round(a, 12) not in cache:
                t0 = time.time()
                cache[round(a, 12)] = fm.field(species, a)
                tim['field'] += time.time() - t0
        t0 = time.time()
        out[j] = _project(cache[round(an, 12)], cache[round(af, 12)], fm.N, shift, vec, r, w, t)
        tim['proj'] += time.time() - t0
    return out, tim


class LinearNeutrinoLightcone:
    """Reconstructed linear delta_nu of a CLASS-mode PKDGRAV run on the lightcone shells STEPS, kept in RAM as
    harmonic coefficients (lmax = 3 nside - 1) for upsampling to any analysis NSIDE.

    Parameters
    ----------
    sim : path of the simulation directory (control.par, the CLASS file it names, z_values.txt)
    steps : lightcone steps to reconstruct (those whose shells carry simulation particles)
    grid : FFT grid of the reconstruction (validated: 128^3 already < 1e-4 of the reference; default 256)
    nside : NSIDE of the ray-traced maps (default 256; delta_nu has no power beyond k ~ 0.1 h/Mpc)
    dr : radial sampling step in Mpc/h (default 4)
    omega_m_norm : Omega_m of the lensing prefactor; f_nu(a) = rho_nu(a) a^3 / (rho_crit,0 omega_m_norm).
        None: the CLASS total Omega_cdm+b + sum Omega_ncdm.
    """

    def __init__(self, sim, steps, grid=256, nside=256, dr=4.0, omega_m_norm=None, species='ncdm', isolate=False):
        """isolate=True: compute in a fresh `python -m LSS_forward_model.nu_reconstruction` subprocess (exchange through
        a temporary .npz) so that the OpenMP / numba / pocketfft thread pools of the reconstruction never live in the
        calling process: make_mocks forks worker pools afterwards (fork after OpenMP deadlocks libgomp)."""
        if isolate:
            self._from_subprocess(sim, steps, grid, nside, dr, omega_m_norm, species)
            return
        import healpy as hp
        t_all = time.time()
        sim = Path(sim)
        cp = read_control(sim/'control.par')
        if not (int(cp.get('bClass', 0)) == 1 and 'achClassFilename' in cp):
            raise ValueError(f'{sim}: not a CLASS-mode PKDGRAV run (bClass != 1 or no achClassFilename)')
        self.seed = int(cp['iSeed'])
        self.bFixed, self.fPhase = int(cp.get('bFixedAmpIC', 0)), float(cp.get('dFixedAmpPhasePI', 0.0))
        if self.bFixed:      # the fixed-amplitude path (and its phase convention) was not validated in the pilot
            raise NotImplementedError(f'{sim}: bFixedAmpIC = 1 runs are not validated for the reconstruction')
        self.box, self.ic_ngrid = float(cp['dBoxSize']), int(cp['nGrid'])
        self.class_file = str(sim/cp['achClassFilename'])
        cls = ClassFile(self.class_file, float(cp['dNormalization']), float(cp['dSpectral']),
                        float(cp.get('dPivot', 0.05)))
        if float(cp.get('dRunning', 0.0)) != 0.0:
            raise NotImplementedError('dRunning != 0')
        self.cls = cls
        a = cls.attrs
        self.omega_cb = float(a['Omega_cdm+b'])
        self.omega_ncdm = {n: float(a[f'Omega_{n}']) for n in cls.ncdm}
        self.omega_m_class = self.omega_cb + sum(self.omega_ncdm.values())
        self.omega_m_norm = float(omega_m_norm) if omega_m_norm is not None else self.omega_m_class
        self.f_cb = self.omega_cb/self.omega_m_norm
        self.grid, self.nside, self.dr, self.species = int(grid), int(nside), float(dr), species
        self.lmax = 3*self.nside - 1
        zsh = shells_from_zvalues(sim/'z_values.txt')
        self.steps = [int(s) for s in steps]
        t0 = time.time()
        fm = FieldMaker(cls, self.box, self.grid, self.seed, self.bFixed, self.fPhase)
        t_setup = time.time() - t0
        maps, tim = lightcone(fm, species, zsh, self.steps, self.nside, self.ic_ngrid, self.dr/self.box)
        t_noise = fm.t_noise
        del fm
        t0 = time.time()
        rho_m0 = self.omega_m_norm*cls.rho_of_a('crit', 1.0)
        self.f_nu, self.alm, self.z_mid = {}, {}, {}
        for j, st in enumerate(self.steps):
            i = int(np.where(zsh['step'] == st)[0][0])
            zm = 0.5*(zsh['z_near'][i] + zsh['z_far'][i])
            am = 1/(1 + zm)
            self.f_nu[st] = float(cls.rho_of_a(species, am)*am**3/rho_m0)
            self.z_mid[st] = float(zm)
            self.alm[st] = hp.map2alm(maps[j].astype(np.float64), lmax=self.lmax, iter=1).astype(np.complex128)
        del maps
        self.timing = dict(noise=t_noise, setup=t_setup,
                           fields=tim['field'], projection=tim['proj'], alm=time.time() - t0,
                           total=time.time() - t_all)
        self.meta = dict(seed=self.seed, bFixed=self.bFixed, fPhase=self.fPhase, box=self.box, ic_ngrid=self.ic_ngrid,
                         class_file=self.class_file, ncdm=self.omega_ncdm, omega_cb=self.omega_cb,
                         omega_m_class=self.omega_m_class, omega_m_norm=self.omega_m_norm, f_cb=self.f_cb,
                         grid=self.grid, nside=self.nside, dr=self.dr, lmax=self.lmax, species=species,
                         steps=self.steps, f_nu={int(k): v for k, v in self.f_nu.items()},
                         timing=self.timing)

    def map(self, step, nside):
        """f_nu(a) delta_nu of STEP at NSIDE (harmonic upsampling, ell <= lmax; point-sampled rays: no pixwin)."""
        import healpy as hp
        return self.f_nu[step]*hp.alm2map(self.alm[step], nside, lmax=self.lmax)

    def weighted_alm(self, weights):
        """sum_step w_step f_nu(step) alm(step), WEIGHTS {step: w}: e.g. the Born kappa_nu of a set of shells."""
        out = np.zeros_like(next(iter(self.alm.values())))
        for st, w in weights.items():
            if st in self.alm:
                out += (w*self.f_nu[st])*self.alm[st]
        return out

    def _from_subprocess(self, sim, steps, grid, nside, dr, omega_m_norm, species):
        import json, sys, tempfile
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix='nurec_') as tmp:
            out = Path(tmp)/'rec.npz'
            cmd = [sys.executable, '-m', 'LSS_forward_model.nu_reconstruction', str(sim), str(out), '--steps',
                   ','.join(str(int(s)) for s in steps), '--grid', str(grid), '--nside', str(nside), '--dr', str(dr),
                   '--species', species] + ([] if omega_m_norm is None else ['--omega-m-norm', repr(float(omega_m_norm))])
            env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]) +
                       (os.pathsep + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else ''))
            subprocess.run(cmd, check=True, env=env)
            z = np.load(out)
            meta = json.loads(str(z['meta']))
            self.alm = {int(st): z[f'alm_{int(st)}'] for st in meta['steps']}
        self.meta = meta
        self.steps = [int(s) for s in meta['steps']]
        self.f_nu = {int(k): float(v) for k, v in meta['f_nu'].items()}
        for k in ('seed', 'bFixed', 'fPhase', 'box', 'ic_ngrid', 'class_file', 'omega_cb', 'omega_m_class', 'omega_m_norm',
                  'f_cb', 'grid', 'nside', 'dr', 'lmax', 'species'):
            setattr(self, k, meta[k])
        self.omega_ncdm = meta['ncdm']
        self.timing = dict(meta['timing'], subprocess_wall=time.time() - t0)
        self.meta['timing'] = self.timing


def _main():
    import argparse, json, resource
    ap = argparse.ArgumentParser(description='reconstruct the linear-nu lightcone of a CLASS-mode run into an .npz')
    ap.add_argument('sim'); ap.add_argument('out')
    ap.add_argument('--steps', required=True); ap.add_argument('--grid', type=int, default=256)
    ap.add_argument('--nside', type=int, default=256); ap.add_argument('--dr', type=float, default=4.0)
    ap.add_argument('--species', default='ncdm'); ap.add_argument('--omega-m-norm', type=float)
    a = ap.parse_args()
    rec = LinearNeutrinoLightcone(a.sim, [int(s) for s in a.steps.split(',')], a.grid, a.nside, a.dr, a.omega_m_norm,
                                  a.species)
    meta = dict(rec.meta, maxrss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    rec.timing['maxrss_gb'] = meta['maxrss_gb']
    meta['timing'] = rec.timing
    np.savez(a.out, meta=json.dumps(meta, default=float), **{f'alm_{st}': v for st, v in rec.alm.items()})


if __name__ == '__main__':
    _main()
