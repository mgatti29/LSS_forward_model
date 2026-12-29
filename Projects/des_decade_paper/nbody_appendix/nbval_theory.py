#!/usr/bin/env python3
"""Independent theory for the N-body accuracy appendix (replaces LSS_forward_model.theory.LimberTheory for validation).

No silent fallback: every backend checks its validated parameter domain and raises, and every extrapolation outside
the calibrated (k, z) range is explicit, selectable and reported as a fraction of the C_ell integrand.

Matter power (k in h/Mpc, P in (Mpc/h)^3, TOTAL matter incl. massive neutrinos, which is the lensing source of the
production prescriptions: TF runs total-matter particles; CLASS runs f_cb delta_cb + f_nu delta_nu^lin):
  'hm2020' CAMB HMcode-2020 (halofit_version='mead2020'), total matter.
  'ee2'    EuclidEmulator2 1.4.3 (PyEuclidEmulator, called directly).  The EE2 boost is defined for the cold matter
           (CDM+baryons; Knabenhans+21 Eq. 16, Sec. 3.3), so
               P_m = f_cb^2 B P_cb,lin + 2 f_cb f_nu P_cb,nu,lin + f_nu^2 P_nu,lin      (linear neutrinos)
           Calibrated: 8.73e-3 <= k <= 9.41 h/Mpc, z <= 3 (paper; the wrapper allows 10).  Box: Table 2 (wa used
           only < 0.5 in training, so wa <= 0.5 is required here).
  'goku'   GokuNEmu 0.3.0 (variant W = Goku-W wide box), P_m total matter directly (verified: its linear emulator and
           low-k output match CAMB delta_tot, not delta_cb, at Sum m_nu = 0.5 eV; goku_convention_test.json).
           Calibrated: its output k grid, z <= 3.
Extrapolation above the calibrated k_max (`kext`):
  'const'  boost (EE2) or P/P_hm2020 ratio (Goku) held at its k_max value (EE2 wrapper default)
  'hm'     ratio-matched HMcode-2020 shape: B(k) = B(k_max) B_hm(k)/B_hm(k_max)
  'zero'   P = 0 above k_max (gives the fraction of C_ell from k > k_max)
Below k_min: boost 1 (EE2) / ratio-matched HMcode (Goku).  Above z = 3: P = P_hm2020 x [P_emu/P_hm](k, z=3) (flagged).

Limber (first order, k = (l + 1/2)/chi, flat, Mpc/h units):
  continuous   C_l = int dchi W_a W_b / chi^2 P(k, z),  W = 3/2 Om (H0/c)^2 chi/a int n(chi') (chi'-chi)/chi'
  shell layout C_l = sum_j A_aj A_bj int_shell_j dchi q_j^2/chi^2 P, q_j = chi^2 / int_shell chi^2 dchi
               (A: Born coefficients of the GLASS run, kappa_b = sum_j A_bj delta_j; delta_j the volume-weighted
               shell overdensity of the particle counts / mass maps; non-overlapping shells -> no shell cross terms)
  shot noise   N_l = sum_j A_aj A_bj 4 pi / N_j, N_j = expected particles in shell j (mean density x volume)
Map-level products: x pixwin(1024)^2, zero above l = 2048 (production harmonic downgrade).
"""
import json
import re
import warnings
from pathlib import Path

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nbval_config as C                                                               # noqa: E402
from nbval_conventions import EE2_BOX, EE2_K, EMU_ZMAX, PGRID, LIMBER_NSUB, GOKU_NEFF  # noqa: E402

C_KMS = 299792.458
_GOKU_LIM = {}


def goku_python():
    return C.need(C.load(), 'goku_python')


def goku_limits(variant='W'):
    """Parameter box of GokuNEmu-<variant> as shipped with the installed package (input_limits-<variant>.txt):
    rows Om, Ob, h, As, ns, w0, wa, mnu, Neff, alphas; columns (lo, hi)."""
    if variant not in _GOKU_LIM:
        import subprocess
        o = subprocess.run([goku_python(), '-I', str(Path(__file__).with_name('goku_worker.py')), '--limits', variant],
                           check=True, capture_output=True, text=True, env={'PYTHONNOUSERSITE': '1'})
        _GOKU_LIM[variant] = np.array(json.loads(o.stdout.strip().splitlines()[-1]), float)
    return _GOKU_LIM[variant]


class DomainError(ValueError):
    pass


# ------------------------------------------------------------------------------------------------------- cosmology
def nu_species_from_class(class_file):
    """(masses [eV] per massive species incl. degeneracy, description) from a CLASS hdf5 background (Omega_ncdm[i])."""
    import h5py
    with h5py.File(class_file, 'r') as f:
        at = f['background'].attrs
        h = float(at['h'])
        om = [float(at[k]) for k in sorted(a for a in at if a.startswith('Omega_ncdm['))]
    return [o*h*h*93.14 for o in om], h


def cosmo_from_sim(sim):
    """Cosmology of a PKDGRAV run (control.par + CLASS file + class-param _mnu list when present)."""
    sim = Path(sim)
    cp = (sim/'control.par').read_text()
    cf = re.search(r'achClassFilename\s*=\s*"?([^"\s#]+)', cp)
    tf = re.search(r'^\s*achTfFile', cp, re.M)
    As = float(re.search(r'dNormalization\s*=\s*([0-9.eE+-]+)', cp).group(1))
    ns = float(re.search(r'dSpectral\s*=\s*([0-9.eE+-]+)', cp).group(1))
    if cf is None or tf:
        return _cosmo_tf(sim, As, ns)
    import h5py
    with h5py.File(sim/cf.group(1).lstrip('./'), 'r') as f:
        at = f['background'].attrs
        h, Ob, Ocb = float(at['h']), float(at['Omega_b']), float(at['Omega_cdm+b'])
        w0, wa = float(at.get('w_0', -1.0)), float(at.get('w_a', 0.0))
        onu = [float(at[k]) for k in sorted(a for a in at if a.startswith('Omega_ncdm['))]
    mnu_list = None
    cpf = sorted(sim.glob('class-param*'))
    if cpf:
        m = re.search(r'_m\S*\s*=\s*\[([^\]]*)\]', cpf[0].read_text())
        if m:
            mnu_list = [float(x) for x in m.group(1).split(',') if x.strip()]
    Onu = sum(onu)
    msum = Onu*h*h*93.14
    if mnu_list is not None:
        nu = dict(masses=mnu_list)
    elif len(onu) == 3:
        nu = dict(sum=msum, hierarchy='normal')
    else:
        nu = dict(sum=msum, hierarchy='degenerate', n_massive=3)
    return dict(h=h, Omega_b=Ob, Omega_cb=Ocb, Omega_nu=Onu, Omega_m=Ocb + Onu, As=As, n_s=ns, w0=w0, wa=wa,
                m_nu=msum, nu=nu, convention='CLASS' if not tf else 'TF')


def _cosmo_tf(sim, As, ns):
    """Transfer-function (TF) run: cosmology from nbodykit_cosmology.txt (as LSS_forward_model.cosmology.read_sims_params),
    neutrinos as declared there (m_ncdm list, N_ur when given; else degenerate 3-species split of the sum)."""
    import ast
    par = {}
    for line in (Path(sim)/'nbodykit_cosmology.txt').read_text().splitlines():
        if '=' not in line:
            continue
        k, v = [x.strip() for x in line.split('=', 1)]
        try:
            v = ast.literal_eval(v.strip("'")) if v.lstrip("'").startswith('[') else float(v)
        except Exception:
            pass
        par[k] = v
    h = float(par['h'])
    m = par.get('m_ncdm', [0.0])
    m = [float(x) for x in (m if isinstance(m, (list, tuple)) else [m])]
    Onu = sum(m)/(93.14*h*h)
    Ob = float(par['Omega_b'])
    Om = float(par.get('Omega0_m', par.get('Omega_m', np.nan)))
    if not np.isfinite(Om):
        Om = Ob + float(par['Omega_cdm']) + Onu
    nu = dict(masses=m, n_ur=float(par['N_ur'])) if 'N_ur' in par else dict(sum=sum(m), hierarchy='degenerate',
                                                                          n_massive=3)
    # TF runs are normalised to control.par dSigma8: A_s as rescaled by the production reader (CAMB sigma8 = dSigma8)
    C.setup_paths(C.load())
    from LSS_forward_model.cosmology import read_sims_params
    sp = read_sims_params(str(sim))[0]
    As = float(sp['As'])
    return dict(h=h, Omega_b=Ob, Omega_cb=Om - Onu, Omega_nu=Onu, Omega_m=Om, As=As, n_s=ns, sigma8_sim=sp['sigma_8'],
                w0=float(par.get('w0_fld', -1.0)), wa=float(par.get('wa_fld', 0.0)), m_nu=sum(m), nu=nu,
                convention='TF', tf_params={k: v for k, v in par.items() if isinstance(v, (int, float, str, list))})


def flamingo_cosmo():
    """FLAMINGO D3A (Schaye+23): 1 massive nu 0.06 eV + N_ur 2.0308 (SWIFT yml; hw_adapter)."""
    h, Ob, mnu = 0.681, 0.0486, 0.06
    Onu = mnu/(93.14*h*h)
    return dict(h=h, Omega_b=Ob, Omega_cb=0.306 - Onu, Omega_nu=Onu, Omega_m=0.306, As=2.099e-9, n_s=0.967, w0=-1.0,
                wa=0.0, m_nu=mnu, nu=dict(masses=[0.06], n_ur=2.0308), convention='FLAMINGO')


def flagship_cosmo():
    h = 0.67
    Onu = 0.00140343
    return dict(h=h, Omega_b=0.049, Omega_cb=0.319 - Onu, Omega_nu=Onu, Omega_m=0.319, As=2.1e-9, n_s=0.96, w0=-1.0,
                wa=0.0, m_nu=Onu*h*h*93.14, nu=dict(sum=Onu*h*h*93.14, hierarchy='normal'), convention='Flagship')


def camb_params(c, kmax=100., zs=None):
    import camb
    p = camb.CAMBparams()
    nu = c['nu']
    Onu = c['Omega_nu']
    kw = dict(H0=100*c['h'], ombh2=c['Omega_b']*c['h']**2, omch2=(c['Omega_cb'] - c['Omega_b'])*c['h']**2, tau=0.06)
    if Onu <= 1e-4:                                   # e.g. TNG twin: no massive neutrino
        p.set_cosmology(mnu=0.0, num_massive_neutrinos=0, nnu=3.046, **kw)
    elif 'masses' in nu:
        ms = [m for m in nu['masses'] if m > 0]
        if nu.get('n_ur') is not None:                # FLAMINGO: 1 massive + N_ur
            p.set_cosmology(mnu=sum(ms), num_massive_neutrinos=len(ms), nnu=nu['n_ur'] + len(ms)*1.0, **kw)
        elif len(set(ms)) == 1:
            p.set_cosmology(mnu=sum(ms), num_massive_neutrinos=len(ms), nnu=3.046, **kw)
        else:
            p.set_cosmology(mnu=sum(ms), neutrino_hierarchy='normal', nnu=3.046, **kw)
    elif nu.get('hierarchy') == 'normal':
        p.set_cosmology(mnu=nu['sum'], neutrino_hierarchy='normal', nnu=3.046, **kw)
    else:
        p.set_cosmology(mnu=nu['sum'], num_massive_neutrinos=nu.get('n_massive', 3), nnu=3.046, **kw)
    p.InitPower.set_params(As=c['As'], ns=c['n_s'])
    if c['w0'] != -1 or c['wa'] != 0:
        p.set_dark_energy(w=c['w0'], wa=c['wa'], dark_energy_model='ppf')
    p.set_matter_power(redshifts=list(zs) if zs is not None else [0.], kmax=kmax, nonlinear=False)
    p.WantTransfer = True
    return p


# ------------------------------------------------------------------------------------------------------- P(k, z)
class PowerGrid:
    """Linear (tot, cb, cb x nu, nu) and HMcode-2020 total P on a (z, k) grid of one cosmology."""

    def __init__(self, c, zmax=PGRID['zmax'], nz=PGRID['nz'], kmin=PGRID['kmin'], kmax=PGRID['kmax'], nk=PGRID['nk']):
        import camb
        self.c = c
        self.z = np.linspace(0., zmax, nz)
        self.k = np.geomspace(kmin, kmax, nk)
        p = camb_params(c, kmax=kmax*1.2, zs=self.z[::-1])
        self.pars = p
        self.res = camb.get_results(p)
        self.Omega_m_camb = float(p.omegam)
        self.f_nu = float(p.omnuh2)/(p.H0/100.)**2/self.Omega_m_camb
        self.f_cb = 1. - self.f_nu
        lin = {}
        for name, (v1, v2) in dict(tot=('delta_tot', 'delta_tot'), cb=('delta_nonu', 'delta_nonu'),
                                   cbnu=('delta_nonu', 'delta_nu'), nu=('delta_nu', 'delta_nu')).items():
            if self.f_nu == 0 and name in ('cbnu', 'nu'):
                lin[name] = np.zeros((nz, nk)); continue
            I = camb.get_matter_power_interpolator(p, nonlinear=False, hubble_units=True, k_hunit=True, kmax=kmax*1.2,
                                                   zmax=zmax + 0.1, var1=v1, var2=v2)
            lin[name] = I.P(self.z, self.k)
        self.lin = lin
        ph = p.copy()
        ph.NonLinear = camb.model.NonLinear_both
        ph.NonLinearModel.set_params(halofit_version='mead2020')
        I = camb.get_matter_power_interpolator(ph, nonlinear=True, hubble_units=True, k_hunit=True, kmax=kmax*1.2,
                                               zmax=zmax + 0.1, var1='delta_tot', var2='delta_tot')
        self.hm = I.P(self.z, self.k)
        self.chi = self.res.comoving_radial_distance(self.z)*c['h']          # Mpc/h

    # -------------------------------------------------------------------------------- backends
    def p_hm2020(self):
        return self.hm, dict(backend='hm2020')

    def _boost_hm(self):
        return self.hm/self.lin['tot']

    def p_ee2(self, kext='const'):
        c = self.c
        vals = dict(Omega_b=c['Omega_b'], Omega_m=c['Omega_m'], m_nu=c['m_nu'], n_s=c['n_s'], h=c['h'], w0=c['w0'],
                    wa=c['wa'], As=c['As'])
        bad = {k: v for k, v in vals.items() if not (EE2_BOX[k][0] <= v <= EE2_BOX[k][1])}
        if bad:
            raise DomainError(f'EE2: outside the validated box: {bad}')
        import euclidemu2
        emu = euclidemu2.PyEuclidEmulator()
        zin = self.z[self.z <= EMU_ZMAX]
        kin = self.k[(self.k >= EE2_K[0]) & (self.k <= EE2_K[1])]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            par = dict(As=c['As'], ns=c['n_s'], Omb=c['Omega_b'], Omm=c['Omega_m'], h=c['h'], mnu=c['m_nu'],
                       w=c['w0'], wa=c['wa'])
            _, b = emu.get_boost(par, zin, kin)
        Bin = np.array([np.asarray(b[i], float) for i in range(len(zin))])            # (nz_in, nk_in)
        B = np.ones((len(self.z), len(self.k)))
        ik = np.searchsorted(self.k, kin[0]); jk = ik + len(kin)
        B[:len(zin), ik:jk] = Bin
        Bhm = self.hm/self.lin['tot']
        hi = self.k > EE2_K[1]
        flags = np.zeros_like(B, dtype=np.int8)        # 0 calibrated, 1 k > kmax, 2 z > 3, 3 k < kmin
        flags[:, hi] = 1
        flags[:, self.k < EE2_K[0]] = 3
        flags[self.z > EMU_ZMAX, :] = 2
        if kext == 'const':
            B[:len(zin), jk:] = Bin[:, -1:]
        elif kext == 'hm':
            B[:len(zin), jk:] = Bin[:, -1:]*Bhm[:len(zin), jk:]/Bhm[:len(zin), jk - 1:jk]
        elif kext == 'zero':
            B[:len(zin), jk:] = 1.
        else:
            raise ValueError(kext)
        P = self.f_cb**2*B*self.lin['cb'] + 2*self.f_cb*self.f_nu*self.lin['cbnu'] + self.f_nu**2*self.lin['nu']
        if kext == 'zero':
            P[:, hi] = 0.
        # z > 3: HMcode ratio-matched at z = 3 (flagged)
        iz3 = len(zin) - 1
        for iz in np.nonzero(self.z > EMU_ZMAX)[0]:
            P[iz] = self.hm[iz]*P[iz3]/self.hm[iz3]
        return P, dict(backend='ee2', kext=kext, flags=flags, k_range=EE2_K, zmax=EMU_ZMAX)

    def p_goku(self, kext='const', variant='W'):
        import subprocess, tempfile
        lim = goku_limits(variant)
        c = self.c
        neff = GOKU_NEFF
        x = [c['Omega_m'], c['Omega_b'], c['h'], c['As'], c['n_s'], c['w0'], c['wa'], c['m_nu'], neff, 0.0]
        names = ['Om', 'Ob', 'h', 'As', 'ns', 'w0', 'wa', 'mnu', 'Neff', 'alphas']
        bad = {n: v for n, v, (lo, hi) in zip(names, x, lim) if not (lo <= v <= hi)}
        if bad:
            raise DomainError(f'GokuNEmu-{variant}: outside the validated box: {bad}')
        zin = self.z[self.z <= EMU_ZMAX]
        kw = dict(Om=x[0], Ob=x[1], hubble=x[2], As=x[3], ns=x[4], w0=x[5], wa=x[6], mnu=x[7], Neff=x[8], alphas=x[9])
        with tempfile.TemporaryDirectory() as td:          # isolated process: its venv carries numpy 2.4
            json.dump(dict(variant=variant, params=kw, z=zin.tolist()), open(f'{td}/in.json', 'w'))
            subprocess.run([goku_python(), '-I', str(Path(__file__).with_name('goku_worker.py')), f'{td}/in.json',
                            f'{td}/out.npz'], check=True, capture_output=True, env={'PYTHONNOUSERSITE': '1'})
            o = np.load(f'{td}/out.npz')
            kg, Pg = o['k'], o['P']
        kg = np.asarray(kg, float).ravel(); Pg = np.asarray(Pg, float).reshape(len(zin), -1)
        kmin_g, kmax_g = float(kg.min()), float(kg.max())
        # ratio to HMcode-2020 on the emulator grid, interpolated in log k; extrapolated per kext
        Rg = Pg/np.array([np.exp(np.interp(np.log(kg), np.log(self.k), np.log(self.hm[i]))) for i in range(len(zin))])
        R = np.ones((len(self.z), len(self.k)))
        inside = (self.k >= kmin_g) & (self.k <= kmax_g)
        for i in range(len(zin)):
            R[i, inside] = np.interp(np.log(self.k[inside]), np.log(kg), Rg[i])
            R[i, self.k < kmin_g] = Rg[i, 0]
            if kext in ('hm', 'zero'):
                R[i, self.k > kmax_g] = Rg[i, -1]      # P/P_hm2020 held at k_max (HMcode shape)
            elif kext == 'const':                     # boost P/P_lin held at k_max (as the EE2 wrapper)
                hi_ = self.k > kmax_g
                jl = np.nonzero(inside)[0][-1]
                Blast = R[i, jl]*self.hm[i, jl]/self.lin['tot'][i, jl]
                R[i, hi_] = Blast*self.lin['tot'][i, hi_]/self.hm[i, hi_]
            else:
                raise ValueError(kext)
        iz3 = len(zin) - 1
        for iz in np.nonzero(self.z > EMU_ZMAX)[0]:
            R[iz] = R[iz3]                              # z > 3: P/P_hm2020 of z = 3 (flagged)
        P = self.hm*R
        hi = self.k > kmax_g
        if kext == 'zero':
            P[:, hi] = 0.
        flags = np.zeros_like(P, dtype=np.int8)
        flags[:, hi] = 1; flags[:, self.k < kmin_g] = 3; flags[self.z > EMU_ZMAX, :] = 2
        return P, dict(backend=f'goku-{variant}', kext=kext, flags=flags, k_range=(kmin_g, kmax_g), zmax=EMU_ZMAX)

    def power(self, backend, kext='const'):
        if backend == 'hm2020':
            return self.p_hm2020()
        if backend == 'ee2':
            return self.p_ee2(kext)
        if backend.startswith('goku'):
            return self.p_goku(kext, variant=backend.split('-')[1] if '-' in backend else 'W')
        if backend == 'lin':
            return self.lin['tot'], dict(backend='lin')
        raise ValueError(backend)


# ------------------------------------------------------------------------------------------------------- Limber
class Limber:
    def __init__(self, grid, ells, nchi=3000):
        self.g = grid
        self.ells = np.asarray(ells, float)
        zmax = grid.z[-1]
        self.zc = np.linspace(1e-4, zmax, nchi)
        self.chic = np.interp(self.zc, grid.z, grid.chi)
        self.dchi = np.gradient(self.chic)

    def _P_on(self, P, chi, z):
        """P((l+1/2)/chi, z) for every l (rows) and chi (cols), bilinear in (z, log k), zero outside the k grid."""
        lk = np.log(self.g.k)
        lp = np.log(np.maximum(P, 1e-300))
        out = np.zeros((len(self.ells), len(chi)))
        zi = np.clip(np.searchsorted(self.g.z, z) - 1, 0, len(self.g.z) - 2)
        tz = (z - self.g.z[zi])/(self.g.z[zi + 1] - self.g.z[zi])
        for j, (c, i, t) in enumerate(zip(chi, zi, tz)):
            k = (self.ells + 0.5)/c
            row = (1 - t)*np.interp(np.log(k), lk, lp[i], left=-np.inf, right=-np.inf) + \
                t*np.interp(np.log(k), lk, lp[i + 1], left=-np.inf, right=-np.inf)
            zero_i = (P[i] <= 0); zero_j = (P[i + 1] <= 0)
            v = np.exp(row)
            if zero_i.any() or zero_j.any():           # exact zeros (kext='zero') stay zero
                kk = np.interp(np.log(k), lk, np.arange(len(lk)))
                idx = np.clip(np.round(kk).astype(int), 0, len(lk) - 1)
                v[zero_i[idx] | zero_j[idx]] = 0.
            out[:, j] = v
        return out

    def flags_on(self, flags, chi, z, code):
        """Fraction mask (ells x chi) of points in flag `code`."""
        zi = np.clip(np.searchsorted(self.g.z, z), 0, len(self.g.z) - 1)
        out = np.zeros((len(self.ells), len(chi)), bool)
        for j, (c, i) in enumerate(zip(chi, zi)):
            k = (self.ells + 0.5)/c
            ik = np.clip(np.searchsorted(self.g.k, k), 0, len(self.g.k) - 1)
            out[:, j] = flags[i, ik] == code
        return out

    def kernel(self, z_nz, nz):
        """Continuous lensing kernel W(chi) on self.chic (normalised n(z))."""
        c = self.g.c
        nzi = np.interp(self.zc, z_nz, nz, left=0., right=0.)
        nzi /= np.trapz(nzi, self.zc)
        nchi = nzi*np.gradient(self.zc)/self.dchi                     # n(chi)
        a = 1./(1. + self.zc)
        pref = 1.5*self.g.Omega_m_camb*(100./C_KMS)**2
        W = np.zeros_like(self.chic)
        for i, x in enumerate(self.chic):
            s = slice(i, None)
            W[i] = pref*x/a[i]*np.sum(nchi[s]*(self.chic[s] - x)/self.chic[s]*self.dchi[s])
        return W

    def cl_continuous(self, P, Wa, Wb):
        Pm = self._P_on(P, self.chic, self.zc)
        return (Pm*(Wa*Wb*self.dchi/self.chic**2)[None, :]).sum(1)

    def shell_terms(self, P, chi_edges, nsub=LIMBER_NSUB):
        """I_j(l) = int_shell dchi q_j^2/chi^2 P = int chi^2 P dchi / (int chi^2 dchi)^2, for every shell j."""
        out = np.zeros((len(self.ells), len(chi_edges) - 1))
        for j in range(len(chi_edges) - 1):
            x = np.linspace(chi_edges[j], chi_edges[j + 1], nsub + 1)
            xm = 0.5*(x[1:] + x[:-1]); dx = np.diff(x)
            zm = np.interp(xm, self.g.chi, self.g.z)
            V = np.sum(xm**2*dx)
            Pm = self._P_on(P, xm, zm)
            out[:, j] = (Pm*(xm**2*dx)[None, :]).sum(1)/V**2
        return out

    def flag_fraction_shell(self, P, flags, chi_edges, Aa, Ab, code, nsub=LIMBER_NSUB):
        """Fraction of the shell-layout C_l coming from points with flag `code`."""
        num = np.zeros(len(self.ells)); den = np.zeros(len(self.ells))
        for j in range(len(chi_edges) - 1):
            if Aa[j] == 0 or Ab[j] == 0:
                continue
            x = np.linspace(chi_edges[j], chi_edges[j + 1], nsub + 1)
            xm = 0.5*(x[1:] + x[:-1]); dx = np.diff(x)
            zm = np.interp(xm, self.g.chi, self.g.z)
            V = np.sum(xm**2*dx)
            Pm = self._P_on(P, xm, zm)*(xm**2*dx)[None, :]/V**2*Aa[j]*Ab[j]
            m = self.flags_on(flags, xm, zm, code)
            num += (Pm*m).sum(1); den += Pm.sum(1)
        return num/np.where(den == 0, 1, den)


def shell_chi_edges(grid, z_near, z_far):
    zn, zf = np.asarray(z_near), np.asarray(z_far)
    e = np.append(zn, zf[-1])
    return np.interp(e, grid.z, grid.chi)


def expected_particles(n_bar, chi_edges):
    """N_j = n_bar 4pi/3 (chi_far^3 - chi_near^3) (mean particle density x full-sky shell volume, Mpc/h units)."""
    return n_bar*4*np.pi/3*(chi_edges[1:]**3 - chi_edges[:-1]**3)


def pixwin_band(ells, nside=1024, lmax_band=2048):
    import healpy as hp
    pw = hp.sphtfunc.pixwin(nside)
    li = np.clip(np.asarray(ells, int), 0, len(pw) - 1)
    out = pw[li]**2
    out[np.asarray(ells) > lmax_band] = 0.
    return out
