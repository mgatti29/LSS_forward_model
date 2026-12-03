# cosmology.py
import glob
import math
import os
import numpy as np
import camb
from camb import model
import h5py as h5
import pyccl as ccl
from astropy.cosmology import wCDM, Flatw0waCDM
import scipy

def As_to_sigma8_CAMB(Omega_m, Omega_b, h, n_s, w0, wa, m_nu, As):
    """
    Compute sigma8 from CAMB given A_s and cosmological parameters.

    Parameters
    ----------
    Omega_m : float
        Total matter density (baryons + CDM + massive neutrinos), at z=0.
    Omega_b : float
        Baryon density at z=0.
    h : float
        H0 / (100 km s^-1 Mpc^-1).
    n_s : float
        Scalar spectral index.
    w0 : float
        Dark-energy equation-of-state parameter today.
    wa : float
        Time variation of the dark-energy EoS (w(a) = w0 + wa(1-a)).
    m_nu : float
        Total neutrino mass in eV (sum over species).
    As : float
        Primordial scalar amplitude at k=0.05 Mpc^-1 (CAMB default).

    Returns
    -------
    float
        sigma8 (RMS of matter fluctuations in 8 Mpc/h spheres).
    """
    Omega_nu = m_nu / (93.14 * h**2)
    Omega_cdm = Omega_m - Omega_b - Omega_nu
    ombh2 = Omega_b * h**2
    omch2 = Omega_cdm * h**2

    pars = camb.CAMBparams()
    pars.set_cosmology(H0=h*100, ombh2=ombh2, omch2=omch2, mnu=m_nu,
                       tau=0.06, num_massive_neutrinos=3)
    pars.InitPower.set_params(As=As, ns=n_s)
    pars.set_dark_energy(w=w0, wa=wa, dark_energy_model='ppf')
    pars.NonLinear = model.NonLinear_both
    pars.WantCls = False
    pars.DoLensing = False
    pars.WantTransfer = True

    results = camb.get_results(pars)
    return float(results.get_sigma8())


def sigma8_to_As_CAMB(Omega_m, Omega_b, h, n_s, w0, wa, m_nu, sigma8_target,
                      tol=1e-4, max_iter=20, As_init=2.1e-9):
    """
    Find A_s that yields a target sigma8 in CAMB via fixed-point iteration.

    Parameters
    ----------
    Omega_m, Omega_b, h, n_s, w0, wa, m_nu : float
        Cosmological parameters (see As_to_sigma8_CAMB).
    sigma8_target : float
        Desired sigma8.
    tol : float, optional
        Relative tolerance on |sigma8 - target|/target for convergence.
    max_iter : int, optional
        Maximum iterations.
    As_init : float, optional
        Initial guess for A_s.

    Returns
    -------
    float
        A_s that achieves the target sigma8 (within tolerance).

    Raises
    ------
    RuntimeError
        If convergence is not reached within max_iter iterations.
    """
    Omega_nu = m_nu / (93.14 * h**2)
    Omega_cdm = Omega_m - Omega_b - Omega_nu
    ombh2 = Omega_b * h**2
    omch2 = Omega_cdm * h**2
    As = As_init

    for _ in range(max_iter):
        pars = camb.CAMBparams()
        pars.set_cosmology(H0=h*100, ombh2=ombh2, omch2=omch2, mnu=m_nu,
                           tau=0.06, num_massive_neutrinos=3)
        pars.InitPower.set_params(As=As, ns=n_s)
        pars.set_dark_energy(w=w0, wa=wa, dark_energy_model='ppf')
        pars.NonLinear = model.NonLinear_both
        pars.WantCls = False
        pars.DoLensing = False
        pars.WantTransfer = True

        sigma8_model = float(camb.get_results(pars).get_sigma8())

        # sigma8 ∝ sqrt(As)  ⇒  As_new = As_old * (sigma8_target / sigma8_model)^2
        As *= (sigma8_target / sigma8_model)**2

        if abs(sigma8_model - sigma8_target) / sigma8_target < tol:
            return As

    raise RuntimeError(f"Failed to converge on As after {max_iter} iterations.")


def recover_shell_info(path_z_file, max_z=49.0):
    """
    Read shell boundaries from a CSV-like file and return arrays starting
    at the last shell with z_far == max_z. Also returns edges and mean z.

    File format (header + rows):
        step, z_far, z_near, delta_z, cmd_far, cmd_near, delta_cmd

    Parameters
    ----------
    path_z_file : str
        Path to the CSV-like file with 7 columns as above.
    max_z : float, optional
        Start from the last occurrence where z_far == max_z.

    Returns
    -------
    dict
        {
          'Step', 'z_far', 'z_near', 'delta_z',
          'cmd_far', 'cmd_near', 'delta_cmd',
          'z_edges', 'mean_z'
        }
        All values are numpy arrays; 'Step' is renormalized to start at 0.
    """
    res = {k: [] for k in
           ['Step', 'z_far', 'z_near', 'delta_z', 'cmd_far', 'cmd_near', 'delta_cmd']}

    with open(path_z_file) as fh:
        for i, line in enumerate(fh):
            if i == 0:
                continue
            vals = np.array(line.split(','), dtype=float)
            res['Step'].append(vals[0])
            res['z_far'].append(vals[1])
            res['z_near'].append(vals[2])
            res['delta_z'].append(vals[3])
            res['cmd_far'].append(vals[4])
            res['cmd_near'].append(vals[5])
            res['delta_cmd'].append(vals[6])

    # convert to arrays
    for k in res:
        res[k] = np.asarray(res[k])

    # find last index with z_far == max_z
    matches = np.where(res['z_far'] == max_z)[0]
    if len(matches) == 0:
        raise ValueError(f"No shell with z_far == {max_z} found in {path_z_file}.")
    init = matches[-1]

    for k in ['Step', 'z_far', 'z_near', 'delta_z', 'cmd_far', 'cmd_near', 'delta_cmd']:
        res[k] = res[k][init:]

    # edges and means
    res['z_edges'] = np.hstack([res['z_far'][0], res['z_near']])
    res['mean_z'] = 0.5 * (res['z_edges'][1:] + res['z_edges'][:-1])

    return res


def _control_values(path):
    """control.par as {key: raw value string} (comments stripped)."""
    out = {}
    with open(os.path.join(path, 'control.par')) as f:
        for line in f:
            line = line.split('#', 1)[0]
            if '=' in line:
                k, v = line.split('=', 1)
                out[k.strip()] = v.strip()
    return out


def _declared_class_file(path):
    """Path of the CLASS file control.par declares (achClassFilename), or None for a transfer-function run."""
    name = _control_values(path).get('achClassFilename')
    if name is None:
        return None
    f = os.path.normpath(os.path.join(path, name.strip('\'"')))
    if not os.path.exists(f):
        raise FileNotFoundError(f"control.par declares the CLASS file {f}, which is missing")
    return f


def _check_against_control(path, Omega_m, h, w0, wa):
    """Transfer-function runs: the parameters read from nbodykit_cosmology.txt must match control.par."""
    c = _control_values(path)
    def val(k, default=None):
        if k not in c:
            return default
        return float(eval(c[k], {'__builtins__': {}, 'math': math}))   # e.g. w0 = 2.0*math.cos(2.0943951023931957)
    checks = [('h', h, val('h'), 1e-5), ('w0', w0, val('w0', -1.0), 1e-5), ('wa', wa, val('wa', 0.0), 1e-5),
              ('Omega_m', Omega_m, val('dOmega0'), 2e-3)]   # dOmega0 = 1 - dOmegaDE (radiation)
    bad = [f"{k} {a:.6g} vs control.par {b:.6g}" for k, a, b, tol in checks if b is not None and abs(a - b) > tol]
    if bad:
        raise ValueError(f"{path}: nbodykit_cosmology.txt disagrees with control.par: " + '; '.join(bad))


def read_sims_params(path):
    """
    Extract cosmological parameters from a CLASS run directory and
    build convenience objects for CCL and CAMB.

    Expects:
      - One 'class_processed*' HDF5 in `path` with a 'background' group.
      - A 'control.par' text file with keys:
          dNormalization (=A_s), dSpectral (=n_s), dBoxSize (=Mpc/h).

    Parameters
    ----------
    path : str
        Directory containing CLASS outputs and 'control.par'.

    Returns
    -------
    sims_parameters : dict
        {
          'Omega_b','Omega_nu','Omega_r','Omega_m','Omega_cdm',
          'h','w0','wa','As','n_s','sigma_8','m_nu','dBoxSize Mpc/h'
        }
        Note: 'h' is dimensionless; 'dBoxSize Mpc/h' is in comoving Mpc/h.
    cosmo_pyccl : pyccl.Cosmology
        CCL cosmology (linear P(k), equal mass-split for 3 ν species).
    pars_camb : camb.CAMBparams
        CAMB parameter object matching the above cosmology.
    colossus_params : dict
        Minimal params dict handy for Colossus (if you use it elsewhere).
    """
    # ---- the cosmology PKDGRAV used: control.par names a CLASS file (achClassFilename) or a transfer function
    # (achTfFile, with the cosmology in control.par and nbodykit_cosmology.txt).  The source is fixed by control.par,
    # never guessed: a CLASS run is read from its declared file only, and a transfer-function run is checked
    # against control.par (some directories carry a nbodykit_cosmology.txt that does not match the CLASS file used).
    class_file = _declared_class_file(path)
    if class_file is not None:
        h5_path = class_file
        with h5.File(h5_path, "r") as f:
            bg = f['background']
            Omega_b   = (bg['rho_b'][()]   / bg['rho_crit'][()])[-1]
            Omega_cdm = (bg['rho_cdm'][()] / bg['rho_crit'][()])[-1]
            try:
                Omega_nu = ((bg['rho_ncdm[0]'][()] + bg['rho_ncdm[1]'][()] + bg['rho_ncdm[2]'][()]) /
                            bg['rho_crit'][()])[-1]
            except KeyError:
                Omega_nu = (bg['rho_ncdm[0]'][()] / bg['rho_crit'][()])[-1]
            Omega_r   = (bg['rho_g'][()]   / bg['rho_crit'][()])[-1]
            Omega_m   = Omega_b + Omega_cdm + Omega_nu
    
            # CLASS stores H(a) in 1/Mpc; convert to h = H0/(100 km/s/Mpc)
            # 1/Mpc → km/s/Mpc via c = 299792.458 km/s; factor 977.792 is commonly used.
            h_dimless = float(bg['H'][-1] * 977.792 / 100.0)
    
            if 'w_fld' in bg:
                w0 = float(bg['w_fld'][-1])
                w  = float(bg['w_fld'][-100])
                z  = float(np.array(bg['z'])[-100])
                fz = z / (1.0 + z) if z > 0 else 1.0
                wa = (w - w0) / fz if fz != 0 else 0.0
            else:
                w0, wa = -1.0, 0.0

        m_nu = float(Omega_nu * (93.14 * h_dimless**2))
    
        # ---- read control.par (A_s, n_s, box)
        values = {}
        with open(f"{path}/control.par", "r") as f:
            for line in f:
                if any(k in line for k in ('dNormalization', 'dSpectral', 'dBoxSize', 'dRedFrom','nSideHealpix')):
                    key = line.split('=')[0].strip()
                    val = line.split('=')[1].split('#')[0].strip()
                    values[key] = float(val)
    
        As       = float(values['dNormalization'])
        n_s      = float(values['dSpectral'])
        dBoxSize = float(values['dBoxSize'])
        max_z    = float(values['dRedFrom'])
        nSideHealpix = int(values['nSideHealpix'])

    else:
        params = {}
        path_ = f"{path}/nbodykit_cosmology.txt"
            
        with open(path_, "r") as f:
            for line in f:
                line = line.strip()
                if not line or "=" not in line:
                    continue
                
                key, val = [x.strip() for x in line.split("=", 1)]
                
                # Try to interpret value
                try:
                    # handle lists like [0.06]
                    if val.startswith("["):
                        val = ast.literal_eval(val)
                    else:
                        val = float(val)
                except:
                    # keep as string if not numeric
                    pass
                
                params[key] = val
            
            Omega_b   = params.get("Omega_b")
            Omega_cdm = params.get("Omega_cdm")
            Omega_m   = params.get("Omega0_m") or params.get("Omega_m")
            
            # neutrinos
            m_ncdm = params.get("m_ncdm", [0.0])
            if isinstance(m_ncdm, float):
                m_ncdm = [m_ncdm]
            
            h_dimless = h = params.get("h")
            
            # compute Omega_nu from masses
            Omega_nu = float(m_ncdm.strip("'[").strip("']")) / (93.14 * h**2)
            m_nu = float(m_ncdm.strip("'[").strip("']")) 
            # radiation (approx, since not explicitly given)
            Omega_r = 2.47e-5 / h_dimless**2  # photons only (can refine)
            
            # w0, wa
            w0 = params.get("w0_fld", -1.0)
            wa = params.get("wa_fld", 0.) # not present in your file

        
            # ---- read control.par (A_s, n_s, box)
            values = {}
            with open(f"{path}/control.par", "r") as f:
                for line in f:
                    if any(k in line for k in ( 'dSpectral', 'dBoxSize', 'dRedFrom','nSideHealpix')):
                        key = line.split('=')[0].strip()
                        val = line.split('=')[1].split('#')[0].strip()
                        values[key] = float(val)
        
            As       = params.get("A_s", -1.0)
            n_s      = float(values['dSpectral'])
            dBoxSize = float(values['dBoxSize'])
            max_z    = float(values['dRedFrom'])
            nSideHealpix = int(values['nSideHealpix'])




    if class_file is None:
        _check_against_control(path, Omega_m, h_dimless, w0, wa)

    # ---- compute sigma8 from CAMB
    sigma_8 = As_to_sigma8_CAMB(Omega_m, Omega_b, h_dimless, n_s, w0, wa, m_nu, As)
    if class_file is None and 'dSigma8' in _control_values(path):
        # Transfer-function runs: PKDGRAV normalised the transfer function to dSigma8 (control.par), while the A_s of
        # nbodykit_cosmology.txt gives a CAMB sigma8 higher by 0.2% on average (up to 1.8% for w0waCDM; checked over
        # every runsW/X/3A simulation, 2026-12-03).  Use the simulation's sigma8 and rescale A_s so that CAMB agrees.
        s8_sim = float(eval(_control_values(path)['dSigma8'], {'__builtins__': {}, 'math': math}))
        As *= (s8_sim / sigma_8) ** 2
        sigma_8 = s8_sim

    sims_parameters = {
        'Omega_b': Omega_b,
        'Omega_nu': Omega_nu,
        'Omega_r': Omega_r,
        'Omega_m': Omega_m,
        'Omega_cdm': Omega_cdm,
        'h': h_dimless,
        'w0': w0,
        'wa': wa,
        'As': As,
        'n_s': n_s,
        'sigma_8': sigma_8,                 # scalar
        'm_nu': m_nu,                       # eV
        'dBoxSize Mpc/h': dBoxSize,         # comoving
        'max_z':max_z,
        'nSideHealpix':nSideHealpix,
        'n_nu':3,
    }



    # ---- CAMB params (matching above)
    pars_camb = camb.CAMBparams()
    pars_camb.set_cosmology(H0=sims_parameters['h']*100,
                            ombh2=sims_parameters['Omega_b']*sims_parameters['h']**2,
                            omch2=sims_parameters['Omega_cdm']*sims_parameters['h']**2,
                            mnu=sims_parameters['m_nu'],
                            tau=0.06, num_massive_neutrinos=3)
    pars_camb.InitPower.set_params(As=sims_parameters['As'], ns=sims_parameters['n_s'])
    pars_camb.set_dark_energy(w=sims_parameters['w0'], wa=sims_parameters['wa'], dark_energy_model='ppf')
    pars_camb.NonLinear = model.NonLinear_both
    pars_camb.WantCls = False
    pars_camb.DoLensing = False
    pars_camb.WantTransfer = True



    # ---- CCL cosmology
    cosmo_pyccl = ccl.Cosmology(
    w0=sims_parameters['w0'],
    wa=sims_parameters['wa'],
    Omega_c=sims_parameters['Omega_cdm'],
    Omega_b=sims_parameters['Omega_b'],
    h=sims_parameters['h'],
    sigma8=sims_parameters['sigma_8'],
    n_s=sims_parameters['n_s'],
    m_nu=[sims_parameters['m_nu']/3.0]*3,
    mass_split='equal',
    matter_power_spectrum='camb',
    extra_parameters={
        "camb": {
            "dark_energy_model": "ppf",
            "halofit_version": "mead2020",
        }
    }
    )
    
    # ---- Colossus-friendly dict (no Colossus import here)
    colossus_params = {
        'flat': True,
        'H0': sims_parameters['h']*100.0,
        'Om0': sims_parameters['Omega_m'],
        'Ob0': sims_parameters['Omega_b'],
        'sigma8': sims_parameters['sigma_8'],
        'ns': sims_parameters['n_s'],
        'w0': sims_parameters['w0'],
        'wa': sims_parameters['wa'],
    }


    if abs(sims_parameters['wa']) > 0:
         cosmo_astropy = Flatw0waCDM(
             H0=sims_parameters['h'] * 100.0,
             Om0=sims_parameters['Omega_m'],
             Ob0=sims_parameters['Omega_b'],
             w0=sims_parameters['w0'],
             wa=sims_parameters['wa'],
         )
    else:
        cosmo_astropy = wCDM(
            H0=sims_parameters['h'] * 100.0,
            Om0=sims_parameters['Omega_m'],
            Ob0=sims_parameters['Omega_b'],
            w0=sims_parameters['w0'],
            Ode0=1 - sims_parameters['Omega_m'],
        )

    
    

    cosmo_bundle = {'cosmo_pyccl':cosmo_pyccl,
                    'pars_camb':pars_camb,
                    'colossus_params':colossus_params,
                    'cosmo_astropy':cosmo_astropy}

    
    return sims_parameters, cosmo_bundle


def make_cosmo_bundle(sims_parameters):
    # ---- CAMB params (matching above)
    pars_camb = camb.CAMBparams()
    pars_camb.set_cosmology(H0=sims_parameters['h']*100,
                            ombh2=sims_parameters['Omega_b']*sims_parameters['h']**2,
                            omch2=sims_parameters['Omega_cdm']*sims_parameters['h']**2,
                            mnu=sims_parameters['m_nu'],
                            tau=0.06, num_massive_neutrinos=sims_parameters['n_nu'])
    pars_camb.InitPower.set_params(As=sims_parameters['As'], ns=sims_parameters['n_s'])
    pars_camb.set_dark_energy(w=sims_parameters['w0'], wa=sims_parameters['wa'], dark_energy_model='ppf')
    pars_camb.NonLinear = model.NonLinear_both
    pars_camb.WantCls = False
    pars_camb.DoLensing = False
    pars_camb.WantTransfer = True



    # ---- CCL cosmology
    cosmo_kwargs = dict(
    w0=sims_parameters['w0'],
    wa=sims_parameters['wa'],
    Omega_c=sims_parameters['Omega_cdm'],
    Omega_b=sims_parameters['Omega_b'],
    h=sims_parameters['h'],
    sigma8=sims_parameters['sigma_8'],
    n_s=sims_parameters['n_s'],
    m_nu=[sims_parameters['m_nu'] / 3.0] * 3,
    mass_split='equal',
    matter_power_spectrum='camb',
    extra_parameters={
        "camb": {
            "dark_energy_model": "ppf",
            "halofit_version": "mead2020",
        }
    },
    )
    cosmo_pyccl = ccl.Cosmology(**cosmo_kwargs)
    
    
    # ---- Colossus-friendly dict (no Colossus import here)
    colossus_params = {
        'flat': True,
        'H0': sims_parameters['h']*100.0,
        'Om0': sims_parameters['Omega_m'],
        'Ob0': sims_parameters['Omega_b'],
        'sigma8': sims_parameters['sigma_8'],
        'ns': sims_parameters['n_s'],
        'w0': sims_parameters['w0'],
        'wa': sims_parameters['wa'],
    }

    if abs(sims_parameters['wa']) > 0:
         cosmo_astropy = Flatw0waCDM(
             H0=sims_parameters['h'] * 100.0,
             Om0=sims_parameters['Omega_m'],
             Ob0=sims_parameters['Omega_b'],
             w0=sims_parameters['w0'],
             wa=sims_parameters['wa'],
         )
    else:
        cosmo_astropy = wCDM(
            H0=sims_parameters['h'] * 100.0,
            Om0=sims_parameters['Omega_m'],
            Ob0=sims_parameters['Omega_b'],
            w0=sims_parameters['w0'],
            Ode0=1 - sims_parameters['Omega_m'],
        )

    

    cosmo_bundle = {'cosmo_pyccl':cosmo_pyccl,
                    'pars_camb':pars_camb,
                    'colossus_params':colossus_params,
                    'cosmo_astropy':cosmo_astropy}



    return cosmo_bundle


def distance_to_redshit(d,cosmo_bundle):
    z_hr = np.linspace(0, 10, 10001)
    d_hr = cosmo_bundle['cosmo_astropy'].comoving_distance(z_hr).value 
    interpolated_distance_to_redshift = scipy.interpolate.CubicSpline(d_hr,z_hr)
    return interpolated_distance_to_redshift(d)

def redshift_to_distance(z,cosmo_bundle):
    return cosmo_bundle['cosmo_astropy'].comoving_distance(z).value 

def make_shells_info_from_edges(z_edges, comoving_edges):
    """
    Build a dictionary describing simulation shells, ordered from far to near.

    Parameters
    ----------
    z_edges : array-like
        Redshift edges (in increasing order, near → far).
    comoving_edges : array-like
        Corresponding comoving distance edges (same order as z_edges).

    Returns
    -------
    shells_info : dict
        Dictionary with step index, z/cmd limits, widths, and mean redshift.
    """
    # Ensure monotonicity
    assert np.all(np.diff(z_edges) > 0), "z_edges must be increasing (near→far)"
    assert np.all(np.diff(comoving_edges) > 0), "comoving_edges must be increasing (near→far)"

    # Reverse to go from far → near
    z_rev = z_edges[::-1]
    cmd_rev = comoving_edges[::-1]

    shells_info = {}
    shells_info['Step'] = np.arange(len(z_edges) - 1)
    shells_info['z_far'] = z_rev[:-1]
    shells_info['z_near'] = z_rev[1:]
    shells_info['delta_z'] = shells_info['z_far'] - shells_info['z_near']
    shells_info['cmd_far'] = cmd_rev[:-1]
    shells_info['cmd_near'] = cmd_rev[1:]
    shells_info['delta_cmd'] = shells_info['cmd_far'] - shells_info['cmd_near']
    shells_info['z_edges'] = z_rev
    shells_info['mean_z'] = 0.5 * (z_rev[1:] + z_rev[:-1])

    return shells_info



import h5py
def extract_sims_parameters(entry):
    """Convert a single structured-row entry into a dictionary of cosmological parameters."""
    H0 = entry['H0']
    h = H0 / 100.0
    return {
        'Omega_b': entry['Ob'],
        'Omega_nu': entry['O_nu'],
        'Omega_m': entry['Om'],
        'Omega_cdm': entry['O_cdm'],
        'h': h,
        'w0': entry['w0'],
        'wa': entry['wa'],
        'As': entry['As'],
        'n_s': entry['ns'],
        'sigma_8': entry['s8'],
        'm_nu': entry['m_nu'],
        'n_nu': 3,
        'box_size_Mpc_over_h': entry['box_size_Mpc_over_h'],
        'n_shells': entry['n_shells'],
        'n_steps': entry['n_steps'],
        'n_particles': entry['n_particles'],
        'benchmark_type': entry['benchmark_type'].decode('utf-8'),
        'path_par': entry['path_par'].decode('utf-8'),
        'path_sim': entry['path_sim'].decode('utf-8') if 'path_sim' in entry.dtype.names else None,
        'id_param': entry['id_param'],
        'sobol_index': entry['sobol_index'],
    }

def load_cosmogrid_params(meta_path, key):
    """
    Load cosmological parameters for a given run key:
    - key can be a string ('fiducial', 'delta_H0_p', 'cosmo_000001', etc.)
    - or an integer id_param.
    """
    with h5py.File(meta_path, 'r') as f:
        params_all = f['parameters/all'][:]

    # Build lookups
    by_delta = {p['delta'].decode('utf-8'): p for p in params_all if p['delta'].decode('utf-8') != 'none'}
    by_path  = {p['path_par'].decode('utf-8').split('/')[-1]: p for p in params_all}
    # by_id    = {i: p for (i, p) in enumerate(params_all)}

    # Select the right one
    if isinstance(key, int):
        entry = params_all[key]
    elif key in by_delta:
        entry = by_delta[key]
    elif key in by_path:
        entry = by_path[key]
    else:
        raise KeyError(f"Run '{key}' not found in metadata.")

    return extract_sims_parameters(entry)


def load_cosmogrid_siminfo(meta_path, key):
    """
    Load simulation information for a given run key:
    - key can be a string ('fiducial', 'delta_H0_p', 'cosmo_000001', etc.)
    - or an integer id_param.
    """
    with h5py.File(meta_path, 'r') as f:
        params_all = f['simulations/all'][:]

    # Build lookups
    by_delta = {p['delta'].decode('utf-8'): p for p in params_all if p['delta'].decode('utf-8') != 'none'}
    by_path  = {p['path_par'].decode('utf-8').split('/')[-1]: p for p in params_all}
    # by_id    = {i: p for (i, p) in enumerate(params_all)}

    # Select the right one
    if isinstance(key, int):
        entry = params_all[key]
    elif key in by_delta:
        entry = by_delta[key]
    elif key in by_path:
        entry = by_path[key]
    else:
        raise KeyError(f"Run '{key}' not found in metadata.")

    return extract_sims_parameters(entry)
