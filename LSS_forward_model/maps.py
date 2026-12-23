from __future__ import annotations
import numpy as np
import glass
from typing import List, Tuple
import pandas as pd
import healpy as hp
import pyccl as ccl
import frogress
import os
import multiprocessing
from typing import Dict, Mapping, Iterable, Optional, Tuple
import camb
from cosmology import Cosmology
import copy
from .halos import *
import BaryonForge as bfn
from BaryonForge.Runners.HealpixRunner import regrid_pixels_hpix
from scipy.interpolate import CubicSpline
import copy



ParamSpec = Iterable[float]  # (low, high, scale)

def add_shells(camb_pars,nside_maps = 1024,missing_shells = None,seed = None):

    """
    Build CAMB source windows from the given shells, compute their C_ell,
    discretize for HEALPix, and draw ONE correlated realization:
    returns a list of length N (one map per shell).

    Parameters
    ----------
    camb_pars : camb.CAMBparams
        A configured CAMB parameter object (will not be mutated).
    nside_maps : int
        HEALPix Nside for the output maps.
    missing_shells : sequence of (z, W, _)
        Each entry provides the redshift grid and weights for one shell.
    seed : int or None
        Seed of the realization (None: unseeded, not reproducible).

    Notes
    -----
    - GLASS expects Cls in *upper-triangle* order:
      (W1xW1, W1xW2, ..., W1xWn, W2xW2, ..., WnxWn).
    - For scalar (spin-0) number-counts fields, keep *all* correlations:
      don't pass `ncorr` to `discretized_cls`/`generate` unless you want to
      intentionally limit correlations to save memory.
    """
    
    lmax = nside_maps*2
    limber=True
    limber_lmin=100
    pars = camb_pars.copy()     # the caller's parameters are not modified (spline source windows cannot be copied)
    
    # set up parameters for angular power spectra
    pars.WantTransfer = True
    pars.WantCls = True
    pars.Want_CMB = True
    #pars.min_l = 1
    pars.set_for_lmax(lmax)
    
    # set up parameters to only compute the intrinsic matter cls
    pars.SourceTerms.limber_windows = limber
    pars.SourceTerms.limber_phi_lmin = limber_lmin
    pars.SourceTerms.counts_density = True
    pars.SourceTerms.counts_redshift = False
    pars.SourceTerms.counts_lensing = False
    pars.SourceTerms.counts_velocity = False
    pars.SourceTerms.counts_radial = False
    pars.SourceTerms.counts_timedelay = False
    pars.SourceTerms.counts_ISW = False
    pars.SourceTerms.counts_potential = False
    pars.SourceTerms.counts_evolve = False
    
    sources = []
    for za, wa, _ in missing_shells:
        s = camb.sources.SplinedSourceWindow(z=za, W=wa)
        sources.append(s)
    pars.SourceWindows = sources
    
    
    n = len(sources)
    cls_ = camb.get_results(pars).get_source_cls_dict(lmax=lmax, raw_cl=True)
    
    for i in range(1, n+1):
        if np.any(cls_[f'W{i}xW{i}'] < 0):
            warnings.warn('negative auto-correlation in shell {i}; improve accuracy?')
    
    cc =  [cls_[f'W{i}xW{j}'] for i in range(1, n+1) for j in range(i, 0, -1)]
    
    cls = glass.discretized_cls(cc, nside=nside_maps, lmax=lmax, ncorr=3)
    fields = glass.gaussian_fields(missing_shells)
    
    matter = glass.generate(fields, cls, nside_maps, ncorr=3, rng=np.random.default_rng(seed))
    maps = list(matter)        # length 15, one HEALPix map per shell
    return maps



def load_or_save_updated_params(path_sim, base_params_path, cache_filename, values_to_update=None, overwrite = False):
    """
    Load parameter file if it exists; otherwise create it by updating base values.
    Saves and returns [bpar, sys] where:
      bpar = full dict (base + updates)
      sys  = updated values only
    """
    base = np.load(base_params_path, allow_pickle=True).item()

    cache_path = os.path.join(os.fspath(path_sim), os.fspath(cache_filename))
    if os.path.exists(cache_path):
        if overwrite == False:
            return tuple(np.load(cache_path, allow_pickle=True))

    sys = {}
    if values_to_update:
        for k, v in values_to_update.items():
            sys[k] = float(v)
    bpar = {**base, **sys}
    np.save(cache_path, [bpar, sys])
    return bpar, sys


def draw_params_from_specs(specs):
    """Draw parameter values given specs like {'M_c': (12.5, 15.5, 'lin')}."""

    sysdraw = {}
    for key, (low, high, kind) in specs.items():
        if kind == "log10":
            val = 10 ** np.random.uniform(low, high)
        else:
            val = np.random.uniform(low, high)
        sysdraw[key] = val
    return sysdraw


def baryonify_shell(halos, sims_parameters, counts, bpar, min_z, max_z, nside):
    """
    Apply baryonification to a projected lightcone shell using the Baryonification 2D framework.

    This routine constructs a 2D baryonification displacement model using DMO and DMB profiles,
    interpolates the model across a given redshift shell, and applies it to a halo lightcone
    catalog to compute the baryon-modified density field on a HEALPix shell.

    Parameters
    ----------
    halos : dict
        Dictionary containing halo catalog with keys 'ra', 'dec', 'z', and 'M'.
        Halos should be in physical units (M in Msun/h, z is redshift).

    sims_parameters : dict
        Dictionary of cosmological parameters including:
            - 'Omega_m', 'Omega_b', 'sigma_8', 'h', 'n_s', 'w0'

    counts : np.ndarray
        2D HEALPix map of halo counts or projected mass on the shell (same `nside`).

    bpar : dict
        Dictionary of baryonification model parameters. Must include at least:
            - profile parameters for DMO and DMB models
            - 'epsilon_max': maximum smoothing scale in Mpc

    min_z, max_z : float
        Redshift bounds of the shell to which baryonification will be applied.

    nside : int
        HEALPix resolution parameter of the shell.

    Returns
    -------
    density_baryonified : np.ndarray
        HEALPix map of the baryonified overdensity field:
            δ = ρ / ⟨ρ⟩ - 1
    """

    DMO = bfn.Profiles.DarkMatterOnly(**bpar)
    DMB = bfn.Profiles.DarkMatterBaryon(**bpar)
    PIX = bfn.HealPixel(nside)
    DMO = bfn.ConvolvedProfile(DMO, PIX)
    DMB = bfn.ConvolvedProfile(DMB, PIX)

    Displacement = bfn.Profiles.Baryonification2D(
        DMO, DMB, cosmo=cosmo, epsilon_max=bpar['epsilon_max']
    )
    Displacement.setup_interpolator(
        z_min=min_z, z_max=max_z, N_samples_z=2, z_linear_sampling=True,
        R_min=1e-4, R_max=300, N_samples_R=2000, verbose=True
    )

    cdict = {
        "w0": sims_parameters["w0"],
        "wa": sims_parameters["wa"],
        'Omega_m': sims_parameters['Omega_m'],
        'sigma8': sims_parameters['sigma_8'],
        'h': sims_parameters['h'],
        'n_s': sims_parameters['n_s'],
        'w0': sims_parameters['w0'],
        'Omega_b': sims_parameters['Omega_b'],"dark_energy_model": "ppf" 
    }

    shell = bfn.utils.LightconeShell(map=counts, cosmo=cdict)

    mask_z = (halos['z'] > min_z) & (halos['z'] < max_z)

    halos_ = bfn.utils.HaloLightConeCatalog(
        halos['ra'][mask_z],
        halos['dec'][mask_z],
        halos['M'][mask_z],
        halos['z'][mask_z],
        cosmo=cdict
    )

    Runners = bfn.Runners.BaryonifyShell(
        halos_, shell, epsilon_max=bpar['epsilon_max'], model=Displacement, verbose=True
    )

    baryonified_shell = Runners.process()
    if np.sum(baryonified_shell)>0:
        density_baryonified = baryonified_shell / np.mean(baryonified_shell) - 1
    else:
        return baryonified_shell
    return density_baryonified


def make_density_maps(shells_info,path_simulation,path_output,nside_maps,shells,camb_pars):
    """
    Generate or load downgraded Healpy maps of the density contrast for each simulation shell.

    This function computes the density contrast δ = (n / <n>) - 1 from particle counts 
    stored in parquet files for each shell defined in `shells_info`. It then downgrades 
    the resolution of each map to `nside_maps` using Healpy's `ud_grade` and saves the result 
    to disk. If the maps already exist, they are loaded instead of recomputed.

    Parameters
    ----------
    shells_info : dict
        Dictionary containing metadata for each shell, including a . Step' key that holds 
        the list of simulation timesteps (should be sortable as integers).
    path_simulation : str
        Path to the directory containing the simulation outputs, where each file is named 
        'particles_<step>_4096.parquet'.
    nside_maps : int
        Desired Nside resolution for the output Healpy maps.

    Returns
    -------
    delta : np.ndarray
   .     Array of downgraded Healpy maps of the density contrast for each shell. Shape is 
        (number_of_shells, 12 * nside_maps**2).
    """

    delta= []
    missing_shells = []
    for iii in frogress.bar(range(len(shells_info['Step']))):
        try:            
            step = shells_info['Step'][::-1][iii]

            try:
                path = path_simulation + '/particles_{0}_4096.parquet'.format(int(step))
                counts = np.array(pd.read_parquet(path)).flatten()
            except:
                path = path_simulation + '/run.{:05d}.lightcone.npy'.format(int(step))
                counts = np.load(path)*1.                
            nside_original = hp.npix2nside(counts.size) 
            
            if np.sum(counts) == 0:
                delta.append(hp.ud_grade(counts*1.0,nside_out=nside_maps))
            else:
                if nside_maps != nside_original:
                    d = counts/np.mean(counts)-1
                    alm = hp.map2alm(d,lmax = nside_maps*2)

                    #deconvolve original window function - 
                    p = hp.sphtfunc.pixwin(nside_original)
                    alm_scaled = hp.almxfl(alm, 1/p[: nside_maps*2])
                    d_filtered = hp.alm2map(alm_scaled,nside= nside_maps,pixwin=True)
                    delta.append(d_filtered)
                else:
                    d = counts/np.mean(counts)-1
                    delta.append(d)
        except:
            print ('missing shell -  ',step)
            missing_shells.append(step)

    # Add missing shells --------------------
    try:
        if len(missing_shells)>0:
            missing_shells = [shells[::-1][np.where(shells_info['Step'] == int(i))[0][0]] for i in missing_shells]
            density_to_be_added = add_shells(camb_pars,nside_maps = nside_maps,missing_shells = missing_shells)
    
            for d in density_to_be_added:
                delta.append(d)  
    except:
        print ('failed adding shells at high redshift ',missing_shells )
    delta = np.array(delta)
    np.save(path_output,delta)
    return delta




    

def convert_to_pix_coord(ra, dec, nside=1024):
    """
    Converts RA,DEC to hpix coordinates
    """
    theta = (90.0 - dec) * np.pi / 180.
    phi = ra * np.pi / 180.
    pix = hp.ang2pix(nside, theta, phi, nest=False)
    return pix



def g2k_sphere(gamma1, gamma2, mask, nside=1024, lmax=2048):
    """
    Convert shear (γ1, γ2) to E/B-mode convergence maps on the sphere (HEALPix).

    All inputs are HEALPix maps at `nside`. Masking is applied before the spin-2 transform.

    Returns
    -------
    E_map, B_map : np.ndarray
        E- and B-mode convergence maps.
    almsE : np.ndarray
        E-mode alm coefficients.
    alms : tuple(np.ndarray)
        (T, E, B) alm triple returned by healpy.map2alm with pol=True.
    """

    gamma1_mask = gamma1 * mask
    gamma2_mask = gamma2 * mask

    KQU_masked_maps = [gamma1_mask, gamma1_mask, gamma2_mask]
    alms = hp.map2alm(KQU_masked_maps, lmax=lmax, pol=True)  # Spin transform!


    ell, emm = hp.Alm.getlm(lmax=lmax)


    almsE = alms[1] * 1. * ((ell * (ell + 1.)) / ((ell + 2.) * (ell - 1))) ** 0.5
    almsB = alms[2] * 1. * ((ell * (ell + 1.)) / ((ell + 2.) * (ell - 1))) ** 0.5

    almsE[ell == 0] = 0.0
    almsB[ell == 0] = 0.0
    almsE[ell == 1] = 0.0
    almsB[ell == 1] = 0.0



    almssm = [alms[0], almsE, almsB]


    kappa_map_alm = hp.alm2map(almssm[0], nside=nside, lmax=lmax, pol=False)
    E_map = hp.alm2map(almssm[1], nside=nside, lmax=lmax, pol=False)
    B_map = hp.alm2map(almssm[2], nside=nside, lmax=lmax, pol=False)

    return E_map, B_map, almsE, alms


def shift_nz(z, nz, z_rebinned, delta_z=0.0, renorm="source"):
    """
    Evaluate the shifted n(z - delta_z) on z_rebinned.
    
    Parameters
    ----------
    z : array-like
        Original redshift grid (must be monotonic).
    nz : array-like
        n(z) sampled on `z`. Can be normalized or not.
    z_rebinned : array-like
        Target redshift grid where you want the shifted n(z) evaluated.
    delta_z : float, optional
        Shift to apply (positive shifts the distribution to higher observed z).
    renorm : {"none", "source", "target"}, optional
        - "none": no renormalization.
        - "source": scale to preserve the original integral ∫ n(z) dz over the original z grid.
        - "target": scale to unit integral over z_rebinned after shifting.
    
    Returns
    -------
    nz_shifted : np.ndarray
        The shifted n(z) evaluated on z_rebinned.
    """
    z = np.asarray(z)
    nz = np.asarray(nz)
    zr = np.asarray(z_rebinned)

    # Query positions: n(z - delta_z) evaluated at zr  -> sample original at (zr - delta_z)
    z_query = zr - delta_z

    # Linear interpolation with zero outside support
    nz_shifted = np.interp(z_query, z, nz, left=0.0, right=0.0)

    if renorm is not None and renorm != "none":
        if renorm == "source":
            area_src = np.trapz(nz, z)
            area_new = np.trapz(nz_shifted, zr)
            # match the original area (if nz was normalized, this keeps it normalized)
            if area_new > 0:
                nz_shifted *= (area_src / area_new)
        elif renorm == "target":
            area_new = np.trapz(nz_shifted, zr)
            if area_new > 0:
                nz_shifted /= area_new
        else:
            raise ValueError("renorm must be one of {'none','source','target'}")

    return nz_shifted


def apply_nz_shifts_and_build_shells(
    z_rebinned,
    nz_all,
    dz_values,
    shells_info,
    renorm="source",
    samples_per_shell=100,
    partition_method="restrict",
):
    """
    Apply redshift shifts to pre-rebinned n(z) arrays, normalize them,
    and build lensing shells.

    Parameters
    ----------
    z_rebinned : array
        Redshift grid (already rebinned / defined upstream).
    nz_all : list of arrays
        List of n(z) arrays (one per tomographic bin, including total if desired).
        Must be on the same z_rebinned grid.
    dz_values : list or np.ndarray
        List of delta-z shifts for each tomographic bin.
    shells_info : dict
        Output of recover_shell_info().
    renorm : str, optional
        Passed to shift_nz(); controls normalization mode.
    samples_per_shell : int, optional
        Number of samples per shell when building the windows.
    partition_method : str, optional
        `method` of glass.shells.partition: "restrict" (default since the 2026-12-23 production baseline: each
        shell weight = the integral of the shifted n(z) over that shell's top-hat window; exact for the
        non-overlapping unit-weight windows built here, zero weight outside the n(z) support) or "nnls" (explicit
        legacy option: the des_decade_v0.4 and earlier productions; use it to reproduce those mocks).

    Returns
    -------
    nz_shifted : np.ndarray
        Shifted and normalized n(z) for each tomographic bin.
    shells, steps, zeff, ngal_glass : tuple
        Outputs from build_shell_windows_and_partitions().
    """
    nz_shifted = []
    for ix, dz in enumerate(dz_values):
        nz_rebinned = nz_all[ix]
        shifted = shift_nz(
            z=z_rebinned,
            nz=nz_rebinned,
            z_rebinned=z_rebinned,
            delta_z=dz,
            renorm=renorm,
        )
        shifted /= np.trapz(shifted, z_rebinned)
        nz_shifted.append(shifted)
    nz_shifted = np.array(nz_shifted)

    shells, steps, zeff, ngal_glass = build_shell_windows_and_partitions(
        shells_info=shells_info,
        redshift=z_rebinned,
        nz=nz_shifted,
        samples_per_shell=samples_per_shell,
        partition_method=partition_method,
    )

    return nz_shifted, shells, steps, zeff, ngal_glass
    

def F_nla(z, om0, A_ia, rho_c1, eta=0.0, z0=0.0, cosmo=None):
    """
    Nonlinear linear-alignment (NLA) amplitude F(z).

    Parameters
    ----------
    z : array-like
        Redshift(s).
    om0 : float
        Present-day matter density parameter Ω_m.
    A_ia : float
        Intrinsic-alignment amplitude.
    rho_c1 : float
        Normalization constant (often 0.0134 for IA in some conventions).
    eta : float, optional
        Redshift evolution exponent (default 0.0).
    z0 : float, optional
        Pivot redshift for evolution (default 0.0).
    cosmo : pyccl.Cosmology
        CCL cosmology; used to compute the growth factor D(a).

    Returns
    -------
    ndarray
        F(z) = -A_ia * rho_c1 * Ω_m * [(1+z)/(1+z0)]^eta / D(z).
    """
    z = np.asarray(z, dtype=float)
    a = 1.0 / (1.0 + z)
    if cosmo is None:
        raise ValueError("Pass a pyccl.Cosmology as `cosmo` to use CCL growth.")
    D = ccl.growth_factor(cosmo, a)  # normalized to 1 at a=1
    return -A_ia * rho_c1 * om0 * ((1 + z) / (1 + z0))**eta / D


def F_TT(z, om0, A2, rho_c1, eta=0.0, z0=0.0, cosmo=None):
    z = np.asarray(z, dtype=float)
    a = 1.0 / (1.0 + z)

    if cosmo is None:
        raise ValueError("Pass a pyccl.Cosmology as `cosmo`.")

    D = ccl.growth_factor(cosmo, a)

    return 5.0 * A2 * rho_c1 * om0 * ((1.0 + z) / (1.0 + z0))**eta / D**2




def make_TT_from_delta(IA_array, delta_array, delta_chi=1.):
    """
    Build the tidal-torquing (TT) intrinsic ellipticity field from the
    projected density contrast and the TA IA field.

    Parameters
    ----------
    IA_array : list/array
        Complex TA IA maps. For each shell, IA_array[i][0] = Q + iU.
    delta_array : list/array
        Projected density maps for each shell.
    delta_chi : float
        Shell thickness.

    Returns
    -------
    TT_array : list
        Complex TT ellipticity maps, TT = TT1 + i TT2.
    """
    TT_array = []

    for IA_shell, delta_shell in zip(IA_array, delta_array):
        delta = np.asarray(delta_shell, dtype=float)
        delta = delta - np.mean(delta)

        gamma_TA = IA_shell[0]
        Q = gamma_TA.real
        U = gamma_TA.imag

        # Projected tidal tensor components
        s11 = 0.5 * (delta + Q) - delta / 3.0
        s22 = 0.5 * (delta - Q) - delta / 3.0
        s12 = U

        s11 /= delta_chi
        s22 /= delta_chi
        s12 /= delta_chi

        # Tidal-torquing ellipticity
        TT1 = s11**2 - s22**2
        TT2 = -s12 * (s11 + s22)

        TT1 -= np.mean(TT1)
        TT2 -= np.mean(TT2)

        TT_array.append(TT1 + 1j * TT2)
    TT_array = np.array(TT_array)
    TT_array = TT_array.reshape(TT_array.shape[0],1,TT_array.shape[-1])

    return np.array(TT_array)
    
def IndexToDeclRa(index, nside, nest=False):
    """
    Convert HEALPix pixel index to (Dec, RA) in degrees.

    Parameters
    ----------
    index : array-like or int
        HEALPix pixel index/indices.
    nside : int
        HEALPix NSIDE.
    nest : bool, optional
        If True, assume NESTED ordering; else RING.

    Returns
    -------
    dec, ra : ndarray
        Declination and Right Ascension in degrees.
    """
    theta, phi = hp.pixelfunc.pix2ang(nside, index, nest=nest)
    return -np.degrees(theta - np.pi/2.0), np.degrees(phi)


def rotation_mirrors(rot):
    """True if rotate_and_rebin(rot) includes the north-south mirror (rot 2, 3): spin-2 fields moved between
    the simulation frame and the catalogue frame must then change the sign of their second component."""
    return rot in (2, 3)


def rotate_and_rebin(pix_, nside_maps, rot, delta_=0.0):
    """
    Apply a deterministic rotation/mirror to pixel centers and rebin to `nside_maps`.

    This mimics your map-rotation scheme:
      - rot=0: 0°
      - rot=1: 180°
      - rot=2: 90° + mirror
      - rot=3: 270° + mirror
    You can add a small extra angle `delta_` (degrees).

    Parameters
    ----------
    pix_ : array-like
        HEALPix pixel indices at NSIDE = 2 * nside_maps (RING).
    nside_maps : int
        Target NSIDE for the rebinned output.
    rot : int
        Rotation code in {0, 1, 2, 3}.
    delta_ : float, optional
        Additional rotation angle in degrees.

    Returns
    -------
    pix_rebinned : ndarray
        HEALPix pixel indices at NSIDE = nside_maps (RING) after the transform.
    """
    if rot not in (0, 1, 2, 3):
        raise ValueError("rot must be one of {0, 1, 2, 3}.")

    # per-rot settings
    angle_by_rot = [0, 180, 90, 270]   # degrees
    flip_by_rot  = [False, False, True, True]

    ang = angle_by_rot[rot] + delta_
    flip = flip_by_rot[rot]

    rotu = hp.rotator.Rotator(rot=[ang, 0, 0], deg=True)

    # original directions at NSIDE = 2*nside_maps
    alpha, delta = hp.pix2ang(nside_maps * 2, pix_)
    rot_alpha, rot_delta = rotu(alpha, delta)

    if flip:
        rot_alpha = np.pi - rot_alpha  # mirror in alpha

    # back to pixels (still at 2*nside_maps)
    pix_hi = hp.ang2pix(nside_maps * 2, rot_alpha, rot_delta)

    # convert to (Dec, RA) and then to target NSIDE pixels
    dec__, ra__ = IndexToDeclRa(pix_hi, nside_maps * 2)
    return convert_to_pix_coord(ra__, dec__, nside=nside_maps)

def unrotate_map(rotated_map, nside_maps, rot, delta_=0.0):
    """
    Invert the rotate_and_rebin operation at map level.

    Parameters
    ----------
    rotated_map : array-like, shape (hp.nside2npix(nside_maps),)
        The map AFTER your rotate_and_rebin-style transformation (defined on nside_maps).
    nside_maps : int
        Target NSIDE of the (unrotated) map you want back.
    rot : int
        Same 'rot' used in rotate_and_rebin (0..3).
    delta_ : float, optional
        Same delta_ used in rotate_and_rebin (degrees added to angle_by_rot[rot]).

    Returns
    -------
    unrotated_map : np.ndarray
        Map sampled to undo the rotation/mirroring.
    """
    # Forward settings (same as rotate_and_rebin)
    angle_by_rot = [0, 180, 90, 270]   # degrees
    flip_by_rot  = [False, False, True, True]

    ang  = angle_by_rot[rot] + delta_
    flip = flip_by_rot[rot]

    rotu = hp.rotator.Rotator(rot=[ang, 0, 0], deg=True)

    npix = hp.nside2npix(nside_maps)
    # Pixel centers of the *unrotated* target grid
    pix = np.arange(npix)
    theta, phi = hp.pix2ang(nside_maps, pix)          # (theta, phi)

    # Apply the *forward* transform to find where to sample from in the rotated map
    rot_theta, rot_phi = rotu(theta, phi)
    if flip:
        rot_theta = np.pi - rot_theta                 # same flip as forward op (its own inverse)

    # Pixels in the rotated map corresponding to those directions
    src_pix = hp.ang2pix(nside_maps, rot_theta, rot_phi)

    # Pull sampling (no holes); if you need smoothing, consider bilinear/neighbor averaging
    unrotated_map = np.asarray(rotated_map)[src_pix]
    return unrotated_map



def build_shells(shells_info: dict,samples_per_shell: int = 100):
    steps_rev = shells_info["Step"][::-1]
    z_near_rev = shells_info["z_near"][::-1]
    z_far_rev = shells_info["z_far"][::-1]

    shells: List[glass.shells.RadialWindow] = []
    zeff_list = []
    steps_list = []

    for step, zmin, zmax in zip(steps_rev, z_near_rev, z_far_rev):
        za = np.linspace(float(zmin), float(zmax), samples_per_shell)
        wa = np.ones_like(za)
        zeff = 0.5 * (float(zmin) + float(zmax))
        shells.append(glass.shells.RadialWindow(za, wa, zeff))
        steps_list.append(int(step))
        zeff_list.append(zeff)

    steps = np.asarray(steps_list, dtype=int)
    zeff_array = np.asarray(zeff_list, dtype=float)
    return shells, steps, zeff_array

     

def build_shell_windows_and_partitions(
    shells_info: dict,
    redshift: np.ndarray,
    nz: np.ndarray,
    samples_per_shell: int = 100,
    partition_method: str = "restrict",
) -> Tuple[List[glass.shells.RadialWindow], np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct GLASS radial windows for each simulation shell and compute
    tomographic partitions (per shell) given n(z) for multiple bins.

    Parameters
    ----------
    shells_info : dict
        Output of `recover_shell_info`. Must contain 'Step', 'z_near', 'z_far'.
    redshift : (Nz,) ndarray
        Redshift grid matching the second axis of `nz`.
    nz : (Ntomo, Nz) ndarray
        n(z) per tomographic bin sampled on `redshift`.
        It need not be normalized; `glass.shells.partition` only uses relative weights.
    samples_per_shell : int, optional
        Number of linearly spaced z-samples to use inside each [zmin, zmax] window.

    Returns
    -------
    shells : list[glass.shells.RadialWindow]
        One RadialWindow per shell (ordered low→high z to match GLASS expectations).
    steps : (Nshell,) ndarray of int
        Integer step index per shell (aligned with `shells`).
    zeff_array : (Nshell,) ndarray of float
        Effective redshift per shell (midpoint).
    ngal_glass : (Ntomo, Nshell) ndarray
        Fractional counts per tomographic bin per shell from `glass.shells.partition`.
        Each row integrates (approximately) to 1 over shells if `nz` is normalized.
    """
    # Reverse once (your inputs were high→low; GLASS prefers low→high)
    steps_rev = shells_info["Step"][::-1]
    z_near_rev = shells_info["z_near"][::-1]
    z_far_rev = shells_info["z_far"][::-1]

    shells: List[glass.shells.RadialWindow] = []
    zeff_list = []
    steps_list = []

    for step, zmin, zmax in zip(steps_rev, z_near_rev, z_far_rev):
        za = np.linspace(float(zmin), float(zmax), samples_per_shell)
        wa = np.ones_like(za)
        zeff = 0.5 * (float(zmin) + float(zmax))
        shells.append(glass.shells.RadialWindow(za, wa, zeff))
        steps_list.append(int(step))
        zeff_list.append(zeff)

    steps = np.asarray(steps_list, dtype=int)
    zeff_array = np.asarray(zeff_list, dtype=float)

    # Partition n(z) into the shell windows: shape (Ntomo, Nshell)
    if partition_method not in ("nnls", "restrict"):
        raise ValueError(f"partition_method must be 'nnls' or 'restrict', not {partition_method!r}")
    ngal_glass = np.array([glass.shells.partition(redshift, nz_i, shells, method=partition_method)
                           for nz_i in nz], dtype=float)

    return shells, steps, zeff_array, ngal_glass


# def compute_lensing_fields(density, shells, camb_pars, nside_maps, *,
#                            do_kappa=True, do_shear=True, do_IA=False):
#     """
#     Compute kappa, shear, and/or intrinsic-alignment shear fields
#     from a set of density shells using glass.lensing.

#     Parameters
#     ----------
#     density : list of arrays
#         Density maps per shell.
#     shells : list
#         Corresponding shell window definitions.
#     camb_pars : dict
#         CAMB parameters (for Cosmology.from_camb).
#     nside_maps : int
#         Healpix nside for the maps.
#     do_kappa, do_shear, do_IA : bool
#         Control which fields are returned.

#     Returns
#     -------
#     dict
#         Dictionary containing requested fields among
#         {"kappa", "gamma", "IA_shear"}.
#     """
#     cosmo = Cosmology.from_camb(camb_pars)
#     results = {}
    
#     if do_kappa or do_shear:
#         conv = glass.lensing.MultiPlaneConvergence(cosmo)
#         kappa_list, gamma_list = [], []
#         for ss in frogress.bar(range(len(density))):
#             conv.add_window(density[ss], shells[ss])
#             kappa = copy.deepcopy(conv.kappa)
#             if do_kappa:
#                 kappa_list.append(kappa)
#             if do_shear:
#                 gamma_list.append(glass.lensing.from_convergence(kappa, lmax=nside_maps*3-1, shear=True))
#         if do_kappa:
#             results["kappa"] = np.array(kappa_list)
#         if do_shear:
#             results["gamma"] = np.array(gamma_list)

#     if do_IA:
#         IA_list = []
#         for ss in frogress.bar(range(len(density))):
#             IA_list.append(
#                 glass.lensing.from_convergence(
#                     density[ss] - np.mean(density[ss]),
#                     lmax=nside_maps*3-1,
#                     shear=True
#                 )
#             )
#         results["IA_shear"] = np.array(IA_list)

#     return results

def make_TT_from_delta(IA_array, delta_array, delta_chi=1.,clip = True):
    """
    Build the tidal-torquing (TT) intrinsic ellipticity field from the
    projected density contrast and the TA IA field.

    Parameters
    ----------
    IA_array : list/array
        Complex TA IA maps. For each shell, IA_array[i][0] = Q + iU.
    delta_array : list/array
        Projected density maps for each shell.
    delta_chi : float
        Shell thickness.

    Returns
    -------
    TT_array : list
        Complex TT ellipticity maps, TT = TT1 + i TT2.
    """
    def bounded_delta(delta, clip=3.0, bounded=False):
        delta = delta - np.mean(delta)
        sigma = np.std(delta)
    
        x = delta / (sigma + 1e-30)
    
        if bounded:
            return np.tanh(x)*sigma+ np.mean(delta)
        else:
            return np.clip(x, -clip, clip)*sigma

    
    TT_array = []

    for IA_shell, delta_shell in zip(IA_array, delta_array):
        delta = np.asarray(delta_shell, dtype=float)
        delta = delta #- np.mean(delta)
       # delta = bounded_delta(delta)
        gamma_TA = IA_shell[0]
        Q = gamma_TA.real
        U = gamma_TA.imag

        # Projected tidal tensor components
        s11 = 0.5 * (delta + Q) - delta / 3.0
        s22 = 0.5 * (delta - Q) - delta / 3.0
        s12 = U

        s11 /= delta_chi
        s22 /= delta_chi
        s12 /= delta_chi

        # Tidal-torquing ellipticity
        TT1 = s11**2 - s22**2 #= (s11+s22)*(s11-s22) ~ 0.5 * A delta *(Q) 
        TT2 = -s12 * (s11 + s22) #~ A delta U

      #  TT1 -= np.mean(TT1)
      #  TT2 -= np.mean(TT2)

        TT_array.append(TT1 + 1j * TT2)
    TT_array = np.array(TT_array)
    TT_array = TT_array.reshape(TT_array.shape[0],1,TT_array.shape[-1])

    return np.array(TT_array)

    
NU_LENSING_MODES = ('omega_m', 'cb', 'cb_linnu', 'cb_recnu')


class NeutrinoLensingSource:
    """Lensing source of the cold-matter (cdm+b) density shells of a PKDGRAV run with linear massive neutrinos.

    GLASS normalises the convergence with 3/2 Omega_m (CAMB omegam, which includes massive neutrinos) and is linear in
    delta, so the physical source Omega_cb delta_cb + Omega_nu delta_nu is obtained by lensing
        delta_lens = f_cb delta_cb + f_nu delta_nu,        f_cb = Omega_cb/Omega_m, f_nu = Omega_nu/Omega_m.
    mode
        'omega_m'  : delta_lens = delta_cb (historical production; kappa C_l high by ~(Omega_m/Omega_cb)^2).
        'cb'       : delta_lens = f_cb delta_cb (cold-matter-only projection; equivalent to an Omega_m0 = Omega_cb
                     prefactor with the full expansion history, as in glass.ext.pkdgrav).
        'cb_linnu' : delta_lens = f_cb delta_cb + f_nu R(k, z_eff) delta_cb, with R = P_cb,nu / P_cb,cb the linear
                     CAMB ratio at k = (l + 1/2)/chi(z_eff), applied per shell in harmonic space up to the multipole
                     beyond which f_nu |R| < tol.  DEPRECATED, diagnostic only: CAMB with 3 degenerate nu (wrong
                     for normal-hierarchy CLASS files), R x nonlinear delta_cb, not supported by make_kappa_cmb.
        'cb_recnu' : delta_lens = f_cb delta_cb + f_nu(a) delta_nu^rec, with delta_nu^rec the exact phase-matched
                     linear neutrino field of the run (nu_reconstruction.LinearNeutrinoLightcone: iSeed + the run's
                     CLASS file, every massive species with its own density weight), reconstructed once per
                     simulation in RAM (grid nu_grid^3, rays at nu_nside, harmonically upsampled), f_cb and
                     f_nu(a) = rho_nu(a) a^3/rho_crit,0 from the CLASS file over the CAMB omegam of the prefactor.
                     The nu term is added only to the shells in `nu_shells` (shells with simulation particles) and
                     only where the shell is not identically zero (empty lightcone shells beyond the replicas).
                     nu_isolate (default): the reconstruction runs in a fresh subprocess, so no OpenMP / thread pool
                     state is left in a process that forks worker pools later (libgomp is not fork-safe).
                     Synthetic shells (`nu_synthetic`: cb-like Gaussian/lognormal fillers without simulation
                     particles, e.g. the z > 2 shells of the Hypatia layout, statistically independent of the N-body
                     phases) get the linear response instead: f_nu(a) R(k, a) delta, R = T_ncdm/T_cdm+b of the run's
                     CLASS file at k = (l + 1/2)/chi(z_eff) (exact in linear theory, where delta_nu = R delta_cb),
                     up to the multipole beyond which f_nu |R| < tol, for shells with z_eff <= nu_synthetic_zmax.
    Only the lensing source changes: distances, the shell windows, IA tidal fields, source clustering and the
    cosmological labels are untouched.  `skip` lists shell indices passed through unchanged (fields that already
    represent total matter).  Baryonified delta_b shells are cold matter: the nu term is added after baryonification.
    """

    def __init__(self, camb_pars, shells, mode='omega_m', nside=None, tol=1e-5, skip=(), sim=None, shell_steps=None,
                 nu_shells=None, nu_grid=256, nu_nside=256, nu_dr=4.0, nu_isolate=True, nu_synthetic=(),
                 nu_synthetic_zmax=4.0):
        if mode not in NU_LENSING_MODES:
            raise ValueError(f'nu lensing mode must be one of {NU_LENSING_MODES}, not {mode!r}')
        self.mode, self.skip, self.tol = mode, set(int(i) for i in skip), tol
        h2 = (camb_pars.H0/100.)**2
        self.omega_m = float(camb_pars.omegam)
        self.omega_nu = float(camb_pars.omnuh2)/h2
        self.f_nu = self.omega_nu/self.omega_m
        self.f_cb = 1. - self.f_nu
        self.lmax, self.R = {}, {}
        self.recon, self.nu_step = None, {}
        if mode == 'cb_linnu' and self.f_nu > 0:
            import camb
            if nside is None:
                raise ValueError("mode 'cb_linnu' needs nside")
            lmax_all = 3*nside - 1
            zeff = np.array([float(s.zeff) for s in shells])
            p = copy.deepcopy(camb_pars)
            p.NonLinear = camb.model.NonLinear_none
            kw = dict(nonlinear=False, hubble_units=False, k_hunit=False, kmax=50., zmax=float(zeff.max()) + 0.5,
                      log_interp=False)
            pcn = camb.get_matter_power_interpolator(p, var1='delta_nonu', var2='delta_nu', **kw)
            pcc = camb.get_matter_power_interpolator(p, var1='delta_nonu', var2='delta_nonu', **kw)
            chi = camb.get_background(p).comoving_radial_distance(zeff)
            ell = np.arange(lmax_all + 1)
            for i, (z, c) in enumerate(zip(zeff, chi)):
                if i in self.skip:
                    continue
                k = np.clip((ell + 0.5)/c, 1e-5, 50.)
                R = pcn.P(z, k)/pcc.P(z, k)
                big = np.nonzero(self.f_nu*np.abs(R) >= tol)[0]
                if big.size:
                    self.lmax[i] = int(big[-1])
                    self.R[i] = R[:self.lmax[i] + 1]
        recon_meta = None
        if mode == 'cb_recnu':
            from .nu_reconstruction import LinearNeutrinoLightcone
            if sim is None or shell_steps is None:
                raise ValueError("mode 'cb_recnu' needs sim (simulation directory) and shell_steps (step of each shell)")
            use = sorted(int(i) for i in (range(len(shells)) if nu_shells is None else nu_shells)
                         if int(i) not in self.skip)
            self.nu_step = {i: int(shell_steps[i]) for i in use}
            self.recon = LinearNeutrinoLightcone(sim, sorted(set(self.nu_step.values())), grid=nu_grid,
                                                 nside=nu_nside, dr=nu_dr, omega_m_norm=self.omega_m,
                                                 isolate=nu_isolate)
            self.f_cb = self.recon.f_cb                 # CLASS Omega_cdm+b / CAMB omegam (differs from 1 - f_nu,CAMB
            self.f_nu = 1. - self.f_cb                  # by <= 2e-5 relative on the pilot runs)
            recon_meta = self.recon.meta
            syn = sorted(int(i) for i in nu_synthetic if int(i) not in self.skip and int(i) not in self.nu_step
                         and float(shells[int(i)].zeff) <= nu_synthetic_zmax)
            if syn:
                from .nu_reconstruction import ClassFile
                if nside is None:
                    raise ValueError("mode 'cb_recnu' with nu_synthetic shells needs nside")
                cls = ClassFile(self.recon.class_file, 1., 1.)
                ell = np.arange(3*nside)
                rho_m0 = self.omega_m*cls.rho_of_a('crit', 1.0)
                for i in syn:
                    a = 1./(1. + float(shells[i].zeff))
                    k = (ell + 0.5)/(cls.chi_of_a(a)*cls.h)                 # h/Mpc
                    resp = cls.rho_of_a('ncdm', a)*a**3/rho_m0*cls.nu_over_cb(a, k)
                    big = np.nonzero(np.abs(resp) >= tol)[0]
                    if big.size:
                        self.lmax[i] = int(big[-1])
                        self.R[i] = resp[:self.lmax[i] + 1]
        self.meta = dict(mode=mode, f_cb=self.f_cb, f_nu=self.f_nu, omega_m=self.omega_m, omega_nu=self.omega_nu,
                         tol=tol, skip=sorted(self.skip), lmax_nu={int(i): v for i, v in self.lmax.items()})
        if recon_meta is not None:
            self.meta.update(nu_shells=sorted(self.nu_step), nu_synthetic_shells=sorted(self.R),
                             nu_synthetic_zmax=nu_synthetic_zmax, reconstruction=recon_meta)

    def __call__(self, i, delta):
        """Lensing source of shell i (index into `shells`) from its delta_cb map (float64 RING map)."""
        if self.mode == 'omega_m' or i in self.skip:
            return delta
        out = self.f_cb*np.asarray(delta, dtype=np.float64)
        if self.mode == 'cb_linnu' and i in self.R:
            nside = hp.npix2nside(out.size)
            lmax = self.lmax[i]
            alm = hp.map2alm(np.asarray(delta, dtype=np.float64), lmax=lmax, iter=0, use_pixel_weights=False)
            out += self.f_nu*hp.alm2map(hp.almxfl(alm, self.R[i]), nside, lmax=lmax)
        elif self.mode == 'cb_recnu' and i in self.nu_step and np.any(delta):
            out += self.recon.map(self.nu_step[i], hp.npix2nside(out.size))
        elif self.mode == 'cb_recnu' and i in self.R and np.any(delta):      # synthetic shell: linear response
            nside = hp.npix2nside(out.size)
            lmax = self.lmax[i]
            alm = hp.map2alm(np.asarray(delta, dtype=np.float64), lmax=lmax, iter=0, use_pixel_weights=False)
            out += hp.alm2map(hp.almxfl(alm, self.R[i]), nside, lmax=lmax)
        return out

    def born_nu_alm(self, weights):
        """sum_i w_i f_nu(a_i) alm(delta_nu,i) over the shells i of WEIGHTS {shell index: w} that carry the nu term
        ('cb_recnu'; None for the other modes): the linear-nu part of a Born convergence (lmax = recon.lmax)."""
        if self.mode != 'cb_recnu':
            return None
        steps = {}
        for i, w in weights.items():
            if int(i) in self.nu_step:
                st = self.nu_step[int(i)]
                steps[st] = steps.get(st, 0.) + float(w)
        return self.recon.weighted_alm(steps)


def iter_lensing_fields(density, shells, camb_pars, nside_maps, *,
                        do_shear=True, lmax=None, shear_planes=None):
    """Stream the same GLASS lensing planes used by compute_lensing_fields.

    ``shear_planes`` optionally selects transforms to evaluate when resuming a
    disk-backed run. All density planes are still propagated in radial order.
    Returned shear has GLASS/HEALPix convention; the survey convention uses
    gamma1 = gamma.real and gamma2 = -gamma.imag.
    """
    if len(density) != len(shells):
        raise ValueError('Density and window counts differ')
    conv = glass.lensing.MultiPlaneConvergence(Cosmology.from_camb(camb_pars))
    previous = -np.inf
    for ss in range(len(density)):
        if shells[ss].zeff <= previous:
            raise ValueError('Lensing windows must be ordered near to far')
        previous = shells[ss].zeff
        conv.add_window(np.asarray(density[ss], dtype=np.float64), shells[ss])
        kappa = np.array(conv.kappa, copy=True)
        gamma = None
        if do_shear and (shear_planes is None or ss in shear_planes):
            gamma = glass.lensing.from_convergence(
                kappa, lmax=lmax or nside_maps*3-1, shear=True)[0]
        yield ss, kappa, gamma


def compute_lensing_fields(density, shells, camb_pars, nside_maps, *,
                           do_kappa=True, do_shear=True, do_IA=False, dtype=None, nu_lensing=None):
    """
    Compute kappa, shear, and/or intrinsic-alignment shear fields
    from a set of density shells using glass.lensing.

    Parameters
    ----------
    density : list of arrays
        Density maps per shell.
    shells : list
        Corresponding shell window definitions.
    camb_pars : dict
        CAMB parameters (for Cosmology.from_camb).
    nside_maps : int
        Healpix nside for the maps.
    do_kappa, do_shear, do_IA : bool
        Control which fields are returned.
    dtype : numpy float dtype or None
        Storage precision of the returned fields (np.float32: kappa float32, shear complex64).  None (default):
        that of the computation.  The computation is the same either way (the multi-plane convergence accumulates
        in the dtype of `density`, the spin-2 transforms in double precision); only the stored shells are rounded.
    nu_lensing : NeutrinoLensingSource or None
        Lensing source of each shell (kappa and shear only; the IA tidal field keeps `density`).  None or mode
        'omega_m': historical production (bit-identical).

    Returns
    -------
    dict
        Dictionary containing requested fields among
        {"kappa", "gamma", "IA_shear"}.
    """
    cosmo = Cosmology.from_camb(camb_pars)
    results = {}

    def alloc(first):      # storage of all shells, laid out like the first one
        dt = first.dtype if dtype is None else np.result_type(dtype, np.complex64 if first.dtype.kind == 'c' else dtype)
        return np.zeros((len(density),) + first.shape, dtype=dt)
    
    if do_kappa or do_shear:
        conv = glass.lensing.MultiPlaneConvergence(cosmo)

        for ss in frogress.bar(range(len(density))):
            if nu_lensing is None or nu_lensing.mode == 'omega_m':
                conv.add_window(density[ss], shells[ss])
            else:
                conv.add_window(nu_lensing(ss, density[ss]).astype(np.asarray(density[ss]).dtype, copy=False),
                                shells[ss])
            kappa = copy.deepcopy(conv.kappa)

            if do_kappa:
                if ss == 0:
                    results["kappa"] = alloc(kappa)
                results["kappa"][ss] = kappa
            
            if do_shear:
                gamma = glass.lensing.from_convergence(kappa, lmax=nside_maps*3-1, shear=True)
                if ss == 0:
                    results["gamma"] = alloc(np.asarray(gamma))
                results["gamma"][ss] = gamma

    if do_IA:
        
        for ss in frogress.bar(range(len(density))):
            
            IA = glass.lensing.from_convergence(
                    density[ss] - np.mean(density[ss]),
                    lmax=nside_maps*3-1,
                    shear=True
                )

            if ss == 0:
                results["IA_shear"] = alloc(np.asarray(IA))
            results["IA_shear"][ss] = IA

    return results


def integrate_field(ngal_glass,field):
    nside_maps = hp.npix2nside(len(field[0]))
    field_tomo = np.zeros((len(ngal_glass),nside_maps**2*12))
    for tomo in range(len(ngal_glass)):
        for i in range(len(field)):
             field_tomo[tomo,:] += ngal_glass[tomo,i] * field[i]  
    return field_tomo


def load_and_baryonify_gower_st_shells(
    path_simulation,
    sims_parameters,
    cosmo_bundle,
    baryons,
    nside_maps,
    shells_info,
    shells,
    overwrite_baryonified_shells = False,
    dens_path = None,
    tsz_path = None,
    halo_catalog_path = None,
):
    """
    Load or create baryonified (or normal) GowerSt2 density shells.

    Parameters
    ----------
    halo_catalog_path : str or path-like, optional
        Halo catalogue used for baryonification. Defaults to
        ``path_simulation/halo_catalog.parquet``.

    Returns
    -------
    density : np.ndarray
        Array of density shells.
    label_baryonification : str
        'baryonified' or 'normal'
    """
    
    if baryons["enabled"]:

        baryons.setdefault('no_calib', True)
        
        bpar, sys = load_or_save_updated_params(path_simulation,baryons['base_params_path'],baryons['filename_new_params'],baryons['values_to_update'], overwrite = False)
        label_baryonification = "baryonified"

        if halo_catalog_path is None:
            halo_catalog_path = os.path.join(path_simulation, "halo_catalog.parquet")
        else:
            halo_catalog_path = os.fspath(halo_catalog_path)
        if tsz_path is None:
            tsz_path = os.path.join(path_simulation, f"tsz_{nside_maps}.npy")
        if dens_path is None:
            dens_path = os.path.join(path_simulation, f"delta_b_{nside_maps}.npy")


        # --- Create halo catalog if missing
        if not os.path.exists(halo_catalog_path):
            print("Creating halo light cone...")
            save_halocatalog(
                shells_info,
                sims_parameters,
                max_redshift=baryons['max_z_halo_catalog'],
                halo_snapshots_path=path_simulation,
                catalog_path=halo_catalog_path,
                log10_mass_limit=baryons.get('catalog_mass_cut'),
                # halo shapes for the halo IA model (make_WL_sample with IA_model='halo')
                include_ia_shapes=baryons.get('include_ia_shapes', True),
            )

        # --- Create baryonified density (and tSZ if needed)
        if overwrite_baryonified_shells and os.path.exists(dens_path):
            try:
                os.remove(dens_path)
            except:
                pass
        if not os.path.exists(dens_path) or (baryons['do_tSZ'] and not os.path.exists(tsz_path)):
            
            halos = load_halo_catalog(
                halo_catalog_path,
                cosmo_bundle['colossus_params'],
                sims_parameters,
                baryons['mass_cut'],
                no_calib = baryons['no_calib'],
            )
            
            make_tsz_and_baryonified_density(
                path_simulation,
                sims_parameters,
                cosmo_bundle['cosmo_pyccl'],
                halos,
                bpar,
                nside_maps,
                shells_info,
                dens_path,
                tsz_path,
                baryons['do_tSZ'],
                shells,
                cosmo_bundle['pars_camb'],
                baryons['mass_cut'],
            )

        density = np.load(dens_path, allow_pickle=True)

    else:
        label_baryonification = "normal"
        if dens_path is None:
            dens_path = os.path.join(path_simulation, f"delta_{nside_maps}.npy")

        if not os.path.exists(dens_path):
            density = make_density_maps(
                shells_info,
                path_simulation,
                dens_path,
                nside_maps,
                shells,
                cosmo_bundle['pars_camb'],
            )
        else:
            density = np.load(dens_path, allow_pickle=True)

    return density, label_baryonification


def baryonforge_cosmology(cosmo_pyccl, sims_parameters):
    """The CCL cosmology and the cosmology dict of BaryonForge. Its two-halo term requires a linear-P(k) CCL
    cosmology (cosmology.read_sims_params builds a CAMB/Mead2020 one): same parameters and configuration,
    matter_power_spectrum='linear'."""
    if cosmo_pyccl._config_init_kwargs.get('matter_power_spectrum') != 'linear':
        cosmo_pyccl = ccl.Cosmology(**{**cosmo_pyccl._params_init_kwargs, **cosmo_pyccl._config_init_kwargs,
                                       'matter_power_spectrum': 'linear'})
    cdict = {"w0": sims_parameters["w0"], "wa": sims_parameters["wa"], "Omega_m": sims_parameters["Omega_m"],
             "sigma8": sims_parameters["sigma_8"], "h": sims_parameters["h"], "n_s": sims_parameters["n_s"],
             "Omega_b": sims_parameters["Omega_b"], "dark_energy_model": "ppf"}
    return cosmo_pyccl, cdict


def paint_tsz(ra, dec, M, z, bpar, cosmo_pyccl, cdict, nside, njobs=16):
    """Paint halos into a full-sky Compton-y map. M in physical Msun (FoF or M200c, as appropriate)."""
    mask = np.isfinite(M) & (M > 0)
    ra, dec, M, z = ra[mask], dec[mask], M[mask], z[mask]
    halos_ = bfn.utils.HaloLightConeCatalog(ra, dec, M, z, cosmo=cdict)
    Gas = bfn.Profiles.Gas(**bpar)
    DMB = bfn.Profiles.DarkMatterBaryon(**bpar, twohalo=0 * bfn.Profiles.TwoHalo(**bpar))
    PRS = bfn.Profiles.Pressure(gas=Gas, darkmatterbaryon=DMB)
    PRS = PRS * (1 - bfn.Profiles.Thermodynamic.NonThermalFrac(**bpar))
    PRS = bfn.Profiles.ThermalSZ(PRS)
    PRS = bfn.Profiles.misc.ComovingToPhysical(PRS, factor=-3)
    PRS = bfn.utils.ConvolvedProfile(PRS, bfn.utils.HealPixel(NSIDE=nside))
    PRS = bfn.utils.TabulatedProfile(PRS, cosmo_pyccl)
    zmin, zmax = float(z.min()), float(z.max())
    PRS.setup_interpolator(z_min=max(1e-4, zmin), z_max=zmax + 0.01, N_samples_z=10, z_linear_sampling=True,
                           R_min=1e-4, R_max=300, N_samples_R=2000, verbose=False)
    shell = bfn.utils.LightconeShell(np.zeros(hp.nside2npix(nside), dtype=np.float64), cosmo=cdict)
    runner = bfn.Runners.PaintProfilesShell(halos_, shell, epsilon_max=bpar["epsilon_max"], model=PRS, verbose=False)
    jobs = min(njobs, max(1, len(M) // 5000))
    if jobs <= 1:
        return np.asarray(runner.process(), dtype=np.float64), int(mask.sum())
    import joblib
    with joblib.parallel_backend("loky"):
        return np.asarray(bfn.utils.SplitJoinParallel(runner, njobs=jobs).process(), dtype=np.float64), int(mask.sum())


def make_tsz_and_baryonified_density(
    path_simulation: str,
    sims_parameters: dict,
    cosmo_pyccl,
    halos: dict,
    bpar: dict,
    nside_maps: int,
    shells_info: dict,
    dens_path: str,
    tsz_path: str,
    do_tSZ: bool,
    shells,
    camb_pars,
    min_mass: float = 13,                      # Msun/h threshold after FoF->SO
    njobs: int = 16,
    particles = None,
):

    """
    Build (if missing) tSZ map and baryonified density shells, saving them to disk.
    Returns the density array for downstream lensing.

    Outputs
    -------
    tsz file:  path_simulation + f"/tsz_{nside_maps}.npy"
    dens file: path_simulation + f"/density_b_{nside_maps}_{noise_rel}.npy"
    """
    cosmo_pyccl, cdict = baryonforge_cosmology(cosmo_pyccl, sims_parameters)
  
    # ---------- tSZ ----------
    if do_tSZ:
        if not os.path.exists(tsz_path):
            print ('creating a tSZ map --')
            mask = (halos['M'] > 10**min_mass)
            painted_shell = paint_tsz(
                halos["ra"][mask], halos["dec"][mask], halos['M'][mask], halos["z"][mask],
                bpar, cosmo_pyccl, cdict, nside_maps, njobs=njobs)
            np.save(tsz_path, painted_shell)

            
            
    # ---------- Baryonified density shells ----------
    if not os.path.exists(dens_path):
        print ('baryonifying shells --')
        np.save(dens_path, baryonify_density_shells(path_simulation, sims_parameters, cosmo_pyccl, halos, [bpar],
                                                    nside_maps, shells_info, shells, camb_pars,
                                                    particles=particles)[0])


def baryonify_shell(runner, models, chunk=2000):
    """[BaryonifyShell(catalogue, shell, epsilon_max, model).process() for model in models] with the catalogue,
    shell and epsilon_max of RUNNER, same results.  Instead of one halo at a time, the (halo, pixel) pairs of
    CHUNK halos are built at once and shared by all models (they do not depend on the baryon parameters), the
    displacement table is evaluated on all pairs, and the pixel offsets are summed in halo order as in process().
    Models without property keys (p_keys) only, as in production."""
    orig_map, NSIDE = runner.LightconeShell.map, runner.LightconeShell.NSIDE
    if np.allclose(orig_map, 0):
        return [orig_map for _ in models]
    c = runner.cosmo
    extra = {}
    if c['w0'] != -1 or c['wa'] != 0:   # CAMB needs the PPF dark energy when w crosses -1 (w0waCDM), as in cosmology.py;
        extra = dict(extra_parameters={'camb': {'dark_energy_model': 'ppf'}})   # LCDM unchanged
    cosmo = ccl.Cosmology(Omega_c=c['Omega_m'] - c['Omega_b'], Omega_b=c['Omega_b'], h=c['h'], sigma8=c['sigma8'],
                          n_s=c['n_s'], w0=c['w0'], wa=c['wa'], matter_power_spectrum='linear', **extra)
    cosmo.compute_sigma()
    cat = runner.HaloLightConeCatalog.cat
    z_t = np.linspace(0, np.max(cat['z']) + 0.1, 1000)
    D_a = CubicSpline(z_t, ccl.angular_diameter_distance(cosmo, 1/(1 + z_t)))
    pix_offsets = [np.zeros([orig_map.size, 3]) for _ in models]
    for start in range(0, cat.size, chunk):
        M, z = cat['M'][start:start + chunk], cat['z'][start:start + chunk]
        a = 1/(1 + z)
        R = np.array([runner.mass_def.get_radius(cosmo, M_j, a_j) for M_j, a_j in zip(M, a)])    # physical Mpc
        D = D_a(z)
        vec_h = hp.ang2vec(cat['ra'][start:start + chunk], cat['dec'][start:start + chunk], lonlat=True)
        pixind = []
        for j in range(len(M)):
            p = hp.query_disc(NSIDE, vec_h[j], R[j]*runner.epsilon_max/D[j], inclusive=False, nest=False)
            if p.size < 4:
                p = hp.get_interp_weights(NSIDE, cat['ra'][start + j], cat['dec'][start + j], lonlat=True)[0]
                # process() adds with a buffered fancy +=: a repeated pixel receives the last offset only
                last = len(p) - 1 - np.unique(p[::-1], return_index=True)[1]
                p = p[np.sort(last)]
            pixind.append(p)
        owner = np.repeat(np.arange(len(M)), [len(p) for p in pixind])
        pixind = np.concatenate(pixind)
        vec = np.stack(hp.pix2vec(nside=NSIDE, ipix=pixind), axis=1)
        pos = vec*D[owner][:, None]
        diff = pos - vec_h[owner]*D[owner][:, None]
        r_sep = np.sqrt(np.sum(diff**2, axis=1))
        a_p = a[owner]
        for model, offsets in zip(models, pix_offsets):
            # model.displacement(r_sep/a, M, a) * a of every pair (Baryonification2D._readout, comoving R)
            R_c = np.array([model.mass_def.get_radius(model.cosmo, M_j, a_j)/a_j for M_j, a_j in zip(M, a)])
            r = r_sep/a_p
            displ = model.interp_d((np.log(1/a_p)*1.0, np.log(M)[owner]*1.0, np.log(r)))
            offset = np.where(r < model.epsilon_max*R_c[owner], displ, 0)*a_p
            offset = offset[:, None]*(diff/r_sep[:, None])
            offset = np.where(np.isfinite(offset), offset, 0)
            nw_pos = pos + offset
            offset = nw_pos/np.sqrt(np.sum(nw_pos**2, axis=1))[:, None] - vec
            for k in range(3):
                np.add.at(offsets[:, k], pixind, offset[:, k])
    new_maps = []
    for offsets in pix_offsets:
        new_vec = np.stack(hp.pix2vec(NSIDE, np.arange(orig_map.size)), axis=1) + offsets
        new_ang = np.stack(hp.vec2ang(new_vec, lonlat=True), axis=1)
        p_pix = np.where(orig_map != 0)[0]
        c_pix, c_weight = hp.get_interp_weights(NSIDE, new_ang[p_pix, 0], new_ang[p_pix, 1], lonlat=True)
        new_map = regrid_pixels_hpix(np.zeros(orig_map.size, dtype=float), orig_map[p_pix], c_pix.T, c_weight.T)
        assert np.isclose(np.sum(new_map), np.sum(orig_map))
        new_maps.append(new_map)
    return new_maps


_BARYON_STATE = {}


def _baryonify_density_shell(i):
    """(i, density contrast of shell i (low-to-high redshift order) for every parameter set of _BARYON_STATE);
    None if the shell has no particle file (generated later as a lognormal shell)."""
    st = _BARYON_STATE
    cosmo_pyccl, halos, nside_maps = st['cosmo_pyccl'], st['halos'], st['nside_maps']
    zmin = float(st['z_near'][i]) + (1e-6 if i == 0 else 0.0)
    zmax = float(st['z_far'][i])
    if st['particles'] is None:
        # read it from Gower St format ---------
        try:
            path = st['path_simulation'] + '/particles_{0}_4096.parquet'.format(int(st['steps'][i]))
            counts = np.array(pd.read_parquet(path)).flatten()
        except FileNotFoundError:
            path = st['path_simulation'] + '/run.{:05d}.lightcone.npy'.format(int(st['steps'][i]))
            if not os.path.exists(path):
                return i, None
            counts = np.load(path)*1.
        nside_original = hp.npix2nside(counts.size)
        p = hp.sphtfunc.pixwin(nside_original)
        alm = hp.map2alm(counts, lmax=nside_maps*2)
        alm_scaled = hp.almxfl(alm, 1/p[: nside_maps*2])
        counts = hp.alm2map(alm_scaled, nside=nside_maps, pixwin=True)*(nside_original/nside_maps)**2
    else:
        # use provided particl counts
        counts = copy.deepcopy(st['particles'][i])

    if "shell_index" in halos:
        mask_z = (halos["shell_index"] == i) & (halos["z"] > zmin) & (halos["z"] < zmax)
    else:
        mask_z = (halos["z"] > zmin) & (halos["z"] < zmax)
    maps_ = [counts]*len(st['bpars'])
    if len(halos["z"][mask_z]) > 1:
        # shell thickness for projection cutoff
        chi = ccl.comoving_radial_distance
        shell_thickness = chi(cosmo_pyccl, 1.0 / (1.0 + zmax)) - chi(cosmo_pyccl, 1.0 / (1.0 + zmin))
        models = []
        for bpar in st['bpars']:
            bpar = {**bpar, 'proj_cutoff': float(shell_thickness / 2.0)}
            Pix = bfn.utils.HealPixel(NSIDE=nside_maps)
            DMO = bfn.ConvolvedProfile(bfn.Profiles.DarkMatterOnly(**bpar), Pix)
            DMB = bfn.ConvolvedProfile(bfn.Profiles.DarkMatterBaryon(**bpar), Pix)
            Displacement = bfn.Profiles.Baryonification2D(DMO, DMB, cosmo=cosmo_pyccl, epsilon_max=bpar["epsilon_max"])
            try:
                Displacement.setup_interpolator(
                    z_min=zmin, z_max=zmax, N_samples_z=2, z_linear_sampling=True,
                    R_min=1e-4, R_max=300, N_samples_R=2000, verbose=False
                )
            except Exception:
                Displacement.setup_interpolator(
                    z_min=zmin, z_max=zmax, N_samples_z=2, z_linear_sampling=True,
                    R_min=1e-9, R_max=2000, N_samples_R=4000, verbose=False
                )
            models.append(Displacement)
        halos_ = bfn.utils.HaloLightConeCatalog(
            halos["ra"][mask_z], halos["dec"][mask_z], halos["M"][mask_z], halos["z"][mask_z], cosmo=st['cdict'])
        shell = bfn.utils.LightconeShell(map=counts, cosmo=st['cdict'])
        # the (halo, pixel) pairs depend on epsilon_max only: one pass per distinct epsilon_max
        for epsilon_max in dict.fromkeys(bpar["epsilon_max"] for bpar in st['bpars']):
            use = [k for k, bpar in enumerate(st['bpars']) if bpar["epsilon_max"] == epsilon_max]
            runner = bfn.Runners.BaryonifyShell(halos_, shell, epsilon_max=epsilon_max, model=models[use[0]])
            for k, new_map in zip(use, baryonify_shell(runner, [models[k] for k in use])):
                maps_[k] = new_map
    return i, [((m / np.mean(m)) - 1.0 if np.mean(m) != 0 else 0.0 * m).astype(np.float32) for m in maps_]


def baryonify_density_shells(path_simulation, sims_parameters, cosmo_pyccl, halos, bpars, nside_maps, shells_info,
                             shells, camb_pars, particles=None, nproc=1, seed=None):
    """Baryonified density shells (float32, low-to-high redshift) for each baryon parameter set in BPARS.
    The particle shells are read and downgraded once for all parameter sets, and the halo geometry of every
    shell is shared by the parameter sets (baryonify_shell); shells are processed in NPROC forked processes.
    Shells without particle files are lognormal (add_shells with SEED), the same for every parameter set; their
    indices are left in maps._BARYON_STATE['lognormal_shells'] after the call."""
    cosmo_pyccl, cdict = baryonforge_cosmology(cosmo_pyccl, sims_parameters)
    _BARYON_STATE.clear()
    _BARYON_STATE.update(path_simulation=path_simulation, cosmo_pyccl=cosmo_pyccl, halos=halos, bpars=bpars,
                         nside_maps=nside_maps, particles=particles, cdict=cdict, steps=shells_info["Step"][::-1],
                         z_near=shells_info["z_near"][::-1], z_far=shells_info["z_far"][::-1])
    nshell = len(shells_info["Step"])
    density = [np.empty((nshell, hp.nside2npix(nside_maps)), np.float32) for _ in bpars]
    missing = []
    pool = None if nproc == 1 else fork_pool(nproc)
    try:
        # each shell is stored as soon as it arrives: one copy of the output in memory
        for i, maps_ in (map(_baryonify_density_shell, frogress.bar(range(nshell))) if pool is None else
                         pool.imap_unordered(_baryonify_density_shell, range(nshell))):
            if maps_ is None:
                missing.append(i)
            for d, m in zip(density, maps_ or []):
                d[i] = m
    finally:
        if pool is not None:
            pool.terminate()
    _BARYON_STATE['lognormal_shells'] = sorted(missing)    # read by the driver: which shells are not particle-based
    if missing:
        # lognormal shells (one correlated realisation) at their own position in the shell order
        missing.sort()
        print('generate steps', [int(shells_info["Step"][::-1][i]) for i in missing])
        maps_ = add_shells(camb_pars, nside_maps=nside_maps, missing_shells=[shells[i] for i in missing], seed=seed)
        for d in density:
            d[missing] = maps_
    return density






def cmb_lensing_from_glass_plus_gaussian(
    zeff_glass,
    density,
    shells,
    theory,
    cosmo_bundle,
    nside_maps,
    z_max_born=2.5,
    diagnostics_lmax=2000,
    nonlinear=True,
    seed=None,
):
    """
    Build a CMB lensing convergence map by:
      (1) multi-plane convergence from simulated shells up to z_max_born using GLASS
      (2) adding the missing high-z contribution as a Gaussian realization drawn from theory

    Parameters
    ----------
    zeff_glass : array-like
        Effective redshift per shell/window (same ordering as `density` and `shells`).
    density : sequence of array-like
        Overdensity maps per shell (HEALPix, length = 12*nside_maps^2).
    shells : sequence of glass.shells.RadialWindow (or compatible)
        Windows corresponding to each shell.
    theory : object
        Your theory helper with:
          - theory.results.conformal_time(0), theory.results.tau_maxvis,
          - theory.results.redshift_at_comoving_radial_distance(chi),
          - theory.set_Wcmb(),
          - theory.cl_kk_log(nonlinear=..., zmax=...).
    cosmo_bundle : dict-like
        Must contain 'pars_camb' (CAMBparams) used to build glass.Cosmology.
    nside_maps : int
        HEALPix NSIDE of the maps.
    z_max_born : float
        Max redshift up to which simulated shells are included as “low-z” part.
    diagnostics_lmax : int
        Multipole up to which diagnostics ratio is returned (uses hp.anafast output).
    nonlinear : bool
        Passed to theory.cl_kk_log.
    seed : int or None
        Random seed for synfast (high-z Gaussian completion).

    Returns
    -------
    cmb_lensing_map : np.ndarray
        Final kappa map = kappa_lowz + Gaussian completion, shape (12*nside_maps^2,).
    diagnostics : np.ndarray
        Ratio (Cl_measured / (Cl_theory_lowz * pixwin^2)) for ell < diagnostics_lmax.
    meta : dict
        Useful bookkeeping: imax, z_cmb, z_cut_used, cl_z_max, cl_full, cl_missing.
    """
    zeff_glass = np.asarray(zeff_glass, dtype=float)
    npix = 12 * nside_maps**2

    if len(density) != len(shells) or len(density) != len(zeff_glass):
        raise ValueError("density, shells, and zeff_glass must have the same length.")

    # --- CMB distance/redshift from CAMB results
    chi_cmb = theory.results.conformal_time(0) - theory.results.tau_maxvis
    z_cmb = float(theory.results.redshift_at_comoving_radial_distance(chi_cmb))

    # --- choose last shell index included in the low-z part
    idx = np.where(zeff_glass > z_max_born)[0]
    if len(idx) == 0:
        raise ValueError(f"No shell has zeff > z_max_born={z_max_born}. Increase z_max_born?")
    imax = int(idx[0])

    # --- GLASS multipane convergence up to z_max_born, then propagate to source at z_cmb
    cosmo = Cosmology.from_camb(cosmo_bundle["pars_camb"])
    conv = glass.lensing.MultiPlaneConvergence(cosmo)

    for ss in range(imax + 1):
        m = np.asarray(density[ss], dtype=np.float64)
        if m.size != npix:
            raise ValueError(
                f"density[{ss}] has size {m.size}, expected {npix} for nside={nside_maps}."
            )
        conv.add_window(m, shells[ss])

    conv.add_plane(np.zeros(npix, dtype=np.float64), z_cmb)
    kappa_lowz = np.asarray(conv.kappa, dtype=np.float64)

    # --- theory spectra: low-z truncated and full to CMB
    theory.set_Wcmb()
    z_cut_used = float(zeff_glass[imax])  # keep consistent with your current convention

    cl_z_max = np.asarray(theory.cl_kk_log(nonlinear=nonlinear, zmax=z_cut_used), dtype=float)
    cl_full  = np.asarray(theory.cl_kk_log(nonlinear=nonlinear, zmax=z_cmb), dtype=float)

    # --- diagnostics: compare measured low-z Cl to theory low-z Cl (incl pixel window)
    cl_ref = hp.anafast(kappa_lowz)
    ell_max_diag = min(diagnostics_lmax, len(cl_ref), len(cl_z_max), len(hp.pixwin(nside_maps)) )

    cl_pix = hp.pixwin(nside_maps)
    diagnostics = cl_ref[:ell_max_diag] / (cl_z_max[:ell_max_diag] * cl_pix[:ell_max_diag] ** 2)

    # --- missing high-z contribution (clip negatives to avoid synfast issues)
    cl_missing = cl_full - cl_z_max
    cl_missing = np.clip(cl_missing, 0.0, None)

    # healpy synfast expects C_ell starting at ell=0
    if cl_missing[0] != 0.0:
        # Your spectra may start at ell=1; force ell=0 to zero safely
        cl_missing = np.asarray(cl_missing)
        if cl_missing.shape[0] > 0:
            cl_missing[0] = 0.0

    if seed is not None:
        np.random.seed(seed)

    kappa_hi = hp.synfast(cl_missing, nside_maps, new=True)
    cmb_lensing_map = kappa_lowz + kappa_hi

    meta = dict(
        imax=imax,
        z_cmb=z_cmb,
        chi_cmb=float(chi_cmb),
        z_cut_used=z_cut_used,
        cl_z_max=cl_z_max,
        cl_full=cl_full,
        cl_missing=cl_missing,
    )

    return cmb_lensing_map, diagnostics, meta


# ---------------------------------------------------------------------------------------------------------------
# CMB lensing convergence (production: NSIDE 2048, ell <= 4096, baryons from the existing NSIDE_lo fields)
# ---------------------------------------------------------------------------------------------------------------

def _read_counts(path_simulation, step):
    """Particle counts of a lightcone step (Gower St parquet or Hypatia run.NNNNN.lightcone.npy)."""
    path = os.path.join(path_simulation, f'particles_{int(step)}_4096.parquet')
    if os.path.exists(path):
        return np.array(pd.read_parquet(path)).flatten()*1.
    return np.load(os.path.join(path_simulation, f'run.{int(step):05d}.lightcone.npy'))*1.


def _kappa_native_shell(args):
    """delta at nside (sum of the native sub-pixels) and, for baryon shells, the harmonic downgrade to nside_lo
    used inside the baryonification (make_tsz_and_baryonified_density)."""
    path_simulation, step, nside, nside_lo = args
    counts = _read_counts(path_simulation, step)
    c = hp.ud_grade(counts, nside, power=-2)
    d = (c/c.mean() - 1).astype(np.float32)
    d_lo = None
    if nside_lo:
        nside_native = hp.npix2nside(counts.size)
        p = hp.sphtfunc.pixwin(nside_native)
        alm = hp.almxfl(hp.map2alm(counts, lmax=2*nside_lo), 1/p[:2*nside_lo])
        c_lo = hp.alm2map(alm, nside=nside_lo, pixwin=True)*(nside_native/nside_lo)**2
        d_lo = c_lo/c_lo.mean() - 1
    return d, d_lo



def _single_thread_worker():
    """Pool initializer: OpenMP/BLAS to 1 thread.  A forked child of a parent that has already used OpenMP
    (healpy) deadlocks in its first multi-threaded OpenMP region (libgomp is not fork-safe)."""
    from threadpoolctl import threadpool_limits
    global _THREAD_LIMIT
    _THREAD_LIMIT = threadpool_limits(1)


def fork_pool(nproc):
    """multiprocessing fork Pool whose workers run OpenMP/BLAS single-threaded (see _single_thread_worker)."""
    return multiprocessing.get_context('fork').Pool(nproc, initializer=_single_thread_worker)


def make_kappa_cmb(path_simulation, shells, steps, cosmo_bundle, delta_b=None, nside=2048, z_born=2.0,
                   z_baryon=1.5, ell_edge=100, l_exact=0, seed=None, nproc=16, nu_lensing=None):
    """
    Noiseless CMB lensing convergence (Born, source at z = 1100) at NSIDE `nside`, ell <= 2 nside:

        kappa = sum_i q_i delta_i              native shells z < z_born, particle counts summed to `nside`
              + Delta_b                        baryons: sum_i q_i (delta_b,i - delta_DMO,i) from the existing
                                               NSIDE_lo baryonified fields (ell <= 2 NSIDE_lo), upgraded
              + (T_edge - 1) kappa_b,shells    ell > 2 NSIDE_lo: the baryon power transfer
                                               T = sqrt(C(b) / C(DMO)) of the baryon shells, averaged over the
                                               last ell_edge multipoles below 2 NSIDE_lo, held constant above
                                               (no step at 2 NSIDE_lo; no extrapolation of the trend, which the
                                               NSIDE_lo baryonification does not resolve near its Nyquist
                                               scale; FLAMINGO: C_kk +0.2% at ell 2100 to +2.3% at 4000 vs
                                               the true hydro, against +1.9% to +4.1% without the term)
              + coshirex.ladder_kappa          lognormal shells z_born -> 1100 (fast Limber mode by default);
                                               independent of the baryon field.

    delta_DMO,i is recomputed from the counts with the harmonic downgrade used inside the baryonification, so
    the difference is exactly the baryon displacement.

    Parameters
    ----------
    path_simulation : str
        Folder with the particle counts (run.NNNNN.lightcone.npy or particles_N_4096.parquet).
    shells : list of glass.shells.RadialWindow
        Shell windows, low redshift first (build_shells).
    steps : sequence of int
        Simulation step of each shell (same order: shells_info['Step'][::-1]).
    cosmo_bundle : dict
        Must contain 'pars_camb'.
    delta_b : dict {label: array (n_shells, 12 NSIDE_lo^2)} or None
        Baryonified density fields (e.g. {0: np.load('delta_b_1024_0.npy', mmap_mode='r'), 1: ...}), same shell
        order.  None: dark-matter only.
    nside : int
        Output NSIDE (ell_max = 2 nside).
    z_born : float
        Native shells with upper edge <= z_born; the lognormal ladder starts at the last one.
    z_baryon : float
        Shells with lower edge < z_baryon carry the baryon correction (max_z_halo_catalog); with several
        delta_b fields, only the shells that differ between them (the others were not baryonified).
    ell_edge : int
        The baryon transfer above 2 NSIDE_lo is its mean over 2 NSIDE_lo - ell_edge <= ell < 2 NSIDE_lo.
    l_exact : int
        Passed to coshirex.ladder_kappa (0: fast; X: ell <= X conditioned on the simulated shells).
    seed : int or None
        Ladder seed.
    nproc : int
        Processes reading the native shells.
    nu_lensing : NeutrinoLensingSource or None
        Lensing source of the NATIVE (N-body, z < z_born) part only: mode 'cb' scales it (DMO counts, Delta_b and
        the edge transfer term) by f_cb; 'cb_recnu' also adds sum_i q_i f_nu(a_i) delta_nu,i over the native shells
        that carry the reconstructed nu term (ell <= 3 nu_nside - 1).  The coshirex ladder (z > z_born) is CAMB
        total matter and is never rescaled (no double counting).  None or 'omega_m': historical (bit-identical).
        'cb_linnu' is not supported here.

    Returns
    -------
    kappa : dict {'dmo': map, label: map for each delta_b}   float32, RING, 12 nside^2
    meta : dict   z_start of the ladder, shells used, baryon transfer per label
    """
    import multiprocessing
    from .coshirex import born_weights, ladder_kappa

    pars = cosmo_bundle['pars_camb']
    base = [i for i in range(len(shells)) if np.max(shells[i].za) <= z_born + 1e-6]
    q = born_weights([shells[i] for i in base], pars)
    nu_active = nu_lensing is not None and nu_lensing.mode != 'omega_m'
    if nu_active and nu_lensing.mode == 'cb_linnu':
        raise NotImplementedError("make_kappa_cmb: nu_lensing mode 'cb_linnu' is not supported (use 'cb' or 'cb_recnu')")
    if nu_active:
        q_native = np.asarray(q, dtype=np.float64)
        q = q_native*nu_lensing.f_cb               # cold-matter part of the native shells (counts, Delta_b, edge term)
    nside_lo = hp.npix2nside(next(iter(delta_b.values())).shape[1]) if delta_b else 0
    bary = [i for i in base if delta_b and np.min(shells[i].za) < z_baryon]
    if delta_b and len(delta_b) > 1:              # shells outside the baryonification are identical in all draws
        fields = list(delta_b.values())
        bary = [i for i in bary if not all(np.array_equal(fields[0][i], other[i]) for other in fields[1:])]

    # conditioning shells for l_exact > 0: the last native shells within 400 Mpc/h
    background = camb.get_background(pars)
    chi = np.array([background.comoving_radial_distance(shells[i].zeff) for i in base])*pars.H0/100.
    keep = [i for k, i in enumerate(base) if chi[-1] - chi[k] < 400.] if l_exact else []

    npix, npix_lo = 12*nside**2, 12*nside_lo**2
    kappa_dmo, kappa_bshells = np.zeros(npix), np.zeros(npix)
    kappa_lo = np.zeros(npix_lo)
    diff = {label: np.zeros(npix_lo) for label in (delta_b or {})}
    last = {}
    jobs = [(path_simulation, steps[i], nside, nside_lo if i in bary else 0) for i in base]
    with fork_pool(nproc) as pool:
        for i, w, (d, d_lo) in zip(base, q, pool.imap(_kappa_native_shell, jobs)):
            kappa_dmo += w*d
            if i in keep:
                last[i] = d
            if d_lo is not None:
                kappa_bshells += w*d
                kappa_lo += w*d_lo
                for label, fields in delta_b.items():
                    diff[label] += w*(np.asarray(fields[i], dtype=np.float64) - d_lo)

    nu_meta = None
    if nu_active:
        alm_nu = nu_lensing.born_nu_alm({i: w for i, w in zip(base, q_native)})
        if alm_nu is not None:
            lmax_nu = hp.Alm.getlmax(alm_nu.size)
            kappa_dmo += hp.alm2map(alm_nu, nside, lmax=lmax_nu)
        nu_meta = dict(mode=nu_lensing.mode, f_cb=nu_lensing.f_cb,
                       nu_shells=[i for i in base if i in nu_lensing.nu_step], ladder_rescaled=False)
        if nu_lensing.mode == 'cb_recnu':
            nu_meta['native_without_nu'] = [i for i in base if i not in nu_lensing.nu_step]
            if nu_meta['native_without_nu']:
                print(f"WARNING make_kappa_cmb: native shells {nu_meta['native_without_nu']} carry no linear-nu term")
    z_start = float(np.max(shells[base[-1]].za))
    kappa_dmo += ladder_kappa(pars, z_start, nside, seed=seed, l_exact=l_exact,
                              last_shells=[last[i] for i in keep] or None,
                              last_windows=[shells[i] for i in keep] or None)
    kappa = {'dmo': kappa_dmo.astype(np.float32)}
    meta = dict(z_start=z_start, native_shells=base, baryon_shells=bary, transfer={})
    if nu_meta is not None:
        meta['nu_lensing'] = nu_meta
    if not bary:
        return kappa, meta

    lmax, lmax_lo = 2*nside, 2*nside_lo
    ell = np.arange(lmax + 1)
    alm_bshells = hp.map2alm(kappa_bshells, lmax=lmax, iter=0)
    alm_lo = hp.map2alm(kappa_lo, lmax=lmax_lo)
    upgrade = hp.pixwin(nside, lmax=lmax_lo)/hp.pixwin(nside_lo, lmax=lmax_lo)
    index_lo = hp.Alm.getidx(lmax, *hp.Alm.getlm(lmax_lo))
    for label in delta_b:
        alm_diff = hp.map2alm(diff[label], lmax=lmax_lo)
        transfer = np.sqrt(hp.alm2cl(alm_lo + alm_diff)/hp.alm2cl(alm_lo))
        t_edge = float(transfer[lmax_lo - ell_edge:lmax_lo].mean())     # (ell = 2 NSIDE_lo is zeroed in the downgrade)
        correction = hp.almxfl(alm_bshells, np.where(ell > lmax_lo, t_edge - 1., 0.))
        correction[index_lo] += hp.almxfl(alm_diff, upgrade)
        kappa[label] = (kappa_dmo + hp.alm2map(correction, nside, lmax=lmax)).astype(np.float32)
        meta['transfer'][label] = dict(T_edge=t_edge, T_1000=float(transfer[900:1101].mean()),
                                       T_1600=float(transfer[1500:1701].mean()))
    return kappa, meta
