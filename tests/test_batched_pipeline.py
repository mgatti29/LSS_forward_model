"""Regression tests of the batched paths against the reference implementations.

* maps.baryonify_shell == BaryonForge BaryonifyShell.process(), bitwise, for several baryon parameter sets and
  epsilon_max values (baryonify_shell reads BaryonForge internals: model.interp_d, runner.mass_def);
* maps.baryonify_density_shells keeps a shell without particle file at its own position;
* maps.add_shells is reproducible for a given seed and leaves the caller's CAMB parameters unmodified;
* maps.compute_lensing_fields(dtype=np.float32) stores the double-precision fields rounded once;
* halo_ia.make_halo_IA_numerators == iter_IA_halo_sources + make_halo_IA_numerator target by target, for targets
  with different n(z) supports grouped in either order, with and without a shell_index column.
"""
import copy
import os

import healpy as hp
import numpy as np
import pyarrow.parquet as pq
import pyccl as ccl
import pytest
from astropy.cosmology import Flatw0waCDM

import BaryonForge as bfn
from LSS_forward_model import maps
from LSS_forward_model.cosmology import recover_shell_info
from LSS_forward_model.halo_ia import build_IA_halo_sources_from_catalog, make_halo_IA_numerator, \
    make_halo_IA_numerators
from test_halo_lightcone_inputs import MAX_Z, build, make_simulation, sims_parameters

SP = sims_parameters("wcdm")      # BaryonForge's own CCL cosmology (fluid dark energy) cannot cross w = -1


def linear_cosmology(sp=SP):
    return ccl.Cosmology(Omega_c=sp["Omega_cdm"], Omega_b=sp["Omega_b"], h=sp["h"], sigma8=sp["sigma_8"],
                         n_s=sp["n_s"], w0=sp["w0"], wa=sp["wa"], matter_power_spectrum="linear",
                         extra_parameters={"camb": {"dark_energy_model": "ppf"}})


# ---------------------------------------------------------------------------
# baryonify_shell vs BaryonifyShell.process()
# ---------------------------------------------------------------------------

def displacement_model(bpar, cosmo, nside, zmin, zmax):
    Pix = bfn.utils.HealPixel(NSIDE=nside)
    DMO = bfn.ConvolvedProfile(bfn.Profiles.DarkMatterOnly(**bpar), Pix)
    DMB = bfn.ConvolvedProfile(bfn.Profiles.DarkMatterBaryon(**bpar), Pix)
    model = bfn.Profiles.Baryonification2D(DMO, DMB, cosmo=cosmo, epsilon_max=bpar["epsilon_max"])
    model.setup_interpolator(z_min=zmin, z_max=zmax, N_samples_z=2, z_linear_sampling=True,
                             R_min=1e-4, R_max=300, N_samples_R=2000, verbose=False)
    return model


def test_baryonify_shell_matches_process():
    nside, zmin, zmax = 128, 0.05, 0.15
    rng = np.random.default_rng(3)
    cosmo, cdict = maps.baryonforge_cosmology(linear_cosmology(), SP)
    n = 150
    halos = bfn.utils.HaloLightConeCatalog(rng.uniform(0, 360, n), np.degrees(np.arcsin(rng.uniform(-1, 1, n))),
                                           10**rng.uniform(13, 15, n), rng.uniform(zmin, zmax, n), cosmo=cdict)
    shell = bfn.utils.LightconeShell(map=rng.poisson(30., hp.nside2npix(nside)).astype(float), cosmo=cdict)
    base = dict(np.load(os.path.join(os.path.dirname(maps.__file__), "..", "Data",
                                     "Baryonification_default_parameters.npy"), allow_pickle=True).item())
    base["proj_cutoff"] = 50.0
    sets = [dict(base, M_c=10**13.5, theta_ej=4.0, eta=0.2), dict(base, M_c=10**15.0, theta_ej=8.0, eta=0.5)]
    for epsilon_max in (base["epsilon_max"], 6):       # 6: small discs, the <4-pixel fallback is used
        models = [displacement_model(dict(b, epsilon_max=epsilon_max), cosmo, nside, zmin, zmax) for b in sets]
        runner = bfn.Runners.BaryonifyShell(halos, shell, epsilon_max=epsilon_max, model=models[0])
        for model, new in zip(models, maps.baryonify_shell(runner, models, chunk=40)):
            ref = bfn.Runners.BaryonifyShell(halos, shell, epsilon_max=epsilon_max, model=model).process()
            assert np.array_equal(new, ref)
            assert not np.array_equal(ref, shell.map)


# ---------------------------------------------------------------------------
# baryonify_density_shells: missing particle shells
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("nproc", [1, 2])
def test_missing_particle_shell_keeps_its_position(tmp_path, monkeypatch, nproc):
    steps = np.arange(1, 7)                             # high to low redshift, as recover_shell_info
    z_far = np.linspace(1.2, 0.2, 6)
    shells_info = {"Step": steps, "z_far": z_far, "z_near": z_far - 0.2}
    rng = np.random.default_rng(0)
    for s in steps:
        np.save(tmp_path / f"run.{s:05d}.lightcone.npy", rng.poisson(20., hp.nside2npix(16)).astype(float))
    shells = [f"window {i}" for i in range(6)]          # low to high redshift (build_shells order)
    marker = {}

    def fake_add_shells(camb_pars, nside_maps=1024, missing_shells=None, seed=None):
        return [np.full(hp.nside2npix(nside_maps), 100. + shells.index(w)) for w in missing_shells]
    monkeypatch.setattr(maps, "add_shells", fake_add_shells)
    halos = {"ra": np.zeros(0), "dec": np.zeros(0), "M": np.zeros(0), "z": np.zeros(0)}
    args = (SP, linear_cosmology(), halos, [{}, {}], 8, shells_info, shells, None)
    full = maps.baryonify_density_shells(str(tmp_path) + "/", *args, nproc=nproc)
    os.remove(tmp_path / f"run.{steps[2]:05d}.lightcone.npy")     # shell index 3 (low-to-high order)
    density = maps.baryonify_density_shells(str(tmp_path) + "/", *args, nproc=nproc)
    for d, f in zip(density, full):
        assert d.dtype == np.float32 and d.shape == f.shape
        assert np.all(d[3] == 103.)
        keep = [0, 1, 2, 4, 5]
        assert np.array_equal(d[keep], f[keep])


def test_add_shells_seeded():
    import camb
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=100*SP["h"], ombh2=SP["Omega_b"]*SP["h"]**2, omch2=SP["Omega_cdm"]*SP["h"]**2)
    pars.InitPower.set_params(As=2.1e-9, ns=SP["n_s"])
    shells = maps.build_shells({"Step": np.array([2, 1]), "z_near": np.array([2.0, 2.2]),
                                "z_far": np.array([2.2, 2.4])})[0]
    a, b, c = (maps.add_shells(pars, nside_maps=16, missing_shells=shells, seed=s) for s in (5, 5, 6))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert len(pars.SourceWindows) == 0 and copy.deepcopy(pars) is not None   # caller's parameters untouched


def test_lensing_fields_storage_dtype():
    import camb
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=100*SP["h"], ombh2=SP["Omega_b"]*SP["h"]**2, omch2=SP["Omega_cdm"]*SP["h"]**2)
    pars.InitPower.set_params(As=2.1e-9, ns=SP["n_s"])
    shells = maps.build_shells({"Step": np.array([1, 2]), "z_near": np.array([0.4, 0.2]),
                                "z_far": np.array([0.6, 0.4])})[0]           # z_values order: far to near
    density = np.random.default_rng(1).normal(0, 0.1, (2, hp.nside2npix(16)))     # float64: double computation
    f64, f32 = (maps.compute_lensing_fields(density, shells, pars, 16, do_kappa=True, do_IA=True, dtype=dt)
                for dt in (None, np.float32))
    for k in ("kappa", "gamma", "IA_shear"):      # same computation, storage rounded once
        assert f64[k].dtype in (np.float64, np.complex128)
        assert f32[k].dtype == (np.complex64 if f64[k].dtype.kind == "c" else np.float32)
        assert np.array_equal(f32[k], f64[k].astype(f32[k].dtype))


# ---------------------------------------------------------------------------
# make_halo_IA_numerators: targets with different n(z) supports
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def ia_catalogues(tmp_path_factory):
    root = tmp_path_factory.mktemp("ia")
    sp, native, _ = make_simulation(str(root), "w0wa", so=False, n_halos=1500)
    path = str(root / "cat.parquet")
    build(native, sp, path, include_ia_shapes=True)
    table = pq.read_table(path)
    legacy = str(root / "cat_no_shell_index.parquet")      # older layout: shells found by redshift bounds
    pq.write_table(table.drop(["shell_index"]), legacy)
    return sp, recover_shell_info(os.path.join(native, "z_values.txt")), {"shell_index": path, "redshift": legacy}


def ia_target(z_max, seed, nshell, footprint=None, quarter_turns=0):
    z = np.linspace(0.0, 0.6, 301)
    nz = np.exp(-0.5*((z - 0.2)/0.1)**2)*(z <= z_max)
    ngal = np.vstack([np.linspace(1, 2, nshell), np.linspace(2, 1, nshell)])
    t = dict(total_number_counts=3e4, nz_redshift=z, nz=nz,
             model_parameters={"population": dict(f_c=0.8, f_sat=0.25, sigma_logM=0.2, alpha=1.0), "ia": {}},
             ia_parameters={"ia": dict(A_c=1.5, eta_c=0.5, A_s=0.7, eta_s=-0.3, b_c=0., b_s=0.)},
             ngal_glass=ngal, seed=seed, bin_counts=np.array([1000., 3000.]), bin_seed=seed + 1)
    if footprint is not None:
        t.update(footprint=footprint, quarter_turns=quarter_turns)
    return t


@pytest.mark.parametrize("layout", ["shell_index", "redshift"])
def test_halo_IA_numerators_targets_with_different_supports(ia_catalogues, layout):
    sp, shells_info, paths = ia_catalogues
    path = paths[layout]
    nside, nshell = 32, len(shells_info["Step"])
    cosmo_bundle = {"cosmo_pyccl": linear_cosmology(sp),
                    "cosmo_astropy": Flatw0waCDM(H0=100*sp["h"], Om0=sp["Omega_m"], Ob0=sp["Omega_b"],
                                                 w0=sp["w0"], wa=sp["wa"])}
    footprint = np.zeros(hp.nside2npix(8), bool)
    footprint[:hp.nside2npix(8)//2] = True
    targets = [ia_target(0.27, 11, nshell), ia_target(MAX_Z, 22, nshell),
               ia_target(0.33, 33, nshell, footprint=footprint, quarter_turns=1)]

    reference = []          # the single-target public path, target by target
    for t in targets:
        sources = build_IA_halo_sources_from_catalog(
            path_halo_cat=path, sims_parameters=sp, halo_catalog_log10mass_cut=12.5,
            total_number_counts=t["total_number_counts"], nz_redshift=t["nz_redshift"], nz=t["nz"],
            shells_info=shells_info, model_parameters=t["model_parameters"], cosmo_bundle=cosmo_bundle,
            seed=t["seed"], virtual_halos=True, show_progress=False, footprint=t.get("footprint"),
            quarter_turns=t.get("quarter_turns", 0), nproc=2)
        reference.append(make_halo_IA_numerator(sources, t["ia_parameters"], [None]*nshell, t["ngal_glass"], nside,
                                                bin_counts=t["bin_counts"], seed=t["bin_seed"]))
        assert len(sources["redshift"]) > 100

    for groups, nproc in ((None, 1), ([[0, 1, 2]], 1), ([[2, 1, 0]], 1), ([[1, 0], [2]], 2)):
        out = dict(make_halo_IA_numerators(targets, path, sp, 12.5, shells_info, cosmo_bundle, nside,
                                           groups=groups, nproc=nproc))
        assert sorted(out) == [0, 1, 2]
        for k, ref in enumerate(reference):
            assert np.array_equal(out[k]["numerator"], ref["numerator"]), (groups, k)
            assert np.array_equal(out[k]["numerator_sq"], ref["numerator_sq"]), (groups, k)


def test_distinct_masses_only_when_quantised():
    from LSS_forward_model.halo_ia import _eligible_IA_hosts
    rng = np.random.default_rng(1)
    n = 200000
    halos = dict(z=rng.uniform(0.1, 0.2, n), ra=rng.uniform(0, 360, n), dec=rng.uniform(-60, 60, n),
                 host_e1=np.zeros(n), host_e2=np.zeros(n), shape_valid=np.ones(n, bool))
    quantised = 10**(rng.integers(12000, 15000, n)/1000)
    _, shared = _eligible_IA_hosts(dict(halos, M=quantised))
    assert len(shared["distinct"]) <= 3000 and np.array_equal(shared["distinct"][shared["inverse"]], quantised)
    _, shared = _eligible_IA_hosts(dict(halos, M=10**rng.uniform(12, 15, n)))
    assert shared["inverse"] is None and shared["distinct"] is shared["mass"]
