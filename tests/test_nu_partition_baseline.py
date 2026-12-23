"""Regression tests of the 2026-12-23 production baseline (docs/neutrinos_and_partition.md).

* simulation convention and the 'auto' neutrino lensing source: TF (runs3A/run001) -> omega_m, CLASS (Fiducial NH
  3 species, runsU 1 degenerate species) -> cb_recnu, CLASS without the CLASS file -> cb fallback (flagged), CLASS
  requests on a TF run refused;
* shell partition: restrict is the default; restrict weights are the n(z) integrals over the shell windows (row sums,
  support, mean redshift), nnls stays available;
* legacy bit identity: partition nnls + total-matter lensing reproduce the des_decade_v0.4 (0b34a7a) and LPoR head
  9084e43 checksums of a small case (fixtures/nu_baseline/legacy_case.py: weights, lensing fields, kappa_CMB);
* reconstruction: white noise deterministic and grid independent, delta_nu checksum stable, in-process == isolated
  subprocess, phase recovery r(l) of the linear delta_cb vs the simulation shells (pilot shells, optional);
* kappa_CMB transition: native shells end at the first z_far > 2 boundary with no gap, the ladder is untouched, the
  nu term is added only below the switch, the native part is scaled by f_cb;
* synthetic-shell linear response and the metadata of the mock driver (mocks_config.json, legacy directories).

Runs on a NERSC login node in a few minutes with /global/cfs/cdirs/m5099/env/pyccl_env:
    cd <checkout>; PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 python -m pytest -q tests/test_nu_partition_baseline.py
Inputs outside the repository (CLASS files, pilot shells) are taken from LFM_TEST_FID / LFM_TEST_U067 /
LFM_NU_PILOT and the tests that need them are skipped when absent.
"""
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT/'tests'/'fixtures'/'nu_baseline'
FID = Path(os.environ.get('LFM_TEST_FID', '/global/cfs/cdirs/m5099/GowerSt2/Fiducial/100_big'))
FID1 = Path(os.environ.get('LFM_TEST_FID1', '/global/cfs/cdirs/m5099/GowerSt2/Fiducial/1_big'))
U067 = Path(os.environ.get('LFM_TEST_U067', '/global/cfs/cdirs/m5099/GowerSt2/runsU/run067'))
PILOT = Path(os.environ.get('LFM_NU_PILOT', '/pscratch/sd/m/mgatti/nu_glass_corrections/nu_lightcone/out'))
NERSC_ENV = '/global/cfs/cdirs/m5099/env/pyccl_env'


def _has_class(sim):
    return (sim/'control.par').exists() and any(sim.glob('class_processed*.hdf5'))


needs_fid = pytest.mark.skipif(not _has_class(FID), reason='needs a CLASS-mode Gower run (LFM_TEST_FID)')
needs_u067 = pytest.mark.skipif(not _has_class(U067), reason='needs runsU/run067 (LFM_TEST_U067)')

sys.path.insert(0, str(ROOT))
from LSS_forward_model import nu_reconstruction as nr      # noqa: E402
from LSS_forward_model import maps                         # noqa: E402


_trapz = getattr(np, 'trapezoid', None) or np.trapz


def md5(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def _sim_dir(tmp_path, control, class_from=None, zvalues=True):
    d = tmp_path/control.stem
    d.mkdir()
    shutil.copy(control, d/'control.par')
    if zvalues:
        shutil.copy(FIX/'z_values_Fiducial_100_big.txt', d/'z_values.txt')
    if class_from is not None:
        for f in Path(class_from).glob('class_processed*.hdf5'):
            os.symlink(f, d/f.name)
    return d


# ------------------------------------------------------------------ simulation convention and the auto mode

def test_tf_convention_gives_total_matter(tmp_path):
    d = _sim_dir(tmp_path, FIX/'control_runs3A_run001.par')
    assert nr.simulation_convention(d)[0] == 'TF'
    mode, info = nr.resolve_nu_lensing(d, 'auto')
    assert mode == 'omega_m' and info['convention'] == 'TF' and not info['fallback']
    assert nr.resolve_nu_lensing(d, 'omega_m')[0] == 'omega_m'
    for req in ('cb', 'cb_recnu', 'cb_linnu'):
        with pytest.raises(RuntimeError):
            nr.resolve_nu_lensing(d, req)


def test_class_without_inputs_falls_back_to_cb(tmp_path):
    d = _sim_dir(tmp_path, FIX/'control_Fiducial_100_big.par')         # no CLASS file
    assert nr.simulation_convention(d)[0] == 'CLASS'
    mode, info = nr.resolve_nu_lensing(d, 'auto')
    assert mode == 'cb' and info['fallback'] and 'missing' in info['reason']
    assert nr.resolve_nu_lensing(d, 'cb_recnu')[0] == 'cb_recnu'        # explicit request honoured


def test_unknown_convention_raises(tmp_path):
    d = tmp_path/'x'
    d.mkdir()
    (d/'control.par').write_text('iSeed = 1\n# bClass = 1\n')
    with pytest.raises(ValueError):
        nr.simulation_convention(d)


@needs_fid
@needs_u067
@pytest.mark.parametrize('sim,nspecies', [(FID, 3), (U067, 1)])
def test_class_runs_resolve_to_cb_recnu(sim, nspecies):
    mode, info = nr.resolve_nu_lensing(sim, 'auto')
    assert mode == 'cb_recnu' and info['convention'] == 'CLASS' and not info['fallback']
    assert f'{nspecies} ncdm species' in info['reason']


# ------------------------------------------------------------------ partition

def _shells(partition_method=None):
    sys.path.insert(0, str(FIX))
    import legacy_case
    from LSS_forward_model.cosmology import recover_shell_info
    info = recover_shell_info(str(FIX/'z_values_Fiducial_100_big.txt'), max_z=49)
    z, nz = legacy_case.nz_case()
    kw = {} if partition_method is None else dict(partition_method=partition_method)
    _, shells, steps, zeff, ngal = maps.apply_nz_shifts_and_build_shells(
        z_rebinned=z, nz_all=nz, dz_values=[0.0]*4, shells_info=info, **kw)
    return z, nz, shells, np.asarray(zeff), np.asarray(ngal)


def test_restrict_is_default_and_exact():
    z, nz, shells, zeff, ngal = _shells()
    _, _, _, _, ngal_r = _shells('restrict')
    _, _, _, _, ngal_n = _shells('nnls')
    np.testing.assert_array_equal(ngal, ngal_r)
    assert not np.array_equal(ngal_r, ngal_n)
    norm = _trapz(nz, z, axis=1)
    for b in range(nz.shape[0]):
        # restrict: weight of shell i = integral of n(z) over its top-hat window (unit weight, no overlap)
        expect = []
        for s in shells:
            m = (z >= s.za[0]) & (z <= s.za[-1])
            zz = np.unique(np.concatenate([[s.za[0]], z[m], [min(s.za[-1], z[-1])]]))
            zz = zz[zz <= z[-1]]
            expect.append(_trapz(np.interp(zz, z, nz[b]), zz) if zz.size > 1 else 0.0)
        np.testing.assert_allclose(ngal_r[b]*norm[b], expect, rtol=2e-3, atol=1e-6*norm[b])
        assert abs(ngal_r[b].sum() - 1) < 1e-5 and abs(ngal_n[b].sum() - 1) < 1e-5
        assert np.all(ngal_r[b][zeff > z[-1] + 0.05] == 0)              # no weight beyond the n(z) support
        zbar_r = np.sum(ngal_r[b]*zeff)/ngal_r[b].sum()
        zbar_n = np.sum(ngal_n[b]*zeff)/ngal_n[b].sum()
        zbar_true = _trapz(z*nz[b], z)/norm[b]
        assert abs(zbar_r - zbar_true) < 1e-3                          # restrict: exact mean redshift
        assert abs(zbar_n - zbar_true) < 3e-2                          # nnls (legacy): biased at the 1e-2 level


def test_unknown_partition_refused():
    with pytest.raises(ValueError):
        _shells('linear')


# ------------------------------------------------------------------ legacy bit identity (des_decade_v0.4)

@pytest.mark.parametrize('ref_name', ['legacy_v0.4.json', 'legacy_9084e43.json'])
def test_legacy_mode_bit_identical(ref_name):
    """nnls + total matter == des_decade_v0.4 (0b34a7a) and == the LPoR production head 9084e43 (sc-lpor-batched):
    shell weights, mean redshifts, GLASS lensing fields and the kappa_CMB native + ladder sum."""
    sys.path.insert(0, str(FIX))
    import legacy_case
    ref = json.loads((FIX/ref_name).read_text())
    if not sys.executable.startswith(NERSC_ENV) and os.environ.get('LFM_LEGACY_FIXTURE_STRICT') != '1':
        pytest.skip('checksums are specific to the NERSC pyccl_env (set LFM_LEGACY_FIXTURE_STRICT=1 to force)')
    for nu in (None, maps.NeutrinoLensingSource(legacy_case.camb_pars(), None, mode='omega_m')):
        got = legacy_case.run('nnls', nu)
        for k in ('ngal', 'zeff', 'fields_gamma', 'fields_kappa', 'kappa_cmb_dmo'):
            assert got[k] == ref[k], k
    new = legacy_case.run()
    assert new['default_partition'] == 'restrict' and new['ngal'] != ref['ngal']
    assert new['fields_kappa'] == ref['fields_kappa']                   # lensing planes do not depend on n(z)


# ------------------------------------------------------------------ reconstruction

def test_white_noise_deterministic_and_grid_independent():
    a, b = nr.white_noise(32, 100), nr.white_noise(32, 100)
    assert md5(a) == md5(b)
    assert md5(a) != md5(nr.white_noise(32, 101))
    big = nr.white_noise(48, 100)
    # the same low-k modes on a larger grid (PKDGRAV noise depends on iSeed and k only)
    for kz in (1, 2, 3):
        for ky in (1, 2, 3):
            for kx in (1, 2, 3):
                assert a[kz, ky, kx] == big[kz, ky, kx]
                assert a[-kz, -ky, kx] == big[-kz, -ky, kx]


@needs_fid
def test_reconstruction_checksum_and_isolation():
    steps = [60, 80]
    r1 = nr.LinearNeutrinoLightcone(FID, steps, grid=32, nside=16, dr=8.0)
    r2 = nr.LinearNeutrinoLightcone(FID, steps, grid=32, nside=16, dr=8.0)
    r3 = nr.LinearNeutrinoLightcone(FID, steps, grid=32, nside=16, dr=8.0, isolate=True)
    for st in steps:
        np.testing.assert_array_equal(r1.alm[st], r2.alm[st])
        np.testing.assert_array_equal(r1.alm[st], r3.alm[st])
    assert r1.meta['seed'] == 100 and len(r1.meta['ncdm']) == 3
    assert abs(r1.f_cb - 0.31757036/(0.31757036 + 0.0014296)) < 2e-4
    ref = FIX/'recon_checksum_fid100.json'
    got = {str(st): [float(np.sum(np.abs(r1.alm[st])**2)), float(r1.f_nu[st])] for st in steps}
    want = json.loads(ref.read_text())
    for st in want:
        np.testing.assert_allclose(got[st], want[st], rtol=1e-6)


@needs_fid
def test_phase_recovery_r_ell():
    sim, steps = FID1, [40, 60]
    shells = {st: PILOT/'simshells'/f'fid_step{st}_ns256.npy' for st in steps}
    if not (_has_class(sim) and all(p.exists() for p in shells.values())):
        pytest.skip('needs Fiducial/1_big and the pilot simulation shells (LFM_NU_PILOT)')
    import healpy as hp
    cp = nr.read_control(sim/'control.par')
    cls = nr.ClassFile(str(sim/cp['achClassFilename']), float(cp['dNormalization']), float(cp['dSpectral']))
    zsh = nr.shells_from_zvalues(sim/'z_values.txt')
    for seed, good in ((int(cp['iSeed']), True), (int(cp['iSeed']) + 1, False)):
        fm = nr.FieldMaker(cls, float(cp['dBoxSize']), 128, seed)
        m, _ = nr.lightcone(fm, 'cdm+b', zsh, steps, 256, int(cp['nGrid']), 1.0/256)
        for j, st in enumerate(steps):
            a1 = hp.map2alm(np.load(shells[st]).astype(np.float64), lmax=200, iter=1)
            a2 = hp.map2alm(m[j].astype(np.float64), lmax=200, iter=1)
            cxy, cxx, cyy = hp.alm2cl(a1, a2), hp.alm2cl(a1), hp.alm2cl(a2)
            r = np.sum(cxy[10:100])/np.sqrt(np.sum(cxx[10:100])*np.sum(cyy[10:100]))
            assert (r > 0.97) if good else (abs(r) < 0.25), (seed, st, r)


# ------------------------------------------------------------------ kappa_CMB transition

class _FakeNu:
    """Stand-in for NeutrinoLensingSource('cb_recnu'): f_cb and a known nu alm per native shell."""

    def __init__(self, f_cb, nu_step, lmax, rng):
        self.mode, self.f_cb, self.nu_step = 'cb_recnu', f_cb, nu_step
        n = (lmax + 1)*(lmax + 2)//2
        self.alm = {i: (rng.normal(size=n) + 1j*rng.normal(size=n))*1e-3 for i in nu_step}
        self.alm_lmax = lmax
        self.calls = []

    def born_nu_alm(self, weights):
        self.calls.append(dict(weights))
        out = 0
        for i, w in weights.items():
            if i in self.nu_step:
                out = out + w*self.alm[i]
        return out


def test_kappa_cmb_transition(monkeypatch):
    import camb
    import healpy as hp
    from LSS_forward_model import coshirex
    from LSS_forward_model.cosmology import recover_shell_info
    info = recover_shell_info(str(FIX/'z_values_Fiducial_100_big.txt'), max_z=49)
    shells, _, _ = maps.build_shells(info)
    steps = np.asarray(info['Step'])[::-1]
    nside = 16
    rng = np.random.default_rng(7)
    counts = {int(s): rng.poisson(50, hp.nside2npix(nside)).astype(np.float64) for s in steps}
    monkeypatch.setattr(maps, '_read_counts', lambda path, step: counts[int(step)])
    ladder = rng.normal(size=hp.nside2npix(nside))*1e-3
    calls = []

    def fake_ladder(pars, z_start, nside_, **kw):
        calls.append(z_start)
        return ladder.copy()
    monkeypatch.setattr(coshirex, 'ladder_kappa', fake_ladder)
    pars = camb.set_params(H0=67.0, ombh2=0.022, omch2=0.12, mnu=0.06, ns=0.96, As=2.1e-9)
    bundle = dict(pars_camb=pars)
    k_om, m_om = maps.make_kappa_cmb('unused', shells, steps, bundle, nside=nside, seed=1, nproc=2)
    base = m_om['native_shells']
    # no gap / overlap: native windows end at z_start, the first non-native shell starts there, all z_far <= 2
    z_start = m_om['z_start']
    assert all(np.max(shells[i].za) <= 2 + 1e-6 for i in base)
    nxt = [i for i in range(len(shells)) if i not in base]
    assert abs(min(np.min(shells[i].za) for i in nxt) - z_start) < 1e-12
    assert np.max(shells[nxt[0]].za) > 2
    nu = _FakeNu(0.98, {i: int(steps[i]) for i in base}, 3*nside - 1, rng)
    k_nu, m_nu = maps.make_kappa_cmb('unused', shells, steps, bundle, nside=nside, seed=1, nproc=2, nu_lensing=nu)
    assert calls == [z_start, z_start]                                  # ladder unchanged, same start
    assert m_nu['nu_lensing']['ladder_rescaled'] is False and m_nu['nu_lensing']['native_without_nu'] == []
    assert set(nu.calls[0]) == set(base)                                # nu only on the native (z <= 2) shells
    knu = hp.alm2map(nu.born_nu_alm(nu.calls[0]), nside, lmax=3*nside - 1)
    expect = 0.98*(k_om['dmo'].astype(np.float64) - ladder) + knu + ladder
    np.testing.assert_allclose(k_nu['dmo'], expect, rtol=0, atol=2e-6*np.std(expect))


# ------------------------------------------------------------------ synthetic shells and metadata

@needs_fid
def test_synthetic_shell_linear_response():
    cp = nr.read_control(FID/'control.par')
    cls = nr.ClassFile(str(FID/cp['achClassFilename']), 1., 1.)
    a = 1/(1 + 3.0)
    k = np.array([cls.k[0], 1e-2, 3e-2, 0.1, 1.0])
    R = cls.nu_over_cb(a, k)
    # nu trail cb on the largest tabulated scale, free-stream below; k < k_min of the file is clipped to k_min
    assert 0.3 < R[0] <= 1 and R[-1] < 0.01 and np.all(np.diff(R) < 0)
    assert cls.nu_over_cb(a, np.array([1e-4]))[0] == R[0]


def _make_mocks_module():
    sys.path.insert(0, str(ROOT/'Projects'/'des_decade_run'))
    spec = importlib.util.spec_from_file_location('make_mocks_t', ROOT/'Projects'/'des_decade_run'/'make_mocks.py')
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as e:                                             # heavy optional imports
        pytest.skip(f'make_mocks import failed here: {e}')
    return mod


def test_mocks_config_metadata(tmp_path):
    mm = _make_mocks_module()
    assert mm.PARTITION_METHOD == 'restrict' and mm.NU_LENSING == 'auto'
    cfg = dict(partition_method='restrict', nu_lensing='cb_recnu', nu_lensing_resolution={'fallback': False},
               nu_reconstruction=dict(nu_grid=256, nu_nside=256, nu_dr=4.0, species='ncdm'), git='x', git_dirty=False)
    new = tmp_path/'new'
    new.mkdir()
    mm.check_mocks_config(new, cfg)
    rec = json.loads((new/'mocks_config.json').read_text())
    assert rec['partition_method'] == 'restrict' and rec['nu_lensing'] == 'cb_recnu' and 'git' in rec
    mm.check_mocks_config(new, cfg)                                    # same configuration: fine
    with pytest.raises(SystemExit):
        mm.check_mocks_config(new, dict(cfg, partition_method='nnls'))
    legacy = tmp_path/'legacy'
    legacy.mkdir()
    np.save(legacy/'mock_halo_b0_r0_DESY6.npy', np.zeros(1))
    with pytest.raises(SystemExit):                                    # legacy mocks + new configuration
        mm.check_mocks_config(legacy, cfg)
    mm.check_mocks_config(legacy, dict(cfg, partition_method='nnls', nu_lensing='omega_m'))


def test_nu_shell_basis_follows_delta_b(tmp_path, monkeypatch):
    """Exact-nu vs linear-response shells follow what delta_b was built from (side-car), not only the particle
    files present at mocks time; mismatches and unrecorded legacy delta_b are flagged."""
    mm = _make_mocks_module()
    monkeypatch.setattr(mm, 'kappa_steps', lambda shells, steps: [int(s) for s in steps[:2]])
    steps = [100, 90, 80, 70]                      # shell order (low to high redshift)
    sim, out = tmp_path/'sim', tmp_path/'out'
    sim.mkdir(), out.mkdir()
    # 3. no particle files, no side-car: native kappa_steps
    idx, how, warn = mm.particle_shells(sim, out, None, steps)
    assert idx == [0, 1] and 'kappa_steps' in how and warn is None
    # 2. legacy delta_b, particle files present: used, with a warning
    for s in (100, 90, 80):
        (sim/f'run.{s:05d}.lightcone.npy').write_bytes(b'')
    idx, how, warn = mm.particle_shells(sim, out, None, steps)
    assert idx == [0, 1, 2] and 'not recorded' in warn
    # 1. side-car: delta_b built with step 80 lognormal (file appeared later) -> linear response there, warned
    (out/f'delta_b_{mm.NSIDE}_shells.json').write_text(json.dumps(dict(lognormal_steps=[80, 70])))
    idx, how, warn = mm.particle_shells(sim, out, None, steps)
    assert idx == [0, 1] and 'shells.json' in how and '[80]' in warn
    # side-car consistent with the files: no warning; files deleted later (cleanup): side-car still decides
    (sim/'run.00080.lightcone.npy').unlink()
    assert mm.particle_shells(sim, out, None, steps) == ([0, 1], how, None)
    for s in (100, 90):
        (sim/f'run.{s:05d}.lightcone.npy').unlink()
    assert mm.particle_shells(sim, out, None, steps)[:2] == ([0, 1], how)
