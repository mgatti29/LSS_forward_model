#!/usr/bin/env python3
"""Regression tests of the SC prescriptions of make_mocks.py (production lpor_v2 vs historical, 2026-12-18).

produce: make the mocks of one sample with a given clone of the repository (--repo; the historical reference is a
  worktree of GitHub main before lpor_v2) and a given prescription, on the e2e test simulation (fixed lensing fields of
  SIM's delta_1024, precomputed in FIELDS), with FIXED nuisance and IA parameters, so that the outputs of different
  clones / prescriptions are directly comparable:
    historical   SC_CFG = sc_priors_historical.json (or sc_priors.json of an old clone), no footprint cut,
                 sc_noise_norm None (calibrated mdet/DECADE, analytic BFD count)
    production   SC_CFG = sc_priors.json (lpor_v2), DECADE C0.3 cut, products attached once (Sample.setup_sc)
    production_nocache   as production but with the raw product (per-call galaxy lookup in make_WL_sample)
  NLA (rotations 0, 2) and halo IA (rotation 0; population of the IA halo lightcone HALO_CAT) per sample.  Output
  OUT/<label>/mock_<model>_r<r>_<S>.npy, timing_<S>.json (per-mock wall time, setup time, peak RSS), and
  nuisance_draws_<S>.npy (2000 draw_nuisance() draws for the prior-box check).
compare A B --mode identical|prescription: identical = every saved array and parameter bit-identical;
  prescription = DES/BFD footprint (idx_), true shear g1/g2 and the IA-free signal unchanged, noise changed (reports
  differences); NGC/SGC footprint = cut footprint.
scan: numerical stability of the production path at the corners of the priors (one sample, rotation 0, production
  prescription through make_mocks.make_mock): SC bias of every bin at the lower / upper edge of the lpor_v2 box,
  NLA (A_IA, eta_IA) at the four corners of [-2, 2]^2, halo IA at extreme corners of the adopted prior with the local
  cap (a_c = 0.5; eta_c = -5; A_s = +-0.05; eta_s = +-0.5; f_c = 1 and 0.7), plus a fiducial reference (b of NUIS,
  NLA A_IA 0.5).  Per bin: finite outputs, fraction of galaxies (mdet/DECADE) or pixels (BFD) where the D floor 0.05
  binds, fraction of pixels capped by the halo-IA cap, the analytic normalisation c_t, the noise variance (e1n, e2n)
  relative to the fiducial run.  -> OUT/scan_<S>.json
usage: regression_sc_prescription.py produce OUT LABEL SAMPLE --repo REPO --prescription P [--models ...]
       regression_sc_prescription.py scan OUT SAMPLE --repo REPO
       regression_sc_prescription.py compare DIR_A DIR_B --mode identical|prescription [--json OUT]"""
import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

SIM = Path(os.environ.get('LFM_FD_TEST_SIM', '/global/cfs/cdirs/m5099/GowerSt2/Fiducial/1_big'))
FIELDS = Path(os.environ.get('LFM_FD_TEST_FIELDS', '/pscratch/sd/m/mgatti/sc_noise_unified/exp/fields'))
HALO_CAT = Path(os.environ.get('LFM_TEST_HALO_CAT',
                               '/pscratch/sd/m/mgatti/des_decade_test/pilot_lpor_v2/production/halo_catalog_ia.parquet'))
# inside the historical U[0.8,1.7] and the production box: the same nuisance for both prescriptions
NUIS = {'dz': np.zeros(4), 'dm': np.ones(4), 'bias_sc': np.array([1.1, 1.3, 1.5, 1.65]),
        'bias_sc_slope': np.full(4, 0.55), 'noise_seed': 4242, 'population_seed': 777, 'bin_seed': 999}
NLA = {'A_IA': 0.5, 'eta_IA': 0.0}
HALO = {'f_c': 0.586331504406617, 'f_sat': 0.38891378524865955, 'A_c': 1.179057644913775,
        'eta_c': -1.0541857768401757, 'A_s': 0.014970338016695752, 'eta_s': -0.39132548936792}


def wait_halo_cat(timeout=7200):
    t0 = time.time()
    while not HALO_CAT.exists():                     # built by the pilot run (make_mocks.py) if missing
        if time.time() - t0 > timeout:
            raise FileNotFoundError(HALO_CAT)
        time.sleep(30)


def nuisance_for(sample, **kw):
    """NUIS (+ the first paired n(z)/m realisation for DES Y6 / BFD, which have no mean n(z) file)."""
    n = dict(NUIS, **kw)
    if 'nzs' in sample.nzm:
        n['nz_row'] = 0
    return n


def halo_numerator(mk, sample, nuis, ia, si, sp, cb, density, ngal, rot):
    """Halo-IA numerator of one sample: population_for + make_halo_IA_numerator (per-simulation driver of main), or
    halo_target + halo_numerators (staged driver of opt/batched-pipeline: make_halo_IA_numerators, equal to the former
    bit for bit, tests/test_batched_pipeline.py; double precision unless --float32 numerators)."""
    from LSS_forward_model.halo_ia import make_halo_IA_numerator
    if hasattr(mk, 'population_for'):
        pop = mk.population_for(sample, nuis, ia, si, sp, cb, HALO_CAT, rot)
        return make_halo_IA_numerator(pop, mk.ia_block(ia), density, ngal, mk.NSIDE,
                                      bin_counts=sample.bin_counts, seed=nuis['bin_seed'])
    key = (0, rot, sample.name)
    target = mk.halo_target(sample, nuis, mk.shells_for(sample, nuis, si), ia, rot)
    return mk.halo_numerators([key], [target], HALO_CAT, sp, cb, si)[key]


def produce(a):
    repo = Path(a.repo).resolve()
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo/'Projects/des_decade_run'))
    import make_mocks as mk
    from LSS_forward_model.cosmology import read_sims_params, recover_shell_info
    from LSS_forward_model.halo_ia import make_halo_IA_numerator
    new_api = hasattr(mk, 'SC_CONFIGS')
    mk.NPROC = int(os.environ.get('REG_NPROC', 8))      # forked pools of the halo population (memory)
    if hasattr(mk, 'SAVE_EXTRA'):                        # staged driver: keep g1/g2_map and e1n/e2n as main does
        mk.SAVE_EXTRA = {'noiseless', 'noise'}
    out = Path(a.out)/a.label
    out.mkdir(parents=True, exist_ok=True)
    S = a.sample
    if a.prescription == 'historical':
        mk.SC_CFG = json.loads((mk.CONFIG/(mk.SC_CONFIGS['historical'] if new_api else 'sc_priors.json')).read_text())
        norm, fd = None, None
    else:
        assert new_api
        mk.SC_CFG = json.loads((mk.CONFIG/mk.SC_CONFIGS['production']).read_text())
        norm = mk.SC_CFG['sc_noise_norm']
        fd = mk.footprint_cut.mask_paths().get(S)
    t0 = time.time()
    sample = mk.Sample(S, fd_mask=fd) if new_api else mk.Sample(S)
    t_load = time.time() - t0
    t0 = time.time()
    if new_api:
        sample.setup_sc(norm)
        if a.prescription == 'production_nocache' and sample.sc_removal is not None and 'gal' in sample.sc_removal:
            sample.sc_removal = {k: v for k, v in sample.sc_removal.items() if k not in ('gal', 'gal_n')}
    t_setup = time.time() - t0
    draws = [sample.draw_nuisance(np.random.default_rng(1000 + i)) for i in range(2000)]
    np.save(out/f'nuisance_draws_{S}.npy', {k: np.array([d[k] for d in draws]) for k in ('bias_sc', 'bias_sc_slope',
                                                                                        'noise_seed')})
    sp, cb = read_sims_params(str(SIM) + '/')
    si = mk.recover_shell_info(str(SIM/'z_values.txt'), max_z=49) if hasattr(mk, 'recover_shell_info') else \
        recover_shell_info(str(SIM/'z_values.txt'), max_z=49)
    density = np.load(SIM/'delta_1024.npy', mmap_mode='r')
    fields = {'gamma': np.load(FIELDS/'gamma.npy', mmap_mode='r'), 'density': density,
              'IA_shear': np.load(FIELDS/'IA_shear.npy', mmap_mode='r')}
    NU = nuisance_for(sample)
    _, _, zeff, ngal = mk.shells_for(sample, NU, si)
    timing = dict(repo=str(repo), prescription=a.prescription, sample=S, load_s=t_load, setup_sc_s=t_setup, mocks={})
    for model, rot in [(m, r) for m in a.models for r in (a.rots if m == 'nla' else [0])]:
        if (out/f'mock_{model}_r{rot}_{S}.npy').exists() and not a.redo:
            try:                                     # resume: keep complete earlier outputs
                np.load(out/f'mock_{model}_r{rot}_{S}.npy', allow_pickle=True).item()
                print(S, model, rot, 'exists, skipped', flush=True)
                continue
            except Exception:
                pass
        t0 = time.time()
        halo = None
        if model == 'halo':
            wait_halo_cat()
            halo = halo_numerator(mk, sample, NU, HALO, si, sp, cb, density, ngal, rot)
        t1 = time.time()
        kw = {} if not new_api else {'sc_noise_norm': norm}
        mock, frac = mk.make_mock(sample, model, NLA if model == 'nla' else HALO, halo, sp, NU, zeff, ngal, cb,
                                  fields, rot, **kw)
        t2 = time.time()
        np.save(out/f'mock_{model}_r{rot}_{S}.npy', mock)
        timing['mocks'][f'{model}_r{rot}'] = dict(ia_s=t1 - t0, make_mock_s=t2 - t1)
        print(S, model, rot, f'make_mock {t2 - t1:.1f} s', flush=True)
        del mock, halo
    timing['maxrss_GB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6
    tf = out/f'timing_{S}.json'
    if tf.exists():                                  # resumed run: keep the timings of the earlier mocks
        old = json.loads(tf.read_text())
        timing['mocks'] = dict(old.get('mocks', {}), **timing['mocks'])
    tf.write_text(json.dumps(timing, indent=1) + '\n')


def scan(a):
    repo = Path(a.repo).resolve()
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo/'Projects/des_decade_run'))
    import make_mocks as mk
    from LSS_forward_model.cosmology import read_sims_params
    from LSS_forward_model.halo_ia import make_halo_IA_numerator
    from LSS_forward_model.source_clustering import SC_REMOVAL_D_MIN
    S, out = a.sample, Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mk.NPROC = int(os.environ.get('REG_NPROC', 8))
    if hasattr(mk, 'SAVE_EXTRA'):                        # staged driver: keep g1/g2_map and e1n/e2n as main does
        mk.SAVE_EXTRA = {'noiseless', 'noise'}
    mk.SC_CFG = json.loads((mk.CONFIG/mk.SC_CONFIGS['production']).read_text())
    norm = mk.SC_CFG['sc_noise_norm']
    sample = mk.Sample(S, fd_mask=mk.footprint_cut.mask_paths().get(S))
    sample.setup_sc(norm)
    captured = {}
    for name in ('make_WL_sample', 'make_BFD_sample'):      # keep the full maps of the map maker
        f = getattr(mk, name)

        def wrap(*args, _f=f, **kw):
            res = _f(*args, **kw)
            captured['maps'] = res[0]
            return res
        setattr(mk, name, wrap)
    sp, cb = read_sims_params(str(SIM) + '/')
    si = mk.recover_shell_info(str(SIM/'z_values.txt'), max_z=49)
    density = np.load(SIM/'delta_1024.npy', mmap_mode='r')
    fields = {'gamma': np.load(FIELDS/'gamma.npy', mmap_mode='r'), 'density': density,
              'IA_shear': np.load(FIELDS/'IA_shear.npy', mmap_mode='r')}
    box = mk.bias_sc_box(S, 4)
    biases = {'b_fid': NUIS['bias_sc'], 'b_low': box[:, 0], 'b_high': box[:, 1]}
    ias = {'nla_fid': ('nla', NLA)}
    for A in (-2.0, 2.0):
        for e in (-2.0, 2.0):
            ias[f'nla_A{A:+.0f}_eta{e:+.0f}'] = ('nla', {'A_IA': A, 'eta_IA': e})
    for fc, As, es in ((1.0, 0.05, 0.5), (0.7, -0.05, -0.5)):
        ias[f'halo_ac0.5_etac-5_As{As:+.2f}_fc{fc}'] = ('halo', dict(f_c=fc, f_sat=0.8, A_c=0.5/fc, eta_c=-5.0,
                                                                   A_s=As, eta_s=es))
    cases = [('b_fid', 'nla_fid')] + [(b, i) for b in ('b_low', 'b_high') for i in ias if i != 'nla_fid']
    if a.cases:                                  # subset (the fiducial case stays first: reference of noise_var_rel_fid)
        cases = cases[:1] + [c for c in cases[1:] if f'{c[0]}|{c[1]}' in a.cases]
    res, ref_var, pops = {}, None, {}
    for bk, ik in cases:
        nuis = nuisance_for(sample, bias_sc=np.asarray(biases[bk], float))
        model, ia = ias[ik]
        _, _, zeff, ngal = mk.shells_for(sample, nuis, si)
        halo = None
        t0 = time.time()
        if model == 'halo':
            key = (ia['f_c'], ia['f_sat'])
            wait_halo_cat()
            if not hasattr(mk, 'population_for'):        # staged driver: no separate population step
                halo = halo_numerator(mk, sample, nuis, ia, si, sp, cb, density, ngal, 0)
            else:
                if key not in pops:
                    pops[key] = mk.population_for(sample, nuis, ia, si, sp, cb, HALO_CAT, 0)
                halo = make_halo_IA_numerator(pops[key], mk.ia_block(ia), density, ngal, mk.NSIDE,
                                              bin_counts=sample.bin_counts, seed=nuis['bin_seed'])
        mock, frac = mk.make_mock(sample, model, ia, halo, sp, nuis, zeff, ngal, cb, fields, 0, sc_noise_norm=norm)
        maps = captured.pop('maps')
        r = {'bias_sc': np.round(nuis['bias_sc'], 3).tolist(), 'ia': ia, 'time_s': round(time.time() - t0, 1),
             'sc_norm_c': mock['sims_parameters']['sc_norm_c'], 'bins': {}}
        var = []
        for t in range(4):
            m, x = maps[t], mock[t]
            obs = x['idx_'].astype(np.int64)
            fin = bool(all(np.all(np.isfinite(x[k])) for k in ('e1', 'e2', 'e1n', 'e2n', 'g1_map', 'g2_map')))
            if sample.is_bfd:
                fl = float(np.mean(m['d_map'][obs] < SC_REMOVAL_D_MIN))
            else:
                fl = float(m['sc_noise_norm']['frac_D_floor'])
            cap = m.get('ia_cap_factor')
            capf = float(np.mean(np.asarray(cap)[obs] < 1)) if cap is not None else None
            v = float(np.mean(x['e1n'].astype(float)**2 + x['e2n'].astype(float)**2))
            var.append(v)
            r['bins'][t] = dict(finite=fin, frac_D_floor=fl, frac_capped=capf, c_t=r['sc_norm_c'][t], noise_var=v,
                                frac_zero_noise=float(np.mean(m['ia_noise_factor'][obs] == 0)) if model == 'halo' else 0.)
        if ref_var is None:
            ref_var = var
        for t in range(4):
            r['bins'][t]['noise_var_rel_fid'] = var[t]/ref_var[t]
        res[f'{bk}|{ik}'] = r
        print(S, bk, ik, json.dumps(r['bins'], default=float), flush=True)
        del mock, maps, halo
    res['passed'] = bool(all(b['finite'] for r in res.values() for b in r['bins'].values()))
    name = f'scan_{S}{a.tag}.json'
    (out/name).write_text(json.dumps(res, indent=1, default=float) + '\n')
    print('PASSED' if res['passed'] else 'FAILED', out/name)


def same(x, y):
    if isinstance(x, dict) and isinstance(y, dict):
        return x.keys() == y.keys() and all(same(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        return len(x) == len(y) and all(same(u, v) for u, v in zip(x, y))
    try:
        return bool(np.array_equal(np.asarray(x), np.asarray(y)))
    except Exception:
        return x == y


def compare(a):
    A, B = Path(a.a), Path(a.b)
    res, ok = {}, True
    for fa in sorted(A.glob('mock_*.npy')):
        fb = B/fa.name
        if not fb.exists():
            res[fa.name] = 'missing in B'
            ok = False
            continue
        x, y = np.load(fa, allow_pickle=True).item(), np.load(fb, allow_pickle=True).item()
        S = fa.stem.split('_')[-1]
        r = {}
        if a.mode == 'identical':
            for k in x:
                r[str(k)] = same(x[k], y.get(k))
            r['keys_equal'] = x.keys() == y.keys()
            ok &= all(r.values())
        else:
            for t in range(4):
                xi, yi = x[t]['idx_'], y[t]['idx_']
                d = dict(npix_a=int(xi.size), npix_b=int(yi.size), idx_equal=bool(np.array_equal(xi, yi)))
                if d['idx_equal']:
                    for k in ('g1_map', 'g2_map'):
                        d[f'{k}_equal'] = bool(np.array_equal(x[t][k], y[t][k]))
                        d[f'{k}_maxrel'] = float(np.max(np.abs(x[t][k] - y[t][k]))/np.std(x[t][k]))
                        d[f'{k}_frac_differing'] = float(np.mean(x[t][k] != y[t][k]))
                    va, vb = np.var(x[t]['e1n']) + np.var(x[t]['e2n']), np.var(y[t]['e1n']) + np.var(y[t]['e2n'])
                    d['noise_var_ratio_b_over_a'] = float(vb/va)
                    d['noise_corr'] = float(np.corrcoef(x[t]['e1n'], y[t]['e1n'])[0, 1])
                else:
                    d['b_subset_of_a'] = bool(np.all(np.isin(yi, xi)))
                d['finite_b'] = bool(all(np.all(np.isfinite(y[t][k])) for k in ('e1', 'e2', 'g1_map', 'g2_map')))
                r[t] = d
                if S in ('DESY6', 'BFD'):
                    # NLA: identical true shear; halo IA: the local cap depends on the (SC-modulated) noise variance,
                    # so the capped IA term may differ in the few pixels where the cap binds
                    lim = 0.0 if '_nla_' in fa.name else 0.02
                    ok &= d['idx_equal'] and d['finite_b'] and d['g1_map_frac_differing'] <= lim and \
                        d['g2_map_frac_differing'] <= lim
                else:
                    ok &= d['finite_b'] and (d['idx_equal'] or d['b_subset_of_a'])
            r['params_b'] = {k: y['sims_parameters'].get(k) for k in ('sc_prescription', 'sc_noise_norm', 'bias_sc_prior',
                                                                     'sc_removal', 'decade_fd_mask_sha256', 'sc_norm_c')}
        res[fa.name] = r
        print(fa.name, json.dumps(r, default=str), flush=True)
    res['passed'] = bool(ok)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, default=str) + '\n')
    print('PASSED' if ok else 'FAILED')
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('produce')
    p.add_argument('out')
    p.add_argument('label')
    p.add_argument('sample', choices=['DESY6', 'BFD', 'NGC', 'SGC'])
    p.add_argument('--repo', required=True)
    p.add_argument('--prescription', choices=['historical', 'production', 'production_nocache'], required=True)
    p.add_argument('--models', nargs='+', default=['nla', 'halo'])
    p.add_argument('--rots', nargs='+', type=int, default=[0, 2])
    p.add_argument('--redo', action='store_true', help='remake existing mocks')
    q = sub.add_parser('scan')
    q.add_argument('out')
    q.add_argument('sample', choices=['DESY6', 'BFD', 'NGC', 'SGC'])
    q.add_argument('--repo', required=True)
    q.add_argument('--cases', nargs='+', help="subset of the corner cases, e.g. 'b_low|nla_A+2_eta+2'")
    q.add_argument('--tag', default='', help='suffix of the output file scan_<S><tag>.json')
    c = sub.add_parser('compare')
    c.add_argument('a')
    c.add_argument('b')
    c.add_argument('--mode', choices=['identical', 'prescription'], required=True)
    c.add_argument('--json')
    a = ap.parse_args()
    if a.cmd == 'produce':
        produce(a)
    elif a.cmd == 'scan':
        scan(a)
    else:
        sys.exit(compare(a))


if __name__ == '__main__':
    main()
