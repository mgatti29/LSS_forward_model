"""Data stage of twin_audit.py (reads <workdir>/results<tag>/{bandpowers.npz,index.json} of nbval_compare).

All residuals are r = C_sim / (C_th,own + N_shot) with the run's own cosmology, own shell layout and EE2 ('ee2:const'),
exactly as nbval_figures.ratio.  Reported at the bandpowers nearest to twin_audit.LREP.
"""
import json

import numpy as np

REF = 'ee2:const'
LREP = [90, 203, 455, 832, 1244, 1861]
NB = 4
L1PAIR = ('flam_L1_m9_DMO_lc0_thick', 'flam_L1_m9_ip_DMO_lc0_thick')
# particle masses [Msun/h] (Gower: Omega_m rho_crit (L/N)^3; FLAMINGO Table 3 m_CDM x h; Flagship 2 Sect. 2.1)
MP = dict(gower=0.319*2.775e11*(1250/1350.)**3, flamingo_twin=0.306*2.775e11*(1250/1350.)**3,
          fs2=1e9, L1_m8_DMO=8.40e8*0.681, L1_m9_DMO=6.72e9*0.681, L1_m10_DMO=5.38e10*0.681,
          L2p8_m9_DMO=6.72e9*0.681)


def _auto(arr, pairs, b):
    pairs = [tuple(p) for p in pairs]
    return arr[pairs.index((b, b))]


def parts(d, row, b, ref=REF):
    pre = f'{row["name"]}|{row["sample"]}'
    m = _auto(d[pre + '|meas'], row['pairs'], b)
    n = _auto(d[pre + '|noise'], row['pairs'], b)
    t = _auto(d[pre + f'|th|{ref}'], row['pairs'], b)
    c = _auto(d[pre + f'|cont|{ref}'], row['pairs'], b) if pre + f'|cont|{ref}' in d.files else None
    return m, n, t, c


def resid(d, row, b, noise_scale=1.0, ref=REF):
    m, n, t, _ = parts(d, row, b, ref)
    return m/(t + noise_scale*n)


def pick(x, li):
    return [round(float(100*(x[i] - 1)), 3) for i in li]


def pickf(x, li, s=100.):
    return [round(float(s*x[i]), 3) for i in li]


def run(cfg, wd, od, tag):
    d = np.load(wd/f'results{tag}/bandpowers.npz')
    idx = json.loads((wd/f'results{tag}/index.json').read_text())
    ell = d['ell']
    li = [int(np.argmin(np.abs(ell - l))) for l in LREP]
    th = json.loads((od/'theory.json').read_text()) if (od/'theory.json').exists() else None
    out = dict(ell=[round(float(ell[i]), 1) for i in li], ref=REF, tag=tag, n_rows=len(idx['rows']))
    for samp in ('DESY6', 'NGC'):
        by = {r['name']: r for r in idx['rows'] if r['sample'] == samp}
        fid = [r for r in idx['rows'] if r['sample'] == samp and r['name'].startswith('fid_') and r['name'].endswith('_big')]
        S = {}
        for b in range(NB):
            R = np.array([resid(d, r, b) for r in fid])
            mu, sd = R.mean(0), R.std(0, ddof=1)
            sem = sd/np.sqrt(len(R))
            e = dict(n_fid=len(R), fid_mean=pick(mu, li), fid_sem_pct=pickf(sem, li), single_run_sd_pct=pickf(sd, li))
            one = {n: resid(d, by[n], b) for n in by if not n.startswith(('fid_', 'der_'))}
            e['resid'] = {n: pick(v, li) for n, v in one.items()}
            l2 = np.array([v for n, v in one.items() if n.startswith('flam_L2p8')])
            e['L2p8_mean'] = pick(l2.mean(0), li)
            e['L2p8_lc_sd_pct'] = pickf(l2.std(0, ddof=1), li)
            pair = np.mean([one[n] for n in L1PAIR], 0)
            e['L1pair_mean'] = pick(pair, li)
            # double ratios with their sample-variance error (single realisation: Gower ensemble single-run sd)
            e['double'] = dict(
                fid_over_fs2=dict(val=pick(mu/one['fs2'], li), sig_pct=pickf(np.hypot(sd, sem), li)),
                twin_over_L2p8=dict(val=pick(one['twin_Flamingo_big']/l2.mean(0), li),
                                    sig_pct=pickf(np.hypot(sd, l2.std(0, ddof=1)/np.sqrt(len(l2))), li),
                                    note='L2p8 lightcones share one box: lc scatter/sqrt(8) is a lower bound'),
                twin_over_L1pair=dict(val=pick(one['twin_Flamingo_big']/pair, li), sig_pct=pickf(sd, li),
                                      note='L1 pair: inverted phases + fixed amplitudes for (kL)^2 < 1025'))
            # shot noise: share of the model and the double-ratio shift for noise x 0.5 / 1.5 on the noisier side
            sh = {}
            for n in ('fid_1_big', 'fs2', 'twin_Flamingo_big', 'flam_L2p8_m9_DMO_lc0_thick', L1PAIR[0],
                      'flam_L1_m8_DMO_lc0_thick', 'flam_L1_m10_DMO_lc0_thick'):
                if n in by:
                    m, nn, t, c = parts(d, by[n], b)
                    sh[n] = pickf(nn/(t + nn), li)
            e['shot_noise_share_pct'] = sh
            Rlo = np.array([resid(d, r, b, 0.5) for r in fid]).mean(0)
            Rhi = np.array([resid(d, r, b, 1.5) for r in fid]).mean(0)
            Rze = np.array([resid(d, r, b, 0.0) for r in fid]).mean(0)
            e['noise_sensitivity'] = dict(
                fid_mean_noise_x0=pick(Rze, li), fid_mean_noise_x0p5=pick(Rlo, li), fid_mean_noise_x1p5=pick(Rhi, li),
                fid_over_fs2_noise_x0p5=pick(Rlo/resid(d, by['fs2'], b, 0.5), li),
                fid_over_fs2_noise_x1p5=pick(Rhi/resid(d, by['fs2'], b, 1.5), li),
                twin_over_L2p8_noise_x0p5=pick(resid(d, by['twin_Flamingo_big'], b, 0.5) /
                                              np.mean([resid(d, by[n], b, 0.5) for n in by if n.startswith('flam_L2p8')], 0), li),
                twin_over_L2p8_noise_x1p5=pick(resid(d, by['twin_Flamingo_big'], b, 1.5) /
                                              np.mean([resid(d, by[n], b, 1.5) for n in by if n.startswith('flam_L2p8')], 0), li))
            # shell layout: own-layout theory over continuous Limber (same P, same n(z)), and empirical layout tests
            lay = {}
            for n in ('fid_1_big', 'fs2', 'twin_Flamingo_big', 'flam_L2p8_m9_DMO_lc0_thick', L1PAIR[0],
                      'flam_L1_m9_DMO_lc0_thin'):
                if n in by:
                    m, nn, t, c = parts(d, by[n], b)
                    if c is not None:
                        lay[n] = pick(t/c, li)
            e['layout_over_continuous'] = lay
            e['layout_tests'] = dict(
                thin_over_thick=pick(one['flam_L1_m9_DMO_lc0_thin']/one[L1PAIR[0]], li),
                thick2048_over_native=pick(one['flam_L1_m9_DMO_lc0_thick2048']/one[L1PAIR[0]], li),
                note='same FLAMINGO particles, each over its own-layout theory: tests the layout/chain modelling')
            # FLAMINGO resolution ladder (same Panphasia phases -> sample variance largely cancels)
            m9 = one[L1PAIR[0]]
            e['flamingo_ladder'] = dict(m10_over_m9=pick(one['flam_L1_m10_DMO_lc0_thick']/m9, li),
                                        m8_over_m9=pick(one['flam_L1_m8_DMO_lc0_thick']/m9, li))
            # Gower-native ladder: Fiducial small boxes (500 Mpc/h, 1000^3: 6.4x lower particle mass and noise) over
            # the big-box mean (same cosmology; different volume -> box-size effects at low l)
            sm = [r for r in idx['rows'] if r['sample'] == samp and r['name'].startswith('fidsmall_')]
            if len(sm) > 2:
                Rs = np.array([resid(d, r, b) for r in sm])
                ms, ss = Rs.mean(0), Rs.std(0, ddof=1)/np.sqrt(len(Rs))
                e['gower_ladder'] = dict(
                    n_small=len(sm), small_mean=pick(ms, li), small_sem_pct=pickf(ss, li),
                    small_over_big=pick(ms/mu, li), sig_pct=pickf(np.hypot(ss, sem), li),
                    noise_x0=pick(np.array([resid(d, r, b, 0.) for r in sm]).mean(0) /
                                  np.array([resid(d, r, b, 0.) for r in fid]).mean(0), li),
                    noise_x1p5=pick(np.array([resid(d, r, b, 1.5) for r in sm]).mean(0) /
                                    np.array([resid(d, r, b, 1.5) for r in fid]).mean(0), li),
                    small_noise_share_pct=pickf(np.mean([parts(d, r, b)[1]/(parts(d, r, b)[2] + parts(d, r, b)[1])
                                                         for r in sm], 0), li))
            # offsets flagged by the independent audit (2026-12-30)
            der = [r for r in idx['rows'] if r['sample'] == samp and r['name'].startswith('der_')]
            if der:
                e['derivative_mean_over_fid'] = pick(np.array([resid(d, r, b) for r in der]).mean(0)/mu, li)
            e['L1pair_over_L2p8'] = pick(pair/l2.mean(0), li)
            # residual vs EE2 for 0, 50, 100 % of the nominal Poisson subtraction (diagnostic only)
            groups = dict(gower_large=fid, gower_small=sm,
                          flagship2=[by['fs2']], flamingo_L2p8=[by[n] for n in by if n.startswith('flam_L2p8')],
                          flamingo_m10=[by['flam_L1_m10_DMO_lc0_thick']], flamingo_m9=[by[L1PAIR[0]]],
                          flamingo_m8=[by['flam_L1_m8_DMO_lc0_thick']])
            e['noise_scan'] = {g: {f's{s_:g}': pick(np.mean([resid(d, r, b, s_) for r in rows], 0), li)
                                   for s_ in (0., 0.5, 1.)} for g, rows in groups.items() if rows}
            if len(sm) > 2:
                e['gower_ladder']['by_noise_scale'] = {
                    f's{s_:g}': pick(np.mean([resid(d, r, b, s_) for r in sm], 0) /
                                     np.mean([resid(d, r, b, s_) for r in fid], 0), li) for s_ in (0., 0.5, 1.)}
            S[f'bin{b + 1}'] = e
        out[samp] = S
    if th is not None:
        out['theory_pct'] = th['table_pct']
        out['sigma8'] = th['sigma8']
        out['heavy_nu'] = th['heavy_nu']
    out['particle_mass_Msun_h'] = {k: float(f'{v:.3g}') for k, v in MP.items()}
    (od/'data.json').write_text(json.dumps(out, indent=1))
    print('saved', od/'data.json')
