#!/usr/bin/env python3
"""Twin-equivalence audit of the external N-body references (Flagship 2, FLAMINGO DMO) against their Gower Street
counterparts (Fiducial boxes, FLAMINGO twin Flamingo_big), BEFORE attributing residuals to numerical resolution.

Stage 'theory' (no measurements needed):
  1. cosmology table + sigma_8 (total, cb) of the four cosmologies as the theory reads them (nbval_theory),
  2. theory ratio reference/Gower on a COMMON shell layout and n(z), per backend (lin, HMcode-2020, EE2):
     what the parameter and neutrino-species differences alone do to C_l (Flagship 2 vs Fiducial; FLAMINGO vs twin;
     plus a twin with FLAMINGO's 1 x 0.06 eV + 2 massless species to isolate the species split),
  3. Fiducial PKDGRAV runs: achLinSpecies = "g+ncdm[0]+fld+metric" while the V14_014 CLASS file has three
     non-degenerate species (ncdm[0] the lightest), so the perturbations of the two heavy species are absent from the
     force.  Linear sub-horizon growth with and without the heavy-nu source term (CAMB transfer ratios, z <= 49)
     -> R(k, z) = (delta_cb,without / delta_cb,with)^2, and its C_l effect (response 1 and 2 brackets),
  4. cold-matter vs total-matter source: C_l with P_cb (as a cb-only map with an Omega_m prefactor would carry)
     over P_tot, for scale.
Stage 'data' (reads results<tag>/bandpowers.npz of nbval_compare): sample variance, shot-noise share and its
  sensitivity, shell-layout corrections and the thin/thick and chain tests, FLAMINGO m10/m9/m8 ladder, and the
  expected non-resolution budget vs the observed residuals.
Outputs: <workdir>/twin_audit<tag>/{theory.npz, theory.json, data.json}.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nbval_config as C       # noqa: E402

LREP = [90, 203, 455, 832, 1244, 1861]


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def layout(out_npz, sample):
    import nbval_compare as NC
    meta, S = NC.load(out_npz)
    return S[sample]['A'], np.asarray(meta['z_near']), np.asarray(meta['z_far'])


def sigma8(grid):
    import camb
    p = grid.pars.copy()
    p.set_matter_power(redshifts=[0.], kmax=20.)
    r = camb.get_results(p)
    return dict(tot=float(r.get_sigma8_0()), cb=float(r.get_sigmaR(8., var1='delta_nonu', var2='delta_nonu',
                                                                     hubble_units=True)[-1]))


def cl_layout(T, grid, P, A, zn, zf):
    from nbval_conventions import LMAX
    ells = np.arange(LMAX + 1)
    L = T.Limber(grid, np.maximum(ells, 1))
    I = L.shell_terms(P, T.shell_chi_edges(grid, zn, zf))
    return np.einsum('aj,aj,lj->al', A, A, I)             # auto spectra per bin, l = 0..LMAX


def heavy_nu_growth(c):
    """R(k, z) = (delta_cb without heavy-nu source / with)^2, linear sub-horizon growth from z = 49 (PKDGRAV start)."""
    import camb
    import nbval_theory as T
    zs = np.concatenate([np.linspace(0, 3.6, 37), np.geomspace(3.8, 49., 40)])
    p = T.camb_params(c, kmax=60., zs=zs[::-1])
    r = camb.get_results(p)
    tr = r.get_matter_transfer_data()
    k = tr.transfer_data[0, :, 0]/c['h']                              # h/Mpc
    zt = np.asarray(p.Transfer.PK_redshifts[:p.Transfer.PK_num_redshifts], float)
    Tcb = tr.transfer_data[camb.model.Transfer_nonu - 1]              # (nk, nz)
    Tnu = tr.transfer_data[camb.model.Transfer_nu - 1]
    order = np.argsort(-zt)                                           # high z first
    zt, Tcb, Tnu = zt[order], Tcb[:, order], Tnu[:, order]
    lna_t = -np.log1p(zt)
    ratio = Tnu/Tcb                                                   # delta_nu/delta_cb(k, z)
    h0 = c['h']*100.
    Ocb = c['Omega_cb']
    a_i = 1/50.
    lna = np.linspace(np.log(a_i), 0., 4000)
    a = np.exp(lna); z = 1/a - 1
    H = r.hubble_parameter(z)
    dlnH = np.gradient(np.log(H), lna)
    rho = r.get_background_densities(a, vars=['nu', 'cdm', 'baryon'])   # 8 pi G a^4 rho
    om_nu = rho['nu']/(rho['cdm'] + rho['baryon'])*Ocb                  # Omega_nu(a) a^3 in units of rho_crit,0
    src_pref = 1.5*(h0/H)**2/a**3
    rk = np.array([np.interp(lna, lna_t, ratio[ik]) for ik in range(len(k))])      # (nk, nlna)
    iz49 = np.argmin(np.abs(zt - 49.))
    f_i = np.array([np.gradient(np.log(np.abs(Tcb[ik])), lna_t)[iz49] for ik in range(len(k))])
    out = []
    for with_nu in (True, False):
        d, dp = np.ones(len(k)), f_i.copy()
        ds = np.empty((len(k), len(lna))); ds[:, 0] = d

        def rhs(jj, d, dp):
            s = Ocb + (om_nu[jj]*rk[:, jj] if with_nu else 0.)
            return dp, -(2 + dlnH[jj])*dp + src_pref[jj]*s*d
        for j in range(len(lna) - 1):                                      # RK2 (midpoint) in ln a
            h = lna[j + 1] - lna[j]
            k1 = rhs(j, d, dp)
            k2 = rhs(j + 1, d + 0.5*h*k1[0], dp + 0.5*h*k1[1])
            d, dp = d + h*k2[0], dp + h*k2[1]
            ds[:, j + 1] = d
        out.append(ds)
    res = (out[1]/out[0])**2
    chk = out[0][:, -1]/(Tcb[:, -1]/Tcb[:, iz49])                          # 'with' growth vs CAMB, z 49 -> 0
    return k, z, res, chk


def theory_stage(cfg, wd, od):
    import nbval_theory as T
    from nbval_conventions import EDGES
    import nbval_compare as NC
    cos = dict(fid=T.cosmo_from_sim(str(Path(cfg['sim_template'].format(suite='Fiducial', run='1_big')))),
               fs2=T.flagship_cosmo(),
               twin=T.cosmo_from_sim(str(Path(cfg['sim_template'].format(suite='Flamingo_big', run='')).resolve())),
               flamingo=T.flamingo_cosmo())
    tw_fnu = dict(cos['twin']); tw_fnu['nu'] = dict(masses=[0.06], n_ur=2.0308)
    cos['twin_with_flamingo_nu'] = tw_fnu
    grids, s8 = {}, {}
    for n, c in cos.items():
        log('PowerGrid', n)
        grids[n] = T.PowerGrid(c)
        s8[n] = sigma8(grids[n])
    lay = dict(gower=layout(wd/'out/fid_1_big.npz', 'DESY6'),
               flamingo=layout(wd/'out/flam_L2p8_m9_DMO_lc0_thick.npz', 'DESY6'))
    lay_ngc = dict(gower=layout(wd/'out/fid_1_big.npz', 'NGC'),
                   flamingo=layout(wd/'out/flam_L2p8_m9_DMO_lc0_thick.npz', 'NGC'))
    pairs = dict(fs2_over_fid=('fs2', 'fid', 'gower'), flamingo_over_twin=('flamingo', 'twin', 'flamingo'),
                 flamingo_over_twin_gowerlayout=('flamingo', 'twin', 'gower'),
                 twin_flamingonu_over_twin=('twin_with_flamingo_nu', 'twin', 'flamingo'))
    arrays, js = {}, dict(cosmo=cos, sigma8=s8, ell_rep=LREP)
    ell = NC.ell_eff()
    for samp, L in (('DESY6', lay), ('NGC', lay_ngc)):
        for pn, (a_, b_, ln) in pairs.items():
            A, zn, zf = L[ln]
            for be in ('lin', 'hm2020', 'ee2'):
                Pa = grids[a_].power(be, 'const')[0]; Pb = grids[b_].power(be, 'const')[0]
                ra = NC.binned(cl_layout(T, grids[a_], Pa, A, zn, zf)) / NC.binned(cl_layout(T, grids[b_], Pb, A, zn, zf))
                arrays[f'{samp}|{pn}|{be}'] = ra
        # cb-only source (P_cb) over total, Fiducial cosmology, Gower layout
        g = grids['fid']; A, zn, zf = L['gower']
        Pt = g.power('ee2', 'const')[0]
        Pcb = Pt*(g.lin['cb']/g.lin['tot'])
        arrays[f'{samp}|cb_over_tot|ee2'] = NC.binned(cl_layout(T, g, Pcb, A, zn, zf))/NC.binned(cl_layout(T, g, Pt, A, zn, zf))
    # finite box: theory with P(k < 2 pi / L) = 0 over full theory (Fiducial cosmology, Gower layout) for the small
    # (500 Mpc/h) and large (1250 Mpc/h) Gower boxes -- the missing-mode part of the box-size effect only
    for samp, L in (('DESY6', lay), ('NGC', lay_ngc)):
        g = grids['fid']; A, zn, zf = L['gower']
        Pt = g.power('ee2', 'const')[0]
        base = NC.binned(cl_layout(T, g, Pt, A, zn, zf))
        for box in (500., 1250.):
            Pc = Pt.copy(); Pc[:, g.k < 2*np.pi/box] = 0.
            arrays[f'{samp}|boxcut{int(box)}|ee2'] = NC.binned(cl_layout(T, g, Pc, A, zn, zf))/base
    log('heavy-nu growth ODE (Fiducial V14_014)')
    k, z, R, chk = heavy_nu_growth(cos['fid'])
    g = grids['fid']
    Rg = np.ones_like(g.lin['tot'])
    for iz, zz in enumerate(g.z):
        jz = np.argmin(np.abs(z - zz))
        Rg[iz] = np.interp(np.log(g.k), np.log(k), R[:, jz], left=R[0, jz], right=R[-1, jz])
    for samp, L in (('DESY6', lay), ('NGC', lay_ngc)):
        A, zn, zf = L['gower']
        Pt = g.power('ee2', 'const')[0]
        base = NC.binned(cl_layout(T, g, Pt, A, zn, zf))
        for resp in (1, 2):
            arrays[f'{samp}|heavynu_resp{resp}|ee2'] = NC.binned(cl_layout(T, g, Pt*Rg**resp, A, zn, zf))/base
    zsel = [0., 0.5, 1., 2.]
    js['heavy_nu'] = dict(note='Fiducial V14_014 (Omega_ncdm 1.86e-5, 2.10e-4, 1.20e-3; only ncdm[0] in achLinSpecies): '
                               'R = (delta_cb without nu source / with)^2; CAMB delta_nu of all massive species',
                          k=[0.01, 0.03, 0.1, 0.3, 1., 3.],
                          R={f'z{zz}': [float(np.interp(np.log(kk), np.log(k), R[:, np.argmin(np.abs(z - zz))]))
                                        for kk in (0.01, 0.03, 0.1, 0.3, 1., 3.)] for zz in zsel},
                          growth_check_vs_camb=dict(k=[0.01, 0.1, 1.], ratio=[float(np.interp(np.log(kk), np.log(k), chk))
                                                                              for kk in (0.01, 0.1, 1.)]))
    np.savez(od/'theory.npz', ell=ell, edges=EDGES, R_k=k, R_z=z, R=R, **arrays)
    li = [int(np.argmin(np.abs(ell - l))) for l in LREP]
    js['table_pct'] = {key: {f'b{b+1}': [round(100*(v[b, i] - 1), 3) for i in li] for b in range(v.shape[0])}
                       for key, v in arrays.items()}
    (od/'theory.json').write_text(json.dumps(js, indent=1, default=float))
    log('saved', od)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['theory', 'data'])
    ap.add_argument('--config', default=None)
    ap.add_argument('--tag', default='_v1')
    a = ap.parse_args()
    cfg = C.load(a.config)
    C.setup_paths(cfg)
    wd = Path(C.need(cfg, 'workdir'))
    od = wd/f'twin_audit{a.tag}'
    od.mkdir(exist_ok=True)
    if a.stage == 'theory':
        theory_stage(cfg, wd, od)
    else:
        import twin_audit_data
        twin_audit_data.run(cfg, wd, od, a.tag)


if __name__ == '__main__':
    main()
