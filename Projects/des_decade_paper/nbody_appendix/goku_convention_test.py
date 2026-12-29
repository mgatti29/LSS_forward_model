"""Which matter power does GokuNEmu emulate (total incl. nu, or cb)? Compare its linear and low-k nonlinear output
with CAMB delta_tot and delta_nonu at large Sum m_nu (P_cb/P_tot ~ (1-f_nu)^-2 at k >> k_fs)."""
import numpy as np, camb, json, warnings
from gokunemu import MatterPowerEmulator
out = {}
for mnu in (0.06, 0.3, 0.5):
    Om, Ob, h, As, ns = 0.31, 0.048, 0.68, 2.1e-9, 0.965
    p = camb.CAMBparams()
    omnu = mnu/93.14/h**2
    p.set_cosmology(H0=100*h, ombh2=Ob*h*h, omch2=(Om-Ob-omnu)*h*h, mnu=mnu, num_massive_neutrinos=3, nnu=3.044)
    p.InitPower.set_params(As=As, ns=ns); p.set_matter_power(redshifts=[1.0, 0.0], kmax=20)
    r = camb.get_results(p)
    res = {}
    for name, var in (('tot', 'delta_tot'), ('cb', 'delta_nonu')):
        kh, z, P = r.get_matter_power_spectrum(minkh=1e-3, maxkh=10, npoints=400, var1=var, var2=var)
        res[name] = (kh, z, P)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for variant in ('W',):
            emu = MatterPowerEmulator(variant=variant)
            kl, Pl = emu.get_matter_power_lin(Om=Om, Ob=Ob, hubble=h, As=As, ns=ns, mnu=mnu, redshifts=np.array([0., 1.]))
            kn, Pn = emu.get_matter_power(Om=Om, Ob=Ob, hubble=h, As=As, ns=ns, mnu=mnu, redshifts=np.array([0., 1.]))
    kh, z, Pt = res['tot']; _, _, Pc = res['cb']
    row = {}
    for zi, zz in enumerate((0., 1.)):
        iz = list(np.round(z, 3)).index(zz)
        for kk in (0.02, 0.05, 0.1, 0.3, 0.5):
            pt = np.interp(kk, kh, Pt[iz]); pc = np.interp(kk, kh, Pc[iz])
            pl = np.interp(kk, kl, np.asarray(Pl)[0, zi]); pn = np.interp(kk, kn, np.asarray(Pn)[0, zi])
            row[f'z{zz}_k{kk}'] = dict(lin_over_tot=round(pl/pt, 4), lin_over_cb=round(pl/pc, 4),
                                       nl_over_tot=round(pn/pt, 4), nl_over_cb=round(pn/pc, 4), cb_over_tot=round(pc/pt, 4))
    out[mnu] = row
    print('mnu', mnu, json.dumps({k: v for k, v in row.items() if k.startswith('z0.0')}, indent=0))
json.dump(out, open('goku_convention_test.json', 'w'), indent=1)
