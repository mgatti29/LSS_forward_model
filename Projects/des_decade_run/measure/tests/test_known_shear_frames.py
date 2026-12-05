"""Regression test: coordinate frames with a known shear field (added 2026-12-04, user request).
usage: python test_known_shear_frames.py [OUT_DIR] [--rots 0 1 2 3] ; exits 1 if any check fails.

  A known convergence kappa_sim (Gaussian random field plus
one compact Gaussian 'halo' blob) is put in the SIMULATION frame, its pure-E shear computed exactly, and mocks are
built the way the generators do:
  * mdet-like  : shear stored at the rotated catalogue pixels in the simulation frame, no sign change
                 (lensing.make_WL_sample: everything is binned at pix = rotate_and_rebin(catalogue)).
  * BFD-like   : shear read at pix_sim and stored at the catalogue pixel (data frame), g2 *= mirror_sign
                 (bfd_utils.make_BFD_sample, count estimator), plus a variant WITHOUT the flip.
  * kappa_CMB  : kappa_sim itself (scalar, simulation frame).
Each mock is passed through the measurement driver's own Fields.prepare (KS, frame move, smoothing).  Truth in the
data frame: kappa_data = kappa_sim[src] (scalar pull-back, src = frame_pixels = maps.unrotate_map indices).
Also tests the shear pull-back of the i3PCF (footprint_shear) against the shear of kappa_data, and the tangential /
cross shear around the blob.  Footprints: the real run050 DESY6 (sim frame) and BFD (data frame) pixels.
"""
import os, sys, json, tempfile
from pathlib import Path
import numpy as np, healpy as hp
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))          # repository root (LSS_forward_model package)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # measure/ (driver)
import LSS_forward_model.summary_statistics as ss
from LSS_forward_model.maps import unrotate_map
from LSS_forward_model.i3pcf import footprint_shear
import measure_mocks as mm

NSIDE, LMAX, LMIN = 1024, 2000, 50
SIM = Path(os.environ.get('LFM_FRAME_TEST_SIM', '/global/cfs/cdirs/m5099/DESY6_mocks_new/runsW/run050'))   # any finished mock directory (footprints)
import argparse
ap = argparse.ArgumentParser(); ap.add_argument('out', nargs='?', default='.'); ap.add_argument('--rots', type=int, nargs='+', default=[0, 1, 2, 3])
ARGS = ap.parse_args()
OUT = Path(ARGS.out); OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)
npix = hp.nside2npix(NSIDE)
ell = np.arange(LMAX + 1.)

# ---- known field in the simulation frame
cl = np.zeros(LMAX + 1); cl[2:] = 1e-9*(ell[2:]/100.)**-1.2*np.exp(-(ell[2:]/1500.)**2)
np.random.seed(7)                                   # hp.synalm draws from the global numpy RNG
alm = hp.synalm(cl, lmax=LMAX, new=True)
kap_sim = hp.alm2map(alm, NSIDE, lmax=LMAX)
blob_ra, blob_dec = 30.0, -30.0                     # blob placed at a DATA-frame position inside DES (moved below)
blob_sigma = np.radians(0.3)

def blob(center_vec):
    d = np.arccos(np.clip(np.dot(np.array(hp.pix2vec(NSIDE, np.arange(npix))).T, center_vec), -1, 1))
    return 0.05*np.exp(-0.5*(d/blob_sigma)**2)

def shear_of(kmap):
    """Exact pure-E shear whose production KS E mode is kmap (band-limited LMAX): gamma_E,lm = kappa_lm / f_l."""
    f = np.zeros(LMAX + 1); f[2:] = np.sqrt(ell[2:]*(ell[2:] + 1)/((ell[2:] + 2)*(ell[2:] - 1)))
    a = hp.map2alm(kmap, lmax=LMAX, iter=3)
    gE = hp.almxfl(a, np.divide(1, f, out=np.zeros_like(f), where=f > 0))
    z = np.zeros_like(gE)
    _, g1, g2 = hp.alm2map([z, gE, z], NSIDE, lmax=LMAX, pol=True)
    return g1, g2

cfg = {'maps': dict(nside=NSIDE, lmax=LMAX, lmin=LMIN, kernel='tophat', scales=[12.0, 24.0], dtype='float64'),
       'observables': {'MD': dict(kind='shear', frame='simulation'), 'BF': dict(kind='shear', frame='catalogue'),
                       'BFnoflip': dict(kind='shear', frame='catalogue'), 'MDflip': dict(kind='shear', frame='simulation'),
                       'KC': dict(kind='kappa', frame='simulation')}}

class StubMock:
    def __init__(self, r, data): self.r, self._d = r, data
    def data(self, obs): return self._d[obs]

def corr(a, b, m): a, b = a[m] - a[m].mean(), b[m] - b[m].mean(); return float(np.sum(a*b)/np.sqrt(np.sum(a*a)*np.sum(b*b)))
def rres(a, b, m): return float(np.std(a[m] - b[m])/np.std(b[m]))

res = {}
for r in ARGS.rots:
    src = ss.frame_pixels(NSIDE, r)                                 # data pixel p <- sim pixel src[p]
    # blob: data-frame position -> simulation-frame position (centre of the sim pixel feeding that data pixel)
    p_data = hp.ang2pix(NSIDE, blob_ra, blob_dec, lonlat=True)
    kap = kap_sim + blob(np.array(hp.pix2vec(NSIDE, src[p_data])))
    g1s, g2s = shear_of(kap)                                         # shear in the simulation frame
    kap_data = kap[src]                                              # truth, data frame
    assert np.array_equal(kap_data, unrotate_map(kap, NSIDE, r)) if r else True
    sgn = -1. if ss.MIRROR[r] else 1.
    md = np.load(SIM/f'mock_halo_b0_r{r}_DESY6.npy', allow_pickle=True).item()[3]['idx_']   # sim-frame footprint
    bf = np.load(SIM/f'mock_halo_b0_r{r}_BFD.npy', allow_pickle=True).item()[3]['idx_']     # data-frame footprint
    data = {'MD': {0: dict(idx_=md, e1=g1s[md], e2=g2s[md])},
            'MDflip': {0: dict(idx_=md, e1=g1s[md], e2=-g2s[md] if ss.MIRROR[r] else g2s[md])},  # hypothetical double transform
            'BF': {0: dict(idx_=bf, e1=g1s[src[bf]], e2=sgn*g2s[src[bf]])},
            'BFnoflip': {0: dict(idx_=bf, e1=g1s[src[bf]], e2=g2s[src[bf]])},
            'KC': kap}
    with tempfile.TemporaryDirectory(dir=os.environ.get('LFM_SCRATCH')) as tmp:
        F = mm.Fields(StubMock(r, data), cfg, tmp, {})
        for n in ('MD:0', 'MDflip:0', 'BF:0', 'BFnoflip:0', 'KCMB'.replace('KCMB', 'KC')):
            F.prepare(n)
        truth_alm = ss.scalar_alm(kap_data, LMAX, LMIN)
        out = {}
        for j, sc in enumerate(cfg['maps']['scales']):
            t = hp.alm2map(hp.almxfl(truth_alm, ss.window(LMAX, sc)), NSIDE, lmax=LMAX)
            mmask, bmask = F.mask('MD:0'), F.mask('BF:0')
            # interior of each footprint (>1 deg from the edge) to separate frame errors from mask leakage
            inner = lambda m: hp.ud_grade(hp.ud_grade(m.astype(float), 64) > 0.999, NSIDE) > 0.5
            mi, bi = mmask & inner(mmask), bmask & inner(bmask)
            M, Mf, B, Bn, K = F.load(['MD:0', 'MDflip:0', 'BF:0', 'BFnoflip:0', 'KC'], j)
            out[f'{sc:g}'] = {
                'MD_vs_truth_corr': corr(M, t, mi), 'MD_vs_truth_relres': rres(M, t, mi),
                'MDflip_vs_truth_corr': corr(Mf, t, mi),
                'BF_vs_truth_corr': corr(B, t, bi), 'BF_vs_truth_relres': rres(B, t, bi),
                'BFnoflip_vs_truth_corr': corr(Bn, t, bi),
                'KC_vs_truth_corr': corr(K, t, mi), 'KC_vs_truth_relres': rres(K, t, mi),
                'MD_vs_BF_corr_overlap': corr(M, B, mi & bi), 'MD_vs_KC_corr': corr(M, K, mi), 'BF_vs_KC_corr': corr(B, K, bi)}
    # i3PCF pull-back: shear stored in the sim frame -> footprint (data frame), mirror flips e2; compare with the
    # exact shear of kappa_data on the same pixels
    g1d, g2d = shear_of(kap_data)
    fp = bf
    for mirror, key in ((ss.MIRROR[r], 'i3pcf_pullback'), (not ss.MIRROR[r], 'i3pcf_wrongsign')):
        sim_pix = src[fp]
        g, _ = footprint_shear([dict(idx_=sim_pix, e1=g1s[sim_pix], e2=g2s[sim_pix])], fp, np.ones((1, fp.size), np.float32),
                               src=src, mirror=mirror)
        out[key] = {'g1_corr': corr(g[0, 0], g1d[fp], slice(None)), 'g2_corr': corr(g[0, 1], g2d[fp], slice(None)),
                    'g2_relres': rres(g[0, 1], g2d[fp], slice(None))}
    # tangential / cross shear around the blob in the data frame (BFD-like pixels within 1.5 deg)
    v0 = np.array(hp.ang2vec(blob_ra, blob_dec, lonlat=True))
    near = hp.query_disc(NSIDE, v0, np.radians(1.5))
    th, ph = hp.pix2ang(NSIDE, near); th0, ph0 = hp.pix2ang(NSIDE, p_data)
    # position angle of each pixel around the blob in the local (theta, phi) basis of the pixel (healpy: e1 along
    # theta-hat/phi-hat, flat-sky approximation is adequate at 1.5 deg)
    dth, dph = th - th0, (ph - ph0)*np.sin(th0)
    phi = np.arctan2(dph, dth)
    for flip, key in ((sgn, 'blob_with_flip'), (1.0, 'blob_without_flip')):
        e1, e2 = g1s[src[near]], flip*g2s[src[near]]
        gt = -(e1*np.cos(2*phi) + e2*np.sin(2*phi)); gx = (e1*np.sin(2*phi) - e2*np.cos(2*phi))
        # sign of gt is convention dependent; report the true-field values for reference
        e1t, e2t = g1d[near], g2d[near]
        gtt = -(e1t*np.cos(2*phi) + e2t*np.sin(2*phi)); gxt = (e1t*np.sin(2*phi) - e2t*np.cos(2*phi))
        out[key] = {'gt_mean': float(gt.mean()), 'gx_mean_abs': float(np.abs(gx).mean()),
                    'truth_gt_mean': float(gtt.mean()), 'truth_gx_mean_abs': float(np.abs(gxt).mean())}
    res[r] = out
    print(r, json.dumps(out, indent=0), flush=True)
(OUT/'known_shear_test.json').write_text(json.dumps(res, indent=1) + '\n')

# ---- pass / fail (thresholds: correct routes recover the truth up to cut-sky KS leakage, ~0.993 at 12-24')
fails = []
def check(ok, msg):
    if not ok:
        fails.append(msg)
for r, o in res.items():
    for sc in ('12', '24'):
        a = o[sc]
        check(a['MD_vs_truth_corr'] > 0.98, f'rot {r} {sc}: sim-frame (mdet) route {a["MD_vs_truth_corr"]:.4f}')
        check(a['BF_vs_truth_corr'] > 0.98, f'rot {r} {sc}: catalogue-frame (BFD) route {a["BF_vs_truth_corr"]:.4f}')
        check(a['KC_vs_truth_corr'] > 1 - 1e-10, f'rot {r} {sc}: scalar kappa route {a["KC_vs_truth_corr"]}')
        check(a['MD_vs_BF_corr_overlap'] > 0.995, f'rot {r} {sc}: mdet x BFD overlap {a["MD_vs_BF_corr_overlap"]:.4f}')
        if ss.MIRROR[r]:     # the wrong variants must fail at rot 2, 3
            check(abs(a['MDflip_vs_truth_corr']) < 0.1, f'rot {r} {sc}: extra e2 flip not detected')
            check(abs(a['BFnoflip_vs_truth_corr']) < 0.1, f'rot {r} {sc}: missing generator flip not detected')
    check(o['i3pcf_pullback']['g1_corr'] > 1 - 1e-5 and o['i3pcf_pullback']['g2_corr'] > 1 - 1e-5,
          f'rot {r}: i3PCF pull-back shear != data-frame shear')
    check(o['i3pcf_wrongsign']['g2_corr'] < -1 + 1e-5, f'rot {r}: i3PCF wrong sign not detected')
    b, nb = o['blob_with_flip'], o['blob_without_flip']
    check(abs(b['gt_mean'] - b['truth_gt_mean']) < 1e-6*abs(b['truth_gt_mean']), f'rot {r}: blob tangential shear')
    if ss.MIRROR[r]:
        check(abs(nb['gt_mean']) < 0.2*abs(nb['truth_gt_mean']), f'rot {r}: blob without flip not degraded')
print('FAILED:\n  ' + '\n  '.join(fails) if fails else f'known-shear frame test PASSED (rotations {ARGS.rots})')
sys.exit(1 if fails else 0)
