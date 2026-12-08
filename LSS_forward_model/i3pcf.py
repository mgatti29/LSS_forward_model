"""Integrated shear three-point correlation function (i3PCF) of tomographic shear maps, GPU (pixpoint).

Estimator and preprocessing of the production i3PCF script (Projects/RR2/run_i3pcf.py, 218 features per map for 4
bins): shear (not convergence) on the footprint pixels, pixel weights = catalogue weights summed per pixel, aperture
masses M_a and shear 2PCFs xi_+/- per patch from pixpoint.Integrated3PCF, zeta = <M_a xi> - <M_a><xi> over patches:
theta_Q 70', 50', 30' (NSIDE 1024): zeta_- of the tomographic triplets (bin of M_a, bins of xi) and zeta_+ of the
source-weighted merged map; 110' (NSIDE 512, weighted mean of the 4 children): zeta_+ and zeta_- of the merged map.

The only additions: maps stored in either frame (src / mirror from summary_statistics.frame_pixels: rot 2, 3 flip
e2 when a simulation-frame map is pulled to the data frame) and a check that every mock pixel is a footprint pixel.
pixpoint is imported lazily so that the CPU pipeline never needs it.

Production input (2026-12-08): the sparse bins passed to footprint_shear are band-limited first
(summary_statistics.bandlimit_sparse: E and B kept for 50 <= l <= 2000, read back on the stored pixels; driven by
statistics.i3pcf.bandlimit in measure_mocks.i3pcf_inputs).  Everything here is unchanged and also measures the
historical unfiltered inputs.
"""
from itertools import combinations_with_replacement
import numpy as np
import healpy as hp

# theta_Q [arcmin]: (nside, smallest separation [arcmin], nside of the grid of candidate patch centres)
SCALES = {70: (1024, 10.0, 64), 50: (1024, 10.0, 128), 30: (1024, 10.0, 256), 110: (512, 15.0, 64)}


def zeta(M, xi):
    """i3PCF = <M_ap xi> - <M_ap><xi> over the patches; M (n, patches), xi (n, patches, bins)."""
    M, xi = np.asarray(M, np.float64), np.asarray(xi, np.float64)
    return np.einsum("tp,tpb->tb", M, xi)/M.shape[1] - M.mean(1)[:, None]*xi.mean(1)


def footprint_weights(cat, nbins, nside=1024):
    """(footprint pixels, weights (nbins, n_fp) float32) from a catalogue dict {bin: {ra, dec, w}} (data frame)."""
    W = np.array([np.bincount(hp.ang2pix(nside, cat[b]["ra"], cat[b]["dec"], lonlat=True), weights=cat[b]["w"],
                              minlength=hp.nside2npix(nside)) for b in range(nbins)])
    fp = np.flatnonzero(W.sum(0) > 0)
    return fp, W[:, fp].astype(np.float32)


def footprint_shear(bins, fp, W, src=None, mirror=False):
    """Shear g (nbins, 2, n_fp) and weights w (nbins, n_fp) on the footprint from sparse mock bins [{idx_, e1, e2}].
    src: data-frame -> stored-frame pixel permutation (None: stored in the data frame); mirror flips e2."""
    store = fp if src is None else src[fp]           # footprint pixel i is stored at store[i]
    order = np.argsort(store)
    g = np.zeros((len(bins), 2, fp.size), np.float32)
    w = np.zeros((len(bins), fp.size), np.float32)
    for b, m in enumerate(bins):
        pos = np.searchsorted(store[order], m["idx_"])
        ok = pos < store.size
        ok[ok] = store[order][pos[ok]] == m["idx_"][ok]
        if not ok.all():
            raise ValueError(f"bin {b}: {np.sum(~ok)} mock pixels outside the i3PCF footprint")
        rows = order[pos]
        e1 = np.asarray(m["e1"], np.float32)
        e2 = np.asarray(m["e2"], np.float32)*(-1 if mirror else 1)
        good = np.isfinite(e1) & np.isfinite(e2)     # NaN pixels get weight 0
        g[b, 0, rows[good]], g[b, 1, rows[good]], w[b, rows[good]] = e1[good], e2[good], W[b, rows[good]]
    return g, w


def footprint_512(fp):
    """NSIDE-512 parents (RING) of NSIDE-1024 footprint pixels and the parent index of every pixel."""
    return np.unique(hp.nest2ring(512, hp.ring2nest(1024, fp)//4), return_inverse=True)


def integrated3pcf(fp, theta_Q, device="gpu", fp512=None, scales=SCALES):
    """pixpoint.Integrated3PCF of one theta_Q on the footprint fp (NSIDE-1024 RING pixels), with the parameters of
    the production run (run_i3pcf.py, PixPoint 8.1.0): the object used by I3PCF and by make_i3pcf_pairs.py."""
    import pixpoint
    nside, theta_min, nside_centers = scales[theta_Q]
    if fp512 is None:
        fp512 = footprint_512(fp)[0]
    mask = np.zeros(hp.nside2npix(nside))
    mask[fp if nside == 1024 else fp512] = 1
    return pixpoint.Integrated3PCF.from_mask(
        nside, mask, nside_centers, patch_size=theta_Q, theta_Q=theta_Q, f_mask=0.5,
        nbins=int(np.ceil(np.log2(1.6*theta_Q/theta_min) - 1e-9)), theta_min=theta_min,
        theta_max=1.6*theta_Q, resolution_factor=4.0, cell_moments="quad", device=device, fastmath=False,
        map_precision="float32", rotation_precision="float32", accumulation_precision="float64",
        pair_search_precision="float64", pack_pairs=True, pack_host_pairs=True)


class I3PCF:
    """One pixpoint.Integrated3PCF per theta_Q on a fixed footprint; reusable for every map of that footprint."""

    def __init__(self, fp, nbins, pairs=None, scales=SCALES, device="gpu"):
        import os
        self.fp, self.nbins = fp, nbins
        self.triplets = list(combinations_with_replacement(range(nbins), 3))
        fp512, self.parent = footprint_512(fp)
        self.corrs = {}
        for theta_Q in scales:
            corr = integrated3pcf(fp, theta_Q, device=device, fp512=fp512, scales=scales)
            path = pairs.format(theta_Q=theta_Q) if pairs else None
            if path:                                  # pair files fix patch centres, binning and footprint of a run
                if not os.access(path, os.R_OK):      # a named pair file must exist (no silent 1-2 h rebuild)
                    raise FileNotFoundError(f"i3PCF pair file {path} not readable")
                corr.load_pairs(path, release_host_pairs=True)
            else:
                corr.preprocess(release_host_pairs=True)
            self.corrs[theta_Q] = corr

    def __call__(self, g, w):
        """Feature vector of one map set (g, w from footprint_shear)."""
        wm = w.sum(0)
        gm = np.einsum("zcp,zp->cp", g, w)
        np.divide(gm, wm, out=gm, where=wm != 0)
        w5 = np.bincount(self.parent, weights=wm)
        g5 = np.array([np.bincount(self.parent, weights=wm*gm[c]) for c in range(2)])
        np.divide(g5, w5, out=g5, where=w5 != 0)
        x = []
        for theta_Q, corr in self.corrs.items():
            if theta_Q != 110:
                r = corr.gg(g, w, flip_g1=True, return_device=False)
                pairs = [tuple(c) for c in r.gg_combinations]
                x.append(zeta(r.M_a[[a for a, _, _ in self.triplets]],
                              r.xi_m[[pairs.index((b, c)) for _, b, c in self.triplets]]))
                r = corr.gg(gm[None], wm[None], flip_g1=True, return_device=False)
                x.append(zeta(r.M_a, r.xi_p))
            else:
                r = corr.gg(g5[None].astype(np.float32), w5[None].astype(np.float32), flip_g1=True,
                            return_device=False)
                x += [zeta(r.M_a, r.xi_p), zeta(r.M_a, r.xi_m)]
        return np.concatenate([z.ravel() for z in x])
