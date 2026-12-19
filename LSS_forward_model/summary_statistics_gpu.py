"""GPU summary statistics of the DES Y6 / DECADE measurement (companion of summary_statistics.py, the CPU statistics).

Part 1  Directional spherical scattering statistics (WPH/ST families P00, S1, D01, D11, C01, C11): DirectionalCrossST,
        reduce, reduce_imag, concatenate, label_names.  Production configuration: complex wavelets, refine 4, row cut.
Part 2  i3PCF (EXPERIMENTAL until its end-to-end CPU/GPU validation is complete): I3PCFGPU, FootprintMaps.

The input step (sparse stored shear -> masked maps, mean subtraction, mass-map alm) is shared with the CPU driver:
summary_statistics.sparse_shear_input, ks_E_alm, data_frame_alm.  JAX (part 1), CuPy and pixpoint (part 2) are
imported lazily or are optional; see Projects/des_decade_run/measure/slurm/GPU_ENVIRONMENT.md.

=====================================================================================================================
Part 1. Directional spherical scattering statistics
=====================================================================================================================
Directional spherical scattering statistics (WPH/ST families) with genuine tomographic cross-correlations.

Specification: Projects/des_decade_run/measure/tests/dst/ESTIMATOR_SPEC.md.  Built on the transform primitives of Megan Zhao's somapy
(``somapy.harmonic.ScatterTransform``: s2wav directional wavelets, per-scale Fejer-1 CAR geometries, numpy or
JAX/GPU backend: geometries, quadrature weights, masks, filters, harmonic analysis), used unmodified.

Wavelets (``wavelet='real'`` or ``'complex'``)
    real:    Psi = Psi_e, the s2wav N = 3 filter (azimuthal orders 0, +-2): real, even under a rotation by pi.
    complex: Psi = Psi_e + i Psi_o, Psi_o the s2wav N = 4 angular profile (orders +-1, +-3) with the same radial
             kernel, a real kernel symmetric about the wavelet axis and odd under a rotation by pi.  The pair is
             nearly analytic (1.2 % of the angular energy in the back half-plane), so |W| is the local envelope.
             Re(complex W) is exactly the real-option W.  For a real field W(gamma + pi) = conj W(gamma).
    Five directions gamma_g = 2 pi g / 5 (g = 0..4).  g -> g + 1 is an exact rotation by 2 pi / 5, g -> -g is
    parity.  The moduli are pi-periodic, so their five directions are five distinct orientations in [0, pi).

For nf fields (tomographic bins), W^a_{j,g}, U^a = |W^a| and the second layer V^a_{j1,g1;j2,g2} =
Psi_{j1,g1} * U^a_{j2,g2} (complex filters in the complex option) are computed ONCE per field; every statistic
of every bin pair is a weighted inner product of these maps (<.> = sum_p w_p (.) / sum_p w_p, quadrature
weights x mask; larger j is the finer scale):

    P00[a,b,j,g]                 = <W^a_{j,g} conj(W^b_{j,g})>
    S1 [a,j,g]                   = <U^a_{j,g}>
    D01[a,j,g,b,j',g']           = <W^a_{j,g} U^b_{j',g'}> - <W^a_{j,g}><U^b_{j',g'}>,  j <= j'
    D11[a,j,g,b,j',g']           = <U^a_{j,g} U^b_{j',g'}> - <U^a_{j,g}><U^b_{j',g'}>,  all j, j'
    C01[a,b,j1,j2,g1,g2]         = 4 pi / norm sum_p w W^a_{j1,g1} conj(V^b_{j1,g1;j2,g2}),          j1 < j2
    C11[a,b,j1,j2,j2',g1,g2,g2'] = 4 pi / norm sum_p w V^a_{j1,g1;j2,g2} conj(V^b_{j1,g1;j2',g2'}), j1 < j2, j2'

(a enters linearly and b through the modulus in D01 and C01).  For real wavelets P00, S1, C01, C11 are exactly
somapy's ``from_alm(alm_a, alm_b)``.  D01/D11 are evaluated on the geometry of the finer scale: the coarser,
band-limited W_j is synthesised there exactly and its modulus taken pointwise.

Orientation averaging (``reduce``): every family maps to its complex conjugate under a rotation by pi of all
orientation slots, pixel by pixel (W -> conj W, U -> U, V -> conj V).  The average over all absolute orientations
(the five directions and their pi partners) is therefore exactly Re of the average over g -> g + 1, which is what
``reduce`` returns, optionally (default) also averaged over parity (delta -> -delta).  Exact exchange duplicates
are removed: P00^{ab} = conj P00^{ba}; D11 and C11 (a,b) <-> (b,a) with swapped slots (conj for C11); D01 and
C01 keep all ordered pairs.  ``reduce_imag`` gives the imaginary parts of the rotation-only averages (diagnostic:
zero in expectation).  ``raw`` gives every orientation index (unaveraged diagnostic).

=====================================================================================================================
Part 2. i3PCF (experimental)
=====================================================================================================================
GPU-resident driver of the historical integrated shear 3PCF (i3PCF): same estimator, kernel unchanged.

The estimator is the one of the user's production script (Projects/RR2/run_i3pcf.py) and of
LSS_forward_model.i3pcf: pixpoint.Integrated3PCF per theta_Q (70', 50', 30' at NSIDE 1024 with zeta_- of the
20 tomographic triplets and zeta_+ of the merged map; 110' at NSIDE 512 with zeta_+ and zeta_- of the merged map),
218 features for 4 bins.  The pair sums and apertures stay in pixpoint (they already run as CUDA kernels on
device-resident pair geometry); what this module changes is everything around them:

* one persistent object per footprint: the footprint row lookup of every frame (data frame and the four
  simulation-frame rotations) is built once and kept on the device, so a realisation is pulled onto the
  footprint by one gather instead of an argsort + searchsorted per bin;
* the per-realisation preprocessing (pull-back, e2 mirror flip, NaN -> weight 0, source-weighted merge of the
  bins, nside-512 parent average for 110') runs on the GPU in the same floating-point order as the NumPy
  reference (separate multiply / add kernels, no FMA contraction, float64 parent sums), and the maps are handed
  to pixpoint as device arrays (no host round trip; pixpoint's row space = the footprint rows);
* zeta = <M xi> - <M><xi> is reduced on the device and only the 218 numbers come back;
* scales can be split over several GPUs (one process per GPU, `scales=`), so the geometry (41-74 GB for all
  four scales of one footprint) does not have to fit one card.

CuPy is optional (xp=numpy gives the reference path used by the tests); pixpoint is imported lazily.
"""
import itertools
import os
import sys
from functools import lru_cache
from math import comb

from itertools import combinations_with_replacement

import healpy as hp
import numpy as np

from .i3pcf import SCALES, footprint_512, integrated3pcf

SOMA_REPO = os.environ.get('SPHERICAL_ST_REPO')   # clone of github.com/meganzyf/spherical_st_des (or install somapy)
FAMILIES = ('P00', 'S1', 'D01', 'D11', 'C01', 'C11')
COMPLEX_FAMILIES = ('P00', 'D01', 'C01', 'C11')


def _import_somapy():
    if SOMA_REPO and SOMA_REPO not in sys.path:
        sys.path.insert(0, SOMA_REPO)
    try:
        from somapy import harmonic
    except ImportError as e:
        raise ImportError('somapy not found: set SPHERICAL_ST_REPO to a clone of '
                          'https://github.com/meganzyf/spherical_st_des (commit 4774821)') from e
    return harmonic


def somapy_version():
    """git revision of the somapy checkout in use (recorded in the measurement metadata)."""
    import subprocess
    repo = SOMA_REPO or os.path.dirname(os.path.dirname(_import_somapy().__file__))
    try:
        return subprocess.run(['git', '-C', repo, 'rev-parse', 'HEAD'], capture_output=True,
                              text=True).stdout.strip() or 'unknown'
    except OSError:
        return 'unknown'


def odd_profile(L, N=4):
    """s2wav azimuthal profile s[l, n] for even N (odd orders), the formula of somapy._directional_filters."""
    s = np.zeros((L, N))
    for ell in range(1, L):
        gam = min(N - 1, ell) if (N + ell) % 2 else min(N - 1, ell - 1)
        for n in range(N):
            if (N + n) % 2 and n <= gam:
                s[ell, n] = np.sqrt(comb(gam, (gam - n) // 2) / 2**gam)
    return s


def keep_cuda_mempool(device=0):
    """Stop the CUDA default memory pool from returning freed memory to the driver (ducc's CUDA transforms
    allocate scratch with cudaMallocAsync on every call).  Call once after JAX has initialised the device."""
    try:
        import cupy
        rt = cupy.cuda.runtime
        rt.memPoolSetAttribute(rt.deviceGetDefaultMemPool(device), rt.cudaMemPoolAttrReleaseThreshold, 2**63 - 1)
        return True
    except Exception as err:  # pragma: no cover
        print('keep_cuda_mempool failed:', err)
        return False


class DirectionalCrossST:
    """Cross-tomographic directional scattering statistics of nf fields sharing one mask.

    Parameters
    ----------
    mask : bool HEALPix map (RING) or anything ``somapy.harmonic.ScatterTransform`` accepts.
    lmax : analysis lmax (band limit L = lmax + 1); production 2047.
    J_min : first scale; lmax 2047 and J_min 6 give the six scales j = 6..11.
    wavelet : 'real' (s2wav N = 3) or 'complex' (N = 3 + i N = 4, nearly analytic).
    cut : restrict per-scale geometries to the mask rows (needed on 40 GB GPUs).
    refine : the modulus fed to the second layer is evaluated on a refine x finer grid (1 = native).
    pad : with cut, widen the row range of every scale by pad degrees on each side (clipped at the poles); the
          averaging weights stay the mask's own.  0 = rows covering the mask only.
    backend : 'jax' or 'numpy'.
    """

    def __init__(self, mask, lmax=2047, J_min=6, wavelet='real', cut=True, refine=1, lmax_trunc=True,
                 backend='jax', nthreads=0, jit=True, pad=0.0):
        H = _import_somapy()
        if wavelet not in ('real', 'complex'):
            raise ValueError("wavelet must be 'real' or 'complex'")
        pad = float(pad)
        if pad < 0 or (pad > 0 and not cut):
            raise ValueError('pad needs cut=True and pad >= 0')
        geo_mask = mask
        if pad > 0:     # the row range comes from this widened mask; the weights are rebuilt from the true mask
            from pixell import enmap
            shape0, wcs0 = enmap.fullsky_geometry(shape=(lmax + 1, 2 * (lmax + 1)), variant='fejer1')
            cmask = H._as_mask(mask, shape0, wcs0)
            rows = np.where(np.asarray(cmask).any(axis=1))[0]
            npad = int(np.ceil(pad / abs(cmask.wcs.wcs.cdelt[1])))
            geo_mask = cmask.copy()
            geo_mask[max(rows[0] - npad, 0):rows[-1] + npad + 1, 0] = True
        st = H.ScatterTransform(lmax, N=3, J_min=J_min, mask=geo_mask, cut=cut, lmax_trunc=lmax_trunc,
                                nthreads=nthreads, backend=backend, jit=False)
        if pad > 0:
            for Lj, (s, ww) in st.geoms.items():
                m = H._resample_mask(cmask, s, ww)
                wt = H.curvedsky.quad_weights(s, ww)[:, None] * np.ones(s) * m
                st.mask[Lj], st.norm[Lj] = m, float(wt.sum())
                st.w[Lj] = st.xp.asarray(wt) if backend == 'jax' else wt
        self.H, self.st, self.xp, self.backend = H, st, st.xp, backend
        self.complex, self.refine, self.nthreads = wavelet == 'complex', int(refine), nthreads
        self.scales = sorted(st.Lj)
        self.nj, self.ndir = len(self.scales), st.ndir
        self.grids = sorted(set(st.Lj.values()))
        xp = self.xp
        asx = (lambda v: xp.asarray(v)) if backend == 'jax' else (lambda v: v)
        # zero-padding indices from the layout of every scale to every larger grid
        for j in self.scales:
            for Lt in self.grids:
                key = (st.Lj[j] - 1, Lt)
                if Lt > st.Lj[j] and key not in st.tidx:
                    idx, valid = H._transfer_index(st.Lj[j] - 1, Lt - 1)
                    st.tidx[key] = (asx(idx), asx(valid))
        # odd (imaginary-part) filters and steering, convention fixed by the plane-wave envelope test
        L = st.L
        if self.complex:
            k = H._k_lam(L)
            kappa = np.sqrt(np.clip(k[1:] - k[:-1], 0, None)) * np.sqrt((2 * np.arange(L) + 1) / 8.0) / np.pi
            so = odd_profile(L)
            cl = np.sqrt(4 * np.pi / (2 * np.arange(L) + 1))
            ell = {Lj: H._alm_ell(Lj - 1) for Lj in self.grids}
            self.odd_orders = (1, 3)
            self.flo = {(j, n): asx(((cl * kappa[j] * so[:, n])[: st.Lj[j]] * (-1.0) ** n)[ell[st.Lj[j]]])
                        for j in self.scales for n in self.odd_orders}
            gam = 2 * np.pi * np.arange(self.ndir) / self.ndir
            Go = []
            for n in self.odd_orders:
                Go += [2 * np.sin(n * gam), 2 * np.cos(n * gam)]
            self.Go = asx(np.array(Go).T * np.array([1.0, -1.0, 1.0, -1.0]))  # (ndir, 4) on (Q1, U1, Q3, U3)
        # even steering on ducc's (m0, Q2, U2) components (f_n = Q - iU)
        sgn = np.concatenate([[1.0] if n == 0 else [1.0, -1.0] for n in st.orders])
        self.Ge = asx(np.asarray(st.G) * sgn[None, :])
        # refined modulus grids (Megan's construction; native geometries untouched)
        if self.refine > 1:
            self._prepare_fine_grids()
        self.config = dict(lmax=int(lmax), J_min=int(J_min), N=3, wavelet=wavelet, cut=bool(cut), pad=pad,
                           refine=self.refine, lmax_trunc=bool(lmax_trunc), backend=backend,
                           scales=self.scales, grids=self.grids, ndir=self.ndir,
                           mask_pixels=int(np.count_nonzero(mask)) if np.ndim(mask) == 1 else None)
        if backend == 'jax' and jit:
            self._jits = {}
            self._fn = self._raw_staged
        else:
            self._fn = self._raw

    # ---- geometry and transforms ----------------------------------------------------------------------

    def _prepare_fine_grids(self):
        from pixell import curvedsky, enmap
        st, f = self.st, self.refine
        self.fine = {}
        for j2 in self.scales[1:]:
            band = st.Lj[j2]
            if band in self.fine:
                continue
            shape, wcs = st.geoms[band]
            fs, fw = enmap.fullsky_geometry(shape=(band, 2 * band), variant='fejer1')
            row = int(np.rint(enmap.sky2pix(fs, fw, enmap.pix2sky(shape, wcs, [0, 0]))[0]))
            fine_s, fine_w = enmap.fullsky_geometry(shape=(f * band, 2 * f * band), variant='fejer1')
            if row != 0 or shape[-2] != band:
                fine_s, fine_w = enmap.subgeo(fine_s, fine_w, pixbox=np.array(
                    [[f * row, 0], [f * (row + shape[-2]), 2 * f * band]]))
            rg = curvedsky.RingGeometry(fine_s, fine_w) if self.backend == 'jax' else None
            self.fine[band] = (tuple(fine_s), fine_w, rg)

    def _synth_spin(self, x, n, Lt, ainfo, geom):
        """Real map components of alm x (layout ainfo) on geometry geom = (shape, wcs, ringgeom): spin 0 ->
        [m]; spin n > 0 -> [Q, -U] of the (E = x, B = 0) pair, i.e. (Re f_n, Im f_n) with f_n = Q - iU."""
        from pixell import curvedsky, enmap
        xp = self.xp
        src = x[None] if n == 0 else xp.stack([x, xp.zeros_like(x)])
        if self.backend == 'jax':
            m = curvedsky.alm2map(src, geom[2], spin=[n], ainfo=ainfo, nthread=self.nthreads).arr
        else:
            m = enmap.zeros((src.shape[0],) + tuple(geom[0]), geom[1])
            curvedsky.alm2map(src, m, spin=[n], ainfo=ainfo, nthread=self.nthreads)
            m = np.asarray(m)
        return [m[0]] if n == 0 else [m[0], -m[1]]

    def _tr(self, a, lmax_in, L):
        """alm (..., nalm) in the layout of lmax_in, truncated or zero padded to the layout of band limit L."""
        if lmax_in == L - 1:
            return a
        idx, valid = self.st.tidx[lmax_in, L]
        return self.xp.where(valid, a[..., idx], 0)

    def wavelet(self, a, lmax_in, j, Lt=None, fine=False):
        """Directional wavelet maps (..., ndir, ny, nx) of alm a (..., nalm) (layout lmax_in) at scale j, on the
        native geometry of band limit Lt >= L_j (default L_j) or, with fine=True, on the refined modulus grid of
        L_j.  Real or complex according to the option.  All leading entries and all azimuthal orders go through
        ONE synthesis call (spins [0, 2] or [0, 2, 1, 3])."""
        st, xp = self.st, self.xp
        Lj = st.Lj[j]
        Lt = Lj if Lt is None else Lt
        if fine:
            geom = self.fine[Lj]
        else:
            geom = (st.geoms[Lt][0], st.geoms[Lt][1], st.rgeom[Lt] if self.backend == 'jax' else None)
        return self._steer(self._comps(a, lmax_in, j, Lt, geom))

    def _comps(self, a, lmax_in, j, Lt, geom):
        """ducc components (..., ncomp, ny, nx) of the wavelet of scale j: (m0, Q2, U2) [+ (Q1, U1, Q3, U3)]."""
        st, xp = self.st, self.xp
        Lj = st.Lj[j]
        a = self._tr(a, lmax_in, Lj)
        src, spins = [], []
        for n in st.orders:
            x = a * st.fl[j, n]
            src += [x] if n == 0 else [-x, xp.zeros_like(x)]
            spins.append(n)
        if self.complex:
            for n in self.odd_orders:
                x = a * self.flo[j, n]
                src += [-x, xp.zeros_like(x)]
                spins.append(n)
        src = self._tr(xp.stack(src, axis=-2), Lj - 1, Lt)
        return self._synth(src, spins, Lt, geom)

    def _steer(self, m, g=None):
        """Wavelet maps from components m (..., ncomp, ny, nx): all directions (..., ndir, ny, nx) or one (g).
        Explicit weighted sums of the component maps (elementwise, fused by XLA; no transposed copies)."""
        xp = self.xp
        ne = self.Ge.shape[1]
        Ge, Go = np.asarray(self.Ge), (np.asarray(self.Go) if self.complex else None)

        def one(k):
            w = sum(float(Ge[k, c]) * m[..., c, :, :] for c in range(ne))
            if self.complex:
                w = w + 1j * sum(float(Go[k, c]) * m[..., ne + c, :, :] for c in range(Go.shape[1]))
            return w
        if g is not None:
            return one(g)
        return xp.stack([one(k) for k in range(self.ndir)], axis=-3)

    def _synth(self, src, spins, Lt, geom):
        """Maps (..., ncomp, ny, nx) of src (..., ncomp, nalm) (layout of band limit Lt) with ducc's component
        convention: spin 0 -> one map, spin n > 0 -> (Q, U) of the pair (E, B)."""
        from pixell import curvedsky, enmap
        ainfo = self.st.ainfos[Lt]
        if self.backend == 'jax':
            return curvedsky.alm2map(src, geom[2], spin=spins, ainfo=ainfo, nthread=self.nthreads).arr
        m = enmap.zeros(src.shape[:-1] + tuple(geom[0]), geom[1])
        curvedsky.alm2map(src, m, spin=spins, ainfo=ainfo, nthread=self.nthreads)
        return np.asarray(m)

    def modulus_alms(self, a, W, j2):
        """Harmonic coefficients (..., ndir, nalm), layout binfos[j2], of |W_{j2,g}| for alm a (..., nalm) and its
        native-grid wavelet maps W (..., ndir, ny, nx); evaluated on the refined grid if refine > 1 (one field at
        a time there, to bound the memory of the fine maps)."""
        from pixell import curvedsky, enmap
        st, xp = self.st, self.xp
        if self.refine == 1:
            return self._analysis(xp.abs(W), st.geoms[st.Lj[j2]][1], j2)
        Lj = st.Lj[j2]
        geom = self.fine[Lj]

        def one(x):              # components once, then one direction at a time (fine maps are 16x larger)
            m = self._comps(x, st.L - 1, j2, Lj, geom)
            return xp.stack([self._analysis(xp.abs(self._steer(m, g)), geom[1], j2) for g in range(self.ndir)])
        if a.ndim == 1:
            return one(a)
        return xp.stack([one(a[i]) for i in range(a.shape[0])])

    def _analysis(self, m, wcs, j2):
        from pixell import curvedsky, enmap
        m = enmap.devmap(m, wcs) if self.backend == 'jax' else enmap.ndmap(np.ascontiguousarray(m), wcs)
        return curvedsky.map2alm(m, ainfo=self.st.binfos[j2], spin=[0], method='cyl', nthread=self.nthreads)

    # ---- contractions ---------------------------------------------------------------------------------

    def _wsum(self, X, Y, Lt, conj=False):
        """sum_p w_p X[i,p] Y[k,p] (conj Y if conj) / norm for stacks (..., ny, nx); returns (nX, nY)."""
        st, xp = self.st, self.xp
        w = st.w[Lt]
        Xf = (X * w).reshape(-1, w.size)
        Yf = Y.reshape(-1, w.size)
        if xp.iscomplexobj(Xf) and not xp.iscomplexobj(Yf):      # two real products: no complex copy of Y
            return (xp.real(Xf) @ Yf.T + 1j * (xp.imag(Xf) @ Yf.T)) / st.norm[Lt]
        return (Xf @ (xp.conj(Yf) if conj else Yf).T) / st.norm[Lt]

    def _wmean(self, X, Lt):
        st = self.st
        w = st.w[Lt]
        return (X.reshape(-1, w.size) @ w.ravel()) / st.norm[Lt]

    def _raw_unbatched(self, alms):
        """Reference implementation of _raw (one synthesis per field and per input map); for regression tests."""
        st, xp = self.st, self.xp
        nf, nj, nd = alms.shape[0], self.nj, self.ndir
        S, jx = self.scales, {j: i for i, j in enumerate(self.scales)}
        cdt = xp.complex128 if self.complex else xp.float64
        W = [{j: self.wavelet(alms[a], st.L - 1, j) for j in S} for a in range(nf)]

        P00 = xp.zeros((nf, nf, nj, nd), cdt)
        S1 = xp.zeros((nf, nj, nd))
        for j in S:
            Lt = st.Lj[j]
            Wj = xp.stack([W[a][j] for a in range(nf)]).reshape(nf, nd, -1)     # (nf, nd, P)
            w = st.w[Lt].ravel()
            p = xp.einsum('agp,bgp->abg', Wj * w, xp.conj(Wj) if self.complex else Wj) / st.norm[Lt]
            P00 = _set(xp, P00, (slice(None), slice(None), jx[j]), p)
            S1 = _set(xp, S1, (slice(None), jx[j]), self._wmean(xp.abs(Wj), Lt).reshape(nf, nd))

        D01 = xp.zeros((nf, nj, nd, nf, nj, nd), cdt)
        D11 = xp.zeros((nf, nj, nd, nf, nj, nd))
        for Lt in self.grids:
            nat = [j for j in S if st.Lj[j] == Lt]
            low = [j for j in S if st.Lj[j] <= Lt]
            Un = xp.abs(xp.stack([xp.stack([W[b][j] for j in nat]) for b in range(nf)]))   # (nf, nnat, nd, ...)
            mU = self._wmean(Un, Lt).reshape(nf, len(nat), nd)
            iN, iL = np.array([jx[j] for j in nat]), np.array([jx[j] for j in low])
            for a in range(nf):
                X = xp.stack([W[a][j] if st.Lj[j] == Lt else self.wavelet(alms[a], st.L - 1, j, Lt) for j in low])
                AX = xp.abs(X)
                mX = self._wmean(X, Lt).reshape(len(low), nd)
                mA = self._wmean(AX, Lt).reshape(len(low), nd)
                c01 = self._wsum(X, Un, Lt).reshape(len(low), nd, nf, len(nat), nd) \
                    - mX[:, :, None, None, None] * mU[None, None]
                c11 = self._wsum(AX, Un, Lt).reshape(len(low), nd, nf, len(nat), nd) \
                    - mA[:, :, None, None, None] * mU[None, None]
                ix = np.ix_(iL, np.arange(nd), np.arange(nf), iN, np.arange(nd))
                D01 = _set(xp, D01, (a,) + ix, c01)
                D11 = _set(xp, D11, (a,) + ix, c11)
                ixT = np.ix_(np.arange(nf), iN, np.arange(nd), iL, np.arange(nd))
                D11 = _set(xp, D11, ixT[:3] + (a,) + ixT[3:], xp.transpose(c11, (2, 3, 4, 0, 1)))

        # D01 is defined for j <= j' only (same-grid j > j' entries are by-products): zero them
        keep = np.arange(nj)[:, None] <= np.arange(nj)[None, :]
        D01 = D01 * xp.asarray(keep[None, :, None, None, :, None])

        Malm = [{j2: self.modulus_alms(alms[a], W[a][j2], j2) for j2 in S[1:]} for a in range(nf)]
        C01 = xp.zeros((nf, nf, nj, nj, nd, nd), cdt)
        C11 = xp.zeros((nf, nf, nj, nj, nj, nd, nd, nd), cdt)
        for j1 in S[:-1]:
            Lt = st.Lj[j1]
            fin = [j2 for j2 in S if j2 > j1]
            n2 = len(fin)
            V = xp.stack([xp.stack([xp.stack([self.wavelet(Malm[a][j2][g2], st.binfos[j2].lmax, j1)
                                              for g2 in range(nd)], axis=1) for j2 in fin], axis=1)
                          for a in range(nf)])                              # (nf, g1, j2, g2, ny, nx)
            fac = 4 * np.pi / st.norm[Lt]
            w = st.w[Lt]
            iF = np.array([jx[j] for j in fin])
            for g1 in range(nd):
                A = V[:, g1].reshape(nf * n2 * nd, -1)                      # rows (a, j2, g2)
                Awc = xp.conj(V[:, g1] * w).reshape(nf * n2 * nd, -1) if self.complex \
                    else (V[:, g1] * w).reshape(nf * n2 * nd, -1)
                Wl = xp.stack([W[a][j1][g1] for a in range(nf)]).reshape(nf, -1)
                c01 = (Awc @ Wl.T).reshape(nf, n2, nd, nf) * fac            # [b, j2, g2, a]
                c11 = (A @ Awc.T).reshape(nf, n2, nd, nf, n2, nd) * fac     # [a, j2, g2, b, j2', g2']
                C01 = _set(xp, C01, np.ix_(np.arange(nf), np.arange(nf), [jx[j1]], iF, [g1], np.arange(nd)),
                           xp.transpose(c01, (3, 0, 1, 2))[:, :, None, :, None, :])
                C11 = _set(xp, C11, np.ix_(np.arange(nf), np.arange(nf), [jx[j1]], iF, iF, [g1],
                                           np.arange(nd), np.arange(nd)),
                           xp.transpose(c11, (0, 3, 1, 4, 2, 5))[:, :, None, :, :, None, :, :])
        return dict(P00=P00, S1=S1, D01=D01, D11=D11, C01=C01, C11=C11)

    def _raw(self, alms):
        """Raw statistics (every orientation index) of alms (nf, nalm) in the layout of lmax L-1.

        Batched: one synthesis call per scale for the first layer (all fields, all orders), one per (grid, scale)
        for the D-phase re-synthesis, one analysis per scale for the moduli and one synthesis per j1 for the whole
        second layer (all fields, all j2 > j1, all g2)."""
        st, xp = self.st, self.xp
        nf, nj, nd = alms.shape[0], self.nj, self.ndir
        S, jx = self.scales, {j: i for i, j in enumerate(self.scales)}
        cdt = xp.complex128 if self.complex else xp.float64
        W = {j: self.wavelet(alms, st.L - 1, j) for j in S}                    # (nf, nd, ny, nx)
        out = self._stage_p00(W)
        out.update(self._stage_d(alms, W))
        Malm = {j2: self.modulus_alms(alms, W[j2], j2) for j2 in S[1:]}       # (nf, nd, nalm_j2)
        out.update(self._stage_c(W, Malm))
        return out

    def _stage_p00(self, W):
        st, xp = self.st, self.xp
        nf, nj, nd = W[self.scales[0]].shape[0], self.nj, self.ndir
        S, jx = self.scales, {j: i for i, j in enumerate(self.scales)}
        cdt = xp.complex128 if self.complex else xp.float64
        P00 = xp.zeros((nf, nf, nj, nd), cdt)
        S1 = xp.zeros((nf, nj, nd))
        for j in S:
            Lt = st.Lj[j]
            Wj = W[j].reshape(nf, nd, -1)
            w = st.w[Lt].ravel()
            p = xp.einsum('agp,bgp->abg', Wj * w, xp.conj(Wj) if self.complex else Wj) / st.norm[Lt]
            P00 = _set(xp, P00, (slice(None), slice(None), jx[j]), p)
            S1 = _set(xp, S1, (slice(None), jx[j]), self._wmean(xp.abs(Wj), Lt).reshape(nf, nd))
        return dict(P00=P00, S1=S1)

    def _stage_d(self, alms, W):
        st, xp = self.st, self.xp
        nf, nj, nd = alms.shape[0], self.nj, self.ndir
        S, jx = self.scales, {j: i for i, j in enumerate(self.scales)}
        cdt = xp.complex128 if self.complex else xp.float64
        D01 = xp.zeros((nf, nj, nd, nf, nj, nd), cdt)
        D11 = xp.zeros((nf, nj, nd, nf, nj, nd))
        for Lt in self.grids:
            nat = [j for j in S if st.Lj[j] == Lt]
            low = [j for j in S if st.Lj[j] <= Lt]
            Un = xp.abs(xp.stack([W[j] for j in nat], axis=1))                  # (nf, nnat, nd, ...)
            mU = self._wmean(Un, Lt).reshape(nf, len(nat), nd)
            iN, iL = np.array([jx[j] for j in nat]), np.array([jx[j] for j in low])
            ar, dr = np.arange(nf), np.arange(nd)
            for a in range(nf):                 # one field at a time: bounds the (nlow, nd, ny, nx) stacks
                X = xp.stack([W[j][a] if st.Lj[j] == Lt else self.wavelet(alms[a], st.L - 1, j, Lt) for j in low])
                AX = xp.abs(X)
                mX = self._wmean(X, Lt).reshape(len(low), nd)
                mA = self._wmean(AX, Lt).reshape(len(low), nd)
                shp = (len(low), nd, nf, len(nat), nd)
                c01 = self._wsum(X, Un, Lt).reshape(shp) - mX[:, :, None, None, None] * mU[None, None]
                c11 = self._wsum(AX, Un, Lt).reshape(shp) - mA[:, :, None, None, None] * mU[None, None]
                ix = np.ix_(iL, dr, ar, iN, dr)
                D01 = _set(xp, D01, (a,) + ix, c01)
                D11 = _set(xp, D11, (a,) + ix, c11)
                ixT = np.ix_(ar, iN, dr, iL, dr)
                D11 = _set(xp, D11, ixT[:3] + (a,) + ixT[3:], xp.transpose(c11, (2, 3, 4, 0, 1)))

        keep = np.arange(nj)[:, None] <= np.arange(nj)[None, :]
        D01 = D01 * xp.asarray(keep[None, :, None, None, :, None])
        return dict(D01=D01, D11=D11)

    def _stage_c(self, W, Malm):
        st, xp = self.st, self.xp
        nf, nj, nd = W[self.scales[0]].shape[0], self.nj, self.ndir
        S, jx = self.scales, {j: i for i, j in enumerate(self.scales)}
        cdt = xp.complex128 if self.complex else xp.float64
        C01 = xp.zeros((nf, nf, nj, nj, nd, nd), cdt)
        C11 = xp.zeros((nf, nf, nj, nj, nj, nd, nd, nd), cdt)
        for j1 in S[:-1]:
            Lt = st.Lj[j1]
            fin = [j2 for j2 in S if j2 > j1]
            n2 = len(fin)
            src = xp.stack([self._tr(Malm[j2], st.binfos[j2].lmax, Lt) for j2 in fin], axis=1)
            V = self.wavelet(src, Lt - 1, j1)                                   # (nf, j2, g2, g1, ny, nx)
            fac = 4 * np.pi / st.norm[Lt]
            w = st.w[Lt]
            iF = np.array([jx[j] for j in fin])
            for g1 in range(nd):
                Vg = V[:, :, :, g1]
                A = Vg.reshape(nf * n2 * nd, -1)                                # rows (a, j2, g2)
                Awc = (xp.conj(Vg * w) if self.complex else Vg * w).reshape(nf * n2 * nd, -1)
                Wl = W[j1][:, g1].reshape(nf, -1)
                c01 = (Awc @ Wl.T).reshape(nf, n2, nd, nf) * fac               # [b, j2, g2, a]
                c11 = (A @ Awc.T).reshape(nf, n2, nd, nf, n2, nd) * fac         # [a, j2, g2, b, j2', g2']
                C01 = _set(xp, C01, np.ix_(np.arange(nf), np.arange(nf), [jx[j1]], iF, [g1], np.arange(nd)),
                           xp.transpose(c01, (3, 0, 1, 2))[:, :, None, :, None, :])
                C11 = _set(xp, C11, np.ix_(np.arange(nf), np.arange(nf), [jx[j1]], iF, iF, [g1],
                                           np.arange(nd), np.arange(nd)),
                           xp.transpose(c11, (0, 3, 1, 4, 2, 5))[:, :, None, :, :, None, :, :])
        return dict(C01=C01, C11=C11)

    # ---- staged JAX evaluation: small jitted blocks, dispatched from Python ------------------------------
    # One jit of the whole _raw makes XLA keep a single temporary arena for all of it (> 14 GiB for complex
    # wavelets); blocks free their temporaries between calls and only small coefficient arrays are assembled.

    def _jit(self, name, fn, static=()):
        if name not in self._jits:
            import jax
            self._jits[name] = jax.jit(fn, static_argnums=static)
        return self._jits[name]

    def _blk_layer1(self, alms):
        return {j: self.wavelet(alms, self.st.L - 1, j) for j in self.scales}

    def _blk_d(self, alm_a, Wa, Un, Lt):
        """c01, c11 (nlow, nd, nf, nnat, nd) of field a on grid Lt; Wa: {j: W[j][a]} of the native scales."""
        st, xp, S = self.st, self.xp, self.scales
        nat = [j for j in S if st.Lj[j] == Lt]
        low = [j for j in S if st.Lj[j] <= Lt]
        nd, nf = self.ndir, Un.shape[0]
        X = xp.stack([Wa[j] if st.Lj[j] == Lt else self.wavelet(alm_a, st.L - 1, j, Lt) for j in low])
        AX = xp.abs(X)
        mU = self._wmean(Un, Lt).reshape(nf, len(nat), nd)
        mX = self._wmean(X, Lt).reshape(len(low), nd)
        mA = self._wmean(AX, Lt).reshape(len(low), nd)
        shp = (len(low), nd, nf, len(nat), nd)
        c01 = self._wsum(X, Un, Lt).reshape(shp) - mX[:, :, None, None, None] * mU[None, None]
        c11 = self._wsum(AX, Un, Lt).reshape(shp) - mA[:, :, None, None, None] * mU[None, None]
        return c01, c11

    def _blk_c_comps(self, Mfin, j1):
        """Second-layer components (nf, n2, nd_g2, ncomp, ny, nx) of scale j1 from the modulus alms of j2 > j1."""
        st, xp = self.st, self.xp
        Lt = st.Lj[j1]
        fin = [j2 for j2 in self.scales if j2 > j1]
        src = xp.stack([self._tr(M, st.binfos[j2].lmax, Lt) for M, j2 in zip(Mfin, fin)], axis=1)
        geom = (st.geoms[Lt][0], st.geoms[Lt][1], st.rgeom[Lt])
        return self._comps(src, Lt - 1, j1, Lt, geom)

    def _blk_c_g(self, m, Wj1g, j1, g1):
        """c01 (nf_b, n2, nd_g2, nf_a) and c11 (nf, n2, nd, nf, n2, nd) of scale j1 and direction g1."""
        st, xp = self.st, self.xp
        Lt = st.Lj[j1]
        nf, n2, nd = m.shape[0], m.shape[1], self.ndir
        fac = 4 * np.pi / st.norm[Lt]
        w = st.w[Lt]
        Vg = self._steer(m, g1)                                                 # (nf, n2, nd, ny, nx)
        A = Vg.reshape(nf * n2 * nd, -1)
        Awc = (xp.conj(Vg * w) if self.complex else Vg * w).reshape(nf * n2 * nd, -1)
        c01 = (Awc @ Wj1g.reshape(nf, -1).T).reshape(nf, n2, nd, nf) * fac
        c11 = (A @ Awc.T).reshape(nf, n2, nd, nf, n2, nd) * fac
        return c01, c11

    def _raw_staged(self, alms):
        import jax
        st, xp = self.st, self.xp
        nf, nj, nd = alms.shape[0], self.nj, self.ndir
        S, jx = self.scales, {j: i for i, j in enumerate(self.scales)}
        cdt = np.complex128 if self.complex else np.float64
        W = self._jit('layer1', self._blk_layer1)(alms)
        pS = self._jit('p00', self._stage_p00)(W)
        # D families: one block per (grid, field)
        dblk = []
        for Lt in self.grids:
            nat = [j for j in S if st.Lj[j] == Lt]
            Un = self._jit(f'U{Lt}', lambda Wn: xp.abs(xp.stack(Wn, axis=1)))(tuple(W[j] for j in nat))
            for a in range(nf):
                Wa = {j: W[j][a] for j in nat}
                dblk.append((Lt, a, self._jit(f'd{Lt}', self._blk_d, static=(3,))(alms[a], Wa, Un, Lt)))
            del Un
        if self.refine == 1:
            Malm = {j2: self._jit(f'm{j2}', self.modulus_alms, static=(2,))(alms, W[j2], j2) for j2 in S[1:]}
        else:                                    # fine grids: one field per call (bounded XLA temporaries)
            Malm = {j2: xp.stack([self._jit(f'm{j2}', self.modulus_alms, static=(2,))(alms[i], None, j2)
                                  for i in range(nf)]) for j2 in S[1:]}
        cblk = []
        for j1 in S[:-1]:
            m = self._jit(f'cm{j1}', self._blk_c_comps, static=(1,))(tuple(Malm[j2] for j2 in S if j2 > j1), j1)
            per_g = [self._jit(f'cg{j1}', self._blk_c_g, static=(2, 3))(m, W[j1][:, g1], j1, g1) for g1 in range(nd)]
            del m
            cblk.append((j1, per_g))
        del W, Malm
        # assembly on the host (small arrays)
        out = {k: np.asarray(v) for k, v in pS.items()}
        D01 = np.zeros((nf, nj, nd, nf, nj, nd), cdt)
        D11 = np.zeros((nf, nj, nd, nf, nj, nd))
        ar, dr = np.arange(nf), np.arange(nd)
        for Lt, a, (c01, c11) in dblk:
            nat = [j for j in S if st.Lj[j] == Lt]
            low = [j for j in S if st.Lj[j] <= Lt]
            iN, iL = np.array([jx[j] for j in nat]), np.array([jx[j] for j in low])
            c01, c11 = np.asarray(c01), np.asarray(c11)
            ix = np.ix_(iL, dr, ar, iN, dr)
            D01[(a,) + ix] = c01
            D11[(a,) + ix] = c11
            ixT = np.ix_(ar, iN, dr, iL, dr)
            D11[ixT[:3] + (a,) + ixT[3:]] = np.transpose(c11, (2, 3, 4, 0, 1))
        keep = np.arange(nj)[:, None] <= np.arange(nj)[None, :]
        out['D01'] = D01 * keep[None, :, None, None, :, None]
        out['D11'] = D11
        C01 = np.zeros((nf, nf, nj, nj, nd, nd), cdt)
        C11 = np.zeros((nf, nf, nj, nj, nj, nd, nd, nd), cdt)
        for j1, per_g in cblk:
            iF = np.array([jx[j] for j in S if j > j1])
            for g1, (c01, c11) in enumerate(per_g):
                c01, c11 = np.asarray(c01), np.asarray(c11)
                C01[np.ix_(ar, ar, [jx[j1]], iF, [g1], dr)] = np.transpose(c01, (3, 0, 1, 2))[:, :, None, :, None, :]
                C11[np.ix_(ar, ar, [jx[j1]], iF, iF, [g1], dr, dr)] = \
                    np.transpose(c11, (0, 3, 1, 4, 2, 5))[:, :, None, :, :, None, :, :]
        out['C01'], out['C11'] = C01, C11
        return out

    def raw(self, alms):
        """Raw statistics as numpy arrays.  alms: (nf, nalm) in the layout of lmax L-1 (healpy order)."""
        alms = self.xp.asarray(alms, dtype=self.xp.complex128)
        out = self._fn(alms)
        return {k: np.asarray(v) for k, v in out.items()}

    def __call__(self, alms, keep_raw=False, level='iso_parity'):
        r = self.raw(alms)
        red = reduce(r, level=level)
        if keep_raw:
            red['raw'] = r
        return red


def _set(xp, arr, idx, val):
    if xp is np:
        arr[idx] = val
        return arr
    return arr.at[idx].set(val)


# ---- orientation / exchange reduction ---------------------------------------------------------------

SHAPES = {'P00': lambda f, j, d: (f, f, j, d), 'S1': lambda f, j, d: (f, j, d),
          'D01': lambda f, j, d: (f, j, d, f, j, d), 'D11': lambda f, j, d: (f, j, d, f, j, d),
          'C01': lambda f, j, d: (f, f, j, j, d, d), 'C11': lambda f, j, d: (f, f, j, j, j, d, d, d)}


def _family_tuples(fam, nf, nj, nd):
    """Valid raw index tuples, orientation slots and exchange map of a family."""
    F, J, G = range(nf), range(nj), range(nd)
    if fam == 'P00':
        return itertools.product(F, F, J, G), (3,), lambda t: (t[1], t[0], t[2], t[3])
    if fam == 'S1':
        return itertools.product(F, J, G), (2,), None
    if fam == 'D01':
        return (t for t in itertools.product(F, J, G, F, J, G) if t[1] <= t[4]), (2, 5), None
    if fam == 'D11':
        return itertools.product(F, J, G, F, J, G), (2, 5), lambda t: (t[3], t[4], t[5], t[0], t[1], t[2])
    if fam == 'C01':
        return (t for t in itertools.product(F, F, J, J, G, G) if t[2] < t[3]), (4, 5), None
    if fam == 'C11':
        T = (t for t in itertools.product(F, F, J, J, J, G, G, G) if t[3] > t[2] and t[4] > t[2])
        return T, (5, 6, 7), lambda t: (t[1], t[0], t[2], t[4], t[3], t[5], t[7], t[6])
    raise KeyError(fam)


def _rel_label(t, oslots, nd):
    g0 = t[oslots[0]]
    return tuple((t[s] - g0) % nd for s in oslots[1:])


@lru_cache(maxsize=None)
def reduction_table(fam, nf, nj, nd, level='iso_parity', exchange=True):
    """(rows, cols, weights, n_out, labels) mapping the raw array of a family to its reduced vector.

    level: 'iso_parity' (rotations g -> g+1 and parity g -> -g on all orientation slots at once), 'iso'
    (rotations only) or 'none'.  exchange: merge exchange-related entries (exact duplicates of the real part).
    """
    T, oslots, exch = _family_tuples(fam, nf, nj, nd)
    T = list(T)
    shape = SHAPES[fam](nf, nj, nd)
    rots = range(nd) if level in ('iso', 'iso_parity') else [0]
    pars = (1, -1) if level == 'iso_parity' else (1,)
    exch = exch if exchange else None

    def images(t):
        for r in rots:
            for s in pars:
                u = list(t)
                for k in oslots:
                    u[k] = (s * t[k] + r) % nd
                u = tuple(u)
                yield u
                if exch is not None:
                    yield exch(u)

    key = {t: min(images(t)) for t in T}
    canon = sorted(set(key.values()))
    row = {c: i for i, c in enumerate(canon)}
    rows = np.array([row[key[t]] for t in T])
    cols = np.ravel_multi_index(np.array(T).T, shape)
    cnt = np.bincount(rows, minlength=len(canon))
    nonor = [i for i in range(len(shape)) if i not in oslots]
    labels = [tuple(c[i] for i in nonor) + _rel_label(c, oslots, nd) for c in canon]
    return rows, cols, 1.0 / cnt[rows], len(canon), labels


def label_names(fam):
    return {'P00': ('a', 'b', 'j'), 'S1': ('a', 'j'), 'D01': ('a', 'j', 'b', 'jp', 'dg'),
            'D11': ('a', 'j', 'b', 'jp', 'dg'), 'C01': ('a', 'b', 'j1', 'j2', 'dg2'),
            'C11': ('a', 'b', 'j1', 'j2', 'j2p', 'dg2', 'dg2p')}[fam]


def reduce(raw, level='iso_parity', families=FAMILIES):
    """Reduced real coefficient vectors per family: {fam: vector, fam+'_labels': int16 array}.
    Re of the orientation average = average over all absolute orientations (see module docstring)."""
    nf, nj, nd = raw['S1'].shape
    out = {}
    for fam in families:
        rows, cols, wts, n, labels = reduction_table(fam, nf, nj, nd, level)
        flat = np.real(np.asarray(raw[fam])).reshape(-1)
        out[fam] = np.bincount(rows, weights=flat[cols] * wts, minlength=n)
        out[fam + '_labels'] = np.array(labels, dtype=np.int16)
    return out


def reduce_imag(raw, families=COMPLEX_FAMILIES):
    """Imaginary parts of the rotation-only (g -> g+1) averages, without exchange merging (diagnostic)."""
    nf, nj, nd = raw['S1'].shape
    out = {}
    for fam in families:
        rows, cols, wts, n, labels = reduction_table(fam, nf, nj, nd, 'iso', exchange=False)
        flat = np.imag(np.asarray(raw[fam])).reshape(-1)
        out[fam] = np.bincount(rows, weights=flat[cols] * wts, minlength=n)
        out[fam + '_labels'] = np.array(labels, dtype=np.int16)
    return out


def concatenate(red, families=FAMILIES):
    """One data vector from selected families, plus the slice of each family."""
    parts, sl, i = [], {}, 0
    for fam in families:
        v = red[fam]
        sl[fam] = slice(i, i + v.size)
        parts.append(v)
        i += v.size
    return np.concatenate(parts), sl


# ===================================================================================================================
# Part 2. i3PCF (experimental)
# ===================================================================================================================
NSIDE = 1024


def _xp(device):
    if device == 'cpu':
        return np
    import cupy
    return cupy


class FootprintMaps:
    """Footprint (data-frame NSIDE-1024 RING pixels fp, weights W) with cached frame lookups on the device.

    shear() reproduces i3pcf.footprint_shear (= run_i3pcf.py lines 59-74) and merged() the merge of
    I3PCF.__call__ (= run_i3pcf.py lines 77-82), value for value."""

    def __init__(self, fp, W, device='gpu'):
        self.xp = xp = _xp(device)
        self.fp = np.asarray(fp, np.int64)
        self.nbins = int(W.shape[0])
        self.n = self.fp.size
        self.W = xp.asarray(np.asarray(W, np.float32))
        parent = np.unique(hp.nest2ring(512, hp.ring2nest(NSIDE, self.fp)//4), return_inverse=True)[1]
        self.parent = xp.asarray(parent.astype(np.int64).ravel())
        self.n512 = int(parent.max()) + 1
        self._lut = {}

    def lookup(self, key, src=None):
        """Device array npix -> footprint row (-1 off the footprint) for stored-frame pixel ids.
        key: cache key of the frame (e.g. ('sim', rot) or 'data'); src: data -> stored frame permutation."""
        if key not in self._lut:
            store = self.fp if src is None else np.asarray(src)[self.fp]
            lut = np.full(hp.nside2npix(NSIDE), -1, np.int32)
            lut[store] = np.arange(self.n, dtype=np.int32)
            self._lut[key] = self.xp.asarray(lut)
        return self._lut[key]

    def shear(self, bins, key='data', src=None, mirror=False):
        """g (nbins, 2, n) float32, w (nbins, n) float32 on the device from sparse bins [{idx_, e1, e2}]."""
        xp = self.xp
        lut = self.lookup(key, src)
        g = xp.zeros((len(bins), 2, self.n), np.float32)
        w = xp.zeros((len(bins), self.n), np.float32)
        for b, m in enumerate(bins):
            rows = lut[xp.asarray(m['idx_'])]
            if bool((rows < 0).any()):
                raise ValueError(f'bin {b}: {int((rows < 0).sum())} mock pixels outside the i3PCF footprint')
            e1 = xp.asarray(np.asarray(m['e1'], np.float32))
            e2 = xp.asarray(np.asarray(m['e2'], np.float32))
            if mirror:
                e2 = -e2
            good = xp.isfinite(e1) & xp.isfinite(e2)     # NaN pixels get weight 0
            r = rows[good]
            g[b, 0, r] = e1[good]
            g[b, 1, r] = e2[good]
            w[b, r] = self.W[b, r]
        return g, w

    def merged(self, g, w):
        """Source-weighted merge of the bins at NSIDE 1024 (gm, wm) and its NSIDE-512 parent average (g5, w5),
        float32 / float32 / float32 / float32 as passed to pixpoint by the historical script."""
        xp = self.xp
        wm = w[0].copy()                                 # numpy w.sum(0) adds the rows in order
        for z in range(1, w.shape[0]):
            wm = xp.add(wm, w[z])
        gm = xp.multiply(g[0], w[0][None])              # einsum('zcp,zp->cp') = ((g0 w0 + g1 w1) + g2 w2) + ...
        for z in range(1, w.shape[0]):
            gm = xp.add(gm, xp.multiply(g[z], w[z][None]))
        nz = wm != 0
        gm = xp.where(nz[None], gm/xp.where(nz, wm, 1)[None], gm)
        w5 = xp.zeros(self.n512, np.float64)
        _scatter_add(xp, w5, self.parent, wm.astype(np.float64))
        g5 = xp.zeros((2, self.n512), np.float64)
        for c in range(2):
            _scatter_add(xp, g5[c], self.parent, xp.multiply(wm, gm[c]).astype(np.float64))
        nz5 = w5 != 0
        g5 = xp.where(nz5[None], g5/xp.where(nz5, w5, 1)[None], g5)
        return gm, wm, g5.astype(np.float32), w5.astype(np.float32)


def _scatter_add(xp, out, idx, val):
    """out[idx] += val (unbuffered).  Each NSIDE-512 parent sums <= 4 float32 values in float64, which is exact,
    so the (non-deterministic) atomic order on the GPU gives the same result as np.bincount."""
    if xp is np:
        np.add.at(out, idx, val)
    else:
        import cupyx
        cupyx.scatter_add(out, idx, val)


def zeta(xp, M, xi):
    """i3PCF = <M_ap xi> - <M_ap><xi> over the patches; M (n, patches), xi (n, patches, bins), float64."""
    M, xi = xp.asarray(M, np.float64), xp.asarray(xi, np.float64)
    return xp.einsum('tp,tpb->tb', M, xi)/M.shape[1] - M.mean(1)[:, None]*xi.mean(1)


def scale_features(xp, theta_Q, tomo, merged, triplets):
    """Features of one scale from pixpoint IntegratedResults (tomographic and merged), historical layout."""
    if theta_Q != 110:
        pairs = [tuple(int(i) for i in c) for c in tomo.gg_combinations]
        M = xp.asarray(tomo.M_a)[[a for a, _, _ in triplets]]
        xi = xp.asarray(tomo.xi_m)[[pairs.index((b, c)) for _, b, c in triplets]]
        x = [zeta(xp, M, xi), zeta(xp, merged.M_a, merged.xi_p)]
    else:
        x = [zeta(xp, merged.M_a, merged.xi_p), zeta(xp, merged.M_a, merged.xi_m)]
    return xp.concatenate([z.ravel() for z in x])


def n_features(nbins, scales=SCALES):
    """Features per scale (historical layout): 70/50/30': ntriplets*nb + nb, 110': 2*nb."""
    nt = len(list(combinations_with_replacement(range(nbins), 3)))
    out = {}
    for t, (nside, tmin, _) in scales.items():
        nb = int(np.ceil(np.log2(1.6*t/tmin) - 1e-9))
        out[t] = 2*nb if t == 110 else nt*nb + nb
    return out


class I3PCFGPU:
    """Persistent historical i3PCF on one footprint: geometry and frame lookups built once, maps on the device.

    scales: subset of SCALES measured by this object (e.g. one per GPU); features are returned in the historical
    order of the selected scales.  pairs: pair-file pattern with {theta_Q} (fixes centres, binning and footprint
    of the production run); without it pixpoint preprocess() builds the pairs from the footprint (the historical
    definition only with the pixpoint version that wrote the files, 8.1.0; see the report)."""

    def __init__(self, fp, W, pairs=None, scales=None, device='gpu', pixpoint_device=None, check_footprint=True):
        import os
        self.maps = FootprintMaps(fp, W, device=device)
        self.xp = self.maps.xp
        self.nbins = self.maps.nbins
        self.triplets = list(combinations_with_replacement(range(self.nbins), 3))
        sel = list(SCALES) if scales is None else [t for t in SCALES if t in scales]
        self.scales = {t: SCALES[t] for t in sel}
        fp512 = footprint_512(self.maps.fp)[0]
        self.corrs = {}
        for theta_Q, (nside, theta_min, nside_centers) in self.scales.items():
            corr = integrated3pcf(self.maps.fp, theta_Q, device=pixpoint_device or ('gpu' if device == 'gpu' else 'cpu'),
                                  fp512=fp512)
            path = pairs.format(theta_Q=theta_Q) if pairs else None
            if path:                                      # a named pair file must exist (no silent 1-2 h rebuild)
                if not os.access(path, os.R_OK):
                    raise FileNotFoundError(f'i3PCF pair file {path} not readable')
                corr.load_pairs(path, release_host_pairs=True)
            else:
                corr.preprocess(release_host_pairs=True)
            if check_footprint:                           # rows of the maps = pixpoint row space
                ref = self.maps.fp if nside == NSIDE else fp512
                if not np.array_equal(np.asarray(corr.row_pix), ref):
                    raise ValueError(f'theta_Q={theta_Q}: pair-file footprint differs from the catalogue footprint')
            self.corrs[theta_Q] = corr

    def measure(self, g, w):
        """Feature vector (device array) of one prepared map set g (nbins, 2, n), w (nbins, n) on the device."""
        xp = self.xp
        gm, wm, g5, w5 = self.maps.merged(g, w)
        out = []
        for theta_Q, corr in self.corrs.items():
            if theta_Q != 110:
                tomo = corr.gg(g, w, flip_g1=True, return_device=True)
                merged = corr.gg(gm[None], wm[None], flip_g1=True, return_device=True)
            else:
                tomo, merged = None, corr.gg(g5[None], w5[None], flip_g1=True, return_device=True)
            out.append(scale_features(xp, theta_Q, tomo, merged, self.triplets))
        return xp.concatenate(out)

    def __call__(self, bins, key='data', src=None, mirror=False):
        """Features (host float64) of one realisation from its sparse bins [{idx_, e1, e2}]."""
        g, w = self.maps.shear(bins, key=key, src=src, mirror=mirror)
        v = self.measure(g, w)
        return v.get() if hasattr(v, 'get') else np.asarray(v)
