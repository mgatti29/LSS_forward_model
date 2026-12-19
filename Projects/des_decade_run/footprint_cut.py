"""Permanent footprint cut of the DECADE samples (option C0.3; production default since 2026-12-18, user decision).

DECADE NGC/SGC pixels with DR3 griz fgmask fracdet f_D < 0.3 hold far more shear galaxies than f_D predicts (survey-edge
coverage error).  They are removed permanently from the data AND the mocks: every galaxy whose DATA-FRAME NSIDE-1024
RING pixel is removed is dropped from the catalogue before any map is made, so

  * data (measure/make_data_maps.py, default; --no-decade-fd-mask: historical uncut footprint): the data maps lack
    exactly the removed pixels;
  * mocks (make_mocks.py, default with the production SC prescription): the mock footprint is the rotation of the cut
    data footprint (identical to the data at rotation 0), fracdet / expected counts / IA source counts follow the cut
    catalogue, and the per-realisation noise normalisations ('analytic', 'lpor': c = sum over the observed pixels) run
    over the kept pixels only;
  * measurement (measure_mocks.py / measure_data.py / measure_gpu.py): unchanged; the mask is carried by the stored
    pixels (idx_), the mean-shear weights (sum w per pixel) on the kept pixels are unchanged by a whole-pixel cut, and
    the i3PCF gives the removed pixels of its fixed pair geometry weight 0 (i3pcf.footprint_shear).

Masks: decade_fd03_mask_<S>.npz (Projects/sc_noise_unified/production/make_decade_fd_mask.py, home clone): nside,
threshold, removed_pix, keep (bool full-sky map), meta; file names and sha256 in config/decade_fd_mask.json, directory
products_dir (env DES_DECADE_SC_PRODUCTS, default the NERSC v2/production directory).  The data-frame pixel is the one
make_WL_sample attaches to a galaxy (rotate_and_rebin of the NSIDE-2048 pixel, rot 0), identical for every DECADE
galaxy to the direct NSIDE-1024 pixel of make_data_maps.py (checked on both catalogues, 2026-12-18).
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

CONFIG_FILE = Path(__file__).resolve().parent/'config'/'decade_fd_mask.json'
_cache = {}
_sha_ok = {}


def products_dir(spec):
    """Directory of the SC / footprint products: env spec['env'] if set, else spec['default']."""
    return Path(os.environ.get(spec['env']) or spec['default'])


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def resolve_product(spec_dir, name, expected_sha256):
    """Absolute path of a frozen product file, checked against its sha256 (once per path and process)."""
    path = products_dir(spec_dir)/name
    if not path.exists():
        raise FileNotFoundError(f'{path} missing (frozen product; set {spec_dir["env"]} to its directory)')
    key = str(path)
    if key not in _sha_ok:
        h = sha256(path)
        if h != expected_sha256:
            raise ValueError(f'{path}: sha256 {h} differs from the frozen {expected_sha256}')
        _sha_ok[key] = h
    return key


def mask_paths(config=CONFIG_FILE):
    """{sample: mask path} of the configured footprint cut (sha256 checked)."""
    c = json.loads(Path(config).read_text())
    return {s: resolve_product(c['products_dir'], f, c['sha256'][s]) for s, f in c['masks'].items()}


def load_mask(path):
    """(keep, info): bool full-sky keep map (NSIDE 1024 RING, data frame) and provenance of the mask file."""
    path = str(path)
    if path not in _cache:
        z = np.load(path, allow_pickle=False)
        keep = np.asarray(z['keep'], bool)
        nside = int(z['nside'])
        if bool(z['nest']) or keep.size != 12*nside**2:
            raise ValueError(f'{path}: expected a RING full-sky keep map')
        removed = np.asarray(z['removed_pix'], np.int64)
        if np.any(keep[removed]) or int(np.sum(~keep)) != removed.size:
            raise ValueError(f'{path}: keep and removed_pix disagree')
        h = sha256(path)
        _cache[path] = (keep, dict(path=path, sha256=h, nside=nside, threshold=float(z['threshold']),
                                   n_removed_pix=int(removed.size), meta=json.loads(str(z['meta']))))
    return _cache[path]


def data_frame_pixels(ra, dec, nside):
    """Data-frame RING pixel of each galaxy, as make_WL_sample (NSIDE 2 nside rebinned to nside, rot 0)."""
    from LSS_forward_model.maps import convert_to_pix_coord, rotate_and_rebin
    return rotate_and_rebin(convert_to_pix_coord(np.asarray(ra, float), np.asarray(dec, float), nside=2*nside),
                            nside, 0, delta_=0)


def cut_catalogue(cats, path):
    """Per-bin catalogue dict without the galaxies in removed pixels (every per-galaxy array is cut), + stats."""
    keep, info = load_mask(path)
    out, stats = {}, dict(info, bins={})
    for t, c in cats.items():
        n = len(c['ra'])
        k = keep[data_frame_pixels(c['ra'], c['dec'], info['nside'])]
        out[t] = {key: (np.asarray(v)[k] if np.ndim(v) == 1 and len(v) == n else v) for key, v in c.items()}
        stats['bins'][t] = dict(n_before=int(n), n_removed=int(n - k.sum()))
    return out, stats
