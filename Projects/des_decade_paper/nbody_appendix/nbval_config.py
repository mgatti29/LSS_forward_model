"""Site configuration (locations only) for the N-body accuracy appendix scripts.

Resolution order: explicit path (--config), $NBVAL_CONFIG, config/<$NBVAL_SITE>.json, config/nersc.json.
Every key may be overridden by an environment variable NBVAL_<KEY upper-case> (e.g. NBVAL_WORKDIR=/scratch/...).
Paths may contain ${VAR} / ~, expanded at load time.  Numerical settings are NOT configurable here: they live in
nbval_conventions.py so that every site measures with identical conventions.

Keys
  lfm_path      checkout of LSS_forward_model whose `LSS_forward_model` package is used (default: this checkout).
                Must be the production release (eb03190; hypatia-nu-production only adds a C99 build fix);
                its git commit and the git tree hash of the package are recorded in every output.
  workdir       measurement outputs (workdir/out/*.npz), logs, comparison results (workdir/results<tag>/)
  figdir        figures
  nz_file       npz with the fiducial n(z) of every sample (nbval_nz.py export); nz_sha256 its expected checksum
  python        interpreter with healpy, camb, glass, euclidemu2 (used by run_tasks.sh / make_tasks.py)
  goku_python   interpreter of an isolated GokuNEmu 0.3.0 environment (subprocess; may differ in numpy version)
  params_csv    Gower Street run parameters (gowerstreet_params.csv) for nbval_select.py
  sim_template  python format string of a Gower Street run directory, fields {suite} {run} (nbval_select.py)
  hw_dir        Projects/hydro_wl_mocks (FLAMINGO adapter), NERSC only; null elsewhere
  fs2_dir, fs2_class   Euclid Flagship 2 shells and the CLASS file used for its linear neutrino response; NERSC only
"""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEYS = ('lfm_path', 'workdir', 'figdir', 'nz_file', 'nz_sha256', 'python', 'goku_python', 'params_csv',
        'sim_template', 'hw_dir', 'fs2_dir', 'fs2_class', 'site')
_CFG = None


def _expand(v):
    return os.path.expanduser(os.path.expandvars(v)) if isinstance(v, str) else v


def load(path=None):
    global _CFG
    if _CFG is not None and path is None:
        return _CFG
    if path is None:
        path = os.environ.get('NBVAL_CONFIG')
    if path is None:
        path = HERE/'config'/f'{os.environ.get("NBVAL_SITE", "nersc")}.json'
    path = Path(path)
    raw = json.loads(path.read_text())
    cfg = {k: _expand(raw.get(k)) for k in KEYS}
    for k in KEYS:
        ev = os.environ.get('NBVAL_' + k.upper())
        if ev is not None:
            cfg[k] = _expand(ev)
    if not cfg.get('lfm_path'):
        cfg['lfm_path'] = str(HERE.parents[2])          # this checkout (des-decade-paper branch)
    cfg['config_file'] = str(path)
    _CFG = cfg
    return cfg


def need(cfg, key):
    v = cfg.get(key)
    if not v:
        raise SystemExit(f'nbval config {cfg["config_file"]}: "{key}" is required for this step')
    return v


def setup_paths(cfg):
    """Put the production LSS_forward_model (and its des_decade_run project) first on sys.path."""
    import sys
    lfm = Path(cfg['lfm_path'])
    for p in (lfm/'Projects/des_decade_run', lfm, HERE):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import LSS_forward_model
    got = Path(LSS_forward_model.__file__).resolve().parent
    if got != (lfm/'LSS_forward_model').resolve():
        raise SystemExit(f'LSS_forward_model imported from {got}, expected {lfm}/LSS_forward_model '
                         '(set PYTHONNOUSERSITE=1 and do not pip-install another copy)')
    return lfm


def provenance(cfg):
    """Git commit, dirty flag and package tree hash of the LSS_forward_model checkout in use."""
    import subprocess
    lfm = cfg['lfm_path']

    def g(*a):
        try:
            return subprocess.check_output(['git', '-C', lfm, *a], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return 'unknown'
    dirty = g('status', '--porcelain', '--untracked-files=no', '--', 'LSS_forward_model', ':(exclude)*.pyc')
    return dict(lfm_path=lfm, lfm_commit=g('rev-parse', 'HEAD'), lfm_package_tree=g('rev-parse', 'HEAD:LSS_forward_model'),
                lfm_package_dirty=bool(dirty) if dirty != 'unknown' else 'unknown', site=cfg.get('site'),
                scripts_commit=_scripts_commit())


def _scripts_commit():
    import subprocess
    try:
        return subprocess.check_output(['git', '-C', str(HERE), 'log', '-1', '--format=%H', '--', '.'], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return 'unknown'
