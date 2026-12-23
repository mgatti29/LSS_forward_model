#!/usr/bin/env python3
"""Acceptance check of regenerated (2026-12-23 baseline) outputs against the legacy outputs of the same simulations.

usage: python3 nu_regen_check.py --commit RELEASED_SHA NEW_DIR OLD_DIR [NEW_DIR OLD_DIR ...] [--json out.json]
  NEW_DIR  e.g. /share/lustre/mgatti/mocks_nu_v1/lpor_v2/runsU/run067
  OLD_DIR  the finished legacy output of the same simulation (simulation directory or mocks_sc/lpor_v2/...)

Per pair (exit 1 if any check fails; a missing input file is a failure, never a silent pass):
  release    mocks_config.json, mocks_done.json, the mock provenance and kappa_cmb_2048_meta.json record git ==
             RELEASED_SHA (full or abbreviated) and git_dirty false
  config     mocks_config.json: partition restrict, nu_lensing = the auto mode of the run (CLASS: cb_recnu, no
             fallback); mocks_done.json config + git recorded; same mock file names as OLD (same models/draws/rots)
  provenance one mock: partition_method restrict, nu_lensing mode cb_recnu, resolution convention CLASS, f_cb < 1,
             reconstruction seed = control.par iSeed
  kappa_CMB  kappa_cmb_2048_meta.json nu_lensing {mode cb_recnu, ladder_rescaled false, native_without_nu []}, the
             same z_start as OLD; band-power ratio new/old in [f_cb^2 - 0.003, 1.003] at l 30-3000 (the native part
             is scaled by f_cb and the positively correlated nu term added; the ladder is unchanged) and the maps
             correlated (r > 0.995 at l 30-1000: same seeds and shells)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from LSS_forward_model.nu_reconstruction import read_control      # noqa: E402

BANDS = [(30, 100), (100, 300), (300, 1000), (1000, 3000)]


def _git_ok(git, dirty, commit, where, bad):
    """git must be the released commit (full or abbreviated), without '+dirty', and git_dirty recorded as false."""
    git = str(git or '')
    if dirty is None:
        bad.append(f'{where}: git_dirty not recorded')
    if not git or git.endswith('+dirty') or bool(dirty):
        bad.append(f'{where}: git {git!r}, git_dirty {dirty}')
    elif not (git.startswith(commit) or commit.startswith(git)):
        bad.append(f'{where}: git {git} != released {commit}')


def check(new, old, commit):
    import healpy as hp
    new, old = Path(new), Path(old)
    bad, info = [], {}
    cfg = json.loads((new/'mocks_config.json').read_text()) if (new/'mocks_config.json').exists() else {}
    if cfg.get('partition_method') != 'restrict' or cfg.get('nu_lensing') != 'cb_recnu':
        bad.append(f'mocks_config {cfg.get("partition_method")}/{cfg.get("nu_lensing")}')
    if (cfg.get('nu_lensing_resolution') or {}).get('fallback'):
        bad.append('nu lensing fallback: ' + cfg['nu_lensing_resolution'].get('reason', ''))
    done = json.loads((new/'mocks_done.json').read_text()) if (new/'mocks_done.json').exists() else {}
    for f in ('mocks_config.json', 'mocks_done.json'):
        if not (new/f).exists():
            bad.append(f'{f} missing in NEW')
    if not old.exists():
        bad.append(f'OLD {old} does not exist')
    if 'config' not in done:
        bad.append('mocks_done.json lacks config')
    if cfg:
        _git_ok(cfg.get('git'), cfg.get('git_dirty'), commit, 'mocks_config.json', bad)
    if done.get('config'):
        _git_ok(done['config'].get('git'), done['config'].get('git_dirty'), commit, 'mocks_done.json config', bad)
    mn, mo = sorted(p.name for p in new.glob('mock_*.npy')), sorted(p.name for p in old.glob('mock_*.npy'))
    if not mn:
        bad.append('no mocks in NEW')
    if mn != mo:
        bad.append(f'mock files differ: {len(mn)} new vs {len(mo)} old')
    info['n_mocks'] = len(mn)
    if mn:
        pv = np.load(new/mn[0], allow_pickle=True).item().get('provenance', {})
        nu = pv.get('nu_lensing') or {}
        sim = Path(done.get('sim', ''))
        if not (sim/'control.par').exists():
            bad.append(f'control.par missing for {sim} (from mocks_done.json sim): reconstruction seed not checked')
            seed = None
        else:
            seed = int(read_control(sim/'control.par')['iSeed'])
        _git_ok(pv.get('git'), pv.get('git_dirty'), commit, 'mock provenance', bad)
        info.update(f_cb=nu.get('f_cb'), git=pv.get('git'))
        if pv.get('partition_method') != 'restrict' or nu.get('mode') != 'cb_recnu':
            bad.append(f'mock provenance {pv.get("partition_method")}/{nu.get("mode")}')
        if (nu.get('resolution') or {}).get('convention') != 'CLASS' or not (0.9 < (nu.get('f_cb') or 0) < 1):
            bad.append(f'mock provenance resolution/f_cb {nu.get("resolution")}, {nu.get("f_cb")}')
        if seed is not None and (nu.get('reconstruction') or {}).get('seed') != seed:
            bad.append(f'reconstruction seed {(nu.get("reconstruction") or {}).get("seed")} != iSeed {seed}')
    km_n, km_o = new/'kappa_cmb_2048_meta.json', old/'kappa_cmb_2048_meta.json'
    if km_n.exists() and km_o.exists():
        mn_, mo_ = json.loads(km_n.read_text()), json.loads(km_o.read_text())
        nl = mn_.get('nu_lensing') or {}
        _git_ok(mn_.get('git'), mn_.get('git_dirty'), commit, 'kappa_cmb meta', bad)
        if nl.get('mode') != 'cb_recnu' or nl.get('ladder_rescaled') is not False or nl.get('native_without_nu'):
            bad.append(f'kappa_cmb meta nu_lensing {nl}')
        if abs(mn_['z_start'] - mo_['z_start']) > 1e-9:
            bad.append(f'z_start {mn_["z_start"]} vs {mo_["z_start"]}')
        f_cb = nl.get('f_cb', 1.0)
        compared = 0
        for lab in ('dmo', 'b0', 'b1'):
            pn, po = new/f'kappa_cmb_2048_{lab}.npy', old/f'kappa_cmb_2048_{lab}.npy'
            if pn.exists() != po.exists():
                bad.append(f'kappa_cmb_2048_{lab}.npy present on one side only')
            if not (pn.exists() and po.exists()):
                continue
            compared += 1
            a = hp.map2alm(np.load(pn).astype(np.float64), lmax=3000, iter=0)
            b = hp.map2alm(np.load(po).astype(np.float64), lmax=3000, iter=0)
            caa, cbb, cab = hp.alm2cl(a), hp.alm2cl(b), hp.alm2cl(a, b)
            rows = {}
            for lo, hi in BANDS:
                ratio = caa[lo:hi].sum()/cbb[lo:hi].sum()
                r = cab[lo:hi].sum()/np.sqrt(caa[lo:hi].sum()*cbb[lo:hi].sum())
                rows[f'{lo}-{hi}'] = dict(ratio=float(ratio), r=float(r))
                if not (f_cb**2 - 0.003 <= ratio <= 1.003):
                    bad.append(f'kappa_cmb {lab} l {lo}-{hi}: new/old {ratio:.4f} outside [{f_cb**2 - 0.003:.4f}, 1.003]')
                if hi <= 1000 and r < 0.995:
                    bad.append(f'kappa_cmb {lab} l {lo}-{hi}: r {r:.4f} < 0.995')
            info[f'kappa_cmb_{lab}'] = rows
        if not compared:
            bad.append('no kappa_cmb_2048_*.npy pair to compare')
    else:
        bad.append('kappa_cmb_2048_meta.json missing in ' + ' and '.join(
            n for n, f in (('NEW', km_n), ('OLD', km_o)) if not f.exists()))
    return bad, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--commit', required=True, help='the released commit the new outputs must record')
    ap.add_argument('--json')
    a = ap.parse_args()
    if len(a.dirs) % 2:
        sys.exit('give NEW OLD pairs')
    res, nbad = {}, 0
    for new, old in zip(a.dirs[::2], a.dirs[1::2]):
        bad, info = check(new, old, a.commit)
        res[new] = dict(old=old, ok=not bad, problems=bad, **info)
        nbad += bool(bad)
        print(('OK   ' if not bad else 'FAIL ') + new + ('' if not bad else '\n  ' + '\n  '.join(bad)))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, default=str) + '\n')
    print(f'{len(res) - nbad}/{len(res)} pass')
    sys.exit(1 if nbad else 0)


if __name__ == '__main__':
    main()
