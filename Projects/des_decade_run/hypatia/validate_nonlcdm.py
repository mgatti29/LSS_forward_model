"""Gate for non-LCDM production: check the end-to-end validation simulations and write PASSED or FAILED.

For every simulation listed in manifests/<VAL>/*.txt (one per non-LCDM suite):
  - prep, baryons and mocks finished (stage markers), delta_b and kappa_CMB maps present;
  - exactly the 32 halo-IA mocks of the production layout (2 baryon draws x 4 rotations x 4 samples), no NLA mock;
  - every mock loads, carries sims_parameters and provenance, provenance names this simulation and a package
    commit that contains the label fix (1dc6380) and the PPF dark-energy fix (91dbf51);
  - the labels (Omega_m, h, w0, wa, A_s, n_s, sigma_8) equal read_sims_params of the simulation with the current
    code (CLASS file for CLASS runs, control.par-checked nbodykit file + dSigma8 for transfer-function runs), and the
    simulation is not LCDM (w0 != -1 or wa != 0);
  - every numeric array in the mocks is finite.
campaign_ctl.py enables the AUTO_ENABLE classes only once manifests/<VAL>/PASSED exists.

usage: python validate_nonlcdm.py [VAL]      (package environment, compute node)
"""
import glob, itertools, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LFM = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, LFM)
from LSS_forward_model.cosmology import read_sims_params   # noqa: E402

REQUIRED_COMMITS = ['1dc6380', '91dbf51']
LABELS = ['Omega_m', 'h', 'w0', 'wa', 'As', 'n_s', 'sigma_8']
SAMPLES = ['BFD', 'DESY6', 'NGC', 'SGC']


def contains(commit, required):
    return subprocess.run(['git', '-C', LFM, 'merge-base', '--is-ancestor', required, commit.split('+')[0]]).returncode == 0


def finite(x):
    if isinstance(x, dict):
        return all(finite(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return all(finite(v) for v in x)
    if isinstance(x, np.ndarray) and x.dtype.kind in 'fc':
        return bool(np.isfinite(x).all())
    if isinstance(x, (float, np.floating)):
        return bool(np.isfinite(x))
    return True


def check(sim):
    errs = []
    for s in ('prep', 'baryons', 'mocks'):
        if not os.path.exists(os.path.join(sim, s + '_done.json')):
            errs.append('%s not done' % s)
    for f in ['delta_b_1024_0.npy', 'delta_b_1024_1.npy', 'kappa_cmb_2048_b0.npy', 'kappa_cmb_2048_b1.npy']:
        if not os.path.exists(os.path.join(sim, f)):
            errs.append('missing ' + f)
    expected = {'mock_halo_b%d_r%d_%s.npy' % (b, r, s) for b, r, s in itertools.product(range(2), range(4), SAMPLES)}
    found = {os.path.basename(f) for f in glob.glob(os.path.join(sim, 'mock_*.npy'))}
    if found != expected:
        errs.append('mocks: %d found, missing %s, unexpected %s' % (len(found), sorted(expected - found)[:4],
                                                                    sorted(found - expected)[:4]))
    ref = read_sims_params(sim.rstrip('/') + '/')[0]
    if ref['w0'] == -1 and ref['wa'] == 0:
        errs.append('simulation is LCDM')
    sim_id = '/'.join(sim.rstrip('/').split('/')[-2:])
    commits = set()
    for f in sorted(found & expected):
        m = np.load(os.path.join(sim, f), allow_pickle=True).item()
        if 'sims_parameters' not in m or 'provenance' not in m:
            errs.append(f + ': no sims_parameters / provenance'); continue
        p, prov = m['sims_parameters'], m['provenance']
        if prov.get('sim_id') != sim_id:
            errs.append('%s: provenance sim_id %s' % (f, prov.get('sim_id')))
        commits.add(prov.get('git', 'unknown'))
        for k in LABELS:
            if not np.isclose(float(p[k]), float(ref[k]), rtol=1e-6, atol=0):
                errs.append('%s: %s %r != %r' % (f, k, p[k], ref[k]))
        if not finite({k: v for k, v in m.items() if k != 'provenance'}):
            errs.append(f + ': non-finite values')
    for cm in commits:
        for r in REQUIRED_COMMITS:
            if cm == 'unknown' or not contains(cm, r):
                errs.append('package %s lacks %s' % (cm, r))
    return errs, ref, commits


def main():
    val = sys.argv[1] if len(sys.argv) > 1 else 'val_nonlcdm'
    d = os.path.join(HERE, 'manifests', val)
    sims = [l.strip() for f in sorted(glob.glob(os.path.join(d, '*.txt'))) for l in open(f) if l.strip()]
    lines, ok = [], bool(sims)
    for sim in sims:
        t = time.time()
        try:
            errs, ref, commits = check(sim)
        except Exception as e:      # a crash is a failure, with its reason
            errs, ref, commits = ['%s: %s' % (type(e).__name__, e)], {}, set()
        ok &= not errs
        lines.append('%s %s  Omega_m %.4f sigma_8 %.4f w0 %.4f wa %.4f  package %s  (%.0f s)' % (
            'OK  ' if not errs else 'FAIL', sim, ref.get('Omega_m', np.nan), ref.get('sigma_8', np.nan),
            ref.get('w0', np.nan), ref.get('wa', np.nan), ','.join(sorted(commits)) or '-', time.time() - t))
        lines += ['    ' + e for e in errs[:20]]
    report = '%s  %s: %d simulations\n%s\n' % (time.strftime('%F %T'), val, len(sims), '\n'.join(lines))
    print(report, end='')
    for f in ('PASSED', 'FAILED'):
        if os.path.exists(os.path.join(d, f)):
            os.remove(os.path.join(d, f))
    with open(os.path.join(d, 'PASSED' if ok else 'FAILED'), 'w') as fh:
        fh.write(report)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
