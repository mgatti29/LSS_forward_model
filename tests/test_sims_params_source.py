"""read_sims_params takes the cosmology PKDGRAV used, as declared by control.par (no silent fallback)."""
import math
import os
import shutil

import pytest

from LSS_forward_model.cosmology import read_sims_params

TF_RUN = os.environ.get('LFM_TEST_TF_RUN', '/share/lustre/mgatti/mocks/runsW/run001')
needs_run = pytest.mark.skipif(not all(os.path.exists(os.path.join(TF_RUN, f))
                                       for f in ('control.par', 'nbodykit_cosmology.txt')),
                               reason='needs a transfer-function simulation directory (LFM_TEST_TF_RUN)')


def _copy(tmp_path):
    for f in ('control.par', 'nbodykit_cosmology.txt'):
        shutil.copy(os.path.join(TF_RUN, f), tmp_path / f)
    return tmp_path


def _control(path, key):
    for line in open(os.path.join(path, 'control.par')):
        line = line.split('#', 1)[0]
        if '=' in line and line.split('=', 1)[0].strip() == key:
            return float(eval(line.split('=', 1)[1], {'__builtins__': {}, 'math': math}))


@needs_run
def test_transfer_function_run_uses_control_par(tmp_path):
    d = _copy(tmp_path)
    p, _ = read_sims_params(str(d) + '/')
    assert p['sigma_8'] == pytest.approx(_control(d, 'dSigma8'), rel=1e-12)
    assert p['h'] == pytest.approx(_control(d, 'h'), abs=1e-12)
    assert p['w0'] == pytest.approx(_control(d, 'w0'), abs=1e-12)
    assert p['Omega_m'] == pytest.approx(_control(d, 'dOmega0'), abs=2e-3)


@needs_run
def test_inconsistent_nbodykit_file_raises(tmp_path):
    d = _copy(tmp_path)
    lines = open(d / 'nbodykit_cosmology.txt').read().splitlines(True)
    lines = ['h = %r\n' % (1.05 * float(l.split('=', 1)[1])) if l.split('=', 1)[0].strip() == 'h' else l
             for l in lines]
    open(d / 'nbodykit_cosmology.txt', 'w').write(''.join(lines))
    with pytest.raises(ValueError, match='disagrees with control.par'):
        read_sims_params(str(d) + '/')


@needs_run
def test_declared_class_file_missing_raises(tmp_path):
    d = _copy(tmp_path)
    with open(d / 'control.par', 'a') as f:
        f.write('achClassFilename = "./class_processed_missing.hdf5"\n')
    with pytest.raises(FileNotFoundError, match='declares the CLASS file'):
        read_sims_params(str(d) + '/')
