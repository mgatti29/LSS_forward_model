"""Regeneration of a campaign with another SC prescription in a separate output root (Hypatia campaign_lpor_v2.conf).

* make_mocks.out_dir and campaign_ctl.out_dir map a simulation to the same output directory;
* a baryonified density recorded as 'current' by the stage that used it stays 'current' when the IA halo lightcone is
  rebuilt later (newer) in another output directory; an older record does not count;
* check_prescription: a directory with historical mocks refuses production, a production directory refuses another
  prescription, a fresh directory records its prescription;
* campaign_ctl: the historical configuration schedules as before (no prefix, no output root, SC historical exported);
  the regeneration configuration only takes simulations whose REQUIRE_SIM files exist, finds the stage markers in the
  output root, skips the baryons stage, prefixes its job names and ignores the other campaign's jobs.
"""
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'Projects'/'des_decade_run'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope='module')
def mm():
    sys.path.insert(0, str(RUN))
    try:
        return load(RUN/'make_mocks.py', 'make_mocks_under_test')
    finally:
        sys.path.remove(str(RUN))


def ctl_tree(tmp_path):
    """Copy of the controller with its configurations and the SC config, as in a checkout."""
    hyp = tmp_path/'lfm'/'Projects'/'des_decade_run'/'hypatia'
    hyp.mkdir(parents=True)
    for f in ('campaign_ctl.py', 'campaign.conf', 'campaign_lpor_v2.conf'):
        shutil.copy(RUN/'hypatia'/f, hyp/f)
    (hyp.parent/'config').mkdir()
    shutil.copy(RUN/'config'/'sc_priors.json', hyp.parent/'config'/'sc_priors.json')
    return hyp


def test_out_dir_same_mapping(mm, tmp_path):
    ctl = load(ctl_tree(tmp_path)/'campaign_ctl.py', 'ctl_map')
    sim = tmp_path/'mocks'/'runsX'/'run00012'
    sim.mkdir(parents=True)

    class A:
        out_root = tmp_path/'root'/'lpor_v2'
    assert mm.out_dir(sim, A()) == Path(ctl.out_dir(str(sim), str(A.out_root)))
    assert mm.out_dir(sim, A()) == tmp_path/'root'/'lpor_v2'/'runsX'/'run00012'
    assert mm.out_dir(sim, object()) == sim.resolve() and ctl.out_dir(str(sim), '') == str(sim)
    c = ctl.conf('campaign_lpor_v2.conf')
    assert ctl.out_root(c) == os.path.join(c['OUT_ROOT'], 'lpor_v2')
    assert ctl.conf('campaign.conf')['SC_PRESCRIPTION'] == 'historical' and ctl.out_root(ctl.conf('campaign.conf')) == ''


def test_recorded_delta_b_status(mm, tmp_path):
    dens = tmp_path/'delta_b_1024_1.npy'
    dens.write_bytes(b'x')
    newer_catalog = tmp_path/'out'/'halo_catalog_ia.parquet'       # does not exist: rebuilt later elsewhere
    assert mm.delta_b_status(dens, newer_catalog) == 'legacy'
    meta = tmp_path/'kappa_cmb_2048_meta.json'
    meta.write_text(json.dumps({'delta_b_halo_lightcone': {'0': 'current', '1': 'current'}}))
    assert mm.delta_b_status(dens, newer_catalog) == 'current'
    meta.write_text(json.dumps({'delta_b_halo_lightcone': {'1': 'legacy'}}))
    assert mm.delta_b_status(dens, newer_catalog) == 'legacy'
    meta.write_text(json.dumps({'delta_b_halo_lightcone': {'1': 'current'}}))
    t = time.time()
    os.utime(meta, (t - 100, t - 100))                       # record older than the density: not trusted
    assert mm.delta_b_status(dens, newer_catalog) == 'legacy'


def test_check_prescription(mm, tmp_path):
    prod = dict(prescription='lpor_v2', sc_noise_norm='lpor', decade_fd_mask=True, sc_config={'a': 1})
    hist = dict(prescription='historical', sc_noise_norm=None, decade_fd_mask=False, sc_config={'b': 1})
    old = tmp_path/'old'
    old.mkdir()
    (old/'mock_halo_b0_r0_DESY6.npy').write_bytes(b'')
    with pytest.raises(SystemExit):
        mm.check_prescription(old, prod)
    mm.check_prescription(old, hist)
    assert not (old/'sc_prescription.json').exists()
    new = tmp_path/'new'
    new.mkdir()
    mm.check_prescription(new, prod)
    assert json.loads((new/'sc_prescription.json').read_text())['prescription'] == 'lpor_v2'
    mm.check_prescription(new, prod)
    with pytest.raises(SystemExit):
        mm.check_prescription(new, hist)


def run_ctl(hyp, conf, jobs, monkeypatch, capsys):
    ctl = load(hyp/'campaign_ctl.py', 'ctl_' + conf.replace('.', '_'))
    monkeypatch.setattr(ctl, 'queue', lambda: jobs)

    class FS:
        f_bavail, f_frsize = 10**15, 1000
    monkeypatch.setattr(ctl.os, 'statvfs', lambda p: FS())
    monkeypatch.setattr(sys, 'argv', ['campaign_ctl.py', '--conf', conf])
    ctl.main()
    return capsys.readouterr().out


def age(paths, hours=3):
    t = time.time() - hours*3600
    for p in paths:
        os.utime(p, (t, t))


def make_sims(tmp_path, man, n=8):
    sims = []
    for k in range(n):
        s = tmp_path/'mocks'/'runsX'/f'run{k:05d}'
        s.mkdir(parents=True)
        sims.append(s)
    (man/'lcdm').mkdir(parents=True, exist_ok=True)
    (man/'lcdm'/'runsX.txt').write_text('\n'.join(map(str, sims)) + '\n')
    return sims


def test_controller_historical_unchanged(tmp_path, monkeypatch, capsys):
    hyp = ctl_tree(tmp_path)
    sims = make_sims(tmp_path, hyp/'manifests', 12)
    (hyp/'manifests'/'val_nonlcdm').mkdir()                  # the gate directory (no validation list yet)
    for s in sims[:6]:                                        # baryonified, waiting for mocks
        for st in ('prep', 'baryons'):
            (s/f'{st}_done.json').write_text('{}')
    for s in sims[6:8]:
        (s/'prep_done.json').write_text('{}')
    age(f for s in sims for f in s.glob('*_done.json'))     # waiting for 3 h: partial batches go
    # a regeneration job (prefix L2) in the queue is not this campaign's
    out = run_ctl(hyp, 'campaign.conf', [('1', 'L2lcdm_m_R6400001', 'PENDING', 'Priority', 'CORES64')],
                  monkeypatch, capsys)
    assert 'baryonified 6' in out and 'prepared 2' in out and 'fresh 4' in out
    assert 'lcdm_m_S1300001 mocks on SMP: 6 simulations' in out and 'L2' not in out
    assert 'lcdm_b_B00002 baryons' in out and 'lcdm_p_P' in out
    assert 'SC ' not in out.splitlines()[0]


def test_controller_regeneration(tmp_path, monkeypatch, capsys):
    hyp = ctl_tree(tmp_path)
    root = tmp_path/'sc_root'
    conf = (hyp/'campaign_lpor_v2.conf').read_text().replace('/share/lustre/mgatti/mocks_sc', str(root))
    (hyp/'campaign_lpor_v2.conf').write_text(conf)
    sims = make_sims(tmp_path, hyp/'manifests_lpor_v2', 10)
    for s in sims[:8]:                                        # historical baryons done: eligible
        (s/'baryons_done.json').write_text('{}')
        (s/'prep_done.json').write_text('{}')                 # historical markers do not count here
        (s/'mocks_done.json').write_text('{}')
    for s in sims[:3]:                                        # regeneration prep done in the output root
        o = root/'lpor_v2'/'runsX'/s.name
        o.mkdir(parents=True)
        (o/'prep_done.json').write_text('{}')
        age([o/'prep_done.json'])
    age(s/'baryons_done.json' for s in sims[3:8])           # eligible for 3 h: partial batches go
    jobs = [('7', 'lcdm_m_S1300099', 'PENDING', 'Priority', 'SMP')]   # the historical campaign's job: ignored
    out = run_ctl(hyp, 'campaign_lpor_v2.conf', jobs, monkeypatch, capsys)
    first = out.splitlines()[0]
    assert 'SC production -> %s' % (root/'lpor_v2') in first
    assert 'waiting 2' in out and 'fresh 5' in out and 'baryonified 3' in out
    assert 'L2lcdm_m_R1300001 mocks on SMP: 3 simulations' in out and 'L2lcdm_p_P00002 prep' in out
    assert ' baryons ' not in out and 'run00008' not in out and 'run00009' not in out
