#!/usr/bin/env python3
"""Unit tests of the follow-up-5 queue fixes on a scratch ROOT (never the live campaign queue).
usage: test_queue_fu5.py SCRATCH_ROOT [--driver]   (--driver also tests the cg_make_mocks queue_loop circuit breaker/STOP)"""
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from multiprocessing import Process, Queue as MPQ
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE/'production'))
import cg_queue as cq                                       # noqa: E402

ROOT = Path(sys.argv[1])
assert 'v1_campaign' not in str(ROOT), 'never the live queue'
if ROOT.exists():
    shutil.rmtree(ROOT)
ROOT.mkdir(parents=True)
PY = sys.executable
RES = []


def check(name, cond):
    RES.append((name, bool(cond)))
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)


def fake_claim(q, key, **owner):
    d = q.base/'claims'/key
    d.mkdir()
    (d/'owner.json').write_text(json.dumps(owner))


os.environ.pop('SLURM_JOB_ID', None)
q = cq.Queue(ROOT, 'gen')
try:
    q.claim('k0')
    check('claim refused without SLURM_JOB_ID', False)
except RuntimeError:
    check('claim refused without SLURM_JOB_ID', True)
os.environ['SLURM_JOB_ID'] = '999999991'
host = socket.gethostname()

# LR3: non-numeric owners, stale vs live, squeue error
fake_claim(q, 'x_recent', job='x', host='other', pid=1, time=time.time())
fake_claim(q, 'x_old', job='x', host='other', pid=1, time=time.time() - 13*3600)
fake_claim(q, 'dead_job', job='123', host='other', pid=1, time=time.time())
fake_claim(q, 'live_job', job='456', host='other', pid=1, time=time.time())
fake_claim(q, 'live_job_dead_pid_here', job='456', host=host, pid=999999, time=time.time())
n = q.reap(running={'456'})
own = set(q.owners())
check('reap: non-numeric recent kept, old released', 'x_recent' in own and 'x_old' not in own)
check('reap: job not RUNNING released, RUNNING kept', 'dead_job' not in own and 'live_job' in own)
check('reap: RUNNING job but dead pid on this host released', 'live_job_dead_pid_here' not in own)
check('reap count = 3', n == 3)
fake_claim(q, 'dead2', job='124', host='other', pid=1, time=time.time())
orig = cq.running_jobs
cq.running_jobs = lambda: None
check('reap: squeue error -> nothing released', q.reap() == 0 and 'dead2' in q.owners())
cq.running_jobs = orig

# LR2: snapshot race and ownership
snap = q.owner('dead2')
q._remove('dead2', snap, 'reaper A')                            # reaper A releases
os.environ['CLAIM_PID'] = '4242'
check('new claim after release', q.claim('dead2', 'new'))
check('stale snapshot cannot release the new claim', not q._remove('dead2', snap, 'reaper B') and q.owns('dead2'))
other = dict(job='999999991', host=host, pid=1111)
check('mark_done by non-owner refused', not q.mark_done('dead2', {'x': 1}, who=other) and not q.is_done('dead2'))
check('mark_failed by non-owner refused', not q.mark_failed('dead2', 'r', who=other) and q.attempts('dead2') == 0)
check('mark_done by owner', q.mark_done('dead2', {'x': 1}) and q.is_done('dead2') and 'dead2' not in q.owners())
os.environ.pop('CLAIM_PID')


# concurrent reapers on many stale claims + concurrent claimers
def reaper(i, out):
    os.environ['SLURM_JOB_ID'] = str(999999900 + i)
    try:
        out.put(cq.Queue(ROOT, 'gen').reap(running=set()))
    except Exception:
        import traceback
        traceback.print_exc()
        out.put(-1000)


q._remove('live_job', q.owner('live_job'), 'test cleanup')
for i in range(40):
    fake_claim(q, f'stale_{i}', job='7', host='other', pid=1, time=time.time())
out = MPQ()
ps = [Process(target=reaper, args=(i, out)) for i in range(8)]
[p.start() for p in ps]
tot = sum(out.get(timeout=120) for _ in ps)
[p.join() for p in ps]
check(f'8 concurrent reapers released each of 40 stale claims once (total {tot})', tot == 40 and not
      [k for k in q.owners() if k.startswith('stale_')])
ev = (q.base/'events.log').read_text()
check('no double release in events', all(ev.count(f'stale-released (owner job 7, host other) stale_{i}\n') == 1
                                       for i in range(40)))

# LR4: owners() with a vanishing claim dir
d = q.base/'claims'/'vanish'
d.mkdir()
orig_stat = Path.stat
calls = {'n': 0}


def flaky_stat(self, *a, **k):
    if self.name == 'vanish':
        raise FileNotFoundError(self)
    return orig_stat(self, *a, **k)


Path.stat = flaky_stat
try:
    q.owners()
    check('owners() tolerates a claim vanishing during listing', True)
except FileNotFoundError:
    check('owners() tolerates a claim vanishing during listing', False)
Path.stat = orig_stat
d.rmdir()

# LR5: STOP
man = ROOT/'manifest.txt'
man.write_text('\n'.join(f'/x/raw/grid/cosmo_{i:06d}/run_0' for i in range(6)) + '\n')
qp = str(HERE/'production'/'cg_queue.py')
env = dict(os.environ, PYTHONNOUSERSITE='1')
check('has-work without STOP', subprocess.run([PY, qp, 'has-work', str(ROOT), 'gen', str(man)], env=env).returncode == 0)
(ROOT/'STOP').touch()
check('has-work with STOP -> 1', subprocess.run([PY, qp, 'has-work', str(ROOT), 'gen', str(man)], env=env).returncode == 1)
check('claim refused under STOP', not q.claim('grid__cosmo_000000__run_0'))
r = subprocess.run([PY, qp, 'claim-batch', str(ROOT), 'cpu', '4', str(man)], env=env, capture_output=True, text=True)
check('claim-batch under STOP claims nothing', r.stdout.strip() == '')
(ROOT/'STOP').unlink()

# claim-batch: fresh first, retries shuffled (no fixed re-batching)
qc = cq.Queue(ROOT, 'cpu')
keys = [cq.key_of(l) for l in man.read_text().split()]
for k in keys[:3]:
    (qc.base/'failed'/f'{k}.json').write_text(json.dumps({'attempts': [{'time': '2026-01-01 00:00:00'}]}))
r = subprocess.run([PY, qp, 'claim-batch', str(ROOT), 'cpu', '3', str(man)], env=env, capture_output=True, text=True)
got = [cq.key_of(l) for l in r.stdout.split()]
check('claim-batch takes fresh runs before retries', set(got) == set(keys[3:]))
for k in got:
    qc._remove(k, qc.owner(k), 'test')
for k in keys[3:]:                                     # only the 3 retries remain claimable
    (qc.base/'done'/f'{k}.json').write_text('{}')
orders = set()
for _ in range(8):
    r = subprocess.run([PY, qp, 'claim-batch', str(ROOT), 'cpu', '2', str(man)], env=env, capture_output=True,
                       text=True)
    g = r.stdout.split()
    orders.add(tuple(g))
    for l in g:
        qc._remove(cq.key_of(l), qc.owner(cq.key_of(l)), 'test')
check(f'retries re-batched in varying combinations ({len(orders)} distinct)', len(orders) > 1)

# batch poisoning: worker failure charged only to runs whose stats fail
live = Path('/pscratch/sd/m/mgatti/cosmogrid_aux/v1_campaign/stats_cpu/cosmo_152014/run_0')
good = ROOT/'stats_cpu'/'cosmo_000020'/'run_0'
good.mkdir(parents=True)
for f in live.glob('*.npz'):
    shutil.copy(f, good/f.name)                        # read-only copy of verified statistics
env2 = dict(env, CLAIM_PID='5151')
for k in ('grid__cosmo_000020__run_0', 'grid__cosmo_000021__run_0'):
    os.environ['CLAIM_PID'] = '5151'
    qc.claim(k, 'batch')
r = subprocess.run([PY, str(HERE/'production'/'cg_stats_finish.py'), str(ROOT), '0',
                    '/x/raw/grid/cosmo_000020/run_0', '/x/raw/grid/cosmo_000021/run_0'], env=env2, capture_output=True,
                   text=True)
print(r.stdout.strip())
check('batch poisoning: valid run DONE despite worker failure', qc.is_done('grid__cosmo_000020__run_0'))
check('batch poisoning: only the invalid run charged', qc.attempts('grid__cosmo_000021__run_0') == 1 and
      qc.attempts('grid__cosmo_000020__run_0') == 0)
os.environ.pop('CLAIM_PID')

# watchdog heartbeat while waiting for a slot
sl = cq.Slots(ROOT, 'cfs_read', 1, poll=1)
blocker = cq.Slots(ROOT, 'cfs_read', 1, poll=1).__enter__()


def waiter():
    with cq.Slots(ROOT, 'cfs_read', 1, poll=1):
        pass


p = Process(target=waiter)
p.start()
time.sleep(3)
hb = list((ROOT/'locks'/'waiting').glob('*'))
check('waiting stream touches a heartbeat', len(hb) == 1 and time.time() - hb[0].stat().st_mtime < 3)
blocker.__exit__()
p.join(10)
check('waiter gets the slot after release', p.exitcode == 0)

# cron circuit breakers (CG_ROOT = scratch; trips before any submission)
cron = str(HERE/'production'/'cg_cron.py')
CR = ROOT/'cronroot'
CR.mkdir()
cq.Queue(CR, 'cpu')
cenv = dict(env, CG_ROOT=str(CR), CG_MANIFEST=str(man))
fq = cq.Queue(CR, 'gen')
now = time.strftime('%Y-%m-%d %H:%M:%S')
for i in range(10):
    (fq.base/'failed'/f'grid__cosmo_9{i:05d}__run_0.json').write_text(json.dumps({'attempts': [{'time': now}]}))
subprocess.run([PY, cron, '--dry-run'], env=cenv)
check('cron dry-run: failure-rate breaker logs ERROR, no STOP', 'ERROR circuit breaker' in
      (CR/'cron.log').read_text() and not (CR/'STOP').exists())
subprocess.run([PY, cron], env=cenv)
check('cron: failure-rate breaker creates STOP', (CR/'STOP').exists())
subprocess.run([PY, cron], env=cenv)
check('cron: paused while STOP', (CR/'cron.log').read_text().strip().endswith('paused (STOP file present)'))
(CR/'STOP').unlink()
for f in (fq.base/'failed').glob('grid__cosmo_9*'):
    f.unlink()
# code drift
(CR/'aux_code_sha.txt').write_text('frozen123\n')
(fq.base/'done'/'grid__cosmo_000005__run_0.json').write_text(json.dumps(
    {'mocks_done': {'git': '40fb6580fc'}, 'aux_code_sha': 'other456', 'sizes': {'mocks': 1}}))
subprocess.run([PY, cron], env=cenv)
check('cron: code drift creates STOP', (CR/'STOP').exists() and 'code drift' in (CR/'cron.log').read_text())
(CR/'STOP').unlink()
(fq.base/'done'/'grid__cosmo_000005__run_0.json').unlink()
# exhausted > 20 (old attempts, so the rate breaker is not what trips)
big = CR/'manifest_big.txt'
big.write_text('\n'.join(f'/x/raw/grid/cosmo_{i:06d}/run_0' for i in range(30)) + '\n')
for i in range(21):
    (fq.base/'failed'/f'grid__cosmo_{i:06d}__run_0.json').write_text(json.dumps(
        {'attempts': [{'time': '2026-01-01 00:00:00'}]*2}))
subprocess.run([PY, cron], env=dict(cenv, CG_MANIFEST=str(big)))
check('cron: > 20 exhausted creates STOP', (CR/'STOP').exists() and 'exhausted runs' in (CR/'cron.log').read_text())
(CR/'STOP').unlink()

if '--driver' in sys.argv:
    sys.path.insert(0, str(HERE))
    import types
    import cg_make_mocks as cmm
    fq = cq.Queue(ROOT, 'gen')
    for f in (fq.base/'failed').glob('*.json'):
        f.unlink()
    calls = []

    def boom(run, args, samples):
        calls.append(str(run))
        raise RuntimeError('simulated failure')

    cmm.process_run = boom
    a = types.SimpleNamespace(queue_root=ROOT, manifest=man, deadline=None, est_min=1.0, max_backlog_tb=100.0,
                              stream='t', out_root=ROOT/'mocks')
    cmm.queue_loop(a, None)
    check(f'driver circuit breaker: exit after 2 consecutive failures ({len(calls)} runs tried)', len(calls) == 2)
    check('driver does not retry a run it failed itself', len(set(calls)) == 2)
    (ROOT/'STOP').touch()
    calls.clear()
    before = set(fq.owners())
    cmm.queue_loop(a, None)
    check('driver honours STOP before claiming', len(calls) == 0 and set(fq.owners()) == before)
    (ROOT/'STOP').unlink()

print(f'{sum(ok for _, ok in RES)}/{len(RES)} passed')
sys.exit(0 if all(ok for _, ok in RES) else 1)
