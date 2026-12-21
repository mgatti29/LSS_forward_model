#!/usr/bin/env python3
"""File-system work queue of the cg_aux_v1 campaign (restartable, preemption-safe, idempotent).

Layout: ROOT/queue/<stage>/{claims/<key>/owner.json, done/<key>.json, failed/<key>.json, events.log}
  key     run path below raw/ with '/' -> '__' (grid__cosmo_000123__run_0)
  claim   os.mkdir(claims/<key>) (atomic on Lustre); owner.json = job id, array task, host, stream, pid, time
  done    written atomically (tmp + os.replace) only after the stage's content verification passed
  failed  attempts (with reasons); a key with >= MAX_ATTEMPTS failed attempts is not claimed again (listed by
          cg_status.py); preempted/timed-out claims are released by reap() and are not counted as attempts
reap(): a claim whose Slurm job is no longer RUNNING (preempted, timed out, cancelled, node failure), or whose owner
process is dead on this host while its job still runs (crashed / watchdog-killed stream), is released and logged.

CLI (used by the sbatch scripts):
  cg_queue.py reap ROOT STAGE
  cg_queue.py release-pid ROOT STAGE PID REASON      (claims of a dead/killed stream on this host -> failed attempt)
  cg_queue.py claim-batch ROOT STAGE N LIST [--require-done GEN_STAGE]   (print claimed run dirs/paths, one per line)
"""
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

MAX_ATTEMPTS = 2


def key_of(run):
    s = str(run)
    rel = s.split('/raw/', 1)[1] if '/raw/' in s else '/'.join(Path(s).parts[-3:])
    return rel.strip('/').replace('/', '__')


class Queue:
    def __init__(self, root, stage):
        self.base = Path(root)/'queue'/stage
        for d in ('claims', 'done', 'failed'):
            (self.base/d).mkdir(parents=True, exist_ok=True)

    def log(self, msg):
        with open(self.base/'events.log', 'a') as fh:
            fh.write(f"{time.strftime('%F %T')} {os.environ.get('SLURM_JOB_ID', 'x')} {msg}\n")

    def is_done(self, key):
        return (self.base/'done'/f'{key}.json').exists()

    def attempts(self, key):
        f = self.base/'failed'/f'{key}.json'
        try:
            return len(json.loads(f.read_text())['attempts'])
        except Exception:
            return 0

    def claim(self, key, stream=''):
        if self.is_done(key) or self.attempts(key) >= MAX_ATTEMPTS:
            return False
        d = self.base/'claims'/key
        try:
            os.mkdir(d)
        except FileExistsError:
            return False
        if self.is_done(key):                   # done between the check and the mkdir
            os.rmdir(d)
            return False
        owner = dict(job=os.environ.get('SLURM_JOB_ID', 'x'), array_job=os.environ.get('SLURM_ARRAY_JOB_ID', ''),
                     task=os.environ.get('SLURM_ARRAY_TASK_ID', ''), host=socket.gethostname(), stream=stream,
                     pid=int(os.environ.get('CLAIM_PID', os.getpid())), time=time.time())
        _atomic_text(d/'owner.json', json.dumps(owner))
        self.log(f'claim {key} stream {stream} pid {owner["pid"]}')
        return True

    def release(self, key, why='released'):
        d = self.base/'claims'/key
        for f in d.glob('*'):
            f.unlink()
        try:
            d.rmdir()
        except FileNotFoundError:
            pass
        self.log(f'{why} {key}')

    def mark_done(self, key, record):
        _atomic_text(self.base/'done'/f'{key}.json', json.dumps(record, indent=1, default=float))
        self.release(key, 'done')

    def mark_failed(self, key, reason):
        f = self.base/'failed'/f'{key}.json'
        rec = json.loads(f.read_text()) if f.exists() else {'attempts': []}
        rec['attempts'].append(dict(time=time.strftime('%F %T'), job=os.environ.get('SLURM_JOB_ID', 'x'),
                                    reason=str(reason)[-2000:]))
        _atomic_text(f, json.dumps(rec, indent=1))
        self.release(key, 'failed')

    def owners(self):
        out = {}
        for d in (self.base/'claims').iterdir():
            try:
                out[d.name] = json.loads((d/'owner.json').read_text())
            except Exception:
                out[d.name] = {'job': None, 'time': d.stat().st_mtime}
        return out

    def reap(self):
        own = self.owners()
        if not own:
            return 0
        jobs = sorted({str(o.get('job')) for o in own.values() if o.get('job')})
        running = set()
        if jobs:
            r = subprocess.run(['squeue', '-h', '-o', '%A %T', '-j', ','.join(jobs)], capture_output=True, text=True,
                               timeout=120)
            if r.returncode != 0 and 'Invalid job id' not in r.stderr:
                return 0                         # cannot tell: release nothing
            running = {l.split()[0] for l in r.stdout.splitlines() if l.split()[1:] == ['RUNNING']}
        n = 0
        host = socket.gethostname()
        for key, o in own.items():
            job = str(o.get('job'))
            if o.get('job') is None:
                stale = time.time() - o['time'] > 600          # claim without owner file for > 10 min
            elif job not in running:
                stale = True
            else:
                stale = o.get('host') == host and not _pid_alive(o.get('pid'))
            if stale:
                self.release(key, f'stale-released (owner job {job}, host {o.get("host")})')
                n += 1
        return n


class Slots:
    """Campaign-wide counting semaphore of mkdir slots (ROOT/locks/<name>/slot_<i>), e.g. capping how many streams read
    CosmoGrid files from CFS at once.  A slot whose owner job is no longer RUNNING, or whose owner pid is dead on this
    host, is taken over.  Usage: with Slots(root, 'cfs_read', n): ...  (.waited = seconds spent waiting)."""

    def __init__(self, root, name, n, poll=10):
        self.base, self.n, self.poll = Path(root)/'locks'/name, int(n), poll
        self.base.mkdir(parents=True, exist_ok=True)
        self.slot, self.waited = None, 0.0

    def _stale(self, d):
        try:
            o = json.loads((d/'owner.json').read_text())
        except Exception:
            return time.time() - d.stat().st_mtime > 600
        if o.get('host') == socket.gethostname() and not _pid_alive(o.get('pid')):
            return True
        if time.time() - o.get('checked', 0) < 300:
            return False
        r = subprocess.run(['squeue', '-h', '-o', '%T', '-j', str(o.get('job'))], capture_output=True, text=True,
                           timeout=60)
        if r.returncode == 0 and r.stdout.strip() != 'RUNNING' or 'Invalid job id' in r.stderr:
            return True
        o['checked'] = time.time()
        _atomic_text(d/'owner.json', json.dumps(o))
        return False

    def __enter__(self):
        t0 = time.time()
        while True:
            for i in range(self.n):
                d = self.base/f'slot_{i:03d}'
                try:
                    os.mkdir(d)
                except FileExistsError:
                    continue
                _atomic_text(d/'owner.json', json.dumps(dict(job=os.environ.get('SLURM_JOB_ID', 'x'),
                                                             host=socket.gethostname(), pid=os.getpid(),
                                                             time=time.time(), checked=time.time())))
                self.slot, self.waited = d, time.time() - t0
                return self
            for i in range(self.n):                     # reclaim slots of dead owners, then retry
                d = self.base/f'slot_{i:03d}'
                try:
                    if d.exists() and self._stale(d):
                        _rmslot(d)
                except Exception:
                    pass
            time.sleep(self.poll)

    def __exit__(self, *exc):
        if self.slot is not None:
            _rmslot(self.slot)
            self.slot = None


def _rmslot(d):
    for f in Path(d).glob('*'):
        try:
            f.unlink()
        except FileNotFoundError:
            pass
    try:
        Path(d).rmdir()
    except (FileNotFoundError, OSError):
        pass


def _pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (ProcessLookupError, TypeError, ValueError):
        return False
    except PermissionError:
        return True


def _atomic_text(path, text):
    tmp = Path(str(path) + f'.tmp{os.getpid()}')
    tmp.write_text(text)
    os.replace(tmp, path)


def main():
    cmd, root, stage = sys.argv[1], sys.argv[2], sys.argv[3]
    q = Queue(root, stage)
    if cmd == 'reap':
        print(f'reaped {q.reap()} stale claims ({stage})')
    elif cmd == 'release-pid':
        pid, reason = int(sys.argv[4]), sys.argv[5]
        for key, o in q.owners().items():
            if o.get('pid') == pid and o.get('host') == socket.gethostname():
                q.mark_failed(key, reason)
                print(f'released {key}: {reason}')
    elif cmd == 'claim-batch':
        n, lst = int(sys.argv[4]), sys.argv[5]
        req = sys.argv[sys.argv.index('--require-done') + 1] if '--require-done' in sys.argv else None
        gate = Queue(root, req) if req else None
        got = 0
        for line in Path(lst).read_text().split():
            k = key_of(line)
            if gate is not None and not gate.is_done(k):
                continue
            if q.claim(k, stream='batch'):
                print(line)
                got += 1
                if got >= n:
                    break
    else:
        raise SystemExit(f'unknown command {cmd}')


if __name__ == '__main__':
    main()
