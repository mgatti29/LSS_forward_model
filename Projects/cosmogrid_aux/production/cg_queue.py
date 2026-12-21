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
  cg_queue.py claim-batch ROOT STAGE N LIST [--require-done GEN_STAGE]   (print claimed run dirs/paths, one per line;
                                                                         fresh runs first, retries shuffled)
  cg_queue.py has-work ROOT STAGE LIST [--require-done GEN_STAGE]   (exit 0 if claimable work and no ROOT/STOP)
Ownership: release / mark_done / mark_failed act only if owner.json (job, host, pid) is the caller's.
STOP: ROOT/STOP pauses everything at run boundaries (no new claims; streams finish their current run and exit;
the cron submits nothing).  To kill immediately: scancel.
"""
import json
import os
import shutil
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


STALE_NONNUMERIC_S = 12*3600       # claims of non-Slurm owners (job id not numeric): live unless older than this


def me(pid=None):
    """Identity of the caller as a claim owner: Slurm job id, host, pid (CLAIM_PID for claims made by a helper
    process on behalf of a batch shell)."""
    return dict(job=os.environ.get('SLURM_JOB_ID', 'x'), host=socket.gethostname(),
                pid=int(pid if pid is not None else os.environ.get('CLAIM_PID', os.getpid())))


def _same(a, b):
    return all(str(a.get(k)) == str(b.get(k)) for k in ('job', 'host', 'pid'))


def stop_requested(root):
    return (Path(root)/'STOP').exists()


def running_jobs():
    """Set of RUNNING job ids of this user (array tasks expanded), or None if squeue failed (= unknown)."""
    try:
        r = subprocess.run(['squeue', '-h', '-r', '-u', os.environ.get('USER', 'mgatti'), '-t', 'RUNNING',
                            '-o', '%A'], capture_output=True, text=True, timeout=120)
    except Exception:
        return None
    if r.returncode != 0 or r.stderr.strip():
        return None
    return {l.strip() for l in r.stdout.splitlines() if l.strip()}


class Queue:
    def __init__(self, root, stage):
        self.root = Path(root)
        self.base = self.root/'queue'/stage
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

    def claimable(self, key):
        return not (self.is_done(key) or self.attempts(key) >= MAX_ATTEMPTS or (self.base/'claims'/key).exists())

    def claim(self, key, stream=''):
        if not os.environ.get('SLURM_JOB_ID', '').isdigit():
            raise RuntimeError('queue claims need a Slurm job (SLURM_JOB_ID unset or not numeric)')
        if stop_requested(self.root) or self.is_done(key) or self.attempts(key) >= MAX_ATTEMPTS:
            return False
        d = self.base/'claims'/key
        try:
            os.mkdir(d)
        except FileExistsError:
            return False
        if self.is_done(key):                   # done between the check and the mkdir
            os.rmdir(d)
            return False
        owner = dict(me(), array_job=os.environ.get('SLURM_ARRAY_JOB_ID', ''),
                     task=os.environ.get('SLURM_ARRAY_TASK_ID', ''), stream=stream, time=time.time())
        _atomic_text(d/'owner.json', json.dumps(owner))
        self.log(f'claim {key} stream {stream} pid {owner["pid"]}')
        return True

    def owner(self, key):
        try:
            return json.loads((self.base/'claims'/key/'owner.json').read_text())
        except Exception:
            return None

    def owns(self, key, who=None):
        o = self.owner(key)
        return o is not None and _same(o, who or me())

    def _remove(self, key, expect, why):
        """Remove the claim only if its owner.json still equals `expect` (job, host, pid; None: no owner file).
        The claim directory is first renamed atomically to a unique tombstone, so of several concurrent removers
        exactly one wins; the tombstone's owner is then compared with `expect` and, if it differs (the claim was
        re-taken meanwhile), renamed back.  Returns True if this call removed the claim."""
        d = self.base/'claims'/key
        tomb = self.base/'claims'/f'.rm_{key}_{socket.gethostname()}_{os.getpid()}_{time.time_ns()}'
        try:
            os.rename(d, tomb)
        except (FileNotFoundError, OSError):
            return False
        try:
            o = json.loads((tomb/'owner.json').read_text())
        except Exception:
            o = None
        if (expect is None and o is not None) or (expect is not None and (o is None or not _same(o, expect))):
            try:
                os.rename(tomb, d)
            except OSError:
                self.log(f'{why} {key}: claim re-taken meanwhile and restore failed: tombstone {tomb.name} kept')
                return False
            self.log(f'{why} {key}: NOT released (owner now {o}, expected {expect})')
            return False
        for f in tomb.glob('*'):
            try:
                f.unlink()
            except FileNotFoundError:
                pass
        try:
            tomb.rmdir()
        except OSError:
            pass
        self.log(f'{why} {key}')
        return True

    def release(self, key, why='released', who=None):
        return self._remove(key, who or me(), why)

    def mark_done(self, key, record, who=None):
        """DONE only if the caller still owns the claim (a claim lost to a reaper is not completed by its old owner,
        whose directory may be being regenerated by the new claimer)."""
        if not self.owns(key, who):
            self.log(f'done-refused {key}: claim not owned by caller {who or me()} (owner {self.owner(key)})')
            return False
        _atomic_text(self.base/'done'/f'{key}.json', json.dumps(record, indent=1, default=float))
        self._remove(key, who or me(), 'done')
        return True

    def mark_failed(self, key, reason, who=None):
        if not self.owns(key, who):
            self.log(f'failed-refused {key}: claim not owned by caller {who or me()} (owner {self.owner(key)})')
            return False
        f = self.base/'failed'/f'{key}.json'
        rec = json.loads(f.read_text()) if f.exists() else {'attempts': []}
        rec['attempts'].append(dict(time=time.strftime('%F %T'), job=os.environ.get('SLURM_JOB_ID', 'x'),
                                    reason=str(reason)[-2000:]))
        _atomic_text(f, json.dumps(rec, indent=1))
        self._remove(key, who or me(), 'failed')
        return True

    def owners(self):
        out = {}
        for d in (self.base/'claims').iterdir():
            if d.name.startswith('.rm_'):              # tombstone of a removal in progress
                if time.time() - _mtime(d) > 3600:     # left by a crashed remover
                    shutil.rmtree(d, ignore_errors=True)
                continue
            try:
                out[d.name] = json.loads((d/'owner.json').read_text())
            except Exception:
                try:
                    out[d.name] = {'job': None, 'time': d.stat().st_mtime}
                except FileNotFoundError:          # released meanwhile
                    pass
        return out

    def reap(self, running=None):
        """Release claims whose owner job is not RUNNING (numeric job ids, one user-wide squeue; any squeue error ->
        release nothing), or whose owner pid is dead on this host.  Each release re-reads owner.json and proceeds only
        if it is unchanged since the snapshot (no race with another reaper / a new claimer)."""
        own = self.owners()
        if not own:
            return 0
        if running is None and any(str(o.get('job')).isdigit() for o in own.values()):
            running = running_jobs()
            if running is None:
                self.log('reap skipped: squeue failed (state unknown)')
                return 0
        n = 0
        host = socket.gethostname()
        for key, o in own.items():
            job = str(o.get('job'))
            if o.get('job') is None:                       # no owner file
                stale = time.time() - o['time'] > 600
            elif not job.isdigit():
                stale = time.time() - float(o.get('time', time.time())) > STALE_NONNUMERIC_S
            elif job not in running:
                stale = True
            else:
                stale = o.get('host') == host and not _pid_alive(o.get('pid'))
            if not stale:
                continue
            now = self.owner(key)
            if o.get('job') is None:
                if now is not None:
                    continue
                expect = None
            else:
                if now is None or now != o:
                    continue
                expect = o
            if self._remove(key, expect, f'stale-released (owner job {job}, host {o.get("host")})'):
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
            hb = self.base.parent/'waiting'
            hb.mkdir(exist_ok=True)
            (hb/f'{socket.gethostname()}_{os.getpgrp()}').touch()      # watchdog: waiting, not hung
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


def _mtime(p):
    try:
        return p.stat().st_mtime
    except FileNotFoundError:
        return time.time()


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


def has_work(root, stage, manifest, require=None):
    q = Queue(root, stage)
    gate = Queue(root, require) if require else None
    for line in Path(manifest).read_text().split():
        k = key_of(line)
        if (gate is None or gate.is_done(k)) and q.claimable(k):
            return True
    return False


def main():
    cmd, root, stage = sys.argv[1], sys.argv[2], sys.argv[3]
    q = Queue(root, stage)
    if cmd == 'reap':
        print(f'reaped {q.reap()} stale claims ({stage})')
    elif cmd == 'has-work':                  # exit 0 if a claimable run exists (and no STOP), else 1
        req = sys.argv[sys.argv.index('--require-done') + 1] if '--require-done' in sys.argv else None
        sys.exit(0 if not stop_requested(root) and has_work(root, stage, sys.argv[4], req) else 1)
    elif cmd == 'release-pid':
        pid, reason = int(sys.argv[4]), sys.argv[5]
        who = me(pid)
        for key, o in q.owners().items():
            if _same(o, who):
                if q.mark_failed(key, reason, who=who):
                    print(f'released {key}: {reason}')
    elif cmd == 'claim-batch':
        import random
        n, lst = int(sys.argv[4]), sys.argv[5]
        req = sys.argv[sys.argv.index('--require-done') + 1] if '--require-done' in sys.argv else None
        gate = Queue(root, req) if req else None
        if stop_requested(root):
            return
        cand = [l for l in Path(lst).read_text().split() if gate is None or gate.is_done(key_of(l))]
        retry = [l for l in cand if q.attempts(key_of(l)) > 0]
        fresh = [l for l in cand if q.attempts(key_of(l)) == 0]
        random.shuffle(retry)                  # retried runs are never re-batched with the same companions
        got = 0
        for line in fresh + retry:
            if q.claim(key_of(line), stream='batch'):
                print(line)
                got += 1
                if got >= n:
                    break
    else:
        raise SystemExit(f'unknown command {cmd}')


if __name__ == '__main__':
    main()
