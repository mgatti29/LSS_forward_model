#!/usr/bin/env python3
"""Unattended driver of the cg_aux_v1 tSZ stage (cg_tsz_v1); run every 30 min by its OWN scrontab line, offset from
the generation cron.  PREPARED, NOT INSTALLED (awaiting audit and user go-ahead).  Idempotent, cheap, fail-safe.

It never touches the generation stage: it reads ROOT/queue/gen/done (gate) and manages only ROOT/queue/tsz,
cgaux_tsz jobs and ROOT/STOP_TSZ.  Each invocation:
  0. PAUSE: ROOT/STOP (campaign) or ROOT/STOP_TSZ present -> log 'paused', exit.
  1. Sanity: manifest (2500 unique keys for the tier manifest), queue dirs, squeue answers; tsz DONE subset of gen DONE.
  2. Reap stale tsz claims (jobs no longer RUNNING).
  3. Circuit breakers -> create ROOT/STOP_TSZ (never the campaign STOP), log ERROR, submit nothing:
     > MAX_EXHAUSTED exhausted runs; >= MAX_FAIL_PER_HOUR failed attempts in the last hour; a DONE record of the last
     2 h whose wrapper hash != ROOT/tsz_code_sha.txt or painter commit != the pinned commit.
  4. remaining = gen DONE, tsz not DONE, not exhausted; keeps <= MAX_TASKS cgaux_tsz tasks submitted and never more than
     ceil(remaining / RUNS_PER_TASK); submits the difference as one array (-A m5099 -q overrun, 2 h, exclusive).
  5. One status line in ROOT/tsz_cron.log; 'COMPLETE' when all 2500 are tSZ-DONE.
--dry-run: print what would be submitted, submit nothing, log with 'DRY'.
"""
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent/'production'))
import cg_queue                                                                   # noqa: E402  (read-only import)
import cg_tsz_core as core                                                        # noqa: E402

ROOT = core.ROOT
MANIFEST = Path(os.environ.get('CG_MANIFEST', HERE.parent/'production'/'manifests'/'cg_aux_v1_tier2500.txt'))
SBATCH_ARGS = ['-A', 'm5099', '-q', 'overrun']
SCRIPT = HERE/'cg_tsz.sbatch'
JOBNAME = 'cgaux_tsz'
MAX_TASKS = 25               # submitted (pending + running) tSZ tasks
RUNS_PER_TASK = 40           # 2 streams x ~190 s/run steady state (pilot 2026-12-21: ~70 per 2-h task) with margin
MAX_EXHAUSTED = 10
MAX_FAIL_PER_HOUR = 6
FROZEN_SHA = ROOT/'tsz_code_sha.txt'   # written at release: cg_tsz_core.wrapper_sha()
LOG = ROOT/'tsz_cron.log'


def log(msg):
    with open(LOG, 'a') as fh:
        fh.write(f"{time.strftime('%F %T')} {msg}\n")


def sh(cmd, timeout=120):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f'{" ".join(cmd)} -> rc {r.returncode}: {r.stderr.strip()[:300]}')
    return r.stdout


def n_tasks(name):
    st = sh(['squeue', '-h', '-r', '-u', 'mgatti', '-n', name, '-o', '%T']).split()
    return len(st), sum(s == 'RUNNING' for s in st)


def main():
    dry = '--dry-run' in sys.argv
    tag = 'DRY ' if dry else ''
    if (ROOT/'STOP').exists() or (ROOT/core.STOP_TSZ).exists():
        log(f'{tag}paused ({"STOP" if (ROOT/"STOP").exists() else core.STOP_TSZ} present)')
        return
    try:
        keys = [cg_queue.key_of(r) for r in MANIFEST.read_text().split()]
        if not keys or len(set(keys)) != len(keys) or (MANIFEST.name == 'cg_aux_v1_tier2500.txt' and len(keys) != 2500):
            raise RuntimeError(f'manifest has {len(keys)} lines / {len(set(keys))} unique keys')
        if not (ROOT/'queue'/'gen'/'done').is_dir():
            raise RuntimeError('generation queue missing')
        qt = cg_queue.Queue(ROOT, core.STAGE)
        n_sub, n_run = n_tasks(JOBNAME)
        reaped = 0 if dry else qt.reap()
        gdone = {f.stem for f in (ROOT/'queue'/'gen'/'done').glob('*.json')}
        tdone = {f.stem for f in (qt.base/'done').glob('*.json')}
        if not tdone <= gdone:
            raise RuntimeError(f'{len(tdone - gdone)} runs tSZ-DONE without generation DONE')
        trip, now, recent = [], time.time(), 0
        for f in (qt.base/'failed').glob('*.json'):
            try:
                for a in json.loads(f.read_text())['attempts']:
                    if now - time.mktime(time.strptime(a['time'], '%Y-%m-%d %H:%M:%S')) < 3600:
                        recent += 1
            except Exception:
                pass
        if recent >= MAX_FAIL_PER_HOUR:
            trip.append(f'{recent} failed tSZ attempts in the last hour')
        frozen = FROZEN_SHA.read_text().strip() if FROZEN_SHA.exists() else None
        if frozen is None:
            trip.append(f'{FROZEN_SHA} missing (release step not done)')
        drift = []
        for f in (qt.base/'done').glob('*.json'):
            if now - f.stat().st_mtime > 7200:
                continue
            try:
                r = json.loads(f.read_text())
                if r.get('wrapper_sha') != frozen:
                    drift.append(f'{f.stem}: wrapper {r.get("wrapper_sha")} != {frozen}')
                if r.get('painter_commit') != core.PAINTER_COMMIT:
                    drift.append(f'{f.stem}: painter {r.get("painter_commit")}')
            except Exception as e:
                drift.append(f'{f.stem}: unreadable ({e})')
        if drift:
            trip.append(f'code drift: {drift[:3]}')
        tex = {k for k in keys if k in gdone and k not in tdone and qt.attempts(k) >= cg_queue.MAX_ATTEMPTS}
        if len(tex) > MAX_EXHAUSTED:
            trip.append(f'{len(tex)} exhausted tSZ runs > {MAX_EXHAUSTED}')
        if trip:
            if not dry:
                (ROOT/core.STOP_TSZ).touch()
            log(f'{tag}ERROR circuit breaker -> {core.STOP_TSZ} created, nothing submitted: {"; ".join(trip)}')
            return
        rem = [k for k in keys if k in gdone and k not in tdone and k not in tex]
        if len(tdone & set(keys)) == len(keys):
            log(f'{tag}COMPLETE tsz {len(tdone)}/{len(keys)}')
            return
        want = min(MAX_TASKS, math.ceil(len(rem)/RUNS_PER_TASK)) - n_sub
        sub = '-'
        if want > 0:
            cmd = ['sbatch', '--parsable'] + SBATCH_ARGS + [f'--array=0-{want - 1}', str(SCRIPT), str(MANIFEST)]
            sub = f'would-submit {want}' if dry else f'{sh(cmd).strip()}x{want}'
        nclaim = len([d for d in (qt.base/'claims').iterdir() if not d.name.startswith('.rm_')])
        log(f'{tag}tsz done {len(tdone)}/{len(keys)} (gen done {len(gdone)}) remaining {len(rem)} claimed {nclaim} '
            f'exhausted {len(tex)} tasks {n_sub} (run {n_run}) | reaped {reaped} | submitted {sub}'
            + (f' | EXHAUSTED {sorted(tex)[:10]}' if tex else ''))
    except Exception as e:
        log(f'{tag}ERROR (nothing more done): {type(e).__name__}: {e} | {traceback.format_exc().splitlines()[-2:]}')


if __name__ == '__main__':
    main()
