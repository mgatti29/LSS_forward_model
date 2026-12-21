#!/usr/bin/env python3
"""Unattended driver of the cg_aux_v1 overrun campaign (run every 30 min by scrontab; idempotent, cheap, fail-safe).

Each invocation:
  0. PAUSE: if ROOT/STOP exists, log 'paused' and exit (touch ROOT/STOP to pause, rm to resume; or scrontab -r).
  1. Sanity: manifest readable, queue directories present, squeue answers; on any inconsistency: log and do nothing.
  2. Reap stale claims of both stages (jobs no longer RUNNING) -> they become claimable again (failed attempts are retried
     by the workers themselves up to cg_queue.MAX_ATTEMPTS; exhausted runs are listed in the log line).
  3. Generation: remaining = manifest runs not DONE and not exhausted.  Keeps at most MAX_GEN_TASKS array tasks of
     cgaux_gen submitted (pending + running) and never more than ~remaining/RUNS_PER_TASK; submits the difference as one
     array (-A m5099 -q overrun, 2 h).  Skipped while the mock backlog (gen DONE, CPU not DONE) exceeds BACKLOG_TB.
  4. CPU statistics: remaining = gen-DONE runs not CPU-DONE and not exhausted; keeps <= MAX_CPU_TASKS of cgaux_mcpu
     submitted, ~remaining/RUNS_PER_CPU_TASK.
  5. Appends one status line to ROOT/cron.log; when both stages are complete, logs 'COMPLETE' and submits nothing.
Duplicates are impossible by construction (mkdir claims + verified DONE records); the caps bound the queue footprint
(MaxSubmitPU of overrun is 5000).  --dry-run: print what would be submitted, submit nothing, log with 'DRY'.
"""
import json
import math
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cg_queue                                    # noqa: E402

ROOT = Path('/pscratch/sd/m/mgatti/cosmogrid_aux/v1_campaign')
MANIFEST = HERE/'manifests'/'cg_aux_v1_tier2500.txt'
SBATCH_ARGS = ['-A', 'm5099', '-q', 'overrun']
MAX_GEN_TASKS = 400          # submitted (pending + running) generation tasks
MAX_CPU_TASKS = 40           # submitted CPU-statistics tasks
RUNS_PER_TASK = 8            # generation: pilot 2026-12-21: 2 streams x ~22 min/run, 9-min start -> ~8 runs per 2-h task
RUNS_PER_CPU_TASK = 48       # CPU statistics: pilot 8 runs per 815-s round, 7 rounds per 2-h task (~56)
BACKLOG_TB = 2.0
LOG = ROOT/'cron.log'


def log(msg):
    with open(LOG, 'a') as fh:
        fh.write(f"{time.strftime('%F %T')} {msg}\n")


def sh(cmd, timeout=120):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f'{" ".join(cmd)} -> rc {r.returncode}: {r.stderr.strip()[:300]}')
    return r.stdout


def n_tasks(name):
    out = sh(['squeue', '-h', '-r', '-u', 'mgatti', '-n', name, '-o', '%T'])
    st = out.split()
    return len(st), sum(s == 'RUNNING' for s in st)


def node_hours():
    out = sh(['sacct', '-X', '-n', '-P', '-S', '2026-12-20', '--name', 'cgaux_gen,cgaux_mcpu', '-o',
              'ElapsedRaw,NNodes,QOS'])
    tot = {}
    for l in out.splitlines():
        el, nn, qos = (l.split('|') + ['', '', ''])[:3]
        tot[qos] = tot.get(qos, 0) + int(el or 0)*int(nn or 0)/3600
    return tot


def main():
    dry = '--dry-run' in sys.argv
    tag = 'DRY ' if dry else ''
    if (ROOT/'STOP').exists():
        log(f'{tag}paused (STOP file present)')
        return
    try:
        runs = MANIFEST.read_text().split()
        keys = [cg_queue.key_of(r) for r in runs]
        if len(keys) != 2500 or len(set(keys)) != 2500:
            raise RuntimeError(f'manifest has {len(keys)} lines / {len(set(keys))} unique keys')
        qg, qc = cg_queue.Queue(ROOT, 'gen'), cg_queue.Queue(ROOT, 'cpu')
        n_gen_sub, n_gen_run = n_tasks('cgaux_gen')
        n_cpu_sub, n_cpu_run = n_tasks('cgaux_mcpu')
        reaped = 0 if dry else qg.reap() + qc.reap()
        gdone = {f.stem for f in (qg.base/'done').glob('*.json')}
        cdone = {f.stem for f in (qc.base/'done').glob('*.json')}
        if not cdone <= gdone:
            raise RuntimeError(f'{len(cdone - gdone)} runs CPU-DONE without generation DONE')
        gex = {k for k in keys if k not in gdone and qg.attempts(k) >= cg_queue.MAX_ATTEMPTS}
        cex = {k for k in keys if k in gdone and k not in cdone and qc.attempts(k) >= cg_queue.MAX_ATTEMPTS}
        gclaim = len(list((qg.base/'claims').iterdir()))
        g_rem = [k for k in keys if k not in gdone and k not in gex]
        c_rem = [k for k in keys if k in gdone and k not in cdone and k not in cex]
        sys.path.insert(0, str(HERE.parent))
        backlog = sum(_mocks_bytes(qg, k) for k in gdone - cdone)
        sub = []
        if not g_rem and not c_rem:
            nh = node_hours()
            log(f'{tag}COMPLETE gen {len(gdone)} cpu {len(cdone)} exhausted gen {sorted(gex)} cpu {sorted(cex)} '
                f'node-h {json.dumps({k: round(v, 1) for k, v in nh.items()})}')
            return
        want_g = min(MAX_GEN_TASKS, math.ceil(len(g_rem)/RUNS_PER_TASK)) - n_gen_sub
        if backlog > BACKLOG_TB*1e12:
            want_g = 0
        want_c = min(MAX_CPU_TASKS, math.ceil(len(c_rem)/RUNS_PER_CPU_TASK)) - n_cpu_sub
        for name, script, want in (('gen', 'cg_generate.sbatch', want_g), ('cpu', 'cg_measure_cpu.sbatch', want_c)):
            if want <= 0:
                continue
            cmd = ['sbatch', '--parsable'] + SBATCH_ARGS + [f'--array=0-{want - 1}', str(HERE/script), str(MANIFEST)]
            if dry:
                sub.append(f'{name}:would-submit {want}')
            else:
                jid = sh(cmd).strip()
                sub.append(f'{name}:{jid}x{want}')
        nh = node_hours()
        df = sh(['lfs', 'quota', '-u', 'mgatti', '/pscratch']).splitlines()
        used = [l.split()[1] for l in df if '/pscratch' in l]
        if not used:
            used = [df[2].split()[0]] if len(df) > 2 else ['?']
        log(f'{tag}gen done {len(gdone)}/2500 claimed {gclaim} exhausted {len(gex)} tasks {n_gen_sub} (run {n_gen_run}) | '
            f'cpu done {len(cdone)} exhausted {len(cex)} tasks {n_cpu_sub} (run {n_cpu_run}) | backlog '
            f'{backlog/1e12:.2f} TB | reaped {reaped} | submitted {sub or "-"} | node-h '
            f'{json.dumps({k: round(v, 1) for k, v in nh.items()})} | pscratch used {used[0]} kB'
            + (f' | EXHAUSTED gen {sorted(gex)[:10]} cpu {sorted(cex)[:10]}' if gex or cex else ''))
    except Exception as e:
        log(f'{tag}ERROR (stopped here; submitted so far: see squeue): {type(e).__name__}: {e} | {traceback.format_exc().splitlines()[-2:]}')


def _mocks_bytes(q, k):
    try:
        return json.loads((q.base/'done'/f'{k}.json').read_text())['sizes']['mocks']
    except Exception:
        return 1.3e9


if __name__ == '__main__':
    main()
