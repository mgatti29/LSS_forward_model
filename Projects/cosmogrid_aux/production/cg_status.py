#!/usr/bin/env python3
"""Status of the cg_aux_v1 overrun campaign.
usage: cg_status.py [ROOT] [--manifest M] [--failures]
Prints per stage (gen, cpu): done / claimed (live vs stale) / failed (attempts, exhausted) / remaining; throughput
(runs/h over the last 6 h and since start, from done records); node-hours of the campaign jobs (sacct, jobs named
cgaux_*); scratch footprint (sum of per-run sizes in the done records, so no file-system traversal) and the
projection to the full manifest; preemption count (jobs ending PREEMPTED); the failure list.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cg_queue                                    # noqa: E402


def load(d):
    out = {}
    for f in Path(d).glob('*.json'):
        try:
            out[f.stem] = json.loads(f.read_text())
        except Exception:
            pass
    return out


def sacct(since='2026-12-20'):
    r = subprocess.run(['sacct', '-X', '-n', '-P', '-S', since, '--name', 'cgaux_gen,cgaux_mcpu',
                        '-o', 'JobID,JobName,State,ElapsedRaw,NNodes'], capture_output=True, text=True, timeout=120)
    rows = [l.split('|') for l in r.stdout.splitlines() if l.strip()]
    res = {}
    for jid, name, state, el, nn in rows:
        d = res.setdefault(name, dict(node_h=0.0, states={}))
        d['node_h'] += int(el or 0)*int(nn or 0)/3600
        st = state.split()[0]
        d['states'][st] = d['states'].get(st, 0) + 1
    return res


def main():
    argv = sys.argv[1:]
    args = [a for i, a in enumerate(argv) if not a.startswith('--') and (i == 0 or argv[i - 1] != '--manifest')]
    root = Path(args[0] if args else '/pscratch/sd/m/mgatti/cosmogrid_aux/v1_campaign')
    man = Path(sys.argv[sys.argv.index('--manifest') + 1]) if '--manifest' in sys.argv else \
        HERE/'manifests'/'cg_aux_v1_tier2500.txt'
    keys = [cg_queue.key_of(l) for l in man.read_text().split()]
    print(f'campaign {root}   manifest {man.name} ({len(keys)} runs)   {time.strftime("%F %T")}')
    acc = sacct()
    for stage in ('gen', 'cpu'):
        base = root/'queue'/stage
        if not base.exists():
            print(f'[{stage}] not started')
            continue
        done, failed = load(base/'done'), load(base/'failed')
        q = cg_queue.Queue(root, stage)
        own = q.owners()
        jobs = sorted({str(o.get('job')) for o in own.values() if o.get('job')})
        running = set()
        if jobs:
            r = subprocess.run(['squeue', '-h', '-o', '%A %T', '-j', ','.join(jobs)], capture_output=True, text=True)
            running = {l.split()[0] for l in r.stdout.splitlines() if l.split()[1:] == ['RUNNING']}
        live = sum(str(o.get('job')) in running for o in own.values())
        exhausted = [k for k, v in failed.items() if len(v['attempts']) >= cg_queue.MAX_ATTEMPTS and k not in done]
        retry = [k for k in failed if k not in done and k not in exhausted]
        n_done = sum(k in done for k in keys)
        print(f'[{stage}] done {n_done}/{len(keys)}  claimed {len(own)} (live {live}, stale {len(own) - live})  '
              f'failed: retryable {len(retry)}, exhausted {len(exhausted)}  remaining {len(keys) - n_done}')
        if any('finished' in v for v in done.values()):
            ts = sorted(time.mktime(time.strptime(v['finished'], '%Y-%m-%d %H:%M:%S')) for v in done.values() if 'finished' in v)
            now = time.time()
            last6 = sum(t > now - 6*3600 for t in ts)
            span = max(ts[-1] - ts[0], 1)/3600
            print(f'    throughput: {last6/6:.1f} runs/h (last 6 h), {len(ts)/span:.1f} runs/h since first done')
        if stage == 'gen' and done:
            walls = [v['wall_s'] for v in done.values()]
            tot = {}
            for v in done.values():
                for g, b in v['sizes'].items():
                    tot[g] = tot.get(g, 0) + b
            per = sum(tot.values())/len(done)
            print(f'    wall per run: median {sorted(walls)[len(walls)//2]/60:.1f} min (range '
                  f'{min(walls)/60:.1f}-{max(walls)/60:.1f})')
            print('    scratch (done runs): ' + ', '.join(f'{g} {b/1e9:.1f} GB' for g, b in tot.items())
                  + f'; {per/1e9:.2f} GB/run -> {per*len(keys)/1e12:.1f} TB for the manifest')
            kept = (tot['delta_b'] + tot['kappa_cmb'] + tot['halo_lightcone'])/len(done)
            print(f'    permanent products {kept/1e9:.2f} GB/run -> {kept*len(keys)/1e12:.1f} TB (location pending)')
        if stage == 'cpu' and done:
            b = sum(v.get('bytes', 0) for v in done.values() if 'finished' in v)
            print(f'    stats {b/1e9:.2f} GB')
        name = {'gen': 'cgaux_gen', 'cpu': 'cgaux_mcpu'}[stage]
        if name in acc:
            a = acc[name]
            print(f'    node-hours {a["node_h"]:.2f}' + (f' ({a["node_h"]/max(n_done, 1):.3f}/run)' if n_done else '')
                  + f'; job states {a["states"]}')
        if '--failures' in sys.argv or len(failed) <= 20:
            for k, v in sorted(failed.items()):
                tag = 'DONE-after-retry' if k in done else ('EXHAUSTED' if k in exhausted else 'retry')
                print(f'    fail {k} [{tag}] x{len(v["attempts"])}: {v["attempts"][-1]["reason"][:160]}')
    wd = root/'logs'/'watchdog.log'
    if wd.exists():
        print(f'watchdog kills: {len(wd.read_text().splitlines())}')
    r = subprocess.run(['lfs', 'quota', '-h', '-u', 'mgatti', '/pscratch'], capture_output=True, text=True)
    line = [l for l in r.stdout.splitlines() if '/pscratch' in l]
    if line:
        print('pscratch quota: ' + ' '.join(line[0].split()[1:4]))


if __name__ == '__main__':
    main()
