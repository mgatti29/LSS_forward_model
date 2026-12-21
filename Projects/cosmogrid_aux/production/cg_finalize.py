#!/usr/bin/env python3
"""Decide, per simulation, whether its mocks may be deleted (cg_aux_v1 campaign bookkeeping).

  cg_finalize.py cpu ROOT --sims MOCK_DIR ... --workers-ok {0,1} [--keep-mocks]
      after the CPU measurement of a node: a simulation is CPU-complete if every measure worker of the node exited 0
      and cg_verify_stats cpu passes.  Complete: delete its mocks (default) or, with --keep-mocks, append it to
      ROOT/gpu_queue.txt (mocks kept for the GPU pass).  Incomplete: keep the mocks, append to
      ROOT/incomplete_cpu.txt with the reason.
  cg_finalize.py gpu ROOT --sims MOCK_DIR ... --workers-ok {0,1} [--i3pcf-rots 0 1 2 3]
      after a GPU pass: delete the mocks only if the GPU workers exited 0 and BOTH cg_verify_stats cpu and gpu pass;
      record the simulation in ROOT/gpu_done.txt; otherwise keep the mocks and append to ROOT/incomplete_gpu.txt.
Deleted: mock_noia_b0_r*_*.npy only; never deleted: delta_b_1024_0.npy, kappa_cmb_2048_*.npy,
halo lightcone, metadata, nuisance/baryon/SC draws, stats.
Every decision is appended to ROOT/finalize_log.txt.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable


def verify(kind, stats_dir, extra=()):
    r = subprocess.run([PY, str(HERE/'cg_verify_stats.py'), kind, str(stats_dir), *extra], capture_output=True,
                       text=True)
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def delete_mocks(sim):
    n = 0
    # only the (re-creatable) mocks; delta_b_1024_0.npy and kappa_cmb_2048_*.npy are permanent products (user
    # decision 2026-12-20) and are never deleted here
    for pat in ('mock_noia_b0_r*_*.npy',):
        for f in sim.glob(pat):
            f.unlink()
            n += 1
    return n


def append(path, line):
    with open(path, 'a') as fh:
        fh.write(line + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('cpu', 'gpu'))
    ap.add_argument('root', type=Path)
    ap.add_argument('--sims', nargs='+', type=Path, required=True)
    ap.add_argument('--workers-ok', type=int, choices=(0, 1), required=True)
    ap.add_argument('--keep-mocks', action='store_true')
    ap.add_argument('--i3pcf-rots', nargs='+', default=['0', '1', '2', '3'])
    args = ap.parse_args()
    log = args.root/'finalize_log.txt'
    stamp = time.strftime('%Y-%m-%d %H:%M:%S')
    bad = 0
    for sim in args.sims:
        rel = f'{sim.parent.name}/{sim.name}'                  # measure_* write <out>/<cosmo>/<run>/
        ok_cpu, msg_cpu = verify('cpu', args.root/'stats_cpu'/rel)
        if args.stage == 'cpu':
            ok = bool(args.workers_ok) and ok_cpu
            why = msg_cpu if not ok_cpu else ('a measure worker exited non-zero' if not args.workers_ok else '')
            if not ok:
                append(args.root/'incomplete_cpu.txt', f'{stamp} {sim} {why}')
                action = 'kept (incomplete)'
                bad += 1
            elif args.keep_mocks:
                append(args.root/'gpu_queue.txt', str(sim))
                action = 'kept for GPU pass (queued)'
            else:
                action = f'deleted {delete_mocks(sim)} files'
        else:
            ok_gpu, msg_gpu = verify('gpu', args.root/'stats_gpu'/rel, ['--i3pcf-rots', *args.i3pcf_rots])
            ok = bool(args.workers_ok) and ok_cpu and ok_gpu
            if not ok:
                why = '; '.join(m for o, m in ((ok_cpu, msg_cpu), (ok_gpu, msg_gpu)) if not o) or \
                      'a GPU worker exited non-zero'
                append(args.root/'incomplete_gpu.txt', f'{stamp} {sim} {why}')
                action = 'kept (incomplete)'
                bad += 1
            else:
                append(args.root/'gpu_done.txt', str(sim))
                action = f'deleted {delete_mocks(sim)} files'
        append(log, f'{stamp} {args.stage} {sim} {action}')
        print(f'{args.stage} {sim}: {action}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
