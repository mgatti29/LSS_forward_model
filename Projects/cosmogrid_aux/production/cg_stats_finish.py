#!/usr/bin/env python3
"""Close the CPU-statistics claims of one batch (cg_measure_cpu.sbatch): DONE only if every measure worker of the
batch exited 0 (or not: a worker failure is charged only to runs whose statistics fail verification) and
cg_verify_stats finds 4 rotations x 4 samples x 6 statistics, all finite, with the frozen
config_hash; otherwise a failed attempt (the stats directory is wiped by the next claimer).
usage: cg_stats_finish.py ROOT WORKERS_OK RUN [RUN ...]     (RUN = manifest line, .../raw/grid/<cosmo>/run_0)
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cg_queue                                    # noqa: E402
import cg_verify_stats                             # noqa: E402


def main():
    root, ok, runs = Path(sys.argv[1]), sys.argv[2] == '1', sys.argv[3:]
    q = cg_queue.Queue(root, 'cpu')
    bad_any = 0
    for run in runs:
        k = cg_queue.key_of(run)
        rel = run.split('/raw/', 1)[1]
        sd = root/'stats_cpu'/Path(rel).parent.name/Path(rel).name
        bad = cg_verify_stats.problems('cpu', sd)
        if bad and not ok:                 # only runs whose statistics fail are charged (no batch poisoning)
            bad = ['a measure worker of the batch exited non-zero'] + bad
        if bad:
            if not q.mark_failed(k, '; '.join(bad[:10])):
                print(f'(claim of {k} no longer ours: attempt not recorded)')
            bad_any += 1
            print(f'FAILED {k}: {bad[:3]}')
        else:
            ok_done = q.mark_done(k, dict(run=run, stats=str(sd), finished=time.strftime('%F %T'),
                                          bytes=sum(f.stat().st_size for f in sd.glob('*.npz'))))
            print(f'DONE {k}' if ok_done else f'NOT DONE {k}: claim no longer ours')
    sys.exit(1 if bad_any else 0)


if __name__ == '__main__':
    main()
