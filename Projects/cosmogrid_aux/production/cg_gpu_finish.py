#!/usr/bin/env python3
"""Close the GPU claims of one cg_gpu_pass.sh batch (cg_aux_v1 stage 2b, NOT yet launched): for each run, DONE only if
all GPU workers exited 0 AND both the CPU statistics (cg_verify_stats cpu) and the GPU statistics (cg_verify_stats gpu,
dST + i3PCF, 4 rotations, all finite, frozen config_hash) verify; only then are its 16 mock files deleted
(mock_noia_b0_r*_*.npy; delta_b, kappa_CMB, halo lightcone, draws and statistics are never deleted).  Otherwise a
failed attempt, mocks kept.
usage: cg_gpu_finish.py ROOT WORKERS_OK RUN [RUN ...]
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cg_queue                                    # noqa: E402
import cg_verify_stats                             # noqa: E402


def main():
    root, ok, runs = Path(sys.argv[1]), sys.argv[2] == '1', sys.argv[3:]
    q = cg_queue.Queue(root, 'gpu')
    rc = 0
    for run in runs:
        k = cg_queue.key_of(run)
        rel = Path(run.split('/raw/', 1)[1])
        tail = Path(rel.parent.name)/rel.name
        bad = cg_verify_stats.problems('cpu', root/'stats_cpu'/tail) + cg_verify_stats.problems('gpu', root/'stats_gpu'/tail)
        if bad and not ok:                 # only runs whose statistics fail are charged (no batch poisoning)
            bad = ['a GPU worker of the batch exited non-zero'] + bad
        if bad:
            q.mark_failed(k, '; '.join(bad[:10]))
            rc = 1
            print(f'FAILED {k} (mocks kept): {bad[:3]}')
            continue
        mocks = sorted((root/'mocks'/rel).glob('mock_noia_b0_r*_*.npy'))
        freed = sum(f.stat().st_size for f in mocks)
        if not q.mark_done(k, dict(run=run, finished=time.strftime('%F %T'), mocks_deleted=len(mocks),
                                   bytes_freed=freed)):
            print(f'NOT DONE {k}: claim no longer ours (mocks kept)')
            continue
        for f in mocks:
            f.unlink()
        print(f'DONE {k}: deleted {len(mocks)} mocks ({freed/1e9:.2f} GB)')
    sys.exit(rc)


if __name__ == '__main__':
    main()
