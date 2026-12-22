# Workers per node by partition, stage and cosmology class, read by run_node.sh when a job STARTS (queued jobs
# pick up changes; run_node.sh itself is copied at submission).  Node memory bounds them: there is no memory cgroup
# on Hypatia, so an over-subscribed node fails a simulation (MemoryError, or a worker killed by the OOM killer).
# Measured 2026-12-01/03, float32 fields + numerators + outputs, full workload (2 draws x 4 rotations, 4 samples):
#   prep (I/O bound): CORES40 3 (638 s per sim), RCIF 3 (788 s), CORES64 3-4 (728 s), SMP 5 (370 s)
#   baryons: CORES40 2 peaked at 298 of 315 GB and failed for some cosmologies (MemoryError, 2026-12-03) -> 1;
#            RCIF 2 (298 of 376 GB); CORES64 3 (388 of 503 GB); SMP compute-0-12 cannot (no AVX-512: ducc0, kappa_CMB)
#   mocks, halo + NLA (LCDM): CORES40 / RCIF 3 (246 GB; 4 saturates 40 cores), CORES64 6 (443 of 503 GB, 2433 s per sim; 5: 360 GB, 2657 s)
#   mocks, halo only (wCDM, w0waCDM): CORES40 / RCIF 3 (4 gives no gain: 4528 vs 4481 s per sim), CORES64 6
#            (419 GB, 2255 s per sim)
#   SMP mocks, halo + NLA: compute-0-12 12 (918 of 1511 GB, 2179 s per sim, 39 of 60 cores busy; 16 under test),
#            compute-0-13 18 (1383 of 1511 GB, 1424 s per sim, 59 of 80 cores busy)
# usage: workers_for PARTITION STAGE CLASS   (CLASS: lcdm | wcdm | w0wacdm; prints the number of workers)
workers_for() {
    local part=$1 stage=$2 cls=${3:-lcdm}
    case "$part:$stage" in
        CORES64:prep)    echo 4 ;;
        CORES64:baryons) echo 3 ;;
        CORES64:mocks)   # 6 needs ~445 GB: 5 on the reduced-memory node (compute-0-31, 440 GB)
                         (( $(awk '/MemTotal/ {print int($2/1048576)}' /proc/meminfo) >= 480 )) && echo 6 || echo 5 ;;
        RCIF:baryons)    echo 2 ;;
        SMP:prep)        echo 5 ;;
        SMP:baryons)     echo 5 ;;
        SMP:mocks)       # compute-0-13 (80 cores): 18; compute-0-12 (60 cores): 16 (2,010 s/sim vs 2,179 at 12; 956 GB)
                         (( $(nproc --all) >= 80 )) && echo 18 || echo 16 ;;
        CORES64:tsz)     echo 4 ;;
        SMP:tsz)         echo 8 ;;
        *:tsz)           echo 3 ;;
        *:prep)          echo 3 ;;
        *:baryons)       echo 1 ;;
        *:mocks)         echo 3 ;;
    esac
}
