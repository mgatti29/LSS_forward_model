#!/bin/bash
# Memory monitor: logs used GB every 60s until the target job finishes
# Usage: srun --overlap --jobid <jobid> bash mem_monitor.sh <jobid> <outfile>
JOB=${1:?usage: mem_monitor.sh JOBID OUTFILE}
OUT=${2:?usage: mem_monitor.sh JOBID OUTFILE}
while squeue -j "$JOB" --noheader 2>/dev/null | grep -q .; do
    free -g | awk -v t="$(date +%T)" 'NR==2{print t, $3}'
    sleep 60
done >> "$OUT"
