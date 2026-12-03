#!/usr/bin/env bash
# Campaign controller heartbeat: a 1-core job that runs a campaign_ctl.py pass every CTL_EVERY seconds, so the
# campaign continues without any interactive session.  At start it queues its successor (afterany on itself), so
# the heartbeat survives its time limit, a crash or a node failure; only one successor is ever queued.
# Passes must run on compute nodes: there /share/lustre is Lustre mounted with flock, so the controller's lock is
# cluster-wide; the login node sees an NFS re-export whose locks are not shared with the compute nodes.
# Placed on SMP compute-0-13, which production does not use (1 of 80 cores, no exclusive node held).
# Stop it: touch manifests/STOP_HEARTBEAT (or scancel the ctl_heartbeat jobs).
#
# usage: sbatch ctl_heartbeat.sh        (from Projects/des_decade_run/hypatia)
#SBATCH -J ctl_heartbeat
#SBATCH -p SMP
#SBATCH -w compute-0-13
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -t 2-00:00:00
#SBATCH -o logs/%x_%j.out
set -u
HERE=${HERE:-/share/lustre/mgatti/lfm_opt/Projects/des_decade_run/hypatia}
cd "$HERE"
EVERY=${CTL_EVERY:-1800}
[[ -e manifests/STOP_HEARTBEAT ]] && { echo "STOP_HEARTBEAT present, not running"; exit 0; }
# successor: only if no other heartbeat is queued
if [[ -z $(squeue -h -u "$USER" -n ctl_heartbeat -t PENDING -o %i) ]]; then
    sbatch --parsable --dependency=afterany:"$SLURM_JOB_ID" --export=ALL,HERE="$HERE" ctl_heartbeat.sh \
        | sed 's/^/successor queued: /'
fi
end=$(( $(date +%s) + 47 * 3600 ))
while (( $(date +%s) < end )); do
    [[ -e manifests/STOP_HEARTBEAT ]] && { echo "$(date '+%F %T') STOP_HEARTBEAT: exiting"; exit 0; }
    timeout 1500 /usr/bin/python3 campaign_ctl.py --submit --quiet >> logs/ctl.log 2>&1 \
        || echo "$(date '+%F %T') controller pass failed (see logs/ctl.log)"
    sleep "$EVERY"
done
