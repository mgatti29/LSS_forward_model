#!/usr/bin/env bash
# Campaign controller heartbeat: a short 1-core job that runs one campaign_ctl.py pass and queues the next one
# CTL_EVERY seconds later, so the campaign continues without any interactive session.  It holds no node between
# passes (compute-0-13 stays free for exclusive mocks jobs).
# Singleton protection: every heartbeat job has the same name and --dependency=singleton, so Slurm runs at most one
# at a time; a new one is queued only if no other heartbeat is pending; and each pass takes the controller's flock
# lock on Lustre (cluster-wide on compute nodes), so passes from production jobs' end hooks cannot overlap either.
# run_node.sh re-seeds a heartbeat at the end of every production job if none is queued.
# Stop it: touch manifests/STOP_HEARTBEAT (or scancel -n ctl_heartbeat).
# Another campaign (CAMPAIGN_CONF): its own job name (HEARTBEAT of the configuration) and MANIFESTS/STOP_HEARTBEAT.
#
# usage: sbatch ctl_heartbeat.sh        (from Projects/des_decade_run/hypatia)
#        sbatch -J HEARTBEAT --export=ALL,CAMPAIGN_CONF=campaign_lpor_v2.conf ctl_heartbeat.sh
#SBATCH -J ctl_heartbeat
#SBATCH -p CORES40,RCIF,CORES64
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -t 00:30:00
#SBATCH --dependency=singleton
#SBATCH -o logs/ctl_heartbeat.out
#SBATCH --open-mode=append
set -u
HERE=${HERE:-/share/lustre/mgatti/lfm_opt/Projects/des_decade_run/hypatia}
cd "$HERE"
CAMPAIGN_CONF=${CAMPAIGN_CONF:-campaign.conf}
# Read CTL_EVERY from environment, then from config, then default 600
if [[ -z "${CTL_EVERY:-}" ]]; then
    _conf_every=$(/usr/bin/python3 campaign_ctl.py --conf "$CAMPAIGN_CONF" --get CTL_EVERY 2>/dev/null || true)
    EVERY=${_conf_every:-600}
else
    EVERY=$CTL_EVERY
fi
name=$(basename "$CAMPAIGN_CONF" .conf); name=${name#campaign}      # campaign.conf -> logs/ctl.log
ctl_log=logs/ctl${name}.log
man=$(/usr/bin/python3 campaign_ctl.py --conf "$CAMPAIGN_CONF" --get MANIFESTS)
hb=$(/usr/bin/python3 campaign_ctl.py --conf "$CAMPAIGN_CONF" --get HEARTBEAT)
[[ -e $man/STOP_HEARTBEAT ]] && { echo "$(date '+%F %T') STOP_HEARTBEAT present, not running"; exit 0; }
if [[ -z $(squeue -h -u "$USER" -n "$hb" -t PENDING -o %i) ]]; then
    sbatch --parsable -J "$hb" -p CORES40,RCIF,CORES64 -o "logs/$hb.out" --begin=now+"$EVERY" --export=ALL,HERE="$HERE",CAMPAIGN_CONF="$CAMPAIGN_CONF" \
        ctl_heartbeat.sh | sed "s/^/$(date '+%F %T') next heartbeat: /"
fi
timeout 1500 /usr/bin/python3 campaign_ctl.py --conf "$CAMPAIGN_CONF" --submit --quiet >> "$ctl_log" 2>&1 \
    || echo "$(date '+%F %T') controller pass failed on $(hostname -s) (see $ctl_log)"
