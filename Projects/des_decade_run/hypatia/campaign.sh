#!/usr/bin/env bash
# Submit a manifest as chunks of CHUNK simulations; each chunk is a chain of three single-node jobs
# prep -> baryons -> mocks (afterany), run_node.sh choosing workers/processes from the partition it lands on.
# Each job may run on any partition of PARTS (comma list, Slurm takes the first free one).
#
# usage: campaign.sh MANIFEST CHUNK        (manifests from make_manifest.py; job logs in hypatia/logs)
#   env: PARTS (default CORES64,CORES40,RCIF), PARTS_prep / PARTS_baryons / PARTS_mocks (per stage),
#        STAGES (default "prep baryons mocks"), SAVE_EXTRA (validation subsets), DRY=1 (print, submit nothing),
#        TIME (default 2-00:00:00), CHUNKS="FIRST LAST" (chunk numbers to submit, default all), plus the run_node.sh variables (exported to the jobs)
# CHUNK: the mocks stage of an LCDM simulation (halo + NLA) takes ~1.9 node-h on CORES40, so 16 simulations fit the
# 2-day limit with margin; a job cut by the limit is resumed by resubmitting its chunk (finished stages and mocks
# are skipped).  Models are chosen per simulation (--models auto: halo + NLA for LCDM, halo only otherwise).
set -euo pipefail
manifest=$(realpath "${1:?usage: campaign.sh MANIFEST CHUNK}")
chunk=${2:?usage: campaign.sh MANIFEST CHUNK}
name=$(basename "$manifest" .txt)                 # runsW
suite=${name#runs}
cls=$(basename "$(dirname "$manifest")")          # lcdm
here=$(cd "$(dirname "$0")" && pwd)
export LFM=${LFM:-$(cd "$here/../../.." && pwd)}  # the checkout holding this script (jobs run a spool copy)
cd "$here"
dir=$(dirname "$manifest")/chunks; mkdir -p "$dir" logs
split -d -a 3 -l "$chunk" --additional-suffix=.txt "$manifest" "$dir/${name}_"
read -r first last <<< "${CHUNKS:-0 999}"
for c in "$dir/${name}"_[0-9][0-9][0-9].txt; do
    n=$(basename "$c" .txt); n=$((10#${n##*_}))
    (( n >= first && n <= last )) || continue
    dep=()
    stages=(${STAGES:-prep baryons mocks})
    case ${stages[0]} in baryons) before=p ;; mocks) before=b ;; *) before= ;; esac
    if [[ -n $before ]]; then   # chain after this chunk's queued or running job of the previous stage, if any
        prev=$(squeue -h -u "$USER" -n "${cls}_${before}_$(basename "$c" .txt)" -o %i | head -1)
        [[ -n $prev ]] && dep=(--dependency=afterany:$prev)
    fi
    for stage in "${stages[@]}"; do
        pv=PARTS_$stage; parts=${!pv:-${PARTS:-CORES64,CORES40,RCIF}}
        cmd=(sbatch --parsable -p "$parts" --exclusive --mem=0 -t "${TIME:-2-00:00:00}" ${dep[@]+"${dep[@]}"}
             -J "${cls}_${stage:0:1}_$(basename "$c" .txt)" --export=ALL,STAGE=$stage,CLASS=$cls run_node.sh "$suite" "$c")
        if [[ -n "${DRY:-}" ]]; then echo "${cmd[*]}"; jid=DRY; else jid=$("${cmd[@]}"); fi
        echo "$(basename "$c") $stage $jid"
        dep=(--dependency=afterany:$jid)   # afterany: a failed simulation must not block the others (each stage skips done ones and refuses missing inputs)
    done
done
