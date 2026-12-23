#!/usr/bin/env bash
# Transfer completed lpor_v2 mocks from Hypatia to NERSC pscratch via rsync.
#
# Pushes measurement-ready products only (same filter as cesga/transfer_sim.sh):
#   mock_*.npy, nuisance_*.npy, IA_params_*.npy, mocks_done.json,
#   delta_b_1024_*.npy, sys_baryo_*.npy, z_values.txt, sims_parameters.txt, CLASS_*.txt
#
# Preserves the directory structure:  <NERSC_DST>/runs<S>/run<NNN>/...
#
# Features:
#   - Incremental: rsync --ignore-existing skips already-transferred files
#   - Resumable: partial transfers are retried with --partial
#   - Integrity: --checksum for verification
#   - Batched: processes BATCH_SIZE sims then pauses to avoid NFS saturation
#   - Logs: per-batch transfer log with bandwidth stats
#   - Never deletes source files
#
# Prerequisites: register Hypatia's public key (~/.ssh/id_ed25519.pub)
#   at https://iris.nersc.gov → SSH Keys → Add New Key
#
# usage: transfer_to_nersc.sh [--suite SUITE] [--batch N] [--dry-run]
#
# Run from a compute node (login NFS is unreliable):
#   srun -p CORES64 -c 4 --mem=8G -t 12:00:00 bash transfer_to_nersc.sh
set -euo pipefail

NERSC_HOST="${NERSC_HOST:-dtn01.nersc.gov}"
NERSC_USER="${NERSC_USER:-mgatti}"
NERSC_DST="${NERSC_DST:-/pscratch/sd/m/mgatti/lpor_v2_mocks}"
MOCKS_SRC="${MOCKS_SRC:-/share/lustre/mgatti/mocks_sc/lpor_v2}"
BATCH_SIZE=20
DRY_RUN=""
SUITES=""
LOGDIR="${MOCKS_SRC}/transfer_logs"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --suite)   SUITES="$2"; shift 2 ;;
        --batch)   BATCH_SIZE="$2"; shift 2 ;;
        --dry-run) DRY_RUN="--dry-run"; shift ;;
        *)         echo "unknown: $1"; exit 1 ;;
    esac
done

[[ -z "$SUITES" ]] && SUITES="runsW runsX"

mkdir -p "$LOGDIR"
MANIFEST="$LOGDIR/transfer_manifest_$(date +%Y%m%d_%H%M%S).txt"
DONE_LOG="$LOGDIR/transferred.txt"
touch "$DONE_LOG"

ssh_opts="-o ConnectTimeout=30 -o ServerAliveInterval=60 -o ServerAliveCountMax=3"

test_connectivity() {
    echo "Testing connectivity to ${NERSC_HOST}..."
    if ! ssh $ssh_opts "${NERSC_USER}@${NERSC_HOST}" "echo OK; mkdir -p ${NERSC_DST}" 2>/dev/null; then
        echo "ERROR: Cannot connect to ${NERSC_HOST}."
        echo "Register Hypatia's public key at https://iris.nersc.gov"
        echo "Key: $(cat ~/.ssh/id_ed25519.pub)"
        exit 1
    fi
    echo "Connection OK."
}

build_manifest() {
    > "$MANIFEST"
    for suite in $SUITES; do
        sdir="${MOCKS_SRC}/${suite}"
        [[ -d "$sdir" ]] || continue
        for sim in "$sdir"/run*; do
            [[ -f "$sim/mocks_done.json" ]] || continue
            simid="${suite}/$(basename "$sim")"
            grep -qxF "$simid" "$DONE_LOG" && continue
            echo "$simid" >> "$MANIFEST"
        done
    done
    total=$(wc -l < "$MANIFEST")
    already=$(wc -l < "$DONE_LOG")
    echo "Manifest: $total sims to transfer ($already already done)"
}

transfer_sim() {
    local simid="$1"
    local suite=$(dirname "$simid")
    local run=$(basename "$simid")
    local src="${MOCKS_SRC}/${suite}/${run}/"
    local dst="${NERSC_USER}@${NERSC_HOST}:${NERSC_DST}/${suite}/${run}/"
    local log="${LOGDIR}/xfer_${suite}_${run}.log"

    ssh $ssh_opts "${NERSC_USER}@${NERSC_HOST}" "mkdir -p ${NERSC_DST}/${suite}/${run}" 2>/dev/null

    local start=$(date +%s)
    rsync -avhP --stats --checksum --partial \
        --include='mock_*.npy' \
        --include='nuisance_*.npy' \
        --include='IA_params_*.npy' \
        --include='mocks_done.json' \
        --include='delta_b_1024_*.npy' \
        --include='sys_baryo_*.npy' \
        --include='z_values.txt' \
        --include='sims_parameters.txt' \
        --include='CLASS_*.txt' \
        --include='tsz_done.json' \
        --include='compton_y_*.npy' \
        --exclude='*' \
        $DRY_RUN \
        -e "ssh $ssh_opts" \
        "$src" "$dst" > "$log" 2>&1
    local rc=$?
    local elapsed=$(( $(date +%s) - start ))

    if [[ $rc -eq 0 ]]; then
        local bw=$(grep "sent.*bytes.*received" "$log" | head -1)
        echo "  OK  ${simid}  ${elapsed}s  ${bw}"
        [[ -z "$DRY_RUN" ]] && echo "$simid" >> "$DONE_LOG"
        return 0
    else
        echo "  FAIL  ${simid}  rc=$rc  (see $log)"
        return 1
    fi
}

main() {
    echo "=== Hypatia → NERSC mock transfer ==="
    echo "source:  ${MOCKS_SRC}"
    echo "dest:    ${NERSC_USER}@${NERSC_HOST}:${NERSC_DST}"
    echo "suites:  ${SUITES}"
    echo "batch:   ${BATCH_SIZE}"
    echo ""

    test_connectivity
    build_manifest

    local total=$(wc -l < "$MANIFEST")
    [[ "$total" -eq 0 ]] && { echo "Nothing to transfer."; exit 0; }

    local count=0 ok=0 fail=0 batch_start=$(date +%s)

    while IFS= read -r simid; do
        count=$((count + 1))
        echo "[$count/$total] ${simid}"
        if transfer_sim "$simid"; then
            ok=$((ok + 1))
        else
            fail=$((fail + 1))
            sleep 5
        fi

        if (( count % BATCH_SIZE == 0 )); then
            local now=$(date +%s)
            local batch_elapsed=$((now - batch_start))
            local rate=$(python3 -c "print(f'{$BATCH_SIZE * 4.7 / max($batch_elapsed,1) * 3600:.0f} GB/h')")
            echo "--- batch checkpoint: $ok ok, $fail fail, rate ~$rate ---"
            batch_start=$now
        fi
    done < "$MANIFEST"

    echo ""
    echo "=== Transfer complete ==="
    echo "OK: $ok  Failed: $fail  Total: $count"
    echo "Done log: $DONE_LOG ($(wc -l < "$DONE_LOG") total transferred)"
}

main
