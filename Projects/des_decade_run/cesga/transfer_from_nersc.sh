#!/usr/bin/env bash
# Transfer mocks from NERSC pscratch to CESGA, replacing the zuserver1→Hypatia route.
#
# Pulls measurement-ready products from NERSC into $LUSTRE/mocks/runs<S>/run<NNN>/
# where the CESGA measurement controller expects them.
#
# Features:
#   - Incremental: skips sims that already have mocks_done.json locally
#   - Resumable: --partial for interrupted transfers
#   - Bounded backlog: --max-pending limits unprocessed sims on CESGA
#   - Integrity: --checksum verification
#   - Automatic retry of failed transfers
#   - Never deletes source files on NERSC
#
# Prerequisites: register CESGA DTN's public key at iris.nersc.gov,
#   or use the CESGA login node with an SSH key that NERSC accepts.
#
# usage: transfer_from_nersc.sh [--suite SUITE] [--max-pending N] [--batch N] [--dry-run]
#
# Best run from dtn.srv.cesga.es for bandwidth:
#   ssh dtn "bash -l $PWD/transfer_from_nersc.sh --suite W"
set -euo pipefail

NERSC_HOST="${NERSC_HOST:-dtn01.nersc.gov}"
NERSC_USER="${NERSC_USER:-mgatti}"
NERSC_SRC="${NERSC_SRC:-/pscratch/sd/m/mgatti/lpor_v2_mocks}"
LUSTRE="${LUSTRE:?LUSTRE not set — run from a CESGA node}"
MOCKS_DST="${MOCKS_DST:-$LUSTRE/mocks}"
STATS_BASE="${STATS_BASE:-${STORE:?STORE not set}/des_decade_stats}"
BATCH_SIZE=10
MAX_PENDING=50
DRY_RUN=""
SUITES=""
MAX_RETRIES=3
LOGDIR="${MOCKS_DST}/transfer_logs"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --suite)       SUITES="$2"; shift 2 ;;
        --batch)       BATCH_SIZE="$2"; shift 2 ;;
        --max-pending) MAX_PENDING="$2"; shift 2 ;;
        --dry-run)     DRY_RUN="--dry-run"; shift ;;
        *)             echo "unknown: $1"; exit 1 ;;
    esac
done

[[ -z "$SUITES" ]] && SUITES="W X"

mkdir -p "$LOGDIR"
DONE_LOG="$LOGDIR/received.txt"
touch "$DONE_LOG"

ssh_opts="-o ConnectTimeout=30 -o ServerAliveInterval=60 -o ServerAliveCountMax=3"

count_pending() {
    local pending=0
    for suite in $SUITES; do
        local sdir="${MOCKS_DST}/runs${suite}"
        [[ -d "$sdir" ]] || continue
        for sim in "$sdir"/run*; do
            [[ -f "$sim/mocks_done.json" ]] || continue
            local run=$(basename "$sim")
            local measured=true
            for set in DESY6 BFD SGC NGC; do
                [[ -f "${STATS_BASE}/production/runs${suite}/${run}/moments_halo_b0_r0_${set}.npz" ]] || { measured=false; break; }
            done
            $measured || pending=$((pending + 1))
        done
    done
    echo "$pending"
}

transfer_sim() {
    local suite="$1" run="$2"
    local src="${NERSC_USER}@${NERSC_HOST}:${NERSC_SRC}/runs${suite}/${run}/"
    local dst="${MOCKS_DST}/runs${suite}/${run}/"
    local log="${LOGDIR}/recv_runs${suite}_${run}.log"

    mkdir -p "$dst"

    local attempt=0
    while (( attempt < MAX_RETRIES )); do
        attempt=$((attempt + 1))
        local start=$(date +%s)
        rsync -avhP --stats --checksum --partial \
            $DRY_RUN \
            -e "ssh $ssh_opts" \
            "$src" "$dst" > "$log" 2>&1
        local rc=$?
        local elapsed=$(( $(date +%s) - start ))

        if [[ $rc -eq 0 ]]; then
            local bw=$(grep "sent.*bytes.*received" "$log" | head -1)
            echo "  OK  runs${suite}/${run}  ${elapsed}s  attempt ${attempt}"
            echo "runs${suite}/${run}" >> "$DONE_LOG"
            return 0
        fi
        echo "  RETRY ${attempt}/${MAX_RETRIES}  runs${suite}/${run}  rc=$rc"
        sleep $((attempt * 10))
    done
    echo "  FAIL  runs${suite}/${run}  after ${MAX_RETRIES} attempts"
    return 1
}

main() {
    echo "=== CESGA ← NERSC mock transfer ==="
    echo "source:  ${NERSC_SRC} on ${NERSC_HOST}"
    echo "dest:    ${MOCKS_DST}"
    echo "suites:  ${SUITES}"
    echo "max pending: ${MAX_PENDING}"
    echo ""

    echo "Testing connectivity..."
    if ! ssh $ssh_opts "${NERSC_USER}@${NERSC_HOST}" "ls ${NERSC_SRC}/ >/dev/null 2>&1 && echo OK" 2>/dev/null; then
        echo "ERROR: Cannot access ${NERSC_SRC} on ${NERSC_HOST}."
        exit 1
    fi

    local available
    available=$(ssh $ssh_opts "${NERSC_USER}@${NERSC_HOST}" \
        "find ${NERSC_SRC}/runs*/run* -name mocks_done.json 2>/dev/null" | \
        sed "s|${NERSC_SRC}/||; s|/mocks_done.json||" | sort)
    local n_available=$(echo "$available" | grep -c . || true)
    echo "Available on NERSC: $n_available sims"

    local pending=$(count_pending)
    echo "Pending measurement on CESGA: $pending sims"

    local count=0 ok=0 fail=0

    while IFS= read -r simid; do
        [[ -z "$simid" ]] && continue
        local suite=$(echo "$simid" | sed 's|runs\([^/]*\)/.*|\1|')
        local run=$(basename "$simid")

        [[ -f "${MOCKS_DST}/${simid}/mocks_done.json" ]] && continue
        grep -qxF "$simid" "$DONE_LOG" && continue

        pending=$(count_pending)
        if (( pending >= MAX_PENDING )); then
            echo "--- Backlog full ($pending >= $MAX_PENDING), pausing ---"
            sleep 300
            continue
        fi

        count=$((count + 1))
        echo "[$count] $simid (pending: $pending)"
        if transfer_sim "$suite" "$run"; then
            ok=$((ok + 1))
        else
            fail=$((fail + 1))
        fi

        (( count % BATCH_SIZE == 0 )) && echo "--- checkpoint: $ok ok, $fail fail ---"
    done <<< "$available"

    echo ""
    echo "=== Transfer complete ==="
    echo "OK: $ok  Failed: $fail"
}

main
